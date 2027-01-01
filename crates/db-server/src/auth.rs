//! Authenticated tenant/agent identity, role-gated tokens, and per-tenant rate limiting.
//!
//! Tokens and secrets are never logged or included in error messages.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::contract::RequestContext;

/// Authorization role bound to an authenticated credential.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthRole {
    /// Scoped to a single `(tenant_id, optional agent_id)`. Cannot set `admin_override`,
    /// cannot cross tenant boundaries, and cannot run cluster-wide maintenance/destructive ops.
    Agent,
    /// Full administrative access (may act on any tenant, set `admin_override`, flush, compact,
    /// or drop branches across tenants).
    Admin,
}

/// A single scoped API key bound to a tenant, optional agent, and role.
#[derive(Clone)]
pub struct ScopedKey {
    secret: String,
    pub tenant_id: Option<u32>,
    pub agent_id: Option<u32>,
    pub role: AuthRole,
}

impl std::fmt::Debug for ScopedKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScopedKey")
            .field("secret", &"[REDACTED]")
            .field("tenant_id", &self.tenant_id)
            .field("agent_id", &self.agent_id)
            .field("role", &self.role)
            .finish()
    }
}

impl ScopedKey {
    /// Creates an agent-scoped key pinned to `tenant_id` (and optional `agent_id`).
    #[must_use]
    pub fn agent(secret: impl Into<String>, tenant_id: u32, agent_id: Option<u32>) -> Self {
        Self {
            secret: secret.into(),
            tenant_id: Some(tenant_id),
            agent_id,
            role: AuthRole::Agent,
        }
    }

    /// Creates an admin-role key.
    #[must_use]
    pub fn admin(secret: impl Into<String>) -> Self {
        Self {
            secret: secret.into(),
            tenant_id: None,
            agent_id: None,
            role: AuthRole::Admin,
        }
    }
}

/// Authenticated caller principal produced by [`AuthConfig::authenticate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuthPrincipal {
    pub ctx: RequestContext,
    pub role: AuthRole,
}

/// Server authentication configuration supporting both admin tokens and tenant-scoped agent keys.
#[derive(Default, Clone)]
pub struct AuthConfig {
    keys: Vec<ScopedKey>,
}

impl std::fmt::Debug for AuthConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuthConfig")
            .field("key_count", &self.keys.len())
            .finish()
    }
}

impl AuthConfig {
    /// Unauthenticated loopback-only configuration (dev mode).
    #[must_use]
    pub fn none() -> Self {
        Self { keys: Vec::new() }
    }

    /// Convenience builder with a single admin bearer token (backwards compatible with `BLOODYDB_TOKEN`).
    #[must_use]
    pub fn with_admin_token(mut self, token: impl Into<String>) -> Self {
        let secret = token.into();
        if !secret.is_empty() {
            self.keys.push(ScopedKey::admin(secret));
        }
        self
    }

    /// Adds a scoped agent or admin key.
    #[must_use]
    pub fn with_key(mut self, key: ScopedKey) -> Self {
        if !key.secret.is_empty() {
            self.keys.push(key);
        }
        self
    }

    /// Loads credentials from environment variables:
    /// - `BLOODYDB_ADMIN_TOKEN`: admin bearer token
    /// - `BLOODYDB_TOKEN`: legacy admin bearer token
    /// - `BLOODYDB_KEYS`: comma-separated `secret=tenant_id[:agent_id][:agent|admin]`
    ///
    /// A malformed `BLOODYDB_KEYS` entry is an error: skipping it could start the server with
    /// no authentication, or with a key wider than intended.
    pub fn from_env() -> Result<Self, String> {
        let mut cfg = Self::none();
        for name in ["BLOODYDB_ADMIN_TOKEN", "BLOODYDB_TOKEN"] {
            if let Ok(tok) = std::env::var(name) {
                cfg = cfg.with_admin_token(tok);
            }
        }
        if let Ok(raw) = std::env::var("BLOODYDB_KEYS") {
            cfg = cfg.with_key_list(&raw)?;
        }
        Ok(cfg)
    }

    /// Adds keys in the `BLOODYDB_KEYS` format. Errors name the entry by position, never by value.
    fn with_key_list(mut self, raw: &str) -> Result<Self, String> {
        for (i, entry) in raw.split(',').map(str::trim).enumerate() {
            if entry.is_empty() {
                continue;
            }
            let bad = || {
                format!(
                    "BLOODYDB_KEYS entry {} is not secret=tenant_id[:agent_id][:agent|admin]",
                    i + 1
                )
            };
            // Split at the last `=`: base64 secrets can contain `=`.
            let (secret, spec) = entry.rsplit_once('=').ok_or_else(bad)?;
            let parts: Vec<&str> = spec.split(':').collect();
            if secret.is_empty() || parts.len() > 3 {
                return Err(bad());
            }
            let tenant_id = parts[0].parse::<u32>().map_err(|_| bad())?;
            let agent_id = match parts.get(1).copied() {
                None | Some("") => None,
                Some(v) => Some(v.parse::<u32>().map_err(|_| bad())?),
            };
            let role = match parts.get(2).copied() {
                None | Some("agent") => AuthRole::Agent,
                Some("admin") => AuthRole::Admin,
                Some(_) => return Err(bad()),
            };
            self = self.with_key(ScopedKey {
                secret: secret.to_string(),
                tenant_id: Some(tenant_id),
                agent_id,
                role,
            });
        }
        Ok(self)
    }

    /// Returns `true` if at least one credential is configured.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        !self.keys.is_empty()
    }

    /// Authenticates `headers` and derives a verified [`AuthPrincipal`].
    ///
    /// When authentication is enabled, `X-Tenant-Id`, `X-Agent-Id`, and `X-Admin-Override`
    /// cannot escalate privileges beyond the authenticated key.
    pub fn authenticate(
        &self,
        headers: &HashMap<String, String>,
    ) -> Result<AuthPrincipal, (u16, &'static str, &'static str)> {
        let header_tenant = headers
            .get("x-tenant-id")
            .and_then(|v| v.parse::<u32>().ok());
        let header_agent = headers
            .get("x-agent-id")
            .and_then(|v| v.parse::<u32>().ok());
        let header_admin = headers
            .get("x-admin-override")
            .is_some_and(|v| v.eq_ignore_ascii_case("true") || v == "1");

        if !self.is_enabled() {
            return Ok(AuthPrincipal {
                ctx: RequestContext {
                    tenant_id: header_tenant.unwrap_or(1),
                    agent_id: header_agent.unwrap_or(1),
                    admin_override: header_admin,
                },
                role: if header_admin {
                    AuthRole::Admin
                } else {
                    AuthRole::Agent
                },
            });
        }

        let Some(given) = headers
            .get("authorization")
            .and_then(|h| h.strip_prefix("Bearer "))
        else {
            return Err((
                401,
                "Unauthorized",
                r#"{"error":"missing or invalid bearer token"}"#,
            ));
        };

        // Scan every key in constant time per comparison so key index is not leaked by early exit.
        let mut matched: Option<&ScopedKey> = None;
        for key in &self.keys {
            if ct_eq(given.as_bytes(), key.secret.as_bytes()) {
                matched = Some(key);
            }
        }
        let Some(key) = matched else {
            return Err((
                401,
                "Unauthorized",
                r#"{"error":"missing or invalid bearer token"}"#,
            ));
        };

        match key.role {
            AuthRole::Agent => {
                if header_admin {
                    return Err((
                        403,
                        "Forbidden",
                        r#"{"error":"agent key cannot request admin override"}"#,
                    ));
                }
                let bound_tenant = key.tenant_id.unwrap_or(1);
                if let Some(req_tenant) = header_tenant {
                    if req_tenant != bound_tenant {
                        return Err((
                            403,
                            "Forbidden",
                            r#"{"error":"X-Tenant-Id does not match authenticated key"}"#,
                        ));
                    }
                }
                if let Some(bound_agent) = key.agent_id {
                    if let Some(req_agent) = header_agent {
                        if req_agent != bound_agent {
                            return Err((
                                403,
                                "Forbidden",
                                r#"{"error":"X-Agent-Id does not match authenticated key"}"#,
                            ));
                        }
                    }
                }
                Ok(AuthPrincipal {
                    ctx: RequestContext {
                        tenant_id: bound_tenant,
                        agent_id: key.agent_id.or(header_agent).unwrap_or(1),
                        admin_override: false,
                    },
                    role: AuthRole::Agent,
                })
            }
            AuthRole::Admin => Ok(AuthPrincipal {
                ctx: RequestContext {
                    tenant_id: header_tenant.or(key.tenant_id).unwrap_or(1),
                    agent_id: header_agent.or(key.agent_id).unwrap_or(1),
                    admin_override: header_admin,
                },
                role: AuthRole::Admin,
            }),
        }
    }
}

/// Constant-time byte slice equality (length still visible to caller).
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter()
        .zip(b.iter())
        .fold(0u8, |acc, (&x, &y)| acc | (x ^ y))
        == 0
}

/// Connection, rate-limiting, quota, and CDC keepalive bounds for `HttpServer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServerLimits {
    /// Maximum concurrent TCP worker threads (excess connections receive `503 Service Unavailable`).
    pub max_connections: usize,
    /// Per-tenant steady-state request budget per second (`0` disables rate limiting).
    pub max_requests_per_sec_per_tenant: u32,
    /// Interval between SSE comment pings / WebSocket Ping frames on idle CDC streams.
    pub cdc_heartbeat_interval: Duration,
}

impl Default for ServerLimits {
    fn default() -> Self {
        Self {
            max_connections: 256,
            max_requests_per_sec_per_tenant: 0,
            cdc_heartbeat_interval: Duration::from_secs(15),
        }
    }
}

/// Simple per-tenant token-bucket rate limiter.
pub struct TenantRateLimiter {
    rate_per_sec: u32,
    buckets: Mutex<HashMap<u32, (f64, Instant)>>,
}

impl TenantRateLimiter {
    #[must_use]
    pub fn new(rate_per_sec: u32) -> Self {
        Self {
            rate_per_sec,
            buckets: Mutex::new(HashMap::new()),
        }
    }

    /// Consumes 1 token for `tenant_id`. Returns `false` if the tenant exceeded its rate limit.
    pub fn allow(&self, tenant_id: u32) -> bool {
        if self.rate_per_sec == 0 {
            return true;
        }
        let capacity = f64::from(self.rate_per_sec);
        let now = Instant::now();
        let mut guard = self.buckets.lock().expect("rate limiter lock poisoned");
        let entry = guard.entry(tenant_id).or_insert((capacity, now));
        let elapsed = now.saturating_duration_since(entry.1).as_secs_f64();
        entry.0 = (entry.0 + elapsed * capacity).min(capacity);
        entry.1 = now;
        if entry.0 >= 1.0 {
            entry.0 -= 1.0;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hdrs(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_ascii_lowercase(), (*v).to_string()))
            .collect()
    }

    #[test]
    fn agent_key_pins_identity_and_blocks_escalation() {
        let auth = AuthConfig::none()
            .with_admin_token("adm-secret")
            .with_key(ScopedKey::agent("agt-secret", 42, Some(7)));

        // Missing token -> 401
        assert_eq!(auth.authenticate(&hdrs(&[])).unwrap_err().0, 401);

        // Agent key derives tenant 42, agent 7 even without headers
        let p = auth
            .authenticate(&hdrs(&[("authorization", "Bearer agt-secret")]))
            .unwrap();
        assert_eq!(p.role, AuthRole::Agent);
        assert_eq!(p.ctx.tenant_id, 42);
        assert_eq!(p.ctx.agent_id, 7);
        assert!(!p.ctx.admin_override);

        // Spoofing X-Tenant-Id or X-Admin-Override is rejected with 403
        assert_eq!(
            auth.authenticate(&hdrs(&[
                ("authorization", "Bearer agt-secret"),
                ("x-tenant-id", "99"),
            ]))
            .unwrap_err()
            .0,
            403
        );
        assert_eq!(
            auth.authenticate(&hdrs(&[
                ("authorization", "Bearer agt-secret"),
                ("x-admin-override", "true"),
            ]))
            .unwrap_err()
            .0,
            403
        );

        // Admin token can act on any tenant and enable admin_override
        let adm = auth
            .authenticate(&hdrs(&[
                ("authorization", "Bearer adm-secret"),
                ("x-tenant-id", "99"),
                ("x-admin-override", "true"),
            ]))
            .unwrap();
        assert_eq!(adm.role, AuthRole::Admin);
        assert_eq!(adm.ctx.tenant_id, 99);
        assert!(adm.ctx.admin_override);
    }

    #[test]
    fn malformed_key_entries_are_rejected_without_echoing_them() {
        for raw in [
            "sekret",
            "sekret=x",
            "sekret=1:seven",
            "sekret=1:7:root",
            "=1",
        ] {
            let err = AuthConfig::none().with_key_list(raw).unwrap_err();
            assert!(!err.contains("sekret"), "{err}");
        }
        let ok = AuthConfig::none()
            .with_key_list("ab==1:7, cd=2::admin")
            .unwrap();
        assert!(ok
            .authenticate(&hdrs(&[("authorization", "Bearer ab=")]))
            .is_ok());
    }

    #[test]
    fn rate_limiter_enforces_per_tenant_budget() {
        let limiter = TenantRateLimiter::new(2);
        assert!(limiter.allow(1));
        assert!(limiter.allow(1));
        assert!(!limiter.allow(1));
        // Tenant 2 has an independent bucket
        assert!(limiter.allow(2));
    }
}
