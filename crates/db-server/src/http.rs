//! Zero-dependency local HTTP/1.1 + SSE + RFC 6455 WebSocket + Flight batch + gRPC transport.
//!
//! Endpoints:
//! - `GET  /health`
//! - `GET  /v1/contract`
//! - `POST /v1/records`
//! - `POST /v1/flight/ingest`
//! - `DELETE /v1/records/<id>?branch_id=0&session_id=0`
//! - `POST /v1/query`
//! - `POST /v1/branches`
//! - `DELETE /v1/branches/<id>`
//! - `POST /v1/flush`
//! - `POST /v1/compact`
//! - `GET  /v1/cdc/stream?branch_id=0&from_lsn=0&limit=<optional>`
//! - `GET  /v1/ws?branch_id=0&from_lsn=0&limit=<optional>` (RFC 6455 WebSocket CDC)
//! - `POST /bloodydb.v1.BloodyDb/Put` (gRPC 5-byte length-prefixed framing)
//! - `POST /bloodydb.v1.BloodyDb/Query` (gRPC 5-byte length-prefixed framing)
//!
//! Access control:
//! - With `AuthConfig` enabled (`BLOODYDB_ADMIN_TOKEN`, `BLOODYDB_TOKEN`, or `BLOODYDB_KEYS`),
//!   every route except `/health` requires `Authorization: Bearer <token>`.
//! - Scoped agent keys pin `tenant_id` (and optional `agent_id`), reject header spoofing and
//!   `X-Admin-Override`, and cannot run cluster-wide maintenance (`flush`/`compact` on `main`).
//! - Without credentials, the server binds loopback only and refuses foreign `Host` headers.
//! - Browser-originated requests (`Origin` header) are always refused.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use db_core::{AttrVal, BranchId, Clock, Edge, Record, StorageIo, MAIN_BRANCH_ID};
use db_query::HybridQuery;
use db_realtime::{CdcOp, SubscriptionFilter, SubscriptionId};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::auth::{AuthConfig, AuthPrincipal, AuthRole, ServerLimits, TenantRateLimiter};
use crate::contract::RequestContext;
use crate::service::{BloodyDbService, GroupedPut};
use crate::write_queue::WriteQueue;
use crate::ws::{
    decode_grpc_frame, encode_grpc_frame, encode_ws_close, encode_ws_frame, encode_ws_text,
    websocket_accept_key, WsOpcode,
};

const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;
const MAX_HEAD_BYTES: u64 = 64 * 1024;
const SOCKET_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Deserialize)]
struct PutRecordRequest {
    id: u64,
    #[serde(default)]
    branch_id: BranchId,
    #[serde(default)]
    tenant_id: Option<u32>,
    #[serde(default)]
    agent_id: Option<u32>,
    #[serde(default)]
    session_id: u64,
    #[serde(default)]
    created_at_ns: u64,
    #[serde(default)]
    expires_at_ns: u64,
    #[serde(default = "default_importance")]
    importance: f32,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    vector: Option<Vec<f32>>,
    #[serde(default)]
    attrs: Vec<(u32, AttrVal)>,
    #[serde(default)]
    edges: Vec<Edge>,
}

const fn default_importance() -> f32 {
    1.0
}

#[derive(Debug, Deserialize)]
struct QueryRequest {
    #[serde(default)]
    branch_id: BranchId,
    #[serde(default)]
    text_query: Option<String>,
    #[serde(default)]
    vector_query: Option<Vec<f32>>,
    #[serde(default = "default_top_k")]
    top_k: usize,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    recency_half_life_ns: Option<u64>,
    #[serde(default)]
    snapshot_lsn: Option<u64>,
    /// Recall setting, see `HybridQuery::ef_base`.
    #[serde(default)]
    ef_base: Option<usize>,
}

const fn default_top_k() -> usize {
    10
}

#[derive(Debug, Deserialize)]
struct CreateBranchRequest {
    #[serde(default)]
    parent_branch_id: BranchId,
    #[serde(default)]
    expires_at_ns: u64,
    #[serde(default)]
    protected_prod: bool,
}

#[derive(Debug, Deserialize)]
struct FlushRequest {
    #[serde(default)]
    branch_id: BranchId,
}

#[derive(Debug, Deserialize)]
struct FlightIngestRequest {
    #[serde(default)]
    branch_id: BranchId,
    records: Vec<PutRecordRequest>,
}

#[derive(Debug, Serialize)]
struct QueryHitDto {
    id: u64,
    lsn: u64,
    tenant_id: u32,
    agent_id: u32,
    score: f32,
    text: Option<String>,
}

/// RAII guard that decrements the active connection counter when a worker finishes.
struct ConnGuard(Arc<AtomicUsize>);

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// RAII guard that unsubscribes a CDC stream when the HTTP/WS handler exits.
struct SubGuard<'a, S: StorageIo + Clone, C: Clock + Clone> {
    service: &'a Arc<Mutex<BloodyDbService<S, C>>>,
    sub_id: SubscriptionId,
}

impl<S: StorageIo + Clone, C: Clock + Clone> Drop for SubGuard<'_, S, C> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.service.lock() {
            guard.unsubscribe(self.sub_id);
        }
    }
}

/// Lightweight multi-threaded HTTP/1.1 + SSE server wrapping `BloodyDbService`.
pub struct HttpServer<S: StorageIo + Clone + 'static, C: Clock + Clone + 'static> {
    listener: TcpListener,
    service: Arc<Mutex<BloodyDbService<S, C>>>,
    writes: Arc<WriteQueue>,
    auth: Arc<AuthConfig>,
    limits: ServerLimits,
    limiter: Arc<TenantRateLimiter>,
    active_conns: Arc<AtomicUsize>,
}

impl<S: StorageIo + Clone + 'static, C: Clock + Clone + 'static> HttpServer<S, C> {
    /// Unauthenticated server. Fails for a non-loopback `addr`.
    pub fn bind(addr: &str, service: BloodyDbService<S, C>) -> std::io::Result<Self> {
        Self::bind_with_config(addr, service, AuthConfig::none(), ServerLimits::default())
    }

    pub fn bind_with_token(
        addr: &str,
        service: BloodyDbService<S, C>,
        token: Option<String>,
    ) -> std::io::Result<Self> {
        let mut auth = AuthConfig::none();
        if let Some(tok) = token {
            auth = auth.with_admin_token(tok);
        }
        Self::bind_with_config(addr, service, auth, ServerLimits::default())
    }

    pub fn bind_with_config(
        addr: &str,
        service: BloodyDbService<S, C>,
        auth: AuthConfig,
        limits: ServerLimits,
    ) -> std::io::Result<Self> {
        let listener = TcpListener::bind(addr)?;
        if !auth.is_enabled() && !listener.local_addr()?.ip().is_loopback() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "refusing to listen beyond loopback without authentication configured",
            ));
        }
        let limiter = Arc::new(TenantRateLimiter::new(
            limits.max_requests_per_sec_per_tenant,
        ));
        Ok(Self {
            listener,
            service: Arc::new(Mutex::new(service)),
            writes: Arc::default(),
            auth: Arc::new(auth),
            limits,
            limiter,
            active_conns: Arc::new(AtomicUsize::new(0)),
        })
    }

    pub fn local_addr(&self) -> std::io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    pub fn service(&self) -> Arc<Mutex<BloodyDbService<S, C>>> {
        Arc::clone(&self.service)
    }

    /// Accepts incoming TCP connections and spawns a worker thread per request/stream,
    /// enforcing `ServerLimits::max_connections`.
    pub fn serve_forever(self) -> std::io::Result<()> {
        for incoming in self.listener.incoming() {
            // Accept errors (fd exhaustion, aborted handshakes) are transient.
            let Ok(mut stream) = incoming else {
                thread::sleep(Duration::from_millis(10));
                continue;
            };
            if self.limits.max_connections > 0 {
                let prev = self.active_conns.fetch_add(1, Ordering::AcqRel);
                if prev >= self.limits.max_connections {
                    self.active_conns.fetch_sub(1, Ordering::AcqRel);
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                    let _ = write_json(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        r#"{"error":"connection limit reached"}"#,
                    );
                    continue;
                }
            } else {
                self.active_conns.fetch_add(1, Ordering::AcqRel);
            }

            let guard = ConnGuard(Arc::clone(&self.active_conns));
            let svc = Arc::clone(&self.service);
            let writes = Arc::clone(&self.writes);
            let auth = Arc::clone(&self.auth);
            let limiter = Arc::clone(&self.limiter);
            let limits = self.limits;
            thread::spawn(move || {
                let _guard = guard;
                let _ = handle_connection(stream, &svc, &writes, &auth, &limiter, limits);
            });
        }
        Ok(())
    }
}

struct HttpRequest {
    method: String,
    path: String,
    query: HashMap<String, String>,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn parse_request<R: Read>(input: R) -> std::io::Result<Option<HttpRequest>> {
    let mut reader = BufReader::new(input);
    let mut head = (&mut reader).take(MAX_HEAD_BYTES);
    let mut request_line = String::new();
    let n = head.read_line(&mut request_line)?;
    if n == 0 {
        return Ok(None);
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(None);
    }
    let method = parts[0].to_string();
    let raw_target = parts[1];
    let (path, query_str) = match raw_target.split_once('?') {
        Some((p, q)) => (p.to_string(), q),
        None => (raw_target.to_string(), ""),
    };
    let mut query = HashMap::new();
    for pair in query_str.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            query.insert(k.to_string(), v.to_string());
        }
    }

    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        let read = head.read_line(&mut line)?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    if head.limit() == 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "request head exceeds 64 KiB limit",
        ));
    }

    let content_len: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if content_len > MAX_BODY_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "request body exceeds 8 MiB limit",
        ));
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body)?;
    }

    Ok(Some(HttpRequest {
        method,
        path,
        query,
        headers,
        body,
    }))
}

fn write_json<W: Write>(
    writer: &mut W,
    status: u16,
    reason: &str,
    body: &str,
) -> std::io::Result<()> {
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    writer.write_all(resp.as_bytes())?;
    writer.flush()
}

fn handle_connection<S: StorageIo + Clone, C: Clock + Clone>(
    stream: TcpStream,
    service: &Arc<Mutex<BloodyDbService<S, C>>>,
    writes: &WriteQueue,
    auth: &AuthConfig,
    limiter: &TenantRateLimiter,
    limits: ServerLimits,
) -> std::io::Result<()> {
    stream.set_read_timeout(Some(SOCKET_TIMEOUT))?;
    stream.set_write_timeout(Some(SOCKET_TIMEOUT))?;
    let reader = stream.try_clone()?;
    handle_request(reader, stream, service, writes, auth, limiter, limits)
}

fn is_loopback_host(host: &str) -> bool {
    let name = match host.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or(""),
        None => host.split(':').next().unwrap_or(""),
    };
    name.eq_ignore_ascii_case("localhost") || name == "127.0.0.1" || name == "::1"
}

/// Validates browser-origin, DNS-rebinding, and bearer authentication rules.
fn authorize_request(
    req: &HttpRequest,
    auth: &AuthConfig,
) -> Result<AuthPrincipal, (u16, &'static str, &'static str)> {
    // Blocks cross-site writes and WebSocket hijacking from any web page.
    if req.headers.contains_key("origin") {
        return Err((
            403,
            "Forbidden",
            r#"{"error":"browser requests are not allowed"}"#,
        ));
    }
    if !auth.is_enabled()
        && req
            .headers
            .get("host")
            .is_some_and(|h| !is_loopback_host(h))
    {
        return Err((403, "Forbidden", r#"{"error":"unexpected Host header"}"#));
    }
    if req.path == "/health" {
        return Ok(AuthPrincipal {
            ctx: RequestContext {
                tenant_id: 1,
                agent_id: 1,
                admin_override: false,
            },
            role: AuthRole::Agent,
        });
    }
    auth.authenticate(&req.headers)
}

/// Handles one HTTP/1.1 request or SSE stream over arbitrary `Read`/`Write` transports
/// with default loopback-only auth and limits.
pub fn handle_http_stream<R: Read, W: Write, S: StorageIo + Clone, C: Clock + Clone>(
    reader: R,
    stream: W,
    service: &Arc<Mutex<BloodyDbService<S, C>>>,
) -> std::io::Result<()> {
    let auth = AuthConfig::none();
    let limits = ServerLimits::default();
    let limiter = TenantRateLimiter::new(0);
    handle_request(
        reader,
        stream,
        service,
        &WriteQueue::default(),
        &auth,
        &limiter,
        limits,
    )
}

/// Handles one HTTP/1.1 request or CDC stream with explicit `AuthConfig`, `TenantRateLimiter`,
/// and `ServerLimits`.
pub fn handle_http_stream_with_config<R: Read, W: Write, S: StorageIo + Clone, C: Clock + Clone>(
    reader: R,
    stream: W,
    service: &Arc<Mutex<BloodyDbService<S, C>>>,
    auth: &AuthConfig,
    limiter: &TenantRateLimiter,
    limits: ServerLimits,
) -> std::io::Result<()> {
    handle_request(
        reader,
        stream,
        service,
        &WriteQueue::default(),
        auth,
        limiter,
        limits,
    )
}

fn handle_request<R: Read, W: Write, S: StorageIo + Clone, C: Clock + Clone>(
    reader: R,
    mut stream: W,
    service: &Arc<Mutex<BloodyDbService<S, C>>>,
    writes: &WriteQueue,
    auth: &AuthConfig,
    limiter: &TenantRateLimiter,
    limits: ServerLimits,
) -> std::io::Result<()> {
    let Some(req) = parse_request(reader)? else {
        return Ok(());
    };
    let principal = match authorize_request(&req, auth) {
        Ok(p) => p,
        Err((status, reason, body)) => return write_json(&mut stream, status, reason, body),
    };
    let ctx = principal.ctx;

    if req.path != "/health" && !limiter.allow(ctx.tenant_id) {
        return write_json(
            &mut stream,
            429,
            "Too Many Requests",
            r#"{"error":"tenant rate limit exceeded"}"#,
        );
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => write_json(&mut stream, 200, "OK", r#"{"status":"ok"}"#),
        ("GET", "/v1/contract") => {
            let body = {
                let guard = service.lock().expect("service lock poisoned");
                guard.contract_json()
            };
            write_json(&mut stream, 200, "OK", &body)
        }
        ("POST", "/v1/records") => {
            let payload: PutRecordRequest = match serde_json::from_slice(&req.body) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &json!({ "error": format!("invalid json: {e}") }).to_string(),
                    );
                }
            };
            let rec = Record {
                id: payload.id,
                lsn: 0,
                tenant_id: payload.tenant_id.unwrap_or(ctx.tenant_id),
                agent_id: payload.agent_id.unwrap_or(ctx.agent_id),
                session_id: payload.session_id,
                created_at_ns: payload.created_at_ns,
                expires_at_ns: payload.expires_at_ns,
                importance: payload.importance,
                attrs: payload.attrs.into(),
                text: payload.text,
                vector: payload.vector,
                edges: payload.edges.into(),
                blob_ref: None,
            };
            let write = GroupedPut {
                ctx,
                branch_id: payload.branch_id,
                record: rec,
            };
            let res = writes.put(service, write);
            match res {
                Ok(lsn) => write_json(&mut stream, 200, "OK", &json!({ "lsn": lsn }).to_string()),
                Err(e) => write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &json!({ "error": e.to_string() }).to_string(),
                ),
            }
        }
        ("DELETE", p) if p.starts_with("/v1/records/") => {
            let id_str = &p["/v1/records/".len()..];
            let Ok(record_id) = id_str.parse::<u64>() else {
                return write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    r#"{"error":"invalid record id"}"#,
                );
            };
            let branch_id = req
                .query
                .get("branch_id")
                .and_then(|v| v.parse().ok())
                .unwrap_or(MAIN_BRANCH_ID);
            let session_id = req
                .query
                .get("session_id")
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let res = {
                let mut guard = service.lock().expect("service lock poisoned");
                guard.delete(&ctx, branch_id, record_id, session_id)
            };
            match res {
                Ok(lsn) => write_json(&mut stream, 200, "OK", &json!({ "lsn": lsn }).to_string()),
                Err(e) => write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &json!({ "error": e.to_string() }).to_string(),
                ),
            }
        }
        ("POST", "/v1/query") => {
            let payload: QueryRequest = match serde_json::from_slice(&req.body) {
                Ok(p) => p,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        &json!({ "error": format!("invalid json: {e}") }).to_string(),
                    );
                }
            };
            let mut q = HybridQuery::new(payload.branch_id, payload.top_k);
            q.text_query = payload.text_query;
            q.vector_query = payload.vector_query;
            q.max_tokens = payload.max_tokens;
            q.recency_half_life_ns = payload.recency_half_life_ns;
            q.snapshot_lsn = payload.snapshot_lsn;
            q.ef_base = payload.ef_base.unwrap_or(q.ef_base);
            let res = {
                let guard = service.lock().expect("service lock poisoned");
                guard.query(&ctx, q)
            };
            match res {
                Ok(resp) => {
                    let hits: Vec<QueryHitDto> = resp
                        .hits
                        .into_iter()
                        .map(|h| QueryHitDto {
                            id: h.record.id,
                            lsn: h.record.lsn,
                            tenant_id: h.record.tenant_id,
                            agent_id: h.record.agent_id,
                            score: h.score,
                            text: h.record.text,
                        })
                        .collect();
                    let body = json!({
                        "hits": hits,
                        "compact_context": resp.compact_context,
                    })
                    .to_string();
                    write_json(&mut stream, 200, "OK", &body)
                }
                Err(e) => write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &json!({ "error": e.to_string() }).to_string(),
                ),
            }
        }
        ("POST", "/v1/branches") => {
            let payload: CreateBranchRequest = if req.body.is_empty() {
                CreateBranchRequest {
                    parent_branch_id: MAIN_BRANCH_ID,
                    expires_at_ns: 0,
                    protected_prod: false,
                }
            } else {
                match serde_json::from_slice(&req.body) {
                    Ok(p) => p,
                    Err(e) => {
                        return write_json(
                            &mut stream,
                            400,
                            "Bad Request",
                            &json!({ "error": format!("invalid json: {e}") }).to_string(),
                        );
                    }
                }
            };
            let res = {
                let mut guard = service.lock().expect("service lock poisoned");
                guard.create_branch(
                    &ctx,
                    payload.parent_branch_id,
                    payload.expires_at_ns,
                    payload.protected_prod,
                )
            };
            match res {
                Ok(branch_id) => write_json(
                    &mut stream,
                    200,
                    "OK",
                    &json!({ "branch_id": branch_id }).to_string(),
                ),
                Err(e) => write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &json!({ "error": e.to_string() }).to_string(),
                ),
            }
        }
        ("DELETE", p) if p.starts_with("/v1/branches/") => {
            let id_str = &p["/v1/branches/".len()..];
            let Ok(branch_id) = id_str.parse::<u64>() else {
                return write_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    r#"{"error":"invalid branch id"}"#,
                );
            };
            let res = {
                let mut guard = service.lock().expect("service lock poisoned");
                guard.drop_branch(&ctx, branch_id)
            };
            match res {
                Ok(unlinked) => write_json(
                    &mut stream,
                    200,
                    "OK",
                    &json!({
                        "dropped": true,
                        "branch_id": branch_id,
                        "unlinked_segment_ids": unlinked,
                    })
                    .to_string(),
                ),
                Err(db_core::DbError::DestructiveBlocked { .. }) => write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    r#"{"error":"cannot drop protected main branch"}"#,
                ),
                Err(e) => write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &json!({ "error": e.to_string() }).to_string(),
                ),
            }
        }
        ("POST", "/v1/flush") => {
            let payload: FlushRequest = if req.body.is_empty() {
                FlushRequest {
                    branch_id: MAIN_BRANCH_ID,
                }
            } else {
                match serde_json::from_slice(&req.body) {
                    Ok(p) => p,
                    Err(e) => {
                        return write_json(
                            &mut stream,
                            400,
                            "Bad Request",
                            &json!({ "error": format!("invalid json: {e}") }).to_string(),
                        );
                    }
                }
            };
            if auth.is_enabled()
                && payload.branch_id == MAIN_BRANCH_ID
                && principal.role != AuthRole::Admin
            {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    r#"{"error":"flushing main branch requires admin role"}"#,
                );
            }
            let res = {
                let mut guard = service.lock().expect("service lock poisoned");
                guard.flush(&ctx, payload.branch_id)
            };
            match res {
                Ok(Some(seg)) => write_json(
                    &mut stream,
                    200,
                    "OK",
                    &json!({
                        "flushed": true,
                        "segment_id": seg.segment_id,
                        "record_count": seg.record_count,
                        "min_lsn": seg.min_lsn,
                        "max_lsn": seg.max_lsn
                    })
                    .to_string(),
                ),
                Ok(None) => write_json(&mut stream, 200, "OK", r#"{"flushed":false}"#),
                Err(e) => write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &json!({ "error": e.to_string() }).to_string(),
                ),
            }
        }
        ("POST", "/v1/compact") => {
            let payload: FlushRequest = if req.body.is_empty() {
                FlushRequest {
                    branch_id: MAIN_BRANCH_ID,
                }
            } else {
                match serde_json::from_slice(&req.body) {
                    Ok(p) => p,
                    Err(e) => {
                        return write_json(
                            &mut stream,
                            400,
                            "Bad Request",
                            &json!({ "error": format!("invalid json: {e}") }).to_string(),
                        );
                    }
                }
            };
            if auth.is_enabled()
                && payload.branch_id == MAIN_BRANCH_ID
                && principal.role != AuthRole::Admin
            {
                return write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    r#"{"error":"compacting main branch requires admin role"}"#,
                );
            }
            let res = {
                let mut guard = service.lock().expect("service lock poisoned");
                guard.compact(&ctx, payload.branch_id)
            };
            match res {
                Ok(Some(report)) => write_json(
                    &mut stream,
                    200,
                    "OK",
                    &json!({
                        "compacted": true,
                        "output_segment_id": report.output_segment.map(|s| s.segment_id),
                        "level": report.output_segment.map(|s| s.level),
                        "record_count": report.output_segment.map(|s| s.record_count),
                        "compacted_segment_ids": report.compacted_segment_ids,
                        "unlinked_segment_ids": report.unlinked_segment_ids,
                        "preserved_pinned_segment_ids": report.preserved_pinned_segment_ids,
                        "dropped_tombstones": report.dropped_tombstones,
                        "dropped_expired": report.dropped_expired,
                        "deduplicated_versions": report.deduplicated_versions,
                    })
                    .to_string(),
                ),
                Ok(None) => write_json(&mut stream, 200, "OK", r#"{"compacted":false}"#),
                Err(e) => write_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    &json!({ "error": e.to_string() }).to_string(),
                ),
            }
        }
        ("POST", "/v1/flight/ingest") => handle_flight_ingest(&mut stream, &req, &ctx, service),
        ("POST", "/bloodydb.v1.BloodyDb/Put") => {
            handle_grpc_put(&mut stream, &req, &ctx, service, writes)
        }
        ("POST", "/bloodydb.v1.BloodyDb/Query") => {
            handle_grpc_query(&mut stream, &req, &ctx, service)
        }
        ("GET", "/v1/cdc/stream") => handle_cdc_sse(
            &mut stream,
            &req,
            &ctx,
            service,
            limits.cdc_heartbeat_interval,
        ),
        ("GET", "/v1/ws") => handle_cdc_ws(
            &mut stream,
            &req,
            &ctx,
            service,
            limits.cdc_heartbeat_interval,
        ),
        _ => write_json(&mut stream, 404, "Not Found", r#"{"error":"not found"}"#),
    }
}

fn write_grpc<W: Write>(writer: &mut W, grpc_status: u8, payload: &[u8]) -> std::io::Result<()> {
    let framed = encode_grpc_frame(false, payload);
    let header = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/grpc+json\r\nGrpc-Status: {grpc_status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        framed.len()
    );
    writer.write_all(header.as_bytes())?;
    writer.write_all(&framed)?;
    writer.flush()
}

fn handle_flight_ingest<W: Write, S: StorageIo + Clone, C: Clock + Clone>(
    stream: &mut W,
    req: &HttpRequest,
    ctx: &RequestContext,
    service: &Arc<Mutex<BloodyDbService<S, C>>>,
) -> std::io::Result<()> {
    let payload: FlightIngestRequest = match serde_json::from_slice(&req.body) {
        Ok(p) => p,
        Err(e) => {
            return write_json(
                stream,
                400,
                "Bad Request",
                &json!({ "error": format!("invalid flight batch json: {e}") }).to_string(),
            );
        }
    };
    let records: Vec<Record> = payload
        .records
        .into_iter()
        .map(|p| Record {
            id: p.id,
            lsn: 0,
            tenant_id: p.tenant_id.unwrap_or(ctx.tenant_id),
            agent_id: p.agent_id.unwrap_or(ctx.agent_id),
            session_id: p.session_id,
            created_at_ns: p.created_at_ns,
            expires_at_ns: p.expires_at_ns,
            importance: p.importance,
            attrs: p.attrs.into(),
            text: p.text,
            vector: p.vector,
            edges: p.edges.into(),
            blob_ref: None,
        })
        .collect();
    let res = {
        let mut guard = service.lock().expect("service lock poisoned");
        guard.put_batch(ctx, payload.branch_id, records)
    };
    match res {
        Ok(lsns) => write_json(
            stream,
            200,
            "OK",
            &json!({
                "ingested": lsns.len(),
                "first_lsn": lsns.first().copied().unwrap_or(0),
                "last_lsn": lsns.last().copied().unwrap_or(0),
            })
            .to_string(),
        ),
        Err(e) => write_json(
            stream,
            403,
            "Forbidden",
            &json!({ "error": e.to_string() }).to_string(),
        ),
    }
}

fn handle_grpc_put<W: Write, S: StorageIo + Clone, C: Clock + Clone>(
    stream: &mut W,
    req: &HttpRequest,
    ctx: &RequestContext,
    service: &Arc<Mutex<BloodyDbService<S, C>>>,
    writes: &WriteQueue,
) -> std::io::Result<()> {
    let (_compressed, raw_payload) = match decode_grpc_frame(&req.body) {
        Ok(frame) => frame,
        Err(e) => {
            let err = json!({ "error": e }).to_string();
            return write_grpc(stream, 3, err.as_bytes());
        }
    };
    let payload: PutRecordRequest = match serde_json::from_slice(raw_payload) {
        Ok(p) => p,
        Err(e) => {
            let err = json!({ "error": format!("invalid grpc json: {e}") }).to_string();
            return write_grpc(stream, 3, err.as_bytes());
        }
    };
    let rec = Record {
        id: payload.id,
        lsn: 0,
        tenant_id: payload.tenant_id.unwrap_or(ctx.tenant_id),
        agent_id: payload.agent_id.unwrap_or(ctx.agent_id),
        session_id: payload.session_id,
        created_at_ns: payload.created_at_ns,
        expires_at_ns: payload.expires_at_ns,
        importance: payload.importance,
        attrs: payload.attrs.into(),
        text: payload.text,
        vector: payload.vector,
        edges: payload.edges.into(),
        blob_ref: None,
    };
    let write = GroupedPut {
        ctx: *ctx,
        branch_id: payload.branch_id,
        record: rec,
    };
    let res = writes.put(service, write);
    match res {
        Ok(lsn) => {
            let body = json!({ "lsn": lsn }).to_string();
            write_grpc(stream, 0, body.as_bytes())
        }
        Err(e) => {
            let err = json!({ "error": e.to_string() }).to_string();
            write_grpc(stream, 7, err.as_bytes())
        }
    }
}

fn handle_grpc_query<W: Write, S: StorageIo + Clone, C: Clock + Clone>(
    stream: &mut W,
    req: &HttpRequest,
    ctx: &RequestContext,
    service: &Arc<Mutex<BloodyDbService<S, C>>>,
) -> std::io::Result<()> {
    let (_compressed, raw_payload) = match decode_grpc_frame(&req.body) {
        Ok(frame) => frame,
        Err(e) => {
            let err = json!({ "error": e }).to_string();
            return write_grpc(stream, 3, err.as_bytes());
        }
    };
    let payload: QueryRequest = match serde_json::from_slice(raw_payload) {
        Ok(p) => p,
        Err(e) => {
            let err = json!({ "error": format!("invalid grpc json: {e}") }).to_string();
            return write_grpc(stream, 3, err.as_bytes());
        }
    };
    let mut q = HybridQuery::new(payload.branch_id, payload.top_k);
    q.text_query = payload.text_query;
    q.vector_query = payload.vector_query;
    q.max_tokens = payload.max_tokens;
    q.recency_half_life_ns = payload.recency_half_life_ns;
    q.snapshot_lsn = payload.snapshot_lsn;
    q.ef_base = payload.ef_base.unwrap_or(q.ef_base);
    let res = {
        let guard = service.lock().expect("service lock poisoned");
        guard.query(ctx, q)
    };
    match res {
        Ok(resp) => {
            let hits: Vec<QueryHitDto> = resp
                .hits
                .into_iter()
                .map(|h| QueryHitDto {
                    id: h.record.id,
                    lsn: h.record.lsn,
                    tenant_id: h.record.tenant_id,
                    agent_id: h.record.agent_id,
                    score: h.score,
                    text: h.record.text,
                })
                .collect();
            let body = json!({
                "hits": hits,
                "compact_context": resp.compact_context,
            })
            .to_string();
            write_grpc(stream, 0, body.as_bytes())
        }
        Err(e) => {
            let err = json!({ "error": e.to_string() }).to_string();
            write_grpc(stream, 7, err.as_bytes())
        }
    }
}

fn handle_cdc_ws<W: Write, S: StorageIo + Clone, C: Clock + Clone>(
    stream: &mut W,
    req: &HttpRequest,
    ctx: &RequestContext,
    service: &Arc<Mutex<BloodyDbService<S, C>>>,
    heartbeat_interval: Duration,
) -> std::io::Result<()> {
    let Some(client_key) = req.headers.get("sec-websocket-key") else {
        return write_json(
            stream,
            400,
            "Bad Request",
            r#"{"error":"missing Sec-WebSocket-Key header"}"#,
        );
    };
    let from_lsn = req
        .query
        .get("from_lsn")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let limit: Option<usize> = req.query.get("limit").and_then(|v| v.parse().ok());
    let mut filter = SubscriptionFilter::default();
    if let Some(b) = req.query.get("branch_id").and_then(|v| v.parse().ok()) {
        filter.branch_id = Some(b);
    }
    let sub_id = {
        let mut guard = service.lock().expect("service lock poisoned");
        match guard.subscribe(ctx, filter, from_lsn) {
            Ok(id) => id,
            Err(e) => {
                return write_json(
                    stream,
                    403,
                    "Forbidden",
                    &json!({ "error": e.to_string() }).to_string(),
                );
            }
        }
    };
    let _sub_guard = SubGuard { service, sub_id };

    let accept = websocket_accept_key(client_key);
    let handshake = format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
    );
    stream.write_all(handshake.as_bytes())?;
    stream.flush()?;

    let mut sent = 0usize;
    let mut last_io = Instant::now();
    loop {
        let batch = {
            let mut guard = service.lock().expect("service lock poisoned");
            guard.poll_subscription(sub_id, 64)
        };
        let Some(batch) = batch else {
            break;
        };
        if batch.events.is_empty() {
            if let Some(max_ev) = limit {
                if sent >= max_ev {
                    let _ = stream.write_all(&encode_ws_close(1000, "limit reached"));
                    let _ = stream.flush();
                    break;
                }
            }
            if !heartbeat_interval.is_zero() && last_io.elapsed() >= heartbeat_interval {
                if stream
                    .write_all(&encode_ws_frame(WsOpcode::Ping, b"ping"))
                    .is_err()
                    || stream.flush().is_err()
                {
                    return Ok(());
                }
                last_io = Instant::now();
            }
            thread::sleep(Duration::from_millis(10));
            continue;
        }
        for ev in batch.events {
            let op_name = match ev.op {
                CdcOp::Put => "put",
                CdcOp::Delete => "delete",
                CdcOp::BranchFork { .. } => "branch_fork",
            };
            let data = json!({
                "lsn": ev.lsn,
                "branch_id": ev.branch_id,
                "op": op_name,
                "record_id": ev.record_id,
                "tenant_id": ev.tenant_id,
                "agent_id": ev.agent_id,
                "session_id": ev.session_id,
                "ts_ns": ev.ts_ns,
            })
            .to_string();
            if stream.write_all(&encode_ws_text(&data)).is_err() || stream.flush().is_err() {
                return Ok(());
            }
            last_io = Instant::now();
            sent += 1;
            if let Some(max_ev) = limit {
                if sent >= max_ev {
                    let _ = stream.write_all(&encode_ws_close(1000, "limit reached"));
                    let _ = stream.flush();
                    return Ok(());
                }
            }
        }
    }
    Ok(())
}

fn handle_cdc_sse<W: Write, S: StorageIo + Clone, C: Clock + Clone>(
    stream: &mut W,
    req: &HttpRequest,
    ctx: &RequestContext,
    service: &Arc<Mutex<BloodyDbService<S, C>>>,
    heartbeat_interval: Duration,
) -> std::io::Result<()> {
    let from_lsn = req
        .query
        .get("from_lsn")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let limit: Option<usize> = req.query.get("limit").and_then(|v| v.parse().ok());
    let mut filter = SubscriptionFilter::default();
    if let Some(b) = req.query.get("branch_id").and_then(|v| v.parse().ok()) {
        filter.branch_id = Some(b);
    }

    let sub_id = {
        let mut guard = service.lock().expect("service lock poisoned");
        match guard.subscribe(ctx, filter, from_lsn) {
            Ok(id) => id,
            Err(e) => {
                return write_json(
                    stream,
                    403,
                    "Forbidden",
                    &json!({ "error": e.to_string() }).to_string(),
                );
            }
        }
    };
    let _sub_guard = SubGuard { service, sub_id };

    let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    stream.write_all(header.as_bytes())?;
    stream.flush()?;

    let mut sent = 0usize;
    let mut last_io = Instant::now();
    loop {
        let batch = {
            let mut guard = service.lock().expect("service lock poisoned");
            guard.poll_subscription(sub_id, 64)
        };
        let Some(batch) = batch else {
            break;
        };
        if batch.events.is_empty() {
            if let Some(max_ev) = limit {
                if sent >= max_ev {
                    break;
                }
            }
            if !heartbeat_interval.is_zero() && last_io.elapsed() >= heartbeat_interval {
                if stream.write_all(b": ping\n\n").is_err() || stream.flush().is_err() {
                    return Ok(());
                }
                last_io = Instant::now();
            }
            thread::sleep(Duration::from_millis(10));
            continue;
        }

        for ev in batch.events {
            let op_name = match ev.op {
                CdcOp::Put => "put",
                CdcOp::Delete => "delete",
                CdcOp::BranchFork { .. } => "branch_fork",
            };
            let data = json!({
                "lsn": ev.lsn,
                "branch_id": ev.branch_id,
                "op": op_name,
                "record_id": ev.record_id,
                "tenant_id": ev.tenant_id,
                "agent_id": ev.agent_id,
                "session_id": ev.session_id,
                "ts_ns": ev.ts_ns,
            })
            .to_string();
            let frame = format!("id: {}\nevent: cdc\ndata: {data}\n\n", ev.lsn);
            if stream.write_all(frame.as_bytes()).is_err() || stream.flush().is_err() {
                return Ok(());
            }
            last_io = Instant::now();
            sent += 1;
            if let Some(max_ev) = limit {
                if sent >= max_ev {
                    return Ok(());
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use db_core::{MemoryStorageIo, MockClock};

    use super::*;
    use crate::auth::ScopedKey;
    use crate::contract::AgentContract;

    fn send_http<S: StorageIo + Clone, C: Clock + Clone>(
        svc: &Arc<Mutex<BloodyDbService<S, C>>>,
        raw: &str,
    ) -> String {
        let mut out = Vec::new();
        handle_http_stream(raw.as_bytes(), &mut out, svc).expect("handle http");
        String::from_utf8(out).expect("utf8 response")
    }

    fn send_http_cfg<S: StorageIo + Clone, C: Clock + Clone>(
        svc: &Arc<Mutex<BloodyDbService<S, C>>>,
        raw: &str,
        auth: &AuthConfig,
        limiter: &TenantRateLimiter,
        limits: ServerLimits,
    ) -> String {
        let mut out = Vec::new();
        handle_http_stream_with_config(raw.as_bytes(), &mut out, svc, auth, limiter, limits)
            .expect("handle http");
        String::from_utf8(out).expect("utf8 response")
    }

    #[test]
    fn refuses_browser_rebound_and_unauthenticated_requests() {
        let status = |raw: &str, auth: &AuthConfig| {
            let req = parse_request(raw.as_bytes()).unwrap().unwrap();
            authorize_request(&req, auth).err().map(|r| r.0)
        };
        let none = AuthConfig::none();
        let with_tok = AuthConfig::none().with_admin_token("s3cret");
        let local = "POST /v1/query HTTP/1.1\r\nHost: 127.0.0.1:7420\r\n\r\n";
        assert_eq!(status(local, &none), None);
        assert_eq!(
            status("GET /health HTTP/1.1\r\nHost: [::1]:80\r\n\r\n", &none),
            None
        );
        assert_eq!(
            status(
                "GET /v1/ws HTTP/1.1\r\nOrigin: http://a.example\r\n\r\n",
                &none
            ),
            Some(403)
        );
        assert_eq!(
            status(
                "GET /v1/contract HTTP/1.1\r\nHost: a.example\r\n\r\n",
                &none
            ),
            Some(403)
        );
        assert_eq!(status(local, &with_tok), Some(401));
        let bearer = "POST /v1/query HTTP/1.1\r\nAuthorization: Bearer s3cret\r\n\r\n";
        assert_eq!(status(bearer, &with_tok), None);
        let other = AuthConfig::none().with_admin_token("other!");
        assert_eq!(status(bearer, &other), Some(401));
        assert_eq!(status("GET /health HTTP/1.1\r\n\r\n", &with_tok), None);

        let oversized = format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(70_000));
        assert!(parse_request(oversized.as_bytes()).is_err());
    }

    #[test]
    fn http_server_handles_crud_hybrid_query_rls_flush_and_sse_cdc() {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(10_000));
        let mut contract = AgentContract::new(4);
        contract.allowed_tenants = vec![1, 2];

        let svc = Arc::new(Mutex::new(
            BloodyDbService::open(io, clock, PathBuf::from("/http_test"), 0, contract, 64)
                .expect("open service"),
        ));

        // 1. Health & contract
        let health = send_http(&svc, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(health.starts_with("HTTP/1.1 200 OK"));
        assert!(health.contains(r#"{"status":"ok"}"#));

        let contract_resp = send_http(&svc, "GET /v1/contract HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(contract_resp.contains("\"vector_dim\": 4"));

        // 2. Put record under tenant 1
        let put_body =
            r#"{"id":101,"text":"zero-copy mmap hybrid agent memory","vector":[1.0,0.0,0.0,0.0]}"#;
        let put_req = format!(
            "POST /v1/records HTTP/1.1\r\nHost: localhost\r\nX-Tenant-Id: 1\r\nX-Agent-Id: 7\r\nContent-Length: {}\r\n\r\n{put_body}",
            put_body.len()
        );
        let put_resp = send_http(&svc, &put_req);
        assert!(put_resp.starts_with("HTTP/1.1 200 OK"));
        assert!(put_resp.contains(r#""lsn":1"#));

        // 3. RLS blocks tenant 1 from forging a tenant 2 record
        let forged_body = r#"{"id":102,"tenant_id":2,"text":"forged"}"#;
        let forged_req = format!(
            "POST /v1/records HTTP/1.1\r\nHost: localhost\r\nX-Tenant-Id: 1\r\nContent-Length: {}\r\n\r\n{forged_body}",
            forged_body.len()
        );
        let forged_resp = send_http(&svc, &forged_req);
        assert!(forged_resp.starts_with("HTTP/1.1 403 Forbidden"));

        // 4. Hybrid query as tenant 1 returns hit 101; tenant 2 sees 0 hits
        let q_body = r#"{"text_query":"mmap hybrid","vector_query":[1.0,0.0,0.0,0.0],"top_k":5,"max_tokens":128}"#;
        let q1_req = format!(
            "POST /v1/query HTTP/1.1\r\nHost: localhost\r\nX-Tenant-Id: 1\r\nContent-Length: {}\r\n\r\n{q_body}",
            q_body.len()
        );
        let q1_resp = send_http(&svc, &q1_req);
        assert!(q1_resp.contains(r#""id":101"#));

        let q2_req = format!(
            "POST /v1/query HTTP/1.1\r\nHost: localhost\r\nX-Tenant-Id: 2\r\nContent-Length: {}\r\n\r\n{q_body}",
            q_body.len()
        );
        let q2_resp = send_http(&svc, &q2_req);
        assert!(q2_resp.contains(r#""hits":[]"#));

        // 5. SSE CDC stream replays LSN 1 for tenant 1 and unsubscribes cleanly on exit
        let sse = send_http(
            &svc,
            "GET /v1/cdc/stream?from_lsn=0&limit=1 HTTP/1.1\r\nHost: localhost\r\nX-Tenant-Id: 1\r\n\r\n",
        );
        assert!(sse.contains("Content-Type: text/event-stream"));
        assert!(sse.contains("event: cdc"));
        assert!(sse.contains(r#""record_id":101"#));
        assert_eq!(svc.lock().unwrap().subscriber_count(), 0);

        // 6. Flush memtable to immutable L0 segment 1
        let flush_resp = send_http(
            &svc,
            "POST /v1/flush HTTP/1.1\r\nHost: localhost\r\nX-Tenant-Id: 1\r\nContent-Length: 0\r\n\r\n",
        );
        assert!(flush_resp.contains(r#""flushed":true"#));
        assert!(flush_resp.contains(r#""record_count":1"#));

        // 7. Fork branch 1 (pins segment 1), write & flush L0 segment 2, then compact main
        let branch_resp = send_http(
            &svc,
            "POST /v1/branches HTTP/1.1\r\nHost: localhost\r\nX-Tenant-Id: 1\r\nContent-Length: 0\r\n\r\n",
        );
        assert!(branch_resp.contains(r#""branch_id":1"#));

        let put2_body = r#"{"id":101,"text":"updated v2 memory","vector":[0.9,0.1,0.0,0.0]}"#;
        let put2_req = format!(
            "POST /v1/records HTTP/1.1\r\nHost: localhost\r\nX-Tenant-Id: 1\r\nContent-Length: {}\r\n\r\n{put2_body}",
            put2_body.len()
        );
        assert!(send_http(&svc, &put2_req).starts_with("HTTP/1.1 200 OK"));
        assert!(send_http(
            &svc,
            "POST /v1/flush HTTP/1.1\r\nHost: localhost\r\nX-Tenant-Id: 1\r\nContent-Length: 0\r\n\r\n",
        )
        .contains(r#""segment_id":2"#));

        let compact_resp = send_http(
            &svc,
            "POST /v1/compact HTTP/1.1\r\nHost: localhost\r\nX-Tenant-Id: 1\r\nContent-Length: 0\r\n\r\n",
        );
        assert!(compact_resp.starts_with("HTTP/1.1 200 OK"));
        assert!(compact_resp.contains(r#""compacted":true"#));
        assert!(compact_resp.contains(r#""level":1"#));
        assert!(compact_resp.contains(r#""preserved_pinned_segment_ids":[1]"#));
        assert!(compact_resp.contains(r#""unlinked_segment_ids":[2]"#));

        // 8. Dropping main is forbidden; dropping branch 1 unlinks pinned segment 1
        let drop_main = send_http(
            &svc,
            "DELETE /v1/branches/0 HTTP/1.1\r\nHost: localhost\r\nX-Tenant-Id: 1\r\n\r\n",
        );
        assert!(drop_main.starts_with("HTTP/1.1 403 Forbidden"));

        let drop_child = send_http(
            &svc,
            "DELETE /v1/branches/1 HTTP/1.1\r\nHost: localhost\r\nX-Tenant-Id: 1\r\n\r\n",
        );
        assert!(drop_child.starts_with("HTTP/1.1 200 OK"));
        assert!(drop_child.contains(r#""unlinked_segment_ids":[1]"#));
    }

    #[test]
    fn scoped_keys_enforce_role_gating_branch_ownership_and_rate_limits() {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(30_000));
        let mut contract = AgentContract::new(4);
        contract.allowed_tenants = vec![1, 2];

        let svc = Arc::new(Mutex::new(
            BloodyDbService::open(io, clock, PathBuf::from("/auth_http"), 0, contract, 64)
                .expect("open service"),
        ));
        let auth = AuthConfig::none()
            .with_admin_token("adm-tok")
            .with_key(ScopedKey::agent("agt1-tok", 1, Some(10)))
            .with_key(ScopedKey::agent("agt2-tok", 2, Some(20)));
        let limiter = TenantRateLimiter::new(0);
        let limits = ServerLimits::default();

        // Agent 1 cannot flush or compact main branch
        let flush_agent = send_http_cfg(
            &svc,
            "POST /v1/flush HTTP/1.1\r\nAuthorization: Bearer agt1-tok\r\nContent-Length: 0\r\n\r\n",
            &auth,
            &limiter,
            limits,
        );
        assert!(flush_agent.starts_with("HTTP/1.1 403 Forbidden"));

        let compact_agent = send_http_cfg(
            &svc,
            "POST /v1/compact HTTP/1.1\r\nAuthorization: Bearer agt1-tok\r\nContent-Length: 0\r\n\r\n",
            &auth,
            &limiter,
            limits,
        );
        assert!(compact_agent.starts_with("HTTP/1.1 403 Forbidden"));

        // Agent 1 can write
        let rec1 = r#"{"id":1,"text":"first","vector":[1.0,0.0,0.0,0.0]}"#;
        let put1 = format!(
            "POST /v1/records HTTP/1.1\r\nAuthorization: Bearer agt1-tok\r\nContent-Length: {}\r\n\r\n{rec1}",
            rec1.len()
        );
        assert!(send_http_cfg(&svc, &put1, &auth, &limiter, limits).starts_with("HTTP/1.1 200 OK"));

        // Admin can flush main
        let flush_admin = send_http_cfg(
            &svc,
            "POST /v1/flush HTTP/1.1\r\nAuthorization: Bearer adm-tok\r\nContent-Length: 0\r\n\r\n",
            &auth,
            &limiter,
            limits,
        );
        assert!(flush_admin.starts_with("HTTP/1.1 200 OK"));

        // Agent 1 creates branch 1; agent 2 cannot drop it; agent 1 can
        let mk_branch = send_http_cfg(
            &svc,
            "POST /v1/branches HTTP/1.1\r\nAuthorization: Bearer agt1-tok\r\nContent-Length: 0\r\n\r\n",
            &auth,
            &limiter,
            limits,
        );
        assert!(mk_branch.contains(r#""branch_id":1"#));

        let drop_by_other = send_http_cfg(
            &svc,
            "DELETE /v1/branches/1 HTTP/1.1\r\nAuthorization: Bearer agt2-tok\r\n\r\n",
            &auth,
            &limiter,
            limits,
        );
        assert!(drop_by_other.starts_with("HTTP/1.1 403 Forbidden"));

        let drop_by_owner = send_http_cfg(
            &svc,
            "DELETE /v1/branches/1 HTTP/1.1\r\nAuthorization: Bearer agt1-tok\r\n\r\n",
            &auth,
            &limiter,
            limits,
        );
        assert!(drop_by_owner.starts_with("HTTP/1.1 200 OK"));

        // Per-tenant rate limiter returns 429 when exceeded
        let tight = TenantRateLimiter::new(1);
        let q = "GET /v1/contract HTTP/1.1\r\nAuthorization: Bearer agt1-tok\r\n\r\n";
        assert!(send_http_cfg(&svc, q, &auth, &tight, limits).starts_with("HTTP/1.1 200 OK"));
        assert!(send_http_cfg(&svc, q, &auth, &tight, limits)
            .starts_with("HTTP/1.1 429 Too Many Requests"));
    }

    #[test]
    fn http_server_handles_flight_ingest_grpc_and_websocket_cdc() {
        use crate::ws::{decode_ws_frame, WsOpcode};
        use std::io::Cursor;

        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(20_000));
        let contract = AgentContract::new(4);
        let svc = Arc::new(Mutex::new(
            BloodyDbService::open(io, clock, PathBuf::from("/proto_test"), 0, contract, 128)
                .expect("open service"),
        ));

        // 1. Flight bulk ingest
        let batch_body = r#"{"branch_id":0,"records":[{"id":1,"text":"flight batch alpha","vector":[1.0,0.0,0.0,0.0]},{"id":2,"text":"flight batch beta","vector":[0.0,1.0,0.0,0.0]}]}"#;
        let batch_req = format!(
            "POST /v1/flight/ingest HTTP/1.1\r\nHost: localhost\r\nX-Tenant-Id: 1\r\nContent-Length: {}\r\n\r\n{batch_body}",
            batch_body.len()
        );
        let batch_resp = send_http(&svc, &batch_req);
        assert!(batch_resp.starts_with("HTTP/1.1 200 OK"));
        assert!(batch_resp.contains(r#""ingested":2"#));

        // 2. gRPC length-prefixed Put & Query
        let grpc_put_payload = encode_grpc_frame(
            false,
            br#"{"id":3,"text":"grpc framed record gamma","vector":[0.5,0.5,0.0,0.0]}"#,
        );
        let mut grpc_put_req = format!(
            "POST /bloodydb.v1.BloodyDb/Put HTTP/1.1\r\nHost: localhost\r\nX-Tenant-Id: 1\r\nContent-Type: application/grpc+json\r\nContent-Length: {}\r\n\r\n",
            grpc_put_payload.len()
        )
        .into_bytes();
        grpc_put_req.extend_from_slice(&grpc_put_payload);
        let mut grpc_put_out = Vec::new();
        handle_http_stream(grpc_put_req.as_slice(), &mut grpc_put_out, &svc).unwrap();
        let hdr_end = grpc_put_out
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .unwrap();
        let hdr = std::str::from_utf8(&grpc_put_out[..hdr_end]).unwrap();
        assert!(hdr.contains("Grpc-Status: 0"));
        let (_, put_json) = decode_grpc_frame(&grpc_put_out[hdr_end + 4..]).unwrap();
        assert!(std::str::from_utf8(put_json)
            .unwrap()
            .contains(r#""lsn":3"#));

        let grpc_q_payload = encode_grpc_frame(false, br#"{"text_query":"gamma","top_k":3}"#);
        let mut grpc_q_req = format!(
            "POST /bloodydb.v1.BloodyDb/Query HTTP/1.1\r\nHost: localhost\r\nX-Tenant-Id: 1\r\nContent-Length: {}\r\n\r\n",
            grpc_q_payload.len()
        )
        .into_bytes();
        grpc_q_req.extend_from_slice(&grpc_q_payload);
        let mut grpc_q_out = Vec::new();
        handle_http_stream(grpc_q_req.as_slice(), &mut grpc_q_out, &svc).unwrap();
        let q_hdr_end = grpc_q_out
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .unwrap();
        let (_, q_json) = decode_grpc_frame(&grpc_q_out[q_hdr_end + 4..]).unwrap();
        assert!(std::str::from_utf8(q_json).unwrap().contains(r#""id":3"#));

        // 3. RFC 6455 WebSocket CDC stream
        let ws_req = "GET /v1/ws?from_lsn=0&limit=2 HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nX-Tenant-Id: 1\r\n\r\n";
        let mut ws_out = Vec::new();
        handle_http_stream(ws_req.as_bytes(), &mut ws_out, &svc).unwrap();
        let ws_hdr_end = ws_out.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let ws_hdr = std::str::from_utf8(&ws_out[..ws_hdr_end]).unwrap();
        assert!(ws_hdr.starts_with("HTTP/1.1 101 Switching Protocols"));
        assert!(ws_hdr.contains("Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo="));

        let mut cursor = Cursor::new(&ws_out[ws_hdr_end + 4..]);
        let f1 = decode_ws_frame(&mut cursor).unwrap();
        assert_eq!(f1.opcode, WsOpcode::Text);
        assert!(std::str::from_utf8(&f1.payload)
            .unwrap()
            .contains(r#""record_id":1"#));
        let f2 = decode_ws_frame(&mut cursor).unwrap();
        assert_eq!(f2.opcode, WsOpcode::Text);
        assert!(std::str::from_utf8(&f2.payload)
            .unwrap()
            .contains(r#""record_id":2"#));
        let close = decode_ws_frame(&mut cursor).unwrap();
        assert_eq!(close.opcode, WsOpcode::Close);
        assert_eq!(svc.lock().unwrap().subscriber_count(), 0);
    }
}
