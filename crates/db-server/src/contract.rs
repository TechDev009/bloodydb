//! Machine-readable `contract.json` schema, Row-Level Security (RLS) enforcement,
//! and precheck/execute/postcheck contract migration plans.

use db_core::{BranchId, MAIN_BRANCH_ID};
use db_query::HybridQuery;
use db_realtime::SubscriptionFilter;
use serde::{Deserialize, Serialize};

/// Caller identity attached to every read, write, or subscription request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestContext {
    pub tenant_id: u32,
    pub agent_id: u32,
    pub admin_override: bool,
}

/// Indexed attribute definition declared in `contract.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexedAttributeSpec {
    pub key_id: u32,
    pub name: String,
    pub value_type: String,
    pub roaring_indexed: bool,
}

/// Declarative Row-Level Security rule published in `contract.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RlsRule {
    pub name: String,
    pub scope: String,
    pub predicate: String,
    pub allow_admin_override: bool,
}

/// Authoritative schema, branch safety, and RLS contract published to AI agents (`contract.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentContract {
    pub schema_version: u32,
    pub vector_dim: usize,
    pub default_branch_id: BranchId,
    pub protected_branches: Vec<BranchId>,
    /// Non-empty list restricts access strictly to listed tenants; empty allows any tenant ID.
    pub allowed_tenants: Vec<u32>,
    pub max_tokens_default: usize,
    pub allow_destructive_by_default: bool,
    pub indexed_attributes: Vec<IndexedAttributeSpec>,
    pub rls_rules: Vec<RlsRule>,
}

/// A compiled `precheck -> execute -> postcheck` migration plan for a contract change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractPlan {
    pub precheck: Vec<String>,
    pub execute: Vec<String>,
    pub postcheck: Vec<String>,
    pub destructive: bool,
    pub blocked_reason: Option<String>,
}

impl AgentContract {
    pub fn new(vector_dim: usize) -> Self {
        Self {
            schema_version: 1,
            vector_dim,
            default_branch_id: MAIN_BRANCH_ID,
            protected_branches: vec![MAIN_BRANCH_ID],
            allowed_tenants: Vec::new(),
            max_tokens_default: 2_048,
            allow_destructive_by_default: false,
            indexed_attributes: vec![
                IndexedAttributeSpec {
                    key_id: 1,
                    name: "kind".to_string(),
                    value_type: "string".to_string(),
                    roaring_indexed: true,
                },
                IndexedAttributeSpec {
                    key_id: 2,
                    name: "tag".to_string(),
                    value_type: "string".to_string(),
                    roaring_indexed: true,
                },
            ],
            rls_rules: vec![
                RlsRule {
                    name: "tenant_isolation".to_string(),
                    scope: "read,write,delete,cdc".to_string(),
                    predicate: "record.tenant_id == ctx.tenant_id".to_string(),
                    allow_admin_override: true,
                },
                RlsRule {
                    name: "branch_ownership".to_string(),
                    scope: "branch_drop,flush,compact".to_string(),
                    predicate: "branch.owner_tenant == ctx.tenant_id || ctx.is_admin".to_string(),
                    allow_admin_override: true,
                },
            ],
        }
    }

    /// Compiles an idempotent `precheck -> execute -> postcheck` plan transitioning `self` to `target`.
    /// Destructive changes (changing `vector_dim`, dropping an indexed attribute, or unprotecting
    /// `main`) are blocked unless `allow_destructive` is explicitly set.
    #[must_use]
    pub fn plan_change(&self, target: &Self, allow_destructive: bool) -> ContractPlan {
        let mut precheck = vec![
            format!("verify schema_version >= {}", self.schema_version),
            format!(
                "verify vector_dim compatibility ({} -> {})",
                self.vector_dim, target.vector_dim
            ),
        ];
        let mut execute = Vec::new();
        let mut postcheck = vec!["verify contract.json round-trip and RLS invariants".to_string()];
        let mut destructive = false;
        let mut reasons = Vec::new();

        if self.vector_dim != target.vector_dim {
            destructive = true;
            reasons.push(format!(
                "changing vector_dim ({} -> {}) invalidates existing vec.idx segments",
                self.vector_dim, target.vector_dim
            ));
            execute.push(format!(
                "rebuild vector indexes for vector_dim={}",
                target.vector_dim
            ));
        }

        for old_attr in &self.indexed_attributes {
            if !target
                .indexed_attributes
                .iter()
                .any(|a| a.key_id == old_attr.key_id)
            {
                destructive = true;
                reasons.push(format!(
                    "dropping indexed attribute key_id={} ({})",
                    old_attr.key_id, old_attr.name
                ));
                execute.push(format!("drop indexed attribute {}", old_attr.name));
            }
        }
        for new_attr in &target.indexed_attributes {
            if !self
                .indexed_attributes
                .iter()
                .any(|a| a.key_id == new_attr.key_id)
            {
                precheck.push(format!(
                    "verify key_id={} ({}) has no conflicting type",
                    new_attr.key_id, new_attr.name
                ));
                execute.push(format!("add indexed attribute {}", new_attr.name));
                postcheck.push(format!(
                    "confirm roaring index populated for {}",
                    new_attr.name
                ));
            }
        }

        for &branch in &self.protected_branches {
            if !target.protected_branches.contains(&branch) {
                destructive = true;
                reasons.push(format!("removing protection from branch {branch}"));
                execute.push(format!("unprotect branch {branch}"));
            }
        }

        if self.rls_rules != target.rls_rules {
            execute.push("update RLS policy rules".to_string());
            postcheck.push("re-verify tenant isolation across active subscriptions".to_string());
        }
        if execute.is_empty() {
            execute.push("no-op: contract already matches target".to_string());
        }

        let blocked_reason = if destructive && !allow_destructive {
            Some(reasons.join("; "))
        } else {
            None
        };

        ContractPlan {
            precheck,
            execute,
            postcheck,
            destructive,
            blocked_reason,
        }
    }

    pub fn validate_tenant(&self, ctx: &RequestContext) -> Result<(), String> {
        if !self.allowed_tenants.is_empty() && !self.allowed_tenants.contains(&ctx.tenant_id) {
            return Err(format!(
                "tenant {} is not permitted by contract",
                ctx.tenant_id
            ));
        }
        Ok(())
    }

    /// Pins `query.filter.tenant_id` to `ctx.tenant_id` so agents cannot cross tenant boundaries.
    pub fn enforce_query_rls(
        &self,
        ctx: &RequestContext,
        query: &mut HybridQuery,
    ) -> Result<(), String> {
        self.validate_tenant(ctx)?;
        if let Some(requested) = query.filter.tenant_id {
            if requested != ctx.tenant_id && !ctx.admin_override {
                return Err(format!(
                    "RLS violation: tenant {} cannot query tenant {}",
                    ctx.tenant_id, requested
                ));
            }
        }
        query.filter.tenant_id = Some(ctx.tenant_id);
        if query.max_tokens.is_none() {
            query.max_tokens = Some(self.max_tokens_default);
        }
        Ok(())
    }

    /// Pins `filter.tenant_id` to `ctx.tenant_id` for live CDC subscriptions.
    pub fn enforce_subscription_rls(
        &self,
        ctx: &RequestContext,
        filter: &mut SubscriptionFilter,
    ) -> Result<(), String> {
        self.validate_tenant(ctx)?;
        if let Some(requested) = filter.tenant_id {
            if requested != ctx.tenant_id && !ctx.admin_override {
                return Err(format!(
                    "RLS violation: tenant {} cannot subscribe to tenant {}",
                    ctx.tenant_id, requested
                ));
            }
        }
        filter.tenant_id = Some(ctx.tenant_id);
        Ok(())
    }

    /// Serializes this contract to deterministic, human- and agent-readable `contract.json`.
    pub fn to_json(&self) -> String {
        let payload = serde_json::json!({
            "schema_version": self.schema_version,
            "vector_dim": self.vector_dim,
            "default_branch_id": self.default_branch_id,
            "protected_branches": self.protected_branches,
            "allowed_tenants": self.allowed_tenants,
            "max_tokens_default": self.max_tokens_default,
            "allow_destructive_by_default": self.allow_destructive_by_default,
            "indexed_attributes": self.indexed_attributes,
            "rls_rules": self.rls_rules,
            "endpoints": [
                "GET /health",
                "GET /v1/contract",
                "POST /v1/records",
                "POST /v1/flight/ingest",
                "DELETE /v1/records/{id}",
                "POST /v1/query",
                "POST /v1/branches",
                "DELETE /v1/branches/{id}",
                "POST /v1/flush",
                "POST /v1/compact",
                "GET /v1/cdc/stream",
                "GET /v1/ws",
                "POST /bloodydb.v1.BloodyDb/Put",
                "POST /bloodydb.v1.BloodyDb/Query"
            ]
        });
        serde_json::to_string_pretty(&payload).expect("contract json serialization")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contract_plan_blocks_destructive_changes_on_protected_contract() {
        let base = AgentContract::new(128);
        let mut additive = base.clone();
        additive.indexed_attributes.push(IndexedAttributeSpec {
            key_id: 3,
            name: "topic".into(),
            value_type: "string".into(),
            roaring_indexed: true,
        });
        let add_plan = base.plan_change(&additive, false);
        assert!(!add_plan.destructive);
        assert!(add_plan.blocked_reason.is_none());

        let mut breaking = base.clone();
        breaking.vector_dim = 256;
        breaking.protected_branches.clear();
        let blocked = base.plan_change(&breaking, false);
        assert!(blocked.destructive);
        assert!(blocked.blocked_reason.is_some());

        let allowed = base.plan_change(&breaking, true);
        assert!(allowed.destructive);
        assert!(allowed.blocked_reason.is_none());
    }
}
