//! Machine-readable `contract.json` schema and Row-Level Security (RLS) enforcement.

use db_core::{BranchId, MAIN_BRANCH_ID};
use db_query::HybridQuery;
use db_realtime::SubscriptionFilter;

/// Caller identity attached to every read, write, or subscription request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestContext {
    pub tenant_id: u32,
    pub agent_id: u32,
    pub admin_override: bool,
}

/// Authoritative schema, branch safety, and RLS contract published to AI agents (`contract.json`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentContract {
    pub schema_version: u32,
    pub vector_dim: usize,
    pub default_branch_id: BranchId,
    pub protected_branches: Vec<BranchId>,
    /// Non-empty list restricts access strictly to listed tenants; empty allows any tenant ID.
    pub allowed_tenants: Vec<u32>,
    pub max_tokens_default: usize,
    pub allow_destructive_by_default: bool,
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
        let protected = self
            .protected_branches
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let tenants = self
            .allowed_tenants
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            concat!(
                "{{\n",
                "  \"schema_version\": {},\n",
                "  \"vector_dim\": {},\n",
                "  \"default_branch_id\": {},\n",
                "  \"protected_branches\": [{}],\n",
                "  \"allowed_tenants\": [{}],\n",
                "  \"max_tokens_default\": {},\n",
                "  \"allow_destructive_by_default\": {},\n",
                "  \"endpoints\": [\n",
                "    \"GET /health\",\n",
                "    \"GET /v1/contract\",\n",
                "    \"POST /v1/records\",\n",
                "    \"DELETE /v1/records/{{id}}\",\n",
                "    \"POST /v1/query\",\n",
                "    \"POST /v1/branches\",\n",
                "    \"DELETE /v1/branches/{{id}}\",\n",
                "    \"POST /v1/flush\",\n",
                "    \"POST /v1/compact\",\n",
                "    \"GET /v1/cdc/stream\"\n",
                "  ]\n",
                "}}"
            ),
            self.schema_version,
            self.vector_dim,
            self.default_branch_id,
            protected,
            tenants,
            self.max_tokens_default,
            self.allow_destructive_by_default,
        )
    }
}
