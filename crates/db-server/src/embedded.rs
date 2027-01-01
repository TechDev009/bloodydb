//! High-level embedded Rust API (`AgentDb`) for in-process AI agent memory storage.

use std::path::PathBuf;

use db_core::{
    BranchId, CompactionReport, OsStorageIo, Record, Result, SegmentRef, SystemClock,
    MAIN_BRANCH_ID,
};
use db_query::{HybridQuery, HybridQueryResponse};
use db_realtime::{PollBatch, SubscriptionFilter, SubscriptionId};

use crate::contract::{AgentContract, RequestContext};
use crate::service::{AutoMaintenanceConfig, BloodyDbService};

/// Configuration for opening an embedded [`AgentDb`] instance.
#[derive(Debug, Clone)]
pub struct OpenOptions {
    pub vector_dim: usize,
    pub cdc_ring_capacity: usize,
    pub auto_maintenance: AutoMaintenanceConfig,
    pub contract: Option<AgentContract>,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            vector_dim: 0,
            cdc_ring_capacity: 1024,
            auto_maintenance: AutoMaintenanceConfig::default(),
            contract: None,
        }
    }
}

/// Options for creating a zero-copy MVCC branch via [`AgentDb::create_branch`].
#[derive(Debug, Clone, Copy, Default)]
pub struct BranchOptions {
    pub parent_branch_id: BranchId,
    pub expires_at_ns: u64,
    pub protected_prod: bool,
}

/// Ergonomic embedded Rust facade over [`BloodyDbService`] using `OsStorageIo` and `SystemClock`.
pub struct AgentDb {
    service: BloodyDbService<OsStorageIo, SystemClock>,
}

impl AgentDb {
    /// Opens or creates an embedded BloodyDB database at `root`.
    pub fn open(root: impl Into<PathBuf>, opts: OpenOptions) -> Result<Self> {
        let contract = opts
            .contract
            .unwrap_or_else(|| AgentContract::new(opts.vector_dim));
        let service = BloodyDbService::open(
            OsStorageIo,
            SystemClock,
            root.into(),
            0,
            contract,
            opts.cdc_ring_capacity,
        )?
        .with_auto_maintenance(opts.auto_maintenance);
        Ok(Self { service })
    }

    pub fn contract(&self) -> &AgentContract {
        self.service.contract()
    }

    pub fn contract_json(&self) -> String {
        self.service.contract_json()
    }

    pub fn put(
        &mut self,
        ctx: &RequestContext,
        branch_id: BranchId,
        record: Record,
    ) -> Result<u64> {
        self.service.put(ctx, branch_id, record)
    }

    pub fn put_batch(
        &mut self,
        ctx: &RequestContext,
        branch_id: BranchId,
        records: Vec<Record>,
    ) -> Result<Vec<u64>> {
        self.service.put_batch(ctx, branch_id, records)
    }

    pub fn delete(
        &mut self,
        ctx: &RequestContext,
        branch_id: BranchId,
        record_id: u64,
        session_id: u64,
    ) -> Result<u64> {
        self.service.delete(ctx, branch_id, record_id, session_id)
    }

    pub fn query(&self, ctx: &RequestContext, query: HybridQuery) -> Result<HybridQueryResponse> {
        self.service.query(ctx, query)
    }

    pub fn create_branch(&mut self, ctx: &RequestContext, opts: BranchOptions) -> Result<BranchId> {
        self.service.create_branch(
            ctx,
            opts.parent_branch_id,
            opts.expires_at_ns,
            opts.protected_prod,
        )
    }

    pub fn drop_branch(&mut self, ctx: &RequestContext, branch_id: BranchId) -> Result<Vec<u64>> {
        self.service.drop_branch(ctx, branch_id)
    }

    pub fn flush(
        &mut self,
        ctx: &RequestContext,
        branch_id: BranchId,
    ) -> Result<Option<SegmentRef>> {
        self.service.flush(ctx, branch_id)
    }

    pub fn compact(
        &mut self,
        ctx: &RequestContext,
        branch_id: BranchId,
    ) -> Result<Option<CompactionReport>> {
        self.service.compact(ctx, branch_id)
    }

    pub fn subscribe(
        &mut self,
        ctx: &RequestContext,
        filter: SubscriptionFilter,
        from_lsn: u64,
    ) -> Result<SubscriptionId> {
        self.service.subscribe(ctx, filter, from_lsn)
    }

    pub fn poll_subscription(
        &mut self,
        sub_id: SubscriptionId,
        max_events: usize,
    ) -> Option<PollBatch> {
        self.service.poll_subscription(sub_id, max_events)
    }

    pub fn unsubscribe(&mut self, sub_id: SubscriptionId) -> bool {
        self.service.unsubscribe(sub_id)
    }

    pub fn main_branch_id(&self) -> BranchId {
        MAIN_BRANCH_ID
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn branch_ownership_survives_a_restart() {
        let dir = std::env::temp_dir().join(format!("bloodydb_owner_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let tenant = |tenant_id| RequestContext {
            tenant_id,
            agent_id: 1,
            admin_override: false,
        };
        let open = || {
            let opts = OpenOptions {
                vector_dim: 4,
                ..OpenOptions::default()
            };
            AgentDb::open(&dir, opts).unwrap()
        };

        let mut db = open();
        let branch = db
            .create_branch(&tenant(1), BranchOptions::default())
            .unwrap();
        drop(db);

        let mut db = open();
        assert!(db.drop_branch(&tenant(2), branch).is_err());
        db.drop_branch(&tenant(1), branch).unwrap();
        drop(db);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn embedded_agent_db_roundtrip_branch_and_query() {
        let dir =
            std::env::temp_dir().join(format!("bloodydb_embedded_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let ctx = RequestContext {
            tenant_id: 1,
            agent_id: 7,
            admin_override: false,
        };
        let mut db = AgentDb::open(
            &dir,
            OpenOptions {
                vector_dim: 4,
                ..OpenOptions::default()
            },
        )
        .unwrap();

        let rec = Record {
            id: 1,
            lsn: 0,
            tenant_id: 1,
            agent_id: 7,
            session_id: 1,
            created_at_ns: 1_000,
            expires_at_ns: 0,
            importance: 1.0,
            attrs: Default::default(),
            text: Some("embedded agent memory".into()),
            vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
            edges: Default::default(),
            blob_ref: None,
        };
        db.put(&ctx, db.main_branch_id(), rec).unwrap();

        let branch = db
            .create_branch(
                &ctx,
                BranchOptions {
                    parent_branch_id: MAIN_BRANCH_ID,
                    expires_at_ns: 0,
                    protected_prod: false,
                },
            )
            .unwrap();

        let mut q = HybridQuery::new(branch, 5);
        q.text_query = Some("embedded".into());
        let resp = db.query(&ctx, q).unwrap();
        assert_eq!(resp.hits.len(), 1);
        assert_eq!(resp.hits[0].record.id, 1);

        db.drop_branch(&ctx, branch).unwrap();
        drop(db);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
