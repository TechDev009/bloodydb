//! Unified AgenticDB service facade combining storage, hybrid query, CDC pub/sub, and RLS.

use std::path::PathBuf;

use db_core::{
    branch_flags, BranchId, BranchPolicy, Clock, CompactionReport, DbError, Record, Result,
    SegmentRef, StorageIo, MAIN_BRANCH_ID,
};
use db_query::{HybridCollection, HybridQuery, HybridQueryResponse};
use db_realtime::{PollBatch, SubscriptionBroker, SubscriptionFilter, SubscriptionId};

use crate::contract::{AgentContract, RequestContext};

/// Automatic memtable flush and L0 -> L1 compaction thresholds for `AgenticDbService`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AutoMaintenanceConfig {
    /// Flush active memtable when `approx_bytes >= memtable_flush_bytes` (`0` disables auto-flush).
    pub memtable_flush_bytes: usize,
    /// Trigger `compact_l0_to_l1` when L0 segment count reaches `l0_compaction_trigger` (`< 2` disables).
    pub l0_compaction_trigger: usize,
}

impl Default for AutoMaintenanceConfig {
    fn default() -> Self {
        Self {
            memtable_flush_bytes: 16 * 1024 * 1024,
            l0_compaction_trigger: 4,
        }
    }
}

/// Single-shard AgenticDB service combining durable MVCC storage, 5-stage hybrid search,
/// WAL-coupled CDC subscriptions, and `contract.json` RLS enforcement.
pub struct AgenticDbService<S: StorageIo + Clone, C: Clock> {
    collection: HybridCollection<S, C>,
    broker: SubscriptionBroker,
    contract: AgentContract,
    clock: C,
    auto_maintenance: AutoMaintenanceConfig,
}

impl<S: StorageIo + Clone, C: Clock + Clone> AgenticDbService<S, C> {
    pub fn open(
        io: S,
        clock: C,
        root: PathBuf,
        shard_id: u16,
        contract: AgentContract,
        cdc_ring_capacity: usize,
    ) -> Result<Self> {
        let mut flags = 0u32;
        if contract.protected_branches.contains(&MAIN_BRANCH_ID) {
            flags |= branch_flags::PROTECTED_PROD;
        }
        if contract.allow_destructive_by_default {
            flags |= branch_flags::ALLOW_DESTRUCTIVE;
        }
        let main_policy = BranchPolicy {
            branch_id: MAIN_BRANCH_ID,
            parent_branch_id: MAIN_BRANCH_ID,
            fork_lsn: 0,
            created_at_ns: clock.now_ns(),
            expires_at_ns: 0,
            tombstone_retention_ns: 86_400_000_000_000,
            flags,
        };
        let collection = HybridCollection::open(
            io,
            clock.clone(),
            root,
            shard_id,
            main_policy,
            contract.vector_dim,
        )?;
        Ok(Self {
            collection,
            broker: SubscriptionBroker::new(cdc_ring_capacity),
            contract,
            clock,
            auto_maintenance: AutoMaintenanceConfig::default(),
        })
    }

    /// Overrides automatic memtable flush and L0 -> L1 compaction thresholds.
    pub const fn with_auto_maintenance(mut self, cfg: AutoMaintenanceConfig) -> Self {
        self.auto_maintenance = cfg;
        self
    }

    /// Returns the number of active immutable segments on `branch_id`.
    pub fn segment_count(&self, branch_id: BranchId) -> Result<usize> {
        Ok(self.collection.shard().segments(branch_id)?.len())
    }

    /// Returns the number of active memtable versions hydrated in heap indexes.
    pub fn heap_indexed_count(&self) -> usize {
        self.collection.heap_indexed_count()
    }

    pub fn contract(&self) -> &AgentContract {
        &self.contract
    }

    pub fn contract_json(&self) -> String {
        self.contract.to_json()
    }

    // Record ids are shard-global, so overwriting or deleting by id can cross tenants.
    // Returns the current owner, or the caller's tenant when the id is free.
    fn authorize_owner(
        &self,
        ctx: &RequestContext,
        branch_id: BranchId,
        record_id: u64,
    ) -> Result<u32> {
        match self
            .collection
            .shard()
            .get_owned(branch_id, record_id, None)?
        {
            Some(existing) if existing.tenant_id != ctx.tenant_id && !ctx.admin_override => {
                Err(DbError::Codec(format!(
                    "RLS violation: tenant {} cannot modify record {record_id}",
                    ctx.tenant_id
                )))
            }
            Some(existing) => Ok(existing.tenant_id),
            None => Ok(ctx.tenant_id),
        }
    }

    fn validate_dim(&self, record: &Record) -> Result<()> {
        let want = self.contract.vector_dim;
        match &record.vector {
            Some(v) if want > 0 && v.len() != want => Err(DbError::Codec(format!(
                "vector has {} dimensions, contract requires {want}",
                v.len()
            ))),
            _ => Ok(()),
        }
    }

    /// Durably inserts `record` on `branch_id` under RLS and emits a WAL-coupled CDC event.
    pub fn put(
        &mut self,
        ctx: &RequestContext,
        branch_id: BranchId,
        mut record: Record,
    ) -> Result<u64> {
        self.contract.validate_tenant(ctx).map_err(DbError::Codec)?;
        if record.tenant_id != ctx.tenant_id && !ctx.admin_override {
            return Err(DbError::Codec(format!(
                "RLS violation: tenant {} cannot write record for tenant {}",
                ctx.tenant_id, record.tenant_id
            )));
        }
        self.authorize_owner(ctx, branch_id, record.id)?;
        self.validate_dim(&record)?;
        let ts_ns = self.clock.now_ns();
        let lsn = self.collection.put(branch_id, record.clone())?;
        record.lsn = lsn;
        self.broker.publish_put(branch_id, ts_ns, &record);
        self.maybe_run_maintenance(branch_id)?;
        Ok(lsn)
    }

    /// Durably inserts a Flight-style batch of `records` on `branch_id` under RLS.
    pub fn put_batch(
        &mut self,
        ctx: &RequestContext,
        branch_id: BranchId,
        records: Vec<Record>,
    ) -> Result<Vec<u64>> {
        self.contract.validate_tenant(ctx).map_err(DbError::Codec)?;
        if !ctx.admin_override {
            for rec in &records {
                if rec.tenant_id != ctx.tenant_id {
                    return Err(DbError::Codec(format!(
                        "RLS violation: tenant {} cannot write record {} for tenant {}",
                        ctx.tenant_id, rec.id, rec.tenant_id
                    )));
                }
            }
        }
        // Check the whole batch before the first write so a rejection leaves nothing behind.
        for rec in &records {
            self.authorize_owner(ctx, branch_id, rec.id)?;
            self.validate_dim(rec)?;
        }
        let mut lsns = Vec::with_capacity(records.len());
        let ts_ns = self.clock.now_ns();
        for mut rec in records {
            let lsn = self.collection.put(branch_id, rec.clone())?;
            rec.lsn = lsn;
            self.broker.publish_put(branch_id, ts_ns, &rec);
            lsns.push(lsn);
        }
        self.maybe_run_maintenance(branch_id)?;
        Ok(lsns)
    }

    fn maybe_run_maintenance(&mut self, branch_id: BranchId) -> Result<()> {
        let cfg = self.auto_maintenance;
        if cfg.memtable_flush_bytes > 0
            && self.collection.shard().memtable_approx_bytes(branch_id)? >= cfg.memtable_flush_bytes
        {
            self.collection.shard_mut().flush_memtable(branch_id)?;
        }
        if cfg.l0_compaction_trigger >= 2
            && self.collection.shard().l0_segment_count(branch_id)? >= cfg.l0_compaction_trigger
        {
            self.collection.shard_mut().compact_l0_to_l1(branch_id)?;
        }
        Ok(())
    }

    /// Durably writes an MVCC delete tombstone and publishes a CDC delete event.
    pub fn delete(
        &mut self,
        ctx: &RequestContext,
        branch_id: BranchId,
        record_id: u64,
        session_id: u64,
    ) -> Result<u64> {
        self.contract.validate_tenant(ctx).map_err(DbError::Codec)?;
        let owner = self.authorize_owner(ctx, branch_id, record_id)?;
        let ts_ns = self.clock.now_ns();
        let lsn = self.collection.shard_mut().delete(branch_id, record_id)?;
        self.broker.publish_delete(
            branch_id,
            lsn,
            ts_ns,
            record_id,
            owner,
            ctx.agent_id,
            session_id,
        );
        Ok(lsn)
    }

    /// Executes a tenant-isolated 5-stage hybrid query.
    pub fn query(
        &self,
        ctx: &RequestContext,
        mut query: HybridQuery,
    ) -> Result<HybridQueryResponse> {
        self.contract
            .enforce_query_rls(ctx, &mut query)
            .map_err(DbError::Codec)?;
        self.collection.query(&query)
    }

    /// Creates an instant O(1) zero-copy MVCC branch.
    pub fn create_branch(
        &mut self,
        parent_branch_id: BranchId,
        expires_at_ns: u64,
        protected_prod: bool,
    ) -> Result<BranchId> {
        self.collection
            .shard_mut()
            .create_branch(parent_branch_id, expires_at_ns, protected_prod)
    }

    /// Drops a non-`main` child branch and runs branch-aware union GC.
    pub fn drop_branch(&mut self, branch_id: BranchId) -> Result<Vec<u64>> {
        self.collection.shard_mut().drop_branch(branch_id)
    }

    /// Flushes `branch_id`'s active memtable into an immutable Segment Bundle.
    pub fn flush(&mut self, branch_id: BranchId) -> Result<Option<SegmentRef>> {
        self.collection.shard_mut().flush_memtable(branch_id)
    }

    /// Compacts L0 segments on `branch_id` into an L1 Segment Bundle with branch-aware union GC.
    pub fn compact(&mut self, branch_id: BranchId) -> Result<Option<CompactionReport>> {
        self.collection.shard_mut().compact_l0_to_l1(branch_id)
    }

    /// Registers a tenant-isolated resumable CDC subscription.
    pub fn subscribe(
        &mut self,
        ctx: &RequestContext,
        mut filter: SubscriptionFilter,
        from_lsn: u64,
    ) -> Result<SubscriptionId> {
        self.contract
            .enforce_subscription_rls(ctx, &mut filter)
            .map_err(DbError::Codec)?;
        Ok(self.broker.subscribe(filter, from_lsn))
    }

    pub fn poll_subscription(
        &mut self,
        sub_id: SubscriptionId,
        max_events: usize,
    ) -> Option<PollBatch> {
        self.broker.poll(sub_id, max_events)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use db_core::{AttrVal, MemoryStorageIo, MockClock};

    use super::*;

    fn sample_rec(id: u64, tenant_id: u32, text: &str, vec: Vec<f32>) -> Record {
        let mut rec = Record {
            id,
            lsn: 0,
            tenant_id,
            agent_id: 1,
            session_id: 10,
            created_at_ns: 1_000,
            expires_at_ns: 0,
            importance: 1.0,
            attrs: Default::default(),
            text: Some(text.to_string()),
            vector: Some(vec),
            edges: Default::default(),
            blob_ref: None,
        };
        rec.attrs.push((1, AttrVal::Str("fact".into())));
        rec
    }

    #[test]
    fn service_enforces_rls_and_couples_writes_to_hybrid_query_and_cdc() {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(1_000));
        let mut contract = AgentContract::new(4);
        contract.allowed_tenants = vec![1, 2];

        let mut svc =
            AgenticDbService::open(io, clock, PathBuf::from("/svc"), 0, contract, 64).unwrap();
        assert!(svc.contract_json().contains("\"vector_dim\": 4"));

        let t1 = RequestContext {
            tenant_id: 1,
            agent_id: 10,
            admin_override: false,
        };
        let t2 = RequestContext {
            tenant_id: 2,
            agent_id: 20,
            admin_override: false,
        };

        let sub_t1 = svc
            .subscribe(&t1, SubscriptionFilter::default(), 0)
            .unwrap();

        // Tenant 1 cannot write a record stamped with tenant 2.
        assert!(svc
            .put(
                &t1,
                MAIN_BRANCH_ID,
                sample_rec(1, 2, "forged", vec![1.0, 0.0, 0.0, 0.0])
            )
            .is_err());

        svc.put(
            &t1,
            MAIN_BRANCH_ID,
            sample_rec(1, 1, "tenant one secret memory", vec![1.0, 0.0, 0.0, 0.0]),
        )
        .unwrap();
        svc.put(
            &t2,
            MAIN_BRANCH_ID,
            sample_rec(2, 2, "tenant two memory", vec![1.0, 0.0, 0.0, 0.0]),
        )
        .unwrap();

        // Tenant 2 querying without explicit tenant_id is auto-pinned to tenant 2 only.
        let mut q = HybridQuery::new(MAIN_BRANCH_ID, 5);
        q.text_query = Some("memory".into());
        let resp = svc.query(&t2, q).unwrap();
        assert_eq!(resp.hits.len(), 1);
        assert_eq!(resp.hits[0].record.id, 2);

        // Tenant 1's CDC subscription receives only tenant 1's write.
        let batch = svc.poll_subscription(sub_t1, 10).unwrap();
        assert_eq!(batch.events.len(), 1);
        assert_eq!(batch.events[0].record_id, 1);

        // Flush succeeds and persists a segment.
        let seg = svc.flush(MAIN_BRANCH_ID).unwrap().expect("segment flushed");
        assert_eq!(seg.record_count, 2);
    }

    #[test]
    fn record_ids_cannot_be_overwritten_or_deleted_across_tenants() {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(1_000));
        let mut svc = AgenticDbService::open(
            io,
            clock,
            PathBuf::from("/owner"),
            0,
            AgentContract::new(4),
            64,
        )
        .unwrap();
        let [t1, t2] = [1, 2].map(|tenant_id| RequestContext {
            tenant_id,
            agent_id: 1,
            admin_override: false,
        });
        let unit = vec![1.0, 0.0, 0.0, 0.0];
        let mine = |t: u32| sample_rec(1, t, "owned", unit.clone());

        svc.put(&t1, MAIN_BRANCH_ID, mine(1)).unwrap();
        // Ownership must hold both in the memtable and once flushed to a segment.
        for _ in 0..2 {
            assert!(svc.put(&t2, MAIN_BRANCH_ID, mine(2)).is_err());
            assert!(svc.put_batch(&t2, MAIN_BRANCH_ID, vec![mine(2)]).is_err());
            assert!(svc.delete(&t2, MAIN_BRANCH_ID, 1, 0).is_err());
            svc.flush(MAIN_BRANCH_ID).unwrap();
        }

        // Once the owner deletes it, the id is free again, even across segments.
        svc.delete(&t1, MAIN_BRANCH_ID, 1, 0).unwrap();
        svc.flush(MAIN_BRANCH_ID).unwrap();
        svc.put(&t2, MAIN_BRANCH_ID, mine(2)).unwrap();

        let short = sample_rec(2, 2, "bad dim", vec![1.0]);
        assert!(svc.put(&t2, MAIN_BRANCH_ID, short).is_err());
    }

    #[test]
    fn auto_maintenance_flushes_memtable_and_compacts_l0_to_l1() {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(1_000));
        let mut svc = AgenticDbService::open(
            io,
            clock,
            PathBuf::from("/auto_maint"),
            0,
            AgentContract::new(4),
            64,
        )
        .unwrap()
        .with_auto_maintenance(AutoMaintenanceConfig {
            memtable_flush_bytes: 200,
            l0_compaction_trigger: 2,
        });
        let ctx = RequestContext {
            tenant_id: 1,
            agent_id: 1,
            admin_override: false,
        };

        // Each record is ~150 bytes; 4 puts trigger 2 L0 flushes -> automatic L0 -> L1 compaction.
        for id in 1..=4 {
            svc.put(
                &ctx,
                MAIN_BRANCH_ID,
                sample_rec(
                    id,
                    1,
                    &format!("auto compacted record {id}"),
                    vec![1.0, 0.0, 0.0, 0.0],
                ),
            )
            .unwrap();
        }

        // After auto-compaction, only 1 compacted L1 segment remains active.
        assert_eq!(svc.segment_count(MAIN_BRANCH_ID).unwrap(), 1);
        let mut q = HybridQuery::new(MAIN_BRANCH_ID, 10);
        q.text_query = Some("auto compacted".into());
        let resp = svc.query(&ctx, q).unwrap();
        assert_eq!(resp.hits.len(), 4);
    }
}
