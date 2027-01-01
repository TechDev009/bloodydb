//! Unified BloodyDB service facade combining storage, hybrid query, CDC pub/sub, and RLS.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use db_core::{
    branch_flags, BranchId, BranchPolicy, Clock, CompactionReport, DbError, Record, Result,
    SegmentRef, StorageIo, MAIN_BRANCH_ID,
};
use db_query::{HybridCollection, HybridQuery, HybridQueryResponse};
use db_realtime::{PollBatch, SubscriptionBroker, SubscriptionFilter, SubscriptionId};

use crate::contract::{AgentContract, RequestContext};

/// Automatic memtable flush and L0 -> L1 compaction thresholds for `BloodyDbService`.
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

/// One single-record write that may share a flush with others.
pub struct GroupedPut {
    pub ctx: RequestContext,
    pub branch_id: BranchId,
    pub record: Record,
}

/// Single-shard BloodyDB service combining durable MVCC storage, 5-stage hybrid search,
/// WAL-coupled CDC subscriptions, and `contract.json` RLS enforcement.
pub struct BloodyDbService<S: StorageIo + Clone, C: Clock> {
    collection: HybridCollection<S, C>,
    broker: SubscriptionBroker,
    contract: AgentContract,
    clock: C,
    auto_maintenance: AutoMaintenanceConfig,
    /// Tenant that created each branch, saved in `owners_path` so it survives a restart.
    branch_owners: HashMap<BranchId, u32>,
    owners_path: PathBuf,
    io: S,
}

/// Reads the `<branch_id> <tenant_id>` lines written by `save_owners`.
fn load_owners<S: StorageIo>(io: &S, path: &Path) -> Result<HashMap<BranchId, u32>> {
    if !io.exists(path) {
        return Ok(HashMap::new());
    }
    let bad = || DbError::Codec(format!("corrupt branch owner file {}", path.display()));
    String::from_utf8(io.read_all(path)?)
        .map_err(|_| bad())?
        .lines()
        .map(|line| {
            let (branch, tenant) = line.split_once(' ').ok_or_else(bad)?;
            Ok((
                branch.parse().map_err(|_| bad())?,
                tenant.parse().map_err(|_| bad())?,
            ))
        })
        .collect()
}

impl<S: StorageIo + Clone, C: Clock + Clone> BloodyDbService<S, C> {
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
        let owners_path = root.join(format!("shard_{shard_id}_owners"));
        let collection = HybridCollection::open(
            io.clone(),
            clock.clone(),
            root,
            shard_id,
            main_policy,
            contract.vector_dim,
        )?;
        // Read after the engine holds the directory lock.
        let branch_owners = load_owners(&io, &owners_path)?;
        Ok(Self {
            collection,
            broker: SubscriptionBroker::new(cdc_ring_capacity),
            contract,
            clock,
            auto_maintenance: AutoMaintenanceConfig::default(),
            branch_owners,
            owners_path,
            io,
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
                Err(Self::owned_by_other(ctx, record_id))
            }
            Some(existing) => Ok(existing.tenant_id),
            None => Ok(ctx.tenant_id),
        }
    }

    fn owned_by_other(ctx: &RequestContext, record_id: u64) -> DbError {
        DbError::Codec(format!(
            "RLS violation: tenant {} cannot modify record {record_id}",
            ctx.tenant_id
        ))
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
        record: Record,
    ) -> Result<u64> {
        self.check_put(ctx, branch_id, &record, None)?;
        Ok(self.commit(branch_id, vec![record])?[0])
    }

    /// Writes from unrelated callers with one flush per branch. Each is checked and answered on
    /// its own, as if they had arrived one after another.
    pub fn put_group(&mut self, writes: Vec<GroupedPut>) -> Vec<Result<u64>> {
        let mut results: Vec<Option<Result<u64>>> = Vec::with_capacity(writes.len());
        let mut branches: Vec<(BranchId, Vec<usize>, Vec<Record>)> = Vec::new();
        // The tenant each id written by this group will belong to, ahead of what is stored.
        let mut pending: HashMap<(BranchId, u64), u32> = HashMap::new();
        for (at, write) in writes.into_iter().enumerate() {
            let GroupedPut {
                ctx,
                branch_id,
                record,
            } = write;
            let owner = pending.get(&(branch_id, record.id)).copied();
            if let Err(e) = self.check_put(&ctx, branch_id, &record, owner) {
                results.push(Some(Err(e)));
                continue;
            }
            results.push(None);
            pending.insert((branch_id, record.id), record.tenant_id);
            match branches.iter_mut().find(|b| b.0 == branch_id) {
                Some(branch) => {
                    branch.1.push(at);
                    branch.2.push(record);
                }
                None => branches.push((branch_id, vec![at], vec![record])),
            }
        }
        for (branch_id, at, records) in branches {
            match self.commit(branch_id, records) {
                Ok(lsns) => {
                    for (at, lsn) in at.into_iter().zip(lsns) {
                        results[at] = Some(Ok(lsn));
                    }
                }
                // One error for several callers: the first keeps it, the rest get its text.
                Err(e) => {
                    let text = e.to_string();
                    let mut first = Some(e);
                    for at in at {
                        let e = first.take().unwrap_or_else(|| DbError::Codec(text.clone()));
                        results[at] = Some(Err(e));
                    }
                }
            }
        }
        results
            .into_iter()
            .map(|r| r.expect("every write is answered"))
            .collect()
    }

    /// `owner` is the tenant an earlier, not yet committed write gave this id, if any.
    fn check_put(
        &self,
        ctx: &RequestContext,
        branch_id: BranchId,
        record: &Record,
        owner: Option<u32>,
    ) -> Result<()> {
        self.contract.validate_tenant(ctx).map_err(DbError::Codec)?;
        if record.tenant_id != ctx.tenant_id && !ctx.admin_override {
            return Err(DbError::Codec(format!(
                "RLS violation: tenant {} cannot write record for tenant {}",
                ctx.tenant_id, record.tenant_id
            )));
        }
        match owner {
            Some(owner) if owner != ctx.tenant_id && !ctx.admin_override => {
                return Err(Self::owned_by_other(ctx, record.id));
            }
            Some(_) => {}
            None => {
                self.authorize_owner(ctx, branch_id, record.id)?;
            }
        }
        self.validate_dim(record)
    }

    // Writes checked records with one flush, publishes them and runs maintenance.
    fn commit(&mut self, branch_id: BranchId, records: Vec<Record>) -> Result<Vec<u64>> {
        if records.is_empty() {
            return Ok(Vec::new());
        }
        let ts_ns = self.clock.now_ns();
        let count = records.len() as u64;
        let end = self.collection.put_batch(branch_id, records.clone())?;
        let mut lsns = Vec::with_capacity(records.len());
        for (lsn, mut record) in (end + 1 - count..=end).zip(records) {
            record.lsn = lsn;
            self.broker.publish_put(branch_id, ts_ns, &record);
            lsns.push(lsn);
        }
        self.maybe_run_maintenance(branch_id)?;
        Ok(lsns)
    }

    /// Durably inserts a Flight-style batch of `records` on `branch_id` under RLS, with one
    /// flush for the whole batch.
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
        self.commit(branch_id, records)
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

    fn save_owners(&self) -> Result<()> {
        let mut rows: Vec<String> = self
            .branch_owners
            .iter()
            .map(|(branch, tenant)| format!("{branch} {tenant}\n"))
            .collect();
        rows.sort_unstable();
        // A backend without atomic replace keeps ownership in memory: after a restart only an
        // admin can manage the branch.
        self.io
            .replace(&self.owners_path, rows.concat().as_bytes())?;
        Ok(())
    }

    fn authorize_branch_op(
        &self,
        ctx: &RequestContext,
        branch_id: BranchId,
        op: &str,
    ) -> Result<()> {
        self.contract.validate_tenant(ctx).map_err(DbError::Codec)?;
        if branch_id != MAIN_BRANCH_ID
            && !ctx.admin_override
            && self.branch_owners.get(&branch_id) != Some(&ctx.tenant_id)
        {
            return Err(DbError::Codec(format!(
                "RLS violation: tenant {} cannot {op} branch {branch_id}",
                ctx.tenant_id
            )));
        }
        Ok(())
    }

    /// Creates an instant O(1) zero-copy MVCC branch owned by `ctx.tenant_id`.
    pub fn create_branch(
        &mut self,
        ctx: &RequestContext,
        parent_branch_id: BranchId,
        expires_at_ns: u64,
        protected_prod: bool,
    ) -> Result<BranchId> {
        self.authorize_branch_op(ctx, parent_branch_id, "fork")?;
        if protected_prod && !ctx.admin_override {
            return Err(DbError::Codec(
                "protected_prod branches require admin privileges".to_string(),
            ));
        }
        let bid = self.collection.shard_mut().create_branch(
            parent_branch_id,
            expires_at_ns,
            protected_prod,
        )?;
        self.branch_owners.insert(bid, ctx.tenant_id);
        if let Err(e) = self.save_owners() {
            self.branch_owners.remove(&bid);
            let _ = self.collection.shard_mut().drop_branch(bid);
            return Err(e);
        }
        Ok(bid)
    }

    /// Drops a non-`main` child branch owned by `ctx.tenant_id` (or any non-`main` branch as admin).
    pub fn drop_branch(&mut self, ctx: &RequestContext, branch_id: BranchId) -> Result<Vec<u64>> {
        self.authorize_branch_op(ctx, branch_id, "drop")?;
        let unlinked = self.collection.shard_mut().drop_branch(branch_id)?;
        self.branch_owners.remove(&branch_id);
        // The branch is gone and its id is never reused, so a stale row is harmless.
        let _ = self.save_owners();
        Ok(unlinked)
    }

    /// Flushes `branch_id`'s active memtable into an immutable Segment Bundle.
    pub fn flush(
        &mut self,
        ctx: &RequestContext,
        branch_id: BranchId,
    ) -> Result<Option<SegmentRef>> {
        self.authorize_branch_op(ctx, branch_id, "flush")?;
        self.collection.shard_mut().flush_memtable(branch_id)
    }

    /// Compacts L0 segments on `branch_id` into an L1 Segment Bundle with branch-aware union GC.
    pub fn compact(
        &mut self,
        ctx: &RequestContext,
        branch_id: BranchId,
    ) -> Result<Option<CompactionReport>> {
        self.authorize_branch_op(ctx, branch_id, "compact")?;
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

    /// Unregisters a CDC subscription so disconnected streams do not leak broker entries.
    pub fn unsubscribe(&mut self, sub_id: SubscriptionId) -> bool {
        self.broker.unsubscribe(sub_id)
    }

    pub fn subscriber_count(&self) -> usize {
        self.broker.subscriber_count()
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
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::Duration;

    use db_core::{AttrVal, MemoryStorageIo, MockClock};

    use super::*;
    use crate::write_queue::WriteQueue;

    /// Memory storage that counts flushes and can make them slow.
    #[derive(Default)]
    struct CountingIo {
        inner: MemoryStorageIo,
        syncs: AtomicUsize,
        sync_delay: Duration,
    }

    impl StorageIo for CountingIo {
        fn read_all(&self, path: &Path) -> Result<Vec<u8>> {
            self.inner.read_all(path)
        }
        fn write_at(&self, path: &Path, offset: u64, data: &[u8]) -> Result<()> {
            self.inner.write_at(path, offset, data)
        }
        fn set_len(&self, path: &Path, len: u64) -> Result<()> {
            self.inner.set_len(path, len)
        }
        fn sync_file(&self, path: &Path) -> Result<()> {
            thread::sleep(self.sync_delay);
            self.syncs.fetch_add(1, Ordering::SeqCst);
            self.inner.sync_file(path)
        }
        fn exists(&self, path: &Path) -> bool {
            self.inner.exists(path)
        }
        fn remove_dir_all(&self, path: &Path) -> Result<()> {
            self.inner.remove_dir_all(path)
        }
        fn remove_file(&self, path: &Path) -> Result<()> {
            self.inner.remove_file(path)
        }
    }

    type CountedService = BloodyDbService<Arc<CountingIo>, Arc<MockClock>>;

    fn counted_service(sync_delay: Duration) -> (Arc<CountingIo>, CountedService) {
        let io = Arc::new(CountingIo {
            sync_delay,
            ..CountingIo::default()
        });
        let mut contract = AgentContract::new(4);
        contract.allowed_tenants = vec![1, 2];
        let clock = Arc::new(MockClock::new(1_000));
        let svc = BloodyDbService::open(
            Arc::clone(&io),
            clock,
            PathBuf::from("/counted"),
            0,
            contract,
            64,
        )
        .unwrap();
        (io, svc)
    }

    fn tenant(tenant_id: u32) -> RequestContext {
        RequestContext {
            tenant_id,
            agent_id: 1,
            admin_override: false,
        }
    }

    fn write(tenant_id: u32, id: u64) -> GroupedPut {
        GroupedPut {
            ctx: tenant(tenant_id),
            branch_id: MAIN_BRANCH_ID,
            record: sample_rec(id, tenant_id, "grouped", vec![1.0, 0.0, 0.0, 0.0]),
        }
    }

    #[test]
    fn a_batch_and_a_group_each_flush_once_and_answer_each_write() {
        let (io, mut svc) = counted_service(Duration::ZERO);
        let syncs = || io.syncs.load(Ordering::SeqCst);

        let before = syncs();
        let records = (1..=3).map(|id| write(1, id).record).collect();
        let lsns = svc.put_batch(&tenant(1), MAIN_BRANCH_ID, records).unwrap();
        assert_eq!(lsns, vec![lsns[0], lsns[0] + 1, lsns[0] + 2]);
        assert_eq!(syncs() - before, 1);

        let mut wrong_dim = write(2, 11);
        wrong_dim.record.vector = Some(vec![1.0]);
        let before = syncs();
        let results = svc.put_group(vec![
            write(1, 10),
            // Another tenant took id 10 a moment ago, and id 1 long ago.
            write(2, 10),
            write(1, 10),
            write(2, 1),
            wrong_dim,
            write(2, 12),
        ]);
        let ok: Vec<bool> = results.iter().map(Result::is_ok).collect();
        assert_eq!(ok, [true, false, true, false, false, true]);
        assert_eq!(syncs() - before, 1);
        let owner = |id| {
            let found = svc.collection.shard().get_owned(MAIN_BRANCH_ID, id, None);
            found.unwrap().map(|r| r.tenant_id)
        };
        assert_eq!((owner(10), owner(11), owner(12)), (Some(1), None, Some(2)));
    }

    #[test]
    fn concurrent_writers_share_flushes() {
        let (io, svc) = counted_service(Duration::from_millis(5));
        let svc = Mutex::new(svc);
        let queue = WriteQueue::default();
        let before = io.syncs.load(Ordering::SeqCst);

        let mut lsns: Vec<u64> = thread::scope(|scope| {
            let writers: Vec<_> = (1..=32)
                .map(|id| {
                    let (queue, svc) = (&queue, &svc);
                    scope.spawn(move || queue.put(svc, write(1, id)).unwrap())
                })
                .collect();
            writers.into_iter().map(|w| w.join().unwrap()).collect()
        });

        lsns.sort_unstable();
        lsns.dedup();
        assert_eq!(lsns.len(), 32);
        assert!(io.syncs.load(Ordering::SeqCst) - before <= 16);
        // The queue was left without a leader, so a later write still goes through.
        assert!(queue.put(&svc, write(1, 33)).is_ok());
    }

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
            BloodyDbService::open(io, clock, PathBuf::from("/svc"), 0, contract, 64).unwrap();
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
        let seg = svc
            .flush(&t1, MAIN_BRANCH_ID)
            .unwrap()
            .expect("segment flushed");
        assert_eq!(seg.record_count, 2);

        // Tenant 2 cannot drop, flush, or compact a branch created by tenant 1.
        let b1 = svc.create_branch(&t1, MAIN_BRANCH_ID, 0, false).unwrap();
        assert!(svc.drop_branch(&t2, b1).is_err());
        assert!(svc.flush(&t2, b1).is_err());
        assert!(svc.compact(&t2, b1).is_err());
        assert!(svc.drop_branch(&t1, b1).is_ok());
    }

    #[test]
    fn record_ids_cannot_be_overwritten_or_deleted_across_tenants() {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(1_000));
        let mut svc = BloodyDbService::open(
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
            svc.flush(&t1, MAIN_BRANCH_ID).unwrap();
        }

        // Once the owner deletes it, the id is free again, even across segments.
        svc.delete(&t1, MAIN_BRANCH_ID, 1, 0).unwrap();
        svc.flush(&t1, MAIN_BRANCH_ID).unwrap();
        svc.put(&t2, MAIN_BRANCH_ID, mine(2)).unwrap();

        let short = sample_rec(2, 2, "bad dim", vec![1.0]);
        assert!(svc.put(&t2, MAIN_BRANCH_ID, short).is_err());
    }

    #[test]
    fn auto_maintenance_flushes_memtable_and_compacts_l0_to_l1() {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(1_000));
        let mut svc = BloodyDbService::open(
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
