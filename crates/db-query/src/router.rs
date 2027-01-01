//! Core-pinned lock-free SPSC multi-shard router with scatter-gather hybrid RRF merge.
//!
//! Each shard owns a dedicated worker thread and receives commands via a cache-line-padded,
//! bounded lock-free Single-Producer Single-Consumer (`SpscRing<T>`) ring buffer.
//! Records are deterministically partitioned by `(tenant_id, agent_id)`.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use db_core::{
    BranchId, BranchPolicy, Clock, CompactionReport, DbError, Record, Result, SegmentRef, StorageIo,
};
use db_primitives::budget::BudgetedWriter;

use crate::planner::{HybridCollection, HybridHit, HybridQuery, HybridQueryResponse};

/// Cache-line-padded atomic index to eliminate false sharing between producer and consumer cores.
#[repr(align(64))]
struct CachePaddedAtomicUsize(AtomicUsize);

/// Lock-free bounded Single-Producer Single-Consumer (SPSC) ring buffer (power-of-two capacity).
pub struct SpscRing<T> {
    mask: usize,
    buf: Box<[UnsafeCell<MaybeUninit<T>>]>,
    head: CachePaddedAtomicUsize,
    tail: CachePaddedAtomicUsize,
}

// SAFETY: `SpscRing<T>` enforces single-producer / single-consumer slot ownership via Acquire/Release
// atomics on `head` and `tail`, so transferring `T: Send` across threads is sound.
unsafe impl<T: Send> Send for SpscRing<T> {}
unsafe impl<T: Send> Sync for SpscRing<T> {}

impl<T> SpscRing<T> {
    /// Creates an SPSC ring whose capacity is rounded up to the next power of two (min 16).
    #[must_use]
    pub fn with_capacity(min_capacity: usize) -> Self {
        let cap = min_capacity.max(16).next_power_of_two();
        let mut vec = Vec::with_capacity(cap);
        for _ in 0..cap {
            vec.push(UnsafeCell::new(MaybeUninit::uninit()));
        }
        Self {
            mask: cap - 1,
            buf: vec.into_boxed_slice(),
            head: CachePaddedAtomicUsize(AtomicUsize::new(0)),
            tail: CachePaddedAtomicUsize(AtomicUsize::new(0)),
        }
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.mask + 1
    }

    /// Non-blocking push from the single producer thread. Returns `Err(val)` if full.
    pub fn try_push(&self, val: T) -> std::result::Result<(), T> {
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= self.capacity() {
            return Err(val);
        }
        let slot = tail & self.mask;
        // SAFETY: Producer exclusively owns `slot` until `tail` is published with Release.
        unsafe {
            (*self.buf[slot].get()).write(val);
        }
        self.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// Non-blocking pop from the single consumer thread.
    pub fn try_pop(&self) -> Option<T> {
        let head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let slot = head & self.mask;
        // SAFETY: Consumer exclusively owns `slot` after observing `tail` with Acquire.
        let val = unsafe { (*self.buf[slot].get()).assume_init_read() };
        self.head.0.store(head.wrapping_add(1), Ordering::Release);
        Some(val)
    }
}

impl<T> Drop for SpscRing<T> {
    fn drop(&mut self) {
        while self.try_pop().is_some() {}
    }
}

enum ShardCmd {
    Put {
        branch_id: BranchId,
        record: Box<Record>,
        reply: mpsc::SyncSender<Result<u64>>,
    },
    Delete {
        branch_id: BranchId,
        record_id: u64,
        reply: mpsc::SyncSender<Result<u64>>,
    },
    Query {
        query: Box<HybridQuery>,
        reply: mpsc::SyncSender<Result<HybridQueryResponse>>,
    },
    Flush {
        branch_id: BranchId,
        reply: mpsc::SyncSender<Result<Option<SegmentRef>>>,
    },
    Compact {
        branch_id: BranchId,
        reply: mpsc::SyncSender<Result<Option<CompactionReport>>>,
    },
    Shutdown,
}

struct ShardHandle {
    ring: Arc<SpscRing<ShardCmd>>,
    worker: Option<JoinHandle<()>>,
}

/// Deterministic FNV-1a shard router partitioning records by `(tenant_id, agent_id)`.
#[must_use]
pub fn route_shard_id(tenant_id: u32, agent_id: u32, shard_count: usize) -> usize {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in tenant_id.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for b in agent_id.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (h as usize) % shard_count.max(1)
}

/// Best-effort OS thread affinity / scheduling priority hint for thread-per-core shards.
fn pin_current_thread_to_core(shard_idx: usize) {
    #[cfg(target_os = "linux")]
    {
        let cpus = thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let core = shard_idx % cpus.max(1);
        if core < 1024 {
            let mut mask = [0u64; 16];
            mask[core / 64] |= 1u64 << (core % 64);
            extern "C" {
                fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
            }
            // SAFETY: `pid = 0` targets the calling thread and `mask` is 128 bytes (`cpu_set_t`).
            unsafe {
                let _ = sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr());
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        let _ = shard_idx;
        const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
        extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        // SAFETY: `pthread_set_qos_class_self_np` applies to the calling thread with no pointers.
        unsafe {
            let _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = shard_idx;
    }
}

/// Multi-shard thread-per-core router using lock-free SPSC queues and scatter-gather hybrid merge.
pub struct MultiShardRouter {
    shards: Vec<ShardHandle>,
    shutdown: Arc<AtomicBool>,
}

impl MultiShardRouter {
    /// Spawns `shard_count` dedicated shard worker threads (each owning its own `HybridCollection`).
    pub fn open<S, C>(
        io: S,
        clock: C,
        root: PathBuf,
        shard_count: usize,
        main_policy: BranchPolicy,
        vector_dim: usize,
        ring_capacity: usize,
    ) -> Result<Self>
    where
        S: StorageIo + Clone + 'static,
        C: Clock + Clone + 'static,
    {
        let count = shard_count.max(1);
        let shutdown = Arc::new(AtomicBool::new(false));
        let mut shards = Vec::with_capacity(count);

        for shard_idx in 0..count {
            let shard_root = root.join(format!("shard_{shard_idx}"));
            let mut collection = HybridCollection::open(
                io.clone(),
                clock.clone(),
                shard_root,
                shard_idx as u16,
                main_policy,
                vector_dim,
            )?;
            let ring = Arc::new(SpscRing::<ShardCmd>::with_capacity(ring_capacity));
            let worker_ring = Arc::clone(&ring);
            let worker_shutdown = Arc::clone(&shutdown);

            let worker = thread::Builder::new()
                .name(format!("bloodydb-shard-{shard_idx}"))
                .spawn(move || {
                    pin_current_thread_to_core(shard_idx);
                    let mut idle_spins = 0u32;
                    loop {
                        if let Some(cmd) = worker_ring.try_pop() {
                            idle_spins = 0;
                            match cmd {
                                ShardCmd::Put {
                                    branch_id,
                                    record,
                                    reply,
                                } => {
                                    let _ = reply.send(collection.put(branch_id, *record));
                                }
                                ShardCmd::Delete {
                                    branch_id,
                                    record_id,
                                    reply,
                                } => {
                                    let _ = reply
                                        .send(collection.shard_mut().delete(branch_id, record_id));
                                }
                                ShardCmd::Query { query, reply } => {
                                    let _ = reply.send(collection.query(&query));
                                }
                                ShardCmd::Flush { branch_id, reply } => {
                                    let _ = reply
                                        .send(collection.shard_mut().flush_memtable(branch_id));
                                }
                                ShardCmd::Compact { branch_id, reply } => {
                                    let _ = reply
                                        .send(collection.shard_mut().compact_l0_to_l1(branch_id));
                                }
                                ShardCmd::Shutdown => break,
                            }
                        } else {
                            if worker_shutdown.load(Ordering::Acquire) {
                                break;
                            }
                            idle_spins = idle_spins.saturating_add(1);
                            if idle_spins < 64 {
                                std::hint::spin_loop();
                            } else if idle_spins < 256 {
                                thread::yield_now();
                            } else {
                                thread::sleep(Duration::from_micros(50));
                            }
                        }
                    }
                })
                .map_err(DbError::Io)?;

            shards.push(ShardHandle {
                ring,
                worker: Some(worker),
            });
        }

        Ok(Self { shards, shutdown })
    }

    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    fn push_blocking(&self, shard_idx: usize, mut cmd: ShardCmd) {
        let ring = &self.shards[shard_idx].ring;
        loop {
            match ring.try_push(cmd) {
                Ok(()) => return,
                Err(returned) => {
                    cmd = returned;
                    thread::yield_now();
                }
            }
        }
    }

    /// Routes `record` to its owning shard determined by `(tenant_id, agent_id)`.
    pub fn put(&self, branch_id: BranchId, record: Record) -> Result<(usize, u64)> {
        let shard_idx = route_shard_id(record.tenant_id, record.agent_id, self.shards.len());
        let (tx, rx) = mpsc::sync_channel(1);
        self.push_blocking(
            shard_idx,
            ShardCmd::Put {
                branch_id,
                record: Box::new(record),
                reply: tx,
            },
        );
        let lsn = rx
            .recv()
            .map_err(|_| DbError::Codec("shard worker disconnected".into()))??;
        Ok((shard_idx, lsn))
    }

    /// Deletes `record_id` on the shard owning `(tenant_id, agent_id)`.
    pub fn delete(
        &self,
        branch_id: BranchId,
        tenant_id: u32,
        agent_id: u32,
        record_id: u64,
    ) -> Result<u64> {
        let shard_idx = route_shard_id(tenant_id, agent_id, self.shards.len());
        let (tx, rx) = mpsc::sync_channel(1);
        self.push_blocking(
            shard_idx,
            ShardCmd::Delete {
                branch_id,
                record_id,
                reply: tx,
            },
        );
        rx.recv()
            .map_err(|_| DbError::Codec("shard worker disconnected".into()))?
    }

    /// Flushes all shards' active memtables on `branch_id`.
    pub fn flush_all(&self, branch_id: BranchId) -> Result<Vec<Option<SegmentRef>>> {
        let mut rxs = Vec::with_capacity(self.shards.len());
        for shard_idx in 0..self.shards.len() {
            let (tx, rx) = mpsc::sync_channel(1);
            self.push_blocking(
                shard_idx,
                ShardCmd::Flush {
                    branch_id,
                    reply: tx,
                },
            );
            rxs.push(rx);
        }
        let mut out = Vec::with_capacity(rxs.len());
        for rx in rxs {
            out.push(
                rx.recv()
                    .map_err(|_| DbError::Codec("shard worker disconnected".into()))??,
            );
        }
        Ok(out)
    }

    /// Compacts L0 -> L1 on all shards for `branch_id`.
    pub fn compact_all(&self, branch_id: BranchId) -> Result<Vec<Option<CompactionReport>>> {
        let mut rxs = Vec::with_capacity(self.shards.len());
        for shard_idx in 0..self.shards.len() {
            let (tx, rx) = mpsc::sync_channel(1);
            self.push_blocking(
                shard_idx,
                ShardCmd::Compact {
                    branch_id,
                    reply: tx,
                },
            );
            rxs.push(rx);
        }
        let mut out = Vec::with_capacity(rxs.len());
        for rx in rxs {
            out.push(
                rx.recv()
                    .map_err(|_| DbError::Codec("shard worker disconnected".into()))??,
            );
        }
        Ok(out)
    }

    /// Executes a routed or scatter-gather hybrid query across shards with global top-k merge
    /// and `BudgetedWriter` context projection.
    ///
    /// When both `filter.tenant_id` and `filter.agent_id` are specified, routes directly to the
    /// single owning shard (O(1) fan-out); otherwise scatters in parallel across all shards.
    pub fn query(&self, query: &HybridQuery) -> Result<HybridQueryResponse> {
        let target_shards: Vec<usize> = match (query.filter.tenant_id, query.filter.agent_id) {
            (Some(t), Some(a)) => vec![route_shard_id(t, a, self.shards.len())],
            _ => (0..self.shards.len()).collect(),
        };

        let mut rxs = Vec::with_capacity(target_shards.len());
        for &shard_idx in &target_shards {
            let (tx, rx) = mpsc::sync_channel(1);
            let mut sub_q = query.clone();
            sub_q.max_tokens = None; // apply global token budget after merging all shards
            self.push_blocking(
                shard_idx,
                ShardCmd::Query {
                    query: Box::new(sub_q),
                    reply: tx,
                },
            );
            rxs.push(rx);
        }

        let mut merged_hits: Vec<HybridHit> = Vec::new();
        let mut vector_regime = None;
        for rx in rxs {
            let resp = rx
                .recv()
                .map_err(|_| DbError::Codec("shard worker disconnected".into()))??;
            if vector_regime.is_none() {
                vector_regime = resp.vector_regime;
            }
            merged_hits.extend(resp.hits);
        }

        merged_hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.record.lsn.cmp(&a.record.lsn))
        });
        merged_hits.truncate(query.top_k);

        let compact_context = query.max_tokens.map(|budget| {
            let mut writer = BudgetedWriter::new("# bloodydb", budget);
            for hit in &merged_hits {
                if let Some(text) = hit.record.text.as_deref() {
                    let line = format!("{:.4} | {} | {text}", hit.score, hit.record.id);
                    if !writer.push_line(&line) {
                        break;
                    }
                }
            }
            writer.finish(None)
        });

        Ok(HybridQueryResponse {
            hits: merged_hits,
            vector_regime,
            compact_context,
        })
    }
}

impl Drop for MultiShardRouter {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        for shard in &self.shards {
            let _ = shard.ring.try_push(ShardCmd::Shutdown);
        }
        for shard in &mut self.shards {
            if let Some(handle) = shard.worker.take() {
                let _ = handle.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use db_core::{branch_flags, MemoryStorageIo, MockClock, MAIN_BRANCH_ID};

    fn main_policy() -> BranchPolicy {
        BranchPolicy {
            branch_id: MAIN_BRANCH_ID,
            parent_branch_id: MAIN_BRANCH_ID,
            fork_lsn: 0,
            created_at_ns: 0,
            expires_at_ns: 0,
            tombstone_retention_ns: 0,
            flags: branch_flags::PROTECTED_PROD,
        }
    }

    #[test]
    fn spsc_ring_preserves_fifo_order_and_backpressure() {
        let ring = SpscRing::with_capacity(16);
        for i in 0..16u64 {
            assert!(ring.try_push(i).is_ok());
        }
        assert_eq!(ring.try_push(99), Err(99));
        for i in 0..16u64 {
            assert_eq!(ring.try_pop(), Some(i));
        }
        assert_eq!(ring.try_pop(), None);
    }

    #[test]
    fn multi_shard_router_partitions_writes_and_merges_scatter_gather_queries() {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(10_000));
        let router = MultiShardRouter::open(
            io,
            clock,
            PathBuf::from("/router_test"),
            4,
            main_policy(),
            4,
            64,
        )
        .unwrap();

        for i in 1..=20u64 {
            let rec = Record {
                id: i,
                lsn: 0,
                tenant_id: 1,
                agent_id: (i % 8) as u32 + 1,
                session_id: 1,
                created_at_ns: 10_000 + i,
                expires_at_ns: 0,
                importance: 1.0,
                attrs: Default::default(),
                text: Some(format!("sharded memory entry {i} hybrid vector")),
                vector: Some(vec![1.0, (i as f32) * 0.01, 0.0, 0.0]),
                edges: Default::default(),
                blob_ref: None,
            };
            router.put(MAIN_BRANCH_ID, rec).unwrap();
        }

        // Scatter-gather query across all 4 shards (tenant_id=1, agent_id=None).
        let mut q = HybridQuery::new(MAIN_BRANCH_ID, 5);
        q.filter.tenant_id = Some(1);
        q.text_query = Some("hybrid vector".into());
        q.vector_query = Some(vec![1.0, 0.01, 0.0, 0.0]);
        q.max_tokens = Some(128);
        let resp = router.query(&q).unwrap();
        assert_eq!(resp.hits.len(), 5);
        assert!(resp.compact_context.is_some());

        // Single-shard routed query (tenant_id=1, agent_id=2).
        let mut q2 = HybridQuery::new(MAIN_BRANCH_ID, 10);
        q2.filter.tenant_id = Some(1);
        q2.filter.agent_id = Some(2);
        q2.text_query = Some("sharded memory".into());
        let resp2 = router.query(&q2).unwrap();
        assert!(!resp2.hits.is_empty());
        assert!(resp2.hits.iter().all(|h| h.record.agent_id == 2));
    }
}
