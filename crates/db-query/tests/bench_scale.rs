//! Phase 5 Scale, Selectivity, Multi-Shard SPSC, and S3-FIFO Benchmark Suite.
//!
//! Verifies:
//! 1. Filtered hybrid & vector queries at 1%, 10%, and 50% selectivity (p50/p99 + Recall@10).
//! 2. 4-shard lock-free SPSC router throughput & scatter-gather query latency.
//! 3. Userspace S3-FIFO page cache hit rate under Zipfian hot-set + sequential scan interference.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use db_core::{
    branch_flags, AttrVal, BranchPolicy, MemoryStorageIo, MockClock, Record, S3FifoCache,
    MAIN_BRANCH_ID,
};
use db_query::{HybridCollection, HybridQuery, MultiShardRouter};

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
    }
}

fn normalized_vec(rng: &mut XorShift64, dim: usize) -> Vec<f32> {
    let mut v: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    for x in &mut v {
        *x /= norm;
    }
    v
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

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
fn phase5_selectivity_recall_spsc_and_s3fifo_benchmarks() {
    const N: usize = 5_000;
    const DIM: usize = 32;
    let mut rng = XorShift64(0xA6E7_1CDB_2026_0505);

    let io = Arc::new(MemoryStorageIo::new());
    let clock = Arc::new(MockClock::new(100_000));
    let mut col = HybridCollection::open(
        Arc::clone(&io),
        Arc::clone(&clock),
        PathBuf::from("/bench_scale"),
        0,
        main_policy(),
        DIM,
    )
    .unwrap();

    let mut vectors: Vec<(u64, u32, Vec<f32>)> = Vec::with_capacity(N);
    for i in 1..=(N as u64) {
        // Bucket 0..100 lets us test exact 1% (bucket==0), 10% (bucket<10), and 50% (bucket<50)
        // via RoaringBitmap attribute tags.
        let bucket = (i - 1) as u32 % 100;
        let sel_1 = if bucket == 0 { "s1" } else { "other" };
        let sel_10 = if bucket < 10 { "s10" } else { "other" };
        let sel_50 = if bucket < 50 { "s50" } else { "other" };
        let v = normalized_vec(&mut rng, DIM);
        let rec = Record {
            id: i,
            lsn: 0,
            tenant_id: 1,
            agent_id: (bucket % 8) + 1,
            session_id: 1,
            created_at_ns: 100_000 + i,
            expires_at_ns: 0,
            importance: 1.0,
            attrs: vec![
                (1, AttrVal::Str(sel_1.into())),
                (2, AttrVal::Str(sel_10.into())),
                (3, AttrVal::Str(sel_50.into())),
            ]
            .into(),
            text: Some(format!("agentic memory doc {i} bucket {bucket}")),
            vector: Some(v.clone()),
            edges: Default::default(),
            blob_ref: None,
        };
        col.put(MAIN_BRANCH_ID, rec).unwrap();
        vectors.push((i, bucket, v));
    }
    col.shard_mut().flush_memtable(MAIN_BRANCH_ID).unwrap();

    // 1. Filtered vector Recall@10 + p50/p99 latency at 1%, 10%, 50% selectivity
    let cases: [(&str, u32, &str, u32); 3] = [
        ("1%", 1, "s1", 1),
        ("10%", 2, "s10", 10),
        ("50%", 3, "s50", 50),
    ];
    for (label, attr_key, attr_val, bucket_limit) in cases {
        let mut latencies_us = Vec::with_capacity(30);
        let mut recall_sum = 0.0f64;

        for _ in 0..30 {
            let qv = normalized_vec(&mut rng, DIM);
            // Exact brute-force top-10 ground truth within matching subset
            let mut exact: Vec<(u64, f32)> = vectors
                .iter()
                .filter(|(_, b, _)| *b < bucket_limit)
                .map(|(id, _, v)| (*id, dot(&qv, v)))
                .collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1));
            let truth: HashSet<u64> = exact.iter().take(10).map(|(id, _)| *id).collect();

            let mut q = HybridQuery::new(MAIN_BRANCH_ID, 10);
            q.filter.tenant_id = Some(1);
            q.filter
                .attrs
                .push((attr_key, AttrVal::Str(attr_val.into())));
            q.vector_query = Some(qv);

            let t0 = Instant::now();
            let resp = col.query(&q).unwrap();
            latencies_us.push(t0.elapsed().as_nanos() as f64 / 1_000.0);

            let got: HashSet<u64> = resp.hits.iter().map(|h| h.record.id).collect();
            let overlap = got.intersection(&truth).count();
            recall_sum += overlap as f64 / truth.len().max(1) as f64;
        }

        latencies_us.sort_by(|a, b| a.total_cmp(b));
        let p50 = latencies_us[latencies_us.len() / 2];
        let p99 = latencies_us[(latencies_us.len() * 99) / 100];
        let recall = recall_sum / 30.0;
        println!(
            "[bench_scale] selectivity={label} (N={N}, dim={DIM}) | p50={p50:.1} us | p99={p99:.1} us | Recall@10={recall:.4}"
        );
        assert!(
            recall >= 0.90,
            "Recall@10 {recall:.4} below 0.90 floor at {label} selectivity"
        );
    }

    // 2. 4-shard SPSC MultiShardRouter throughput & scatter-gather query latency
    let router = MultiShardRouter::open(
        Arc::new(MemoryStorageIo::new()),
        Arc::new(MockClock::new(200_000)),
        PathBuf::from("/bench_router"),
        4,
        main_policy(),
        8,
        256,
    )
    .unwrap();

    let t_put = Instant::now();
    for i in 1..=1_000u64 {
        let rec = Record {
            id: i,
            lsn: 0,
            tenant_id: (i % 4) as u32 + 1,
            agent_id: (i % 8) as u32 + 1,
            session_id: 1,
            created_at_ns: 200_000 + i,
            expires_at_ns: 0,
            importance: 1.0,
            attrs: Default::default(),
            text: Some(format!("sharded SPSC record {i} hybrid")),
            vector: Some(vec![1.0, (i as f32) * 0.001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            edges: Default::default(),
            blob_ref: None,
        };
        router.put(MAIN_BRANCH_ID, rec).unwrap();
    }
    let put_secs = t_put.elapsed().as_secs_f64().max(1e-6);
    let ops_sec = 1_000.0 / put_secs;

    let mut q = HybridQuery::new(MAIN_BRANCH_ID, 10);
    q.text_query = Some("sharded SPSC hybrid".into());
    q.vector_query = Some(vec![1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let t_q = Instant::now();
    let scatter = router.query(&q).unwrap();
    let scatter_us = t_q.elapsed().as_nanos() as f64 / 1_000.0;
    assert_eq!(scatter.hits.len(), 10);
    println!(
        "[bench_spsc] 4 shards | 1,000 routed puts = {ops_sec:.0} ops/s | scatter-gather top-10 = {scatter_us:.1} us"
    );

    // 3. S3-FIFO page cache hit rate under Zipf-like hot working set + sequential scan noise
    let mut cache: S3FifoCache<u64, Vec<u8>> = S3FifoCache::new(128 * 1024); // 128 KB (256 x 512B pages)
    let page = vec![0x5Au8; 512];
    // Warm 100 hot pages (50 KB < 90% Main capacity)
    for k in 0..100u64 {
        cache.insert(k, page.clone(), page.len());
        let _ = cache.get(&k);
    }
    // Mixed workload: 80% hot-set accesses, 20% one-hit cold sequential scan
    for step in 0..5_000u64 {
        let key = if step % 5 == 0 {
            10_000 + step // cold one-hit scan page
        } else {
            rng.next_u64() % 100 // hot working set
        };
        if cache.get(&key).is_none() {
            cache.insert(key, page.clone(), page.len());
        }
    }
    let stats = cache.stats();
    println!(
        "[bench_s3fifo] hit_rate={:.2}% | hits={} misses={} evictions={} ghost_hits={}",
        stats.hit_rate() * 100.0,
        stats.hits,
        stats.misses,
        stats.evictions,
        stats.ghost_hits
    );
    assert!(
        stats.hit_rate() >= 0.70,
        "S3-FIFO hit rate {:.2}% below 70% floor",
        stats.hit_rate() * 100.0
    );
}
