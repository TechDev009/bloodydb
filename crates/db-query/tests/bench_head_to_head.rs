//! Head-to-head release benchmark matching `blood/main.blood::run_benchmark(500, 64, 50)`.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use db_core::{
    branch_flags, AttrVal, BranchPolicy, OsStorageIo, Record, SystemClock, MAIN_BRANCH_ID,
};
use db_query::{HybridCollection, HybridQuery};

fn default_main_policy() -> BranchPolicy {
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

fn make_bench_vec(seed: u64, dim: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(dim);
    let mut state = seed
        .wrapping_mul(6364136223846793005u64)
        .wrapping_add(1442695040888963407u64);
    for _ in 0..dim {
        state = state
            .wrapping_mul(6364136223846793005u64)
            .wrapping_add(1442695040888963407u64);
        let bits = ((state >> 48) & 0xFFFF) as f32;
        v.push((bits / 32767.5f32) - 1.0f32);
    }
    v
}

#[test]
fn bench_head_to_head_rust_vs_blood() {
    let n_records: usize = 500;
    let dim: usize = 64;
    let n_queries: usize = 50;

    let now_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64;
    let bench_dir = std::env::temp_dir().join(format!("agenticdb_rust_bench_{now_ns}"));
    let _ = std::fs::remove_dir_all(&bench_dir);

    println!("=== AgenticDB (Rust) Benchmark ===");
    println!("records={n_records} dim={dim} queries={n_queries}");

    let t0 = Instant::now();
    let mut col = HybridCollection::open(
        OsStorageIo,
        SystemClock,
        bench_dir.clone(),
        0,
        default_main_policy(),
        dim,
    )
    .expect("open collection");

    for i in 0..n_records {
        let i64_val = i as u64;
        let tenant = ((i64_val % 4) + 1) as u32;
        let txt = if i64_val.is_multiple_of(5) {
            "quantum vector database agent memory checkpoint"
        } else if i64_val.is_multiple_of(3) {
            "real time streaming cdc subscription ring buffer"
        } else {
            "immutable roaring bitmap segment compaction log"
        };
        let mut rec = Record {
            id: i64_val + 1,
            lsn: 0,
            tenant_id: tenant,
            agent_id: 1,
            session_id: 1,
            created_at_ns: now_ns + i64_val,
            expires_at_ns: 0,
            importance: 1.0,
            attrs: Default::default(),
            text: Some(txt.to_string()),
            vector: Some(make_bench_vec(i64_val + 1, dim)),
            edges: Default::default(),
            blob_ref: None,
        };
        rec.attrs.push((1u32, AttrVal::Uint(tenant as u64)));
        let _ = col.put(MAIN_BRANCH_ID, rec).expect("put");
    }
    let ingest_ns = t0.elapsed().as_nanos().max(1) as u64;
    let ingest_ms = ingest_ns / 1_000_000;
    let ingest_rps = (n_records as u128 * 1_000_000_000u128) / (ingest_ns as u128);
    println!(
        "1. Durable WAL + Vector(HNSW/3-tier) + BM25 ingest: {ingest_ms} ms ({ingest_rps} rec/s)"
    );

    // 2. Flush to immutable segment bundle
    let tf0 = Instant::now();
    let seg_ref = col
        .shard_mut()
        .flush_memtable(MAIN_BRANCH_ID)
        .expect("flush")
        .expect("segment ref");
    let flush_us = tf0.elapsed().as_micros();
    println!(
        "2. Immutable Segment Bundle flush (seg_{}): {flush_us} us",
        seg_ref.segment_id
    );

    // 3. Filtered 5-stage Hybrid Query latency (Roaring + Vector + BM25 + RRF + MAX_TOKENS)
    let mut q_latencies: Vec<u64> = Vec::with_capacity(n_queries);
    let mut total_q_ns: u64 = 0;
    let mut last_hits = 0usize;
    for qi in 0..n_queries {
        let mut q = HybridQuery::new(MAIN_BRANCH_ID, 10);
        q.filter.tenant_id = Some(1);
        q.text_query = Some("quantum vector database".to_string());
        q.vector_query = Some(make_bench_vec(qi as u64 + 9999, dim));
        q.max_tokens = Some(256);

        let qs = Instant::now();
        let res = col.query(&q).expect("query");
        let dt = qs.elapsed().as_nanos() as u64;
        total_q_ns += dt;
        q_latencies.push(dt);
        last_hits = res.hits.len();
    }
    q_latencies.sort_unstable();
    let avg_us = (total_q_ns / (n_queries.max(1) as u64)) / 1000;
    let p50_us = q_latencies[q_latencies.len() / 2] / 1000;
    let p99_us = q_latencies[(q_latencies.len() * 99) / 100] / 1000;
    let qps = (n_queries as u128 * 1_000_000_000u128) / (total_q_ns.max(1) as u128);
    println!(
        "3. 5-stage Hybrid Query (filtered 25% selectivity, hits={last_hits}): avg={avg_us} us | p50={p50_us} us | p99={p99_us} us ({qps} qps)"
    );

    let _ = std::fs::remove_dir_all(&bench_dir);
}

fn bench_regime_queries(
    col: &HybridCollection<OsStorageIo, SystemClock>,
    label: &str,
    tenant_id: u32,
    dim: usize,
    n_queries: usize,
) {
    let mut q_latencies: Vec<u64> = Vec::with_capacity(n_queries);
    let mut total_q_ns: u64 = 0;
    let mut last_hits = 0usize;
    let mut regime_str = "None".to_string();

    for qi in 0..n_queries {
        let mut q = HybridQuery::new(MAIN_BRANCH_ID, 10);
        q.filter.tenant_id = Some(tenant_id);
        q.text_query = Some("quantum vector database".to_string());
        q.vector_query = Some(make_bench_vec(qi as u64 + 9999, dim));
        q.max_tokens = Some(256);

        let qs = Instant::now();
        let res = col.query(&q).expect("query");
        let dt = qs.elapsed().as_nanos() as u64;
        total_q_ns += dt;
        q_latencies.push(dt);
        last_hits = res.hits.len();
        regime_str = format!("{:?}", res.vector_regime);
    }

    q_latencies.sort_unstable();
    let avg_us = (total_q_ns / (n_queries.max(1) as u64)) / 1000;
    let p50_us = q_latencies[q_latencies.len() / 2] / 1000;
    let p99_us = q_latencies[(q_latencies.len() * 99) / 100] / 1000;
    let qps = (n_queries as u128 * 1_000_000_000u128) / (total_q_ns.max(1) as u128);
    println!(
        "{label} [regime={regime_str}, hits={last_hits}]: avg={avg_us} us | p50={p50_us} us | p99={p99_us} us ({qps} qps)"
    );
}

#[test]
fn bench_group_commit_and_10k_regimes() {
    let n_records: usize = 10_000;
    let dim: usize = 64;
    let batch_size: usize = 250;
    let n_queries: usize = 50;

    let now_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64;
    let bench_dir = std::env::temp_dir().join(format!("agenticdb_rust_scale_{now_ns}"));
    let _ = std::fs::remove_dir_all(&bench_dir);

    println!("=== AgenticDB (Rust) Group-Commit + 10k 3-Regime Benchmark ===");
    println!("records={n_records} dim={dim} batch_size={batch_size} queries={n_queries}");

    let t0 = Instant::now();
    let mut col = HybridCollection::open(
        OsStorageIo,
        SystemClock,
        bench_dir.clone(),
        0,
        default_main_policy(),
        dim,
    )
    .expect("open collection");
    col.set_exact_scan_threshold(200);

    let mut i = 0usize;
    while i < n_records {
        let end = (i + batch_size).min(n_records);
        let mut batch = Vec::with_capacity(end - i);
        for j in i..end {
            let j64 = j as u64;
            let m = j64 % 100;
            let tenant: u32 = if m == 0 {
                1
            } else if m <= 3 {
                3
            } else if j64.is_multiple_of(2) {
                2
            } else {
                4
            };
            let txt = if j64.is_multiple_of(5) {
                "quantum vector database agent memory checkpoint"
            } else if j64.is_multiple_of(3) {
                "real time streaming cdc subscription ring buffer"
            } else {
                "immutable roaring bitmap segment compaction log"
            };
            let mut rec = Record {
                id: j64 + 1,
                lsn: 0,
                tenant_id: tenant,
                agent_id: 1,
                session_id: 1,
                created_at_ns: now_ns + j64,
                expires_at_ns: 0,
                importance: 1.0,
                attrs: Default::default(),
                text: Some(txt.to_string()),
                vector: Some(make_bench_vec(j64 + 1, dim)),
                edges: Default::default(),
                blob_ref: None,
            };
            rec.attrs.push((1u32, AttrVal::Uint(tenant as u64)));
            batch.push(rec);
        }
        let _ = col.put_batch(MAIN_BRANCH_ID, batch).expect("put_batch");
        i = end;
    }
    let ingest_ns = t0.elapsed().as_nanos().max(1) as u64;
    let ingest_ms = ingest_ns / 1_000_000;
    let ingest_rps = (n_records as u128 * 1_000_000_000u128) / (ingest_ns as u128);
    println!("1. Group-commit WAL + HNSW + BM25 ingest: {ingest_ms} ms ({ingest_rps} rec/s)");

    bench_regime_queries(&col, "2a. Regime 1 (1% sel, 100 rows)", 1, dim, n_queries);
    bench_regime_queries(
        &col,
        "2b. Regime 2 (48% sel, ~4800 rows)",
        2,
        dim,
        n_queries,
    );
    bench_regime_queries(&col, "2c. Regime 3 (3% sel, 300 rows)", 3, dim, n_queries);

    let tf0 = Instant::now();
    let seg_ref = col
        .shard_mut()
        .flush_memtable(MAIN_BRANCH_ID)
        .expect("flush")
        .expect("segment ref");
    let flush_ms = tf0.elapsed().as_millis();
    println!(
        "3. Immutable Segment Bundle flush 10k (seg_{}): {flush_ms} ms",
        seg_ref.segment_id
    );

    // 4. Flushed mmap 10k vector-only benchmark: 3-tier (POPCNT->int8->f16) funnel vs exact f16 scan.
    let seg = col
        .shard()
        .segment_by_id(MAIN_BRANCH_ID, seg_ref.segment_id)
        .expect("flushed segment");
    let vec_reader = seg.vec_index().expect("vec.idx");
    let row_to_id: Vec<u64> = (0..seg.meta.record_count)
        .map(|r| seg.row_meta(r).expect("row_meta").record_id)
        .collect();

    let n_funnel_q = 25usize;
    let top_k = 10usize;
    let candidate_k = top_k * 4;
    let rerank_k = (candidate_k * 4).max(32);
    let bin_k = (rerank_k * 4).max(128);
    let simd = db_index::SimdKernels::detect();
    let mut exact_ns = 0u64;
    let mut bare_funnel_ns = 0u64;
    let mut funnel_ns = 0u64;
    let mut recall_hits = 0usize;
    let mut recall_total = 0usize;

    for qi in 0..n_funnel_q {
        let vq = make_bench_vec(qi as u64 + 42_424, dim);

        // Ground-truth exact f16 scan across all 10k mmap rows.
        let te = Instant::now();
        let mut exact_scores: Vec<(u64, f32)> = Vec::with_capacity(row_to_id.len());
        for (r, &id) in row_to_id.iter().enumerate() {
            if let Some(s) = vec_reader.dot_f16_f32(r as u32, &vq) {
                exact_scores.push((id, s));
            }
        }
        exact_scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        exact_scores.truncate(top_k);
        exact_ns += te.elapsed().as_nanos() as u64;

        // Bare 3-tier mmap kernel (POPCNT -> int8 -> f16) without Stage 1/4 overhead.
        let tb = Instant::now();
        let mut q_bin = vec![0u64; vq.len().div_ceil(64)];
        for (i, &x) in vq.iter().enumerate() {
            if x >= 0.0 {
                q_bin[i / 64] |= 1u64 << (i % 64);
            }
        }
        let mut hamming: Vec<(u32, u32)> = Vec::with_capacity(row_to_id.len());
        for r in 0..row_to_id.len() {
            if let Some(dist) = vec_reader.hamming_distance_bin(r as u32, &q_bin) {
                hamming.push((r as u32, dist));
            }
        }
        hamming.select_nth_unstable_by_key(bin_k, |&(_, d)| d);
        hamming.truncate(bin_k);

        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        for &x in &vq {
            min_val = min_val.min(x);
            max_val = max_val.max(x);
        }
        let range = max_val - min_val;
        let q_scale = if range <= f32::EPSILON {
            1.0
        } else {
            range / 254.0
        };
        let q_center = min_val + 127.0 * q_scale;
        let mut q_i8 = Vec::with_capacity(vq.len());
        let mut q_sum = 0i32;
        for &x in &vq {
            let q = ((x - min_val) / q_scale - 127.0)
                .round()
                .clamp(-127.0, 127.0) as i8;
            q_i8.push(q);
            q_sum += i32::from(q);
        }
        let mut screened: Vec<(u32, f32)> = Vec::with_capacity(hamming.len());
        for (r, _) in hamming {
            if let Some(approx) =
                vec_reader.approx_dot_int8(r, &q_i8, q_scale, q_center, q_sum, simd.dot_i8)
            {
                screened.push((r, approx));
            }
        }
        screened.select_nth_unstable_by(rerank_k, |a, b| b.1.total_cmp(&a.1));
        screened.truncate(rerank_k);
        let mut bare_scores: Vec<(u64, f32)> = Vec::with_capacity(screened.len());
        for (r, _) in screened {
            if let Some(s) = vec_reader.dot_f16_f32(r, &vq) {
                bare_scores.push((row_to_id[r as usize], s));
            }
        }
        bare_scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        bare_scores.truncate(top_k);
        bare_funnel_ns += tb.elapsed().as_nanos() as u64;

        // End-to-end HybridCollection mmap funnel (Stage 1..4).
        let mut q = HybridQuery::new(MAIN_BRANCH_ID, top_k);
        q.vector_query = Some(vq);
        let tf = Instant::now();
        let resp = col.query(&q).expect("funnel query");
        funnel_ns += tf.elapsed().as_nanos() as u64;

        let exact_set: std::collections::HashSet<u64> =
            exact_scores.iter().map(|&(id, _)| id).collect();
        for hit in &resp.hits {
            if exact_set.contains(&hit.record.id) {
                recall_hits += 1;
            }
        }
        recall_total += exact_set.len();
    }

    let exact_us = (exact_ns / n_funnel_q as u64) / 1000;
    let bare_funnel_us = (bare_funnel_ns / n_funnel_q as u64) / 1000;
    let funnel_us = (funnel_ns / n_funnel_q as u64) / 1000;
    let recall_pct = (recall_hits as f64 / recall_total.max(1) as f64) * 100.0;
    let bare_speedup = exact_ns as f64 / bare_funnel_ns.max(1) as f64;
    let e2e_speedup = exact_ns as f64 / funnel_ns.max(1) as f64;
    println!(
        "4. Flushed mmap 10k (N=10000 > bin_k={bin_k}, top_k={top_k}): exact_f16={exact_us} us/op | bare_3tier={bare_funnel_us} us/op ({bare_speedup:.2}x) | e2e_query={funnel_us} us/op ({e2e_speedup:.2}x) | Recall@{top_k}={recall_pct:.1}% ({recall_hits}/{recall_total})"
    );

    let _ = std::fs::remove_dir_all(&bench_dir);
}
