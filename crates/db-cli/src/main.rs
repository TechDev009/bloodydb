//! BloodyDB CLI (`bloodydb`): contract inspection, skills sync, end-to-end demo, and micro-benchmarks.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use db_core::{AttrVal, MemoryStorageIo, MockClock, Record, MAIN_BRANCH_ID};
use db_index::{SimdKernels, VectorIndex};
use db_primitives::roaring::RoaringBitmap;
use db_query::HybridQuery;
use db_realtime::SubscriptionFilter;
use db_server::{AgentContract, AuthConfig, BloodyDbService, RequestContext, ServerLimits};

fn run_demo() {
    let io = Arc::new(MemoryStorageIo::new());
    let clock = Arc::new(MockClock::new(10_000));
    let contract = AgentContract::new(4);
    let mut svc = BloodyDbService::open(io, clock, PathBuf::from("/demo"), 0, contract, 64)
        .expect("open demo service");

    let ctx = RequestContext {
        tenant_id: 1,
        agent_id: 7,
        admin_override: false,
    };
    let sub = svc
        .subscribe(&ctx, SubscriptionFilter::default(), 0)
        .expect("subscribe");

    let mut rec = Record {
        id: 1,
        lsn: 0,
        tenant_id: 1,
        agent_id: 7,
        session_id: 1,
        created_at_ns: 9_900,
        expires_at_ns: 0,
        importance: 1.0,
        attrs: Default::default(),
        text: Some("BloodyDB zero-copy MVCC branching and SIMD hybrid search".into()),
        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
        edges: Default::default(),
        blob_ref: None,
    };
    rec.attrs.push((1, AttrVal::Str("architecture".into())));

    let lsn = svc.put(&ctx, MAIN_BRANCH_ID, rec).expect("put");
    let scratch = svc
        .create_branch(&ctx, MAIN_BRANCH_ID, 0, false)
        .expect("create_branch");

    let mut q = HybridQuery::new(scratch, 5);
    q.text_query = Some("MVCC SIMD search".into());
    q.vector_query = Some(vec![1.0, 0.0, 0.0, 0.0]);
    q.max_tokens = Some(128);

    let resp = svc.query(&ctx, q).expect("query");
    let cdc = svc.poll_subscription(sub, 10).expect("poll");
    let seg = svc.flush(&ctx, MAIN_BRANCH_ID).expect("flush");

    println!("bloodydb {} demo ok", env!("CARGO_PKG_VERSION"));
    println!("  committed_lsn : {lsn}");
    println!("  forked_branch : {scratch}");
    println!("  hybrid_hits   : {}", resp.hits.len());
    println!("  cdc_events    : {}", cdc.events.len());
    println!("  flushed_seg   : {}", seg.map_or(0, |s| s.segment_id));
    if let Some(ctx_str) = resp.compact_context {
        println!("\n{ctx_str}");
    }
}

fn normalized_vec(seed: u64, dim: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut v = Vec::with_capacity(dim);
    let mut norm_sq = 0.0f32;
    for _ in 0..dim {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let val = (((x >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        norm_sq += val * val;
        v.push(val);
    }
    let inv = 1.0 / norm_sq.sqrt().max(1e-6);
    for e in &mut v {
        *e *= inv;
    }
    v
}

fn run_bench() {
    let kernels = SimdKernels::detect();
    println!(
        "BloodyDB {} micro-benchmarks (SIMD: {})",
        env!("CARGO_PKG_VERSION"),
        kernels.backend_name
    );

    // 1. SIMD int8 dot product (1536-dim, 200k ops)
    let a: Vec<i8> = (0..1536).map(|i| ((i * 37) % 255 - 128) as i8).collect();
    let b: Vec<i8> = (0..1536).map(|i| ((i * 53) % 255 - 128) as i8).collect();
    let iters = 200_000usize;
    let t0 = Instant::now();
    let mut sink = 0i64;
    for _ in 0..iters {
        sink = sink.wrapping_add(i64::from((kernels.dot_i8)(&a, &b)));
    }
    let dt = t0.elapsed();
    let ns_per_dot = (dt.as_nanos() as f64) / (iters as f64);
    println!(
        "  [1] SIMD int8 dot (dim=1536): {:.1} ns/op ({:.2}M ops/s) [sink={}]",
        ns_per_dot,
        1_000.0 / ns_per_dot,
        sink & 0xFF
    );

    // 2. VectorIndex ACORN 2-hop filtered search (2,500 vectors, dim=128, 3% selectivity)
    let n_vecs = 2_500usize;
    let dim = 128usize;
    let mut vidx = VectorIndex::new(dim).with_exact_scan_threshold(50);
    let t_build = Instant::now();
    for i in 0..n_vecs {
        vidx.insert(&normalized_vec(i as u64 + 1, dim));
    }
    let build_ms = t_build.elapsed().as_secs_f64() * 1_000.0;
    let mask_3pct: RoaringBitmap = (0..n_vecs as u32).step_by(33).collect();
    let qv = normalized_vec(99_999, dim);
    let q_iters = 500usize;
    let t_q = Instant::now();
    let mut regime = None;
    for _ in 0..q_iters {
        let res = vidx.search_filtered(&qv, &mask_3pct, 10, 64);
        regime = Some(res.regime);
    }
    let q_us = (t_q.elapsed().as_secs_f64() * 1_000_000.0) / (q_iters as f64);
    println!(
        "  [2] Filtered VectorIndex (N={n_vecs}, dim={dim}, 3% mask, {regime:?}): build={build_ms:.1} ms, query={q_us:.1} us/op"
    );

    // 3. End-to-end BloodyDbService writes + 5-stage hybrid queries (500 records)
    let io = Arc::new(MemoryStorageIo::new());
    let clock = Arc::new(MockClock::new(100_000));
    let mut svc = BloodyDbService::open(
        io,
        clock,
        PathBuf::from("/bench"),
        0,
        AgentContract::new(64),
        1024,
    )
    .expect("open bench svc");
    let ctx = RequestContext {
        tenant_id: 1,
        agent_id: 1,
        admin_override: false,
    };
    let n_rec = 500u64;
    let t_w = Instant::now();
    for id in 1..=n_rec {
        let mut rec = Record {
            id,
            lsn: 0,
            tenant_id: 1,
            agent_id: (id % 4) as u32,
            session_id: 1,
            created_at_ns: 90_000 + id,
            expires_at_ns: 0,
            importance: 1.0,
            attrs: Default::default(),
            text: Some(format!(
                "bloodydb wal segment hybrid vector memory item {id}"
            )),
            vector: Some(normalized_vec(id, 64)),
            edges: Default::default(),
            blob_ref: None,
        };
        rec.attrs.push((1, AttrVal::Str("memory".into())));
        svc.put(&ctx, MAIN_BRANCH_ID, rec).expect("put");
    }
    let w_us = (t_w.elapsed().as_secs_f64() * 1_000_000.0) / (n_rec as f64);

    let h_iters = 200usize;
    let t_h = Instant::now();
    for _ in 0..h_iters {
        let mut q = HybridQuery::new(MAIN_BRANCH_ID, 10);
        q.text_query = Some("wal hybrid vector".into());
        q.vector_query = Some(normalized_vec(42, 64));
        q.recency_half_life_ns = Some(5_000);
        q.max_tokens = Some(256);
        let resp = svc.query(&ctx, q).expect("query");
        assert!(!resp.hits.is_empty());
    }
    let h_us = (t_h.elapsed().as_secs_f64() * 1_000_000.0) / (h_iters as f64);
    println!(
        "  [3] BloodyDbService memtable (N={n_rec}, dim=64): put={w_us:.1} us/op, 5-stage hybrid+budget={h_us:.1} us/op"
    );

    // 4. Flushed mmap + Compacted L1 zero-copy hybrid query (OsStorageIo, 500 records, 0 heap hydration)
    let mmap_dir = std::env::temp_dir().join(format!("bloodydb_bench_mmap_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&mmap_dir);
    let mut os_svc = BloodyDbService::open(
        db_core::OsStorageIo,
        db_core::SystemClock,
        mmap_dir.clone(),
        0,
        AgentContract::new(64),
        1024,
    )
    .expect("open os bench svc");
    for id in 1..=n_rec {
        let mut rec = Record {
            id,
            lsn: 0,
            tenant_id: 1,
            agent_id: (id % 4) as u32,
            session_id: 1,
            created_at_ns: 90_000 + id,
            expires_at_ns: 0,
            importance: 1.0,
            attrs: Default::default(),
            text: Some(format!("bloodydb mmap l1 segment hybrid vector item {id}")),
            vector: Some(normalized_vec(id, 64)),
            edges: Default::default(),
            blob_ref: None,
        };
        rec.attrs.push((1, AttrVal::Str("memory".into())));
        os_svc.put(&ctx, MAIN_BRANCH_ID, rec).expect("put");
        if id == n_rec / 2 || id == n_rec {
            os_svc.flush(&ctx, MAIN_BRANCH_ID).expect("flush");
        }
    }
    let t_cmp = Instant::now();
    let cmp_report = os_svc
        .compact(&ctx, MAIN_BRANCH_ID)
        .expect("compact")
        .expect("L1 report");
    let cmp_ms = t_cmp.elapsed().as_secs_f64() * 1_000.0;
    drop(os_svc);

    let reopened = BloodyDbService::open(
        db_core::OsStorageIo,
        db_core::SystemClock,
        mmap_dir.clone(),
        0,
        AgentContract::new(64),
        1024,
    )
    .expect("reopen os bench svc");
    assert_eq!(reopened.heap_indexed_count(), 0);
    let t_mh = Instant::now();
    for _ in 0..h_iters {
        let mut q = HybridQuery::new(MAIN_BRANCH_ID, 10);
        q.text_query = Some("mmap l1 vector".into());
        q.vector_query = Some(normalized_vec(42, 64));
        q.recency_half_life_ns = Some(5_000);
        q.max_tokens = Some(256);
        let resp = reopened.query(&ctx, q).expect("mmap query");
        assert!(!resp.hits.is_empty());
    }
    let mh_us = (t_mh.elapsed().as_secs_f64() * 1_000_000.0) / (h_iters as f64);
    println!(
        "  [4] Flushed mmap L1 (N={}, dim=64, heap_hydrated=0): compact={cmp_ms:.1} ms, 5-stage hybrid+budget={mh_us:.1} us/op",
        cmp_report.output_segment.map_or(0, |s| s.record_count)
    );
    let _ = std::fs::remove_dir_all(&mmap_dir);
}

fn run_serve(mut args: impl Iterator<Item = String>) {
    let mut addr = String::from("127.0.0.1:7420");
    let mut data_dir = PathBuf::from("./bloodydb_data");
    let mut dim = 1536usize;

    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--addr" => {
                if let Some(v) = args.next() {
                    addr = v;
                }
            }
            "--data-dir" => {
                if let Some(v) = args.next() {
                    data_dir = PathBuf::from(v);
                }
            }
            "--dim" => {
                if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                    dim = v;
                }
            }
            other => {
                eprintln!("unknown serve flag: {other}");
                std::process::exit(2);
            }
        }
    }

    // Credentials and limits come from env so secrets never show up in process listings.
    let auth = AuthConfig::from_env().unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2);
    });
    let mut limits = ServerLimits::default();
    if let Ok(v) = std::env::var("BLOODYDB_MAX_CONNECTIONS") {
        if let Ok(n) = v.parse() {
            limits.max_connections = n;
        }
    }
    if let Ok(v) = std::env::var("BLOODYDB_RATE_LIMIT") {
        if let Ok(n) = v.parse() {
            limits.max_requests_per_sec_per_tenant = n;
        }
    }

    let contract = AgentContract::new(dim);
    let svc = BloodyDbService::open(
        db_core::OsStorageIo,
        db_core::SystemClock,
        data_dir.clone(),
        0,
        contract,
        4_096,
    )
    .expect("open BloodyDB service");

    let server =
        db_server::HttpServer::bind_with_config(&addr, svc, auth, limits).unwrap_or_else(|e| {
            eprintln!("cannot listen on {addr}: {e} (set BLOODYDB_ADMIN_TOKEN or BLOODYDB_KEYS)");
            std::process::exit(1);
        });
    let bound = server.local_addr().expect("local_addr");
    println!(
        "bloodydb {} listening on http://{bound} (data_dir={}, vector_dim={dim})",
        env!("CARGO_PKG_VERSION"),
        data_dir.display()
    );
    server.serve_forever().expect("serve HTTP");
}

fn render_skill_md(version: &str) -> String {
    format!(
        "---\n\
name: bloodydb\n\
description: Query, store, branch, and stream AI agent memory with BloodyDB v{version}.\n\
---\n\n\
# BloodyDB Agent Skill (v{version})\n\n\
Use BloodyDB for persistent, tenant-isolated hybrid memory (BM25 + vector + graph + MVCC branches).\n\n\
## Endpoints\n\
- `GET /health` - liveness probe.\n\
- `GET /v1/contract` - inspect vector dimension, indexed attributes, RLS rules, and protected branches.\n\
- `POST /v1/records` - insert or update a memory record.\n\
- `POST /v1/flight/ingest` - batch-ingest records with a single WAL fsync.\n\
- `POST /v1/query` - hybrid BM25 + vector + recency + token-budget search.\n\
- `POST /v1/branches` / `DELETE /v1/branches/<id>` - O(1) copy-on-write MVCC branches.\n\
- `GET /v1/cdc/stream` and `GET /v1/ws` - live SSE and WebSocket change streams.\n\n\
## Safety Rules\n\
- Authenticate with `Authorization: Bearer <token>` using an agent-scoped key (`BLOODYDB_KEYS`).\n\
- Never mutate protected branches (`main` / `branch_id=0`) destructively without an admin token.\n\
- Use scratch branches for risky experiments and drop them when done.\n"
    )
}

fn run_skills(mut args: impl Iterator<Item = String>) {
    match args.next().as_deref() {
        Some("sync") => {
            let mut dir = PathBuf::from(".");
            while let Some(flag) = args.next() {
                match flag.as_str() {
                    "--dir" => {
                        if let Some(v) = args.next() {
                            dir = PathBuf::from(v);
                        }
                    }
                    other => {
                        eprintln!("unknown skills sync flag: {other}");
                        std::process::exit(2);
                    }
                }
            }
            if let Err(e) = std::fs::create_dir_all(&dir) {
                eprintln!("failed to create {}: {e}", dir.display());
                std::process::exit(1);
            }
            let target = dir.join("SKILL.md");
            let body = render_skill_md(env!("CARGO_PKG_VERSION"));
            if let Err(e) = std::fs::write(&target, body) {
                eprintln!("failed to write {}: {e}", target.display());
                std::process::exit(1);
            }
            println!("synced {}", target.display());
        }
        _ => {
            eprintln!("Usage: bloodydb skills sync [--dir PATH]");
            std::process::exit(2);
        }
    }
}

fn load_embeddings_file(
    path: &std::path::Path,
    limit: usize,
) -> std::io::Result<(usize, Vec<Vec<f32>>)> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let raw = std::fs::read(path)?;
    match ext.as_str() {
        // ANN-Benchmarks .fvecs: repeated [u32 dim_le][f32; dim]
        "fvecs" => {
            let mut pos = 0usize;
            let mut dim = 0usize;
            let mut out = Vec::new();
            while pos + 4 <= raw.len() && out.len() < limit {
                let d = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                if dim == 0 {
                    dim = d;
                } else if d != dim {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "inconsistent vector dimension in .fvecs",
                    ));
                }
                let bytes_len = d * 4;
                if pos + bytes_len > raw.len() {
                    break;
                }
                let mut v = Vec::with_capacity(d);
                for chunk in raw[pos..pos + bytes_len].as_chunks::<4>().0 {
                    v.push(f32::from_le_bytes(*chunk));
                }
                pos += bytes_len;
                out.push(v);
            }
            Ok((dim, out))
        }
        // Big-ANN .fbin: [u32 count_le][u32 dim_le][f32; count * dim]
        "fbin" => {
            if raw.len() < 8 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "truncated .fbin header",
                ));
            }
            let total = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
            let dim = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
            let take = total.min(limit);
            let mut pos = 8usize;
            let mut out = Vec::with_capacity(take);
            for _ in 0..take {
                let bytes_len = dim * 4;
                if pos + bytes_len > raw.len() {
                    break;
                }
                let mut v = Vec::with_capacity(dim);
                for chunk in raw[pos..pos + bytes_len].as_chunks::<4>().0 {
                    v.push(f32::from_le_bytes(*chunk));
                }
                pos += bytes_len;
                out.push(v);
            }
            Ok((dim, out))
        }
        // JSONL: one JSON object per line containing `"vector": [f32, ...]`
        _ => {
            let text = std::str::from_utf8(&raw).map_err(|e| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, format!("utf8 error: {e}"))
            })?;
            let mut dim = 0usize;
            let mut out = Vec::new();
            for line in text.lines() {
                if out.len() >= limit {
                    break;
                }
                let Some(key_pos) = line.find("\"vector\"") else {
                    continue;
                };
                let after_key = &line[key_pos + 8..];
                let Some(open) = after_key.find('[') else {
                    continue;
                };
                let after_open = &after_key[open + 1..];
                let Some(close) = after_open.find(']') else {
                    continue;
                };
                let v: Vec<f32> = after_open[..close]
                    .split(',')
                    .filter_map(|tok| tok.trim().parse::<f32>().ok())
                    .collect();
                if v.is_empty() {
                    continue;
                }
                if dim == 0 {
                    dim = v.len();
                } else if v.len() != dim {
                    continue;
                }
                out.push(v);
            }
            Ok((dim, out))
        }
    }
}

fn run_bench_recall(mut args: impl Iterator<Item = String>) {
    let mut dataset: Option<PathBuf> = None;
    let mut count = 5_000usize;
    let mut dim = 32usize;
    let mut queries = 30usize;
    let mut ef_base = 64usize;

    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--dataset" => {
                if let Some(v) = args.next() {
                    dataset = Some(PathBuf::from(v));
                }
            }
            "--count" => {
                if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                    count = v;
                }
            }
            "--dim" => {
                if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                    dim = v;
                }
            }
            "--queries" => {
                if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                    queries = v;
                }
            }
            "--ef-base" => {
                if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                    ef_base = v;
                }
            }
            other => {
                eprintln!("unknown bench-recall flag: {other}");
                std::process::exit(2);
            }
        }
    }

    let (actual_dim, vectors) = if let Some(path) = dataset.as_deref() {
        let (d, vecs) = load_embeddings_file(path, count).unwrap_or_else(|e| {
            eprintln!("failed to load dataset {}: {e}", path.display());
            std::process::exit(1);
        });
        println!(
            "loaded {} real embeddings (dim={d}) from {}",
            vecs.len(),
            path.display()
        );
        (d, vecs)
    } else {
        let vecs: Vec<Vec<f32>> = (0..count)
            .map(|i| normalized_vec(i as u64 + 1, dim))
            .collect();
        println!(
            "generated {} synthetic unit vectors (dim={dim})",
            vecs.len()
        );
        (dim, vecs)
    };

    if vectors.len() < 10 || actual_dim == 0 {
        eprintln!("need at least 10 non-empty vectors for Recall@10 benchmark");
        std::process::exit(1);
    }

    let n = vectors.len();
    let io = Arc::new(MemoryStorageIo::new());
    let clock = Arc::new(MockClock::new(100_000));
    let mut svc = BloodyDbService::open(
        io,
        clock,
        PathBuf::from("/bench_recall"),
        0,
        AgentContract::new(actual_dim),
        64,
    )
    .expect("open bench-recall service");
    let ctx = RequestContext {
        tenant_id: 1,
        agent_id: 1,
        admin_override: true,
    };

    for (i, v) in vectors.iter().enumerate() {
        let bucket = (i % 100) as u32;
        let rec = Record {
            id: (i + 1) as u64,
            lsn: 0,
            tenant_id: 1,
            agent_id: 1,
            session_id: 1,
            created_at_ns: 100_000 + i as u64,
            expires_at_ns: 0,
            importance: 1.0,
            attrs: vec![
                (1, AttrVal::Str(if bucket == 0 { "s1" } else { "o" }.into())),
                (
                    2,
                    AttrVal::Str(if bucket < 10 { "s10" } else { "o" }.into()),
                ),
                (
                    3,
                    AttrVal::Str(if bucket < 50 { "s50" } else { "o" }.into()),
                ),
            ]
            .into(),
            text: None,
            vector: Some(v.clone()),
            edges: Default::default(),
            blob_ref: None,
        };
        svc.put(&ctx, MAIN_BRANCH_ID, rec).expect("put");
    }

    // Measure first-search latency over unflushed memtable.
    let q0_vec = normalized_vec(777_777, actual_dim);
    let mut q0 = HybridQuery::new(MAIN_BRANCH_ID, 10);
    q0.vector_query = Some(q0_vec);
    q0.ef_base = ef_base;
    let t_first = Instant::now();
    let _ = svc.query(&ctx, q0).expect("first query");
    println!(
        "  first unflushed search (N={n}, dim={actual_dim}): {:.2} ms",
        t_first.elapsed().as_secs_f64() * 1_000.0
    );

    svc.flush(&ctx, MAIN_BRANCH_ID).expect("flush");

    let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    for (label, attr_key, attr_val, limit) in [
        ("1%", 1u32, "s1", 1usize),
        ("10%", 2u32, "s10", 10usize),
        ("50%", 3u32, "s50", 50usize),
    ] {
        let mut lats_us = Vec::with_capacity(queries);
        let mut recall_sum = 0.0f64;
        for qi in 0..queries {
            let qv = normalized_vec(900_000 + qi as u64, actual_dim);
            let mut exact: Vec<(u64, f32)> = vectors
                .iter()
                .enumerate()
                .filter(|(idx, _)| idx % 100 < limit)
                .map(|(idx, v)| ((idx + 1) as u64, dot(&qv, v)))
                .collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1));
            let truth: std::collections::HashSet<u64> =
                exact.iter().take(10).map(|(id, _)| *id).collect();

            let mut q = HybridQuery::new(MAIN_BRANCH_ID, 10);
            q.filter.tenant_id = Some(1);
            q.filter
                .attrs
                .push((attr_key, AttrVal::Str(attr_val.into())));
            q.vector_query = Some(qv);
            q.ef_base = ef_base;

            let t0 = Instant::now();
            let resp = svc.query(&ctx, q).expect("query");
            lats_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
            let got: std::collections::HashSet<u64> =
                resp.hits.iter().map(|h| h.record.id).collect();
            recall_sum += got.intersection(&truth).count() as f64 / truth.len().max(1) as f64;
        }
        lats_us.sort_by(|a, b| a.total_cmp(b));
        let p50 = lats_us[lats_us.len() / 2];
        let p99 = lats_us[(lats_us.len() * 99) / 100];
        let recall = recall_sum / queries as f64;
        println!(
            "  selectivity={label} | ef={ef_base} | p50={p50:.1} us | p99={p99:.1} us | Recall@10={recall:.4}"
        );
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("contract") => {
            let contract = AgentContract::new(1536);
            println!("{}", contract.to_json());
        }
        Some("demo") => run_demo(),
        Some("bench") => run_bench(),
        Some("bench-recall") => run_bench_recall(args),
        Some("serve") => run_serve(args),
        Some("skills") => run_skills(args),
        cmd => {
            println!("bloodydb {}", env!("CARGO_PKG_VERSION"));
            println!("Usage:");
            println!(
                "  bloodydb contract                               Print default contract.json"
            );
            println!("  bloodydb demo                                   Run end-to-end storage + hybrid + CDC + flush demo");
            println!("  bloodydb bench                                  Run SIMD, ACORN, and 5-stage hybrid micro-benchmarks");
            println!(
                "  bloodydb bench-recall [--dataset PATH] [--count N] [--dim D] [--ef-base EF]"
            );
            println!(
                "                  Run filtered Recall@10 + p50/p99 sweep (.fvecs/.fbin/.jsonl or synthetic)"
            );
            println!("  bloodydb serve [--addr ADDR] [--data-dir DIR] [--dim N]");
            println!(
                "                  Local HTTP + SSE CDC server (auth env required beyond loopback)"
            );
            println!(
                "  bloodydb skills sync [--dir PATH]               Write version-matched SKILL.md"
            );
            // A mistyped command must fail scripts; asking for help must not.
            if !matches!(cmd, None | Some("help" | "--help" | "-h" | "--version")) {
                std::process::exit(2);
            }
        }
    }
}
