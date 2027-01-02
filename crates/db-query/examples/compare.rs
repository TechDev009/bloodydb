//! BloodyDB side of `bench/compare.py`: same data files, same queries, one phase per process.
//!
//! `compare <load|query|durable|durable-buffered> <data-dir> <db-dir> [ef,ef,...]`; prints one
//! JSON object on stdout.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use db_core::{
    branch_flags, BranchPolicy, Durability, MemFilter, OsStorageIo, Record, SystemClock,
    MAIN_BRANCH_ID,
};
use db_query::{HybridCollection, HybridQuery};

type Collection = HybridCollection<Arc<OsStorageIo>, Arc<SystemClock>>;

const BATCH: usize = 1_000;
const TOP_K: usize = 10;

struct Data {
    dim: usize,
    vectors: Vec<f32>,
    queries: Vec<f32>,
    texts: Vec<String>,
    query_texts: Vec<String>,
    tenants: u32,
}

fn floats(path: &Path) -> Vec<f32> {
    fs::read(path)
        .expect("read vectors")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn lines(path: &Path) -> Vec<String> {
    fs::read_to_string(path)
        .expect("read text")
        .lines()
        .map(str::to_owned)
        .collect()
}

fn load_data(dir: &Path) -> Data {
    let meta = lines(&dir.join("meta.txt"));
    Data {
        dim: meta[0].parse().expect("dim"),
        tenants: meta[1].parse().expect("tenants"),
        vectors: floats(&dir.join("vectors.f32")),
        queries: floats(&dir.join("queries.f32")),
        texts: lines(&dir.join("texts.txt")),
        query_texts: lines(&dir.join("query_texts.txt")),
    }
}

fn open(db: &Path, dim: usize) -> Collection {
    let policy = BranchPolicy {
        branch_id: MAIN_BRANCH_ID,
        parent_branch_id: MAIN_BRANCH_ID,
        fork_lsn: 0,
        created_at_ns: 0,
        expires_at_ns: 0,
        tombstone_retention_ns: 0,
        flags: branch_flags::PROTECTED_PROD,
    };
    HybridCollection::open(
        Arc::new(OsStorageIo),
        Arc::new(SystemClock),
        PathBuf::from(db),
        0,
        policy,
        dim,
    )
    .expect("open collection")
}

fn record(data: &Data, i: usize) -> Record {
    Record {
        id: i as u64,
        lsn: 0,
        tenant_id: i as u32 % data.tenants,
        agent_id: 1,
        session_id: 1,
        created_at_ns: 1,
        expires_at_ns: 0,
        importance: 1.0,
        attrs: Default::default(),
        text: Some(data.texts[i].clone()),
        vector: Some(data.vectors[i * data.dim..(i + 1) * data.dim].to_vec()),
        edges: Default::default(),
        blob_ref: None,
    }
}

fn load(data: &Data, db: &Path) {
    let mut col = open(db, data.dim);
    let start = Instant::now();
    let n = data.texts.len();
    for from in (0..n).step_by(BATCH) {
        let batch = (from..n.min(from + BATCH))
            .map(|i| record(data, i))
            .collect();
        col.put_batch(MAIN_BRANCH_ID, batch).expect("put batch");
    }
    let insert_s = start.elapsed().as_secs_f64();
    col.shard_mut()
        .flush_memtable(MAIN_BRANCH_ID)
        .expect("flush");
    println!(
        "{{\"load_s\":{:.3},\"insert_s\":{insert_s:.3}}}",
        start.elapsed().as_secs_f64()
    );
}

/// Runs every query once untimed and once timed, returning per-query microseconds and result
/// ids as JSON.
fn measure(col: &Collection, count: usize, build: impl Fn(usize) -> HybridQuery) -> String {
    for i in 0..count {
        col.query(&build(i)).expect("warm-up query");
    }
    let mut micros = Vec::with_capacity(count);
    let mut ids = Vec::with_capacity(count);
    for i in 0..count {
        let q = build(i);
        let start = Instant::now();
        let res = col.query(&q).expect("query");
        micros.push(format!("{:.1}", start.elapsed().as_secs_f64() * 1e6));
        let row: Vec<String> = res.hits.iter().map(|h| h.record.id.to_string()).collect();
        ids.push(format!("[{}]", row.join(",")));
    }
    format!(
        "{{\"us\":[{}],\"ids\":[{}]}}",
        micros.join(","),
        ids.join(",")
    )
}

fn query(data: &Data, db: &Path, efs: &[usize]) {
    let start = Instant::now();
    let col = open(db, data.dim);
    let first = HybridQuery {
        vector_query: Some(data.queries[..data.dim].to_vec()),
        ..HybridQuery::new(MAIN_BRANCH_ID, TOP_K)
    };
    col.query(&first).expect("first query");
    let open_ms = start.elapsed().as_secs_f64() * 1e3;

    let count = data.query_texts.len();
    let vector = |i: usize| data.queries[i * data.dim..(i + 1) * data.dim].to_vec();
    let tenant = |i: usize| MemFilter {
        tenant_id: Some(i as u32 % data.tenants),
        ..MemFilter::default()
    };
    let at = |ef: usize| {
        let mut q = HybridQuery::new(MAIN_BRANCH_ID, TOP_K);
        q.ef_base = ef;
        q
    };
    // The first query of each tenant, before its filter is cached.
    let first_filtered: Vec<String> = (0..data.tenants as usize)
        .map(|i| {
            let q = HybridQuery {
                vector_query: Some(vector(i)),
                filter: tenant(i),
                ..at(efs[0])
            };
            let start = Instant::now();
            col.query(&q).expect("first filtered query");
            format!("{:.1}", start.elapsed().as_secs_f64() * 1e6)
        })
        .collect();
    let mut parts = vec![
        format!("\"open_ms\":{open_ms:.2}"),
        format!("\"filtered_first_us\":[{}]", first_filtered.join(",")),
    ];
    for &ef in efs {
        let plain = measure(&col, count, |i| HybridQuery {
            vector_query: Some(vector(i)),
            ..at(ef)
        });
        parts.push(format!("\"vector@{ef}\":{plain}"));
        let filtered = measure(&col, count, |i| HybridQuery {
            vector_query: Some(vector(i)),
            filter: tenant(i),
            ..at(ef)
        });
        parts.push(format!("\"filtered@{ef}\":{filtered}"));
    }
    let base = || HybridQuery::new(MAIN_BRANCH_ID, TOP_K);
    let text = measure(&col, count, |i| HybridQuery {
        text_query: Some(data.query_texts[i].clone()),
        ..base()
    });
    let hybrid = measure(&col, count, |i| HybridQuery {
        vector_query: Some(vector(i)),
        text_query: Some(data.query_texts[i].clone()),
        ..base()
    });
    parts.push(format!("\"text\":{text}"));
    parts.push(format!("\"hybrid\":{hybrid}"));
    println!("{{{}}}", parts.join(","));
}

fn durable(data: &Data, db: &Path, durability: Durability) {
    let mut col = open(db, data.dim);
    col.shard_mut()
        .set_durability(durability)
        .expect("set durability");
    let micros: Vec<String> = (0..300)
        .map(|i| {
            let rec = record(data, i);
            let start = Instant::now();
            col.put(MAIN_BRANCH_ID, rec).expect("put");
            format!("{:.1}", start.elapsed().as_secs_f64() * 1e6)
        })
        .collect();
    println!("{{\"durable_us\":[{}]}}", micros.join(","));
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, phase, data_dir, db_dir, rest @ ..] = args.as_slice() else {
        eprintln!("usage: compare <load|query|durable|durable-buffered> <data-dir> <db-dir> [efs]");
        std::process::exit(2);
    };
    let data = load_data(Path::new(data_dir));
    match phase.as_str() {
        "load" => load(&data, Path::new(db_dir)),
        "query" => {
            let efs: Vec<usize> = rest.first().map_or_else(
                || vec![64],
                |list| list.split(',').map(|ef| ef.parse().expect("ef")).collect(),
            );
            query(&data, Path::new(db_dir), &efs);
        }
        "durable" => durable(&data, Path::new(db_dir), Durability::Full),
        "durable-buffered" => durable(&data, Path::new(db_dir), Durability::Buffered),
        other => {
            eprintln!("unknown phase: {other}");
            std::process::exit(2);
        }
    }
}
