//! Each engine opens a whole database directory written by the other.
//!
//! Writes `golden_vectors/db_rust/<stage>/`, reads `golden_vectors/db_blood/<stage>/` (written by
//! `blood/cross_engine_tests.blood`). Both run the same workload, so both must read the same records.

use std::fs;
use std::path::{Path, PathBuf};

use db_core::{
    branch_flags, AttrVal, BranchPolicy, MockClock, OsStorageIo, Record, ShardEngine,
    WalFileHeader, WalWriter, MAIN_BRANCH_ID,
};

type Engine = ShardEngine<OsStorageIo, MockClock>;

/// `rotated` is Blood-only: Rust has no rotation without a flush.
const STAGES: [&str; 5] = ["flush", "reflush", "compact", "tail", "rotated"];

fn golden_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../golden_vectors")
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("bloodydb_cross_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn open(dir: &Path) -> db_core::Result<Engine> {
    let policy = BranchPolicy {
        branch_id: MAIN_BRANCH_ID,
        parent_branch_id: MAIN_BRANCH_ID,
        fork_lsn: 0,
        created_at_ns: 1000,
        expires_at_ns: 0,
        tombstone_retention_ns: 0,
        flags: branch_flags::PROTECTED_PROD,
    };
    ShardEngine::open(
        OsStorageIo,
        MockClock::new(1000),
        dir.to_path_buf(),
        0,
        policy,
    )
}

fn record(id: u64, text: &str) -> Record {
    Record {
        id,
        lsn: 0,
        tenant_id: 3,
        agent_id: 7,
        session_id: 42,
        created_at_ns: 1000 + id,
        expires_at_ns: 0,
        importance: 1.0,
        attrs: [(1, AttrVal::Str("agent_mem".into()))]
            .into_iter()
            .collect(),
        text: Some(text.to_owned()),
        vector: Some([1.0, 0.5, -0.25, 0.0].into_iter().collect()),
        edges: Default::default(),
        blob_ref: None,
    }
}

fn write_stage(dir: &Path, stage: usize) {
    let _ = fs::remove_dir_all(dir);
    let mut db = open(dir).unwrap();
    let first = vec![record(1, "one"), record(2, "two"), record(3, "three")];
    db.put_batch(MAIN_BRANCH_ID, first).unwrap();
    db.flush_memtable(MAIN_BRANCH_ID).unwrap();
    if stage >= 1 {
        db.put(MAIN_BRANCH_ID, record(2, "two v2")).unwrap();
        db.delete(MAIN_BRANCH_ID, 3).unwrap();
        db.put(MAIN_BRANCH_ID, record(4, "four")).unwrap();
        db.flush_memtable(MAIN_BRANCH_ID).unwrap();
    }
    if stage >= 2 {
        db.compact_l0_to_l1(MAIN_BRANCH_ID).unwrap().unwrap();
    }
    if stage >= 3 {
        db.put(MAIN_BRANCH_ID, record(5, "five")).unwrap();
    }
}

/// `(id, lsn, text)` of every visible record among the workload's ids.
fn visible(db: &Engine) -> Vec<(u64, u64, String)> {
    (1..=9)
        .filter_map(|id| db.get_owned(MAIN_BRANCH_ID, id, None).unwrap())
        .map(|r| (r.id, r.lsn, r.text.unwrap()))
        .collect()
}

fn expected(stage: usize) -> Vec<(u64, u64, String)> {
    let rows: &[(u64, u64, &str)] = match stage {
        0 => &[(1, 1, "one"), (2, 2, "two"), (3, 3, "three")],
        1 | 2 => &[(1, 1, "one"), (2, 4, "two v2"), (4, 6, "four")],
        3 => &[
            (1, 1, "one"),
            (2, 4, "two v2"),
            (4, 6, "four"),
            (5, 7, "five"),
        ],
        _ => &[
            (1, 1, "one"),
            (2, 4, "two v2"),
            (4, 6, "four"),
            (5, 7, "five"),
            (6, 8, "six"),
        ],
    };
    rows.iter()
        .map(|&(id, lsn, text)| (id, lsn, text.to_owned()))
        .collect()
}

#[test]
fn rust_reads_databases_written_by_either_engine() {
    for (stage, name) in STAGES.iter().enumerate().take(4) {
        let dir = golden_root().join("db_rust").join(name);
        write_stage(&dir, stage);
        let copy = scratch(&format!("rust_{name}"));
        copy_dir(&dir, &copy);
        assert_eq!(visible(&open(&copy).unwrap()), expected(stage), "{name}");
        fs::remove_dir_all(copy).unwrap();
    }

    for (stage, name) in STAGES.iter().enumerate() {
        let copy = scratch(&format!("blood_{name}"));
        copy_dir(&golden_root().join("db_blood").join(name), &copy);
        let mut db = open(&copy).unwrap();
        assert_eq!(visible(&db), expected(stage), "{name}");

        // Writing on top must not reuse a segment ID or lose what the other engine wrote.
        let lsn = db.put(MAIN_BRANCH_ID, record(9, "nine")).unwrap();
        db.flush_memtable(MAIN_BRANCH_ID).unwrap();
        let mut want = expected(stage);
        want.push((9, lsn, "nine".to_owned()));
        drop(db);
        assert_eq!(visible(&open(&copy).unwrap()), want, "{name} after write");
        fs::remove_dir_all(copy).unwrap();
    }
}

#[test]
fn missing_segment_is_an_error() {
    let dir = scratch("missing");
    write_stage(&dir, 0);
    fs::remove_dir_all(dir.join("seg_0_1")).unwrap();
    assert!(open(&dir).is_err());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn header_only_wal_left_by_a_crashed_flush_is_ignored() {
    let dir = scratch("stale_wal");
    write_stage(&dir, 0);
    let header = WalFileHeader {
        version: 1,
        shard_id: 0,
        flags: 0,
        file_seq: 3,
        base_lsn: 4,
        created_at_ns: 1000,
    };
    WalWriter::create(OsStorageIo, dir.join("wal_0_b0_3.log"), header).unwrap();

    let mut db = open(&dir).unwrap();
    assert_eq!(
        db.wal_file_path(MAIN_BRANCH_ID).unwrap(),
        dir.join("wal_0_b0_2.log")
    );
    db.put(MAIN_BRANCH_ID, record(4, "four")).unwrap();
    drop(db);
    assert_eq!(visible(&open(&dir).unwrap()).len(), 4);
    fs::remove_dir_all(dir).unwrap();
}
