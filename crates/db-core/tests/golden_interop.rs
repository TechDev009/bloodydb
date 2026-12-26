//! Cross-engine Rust <-> Blood Golden Binary Vector Interoperability Test.
//!
//! Generates canonical on-disk binaries for all 6 BloodyDB binary formats:
//! - `ADB_WAL1`  (`wal_0_1.log`)
//! - `ADB_BRN1`  (`branch_0.manifest`)
//! - `ADB_SEG1` / `ADB_REC1` / `ADB_ROR1` (`seg_1/{segment.meta,records.dat,meta.roar}`)
//! - `ADB_BM25`  (`text.bm25`)
//! - `ADB_VEC1`  (`vec.idx`)
//! - `ADB_CSR1`  (`graph.csr`)
//!
//! Writes them to `<repo>/golden_vectors/rust_out/`, and whenever `<repo>/golden_vectors/blood_out/`
//! exists, decodes every Blood-generated file with Rust readers AND asserts 100% byte-for-byte
//! equality.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use db_core::{
    branch_flags, encode_bm25_file, encode_csr_file, encode_segment_bundle, encode_vec_file,
    recover_wal_file, write_segment_bundle, AttrVal, Bm25SegmentReader, BranchPolicy, CsrEdge,
    CsrSegmentReader, Edge, ManifestLog, ManifestOp, OsStorageIo, Record, SegmentInput,
    SegmentReader, SegmentRef, VecRowInput, VecSegmentReader, WalFileHeader, WalOp, WalWriter,
    MAIN_BRANCH_ID,
};
use db_primitives::fnv1a_64_lower;

fn golden_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("golden_vectors")
}

fn canonical_record(id: u64, lsn: u64, tenant_id: u32, text: &str) -> Record {
    let mut rec = Record {
        id,
        lsn,
        tenant_id,
        agent_id: 7,
        session_id: 42,
        created_at_ns: 1000 + id,
        expires_at_ns: 0,
        importance: 1.0,
        attrs: Default::default(),
        text: Some(text.to_string()),
        vector: Some(vec![1.0, 0.5, -0.25, 0.0]),
        edges: Default::default(),
        blob_ref: None,
    };
    rec.attrs.push((1, AttrVal::Str("agent_mem".to_string())));
    rec.attrs.push((2, AttrVal::Uint(u64::from(tenant_id))));
    rec.edges.push(Edge {
        target_id: id + 100,
        kind: 1,
        weight: 0.75,
    });
    rec
}

fn canonical_policy() -> BranchPolicy {
    BranchPolicy {
        branch_id: MAIN_BRANCH_ID,
        parent_branch_id: MAIN_BRANCH_ID,
        fork_lsn: 0,
        created_at_ns: 100,
        expires_at_ns: 0,
        tombstone_retention_ns: 5000,
        flags: branch_flags::PROTECTED_PROD,
    }
}

fn write_rust_golden_vectors(out_dir: &Path) {
    let _ = fs::remove_dir_all(out_dir);
    fs::create_dir_all(out_dir).expect("mkdir rust_out");
    let io = OsStorageIo;

    // 1. ADB_WAL1 (`wal_0_1.log`)
    let wal_path = out_dir.join("wal_0_1.log");
    let hdr = WalFileHeader {
        version: 1,
        shard_id: 0,
        flags: 0,
        file_seq: 1,
        base_lsn: 1,
        created_at_ns: 12345,
    };
    let mut w = WalWriter::create(io, wal_path, hdr).expect("create wal");
    let r1 = canonical_record(1, 1, 10, "golden wal one");
    let r2 = canonical_record(2, 2, 10, "golden wal two");
    let p1 = postcard::to_allocvec(&r1).expect("encode r1");
    let p2 = postcard::to_allocvec(&r2).expect("encode r2");
    w.stage_record(WalOp::Put, 0, p1).expect("stage 1");
    w.stage_record(WalOp::Put, 1, p2).expect("stage 2");
    let durable = w.commit_batch().expect("commit wal");
    assert_eq!(durable, 2);

    // 2. ADB_BRN1 (`branch_0.manifest`)
    let mpath = out_dir.join("branch_0.manifest");
    let mut mlog = ManifestLog::open_or_create(io, mpath, canonical_policy()).expect("manifest");
    mlog.append(ManifestOp::AddSegment(SegmentRef {
        segment_id: 1,
        level: 0,
        min_lsn: 1,
        max_lsn: 2,
        record_count: 2,
    }))
    .expect("add seg");
    mlog.append(ManifestOp::Checkpoint { checkpoint_lsn: 2 })
        .expect("checkpoint");

    // 3. Immutable Segment Bundle (`ADB_SEG1` / `ADB_REC1` / `ADB_ROR1`)
    let seg_inputs = vec![
        SegmentInput {
            record_id: 1,
            lsn: 1,
            tombstone: false,
            record: Some(std::sync::Arc::new(r1)),
        },
        SegmentInput {
            record_id: 2,
            lsn: 2,
            tombstone: false,
            record: Some(std::sync::Arc::new(r2)),
        },
    ];
    let bundle = encode_segment_bundle(1, 0, seg_inputs).expect("encode seg");
    write_segment_bundle(&io, &out_dir.join("seg_1"), &bundle).expect("write seg");

    // 4. text.bm25 (`ADB_BM25`)
    let mut postings: BTreeMap<u64, Vec<(u32, u16)>> = BTreeMap::new();
    postings.insert(fnv1a_64_lower("bloodydb"), vec![(0, 1), (1, 2)]);
    postings.insert(fnv1a_64_lower("blood"), vec![(1, 1)]);
    postings.insert(fnv1a_64_lower("wal"), vec![(0, 1)]);
    let bm25_bytes = encode_bm25_file(&[2, 3], &postings).expect("encode bm25");
    fs::write(out_dir.join("text.bm25"), &bm25_bytes).expect("write bm25");

    // 5. vec.idx (`ADB_VEC1`)
    let v0 = [1.0f32, 0.5, -0.25, 0.0];
    let v1 = [-0.5f32, 0.25, 0.75, 1.0];
    let vec_rows = vec![
        VecRowInput::from_f32_slice(Some(&v0), 4),
        VecRowInput::from_f32_slice(Some(&v1), 4),
    ];
    let vec_bytes = encode_vec_file(4, &vec_rows).expect("encode vec");
    fs::write(out_dir.join("vec.idx"), &vec_bytes).expect("write vec");

    // 6. graph.csr (`ADB_CSR1`)
    let fwd = vec![
        vec![CsrEdge {
            target_record_id: 2,
            edge_kind: 1,
            flags: 0,
            weight: 0.75,
        }],
        vec![],
    ];
    let rev = vec![
        vec![],
        vec![CsrEdge {
            target_record_id: 1,
            edge_kind: 1,
            flags: 0,
            weight: 0.75,
        }],
    ];
    let csr_bytes = encode_csr_file(&fwd, &rev).expect("encode csr");
    fs::write(out_dir.join("graph.csr"), &csr_bytes).expect("write csr");
}

#[test]
fn rust_blood_golden_binary_interop() {
    let root = golden_root();
    let rust_dir = root.join("rust_out");
    let blood_dir = root.join("blood_out");

    write_rust_golden_vectors(&rust_dir);

    // If Blood has generated its golden vectors, decode every file in Rust AND check exact bytes.
    if blood_dir.exists() {
        let io = OsStorageIo;
        let files = [
            "wal_0_1.log",
            "branch_0.manifest",
            "seg_1/records.dat",
            "seg_1/meta.roar",
            "seg_1/segment.meta",
            "text.bm25",
            "vec.idx",
            "graph.csr",
        ];
        for rel in files {
            let r_bytes =
                fs::read(rust_dir.join(rel)).unwrap_or_else(|e| panic!("read rust {rel}: {e}"));
            let b_bytes =
                fs::read(blood_dir.join(rel)).unwrap_or_else(|e| panic!("read blood {rel}: {e}"));
            assert_eq!(
                r_bytes,
                b_bytes,
                "BYTE MISMATCH between Rust and Blood for {rel} (rust_len={}, blood_len={})",
                r_bytes.len(),
                b_bytes.len()
            );
        }

        // Also explicitly decode Blood-written files via Rust readers
        let wal_rep = recover_wal_file(&io, &blood_dir.join("wal_0_1.log"), 0, true)
            .expect("rust decode blood wal");
        assert_eq!(wal_rep.frames.len(), 2);
        let decoded_r1: Record =
            postcard::from_bytes(&wal_rep.frames[0].payload).expect("postcard r1");
        assert_eq!(decoded_r1.id, 1);
        assert_eq!(decoded_r1.text.as_deref(), Some("golden wal one"));

        let mlog = ManifestLog::open_or_create(
            io,
            blood_dir.join("branch_0.manifest"),
            canonical_policy(),
        )
        .expect("rust decode blood manifest");
        assert_eq!(mlog.state().checkpoint_lsn, 2);

        let seg =
            SegmentReader::open(&io, &blood_dir.join("seg_1")).expect("rust decode blood seg");
        assert_eq!(seg.meta.record_count, 2);

        let bm25 = Bm25SegmentReader::open(&io, &blood_dir.join("text.bm25"))
            .expect("rust decode blood bm25");
        assert_eq!(bm25.postings(fnv1a_64_lower("bloodydb")).len(), 2);

        let vidx = VecSegmentReader::open(&io, &blood_dir.join("vec.idx"))
            .expect("rust decode blood vec.idx");
        assert!(vidx.int8_row(0).is_some());
        assert!(vidx.f16_row(1).is_some());

        let csr = CsrSegmentReader::open(&io, &blood_dir.join("graph.csr"))
            .expect("rust decode blood graph.csr");
        assert_eq!(csr.fwd_edges(0).len(), 1);
        assert_eq!(csr.rev_edges(1).len(), 1);
    }
}
