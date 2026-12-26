//! Immutable Segment Bundle writer and zero-copy slice reader (`ADB_SEG1`, `ADB_REC1`, `ADB_ROR1`,
//! plus optional `ADB_BM25`, `ADB_VEC1`, and `ADB_CSR1` companion indexes).
//!
//! Matches the exact byte layouts in `docs/STORAGE_FORMAT.md`. All multi-byte integers are
//! little-endian and decoded via bounds-checked helpers (zero `unsafe`).

use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

use db_index::{VectorIndex, EXACT_SIMD_SCAN_THRESHOLD};
use db_primitives::roaring::RoaringBitmap;
use db_primitives::{
    align_up, blake3_digest, checksum_crc32, fnv1a_64_lower, read_u32_le, read_u64_le, IndexBacking,
};

use crate::companions::{
    encode_bm25_file, encode_csr_file, Bm25SegmentReader, CsrEdge, CsrSegmentReader, VecFile,
    VecRowInput, VecSegmentReader,
};
use crate::error::{DbError, Result};
use crate::io::StorageIo;
use crate::memtable::hash_attr;
use crate::record::Record;

/// Queries sampled to judge a freshly built graph, and the recall below which it is discarded.
const GRAPH_SAMPLE: usize = 64;
const GRAPH_MIN_RECALL: f64 = 0.95;

pub const SEG_META_MAGIC: &[u8; 8] = b"ADB_SEG1";
pub const RECORDS_MAGIC: &[u8; 8] = b"ADB_REC1";
pub const ROARING_MAGIC: &[u8; 8] = b"ADB_ROR1";

pub const SEG_META_HEADER_LEN: usize = 72;
pub const SEG_FILE_ENTRY_LEN: usize = 48;
pub const RECORDS_HEADER_LEN: usize = 64;
pub const ID_INDEX_ENTRY_LEN: usize = 16;
pub const ROW_META_LEN: usize = 48;
pub const ROARING_HEADER_LEN: usize = 16;
pub const ROARING_DIR_ENTRY_LEN: usize = 16;

pub const FILE_KIND_RECORDS: u8 = 1;
pub const FILE_KIND_ROARING: u8 = 2;
pub const FILE_KIND_BM25: u8 = 3;
pub const FILE_KIND_VEC: u8 = 4;
pub const FILE_KIND_CSR: u8 = 5;

/// Entry inside `segment.meta`'s `FileTable`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentFileEntry {
    pub file_kind: u8,
    pub byte_len: u64,
    pub blake3: [u8; 32],
}

/// Decoded `segment.meta` (`ADB_SEG1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentMeta {
    pub segment_id: u64,
    pub min_lsn: u64,
    pub max_lsn: u64,
    pub min_ts_ns: u64,
    pub max_ts_ns: u64,
    pub record_count: u32,
    pub level: u8,
    pub live_bytes: u64,
    pub files: Vec<SegmentFileEntry>,
}

/// Input entry to flush into an immutable segment bundle.
#[derive(Debug, Clone)]
pub struct SegmentInput {
    pub record_id: u64,
    pub lsn: u64,
    pub tombstone: bool,
    /// Shared with the memtable, so a flush does not copy every record.
    pub record: Option<Arc<Record>>,
}

/// Fixed 48-byte metadata row returned by `SegmentReader::row_meta`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowMeta {
    pub record_id: u64,
    pub lsn: u64,
    pub created_at_ns: u64,
    pub expires_at_ns: u64,
    pub tenant_id: u32,
    pub agent_id: u32,
    pub payload_off: u32,
    pub payload_len: u32,
}

/// Encoded companion files for an immutable Segment Bundle.
#[derive(Debug, Clone)]
pub struct EncodedSegmentBundle {
    pub meta: SegmentMeta,
    pub meta_bytes: Vec<u8>,
    pub records_bytes: Vec<u8>,
    pub roaring_bytes: Vec<u8>,
    pub bm25_bytes: Option<Vec<u8>>,
    pub vec_bytes: Option<Vec<u8>>,
    pub csr_bytes: Option<Vec<u8>>,
}

/// Vector rows quantized per parallel pass while writing `vec.idx`.
const VEC_ROWS_PER_PASS: usize = 4096;

/// Builds `records.dat`, `meta.roar`, optional `text.bm25`/`vec.idx`/`graph.csr`, and `segment.meta`.
pub fn encode_segment_bundle(
    segment_id: u64,
    level: u8,
    entries: Vec<SegmentInput>,
) -> Result<EncodedSegmentBundle> {
    let (mut records_bytes, mut roaring_bytes) = (Vec::new(), Vec::new());
    let (mut bm25_bytes, mut vec_bytes, mut csr_bytes) = (None, None, None);
    let (meta, meta_bytes) = encode_segment(segment_id, level, entries, |file_kind, bytes| {
        match file_kind {
            FILE_KIND_RECORDS => records_bytes = bytes,
            FILE_KIND_ROARING => roaring_bytes = bytes,
            FILE_KIND_BM25 => bm25_bytes = Some(bytes),
            FILE_KIND_VEC => vec_bytes = Some(bytes),
            _ => csr_bytes = Some(bytes),
        }
        Ok(())
    })?;
    Ok(EncodedSegmentBundle {
        meta,
        meta_bytes,
        records_bytes,
        roaring_bytes,
        bm25_bytes,
        vec_bytes,
        csr_bytes,
    })
}

/// Encodes a segment into `seg_dir`, writing and freeing each file as soon as it is built, so the
/// files are never all in memory together. `segment.meta` is written last. The bytes are those of
/// `encode_segment_bundle`.
pub fn write_segment<I: StorageIo>(
    io: &I,
    seg_dir: &Path,
    segment_id: u64,
    level: u8,
    entries: Vec<SegmentInput>,
) -> Result<SegmentMeta> {
    let written = encode_segment(segment_id, level, entries, |file_kind, bytes| {
        write_file(io, &seg_dir.join(file_name(file_kind)), &bytes)
    })
    .and_then(|(meta, meta_bytes)| {
        write_file(io, &seg_dir.join("segment.meta"), &meta_bytes)?;
        Ok(meta)
    });
    if written.is_err() {
        // Nothing references a segment that was not finished; the first error is the one to report.
        let _ = io.remove_dir_all(seg_dir);
    }
    written
}

fn file_name(file_kind: u8) -> &'static str {
    match file_kind {
        FILE_KIND_RECORDS => "records.dat",
        FILE_KIND_ROARING => "meta.roar",
        FILE_KIND_BM25 => "text.bm25",
        FILE_KIND_VEC => "vec.idx",
        _ => "graph.csr",
    }
}

fn write_file<I: StorageIo>(io: &I, path: &Path, bytes: &[u8]) -> Result<()> {
    io.write_at(path, 0, bytes)?;
    io.sync_file(path)?;
    Ok(())
}

/// Hands each file to `emit` once it is built, and records its size and digest for the metadata.
fn hand_over(
    files: &mut Vec<SegmentFileEntry>,
    emit: &mut impl FnMut(u8, Vec<u8>) -> Result<()>,
    file_kind: u8,
    bytes: Vec<u8>,
) -> Result<()> {
    files.push(SegmentFileEntry {
        file_kind,
        byte_len: bytes.len() as u64,
        blake3: blake3_digest(&bytes),
    });
    emit(file_kind, bytes)
}

fn encode_segment(
    segment_id: u64,
    level: u8,
    mut entries: Vec<SegmentInput>,
    mut emit: impl FnMut(u8, Vec<u8>) -> Result<()>,
) -> Result<(SegmentMeta, Vec<u8>)> {
    entries.sort_unstable_by(|a, b| a.record_id.cmp(&b.record_id).then(b.lsn.cmp(&a.lsn)));
    let record_count = entries.len();
    let record_count_u32 = u32::try_from(record_count)
        .map_err(|_| DbError::Codec("segment record_count overflows u32".into()))?;

    let mut min_lsn = u64::MAX;
    let mut max_lsn = 0u64;
    let mut min_ts_ns = u64::MAX;
    let mut max_ts_ns = 0u64;

    // `records.dat` is written straight into its final buffer: the header and the two fixed-width
    // tables first, filled in place, then the payload arena.
    let id_index_off = RECORDS_HEADER_LEN;
    let row_meta_off = id_index_off + record_count * ID_INDEX_ENTRY_LEN;
    let arena_off = row_meta_off + record_count * ROW_META_LEN;
    let mut arena_bound = 0usize;
    for rec in entries.iter().filter_map(|e| e.record.as_deref()) {
        arena_bound += align_up(
            postcard::experimental::serialized_size(rec)
                .map_err(|e| DbError::Codec(format!("record encode failed: {e}")))?,
            8,
        );
    }
    let mut records_bytes = Vec::with_capacity(arena_off + arena_bound + 4);
    records_bytes.resize(arena_off, 0u8);
    let mut roar_map: BTreeMap<u64, RoaringBitmap> = BTreeMap::new();

    for (idx, entry) in entries.iter().enumerate() {
        let row_idx = idx as u32;
        min_lsn = min_lsn.min(entry.lsn);
        max_lsn = max_lsn.max(entry.lsn);

        let flags = u32::from(entry.tombstone);
        let id_at = id_index_off + idx * ID_INDEX_ENTRY_LEN;
        let id_slot = &mut records_bytes[id_at..id_at + ID_INDEX_ENTRY_LEN];
        id_slot[0..8].copy_from_slice(&entry.record_id.to_le_bytes());
        id_slot[8..12].copy_from_slice(&row_idx.to_le_bytes());
        id_slot[12..16].copy_from_slice(&flags.to_le_bytes());

        let (created_at_ns, expires_at_ns, tenant_id, agent_id, payload_off, payload_len) =
            if let Some(rec) = &entry.record {
                min_ts_ns = min_ts_ns.min(rec.created_at_ns);
                max_ts_ns = max_ts_ns.max(rec.created_at_ns);

                for (k, v) in &rec.attrs {
                    let h = hash_attr(*k, v);
                    roar_map.entry(h).or_default().insert(row_idx);
                }

                let aligned = align_up(records_bytes.len() - arena_off, 8);
                records_bytes.resize(arena_off + aligned, 0);
                let off = u32::try_from(aligned)
                    .map_err(|_| DbError::Codec("segment arena offset overflows u32".into()))?;
                records_bytes = postcard::to_extend(&**rec, records_bytes)
                    .map_err(|e| DbError::Codec(format!("record encode failed: {e}")))?;
                let len = u32::try_from(records_bytes.len() - arena_off - aligned)
                    .map_err(|_| DbError::Codec("record payload overflows u32".into()))?;
                (
                    rec.created_at_ns,
                    rec.expires_at_ns,
                    rec.tenant_id,
                    rec.agent_id,
                    off,
                    len,
                )
            } else {
                (0, 0, 0, 0, 0, 0)
            };

        let meta_at = row_meta_off + idx * ROW_META_LEN;
        let meta_slot = &mut records_bytes[meta_at..meta_at + ROW_META_LEN];
        meta_slot[0..8].copy_from_slice(&entry.record_id.to_le_bytes());
        meta_slot[8..16].copy_from_slice(&entry.lsn.to_le_bytes());
        meta_slot[16..24].copy_from_slice(&created_at_ns.to_le_bytes());
        meta_slot[24..32].copy_from_slice(&expires_at_ns.to_le_bytes());
        meta_slot[32..36].copy_from_slice(&tenant_id.to_le_bytes());
        meta_slot[36..40].copy_from_slice(&agent_id.to_le_bytes());
        meta_slot[40..44].copy_from_slice(&payload_off.to_le_bytes());
        meta_slot[44..48].copy_from_slice(&payload_len.to_le_bytes());
    }

    if record_count == 0 {
        min_lsn = 0;
        min_ts_ns = 0;
    } else if min_ts_ns == u64::MAX {
        min_ts_ns = 0;
    }

    // Pad the payload arena to 8 bytes, then fill in the header.
    let arena_len = align_up(records_bytes.len() - arena_off, 8);
    records_bytes.resize(arena_off + arena_len, 0);
    let arena_len = arena_len as u64;
    let header = &mut records_bytes[..RECORDS_HEADER_LEN];
    header[0..8].copy_from_slice(RECORDS_MAGIC);
    header[8..12].copy_from_slice(&record_count_u32.to_le_bytes());
    header[16..24].copy_from_slice(&(id_index_off as u64).to_le_bytes());
    header[24..32].copy_from_slice(&(row_meta_off as u64).to_le_bytes());
    header[32..40].copy_from_slice(&(arena_off as u64).to_le_bytes());
    header[40..48].copy_from_slice(&arena_len.to_le_bytes());
    let rec_crc = checksum_crc32(&records_bytes);
    records_bytes.extend_from_slice(&rec_crc.to_le_bytes());
    let mut files = Vec::new();
    hand_over(&mut files, &mut emit, FILE_KIND_RECORDS, records_bytes)?;

    // Assemble meta.roar (`ADB_ROR1`).
    let key_count_u32 = u32::try_from(roar_map.len())
        .map_err(|_| DbError::Codec("roaring key_count overflows u32".into()))?;
    let mut dir_bytes = Vec::with_capacity(roar_map.len() * ROARING_DIR_ENTRY_LEN);
    let mut blob_bytes = Vec::new();
    let payloads_base = ROARING_HEADER_LEN + roar_map.len() * ROARING_DIR_ENTRY_LEN;

    for (hash, bitmap) in &roar_map {
        let rel_off = payloads_base + blob_bytes.len();
        let before = blob_bytes.len();
        bitmap
            .serialize_into(&mut blob_bytes)
            .map_err(|e| DbError::Codec(format!("roaring serialize failed: {e}")))?;
        let blob_len = blob_bytes.len() - before;
        let off_u32 = u32::try_from(rel_off)
            .map_err(|_| DbError::Codec("roaring offset overflows u32".into()))?;
        let len_u32 = u32::try_from(blob_len)
            .map_err(|_| DbError::Codec("roaring blob len overflows u32".into()))?;
        dir_bytes.extend_from_slice(&hash.to_le_bytes());
        dir_bytes.extend_from_slice(&off_u32.to_le_bytes());
        dir_bytes.extend_from_slice(&len_u32.to_le_bytes());
    }

    let mut roaring_bytes = Vec::with_capacity(payloads_base + blob_bytes.len());
    roaring_bytes.extend_from_slice(ROARING_MAGIC);
    roaring_bytes.extend_from_slice(&record_count_u32.to_le_bytes());
    roaring_bytes.extend_from_slice(&key_count_u32.to_le_bytes());
    debug_assert_eq!(roaring_bytes.len(), ROARING_HEADER_LEN);
    roaring_bytes.extend_from_slice(&dir_bytes);
    roaring_bytes.extend_from_slice(&blob_bytes);
    hand_over(&mut files, &mut emit, FILE_KIND_ROARING, roaring_bytes)?;

    // Assemble optional companion indexes (`text.bm25`, `vec.idx`, `graph.csr`).
    let has_text = entries
        .iter()
        .any(|e| e.record.as_ref().and_then(|r| r.text.as_ref()).is_some());
    let encode_bm25 = || -> Result<Option<Vec<u8>>> {
        if !has_text {
            return Ok(None);
        }
        let mut doc_lens = Vec::with_capacity(record_count);
        let mut postings_map: BTreeMap<u64, Vec<(u32, u16)>> = BTreeMap::new();
        for (idx, entry) in entries.iter().enumerate() {
            let row_idx = idx as u32;
            if let Some(text) = entry.record.as_ref().and_then(|r| r.text.as_deref()) {
                let mut term_counts: HashMap<u64, u16> = HashMap::new();
                let mut dl = 0u16;
                for tok in text.split(|c: char| !c.is_alphanumeric()) {
                    if tok.is_empty() {
                        continue;
                    }
                    dl = dl.saturating_add(1);
                    let h = fnv1a_64_lower(tok);
                    let entry_tf = term_counts.entry(h).or_insert(0);
                    *entry_tf = entry_tf.saturating_add(1);
                }
                doc_lens.push(dl);
                for (h, tf) in term_counts {
                    postings_map.entry(h).or_default().push((row_idx, tf));
                }
            } else {
                doc_lens.push(0);
            }
        }
        Ok(Some(encode_bm25_file(&doc_lens, &postings_map)?))
    };

    let vec_dim = entries
        .iter()
        .filter_map(|e| e.record.as_ref().and_then(|r| r.vector.as_ref()))
        .find(|v| !v.is_empty())
        .map_or(0, Vec::len);
    let encode_vec = || -> Result<Option<Vec<u8>>> {
        if vec_dim == 0 {
            return Ok(None);
        }
        let dim_u16 = u16::try_from(vec_dim)
            .map_err(|_| DbError::Codec("vector dim overflows u16".into()))?;
        // The graph first: building it takes its own copy of the vectors, freed before the file's.
        let graph = encode_graph(&entries, vec_dim);
        let spare = graph.as_ref().map_or(0, Vec::len);
        let mut file = VecFile::new(dim_u16, record_count, spare)?;
        // Quantized a slice of rows at a time, so they never all exist twice.
        for (chunk, rows) in entries.chunks(VEC_ROWS_PER_PASS).enumerate() {
            let quantized: Vec<VecRowInput> = rows
                .par_iter()
                .map(|e| {
                    let v = e.record.as_ref().and_then(|r| r.vector.as_deref());
                    VecRowInput::from_f32_slice(v, vec_dim)
                })
                .collect();
            for (at, row) in quantized.iter().enumerate() {
                file.put(chunk * VEC_ROWS_PER_PASS + at, row);
            }
        }
        let mut bytes = file.finish();
        // The file ends at `hnsw_off`, where the optional graph tail belongs.
        if let Some(graph) = graph {
            bytes.extend_from_slice(&graph);
        }
        Ok(Some(bytes))
    };
    let (bm25_bytes, vec_bytes) = rayon::join(encode_bm25, encode_vec);
    if let Some(bytes) = bm25_bytes? {
        hand_over(&mut files, &mut emit, FILE_KIND_BM25, bytes)?;
    }
    if let Some(bytes) = vec_bytes? {
        hand_over(&mut files, &mut emit, FILE_KIND_VEC, bytes)?;
    }

    let has_edges = entries
        .iter()
        .any(|e| e.record.as_ref().is_some_and(|r| !r.edges.is_empty()));
    if has_edges {
        let mut id_to_row: HashMap<u64, usize> = HashMap::with_capacity(record_count);
        for (idx, entry) in entries.iter().enumerate() {
            id_to_row.entry(entry.record_id).or_insert(idx);
        }
        let mut fwd = vec![Vec::new(); record_count];
        let mut rev = vec![Vec::new(); record_count];
        for (idx, entry) in entries.iter().enumerate() {
            if let Some(rec) = &entry.record {
                for edge in &rec.edges {
                    fwd[idx].push(CsrEdge {
                        target_record_id: edge.target_id,
                        edge_kind: edge.kind,
                        flags: 0,
                        weight: edge.weight,
                    });
                    if let Some(&target_row) = id_to_row.get(&edge.target_id) {
                        rev[target_row].push(CsrEdge {
                            target_record_id: rec.id,
                            edge_kind: edge.kind,
                            flags: 1,
                            weight: edge.weight,
                        });
                    }
                }
            }
        }
        let bytes = encode_csr_file(&fwd, &rev)?;
        hand_over(&mut files, &mut emit, FILE_KIND_CSR, bytes)?;
    }

    let live_bytes = arena_len;
    let meta = SegmentMeta {
        segment_id,
        min_lsn,
        max_lsn,
        min_ts_ns,
        max_ts_ns,
        record_count: record_count_u32,
        level,
        live_bytes,
        files,
    };
    let meta_bytes = encode_segment_meta(&meta)?;

    Ok((meta, meta_bytes))
}

/// Builds the frozen HNSW tail of `vec.idx`, or nothing when the segment is better scanned: too
/// few vectors for a graph ever to be read, or data the graph cannot navigate.
///
/// Node ids are row indexes, so rows without a usable vector still take a node, one that nothing
/// links to.
fn encode_graph(entries: &[SegmentInput], dim: usize) -> Option<Vec<u8>> {
    let vectors: Vec<Option<&[f32]>> = entries
        .iter()
        .map(|e| {
            let vector = e.record.as_ref().and_then(|r| r.vector.as_deref());
            vector.filter(|v| v.len() == dim)
        })
        .collect();
    let count = vectors.iter().flatten().count();
    if count as u64 <= EXACT_SIMD_SCAN_THRESHOLD {
        return None;
    }
    let mut index = VectorIndex::new(dim);
    let first = index.insert_batch(&vectors);
    let linked: RoaringBitmap = (first..)
        .zip(&vectors)
        .filter_map(|(row, v)| v.map(|_| row))
        .collect();
    let sample: Vec<u32> = linked.iter().step_by(count / GRAPH_SAMPLE).collect();
    (index.graph_recall(&sample, &linked) >= GRAPH_MIN_RECALL)
        .then(|| index.export_frozen_hnsw_tail())
}

/// Writes an encoded segment bundle to `seg_dir` via `StorageIo`, syncing each file and writing
/// `segment.meta` last.
pub fn write_segment_bundle<I: StorageIo>(
    io: &I,
    seg_dir: &Path,
    bundle: &EncodedSegmentBundle,
) -> Result<()> {
    let rec_path = seg_dir.join("records.dat");
    io.write_at(&rec_path, 0, &bundle.records_bytes)?;
    io.sync_file(&rec_path)?;

    let roar_path = seg_dir.join("meta.roar");
    io.write_at(&roar_path, 0, &bundle.roaring_bytes)?;
    io.sync_file(&roar_path)?;

    if let Some(bm25) = &bundle.bm25_bytes {
        let p = seg_dir.join("text.bm25");
        io.write_at(&p, 0, bm25)?;
        io.sync_file(&p)?;
    }
    if let Some(vec_idx) = &bundle.vec_bytes {
        let p = seg_dir.join("vec.idx");
        io.write_at(&p, 0, vec_idx)?;
        io.sync_file(&p)?;
    }
    if let Some(csr) = &bundle.csr_bytes {
        let p = seg_dir.join("graph.csr");
        io.write_at(&p, 0, csr)?;
        io.sync_file(&p)?;
    }

    let meta_path = seg_dir.join("segment.meta");
    io.write_at(&meta_path, 0, &bundle.meta_bytes)?;
    io.sync_file(&meta_path)?;
    Ok(())
}

pub fn encode_segment_meta(meta: &SegmentMeta) -> Result<Vec<u8>> {
    let file_count = u8::try_from(meta.files.len())
        .map_err(|_| DbError::Codec("segment file_count overflows u8".into()))?;
    let mut out =
        Vec::with_capacity(SEG_META_HEADER_LEN + meta.files.len() * SEG_FILE_ENTRY_LEN + 4);
    out.extend_from_slice(SEG_META_MAGIC);
    out.extend_from_slice(&meta.segment_id.to_le_bytes());
    out.extend_from_slice(&meta.min_lsn.to_le_bytes());
    out.extend_from_slice(&meta.max_lsn.to_le_bytes());
    out.extend_from_slice(&meta.min_ts_ns.to_le_bytes());
    out.extend_from_slice(&meta.max_ts_ns.to_le_bytes());
    out.extend_from_slice(&meta.record_count.to_le_bytes());
    out.push(meta.level);
    out.push(file_count);
    out.extend_from_slice(&0u16.to_le_bytes()); // _pad
    out.extend_from_slice(&meta.live_bytes.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // _reserved
    debug_assert_eq!(out.len(), SEG_META_HEADER_LEN);

    for f in &meta.files {
        out.push(f.file_kind);
        out.extend_from_slice(&[0u8; 7]);
        out.extend_from_slice(&f.byte_len.to_le_bytes());
        out.extend_from_slice(&f.blake3);
    }
    let crc = checksum_crc32(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(out)
}

pub fn decode_segment_meta(bytes: &[u8]) -> Result<SegmentMeta> {
    if bytes.len() < SEG_META_HEADER_LEN + 4 {
        return Err(DbError::Codec("segment.meta too short".into()));
    }
    if &bytes[0..8] != SEG_META_MAGIC {
        return Err(DbError::Codec("invalid segment.meta magic".into()));
    }
    let file_count = bytes[53] as usize;
    let expected_len = SEG_META_HEADER_LEN + file_count * SEG_FILE_ENTRY_LEN + 4;
    if bytes.len() != expected_len {
        return Err(DbError::Codec(format!(
            "segment.meta size mismatch: got {}, expected {expected_len}",
            bytes.len()
        )));
    }
    let stored_crc = read_u32_le(bytes, bytes.len() - 4)
        .ok_or_else(|| DbError::Codec("missing segment.meta crc".into()))?;
    let calc_crc = checksum_crc32(&bytes[..bytes.len() - 4]);
    if stored_crc != calc_crc {
        return Err(DbError::Codec("segment.meta CRC32 mismatch".into()));
    }

    let mut files = Vec::with_capacity(file_count);
    for i in 0..file_count {
        let base = SEG_META_HEADER_LEN + i * SEG_FILE_ENTRY_LEN;
        let file_kind = bytes[base];
        let byte_len = read_u64_le(bytes, base + 8)
            .ok_or_else(|| DbError::Codec("corrupt FileTable byte_len".into()))?;
        let mut blake3_bytes = [0u8; 32];
        blake3_bytes.copy_from_slice(&bytes[base + 16..base + 48]);
        files.push(SegmentFileEntry {
            file_kind,
            byte_len,
            blake3: blake3_bytes,
        });
    }

    Ok(SegmentMeta {
        segment_id: read_u64_le(bytes, 8).ok_or_else(|| DbError::Codec("bad segment_id".into()))?,
        min_lsn: read_u64_le(bytes, 16).ok_or_else(|| DbError::Codec("bad min_lsn".into()))?,
        max_lsn: read_u64_le(bytes, 24).ok_or_else(|| DbError::Codec("bad max_lsn".into()))?,
        min_ts_ns: read_u64_le(bytes, 32).ok_or_else(|| DbError::Codec("bad min_ts_ns".into()))?,
        max_ts_ns: read_u64_le(bytes, 40).ok_or_else(|| DbError::Codec("bad max_ts_ns".into()))?,
        record_count: read_u32_le(bytes, 48)
            .ok_or_else(|| DbError::Codec("bad record_count".into()))?,
        level: bytes[52],
        live_bytes: read_u64_le(bytes, 56)
            .ok_or_else(|| DbError::Codec("bad live_bytes".into()))?,
        files,
    })
}

/// Validated zero-copy reader over an immutable Segment Bundle (`records.dat`, `meta.roar`,
/// and optional `text.bm25`, `vec.idx`, and `graph.csr` companion files).
#[derive(Debug)]
pub struct SegmentReader {
    pub meta: SegmentMeta,
    records_bytes: IndexBacking,
    roaring_bytes: IndexBacking,
    bm25: Option<Bm25SegmentReader>,
    vec_index: Option<VecSegmentReader>,
    csr: Option<CsrSegmentReader>,
    record_count: usize,
    id_index_off: usize,
    row_meta_off: usize,
    arena_off: usize,
    roar_key_count: usize,
}

impl SegmentReader {
    pub fn open<I: StorageIo>(io: &I, seg_dir: &Path) -> Result<Self> {
        let meta_bytes = io.read_all(&seg_dir.join("segment.meta"))?;
        let meta = decode_segment_meta(&meta_bytes)?;
        let records_bytes = io.map_readonly(&seg_dir.join("records.dat"))?;
        let roaring_bytes = io.map_readonly(&seg_dir.join("meta.roar"))?;

        let mut bm25_backing = None;
        let mut vec_backing = None;
        let mut csr_backing = None;
        for entry in &meta.files {
            match entry.file_kind {
                FILE_KIND_BM25 => {
                    bm25_backing = Some(io.map_readonly(&seg_dir.join("text.bm25"))?);
                }
                FILE_KIND_VEC => {
                    vec_backing = Some(io.map_readonly(&seg_dir.join("vec.idx"))?);
                }
                FILE_KIND_CSR => {
                    csr_backing = Some(io.map_readonly(&seg_dir.join("graph.csr"))?);
                }
                _ => {}
            }
        }
        Self::from_backings(
            meta,
            records_bytes,
            roaring_bytes,
            bm25_backing,
            vec_backing,
            csr_backing,
        )
    }

    pub fn from_bytes(
        meta: SegmentMeta,
        records_bytes: Vec<u8>,
        roaring_bytes: Vec<u8>,
    ) -> Result<Self> {
        Self::from_backings(
            meta,
            IndexBacking::Owned(records_bytes),
            IndexBacking::Owned(roaring_bytes),
            None,
            None,
            None,
        )
    }

    pub fn from_backings(
        meta: SegmentMeta,
        records_bytes: IndexBacking,
        roaring_bytes: IndexBacking,
        bm25_backing: Option<IndexBacking>,
        vec_backing: Option<IndexBacking>,
        csr_backing: Option<IndexBacking>,
    ) -> Result<Self> {
        // Verify companion BLAKE3 digests recorded in `segment.meta`.
        for entry in &meta.files {
            match entry.file_kind {
                FILE_KIND_RECORDS => {
                    if records_bytes.len() as u64 != entry.byte_len
                        || blake3_digest(&records_bytes) != entry.blake3
                    {
                        return Err(DbError::Codec("records.dat BLAKE3/size mismatch".into()));
                    }
                }
                FILE_KIND_ROARING
                    if roaring_bytes.len() as u64 != entry.byte_len
                        || blake3_digest(&roaring_bytes) != entry.blake3 =>
                {
                    return Err(DbError::Codec("meta.roar BLAKE3/size mismatch".into()));
                }
                FILE_KIND_BM25 => {
                    if let Some(b) = &bm25_backing {
                        if b.len() as u64 != entry.byte_len || blake3_digest(b) != entry.blake3 {
                            return Err(DbError::Codec("text.bm25 BLAKE3/size mismatch".into()));
                        }
                    }
                }
                FILE_KIND_VEC => {
                    if let Some(b) = &vec_backing {
                        if b.len() as u64 != entry.byte_len || blake3_digest(b) != entry.blake3 {
                            return Err(DbError::Codec("vec.idx BLAKE3/size mismatch".into()));
                        }
                    }
                }
                FILE_KIND_CSR => {
                    if let Some(b) = &csr_backing {
                        if b.len() as u64 != entry.byte_len || blake3_digest(b) != entry.blake3 {
                            return Err(DbError::Codec("graph.csr BLAKE3/size mismatch".into()));
                        }
                    }
                }
                _ => {}
            }
        }

        if records_bytes.len() < RECORDS_HEADER_LEN + 4 || &records_bytes[0..8] != RECORDS_MAGIC {
            return Err(DbError::Codec("invalid records.dat header".into()));
        }
        // The digest above covers everything the CRC does, so it is checked only without one.
        if !meta.files.iter().any(|f| f.file_kind == FILE_KIND_RECORDS) {
            let rec_crc = read_u32_le(&records_bytes, records_bytes.len() - 4)
                .ok_or_else(|| DbError::Codec("missing records.dat crc".into()))?;
            if rec_crc != checksum_crc32(&records_bytes[..records_bytes.len() - 4]) {
                return Err(DbError::Codec("records.dat CRC32 mismatch".into()));
            }
        }

        let record_count = read_u32_le(&records_bytes, 8).unwrap_or(0) as usize;
        let id_index_off = read_u64_le(&records_bytes, 16).unwrap_or(0) as usize;
        let row_meta_off = read_u64_le(&records_bytes, 24).unwrap_or(0) as usize;
        let arena_off = read_u64_le(&records_bytes, 32).unwrap_or(0) as usize;

        if roaring_bytes.len() < ROARING_HEADER_LEN || &roaring_bytes[0..8] != ROARING_MAGIC {
            return Err(DbError::Codec("invalid meta.roar header".into()));
        }
        let roar_key_count = read_u32_le(&roaring_bytes, 12).unwrap_or(0) as usize;

        let bm25 = bm25_backing
            .map(Bm25SegmentReader::from_backing)
            .transpose()?;
        let vec_index = vec_backing
            .map(VecSegmentReader::from_backing)
            .transpose()?;
        let csr = csr_backing
            .map(CsrSegmentReader::from_backing)
            .transpose()?;

        Ok(Self {
            meta,
            records_bytes,
            roaring_bytes,
            bm25,
            vec_index,
            csr,
            record_count,
            id_index_off,
            row_meta_off,
            arena_off,
            roar_key_count,
        })
    }

    pub const fn records_backing(&self) -> &IndexBacking {
        &self.records_bytes
    }

    pub const fn roaring_backing(&self) -> &IndexBacking {
        &self.roaring_bytes
    }

    pub fn bm25(&self) -> Option<&Bm25SegmentReader> {
        self.bm25.as_ref()
    }

    pub fn vec_index(&self) -> Option<&VecSegmentReader> {
        self.vec_index.as_ref()
    }

    pub fn csr(&self) -> Option<&CsrSegmentReader> {
        self.csr.as_ref()
    }

    pub fn row_meta(&self, row_idx: u32) -> Option<RowMeta> {
        let idx = row_idx as usize;
        if idx >= self.record_count {
            return None;
        }
        let base = self.row_meta_off + idx * ROW_META_LEN;
        Some(RowMeta {
            record_id: read_u64_le(&self.records_bytes, base)?,
            lsn: read_u64_le(&self.records_bytes, base + 8)?,
            created_at_ns: read_u64_le(&self.records_bytes, base + 16)?,
            expires_at_ns: read_u64_le(&self.records_bytes, base + 24)?,
            tenant_id: read_u32_le(&self.records_bytes, base + 32)?,
            agent_id: read_u32_le(&self.records_bytes, base + 36)?,
            payload_off: read_u32_le(&self.records_bytes, base + 40)?,
            payload_len: read_u32_le(&self.records_bytes, base + 44)?,
        })
    }

    /// `O(log N)` binary search over sorted `IdIndex`. Returns `(row_idx, is_tombstone)` of the
    /// highest-LSN entry for `record_id` that is `<= snapshot_lsn`. A segment can hold several
    /// versions of one id, sorted by LSN descending.
    pub fn find_row_at(&self, record_id: u64, snapshot_lsn: u64) -> Option<(u32, bool)> {
        let mut lo = 0usize;
        let mut hi = self.record_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let base = self.id_index_off + mid * ID_INDEX_ENTRY_LEN;
            if read_u64_le(&self.records_bytes, base)? < record_id {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        for idx in lo..self.record_count {
            let base = self.id_index_off + idx * ID_INDEX_ENTRY_LEN;
            if read_u64_le(&self.records_bytes, base)? != record_id {
                break;
            }
            let row_idx = read_u32_le(&self.records_bytes, base + 8)?;
            if self.row_meta(row_idx)?.lsn <= snapshot_lsn {
                let flags = read_u32_le(&self.records_bytes, base + 12)?;
                return Some((row_idx, flags & 1 != 0));
            }
        }
        None
    }

    /// The newest version of `record_id` in this segment; see [`Self::find_row_at`].
    pub fn find_row_by_id(&self, record_id: u64) -> Option<(u32, bool)> {
        self.find_row_at(record_id, u64::MAX)
    }

    /// Decodes the `Record` at `row_idx` from the `PayloadArena`.
    pub fn decode_record(&self, row_idx: u32) -> Result<Option<Record>> {
        let Some(meta) = self.row_meta(row_idx) else {
            return Ok(None);
        };
        if meta.payload_len == 0 {
            return Ok(None);
        }
        let start = self.arena_off + meta.payload_off as usize;
        let end = start + meta.payload_len as usize;
        let slice = self
            .records_bytes
            .get(start..end)
            .ok_or_else(|| DbError::Codec("record slice out of bounds".into()))?;
        let rec: Record = postcard::from_bytes(slice)
            .map_err(|e| DbError::Codec(format!("record decode failed: {e}")))?;
        Ok(Some(rec))
    }

    /// Looks up the `RoaringBitmap` for a hashed `(attr_key, attr_val)` pair via binary search.
    pub fn lookup_attr_bitmap(&self, attr_hash: u64) -> Result<RoaringBitmap> {
        let mut lo = 0usize;
        let mut hi = self.roar_key_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let base = ROARING_HEADER_LEN + mid * ROARING_DIR_ENTRY_LEN;
            let h = read_u64_le(&self.roaring_bytes, base)
                .ok_or_else(|| DbError::Codec("corrupt roaring dir hash".into()))?;
            match h.cmp(&attr_hash) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => {
                    let off = read_u32_le(&self.roaring_bytes, base + 8)
                        .ok_or_else(|| DbError::Codec("corrupt roaring dir off".into()))?
                        as usize;
                    let len = read_u32_le(&self.roaring_bytes, base + 12)
                        .ok_or_else(|| DbError::Codec("corrupt roaring dir len".into()))?
                        as usize;
                    let slice = self
                        .roaring_bytes
                        .get(off..off + len)
                        .ok_or_else(|| DbError::Codec("roaring blob out of bounds".into()))?;
                    let bm = RoaringBitmap::deserialize_from(slice)
                        .map_err(|e| DbError::Codec(format!("roaring deserialize failed: {e}")))?;
                    return Ok(bm);
                }
            }
        }
        Ok(RoaringBitmap::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::MemoryStorageIo;
    use crate::record::{AttrVal, Edge};

    fn sample_record(id: u64, tenant: u32, kind: &str, text: &str) -> Record {
        let mut attrs = smallvec::SmallVec::new();
        attrs.push((1u32, AttrVal::Str(kind.to_string())));
        Record {
            id,
            lsn: id,
            tenant_id: tenant,
            agent_id: 7,
            session_id: 1,
            created_at_ns: 1_000 + id,
            expires_at_ns: 0,
            importance: 1.0,
            attrs,
            text: Some(text.to_string()),
            vector: None,
            edges: smallvec::SmallVec::new(),
            blob_ref: None,
        }
    }

    #[test]
    fn segment_bundle_roundtrip_id_lookup_and_roaring_filter() {
        let io = MemoryStorageIo::new();
        let seg_dir = Path::new("/mem/seg_1_10_12");
        let entries = vec![
            SegmentInput {
                record_id: 30,
                lsn: 12,
                tombstone: false,
                record: Some(Arc::new(sample_record(30, 1, "note", "alpha"))),
            },
            SegmentInput {
                record_id: 10,
                lsn: 10,
                tombstone: false,
                record: Some(Arc::new(sample_record(10, 1, "task", "beta"))),
            },
            SegmentInput {
                record_id: 20,
                lsn: 11,
                tombstone: true,
                record: None,
            },
        ];

        let bundle = encode_segment_bundle(1, 0, entries).expect("encode bundle");
        write_segment_bundle(&io, seg_dir, &bundle).expect("write bundle");

        let reader = SegmentReader::open(&io, seg_dir).expect("open bundle");
        assert_eq!(reader.meta.segment_id, 1);
        assert_eq!(reader.meta.record_count, 3);
        assert_eq!(reader.meta.min_lsn, 10);
        assert_eq!(reader.meta.max_lsn, 12);

        let (row10, tomb10) = reader.find_row_by_id(10).expect("id 10");
        assert!(!tomb10);
        let rec10 = reader.decode_record(row10).expect("decode").expect("some");
        assert_eq!(rec10.text.as_deref(), Some("beta"));

        let (_, tomb20) = reader.find_row_by_id(20).expect("id 20");
        assert!(tomb20);
        assert!(reader.find_row_by_id(99).is_none());

        let bm = reader
            .lookup_attr_bitmap(hash_attr(1, &AttrVal::Str("note".to_string())))
            .expect("bitmap");
        assert_eq!(bm.len(), 1);
        assert_eq!(bm.iter().next(), Some(2));
    }

    #[test]
    fn segment_reader_detects_tampered_records_via_blake3() {
        let io = MemoryStorageIo::new();
        let seg_dir = Path::new("/mem/seg_2_1_1");
        let bundle = encode_segment_bundle(
            2,
            0,
            vec![SegmentInput {
                record_id: 1,
                lsn: 1,
                tombstone: false,
                record: Some(Arc::new(sample_record(1, 1, "note", "hello"))),
            }],
        )
        .expect("encode");
        write_segment_bundle(&io, seg_dir, &bundle).expect("write");
        io.corrupt_byte(&seg_dir.join("records.dat"), 80);
        assert!(SegmentReader::open(&io, seg_dir).is_err());
    }

    #[test]
    fn writing_file_by_file_gives_the_same_segment() {
        let entries = || {
            (0..40u64)
                .map(|i| {
                    let mut rec = sample_record(i + 1, 1, "note", "file by file");
                    rec.vector = Some(vec![i as f32, -0.5, 0.25, 0.0]);
                    rec.edges.push(Edge {
                        target_id: 1,
                        kind: 3,
                        weight: 0.5,
                    });
                    SegmentInput {
                        record_id: i + 1,
                        lsn: i + 1,
                        tombstone: false,
                        record: Some(Arc::new(rec)),
                    }
                })
                .collect::<Vec<_>>()
        };
        let io = MemoryStorageIo::new();
        let whole = Path::new("/whole");
        let bundle = encode_segment_bundle(7, 1, entries()).expect("encode");
        write_segment_bundle(&io, whole, &bundle).expect("write bundle");
        let streamed = Path::new("/streamed");
        let meta = write_segment(&io, streamed, 7, 1, entries()).expect("write segment");
        assert_eq!(meta, bundle.meta);
        for name in [
            "records.dat",
            "meta.roar",
            "text.bm25",
            "vec.idx",
            "graph.csr",
            "segment.meta",
        ] {
            assert_eq!(
                io.read_all(&streamed.join(name)).expect(name),
                io.read_all(&whole.join(name)).expect(name),
                "{name}"
            );
        }
    }

    #[test]
    fn segment_reader_mmap_via_os_storage_io() {
        use crate::io::OsStorageIo;

        let dir = std::env::temp_dir().join(format!("bloodydb_mmap_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let bundle = encode_segment_bundle(
            7,
            0,
            vec![SegmentInput {
                record_id: 42,
                lsn: 5,
                tombstone: false,
                record: Some(Arc::new(sample_record(42, 1, "note", "zero-copy mmap"))),
            }],
        )
        .expect("encode");
        write_segment_bundle(&OsStorageIo, &dir, &bundle).expect("write os bundle");

        let reader = SegmentReader::open(&OsStorageIo, &dir).expect("open mmap bundle");
        #[cfg(unix)]
        {
            assert!(matches!(reader.records_backing(), IndexBacking::Mmap(_)));
            assert!(matches!(reader.roaring_backing(), IndexBacking::Mmap(_)));
        }
        let (row, tomb) = reader.find_row_by_id(42).expect("find 42");
        assert!(!tomb);
        let rec = reader.decode_record(row).expect("decode").expect("some");
        assert_eq!(rec.text.as_deref(), Some("zero-copy mmap"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn segment_bundle_persists_and_mmaps_all_companion_indexes() {
        use crate::io::OsStorageIo;

        let dir =
            std::env::temp_dir().join(format!("bloodydb_companions_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let mut r1 = sample_record(10, 1, "note", "rust mmap segment");
        r1.vector = Some(vec![1.0, -0.5, 0.25, 0.0]);
        r1.edges.push(Edge {
            target_id: 20,
            kind: 3,
            weight: 0.9,
        });

        let mut r2 = sample_record(20, 1, "note", "graph vector segment");
        r2.vector = Some(vec![-0.25, 0.75, 0.5, 1.0]);

        let bundle = encode_segment_bundle(
            9,
            0,
            vec![
                SegmentInput {
                    record_id: 10,
                    lsn: 1,
                    tombstone: false,
                    record: Some(Arc::new(r1)),
                },
                SegmentInput {
                    record_id: 20,
                    lsn: 2,
                    tombstone: false,
                    record: Some(Arc::new(r2)),
                },
            ],
        )
        .expect("encode bundle");
        assert_eq!(bundle.meta.files.len(), 5);
        write_segment_bundle(&OsStorageIo, &dir, &bundle).expect("write os bundle");

        let reader = SegmentReader::open(&OsStorageIo, &dir).expect("open bundle");
        let bm25 = reader.bm25().expect("bm25 present");
        let vec_idx = reader.vec_index().expect("vec.idx present");
        let csr = reader.csr().expect("graph.csr present");

        #[cfg(unix)]
        {
            assert!(matches!(bm25.backing(), IndexBacking::Mmap(_)));
            assert!(matches!(vec_idx.backing(), IndexBacking::Mmap(_)));
            assert!(matches!(csr.backing(), IndexBacking::Mmap(_)));
        }

        assert_eq!(
            bm25.postings(fnv1a_64_lower("segment")),
            vec![(0, 1), (1, 1)]
        );
        assert_eq!(bm25.postings(fnv1a_64_lower("mmap")), vec![(0, 1)]);
        assert_eq!(vec_idx.dim, 4);
        assert_eq!(vec_idx.row_count, 2);
        assert!(vec_idx.int8_row(0).is_some());
        assert_eq!(csr.fwd_edges(0).len(), 1);
        assert_eq!(csr.fwd_edges(0)[0].target_record_id, 20);
        assert_eq!(csr.rev_edges(1).len(), 1);
        assert_eq!(csr.rev_edges(1)[0].target_record_id, 10);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
