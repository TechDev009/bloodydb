//! Immutable companion segment file codecs matching `docs/STORAGE_FORMAT.md`:
//! - `text.bm25` (`ADB_BM25`): sorted-directory inverted index with packed 6-byte postings
//! - `vec.idx` (`ADB_VEC1`): 64-byte aligned `int8` + `1-bit` + `f16` vector matrices
//! - `graph.csr` (`ADB_CSR1`): flat forward & reverse Compressed Sparse Row adjacency arrays

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::path::Path;

use db_primitives::{
    align_up, checksum_crc32, read_u16_le, read_u32_le, read_u64_le, IndexBacking,
};

use crate::error::{DbError, Result};
use crate::io::StorageIo;

pub const BM25_MAGIC: &[u8; 8] = b"ADB_BM25";
pub const VEC_MAGIC: &[u8; 8] = b"ADB_VEC1";
pub const CSR_MAGIC: &[u8; 8] = b"ADB_CSR1";

pub const BM25_HEADER_LEN: usize = 20;
pub const BM25_DIR_ENTRY_LEN: usize = 16;
pub const BM25_POSTING_LEN: usize = 6;
pub const VEC_HEADER_LEN: usize = 64;
pub const CSR_HEADER_LEN: usize = 64;
pub const CSR_EDGE_LEN: usize = 16;

// ---------------------------------------------------------------------------
// 1. text.bm25 (`ADB_BM25`)
// ---------------------------------------------------------------------------

/// Encodes `text.bm25` (`ADB_BM25`) from per-row token lengths and `(term_hash64 -> [(row_idx, tf)])`.
pub fn encode_bm25_file(
    doc_lens: &[u16],
    postings_map: &BTreeMap<u64, Vec<(u32, u16)>>,
) -> Result<Vec<u8>> {
    let record_count = u32::try_from(doc_lens.len())
        .map_err(|_| DbError::Codec("bm25 record_count overflows u32".into()))?;
    let term_count = u32::try_from(postings_map.len())
        .map_err(|_| DbError::Codec("bm25 term_count overflows u32".into()))?;

    let total_tokens: u64 = doc_lens.iter().map(|&l| u64::from(l)).sum();
    let avg_doc_len_x100 = if doc_lens.is_empty() {
        0u32
    } else {
        u32::try_from((total_tokens * 100) / (doc_lens.len() as u64)).unwrap_or(u32::MAX)
    };

    let doc_lens_bytes = doc_lens.len() * 2;
    let dir_bytes = postings_map.len() * BM25_DIR_ENTRY_LEN;
    let postings_base = BM25_HEADER_LEN + doc_lens_bytes + dir_bytes;

    let mut dir = Vec::with_capacity(dir_bytes);
    let mut postings_buf = Vec::new();

    for (&term_hash, list) in postings_map {
        let off = u32::try_from(postings_base + postings_buf.len())
            .map_err(|_| DbError::Codec("bm25 postings offset overflows u32".into()))?;
        let count = u32::try_from(list.len())
            .map_err(|_| DbError::Codec("bm25 postings count overflows u32".into()))?;
        dir.extend_from_slice(&term_hash.to_le_bytes());
        dir.extend_from_slice(&off.to_le_bytes());
        dir.extend_from_slice(&count.to_le_bytes());

        for &(row_idx, tf) in list {
            postings_buf.extend_from_slice(&row_idx.to_le_bytes());
            postings_buf.extend_from_slice(&tf.to_le_bytes());
        }
    }

    let mut out = Vec::with_capacity(postings_base + postings_buf.len());
    out.extend_from_slice(BM25_MAGIC);
    out.extend_from_slice(&record_count.to_le_bytes());
    out.extend_from_slice(&avg_doc_len_x100.to_le_bytes());
    out.extend_from_slice(&term_count.to_le_bytes());
    debug_assert_eq!(out.len(), BM25_HEADER_LEN);
    for &dl in doc_lens {
        out.extend_from_slice(&dl.to_le_bytes());
    }
    out.extend_from_slice(&dir);
    out.extend_from_slice(&postings_buf);
    Ok(out)
}

#[derive(Debug)]
pub struct Bm25SegmentReader {
    bytes: IndexBacking,
    pub record_count: usize,
    pub avg_doc_len_x100: u32,
    pub term_count: usize,
    dir_off: usize,
}

impl Bm25SegmentReader {
    pub fn open<I: StorageIo>(io: &I, path: &Path) -> Result<Self> {
        Self::from_backing(io.map_readonly(path)?)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::from_backing(IndexBacking::Owned(bytes))
    }

    pub fn from_backing(bytes: IndexBacking) -> Result<Self> {
        if bytes.len() < BM25_HEADER_LEN || &bytes[0..8] != BM25_MAGIC {
            return Err(DbError::Codec("invalid text.bm25 header".into()));
        }
        let record_count = read_u32_le(&bytes, 8).unwrap_or(0) as usize;
        let avg_doc_len_x100 = read_u32_le(&bytes, 12).unwrap_or(0);
        let term_count = read_u32_le(&bytes, 16).unwrap_or(0) as usize;
        let dir_off = BM25_HEADER_LEN + record_count * 2;
        let dir_end = dir_off
            .checked_add(term_count * BM25_DIR_ENTRY_LEN)
            .ok_or_else(|| DbError::Codec("bm25 directory overflow".into()))?;
        if dir_end > bytes.len() {
            return Err(DbError::Codec("truncated text.bm25 directory".into()));
        }
        Ok(Self {
            bytes,
            record_count,
            avg_doc_len_x100,
            term_count,
            dir_off,
        })
    }

    pub const fn backing(&self) -> &IndexBacking {
        &self.bytes
    }

    pub fn doc_len(&self, row_idx: u32) -> Option<u16> {
        let idx = row_idx as usize;
        if idx >= self.record_count {
            return None;
        }
        read_u16_le(&self.bytes, BM25_HEADER_LEN + idx * 2)
    }

    /// `O(log T)` binary search returning `(row_idx, tf)` postings for `term_hash64`.
    pub fn postings(&self, term_hash64: u64) -> Vec<(u32, u16)> {
        let mut lo = 0usize;
        let mut hi = self.term_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let base = self.dir_off + mid * BM25_DIR_ENTRY_LEN;
            let Some(h) = read_u64_le(&self.bytes, base) else {
                return Vec::new();
            };
            match h.cmp(&term_hash64) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => {
                    let off = read_u32_le(&self.bytes, base + 8).unwrap_or(0) as usize;
                    let count = read_u32_le(&self.bytes, base + 12).unwrap_or(0) as usize;
                    let mut out = Vec::with_capacity(count);
                    for i in 0..count {
                        let p = off + i * BM25_POSTING_LEN;
                        if let (Some(r), Some(tf)) =
                            (read_u32_le(&self.bytes, p), read_u16_le(&self.bytes, p + 4))
                        {
                            out.push((r, tf));
                        }
                    }
                    return out;
                }
            }
        }
        Vec::new()
    }
}

// ---------------------------------------------------------------------------
// 2. vec.idx (`ADB_VEC1`)
// ---------------------------------------------------------------------------

/// Converts an `f32` to IEEE-754 binary16 (`f16`) bits.
#[inline]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

pub use db_index::f16_bits_to_f32;

/// Input quantized row for `vec.idx` (`ADB_VEC1`) serialization.
#[derive(Debug, Clone)]
pub struct VecRowInput {
    pub scale: f32,
    pub min_val: f32,
    pub int8_vec: Vec<i8>,
    pub bin_words: Vec<u64>,
    pub f16_vec: Vec<u16>,
}

impl VecRowInput {
    /// Quantizes an optional `f32` embedding slice into `int8`, `1-bit`, and `f16` representations.
    pub fn from_f32_slice(vec: Option<&[f32]>, dim: usize) -> Self {
        let bin_words_len = dim.div_ceil(64);
        let Some(slice) = vec.filter(|s| s.len() == dim) else {
            return Self {
                scale: 1.0,
                min_val: 0.0,
                int8_vec: vec![0i8; dim],
                bin_words: vec![0u64; bin_words_len],
                f16_vec: vec![0u16; dim],
            };
        };
        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        for &x in slice {
            min_val = min_val.min(x);
            max_val = max_val.max(x);
        }
        if !min_val.is_finite() || !max_val.is_finite() {
            min_val = 0.0;
            max_val = 0.0;
        }
        let range = max_val - min_val;
        let scale = if range <= f32::EPSILON {
            1.0
        } else {
            range / 254.0
        };

        let mut int8_vec = Vec::with_capacity(dim);
        let mut bin_words = vec![0u64; bin_words_len];
        let mut f16_vec = Vec::with_capacity(dim);
        for (i, &x) in slice.iter().enumerate() {
            let q = ((x - min_val) / scale - 127.0).round().clamp(-127.0, 127.0) as i8;
            int8_vec.push(q);
            if x >= 0.0 {
                bin_words[i / 64] |= 1u64 << (i % 64);
            }
            f16_vec.push(f32_to_f16_bits(x));
        }
        Self {
            scale,
            min_val,
            int8_vec,
            bin_words,
            f16_vec,
        }
    }
}

/// A `vec.idx` being written one row at a time, so no second copy of the vectors is built first.
pub(crate) struct VecFile {
    out: Vec<u8>,
    dim_usize: usize,
    int8_off: usize,
    int8_stride: usize,
    bin_words_len: usize,
    bin_off: usize,
    bin_stride: usize,
    f16_off: usize,
    f16_stride: usize,
}

impl VecFile {
    /// Lays out a file of `count` rows, with room for `spare` more bytes after them.
    pub(crate) fn new(dim: u16, count: usize, spare: usize) -> Result<Self> {
        let dim_usize = usize::from(dim);
        let row_count = u32::try_from(count)
            .map_err(|_| DbError::Codec("vec.idx row_count overflows u32".into()))?;
        let int8_stride = align_up(8 + dim_usize, 64);
        let bin_words_len = dim_usize.div_ceil(64);
        let bin_stride = align_up(bin_words_len * 8, 64);
        let f16_stride = dim_usize * 2;

        let int8_off = align_up(VEC_HEADER_LEN, 64);
        let bin_off = align_up(int8_off + count * int8_stride, 64);
        let f16_off = align_up(bin_off + count * bin_stride, 64);
        let hnsw_off = align_up(f16_off + count * f16_stride, 64);

        let mut out = Vec::with_capacity(hnsw_off + spare);
        out.resize(hnsw_off, 0u8);
        out[0..8].copy_from_slice(VEC_MAGIC);
        out[8..10].copy_from_slice(&dim.to_le_bytes());
        out[10] = 1; // quant_kind: 1 = int8 + 1-bit + f16
        out[11] = 1; // metric: 1 = cosine / dot
        out[12..16].copy_from_slice(&row_count.to_le_bytes());
        out[16..24].copy_from_slice(&(int8_off as u64).to_le_bytes());
        out[24..32].copy_from_slice(&(bin_off as u64).to_le_bytes());
        out[32..40].copy_from_slice(&(f16_off as u64).to_le_bytes());
        out[40..48].copy_from_slice(&(hnsw_off as u64).to_le_bytes());

        Ok(Self {
            out,
            dim_usize,
            int8_off,
            int8_stride,
            bin_words_len,
            bin_off,
            bin_stride,
            f16_off,
            f16_stride,
        })
    }

    pub(crate) fn put(&mut self, idx: usize, row: &VecRowInput) {
        let i8_base = self.int8_off + idx * self.int8_stride;
        self.out[i8_base..i8_base + 4].copy_from_slice(&row.scale.to_le_bytes());
        self.out[i8_base + 4..i8_base + 8].copy_from_slice(&row.min_val.to_le_bytes());
        for (j, &q) in row.int8_vec.iter().take(self.dim_usize).enumerate() {
            self.out[i8_base + 8 + j] = q as u8;
        }

        let bin_base = self.bin_off + idx * self.bin_stride;
        for (j, &w) in row.bin_words.iter().take(self.bin_words_len).enumerate() {
            self.out[bin_base + j * 8..bin_base + j * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }

        let f16_base = self.f16_off + idx * self.f16_stride;
        for (j, &h) in row.f16_vec.iter().take(self.dim_usize).enumerate() {
            self.out[f16_base + j * 2..f16_base + j * 2 + 2].copy_from_slice(&h.to_le_bytes());
        }
    }

    pub(crate) fn finish(self) -> Vec<u8> {
        self.out
    }
}

/// Encodes 64-byte aligned `int8`, `1-bit`, and `f16` vector matrices into `vec.idx` (`ADB_VEC1`).
pub fn encode_vec_file(dim: u16, rows: &[VecRowInput]) -> Result<Vec<u8>> {
    let mut file = VecFile::new(dim, rows.len(), 0)?;
    for (idx, row) in rows.iter().enumerate() {
        file.put(idx, row);
    }
    Ok(file.finish())
}

/// Zero-copy view into an optional frozen CSR HNSW tail appended at `hnsw_off` inside `vec.idx`.
/// Byte-for-byte compatible with Blood's `export_frozen_vec_idx` / `FrozenHnswView`.
#[derive(Debug)]
pub struct FrozenHnswView {
    pub entry_point: Option<u32>,
    pub node_count: usize,
    l0_offsets_off: usize,
    l0_edges_off: usize,
    upper_layers: Vec<HashMap<u32, Vec<u32>>>,
}

#[derive(Debug)]
pub struct VecSegmentReader {
    bytes: IndexBacking,
    pub dim: usize,
    pub row_count: usize,
    int8_off: usize,
    int8_stride: usize,
    bin_off: usize,
    bin_words_len: usize,
    bin_stride: usize,
    f16_off: usize,
    hnsw: Option<FrozenHnswView>,
}

impl VecSegmentReader {
    pub fn open<I: StorageIo>(io: &I, path: &Path) -> Result<Self> {
        Self::from_backing(io.map_readonly(path)?)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::from_backing(IndexBacking::Owned(bytes))
    }

    pub fn from_backing(bytes: IndexBacking) -> Result<Self> {
        if bytes.len() < VEC_HEADER_LEN || &bytes[0..8] != VEC_MAGIC {
            return Err(DbError::Codec("invalid vec.idx header".into()));
        }
        let dim = usize::from(read_u16_le(&bytes, 8).unwrap_or(0));
        let row_count = read_u32_le(&bytes, 12).unwrap_or(0) as usize;
        let int8_off = read_u64_le(&bytes, 16).unwrap_or(0) as usize;
        let bin_off = read_u64_le(&bytes, 24).unwrap_or(0) as usize;
        let f16_off = read_u64_le(&bytes, 32).unwrap_or(0) as usize;
        let hnsw_off = read_u64_le(&bytes, 40).unwrap_or(bytes.len() as u64) as usize;
        let int8_stride = align_up(8 + dim, 64);
        let bin_words_len = dim.div_ceil(64);
        let bin_stride = align_up(bin_words_len * 8, 64);
        if int8_off + row_count * int8_stride > bytes.len()
            || bin_off + row_count * bin_stride > bytes.len()
            || f16_off + row_count * dim * 2 > bytes.len()
        {
            return Err(DbError::Codec("truncated vec.idx section".into()));
        }
        let hnsw = if hnsw_off < bytes.len() {
            if hnsw_off + 20 > bytes.len() || &bytes[hnsw_off..hnsw_off + 4] != b"HNSW" {
                return Err(DbError::Codec(
                    "invalid frozen HNSW header in vec.idx".into(),
                ));
            }
            let crc_off = bytes.len() - 4;
            let stored_crc = read_u32_le(&bytes, crc_off).unwrap_or(0);
            let computed_crc = checksum_crc32(&bytes[hnsw_off..crc_off]);
            if stored_crc != computed_crc {
                return Err(DbError::Codec(
                    "frozen HNSW CRC32 mismatch in vec.idx".into(),
                ));
            }
            let ep_raw = read_u32_le(&bytes, hnsw_off + 4).unwrap_or(u32::MAX);
            let entry_point = (ep_raw != u32::MAX).then_some(ep_raw);
            let node_count = read_u32_le(&bytes, hnsw_off + 8).unwrap_or(0) as usize;
            let upper_count = read_u32_le(&bytes, hnsw_off + 12).unwrap_or(0) as usize;
            if node_count != row_count {
                return Err(DbError::Codec("frozen HNSW node_count mismatch".into()));
            }
            let l0_offsets_off = hnsw_off + 16;
            let offsets_bytes = (node_count + 1) * 4;
            if l0_offsets_off + offsets_bytes > crc_off {
                return Err(DbError::Codec(
                    "truncated frozen HNSW layer0 offsets".into(),
                ));
            }
            let total_l0_edges =
                read_u32_le(&bytes, l0_offsets_off + node_count * 4).unwrap_or(0) as usize;
            let l0_edges_off = l0_offsets_off + offsets_bytes;
            let mut pos = l0_edges_off + total_l0_edges * 4;
            if pos > crc_off {
                return Err(DbError::Codec("truncated frozen HNSW layer0 edges".into()));
            }
            let mut upper_layers = Vec::with_capacity(upper_count);
            for _ in 0..upper_count {
                if pos + 4 > crc_off {
                    return Err(DbError::Codec("truncated frozen HNSW upper layer".into()));
                }
                let entries = read_u32_le(&bytes, pos).unwrap_or(0) as usize;
                pos += 4;
                let mut lmap = HashMap::with_capacity(entries);
                for _ in 0..entries {
                    if pos + 8 > crc_off {
                        return Err(DbError::Codec("truncated frozen HNSW upper node".into()));
                    }
                    let nid = read_u32_le(&bytes, pos).unwrap_or(0);
                    let deg = read_u32_le(&bytes, pos + 4).unwrap_or(0) as usize;
                    pos += 8;
                    if pos + deg * 4 > crc_off {
                        return Err(DbError::Codec(
                            "truncated frozen HNSW upper neighbors".into(),
                        ));
                    }
                    let mut nbs = Vec::with_capacity(deg);
                    for b in 0..deg {
                        nbs.push(read_u32_le(&bytes, pos + b * 4).unwrap_or(0));
                    }
                    pos += deg * 4;
                    lmap.insert(nid, nbs);
                }
                upper_layers.push(lmap);
            }
            Some(FrozenHnswView {
                entry_point,
                node_count,
                l0_offsets_off,
                l0_edges_off,
                upper_layers,
            })
        } else {
            None
        };
        Ok(Self {
            bytes,
            dim,
            row_count,
            int8_off,
            int8_stride,
            bin_off,
            bin_words_len,
            bin_stride,
            f16_off,
            hnsw,
        })
    }

    #[inline]
    pub const fn has_frozen_hnsw(&self) -> bool {
        self.hnsw.is_some()
    }

    #[inline]
    pub const fn bin_words_len(&self) -> usize {
        self.bin_words_len
    }

    /// Zero-allocation 1-bit binary Hamming distance (`POPCNT`) between `q_bin` and `row_idx`
    /// directly over the `mmap` `vec.idx` binary sign matrix.
    #[inline]
    pub fn hamming_distance_bin(&self, row_idx: u32, q_bin: &[u64]) -> Option<u32> {
        let idx = row_idx as usize;
        if idx >= self.row_count || q_bin.len() != self.bin_words_len {
            return None;
        }
        let base = self.bin_off + idx * self.bin_stride;
        // One bounds check for the whole row: this runs for every visible row of a large segment.
        let (words, _) = self
            .bytes
            .get(base..base + q_bin.len() * 8)?
            .as_chunks::<8>();
        Some(
            words
                .iter()
                .zip(q_bin)
                .map(|(word, &qw)| (u64::from_le_bytes(*word) ^ qw).count_ones())
                .sum(),
        )
    }

    pub const fn backing(&self) -> &IndexBacking {
        &self.bytes
    }

    /// Reads `(scale, min_val, int8_vec)` for `row_idx`.
    pub fn int8_row(&self, row_idx: u32) -> Option<(f32, f32, Vec<i8>)> {
        let (scale, min_val, slice) = self.int8_row_slice(row_idx)?;
        Some((scale, min_val, slice.to_vec()))
    }

    /// Zero-allocation slice view of `(scale, min_val, int8_vec)` directly over the `mmap` backing.
    #[inline]
    pub fn int8_row_slice(&self, row_idx: u32) -> Option<(f32, f32, &[i8])> {
        let idx = row_idx as usize;
        if idx >= self.row_count {
            return None;
        }
        let base = self.int8_off + idx * self.int8_stride;
        let scale = f32::from_bits(read_u32_le(&self.bytes, base)?);
        let min_val = f32::from_bits(read_u32_le(&self.bytes, base + 4)?);
        let raw = &self.bytes[base + 8..base + 8 + self.dim];
        // SAFETY: `i8` and `u8` have identical size, alignment (1), and all bit patterns are valid.
        let i8_slice = unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<i8>(), raw.len()) };
        Some((scale, min_val, i8_slice))
    }

    /// Approximate dot product using the SIMD `int8` kernel directly over `mmap` `vec.idx`.
    /// Matches `VecRowInput::from_f32_slice` (`x ≈ center + scale * q`, `center = min_val + 127 * scale`).
    #[inline]
    pub fn approx_dot_int8(
        &self,
        row_idx: u32,
        q_i8: &[i8],
        q_scale: f32,
        q_center: f32,
        q_sum: i32,
        dot_fn: fn(&[i8], &[i8]) -> i32,
    ) -> Option<f32> {
        if q_i8.len() != self.dim {
            return None;
        }
        let (d_scale, d_min, d_i8) = self.int8_row_slice(row_idx)?;
        let raw_dot = dot_fn(d_i8, q_i8);
        let mut d_sum = 0i32;
        for &q in d_i8 {
            d_sum += i32::from(q);
        }
        let d_center = d_min + 127.0 * d_scale;
        let dim_f = self.dim as f32;
        Some(
            dim_f * d_center * q_center
                + d_center * q_scale * (q_sum as f32)
                + q_center * d_scale * (d_sum as f32)
                + d_scale * q_scale * (raw_dot as f32),
        )
    }

    /// Reads the canonical `f16` bits for `row_idx`.
    pub fn f16_row(&self, row_idx: u32) -> Option<Vec<u16>> {
        let idx = row_idx as usize;
        if idx >= self.row_count {
            return None;
        }
        let base = self.f16_off + idx * self.dim * 2;
        let mut out = Vec::with_capacity(self.dim);
        for j in 0..self.dim {
            out.push(read_u16_le(&self.bytes, base + j * 2)?);
        }
        Some(out)
    }

    /// Zero-allocation dot product between `query` and `row_idx`'s `f16` slice in `vec.idx`.
    pub fn dot_f16_f32(&self, row_idx: u32, query: &[f32]) -> Option<f32> {
        let idx = row_idx as usize;
        if idx >= self.row_count || query.len() != self.dim {
            return None;
        }
        let base = self.f16_off + idx * self.dim * 2;
        let row = self.bytes.get(base..base + self.dim * 2)?;
        Some(db_index::dot_f16le_f32(row, query))
    }

    /// Zero-copy filtered HNSW / ACORN 2-hop traversal directly over the `mmap` frozen CSR graph
    /// in `vec.idx`, followed by exact `f16` reranking of the top-`4k` candidates.
    pub fn search_frozen_hnsw(
        &self,
        allowed_rows: &[u32],
        query: &[f32],
        top_k: usize,
        ef_base: usize,
        dot_fn: fn(&[i8], &[i8]) -> i32,
    ) -> Vec<(u32, f32)> {
        if top_k == 0 || allowed_rows.is_empty() || query.len() != self.dim || self.dim == 0 {
            return Vec::new();
        }
        let Some(hnsw) = &self.hnsw else {
            return Vec::new();
        };
        let Some(ep) = hnsw.entry_point else {
            return Vec::new();
        };

        // Quantize query once for asymmetric int8 scoring directly over mmap vec.idx.
        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        for &x in query {
            min_val = min_val.min(x);
            max_val = max_val.max(x);
        }
        if !min_val.is_finite() || !max_val.is_finite() {
            min_val = 0.0;
            max_val = 0.0;
        }
        let range = max_val - min_val;
        let q_scale = if range <= f32::EPSILON {
            1.0
        } else {
            range / 254.0
        };
        let q_center = min_val + 127.0 * q_scale;
        let mut q_i8 = Vec::with_capacity(self.dim);
        let mut q_sum = 0i32;
        for &x in query {
            let q = ((x - min_val) / q_scale - 127.0)
                .round()
                .clamp(-127.0, 127.0) as i8;
            q_i8.push(q);
            q_sum += i32::from(q);
        }

        let score_node = |id: u32| -> f32 {
            self.approx_dot_int8(id, &q_i8, q_scale, q_center, q_sum, dot_fn)
                .unwrap_or(f32::NEG_INFINITY)
        };

        #[derive(Clone, Copy)]
        struct Cand {
            score: f32,
            id: u32,
        }
        impl PartialEq for Cand {
            fn eq(&self, other: &Self) -> bool {
                self.id == other.id && self.score.to_bits() == other.score.to_bits()
            }
        }
        impl Eq for Cand {}
        impl PartialOrd for Cand {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for Cand {
            fn cmp(&self, other: &Self) -> Ordering {
                self.score
                    .total_cmp(&other.score)
                    .then_with(|| other.id.cmp(&self.id))
            }
        }

        // Greedy descent on upper layers
        let mut curr = ep;
        let mut curr_score = score_node(curr);
        for layer in hnsw.upper_layers.iter().rev() {
            loop {
                let mut improved = false;
                if let Some(nbs) = layer.get(&curr) {
                    for &nb in nbs {
                        let s = score_node(nb);
                        if s > curr_score {
                            curr = nb;
                            curr_score = s;
                            improved = true;
                        }
                    }
                }
                if !improved {
                    break;
                }
            }
        }

        let n_nodes = hnsw.node_count;
        let selectivity = (allowed_rows.len() as f64) / (n_nodes.max(1) as f64);
        let acorn_two_hop = selectivity < 0.05;
        let scaled = ((top_k as f64) / selectivity.max(1e-4).powf(0.6)).ceil() as usize;
        // 512 bounds the automatic widening only; a larger `ef_base` is an explicit request.
        let ef = scaled.min(512).max(ef_base);

        let words = n_nodes.div_ceil(64);
        let mut visited = vec![0u64; words];
        let mut allowed_bits = vec![0u64; words];
        for &r in allowed_rows {
            let idx = r as usize;
            if idx < n_nodes {
                allowed_bits[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
        let is_allowed = |id: u32| -> bool {
            let idx = id as usize;
            idx < n_nodes && (allowed_bits[idx >> 6] & (1u64 << (idx & 63))) != 0
        };
        let mark_visited = |vis: &mut [u64], id: u32| -> bool {
            let idx = id as usize;
            if idx >= n_nodes {
                return false;
            }
            let mask = 1u64 << (idx & 63);
            if (vis[idx >> 6] & mask) != 0 {
                return false;
            }
            vis[idx >> 6] |= mask;
            true
        };

        let mut candidates: BinaryHeap<Cand> = BinaryHeap::new();
        let mut results: BinaryHeap<Reverse<Cand>> = BinaryHeap::new();

        let mut seeds = Vec::with_capacity(5);
        seeds.push(curr);
        if acorn_two_hop {
            let step = (allowed_rows.len() / 4).max(1);
            for &r in allowed_rows.iter().step_by(step).take(4) {
                if (r as usize) < n_nodes {
                    seeds.push(r);
                }
            }
        }
        for seed in seeds {
            if mark_visited(&mut visited, seed) {
                let c = Cand {
                    score: score_node(seed),
                    id: seed,
                };
                candidates.push(c);
                if is_allowed(seed) {
                    results.push(Reverse(c));
                }
            }
        }

        while let Some(u) = candidates.pop() {
            if results.len() >= ef && u.score < results.peek().unwrap().0.score {
                break;
            }
            let uid = u.id as usize;
            let s0 = read_u32_le(&self.bytes, hnsw.l0_offsets_off + uid * 4).unwrap_or(0) as usize;
            let e0 =
                read_u32_le(&self.bytes, hnsw.l0_offsets_off + (uid + 1) * 4).unwrap_or(0) as usize;
            let mut two_hop_used = 0usize;
            for ei in s0..e0 {
                let v = read_u32_le(&self.bytes, hnsw.l0_edges_off + ei * 4).unwrap_or(0);
                if !mark_visited(&mut visited, v) {
                    continue;
                }
                if is_allowed(v) {
                    let s = score_node(v);
                    if results.len() < ef || s > results.peek().unwrap().0.score {
                        let c = Cand { score: s, id: v };
                        candidates.push(c);
                        results.push(Reverse(c));
                        if results.len() > ef {
                            results.pop();
                        }
                    }
                } else if acorn_two_hop && two_hop_used < 32 {
                    let vid = v as usize;
                    let s2 = read_u32_le(&self.bytes, hnsw.l0_offsets_off + vid * 4).unwrap_or(0)
                        as usize;
                    let e2 = read_u32_le(&self.bytes, hnsw.l0_offsets_off + (vid + 1) * 4)
                        .unwrap_or(0) as usize;
                    for wi in s2..e2 {
                        if two_hop_used >= 32 {
                            break;
                        }
                        let w = read_u32_le(&self.bytes, hnsw.l0_edges_off + wi * 4).unwrap_or(0);
                        if is_allowed(w) && mark_visited(&mut visited, w) {
                            two_hop_used += 1;
                            let s = score_node(w);
                            if results.len() < ef || s > results.peek().unwrap().0.score {
                                let c = Cand { score: s, id: w };
                                candidates.push(c);
                                results.push(Reverse(c));
                                if results.len() > ef {
                                    results.pop();
                                }
                            }
                        }
                    }
                } else {
                    let s = score_node(v);
                    if results.len() < ef || s > results.peek().unwrap().0.score {
                        candidates.push(Cand { score: s, id: v });
                    }
                }
            }
        }

        let mut prelim: Vec<Cand> = results.into_iter().map(|r| r.0).collect();
        prelim.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
        let rerank_k = top_k.saturating_mul(4).max(32);
        let mut reranked: Vec<(u32, f32)> = prelim
            .into_iter()
            .take(rerank_k)
            .filter_map(|c| self.dot_f16_f32(c.id, query).map(|sc| (c.id, sc)))
            .collect();
        reranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        reranked.truncate(top_k);
        reranked
    }
}

// ---------------------------------------------------------------------------
// 3. graph.csr (`ADB_CSR1`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CsrEdge {
    pub target_record_id: u64,
    pub edge_kind: u16,
    pub flags: u16,
    pub weight: f32,
}

/// Encodes forward and reverse CSR adjacency arrays into `graph.csr` (`ADB_CSR1`).
pub fn encode_csr_file(fwd: &[Vec<CsrEdge>], rev: &[Vec<CsrEdge>]) -> Result<Vec<u8>> {
    if fwd.len() != rev.len() {
        return Err(DbError::Codec(
            "graph.csr fwd/rev node_count mismatch".into(),
        ));
    }
    let node_count = u32::try_from(fwd.len())
        .map_err(|_| DbError::Codec("graph.csr node_count overflows u32".into()))?;
    let fwd_edge_count: usize = fwd.iter().map(Vec::len).sum();
    let rev_edge_count: usize = rev.iter().map(Vec::len).sum();

    let offsets_len = (fwd.len() + 1) * 4;
    let fwd_offsets_off = CSR_HEADER_LEN;
    let fwd_edges_off = align_up(fwd_offsets_off + offsets_len, 8);
    let rev_offsets_off = align_up(fwd_edges_off + fwd_edge_count * CSR_EDGE_LEN, 8);
    let rev_edges_off = align_up(rev_offsets_off + offsets_len, 8);
    let total_len = rev_edges_off + rev_edge_count * CSR_EDGE_LEN;

    let mut out = vec![0u8; total_len];
    out[0..8].copy_from_slice(CSR_MAGIC);
    out[8..12].copy_from_slice(&node_count.to_le_bytes());
    out[12..16].copy_from_slice(&(fwd_edge_count as u32).to_le_bytes());
    out[16..20].copy_from_slice(&(rev_edge_count as u32).to_le_bytes());
    out[24..32].copy_from_slice(&(fwd_offsets_off as u64).to_le_bytes());
    out[32..40].copy_from_slice(&(fwd_edges_off as u64).to_le_bytes());
    out[40..48].copy_from_slice(&(rev_offsets_off as u64).to_le_bytes());
    out[48..56].copy_from_slice(&(rev_edges_off as u64).to_le_bytes());

    let write_csr = |buf: &mut [u8], adj: &[Vec<CsrEdge>], off_base: usize, edge_base: usize| {
        let mut cursor = 0u32;
        for (i, list) in adj.iter().enumerate() {
            buf[off_base + i * 4..off_base + i * 4 + 4].copy_from_slice(&cursor.to_le_bytes());
            for e in list {
                let p = edge_base + (cursor as usize) * CSR_EDGE_LEN;
                buf[p..p + 8].copy_from_slice(&e.target_record_id.to_le_bytes());
                buf[p + 8..p + 10].copy_from_slice(&e.edge_kind.to_le_bytes());
                buf[p + 10..p + 12].copy_from_slice(&e.flags.to_le_bytes());
                buf[p + 12..p + 16].copy_from_slice(&e.weight.to_le_bytes());
                cursor += 1;
            }
        }
        let last = adj.len();
        buf[off_base + last * 4..off_base + last * 4 + 4].copy_from_slice(&cursor.to_le_bytes());
    };

    write_csr(&mut out, fwd, fwd_offsets_off, fwd_edges_off);
    write_csr(&mut out, rev, rev_offsets_off, rev_edges_off);
    Ok(out)
}

#[derive(Debug)]
pub struct CsrSegmentReader {
    bytes: IndexBacking,
    pub node_count: usize,
    fwd_offsets_off: usize,
    fwd_edges_off: usize,
    rev_offsets_off: usize,
    rev_edges_off: usize,
}

impl CsrSegmentReader {
    pub fn open<I: StorageIo>(io: &I, path: &Path) -> Result<Self> {
        Self::from_backing(io.map_readonly(path)?)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::from_backing(IndexBacking::Owned(bytes))
    }

    pub fn from_backing(bytes: IndexBacking) -> Result<Self> {
        if bytes.len() < CSR_HEADER_LEN || &bytes[0..8] != CSR_MAGIC {
            return Err(DbError::Codec("invalid graph.csr header".into()));
        }
        let node_count = read_u32_le(&bytes, 8).unwrap_or(0) as usize;
        let fwd_offsets_off = read_u64_le(&bytes, 24).unwrap_or(0) as usize;
        let fwd_edges_off = read_u64_le(&bytes, 32).unwrap_or(0) as usize;
        let rev_offsets_off = read_u64_le(&bytes, 40).unwrap_or(0) as usize;
        let rev_edges_off = read_u64_le(&bytes, 48).unwrap_or(0) as usize;
        Ok(Self {
            bytes,
            node_count,
            fwd_offsets_off,
            fwd_edges_off,
            rev_offsets_off,
            rev_edges_off,
        })
    }

    pub const fn backing(&self) -> &IndexBacking {
        &self.bytes
    }

    fn read_edges(&self, node_idx: u32, off_base: usize, edge_base: usize) -> Vec<CsrEdge> {
        let idx = node_idx as usize;
        if idx >= self.node_count {
            return Vec::new();
        }
        let start = read_u32_le(&self.bytes, off_base + idx * 4).unwrap_or(0) as usize;
        let end = read_u32_le(&self.bytes, off_base + (idx + 1) * 4).unwrap_or(0) as usize;
        let mut out = Vec::with_capacity(end.saturating_sub(start));
        for e in start..end {
            let p = edge_base + e * CSR_EDGE_LEN;
            if let (Some(target), Some(kind), Some(flags), Some(w_bits)) = (
                read_u64_le(&self.bytes, p),
                read_u16_le(&self.bytes, p + 8),
                read_u16_le(&self.bytes, p + 10),
                read_u32_le(&self.bytes, p + 12),
            ) {
                out.push(CsrEdge {
                    target_record_id: target,
                    edge_kind: kind,
                    flags,
                    weight: f32::from_bits(w_bits),
                });
            }
        }
        out
    }

    pub fn fwd_edges(&self, node_idx: u32) -> Vec<CsrEdge> {
        self.read_edges(node_idx, self.fwd_offsets_off, self.fwd_edges_off)
    }

    pub fn rev_edges(&self, node_idx: u32) -> Vec<CsrEdge> {
        self.read_edges(node_idx, self.rev_offsets_off, self.rev_edges_off)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn companion_files_roundtrip_bm25_vec_and_csr() {
        // 1. text.bm25
        let mut postings = BTreeMap::new();
        postings.insert(42u64, vec![(0u32, 3u16), (2u32, 1u16)]);
        postings.insert(99u64, vec![(1u32, 2u16)]);
        let bm25_bytes = encode_bm25_file(&[10, 20, 30], &postings).unwrap();
        let bm25 = Bm25SegmentReader::from_bytes(bm25_bytes).unwrap();
        assert_eq!(bm25.avg_doc_len_x100, 2000);
        assert_eq!(bm25.doc_len(1), Some(20));
        assert_eq!(bm25.postings(42), vec![(0, 3), (2, 1)]);
        assert!(bm25.postings(7).is_empty());

        // 2. vec.idx
        let vec_bytes = encode_vec_file(
            4,
            &[VecRowInput {
                scale: 0.25,
                min_val: -1.0,
                int8_vec: vec![10, -20, 30, -40],
                bin_words: vec![0b0101],
                f16_vec: vec![0x3c00, 0x0000, 0x3c00, 0x0000],
            }],
        )
        .unwrap();
        let vr = VecSegmentReader::from_bytes(vec_bytes).unwrap();
        let (scale, min_val, i8v) = vr.int8_row(0).unwrap();
        assert_eq!(scale, 0.25);
        assert_eq!(min_val, -1.0);
        assert_eq!(i8v, vec![10, -20, 30, -40]);
        assert_eq!(vr.bin_words_len(), 1);
        assert_eq!(vr.hamming_distance_bin(0, &[0b0101]), Some(0));
        assert_eq!(vr.hamming_distance_bin(0, &[0b0111]), Some(1));
        assert_eq!(vr.hamming_distance_bin(0, &[0b1010]), Some(4));
        assert_eq!(vr.f16_row(0).unwrap(), vec![0x3c00, 0x0000, 0x3c00, 0x0000]);

        // 3. graph.csr
        let e01 = CsrEdge {
            target_record_id: 1,
            edge_kind: 2,
            flags: 0,
            weight: 0.85,
        };
        let e10 = CsrEdge {
            target_record_id: 0,
            edge_kind: 2,
            flags: 1,
            weight: 0.85,
        };
        let csr_bytes = encode_csr_file(&[vec![e01], vec![]], &[vec![], vec![e10]]).unwrap();
        let csr = CsrSegmentReader::from_bytes(csr_bytes).unwrap();
        assert_eq!(csr.fwd_edges(0), vec![e01]);
        assert_eq!(csr.rev_edges(1), vec![e10]);
        assert!(csr.fwd_edges(1).is_empty());
    }
}
