//! 5-stage Hybrid Query Pipeline:
//! 1. RoaringBitmap + MVCC + TTL pre-filter
//! 2. Multi-modal retrieval (3-regime SIMD Vector + Okapi BM25 + 1-hop Graph boost)
//! 3. Reciprocal Rank Fusion (RRF)
//! 4. Exponential recency decay + importance weighting
//! 5. `MAX_TOKENS` compact context serialization via `BudgetedWriter`

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::RwLock;

use db_core::{BranchId, BranchPolicy, Clock, MemFilter, Record, Result, ShardEngine, StorageIo};
use db_index::{SearchRegime, SimdKernels, VectorIndex};
use db_primitives::budget::BudgetedWriter;
use db_primitives::fnv1a_64_lower;
use db_primitives::roaring::RoaringBitmap;

use crate::bm25::Bm25Index;
use crate::rrf_score;

use crate::view::{self, View, ViewCache, NO_POS};

/// The default [`HybridQuery::ef_base`].
pub const DEFAULT_EF_BASE: usize = 64;

/// Hybrid multi-modal query request.
#[derive(Debug, Clone)]
pub struct HybridQuery {
    pub branch_id: BranchId,
    pub snapshot_lsn: Option<u64>,
    pub filter: MemFilter,
    pub text_query: Option<String>,
    pub vector_query: Option<Vec<f32>>,
    pub graph_seed_ids: Vec<u64>,
    pub top_k: usize,
    /// How hard vector search looks, trading speed for recall. It widens the graph beam and, on
    /// flushed rows that are scanned, the number of candidates rescored. Values below
    /// [`DEFAULT_EF_BASE`] do not narrow the scan.
    pub ef_base: usize,
    pub vec_weight: f32,
    pub bm25_weight: f32,
    pub graph_weight: f32,
    pub recency_half_life_ns: Option<u64>,
    pub max_tokens: Option<usize>,
}

impl HybridQuery {
    pub fn new(branch_id: BranchId, top_k: usize) -> Self {
        Self {
            branch_id,
            snapshot_lsn: None,
            filter: MemFilter::default(),
            text_query: None,
            vector_query: None,
            graph_seed_ids: Vec::new(),
            top_k,
            ef_base: DEFAULT_EF_BASE,
            vec_weight: 1.0,
            bm25_weight: 1.0,
            graph_weight: 0.25,
            recency_half_life_ns: None,
            max_tokens: None,
        }
    }
}

/// Ranked result from the 5-stage hybrid query pipeline.
#[derive(Debug, Clone)]
pub struct HybridHit {
    pub record: Record,
    pub score: f32,
    pub vec_rank: Option<usize>,
    pub bm25_rank: Option<usize>,
    pub graph_boost: f32,
}

/// Full query response including optional `MAX_TOKENS` budgeted agent context.
#[derive(Debug, Clone)]
pub struct HybridQueryResponse {
    pub hits: Vec<HybridHit>,
    pub vector_regime: Option<SearchRegime>,
    pub compact_context: Option<String>,
}

/// Computes exponential recency decay in `(0.0, 1.0]` given a half-life in nanoseconds.
#[inline]
pub fn recency_decay(now_ns: u64, created_at_ns: u64, half_life_ns: u64) -> f32 {
    if half_life_ns == 0 || now_ns <= created_at_ns {
        return 1.0;
    }
    let age = (now_ns - created_at_ns) as f64;
    let half_lives = age / (half_life_ns as f64);
    (0.5f64.powf(half_lives)) as f32
}

#[inline]
fn position(table: &[u32], row_idx: u32) -> Option<usize> {
    match table.get(row_idx as usize) {
        Some(&pos) if pos != NO_POS => Some(pos as usize),
        _ => None,
    }
}

/// Keeps the `k` best `(position, score)` hits, best first, ties broken by record id. Selecting
/// before sorting avoids ordering candidates that are about to be dropped.
fn keep_top(hits: &mut Vec<(usize, f32)>, k: usize, view: &View<'_>) {
    let order = |a: &(usize, f32), b: &(usize, f32)| {
        b.1.total_cmp(&a.1)
            .then(view.meta(a.0).record_id.cmp(&view.meta(b.0).record_id))
    };
    if hits.len() > k {
        hits.select_nth_unstable_by(k, order);
        hits.truncate(k);
    }
    hits.sort_unstable_by(order);
}

/// A memtable row whose vector is not in the index yet; its record holds it.
struct Unfilled {
    branch_id: BranchId,
    record_id: u64,
    lsn: u64,
    row_idx: u32,
}

/// The memtable's vector index. Both halves of it, quantized vectors and graph, are built by the
/// first query that needs them: until then each vector is held once, by its record.
struct MemVectors {
    index: VectorIndex,
    unfilled: Vec<Unfilled>,
}

/// End-to-end shard-local hybrid collection wiring `ShardEngine`, `VectorIndex`, `Bm25Index`,
/// and 1-hop graph adjacency.
pub struct HybridCollection<S: StorageIo + Clone, C: Clock> {
    shard: ShardEngine<S, C>,
    clock: C,
    vec_dim: usize,
    simd: SimdKernels,
    /// Behind a lock because queries build it.
    vectors: RwLock<MemVectors>,
    bm25_index: Bm25Index,
    /// Maps `(record_id, lsn)` -> dense `row_idx` in `vector_index` and `bm25_index`.
    version_to_row: HashMap<(u64, u64), u32>,
    /// Forward/reverse 1-hop graph weights: `source_id -> Vec<(neighbor_id, weight)>`.
    graph_adj: HashMap<u64, Vec<(u64, f32)>>,
    next_row_idx: u32,
    /// Rows that hold a graph node only to stay aligned; vector search skips them.
    vectorless: RoaringBitmap,
    views: ViewCache,
}

impl<S: StorageIo + Clone, C: Clock + Clone> HybridCollection<S, C> {
    pub fn open(
        io: S,
        clock: C,
        root: PathBuf,
        shard_id: u16,
        main_policy: BranchPolicy,
        vec_dim: usize,
    ) -> Result<Self> {
        let shard = ShardEngine::open(io, clock.clone(), root, shard_id, main_policy)?;
        let mut col = Self {
            shard,
            clock,
            vec_dim,
            simd: SimdKernels::detect(),
            vectors: RwLock::new(MemVectors {
                index: VectorIndex::new(vec_dim),
                unfilled: Vec::new(),
            }),
            bm25_index: Bm25Index::new(),
            version_to_row: HashMap::new(),
            graph_adj: HashMap::new(),
            next_row_idx: 0,
            vectorless: RoaringBitmap::new(),
            views: ViewCache::default(),
        };
        // Hydrate ONLY the WAL-replayed active memtables (across `main` and active child branches)
        // into heap indexes; flushed `mmap` Segment Bundles (`vec.idx`, `text.bm25`, `graph.csr`)
        // are scored directly off-heap.
        for branch_id in col.shard.branch_ids() {
            let existing: Vec<Record> = col
                .shard
                .filter_records(branch_id, &MemFilter::default(), None)?
                .into_iter()
                .cloned()
                .collect();
            col.index_records(branch_id, &existing);
        }
        Ok(col)
    }

    /// Number of active memtable record versions currently hydrated in heap indexes.
    pub fn heap_indexed_count(&self) -> usize {
        self.version_to_row.len()
    }

    pub fn shard(&self) -> &ShardEngine<S, C> {
        &self.shard
    }

    pub fn shard_mut(&mut self) -> &mut ShardEngine<S, C> {
        &mut self.shard
    }

    /// Adds records to the in-memory indexes. A row has one index in both the vector and the BM25
    /// index, so with vectors enabled a record without one still takes a graph node.
    fn index_records<'a>(
        &mut self,
        branch_id: BranchId,
        records: impl IntoIterator<Item = &'a Record>,
    ) {
        let new: Vec<&Record> = records
            .into_iter()
            .filter(|r| !self.version_to_row.contains_key(&(r.id, r.lsn)))
            .collect();
        let first = if self.vec_dim > 0 {
            let dim = self.vec_dim;
            let has_vector: Vec<bool> = new
                .iter()
                .map(|r| r.vector.as_ref().is_some_and(|v| v.len() == dim))
                .collect();
            let vectors = self.vectors.get_mut().expect("vector index lock");
            let first = vectors.index.reserve_batch(&has_vector);
            for ((row_idx, record), has) in (first..).zip(&new).zip(has_vector) {
                if has {
                    vectors.unfilled.push(Unfilled {
                        branch_id,
                        record_id: record.id,
                        lsn: record.lsn,
                        row_idx,
                    });
                } else {
                    self.vectorless.insert(row_idx);
                }
            }
            first
        } else {
            self.next_row_idx
        };

        for (row_idx, record) in (first..).zip(new) {
            self.next_row_idx = row_idx + 1;
            if let Some(txt) = &record.text {
                self.bm25_index.insert(row_idx, txt);
            }

            for edge in &record.edges {
                self.graph_adj
                    .entry(record.id)
                    .or_default()
                    .push((edge.target_id, edge.weight));
                self.graph_adj
                    .entry(edge.target_id)
                    .or_default()
                    .push((record.id, edge.weight));
            }

            self.version_to_row.insert((record.id, record.lsn), row_idx);
        }
    }

    /// Durably writes `record` to `branch_id` and updates vector, BM25, and graph indexes.
    pub fn put(&mut self, branch_id: BranchId, mut record: Record) -> Result<u64> {
        let lsn = self.shard.put(branch_id, record.clone())?;
        record.lsn = lsn;
        self.index_records(branch_id, [&record]);
        Ok(lsn)
    }

    /// Group-committed batch write to `branch_id` (1 WAL write + 1 `fsync`), then updates
    /// vector, BM25, and graph indexes.
    pub fn put_batch(&mut self, branch_id: BranchId, mut records: Vec<Record>) -> Result<u64> {
        if records.is_empty() {
            return self.shard.durable_lsn(branch_id);
        }
        let end_lsn = self.shard.put_batch(branch_id, records.clone())?;
        let start_lsn = end_lsn + 1 - (records.len() as u64);
        for (idx, rec) in records.iter_mut().enumerate() {
            rec.lsn = start_lsn + (idx as u64);
        }
        self.index_records(branch_id, &records);
        Ok(end_lsn)
    }

    pub fn set_exact_scan_threshold(&mut self, threshold: u64) {
        let vectors = self.vectors.get_mut().expect("vector index lock");
        vectors.index.set_exact_scan_threshold(threshold);
    }

    /// Quantizes the vectors of the rows written since the last vector search.
    fn fill_vectors(&self, vectors: &mut MemVectors) -> Result<()> {
        if vectors.unfilled.is_empty() {
            return Ok(());
        }
        let branches = self.shard.branch_ids();
        let mut rows: Vec<(u32, &[f32])> = Vec::with_capacity(vectors.unfilled.len());
        for row in &vectors.unfilled {
            // A row flushed or dropped since it was written is no longer searched here.
            if !branches.contains(&row.branch_id) {
                continue;
            }
            let found = self
                .shard
                .get(row.branch_id, row.record_id, Some(row.lsn))?;
            if let Some(vector) = found
                .filter(|r| r.lsn == row.lsn)
                .and_then(|r| r.vector.as_deref())
            {
                rows.push((row.row_idx, vector));
            }
        }
        vectors.index.fill_batch(&rows);
        vectors.unfilled = Vec::new();
        Ok(())
    }

    /// Executes the full 5-stage hybrid query pipeline.
    pub fn query(&self, q: &HybridQuery) -> Result<HybridQueryResponse> {
        if q.top_k == 0 {
            return Ok(HybridQueryResponse {
                hits: Vec::new(),
                vector_regime: None,
                compact_context: None,
            });
        }

        // Stage 1: Metadata-only MVCC + TTL + RoaringBitmap pre-filter (zero payload decoding).
        let mut held = None;
        let view = view::visible(
            &self.views,
            &self.shard,
            self.clock.now_ns(),
            q.branch_id,
            &q.filter,
            q.snapshot_lsn,
            &mut held,
        )?;
        if view.is_empty() {
            return Ok(HybridQueryResponse {
                hits: Vec::new(),
                vector_regime: None,
                compact_context: q
                    .max_tokens
                    .map(|b| BudgetedWriter::new("# bloodydb hits (0)", b).finish(None)),
            });
        }

        let mut mem_allowed_mask = RoaringBitmap::new();
        // Row indexes are dense, so row -> visible position is an array, not a hash map.
        let mut mem_row_to_pos: Vec<u32> = Vec::new();
        for (pos, vis) in view.memtable() {
            if let Some(&row_idx) = self.version_to_row.get(&(vis.record_id, vis.lsn)) {
                if mem_row_to_pos.is_empty() {
                    mem_row_to_pos.resize(self.next_row_idx as usize, NO_POS);
                }
                mem_allowed_mask.insert(row_idx);
                mem_row_to_pos[row_idx as usize] = pos as u32;
            }
        }
        let need_graph = !q.graph_seed_ids.is_empty();

        let candidate_k = q.top_k.saturating_mul(4).max(q.top_k);

        // Stage 2a: Vector search across memtable (3-regime SIMD/HNSW/ACORN) + direct `mmap` `vec.idx`.
        let mut vector_regime: Option<SearchRegime> = None;
        let mut vec_hits: Vec<(usize, f32)> = Vec::new();
        if let Some(vq) = &q.vector_query {
            if self.vec_dim > 0 && vq.len() == self.vec_dim {
                let with_vector = &mem_allowed_mask - &self.vectorless;
                let mut held = self.vectors.read().expect("vector index lock");
                if !with_vector.is_empty()
                    && (!held.unfilled.is_empty() || held.index.needs_link(&with_vector))
                {
                    drop(held);
                    {
                        let mut vectors = self.vectors.write().expect("vector index lock");
                        self.fill_vectors(&mut vectors)?;
                        if vectors.index.needs_link(&with_vector) {
                            vectors.index.link_pending(&with_vector);
                        }
                    }
                    held = self.vectors.read().expect("vector index lock");
                }
                let index = &held.index;
                if !with_vector.is_empty() && !index.is_empty() {
                    let res = index.search_filtered(vq, &with_vector, candidate_k, q.ef_base);
                    vector_regime = Some(res.regime);
                    for (row_idx, score) in res.hits {
                        if let Some(pos) = position(&mem_row_to_pos, row_idx) {
                            vec_hits.push((pos, score));
                        }
                    }
                }
                if !view.segments.is_empty() {
                    // Lazily quantize the query once for 3-tier `1-bit POPCNT` -> `int8` -> `f16` funnel on mmap segments.
                    let mut query_quant: Option<(Vec<i8>, f32, f32, i32)> = None;
                    let mut query_bin: Option<Vec<u64>> = None;
                    let rerank_k = candidate_k
                        .saturating_mul(4)
                        .max(32)
                        .saturating_mul(q.ef_base.max(DEFAULT_EF_BASE))
                        / DEFAULT_EF_BASE;
                    let bin_k = rerank_k.saturating_mul(4).max(128);

                    for rows in &view.segments {
                        let run = rows.rows.as_slice();
                        if run.is_empty() {
                            continue;
                        }
                        let Some(seg) = self.shard.segment_by_id(rows.branch_id, rows.segment_id)
                        else {
                            continue;
                        };
                        let Some(vec_reader) = seg.vec_index() else {
                            continue;
                        };
                        if vec_reader.dim != vq.len() {
                            continue;
                        }
                        // The graph pays off only when most of the segment is visible. Under a
                        // narrower filter a scan of the matching rows is faster and finds more.
                        if vec_reader.has_frozen_hnsw()
                            && run.len() > db_index::EXACT_SIMD_SCAN_THRESHOLD as usize
                            && run.len() >= vec_reader.row_count / 2
                        {
                            vector_regime.get_or_insert(SearchRegime::InlineFilteredHnsw);
                            let hnsw_hits = vec_reader.search_frozen_hnsw(
                                run,
                                vq,
                                candidate_k,
                                q.ef_base,
                                self.simd.dot_i8,
                            );
                            for (hit_row, score) in hnsw_hits {
                                if let Some(pos) = position(&rows.row_to_pos, hit_row) {
                                    vec_hits.push((pos, score));
                                }
                            }
                            continue;
                        }

                        if vector_regime.is_none() {
                            vector_regime = Some(SearchRegime::ExactSimdScan);
                        }

                        if run.len() > rerank_k {
                            // Stage 2a-0: Zero-copy 1-bit binary `POPCNT` pre-screen on very large segments.
                            let int8_candidates: Vec<(u32, usize)> = if run.len() > bin_k {
                                let q_bin = query_bin.get_or_insert_with(|| {
                                    let mut words = vec![0u64; vq.len().div_ceil(64)];
                                    for (i, &x) in vq.iter().enumerate() {
                                        if x >= 0.0 {
                                            words[i / 64] |= 1u64 << (i % 64);
                                        }
                                    }
                                    words
                                });
                                let mut hamming: Vec<(u32, usize, u32)> =
                                    Vec::with_capacity(run.len());
                                for &row_idx in run {
                                    if let Some(dist) =
                                        vec_reader.hamming_distance_bin(row_idx, q_bin)
                                    {
                                        let pos = rows.row_to_pos[row_idx as usize] as usize;
                                        hamming.push((row_idx, pos, dist));
                                    }
                                }
                                if hamming.len() > bin_k {
                                    hamming.select_nth_unstable_by_key(bin_k, |&(_, _, d)| d);
                                    hamming.truncate(bin_k);
                                }
                                hamming.into_iter().map(|(r, p, _)| (r, p)).collect()
                            } else {
                                run.iter()
                                    .map(|&row| (row, rows.row_to_pos[row as usize] as usize))
                                    .collect()
                            };

                            let (q_i8, q_scale, q_center, q_sum) =
                                query_quant.get_or_insert_with(|| {
                                    let mut min_val = f32::INFINITY;
                                    let mut max_val = f32::NEG_INFINITY;
                                    for &x in vq {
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
                                    let center = min_val + 127.0 * scale;
                                    let mut q_vec = Vec::with_capacity(vq.len());
                                    let mut sum = 0i32;
                                    for &x in vq {
                                        let q = ((x - min_val) / scale - 127.0)
                                            .round()
                                            .clamp(-127.0, 127.0)
                                            as i8;
                                        q_vec.push(q);
                                        sum += i32::from(q);
                                    }
                                    (q_vec, scale, center, sum)
                                });
                            // Stage 2a-i: Fast zero-copy SIMD `int8` screening over `POPCNT` survivors.
                            let mut screened: Vec<(u32, usize, f32)> =
                                Vec::with_capacity(int8_candidates.len());
                            for (row_idx, pos) in int8_candidates {
                                if let Some(approx) = vec_reader.approx_dot_int8(
                                    row_idx,
                                    q_i8,
                                    *q_scale,
                                    *q_center,
                                    *q_sum,
                                    self.simd.dot_i8,
                                ) {
                                    screened.push((row_idx, pos, approx));
                                }
                            }
                            if screened.len() > rerank_k {
                                screened
                                    .select_nth_unstable_by(rerank_k, |a, b| b.2.total_cmp(&a.2));
                                screened.truncate(rerank_k);
                            }
                            // Stage 2a-ii: Exact `f16` rerank on top-`rerank_k` screened candidates.
                            for (row_idx, pos, _) in screened {
                                if let Some(score) = vec_reader.dot_f16_f32(row_idx, vq) {
                                    vec_hits.push((pos, score));
                                }
                            }
                        } else {
                            for &row_idx in run {
                                if let Some(score) = vec_reader.dot_f16_f32(row_idx, vq) {
                                    let pos = rows.row_to_pos[row_idx as usize] as usize;
                                    vec_hits.push((pos, score));
                                }
                            }
                        }
                    }
                }
                keep_top(&mut vec_hits, candidate_k, &view);
            }
        }

        // Stage 2b: Okapi BM25 lexical search across memtable + direct `mmap` `text.bm25`.
        let mut bm25_hits: Vec<(usize, f32)> = Vec::new();
        if let Some(tq) = &q.text_query {
            if !mem_allowed_mask.is_empty() {
                for (row_idx, score) in
                    self.bm25_index
                        .search_filtered(tq, &mem_allowed_mask, candidate_k)
                {
                    if let Some(pos) = position(&mem_row_to_pos, row_idx) {
                        bm25_hits.push((pos, score));
                    }
                }
            }
            if !view.segments.is_empty() {
                // Sorted so that scores are summed in the same order on every run.
                let mut query_terms: Vec<u64> = tq
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|t| !t.is_empty())
                    .map(fnv1a_64_lower)
                    .collect();
                query_terms.sort_unstable();
                query_terms.dedup();
                if !query_terms.is_empty() {
                    // Scores are never negative, so -1 marks a position with no match yet.
                    let mut seg_scores: Vec<f32> = vec![-1.0; view.len()];
                    let mut matched: Vec<usize> = Vec::new();
                    let k1 = 1.2f32;
                    let b = 0.75f32;
                    for rows in view.segments.iter().filter(|r| !r.rows.is_empty()) {
                        let Some(seg) = self.shard.segment_by_id(rows.branch_id, rows.segment_id)
                        else {
                            continue;
                        };
                        let Some(bm25) = seg.bm25() else {
                            continue;
                        };
                        let n = (bm25.record_count.max(1)) as f32;
                        let avgdl = (bm25.avg_doc_len_x100 as f32 / 100.0).max(1.0);
                        for &term_hash in &query_terms {
                            let postings = bm25.postings(term_hash);
                            if postings.is_empty() {
                                continue;
                            }
                            let df = postings.len() as f32;
                            let idf = (((n - df + 0.5) / (df + 0.5)) + 1.0).ln().max(0.0);
                            for (row_idx, tf) in postings {
                                let Some(pos) = position(&rows.row_to_pos, row_idx) else {
                                    continue;
                                };
                                let dl = f32::from(bm25.doc_len(row_idx).unwrap_or(1)).max(1.0);
                                let tf_f = f32::from(tf);
                                let term_score = idf * (tf_f * (k1 + 1.0))
                                    / (tf_f + k1 * (1.0 - b + b * dl / avgdl));
                                if seg_scores[pos] < 0.0 {
                                    seg_scores[pos] = term_score;
                                    matched.push(pos);
                                } else {
                                    seg_scores[pos] += term_score;
                                }
                            }
                        }
                    }
                    bm25_hits.extend(matched.into_iter().map(|pos| (pos, seg_scores[pos])));
                }
            }
            keep_top(&mut bm25_hits, candidate_k, &view);
        }

        // Stage 2c: 1-hop graph neighborhood boost across memtable + direct `mmap` `graph.csr`.
        let mut graph_boosts: HashMap<usize, f32> = HashMap::new();
        if need_graph {
            let id_to_pos = view.id_positions();
            for &seed_id in &q.graph_seed_ids {
                if let Some(neighbors) = self.graph_adj.get(&seed_id) {
                    for &(nb_id, weight) in neighbors {
                        if let Some(nb_pos) = id_to_pos(nb_id) {
                            *graph_boosts.entry(nb_pos).or_insert(0.0) += weight * q.graph_weight;
                        }
                    }
                }
            }
            for rows in view.segments.iter().filter(|r| !r.rows.is_empty()) {
                let Some(seg) = self.shard.segment_by_id(rows.branch_id, rows.segment_id) else {
                    continue;
                };
                let Some(csr) = seg.csr() else {
                    continue;
                };
                for &seed_id in &q.graph_seed_ids {
                    if let Some((seed_row, false)) = seg.find_row_by_id(seed_id) {
                        for edge in csr
                            .fwd_edges(seed_row)
                            .into_iter()
                            .chain(csr.rev_edges(seed_row))
                        {
                            if let Some(nb_pos) = id_to_pos(edge.target_record_id) {
                                *graph_boosts.entry(nb_pos).or_insert(0.0) +=
                                    edge.weight * q.graph_weight;
                            }
                        }
                    } else {
                        // Seed is external to this segment: scan allowed rows' forward CSR edges.
                        for &row_idx in rows.rows.iter() {
                            let Some(pos) = position(&rows.row_to_pos, row_idx) else {
                                continue;
                            };
                            for edge in csr.fwd_edges(row_idx) {
                                if edge.target_record_id == seed_id {
                                    *graph_boosts.entry(pos).or_insert(0.0) +=
                                        edge.weight * q.graph_weight;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Stage 3: Reciprocal Rank Fusion (RRF).
        struct Acc {
            score: f32,
            vec_rank: Option<usize>,
            bm25_rank: Option<usize>,
            graph_boost: f32,
        }
        let mut fused: HashMap<usize, Acc> = HashMap::new();

        for (idx, (pos, _)) in vec_hits.iter().enumerate() {
            let rank = idx + 1;
            let entry = fused.entry(*pos).or_insert(Acc {
                score: 0.0,
                vec_rank: None,
                bm25_rank: None,
                graph_boost: 0.0,
            });
            entry.vec_rank = Some(rank);
            entry.score += rrf_score(rank, q.vec_weight);
        }

        for (idx, (pos, _)) in bm25_hits.iter().enumerate() {
            let rank = idx + 1;
            let entry = fused.entry(*pos).or_insert(Acc {
                score: 0.0,
                vec_rank: None,
                bm25_rank: None,
                graph_boost: 0.0,
            });
            entry.bm25_rank = Some(rank);
            entry.score += rrf_score(rank, q.bm25_weight);
        }

        for (pos, boost) in graph_boosts {
            let entry = fused.entry(pos).or_insert(Acc {
                score: 0.0,
                vec_rank: None,
                bm25_rank: None,
                graph_boost: 0.0,
            });
            entry.graph_boost = boost;
            entry.score += boost;
        }

        // Fallback: if neither text, vector, nor graph seeds were supplied, return filtered rows.
        if fused.is_empty()
            && q.text_query.is_none()
            && q.vector_query.is_none()
            && q.graph_seed_ids.is_empty()
        {
            for pos in view.positions().take(candidate_k) {
                fused.insert(
                    pos,
                    Acc {
                        score: 1.0,
                        vec_rank: None,
                        bm25_rank: None,
                        graph_boost: 0.0,
                    },
                );
            }
        }

        // Stage 4: Lazy payload materialization (top candidates only) + recency decay + importance.
        let now_ns = self.clock.now_ns();
        let mut hits: Vec<HybridHit> = Vec::with_capacity(fused.len());
        for (pos, acc) in fused {
            let Some(rec) = self.shard.materialize_visible(view.meta(pos))? else {
                continue;
            };
            let decay = q
                .recency_half_life_ns
                .map_or(1.0, |hl| recency_decay(now_ns, rec.created_at_ns, hl));
            let imp = 0.5 + 0.5 * rec.importance.clamp(0.0, 2.0);
            hits.push(HybridHit {
                record: rec,
                score: acc.score * decay * imp,
                vec_rank: acc.vec_rank,
                bm25_rank: acc.bm25_rank,
                graph_boost: acc.graph_boost,
            });
        }

        hits.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then(a.record.id.cmp(&b.record.id))
        });
        hits.truncate(q.top_k);

        // Stage 5: Optional MAX_TOKENS compact agent context projection.
        let compact_context = q.max_tokens.map(|budget| {
            let mut writer = BudgetedWriter::new("# bloodydb hits", budget);
            let mut omitted = 0usize;
            for hit in &hits {
                let snippet = hit.record.text.as_deref().unwrap_or("");
                let line = format!("{:.4} | {} | {}", hit.score, hit.record.id, snippet);
                if !writer.push_line(&line) {
                    omitted += 1;
                }
            }
            let footer = (omitted > 0).then(|| format!("... ({omitted} more hits omitted)"));
            writer.finish(footer.as_deref())
        });

        Ok(HybridQueryResponse {
            hits,
            vector_regime,
            compact_context,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Arc;

    use db_core::{branch_flags, AttrVal, Edge, MemoryStorageIo, MockClock, MAIN_BRANCH_ID};

    use super::*;

    fn prod_policy() -> BranchPolicy {
        BranchPolicy {
            branch_id: MAIN_BRANCH_ID,
            parent_branch_id: MAIN_BRANCH_ID,
            fork_lsn: 0,
            created_at_ns: 1_000,
            expires_at_ns: 0,
            tombstone_retention_ns: 0,
            flags: branch_flags::PROTECTED_PROD,
        }
    }

    #[test]
    fn five_stage_hybrid_pipeline_fuses_vector_bm25_graph_decay_and_budget() {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(10_000));
        let mut col = HybridCollection::open(
            io,
            Arc::clone(&clock),
            PathBuf::from("/hybrid"),
            0,
            prod_policy(),
            4,
        )
        .expect("open");

        let make_rec =
            |id: u64, created_at_ns: u64, text: &str, vec: Vec<f32>, edge: Option<u64>| {
                let mut rec = Record {
                    id,
                    lsn: 0,
                    tenant_id: 1,
                    agent_id: 42,
                    session_id: 1,
                    created_at_ns,
                    expires_at_ns: 0,
                    importance: 1.0,
                    attrs: Default::default(),
                    text: Some(text.to_string()),
                    vector: Some(vec),
                    edges: Default::default(),
                    blob_ref: None,
                };
                rec.attrs.push((1, AttrVal::Str("memory".into())));
                if let Some(target) = edge {
                    rec.edges.push(Edge {
                        target_id: target,
                        kind: 1,
                        weight: 1.0,
                    });
                }
                rec
            };

        col.put(
            MAIN_BRANCH_ID,
            make_rec(
                1,
                9_500,
                "bloodydb wal crash recovery",
                vec![1.0, 0.0, 0.0, 0.0],
                Some(99),
            ),
        )
        .unwrap();
        col.put(
            MAIN_BRANCH_ID,
            make_rec(
                2,
                1_000,
                "bloodydb wal crash recovery",
                vec![1.0, 0.0, 0.0, 0.0],
                None,
            ),
        )
        .unwrap();
        col.put(
            MAIN_BRANCH_ID,
            make_rec(
                3,
                9_900,
                "unrelated cooking recipe",
                vec![0.0, 0.0, 0.0, 1.0],
                None,
            ),
        )
        .unwrap();

        let mut q = HybridQuery::new(MAIN_BRANCH_ID, 3);
        q.filter.tenant_id = Some(1);
        q.text_query = Some("wal recovery".into());
        q.vector_query = Some(vec![1.0, 0.0, 0.0, 0.0]);
        q.graph_seed_ids = vec![99];
        q.recency_half_life_ns = Some(2_000);
        q.max_tokens = Some(128);

        let resp = col.query(&q).expect("query");
        assert_eq!(resp.vector_regime, Some(SearchRegime::ExactSimdScan));
        assert_eq!(resp.hits[0].record.id, 1);
        assert!(resp.hits[0].score > resp.hits[1].score);
        assert!(resp.hits[0].graph_boost > 0.0);
        let ctx = resp.compact_context.expect("compact context");
        assert!(ctx.contains("# bloodydb hits"));
        assert!(ctx.contains("bloodydb wal crash recovery"));
    }

    /// A query without a snapshot reuses the cached segment view and lays newer writes over it; one
    /// pinned to the durable LSN lists every row again. They must answer alike.
    #[test]
    fn cached_view_matches_a_fresh_one_through_writes_flushes_and_expiry() {
        let clock = Arc::new(MockClock::new(1_000));
        let mut col = HybridCollection::open(
            Arc::new(MemoryStorageIo::new()),
            Arc::clone(&clock),
            std::path::PathBuf::from("/view"),
            0,
            prod_policy(),
            4,
        )
        .unwrap();

        let mut seed = 7u64;
        let mut next = move |bound: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) % bound
        };
        let words = ["alpha", "beta", "gamma", "delta", "epsilon"];
        let mut compared = 0;
        for step in 0..600u64 {
            let id = next(40);
            match next(20) {
                0 if step > 50 => {
                    col.shard_mut().flush_memtable(MAIN_BRANCH_ID).unwrap();
                }
                1 | 2 => {
                    col.shard_mut().delete(MAIN_BRANCH_ID, id).unwrap();
                }
                3 => {
                    clock.advance_ns(200);
                }
                _ => {
                    let rec = Record {
                        id,
                        lsn: 0,
                        tenant_id: next(3) as u32,
                        agent_id: 1,
                        session_id: 1,
                        created_at_ns: step,
                        expires_at_ns: if next(8) == 0 {
                            clock.now_ns() + next(600)
                        } else {
                            0
                        },
                        importance: 1.0,
                        attrs: Default::default(),
                        text: Some(format!(
                            "{} {}",
                            words[next(5) as usize],
                            words[next(5) as usize]
                        )),
                        vector: Some((0..4).map(|_| next(100) as f32 / 50.0 - 1.0).collect()),
                        edges: std::iter::once(Edge {
                            target_id: next(40),
                            kind: 1,
                            weight: 1.0,
                        })
                        .collect(),
                        blob_ref: None,
                    };
                    col.put(MAIN_BRANCH_ID, rec).unwrap();
                }
            }

            let mut q = HybridQuery::new(MAIN_BRANCH_ID, 8);
            if next(2) == 0 {
                q.filter.tenant_id = Some(next(3) as u32);
            }
            match next(4) {
                0 => q.vector_query = Some(vec![1.0, 0.5, -0.5, 0.0]),
                1 => q.text_query = Some(words[next(5) as usize].into()),
                2 => q.graph_seed_ids = vec![next(40)],
                _ => {}
            }
            let answer = |q: &HybridQuery| -> Vec<(u64, u64, u32)> {
                let hits = col.query(q).unwrap().hits;
                hits.iter()
                    .map(|h| (h.record.id, h.record.lsn, h.score.to_bits()))
                    .collect()
            };
            let cached = answer(&q);
            assert_eq!(answer(&q), cached, "step {step}: a cache hit differs");
            q.snapshot_lsn = Some(col.shard().durable_lsn(MAIN_BRANCH_ID).unwrap());
            assert_eq!(cached, answer(&q), "step {step}: {q:?}");
            compared += usize::from(!cached.is_empty());
        }
        assert!(compared > 300, "only {compared} non-empty answers");
    }

    #[test]
    fn vectors_written_before_and_after_a_search_are_all_found() {
        let mut col = HybridCollection::open(
            Arc::new(MemoryStorageIo::new()),
            Arc::new(MockClock::new(1_000)),
            std::path::PathBuf::from("/lazy"),
            0,
            prod_policy(),
            4,
        )
        .unwrap();
        let record = |id: u64, vector: [f32; 4]| Record {
            id,
            lsn: 0,
            tenant_id: 1,
            agent_id: 1,
            session_id: 1,
            created_at_ns: 1,
            expires_at_ns: 0,
            importance: 1.0,
            attrs: Default::default(),
            text: None,
            vector: Some(vector.to_vec()),
            edges: Default::default(),
            blob_ref: None,
        };
        let nearest = |col: &HybridCollection<_, _>, snapshot: Option<u64>| -> u64 {
            let mut q = HybridQuery::new(MAIN_BRANCH_ID, 1);
            q.vector_query = Some(vec![1.0, 0.0, 0.0, 0.0]);
            q.snapshot_lsn = snapshot;
            col.query(&q).unwrap().hits[0].record.id
        };

        let before = col
            .put(MAIN_BRANCH_ID, record(1, [1.0, 0.0, 0.0, 0.0]))
            .unwrap();
        // Overwritten before any search: the older version keeps its own vector.
        col.put(MAIN_BRANCH_ID, record(1, [0.0, 1.0, 0.0, 0.0]))
            .unwrap();
        col.put(MAIN_BRANCH_ID, record(2, [0.6, 0.8, 0.0, 0.0]))
            .unwrap();
        assert_eq!(nearest(&col, None), 2);
        assert_eq!(nearest(&col, Some(before)), 1);

        // Flushed before any search: those rows are left unfilled and the segment serves them.
        col.put(MAIN_BRANCH_ID, record(3, [0.8, 0.6, 0.0, 0.0]))
            .unwrap();
        col.shard_mut().flush_memtable(MAIN_BRANCH_ID).unwrap();
        col.put(MAIN_BRANCH_ID, record(4, [0.0, 0.0, 1.0, 0.0]))
            .unwrap();
        assert_eq!(nearest(&col, None), 3);
        col.put(MAIN_BRANCH_ID, record(5, [0.9, 0.1, 0.0, 0.0]))
            .unwrap();
        assert_eq!(nearest(&col, None), 5);
    }

    #[test]
    fn memtable_rows_stay_distinct_when_some_records_have_no_vector() {
        let mut col = HybridCollection::open(
            Arc::new(MemoryStorageIo::new()),
            Arc::new(MockClock::new(1_000)),
            std::path::PathBuf::from("/mixed"),
            0,
            prod_policy(),
            4,
        )
        .unwrap();
        let record = |id: u64, text: &str, vector: Option<Vec<f32>>| Record {
            id,
            lsn: 0,
            tenant_id: 1,
            agent_id: 1,
            session_id: 1,
            created_at_ns: 1,
            expires_at_ns: 0,
            importance: 1.0,
            attrs: Default::default(),
            text: Some(text.into()),
            vector,
            edges: Default::default(),
            blob_ref: None,
        };
        let east = Some(vec![1.0, 0.0, 0.0, 0.0]);
        col.put(MAIN_BRANCH_ID, record(1, "apple", east.clone()))
            .unwrap();
        col.put(MAIN_BRANCH_ID, record(2, "zebra", None)).unwrap();
        col.put_batch(
            MAIN_BRANCH_ID,
            vec![record(3, "yak", east.clone()), record(4, "emu", None)],
        )
        .unwrap();

        let ids = |q: &HybridQuery| -> Vec<u64> {
            let mut ids: Vec<u64> = col
                .query(q)
                .unwrap()
                .hits
                .iter()
                .map(|h| h.record.id)
                .collect();
            ids.sort_unstable();
            ids
        };
        for (word, id) in [("apple", 1), ("zebra", 2), ("yak", 3), ("emu", 4)] {
            let mut q = HybridQuery::new(MAIN_BRANCH_ID, 10);
            q.text_query = Some(word.into());
            assert_eq!(ids(&q), [id], "{word}");
        }
        let mut q = HybridQuery::new(MAIN_BRANCH_ID, 10);
        q.vector_query = east;
        assert_eq!(ids(&q), [1, 3]);
    }

    #[test]
    fn hybrid_query_spans_flushed_mmap_segments_and_survives_reboot() {
        use db_core::OsStorageIo;

        let dir = std::env::temp_dir().join(format!(
            "bloodydb_hybrid_mmap_reboot_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let clock = Arc::new(MockClock::new(20_000));
        let mut col = HybridCollection::open(
            OsStorageIo,
            Arc::clone(&clock),
            dir.clone(),
            0,
            prod_policy(),
            4,
        )
        .expect("open initial");

        let make_rec =
            |id: u64, created_at_ns: u64, text: &str, vec: Vec<f32>, edge: Option<u64>| {
                let mut rec = Record {
                    id,
                    lsn: 0,
                    tenant_id: 1,
                    agent_id: 7,
                    session_id: 9,
                    created_at_ns,
                    expires_at_ns: 0,
                    importance: 1.0,
                    attrs: Default::default(),
                    text: Some(text.to_string()),
                    vector: Some(vec),
                    edges: Default::default(),
                    blob_ref: None,
                };
                rec.attrs.push((1, AttrVal::Str("memory".into())));
                if let Some(target) = edge {
                    rec.edges.push(Edge {
                        target_id: target,
                        kind: 1,
                        weight: 1.0,
                    });
                }
                rec
            };

        // Write 2 records and flush them to an immutable mmap Segment Bundle.
        col.put(
            MAIN_BRANCH_ID,
            make_rec(
                1,
                19_000,
                "flushed mmap segment vector",
                vec![1.0, 0.0, 0.0, 0.0],
                Some(50),
            ),
        )
        .unwrap();
        col.put(
            MAIN_BRANCH_ID,
            make_rec(
                2,
                18_000,
                "stale flushed version",
                vec![0.0, 1.0, 0.0, 0.0],
                None,
            ),
        )
        .unwrap();
        let seg_ref = col
            .shard_mut()
            .flush_memtable(MAIN_BRANCH_ID)
            .unwrap()
            .expect("flushed segment");
        assert_eq!(seg_ref.record_count, 2);
        assert_eq!(col.shard().segments(MAIN_BRANCH_ID).unwrap().len(), 1);

        // Post-flush writes: shadow record 2 and add memtable-only record 3.
        col.put(
            MAIN_BRANCH_ID,
            make_rec(
                2,
                19_500,
                "updated memtable vector",
                vec![0.9, 0.1, 0.0, 0.0],
                None,
            ),
        )
        .unwrap();
        col.put(
            MAIN_BRANCH_ID,
            make_rec(
                3,
                19_800,
                "fresh memtable segment",
                vec![0.8, 0.2, 0.0, 0.0],
                None,
            ),
        )
        .unwrap();

        // Drop and reopen from disk to verify full reboot hydration from mmap segments + WAL tail.
        drop(col);
        let reopened = HybridCollection::open(
            OsStorageIo,
            Arc::clone(&clock),
            dir.clone(),
            0,
            prod_policy(),
            4,
        )
        .expect("reopen");

        assert_eq!(reopened.shard().segments(MAIN_BRANCH_ID).unwrap().len(), 1);
        // Cold boot must NOT hydrate flushed mmap segments into heap indexes (only the 2 WAL-replayed memtable records).
        assert_eq!(reopened.heap_indexed_count(), 2);

        let mut q = HybridQuery::new(MAIN_BRANCH_ID, 5);
        q.filter.tenant_id = Some(1);
        q.filter.attrs.push((1, AttrVal::Str("memory".into())));
        q.text_query = Some("segment vector".into());
        q.vector_query = Some(vec![1.0, 0.0, 0.0, 0.0]);
        q.graph_seed_ids = vec![50];
        q.max_tokens = Some(256);

        let resp = reopened.query(&q).expect("reboot hybrid query");
        assert_eq!(resp.hits.len(), 3);
        // Record 1 is scored directly from mmap vec.idx + text.bm25 + graph.csr (zero heap hydration).
        assert_eq!(resp.hits[0].record.id, 1);
        assert_eq!(resp.hits[0].vec_rank, Some(1));
        assert!(resp.hits[0].bm25_rank.is_some());
        assert!(resp.hits[0].graph_boost > 0.0);
        // Record 2 must reflect its post-flush memtable update, not the shadowed flushed version.
        let hit2 = resp.hits.iter().find(|h| h.record.id == 2).expect("hit 2");
        assert_eq!(hit2.record.text.as_deref(), Some("updated memtable vector"));
        // Record 3 comes from the WAL-replayed memtable.
        assert!(resp.hits.iter().any(|h| h.record.id == 3));
        let ctx = resp.compact_context.expect("compact context");
        assert!(ctx.contains("flushed mmap segment vector"));
        assert!(ctx.contains("updated memtable vector"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn flush_and_compaction_build_a_graph_that_recall_settings_widen() {
        const DIM: usize = 32;
        let mut x = 0x9E37_79B9_7F4A_7C15_u64;
        let mut unit = move || {
            let mut v: Vec<f32> = (0..DIM)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x % 2001) as f32 / 1000.0 - 1.0
                })
                .collect();
            let norm = v.iter().map(|e| e * e).sum::<f32>().sqrt();
            v.iter_mut().for_each(|e| *e /= norm);
            v
        };
        let mut col = HybridCollection::open(
            Arc::new(MemoryStorageIo::new()),
            Arc::new(MockClock::new(10_000)),
            PathBuf::from("/graph"),
            0,
            prod_policy(),
            DIM,
        )
        .expect("open");
        let record = |id: u64, vector: Option<Vec<f32>>| Record {
            id,
            lsn: 0,
            tenant_id: 1,
            agent_id: 1,
            session_id: 1,
            created_at_ns: 1_000,
            expires_at_ns: 0,
            importance: 1.0,
            attrs: Default::default(),
            text: None,
            vector,
            edges: Default::default(),
            blob_ref: None,
        };
        let mut stored: Vec<(u64, Vec<f32>)> = Vec::new();
        let queries: Vec<Vec<f32>> = (0..20).map(|_| unit()).collect();
        // Recall@10 over `queries`, plus the search regime the planner chose.
        let recall = |col: &HybridCollection<_, _>, stored: &[(u64, Vec<f32>)], ef_base: usize| {
            let mut found = 0usize;
            let mut regime = None;
            for query in &queries {
                let mut exact: Vec<(f32, u64)> = stored
                    .iter()
                    .map(|(id, v)| (v.iter().zip(query).map(|(a, b)| a * b).sum(), *id))
                    .collect();
                exact.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                let truth: HashSet<u64> = exact.iter().take(10).map(|e| e.1).collect();
                let mut q = HybridQuery::new(MAIN_BRANCH_ID, 10);
                q.vector_query = Some(query.clone());
                q.ef_base = ef_base;
                let res = col.query(&q).expect("query");
                found += res
                    .hits
                    .iter()
                    .filter(|h| truth.contains(&h.record.id))
                    .count();
                regime = res.vector_regime;
            }
            (found as f64 / (10 * queries.len()) as f64, regime)
        };
        // Puts `count` vector records, plus one record without a vector every hundred.
        let mut next_id = 0u64;
        let mut fill =
            |col: &mut HybridCollection<_, _>, stored: &mut Vec<(u64, Vec<f32>)>, count: usize| {
                let mut batch = Vec::new();
                for i in 0..count {
                    next_id += 1;
                    let vector = (i % 100 != 7).then(&mut unit);
                    if let Some(v) = &vector {
                        stored.push((next_id, v.clone()));
                    }
                    batch.push(record(next_id, vector));
                }
                col.put_batch(MAIN_BRANCH_ID, batch).expect("put batch");
                col.shard_mut()
                    .flush_memtable(MAIN_BRANCH_ID)
                    .expect("flush");
            };

        fill(&mut col, &mut stored, 1_500);
        let (small, regime) = recall(&col, &stored, DEFAULT_EF_BASE);
        assert_eq!(
            regime,
            Some(SearchRegime::ExactSimdScan),
            "no graph this small"
        );
        assert!(small >= 0.9, "scan recall {small}");

        fill(&mut col, &mut stored, 4_000);
        let (default, regime) = recall(&col, &stored, DEFAULT_EF_BASE);
        assert_eq!(regime, Some(SearchRegime::InlineFilteredHnsw));
        let (wide, _) = recall(&col, &stored, 2_000);
        assert!(wide >= default, "wide {wide} below default {default}");
        assert!(wide >= 0.97, "wide recall {wide}");

        let mut narrow = HybridQuery::new(MAIN_BRANCH_ID, 10);
        narrow.vector_query = Some(queries[0].clone());
        narrow.filter.tenant_id = Some(1);
        let all_rows = col.query(&narrow).expect("query").vector_regime;
        assert_eq!(all_rows, Some(SearchRegime::InlineFilteredHnsw));
        narrow.filter.tenant_id = Some(2);
        assert!(col.query(&narrow).expect("query").hits.is_empty());

        fill(&mut col, &mut stored, 2_500);
        col.shard_mut()
            .compact_l0_to_l1(MAIN_BRANCH_ID)
            .expect("compact")
            .expect("compaction ran");
        let (compacted, regime) = recall(&col, &stored, 2_000);
        assert_eq!(regime, Some(SearchRegime::InlineFilteredHnsw));
        assert!(compacted >= 0.97, "compacted recall {compacted}");
        let (huge, _) = recall(&col, &stored, usize::MAX);
        assert!(huge >= compacted, "unbounded {huge}");
    }

    #[test]
    fn frozen_hnsw_vec_segment_high_recall_and_crc32_verification() {
        use db_core::{encode_vec_file, VecRowInput, VecSegmentReader};

        let dim = 64usize;
        let n = 600usize;
        let make_vec = |seed: u64| -> Vec<f32> {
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
        };

        let mut index = VectorIndex::new(dim);
        let mut raw_vecs = Vec::with_capacity(n);
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
            let v = make_vec((i as u64) + 1);
            index.insert(&v);
            rows.push(VecRowInput::from_f32_slice(Some(&v), dim));
            raw_vecs.push(v);
        }

        let mut vec_bytes = encode_vec_file(dim as u16, &rows).expect("encode vec.idx");
        let tail = index.export_frozen_hnsw_tail();
        vec_bytes.extend_from_slice(&tail);

        let reader = VecSegmentReader::from_bytes(vec_bytes.clone()).expect("open frozen vec.idx");
        assert!(reader.has_frozen_hnsw());

        // 50% selectivity (even rows) -> verify >= 90% Recall@10 via zero-copy CSR HNSW.
        let allowed: Vec<u32> = (0..n as u32).step_by(2).collect();
        let query = make_vec(9_999);
        let simd = SimdKernels::detect();
        let hits = reader.search_frozen_hnsw(&allowed, &query, 10, 64, simd.dot_i8);
        assert_eq!(hits.len(), 10);

        let mut truth: Vec<(u32, f32)> = allowed
            .iter()
            .map(|&id| {
                let dot: f32 = raw_vecs[id as usize]
                    .iter()
                    .zip(query.iter())
                    .map(|(a, b)| a * b)
                    .sum();
                (id, dot)
            })
            .collect();
        truth.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let top10: HashSet<u32> = truth.iter().take(10).map(|(id, _)| *id).collect();
        let overlap = hits.iter().filter(|(id, _)| top10.contains(id)).count();
        assert!(
            overlap >= 9,
            "expected frozen HNSW recall@10 >= 0.90, got {overlap}/10"
        );

        // Tampering with a byte inside the frozen HNSW tail must fail CRC32 validation.
        let mut tampered = vec_bytes;
        let tamper_idx = tampered.len() - 8;
        tampered[tamper_idx] ^= 0xFF;
        assert!(VecSegmentReader::from_bytes(tampered).is_err());
    }
}
