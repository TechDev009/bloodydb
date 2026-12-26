//! Three-regime filtered vector executor:
//! 1. Exact SIMD `int8` scan (`K <= 2_000`) -> 100% recall
//! 2. Inline-filtered HNSW (`K > 2_000 && selectivity >= 0.05`)
//! 3. ACORN-style 2-hop filtered HNSW (`K > 2_000 && selectivity < 0.05`)
//!
//! All regimes finish with exact `f16` top-4k reranking.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use db_primitives::roaring::RoaringBitmap;

use crate::quant::{encode_f16_vec, BinaryVec, QuantizedInt8};
use crate::simd::SimdKernels;
use rayon::prelude::*;

pub const EXACT_SIMD_SCAN_THRESHOLD: u64 = 2_000;
pub const ACORN_SELECTIVITY_THRESHOLD: f64 = 0.05;

const M_MAX: usize = 16;
const M_MAX0: usize = 32;
const EF_CONSTRUCTION: usize = 64;
const EF_MAX: usize = 512;
const M_2HOP_CAP: usize = 32;
/// Most nodes searched for at once while building.
const GROUP_MAX: usize = 256;
/// Fewer items than this are not worth handing to other threads.
const PARALLEL_FROM: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchRegime {
    ExactSimdScan,
    InlineFilteredHnsw,
    AcornTwoHopHnsw,
}

#[derive(Debug, Clone)]
pub struct SearchResult {
    /// Sorted descending by exact `f16` reranked similarity score.
    pub hits: Vec<(u32, f32)>,
    pub regime: SearchRegime,
}

#[derive(Debug, Clone, Copy)]
struct ScoredNode {
    id: u32,
    score: f32,
}

impl PartialEq for ScoredNode {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.score.to_bits() == other.score.to_bits()
    }
}
impl Eq for ScoredNode {}

/// Max-heap ordering (highest similarity score first).
impl Ord for ScoredNode {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score.total_cmp(&other.score)
    }
}
impl PartialOrd for ScoredNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Min-heap wrapper (lowest similarity score at top, for maintaining top-ef results).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MinScoredNode(ScoredNode);

impl Ord for MinScoredNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other.0.score.total_cmp(&self.0.score)
    }
}
impl PartialOrd for MinScoredNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Neighbors chosen for one node, per upper layer and on layer 0.
struct Links {
    upper: Vec<(usize, Vec<u32>)>,
    layer0: Vec<u32>,
}

/// In-memory shard-local vector index supporting 3-tier quantization and 3-regime filtered search.
pub struct VectorIndex {
    dim: usize,
    kernels: SimdKernels,
    int8_arena: Vec<QuantizedInt8>,
    bin_arena: Vec<BinaryVec>,
    f16_arena: Vec<Vec<u16>>,
    layer0: Vec<Vec<u32>>,
    upper_layers: Vec<HashMap<u32, Vec<u32>>>,
    entry_point: Option<u32>,
    /// Stored rows not yet in the graph, with their levels, in row order.
    pending: Vec<(u32, usize)>,
    unlinked: RoaringBitmap,
    linked_count: usize,
    rng_state: u64,
    /// Optional override for testing HNSW/ACORN regimes on smaller synthetic datasets.
    exact_scan_threshold: u64,
}

impl VectorIndex {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            kernels: SimdKernels::detect(),
            int8_arena: Vec::new(),
            bin_arena: Vec::new(),
            f16_arena: Vec::new(),
            layer0: Vec::new(),
            upper_layers: Vec::new(),
            entry_point: None,
            pending: Vec::new(),
            unlinked: RoaringBitmap::new(),
            linked_count: 0,
            rng_state: 0x243F_6A88_85A3_08D3,
            exact_scan_threshold: EXACT_SIMD_SCAN_THRESHOLD,
        }
    }

    /// Allows tests to lower the exact-scan cutoff to exercise HNSW/ACORN on small graphs.
    pub fn with_exact_scan_threshold(mut self, threshold: u64) -> Self {
        self.exact_scan_threshold = threshold;
        self
    }

    pub fn set_exact_scan_threshold(&mut self, threshold: u64) {
        self.exact_scan_threshold = threshold;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.int8_arena.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.int8_arena.is_empty()
    }

    #[inline]
    pub fn simd_backend(&self) -> &'static str {
        self.kernels.backend_name
    }

    fn next_rand_f64(&mut self) -> f64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn sample_level(&mut self) -> usize {
        let r = self.next_rand_f64().max(1e-12);
        let ml = 1.0 / (M_MAX as f64).ln();
        (-r.ln() * ml).floor() as usize
    }

    #[inline]
    fn score_i8(&self, q: &QuantizedInt8, doc_id: u32) -> f32 {
        let d = &self.int8_arena[doc_id as usize];
        let raw = (self.kernels.dot_i8)(&q.data, &d.data);
        q.reconstruct_dot(d, raw)
    }

    /// Takes the next row index without adding it to the graph: for a row that has no vector but
    /// must keep node ids aligned with row indexes.
    pub fn insert_unlinked(&mut self) -> u32 {
        self.insert_batch(&[None])
    }

    /// Inserts `vec` (assumed L2-normalized for cosine similarity) and returns its dense `row_idx`.
    pub fn insert(&mut self, vec: &[f32]) -> u32 {
        self.insert_batch(&[Some(vec)])
    }

    /// Inserts one row per entry, `None` for a row with no vector, and returns the first row's
    /// `row_idx`.
    pub fn insert_batch(&mut self, vecs: &[Option<&[f32]>]) -> u32 {
        let first = self.push_batch(vecs);
        self.link_rows(|_| true);
        first
    }

    /// Like `insert_batch`, but leaves the rows out of the graph. Building it is most of the cost
    /// of an insert and a small or short-lived index is only ever scanned, so callers link with
    /// `link_pending` once `needs_link` says a search would use the graph.
    pub fn push_batch(&mut self, vecs: &[Option<&[f32]>]) -> u32 {
        let first = u32::try_from(self.int8_arena.len()).expect("vector arena overflow");
        u32::try_from(self.int8_arena.len() + vecs.len()).expect("vector arena overflow");
        let dim = self.dim;
        let encode = |vec: &Option<&[f32]>| {
            let zero;
            let vec = match vec {
                Some(v) => {
                    assert_eq!(v.len(), dim, "vector dimension mismatch");
                    v
                }
                None => {
                    zero = vec![0.0; dim];
                    zero.as_slice()
                }
            };
            (
                QuantizedInt8::from_f32(vec),
                BinaryVec::from_f32(vec),
                encode_f16_vec(vec),
            )
        };
        let encoded: Vec<_> = if vecs.len() < PARALLEL_FROM {
            vecs.iter().map(encode).collect()
        } else {
            vecs.par_iter().map(encode).collect()
        };
        for (int8, bin, f16_vec) in encoded {
            self.int8_arena.push(int8);
            self.bin_arena.push(bin);
            self.f16_arena.push(f16_vec);
            self.layer0.push(Vec::new());
        }

        for (id, _) in (first..).zip(vecs).filter(|(_, v)| v.is_some()) {
            let level = self.sample_level();
            self.pending.push((id, level));
            self.unlinked.insert(id);
        }
        first
    }

    /// Like `push_batch`, for rows whose vectors are held elsewhere: they take their row indexes
    /// and graph levels now, and no quantized copy is made until `fill_batch` provides the vector.
    /// A row must be filled before a search or a link may reach it.
    pub fn reserve_batch(&mut self, has_vector: &[bool]) -> u32 {
        let first = u32::try_from(self.int8_arena.len()).expect("vector arena overflow");
        u32::try_from(self.int8_arena.len() + has_vector.len()).expect("vector arena overflow");
        for _ in has_vector {
            self.int8_arena.push(QuantizedInt8 {
                scale: 0.0,
                center: 0.0,
                dim: 0,
                sum_q: 0,
                data: Vec::new(),
            });
            self.bin_arena.push(BinaryVec {
                dim: 0,
                words: Vec::new(),
            });
            self.f16_arena.push(Vec::new());
            self.layer0.push(Vec::new());
        }
        for (id, _) in (first..).zip(has_vector).filter(|(_, has)| **has) {
            let level = self.sample_level();
            self.pending.push((id, level));
            self.unlinked.insert(id);
        }
        first
    }

    /// Quantizes the vectors of rows taken with `reserve_batch`.
    pub fn fill_batch(&mut self, rows: &[(u32, &[f32])]) {
        let dim = self.dim;
        let encode = |&(_, vec): &(u32, &[f32])| {
            assert_eq!(vec.len(), dim, "vector dimension mismatch");
            (
                QuantizedInt8::from_f32(vec),
                BinaryVec::from_f32(vec),
                encode_f16_vec(vec),
            )
        };
        let encoded: Vec<_> = if rows.len() < PARALLEL_FROM {
            rows.iter().map(encode).collect()
        } else {
            rows.par_iter().map(encode).collect()
        };
        for (&(row, _), (int8, bin, f16_vec)) in rows.iter().zip(encoded) {
            self.int8_arena[row as usize] = int8;
            self.bin_arena[row as usize] = bin;
            self.f16_arena[row as usize] = f16_vec;
        }
    }

    /// Whether a search over `allowed` would want the graph and some of those rows are not in it.
    pub fn needs_link(&self, allowed: &RoaringBitmap) -> bool {
        allowed.len() > self.exact_scan_threshold && !self.unlinked.is_disjoint(allowed)
    }

    /// Adds the pending rows that are in `rows` to the graph.
    pub fn link_pending(&mut self, rows: &RoaringBitmap) {
        self.link_rows(|id| rows.contains(id));
    }

    /// Links in groups: each group searches the graph on all cores, so the result does not depend
    /// on the number of threads.
    fn link_rows(&mut self, wanted: impl Fn(u32) -> bool) {
        let (linked, pending): (Vec<_>, Vec<_>) =
            self.pending.iter().copied().partition(|p| wanted(p.0));
        self.pending = pending;
        for &(id, _) in &linked {
            self.unlinked.remove(id);
        }
        let mut rest = linked.as_slice();
        if self.entry_point.is_none() {
            let Some((&(id, level), tail)) = rest.split_first() else {
                return;
            };
            self.grow_layers(level);
            self.entry_point = Some(id);
            for layer_map in self.upper_layers.iter_mut().take(level) {
                layer_map.insert(id, Vec::new());
            }
            self.linked_count += 1;
            rest = tail;
        }

        while !rest.is_empty() {
            // A group may not outgrow the graph it searches.
            let size = (self.linked_count / 4).clamp(1, GROUP_MAX);
            let (group, tail) = rest.split_at(size.min(rest.len()));
            rest = tail;
            for &(_, level) in group {
                self.grow_layers(level);
            }
            let plan = |i: usize| self.plan_links(group[i], &group[..i]);
            let plans: Vec<Links> = if group.len() < PARALLEL_FROM {
                (0..group.len()).map(plan).collect()
            } else {
                (0..group.len()).into_par_iter().map(plan).collect()
            };
            self.link_group(group, plans);
            self.linked_count += group.len();
        }
    }

    fn grow_layers(&mut self, level: usize) {
        while self.upper_layers.len() < level {
            self.upper_layers.push(HashMap::new());
        }
    }

    /// Chooses the neighbors of a stored but unlinked node, among the graph and the `peers` of its
    /// group that will be linked before it.
    fn plan_links(&self, (id, level): (u32, usize), peers: &[(u32, usize)]) -> Links {
        let q = &self.int8_arena[id as usize];
        let mut curr = self.entry_point.unwrap_or(id);
        let top_level = self.upper_layers.len();

        // Greedy descent on upper layers above `level`.
        for l in (level..top_level).rev() {
            curr = self.greedy_search_upper(q, curr, l);
        }

        let mut choose = |layer: Option<usize>| {
            let mut candidates = self.search_layer_unfiltered(q, curr, EF_CONSTRUCTION, layer);
            if let Some(best) = candidates.first() {
                curr = best.id;
            }
            // Upper layer `l` holds the nodes above level `l`.
            let on_layer = |peer_level: usize| layer.is_none_or(|l| peer_level > l);
            candidates.extend(peers.iter().filter(|p| on_layer(p.1)).map(|p| ScoredNode {
                id: p.0,
                score: self.score_i8(q, p.0),
            }));
            candidates.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
            candidates.truncate(EF_CONSTRUCTION);
            self.select_diverse(&candidates, M_MAX)
        };

        // Layers `min(level, top_level)` down to 1, then layer 0.
        let upper = (0..level.min(top_level))
            .rev()
            .map(|l| (l, choose(Some(l))))
            .collect();
        Links {
            upper,
            layer0: choose(None),
        }
    }

    /// Records each node's chosen neighbors and the edges back to it. Every node chose only nodes
    /// linked before it, so the edges back can be applied one target at a time, in any order of
    /// targets, with the same result as linking the group one node after another.
    fn link_group(&mut self, group: &[(u32, usize)], plans: Vec<Links>) {
        // (layer, target, source), layer 0 being the base layer.
        let mut back: Vec<(usize, u32, u32)> = Vec::new();
        for (&(id, _), links) in group.iter().zip(plans) {
            for (l, selected) in links.upper {
                back.extend(selected.iter().map(|&nb| (l + 1, nb, id)));
                self.upper_layers[l].insert(id, selected);
            }
            back.extend(links.layer0.iter().map(|&nb| (0, nb, id)));
            self.layer0[id as usize] = links.layer0;
        }
        // Stable, so each target sees its sources in the order they were linked.
        back.sort_by_key(|&(layer, target, _)| (layer, target));

        let targets: Vec<&[(usize, u32, u32)]> =
            back.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)).collect();
        let merge = |edges: &&[(usize, u32, u32)]| {
            let (layer, target, _) = edges[0];
            let (current, max_deg) = match layer.checked_sub(1) {
                Some(l) => (self.upper_layers[l].get(&target), M_MAX),
                None => (Some(&self.layer0[target as usize]), M_MAX0),
            };
            let mut adj = current.cloned().unwrap_or_default();
            for &(_, _, source) in edges.iter() {
                if !adj.contains(&source) {
                    adj.push(source);
                    if adj.len() > max_deg {
                        self.prune_neighbors(target, &mut adj, max_deg);
                    }
                }
            }
            (layer, target, adj)
        };
        let merged: Vec<_> = if group.len() < PARALLEL_FROM {
            targets.iter().map(merge).collect()
        } else {
            targets.par_iter().map(merge).collect()
        };
        for (layer, target, adj) in merged {
            match layer.checked_sub(1) {
                Some(l) => {
                    self.upper_layers[l].insert(target, adj);
                }
                None => self.layer0[target as usize] = adj,
            }
        }
    }

    fn prune_neighbors(&self, center: u32, adj: &mut Vec<u32>, max_deg: usize) {
        let q = &self.int8_arena[center as usize];
        let mut scored: Vec<ScoredNode> = adj
            .iter()
            .map(|&id| ScoredNode {
                id,
                score: self.score_i8(q, id),
            })
            .collect();
        scored.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
        *adj = self.select_diverse(&scored, max_deg);
    }

    /// The HNSW neighbor-selection heuristic: walking `candidates` best first, keep one only if it
    /// is closer to the node being linked than to every neighbor already kept. Taking simply the
    /// closest ones links a cluster to itself and leaves the rest of the graph unreachable.
    fn select_diverse(&self, candidates: &[ScoredNode], max_deg: usize) -> Vec<u32> {
        let mut selected: Vec<u32> = Vec::with_capacity(max_deg);
        for c in candidates {
            if selected.len() == max_deg {
                break;
            }
            let q = &self.int8_arena[c.id as usize];
            if selected.iter().all(|&s| self.score_i8(q, s) < c.score) {
                selected.push(c.id);
            }
        }
        selected
    }

    fn neighbors_at(&self, id: u32, upper_layer: Option<usize>) -> &[u32] {
        match upper_layer {
            None => &self.layer0[id as usize],
            Some(l) => self.upper_layers[l].get(&id).map_or(&[], Vec::as_slice),
        }
    }

    fn greedy_search_upper(&self, q: &QuantizedInt8, mut curr: u32, layer: usize) -> u32 {
        let mut curr_score = self.score_i8(q, curr);
        loop {
            let mut improved = false;
            for &nb in self.neighbors_at(curr, Some(layer)) {
                let s = self.score_i8(q, nb);
                if s > curr_score {
                    curr = nb;
                    curr_score = s;
                    improved = true;
                }
            }
            if !improved {
                return curr;
            }
        }
    }

    fn search_layer_unfiltered(
        &self,
        q: &QuantizedInt8,
        entry: u32,
        ef: usize,
        upper_layer: Option<usize>,
    ) -> Vec<ScoredNode> {
        let mut visited = bitset_new(self.len());
        let mut candidates: BinaryHeap<ScoredNode> = BinaryHeap::new();
        let mut results: BinaryHeap<MinScoredNode> = BinaryHeap::new();

        let entry_score = self.score_i8(q, entry);
        bitset_test_and_set(&mut visited, entry);
        let start = ScoredNode {
            id: entry,
            score: entry_score,
        };
        candidates.push(start);
        results.push(MinScoredNode(start));

        while let Some(curr) = candidates.pop() {
            if let Some(worst) = results.peek() {
                if results.len() >= ef && curr.score < worst.0.score {
                    break;
                }
            }
            for &nb in self.neighbors_at(curr.id, upper_layer) {
                if !bitset_test_and_set(&mut visited, nb) {
                    continue;
                }
                let s = self.score_i8(q, nb);
                let should_push =
                    results.len() < ef || results.peek().is_none_or(|worst| s > worst.0.score);
                if should_push {
                    let node = ScoredNode { id: nb, score: s };
                    candidates.push(node);
                    results.push(MinScoredNode(node));
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        let mut out: Vec<ScoredNode> = results.into_iter().map(|m| m.0).collect();
        out.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        out
    }

    /// How much of an exact scan's top 10 the graph also returns at the default beam width, using
    /// the nodes in `sample` as queries. Some data, such as vectors with no structure at all,
    /// cannot be navigated; this tells the two apart before a graph is relied on.
    pub fn graph_recall(&self, sample: &[u32], nodes: &RoaringBitmap) -> f64 {
        let (found, wanted) = sample
            .par_iter()
            .map(|&id| {
                let query = &self.int8_arena[id as usize];
                // one extra result each, since the query node finds itself
                let exact = self.exact_simd_scan(query, nodes, 11);
                let near = self.hnsw_filtered_search(query, nodes, 64, false);
                let truths = exact.iter().filter(|n| n.id != id).take(10);
                truths.fold((0usize, 0usize), |(found, wanted), truth| {
                    let hit = near.iter().take(41).any(|n| n.id == truth.id);
                    (found + usize::from(hit), wanted + 1)
                })
            })
            .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        if wanted == 0 {
            1.0
        } else {
            found as f64 / wanted as f64
        }
    }

    /// Executes the three-regime cost-based filtered vector search with exact `f16` top-4k reranking.
    pub fn search_filtered(
        &self,
        query: &[f32],
        allowed_mask: &RoaringBitmap,
        k: usize,
        ef_base: usize,
    ) -> SearchResult {
        assert_eq!(query.len(), self.dim, "query dimension mismatch");
        if k == 0 || allowed_mask.is_empty() || self.is_empty() {
            return SearchResult {
                hits: Vec::new(),
                regime: SearchRegime::ExactSimdScan,
            };
        }

        let q_i8 = QuantizedInt8::from_f32(query);
        let cardinality = allowed_mask.len();
        let selectivity = (cardinality as f64) / (self.len() as f64);
        let rerank_k = (k.saturating_mul(4)).max(k);

        // Rows missing from the graph could not be found through it, so those are scanned too.
        let scan =
            cardinality <= self.exact_scan_threshold || !self.unlinked.is_disjoint(allowed_mask);
        let (regime, prelim) = if scan {
            (
                SearchRegime::ExactSimdScan,
                self.exact_simd_scan(&q_i8, allowed_mask, rerank_k),
            )
        } else if selectivity >= ACORN_SELECTIVITY_THRESHOLD {
            let ef = compute_dynamic_ef(k, selectivity, ef_base);
            (
                SearchRegime::InlineFilteredHnsw,
                self.hnsw_filtered_search(&q_i8, allowed_mask, ef, false),
            )
        } else {
            let ef = compute_dynamic_ef(k, selectivity, ef_base);
            (
                SearchRegime::AcornTwoHopHnsw,
                self.hnsw_filtered_search(&q_i8, allowed_mask, ef, true),
            )
        };

        // Stage 2: Exact `f16` reranking over top-4k candidates.
        let mut reranked: Vec<(u32, f32)> = prelim
            .into_iter()
            .take(rerank_k)
            .map(|n| {
                let exact = (self.kernels.dot_f16_f32)(&self.f16_arena[n.id as usize], query);
                (n.id, exact)
            })
            .collect();
        reranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        reranked.truncate(k);

        SearchResult {
            hits: reranked,
            regime,
        }
    }

    fn exact_simd_scan(
        &self,
        q_i8: &QuantizedInt8,
        allowed_mask: &RoaringBitmap,
        limit: usize,
    ) -> Vec<ScoredNode> {
        let mut heap: BinaryHeap<MinScoredNode> = BinaryHeap::with_capacity(limit + 1);
        let n = self.len() as u32;
        for row_idx in allowed_mask {
            if row_idx >= n {
                continue;
            }
            let score = self.score_i8(q_i8, row_idx);
            if heap.len() < limit || heap.peek().is_none_or(|w| score > w.0.score) {
                heap.push(MinScoredNode(ScoredNode { id: row_idx, score }));
                if heap.len() > limit {
                    heap.pop();
                }
            }
        }
        let mut out: Vec<ScoredNode> = heap.into_iter().map(|m| m.0).collect();
        out.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        out
    }

    fn hnsw_filtered_search(
        &self,
        q_i8: &QuantizedInt8,
        allowed_mask: &RoaringBitmap,
        ef: usize,
        acorn_two_hop: bool,
    ) -> Vec<ScoredNode> {
        let Some(mut curr) = self.entry_point else {
            return Vec::new();
        };

        for l in (0..self.upper_layers.len()).rev() {
            curr = self.greedy_search_upper(q_i8, curr, l);
        }

        let n_nodes = self.len();
        let mut visited = bitset_new(n_nodes);
        let mut allowed_bits = bitset_new(n_nodes);
        for id in allowed_mask.iter() {
            if (id as usize) < n_nodes {
                bitset_test_and_set(&mut allowed_bits, id);
            }
        }

        let mut candidates: BinaryHeap<ScoredNode> = BinaryHeap::new();
        let mut results: BinaryHeap<MinScoredNode> = BinaryHeap::new();

        // Seed traversal with descended entry point + up to 4 predicate-matching anchors
        // so sparse ACORN predicate islands are always reachable.
        let mut seeds: Vec<u32> = Vec::with_capacity(5);
        seeds.push(curr);
        if acorn_two_hop {
            let step = (allowed_mask.len() / 4).max(1);
            for (idx, id) in allowed_mask.iter().enumerate() {
                if (idx as u64).is_multiple_of(step) && (id as usize) < n_nodes {
                    seeds.push(id);
                    if seeds.len() >= 5 {
                        break;
                    }
                }
            }
        }

        for seed in seeds {
            if !bitset_test_and_set(&mut visited, seed) {
                continue;
            }
            let s = self.score_i8(q_i8, seed);
            let node = ScoredNode { id: seed, score: s };
            candidates.push(node);
            if bitset_contains(&allowed_bits, seed) {
                results.push(MinScoredNode(node));
            }
        }

        while let Some(u) = candidates.pop() {
            if let Some(worst) = results.peek() {
                if results.len() >= ef && u.score < worst.0.score {
                    break;
                }
            }

            let mut two_hop_used = 0usize;
            for &v in &self.layer0[u.id as usize] {
                if !bitset_test_and_set(&mut visited, v) {
                    continue;
                }
                if bitset_contains(&allowed_bits, v) {
                    let s = self.score_i8(q_i8, v);
                    if results.len() < ef || results.peek().is_none_or(|w| s > w.0.score) {
                        let node = ScoredNode { id: v, score: s };
                        candidates.push(node);
                        results.push(MinScoredNode(node));
                        if results.len() > ef {
                            results.pop();
                        }
                    }
                } else if acorn_two_hop && two_hop_used < M_2HOP_CAP {
                    // ACORN 2-hop bridge: skip distance on filtered-out `v`, inspect `v`'s neighbors.
                    for &w in &self.layer0[v as usize] {
                        if two_hop_used >= M_2HOP_CAP {
                            break;
                        }
                        if !bitset_contains(&allowed_bits, w)
                            || !bitset_test_and_set(&mut visited, w)
                        {
                            continue;
                        }
                        two_hop_used += 1;
                        let s = self.score_i8(q_i8, w);
                        if results.len() < ef || results.peek().is_none_or(|wr| s > wr.0.score) {
                            let node = ScoredNode { id: w, score: s };
                            candidates.push(node);
                            results.push(MinScoredNode(node));
                            if results.len() > ef {
                                results.pop();
                            }
                        }
                    }
                } else {
                    // Inline filtered HNSW: keep `v` as a bridge candidate without adding to results.
                    let s = self.score_i8(q_i8, v);
                    if results.len() < ef || results.peek().is_none_or(|w| s > w.0.score) {
                        candidates.push(ScoredNode { id: v, score: s });
                    }
                }
            }
        }

        let mut out: Vec<ScoredNode> = results.into_iter().map(|m| m.0).collect();
        out.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        out
    }

    /// Exports the HNSW graph as a canonical `"HNSW"` CSR tail with trailing CRC32,
    /// byte-for-byte compatible with Blood's `export_frozen_vec_idx` and `VecSegmentReader`.
    pub fn export_frozen_hnsw_tail(&self) -> Vec<u8> {
        let node_count = self.layer0.len();
        let total_l0_edges: usize = self.layer0.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(16 + (node_count + 1) * 4 + total_l0_edges * 4 + 64);

        out.extend_from_slice(b"HNSW");
        let ep = self.entry_point.unwrap_or(u32::MAX);
        out.extend_from_slice(&ep.to_le_bytes());
        out.extend_from_slice(&(node_count as u32).to_le_bytes());
        out.extend_from_slice(&(self.upper_layers.len() as u32).to_le_bytes());

        let mut cursor = 0u32;
        for adj in &self.layer0 {
            out.extend_from_slice(&cursor.to_le_bytes());
            cursor += adj.len() as u32;
        }
        out.extend_from_slice(&cursor.to_le_bytes());

        for adj in &self.layer0 {
            for &nb in adj {
                out.extend_from_slice(&nb.to_le_bytes());
            }
        }

        for layer in &self.upper_layers {
            let mut keys: Vec<u32> = layer.keys().copied().collect();
            keys.sort_unstable();
            out.extend_from_slice(&(keys.len() as u32).to_le_bytes());
            for nid in keys {
                let nbs = &layer[&nid];
                out.extend_from_slice(&nid.to_le_bytes());
                out.extend_from_slice(&(nbs.len() as u32).to_le_bytes());
                for &nb in nbs {
                    out.extend_from_slice(&nb.to_le_bytes());
                }
            }
        }

        let crc = db_primitives::checksum_crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }
}

#[inline]
fn bitset_new(n: usize) -> Vec<u64> {
    vec![0u64; n.div_ceil(64)]
}

#[inline]
fn bitset_test_and_set(bs: &mut [u64], id: u32) -> bool {
    let idx = id as usize;
    let word = idx >> 6;
    let mask = 1u64 << (idx & 63);
    if (bs[word] & mask) != 0 {
        return false;
    }
    bs[word] |= mask;
    true
}

#[inline]
fn bitset_contains(bs: &[u64], id: u32) -> bool {
    let idx = id as usize;
    let word = idx >> 6;
    word < bs.len() && (bs[word] & (1u64 << (idx & 63))) != 0
}

#[inline]
fn compute_dynamic_ef(k: usize, selectivity: f64, ef_base: usize) -> usize {
    let scaled = ((k as f64) / selectivity.max(1e-4).powf(0.6)).ceil() as usize;
    // `EF_MAX` bounds the automatic widening only; a larger `ef_base` is an explicit request.
    scaled.min(EF_MAX).max(ef_base)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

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

    /// Embeddings come in clusters. A graph that links each node only to its closest neighbors
    /// splits into islands on such data, and no beam width can then reach the other ones.
    #[test]
    fn filling_reserved_rows_later_gives_the_same_index() {
        let vectors: Vec<Vec<f32>> = (0..300u32)
            .map(|i| {
                (0..16u32)
                    .map(|d| ((i * 31 + d * 17) % 101) as f32 / 101.0 - 0.5)
                    .collect()
            })
            .collect();
        let mut eager = VectorIndex::new(16).with_exact_scan_threshold(8);
        let mut lazy = VectorIndex::new(16).with_exact_scan_threshold(8);
        let batch: Vec<Option<&[f32]>> = vectors.iter().map(|v| Some(v.as_slice())).collect();
        eager.push_batch(&batch);
        lazy.reserve_batch(&vec![true; vectors.len()]);
        // Filled out of order, as rows become needed.
        let rows: Vec<(u32, &[f32])> = (0..)
            .zip(&vectors)
            .map(|(r, v)| (r, v.as_slice()))
            .collect();
        lazy.fill_batch(&rows[150..]);
        lazy.fill_batch(&rows[..150]);

        let all: RoaringBitmap = (0..300).collect();
        eager.link_pending(&all);
        lazy.link_pending(&all);
        for query in vectors.iter().step_by(37) {
            assert_eq!(
                lazy.search_filtered(query, &all, 10, 64).hits,
                eager.search_filtered(query, &all, 10, 64).hits
            );
        }
    }

    #[test]
    fn rows_left_out_of_the_graph_are_still_found_and_can_be_linked_later() {
        let mut rng = 7u64;
        let vectors: Vec<Vec<f32>> = (0..600)
            .map(|_| {
                (0..16)
                    .map(|_| {
                        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        (rng >> 40) as f32 / (1u64 << 24) as f32 - 0.5
                    })
                    .collect()
            })
            .collect();
        let refs: Vec<Option<&[f32]>> = vectors.iter().map(|v| Some(v.as_slice())).collect();
        let all: RoaringBitmap = (0..600).collect();

        let mut eager = VectorIndex::new(16).with_exact_scan_threshold(50);
        eager.insert_batch(&refs);
        let mut lazy = VectorIndex::new(16).with_exact_scan_threshold(50);
        lazy.push_batch(&refs);

        assert!(lazy.needs_link(&all));
        let scanned = lazy.search_filtered(&vectors[5], &all, 5, 64);
        assert_eq!(scanned.regime, SearchRegime::ExactSimdScan);
        assert_eq!(scanned.hits[0].0, 5);

        lazy.link_pending(&all);
        assert!(!lazy.needs_link(&all));
        assert_eq!(
            lazy.export_frozen_hnsw_tail(),
            eager.export_frozen_hnsw_tail()
        );
    }

    #[test]
    fn batch_build_is_repeatable_and_as_navigable_as_one_at_a_time() {
        let dim = 16;
        let mut seed = 11u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 40) as f32 / 8_388_608.0 - 1.0
        };
        let centers: Vec<Vec<f32>> = (0..30)
            .map(|_| (0..dim).map(|_| next()).collect())
            .collect();
        let vecs: Vec<Vec<f32>> = (0..4_000)
            .map(|i| {
                let v: Vec<f32> = centers[i % 30].iter().map(|c| c + 0.3 * next()).collect();
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                v.iter().map(|x| x / norm).collect()
            })
            .collect();
        let refs: Vec<Option<&[f32]>> = vecs.iter().map(|v| Some(v.as_slice())).collect();
        let all: RoaringBitmap = (0..4_000).collect();
        let sample: Vec<u32> = (0..4_000).step_by(20).collect();

        let build = || {
            let mut index = VectorIndex::new(dim);
            index.insert_batch(&refs);
            index
        };
        let batched = build();
        assert_eq!(
            batched.export_frozen_hnsw_tail(),
            build().export_frozen_hnsw_tail()
        );
        let mut single = VectorIndex::new(dim);
        for v in &vecs {
            single.insert(v);
        }
        let (got, want) = (
            batched.graph_recall(&sample, &all),
            single.graph_recall(&sample, &all),
        );
        assert!(got >= want - 0.01, "batched {got} vs one at a time {want}");
    }

    #[test]
    fn graph_recall_holds_on_clustered_vectors() {
        const DIM: usize = 96;
        let mut x = 0x9E37_79B9_7F4A_7C15_u64;
        let mut noise = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % 2001) as f32 / 1000.0 - 1.0
        };
        let unit = |v: Vec<f32>| {
            let norm = v.iter().map(|e| e * e).sum::<f32>().sqrt();
            v.into_iter().map(|e| e / norm).collect::<Vec<f32>>()
        };
        let centers: Vec<Vec<f32>> = (0..40)
            .map(|_| unit((0..DIM).map(|_| noise()).collect()))
            .collect();
        let mut near =
            |i: usize| unit(centers[i % 40].iter().map(|c| c + 0.05 * noise()).collect());
        let vectors: Vec<Vec<f32>> = (0..6_000).map(&mut near).collect();
        let queries: Vec<Vec<f32>> = (0..40).map(&mut near).collect();

        let mut index = VectorIndex::new(DIM).with_exact_scan_threshold(0);
        let all: RoaringBitmap = vectors.iter().map(|v| index.insert(v)).collect();
        let mut found = 0;
        for query in &queries {
            let mut exact: Vec<(f32, u32)> = vectors
                .iter()
                .zip(0..)
                .map(|(v, id)| (v.iter().zip(query).map(|(a, b)| a * b).sum(), id))
                .collect();
            exact.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            let hits = index.search_filtered(query, &all, 10, 64).hits;
            found += hits
                .iter()
                .filter(|h| exact[..10].iter().any(|e| e.1 == h.0))
                .count();
        }
        let recall = found as f64 / (10 * queries.len()) as f64;
        assert!(recall >= 0.9, "recall@10 {recall}");
    }

    #[test]
    fn three_regimes_dispatch_and_high_recall() {
        let dim = 64;
        // Lower exact-scan threshold to 20 so we test all 3 regimes on 600 vectors quickly.
        let mut index = VectorIndex::new(dim).with_exact_scan_threshold(20);
        let mut raw_vecs = Vec::with_capacity(600);
        for i in 0..600u64 {
            let v = normalized_vec(i + 1, dim);
            index.insert(&v);
            raw_vecs.push(v);
        }

        let query = normalized_vec(9_999, dim);

        // Regime 1: Exact SIMD scan (K = 15 <= 20) -> 100% exact recall.
        let mask_small: RoaringBitmap = (0..15u32).collect();
        let res1 = index.search_filtered(&query, &mask_small, 5, 64);
        assert_eq!(res1.regime, SearchRegime::ExactSimdScan);
        assert_eq!(res1.hits.len(), 5);

        // Regime 2: Inline Filtered HNSW (K = 200, selectivity = 33% >= 5%).
        let mask_med: RoaringBitmap = (0..600u32).step_by(3).collect();
        let res2 = index.search_filtered(&query, &mask_med, 10, 64);
        assert_eq!(res2.regime, SearchRegime::InlineFilteredHnsw);
        assert_eq!(res2.hits.len(), 10);

        // Regime 3: ACORN 2-Hop Fallback (K = 24, selectivity = 4% < 5%).
        let mask_sparse: RoaringBitmap = (0..600u32).step_by(25).collect();
        assert_eq!(mask_sparse.len(), 24);
        let res3 = index.search_filtered(&query, &mask_sparse, 10, 64);
        assert_eq!(res3.regime, SearchRegime::AcornTwoHopHnsw);
        assert_eq!(res3.hits.len(), 10);

        // Verify recall@10 on ACORN regime against brute-force ground truth.
        let mut truth: Vec<(u32, f32)> = mask_sparse
            .iter()
            .map(|id| {
                let dot: f32 = raw_vecs[id as usize]
                    .iter()
                    .zip(query.iter())
                    .map(|(a, b)| a * b)
                    .sum();
                (id, dot)
            })
            .collect();
        truth.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let top10_truth: HashSet<u32> = truth.iter().take(10).map(|(id, _)| *id).collect();
        let overlap = res3
            .hits
            .iter()
            .filter(|(id, _)| top10_truth.contains(id))
            .count();
        assert!(
            overlap >= 9,
            "expected ACORN recall@10 >= 0.90, got {overlap}/10"
        );
    }
}
