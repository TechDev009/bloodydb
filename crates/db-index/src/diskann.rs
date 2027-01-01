//! DiskANN (Vamana) graph index with co-located fixed-stride disk blocks.
//!
//! Unlike multi-layer HNSW, Vamana builds a single dense navigable graph using two-pass
//! RobustPrune (`alpha = 1.0`, then `alpha = 1.2`) rooted at the dataset medoid.
//! Each serialized node block co-locates its vector and neighbor list at a fixed stride so
//! each graph hop requires a single contiguous read.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

use db_primitives::roaring::RoaringBitmap;

/// Magic header for serialized DiskANN fixed-stride graph files (`ADBDISK1`).
pub const DISKANN_MAGIC: [u8; 8] = *b"ADBDISK1";
pub const DISKANN_HEADER_LEN: usize = 32;

/// Configuration for building a Vamana / DiskANN index.
#[derive(Debug, Clone, Copy)]
pub struct DiskAnnConfig {
    /// Maximum out-degree `R` per node (typical: 16..64).
    pub r_max: usize,
    /// Search list size `L` during graph construction (typical: 64..128).
    pub l_build: usize,
    /// RobustPrune diversity multiplier `alpha` (typical: 1.2).
    pub alpha: f32,
}

impl Default for DiskAnnConfig {
    fn default() -> Self {
        Self {
            r_max: 32,
            l_build: 64,
            alpha: 1.2,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ScoredNode {
    idx: u32,
    dist: f32, // squared L2 distance (lower is closer)
}

impl PartialEq for ScoredNode {
    fn eq(&self, other: &Self) -> bool {
        self.idx == other.idx && self.dist.to_bits() == other.dist.to_bits()
    }
}
impl Eq for ScoredNode {}

impl PartialOrd for ScoredNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScoredNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap order by squared L2 distance (reversed for BinaryHeap).
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

#[inline]
fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// In-memory Vamana / DiskANN graph builder and searcher.
#[derive(Debug, Clone)]
pub struct DiskAnnIndex {
    dim: usize,
    r_max: usize,
    medoid: u32,
    ids: Vec<u64>,
    vectors: Vec<Vec<f32>>,
    neighbors: Vec<Vec<u32>>,
}

impl DiskAnnIndex {
    /// Builds a Vamana graph over `items` (`(record_id, vector)`) using two-pass RobustPrune.
    #[must_use]
    pub fn build(items: Vec<(u64, Vec<f32>)>, config: DiskAnnConfig) -> Self {
        if items.is_empty() {
            return Self {
                dim: 0,
                r_max: config.r_max.max(1),
                medoid: 0,
                ids: Vec::new(),
                vectors: Vec::new(),
                neighbors: Vec::new(),
            };
        }
        let n = items.len();
        let dim = items[0].1.len();
        let r_max = config.r_max.max(2).min(n.saturating_sub(1).max(1));
        let l_build = config.l_build.max(r_max);

        let mut ids = Vec::with_capacity(n);
        let mut vectors = Vec::with_capacity(n);
        for (id, v) in items {
            assert_eq!(v.len(), dim, "DiskANN vector dimension mismatch");
            ids.push(id);
            vectors.push(v);
        }

        // 1. Compute medoid (point closest to dataset centroid).
        let mut centroid = vec![0.0f32; dim];
        for v in &vectors {
            for (c, &x) in centroid.iter_mut().zip(v.iter()) {
                *c += x;
            }
        }
        let inv_n = 1.0 / (n as f32);
        for c in &mut centroid {
            *c *= inv_n;
        }
        let mut medoid = 0u32;
        let mut best_medoid_dist = f32::INFINITY;
        for (i, v) in vectors.iter().enumerate() {
            let d = l2_sq(v, &centroid);
            if d < best_medoid_dist {
                best_medoid_dist = d;
                medoid = i as u32;
            }
        }

        // 2. Initialize each node with deterministic random out-neighbors.
        let mut neighbors = vec![Vec::with_capacity(r_max); n];
        let mut state = 0x517c_c1b7_2722_0a95u64;
        if n > 1 {
            for (i, adj) in neighbors.iter_mut().enumerate() {
                let mut chosen = HashSet::with_capacity(r_max);
                let target = r_max.min(n - 1);
                while adj.len() < target {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let cand = ((state >> 32) as usize) % n;
                    if cand != i && chosen.insert(cand) {
                        adj.push(cand as u32);
                    }
                }
            }
        }

        let mut index = Self {
            dim,
            r_max,
            medoid,
            ids,
            vectors,
            neighbors,
        };

        if n <= 1 {
            return index;
        }

        // 3. Two-pass Vamana construction (alpha = 1.0, then alpha = config.alpha).
        let mut order: Vec<usize> = (0..n).collect();
        for pass_alpha in [1.0f32, config.alpha.max(1.0)] {
            // Deterministic Fisher-Yates permutation per pass.
            for i in (1..n).rev() {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let j = ((state >> 32) as usize) % (i + 1);
                order.swap(i, j);
            }
            for &p in &order {
                let query = index.vectors[p].clone();
                let (_, visited) = index.greedy_search_internal(&query, l_build);
                let pruned = index.robust_prune(p, visited, pass_alpha);
                index.neighbors[p] = pruned.clone();

                for &q in &pruned {
                    let q_usize = q as usize;
                    if !index.neighbors[q_usize].contains(&(p as u32)) {
                        index.neighbors[q_usize].push(p as u32);
                        if index.neighbors[q_usize].len() > index.r_max {
                            let cands = index.neighbors[q_usize].clone();
                            index.neighbors[q_usize] =
                                index.robust_prune(q_usize, cands, pass_alpha);
                        }
                    }
                }
            }
        }

        index
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[must_use]
    pub fn medoid(&self) -> u32 {
        self.medoid
    }

    fn greedy_search_internal(
        &self,
        query: &[f32],
        l_search: usize,
    ) -> (Vec<ScoredNode>, Vec<u32>) {
        if self.ids.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let mut visited_set = HashSet::with_capacity(l_search * 2);
        let mut visited_order = Vec::with_capacity(l_search * 2);
        let mut frontier = BinaryHeap::new();
        let mut top_l: Vec<ScoredNode> = Vec::with_capacity(l_search + 1);

        let start = ScoredNode {
            idx: self.medoid,
            dist: l2_sq(query, &self.vectors[self.medoid as usize]),
        };
        visited_set.insert(self.medoid);
        frontier.push(start);
        top_l.push(start);

        while let Some(cur) = frontier.pop() {
            if top_l.len() >= l_search && cur.dist > top_l[l_search - 1].dist {
                break;
            }
            visited_order.push(cur.idx);
            for &nb in &self.neighbors[cur.idx as usize] {
                if !visited_set.insert(nb) {
                    continue;
                }
                let d = l2_sq(query, &self.vectors[nb as usize]);
                if top_l.len() < l_search || d < top_l[top_l.len() - 1].dist {
                    let cand = ScoredNode { idx: nb, dist: d };
                    frontier.push(cand);
                    let pos = top_l
                        .binary_search_by(|x| x.dist.total_cmp(&d).then_with(|| x.idx.cmp(&nb)))
                        .unwrap_or_else(|e| e);
                    top_l.insert(pos, cand);
                    if top_l.len() > l_search {
                        top_l.pop();
                    }
                }
            }
        }
        (top_l, visited_order)
    }

    fn robust_prune(&self, p: usize, mut candidates: Vec<u32>, alpha: f32) -> Vec<u32> {
        candidates.extend_from_slice(&self.neighbors[p]);
        candidates.sort_unstable();
        candidates.dedup();
        candidates.retain(|&c| c as usize != p);

        let mut scored: Vec<(u32, f32)> = candidates
            .into_iter()
            .map(|c| (c, l2_sq(&self.vectors[p], &self.vectors[c as usize])))
            .collect();
        scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        let mut out = Vec::with_capacity(self.r_max);
        let alpha_sq = alpha * alpha;
        while !scored.is_empty() && out.len() < self.r_max {
            let (best, _) = scored.remove(0);
            out.push(best);
            if out.len() == self.r_max {
                break;
            }
            let v_best = &self.vectors[best as usize];
            scored.retain(|&(cand, dist_p_cand)| {
                let dist_best_cand = l2_sq(v_best, &self.vectors[cand as usize]);
                alpha_sq * dist_best_cand > dist_p_cand
            });
        }
        out
    }

    /// Searches the Vamana graph and returns top `k` `(record_id, dot_product)` matches.
    #[must_use]
    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        l_search: usize,
        filter: Option<&RoaringBitmap>,
    ) -> Vec<(u64, f32)> {
        if self.ids.is_empty() || k == 0 {
            return Vec::new();
        }
        let beam = l_search.max(k);
        let (top_l, visited) = self.greedy_search_internal(query, beam);
        let mut results: Vec<(u64, f32)> = Vec::with_capacity(k);
        let mut seen = HashSet::new();

        for node in top_l.into_iter().map(|n| n.idx).chain(visited) {
            if !seen.insert(node) {
                continue;
            }
            if let Some(mask) = filter {
                if !mask.contains(node) {
                    continue;
                }
            }
            let score = dot_f32(query, &self.vectors[node as usize]);
            results.push((self.ids[node as usize], score));
        }
        results.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        results.truncate(k);
        results
    }

    /// Serializes the graph into fixed-stride disk blocks co-locating each node's vector and
    /// neighbor list for 1-read-per-hop traversal.
    #[must_use]
    pub fn to_disk_bytes(&self) -> Vec<u8> {
        let stride = 8 + self.dim * 4 + 4 + self.r_max * 4;
        let mut out = Vec::with_capacity(DISKANN_HEADER_LEN + self.ids.len() * stride);
        out.extend_from_slice(&DISKANN_MAGIC);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.r_max as u32).to_le_bytes());
        out.extend_from_slice(&(self.ids.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.medoid.to_le_bytes());
        out.extend_from_slice(&(stride as u32).to_le_bytes());

        for i in 0..self.ids.len() {
            out.extend_from_slice(&self.ids[i].to_le_bytes());
            for &x in &self.vectors[i] {
                out.extend_from_slice(&x.to_le_bytes());
            }
            let deg = self.neighbors[i].len().min(self.r_max) as u32;
            out.extend_from_slice(&deg.to_le_bytes());
            for j in 0..self.r_max {
                let nb = self.neighbors[i].get(j).copied().unwrap_or(u32::MAX);
                out.extend_from_slice(&nb.to_le_bytes());
            }
        }
        out
    }
}

/// Zero-unpack fixed-stride reader over a serialized DiskANN file/buffer.
pub struct DiskAnnDiskReader<'a> {
    bytes: &'a [u8],
    dim: usize,
    r_max: usize,
    node_count: usize,
    medoid: u32,
    stride: usize,
}

impl<'a> DiskAnnDiskReader<'a> {
    pub fn open(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() < DISKANN_HEADER_LEN || bytes[..8] != DISKANN_MAGIC {
            return Err("invalid DiskANN magic".to_owned());
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != 1 {
            return Err(format!("unsupported DiskANN version {version}"));
        }
        let dim = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let r_max = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let node_count = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        let medoid = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
        let stride = u32::from_le_bytes(bytes[28..32].try_into().unwrap()) as usize;
        let expected_stride = 8 + dim * 4 + 4 + r_max * 4;
        if stride != expected_stride {
            return Err(format!(
                "DiskANN stride {stride} != expected {expected_stride}"
            ));
        }
        if node_count > 0 && medoid as usize >= node_count {
            return Err("DiskANN medoid out of range".to_owned());
        }
        if bytes.len() < DISKANN_HEADER_LEN + node_count * stride {
            return Err("truncated DiskANN node blocks".to_owned());
        }
        Ok(Self {
            bytes,
            dim,
            r_max,
            node_count,
            medoid,
            stride,
        })
    }

    fn read_block(&self, idx: u32) -> (u64, Vec<f32>, Vec<u32>) {
        let off = DISKANN_HEADER_LEN + (idx as usize) * self.stride;
        let block = &self.bytes[off..off + self.stride];
        let id = u64::from_le_bytes(block[0..8].try_into().unwrap());
        let mut vec = Vec::with_capacity(self.dim);
        let mut pos = 8;
        for _ in 0..self.dim {
            vec.push(f32::from_le_bytes(block[pos..pos + 4].try_into().unwrap()));
            pos += 4;
        }
        let deg =
            (u32::from_le_bytes(block[pos..pos + 4].try_into().unwrap()) as usize).min(self.r_max);
        pos += 4;
        let mut nbs = Vec::with_capacity(deg);
        for _ in 0..deg {
            nbs.push(u32::from_le_bytes(block[pos..pos + 4].try_into().unwrap()));
            pos += 4;
        }
        (id, vec, nbs)
    }

    /// Runs greedy beam search directly on the fixed-stride disk blocks.
    #[must_use]
    pub fn search(&self, query: &[f32], k: usize, l_search: usize) -> Vec<(u64, f32)> {
        if self.node_count == 0 || k == 0 {
            return Vec::new();
        }
        let beam = l_search.max(k);
        let mut visited = HashSet::with_capacity(beam * 2);
        let mut frontier = BinaryHeap::new();
        let mut top_l: Vec<(u32, u64, f32, f32)> = Vec::with_capacity(beam + 1); // (idx, id, l2, dot)
        let mut cached_nbs: Vec<(u32, Vec<u32>)> = Vec::new();

        let (start_id, start_vec, start_nbs) = self.read_block(self.medoid);
        let start_l2 = l2_sq(query, &start_vec);
        let start_dot = dot_f32(query, &start_vec);
        visited.insert(self.medoid);
        frontier.push(ScoredNode {
            idx: self.medoid,
            dist: start_l2,
        });
        top_l.push((self.medoid, start_id, start_l2, start_dot));
        cached_nbs.push((self.medoid, start_nbs));

        while let Some(cur) = frontier.pop() {
            if top_l.len() >= beam && cur.dist > top_l[beam - 1].2 {
                break;
            }
            let nbs = if let Some(pos) = cached_nbs.iter().position(|(i, _)| *i == cur.idx) {
                cached_nbs.swap_remove(pos).1
            } else {
                self.read_block(cur.idx).2
            };
            for nb in nbs {
                if nb as usize >= self.node_count || !visited.insert(nb) {
                    continue;
                }
                let (nb_id, nb_vec, nb_nbs) = self.read_block(nb);
                let d = l2_sq(query, &nb_vec);
                let sc = dot_f32(query, &nb_vec);
                if top_l.len() < beam || d < top_l[top_l.len() - 1].2 {
                    frontier.push(ScoredNode { idx: nb, dist: d });
                    cached_nbs.push((nb, nb_nbs));
                    let pos = top_l
                        .binary_search_by(|x| x.2.total_cmp(&d).then_with(|| x.0.cmp(&nb)))
                        .unwrap_or_else(|e| e);
                    top_l.insert(pos, (nb, nb_id, d, sc));
                    if top_l.len() > beam {
                        top_l.pop();
                    }
                }
            }
        }

        let mut results: Vec<(u64, f32)> =
            top_l.into_iter().map(|(_, id, _, sc)| (id, sc)).collect();
        results.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        results.truncate(k);
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gen_unit_vecs(n: usize, dim: usize, seed: u64) -> Vec<(u64, Vec<f32>)> {
        let mut s = seed;
        let mut next_f32 = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        };
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut v: Vec<f32> = (0..dim).map(|_| next_f32()).collect();
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            for x in &mut v {
                *x /= norm;
            }
            out.push(((i + 1) as u64, v));
        }
        out
    }

    #[test]
    fn diskann_vamana_achieves_high_recall_and_disk_block_parity() {
        let items = gen_unit_vecs(500, 32, 0xD15C_A111);
        let index = DiskAnnIndex::build(
            items.clone(),
            DiskAnnConfig {
                r_max: 24,
                l_build: 64,
                alpha: 1.2,
            },
        );
        let disk_bytes = index.to_disk_bytes();
        let disk_reader = DiskAnnDiskReader::open(&disk_bytes).unwrap();

        let queries = gen_unit_vecs(20, 32, 0x9999_1234);
        let mut recall_mem = 0.0f64;
        let mut recall_disk = 0.0f64;

        for (_, q) in &queries {
            let mut exact: Vec<(u64, f32)> =
                items.iter().map(|(id, v)| (*id, dot_f32(q, v))).collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1));
            let truth: HashSet<u64> = exact.iter().take(10).map(|(id, _)| *id).collect();

            let mem_hits: HashSet<u64> = index
                .search(q, 10, 64, None)
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            let disk_hits: HashSet<u64> = disk_reader
                .search(q, 10, 64)
                .into_iter()
                .map(|(id, _)| id)
                .collect();

            recall_mem += mem_hits.intersection(&truth).count() as f64 / 10.0;
            recall_disk += disk_hits.intersection(&truth).count() as f64 / 10.0;
        }

        let avg_mem = recall_mem / queries.len() as f64;
        let avg_disk = recall_disk / queries.len() as f64;
        assert!(avg_mem >= 0.95, "DiskANN mem Recall@10 {avg_mem:.3} < 0.95");
        assert!(
            avg_disk >= 0.95,
            "DiskANN disk Recall@10 {avg_disk:.3} < 0.95"
        );

        // Filtered search returns only masked nodes.
        let mut mask = RoaringBitmap::new();
        for idx in (0..500u32).step_by(5) {
            mask.insert(idx);
        }
        let filtered = index.search(&queries[0].1, 5, 64, Some(&mask));
        assert_eq!(filtered.len(), 5);
        for (id, _) in filtered {
            assert_eq!((id - 1) % 5, 0);
        }
    }
}
