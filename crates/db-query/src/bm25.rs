//! Okapi BM25 lexical inverted index over dense `row_idx: u32` with RoaringBitmap pre-filtering.

use std::collections::HashMap;

use db_primitives::fnv1a_64_lower;
use db_primitives::roaring::RoaringBitmap;

const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;

/// Splits text into lowercased alphanumeric tokens and hashes each with 64-bit FNV-1a.
pub fn tokenize_hashes(text: &str) -> Vec<u64> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        if ch.is_alphanumeric() || ch == '_' {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            out.push(fnv1a_64_lower(&text[s..idx]));
        }
    }
    if let Some(s) = start {
        out.push(fnv1a_64_lower(&text[s..]));
    }
    out
}

/// Shard-local in-memory BM25 inverted index matching `text.bm25` semantics.
#[derive(Debug, Default)]
pub struct Bm25Index {
    doc_lens: Vec<u16>,
    total_tokens: u64,
    doc_count: u32,
    postings: HashMap<u64, Vec<(u32, u16)>>,
}

impl Bm25Index {
    pub fn new() -> Self {
        Self::default()
    }

    /// Indexes `text` under dense `row_idx`.
    pub fn insert(&mut self, row_idx: u32, text: &str) {
        let tokens = tokenize_hashes(text);
        let idx = row_idx as usize;
        if self.doc_lens.len() <= idx {
            self.doc_lens.resize(idx + 1, 0);
        }
        let doc_len = u16::try_from(tokens.len()).unwrap_or(u16::MAX);
        self.doc_lens[idx] = doc_len;
        self.total_tokens += u64::from(doc_len);
        self.doc_count += 1;

        let mut tf_map: HashMap<u64, u16> = HashMap::new();
        for h in tokens {
            let entry = tf_map.entry(h).or_insert(0);
            *entry = entry.saturating_add(1);
        }
        for (term_hash, tf) in tf_map {
            self.postings
                .entry(term_hash)
                .or_default()
                .push((row_idx, tf));
        }
    }

    /// Scores `query` restricted to `allowed_mask` and returns top-`k` `(row_idx, score)` pairs.
    pub fn search_filtered(
        &self,
        query: &str,
        allowed_mask: &RoaringBitmap,
        k: usize,
    ) -> Vec<(u32, f32)> {
        if k == 0 || self.doc_count == 0 || allowed_mask.is_empty() {
            return Vec::new();
        }
        let query_terms = tokenize_hashes(query);
        if query_terms.is_empty() {
            return Vec::new();
        }

        let n = self.doc_count as f32;
        let avg_dl = ((self.total_tokens as f32) / n).max(1.0);
        let mut scores: HashMap<u32, f32> = HashMap::new();

        for term in query_terms {
            let Some(list) = self.postings.get(&term) else {
                continue;
            };
            let df = list.len() as f32;
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();

            for &(row_idx, tf_u16) in list {
                if !allowed_mask.contains(row_idx) {
                    continue;
                }
                let tf = f32::from(tf_u16);
                let dl = f32::from(self.doc_lens.get(row_idx as usize).copied().unwrap_or(1));
                let denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (dl / avg_dl));
                let term_score = idf * ((tf * (BM25_K1 + 1.0)) / denom);
                *scores.entry(row_idx).or_insert(0.0) += term_score;
            }
        }

        let mut ranked: Vec<(u32, f32)> = scores.into_iter().collect();
        ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        ranked.truncate(k);
        ranked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bm25_ranks_exact_matches_and_respects_roaring_mask() {
        let mut bm25 = Bm25Index::new();
        bm25.insert(0, "rust database wal crash recovery");
        bm25.insert(1, "agenticdb wal segment recovery and roaring bitmaps");
        bm25.insert(2, "python script for image resizing");

        let mask: RoaringBitmap = [0u32, 1, 2].into_iter().collect();
        let hits = bm25.search_filtered("roaring wal recovery", &mask, 2);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, 1);
        assert_eq!(hits[1].0, 0);

        let filtered_mask: RoaringBitmap = [0u32, 2].into_iter().collect();
        let filtered = bm25.search_filtered("roaring wal recovery", &filtered_mask, 2);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].0, 0);
    }
}
