//! Hybrid query planner, Okapi BM25 index, RRF + recency decay scorer, and `BudgetedWriter` projection.
//! See `docs/QUERY_AND_API.md` for the full specification.

pub mod bm25;
pub mod planner;
pub mod router;
mod view;

pub use bm25::{tokenize_hashes, Bm25Index};
pub use planner::{recency_decay, HybridCollection, HybridHit, HybridQuery, HybridQueryResponse};
pub use router::{route_shard_id, MultiShardRouter, SpscRing};

/// Standard Reciprocal Rank Fusion constant (`1 / (RRF_K + rank)`).
pub const RRF_K: f32 = 60.0;

#[inline]
pub fn rrf_score(rank_1_based: usize, weight: f32) -> f32 {
    weight / (RRF_K + rank_1_based as f32)
}
