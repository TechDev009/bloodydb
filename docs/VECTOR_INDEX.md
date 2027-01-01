# Filtered Vector Index & SIMD Quantization Specification (`db-index`)

This document specifies BloodyDB's **filtered vector search engine**, including the cost-based execution planner, mutable vs. frozen HNSW graph layouts, ACORN-style 2-hop filtered traversal, and 64-byte aligned SIMD `int8` / `1-bit` quantization kernels with `f16` reranking.

---

## 1. Why Filtered Vector Search Is Different for AI Agents

AI agent queries are almost never unconstrained global nearest-neighbor searches. Nearly every retrieval carries strict structured predicates (`tenant_id`, `agent_id`, `session_id`, `tag`, `created_at_ns >= T`), often selecting only **0.1% to 15%** of a segment's rows.

Standard HNSW degrades sharply under tight filters:
- **Post-filtering** wastes CPU fetching top-$k$ global hits that get discarded, returning fewer than $k$ results.
- **Naive pre-filtered HNSW** hits disconnected subgraphs ("predicate islands") where a node's immediate neighbors fail the filter, causing greedy search to stall prematurely and tank recall.

BloodyDB solves this with a **three-regime cost-based executor** backed by `RoaringBitmap` cardinality estimates.

---

## 2. Three-Regime Cost-Based Executor

After `meta.roar` + memtable delta bitmaps produce `allowed_mask: RoaringBitmap` of cardinality $K$ (out of $N$ segment rows, selectivity $s = K / N$):

| Regime | Condition | Execution Strategy | Recall / Latency Profile |
| :--- | :--- | :--- | :--- |
| **1. Exact SIMD Scan** | $K \le 2{,}000$ | Skip HNSW; iterate `allowed_mask` and run SIMD `int8` dot product directly, then `f16` rerank top $4k$ | **100% exact recall**, `< 0.3 ms` |
| **2. Inline Filtered HNSW** | $K > 2{,}000$ and $s \ge 0.05$ | Standard HNSW beam search (`ef_search`), checking `allowed_mask.contains(v)` before adding to result heap | `≥ 0.96` Recall@10, `1–3 ms` |
| **3. ACORN 2-Hop Fallback** | $K > 2{,}000$ and $s < 0.05$ | Predicate-aware 2-hop neighbor expansion (ACORN-1 style) to bridge filtered-out nodes without disconnected stalls | `≥ 0.95` Recall@10, `2–5 ms` |

### Dynamic `ef_search` Scaling
For regimes 2 and 3, scale the beam width inversely with selectivity (the automatic widening is clamped to protect tail latency):
$$\text{ef}_{\text{eff}} = \max\!\left(\text{ef}_{\text{base}},\; \min\!\left(\text{ef}_{\max},\; \left\lceil \frac{k}{s^{0.6}} \right\rceil\right)\right)$$
Default bounds: `ef_base = 64`, `ef_max = 512`.

---

### Recall setting

`HybridQuery::ef_base` (`ef_base` in the HTTP and gRPC query body) trades speed for recall. It sets the smallest graph beam, and on flushed rows that are scanned it scales the number of candidates rescored after the 1-bit pre-screen. The default is 64; lower values do not narrow a scan.

---

## 3. ACORN 2-Hop Filtered Traversal

When selectivity $s < 0.05$, many direct neighbors of a candidate node `u` fail `allowed_mask`. Instead of discarding `u`'s neighborhood or computing distances to filtered-out nodes:

1. Pop the closest unexpanded candidate `u` from the min-heap `candidates`.
2. Iterate `u`'s Layer-0 neighbors `v ∈ adj0(u)`:
   - If `visited.test_and_set(v)` is already set, skip.
   - If `allowed_mask.contains(v)`: compute SIMD distance `dist(q, v)` and push `(dist, v)` to `candidates` and `results`.
   - Else (**filtered-out bridge node**): do **not** compute `dist(q, v)`. Instead, expand `v`'s Layer-0 neighbors `w ∈ adj0(v)` (2-hop bridge):
     - For each `w` where `!visited.test_and_set(w)` and `allowed_mask.contains(w)`, compute `dist(q, w)` and push `(dist, w)` to `candidates` and `results`.
3. Cap 2-hop expansions per popped node at `M_2hop = 32` to bound worst-case work per step.

**Key insight:** Checking `allowed_mask.contains(v)` is a ~2 ns bitmap lookup, whereas computing a 768-dim/1536-dim distance costs ~40–150 ns. Skipping distance computation on filtered-out bridge nodes keeps 2-hop traversal fast while restoring graph connectivity across sparse tenant/agent slices.

---

## 4. Mutable vs. Frozen HNSW Layouts

### 4.1 Hot Memtable HNSW (Mutable)
- **Capacity:** Holds up to ~50k hot vectors per shard before memtable flush.
- **Parameters:** `M = 16` (`M_max0 = 32` on Layer 0), `ef_construction = 128`, level multiplier `m_L = 1 / ln(M)`.
- **Memory layout:** Contiguous `Vec<Int8Vec>` arena indexed by dense local `row_idx: u32`, with `Vec<SmallVec<[u32; 32]>>` for Layer 0 and a compact `HashMap<(u8, u32), SmallVec<[u32; 16]>>` for upper layers (`level >= 1`). Because each shard is single-threaded (thread-per-core), zero locks are needed during HNSW insertion.

### 4.2 Immutable Segment HNSW (`vec.idx` — `ADB_VEC1`)
When a memtable flushes or compacts, the Rust engine serializes an HNSW graph into a flat, zero-copy CSR structure inside `vec.idx` (`hnsw_off` section). The graph is optional:

- It is written only for segments with more than 2,000 vectors, and only if it finds at least 95% of an exact scan's top 10 for 64 sampled vectors. Vectors with no structure fail this check, and their segments are scanned.
- A query uses it only when at least half of the segment's rows pass the filter. Narrower filters scan the matching rows, which is faster and finds more.
- Both the Rust engine and the Blood engine (`blood/segment.blood`) build, write, and read the HNSW graph section.

Neighbors are chosen with the HNSW diversity heuristic, so clustered vectors stay reachable.

```text
[HnswHeader: 32 bytes]
  entry_point: u32
  max_level: u8
  m_max: u8             // 16
  m_max0: u8            // 32
  _pad: u8
  node_count: u32
  level0_edges_off: u64 // Fixed-stride or CSR offsets for Layer 0
  upper_layers_off: u64 // Compact CSR for levels 1..=max_level
  _reserved: u64

[Layer0Offsets: (node_count + 1) * 4 bytes]  // u32 CSR offsets
[Layer0Neighbors: total_l0_edges * 4 bytes]  // u32 dense row_idx

[UpperLayers: per level 1..=max_level]
  level_node_count: u32
  node_ids: [u32; level_node_count]          // sorted ascending (binary search)
  offsets:  [u32; level_node_count + 1]
  neighbors: [u32; total_level_edges]
```

**Cache locality optimization:** During compaction, reorder `row_idx` by `(agent_id, session_id, created_at_ns)` before building `vec.idx`. Neighbor lookups within the same agent/session then hit contiguous 64-byte cache lines and sequential NVMe pages.

---

## 5. Two-Stage Quantization & 64-Byte Aligned Memory Layout

Storing raw `f32` vectors in RAM consumes 6 KB per 1,536-dim vector (6 GB per 1M records). BloodyDB uses a three-tier precision hierarchy inside `vec.idx`:

| Tier | Storage Location | Bytes / 1536-dim Vec | Purpose |
| :--- | :--- | :--- | :--- |
| **1-bit Binary** | Pinned RAM (`mmap`) | **192 B** (32× smaller) | Ultra-fast Hamming (`POPCNT`) pre-screening for high-dim embeddings (`dim >= 768`) |
| **`int8` Scalar** | Pinned RAM (`mmap`) | **1,544 B** (~4× smaller) | Primary HNSW traversal & SIMD brute-force scoring |
| **`f16` Canonical** | NVMe (`O_DIRECT`/`pread`) | **3,072 B** (2× smaller) | Exact reranking of only the top $4k$ candidates |

### 5.1 Asymmetric `int8` Scalar Quantization
For each vector $x \in \mathbb{R}^d$:
- Compute $v_{\min} = \min_i x_i$, $v_{\max} = \max_i x_i$, and $\text{scale} = \frac{v_{\max} - v_{\min}}{255.0}$.
- Quantize each dimension: $q_i = \text{round}\!\left(\frac{x_i - v_{\min}}{\text{scale}}\right) - 128 \in [-128, 127]$.
- Store each row padded to a **64-byte boundary** (`stride = ((8 + dim) + 63) & !63`):
  ```text
  [scale: f32 (4 B)][min_val: f32 (4 B)][q: i8; dim][zero_pad: 0..63 B]
  ```
- **Query quantization:** Quantize the query vector once per search into `q_query: [i8; dim]` (plus precomputed `sum_q_query: i32`), turning inner product into an integer dot product `dot_i8(q_query, q_doc)` plus two scalar multiply-adds using `(scale, min_val)`.

### 5.2 `1-bit` Binary Quantization
For normalized embeddings (`dim >= 768`):
- Pack sign bits into `u64` words: `bit_i = 1` if $x_i \ge 0$, else `0`.
- Pad row to 64-byte stride.
- Distance is hardware Hamming distance: $\sum_w \text{popcnt}(a_w \oplus b_w)$.
- Optional fast path for massive segments ($> 5\text{M}$ rows): traverse HNSW with 1-bit Hamming, keep top $16k$ candidates, rescore with `int8`, then fetch `f16` from NVMe for final top $4k$ rerank.

---

## 6. SIMD Kernel Architecture (Runtime CPU Dispatch)

All distance kernels live behind a single function-pointer dispatch table initialized once at startup via `std::arch::is_x86_feature_detected!` / `std::arch::is_aarch64_feature_detected!`.

```rust
pub struct SimdKernels {
    pub dot_i8: fn(a: &[i8], b: &[i8]) -> i32,
    pub hamming_u64: fn(a: &[u64], b: &[u64]) -> u32,
    pub dot_f16_f32: fn(doc_f16: &[u16], query_f32: &[f32]) -> f32,
}
```

### Target Instruction Sets

| Architecture | `dot_i8` Kernel | `hamming_u64` Kernel | Notes |
| :--- | :--- | :--- | :--- |
| **x86_64 (AVX-512 VNNI)** | `_mm512_dpbusd_epi32` (64 bytes/cycle) | `_mm512_popcnt_epi64` | Processes 1,536-dim `int8` in 24 loop iterations |
| **x86_64 (AVX2)** | `_mm256_maddubs_epi16` + `_mm256_madd_epi16` | `u64::count_ones()` (`POPCNT`) | Standard cloud x86 fallback |
| **ARM64 (Apple Silicon / Graviton)** | `vdotq_s32` (`SDOT` NEON dotprod) | `vcntq_u8` + `vaddlvq_u8` | Native on M1–M4 and AWS Graviton 3/4 |
| **Portable Fallback** | Auto-vectorized 8-way unrolled scalar loop | `u64::count_ones()` | Safe fallback on any target |

### Zero-Copy Safety Rules for SIMD
- Every SIMD function validates `a.len() == b.len()` and `a.len() % 64 == 0` (guaranteed by `vec.idx` 64-byte row padding) in safe Rust before entering the inner `unsafe` intrinsic loop.
- No unaligned reads across page boundaries: `vec.idx` header validation verifies `int8_off % 64 == 0`, `bin_off % 64 == 0`, and `row_count * stride <= section_len` at segment open time.

---

## 7. Verification & Recall Benchmarks

Every PR touching `db-index` must pass:
1. **SIMD Equivalence Property Test:** `proptest` verifying that AVX-512, AVX2, and NEON kernels return bit-exact `i32`/`u32` sums matching the scalar reference across dims `128`, `384`, `768`, `1536`, and `3072`.
2. **Selectivity Sweep Benchmark (`1M × 768-dim` vectors):**
   - Selectivity `100%`, `50%`, `10%`, `1%`, and `0.1%` (`K = 1,000`).
   - Hard gate: **Recall@10 ≥ 0.95** across *all* selectivities (including `0.1%` and `1%`), with **p99 latency < 5 ms**.
