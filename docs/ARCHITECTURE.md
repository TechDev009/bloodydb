# AgenticDB System Architecture

> Design document: it describes the target system. See "Not implemented" in the
> [README](../README.md) for what differs today.

This document defines the end-to-end architecture of **AgenticDB**, a high-throughput, low-latency Rust database engineered for AI agent memory, tool-trace ingestion, filtered hybrid retrieval, and real-time reactive workloads.

---

## 1. Cargo Workspace & Crate Boundaries

The engine is structured as an embeddable Rust library first, with network protocols isolated in `db-server`.

```text
crates/
├── db-primitives/   # Zero-tree-sitter foundation shared with fast-code-graph:
│                    # IndexBacking (mmap), checked LE readers, generic CasStore,
│                    # sorted-directory Roaring/BM25/CSR codecs, BudgetedWriter
├── db-core/         # Thread-per-core shards, WAL + group commit, memtable, MVCC, compaction
├── db-index/        # Filtered HNSW/DiskANN, SIMD int8 & 1-bit quantization, BM25 delta
├── db-query/        # Hybrid planner, Roaring pre-filter, RRF + time-decay fusion, projection
├── db-realtime/     # WAL-coupled CDC ring buffer, compiled predicate matcher, live streams
├── db-server/       # gRPC, Apache Arrow Flight, WebSockets, auth & tenant quotas
└── db-cli/          # Admin CLI, benchmarks, WAL inspector, deterministic simulation runner
```

---

## 2. Unified Multi-Modal Data Model

Every agent memory, episodic event, tool trace, or state record is stored as a single multi-modal record partitioned by `(tenant_id, agent_id)`:

```rust
pub struct Record {
    pub id: u64,                               // Monotonic shard-scoped ID
    pub lsn: u64,                              // Shard Log Sequence Number (MVCC version)
    pub tenant_id: u32,                        // Interned tenant key (shard routing prefix)
    pub agent_id: u32,                         // Interned agent key
    pub session_id: u64,                       // Conversation or workflow run ID
    pub created_at_ns: u64,                    // Event timestamp (drives time-decay)
    pub expires_at_ns: u64,                    // Native TTL (0 = never expires)
    pub importance: f32,                       // Agent-assigned salience weight (0.0..=1.0)
    pub attrs: SmallVec<[(u32, AttrVal); 8]>,  // Indexed into Roaring bitmaps
    pub text: Option<CompactString>,           // Tokenized into BM25 inverted index
    pub vector: Option<QuantizedVec>,          // f16 canonical + int8/1-bit hot quantized
    pub edges: SmallVec<[(u64, u16, f32); 4]>, // (target_id, edge_kind, weight) -> CSR
    pub blob_ref: Option<[u8; 32]>,            // Optional blake3 pointer into CasStore
}
```

### Blob Offloading (`CasStore`)
Heavy immutable payloads (raw tool outputs, HTML scrapes, full transcripts, screenshots) are content-addressed via `blake3` into `CasStore` (`<xx>/<hex>.blob`) rather than stored inline in hot LSM pages. Identical artifacts across agents or branched sessions are automatically deduplicated.

---

## 3. Write Path & Thread-Per-Core Storage Engine (`db-core`)

### Core-Pinned Sharding
- **Partitioning:** Route requests by `hash(tenant_id, agent_id) % num_shards`, pinning 1 OS thread per physical CPU core.
- **No shared hot-path locks:** Each shard owns its WAL, active memtable, frozen memtables, index deltas, and page cache. Cross-shard coordination uses bounded lock-free SPSC ring buffers (`rtrb`).
- **Abstracted I/O (`StorageIo` trait):**
  - **Linux production:** `io_uring` + `O_DIRECT` + bounded userspace page cache (S3-FIFO eviction) to eliminate OS page-cache eviction stalls.
  - **macOS / Windows / dev:** `pread` + `IndexBacking` (`mmap` on Unix, bounded `Vec<u8>` on Windows).

### WAL, Memtable & MVCC
1. **Group-Committed WAL:** Writes batch into a 4 KiB-aligned staging buffer over a 100–200 µs window (or 256 KiB cap), flush in one write + `fdatasync`, and advance `durable_lsn`.
2. **Active Memtable:** Receives committed mutations immediately—updating the in-memory record map, live `RoaringBitmap` deltas, BM25 delta postings, and a small mutable HNSW buffer (~50k hot vectors).
3. **Lock-Free MVCC Readers:** Readers capture an atomic `snapshot_lsn` and query `(Active Memtable ∪ Frozen Memtables ∪ L0..Ln Segments)`, ignoring records with `lsn > snapshot_lsn` or `expires_at_ns <= now`.
4. **Background Flush & Leveled Compaction:** When the active memtable hits 32–64 MiB, it freezes and flushes into an immutable **Segment Bundle** (`records.dat`, `meta.roar`, `text.bm25`, `vec.idx`, `graph.csr`, `segment.meta`). Background compaction (`rayon`, strictly off the query path) merges L0 segments, drops tombstones and expired TTLs, and tiers cold segments to S3/GCS in Parquet/Arrow format.

---

## 4. Hybrid Query Execution Pipeline (`db-index` + `db-query`)

Every retrieval query executes in five stages:

1. **Bitmap Pre-Filter (`meta.roar` + memtable delta):**
   Evaluate structured predicates (`agent_id`, `session_id`, tags, time ranges) via `RoaringBitmap` intersections (smallest cardinality first) to produce an `allowed_mask` of size $K$.
2. **Cost-Based Vector Scoring (`vec.idx`):**
   - **Small $K$ ($K \le 2{,}000$):** Skip graph traversal and run a direct SIMD brute-force dot product over `int8` vectors in `allowed_mask` (100% recall, sub-0.3 ms).
   - **Large $K$ ($K > 2{,}000$):** Traverse filtered HNSW (or DiskANN on cold segments) checking `allowed_mask` inline, with 2-hop ACORN-style expansion when filter selectivity drops below ~5%.
   - **Two-Stage Quantization:** Score graph traversal using cache-aligned `int8` or `1-bit` binary vectors (`AVX-512` / `NEON`), then fetch canonical `f16` vectors from NVMe only for the top $4k$ candidates to compute exact reranked scores.
3. **Lexical BM25 & Graph Expansion (`text.bm25`, `graph.csr`):**
   Score BM25 postings masked by `allowed_mask`. If `expand_hops > 0`, run a 1–2 hop hub-dampened BFS over `graph.csr` from top seed hits to pull causally linked tool calls or related entities.
4. **RRF + Time-Decay Fusion:**
   Combine vector, BM25, and graph ranks with Reciprocal Rank Fusion weighted by recency and salience:
   $$\text{score}(d) = \left(\frac{w_v}{60 + r_v} + \frac{w_b}{60 + r_b} + \frac{w_g}{60 + r_g}\right) \cdot e^{-\lambda \cdot \text{age}} \cdot (1 + \alpha \cdot \text{importance})$$
5. **Token-Budgeted Projection (`BudgetedWriter`):**
   Stream ranked records through `BudgetedWriter` enforcing `MAX_TOKENS`, performing UTF-8-safe truncation and emitting `# omitted: N` metadata.

---

## 5. Real-Time Engine & Subscriptions (`db-realtime`)

- **WAL-Coupled Ring Buffer:** Immediately after WAL `fdatasync` succeeds, the shard appends a compact `DeltaEvent { lsn, tenant_id, agent_id, session_id, record_id, op, tag_mask }` into a fixed-capacity ring buffer (default 65,536 events per shard).
- **Zero-Polling Dispatch:** Active subscriptions register compiled filter predicates indexed by `(tenant_id, agent_id)`. Commits only evaluate subscribers attached to mutated agents/sessions.
- **Resumable Delivery:** Clients track `last_seen_lsn` and reconnect with `resume_after_lsn`. Missed events replay from the ring buffer (falling back to a WAL scan if the client fell behind the ring window).

---

## 6. Wire Protocols & Testing Strategy

- **Embedded Mode:** `AgentDb::open(path)` exposes the full engine in-process with zero networking overhead.
- **Server Mode (`db-server`):**
  - **gRPC:** Unary writes, hybrid queries, and server-streaming reads.
  - **Apache Arrow Flight:** Zero-copy columnar bulk ingestion and embedding exports.
  - **WebSockets:** Low-latency live subscriptions for agents and reactive UIs.
- **Deterministic Simulation Testing (DST):** Abstract both `Clock` and `StorageIo` behind traits from day 1 to fuzz crash recovery (torn WAL writes, interrupted flushes, mid-compaction power loss) deterministically with reproducible seeds.

---

## 7. Zero-Copy MVCC Branching & Agent Safety Guardrails

AI agents frequently run speculative workflows, schema/index updates, and bulk mutations. AgenticDB makes isolation and non-destructive operation first-class storage primitives rather than external wrappers.

### Instant Zero-Copy MVCC Branching
Because compacted Segment Bundles (`seg_*`) are strictly immutable, branching a database or namespace is an $O(1)$ metadata operation (`< 1 ms`, zero data copy):
- **Branch Fork:** `create_branch(parent, name, ttl)` records `(parent_branch_id, fork_lsn)` in a new `branch_<id>.manifest` and opens a fresh, empty delta memtable and branch WAL.
- **Layered MVCC Reads:** Queries on a branch read `(branch memtable ∪ branch segments)` overlaid on `(parent segments filtered to lsn <= fork_lsn)`. Newest LSN (including branch tombstones) wins.
- **Ref-Counted Segment GC:** Background compaction and startup orphan GC compute the union of all `segment_id`s referenced by `main` and every active branch manifest. Shared segments are never deleted while any branch still pins them.
- **Ephemeral Agent Branches:** Branches support an optional `expires_at_ns` TTL (e.g., 72 hours for scratch/preview runs); once expired, their delta WAL/segments are reclaimed automatically.

### Non-Destructive Agent Guardrails
- **Protected Namespaces & Soft-Delete Retention:** Every delete writes a tombstone (`op_type = Delete`) carrying a `tombstone_retention_ns` window (default 24 h on protected production namespaces). Compaction cannot physically purge tombstones until the retention window passes and no branch pins the LSN, enabling instant `restore_to_lsn` recovery.
- **Role-Gated Destructive Operations:** Agent API keys default to `AgentSafe` mode, which blocks `DropNamespace`, `Truncate`, `ForceCompactPurge`, and bulk TTL shortening on protected branches. Agents can freely run destructive tests inside an isolated scratch branch, while production mutations require an explicit admin token.
- **Machine-Readable `contract.json` & Prechecked Plans:** Namespace definitions (indexed attributes, vector dimensions/metrics, edge kinds, TTL defaults, and tenant/agent Row-Level Security rules) compile to a single `contract.json`. Schema or index changes execute as idempotent `precheck → execute → postcheck` plans that reject data-losing steps on protected namespaces.
- **First-Party Agent Skills (`agenticdb skills sync`):** The CLI ships a version-matched `SKILL.md` so coding agents immediately use `contract.json`, branch workflows, hybrid queries, and `MAX_TOKENS` budgets accurately.
