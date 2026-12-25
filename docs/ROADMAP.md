# Implementation Roadmap & Benchmark Gates

AgenticDB is built in vertical slices—starting as an embeddable, deterministic single-node Rust library before adding network protocols or distributed replication. Every phase ships with `criterion` benchmarks and Deterministic Simulation Tests (DST).

---

## Phase 1: Durable Embedded Core (`db-primitives` + `db-core`)
- [ ] Initialize Cargo workspace (`db-primitives`, `db-core`, `db-index`, `db-query`, `db-realtime`, `db-server`, `db-cli`).
- [ ] Implement `StorageIo` and `Clock` traits (real OS backend + deterministic in-memory fault-injecting backend).
- [ ] Implement WAL file header (`ADB_WAL1`), CRC32C frame codec, `prev_lsn` chaining, and group-commit writer.
- [ ] Implement shard-local mutable memtable with monotonic LSN MVCC snapshots and native TTL expiration.
- [ ] Implement `MANIFEST` log and full crash-recovery state machine (torn tail clipping, orphan `.tmp` GC).
- [ ] **Gate:** 10,000-seed DST crash-recovery fuzz suite passes with zero acknowledged write loss; p99 group-commit latency under 1 ms at 50k writes/sec/core on NVMe.

## Phase 2: Immutable Segment Bundles & Filtered Vector Search (`db-index`)
- [ ] Implement background memtable flush into immutable Segment Bundles (`segment.meta`, `records.dat`, `meta.roar`, `vec.idx`).
- [ ] Implement lazy `mmap` `RoaringBitmap` pre-filtering (`meta.roar`) with smallest-cardinality-first intersection.
- [ ] Implement 64-byte aligned `int8` and `1-bit` binary vector quantization with SIMD (`AVX-512` / `NEON`) distance kernels + `f16` top-$4k$ reranking.
- [ ] Implement cost-based vector executor: SIMD brute-force for $K \le 2{,}000$, filtered HNSW + ACORN 2-hop fallback for $K > 2{,}000$.
- [ ] **Gate:** p99 filtered vector query under 5 ms at 1M records across 1%, 10%, and 50% filter selectivity with Recall@10 ≥ 0.95.

## Phase 3: Lexical BM25, Memory Graph CSR & Hybrid Fusion (`db-query`)
- [ ] Add `text.bm25` immutable segment codec + in-memory BM25 delta.
- [ ] Add `graph.csr` immutable segment codec + 1–2 hop hub-dampened BFS expansion.
- [ ] Implement hybrid planner combining vector, BM25, and graph scores via RRF + exponential time-decay + salience weighting.
- [ ] Wire `BudgetedWriter` directly into query projection for native `MAX_TOKENS` enforcement.
- [ ] **Gate:** Hybrid vector + BM25 + 1-hop graph query under 8 ms p99 at 1M records with exact token-budget compliance.

## Phase 4: Real-Time CDC Engine & Network Server (`db-realtime` + `db-server`)
- [ ] Implement WAL-coupled per-shard CDC ring buffer (`DeltaEvent` pushed post-`fdatasync`).
- [ ] Implement compiled predicate matcher indexed by `(tenant_id, agent_id)` with `resume_after_lsn` replay.
- [ ] Expose gRPC, Apache Arrow Flight (bulk ingestion), and WebSockets (live subscriptions).
- [ ] **Gate:** p99 WAL-commit-to-WebSocket fan-out latency under 500 µs at 1,000 concurrent subscribers.

## Phase 5: Multi-Core Sharding, Compaction & Cold Tiering
- [ ] Pin shards 1:1 to physical CPU cores with `rtrb` SPSC cross-shard queues.
- [ ] Enable `io_uring` + `O_DIRECT` + userspace S3-FIFO page cache on Linux.
- [ ] Implement leveled compaction (tombstone & TTL reclamation) and cold-segment offloading to S3/GCS (Parquet/Arrow).
- [ ] Extract `db-primitives` cleanly from `fast-code-graph` and switch both repos to the single shared crate.
