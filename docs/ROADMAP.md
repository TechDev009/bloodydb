# Implementation Roadmap & Benchmark Gates

BloodyDB is built in vertical slices—starting as an embeddable, deterministic single-node Rust library before adding network protocols or distributed replication. Every phase ships with reproducible release benchmarks and Deterministic Simulation Tests (DST).

---

## Phase 1: Durable Embedded Core (`db-primitives` + `db-core`)
- [x] Initialize Cargo workspace (`db-primitives`, `db-core`, `db-index`, `db-query`, `db-realtime`, `db-server`, `db-cli`).
- [x] Implement `StorageIo` and `Clock` traits (real OS backend + deterministic in-memory fault-injecting backend).
- [x] Implement WAL file header (`ADB_WAL1`), CRC32 frame codec, `prev_lsn` chaining, and group-commit writer.
- [x] Implement shard-local mutable memtable with monotonic LSN MVCC snapshots and native TTL expiration.
- [x] Implement `MANIFEST` log and full crash-recovery state machine (torn tail clipping, WAL rotation, branch-aware union GC).
- [x] **Gate:** 10,000-seed DST crash-recovery fuzz suite (`crates/db-core/tests/dst_crash_recovery.rs`) passes with zero acknowledged write loss (`10,000 seeds in 2.14s | 30,257 crashes | 19,522 flushes | 2,565 L1 | 495 L2 | 7,152 branches`).

## Phase 2: Immutable Segment Bundles & Filtered Vector Search (`db-index`)
- [x] Implement memtable flush into immutable Segment Bundles (`segment.meta`, `records.dat`, `meta.roar`, `vec.idx`, `text.bm25`, `graph.csr`) with 100% Rust ↔ Blood byte-for-byte binary interop (`golden_interop`).
- [x] Implement lazy `mmap` `RoaringBitmap` pre-filtering (`meta.roar`) with smallest-cardinality-first intersection.
- [x] Implement 64-byte aligned `int8` and `1-bit` binary vector quantization with SIMD (`AVX-512` / `AVX2` / `NEON` / portable) distance kernels + `f16` top-k reranking.
- [x] Implement cost-based 3-regime vector executor: SIMD brute-force (`ExactSimdScan`), inline filtered HNSW (`InlineFilteredHnsw`), and ACORN 2-hop fallback (`AcornTwoHopHnsw`).
- [ ] **Spec Gate (pending):** `1M x 768-dim` selectivity sweep (`Recall@10 >= 0.95`, `p99 < 5 ms`). CI release gate (`crates/db-query/tests/bench_scale.rs`, N=5,000, dim=32) passes:
  - `1%` selectivity: `p50 = 44.8 us | p99 = 182.3 us | Recall@10 = 1.0000`
  - `10%` selectivity: `p50 = 93.6 us | p99 = 241.9 us | Recall@10 = 1.0000`
  - `50%` selectivity: `p50 = 195.0 us | p99 = 1,537.7 us | Recall@10 = 0.9900`

## Phase 3: Lexical BM25, Memory Graph CSR & Hybrid Fusion (`db-query`)
- [x] Add `text.bm25` immutable segment codec + in-memory BM25 delta.
- [x] Add `graph.csr` immutable segment codec + 1-2 hop hub-dampened BFS expansion.
- [x] Implement 5-stage hybrid planner combining vector, BM25, and graph scores via RRF + exponential time-decay + salience weighting.
- [x] Wire `BudgetedWriter` directly into query projection for native `MAX_TOKENS` enforcement.
- [x] **Gate:** 5-stage hybrid query + flushed `mmap` 10k 3-tier benchmark (`crates/db-query/tests/bench_head_to_head.rs`) passes with exact token-budget compliance and `3.32x` end-to-end / `9.80x` bare 3-tier speedup (`Recall@10 = 93.6%`).

## Phase 4: Real-Time CDC Engine & Network Server (`db-realtime` + `db-server`)
- [x] Implement WAL-coupled per-shard CDC ring buffer (`CdcEvent` pushed post-`fdatasync`). A lagging subscriber is told so; replay from the WAL is pending.
- [x] Implement compiled predicate matcher indexed by `(tenant_id, agent_id)` with `from_lsn` replay (`SubscriptionBroker`).
- [x] Expose HTTP/1.1 + SSE (`/v1/cdc/stream`), zero-dependency RFC 6455 WebSocket (`/v1/ws`), bulk JSON batch ingest (`/v1/flight/ingest`), and 5-byte length-prefixed JSON gRPC-style endpoints (`/bloodydb.v1.BloodyDb/{Put,Query}`) with role-scoped auth and tenant RLS enforcement (standard HTTP/2 protobuf gRPC and Arrow Flight pending).
- [x] **Gate:** 1,000-subscriber CDC fan-out gate (`crates/db-realtime/tests/bench_cdc_fanout.rs`) passes at `p50 = 0.33 us | p99 = 0.96 us` (target `< 500 us`).

## Phase 5: Multi-Core Sharding, Compaction & Cold Tiering
- [x] Lock-free cache-line-padded `SpscRing<T>` multi-shard router (`db-query/src/router.rs`) with 1 dedicated worker thread per shard (pinned on Linux) partitioned by `(tenant_id, agent_id)` and scatter-gather hybrid RRF merge + `BudgetedWriter` (`4 shards | scatter-gather top-10 = 1,707.0 us`).
- [x] Userspace scan-resistant S3-FIFO page cache (`db-core/src/cache.rs`, `CachedStorageIo`, `80.39%` hit rate under 80/20 hot+scan workload) + `DirectOsStorageIo` (`db-core/src/io.rs`, 4 KiB-aligned Linux `O_DIRECT` / macOS `F_NOCACHE` with `OsStorageIo` fallback; `io_uring` driver pending).
- [x] Multi-level compaction (`L0 -> L1 -> L2` with tombstone & TTL reclamation and branch-aware union GC) and cold-segment offloading to `ObjectStore` (`InMemoryObjectStore`, `LocalObjectStore`, `S3HttpObjectStore`, `TierManager`; library only) + self-verifying columnar IPC batch export (`AGDBCOL1`).
- [x] `db-primitives` facade cleanly decouples BloodyDB crates from `fcg-core`, keeping downstream `fast code graph` (`--features bloodydb`) green alongside its zero-dependency default build.
