# AgenticDB

**An ultra-fast, real-time, multi-modal database in Rust built for AI agents.**

AgenticDB unifies what AI agent systems normally stitch across four separate databases—structured state, filtered vector memory, lexical search, episodic knowledge graphs, and real-time pub/sub—into one thread-per-core Rust storage engine with native token-budgeted query outputs.

## Design Pillars

1. **Thread-per-Core, Shared-Nothing Execution:** One pinned OS thread per physical CPU core, partitioned by `(tenant_id, agent_id)`, with lock-free SPSC queues and `io_uring` + `O_DIRECT` on Linux (clean `pread` / `mmap` fallback on macOS and Windows).
2. **Append-Only WAL + Immutable Zero-Copy Segments:** Group-committed CRC32C WAL + MVCC in-memory memtables in front of immutable `mmap` segment bundles (`records.dat`, `meta.roar`, `text.bm25`, `vec.idx`, `graph.csr`), compacted to NVMe and cold-tiered to object storage.
3. **Filtered Hybrid Search First:** Roaring Bitmap pre-filtering executes *before* vector scoring, switching automatically between SIMD brute-force (small candidate masks, 100% recall) and filtered HNSW/DiskANN with two-stage `int8`/`1-bit` + `f16` reranking, fused with BM25, 1–2 hop CSR graph expansion, and exponential recency decay.
4. **Native Real-Time CDC Streams:** WAL-coupled in-memory ring buffers push sub-millisecond deltas to subscribed agents and UIs over WebSockets and gRPC streams with `resume_after_lsn` replay.
5. **Engine-Native Token Budgeting:** Queries support a hard `MAX_TOKENS` ceiling with UTF-8-safe truncation and exact `# omitted: N` metadata so results never overflow an LLM context window.

## Workspace Layout (Planned)

```text
agenticDB/
├── crates/
│   ├── db-primitives/   # Shared zero-copy mmap, LE codecs, CasStore, Roaring/BM25/CSR, BudgetedWriter
│   ├── db-core/         # Thread-per-core shards, WAL + group commit, memtable, MVCC, compaction
│   ├── db-index/        # Filtered HNSW/DiskANN, SIMD int8 & 1-bit quantization, BM25 delta
│   ├── db-query/        # Hybrid planner, Roaring pre-filter, RRF + time-decay fusion, projection
│   ├── db-realtime/     # WAL-coupled CDC ring buffer, compiled predicate matcher, live streams
│   ├── db-server/       # gRPC, Apache Arrow Flight, WebSockets, auth & tenant quotas
│   └── db-cli/          # Admin CLI, criterion benchmarks, WAL inspector, DST fuzzer
└── docs/
    ├── ARCHITECTURE.md        # End-to-end system architecture & query execution pipeline
    ├── STORAGE_FORMAT.md      # Byte-level WAL & Segment Bundle layouts + crash recovery
    ├── FCG_EXTRACTION_PLAN.md # Shared foundation crate boundary with fast-code-graph (fcg)
    └── ROADMAP.md             # Phased implementation milestones & benchmark gates
```

## Documentation

- [System Architecture](docs/ARCHITECTURE.md)
- [On-Disk Storage Format & Crash Recovery](docs/STORAGE_FORMAT.md)
- [Filtered Vector Index & SIMD Quantization](docs/VECTOR_INDEX.md)
- [Query API, `contract.json` & Real-Time Protocol](docs/QUERY_AND_API.md)
- [Shared Primitives Extraction Plan (`fcg`)](docs/FCG_EXTRACTION_PLAN.md)
- [Implementation Roadmap & Benchmark Gates](docs/ROADMAP.md)
