# Shared Primitives Extraction Plan (`fast-code-graph` ↔ `AgenticDB`)

To avoid maintaining two copies of the same zero-copy storage and indexing code—while keeping `AgenticDB` free of code-parsing dependencies in the long run—we wrap `fcg-core` behind `crates/db-primitives` now and invert the dependency once `fast-code-graph` extracts its foundation crate.

---

## 1. Current Setup (Published Dependency)

- `crates/db-primitives` depends on [`fcg-primitives`](https://crates.io/crates/fcg-primitives) 0.14, the zero-parser foundation crate of [fast-code-graph](https://github.com/TechDev009/fast-code-graph), and re-exports the shared primitives (`budget`, `map_readonly`, `IndexBacking`, LE readers, `fnv1a_64_lower`, `roaring`, `blake3`).
- **Isolation rule:** No other AgenticDB crate (`db-core`, `db-index`, `db-query`, `db-realtime`, `db-server`, `db-cli`) may import `fcg-primitives` directly.
- Sections 2 and 3 are the original extraction design, not a description of what `fcg-primitives` contains today.

---

## 2. Target Dependency Graph (Post-Split)

Extract a tiny, pure-Rust foundation crate (`db-primitives` / `fcg-primitives`) with ~5 lightweight dependencies (`memmap2`, `roaring`, `blake3`, `memchr`, `thiserror`) that both repositories depend on:

```text
                ┌──────────────────────────────┐
                │        db-primitives         │
                │  (mmap, LE codecs, CasStore, │
                │   Roaring, BM25, CSR, Budget)│
                └──────────────┬───────────────┘
                               │
              ┌────────────────┴────────────────┐
              ▼                                 ▼
   ┌─────────────────────┐           ┌─────────────────────┐
   │      fcg-core       │           │      AgenticDB      │
   │  (tree-sitter, git, │           │  (WAL, memtable,    │
   │   worktrees, MCP)   │           │   HNSW, CDC, gRPC)  │
   └─────────────────────┘           └─────────────────────┘
```

---

## 3. Exact Module Mapping

| Source in `fcg-core` | Target in `db-primitives` | Required Refactor |
| :--- | :--- | :--- |
| `cas.rs`: `IndexBacking`, `map_readonly`, `read_bounded`, `write_atomic_bytes`, `unique_tmp_path`, `read_u{16,32,64}_le`, `fnv1a_64_lower` | `mmap.rs` & `codec.rs` | Change `pub(crate)` → `pub`; replace `FcgError` with generic `PrimitivesError` |
| `cas.rs`: `CasStore` | `cas.rs` | Parameterize to store/load raw `(&[u8; 32], &[u8])` with caller-supplied 8-byte magic; `fcg-core` wraps with `postcard` + `CasBlobRecord` |
| `trigram.rs` (`FCGTRIG2` sorted-dir Roaring codec) | `roaring_dir.rs` | Generalize key to `u32`/`u64` and postings to raw `u32` doc IDs; `fcg-core` wraps with `FileId`, `AgenticDB` wraps with `row_idx` |
| `bm25.rs` (`FCGBM251` sorted-dir BM25 codec) | `bm25.rs` | Generalize `SymbolId` → raw `u32` doc ID; keep tokenizer pluggable |
| `graph/codec.rs` (`FCGCSR03` flat CSR layout) | `csr.rs` | Expose generic flat `CsrBuffer<E>` (offsets + fixed-width edge slice) |
| `budget.rs` (`BudgetedWriter`, `estimate_tokens`, `enforce_token_budget`) | `budget.rs` | Move **as-is** (zero external dependencies) |

---

## 4. Boundary Rule

- **Inside `db-primitives`:** Immutable read-side binary codecs, audited `mmap` backing, generic `blake3` CAS, and token budgeting.
- **Strictly outside `db-primitives`:**
  - `fcg`-only: `tree-sitter`, `ParsedFile`, `WorktreeManifest`, git worktree logic, LSP/MCP tools.
  - `AgenticDB`-only: WAL, group commit, mutable memtables, MVCC/LSN, HNSW/DiskANN, SIMD quantization, `io_uring`, compaction, CDC pub/sub, wire protocols.
