# Benchmarks

`compare.py` runs BloodyDB (the Rust and Blood engines), SQLite with FTS5 and sqlite-vec, LanceDB,
Chroma and Qdrant over the same data and queries, and measures recall against exact search.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install numpy pyarrow lancedb chromadb sqlite-vec qdrant-client
cargo build --release -p db-query --example compare
(cd blood && blood build --release -o /tmp/bloodydb-blood)
BLOOD_BIN=/tmp/bloodydb-blood QDRANT_BIN=/path/to/qdrant python bench/compare.py --n 100000 --dim 384 --work /tmp/bench
```

Add `--uniform` for unstructured vectors. Without `BLOOD_BIN` or `QDRANT_BIN`, that engine is skipped.

## Results, 2026-12-27

BloodyDB `bf402d2`, Apple M3 Max, 128 GB, macOS 15.6. LanceDB 0.42.1, Chroma 1.5.9, sqlite-vec
0.1.9, Qdrant 1.21.0. 384 dimensions, clustered unit vectors, top 10, 200 queries. Engines ran one
after another on a shared machine (1-minute load average 9 to 13), so compare orders of magnitude,
not small gaps.

### 10,000 records (p50, ms)

| Query | Rust | Blood | SQLite | LanceDB | Chroma | Qdrant |
|---|---|---|---|---|---|---|
| Vector | 0.09 | 0.16 | 2.64 | 1.95 | 0.41 | 0.40 |
| Vector, one tenant of 10 | 0.07 | 0.12 | 2.36 | 3.77 | 4.76 | 0.33 |
| Text | 0.03 | 0.03 | 0.12 | 0.99 | - | - |
| Hybrid | 0.11 | 0.21 | 2.98 | 2.57 | - | - |
| Cold open | 3.6 | 25 | 6.0 | 7.4 | 9.4 | 1245 |
| Bulk load (s) | 0.26 | 0.59 | 0.23 | 0.57 | 1.92 | 0.37 |
| Single durable write | 4.02 | 4.03 | 4.06 | 1.49 | 2.53 | 0.25 |

### 100,000 records (p50, ms)

| Query | Rust | Blood | SQLite | LanceDB | Chroma | Qdrant |
|---|---|---|---|---|---|---|
| Vector | 0.32 | 0.69 | 25.43 | 2.46 | 0.53 | 0.80 |
| Vector, one tenant of 10 | 0.25 | 0.27 | 23.96 | 8.51 | 33.89 | 0.66 |
| Text | 0.06 | 0.05 | 1.12 | 1.24 | - | - |
| Hybrid | 0.41 | 0.76 | 28.70 | 3.47 | - | - |
| Cold open | 20 | 234 | 30 | 31 | 78 | 2490 |
| Bulk load (s) | 6.66 | 5.70 | 2.03 | 5.56 | 28.18 | 7.58 |
| Single durable write | 4.06 | 4.02 | 4.14 | 1.48 | 2.67 | 0.30 |
| Peak memory while loading (MB) | 1840 | 1567 | 239 | 1283 | 771 | 1476 |

`-` means not measured by this harness. Recall@10 was 0.997 or higher for every engine.

Rust's bulk load varies more than the rest: five further runs took 2.4, 2.4, 2.5, 2.6 and 3.9 s.

### Before a flush

Records that have not been flushed are searched in memory. The vector graph over them is built by the
first search that needs it, not on insert. Rust, 100,000 unflushed records: the first vector search
took 752 ms and later ones 13 ms. Flush after a bulk load.

### Searches between writes

Rust `1f7bed7`, 100,000 records, 1,000 writes each followed by a vector and a text search. Half the
writes update an existing record.

| p50, ms | First 100 writes | Last 100 writes |
|---|---|---|
| Vector | 0.51 | 0.90 |
| Text | 0.16 | 0.32 |

### Recall@10 on unstructured vectors, 100,000 records

Measured on 2026-12-26 with BloodyDB `96ff3ff`.

| BloodyDB | SQLite | LanceDB | Chroma | Qdrant |
|---|---|---|---|---|
| 0.521 | 1.000 | 0.164 | 0.113 | 0.641 |

## Graph index and recall setting

Flushed segments carry an HNSW graph. Unstructured vectors get no graph, because it cannot navigate
them. `ef_base` raises their recall
(100,000 records on `96ff3ff`, load average 13-25):

| `ef_base` | 64 (default) | 256 | 1024 | 4096 |
|---|---|---|---|---|
| Recall@10 | 0.521 | 0.769 | 0.947 | 0.997 |
| Vector p50 (ms) | 3.2 | 4.0 | 7.1 | 19.6 |

Set it on a query with `HybridQuery::ef_base`, on the command line of this harness with
`BLOODYDB_EF_BASE`, or as `ef_base` in the `/v1/query` body.

## Reading the numbers

- BloodyDB is called in-process (Rust, or the Blood binary); the others go through their Python
  clients. This favors BloodyDB, most for queries under 1 ms.
- Queries repeat the same ten tenant filters. The first query with a new filter, and the first after
  a flush, lists the matching rows and is slower; the p50 does not show it.
- The data is synthetic. Real embeddings have not been tested.
- BloodyDB and SQLite (with `fullfsync`) flush to disk on every single write. Whether the others do
  with these settings has not been verified.
- Qdrant built no vector index at 10,000 records (its default threshold), so it scanned.
