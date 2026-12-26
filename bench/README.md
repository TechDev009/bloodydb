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

BloodyDB `1f7bed7`, Apple M3 Max, 128 GB, macOS 15.6. LanceDB 0.42.1, Chroma 1.5.9, sqlite-vec
0.1.9, Qdrant 1.21.0. 384 dimensions, clustered unit vectors, top 10, 200 queries. Engines ran one
after another on a busy shared machine (1-minute load average 12 to 48), so compare orders of
magnitude, not small gaps.

### 10,000 records (p50, ms)

| Query | Rust | Blood | SQLite | LanceDB | Chroma | Qdrant |
|---|---|---|---|---|---|---|
| Vector | 0.24 | 0.42 | 4.66 | 3.09 | 0.41 | 0.47 |
| Vector, one tenant of 10 | 0.20 | 0.40 | 3.44 | 5.12 | 5.09 | 0.39 |
| Text | 0.08 | 0.15 | 0.16 | 1.08 | - | - |
| Hybrid | 0.27 | 0.65 | 3.50 | 3.42 | - | - |
| Cold open | 14 | 83 | 7.2 | 10 | 9.7 | 1264 |
| Bulk load (s) | 1.04 | 1.59 | 0.34 | 1.14 | 4.00 | 0.39 |
| Single durable write | 4.16 | 4.79 | 4.84 | 1.83 | 2.86 | 0.26 |

### 100,000 records (p50, ms)

| Query | Rust | Blood | SQLite | LanceDB | Chroma | Qdrant |
|---|---|---|---|---|---|---|
| Vector | 0.35 | 0.75 | 30.69 | 3.38 | 0.52 | 0.98 |
| Vector, one tenant of 10 | 0.25 | 0.40 | 69.15 | 8.41 | 34.54 | 0.73 |
| Text | 0.06 | 0.32 | 3.36 | 1.40 | - | - |
| Hybrid | 0.39 | 1.11 | 59.62 | 4.90 | - | - |
| Cold open | 21 | 439 | 62 | 64 | 80 | 2608 |
| Bulk load (s) | 8.65 | 16.91 | 2.08 | 34.11 | 46.55 | 7.70 |
| Single durable write | 4.04 | 13.01 | 4.83 | 5.63 | 2.67 | 0.28 |
| Peak memory while loading (MB) | 1842 | 1554 | 240 | 1238 | 676 | 1577 |

`-` means not measured by this harness. Recall@10 was 0.997 or higher for every engine.

Blood's durable write was 4.1 ms in a separate run; the 13 ms above was measured under the heaviest
load.

### Searches between writes

Rust, 100,000 records, 1,000 writes each followed by a vector and a text search. Half the writes
update an existing record.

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
