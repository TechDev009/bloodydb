# Benchmarks

`compare.py` runs BloodyDB (Rust), SQLite with FTS5 and sqlite-vec, LanceDB, Chroma and Qdrant over
the same data and queries, and measures recall against exact search.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install numpy pyarrow lancedb chromadb sqlite-vec qdrant-client
cargo build --release -p db-query --example compare
QDRANT_BIN=/path/to/qdrant python bench/compare.py --n 100000 --dim 384 --work /tmp/bench
```

Add `--uniform` for unstructured vectors. Without `QDRANT_BIN`, Qdrant is skipped.

## Results, 2026-12-26

BloodyDB `d70b5e2`, Apple M3 Max, 128 GB, macOS 15.6. LanceDB 0.42.1, Chroma 1.5.9, sqlite-vec
0.1.9, Qdrant 1.21.0. 384 dimensions, clustered unit vectors, top 10, 200 queries. One run per
engine on a shared machine (1-minute load average 8 to 12), so treat small gaps as noise.

### 10,000 records (p50, ms)

| Query | BloodyDB | SQLite | LanceDB | Chroma | Qdrant |
|---|---|---|---|---|---|
| Vector | 0.21 | 2.31 | 2.08 | 0.55 | 0.39 |
| Vector, one tenant of 10 | 0.20 | 2.22 | 4.05 | 5.74 | 0.36 |
| Text | 0.14 | 0.12 | 0.98 | - | - |
| Hybrid | 0.28 | 2.99 | 2.77 | - | - |
| Cold open | 19 | 5.6 | 8.4 | 12 | 1207 |
| Bulk load (s) | 0.87 | 0.18 | 1.98 | 2.77 | 0.36 |
| Single durable write | 4.00 | 4.01 | 1.64 | 2.73 | 0.35 |

### 100,000 records (p50, ms)

| Query | BloodyDB | SQLite | LanceDB | Chroma | Qdrant |
|---|---|---|---|---|---|
| Vector | 1.51 | 27.78 | 2.84 | 0.65 | 0.89 |
| Vector, one tenant of 10 | 0.82 | 26.42 | 9.03 | 35.78 | 0.67 |
| Text | 1.38 | 1.03 | 2.25 | - | - |
| Hybrid | 1.92 | 31.38 | 5.13 | - | - |
| Cold open | 184 | 31 | 39 | 93 | 2386 |
| Bulk load (s) | 15.30 | 2.20 | 10.25 | 41.63 | 7.94 |
| Single durable write | 4.01 | 4.02 | 3.77 | 2.68 | 0.26 |

`-` means not measured by this harness. Recall@10 was 0.998 or higher for every engine.

### Recall@10 on unstructured vectors, 100,000 records

Measured earlier the same day with BloodyDB `96ff3ff`, whose scan of this data is unchanged at the
default setting.

| BloodyDB | SQLite | LanceDB | Chroma | Qdrant |
|---|---|---|---|---|
| 0.521 | 1.000 | 0.164 | 0.113 | 0.641 |

## Graph index and recall setting

Flushed segments now carry an HNSW graph. Old and new builds, run alternately, best of five,
100,000 clustered records, p50 in ms:

| Query | Without graph | With graph |
|---|---|---|
| Vector | 2.01 | 1.52 |
| Vector, one tenant of 10 | 0.88 | 0.82 |
| Hybrid | 2.57 | 2.06 |

Vector recall@10 is 0.998. Cold open and bulk load are within noise; disk use is about 2% higher.

Unstructured vectors get no graph, because it cannot navigate them. `ef_base` raises their recall
(100,000 records, load average 13-25):

| `ef_base` | 64 (default) | 256 | 1024 | 4096 |
|---|---|---|---|---|
| Recall@10 | 0.521 | 0.769 | 0.947 | 0.997 |
| Vector p50 (ms) | 3.2 | 4.0 | 7.1 | 19.6 |

Set it on a query with `HybridQuery::ef_base`, on the command line of this harness with
`BLOODYDB_EF_BASE`, or as `ef_base` in the `/v1/query` body.

## Reading the numbers

- BloodyDB is called in-process from Rust; the others go through their Python clients. This favors
  BloodyDB, most for queries under 1 ms.
- The data is synthetic. Real embeddings have not been tested.
- BloodyDB and SQLite (with `fullfsync`) flush to disk on every single write. Whether the others do
  with these settings has not been verified.
- Qdrant built no vector index at 10,000 records (its default threshold), so it scanned.
- The Blood implementation is not measured.
