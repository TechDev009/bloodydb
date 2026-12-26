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

The comparison tables below were measured with BloodyDB `96ff3ff`, before flushed segments had a
graph index; see the next section for what that changes. Apple M3 Max, 128 GB, macOS 15.6. LanceDB 0.42.1, Chroma 1.5.9,
sqlite-vec 0.1.9, Qdrant 1.21.0. 384 dimensions, clustered unit vectors, top 10, 200 queries,
median of three processes.

### 10,000 records (p50, ms)

| Query | BloodyDB | SQLite | LanceDB | Chroma | Qdrant |
|---|---|---|---|---|---|
| Vector | 0.30 | 2.49 | 2.10 | 0.49 | 0.39 |
| Vector, one tenant of 10 | 0.20 | 2.31 | 4.29 | 5.76 | 0.36 |
| Text | 0.14 | 0.12 | 1.01 | - | - |
| Hybrid | 0.37 | 2.96 | 2.82 | - | - |
| Cold open | 20 | 5.6 | 8.6 | 13 | 1155 |
| Bulk load (s) | 1.02 | 0.19 | 0.65 | 2.07 | 0.38 |
| Single durable write | 4.0 | 4.0 | 1.8 | 2.5 | 0.3 |

### 100,000 records (p50, ms)

| Query | BloodyDB | SQLite | LanceDB | Chroma | Qdrant |
|---|---|---|---|---|---|
| Vector | 1.73 | 25.35 | 2.42 | 0.52 | 0.82 |
| Vector, one tenant of 10 | 0.73 | 24.53 | 7.86 | 33.63 | 0.65 |
| Text | 1.23 | 1.01 | 1.11 | - | - |
| Hybrid | 2.04 | 28.66 | 3.19 | - | - |
| Cold open | 181 | 28 | 26 | 77 | 2492 |
| Bulk load (s) | 9.93 | 2.04 | 6.26 | 26.63 | 5.68 |

`-` means not measured by this harness.

### Recall@10 at 100,000 records

| Vectors | BloodyDB | SQLite | LanceDB | Chroma | Qdrant |
|---|---|---|---|---|---|
| Clustered | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 |
| Unstructured | 0.521 | 1.000 | 0.164 | 0.113 | 0.641 |

At `96ff3ff` BloodyDB had no setting to raise its recall on flushed data. It does now, below.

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
