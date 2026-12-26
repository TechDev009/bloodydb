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

BloodyDB `1ecbe7a`, Apple M3 Max, 128 GB, macOS 15.6. LanceDB 0.42.1, Chroma 1.5.9, sqlite-vec
0.1.9, Qdrant 1.21.0. 384 dimensions, clustered unit vectors, top 10, 200 queries. Engines ran one
after another on a shared machine (1-minute load average 11 to 16), so compare orders of magnitude,
not small gaps.

### 10,000 records (p50, ms)

| Query | Rust | Blood | SQLite | LanceDB | Chroma | Qdrant |
|---|---|---|---|---|---|---|
| Vector | 0.10 | 0.09 | 2.58 | 2.13 | 0.43 | 0.41 |
| Vector, one tenant of 10 | 0.08 | 0.13 | 2.52 | 4.31 | 5.09 | 0.33 |
| Text | 0.03 | 0.03 | 0.12 | 1.04 | - | - |
| Hybrid | 0.12 | 0.12 | 3.26 | 2.68 | - | - |
| Cold open | 3.7 | 10 | 5.6 | 8.7 | 10 | 1149 |
| Bulk load (s) | 0.25 | 0.41 | 0.20 | 0.66 | 2.00 | 0.43 |
| Single durable write | 4.01 | 4.01 | 14.15 | 1.86 | 2.57 | 0.26 |

### 100,000 records (p50, ms)

| Query | Rust | Blood | SQLite | LanceDB | Chroma | Qdrant |
|---|---|---|---|---|---|---|
| Vector | 0.33 | 0.28 | 26.85 | 2.41 | 0.58 | 0.87 |
| Vector, one tenant of 10 | 0.24 | 0.31 | 25.67 | 8.58 | 35.70 | 0.64 |
| Text | 0.07 | 0.06 | 1.20 | 1.16 | - | - |
| Hybrid | 0.42 | 0.35 | 29.29 | 3.44 | - | - |
| Cold open | 22 | 76 | 31 | 32 | 82 | 1350 |
| Bulk load (s) | 3.40 | 4.49 | 2.47 | 6.48 | 29.82 | 6.64 |
| Single durable write | 4.04 | 4.02 | 4.11 | 1.73 | 2.77 | 0.29 |
| Peak memory while loading (MB) | 1473 | 1654 | 239 | 1278 | 680 | 1646 |

`-` means not measured by this harness. Recall@10 was 0.997 or higher for every engine.

Bulk load moves with machine load: Blood took 4.2 to 5.8 s across repeated runs.

With buffered writes (`set_durability`, not the default and not in the tables above), a single write
took 0.08 ms in Rust and 0.07 ms in Blood. A power loss can lose such writes.

The first filtered query for each new filter lists the matching rows. In Blood at 100,000 records it
took about 2 ms, against 0.3 ms after.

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
