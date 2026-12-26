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

BloodyDB `279e5a3` (the memory row: `ee7c5b2`), Apple M3 Max, 128 GB, macOS 15.6. LanceDB 0.42.1, Chroma 1.5.9, sqlite-vec
0.1.9, Qdrant 1.21.0. 384 dimensions, clustered unit vectors, top 10, 200 queries. Engines ran one
after another on a shared machine (1-minute load average 15 to 23), so compare orders of magnitude,
not small gaps.

### 10,000 records (p50, ms)

| Query | Rust | Blood | SQLite | LanceDB | Chroma | Qdrant |
|---|---|---|---|---|---|---|
| Vector | 0.09 | 0.08 | 2.57 | 2.09 | 0.44 | 0.38 |
| Vector, one tenant of 10 | 0.09 | 0.12 | 2.20 | 4.13 | 5.37 | 0.33 |
| Text | 0.03 | 0.03 | 0.11 | 0.90 | - | - |
| Hybrid | 0.12 | 0.11 | 2.81 | 2.57 | - | - |
| Cold open | 3.6 | 9.3 | 6.2 | 8.0 | 12 | 1165 |
| Bulk load (s) | 0.29 | 0.39 | 0.21 | 0.64 | 2.02 | 0.36 |
| Single durable write | 4.08 | 4.12 | 4.04 | 1.73 | 2.86 | 0.22 |

### 100,000 records (p50, ms)

| Query | Rust | Blood | SQLite | LanceDB | Chroma | Qdrant |
|---|---|---|---|---|---|---|
| Vector | 0.32 | 0.26 | 27.40 | 2.51 | 0.62 | 0.93 |
| Vector, one tenant of 10 | 0.22 | 0.27 | 25.72 | 8.82 | 36.93 | 0.68 |
| Text | 0.06 | 0.07 | 1.11 | 1.15 | - | - |
| Hybrid | 0.38 | 0.33 | 31.37 | 3.40 | - | - |
| Cold open | 26 | 71 | 31 | 37 | 90 | 1195 |
| Bulk load (s) | 2.80 | 4.51 | 2.26 | 7.01 | 30.88 | 6.42 |
| Single durable write | 4.05 | 4.04 | 4.05 | 1.51 | 2.67 | 0.26 |
| Peak memory while loading (MB) | 1277 | 943 | 241 | 1297 | 750 | 1537 |

The memory row is peak resident size, which also counts pages already freed but not yet reclaimed.
With each segment file written as soon as it is built, the peak footprint of a 100,000-record
load (`/usr/bin/time -l`, BloodyDB only) is 675 MB in Rust and 550 MB in Blood; resident size is
unchanged.

`-` means not measured by this harness. Recall@10 was 0.997 or higher for every engine.

Bulk load moves with machine load: Blood took 4.2 to 5.8 s across repeated runs.

With buffered writes (`set_durability`, not the default and not in the tables above), a single write
took 0.08 ms in Rust and 0.07 ms in Blood. A power loss can lose such writes.

The first filtered query for each new filter lists the matching rows. In Blood at 100,000 records it
took about 2 ms, against 0.3 ms after.

### Before a flush

Records that have not been flushed are searched in memory. Their index, quantized vectors and graph,
is built by the first search that needs it, not on insert. With 100,000 unflushed records the first
vector search took about 1 s in Rust (`ee7c5b2`) and 1.2 to 1.9 s in Blood (all cores, load average
27 to 45); later ones took about 10 and 20 ms. Flush after a bulk load.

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
