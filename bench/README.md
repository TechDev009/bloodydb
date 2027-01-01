# Benchmarks

`compare.py` runs BloodyDB (the Rust and Blood engines), SQLite with FTS5 and sqlite-vec, LanceDB,
Chroma and Qdrant over the same data and queries, and measures recall against exact search.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install numpy pyarrow lancedb chromadb sqlite-vec qdrant-client
cargo build --release -p bloodydb-query --example compare
(cd blood && blood build --release -o /tmp/bloodydb-blood)
BLOOD_BIN=/tmp/bloodydb-blood QDRANT_BIN=/path/to/qdrant python bench/compare.py --n 100000 --dim 384 --work /tmp/bench
```

Add `--uniform` for unstructured vectors. Without `BLOOD_BIN` or `QDRANT_BIN`, that engine is skipped.

## Results, 2026-12-27

BloodyDB `99f632f`, Apple M3 Max, 128 GB, macOS 15.6. LanceDB 0.42.1, Chroma 1.5.9, sqlite-vec
0.1.9, Qdrant 1.21.0. 384 dimensions, clustered unit vectors, top 10, 200 queries. Engines ran one
after another on a shared machine (1-minute load average 12 to 18), so compare orders of magnitude,
not small gaps.

### 10,000 records (p50, ms)

| Query | Rust | Blood | SQLite | LanceDB | Chroma | Qdrant |
|---|---|---|---|---|---|---|
| Vector | 0.10 | 0.10 | 2.47 | 2.12 | 0.44 | 0.37 |
| Vector, one tenant of 10 | 0.08 | 0.12 | 2.27 | 4.61 | 5.55 | 0.34 |
| Text | 0.03 | 0.03 | 0.11 | 0.98 | - | - |
| Hybrid | 0.12 | 0.12 | 2.93 | 2.86 | - | - |
| Cold open | 3.5 | 10 | 5.8 | 8.4 | 15 | 995 |
| Bulk load (s) | 0.22 | 0.33 | 0.20 | 0.72 | 2.10 | 0.39 |
| Single durable write | 4.01 | 4.00 | 4.03 | 1.68 | 2.63 | 0.28 |

### 100,000 records (p50, ms)

| Query | Rust | Blood | SQLite | LanceDB | Chroma | Qdrant |
|---|---|---|---|---|---|---|
| Vector | 0.33 | 0.29 | 27.30 | 2.42 | 0.55 | 1.12 |
| Vector, one tenant of 10 | 0.28 | 0.33 | 26.52 | 8.24 | 34.77 | 0.76 |
| Text | 0.07 | 0.06 | 1.14 | 1.20 | - | - |
| Hybrid | 0.41 | 0.35 | 30.72 | 3.41 | - | - |
| Cold open | 23 | 75 | 30 | 31 | 88 | 2339 |
| Bulk load (s) | 3.94 | 5.34 | 2.18 | 6.62 | 28.93 | 6.03 |
| Single durable write | 4.07 | 4.09 | 4.85 | 1.49 | 2.51 | 0.22 |
| Peak memory while loading (MB) | 1271 | 953 | 240 | 1245 | 695 | 1589 |

The memory row is peak resident size, which also counts pages already freed but not yet reclaimed.
With each segment file written as soon as it is built, the peak footprint of a 100,000-record
load (`/usr/bin/time -l`, BloodyDB only) is 675 MB in Rust and 550 MB in Blood.

`-` means not measured by this harness. Recall@10 was 0.997 or higher for every engine, except
Qdrant's unfiltered search at 100,000 records (0.95).

Bulk load moves with machine load. Repeated at load 7 to 9, the 100,000-record load took 2.5 to
2.6 s in Rust and 3.7 to 4.1 s in Blood; under a spike Blood once took 14.7 s.

With buffered writes (`set_durability`, not the default and not in the tables above), a single write
took 0.08 ms in Rust and 0.07 ms in Blood (`279e5a3`). A power loss can lose such writes.

The first filtered query for each new filter lists the matching rows. In Blood at 100,000 records it
took about 2 ms, against 0.3 ms after.

### Concurrent writes through the server

The Rust HTTP server on `POST /v1/records`, records with a short text and no vector. Writes that
arrive while the disk is flushing share the next flush. Writes per second, "before" being `dcfd5e6`:

| Concurrent writers | macOS before | macOS | Linux VM before | Linux VM |
|---|---|---|---|---|
| 1 | 170 to 230 | 180 to 190 | 1,450 | 1,540 |
| 8 | 220 | 840 | 1,800 | 3,600 |
| 32 | 228 | 3,400 | 1,900 | 4,350 |
| One batch of 100 (`/v1/flight/ingest`) | 420 ms | 5.5 ms | 47 ms | 1.0 ms |

The Linux figures come from Docker on the same Mac. Its virtual disk may not flush to the physical
drive, which has not been checked, so they are not figures for Linux hardware.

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

Measured with BloodyDB `99f632f`.

| BloodyDB | SQLite | LanceDB | Chroma | Qdrant |
|---|---|---|---|---|
| 0.521 | 1.000 | 0.176 | 0.120 | 0.615 |

With one tenant of 10 as a filter: BloodyDB 0.771, SQLite 1.000, LanceDB 0.642, Chroma 0.512,
Qdrant 1.000.

## Graph index and recall setting

Flushed segments carry an HNSW graph. Unstructured vectors get no graph, because it cannot navigate
them. `ef_base` raises their recall
(100,000 records on `99f632f`, load average about 18):

| `ef_base` | 64 (default) | 256 | 1024 | 4096 |
|---|---|---|---|---|
| Recall@10 | 0.521 | 0.769 | 0.947 | 0.997 |
| Vector p50 (ms) | 0.9 | 1.3 | 2.8 | 10.6 |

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
