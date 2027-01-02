# Benchmarks

`compare.py` runs BloodyDB (the Rust engine, the Blood engine and the HTTP server), SQLite with
FTS5 and sqlite-vec, libSQL, DuckDB, Postgres with pgvector, LanceDB, Chroma, Qdrant and Milvus Lite
over the same data and queries, and compares vector search at equal recall against exact search.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install numpy pyarrow lancedb chromadb sqlite-vec qdrant-client duckdb "psycopg[binary]" libsql pymilvus milvus-lite
python -c 'import duckdb; c = duckdb.connect(); c.execute("INSTALL vss"); c.execute("INSTALL fts")'
cargo build --release -p bloodydb
cargo build --release -p bloodydb-query --example compare
(cd blood && blood build --release -o /tmp/bloodydb-blood)
export BLOOD_BIN=/tmp/bloodydb-blood BLOODYDB_SERVER=$PWD/target/release/bloodydb
export QDRANT_BIN=/path/to/qdrant PG_BIN=/path/to/postgresql/bin
python bench/compare.py --data /tmp/bench/100k --synthetic 100000 --work /tmp/bench/work-100k --rounds 3
```

Add `--uniform` for unstructured vectors. An engine whose variable is unset is skipped. For real
text, `python bench/prepare_real.py fiqa --out /tmp/bench/fiqa` (or `scifact`) embeds a BEIR dataset
with a local Ollama `nomic-embed-text`, then pass that directory as `--data`. On GitHub, pushing a
`bench/**` branch runs the whole comparison (`.github/workflows/bench.yml`).

`python bench/report.py bench/results/2027-01-02/linux` prints every table from the raw results,
including recall 0.99, cold open and memory.

## Results, 2027-01-02

BloodyDB 0.2.0. The Blood engine also has the fix in `5e409a1` (`ef_base` now reaches its segment
scan), which 0.2.0 does not.

| | Linux | macOS |
|---|---|---|
| Machine | GitHub-hosted `ubuntu-24.04`, 4 vCPU, 15 GiB | Apple M3 Max, 16 cores, 128 GB, macOS 15.6.1 |
| Load | idle runner | shared machine, 1-minute load 5 to 15 |
| Blood toolchain | 0.0.23 | 0.0.24 |
| Qdrant 1.21.0 build | static musl | native |

Both: Postgres 18.7 with pgvector 1.0.0, DuckDB 2.0.1, LanceDB 0.42.1, Chroma 1.5.9, sqlite-vec
0.1.9, Milvus Lite 3.2.2, libSQL 0.1.11 (Python packages).

Datasets: BEIR SciFact (5,183 documents, 300 queries) and FiQA (57,638 documents, 648 queries) at
768 dimensions; 100,000 synthetic records at 384 dimensions, clustered or uniform, 500 queries. Top
10. Each platform embedded the BEIR text itself.

### How to read them

- BloodyDB is called natively (the Rust library or the Blood binary). Every other embedded engine is
  called from Python. This favors BloodyDB, most for queries under 1 ms. The "BloodyDB server" row
  is the fair comparison with Qdrant and Postgres, which are also reached over a socket.
- A latency "at recall 0.95" is the engine's fastest `ef` setting that reached it. `max 0.94` means
  none did.
- BloodyDB answers tenant-filtered queries with a quantized scan, not its HNSW graph. It builds no
  graph for uniform vectors, which always scan.
- Qdrant builds no vector index for SciFact (too small), so it scans exactly there.
- `-` means the engine was not run for, or does not offer, that measurement.

### Vector search (p50 ms, recall 0.95)

| Linux | SciFact | FiQA | Clustered 100k | Uniform 100k |
|---|---|---|---|---|
| BloodyDB Rust | 0.16 | 0.43 | 0.27 | max 0.94 |
| BloodyDB Blood | 0.17 | 0.57 | 0.31 | max 0.94 |
| Qdrant | 0.77 | 0.99 | 0.88 | max 0.79 |
| Postgres + pgvector | 0.90 | 1.54 | 0.78 | max 0.61 |
| SQLite + sqlite-vec (exact) | 4.44 | 51.8 | 42.8 | 35.7 |
| libSQL | 9.02 | 11.0 | 5.68 | - |
| DuckDB | 2.05 | 3.02 | 2.17 | max 0.59 |
| LanceDB | 2.55 | 3.56 | 2.96 | max 0.71 |
| Chroma | 0.74 | 1.20 | 0.88 | max 0.59 |
| Milvus Lite | 4.64 | 37.5 | 57.9 | max 0.81 |

| macOS | SciFact | FiQA | Clustered 100k | Uniform 100k |
|---|---|---|---|---|
| BloodyDB Rust | 0.09 | 0.32 | 0.30 | max 0.94 |
| BloodyDB Blood | 0.12 | 0.31 | 0.26 | max 0.94 |
| Qdrant | 0.34 | 0.81 | 0.54 | 3.23 |
| Postgres + pgvector | 1.14 | 1.38 | 0.57 | max 0.61 |
| SQLite + sqlite-vec (exact) | 1.17 | 7.71 | 6.82 | 6.56 |
| libSQL | 5.89 | 10.3 | 3.70 | - |
| DuckDB | 1.69 | 1.82 | 1.17 | max 0.59 |
| LanceDB | 2.17 | 2.43 | 2.15 | max 0.71 |
| Chroma | 0.69 | 0.86 | 0.43 | max 0.59 |
| Milvus Lite | 2.54 | 15.1 | 24.8 | max 0.81 |

Qdrant's recall on uniform vectors differs between the machines (0.99 at most on macOS, 0.79 on the
Linux runner). The cause has not been checked.

### One tenant of 10 (p50 ms, recall 0.95)

| Linux | SciFact | FiQA | Clustered 100k | Uniform 100k |
|---|---|---|---|---|
| BloodyDB Rust | 0.17 | 0.61 | 0.33 | 0.91 |
| BloodyDB Blood | 0.12 | 0.80 | 0.49 | 1.32 |
| BloodyDB server | 1.04 | 1.66 | 0.99 | - |
| Qdrant | 0.66 | 1.02 | 1.00 | 2.96 |
| Postgres + pgvector | 1.98 | 3.02 | 1.01 | max 0.57 |
| SQLite + sqlite-vec | 0.46 | 5.19 | 4.33 | 3.59 |
| libSQL | 1.37 | 18.0 | 25.2 | - |
| DuckDB | 3.92 | 12.7 | 23.7 | 48.0 |
| LanceDB | 4.48 | 8.68 | 6.57 | 35.9 |
| Chroma | 3.40 | 37.7 | 51.1 | 72.3 |
| Milvus Lite | 5.06 | 38.4 | 59.2 | max 0.75 |

| macOS | SciFact | FiQA | Clustered 100k | Uniform 100k |
|---|---|---|---|---|
| BloodyDB Rust | 0.09 | 0.31 | 0.19 | 0.61 |
| BloodyDB Blood | 0.10 | 0.33 | 0.25 | 0.80 |
| BloodyDB server | 0.63 | 0.84 | 0.58 | - |
| Qdrant | 0.34 | 0.63 | 0.56 | 0.55 |
| Postgres + pgvector | 1.53 | 2.81 | 0.74 | max 0.56 |
| SQLite + sqlite-vec | 0.25 | 0.86 | 0.68 | 0.68 |
| libSQL | 1.00 | 11.2 | 16.8 | - |
| DuckDB | 3.60 | 9.00 | 13.4 | 33.4 |
| LanceDB | 3.78 | 6.92 | 5.06 | 27.9 |
| Chroma | 4.11 | 27.0 | 33.9 | 69.7 |
| Milvus Lite | 3.04 | 16.3 | 25.7 | max 0.75 |

Server against server, Qdrant is as fast as BloodyDB or faster.

### Text and hybrid search (Linux, p50 ms and nDCG@10)

| | Text SciFact | Text FiQA | Hybrid SciFact | Hybrid FiQA |
|---|---|---|---|---|
| BloodyDB Rust | 0.16 ms, 0.662 | 1.51 ms, 0.236 | 0.37 ms, 0.716 | 1.92 ms, 0.337 |
| BloodyDB Blood | 0.13 ms, 0.662 | 1.14 ms, 0.238 | 0.36 ms, 0.713 | 1.76 ms, 0.340 |
| Qdrant | 0.61 ms, 0.683 | 0.81 ms, 0.252 | 1.05 ms, 0.740 | 1.63 ms, 0.362 |
| Postgres + pgvector | 7.45 ms, 0.596 | 47.4 ms, 0.191 | 20.9 ms, 0.706 | 49.1 ms, 0.332 |
| SQLite + sqlite-vec | 5.92 ms, 0.687 | 70.6 ms, 0.250 | 11.2 ms, 0.736 | 125 ms, 0.358 |
| libSQL | 5.02 ms, 0.687 | 58.6 ms, 0.250 | 14.5 ms, 0.736 | 70.1 ms, 0.357 |
| DuckDB | 15.6 ms, 0.690 | 35.1 ms, 0.251 | 19.1 ms, 0.723 | 40.0 ms, 0.348 |
| LanceDB | 0.89 ms, 0.690 | 1.54 ms, 0.255 | 4.56 ms, 0.735 | 7.61 ms, 0.359 |
| Milvus Lite | 19.7 ms, 0.665 | 255 ms, 0.234 | 27.6 ms, 0.712 | 301 ms, 0.339 |

BloodyDB's ranking quality is near the bottom of this table. Postgres's `ts_rank` is not BM25. Text
queries match any of their words.

### Writes (p50 ms, one record)

| | Linux FiQA | macOS FiQA |
|---|---|---|
| **Flushed before returning** | | |
| BloodyDB Rust | 0.27 | 4.18 |
| BloodyDB Blood | 0.28 | 4.79 |
| SQLite + sqlite-vec | 0.31 | 4.99 |
| Postgres + pgvector | 2.04 | 8.86 |
| libSQL | 10.3 | 14.8 |
| **Engine's default** | | |
| BloodyDB server (flushes) | 1.20 | 5.98 |
| Qdrant | 1.16 | 0.36 |
| DuckDB | 1.44 | 0.97 |
| LanceDB | 2.30 | 1.43 |
| Chroma | 7.53 | 3.29 |
| Milvus Lite | 1.42 | 0.56 |

On this Mac a flush to the drive (`F_FULLFSYNC`) took about 4 ms at its median, so the defaults that
return sooner did not wait for one. The Linux runner flushes in about 0.2 ms, on a virtual disk.

### Bulk load and size

| | Linux load, s: FiQA | Linux load, s: 100k | Size on disk, MB: 100k |
|---|---|---|---|
| BloodyDB Rust | 6.90 | 6.41 | 329 |
| BloodyDB Blood | 14.9 | 12.2 | 325 |
| SQLite + sqlite-vec | 4.94 | 4.15 | 183 |
| DuckDB | 18.8 | 16.3 | 334 |
| LanceDB | 24.6 | 29.6 | 385 |
| Qdrant | 32.8 | 42.0 | 270 |
| Milvus Lite | 41.3 | 37.8 | 343 |
| Postgres + pgvector | 48.0 | 42.8 | 887 |
| Chroma | 60.0 | 55.4 | 274 |
| libSQL | 1129 | 1165 | 2894 |

Peak memory while BloodyDB loaded 100,000 records was 0.64 to 1.3 GB across the engines and
machines, 1.5 to 2.8 times SQLite's on the same machine.

### Filtered searches per second through a server

Each cell is SciFact / FiQA / clustered 100k.

| Linux clients | BloodyDB server | Qdrant | Postgres + pgvector |
|---|---|---|---|
| 1 | 925 / 525 / 966 | 1451 / 881 / 998 | 466 / 245 / 837 |
| 8 | 2024 / 923 / 1825 | 2985 / 1597 / 2279 | 1204 / 816 / 2086 |
| 32 | 1774 / 387 / 1624 | 1902 / 1078 / 1180 | 987 / 633 / 1585 |

| macOS clients | BloodyDB server | Qdrant | Postgres + pgvector |
|---|---|---|---|
| 1 | 1585 / 1185 / 1578 | 2850 / 1535 / 1637 | 625 / 300 / 777 |
| 8 | 5979 / 2718 / 3094 | 6226 / 3102 / 3825 | 3531 / 2532 / 7350 |
| 32 | 5807 / 2563 / 3127 | 5380 / 2745 / 3547 | 3941 / 3088 / 6385 |

### Not measured

A million records or more, Milvus server, dedicated Linux hardware, and agent-memory products.

## Other measurements

These are older and were not repeated for the tables above.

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

## Graph index and recall setting

Flushed segments carry an HNSW graph. Unstructured vectors get no graph, because it cannot navigate
them. `ef_base` raises their recall
(100,000 records on `99f632f`, load average about 18):

| `ef_base` | 64 (default) | 256 | 1024 | 4096 |
|---|---|---|---|---|
| Recall@10 | 0.521 | 0.769 | 0.947 | 0.997 |
| Vector p50 (ms) | 0.9 | 1.3 | 2.8 | 10.6 |

Set it on a query with `HybridQuery::ef_base`, or as `ef_base` in the `/v1/query` body.
