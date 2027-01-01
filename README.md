<p align="center">
  <img src="docs/assets/banner.svg" alt="BloodyDB: agent memory, written twice" width="100%">
</p>

<p align="center">
  <a href="https://github.com/TechDev009/bloodydb/actions/workflows/ci.yml"><img src="https://github.com/TechDev009/bloodydb/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-f2545b" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/status-experimental-555" alt="Status: experimental">
</p>

<p align="center">
  <a href="https://techdev009.github.io/bloodydb/">Website</a> ·
  <a href="#rust-quick-start">Quick start</a> ·
  <a href="docs/STORAGE_FORMAT.md">File format</a> ·
  <a href="#security">Security</a>
</p>

# BloodyDB

An embeddable database for AI agent memory, written twice - in Rust and in
[Blood](https://github.com/anomalyco/blood) - with byte-compatible on-disk formats.

> [!WARNING]
> **Version 0.2, experimental.** APIs and formats may change. Read [Security](#security)
> before exposing the server to anything.

## How a query runs

```mermaid
flowchart LR
    Q[Query] --> F[Pre-filter<br/>bitmap, snapshot, TTL]
    F --> R[Retrieve<br/>vector, BM25, graph]
    R --> M[Reciprocal<br/>rank fusion]
    M --> W[Recency and<br/>importance]
    W --> C[Context within<br/>max_tokens]
```

## What works today

- Append-only WAL with CRC32 framing and crash recovery, MVCC memtable, TTL.
- Writes are synced to disk before they return. Library users can opt into buffered writes
  (`set_durability`): much faster, but a power loss or OS crash can lose recent writes.
- Immutable `mmap` segment bundles, L0 -> L1 -> L2 compaction, zero-copy branches.
- Hybrid search: Roaring pre-filter, filtered vector search (exact SIMD / HNSW / ACORN),
  BM25, 1-hop graph boost, reciprocal rank fusion, recency decay.
- `max_tokens` budgets on query output, so results fit an LLM context window.
- Change streams over SSE and WebSocket.
- Tenant-scoped reads, writes, deletes and branch maintenance, with per-tenant API keys.
- One process per database directory (Rust engine).

## Not implemented

The documents in `docs/` describe the target design. These parts of it do not exist yet:

| Design says | Today |
|---|---|
| Thread-per-core with CPU pinning | The shard router pins threads on Linux only; the HTTP server is single-shard behind a mutex |
| `io_uring`, `O_DIRECT` | No `io_uring`. The server uses buffered I/O; `DirectOsStorageIo` is an opt-in library backend |
| DiskANN | The engine uses HNSW; `db-index` has a standalone Vamana index that nothing calls yet |
| gRPC, Arrow Flight | JSON over HTTP/1.1 with gRPC-style length framing; standard gRPC and Flight clients will not connect |
| S3 / GCS tiering | An S3-compatible plain-HTTP `ObjectStore` in the library; no TLS, not used by the server |

## Install

The server, from [crates.io](https://crates.io/crates/bloodydb) (Rust 1.91 or newer) or as a binary
from the [releases](https://github.com/TechDev009/bloodydb/releases):

```bash
cargo install bloodydb
```

The JavaScript and TypeScript client, [documented here](clients/js/README.md):

```bash
npm install bloodydb
```

## Rust quick start

From a checkout of this repository. Requires Rust 1.91 or newer.

```bash
cargo build --release
```

```bash
./target/release/bloodydb demo
```

```bash
./target/release/bloodydb serve --data-dir ./bloodydb_data --dim 4
```

```bash
curl -X POST http://127.0.0.1:7420/v1/records -H 'X-Tenant-Id: 1' -d '{"id":1,"text":"retry with backoff","vector":[1,0,0,0]}'
```

```bash
curl -X POST http://127.0.0.1:7420/v1/query -H 'X-Tenant-Id: 1' -d '{"text_query":"backoff","max_tokens":128}'
```

`--dim` defaults to 1536. Vectors of any other length are rejected.
Similarity is the raw inner product, so send unit-length vectors if you want cosine ranking.

### HTTP routes

| Method and path | Purpose |
|---|---|
| `GET /health`, `GET /v1/contract` | Liveness, server contract |
| `POST /v1/records`, `DELETE /v1/records/{id}` | Write, delete |
| `POST /v1/flight/ingest` | Batch write (JSON) |
| `POST /v1/query` | Hybrid query |
| `POST /v1/branches`, `DELETE /v1/branches/{id}` | Create, drop a branch |
| `POST /v1/flush`, `POST /v1/compact` | Maintenance |
| `GET /v1/cdc/stream`, `GET /v1/ws` | Change stream (SSE, WebSocket) |
| `POST /bloodydb.v1.BloodyDb/{Put,Query}` | Length-framed JSON |

## Blood quick start

Requires the Blood toolchain 0.0.23
([releases](https://github.com/anomalyco/blood/releases/tag/v0.0.23)).

```bash
cd blood
```

```bash
blood pkg fetch
```

```bash
blood test
```

```bash
blood build --release -o bloodydb
```

```bash
./bloodydb demo
```

`bloodydb --help` lists the commands. `bloodydb serve <dir>` is a batch protocol: it reads
commands from stdin until EOF, then runs them. It is not a network server, and the CLI is a
local administration tool with no tenant enforcement.

## Security

- **Tenant identity is authenticated only with tenant keys.** Set
  `BLOODYDB_KEYS=secret=tenant_id[:agent_id][:agent|admin]`. An agent key is pinned to its
  tenant. An admin token (`BLOODYDB_ADMIN_TOKEN` or `BLOODYDB_TOKEN`), or a server without
  keys, takes `X-Tenant-Id`, `X-Agent-Id` and `X-Admin-Override` at the caller's word.
- **Flushing or compacting `main` needs an admin key.** Other branches can be flushed,
  compacted or dropped by the tenant that created them. Ownership is saved in the database
  directory, so it survives a restart. Branches created with the storage library directly have
  no owner and need an admin sending `X-Admin-Override: true`.
- **Loopback only unless a key or token is set.** With one set, every route except `/health`
  needs `Authorization: Bearer <secret>`.
- **No TLS.** Terminate TLS in a reverse proxy: [TLS and security](docs/TLS_AND_SECURITY.md).
- **No browser access.** Requests carrying an `Origin` header are refused.
- **Limited protection against overload.** At most 256 connections
  (`BLOODYDB_MAX_CONNECTIONS`); `BLOODYDB_RATE_LIMIT` caps requests per second per tenant and
  is off by default. There are no storage quotas. Do not expose the server to untrusted
  networks.

Report vulnerabilities as described in [SECURITY.md](SECURITY.md).

## Layout

| Path | Contents |
|---|---|
| `crates/db-primitives` | Byte codecs, checksums, mmap and token-budget re-exports |
| `crates/db-core` | WAL, memtable, segments, branches, compaction |
| `crates/db-index` | Vector index, quantization, SIMD kernels |
| `crates/db-query` | Hybrid planner, BM25, shard router |
| `crates/db-realtime` | Change-data-capture broker |
| `crates/db-server`, `crates/db-cli` | HTTP server and `bloodydb` binary |
| `blood/` | The Blood implementation |
| `golden_vectors/` | Fixtures proving both engines write identical bytes and open each other's databases |

`cargo test` rewrites `golden_vectors/rust_out` and compares it byte for byte with
`golden_vectors/blood_out`, which `blood test` writes. Each engine also writes a database
into `golden_vectors/db_rust` or `db_blood` and opens the other's.

## Documentation

- [Architecture (design)](docs/ARCHITECTURE.md)
- [On-disk format and crash recovery](docs/STORAGE_FORMAT.md)
- [Vector index](docs/VECTOR_INDEX.md)
- [Query API and real-time protocol (design)](docs/QUERY_AND_API.md)
- [Shared primitives plan](docs/FCG_EXTRACTION_PLAN.md)
- [Roadmap](docs/ROADMAP.md)

## License

[MIT](LICENSE)
