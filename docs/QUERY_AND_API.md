# Query API, `contract.json` & Real-Time Protocol Specification

> Design document: the `AgentDb` API, namespace contract, gRPC and Arrow Flight below are
> not implemented as written. For the routes that exist, see the [README](../README.md).

This document specifies BloodyDB's **embedded Rust API**, **declarative `contract.json` schema & RLS policy**, **hybrid query DSL**, and **real-time WebSocket / gRPC streaming protocols**.

---

## 1. Embedded Rust API (`AgentDb`)

Every database capability is first-class in-process before being exposed over the network.

```rust
use db_core::{AgentDb, BranchOptions, OpenOptions, RecordInput};
use db_query::{Filter, HybridQuery, Decay};

let db = AgentDb::open("./data", OpenOptions::default())?;

// 1. Write a multi-modal agent memory (group-committed to WAL)
let lsn = db.put(RecordInput {
    tenant_id: "acme",
    agent_id: "coder-1",
    session_id: 42,
    ttl_secs: Some(86_400 * 30),
    importance: 0.85,
    attrs: vec![("kind", "tool_error"), ("status", "429")],
    text: Some("Rate limit hit while refreshing OAuth token; backoff succeeded."),
    vector: Some(embedding_vec),
    edges: vec![(parent_task_id, "CAUSED_BY", 1.0)],
    blob: None,
})?;

// 2. Execute a filtered hybrid query with a hard token budget
let res = db.query(
    HybridQuery::new("auth token retry 429")
        .vector(query_vec)
        .filter(Filter::eq("agent_id", "coder-1").and(Filter::gte("created_at_ns", since_ns)))
        .expand_hops(1)
        .recency_decay(Decay::exponential_half_life_hours(24.0))
        .limit(10)
        .max_tokens(1_200),
)?;

println!("{}", res.format_compact()); // Guaranteed <= 1,200 tokens + `# omitted: N`
```

### Zero-Copy Branching & Safety API

```rust
// Instant O(1) copy-on-write branch (e.g., for speculative agent runs)
let branch = db.create_branch(BranchOptions {
    parent: "main",
    name: "agent-exp-99",
    ttl_secs: Some(72 * 3_600),
    protected_prod: false,
})?;

// Destructive ops succeed on scratch branches, but are blocked on protected `main`
branch.delete_where(Filter::eq("session_id", 42))?;
```

---

## 2. Compiled `contract.json` (Schema + Access Policies)

Namespaces declare their indexed attributes, vector configuration, edge kinds, TTL defaults, and Row-Level Security (RLS) rules in a declarative contract compiled to `contract.json`. Coding agents and SDKs consume this file directly for compile-time validation.

```json
{
  "version": 1,
  "namespaces": {
    "agent_memory": {
      "protected_prod": true,
      "tombstone_retention_secs": 86400,
      "default_ttl_secs": 2592000,
      "vector": {
        "dim": 768,
        "metric": "cosine",
        "quantization": "int8_with_f16_rerank"
      },
      "indexed_attrs": {
        "kind": "string",
        "status": "string",
        "priority": "u64"
      },
      "edge_kinds": ["CAUSED_BY", "FOLLOWS", "REFERENCES", "SUPERSEDES"],
      "rls": {
        "agent_role": "record.tenant_id == caller.tenant_id && record.agent_id == caller.agent_id",
        "allow_destructive": false
      }
    }
  }
}
```

### Prechecked Schema & Index Plans
Any contract change compiles to an idempotent plan (`precheck → execute → postcheck`). On namespaces with `"protected_prod": true`, plans that drop a namespace, remove an active index, or shorten `default_ttl_secs` to purge live records are rejected unless signed with an admin token.

---

## 3. Hybrid Query Wire Format & Compact Token Output

When `max_tokens` is set, the query engine formats rows through `BudgetedWriter` (reused from `fcg-core::budget`) so agents never burn context windows on verbose JSON keys:

```text
# bloodydb hits=6/41 lsn=90412 branch=main (~310 tok)
# fmt: score | id | age | kind | text
0.94 | 88210 | 14m | tool_error | Rate limit hit while refreshing OAuth token; backoff succeeded.
0.89 | 88194 | 2h  | decision   | Switched retry policy to exponential jitter (max 5 attempts).
# omitted: 35 (raise max_tokens or narrow filter)
```

Structured JSON / Arrow RecordBatch output remains available for programmatic SDKs.

The `POST /v1/query` body accepts an optional `ef_base` to trade speed for recall in vector search (default 64, see [VECTOR_INDEX.md](VECTOR_INDEX.md)).

---

## 4. Real-Time Subscription Protocol (WebSocket & gRPC)

### Subscribe Request (JSON over WS or Protobuf over gRPC)
```json
{
  "op": "subscribe",
  "sub_id": "sub-1",
  "branch": "main",
  "resume_after_lsn": 90400,
  "filter": {
    "tenant_id": "acme",
    "agent_id": "coder-1",
    "tags": ["tool_error", "checkpoint"]
  }
}
```

### Delta Stream Frame
```json
{
  "sub_id": "sub-1",
  "lsn": 90412,
  "op": "put",
  "record_id": 88210,
  "session_id": 42,
  "ts_ns": 1798056000000000000
}
```

- **Resumability:** On reconnect with `resume_after_lsn`, the shard replays missed events from its in-memory CDC ring buffer (65,536 events/shard), falling back to a sequential WAL scan if the client fell behind the ring window.
- **Backpressure:** Slow subscribers receive a `lagged` control frame with the current `durable_lsn` instead of stalling shard commits.

---

## 5. Bulk Ingestion (Apache Arrow Flight)

For high-throughput embedding and trace ingestion (e.g., 100k+ records/sec), `db-server` exposes an **Apache Arrow Flight** `DoPut` endpoint accepting columnar batches (`id: uint64`, `tenant_id: uint32`, `agent_id: uint32`, `text: utf8`, `vector: fixed_size_list<float16>`), writing directly into shard group-commit buffers without JSON serialization.
