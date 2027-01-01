# bloodydb

Client for the [BloodyDB](https://github.com/TechDev009/bloodydb) server, an embeddable database
for AI agent memory. No dependencies. Node 18 or newer, Bun or Deno; not for browsers, which the
server refuses.

This package is the client only. Install the server with `cargo install bloodydb` or download it
from the [releases](https://github.com/TechDev009/bloodydb/releases).

```bash
npm install bloodydb
```

```js
import { BloodyDB } from "bloodydb";

const db = new BloodyDB({ url: "http://127.0.0.1:7420", tenantId: 1 });

await db.put({ id: 1, text: "retry with backoff" });
const { hits, context } = await db.query({ text: "backoff", maxTokens: 512 });
```

With authentication, pass an agent key as `token`; the key implies the tenant.

| Method | Purpose |
|---|---|
| `put`, `putBatch`, `delete` | Write records |
| `query` | Hybrid text and vector search within a token budget |
| `createBranch`, `dropBranch` | Copy-on-write branches |
| `changes` | Async iterator over the change stream |
| `flush`, `compact` | Maintenance; `main` needs an admin token |
| `health`, `contract` | Liveness and schema |

Vectors must have the dimension the server was started with (`--dim`). Similarity is the raw inner
product, so send unit-length vectors for cosine ranking. Ids must be integers up to
`Number.MAX_SAFE_INTEGER`. Errors from the server are `BloodyDBError` with the HTTP `status`.

Experimental (0.x): the API may change. MIT license.
