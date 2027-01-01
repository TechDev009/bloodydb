/** Client for the BloodyDB HTTP server. Server-side only: the server refuses browser requests. */

export type AttrValue = string | number | boolean;

export interface Edge {
  targetId: number;
  kind: number;
  weight: number;
}

export interface MemoryRecord {
  id: number;
  text?: string;
  vector?: number[];
  sessionId?: number;
  /** Defaults to now. Drives recency decay. */
  createdAt?: Date;
  /** The record expires at this time. Omit to keep it. */
  expiresAt?: Date;
  importance?: number;
  /** Pairs of attribute key id (see `contract()`) and value. */
  attrs?: Array<[number, AttrValue]>;
  edges?: Edge[];
}

export interface Query {
  text?: string;
  vector?: number[];
  topK?: number;
  maxTokens?: number;
  recencyHalfLifeMs?: number;
  /** Recall setting of the vector index. Higher is slower and finds more. */
  efBase?: number;
  branchId?: number;
}

export interface Hit {
  id: number;
  lsn: number;
  tenantId: number;
  agentId: number;
  score: number;
  text: string | null;
}

export interface QueryResult {
  hits: Hit[];
  /** The hits as text that fits `maxTokens`, ready for a prompt. */
  context: string;
}

export interface Change {
  lsn: number;
  branchId: number;
  op: "put" | "delete" | "branch_fork";
  recordId: number;
  tenantId: number;
  agentId: number;
  sessionId: number;
}

export interface Options {
  /** For example `http://127.0.0.1:7420`. */
  url: string;
  /** An agent key or admin token. */
  token?: string;
  /** Needed with an admin token or an unauthenticated server. An agent key implies it. */
  tenantId?: number;
  agentId?: number;
  /** Act as admin across tenants. Needs an admin token on an authenticated server. */
  adminOverride?: boolean;
  /** Per request, `changes()` excepted. Default 30 000. */
  timeoutMs?: number;
  /** Send the token over plain HTTP to a host other than this machine. */
  allowInsecure?: boolean;
}

export class BloodyDBError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "BloodyDBError";
    this.status = status;
  }
}

type Json = Record<string, unknown>;

const LOOPBACK = new Set(["localhost", "127.0.0.1", "[::1]"]);

function integer(value: number, name: string): number {
  // The server uses 64-bit ids; a JavaScript number is exact only up to 2^53 - 1.
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new RangeError(`${name} must be a non-negative safe integer`);
  }
  return value;
}

function object(value: unknown): Json {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new BloodyDBError(0, "unexpected response from server");
  }
  return value as Json; // checked above
}

function num(from: Json, key: string): number {
  const value = from[key];
  if (typeof value !== "number") {
    throw new BloodyDBError(0, `unexpected response from server: ${key}`);
  }
  return value;
}

function attr(value: AttrValue): Json {
  if (typeof value === "string") return { Str: value };
  if (typeof value === "boolean") return { Bool: value };
  if (!Number.isSafeInteger(value)) throw new RangeError("number attributes must be integers");
  return { Int: value };
}

function wireRecord(record: MemoryRecord): Json {
  return {
    id: integer(record.id, "id"),
    session_id: integer(record.sessionId ?? 0, "sessionId"),
    created_at_ns: (record.createdAt?.getTime() ?? Date.now()) * 1e6,
    expires_at_ns: (record.expiresAt?.getTime() ?? 0) * 1e6,
    importance: record.importance ?? 1,
    text: record.text,
    vector: record.vector,
    attrs: record.attrs?.map(([key, value]) => [integer(key, "attribute key"), attr(value)]),
    edges: record.edges?.map((e) => ({ target_id: e.targetId, kind: e.kind, weight: e.weight })),
  };
}

export class BloodyDB {
  readonly #base: string;
  readonly #headers: Record<string, string>;
  readonly #timeoutMs: number;

  constructor(options: Options) {
    const url = new URL(options.url);
    if (url.protocol !== "http:" && url.protocol !== "https:") {
      throw new TypeError("url must start with http:// or https://");
    }
    if (options.token && url.protocol === "http:" && !LOOPBACK.has(url.hostname) && !options.allowInsecure) {
      throw new TypeError("refusing to send a token over plain HTTP; use https or set allowInsecure");
    }
    this.#base = url.origin + url.pathname.replace(/\/$/, "");
    this.#timeoutMs = options.timeoutMs ?? 30_000;
    this.#headers = {};
    if (options.token) this.#headers["authorization"] = `Bearer ${options.token}`;
    if (options.tenantId !== undefined) this.#headers["x-tenant-id"] = String(integer(options.tenantId, "tenantId"));
    if (options.agentId !== undefined) this.#headers["x-agent-id"] = String(integer(options.agentId, "agentId"));
    if (options.adminOverride) this.#headers["x-admin-override"] = "true";
  }

  async #send(method: string, path: string, body?: Json, signal?: AbortSignal): Promise<Response> {
    const init: RequestInit = {
      method,
      headers: body ? { ...this.#headers, "content-type": "application/json" } : this.#headers,
      redirect: "error",
    };
    if (body) init.body = JSON.stringify(body);
    if (signal) init.signal = signal;
    const response = await fetch(this.#base + path, init);
    if (!response.ok) {
      const text = await response.text();
      let message = text;
      try {
        const error = object(JSON.parse(text))["error"];
        if (typeof error === "string") message = error;
      } catch {
        // Not a JSON error body (a proxy page, say): keep the raw text.
      }
      throw new BloodyDBError(response.status, message);
    }
    return response;
  }

  async #json(method: string, path: string, body?: Json): Promise<Json> {
    const response = await this.#send(method, path, body, AbortSignal.timeout(this.#timeoutMs));
    return object(await response.json());
  }

  async health(): Promise<boolean> {
    return (await this.#json("GET", "/health"))["status"] === "ok";
  }

  /** The server's schema: vector dimension, attributes, protected branches. */
  contract(): Promise<Record<string, unknown>> {
    return this.#json("GET", "/v1/contract");
  }

  /** Inserts or replaces a record. Resolves with its log sequence number. */
  async put(record: MemoryRecord, branchId = 0): Promise<number> {
    const body = { ...wireRecord(record), branch_id: integer(branchId, "branchId") };
    return num(await this.#json("POST", "/v1/records", body), "lsn");
  }

  /** Writes many records with one disk flush. Resolves with the number written. */
  async putBatch(records: MemoryRecord[], branchId = 0): Promise<number> {
    const body = { branch_id: integer(branchId, "branchId"), records: records.map(wireRecord) };
    return num(await this.#json("POST", "/v1/flight/ingest", body), "ingested");
  }

  async delete(id: number, branchId = 0): Promise<number> {
    const path = `/v1/records/${integer(id, "id")}?branch_id=${integer(branchId, "branchId")}`;
    return num(await this.#json("DELETE", path), "lsn");
  }

  async query(query: Query): Promise<QueryResult> {
    const body: Json = {
      branch_id: integer(query.branchId ?? 0, "branchId"),
      text_query: query.text,
      vector_query: query.vector,
      top_k: query.topK,
      max_tokens: query.maxTokens,
      recency_half_life_ns: query.recencyHalfLifeMs === undefined ? undefined : query.recencyHalfLifeMs * 1e6,
      ef_base: query.efBase,
    };
    const result = await this.#json("POST", "/v1/query", body);
    const hits = result["hits"];
    if (!Array.isArray(hits)) throw new BloodyDBError(0, "unexpected response from server: hits");
    return {
      context: typeof result["compact_context"] === "string" ? result["compact_context"] : "",
      hits: hits.map((raw: unknown) => {
        const hit = object(raw);
        return {
          id: num(hit, "id"),
          lsn: num(hit, "lsn"),
          tenantId: num(hit, "tenant_id"),
          agentId: num(hit, "agent_id"),
          score: num(hit, "score"),
          text: typeof hit["text"] === "string" ? hit["text"] : null,
        };
      }),
    };
  }

  /** Forks a branch. Writes to it do not affect the parent. */
  async createBranch(options: { parentBranchId?: number; expiresAt?: Date } = {}): Promise<number> {
    const body = {
      parent_branch_id: integer(options.parentBranchId ?? 0, "parentBranchId"),
      expires_at_ns: (options.expiresAt?.getTime() ?? 0) * 1e6,
    };
    return num(await this.#json("POST", "/v1/branches", body), "branch_id");
  }

  async dropBranch(branchId: number): Promise<void> {
    await this.#json("DELETE", `/v1/branches/${integer(branchId, "branchId")}`);
  }

  async flush(branchId = 0): Promise<void> {
    await this.#json("POST", "/v1/flush", { branch_id: integer(branchId, "branchId") });
  }

  async compact(branchId = 0): Promise<void> {
    await this.#json("POST", "/v1/compact", { branch_id: integer(branchId, "branchId") });
  }

  /**
   * Streams changes after `fromLsn` until `signal` aborts or the server closes. To resume, pass
   * the `lsn` of the last change you handled.
   */
  async *changes(options: { fromLsn?: number; branchId?: number; signal?: AbortSignal } = {}): AsyncGenerator<Change> {
    const query = new URLSearchParams({ from_lsn: String(integer(options.fromLsn ?? 0, "fromLsn")) });
    if (options.branchId !== undefined) query.set("branch_id", String(integer(options.branchId, "branchId")));
    const response = await this.#send("GET", `/v1/cdc/stream?${query}`, undefined, options.signal);
    if (!response.body) return;
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffered = "";
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) return;
        buffered += decoder.decode(value, { stream: true });
        const lines = buffered.split("\n");
        buffered = lines.pop() ?? "";
        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const event = object(JSON.parse(line.slice(6)));
          const op = event["op"];
          if (op !== "put" && op !== "delete" && op !== "branch_fork") continue;
          yield {
            op,
            lsn: num(event, "lsn"),
            branchId: num(event, "branch_id"),
            recordId: num(event, "record_id"),
            tenantId: num(event, "tenant_id"),
            agentId: num(event, "agent_id"),
            sessionId: num(event, "session_id"),
          };
        }
      }
    } finally {
      await reader.cancel().catch(() => {
        // The stream is already closed or aborted; there is nothing left to release.
      });
    }
  }
}
