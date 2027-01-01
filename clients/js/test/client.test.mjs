// Runs the built client against a real server. Set BLOODYDB_BIN to the server binary.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, test } from "node:test";

import { BloodyDB, BloodyDBError } from "../dist/index.js";

const bin = process.env.BLOODYDB_BIN;
const skip = bin ? false : "BLOODYDB_BIN is not set";
let server;
let dir;
let url;

async function start() {
  server = spawn(bin, ["serve", "--addr", "127.0.0.1:0", "--data-dir", dir, "--dim", "4"], {
    env: { BLOODYDB_ADMIN_TOKEN: "test-admin", BLOODYDB_KEYS: "test-one=1,test-two=2" },
  });
  url = await new Promise((resolve, reject) => {
    server.once("exit", (code) => reject(new Error(`server exited with ${code}`)));
    server.stdout.on("data", (chunk) => {
      const match = /listening on (http:\/\/[^ ]+)/.exec(String(chunk));
      if (match) resolve(match[1]);
    });
  });
}

async function stop() {
  const exited = new Promise((resolve) => server.once("exit", resolve));
  server.kill();
  await exited;
}

const client = (token) => new BloodyDB({ url, token });

before(async () => {
  if (skip) return;
  dir = await mkdtemp(join(tmpdir(), "bloodydb-client-"));
  await start();
});

after(async () => {
  if (skip) return;
  await stop();
  await rm(dir, { recursive: true, force: true });
});

test("writes, queries and deletes", { skip }, async () => {
  const db = client("test-one");
  assert.equal(await db.health(), true);
  assert.equal((await db.contract()).vector_dim, 4);

  await db.put({ id: 1, text: "retry with backoff", vector: [1, 0, 0, 0], attrs: [[1, "note"]] });
  assert.equal(await db.putBatch([{ id: 2, text: "backoff again", expiresAt: new Date(Date.now() + 60_000) }]), 1);

  const found = await db.query({ text: "backoff", vector: [1, 0, 0, 0], maxTokens: 128 });
  assert.deepEqual(found.hits.map((hit) => hit.id).sort(), [1, 2]);
  assert.match(found.context, /backoff/);
  assert.deepEqual((await client("test-two").query({ text: "backoff" })).hits, []);

  await db.delete(2);
  assert.deepEqual((await db.query({ text: "again" })).hits, []);
});

test("streams changes", { skip }, async () => {
  const stopStream = new AbortController();
  for await (const change of client("test-one").changes({ signal: stopStream.signal })) {
    assert.equal(change.recordId, 1);
    assert.equal(change.op, "put");
    break;
  }
  stopStream.abort();
});

test("keeps branch ownership across a restart", { skip }, async () => {
  const branch = await client("test-one").createBranch();
  await stop();
  await start();
  await assert.rejects(client("test-two").dropBranch(branch), (error) => {
    return error instanceof BloodyDBError && error.status === 403;
  });
  await client("test-one").dropBranch(branch);
});

test("rejects bad tokens and unsafe input", { skip }, async () => {
  await assert.rejects(client("wrong").contract(), { status: 401 });
  await assert.rejects(client("test-one").put({ id: 2 ** 53 }), RangeError);
  assert.throws(() => new BloodyDB({ url: "http://db.example.com", token: "x" }), TypeError);
});
