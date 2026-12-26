"""BloodyDB against other databases, on identical data and queries.

    python bench/compare.py --n 10000 --dim 384 --work /tmp/bench [--engines a,b]

Every engine runs each phase in its own process, so open time is cold and peak memory is its own.
Recall is measured against exact inner-product search computed with numpy.
"""
import argparse
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TOP_K, TENANTS, QUERIES, BATCH, DURABLE = 10, 10, 200, 1000, 300


# ---------------------------------------------------------------- data

def generate(out: Path, n: int, dim: int, uniform: bool, seed: int = 7):
    """Unit vectors and Zipfian text. Vectors are clustered, as embeddings are, or with
    `uniform` have no structure at all, the worst case for every approximate index."""
    if (out / "truth.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    unit = lambda x: (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    centers = unit(rng.standard_normal((max(n // 200, 20), dim)))
    if uniform:
        pick = lambda count: unit(rng.standard_normal((count, dim)))
    else:
        pick = lambda count: unit(centers[rng.integers(len(centers), size=count)]
                                  + rng.standard_normal((count, dim)) * (0.7 / dim ** 0.5))
    vectors, queries = pick(n), pick(QUERIES)

    vocab = np.array([f"w{i}" for i in range(20000)])
    weights = 1.0 / np.arange(1, len(vocab) + 1)
    weights /= weights.sum()
    lengths = rng.integers(15, 40, size=n)
    words = rng.choice(len(vocab), size=int(lengths.sum()), p=weights)
    bounds = np.cumsum(lengths)[:-1]
    docs = np.split(words, bounds)
    texts = [" ".join(vocab[d]) for d in docs]
    query_texts = []
    for i in rng.integers(n, size=QUERIES):
        rare = [w for w in docs[i] if w >= 50] or list(docs[i])
        query_texts.append(" ".join(vocab[w] for w in rng.choice(rare, size=min(3, len(rare)), replace=False)))

    vectors.tofile(out / "vectors.f32")
    queries.tofile(out / "queries.f32")
    (out / "texts.txt").write_text("\n".join(texts) + "\n")
    (out / "query_texts.txt").write_text("\n".join(query_texts) + "\n")
    (out / "meta.txt").write_text(f"{dim}\n{TENANTS}\n")

    scores = queries @ vectors.T
    top = lambda row: [int(i) for i in np.argsort(-row, kind="stable")[:TOP_K]]
    truth = {"vector": [top(s) for s in scores], "filtered": []}
    tenant_of = np.arange(n) % TENANTS
    for q, s in enumerate(scores):
        truth["filtered"].append(top(np.where(tenant_of == q % TENANTS, s, -np.inf)))
    (out / "truth.json").write_text(json.dumps(truth))


def read_data(path: Path):
    dim = int((path / "meta.txt").read_text().split()[0])
    return (dim,
            np.fromfile(path / "vectors.f32", np.float32).reshape(-1, dim),
            np.fromfile(path / "queries.f32", np.float32).reshape(-1, dim),
            (path / "texts.txt").read_text().splitlines(),
            (path / "query_texts.txt").read_text().splitlines())


def measure(count, run):
    us, ids = [], []
    for i in range(count):
        start = time.perf_counter()
        result = run(i)
        us.append((time.perf_counter() - start) * 1e6)
        ids.append(result)
    return {"us": us, "ids": ids}


# ---------------------------------------------------------------- SQLite + FTS5 + sqlite-vec

def sqlite_open(db: Path, durable: bool):
    import sqlite3
    import sqlite_vec
    con = sqlite3.connect(db / "s.db", isolation_level=None)
    con.enable_load_extension(True)
    sqlite_vec.load(con)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute(f"PRAGMA synchronous={'FULL' if durable else 'NORMAL'}")
    if durable:  # macOS: a plain fsync does not flush the drive cache
        con.execute("PRAGMA fullfsync=ON")
        con.execute("PRAGMA checkpoint_fullfsync=ON")
    return con


def sqlite_insert(con, ids, vectors, texts):
    con.execute("BEGIN")
    for i in ids:
        con.execute("INSERT INTO v(rowid, embedding, tenant) VALUES (?,?,?)", (i, vectors[i].tobytes(), i % TENANTS))
        con.execute("INSERT INTO f(rowid, text) VALUES (?,?)", (i, texts[i]))
    con.execute("COMMIT")


def sqlite_schema(con, dim):
    con.execute(f"CREATE VIRTUAL TABLE v USING vec0(embedding float[{dim}], tenant integer)")
    con.execute("CREATE VIRTUAL TABLE f USING fts5(text)")


def engine_sqlite(phase, data, db):
    dim, vectors, queries, texts, qtexts = read_data(data)
    if phase == "load":
        con = sqlite_open(db, False)
        sqlite_schema(con, dim)
        start = time.perf_counter()
        for a in range(0, len(texts), BATCH):
            sqlite_insert(con, range(a, min(a + BATCH, len(texts))), vectors, texts)
        return {"load_s": time.perf_counter() - start}
    if phase == "durable":
        con = sqlite_open(db, True)
        sqlite_schema(con, dim)
        return {"durable_us": measure(DURABLE, lambda i: sqlite_insert(con, [i], vectors, texts))["us"]}

    start = time.perf_counter()
    con = sqlite_open(db, False)
    knn = "SELECT rowid FROM v WHERE embedding MATCH ? AND k=? "
    vec = lambda i, k=TOP_K: [r[0] for r in con.execute(knn + "ORDER BY distance", (queries[i].tobytes(), k))]
    vec(0)
    open_ms = (time.perf_counter() - start) * 1e3
    match = lambda i, k=TOP_K: [r[0] for r in con.execute(
        "SELECT rowid FROM f WHERE f MATCH ? ORDER BY bm25(f) LIMIT ?", (" OR ".join(qtexts[i].split()), k))]

    def hybrid(i):
        score = {}
        for ranked in (vec(i, TOP_K * 4), match(i, TOP_K * 4)):
            for rank, rowid in enumerate(ranked, 1):
                score[rowid] = score.get(rowid, 0) + 1 / (60 + rank)
        return sorted(score, key=score.get, reverse=True)[:TOP_K]

    return {"open_ms": open_ms,
            "vector": measure(QUERIES, vec),
            "filtered": measure(QUERIES, lambda i: [r[0] for r in con.execute(
                knn + "AND tenant=? ORDER BY distance", (queries[i].tobytes(), TOP_K, i % TENANTS))]),
            "text": measure(QUERIES, match),
            "hybrid": measure(QUERIES, hybrid)}


# ---------------------------------------------------------------- LanceDB

def engine_lancedb(phase, data, db):
    import lancedb
    import pyarrow as pa
    from lancedb.rerankers import RRFReranker
    dim, vectors, queries, texts, qtexts = read_data(data)

    def batch(ids):
        return pa.table({"id": pa.array(ids), "tenant": pa.array([i % TENANTS for i in ids]),
                         "text": pa.array([texts[i] for i in ids]),
                         "vector": pa.FixedSizeListArray.from_arrays(pa.array(vectors[ids].ravel()), dim)})

    con = lancedb.connect(db)
    if phase == "load":
        start = time.perf_counter()
        table = con.create_table("t", batch(list(range(min(BATCH, len(texts))))))
        for a in range(BATCH, len(texts), BATCH):
            table.add(batch(list(range(a, min(a + BATCH, len(texts))))))
        table.optimize()
        table.create_index(metric="dot", index_type="IVF_HNSW_SQ", vector_column_name="vector")
        table.create_fts_index("text")
        table.create_scalar_index("tenant")
        return {"load_s": time.perf_counter() - start}
    if phase == "durable":
        table = con.create_table("t", batch([0]))
        return {"durable_us": measure(DURABLE, lambda i: table.add(batch([i])))["us"]}

    start = time.perf_counter()
    table = con.open_table("t")
    base = lambda i: table.search(queries[i]).distance_type("dot").nprobes(20).ef(100).refine_factor(4)
    ids = lambda q: q.limit(TOP_K).select(["id"]).to_arrow()["id"].to_pylist()
    ids(base(0))
    open_ms = (time.perf_counter() - start) * 1e3
    rrf = RRFReranker()
    return {"open_ms": open_ms,
            "vector": measure(QUERIES, lambda i: ids(base(i))),
            "filtered": measure(QUERIES, lambda i: ids(base(i).where(f"tenant = {i % TENANTS}", prefilter=True))),
            "text": measure(QUERIES, lambda i: ids(table.search(qtexts[i], query_type="fts"))),
            "hybrid": measure(QUERIES, lambda i: table.search(query_type="hybrid").vector(queries[i]).text(qtexts[i])
                              .distance_type("dot").rerank(rrf).limit(TOP_K).to_arrow()["id"].to_pylist()[:TOP_K])}


# ---------------------------------------------------------------- Chroma

def engine_chroma(phase, data, db):
    import chromadb
    from chromadb.config import Settings
    dim, vectors, queries, texts, qtexts = read_data(data)
    client = chromadb.PersistentClient(path=str(db), settings=Settings(anonymized_telemetry=False))

    def add(col, ids):
        col.add(ids=[str(i) for i in ids], embeddings=vectors[ids], documents=[texts[i] for i in ids],
                metadatas=[{"tenant": i % TENANTS} for i in ids])

    if phase in ("load", "durable"):
        col = client.create_collection("bench", configuration={"hnsw": {"space": "ip", "ef_search": 100}},
                                       embedding_function=None)
        if phase == "durable":
            return {"durable_us": measure(DURABLE, lambda i: add(col, [i]))["us"]}
        start = time.perf_counter()
        for a in range(0, len(texts), BATCH):
            add(col, list(range(a, min(a + BATCH, len(texts)))))
        return {"load_s": time.perf_counter() - start}

    start = time.perf_counter()
    col = client.get_collection("bench", embedding_function=None)
    run = lambda i, where=None: [int(x) for x in col.query(query_embeddings=queries[i:i + 1], n_results=TOP_K,
                                                           where=where, include=[])["ids"][0]]
    run(0)
    open_ms = (time.perf_counter() - start) * 1e3
    return {"open_ms": open_ms,
            "vector": measure(QUERIES, run),
            "filtered": measure(QUERIES, lambda i: run(i, {"tenant": i % TENANTS}))}


# ---------------------------------------------------------------- Qdrant server

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def engine_qdrant(phase, data, db):
    from qdrant_client import QdrantClient, models
    dim, vectors, queries, texts, qtexts = read_data(data)
    http, grpc = free_port(), free_port()
    env = {**os.environ, "QDRANT__SERVICE__HOST": "127.0.0.1", "QDRANT__SERVICE__HTTP_PORT": str(http),
           "QDRANT__SERVICE__GRPC_PORT": str(grpc), "QDRANT__STORAGE__STORAGE_PATH": str(db / "storage"),
           "QDRANT__STORAGE__SNAPSHOTS_PATH": str(db / "snapshots"), "QDRANT__TELEMETRY_DISABLED": "true"}
    start = time.perf_counter()
    server = subprocess.Popen([os.environ["QDRANT_BIN"]], env=env, cwd=db,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        client = QdrantClient(host="127.0.0.1", port=http, grpc_port=grpc, prefer_grpc=True, timeout=120)
        for _ in range(600):
            try:
                client.get_collections()
                break
            except Exception:
                time.sleep(0.05)

        def points(ids):
            return models.Batch(ids=ids, vectors=vectors[ids].tolist(),
                                payloads=[{"tenant": i % TENANTS, "text": texts[i]} for i in ids])

        def create(name):
            client.create_collection(name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.DOT))
            client.create_payload_index(name, "tenant", models.PayloadSchemaType.INTEGER)

        if phase == "durable":
            create("d")
            return {"durable_us": measure(DURABLE, lambda i: client.upsert("d", points([i]), wait=True))["us"]}
        if phase == "load":
            create("t")
            begin = time.perf_counter()
            for a in range(0, len(texts), BATCH):
                client.upsert("t", points(list(range(a, min(a + BATCH, len(texts))))), wait=True)
            while client.get_collection("t").status != models.CollectionStatus.GREEN:
                time.sleep(0.2)
            return {"load_s": time.perf_counter() - begin,
                    "indexed": client.get_collection("t").indexed_vectors_count}

        def run(i, tenant=None):
            flt = None if tenant is None else models.Filter(must=[models.FieldCondition(
                key="tenant", match=models.MatchValue(value=tenant))])
            res = client.query_points("t", query=queries[i].tolist(), query_filter=flt, limit=TOP_K,
                                      search_params=models.SearchParams(hnsw_ef=100), with_payload=False)
            return [p.id for p in res.points]

        run(0)
        open_ms = (time.perf_counter() - start) * 1e3
        return {"open_ms": open_ms,
                "vector": measure(QUERIES, run),
                "filtered": measure(QUERIES, lambda i: run(i, i % TENANTS))}
    finally:
        server.terminate()
        server.wait(timeout=60)


# ---------------------------------------------------------------- driver

PYTHON_ENGINES = {"sqlite": engine_sqlite, "lancedb": engine_lancedb,
                  "chroma": engine_chroma, "qdrant": engine_qdrant}


def run_phase(engine, phase, data, db):
    """Runs one phase in a child process; returns its JSON plus peak memory in MB."""
    if engine == "bloodydb":
        cmd = [str(ROOT / "target/release/examples/compare"), phase, str(data), str(db)]
    elif engine == "blood":
        cmd = [os.environ["BLOOD_BIN"], "compare", phase, str(data), str(db)]
    else:
        cmd = [sys.executable, __file__, "--child", engine, phase, str(data), str(db)]
    done = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, timeout=3600)
    if done.returncode:
        error = done.stderr.split(" real ")[0].strip()[-1500:]  # drop the `time -l` report
        raise RuntimeError(f"{engine} {phase}: {error}")
    result = json.loads(done.stdout.strip().splitlines()[-1])
    for line in done.stderr.splitlines():
        if "maximum resident set size" in line:
            result["rss_mb"] = int(line.split()[0]) / 1e6
    return result


def summary(samples):
    xs = sorted(samples)
    at = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]
    return {"p50_us": statistics.median(xs), "p95_us": at(0.95), "p99_us": at(0.99)}


def recall(found, truth):
    return sum(len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)) / len(truth)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--uniform", action="store_true", help="unstructured vectors instead of clustered")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--engines", default="bloodydb,blood,sqlite,lancedb,chroma,qdrant")
    ap.add_argument("--phases", default="load,query,durable")
    args = ap.parse_args()
    tag = f"{args.n}-{args.dim}" + ("-uniform" if args.uniform else "")
    data = args.work / f"data-{tag}"
    generate(data, args.n, args.dim, args.uniform)
    truth = json.loads((data / "truth.json").read_text())
    out_path = args.work / f"results-{tag}.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    for engine in args.engines.split(","):
        if engine == "blood" and "BLOOD_BIN" not in os.environ:
            print("blood skipped: set BLOOD_BIN", file=sys.stderr)
            continue
        if engine == "qdrant" and "QDRANT_BIN" not in os.environ:
            print("qdrant skipped: set QDRANT_BIN", file=sys.stderr)
            continue
        db = args.work / f"db-{engine}-{tag}"
        row = results.setdefault(engine, {})
        row.pop("error", None)
        try:
            if "load" in args.phases:
                shutil.rmtree(db, ignore_errors=True)
                db.mkdir(parents=True)
                r = run_phase(engine, "load", data, db)
                row["load_s"], row["load_rss_mb"] = r["load_s"], r.get("rss_mb")
                if "indexed" in r:
                    row["indexed_vectors"] = r["indexed"]
                # allocated blocks, so preallocated sparse files do not count
                row["disk_mb"] = sum(f.stat().st_blocks * 512 for f in db.rglob("*") if f.is_file()) / 1e6
            if "query" in args.phases:
                rounds = [run_phase(engine, "query", data, db) for _ in range(3)]
                row["open_ms"] = statistics.median(r["open_ms"] for r in rounds)
                row["query_rss_mb"] = rounds[-1].get("rss_mb")
                for kind in ("vector", "filtered", "text", "hybrid"):
                    if kind not in rounds[0]:
                        continue
                    stats = [summary(r[kind]["us"]) for r in rounds]
                    row[kind] = {k: statistics.median(s[k] for s in stats) for k in stats[0]}
                    if kind in truth:
                        row[kind]["recall"] = recall(rounds[-1][kind]["ids"], truth[kind])
                    row[kind]["empty"] = sum(not x for x in rounds[-1][kind]["ids"])
            if "durable" in args.phases:
                scratch = args.work / f"durable-{engine}"
                shutil.rmtree(scratch, ignore_errors=True)
                scratch.mkdir(parents=True)
                row["durable"] = summary(run_phase(engine, "durable", data, scratch)["durable_us"])
        except Exception as error:  # record the failure, keep measuring the others
            row["error"] = str(error)[-600:]
            print(f"{engine}: {row['error']}", file=sys.stderr)
        out_path.write_text(json.dumps(results, indent=1))
        print(engine, json.dumps(row), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        _, _, engine, phase, data, db = sys.argv
        print(json.dumps(PYTHON_ENGINES[engine](phase, Path(data), Path(db))))
    else:
        main()
