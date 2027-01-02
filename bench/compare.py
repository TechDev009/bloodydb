"""BloodyDB against other databases, on identical data and queries.

    python bench/compare.py --data /tmp/bench/data-100k --synthetic 100000 --work /tmp/bench/100k

Method:
- every engine loads the same vectors, texts and tenant column;
- every phase runs in its own process, so open time is cold;
- each set of queries runs once untimed before it is timed;
- query rounds are interleaved across engines in a random order;
- approximate indexes are swept over `ef` and compared at equal recall, against exact search.

Environment: BLOOD_BIN, BLOODYDB_SERVER (the `bloodydb` binary), QDRANT_BIN, PG_BIN (a
directory). An engine whose variable is unset is skipped.
"""
import argparse
import json
import math
import multiprocessing
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from engines import ENGINES, TOP_K

ROOT = Path(__file__).resolve().parent.parent
TENANTS, QUERIES, DURABLE = 10, 500, 300
EFS = [40, 64, 128, 256, 512, 1000]
TARGETS = (0.95, 0.99)
NATIVE = ("bloodydb", "blood")
NEEDS = {"blood": "BLOOD_BIN", "bloodydb-server": "BLOODYDB_SERVER", "qdrant": "QDRANT_BIN", "pgvector": "PG_BIN"}
SERVERS = ("bloodydb-server", "qdrant", "pgvector")


# ---------------------------------------------------------------- data

def write_data(out: Path, vectors, queries, texts, query_texts, tenants, qrels=None):
    """Writes the files both adapters read, with exact nearest neighbours as the truth."""
    out.mkdir(parents=True, exist_ok=True)
    vectors.astype(np.float32).tofile(out / "vectors.f32")
    queries.astype(np.float32).tofile(out / "queries.f32")
    (out / "texts.txt").write_text("\n".join(texts) + "\n")
    (out / "query_texts.txt").write_text("\n".join(query_texts) + "\n")
    (out / "meta.txt").write_text(f"{vectors.shape[1]}\n{tenants}\n")
    tenant_of = np.arange(len(vectors)) % tenants
    top = lambda row: [int(i) for i in np.argsort(-row, kind="stable")[:TOP_K]]
    truth = {"vector": [], "filtered": []}
    for a in range(0, len(queries), 64):
        for q, scores in enumerate(queries[a:a + 64] @ vectors.T, a):
            truth["vector"].append(top(scores))
            truth["filtered"].append(top(np.where(tenant_of == q % tenants, scores, -np.inf)))
    if qrels:
        truth["qrels"] = qrels
    (out / "truth.json").write_text(json.dumps(truth))


def generate(out: Path, n: int, dim: int, uniform: bool, seed: int = 7):
    """Unit vectors and Zipfian text. Vectors are clustered, as embeddings are, or with
    `uniform` have no structure at all, the worst case for every approximate index."""
    if (out / "truth.json").exists():
        return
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
    docs = np.split(words, np.cumsum(lengths)[:-1])
    texts = [" ".join(vocab[d]) for d in docs]
    query_texts = []
    for i in rng.integers(n, size=QUERIES):
        rare = [w for w in docs[i] if w >= 50] or list(docs[i])
        query_texts.append(" ".join(vocab[w] for w in rng.choice(rare, size=min(3, len(rare)), replace=False)))
    write_data(out, vectors, queries, texts, query_texts, TENANTS)


def read_data(path: Path):
    dim, tenants = map(int, (path / "meta.txt").read_text().split())
    vectors = np.fromfile(path / "vectors.f32", np.float32).reshape(-1, dim)
    return SimpleNamespace(
        dim=dim, tenants=tenants, n=len(vectors), vectors=vectors,
        queries=np.fromfile(path / "queries.f32", np.float32).reshape(-1, dim),
        texts=(path / "texts.txt").read_text().splitlines(),
        query_texts=(path / "query_texts.txt").read_text().splitlines())


# ---------------------------------------------------------------- one phase, in its own process

def timed(run, i):
    start = time.perf_counter()
    result = run(i)
    return (time.perf_counter() - start) * 1e6, result


def measure(count, run):
    for i in range(count):  # warm-up
        run(i)
    samples = [timed(run, i) for i in range(count)]
    return {"us": [s[0] for s in samples], "ids": [s[1] for s in samples]}


def child(name, phase, data, db, arg):
    d = read_data(data)
    engine = ENGINES[name](db)
    try:
        if phase == "load":
            start = time.perf_counter()
            extra = engine.load(d) or {}
            return {"load_s": time.perf_counter() - start, **extra}
        if phase == "durable":
            put = engine.writer(d, arg)
            return {"durable_us": [timed(put, i)[0] for i in range(DURABLE)]}

        efs = [int(x) for x in arg.split(",")] if engine.knob else [0]
        count = len(d.query_texts)
        start = time.perf_counter()
        engine.open(d)
        first = engine.filtered if name == "bloodydb-server" else engine.vector
        first(0, efs[0] or 64)
        out = {"open_ms": (time.perf_counter() - start) * 1e3}
        out["filtered_first_us"] = [timed(lambda i: engine.filtered(i, efs[0]), i)[0] for i in range(d.tenants)]
        for kind in engine.kinds:
            if kind in ("vector", "filtered"):
                for ef in efs:
                    out[f"{kind}@{ef}"] = measure(count, lambda i: getattr(engine, kind)(i, ef))
            else:
                out[kind] = measure(count, getattr(engine, kind))
        return out
    finally:
        engine.close()


# ---------------------------------------------------------------- driver

def run_phase(engine, phase, data, db, arg):
    """Runs one phase in a child process; returns its JSON plus peak memory in MB."""
    if engine in NATIVE:
        head = ([str(ROOT / "target/release/examples/compare")] if engine == "bloodydb"
                else [os.environ["BLOOD_BIN"], "compare"])
        name = "durable-buffered" if phase == "durable" and arg == "buffered" else phase
        cmd = [*head, name, str(data), str(db), *([arg] if phase == "query" else [])]
    else:
        cmd = [sys.executable, __file__, "--child", engine, phase, str(data), str(db), arg]
    limit = int(os.environ.get("BENCH_TIMEOUT", "3600"))
    mac = sys.platform == "darwin"  # BSD `time` reports bytes, GNU `time` kilobytes
    done = subprocess.run(["/usr/bin/time", "-l" if mac else "-v", *cmd],
                          capture_output=True, text=True, timeout=limit)
    if done.returncode:
        # drop the report `time` appends
        error = done.stderr.split(" real " if mac else "Command being timed:")[0].strip()[-1500:]
        raise RuntimeError(f"{engine} {phase}: {error}")
    result = json.loads(done.stdout.strip().splitlines()[-1])
    for line in done.stderr.splitlines():
        if "maximum resident set size" in line:
            result["rss_mb"] = int(line.split()[0]) / 1e6
        elif "Maximum resident set size (kbytes)" in line:
            result["rss_mb"] = int(line.split()[-1]) * 1024 / 1e6
    return result


def modes(engine):
    return ("full", "buffered") if engine in NATIVE else ENGINES[engine].modes


def recall(found, truth):
    return statistics.mean(len(set(f) & set(t)) / len(t) for f, t in zip(found, truth))


def ndcg(found, qrels):
    dcg = lambda grades: sum((2 ** g - 1) / math.log2(r + 2) for r, g in enumerate(grades))
    out = []
    for ids, relevant in zip(found, qrels):
        rel = {int(k): v for k, v in relevant.items()}
        out.append(dcg(rel.get(i, 0) for i in ids[:TOP_K]) / dcg(sorted(rel.values(), reverse=True)[:TOP_K]))
    return statistics.mean(out)


def percentile(samples, p):
    xs = sorted(samples)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def absorb(row, result, truth):
    """Adds one query round to an engine's row."""
    row.setdefault("open_ms", []).append(result["open_ms"])
    row.setdefault("filtered_first_ms", []).append(statistics.median(result["filtered_first_us"]) / 1e3)
    row["query_rss_mb"] = result.get("rss_mb")
    for key, value in result.items():
        if not isinstance(value, dict):
            continue
        kind = key.split("@")[0]
        entry = row.setdefault("queries", {}).setdefault(key, {"p50_ms": [], "p99_ms": []})
        entry["p50_ms"].append(statistics.median(value["us"]) / 1e3)
        entry["p99_ms"].append(percentile(value["us"], 0.99) / 1e3)
        entry["empty"] = sum(not x for x in value["ids"])
        entry["short"] = sum(len(x) < TOP_K for x in value["ids"])
        if kind in truth:
            entry["recall"] = recall(value["ids"], truth[kind])
        if "qrels" in truth and kind != "filtered":
            entry["ndcg"] = ndcg(value["ids"], truth["qrels"])


def chosen_efs(row):
    """The smallest `ef` reaching each recall target, for each kind of vector query."""
    picks = set()
    for kind in ("vector", "filtered"):
        swept = sorted((int(k.split("@")[1]), v["recall"]) for k, v in row["queries"].items()
                       if k.startswith(kind + "@"))
        for target in TARGETS:
            good = [ef for ef, r in swept if r >= target]
            if swept:
                picks.add(good[0] if good else swept[-1][0])
    return sorted(picks) or [64]


def flush_floor(work: Path):
    """What one 4 KiB append costs with each kind of flush on this disk, in milliseconds."""
    import fcntl
    flushes = {"fsync": os.fsync}
    if hasattr(fcntl, "F_FULLFSYNC"):
        flushes["F_FULLFSYNC"] = lambda fd: fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
    out = {}
    for name, flush in flushes.items():
        path = work / "floor"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        samples = []
        for _ in range(200):
            start = time.perf_counter()
            os.write(fd, b"x" * 4096)
            flush(fd)
            samples.append((time.perf_counter() - start) * 1e3)
        os.close(fd)
        path.unlink()
        # A write acknowledged faster than the fastest flush cannot have waited for one.
        out[name] = {"median": statistics.median(samples), "min": min(samples)}
    return out


# ---------------------------------------------------------------- concurrent load on the servers

def worker(name, db, data, port, ef, count, offset, ready, out):
    d = read_data(data)
    engine = ENGINES[name](db)
    engine.d = d
    if name == "bloodydb-server":
        engine.port = port
    elif name == "qdrant":
        from qdrant_client import QdrantClient
        engine.client = QdrantClient(host="127.0.0.1", port=port[0], grpc_port=port[1], prefer_grpc=True)
    else:
        engine.port, engine.ef = port, None
        engine.con = engine.connect()
        engine.con.execute("SET hnsw.iterative_scan = relaxed_order")
    total = len(d.query_texts)
    engine.filtered(offset % total, ef)
    ready.wait()
    start = time.time()
    us = [timed(lambda i: engine.filtered(i, ef), (offset + k) % total)[0] for k in range(count)]
    out.put((start, time.time(), us))


def concurrent(name, data, db, ef, clients, total):
    d = read_data(data)
    engine = ENGINES[name](db)
    engine.open(d)
    try:
        if name == "qdrant":
            port = (engine.port, engine.client._client._grpc_port)
        else:
            port = engine.port
        ctx = multiprocessing.get_context("spawn")
        ready, out = ctx.Barrier(clients), ctx.Queue()
        procs = [ctx.Process(target=worker, args=(name, db, data, port, ef, total // clients,
                                                  k * 37, ready, out)) for k in range(clients)]
        for p in procs:
            p.start()
        results = [out.get(timeout=1200) for _ in procs]
        for p in procs:
            p.join()
    finally:
        engine.close()
    seconds = max(r[1] for r in results) - min(r[0] for r in results)
    us = [x for r in results for x in r[2]]
    return {"clients": clients, "ef": ef, "qps": len(us) / seconds,
            "p50_ms": statistics.median(us) / 1e3, "p99_ms": percentile(us, 0.99) / 1e3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--synthetic", type=int, help="generate this many records into --data first")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--uniform", action="store_true", help="unstructured vectors instead of clustered")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--engines", default="bloodydb,blood,bloodydb-server,sqlite,libsql,duckdb,"
                                         "pgvector,lancedb,chroma,qdrant,milvus")
    ap.add_argument("--phases", default="load,query,durable,concurrent")
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args()
    if args.synthetic:
        generate(args.data, args.synthetic, args.dim, args.uniform)
    truth = json.loads((args.data / "truth.json").read_text())
    args.work.mkdir(parents=True, exist_ok=True)
    out_path = args.work / "results.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {"engines": {}}
    results["machine"] = {"platform": platform.platform(), "load_start": os.getloadavg()}
    results["flush_floor_ms"] = flush_floor(args.work)
    save = lambda: out_path.write_text(json.dumps(results, indent=1))

    engines = []
    for engine in args.engines.split(","):
        if engine in NEEDS and NEEDS[engine] not in os.environ:
            print(f"{engine} skipped: set {NEEDS[engine]}", file=sys.stderr)
        else:
            engines.append(engine)
    phases = args.phases.split(",")
    failed = set()

    def attempt(engine, what, run):
        print(f"[{time.strftime('%H:%M:%S')}] {engine} {what} load={os.getloadavg()[0]:.1f}", flush=True)
        try:
            run()
        except Exception as error:  # record the failure, keep measuring the others
            failed.add(engine)
            results["engines"][engine].setdefault("errors", []).append(f"{what}: {str(error)[-900:]}")
            print(f"{engine} {what}: {str(error)[-900:]}", file=sys.stderr, flush=True)
        save()

    for engine in engines:
        row = results["engines"].setdefault(engine, {})
        db = args.work / f"db-{engine}"

        def load(engine=engine, row=row, db=db):
            shutil.rmtree(db, ignore_errors=True)
            db.mkdir(parents=True)
            r = run_phase(engine, "load", args.data, db, "")
            row.update(load_s=r["load_s"], load_rss_mb=r.get("rss_mb"))
            if "indexed_vectors" in r:
                row["indexed_vectors"] = r["indexed_vectors"]
            # allocated blocks, so preallocated sparse files do not count
            row["disk_mb"] = sum(f.stat().st_blocks * 512 for f in db.rglob("*") if f.is_file()) / 1e6

        if "load" in phases:
            attempt(engine, "load", load)

    if "query" in phases:
        picks = {}
        for number in range(args.rounds):
            order = [e for e in engines if e not in failed]
            random.shuffle(order)
            for engine in order:
                row = results["engines"][engine]
                if number == 0:
                    row.pop("queries", None)
                    row.pop("open_ms", None)
                    row.pop("filtered_first_ms", None)

                def query(engine=engine, row=row, number=number):
                    efs = EFS if number == 0 else picks[engine]
                    arg = ",".join(map(str, efs))
                    absorb(row, run_phase(engine, "query", args.data, args.work / f"db-{engine}", arg), truth)
                    if number == 0:
                        picks[engine] = chosen_efs(row)

                attempt(engine, f"query round {number + 1}", query)

    if "durable" in phases:
        for number in range(3):
            order = [e for e in engines if e not in failed]
            random.shuffle(order)
            for engine in order:
                for mode in modes(engine):
                    def durable(engine=engine, mode=mode):
                        scratch = args.work / f"durable-{engine}"
                        shutil.rmtree(scratch, ignore_errors=True)
                        scratch.mkdir(parents=True)
                        us = run_phase(engine, "durable", args.data, scratch, mode)["durable_us"]
                        store = results["engines"][engine].setdefault("durable_ms", {}).setdefault(mode, [])
                        store.append(statistics.median(us) / 1e3)
                        shutil.rmtree(scratch, ignore_errors=True)

                    attempt(engine, f"durable {mode} {number + 1}", durable)

    if "concurrent" in phases:
        for engine in [e for e in engines if e in SERVERS and e not in failed]:
            row = results["engines"][engine]
            row["concurrent"] = []
            good = sorted((int(k.split("@")[1]), v["recall"]) for k, v in row["queries"].items()
                          if k.startswith("filtered@"))
            ef = next((ef for ef, r in good if r >= TARGETS[0]), good[-1][0])
            for clients in (1, 8, 32):
                def load_test(engine=engine, clients=clients, ef=ef, row=row):
                    row["concurrent"].append(concurrent(
                        engine, args.data, args.work / f"db-{engine}", ef, clients, 3200))
                    time.sleep(15)  # let closed connections release their ports

                attempt(engine, f"concurrent x{clients}", load_test)

    results["machine"]["load_end"] = os.getloadavg()
    save()
    print("DONE")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        _, _, engine, phase, data, db, arg = sys.argv
        print(json.dumps(child(engine, phase, Path(data), Path(db), arg)))
    else:
        main()
