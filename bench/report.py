"""Markdown tables from `compare.py` results.

    python bench/report.py bench/results/2027-01-02/mac

The directory holds one `<dataset>.json` per dataset, each a `results.json` of `compare.py`.
"""
import json
import statistics
import sys
from pathlib import Path

DATASETS = [("scifact", "SciFact 5k"), ("fiqa", "FiQA 58k"), ("100k", "Clustered 100k"),
            ("uniform", "Uniform 100k")]
ENGINES = [("bloodydb", "BloodyDB Rust"), ("blood", "BloodyDB Blood"),
           ("bloodydb-server", "BloodyDB server"), ("qdrant", "Qdrant"), ("pgvector", "Postgres + pgvector"),
           ("sqlite", "SQLite + sqlite-vec"), ("libsql", "libSQL"), ("duckdb", "DuckDB"),
           ("lancedb", "LanceDB"), ("chroma", "Chroma"), ("milvus", "Milvus Lite")]


def median(values):
    return statistics.median(values) if values else None


def fmt(value):
    if value is None:
        return "-"
    return f"{value:.0f}" if value >= 100 else f"{value:.1f}" if value >= 10 else f"{value:.2f}"


def table(data, cell, head="Engine"):
    """One row per engine, one column per dataset; rows with nothing to say are dropped."""
    names = [(key, title) for key, title in DATASETS if key in data]
    lines = [f"| {head} | " + " | ".join(title for _, title in names) + " |",
             "|---" * (len(names) + 1) + "|"]
    for engine, title in ENGINES:
        cells = [cell(data[key]["engines"].get(engine, {})) for key, _ in names]
        if any(c != "-" for c in cells):
            lines.append(f"| {title} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def at_recall(kind, target):
    """p50 of the engine's fastest setting reaching `target`, or the best recall it reached."""
    def cell(row):
        swept = [v for k, v in row.get("queries", {}).items() if k.startswith(kind + "@")]
        if not swept:
            return "-"
        good = [median(v["p50_ms"]) for v in swept if v["recall"] >= target]
        return fmt(min(good)) if good else f"max {max(v['recall'] for v in swept):.2f}"
    return cell


def query(kind, field):
    def cell(row):
        entry = row.get("queries", {}).get(kind)
        if not entry or field not in entry:  # only the real datasets have relevance judgements
            return "-"
        return fmt(median(entry["p50_ms"])) if field == "p50_ms" else f"{entry[field]:.3f}"
    return cell


def durable(mode):
    return lambda row: fmt(median(row.get("durable_ms", {}).get(mode)))


def concurrent(clients):
    def cell(row):
        runs = [c for c in row.get("concurrent", []) if c["clients"] == clients]
        return f"{runs[0]['qps']:.0f}" if runs else "-"
    return cell


def main(directory):
    data = {p.stem: json.loads(p.read_text()) for p in Path(directory).glob("*.json")}
    errors = [(d, e) for d, r in data.items() for e, row in r["engines"].items() if row.get("errors")]
    if errors:
        sys.exit(f"these runs recorded errors: {errors}")
    sections = [
        ("Vector search, recall 0.95, p50 ms", table(data, at_recall("vector", 0.95))),
        ("Vector search, recall 0.99, p50 ms", table(data, at_recall("vector", 0.99))),
        ("One tenant of 10, recall 0.95, p50 ms", table(data, at_recall("filtered", 0.95))),
        ("One tenant of 10, recall 0.99, p50 ms", table(data, at_recall("filtered", 0.99))),
        ("Text search, p50 ms", table(data, query("text", "p50_ms"))),
        ("Text search, nDCG@10", table(data, query("text", "ndcg"))),
        ("Hybrid search, p50 ms", table(data, query("hybrid", "p50_ms"))),
        ("Hybrid search, nDCG@10", table(data, query("hybrid", "ndcg"))),
        ("One write, flushed before it returns, p50 ms", table(data, durable("full"))),
        ("One write, not flushed, p50 ms", table(data, durable("buffered"))),
        ("One write, engine's default, p50 ms", table(data, durable("default"))),
        ("Bulk load, s", table(data, lambda r: fmt(r.get("load_s")))),
        # a Python client's figure includes its copy of the dataset, and excludes a server it talks to
        ("Peak memory of the loading process, MB (not comparable across all engines)",table(data, lambda r: fmt(r.get("load_rss_mb")))),
        ("Size on disk, MB", table(data, lambda r: fmt(r.get("disk_mb")))),
        ("Cold open and first query, ms", table(data, lambda r: fmt(median(r.get("open_ms"))))),
    ] + [(f"Filtered searches per second through a server, {n} clients", table(data, concurrent(n)))
         for n in (1, 8, 32)]
    for title, body in sections:
        print(f"### {title}\n\n{body}\n")


if __name__ == "__main__":
    main(sys.argv[1])
