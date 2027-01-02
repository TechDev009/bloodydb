"""Turns a BEIR dataset into a data directory for `compare.py`, embedding it with a local Ollama.

    python bench/prepare_real.py fiqa --out /tmp/bench/data-fiqa

The parquet and qrels files are downloaded from Hugging Face unless already in `--cache`.
"""
import argparse
import csv
import json
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from compare import TENANTS, write_data

MODEL = "nomic-embed-text"


def fetch(cache: Path, name: str, url: str) -> Path:
    path = cache / name
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def embed(texts, prefix):
    out = []
    for a in range(0, len(texts), 64):
        body = {"model": MODEL, "input": [prefix + t for t in texts[a:a + 64]], "truncate": True}
        request = urllib.request.Request("http://127.0.0.1:11434/api/embed", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as response:
            out += json.load(response)["embeddings"]
        if a % 6400 == 0:
            print(f"embedded {a}/{len(texts)}", flush=True)
    x = np.asarray(out, np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["scifact", "fiqa"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("/tmp/beir"))
    args = ap.parse_args()
    name = args.dataset
    base = "https://huggingface.co/datasets/BeIR"
    part = "resolve/main"
    corpus = pq.read_table(fetch(args.cache, f"{name}-corpus.parquet",
                                 f"{base}/{name}/{part}/corpus/corpus-00000-of-00001.parquet")).to_pylist()
    queries = pq.read_table(fetch(args.cache, f"{name}-queries.parquet",
                                  f"{base}/{name}/{part}/queries/queries-00000-of-00001.parquet")).to_pylist()
    qrels_path = fetch(args.cache, f"{name}-test.tsv", f"{base}/{name}-qrels/{part}/test.tsv")

    one_line = lambda s: " ".join(s.split())
    texts = [one_line(f"{r.get('title') or ''} {r['text']}") for r in corpus]
    row_of = {str(r["_id"]): i for i, r in enumerate(corpus)}
    relevant = {}
    with open(qrels_path) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if int(row["score"]) > 0 and row["corpus-id"] in row_of:
                relevant.setdefault(row["query-id"], {})[row_of[row["corpus-id"]]] = int(row["score"])
    query_text = {str(q["_id"]): one_line(q["text"]) for q in queries}
    ids = [q for q in relevant if q in query_text]
    query_texts = [query_text[q] for q in ids]

    write_data(args.out, embed(texts, "search_document: "), embed(query_texts, "search_query: "),
               texts, query_texts, TENANTS, [relevant[q] for q in ids])
    print(f"{name}: {len(texts)} documents, {len(ids)} queries")


if __name__ == "__main__":
    main()
