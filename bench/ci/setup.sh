#!/usr/bin/env bash
# Installs and builds every engine compare.py runs, on an Ubuntu x86_64 GitHub runner, and
# exports their paths to later steps.
set -euo pipefail

BLOOD_VERSION=0.0.23
QDRANT_VERSION=1.21.0
QDRANT_SHA256=3d31e85e54cf6e461680dafdbe7d45ac6e16635ba6e7fa721e1b65c707d03e69

# The indexes of one dataset do not fit beside the preinstalled SDKs.
sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc

sudo apt-get update -qq
sudo apt-get install -y -qq time postgresql-common
sudo /usr/share/postgresql-common/pgdg/apt.postgresql.org.sh -y
sudo apt-get install -y -qq postgresql-18 postgresql-18-pgvector

pip install -q numpy==2.6.0 pyarrow==27.0.0 lancedb==0.42.1 chromadb==1.5.9 sqlite-vec==0.1.9 \
    qdrant-client==1.21.0 duckdb==2.0.1 psycopg==3.3.11 psycopg-binary==3.3.11 libsql==0.1.11 \
    pymilvus==3.0.7 milvus-lite==3.2.2
# The adapter only LOADs them, so a fresh machine has to fetch them first.
python -c 'import duckdb; con = duckdb.connect(); con.execute("INSTALL vss"); con.execute("INSTALL fts")'

dl="$RUNNER_TEMP/dl"
mkdir -p "$dl/qdrant" "$dl/blood" "$dl/blood-bin"

# the musl build: the gnu one needs a newer glibc than this runner has
qdrant=qdrant-x86_64-unknown-linux-musl.tar.gz
gh release download "v$QDRANT_VERSION" --repo qdrant/qdrant -p "$qdrant" -D "$dl/qdrant"
echo "$QDRANT_SHA256  $dl/qdrant/$qdrant" | sha256sum -c
tar -xzf "$dl/qdrant/$qdrant" -C "$dl/qdrant"

blood="blood-$BLOOD_VERSION-linux-x86_64.tar.gz"
gh release download "v$BLOOD_VERSION" --repo anomalyco/blood -p "$blood" -p SHA256SUMS.txt -D "$dl/blood"
(cd "$dl/blood" && sha256sum -c --ignore-missing SHA256SUMS.txt)
tar -xzf "$dl/blood/$blood" -C "$dl/blood-bin"
blood_bin="$(find "$dl/blood-bin" -type f -name blood | head -n1)"

cargo build --release --locked -p bloodydb
cargo build --release --locked -p bloodydb-query --example compare
(cd blood && "$blood_bin" pkg fetch && "$blood_bin" build --release -o "$dl/bloodydb-blood")

export BLOOD_BIN="$dl/bloodydb-blood"
export BLOODYDB_SERVER="$PWD/target/release/bloodydb"
export QDRANT_BIN="$dl/qdrant/qdrant"
export PG_BIN=/usr/lib/postgresql/18/bin
export BENCH_TIMEOUT=5400
for name in BLOOD_BIN BLOODYDB_SERVER QDRANT_BIN PG_BIN BENCH_TIMEOUT; do
    echo "$name=${!name}"
done >>"$GITHUB_ENV"

# An engine that cannot run here must fail the job in minutes, not be missing from its results.
smoke="$RUNNER_TEMP/smoke"
python bench/compare.py --data "$smoke/data" --work "$smoke/work" --synthetic 2000 --rounds 1
python - "$smoke/work/results.json" <<'PY'
import json, sys
engines = json.load(open(sys.argv[1]))["engines"]
failed = {name: row["errors"] for name, row in engines.items() if row.get("errors")}
sys.exit(json.dumps(failed, indent=1) if failed else 0)
PY

nproc
free -h
df -h /
