#!/usr/bin/env bash
# Installs and builds every engine compare.py runs, on an Ubuntu x86_64 GitHub runner, and
# exports their paths to later steps.
set -euo pipefail

BLOOD_VERSION=0.0.23
QDRANT_VERSION=1.21.0
QDRANT_SHA256=77c84ab3fea38257456df2da6a3d5e0579d4d710310df3fbd2137ff671ec7438

# The indexes of one dataset do not fit beside the preinstalled SDKs.
sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc

sudo apt-get update -qq
sudo apt-get install -y -qq time postgresql-common
sudo /usr/share/postgresql-common/pgdg/apt.postgresql.org.sh -y
sudo apt-get install -y -qq postgresql-18 postgresql-18-pgvector

pip install -q numpy==2.6.0 pyarrow==27.0.0 lancedb==0.42.1 chromadb==1.5.9 sqlite-vec==0.1.9 \
    qdrant-client==1.21.0 duckdb==2.0.1 psycopg==3.3.11 psycopg-binary==3.3.11 libsql==0.1.11 \
    pymilvus==3.0.7 milvus-lite==3.2.2

dl="$RUNNER_TEMP/dl"
mkdir -p "$dl/qdrant" "$dl/blood" "$dl/blood-bin"

qdrant=qdrant-x86_64-unknown-linux-gnu.tar.gz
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

{
    echo "BLOOD_BIN=$dl/bloodydb-blood"
    echo "BLOODYDB_SERVER=$PWD/target/release/bloodydb"
    echo "QDRANT_BIN=$dl/qdrant/qdrant"
    echo "PG_BIN=/usr/lib/postgresql/18/bin"
    echo "BENCH_TIMEOUT=5400"
} >>"$GITHUB_ENV"

nproc
free -h
df -h /
