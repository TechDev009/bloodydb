"""The Python-driven engines of `compare.py`. Each is used as follows:

    load(data)              build the database from scratch
    open(data)              open what `load` wrote
    vector(i, ef) ...       run query `i`, returning record ids
    writer(data, buffered)  an empty database, returning `put(i)`
    close()

`kinds` lists the queries an engine answers; `knob` says whether `ef` changes anything.
"""
import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

TOP_K, BATCH = 10, 1000
# Candidates each side of a client-side fused (hybrid) query contributes.
FUSE = TOP_K * 4


def words(text):
    return list(dict.fromkeys(re.findall(r"\w+", text.lower())))


def rrf(*rankings):
    score = {}
    for ranked in rankings:
        for rank, key in enumerate(ranked, 1):
            score[key] = score.get(key, 0) + 1 / (60 + rank)
    return sorted(score, key=score.get, reverse=True)[:TOP_K]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Engine:
    kinds = ("vector", "filtered", "text", "hybrid")
    knob = True
    modes = ("default",)  # durability settings `writer` accepts

    def __init__(self, db: Path):
        self.db = db

    def close(self):
        pass


# ---------------------------------------------------------------- SQLite + FTS5 + sqlite-vec

class Sqlite(Engine):
    knob = False  # sqlite-vec scans exactly
    modes = ("full", "buffered")

    def connect(self, full):
        import sqlite3
        import sqlite_vec
        con = sqlite3.connect(self.db / "s.db", isolation_level=None)
        con.enable_load_extension(True)
        sqlite_vec.load(con)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute(f"PRAGMA synchronous={'FULL' if full else 'NORMAL'}")
        if full:  # macOS: a plain fsync leaves the drive cache unflushed
            con.execute("PRAGMA fullfsync=ON")
            con.execute("PRAGMA checkpoint_fullfsync=ON")
        con.execute("PRAGMA cache_size=-1048576")
        con.execute("PRAGMA mmap_size=8589934592")
        return con

    def schema(self, dim):
        self.con.execute(
            f"CREATE VIRTUAL TABLE v USING vec0(tenant integer partition key, embedding float[{dim}])")
        self.con.execute("CREATE VIRTUAL TABLE f USING fts5(text, tokenize='porter unicode61')")

    def insert(self, d, ids):
        self.con.execute("BEGIN")
        for i in ids:
            self.con.execute("INSERT INTO v(rowid, tenant, embedding) VALUES (?,?,?)",
                             (i, i % d.tenants, d.vectors[i].tobytes()))
            self.con.execute("INSERT INTO f(rowid, text) VALUES (?,?)", (i, d.texts[i]))
        self.con.execute("COMMIT")

    def load(self, d):
        self.con = self.connect(False)
        self.schema(d.dim)
        for a in range(0, d.n, BATCH):
            self.insert(d, range(a, min(a + BATCH, d.n)))
        self.con.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def open(self, d):
        self.d, self.con = d, self.connect(False)

    def _knn(self, i, k, extra="", args=()):
        sql = f"SELECT rowid FROM v WHERE embedding MATCH ? AND k=? {extra} ORDER BY distance"
        return [r[0] for r in self.con.execute(sql, (self.d.queries[i].tobytes(), k, *args))]

    def _match(self, i, k):
        query = " OR ".join(f'"{w}"' for w in words(self.d.query_texts[i]))
        sql = "SELECT rowid FROM f WHERE f MATCH ? ORDER BY bm25(f) LIMIT ?"
        return [r[0] for r in self.con.execute(sql, (query, k))]

    def vector(self, i, ef):
        return self._knn(i, TOP_K)

    def filtered(self, i, ef):
        return self._knn(i, TOP_K, "AND tenant=?", (i % self.d.tenants,))

    def text(self, i):
        return self._match(i, TOP_K)

    def hybrid(self, i):
        return rrf(self._knn(i, FUSE), self._match(i, FUSE))

    def writer(self, d, mode):
        self.con = self.connect(mode == "full")
        self.schema(d.dim)
        return lambda i: self.insert(d, [i])


# ---------------------------------------------------------------- libSQL (Turso's SQLite fork)

class Libsql(Engine):
    knob = False  # DiskANN search width is fixed when the index is created
    modes = ("full", "buffered")

    def connect(self, full):
        import libsql
        con = libsql.connect(str(self.db / "l.db"), isolation_level=None)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute(f"PRAGMA synchronous={'FULL' if full else 'NORMAL'}")
        if full:
            con.execute("PRAGMA fullfsync=ON")
            con.execute("PRAGMA checkpoint_fullfsync=ON")
        return con

    def schema(self, dim):
        self.con.execute(f"CREATE TABLE d(id INTEGER PRIMARY KEY, tenant INTEGER, v F32_BLOB({dim}))")
        self.con.execute("CREATE INDEX d_tenant ON d(tenant)")
        # float8 neighbours: the default stores full vectors in the index, about 20 times the data
        self.con.execute(
            "CREATE INDEX d_v ON d(libsql_vector_idx(v, 'metric=cosine', 'compress_neighbors=float8'))")
        self.con.execute("CREATE VIRTUAL TABLE f USING fts5(text, tokenize='porter unicode61')")

    def insert(self, d, ids):
        self.con.execute("BEGIN")
        for i in ids:
            self.con.execute("INSERT INTO d VALUES (?,?,?)", (i, i % d.tenants, d.vectors[i].tobytes()))
            self.con.execute("INSERT INTO f(rowid, text) VALUES (?,?)", (i, d.texts[i]))
        self.con.execute("COMMIT")

    def load(self, d):
        self.con = self.connect(False)
        self.schema(d.dim)
        for a in range(0, d.n, BATCH):
            self.insert(d, range(a, min(a + BATCH, d.n)))
        self.con.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def open(self, d):
        self.d, self.con = d, self.connect(False)

    def _rows(self, sql, args):
        return [r[0] for r in self.con.execute(sql, args).fetchall()]

    def _knn(self, i, k):
        return self._rows("SELECT id FROM vector_top_k('d_v', ?, ?)", (self.d.queries[i].tobytes(), k))

    def _match(self, i, k):
        query = " OR ".join(f'"{w}"' for w in words(self.d.query_texts[i]))
        return self._rows("SELECT rowid FROM f WHERE f MATCH ? ORDER BY bm25(f) LIMIT ?", (query, k))

    def vector(self, i, ef):
        return self._knn(i, TOP_K)

    def filtered(self, i, ef):
        # vector_top_k cannot pre-filter, so a tenant's rows are scanned exactly.
        return self._rows("SELECT id FROM d WHERE tenant=? ORDER BY vector_distance_cos(v, ?) LIMIT ?",
                          (i % self.d.tenants, self.d.queries[i].tobytes(), TOP_K))

    def text(self, i):
        return self._match(i, TOP_K)

    def hybrid(self, i):
        return rrf(self._knn(i, FUSE), self._match(i, FUSE))

    def writer(self, d, mode):
        self.con = self.connect(mode == "full")
        self.schema(d.dim)
        return lambda i: self.insert(d, [i])


# ---------------------------------------------------------------- DuckDB + vss + fts

class Duckdb(Engine):
    def connect(self):
        import duckdb
        con = duckdb.connect(str(self.db / "d.duckdb"))
        con.execute("LOAD vss")
        con.execute("LOAD fts")
        con.execute("SET hnsw_enable_experimental_persistence=true")
        return con

    def table(self, d, ids):
        import pyarrow as pa
        return pa.table({"id": pa.array(ids), "tenant": pa.array([i % d.tenants for i in ids]),
                         "text": pa.array([d.texts[i] for i in ids]),
                         "v": pa.FixedSizeListArray.from_arrays(pa.array(d.vectors[ids].ravel()), d.dim)})

    def schema(self, dim):
        self.con.execute(f"CREATE TABLE d(id INTEGER, tenant INTEGER, text VARCHAR, v FLOAT[{dim}])")

    def index(self):
        self.con.execute("CREATE INDEX h ON d USING HNSW (v) WITH (metric = 'ip')")

    def load(self, d):
        self.con = self.connect()
        self.schema(d.dim)
        for a in range(0, d.n, BATCH * 10):
            batch = self.table(d, list(range(a, min(a + BATCH * 10, d.n))))
            self.con.register("batch", batch)
            self.con.execute("INSERT INTO d SELECT * FROM batch")
            self.con.unregister("batch")
        self.index()
        # The default pattern drops digits, which the other engines index.
        self.con.execute(r"PRAGMA create_fts_index('d', 'id', 'text', ignore='(\.|[^a-z0-9])+')")
        self.con.execute("CHECKPOINT")

    def open(self, d):
        self.d, self.con, self.ef = d, self.connect(), None
        self.order = f"ORDER BY array_negative_inner_product(v, ?::FLOAT[{d.dim}]) LIMIT ?"

    def _set(self, ef):
        if ef != self.ef:
            self.con.execute(f"SET hnsw_ef_search={int(ef)}")
            self.ef = ef

    def _rows(self, sql, args):
        return [r[0] for r in self.con.execute(sql, args).fetchall()]

    def _knn(self, i, k):
        return self._rows(f"SELECT id FROM d {self.order}", [self.d.queries[i].tolist(), k])

    def _match(self, i, k):
        return self._rows("SELECT id FROM (SELECT id, fts_main_d.match_bm25(id, ?) AS s FROM d) "
                          "WHERE s IS NOT NULL ORDER BY s DESC LIMIT ?", [self.d.query_texts[i], k])

    def vector(self, i, ef):
        self._set(ef)
        return self._knn(i, TOP_K)

    def filtered(self, i, ef):
        self._set(ef)
        return self._rows(f"SELECT id FROM d WHERE tenant=? {self.order}",
                          [i % self.d.tenants, self.d.queries[i].tolist(), TOP_K])

    def text(self, i):
        return self._match(i, TOP_K)

    def hybrid(self, i):
        self._set(64)
        return rrf(self._knn(i, FUSE), self._match(i, FUSE))

    def writer(self, d, mode):
        self.con = self.connect()
        self.schema(d.dim)
        self.index()
        return lambda i: self.con.execute("INSERT INTO d VALUES (?,?,?,?)",
                                          [i, i % d.tenants, d.texts[i], d.vectors[i].tolist()])


# ---------------------------------------------------------------- PostgreSQL + pgvector

class Pgvector(Engine):
    modes = ("full", "buffered")
    server = None

    def start(self, buffered=False):
        bindir = Path(os.environ["PG_BIN"])
        self.data = self.db / "pg"
        if not self.data.exists():
            subprocess.run([bindir / "initdb", "-D", self.data, "-U", "bench", "-A", "trust",
                            "--locale=C", "-E", "UTF8"], check=True, capture_output=True)
        self.port = free_port()
        settings = {"port": self.port, "listen_addresses": "127.0.0.1", "unix_socket_directories": "",
                    "shared_buffers": "2GB", "maintenance_work_mem": "2GB",
                    "max_parallel_maintenance_workers": 8, "max_wal_size": "8GB"}
        if sys.platform == "darwin":  # the other values leave the drive cache unflushed
            settings["wal_sync_method"] = "fsync" if buffered else "fsync_writethrough"
        elif buffered:  # elsewhere the default method flushes, so buffered means not waiting for it
            settings["synchronous_commit"] = "off"
        options = " ".join(f"-c {k}='{v}'" for k, v in settings.items())
        subprocess.run([bindir / "pg_ctl", "-D", self.data, "-l", self.db / "pg.log", "-w", "-o", options,
                        "start"], check=True, capture_output=True,
                       env={**os.environ, "LC_ALL": "C"})  # macOS: without it the postmaster exits
        self.server = bindir

    def connect(self):
        import psycopg
        return psycopg.connect(f"host=127.0.0.1 port={self.port} user=bench dbname=postgres",
                               autocommit=True)

    def schema(self, dim):
        self.con.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self.con.execute(f"CREATE TABLE d(id int PRIMARY KEY, tenant int, text text, v vector({dim}), "
                         "ts tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED)")

    def index(self):
        self.con.execute("CREATE INDEX ON d USING hnsw (v vector_ip_ops)")
        self.con.execute("CREATE INDEX ON d USING gin (ts)")
        self.con.execute("CREATE INDEX ON d (tenant)")

    @staticmethod
    def literal(vector):
        return "[" + ",".join(map(str, vector.tolist())) + "]"

    def load(self, d):
        self.start()
        self.con = self.connect()
        self.schema(d.dim)
        with self.con.cursor().copy("COPY d (id, tenant, text, v) FROM STDIN") as copy:
            for i in range(d.n):
                copy.write_row((i, i % d.tenants, d.texts[i], self.literal(d.vectors[i])))
        self.index()
        self.con.execute("VACUUM ANALYZE d")
        self.con.execute("CHECKPOINT")

    def open(self, d):
        self.d = d
        self.start()
        self.con, self.ef = self.connect(), None
        self.con.execute("SET hnsw.iterative_scan = relaxed_order")

    def _set(self, ef):
        if ef != self.ef:
            self.con.execute(f"SET hnsw.ef_search = {min(int(ef), 1000)}")
            self.ef = ef

    def _rows(self, sql, args):
        return [r[0] for r in self.con.execute(sql, args).fetchall()]

    def _knn(self, i, k):
        return self._rows("SELECT id FROM d ORDER BY v <#> %s::vector LIMIT %s",
                          (self.literal(self.d.queries[i]), k))

    def _match(self, i, k):
        return self._rows("SELECT id FROM d, to_tsquery('english', %s) q WHERE ts @@ q "
                          "ORDER BY ts_rank(ts, q, 1) DESC LIMIT %s",
                          (" | ".join(words(self.d.query_texts[i])), k))

    def vector(self, i, ef):
        self._set(ef)
        return self._knn(i, TOP_K)

    def filtered(self, i, ef):
        self._set(ef)
        return self._rows("SELECT id FROM d WHERE tenant = %s ORDER BY v <#> %s::vector LIMIT %s",
                          (i % self.d.tenants, self.literal(self.d.queries[i]), TOP_K))

    def text(self, i):
        return self._match(i, TOP_K)

    def hybrid(self, i):
        self._set(64)
        return rrf(self._knn(i, FUSE), self._match(i, FUSE))

    def writer(self, d, mode):
        self.start(mode == "buffered")
        self.con = self.connect()
        self.con.execute(f"SET synchronous_commit = {'on' if mode == 'full' else 'off'}")
        self.schema(d.dim)
        self.index()
        return lambda i: self.con.execute(
            "INSERT INTO d (id, tenant, text, v) VALUES (%s, %s, %s, %s::vector)",
            (i, i % d.tenants, d.texts[i], self.literal(d.vectors[i])))

    def close(self):
        if self.server:
            subprocess.run([self.server / "pg_ctl", "-D", self.data, "-w", "-m", "fast", "stop"],
                           check=True, capture_output=True)
            self.server = None


# ---------------------------------------------------------------- LanceDB

class Lancedb(Engine):
    def batch(self, d, ids):
        import pyarrow as pa
        return pa.table({"id": pa.array(ids), "tenant": pa.array([i % d.tenants for i in ids]),
                         "text": pa.array([d.texts[i] for i in ids]),
                         "vector": pa.FixedSizeListArray.from_arrays(pa.array(d.vectors[ids].ravel()), d.dim)})

    def load(self, d):
        import lancedb
        table = lancedb.connect(self.db).create_table("t", self.batch(d, list(range(min(BATCH, d.n)))))
        for a in range(BATCH, d.n, BATCH):
            table.add(self.batch(d, list(range(a, min(a + BATCH, d.n)))))
        table.optimize()
        table.create_index(metric="dot", index_type="IVF_HNSW_SQ", vector_column_name="vector")
        table.create_fts_index("text", language="English", stem=True, remove_stop_words=True)
        table.create_scalar_index("tenant")

    def open(self, d):
        import lancedb
        from lancedb.rerankers import RRFReranker
        self.d, self.t, self.rrf = d, lancedb.connect(self.db).open_table("t"), RRFReranker()

    def _base(self, i, ef):
        return (self.t.search(self.d.queries[i]).distance_type("dot")
                .nprobes(20).ef(int(ef)).refine_factor(4))

    @staticmethod
    def _ids(query):
        return query.limit(TOP_K).select(["id"]).to_arrow()["id"].to_pylist()

    def vector(self, i, ef):
        return self._ids(self._base(i, ef))

    def filtered(self, i, ef):
        return self._ids(self._base(i, ef).where(f"tenant = {i % self.d.tenants}", prefilter=True))

    def text(self, i):
        return self._ids(self.t.search(" ".join(words(self.d.query_texts[i])), query_type="fts"))

    def hybrid(self, i):
        query = (self.t.search(query_type="hybrid").vector(self.d.queries[i])
                 .text(" ".join(words(self.d.query_texts[i]))).distance_type("dot").rerank(self.rrf))
        return query.limit(TOP_K).to_arrow()["id"].to_pylist()[:TOP_K]

    def writer(self, d, mode):
        import lancedb
        table = lancedb.connect(self.db).create_table("t", self.batch(d, [0]))
        return lambda i: table.add(self.batch(d, [i]))


# ---------------------------------------------------------------- Chroma

class Chroma(Engine):
    kinds = ("vector", "filtered")  # no ranked text search in the embedded database

    def client(self):
        import chromadb
        from chromadb.config import Settings
        return chromadb.PersistentClient(path=str(self.db), settings=Settings(anonymized_telemetry=False))

    def create(self):
        return self.client().create_collection(
            "bench", configuration={"hnsw": {"space": "ip", "ef_search": 100}}, embedding_function=None)

    @staticmethod
    def add(col, d, ids):
        col.add(ids=[str(i) for i in ids], embeddings=d.vectors[ids], documents=[d.texts[i] for i in ids],
                metadatas=[{"tenant": i % d.tenants} for i in ids])

    def load(self, d):
        col = self.create()
        for a in range(0, d.n, BATCH):
            self.add(col, d, list(range(a, min(a + BATCH, d.n))))

    def open(self, d):
        self.d, self.ef = d, None
        self.col = self.client().get_collection("bench", embedding_function=None)

    def _run(self, i, ef, where=None):
        if ef != self.ef:
            # The running segment keeps its old setting until the system is reloaded.
            from chromadb.api.client import SharedSystemClient
            self.col.modify(configuration={"hnsw": {"ef_search": int(ef)}})
            SharedSystemClient.clear_system_cache()
            self.col = self.client().get_collection("bench", embedding_function=None)
            self.ef = ef
        res = self.col.query(query_embeddings=self.d.queries[i:i + 1], n_results=TOP_K, where=where, include=[])
        return [int(x) for x in res["ids"][0]]

    def vector(self, i, ef):
        return self._run(i, ef)

    def filtered(self, i, ef):
        return self._run(i, ef, {"tenant": i % self.d.tenants})

    def writer(self, d, mode):
        col = self.create()
        return lambda i: self.add(col, d, [i])


# ---------------------------------------------------------------- Qdrant server

class Qdrant(Engine):
    server = None

    def start(self):
        from qdrant_client import QdrantClient
        self.port, grpc = free_port(), free_port()
        env = {**os.environ, "QDRANT__SERVICE__HOST": "127.0.0.1", "QDRANT__SERVICE__HTTP_PORT": str(self.port),
               "QDRANT__SERVICE__GRPC_PORT": str(grpc), "QDRANT__STORAGE__STORAGE_PATH": str(self.db / "storage"),
               "QDRANT__STORAGE__SNAPSHOTS_PATH": str(self.db / "snapshots"), "QDRANT__TELEMETRY_DISABLED": "true",
               "QDRANT__LOG_LEVEL": "WARN"}
        log = self.db.parent / f"{self.db.name}-qdrant.log"  # outside db, so disk size excludes it
        with open(log, "ab") as out:
            self.server = subprocess.Popen([os.environ["QDRANT_BIN"]], env=env, cwd=self.db,
                                           stdout=out, stderr=subprocess.STDOUT)
        # cloud_inference sends text to the server, whose built-in BM25 embeds it
        self.client = QdrantClient(host="127.0.0.1", port=self.port, grpc_port=grpc, prefer_grpc=True,
                                   timeout=600, cloud_inference=True)
        for _ in range(1200):
            try:
                self.client.get_collections()
                return
            except Exception:
                time.sleep(0.05)
        raise RuntimeError(f"qdrant did not start: {log.read_text(errors='replace')[-700:]}")

    def document(self, text):
        from qdrant_client import models
        return models.Document(text=text, model="qdrant/bm25", options={"avg_len": self.avg_len})

    def create(self, d):
        from qdrant_client import models
        self.avg_len = sum(len(t.split()) for t in d.texts) / d.n
        self.client.create_collection(
            "t", vectors_config={"dense": models.VectorParams(size=d.dim, distance=models.Distance.DOT)},
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)})
        self.client.create_payload_index(
            "t", "tenant", models.KeywordIndexParams(type="keyword", is_tenant=True))

    def upsert(self, d, ids):
        from qdrant_client import models
        self.client.upsert("t", [models.PointStruct(
            id=i, payload={"tenant": str(i % d.tenants), "text": d.texts[i]},
            vector={"dense": d.vectors[i].tolist(), "bm25": self.document(d.texts[i])}) for i in ids], wait=True)

    def load(self, d):
        from qdrant_client import models
        self.start()
        self.create(d)
        for a in range(0, d.n, BATCH // 2):
            self.upsert(d, range(a, min(a + BATCH // 2, d.n)))
        green = 0
        while green < 3:  # optimisers can start a moment after the last write
            time.sleep(0.5)
            green = green + 1 if self.client.get_collection("t").status == models.CollectionStatus.GREEN else 0
        return {"indexed_vectors": self.client.get_collection("t").indexed_vectors_count}

    def open(self, d):
        self.d = d
        self.avg_len = sum(len(t.split()) for t in d.texts) / d.n
        self.start()

    def _filter(self, i):
        from qdrant_client import models
        return models.Filter(must=[models.FieldCondition(
            key="tenant", match=models.MatchValue(value=str(i % self.d.tenants)))])

    def _query(self, **kw):
        return [p.id for p in self.client.query_points("t", limit=TOP_K, with_payload=False, **kw).points]

    def vector(self, i, ef, flt=None):
        from qdrant_client import models
        return self._query(query=self.d.queries[i].tolist(), using="dense", query_filter=flt,
                           search_params=models.SearchParams(hnsw_ef=int(ef)))

    def filtered(self, i, ef):
        return self.vector(i, ef, self._filter(i))

    def text(self, i):
        return self._query(query=self.document(self.d.query_texts[i]), using="bm25")

    def hybrid(self, i):
        from qdrant_client import models
        return self._query(prefetch=[
            models.Prefetch(query=self.d.queries[i].tolist(), using="dense", limit=FUSE),
            models.Prefetch(query=self.document(self.d.query_texts[i]), using="bm25", limit=FUSE)],
            query=models.FusionQuery(fusion=models.Fusion.RRF))

    def writer(self, d, mode):
        self.start()
        self.create(d)
        return lambda i: self.upsert(d, [i])

    def close(self):
        if self.server:
            self.client.close()
            self.server.terminate()
            self.server.wait(timeout=120)
            self.server = None


# ---------------------------------------------------------------- Milvus Lite

class Milvus(Engine):
    def client(self):
        from pymilvus import MilvusClient
        return MilvusClient(str(self.db / "m.db"))

    def create(self, d):
        from pymilvus import DataType, Function, FunctionType
        self.c = self.client()
        schema = self.c.create_schema(auto_id=False)
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("tenant", DataType.INT64)
        schema.add_field("text", DataType.VARCHAR, max_length=65535, enable_analyzer=True,
                         analyzer_params={"tokenizer": "standard", "filter": [
                             "lowercase", {"type": "stop", "stop_words": ["_english_"]},
                             {"type": "stemmer", "language": "english"}]})
        schema.add_field("v", DataType.FLOAT_VECTOR, dim=d.dim)
        schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
        schema.add_function(Function(name="bm25", function_type=FunctionType.BM25,
                                     input_field_names=["text"], output_field_names=["sparse"]))
        index = self.c.prepare_index_params()
        index.add_index("v", index_type="HNSW", metric_type="IP", params={"M": 16, "efConstruction": 100})
        index.add_index("sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
        self.c.create_collection("t", schema=schema, index_params=index)

    def insert(self, d, ids):
        self.c.insert("t", [{"id": i, "tenant": i % d.tenants, "v": d.vectors[i].tolist(),
                             "text": d.texts[i].encode()[:65000].decode(errors="ignore")} for i in ids])

    def load(self, d):
        self.create(d)
        for a in range(0, d.n, BATCH):
            self.insert(d, range(a, min(a + BATCH, d.n)))
        self.c.flush("t")

    def open(self, d):
        self.d, self.c = d, self.client()
        self.c.load_collection("t")

    def _search(self, i, ef, **kw):
        res = self.c.search("t", data=[self.d.queries[i].tolist()], anns_field="v", limit=TOP_K,
                            search_params={"metric_type": "IP", "params": {"ef": int(ef)}}, **kw)
        return [hit["id"] for hit in res[0]]

    def vector(self, i, ef):
        return self._search(i, ef)

    def filtered(self, i, ef):
        return self._search(i, ef, filter=f"tenant == {i % self.d.tenants}")

    def text(self, i):
        res = self.c.search("t", data=[self.d.query_texts[i]], anns_field="sparse", limit=TOP_K,
                            search_params={"metric_type": "BM25"})
        return [hit["id"] for hit in res[0]]

    def hybrid(self, i):
        from pymilvus import AnnSearchRequest, RRFRanker
        requests = [
            AnnSearchRequest([self.d.queries[i].tolist()], "v", {"metric_type": "IP", "params": {"ef": 64}}, FUSE),
            AnnSearchRequest([self.d.query_texts[i]], "sparse", {"metric_type": "BM25"}, FUSE)]
        res = self.c.hybrid_search("t", requests, RRFRanker(60), limit=TOP_K)
        return [hit["id"] for hit in res[0]]

    def writer(self, d, mode):
        self.create(d)
        return lambda i: self.insert(d, [i])

    def close(self):
        if getattr(self, "c", None):
            self.c.close()


# ---------------------------------------------------------------- BloodyDB over HTTP

class BloodyServer(Engine):
    """The Rust server driven from the same Python process as the other clients. The server pins
    every query to one tenant, so only the tenant-filtered queries are comparable."""
    kinds = ("filtered",)
    server = None

    def start(self, dim):
        self.port = free_port()
        env = {k: v for k, v in os.environ.items() if not k.startswith("BLOODYDB_")}
        self.server = subprocess.Popen(
            [os.environ["BLOODYDB_SERVER"], "serve", "--addr", f"127.0.0.1:{self.port}",
             "--data-dir", str(self.db / "data"), "--dim", str(dim)],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(1200):
            try:
                socket.create_connection(("127.0.0.1", self.port), 0.2).close()
                return
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("bloodydb server did not start")

    def post(self, path, body, tenant, admin=False):
        # The server answers one request per connection.
        con = http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)
        headers = {"X-Tenant-Id": str(tenant), "Content-Type": "application/json"}
        if admin:
            headers["X-Admin-Override"] = "true"
        con.request("POST", path, json.dumps(body), headers)
        res = con.getresponse()
        data = res.read()
        con.close()
        if res.status >= 300:
            raise RuntimeError(f"{path}: {res.status} {data[:200]}")
        return json.loads(data)

    def record(self, d, i):
        return {"id": i, "text": d.texts[i], "vector": d.vectors[i].tolist(), "agent_id": 1}

    def load(self, d):
        self.start(d.dim)
        for tenant in range(d.tenants):
            ids = range(tenant, d.n, d.tenants)
            for a in range(0, len(ids), BATCH // 4):
                self.post("/v1/flight/ingest",
                          {"records": [self.record(d, i) for i in ids[a:a + BATCH // 4]]}, tenant)
        self.post("/v1/flush", {"branch_id": 0}, 0, admin=True)

    def open(self, d):
        self.d = d
        self.start(d.dim)

    def filtered(self, i, ef):
        body = {"vector_query": self.d.queries[i].tolist(), "top_k": TOP_K, "max_tokens": 10**9,
                "ef_base": int(ef)}
        return [hit["id"] for hit in self.post("/v1/query", body, i % self.d.tenants)["hits"]]

    def writer(self, d, mode):
        self.start(d.dim)
        return lambda i: self.post("/v1/records", self.record(d, i), i % d.tenants)

    def close(self):
        if self.server:
            self.server.terminate()
            self.server.wait(timeout=120)
            self.server = None


ENGINES = {"bloodydb-server": BloodyServer, "sqlite": Sqlite, "libsql": Libsql, "duckdb": Duckdb,
           "pgvector": Pgvector, "lancedb": Lancedb, "chroma": Chroma, "qdrant": Qdrant, "milvus": Milvus}
