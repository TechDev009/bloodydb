//! Cold segment offloading, object store tiering, and zero-copy columnar IPC export.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::error::{DbError, Result};
use crate::io::StorageIo;
use crate::record::Record;
use crate::segment::SegmentReader;

/// Magic bytes for AgenticDB columnar IPC batch exports (`AGDBCOL1`).
pub const COLUMNAR_IPC_MAGIC: [u8; 8] = *b"AGDBCOL1";

/// Known files in an AgenticDB immutable Segment Bundle directory.
const SEGMENT_BUNDLE_FILES: &[&str] = &[
    "segment.meta",
    "records.dat",
    "meta.roar",
    "vec.idx",
    "text.bm25",
    "graph.csr",
];

/// Abstraction over S3/GCS/R2/local object storage for cold immutable segment offloading.
pub trait ObjectStore: Send + Sync {
    fn put_object(&self, key: &str, bytes: &[u8]) -> Result<()>;
    fn get_object(&self, key: &str) -> Result<Vec<u8>>;
    fn delete_object(&self, key: &str) -> Result<()>;
    fn exists_object(&self, key: &str) -> bool;
    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>>;
}

/// Deterministic in-memory `ObjectStore` for unit tests and DST simulations.
#[derive(Debug, Default, Clone)]
pub struct InMemoryObjectStore {
    objects: Arc<Mutex<HashMap<String, Vec<u8>>>>,
}

impl InMemoryObjectStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn object_count(&self) -> usize {
        self.objects.lock().expect("object store lock").len()
    }
}

impl ObjectStore for InMemoryObjectStore {
    fn put_object(&self, key: &str, bytes: &[u8]) -> Result<()> {
        self.objects
            .lock()
            .expect("object store lock")
            .insert(key.to_string(), bytes.to_vec());
        Ok(())
    }

    fn get_object(&self, key: &str) -> Result<Vec<u8>> {
        self.objects
            .lock()
            .expect("object store lock")
            .get(key)
            .cloned()
            .ok_or_else(|| {
                DbError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("object not found: {key}"),
                ))
            })
    }

    fn delete_object(&self, key: &str) -> Result<()> {
        self.objects
            .lock()
            .expect("object store lock")
            .remove(key);
        Ok(())
    }

    fn exists_object(&self, key: &str) -> bool {
        self.objects
            .lock()
            .expect("object store lock")
            .contains_key(key)
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        let guard = self.objects.lock().expect("object store lock");
        let mut keys: Vec<String> = guard
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect();
        keys.sort();
        Ok(keys)
    }
}

/// Local filesystem `ObjectStore` implementation (mirrors S3 bucket prefix layout on disk).
#[derive(Debug, Clone)]
pub struct LocalObjectStore {
    bucket_root: PathBuf,
}

impl LocalObjectStore {
    #[must_use]
    pub fn new(bucket_root: PathBuf) -> Self {
        Self { bucket_root }
    }

    fn resolve(&self, key: &str) -> PathBuf {
        self.bucket_root.join(key)
    }
}

impl ObjectStore for LocalObjectStore {
    fn put_object(&self, key: &str, bytes: &[u8]) -> Result<()> {
        let path = self.resolve(key);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, bytes)?;
        Ok(())
    }

    fn get_object(&self, key: &str) -> Result<Vec<u8>> {
        Ok(std::fs::read(self.resolve(key))?)
    }

    fn delete_object(&self, key: &str) -> Result<()> {
        let path = self.resolve(key);
        if path.exists() {
            std::fs::remove_file(path)?;
        }
        Ok(())
    }

    fn exists_object(&self, key: &str) -> bool {
        self.resolve(key).exists()
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        let mut out = Vec::new();
        let base = self.resolve(prefix);
        if !base.exists() {
            return Ok(out);
        }
        for entry in std::fs::read_dir(&base)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_file() {
                if let Ok(rel) = path.strip_prefix(&self.bucket_root) {
                    out.push(rel.to_string_lossy().into_owned());
                }
            }
        }
        out.sort();
        Ok(out)
    }
}

/// Report returned when offloading a local segment bundle to cold object storage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OffloadReport {
    pub segment_id: u64,
    pub uploaded_keys: Vec<String>,
    pub total_bytes: usize,
    pub deleted_local_files: usize,
}

/// Manages hot-to-cold offloading and on-demand hydration of immutable Segment Bundles.
pub struct TierManager<S: StorageIo, O: ObjectStore> {
    local_io: S,
    local_root: PathBuf,
    shard_id: u16,
    object_store: O,
    prefix: String,
}

impl<S: StorageIo, O: ObjectStore> TierManager<S, O> {
    #[must_use]
    pub fn new(
        local_io: S,
        local_root: PathBuf,
        shard_id: u16,
        object_store: O,
        prefix: impl Into<String>,
    ) -> Self {
        Self {
            local_io,
            local_root,
            shard_id,
            object_store,
            prefix: prefix.into(),
        }
    }

    fn segment_dir(&self, segment_id: u64) -> PathBuf {
        self.local_root
            .join(format!("seg_{}_{segment_id}", self.shard_id))
    }

    fn object_prefix(&self, segment_id: u64) -> String {
        format!(
            "{}/seg_{}_{segment_id}",
            self.prefix.trim_end_matches('/'),
            self.shard_id
        )
    }

    /// Uploads every present file in `seg_<shard>_<segment_id>` to the cold `ObjectStore`.
    /// When `evict_local` is `true`, removes the local hot copies after durable upload.
    pub fn offload_segment(&self, segment_id: u64, evict_local: bool) -> Result<OffloadReport> {
        let dir = self.segment_dir(segment_id);
        let present: Vec<(&str, PathBuf)> = SEGMENT_BUNDLE_FILES
            .iter()
            .map(|&name| (name, dir.join(name)))
            .filter(|(_, path)| self.local_io.exists(path))
            .collect();
        if present.is_empty() {
            return Err(DbError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("no local files found for segment {segment_id}"),
            )));
        }

        let obj_prefix = self.object_prefix(segment_id);
        let mut uploaded_keys = Vec::with_capacity(present.len());
        let mut total_bytes = 0usize;

        for (name, path) in &present {
            let bytes = self.local_io.read_all(path)?;
            total_bytes += bytes.len();
            let key = format!("{obj_prefix}/{name}");
            self.object_store.put_object(&key, &bytes)?;
            uploaded_keys.push(key);
        }

        let mut deleted_local_files = 0usize;
        if evict_local {
            for (_, path) in &present {
                self.local_io.remove_file(path)?;
                deleted_local_files += 1;
            }
        }

        Ok(OffloadReport {
            segment_id,
            uploaded_keys,
            total_bytes,
            deleted_local_files,
        })
    }

    /// Hydrates a cold segment from `ObjectStore` back into the local hot directory.
    pub fn hydrate_segment(&self, segment_id: u64) -> Result<usize> {
        let obj_prefix = format!("{}/", self.object_prefix(segment_id));
        let keys = self.object_store.list_prefix(&obj_prefix)?;
        if keys.is_empty() {
            return Err(DbError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("cold segment {segment_id} not found in object store"),
            )));
        }
        let dir = self.segment_dir(segment_id);
        let mut total_bytes = 0usize;
        for key in keys {
            let name = key.rsplit('/').next().unwrap_or(&key);
            let bytes = self.object_store.get_object(&key)?;
            total_bytes += bytes.len();
            self.local_io.write_at(&dir.join(name), 0, &bytes)?;
        }
        Ok(total_bytes)
    }

    /// Exports all live records in `segment_id` as a contiguous columnar IPC batch (`AGDBCOL1`).
    pub fn export_segment_columnar_ipc(&self, segment_id: u64) -> Result<Vec<u8>> {
        let dir = self.segment_dir(segment_id);
        let reader = SegmentReader::open(&self.local_io, &dir)?;
        let mut records = Vec::with_capacity(reader.meta.record_count as usize);
        for idx in 0..reader.meta.record_count {
            if let Some(rec) = reader.decode_record(idx)? {
                records.push(rec);
            }
        }
        Ok(encode_columnar_ipc(&records))
    }
}

/// Decoded zero-copy-friendly columnar batch (Arrow-IPC style contiguous columns).
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnarBatch {
    pub ids: Vec<u64>,
    pub lsns: Vec<u64>,
    pub tenant_ids: Vec<u32>,
    pub agent_ids: Vec<u32>,
    pub created_at_ns: Vec<u64>,
    pub importance: Vec<f32>,
    pub texts: Vec<Option<String>>,
}

/// Encodes `records` into a compact, self-verifying columnar binary IPC payload (`AGDBCOL1`).
#[must_use]
pub fn encode_columnar_ipc(records: &[Record]) -> Vec<u8> {
    let n = records.len();
    let mut out = Vec::with_capacity(20 + n * 40);
    out.extend_from_slice(&COLUMNAR_IPC_MAGIC);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(n as u32).to_le_bytes());

    for r in records {
        out.extend_from_slice(&r.id.to_le_bytes());
    }
    for r in records {
        out.extend_from_slice(&r.lsn.to_le_bytes());
    }
    for r in records {
        out.extend_from_slice(&r.tenant_id.to_le_bytes());
    }
    for r in records {
        out.extend_from_slice(&r.agent_id.to_le_bytes());
    }
    for r in records {
        out.extend_from_slice(&r.created_at_ns.to_le_bytes());
    }
    for r in records {
        out.extend_from_slice(&r.importance.to_le_bytes());
    }
    for r in records {
        out.push(u8::from(r.text.is_some()));
    }
    for r in records {
        let len = r.text.as_deref().map_or(0, str::len) as u32;
        out.extend_from_slice(&len.to_le_bytes());
    }
    for r in records {
        if let Some(t) = r.text.as_deref() {
            out.extend_from_slice(t.as_bytes());
        }
    }
    let crc = db_primitives::checksum_crc32(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    out
}

/// Decodes and CRC-verifies a `COLUMNAR_IPC_MAGIC` batch.
pub fn decode_columnar_ipc(bytes: &[u8]) -> Result<ColumnarBatch> {
    if bytes.len() < 20 || bytes[..8] != COLUMNAR_IPC_MAGIC {
        return Err(DbError::Codec("invalid columnar IPC magic".into()));
    }
    let (body, crc_tail) = bytes.split_at(bytes.len() - 4);
    let expected_crc = u32::from_le_bytes([crc_tail[0], crc_tail[1], crc_tail[2], crc_tail[3]]);
    let actual_crc = db_primitives::checksum_crc32(body);
    if expected_crc != actual_crc {
        return Err(DbError::Codec(format!(
            "columnar IPC checksum mismatch: expected {expected_crc:#x}, got {actual_crc:#x}"
        )));
    }
    let version = u32::from_le_bytes([body[8], body[9], body[10], body[11]]);
    if version != 1 {
        return Err(DbError::Codec(format!(
            "unsupported columnar IPC version {version}"
        )));
    }
    let n = u32::from_le_bytes([body[12], body[13], body[14], body[15]]) as usize;
    let mut pos = 16usize;

    let read_u64s = |buf: &[u8], off: &mut usize, count: usize| -> Result<Vec<u64>> {
        let need = count * 8;
        if *off + need > buf.len() {
            return Err(DbError::Codec("truncated u64 column".into()));
        }
        let mut v = Vec::with_capacity(count);
        for chunk in buf[*off..*off + need].as_chunks::<8>().0 {
            v.push(u64::from_le_bytes(*chunk));
        }
        *off += need;
        Ok(v)
    };
    let read_u32s = |buf: &[u8], off: &mut usize, count: usize| -> Result<Vec<u32>> {
        let need = count * 4;
        if *off + need > buf.len() {
            return Err(DbError::Codec("truncated u32 column".into()));
        }
        let mut v = Vec::with_capacity(count);
        for chunk in buf[*off..*off + need].as_chunks::<4>().0 {
            v.push(u32::from_le_bytes(*chunk));
        }
        *off += need;
        Ok(v)
    };
    let read_f32s = |buf: &[u8], off: &mut usize, count: usize| -> Result<Vec<f32>> {
        let need = count * 4;
        if *off + need > buf.len() {
            return Err(DbError::Codec("truncated f32 column".into()));
        }
        let mut v = Vec::with_capacity(count);
        for chunk in buf[*off..*off + need].as_chunks::<4>().0 {
            v.push(f32::from_le_bytes(*chunk));
        }
        *off += need;
        Ok(v)
    };

    let ids = read_u64s(body, &mut pos, n)?;
    let lsns = read_u64s(body, &mut pos, n)?;
    let tenant_ids = read_u32s(body, &mut pos, n)?;
    let agent_ids = read_u32s(body, &mut pos, n)?;
    let created_at_ns = read_u64s(body, &mut pos, n)?;
    let importance = read_f32s(body, &mut pos, n)?;

    if pos + n > body.len() {
        return Err(DbError::Codec("truncated text validity bitmap".into()));
    }
    let validity = &body[pos..pos + n];
    pos += n;
    let lengths = read_u32s(body, &mut pos, n)?;

    let mut texts = Vec::with_capacity(n);
    for i in 0..n {
        let len = lengths[i] as usize;
        if pos + len > body.len() {
            return Err(DbError::Codec("truncated text payload".into()));
        }
        if validity[i] != 0 {
            let s = std::str::from_utf8(&body[pos..pos + len])
                .map_err(|e| DbError::Codec(format!("invalid utf8 in columnar IPC: {e}")))?
                .to_string();
            texts.push(Some(s));
        } else {
            texts.push(None);
        }
        pos += len;
    }

    Ok(ColumnarBatch {
        ids,
        lsns,
        tenant_ids,
        agent_ids,
        created_at_ns,
        importance,
        texts,
    })
}

/// Utility helper returning whether a local segment directory currently exists on disk/io.
#[must_use]
pub fn segment_exists_locally<S: StorageIo>(
    io: &S,
    root: &Path,
    shard_id: u16,
    segment_id: u64,
) -> bool {
    let dir = root.join(format!("seg_{shard_id}_{segment_id}"));
    io.exists(&dir.join("segment.meta"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{MemoryStorageIo, MockClock};
    use crate::record::{branch_flags, BranchPolicy, MAIN_BRANCH_ID};
    use crate::shard::ShardEngine;

    fn test_main_policy() -> BranchPolicy {
        BranchPolicy {
            branch_id: MAIN_BRANCH_ID,
            parent_branch_id: MAIN_BRANCH_ID,
            fork_lsn: 0,
            created_at_ns: 0,
            expires_at_ns: 0,
            tombstone_retention_ns: 0,
            flags: branch_flags::PROTECTED_PROD,
        }
    }

    #[test]
    fn offload_evict_hydrate_and_columnar_ipc_roundtrip() {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(5_000));
        let root = PathBuf::from("/tier_test");
        let mut engine = ShardEngine::open(
            Arc::clone(&io),
            clock,
            root.clone(),
            0,
            test_main_policy(),
        )
        .unwrap();

        for id in 1..=3u64 {
            engine
                .put(
                    MAIN_BRANCH_ID,
                    Record {
                        id,
                        lsn: 0,
                        tenant_id: 1,
                        agent_id: 7,
                        session_id: 1,
                        created_at_ns: id * 100,
                        expires_at_ns: 0,
                        importance: 0.75,
                        attrs: Default::default(),
                        text: Some(format!("cold record {id}")),
                        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                        edges: Default::default(),
                        blob_ref: None,
                    },
                )
                .unwrap();
        }
        let seg = engine.flush_memtable(MAIN_BRANCH_ID).unwrap().unwrap();
        let store = InMemoryObjectStore::new();
        let tier = TierManager::new(Arc::clone(&io), root.clone(), 0, store, "shard-0");

        let ipc = tier.export_segment_columnar_ipc(seg.segment_id).unwrap();
        let batch = decode_columnar_ipc(&ipc).unwrap();
        assert_eq!(batch.ids, vec![1, 2, 3]);
        assert_eq!(batch.texts[1].as_deref(), Some("cold record 2"));

        let report = tier.offload_segment(seg.segment_id, true).unwrap();
        assert!(report.total_bytes > 0);
        assert!(report.deleted_local_files >= 3);
        assert!(!segment_exists_locally(&io, &root, 0, seg.segment_id));

        let hydrated_bytes = tier.hydrate_segment(seg.segment_id).unwrap();
        assert_eq!(hydrated_bytes, report.total_bytes);
        assert!(segment_exists_locally(&io, &root, 0, seg.segment_id));
        let rec = engine.get_owned(MAIN_BRANCH_ID, 2, None).unwrap().unwrap();
        assert_eq!(rec.text.as_deref(), Some("cold record 2"));
    }
}
