//! Abstracted clock and storage I/O traits enabling Deterministic Simulation Testing (DST).

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use db_primitives::IndexBacking;

use crate::error::{DbError, Result};

/// Monotonic/wall-clock abstraction for deterministic TTL and time-decay testing.
pub trait Clock: Send + Sync {
    fn now_ns(&self) -> u64;
}

/// Real OS wall clock.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_ns(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
    }
}

/// Deterministic test clock with explicit manual advance.
#[derive(Debug)]
pub struct MockClock {
    now_ns: AtomicU64,
}

impl MockClock {
    pub const fn new(initial_ns: u64) -> Self {
        Self {
            now_ns: AtomicU64::new(initial_ns),
        }
    }

    pub fn advance_ns(&self, delta_ns: u64) -> u64 {
        self.now_ns.fetch_add(delta_ns, Ordering::SeqCst) + delta_ns
    }
}

impl Clock for MockClock {
    fn now_ns(&self) -> u64 {
        self.now_ns.load(Ordering::SeqCst)
    }
}

/// Abstracted file I/O backend (OS files in production; fault-injecting memory store in DST).
pub trait StorageIo: Send + Sync {
    fn read_all(&self, path: &Path) -> Result<Vec<u8>>;
    fn write_at(&self, path: &Path, offset: u64, data: &[u8]) -> Result<()>;
    fn set_len(&self, path: &Path, len: u64) -> Result<()>;
    fn sync_file(&self, path: &Path) -> Result<()>;
    fn exists(&self, path: &Path) -> bool;

    /// Opens an immutable file as a zero-copy `mmap` on OS storage, or an owned buffer in DST.
    fn map_readonly(&self, path: &Path) -> Result<IndexBacking> {
        Ok(IndexBacking::Owned(self.read_all(path)?))
    }

    /// Recursively removes a directory (used by branch-aware union GC after compaction).
    fn remove_dir_all(&self, path: &Path) -> Result<()> {
        let _ = path;
        Ok(())
    }

    /// Removes a single file (used for WAL rotation/truncation and dropped branch cleanup).
    fn remove_file(&self, path: &Path) -> Result<()> {
        let _ = path;
        Ok(())
    }
}

/// Standard OS filesystem backend (Phase 1 default; Linux `io_uring` backend plugs in alongside).
#[derive(Debug, Default, Clone, Copy)]
pub struct OsStorageIo;

impl StorageIo for OsStorageIo {
    fn read_all(&self, path: &Path) -> Result<Vec<u8>> {
        let mut f = File::open(path)?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)?;
        Ok(buf)
    }

    fn write_at(&self, path: &Path, offset: u64, data: &[u8]) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut f = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(path)?;
        f.seek(SeekFrom::Start(offset))?;
        f.write_all(data)?;
        Ok(())
    }

    fn set_len(&self, path: &Path, len: u64) -> Result<()> {
        let f = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(path)?;
        f.set_len(len)?;
        Ok(())
    }

    fn sync_file(&self, path: &Path) -> Result<()> {
        let f = OpenOptions::new().write(true).open(path)?;
        f.sync_data()?;
        Ok(())
    }

    fn exists(&self, path: &Path) -> bool {
        path.exists()
    }

    fn map_readonly(&self, path: &Path) -> Result<IndexBacking> {
        db_primitives::map_readonly(path)
            .map_err(|e| DbError::Codec(format!("mmap readonly failed: {e}")))
    }

    fn remove_dir_all(&self, path: &Path) -> Result<()> {
        if path.exists() {
            fs::remove_dir_all(path)?;
        }
        Ok(())
    }

    fn remove_file(&self, path: &Path) -> Result<()> {
        if path.exists() {
            fs::remove_file(path)?;
        }
        Ok(())
    }
}

/// Deterministic in-memory storage backend for unit tests and crash-recovery DST fuzzing.
#[derive(Debug, Default)]
pub struct MemoryStorageIo {
    files: Mutex<HashMap<PathBuf, Vec<u8>>>,
}

impl MemoryStorageIo {
    pub fn new() -> Self {
        Self::default()
    }

    /// Simulates a torn/corrupted write at `offset` for crash-recovery testing.
    pub fn corrupt_byte(&self, path: &Path, offset: usize) {
        if let Ok(mut guard) = self.files.lock() {
            if let Some(buf) = guard.get_mut(path) {
                if let Some(b) = buf.get_mut(offset) {
                    *b ^= 0xFF;
                }
            }
        }
    }
}

impl StorageIo for MemoryStorageIo {
    fn read_all(&self, path: &Path) -> Result<Vec<u8>> {
        let guard = self.files.lock().expect("memory storage lock poisoned");
        guard.get(path).cloned().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::NotFound, "file not found").into()
        })
    }

    fn write_at(&self, path: &Path, offset: u64, data: &[u8]) -> Result<()> {
        let mut guard = self.files.lock().expect("memory storage lock poisoned");
        let buf = guard.entry(path.to_path_buf()).or_default();
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        let end = start.saturating_add(data.len());
        if buf.len() < end {
            buf.resize(end, 0);
        }
        buf[start..end].copy_from_slice(data);
        Ok(())
    }

    fn set_len(&self, path: &Path, len: u64) -> Result<()> {
        let mut guard = self.files.lock().expect("memory storage lock poisoned");
        let buf = guard.entry(path.to_path_buf()).or_default();
        buf.resize(usize::try_from(len).unwrap_or(0), 0);
        Ok(())
    }

    fn sync_file(&self, _path: &Path) -> Result<()> {
        Ok(())
    }

    fn exists(&self, path: &Path) -> bool {
        self.files
            .lock()
            .expect("memory storage lock poisoned")
            .contains_key(path)
    }

    fn remove_dir_all(&self, path: &Path) -> Result<()> {
        let mut guard = self.files.lock().expect("memory storage lock poisoned");
        guard.retain(|k, _| !k.starts_with(path));
        Ok(())
    }

    fn remove_file(&self, path: &Path) -> Result<()> {
        let mut guard = self.files.lock().expect("memory storage lock poisoned");
        guard.remove(path);
        Ok(())
    }
}

impl<T: StorageIo + ?Sized> StorageIo for std::sync::Arc<T> {
    fn read_all(&self, path: &Path) -> Result<Vec<u8>> {
        (**self).read_all(path)
    }

    fn write_at(&self, path: &Path, offset: u64, data: &[u8]) -> Result<()> {
        (**self).write_at(path, offset, data)
    }

    fn set_len(&self, path: &Path, len: u64) -> Result<()> {
        (**self).set_len(path, len)
    }

    fn sync_file(&self, path: &Path) -> Result<()> {
        (**self).sync_file(path)
    }

    fn exists(&self, path: &Path) -> bool {
        (**self).exists(path)
    }

    fn map_readonly(&self, path: &Path) -> Result<IndexBacking> {
        (**self).map_readonly(path)
    }

    fn remove_dir_all(&self, path: &Path) -> Result<()> {
        (**self).remove_dir_all(path)
    }

    fn remove_file(&self, path: &Path) -> Result<()> {
        (**self).remove_file(path)
    }
}

impl<T: Clock + ?Sized> Clock for std::sync::Arc<T> {
    fn now_ns(&self) -> u64 {
        (**self).now_ns()
    }
}
