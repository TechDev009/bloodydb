//! Abstracted clock and storage I/O traits enabling Deterministic Simulation Testing (DST).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use db_primitives::IndexBacking;

use crate::error::{DbError, Result};

/// Exclusive advisory directory lock (`LOCK` file held with `flock` on Unix).
///
/// Released automatically when dropped.
#[derive(Debug)]
pub struct DirLock {
    #[cfg(unix)]
    file: Option<File>,
    #[cfg(not(unix))]
    _file: Option<File>,
}

impl DirLock {
    /// No-op lock handle used by in-memory/test backends.
    #[must_use]
    pub const fn noop() -> Self {
        #[cfg(unix)]
        {
            Self { file: None }
        }
        #[cfg(not(unix))]
        {
            Self { _file: None }
        }
    }

    /// Acquires an exclusive non-blocking lock on `<dir>/LOCK`.
    pub fn acquire(dir: &Path) -> Result<Self> {
        fs::create_dir_all(dir)?;
        let lock_path = dir.join("LOCK");
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)?;

        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            // POSIX/BSD/Linux flock constants: LOCK_EX = 2, LOCK_NB = 4.
            const LOCK_EX: i32 = 2;
            const LOCK_NB: i32 = 4;
            extern "C" {
                fn flock(fd: i32, operation: i32) -> i32;
            }
            // SAFETY: `file.as_raw_fd()` is a valid open file descriptor for the duration of the call.
            let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                return Err(DbError::Io(std::io::Error::new(
                    std::io::ErrorKind::WouldBlock,
                    format!(
                        "database directory {} is already locked by another process: {err}",
                        dir.display()
                    ),
                )));
            }
            Ok(Self { file: Some(file) })
        }

        #[cfg(not(unix))]
        {
            Ok(Self { _file: Some(file) })
        }
    }
}

#[cfg(unix)]
impl Drop for DirLock {
    fn drop(&mut self) {
        if let Some(ref file) = self.file {
            use std::os::unix::io::AsRawFd;
            const LOCK_UN: i32 = 8;
            extern "C" {
                fn flock(fd: i32, operation: i32) -> i32;
            }
            // SAFETY: `file.as_raw_fd()` is a valid open file descriptor until `self.file` drops.
            unsafe {
                let _ = flock(file.as_raw_fd(), LOCK_UN);
            }
        }
    }
}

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

    /// Atomically replaces `path` with `data`: after a crash the file holds the old or the new
    /// bytes, never a mix. Returns `false` if the backend cannot do that.
    fn replace(&self, _path: &Path, _data: &[u8]) -> Result<bool> {
        Ok(false)
    }

    /// Acquires an exclusive directory lock (`<dir>/LOCK`) to prevent concurrent writers.
    fn try_lock_dir(&self, _dir: &Path) -> Result<DirLock> {
        Ok(DirLock::noop())
    }

    /// Lists direct child entries in `dir` (used for orphan segment directory GC).
    fn list_dir(&self, _dir: &Path) -> Result<Vec<PathBuf>> {
        Ok(Vec::new())
    }

    /// Pre-allocates zero-filled space up to `len` bytes for WAL files on OS storage.
    fn preallocate(&self, _path: &Path, _len: u64) -> Result<()> {
        Ok(())
    }
}

/// Standard OS filesystem backend.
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

    fn replace(&self, path: &Path, data: &[u8]) -> Result<bool> {
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".new");
        let tmp = PathBuf::from(tmp);
        let mut f = File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all()?;
        fs::rename(&tmp, path)?;
        // The rename has happened, so a failure to sync the directory is not reported: the
        // caller must treat the new file as current.
        #[cfg(unix)]
        if let Some(dir) = path.parent() {
            let _ = File::open(dir).and_then(|d| d.sync_all());
        }
        Ok(true)
    }

    fn try_lock_dir(&self, dir: &Path) -> Result<DirLock> {
        DirLock::acquire(dir)
    }

    fn list_dir(&self, dir: &Path) -> Result<Vec<PathBuf>> {
        if !dir.exists() {
            return Ok(Vec::new());
        }
        let mut entries = Vec::new();
        for entry in fs::read_dir(dir)? {
            entries.push(entry?.path());
        }
        Ok(entries)
    }

    fn preallocate(&self, path: &Path, len: u64) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let f = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(path)?;
        // Reserve physical disk extents without altering the logical file size (`st_size`) so
        // WAL files stay byte-compatible with golden vectors and crash-recovery tail scans.
        #[cfg(target_os = "macos")]
        {
            use std::os::unix::io::AsRawFd;
            const F_PREALLOCATE: i32 = 42;
            const F_ALLOCATECONTIG: u32 = 0x0000_0002;
            const F_ALLOCATEALL: u32 = 0x0000_0004;
            const F_PEOFPOSMODE: i32 = 3;
            #[repr(C)]
            struct FStore {
                fst_flags: u32,
                fst_posmode: i32,
                fst_offset: i64,
                fst_length: i64,
                fst_bytesalloc: i64,
            }
            extern "C" {
                fn fcntl(fd: i32, cmd: i32, ...) -> i32;
            }
            let mut store = FStore {
                fst_flags: F_ALLOCATECONTIG | F_ALLOCATEALL,
                fst_posmode: F_PEOFPOSMODE,
                fst_offset: 0,
                fst_length: i64::try_from(len).unwrap_or(i64::MAX),
                fst_bytesalloc: 0,
            };
            // SAFETY: `f.as_raw_fd()` is a valid open descriptor and `store` matches macOS `fstore_t`.
            let rc = unsafe { fcntl(f.as_raw_fd(), F_PREALLOCATE, &mut store) };
            if rc != 0 {
                store.fst_flags = F_ALLOCATEALL;
                // SAFETY: same valid descriptor and `fstore_t` struct.
                let _ = unsafe { fcntl(f.as_raw_fd(), F_PREALLOCATE, &mut store) };
            }
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            const FALLOC_FL_KEEP_SIZE: i32 = 1;
            extern "C" {
                fn fallocate(fd: i32, mode: i32, offset: i64, len: i64) -> i32;
            }
            // SAFETY: `f.as_raw_fd()` is a valid open descriptor.
            let _ = unsafe {
                fallocate(
                    f.as_raw_fd(),
                    FALLOC_FL_KEEP_SIZE,
                    0,
                    i64::try_from(len).unwrap_or(i64::MAX),
                )
            };
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        let _ = f;
        Ok(())
    }
}

/// Configuration for `DirectOsStorageIo` (Linux `O_DIRECT` / macOS `F_NOCACHE` page-cache bypass).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectIoConfig {
    /// Enable `O_DIRECT` on Linux and `F_NOCACHE` on macOS.
    pub use_o_direct: bool,
    /// Alignment block size in bytes (must be a power of two, typically 4096).
    pub alignment_bytes: usize,
    /// Target `io_uring` submission queue depth when an `io_uring` driver is wired.
    pub ring_queue_depth: u32,
}

impl Default for DirectIoConfig {
    fn default() -> Self {
        Self {
            use_o_direct: cfg!(any(target_os = "linux", target_os = "macos")),
            alignment_bytes: 4096,
            ring_queue_depth: 256,
        }
    }
}

/// Direct-I/O storage backend using 4 KiB-aligned buffers for `O_DIRECT` on Linux
/// (architecture-aware flag) and `F_NOCACHE` on macOS, falling back to `OsStorageIo`
/// when a filesystem does not support direct I/O.
#[derive(Debug, Default, Clone, Copy)]
pub struct DirectOsStorageIo {
    config: DirectIoConfig,
}

impl DirectOsStorageIo {
    #[must_use]
    pub const fn new(config: DirectIoConfig) -> Self {
        Self { config }
    }

    #[must_use]
    pub const fn config(&self) -> DirectIoConfig {
        self.config
    }

    /// Returns whether page-cache-bypassing reads are enabled for this target.
    #[must_use]
    pub const fn direct_io_active(&self) -> bool {
        cfg!(any(target_os = "linux", target_os = "macos")) && self.config.use_o_direct
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn read_aligned_file(mut f: File, alignment: usize) -> std::io::Result<Vec<u8>> {
        let align = alignment.max(4096).next_power_of_two();
        let file_len = usize::try_from(f.metadata()?.len()).unwrap_or(0);
        if file_len == 0 {
            return Ok(Vec::new());
        }
        let aligned_len = file_len.div_ceil(align) * align;
        let layout = std::alloc::Layout::from_size_align(aligned_len, align)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
        // SAFETY: `aligned_len > 0` and `align` is a power of two >= 4096.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        // SAFETY: `ptr` is valid for `aligned_len` initialized bytes until deallocated below.
        let buf = unsafe { std::slice::from_raw_parts_mut(ptr, aligned_len) };
        let mut total = 0usize;
        let read_res = loop {
            match f.read(&mut buf[total..]) {
                Ok(0) => break Ok(()),
                Ok(n) => {
                    total += n;
                    if total >= file_len {
                        break Ok(());
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => break Err(e),
            }
        };
        let out = read_res.map(|()| buf[..total.min(file_len)].to_vec());
        // SAFETY: matches the exact `layout` used in `alloc_zeroed`.
        unsafe {
            std::alloc::dealloc(ptr, layout);
        }
        out
    }
}

impl StorageIo for DirectOsStorageIo {
    fn read_all(&self, path: &Path) -> Result<Vec<u8>> {
        #[cfg(target_os = "linux")]
        if self.config.use_o_direct {
            use std::os::unix::fs::OpenOptionsExt;
            #[cfg(target_arch = "aarch64")]
            const O_DIRECT: i32 = 0x10000;
            #[cfg(not(target_arch = "aarch64"))]
            const O_DIRECT: i32 = 0x4000;
            if let Ok(f) = OpenOptions::new()
                .read(true)
                .custom_flags(O_DIRECT)
                .open(path)
            {
                if let Ok(bytes) = Self::read_aligned_file(f, self.config.alignment_bytes) {
                    return Ok(bytes);
                }
            }
        }
        #[cfg(target_os = "macos")]
        if self.config.use_o_direct {
            use std::os::unix::io::AsRawFd;
            const F_NOCACHE: i32 = 48;
            extern "C" {
                fn fcntl(fd: i32, cmd: i32, ...) -> i32;
            }
            if let Ok(f) = File::open(path) {
                // SAFETY: `f.as_raw_fd()` is a valid open descriptor; `F_NOCACHE` takes one int arg.
                unsafe {
                    let _ = fcntl(f.as_raw_fd(), F_NOCACHE, 1i32);
                }
                if let Ok(bytes) = Self::read_aligned_file(f, self.config.alignment_bytes) {
                    return Ok(bytes);
                }
            }
        }
        OsStorageIo.read_all(path)
    }

    fn write_at(&self, path: &Path, offset: u64, data: &[u8]) -> Result<()> {
        OsStorageIo.write_at(path, offset, data)
    }

    fn set_len(&self, path: &Path, len: u64) -> Result<()> {
        OsStorageIo.set_len(path, len)
    }

    fn sync_file(&self, path: &Path) -> Result<()> {
        OsStorageIo.sync_file(path)
    }

    fn exists(&self, path: &Path) -> bool {
        OsStorageIo.exists(path)
    }

    fn map_readonly(&self, path: &Path) -> Result<IndexBacking> {
        OsStorageIo.map_readonly(path)
    }

    fn remove_dir_all(&self, path: &Path) -> Result<()> {
        OsStorageIo.remove_dir_all(path)
    }

    fn remove_file(&self, path: &Path) -> Result<()> {
        OsStorageIo.remove_file(path)
    }

    fn replace(&self, path: &Path, data: &[u8]) -> Result<bool> {
        OsStorageIo.replace(path, data)
    }

    fn try_lock_dir(&self, dir: &Path) -> Result<DirLock> {
        OsStorageIo.try_lock_dir(dir)
    }

    fn list_dir(&self, dir: &Path) -> Result<Vec<PathBuf>> {
        OsStorageIo.list_dir(dir)
    }

    fn preallocate(&self, path: &Path, len: u64) -> Result<()> {
        OsStorageIo.preallocate(path, len)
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

    fn replace(&self, path: &Path, data: &[u8]) -> Result<bool> {
        self.files
            .lock()
            .expect("memory storage lock poisoned")
            .insert(path.to_path_buf(), data.to_vec());
        Ok(true)
    }

    fn list_dir(&self, dir: &Path) -> Result<Vec<PathBuf>> {
        let guard = self.files.lock().expect("memory storage lock poisoned");
        let mut children = HashSet::new();
        for key in guard.keys() {
            if let Ok(rel) = key.strip_prefix(dir) {
                if let Some(first) = rel.components().next() {
                    children.insert(dir.join(first.as_os_str()));
                }
            }
        }
        Ok(children.into_iter().collect())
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

    fn replace(&self, path: &Path, data: &[u8]) -> Result<bool> {
        (**self).replace(path, data)
    }

    fn try_lock_dir(&self, dir: &Path) -> Result<DirLock> {
        (**self).try_lock_dir(dir)
    }

    fn list_dir(&self, dir: &Path) -> Result<Vec<PathBuf>> {
        (**self).list_dir(dir)
    }

    fn preallocate(&self, path: &Path, len: u64) -> Result<()> {
        (**self).preallocate(path, len)
    }
}

impl<T: Clock + ?Sized> Clock for std::sync::Arc<T> {
    fn now_ns(&self) -> u64 {
        (**self).now_ns()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dir_lock_prevents_concurrent_open_and_releases_on_drop() {
        let dir = std::env::temp_dir().join(format!(
            "bloodydb_lock_test_{}_{}",
            std::process::id(),
            SystemClock.now_ns()
        ));
        let lock1 = DirLock::acquire(&dir).expect("first lock succeeds");
        let err = DirLock::acquire(&dir).expect_err("second lock must fail");
        assert!(matches!(err, DbError::Io(ref e) if e.kind() == std::io::ErrorKind::WouldBlock));
        drop(lock1);
        let lock2 = DirLock::acquire(&dir).expect("lock succeeds after drop");
        drop(lock2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn direct_os_storage_reads_exact_bytes_with_aligned_buffer() {
        let dir = std::env::temp_dir().join(format!(
            "bloodydb_direct_io_test_{}_{}",
            std::process::id(),
            SystemClock.now_ns()
        ));
        let path = dir.join("payload.bin");
        let payload: Vec<u8> = (0..5000).map(|i| (i % 251) as u8).collect();
        let dio = DirectOsStorageIo::new(DirectIoConfig::default());
        dio.write_at(&path, 0, &payload).unwrap();
        dio.sync_file(&path).unwrap();
        let read_back = dio.read_all(&path).unwrap();
        assert_eq!(read_back, payload);
        let _ = fs::remove_dir_all(&dir);
    }
}
