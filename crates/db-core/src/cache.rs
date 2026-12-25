//! Userspace S3-FIFO page cache (Yang et al., SOSP '23) and `CachedStorageIo` wrapper.
//!
//! Architecture:
//! - **Small FIFO queue (10% capacity)**: new pages enter here unless already present in the Ghost queue.
//! - **Main FIFO queue (90% capacity)**: promoted pages (frequency >= 1 on eviction from Small, or
//!   re-admitted via Ghost queue hit) reside here with bounded frequency counters (`0..=3`).
//! - **Ghost FIFO queue (90% capacity, keys only)**: remembers recently evicted Small-queue keys
//!   to achieve scan resistance while quickly promoting hot one-hit-then-reused pages.

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::Hash;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use db_primitives::IndexBacking;

use crate::error::Result;
use crate::io::StorageIo;

/// Snapshot of cache hit/miss/eviction counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub ghost_hits: u64,
    pub resident_bytes: usize,
    pub resident_entries: usize,
}

impl CacheStats {
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

#[derive(Debug, Clone)]
struct Entry<V> {
    value: V,
    size_bytes: usize,
    freq: u8,
}

/// Scan-resistant userspace S3-FIFO cache parameterized by key `K` and value `V`.
#[derive(Debug)]
pub struct S3FifoCache<K: Eq + Hash + Clone, V> {
    small_cap_bytes: usize,
    main_cap_bytes: usize,
    ghost_cap_entries: usize,
    small_bytes: usize,
    main_bytes: usize,
    small: VecDeque<K>,
    main: VecDeque<K>,
    ghost: VecDeque<K>,
    ghost_set: HashSet<K>,
    entries: HashMap<K, Entry<V>>,
    stats: CacheStats,
}

impl<K: Eq + Hash + Clone, V: Clone> S3FifoCache<K, V> {
    /// Creates an S3-FIFO cache with total byte budget `capacity_bytes`.
    #[must_use]
    pub fn new(capacity_bytes: usize) -> Self {
        let total = capacity_bytes.max(1024);
        let small_cap_bytes = (total / 10).max(256);
        let main_cap_bytes = total.saturating_sub(small_cap_bytes).max(512);
        let ghost_cap_entries = (total / 4096).clamp(64, 65_536);
        Self {
            small_cap_bytes,
            main_cap_bytes,
            ghost_cap_entries,
            small_bytes: 0,
            main_bytes: 0,
            small: VecDeque::new(),
            main: VecDeque::new(),
            ghost: VecDeque::new(),
            ghost_set: HashSet::new(),
            entries: HashMap::new(),
            stats: CacheStats::default(),
        }
    }

    /// Returns a cloned value on hit and increments its saturating frequency counter (max 3).
    pub fn get(&mut self, key: &K) -> Option<V> {
        if let Some(entry) = self.entries.get_mut(key) {
            entry.freq = entry.freq.saturating_add(1).min(3);
            self.stats.hits += 1;
            Some(entry.value.clone())
        } else {
            self.stats.misses += 1;
            None
        }
    }

    /// Inserts or updates `(key, value)` with accounted size `size_bytes`.
    pub fn insert(&mut self, key: K, value: V, size_bytes: usize) {
        let size = size_bytes.max(1);
        let total_cap = self.small_cap_bytes + self.main_cap_bytes;
        if size > total_cap {
            return;
        }
        if let Some(existing) = self.entries.get_mut(&key) {
            existing.value = value;
            existing.freq = existing.freq.saturating_add(1).min(3);
            return;
        }

        let in_ghost = self.ghost_set.remove(&key);
        if in_ghost {
            self.stats.ghost_hits += 1;
            self.entries.insert(
                key.clone(),
                Entry {
                    value,
                    size_bytes: size,
                    freq: 0,
                },
            );
            self.main.push_back(key);
            self.main_bytes += size;
            self.evict_main_if_needed();
        } else {
            self.entries.insert(
                key.clone(),
                Entry {
                    value,
                    size_bytes: size,
                    freq: 0,
                },
            );
            self.small.push_back(key);
            self.small_bytes += size;
            self.evict_small_if_needed();
        }
        self.refresh_resident_stats();
    }

    /// Removes `key` from resident state (used on file mutation/unlink).
    pub fn invalidate(&mut self, key: &K) {
        if let Some(entry) = self.entries.remove(key) {
            if let Some(pos) = self.small.iter().position(|k| k == key) {
                self.small.remove(pos);
                self.small_bytes = self.small_bytes.saturating_sub(entry.size_bytes);
            } else if let Some(pos) = self.main.iter().position(|k| k == key) {
                self.main.remove(pos);
                self.main_bytes = self.main_bytes.saturating_sub(entry.size_bytes);
            }
            self.refresh_resident_stats();
        }
    }

    /// Clears all resident entries whose keys satisfy `predicate`.
    pub fn invalidate_where<F: Fn(&K) -> bool>(&mut self, predicate: F) {
        let keys: Vec<K> = self
            .entries
            .keys()
            .filter(|k| predicate(k))
            .cloned()
            .collect();
        for k in keys {
            self.invalidate(&k);
        }
    }

    #[must_use]
    pub fn stats(&self) -> CacheStats {
        self.stats
    }

    fn evict_small_if_needed(&mut self) {
        while self.small_bytes > self.small_cap_bytes {
            let Some(k) = self.small.pop_front() else {
                self.small_bytes = 0;
                break;
            };
            let Some(entry) = self.entries.get_mut(&k) else {
                continue;
            };
            let sz = entry.size_bytes;
            self.small_bytes = self.small_bytes.saturating_sub(sz);
            if entry.freq > 0 {
                entry.freq = 0;
                self.main.push_back(k);
                self.main_bytes += sz;
                self.evict_main_if_needed();
            } else {
                self.entries.remove(&k);
                self.stats.evictions += 1;
                self.record_ghost(k);
            }
        }
    }

    fn evict_main_if_needed(&mut self) {
        while self.main_bytes > self.main_cap_bytes {
            let Some(k) = self.main.pop_front() else {
                self.main_bytes = 0;
                break;
            };
            let Some(entry) = self.entries.get_mut(&k) else {
                continue;
            };
            let sz = entry.size_bytes;
            if entry.freq > 0 {
                entry.freq -= 1;
                self.main.push_back(k);
            } else {
                self.entries.remove(&k);
                self.main_bytes = self.main_bytes.saturating_sub(sz);
                self.stats.evictions += 1;
            }
        }
    }

    fn record_ghost(&mut self, key: K) {
        if self.ghost_set.insert(key.clone()) {
            self.ghost.push_back(key);
            while self.ghost.len() > self.ghost_cap_entries {
                if let Some(old) = self.ghost.pop_front() {
                    self.ghost_set.remove(&old);
                }
            }
        }
    }

    fn refresh_resident_stats(&mut self) {
        self.stats.resident_bytes = self.small_bytes + self.main_bytes;
        self.stats.resident_entries = self.entries.len();
    }
}

/// `StorageIo` decorator backed by a userspace S3-FIFO page cache for immutable reads.
#[derive(Debug, Clone)]
pub struct CachedStorageIo<S: StorageIo> {
    inner: S,
    cache: Arc<Mutex<S3FifoCache<PathBuf, Arc<[u8]>>>>,
}

impl<S: StorageIo> CachedStorageIo<S> {
    #[must_use]
    pub fn new(inner: S, capacity_bytes: usize) -> Self {
        Self {
            inner,
            cache: Arc::new(Mutex::new(S3FifoCache::new(capacity_bytes))),
        }
    }

    #[must_use]
    pub fn stats(&self) -> CacheStats {
        self.cache.lock().expect("cache lock poisoned").stats()
    }

    #[must_use]
    pub fn inner(&self) -> &S {
        &self.inner
    }
}

impl<S: StorageIo> StorageIo for CachedStorageIo<S> {
    fn read_all(&self, path: &Path) -> Result<Vec<u8>> {
        {
            let mut guard = self.cache.lock().expect("cache lock poisoned");
            if let Some(hit) = guard.get(&path.to_path_buf()) {
                return Ok(hit.to_vec());
            }
        }
        let bytes = self.inner.read_all(path)?;
        let len = bytes.len();
        let arc: Arc<[u8]> = Arc::from(bytes.clone());
        let mut guard = self.cache.lock().expect("cache lock poisoned");
        guard.insert(path.to_path_buf(), arc, len);
        Ok(bytes)
    }

    fn write_at(&self, path: &Path, offset: u64, data: &[u8]) -> Result<()> {
        self.inner.write_at(path, offset, data)?;
        let mut guard = self.cache.lock().expect("cache lock poisoned");
        guard.invalidate(&path.to_path_buf());
        Ok(())
    }

    fn set_len(&self, path: &Path, len: u64) -> Result<()> {
        self.inner.set_len(path, len)?;
        let mut guard = self.cache.lock().expect("cache lock poisoned");
        guard.invalidate(&path.to_path_buf());
        Ok(())
    }

    fn sync_file(&self, path: &Path) -> Result<()> {
        self.inner.sync_file(path)
    }

    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }

    fn map_readonly(&self, path: &Path) -> Result<IndexBacking> {
        self.inner.map_readonly(path)
    }

    fn remove_dir_all(&self, path: &Path) -> Result<()> {
        self.inner.remove_dir_all(path)?;
        let prefix = path.to_path_buf();
        let mut guard = self.cache.lock().expect("cache lock poisoned");
        guard.invalidate_where(|k| k.starts_with(&prefix));
        Ok(())
    }

    fn remove_file(&self, path: &Path) -> Result<()> {
        self.inner.remove_file(path)?;
        let mut guard = self.cache.lock().expect("cache lock poisoned");
        guard.invalidate(&path.to_path_buf());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::MemoryStorageIo;

    #[test]
    fn s3_fifo_preserves_hot_working_set_during_sequential_scan() {
        let mut cache: S3FifoCache<u64, Vec<u8>> = S3FifoCache::new(10_240);
        let page = vec![0xABu8; 512];

        for k in 0..8u64 {
            cache.insert(k, page.clone(), page.len());
            assert!(cache.get(&k).is_some());
            assert!(cache.get(&k).is_some());
        }

        for k in 1_000..1_200u64 {
            cache.insert(k, page.clone(), page.len());
        }

        let mut hot_hits = 0usize;
        for k in 0..8u64 {
            if cache.get(&k).is_some() {
                hot_hits += 1;
            }
        }
        assert!(
            hot_hits >= 6,
            "expected scan-resistant S3-FIFO to retain hot keys, got {hot_hits}/8"
        );
    }

    #[test]
    fn cached_storage_io_serves_hits_and_invalidates_on_write() {
        let mem = Arc::new(MemoryStorageIo::new());
        let cached = CachedStorageIo::new(mem, 64 * 1024);
        let p = PathBuf::from("/seg/0001.records.bin");

        cached.write_at(&p, 0, b"v1-data").unwrap();
        assert_eq!(cached.read_all(&p).unwrap(), b"v1-data");
        assert_eq!(cached.read_all(&p).unwrap(), b"v1-data");
        assert_eq!(cached.stats().misses, 1);
        assert_eq!(cached.stats().hits, 1);

        cached.write_at(&p, 0, b"v2-updated").unwrap();
        assert_eq!(cached.read_all(&p).unwrap(), b"v2-updated");
        assert_eq!(cached.stats().misses, 2);
    }
}
