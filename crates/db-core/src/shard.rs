//! Shard-local storage engine wiring WAL group commit, MVCC memtable, `MANIFEST`,
//! zero-copy MVCC branching, and non-destructive agent safety guardrails.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{DbError, Result};
use crate::io::{Clock, DirLock, StorageIo};
use crate::manifest::{ManifestLog, ManifestOp, ManifestState, SegmentRef};
use crate::wal::Durability;
use db_primitives::roaring::RoaringBitmap;

use crate::memtable::{hash_attr, MemFilter, Memtable};
use crate::record::{branch_flags, BranchId, BranchPolicy, Record, MAIN_BRANCH_ID};
use crate::segment::{write_segment, SegmentInput, SegmentReader};
use crate::wal::{
    recover_wal_file, wal_has_frames, WalFileHeader, WalFrame, WalOp, WalWriter, WAL_VERSION,
};

/// Compact binary mutation payload encoded inside WAL frames via `postcard`.
#[derive(Debug, Clone, Serialize, Deserialize)]
enum WalPayload {
    Put(Box<Record>),
    Delete { record_id: u64, created_at_ns: u64 },
}

struct BranchRuntime<S: StorageIo> {
    manifest: ManifestLog<S>,
    wal: WalWriter<S>,
    /// Sequence of the WAL `wal` appends to; at or after `MANIFEST`'s `wal_file_seq`.
    wal_seq: u64,
    memtable: Memtable,
    /// Flushed immutable segments created by this branch, ordered newest-first (`max_lsn` descending).
    segments: Vec<SegmentReader>,
    /// Parent immutable segments pinned at `fork_lsn` so parent compaction GC never unlinks them.
    /// Kept separate from `segments` so older pinned snapshots never shadow newer parent writes
    /// with `lsn <= fork_lsn`.
    pinned_segments: Vec<SegmentReader>,
}

impl<S: StorageIo> BranchRuntime<S> {
    #[inline]
    fn durable_lsn(&self) -> u64 {
        self.wal.durable_lsn()
    }

    #[inline]
    fn policy(&self) -> BranchPolicy {
        self.manifest.state().policy
    }
}

/// Summary returned by an L0 -> L1 segment compaction pass with branch-aware union GC.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionReport {
    pub output_segment: Option<SegmentRef>,
    pub compacted_segment_ids: Vec<u64>,
    pub unlinked_segment_ids: Vec<u64>,
    pub preserved_pinned_segment_ids: Vec<u64>,
    pub dropped_tombstones: u32,
    pub dropped_expired: u32,
    pub deduplicated_versions: u32,
}

/// Storage tier holding a visible record returned by a layered branch scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowSource {
    Memtable {
        branch_id: BranchId,
        row_idx: u32,
    },
    Segment {
        branch_id: BranchId,
        segment_id: u64,
        row_idx: u32,
    },
}

/// Lightweight metadata handle returned by Stage 1 without decoding `Record` payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisibleMeta {
    pub record_id: u64,
    pub lsn: u64,
    pub created_at_ns: u64,
    pub source: RowSource,
}

/// Visible record paired with its backing storage tier (memtable or flushed `mmap` segment).
#[derive(Debug, Clone)]
pub struct VisibleRecord {
    pub record: Record,
    pub source: RowSource,
}

/// Thread-per-core shard engine managing `main` and zero-copy MVCC child branches.
pub struct ShardEngine<S: StorageIo + Clone, C: Clock> {
    io: S,
    clock: C,
    root: PathBuf,
    shard_id: u16,
    _dir_lock: DirLock,
    branches: HashMap<BranchId, BranchRuntime<S>>,
    next_branch_id: BranchId,
    next_segment_id: u64,
    durability: Durability,
}

impl<S: StorageIo + Clone, C: Clock> ShardEngine<S, C> {
    /// Opens or creates a shard, acquiring an exclusive directory lock, recovering `main` and all
    /// active child branches from their `MANIFEST`s, immutable segments, and WAL tails, and
    /// reclaiming expired branches.
    pub fn open(
        io: S,
        clock: C,
        root: PathBuf,
        shard_id: u16,
        main_policy: BranchPolicy,
    ) -> Result<Self> {
        let dir_lock = io.try_lock_dir(&root)?;
        let main = Self::open_branch_runtime(&io, &clock, &root, shard_id, main_policy)?;
        let child_ids: Vec<BranchId> = main
            .manifest
            .state()
            .active_child_branches
            .iter()
            .copied()
            .collect();
        let mut max_seg_id = main
            .manifest
            .state()
            .active_segments
            .keys()
            .chain(main.manifest.state().pinned_segments.keys())
            .copied()
            .max()
            .unwrap_or(0);
        let max_branch_id = main.manifest.state().max_child_branch_id;
        let mut branches = HashMap::new();
        branches.insert(MAIN_BRANCH_ID, main);

        for child_id in child_ids {
            if child_id == MAIN_BRANCH_ID {
                continue;
            }
            let child_mpath = Self::manifest_path(&root, shard_id, child_id);
            if !io.exists(&child_mpath) {
                continue;
            }
            let default_child_policy = BranchPolicy {
                branch_id: child_id,
                parent_branch_id: MAIN_BRANCH_ID,
                fork_lsn: 0,
                created_at_ns: 0,
                expires_at_ns: 0,
                tombstone_retention_ns: 0,
                flags: 0,
            };
            let child =
                Self::open_branch_runtime(&io, &clock, &root, shard_id, default_child_policy)?;
            let child_max_seg = child
                .manifest
                .state()
                .active_segments
                .keys()
                .chain(child.manifest.state().pinned_segments.keys())
                .copied()
                .max()
                .unwrap_or(0);
            max_seg_id = max_seg_id.max(child_max_seg);
            branches.insert(child_id, child);
        }

        let mut engine = Self {
            io,
            clock,
            root,
            shard_id,
            _dir_lock: dir_lock,
            branches,
            next_branch_id: max_branch_id + 1,
            next_segment_id: max_seg_id + 1,
            durability: Durability::Full,
        };
        let _ = engine.reclaim_expired_branches()?;
        Ok(engine)
    }

    fn manifest_path(root: &Path, shard_id: u16, branch_id: BranchId) -> PathBuf {
        root.join(format!("shard_{shard_id}_branch_{branch_id}.manifest"))
    }

    fn wal_path(root: &Path, shard_id: u16, branch_id: BranchId, file_seq: u64) -> PathBuf {
        root.join(format!("wal_{shard_id}_b{branch_id}_{file_seq}.log"))
    }

    fn segment_dir(root: &Path, shard_id: u16, segment_id: u64) -> PathBuf {
        root.join(format!("seg_{shard_id}_{segment_id}"))
    }

    fn open_branch_runtime(
        io: &S,
        clock: &C,
        root: &Path,
        shard_id: u16,
        default_policy: BranchPolicy,
    ) -> Result<BranchRuntime<S>> {
        let mpath = Self::manifest_path(root, shard_id, default_policy.branch_id);
        let manifest = ManifestLog::open_or_create(io.clone(), mpath, default_policy)?;
        let policy = manifest.state().policy;
        let checkpoint_lsn = manifest.state().checkpoint_lsn;

        // Open all active immutable Segment Bundles recorded in MANIFEST (newest-first).
        let mut seg_refs: Vec<SegmentRef> =
            manifest.state().active_segments.values().copied().collect();
        seg_refs.sort_unstable_by(|a, b| {
            b.max_lsn
                .cmp(&a.max_lsn)
                .then(b.segment_id.cmp(&a.segment_id))
        });
        let mut segments = Vec::with_capacity(seg_refs.len());
        for seg_ref in seg_refs {
            let dir = Self::segment_dir(root, shard_id, seg_ref.segment_id);
            segments.push(SegmentReader::open(io, &dir)?);
        }

        // Open all parent-pinned immutable Segment Bundles recorded in MANIFEST (newest-first).
        let mut pin_refs: Vec<SegmentRef> =
            manifest.state().pinned_segments.values().copied().collect();
        pin_refs.sort_unstable_by(|a, b| {
            b.max_lsn
                .cmp(&a.max_lsn)
                .then(b.segment_id.cmp(&a.segment_id))
        });
        let mut pinned_segments = Vec::with_capacity(pin_refs.len());
        for seg_ref in pin_refs {
            let dir = Self::segment_dir(root, shard_id, seg_ref.segment_id);
            pinned_segments.push(SegmentReader::open(io, &dir)?);
        }

        let mut wal_seq = manifest.state().wal_file_seq;
        let wal_base_lsn = manifest.state().wal_base_lsn;
        let mut wpath = Self::wal_path(root, shard_id, policy.branch_id, wal_seq);
        let mut memtable = Memtable::new();

        let wal = if io.exists(&wpath) {
            let mut prev_lsn = wal_base_lsn.saturating_sub(1);
            loop {
                let next_path = Self::wal_path(root, shard_id, policy.branch_id, wal_seq + 1);
                let is_final = !wal_has_frames(io, &next_path)?;
                let report = recover_wal_file(io, &wpath, prev_lsn, is_final)?;
                prev_lsn = report.last_valid_lsn;
                for frame in report.frames {
                    if frame.lsn <= checkpoint_lsn {
                        continue;
                    }
                    Self::replay_frame(&mut memtable, frame)?;
                }
                if is_final {
                    break WalWriter::open_at(io.clone(), wpath, report.valid_end_offset, prev_lsn);
                }
                wal_seq += 1;
                wpath = next_path;
            }
        } else {
            let hdr = WalFileHeader {
                version: WAL_VERSION,
                shard_id,
                flags: 0,
                file_seq: wal_seq,
                base_lsn: wal_base_lsn,
                created_at_ns: clock.now_ns(),
            };
            WalWriter::create(io.clone(), wpath, hdr)?
        };

        Ok(BranchRuntime {
            manifest,
            wal,
            wal_seq,
            memtable,
            segments,
            pinned_segments,
        })
    }

    fn replay_frame(memtable: &mut Memtable, frame: WalFrame) -> Result<()> {
        match frame.op {
            WalOp::Put => {
                let WalPayload::Put(mut rec) = postcard::from_bytes(&frame.payload)
                    .map_err(|e| DbError::Codec(format!("wal put decode: {e}")))?
                else {
                    return Err(DbError::Codec("wal op/payload mismatch (Put)".to_owned()));
                };
                rec.lsn = frame.lsn;
                memtable.put(*rec);
            }
            WalOp::Delete => {
                let WalPayload::Delete {
                    record_id,
                    created_at_ns,
                } = postcard::from_bytes(&frame.payload)
                    .map_err(|e| DbError::Codec(format!("wal delete decode: {e}")))?
                else {
                    return Err(DbError::Codec(
                        "wal op/payload mismatch (Delete)".to_owned(),
                    ));
                };
                memtable.delete(record_id, frame.lsn, created_at_ns);
            }
            WalOp::BatchCommit | WalOp::Checkpoint | WalOp::SegCommit => {}
        }
        Ok(())
    }

    fn ensure_writable(branch: &BranchRuntime<S>) -> Result<()> {
        let policy = branch.policy();
        if (policy.flags & branch_flags::READ_ONLY) != 0 {
            return Err(DbError::ReadOnlyBranch(policy.branch_id));
        }
        Ok(())
    }

    /// Durable single-record write to `branch_id`, returning its assigned LSN.
    pub fn put(&mut self, branch_id: BranchId, record: Record) -> Result<u64> {
        self.put_batch(branch_id, vec![record])
    }

    /// Group-committed batch write to `branch_id` (single WAL write + `fdatasync`).
    pub fn put_batch(&mut self, branch_id: BranchId, records: Vec<Record>) -> Result<u64> {
        let branch = self
            .branches
            .get_mut(&branch_id)
            .ok_or(DbError::BranchNotFound(branch_id))?;
        Self::ensure_writable(branch)?;
        if records.is_empty() {
            return Ok(branch.durable_lsn());
        }

        let mut staged_records = Vec::with_capacity(records.len());
        let last_idx = records.len() - 1;
        for (idx, mut rec) in records.into_iter().enumerate() {
            let flags = if idx == last_idx { 1 } else { 0 };
            let encoded = postcard::to_allocvec(&WalPayload::Put(Box::new(rec.clone())))
                .map_err(|e| DbError::Codec(format!("wal put encode: {e}")))?;
            let lsn = branch.wal.stage_record(WalOp::Put, flags, encoded)?;
            rec.lsn = lsn;
            staged_records.push(rec);
        }

        let durable_lsn = branch.wal.commit_batch()?;
        for rec in staged_records {
            branch.memtable.put(rec);
        }
        Ok(durable_lsn)
    }

    /// Durable MVCC soft-delete tombstone on `branch_id`.
    pub fn delete(&mut self, branch_id: BranchId, record_id: u64) -> Result<u64> {
        let now_ns = self.clock.now_ns();
        let branch = self
            .branches
            .get_mut(&branch_id)
            .ok_or(DbError::BranchNotFound(branch_id))?;
        Self::ensure_writable(branch)?;

        let encoded = postcard::to_allocvec(&WalPayload::Delete {
            record_id,
            created_at_ns: now_ns,
        })
        .map_err(|e| DbError::Codec(format!("wal delete encode: {e}")))?;
        let lsn = branch.wal.stage_record(WalOp::Delete, 1, encoded)?;
        branch.wal.commit_batch()?;
        branch.memtable.delete(record_id, lsn, now_ns);
        Ok(lsn)
    }

    /// Destructive branch truncation guarded by `BranchPolicy::blocks_destructive()`.
    pub fn truncate_branch(&mut self, branch_id: BranchId, admin_override: bool) -> Result<()> {
        let branch = self
            .branches
            .get_mut(&branch_id)
            .ok_or(DbError::BranchNotFound(branch_id))?;
        Self::ensure_writable(branch)?;
        if branch.policy().blocks_destructive() && !admin_override {
            return Err(DbError::DestructiveBlocked {
                branch_id,
                op: "truncate_branch",
            });
        }
        branch.memtable = Memtable::new();
        Ok(())
    }

    /// Instant O(1) zero-copy MVCC branch fork at `parent.durable_lsn()`, pinning any parent
    /// immutable segments needed at `fork_lsn` in the child's `MANIFEST` so parent compaction
    /// union GC never unlinks them while the branch is alive.
    ///
    /// If `parent`'s memtable has unflushed writes, flushes it into an immutable L0 segment
    /// first so subsequent overwrites, deletes, flushes, or compactions on `parent` can never
    /// discard versions visible at `fork_lsn`.
    pub fn create_branch(
        &mut self,
        parent_branch_id: BranchId,
        expires_at_ns: u64,
        protected_prod: bool,
    ) -> Result<BranchId> {
        let needs_flush = self
            .branches
            .get(&parent_branch_id)
            .ok_or(DbError::BranchNotFound(parent_branch_id))?
            .memtable
            .entry_count()
            > 0;
        if needs_flush {
            let _ = self.flush_memtable(parent_branch_id)?;
        }

        let (fork_lsn, parent_pinned) = {
            let parent = self
                .branches
                .get(&parent_branch_id)
                .ok_or(DbError::BranchNotFound(parent_branch_id))?;
            let flsn = parent.durable_lsn();
            let pinned: Vec<SegmentRef> = parent
                .manifest
                .state()
                .active_segments
                .values()
                .copied()
                .filter(|s| s.min_lsn <= flsn)
                .collect();
            (flsn, pinned)
        };

        // A crash in `create_branch` or `drop_branch` can leave a child manifest that `main` does
        // not name. Reusing its ID would adopt that policy and WAL, so skip past it.
        while self.io.exists(&Self::manifest_path(
            &self.root,
            self.shard_id,
            self.next_branch_id,
        )) {
            self.next_branch_id += 1;
        }
        let branch_id = self.next_branch_id;
        self.next_branch_id += 1;

        let flags = if protected_prod {
            branch_flags::PROTECTED_PROD
        } else {
            branch_flags::ALLOW_DESTRUCTIVE
        };
        let policy = BranchPolicy {
            branch_id,
            parent_branch_id,
            fork_lsn,
            created_at_ns: self.clock.now_ns(),
            expires_at_ns,
            tombstone_retention_ns: 0,
            flags,
        };
        let mut rt =
            Self::open_branch_runtime(&self.io, &self.clock, &self.root, self.shard_id, policy)?;
        for seg_ref in parent_pinned {
            if !rt
                .manifest
                .state()
                .pinned_segments
                .contains_key(&seg_ref.segment_id)
            {
                rt.manifest.append(ManifestOp::PinSegment(seg_ref))?;
                let dir = Self::segment_dir(&self.root, self.shard_id, seg_ref.segment_id);
                rt.pinned_segments
                    .push(SegmentReader::open(&self.io, &dir)?);
            }
        }
        rt.wal.set_durability(self.durability);
        rt.pinned_segments.sort_unstable_by(|a, b| {
            b.meta
                .max_lsn
                .cmp(&a.meta.max_lsn)
                .then(b.meta.segment_id.cmp(&a.meta.segment_id))
        });
        // Register the child branch in `main`'s MANIFEST AFTER the child manifest is durable.
        if let Some(main) = self.branches.get_mut(&MAIN_BRANCH_ID) {
            main.manifest.append(ManifestOp::AddBranch { branch_id })?;
        }
        self.branches.insert(branch_id, rt);
        Ok(branch_id)
    }

    /// How far a write has got when it is acknowledged, on every branch. The default is
    /// [`Durability::Full`]; going back to it syncs what was written in the meantime.
    pub fn set_durability(&mut self, durability: Durability) -> Result<()> {
        if durability == Durability::Full && self.durability != Durability::Full {
            self.sync()?;
        }
        self.durability = durability;
        for branch in self.branches.values_mut() {
            branch.wal.set_durability(durability);
        }
        Ok(())
    }

    /// Puts every acknowledged write on stable storage.
    pub fn sync(&mut self) -> Result<()> {
        for branch in self.branches.values() {
            branch.wal.sync()?;
        }
        Ok(())
    }

    /// Drops a non-`main` child branch and runs branch-aware union GC to unlink any segment
    /// bundles that were exclusively pinned by that branch. Returns unlinked `segment_id`s.
    /// A branch with child branches is refused: they read its data through it.
    pub fn drop_branch(&mut self, branch_id: BranchId) -> Result<Vec<u64>> {
        if branch_id == MAIN_BRANCH_ID {
            return Err(DbError::DestructiveBlocked {
                branch_id,
                op: "drop_branch",
            });
        }
        if let Some(child_id) = self.first_child(branch_id) {
            return Err(DbError::BranchHasChildren {
                branch_id,
                child_id,
            });
        }
        let removed = self
            .branches
            .remove(&branch_id)
            .ok_or(DbError::BranchNotFound(branch_id))?;
        let candidate_ids: Vec<u64> = removed
            .manifest
            .state()
            .active_segments
            .keys()
            .chain(removed.manifest.state().pinned_segments.keys())
            .copied()
            .collect();
        // From 1, not the manifest's `wal_file_seq`: a flush that crashed before unlinking the WAL
        // it replaced leaves it behind, and nothing else would reclaim it.
        let old_wal_seqs = 1..=removed.wal_seq;
        let old_manifest_path = removed.manifest.path().to_path_buf();
        drop(removed);

        // Deregister from `main`'s MANIFEST BEFORE unlinking child files for crash safety.
        if let Some(main) = self.branches.get_mut(&MAIN_BRANCH_ID) {
            main.manifest.append(ManifestOp::DropBranch { branch_id })?;
        }
        for seq in old_wal_seqs {
            let path = Self::wal_path(&self.root, self.shard_id, branch_id, seq);
            self.io.remove_file(&path)?;
        }
        self.io.remove_file(&old_manifest_path)?;

        let referenced = self.union_referenced_segments();
        let mut unlinked = Vec::new();
        for seg_id in candidate_ids {
            if !referenced.contains(&seg_id) {
                let dir = Self::segment_dir(&self.root, self.shard_id, seg_id);
                self.io.remove_dir_all(&dir)?;
                unlinked.push(seg_id);
            }
        }
        Ok(unlinked)
    }

    /// The lowest-numbered branch forked from `branch_id`.
    fn first_child(&self, branch_id: BranchId) -> Option<BranchId> {
        self.branches
            .iter()
            .filter(|&(&id, br)| id != branch_id && br.policy().parent_branch_id == branch_id)
            .map(|(&id, _)| id)
            .min()
    }

    /// Returns the union of all `segment_id`s currently referenced across `main` and active branches.
    pub fn union_referenced_segments(&self) -> HashSet<u64> {
        let states: Vec<&ManifestState> =
            self.branches.values().map(|b| b.manifest.state()).collect();
        ManifestState::union_referenced_segments(&states)
    }

    /// Flushes `branch_id`'s active memtable into an immutable Segment Bundle (`ADB_SEG1`/`ADB_REC1`/`ADB_ROR1`),
    /// rotates to a fresh WAL file, durably records `AddSegment` + `WalRotate` in `MANIFEST`,
    /// swaps in a fresh memtable, and unlinks the superseded WAL file.
    pub fn flush_memtable(&mut self, branch_id: BranchId) -> Result<Option<SegmentRef>> {
        let (entries, prev_durable_lsn, prev_wal_seq) = {
            let branch = self
                .branches
                .get(&branch_id)
                .ok_or(DbError::BranchNotFound(branch_id))?;
            Self::ensure_writable(branch)?;
            (
                branch.memtable.export_latest_entries(),
                branch.durable_lsn(),
                branch.wal_seq,
            )
        };
        if entries.is_empty() {
            return Ok(None);
        }

        let segment_id = self.next_segment_id;
        self.next_segment_id += 1;

        let seg_dir = Self::segment_dir(&self.root, self.shard_id, segment_id);
        self.io.remove_dir_all(&seg_dir)?;
        let meta = write_segment(&self.io, &seg_dir, segment_id, 0, entries)?;

        let seg_ref = SegmentRef {
            segment_id,
            level: meta.level,
            min_lsn: meta.min_lsn,
            max_lsn: meta.max_lsn,
            record_count: meta.record_count,
        };
        let reader = SegmentReader::open(&self.io, &seg_dir)?;

        // Pre-create and sync the rotated WAL file BEFORE mutating MANIFEST for crash safety.
        let checkpoint_lsn = prev_durable_lsn.max(seg_ref.max_lsn);
        let next_wal_seq = prev_wal_seq + 1;
        let new_wal_path = Self::wal_path(&self.root, self.shard_id, branch_id, next_wal_seq);
        let new_wal_hdr = WalFileHeader {
            version: WAL_VERSION,
            shard_id: self.shard_id,
            flags: 0,
            file_seq: next_wal_seq,
            base_lsn: checkpoint_lsn + 1,
            created_at_ns: self.clock.now_ns(),
        };
        let new_wal = WalWriter::create(self.io.clone(), new_wal_path, new_wal_hdr)?;

        let old_wal_seqs = {
            let branch = self
                .branches
                .get_mut(&branch_id)
                .ok_or(DbError::BranchNotFound(branch_id))?;
            let first_wal_seq = branch.manifest.state().wal_file_seq;
            branch.manifest.append(ManifestOp::AddSegment(seg_ref))?;
            branch.manifest.append(ManifestOp::WalRotate {
                file_seq: next_wal_seq,
                checkpoint_lsn,
            })?;
            branch.wal = new_wal;
            branch.wal.set_durability(self.durability);
            branch.wal_seq = next_wal_seq;
            branch.segments.insert(0, reader);
            branch.memtable = Memtable::new();
            first_wal_seq..=prev_wal_seq
        };

        // Superseded WALs are no longer referenced by MANIFEST; unlink them to reclaim disk space.
        for seq in old_wal_seqs {
            let path = Self::wal_path(&self.root, self.shard_id, branch_id, seq);
            self.io.remove_file(&path)?;
        }
        Ok(Some(seg_ref))
    }

    /// Compacts L0 segments on `branch_id` into a deduplicated, TTL-pruned L1 Segment Bundle
    /// (requires at least 2 L0 segments) and runs branch-aware union GC so any old L0 segments
    /// still pinned by child branches are preserved on disk.
    pub fn compact_l0_to_l1(&mut self, branch_id: BranchId) -> Result<Option<CompactionReport>> {
        self.compact_level_to_target(branch_id, 0, 1, 2)
    }

    /// Compacts L1 (and existing L2) segments on `branch_id` into a single cold-tier-ready L2
    /// Segment Bundle (requires at least 1 L1 segment) with branch-aware union GC.
    pub fn compact_l1_to_l2(&mut self, branch_id: BranchId) -> Result<Option<CompactionReport>> {
        self.compact_level_to_target(branch_id, 1, 2, 1)
    }

    /// Returns the number of active segments on `branch_id` at `level`.
    pub fn segment_count_at_level(&self, branch_id: BranchId, level: u8) -> Result<usize> {
        Ok(self
            .branches
            .get(&branch_id)
            .ok_or(DbError::BranchNotFound(branch_id))?
            .segments
            .iter()
            .filter(|s| s.meta.level == level)
            .count())
    }

    fn compact_level_to_target(
        &mut self,
        branch_id: BranchId,
        trigger_level: u8,
        target_level: u8,
        min_trigger_segments: usize,
    ) -> Result<Option<CompactionReport>> {
        let _ = self.reclaim_expired_branches()?;
        let now_ns = self.clock.now_ns();
        let (
            compacted_ids,
            merged_entries,
            dropped_tombstones,
            dropped_expired,
            deduplicated_versions,
        ) = {
            let branch = self
                .branches
                .get(&branch_id)
                .ok_or(DbError::BranchNotFound(branch_id))?;
            Self::ensure_writable(branch)?;
            let trigger_count = branch
                .segments
                .iter()
                .filter(|s| s.meta.level == trigger_level)
                .count();
            if trigger_count < min_trigger_segments {
                return Ok(None);
            }

            // Compact all active segments on `branch_id` into a single fresh L1 bundle.
            // Dropping tombstones/expired rows is safe on `main` (no parent branch to shadow).
            let can_drop_tombstones = branch_id == MAIN_BRANCH_ID;
            let mut compacted_ids = Vec::with_capacity(branch.segments.len());
            // `branch.segments` is ordered newest-first; keep the highest-LSN entry per record_id.
            let mut latest_by_id: HashMap<u64, (u64, u64, bool, Option<Record>)> = HashMap::new();
            let mut deduped = 0u32;

            for seg in &branch.segments {
                compacted_ids.push(seg.meta.segment_id);
                for row_idx in 0..seg.meta.record_count {
                    let Some(meta) = seg.row_meta(row_idx) else {
                        continue;
                    };
                    let is_tombstone = meta.payload_len == 0;
                    if let Some(existing) = latest_by_id.get(&meta.record_id) {
                        if existing.0 >= meta.lsn {
                            deduped += 1;
                            continue;
                        }
                        deduped += 1;
                    }
                    let rec = if is_tombstone {
                        None
                    } else {
                        seg.decode_record(row_idx)?
                    };
                    latest_by_id.insert(
                        meta.record_id,
                        (meta.lsn, meta.expires_at_ns, is_tombstone, rec),
                    );
                }
            }

            let mut dropped_tombs = 0u32;
            let mut dropped_exp = 0u32;
            let mut entries = Vec::with_capacity(latest_by_id.len());
            for (record_id, (lsn, expires_at_ns, is_tombstone, record)) in latest_by_id {
                if is_tombstone {
                    if can_drop_tombstones {
                        dropped_tombs += 1;
                        continue;
                    }
                    entries.push(SegmentInput {
                        record_id,
                        lsn,
                        tombstone: true,
                        record: None,
                    });
                } else if expires_at_ns != 0 && expires_at_ns <= now_ns {
                    if can_drop_tombstones {
                        dropped_exp += 1;
                        continue;
                    }
                    entries.push(SegmentInput {
                        record_id,
                        lsn,
                        tombstone: true,
                        record: None,
                    });
                } else {
                    entries.push(SegmentInput {
                        record_id,
                        lsn,
                        tombstone: false,
                        record: record.map(std::sync::Arc::new),
                    });
                }
            }

            (compacted_ids, entries, dropped_tombs, dropped_exp, deduped)
        };

        // Materialize and sync the new target-level segment BEFORE mutating MANIFEST.
        let (output_segment, new_reader) = if merged_entries.is_empty() {
            (None, None)
        } else {
            let new_seg_id = self.next_segment_id;
            self.next_segment_id += 1;
            let seg_dir = Self::segment_dir(&self.root, self.shard_id, new_seg_id);
            self.io.remove_dir_all(&seg_dir)?;
            let meta = write_segment(&self.io, &seg_dir, new_seg_id, target_level, merged_entries)?;
            let seg_ref = SegmentRef {
                segment_id: new_seg_id,
                level: target_level,
                min_lsn: meta.min_lsn,
                max_lsn: meta.max_lsn,
                record_count: meta.record_count,
            };
            let reader = SegmentReader::open(&self.io, &seg_dir)?;
            (Some(seg_ref), Some(reader))
        };

        // Atomically advance MANIFEST (AddSegment L1 first, then DropSegment old L0s).
        let compacted_set: HashSet<u64> = compacted_ids.iter().copied().collect();
        {
            let branch = self
                .branches
                .get_mut(&branch_id)
                .ok_or(DbError::BranchNotFound(branch_id))?;
            if let Some(seg_ref) = output_segment {
                branch.manifest.append(ManifestOp::AddSegment(seg_ref))?;
            }
            for &old_id in &compacted_ids {
                branch
                    .manifest
                    .append(ManifestOp::DropSegment { segment_id: old_id })?;
            }
            branch
                .segments
                .retain(|s| !compacted_set.contains(&s.meta.segment_id));
            if let Some(reader) = new_reader {
                branch.segments.push(reader);
            }
            branch.segments.sort_unstable_by(|a, b| {
                b.meta
                    .max_lsn
                    .cmp(&a.meta.max_lsn)
                    .then(b.meta.segment_id.cmp(&a.meta.segment_id))
            });
        }

        // Branch-aware union GC: unlink only segments no longer referenced by any branch MANIFEST.
        let referenced = self.union_referenced_segments();
        let mut unlinked_segment_ids = Vec::new();
        let mut preserved_pinned_segment_ids = Vec::new();
        for &old_id in &compacted_ids {
            if referenced.contains(&old_id) {
                preserved_pinned_segment_ids.push(old_id);
            } else {
                let dir = Self::segment_dir(&self.root, self.shard_id, old_id);
                self.io.remove_dir_all(&dir)?;
                unlinked_segment_ids.push(old_id);
            }
        }

        Ok(Some(CompactionReport {
            output_segment,
            compacted_segment_ids: compacted_ids,
            unlinked_segment_ids,
            preserved_pinned_segment_ids,
            dropped_tombstones,
            dropped_expired,
            deduplicated_versions,
        }))
    }

    /// Returns active immutable `SegmentReader`s for `branch_id` (newest-first).
    pub fn segments(&self, branch_id: BranchId) -> Result<&[SegmentReader]> {
        Ok(&self
            .branches
            .get(&branch_id)
            .ok_or(DbError::BranchNotFound(branch_id))?
            .segments)
    }

    /// Looks up an active immutable `SegmentReader` by `(branch_id, segment_id)`.
    pub fn segment_by_id(&self, branch_id: BranchId, segment_id: u64) -> Option<&SegmentReader> {
        let branch = self.branches.get(&branch_id)?;
        branch
            .segments
            .iter()
            .chain(branch.pinned_segments.iter())
            .find(|s| s.meta.segment_id == segment_id)
    }

    /// Returns the approximate byte size of `branch_id`'s active memtable.
    pub fn memtable_approx_bytes(&self, branch_id: BranchId) -> Result<usize> {
        Ok(self
            .branches
            .get(&branch_id)
            .ok_or(DbError::BranchNotFound(branch_id))?
            .memtable
            .approx_bytes())
    }

    /// Returns the number of uncompacted L0 segments currently active on `branch_id`.
    pub fn l0_segment_count(&self, branch_id: BranchId) -> Result<usize> {
        Ok(self
            .branches
            .get(&branch_id)
            .ok_or(DbError::BranchNotFound(branch_id))?
            .segments
            .iter()
            .filter(|s| s.meta.level == 0)
            .count())
    }

    /// Layered MVCC point lookup across active memtable + flushed immutable `SegmentReader`s
    /// walking `branch_id -> parent_branch_id` up to `main`.
    pub fn get_owned(
        &self,
        branch_id: BranchId,
        record_id: u64,
        snapshot_lsn: Option<u64>,
    ) -> Result<Option<Record>> {
        let now_ns = self.clock.now_ns();
        let mut cur_id = branch_id;
        let mut effective_lsn = snapshot_lsn;
        // Track the highest-LSN hit from parent-pinned segments so older pinned snapshots
        // never shadow newer writes still living in `parent`'s memtable or segments.
        let mut best_pinned: Option<(u64, bool, BranchId, u64, u32)> = None;

        loop {
            let branch = self
                .branches
                .get(&cur_id)
                .ok_or(DbError::BranchNotFound(cur_id))?;
            let snap = effective_lsn.unwrap_or_else(|| branch.durable_lsn());

            if let Some(res) = branch.memtable.get(record_id, snap, now_ns) {
                if let Some((pin_lsn, pin_dead, pin_branch, pin_seg, pin_row)) = best_pinned {
                    let Some(r) = res else {
                        return Ok(None);
                    };
                    if pin_lsn > r.lsn {
                        if pin_dead {
                            return Ok(None);
                        }
                        return match self.segment_by_id(pin_branch, pin_seg) {
                            Some(seg) => seg.decode_record(pin_row),
                            None => Ok(None),
                        };
                    }
                }
                return Ok(res.cloned());
            }

            for seg in &branch.segments {
                if let Some((row_idx, is_tombstone)) = seg.find_row_at(record_id, snap) {
                    if let Some(meta) = seg.row_meta(row_idx) {
                        let dead = is_tombstone
                            || (meta.expires_at_ns != 0 && meta.expires_at_ns <= now_ns);
                        if let Some((pin_lsn, pin_dead, pin_branch, pin_seg, pin_row)) = best_pinned
                        {
                            if pin_lsn > meta.lsn {
                                if pin_dead {
                                    return Ok(None);
                                }
                                return match self.segment_by_id(pin_branch, pin_seg) {
                                    Some(pseg) => pseg.decode_record(pin_row),
                                    None => Ok(None),
                                };
                            }
                        }
                        if dead {
                            return Ok(None);
                        }
                        return seg.decode_record(row_idx);
                    }
                }
            }

            for seg in &branch.pinned_segments {
                if let Some((row_idx, is_tombstone)) = seg.find_row_at(record_id, snap) {
                    if let Some(meta) = seg.row_meta(row_idx) {
                        let dead = is_tombstone
                            || (meta.expires_at_ns != 0 && meta.expires_at_ns <= now_ns);
                        if best_pinned.is_none_or(|(lsn, ..)| meta.lsn > lsn) {
                            best_pinned =
                                Some((meta.lsn, dead, cur_id, seg.meta.segment_id, row_idx));
                        }
                        break;
                    }
                }
            }

            let policy = branch.policy();
            if cur_id == MAIN_BRANCH_ID || policy.parent_branch_id == cur_id {
                if let Some((_, pin_dead, pin_branch, pin_seg, pin_row)) = best_pinned {
                    if pin_dead {
                        return Ok(None);
                    }
                    return match self.segment_by_id(pin_branch, pin_seg) {
                        Some(seg) => seg.decode_record(pin_row),
                        None => Ok(None),
                    };
                }
                return Ok(None);
            }
            cur_id = policy.parent_branch_id;
            effective_lsn = Some(snap.min(policy.fork_lsn));
        }
    }

    /// Layered MVCC point lookup walking `branch_id -> parent_branch_id` up to `main`.
    pub fn get(
        &self,
        branch_id: BranchId,
        record_id: u64,
        snapshot_lsn: Option<u64>,
    ) -> Result<Option<&Record>> {
        let now_ns = self.clock.now_ns();
        let mut cur_id = branch_id;
        let mut effective_lsn = snapshot_lsn;

        loop {
            let branch = self
                .branches
                .get(&cur_id)
                .ok_or(DbError::BranchNotFound(cur_id))?;
            let snap = effective_lsn.unwrap_or_else(|| branch.durable_lsn());

            if let Some(res) = branch.memtable.get(record_id, snap, now_ns) {
                return Ok(res);
            }

            let policy = branch.policy();
            if cur_id == MAIN_BRANCH_ID || policy.parent_branch_id == cur_id {
                return Ok(None);
            }
            cur_id = policy.parent_branch_id;
            effective_lsn = Some(snap.min(policy.fork_lsn));
        }
    }

    /// Layered `RoaringBitmap` filtered scan across a branch and its parent chain.
    pub fn filter_records(
        &self,
        branch_id: BranchId,
        filter: &MemFilter,
        snapshot_lsn: Option<u64>,
    ) -> Result<Vec<&Record>> {
        let now_ns = self.clock.now_ns();
        let mut cur_id = branch_id;
        let mut effective_lsn = snapshot_lsn;
        let mut seen_ids: HashSet<u64> = HashSet::new();
        let mut out: Vec<&Record> = Vec::new();

        loop {
            let branch = self
                .branches
                .get(&cur_id)
                .ok_or(DbError::BranchNotFound(cur_id))?;
            let snap = effective_lsn.unwrap_or_else(|| branch.durable_lsn());

            let mask = branch.memtable.filter_visible_rows(filter, snap, now_ns);
            for row_idx in mask {
                if let Some(rec) = branch.memtable.record_by_row(row_idx) {
                    if seen_ids.insert(rec.id) {
                        // Verify no newer branch shadowed this record with a tombstone or update.
                        if self.get(branch_id, rec.id, snapshot_lsn)?.map(|r| r.lsn)
                            == Some(rec.lsn)
                        {
                            out.push(rec);
                        }
                    }
                }
            }

            let policy = branch.policy();
            if cur_id == MAIN_BRANCH_ID || policy.parent_branch_id == cur_id {
                break;
            }
            cur_id = policy.parent_branch_id;
            effective_lsn = Some(snap.min(policy.fork_lsn));
        }

        Ok(out)
    }

    /// Zero-decode MVCC visibility check returning only the latest visible LSN for `record_id`.
    pub fn latest_visible_lsn(
        &self,
        branch_id: BranchId,
        record_id: u64,
        snapshot_lsn: Option<u64>,
    ) -> Result<Option<u64>> {
        let now_ns = self.clock.now_ns();
        let mut cur_id = branch_id;
        let mut effective_lsn = snapshot_lsn;
        let mut best_pinned: Option<(u64, bool)> = None;

        loop {
            let branch = self
                .branches
                .get(&cur_id)
                .ok_or(DbError::BranchNotFound(cur_id))?;
            let snap = effective_lsn.unwrap_or_else(|| branch.durable_lsn());

            if let Some(res) = branch.memtable.get(record_id, snap, now_ns) {
                if let Some((pin_lsn, pin_dead)) = best_pinned {
                    let Some(r) = res else {
                        return Ok(None);
                    };
                    if pin_lsn > r.lsn {
                        return Ok(if pin_dead { None } else { Some(pin_lsn) });
                    }
                }
                return Ok(res.map(|r| r.lsn));
            }

            for seg in &branch.segments {
                if let Some((row_idx, is_tombstone)) = seg.find_row_at(record_id, snap) {
                    if let Some(meta) = seg.row_meta(row_idx) {
                        let dead = is_tombstone
                            || (meta.expires_at_ns != 0 && meta.expires_at_ns <= now_ns);
                        if let Some((pin_lsn, pin_dead)) = best_pinned {
                            if pin_lsn > meta.lsn {
                                return Ok(if pin_dead { None } else { Some(pin_lsn) });
                            }
                        }
                        if dead {
                            return Ok(None);
                        }
                        return Ok(Some(meta.lsn));
                    }
                }
            }

            for seg in &branch.pinned_segments {
                if let Some((row_idx, is_tombstone)) = seg.find_row_at(record_id, snap) {
                    if let Some(meta) = seg.row_meta(row_idx) {
                        let dead = is_tombstone
                            || (meta.expires_at_ns != 0 && meta.expires_at_ns <= now_ns);
                        if best_pinned.is_none_or(|(lsn, _)| meta.lsn > lsn) {
                            best_pinned = Some((meta.lsn, dead));
                        }
                        break;
                    }
                }
            }

            let policy = branch.policy();
            if cur_id == MAIN_BRANCH_ID || policy.parent_branch_id == cur_id {
                return Ok(best_pinned.and_then(|(lsn, dead)| if dead { None } else { Some(lsn) }));
            }
            cur_id = policy.parent_branch_id;
            effective_lsn = Some(snap.min(policy.fork_lsn));
        }
    }

    /// Materializes a full `Record` from a `VisibleMeta` handle (O(1) memtable lookup or
    /// single-row `mmap` `postcard` decode).
    pub fn materialize_visible(&self, meta: &VisibleMeta) -> Result<Option<Record>> {
        match meta.source {
            RowSource::Memtable { branch_id, row_idx } => Ok(self
                .branches
                .get(&branch_id)
                .and_then(|b| b.memtable.record_by_row(row_idx))
                .cloned()),
            RowSource::Segment {
                branch_id,
                segment_id,
                row_idx,
            } => {
                let Some(seg) = self.segment_by_id(branch_id, segment_id) else {
                    return Ok(None);
                };
                seg.decode_record(row_idx)
            }
        }
    }

    /// IDs of `branch_id`'s own and pinned segments, or `None` for a child branch, whose rows also
    /// depend on its parent. Segments are immutable and IDs are not reused while the engine is open,
    /// so equal lists mean equal segment rows.
    pub fn standalone_segment_ids(&self, branch_id: BranchId) -> Result<Option<Vec<u64>>> {
        let branch = self
            .branches
            .get(&branch_id)
            .ok_or(DbError::BranchNotFound(branch_id))?;
        if branch_id != MAIN_BRANCH_ID && branch.policy().parent_branch_id != branch_id {
            return Ok(None);
        }
        Ok(Some(
            branch
                .segments
                .iter()
                .chain(&branch.pinned_segments)
                .map(|seg| seg.meta.segment_id)
                .collect(),
        ))
    }

    /// The memtable rows of [`Self::filter_visible_meta`] for a branch without a parent.
    pub fn visible_memtable_meta(
        &self,
        branch_id: BranchId,
        filter: &MemFilter,
    ) -> Result<Vec<VisibleMeta>> {
        let branch = self
            .branches
            .get(&branch_id)
            .ok_or(DbError::BranchNotFound(branch_id))?;
        if branch.memtable.entry_count() == 0 {
            return Ok(Vec::new());
        }
        let (snap, now_ns) = (branch.durable_lsn(), self.clock.now_ns());
        Ok(Self::memtable_meta(
            branch_id,
            &branch.memtable,
            filter,
            snap,
            now_ns,
        ))
    }

    /// Every record ID written since `branch_id`'s last flush: its segment rows are superseded.
    pub fn memtable_record_ids(
        &self,
        branch_id: BranchId,
    ) -> Result<impl Iterator<Item = u64> + '_> {
        Ok(self
            .branches
            .get(&branch_id)
            .ok_or(DbError::BranchNotFound(branch_id))?
            .memtable
            .record_ids())
    }

    fn memtable_meta(
        branch_id: BranchId,
        memtable: &Memtable,
        filter: &MemFilter,
        snap: u64,
        now_ns: u64,
    ) -> Vec<VisibleMeta> {
        memtable
            .filter_visible_rows(filter, snap, now_ns)
            .into_iter()
            .filter_map(|row_idx| {
                let rec = memtable.record_by_row(row_idx)?;
                Some(VisibleMeta {
                    record_id: rec.id,
                    lsn: rec.lsn,
                    created_at_ns: rec.created_at_ns,
                    source: RowSource::Memtable { branch_id, row_idx },
                })
            })
            .collect()
    }

    /// Metadata-only Stage 1 `RoaringBitmap` + `RowMeta` scan across active memtables and flushed
    /// `mmap` segments. Never decodes `records.dat` payloads unless `filter.session_id.is_some()`.
    pub fn filter_visible_meta(
        &self,
        branch_id: BranchId,
        filter: &MemFilter,
        snapshot_lsn: Option<u64>,
    ) -> Result<Vec<VisibleMeta>> {
        let now_ns = self.clock.now_ns();
        let mut cur_id = branch_id;
        let mut effective_lsn = snapshot_lsn;
        let mut seen_ids: HashSet<u64> = HashSet::new();
        let mut out: Vec<VisibleMeta> = Vec::new();

        loop {
            let branch = self
                .branches
                .get(&cur_id)
                .ok_or(DbError::BranchNotFound(cur_id))?;
            let snap = effective_lsn.unwrap_or_else(|| branch.durable_lsn());
            let is_top_branch = cur_id == branch_id;
            let mem_empty = branch.memtable.entry_count() == 0;

            // 1. Active memtable rows.
            if !mem_empty {
                for meta in Self::memtable_meta(cur_id, &branch.memtable, filter, snap, now_ns) {
                    if seen_ids.insert(meta.record_id)
                        && (is_top_branch
                            || self.latest_visible_lsn(branch_id, meta.record_id, snapshot_lsn)?
                                == Some(meta.lsn))
                    {
                        out.push(meta);
                    }
                }
            }

            // 2. Flushed immutable Segment Bundles (own segments newest-first, then parent-pinned fallbacks).
            let policy = branch.policy();
            let has_parent = cur_id != MAIN_BRANCH_ID && policy.parent_branch_id != cur_id;
            let own_seg_count = branch.segments.len();
            let total_segs = own_seg_count + branch.pinned_segments.len();
            for (seg_idx, seg) in branch
                .segments
                .iter()
                .chain(branch.pinned_segments.iter())
                .enumerate()
            {
                let seg_id = seg.meta.segment_id;
                let is_pinned = seg_idx >= own_seg_count;
                // Fast path: when reading the top branch's newest own segment with an empty memtable,
                // nothing newer can shadow a live row in this segment. Not with an attribute filter:
                // its bitmap can select an older version and skip the newer row that shadows it.
                let skip_shadow_check = is_top_branch
                    && mem_empty
                    && !is_pinned
                    && seg_idx == 0
                    && filter.attrs.is_empty();
                let need_record_seen = has_parent || (seg_idx + 1 < total_segs);
                let need_check_seen = !seen_ids.is_empty();
                let candidate_rows: Option<RoaringBitmap> = if filter.attrs.is_empty() {
                    None
                } else {
                    let mut acc: Option<RoaringBitmap> = None;
                    for (k, v) in &filter.attrs {
                        let bm = seg.lookup_attr_bitmap(hash_attr(*k, v))?;
                        acc = Some(match acc {
                            None => bm,
                            Some(mut cur) => {
                                cur &= bm;
                                cur
                            }
                        });
                        if acc.as_ref().is_some_and(RoaringBitmap::is_empty) {
                            break;
                        }
                    }
                    acc
                };

                if let Some(bm) = &candidate_rows {
                    if bm.is_empty() && !need_record_seen {
                        continue;
                    }
                }

                if candidate_rows.is_none() {
                    out.reserve(seg.meta.record_count as usize);
                }

                // Records in a segment are sorted by (record_id ASC, lsn DESC), so `prev_rid`
                // deduplicates intra-segment versions in O(1) without touching `seen_ids` when
                // no older layers exist.
                let mut prev_rid: Option<u64> = None;
                let mut visit_row = |row_idx: u32| -> Result<()> {
                    let Some(meta) = seg.row_meta(row_idx) else {
                        return Ok(());
                    };
                    if meta.lsn > snap {
                        return Ok(());
                    }
                    if prev_rid == Some(meta.record_id) {
                        return Ok(());
                    }
                    prev_rid = Some(meta.record_id);
                    if meta.payload_len == 0 {
                        if need_record_seen && !need_check_seen {
                            seen_ids.insert(meta.record_id);
                        }
                        return Ok(());
                    }
                    if meta.expires_at_ns != 0 && meta.expires_at_ns <= now_ns {
                        return Ok(());
                    }
                    if let Some(tid) = filter.tenant_id {
                        if meta.tenant_id != tid {
                            return Ok(());
                        }
                    }
                    if let Some(aid) = filter.agent_id {
                        if meta.agent_id != aid {
                            return Ok(());
                        }
                    }
                    if let Some(min_ts) = filter.min_created_at_ns {
                        if meta.created_at_ns < min_ts {
                            return Ok(());
                        }
                    }
                    if need_check_seen && seen_ids.contains(&meta.record_id) {
                        return Ok(());
                    }
                    if let Some(sid) = filter.session_id {
                        let Some(rec) = seg.decode_record(row_idx)? else {
                            return Ok(());
                        };
                        if rec.session_id != sid {
                            return Ok(());
                        }
                    }
                    if skip_shadow_check
                        || self.latest_visible_lsn(branch_id, meta.record_id, snapshot_lsn)?
                            == Some(meta.lsn)
                    {
                        if need_record_seen {
                            seen_ids.insert(meta.record_id);
                        }
                        out.push(VisibleMeta {
                            record_id: meta.record_id,
                            lsn: meta.lsn,
                            created_at_ns: meta.created_at_ns,
                            source: RowSource::Segment {
                                branch_id: cur_id,
                                segment_id: seg_id,
                                row_idx,
                            },
                        });
                    }
                    Ok(())
                };

                if let Some(bm) = candidate_rows {
                    for row_idx in bm {
                        visit_row(row_idx)?;
                    }
                } else {
                    for row_idx in 0..seg.meta.record_count {
                        visit_row(row_idx)?;
                    }
                }
            }

            let policy = branch.policy();
            if cur_id == MAIN_BRANCH_ID || policy.parent_branch_id == cur_id {
                break;
            }
            cur_id = policy.parent_branch_id;
            effective_lsn = Some(snap.min(policy.fork_lsn));
        }

        Ok(out)
    }

    /// Layered `RoaringBitmap` filtered scan across both active memtables and flushed `mmap`
    /// immutable Segment Bundles along `branch_id -> parent_branch_id` up to `main`.
    pub fn filter_records_owned(
        &self,
        branch_id: BranchId,
        filter: &MemFilter,
        snapshot_lsn: Option<u64>,
    ) -> Result<Vec<Record>> {
        Ok(self
            .filter_records_with_source(branch_id, filter, snapshot_lsn)?
            .into_iter()
            .map(|v| v.record)
            .collect())
    }

    /// Layered `RoaringBitmap` filtered scan returning each visible `Record` tagged with whether
    /// it resides in the active memtable or a specific flushed `mmap` `(branch_id, segment_id, row_idx)`.
    pub fn filter_records_with_source(
        &self,
        branch_id: BranchId,
        filter: &MemFilter,
        snapshot_lsn: Option<u64>,
    ) -> Result<Vec<VisibleRecord>> {
        let metas = self.filter_visible_meta(branch_id, filter, snapshot_lsn)?;
        let mut out = Vec::with_capacity(metas.len());
        for meta in metas {
            if let Some(record) = self.materialize_visible(&meta)? {
                out.push(VisibleRecord {
                    record,
                    source: meta.source,
                });
            }
        }
        Ok(out)
    }

    pub fn durable_lsn(&self, branch_id: BranchId) -> Result<u64> {
        Ok(self
            .branches
            .get(&branch_id)
            .ok_or(DbError::BranchNotFound(branch_id))?
            .durable_lsn())
    }

    /// Returns all active branch IDs on this shard (including `MAIN_BRANCH_ID`), sorted ascending.
    pub fn branch_ids(&self) -> Vec<BranchId> {
        let mut ids: Vec<BranchId> = self.branches.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// Returns the persisted `BranchPolicy` for `branch_id`.
    pub fn branch_policy(&self, branch_id: BranchId) -> Result<BranchPolicy> {
        Ok(self
            .branches
            .get(&branch_id)
            .ok_or(DbError::BranchNotFound(branch_id))?
            .policy())
    }

    /// Returns the latest live records written directly on `branch_id` itself (its own active
    /// memtable and flushed segments, excluding parent branches and parent-pinned snapshots),
    /// ordered by ascending LSN.
    pub fn branch_own_records(&self, branch_id: BranchId) -> Result<Vec<Record>> {
        let branch = self
            .branches
            .get(&branch_id)
            .ok_or(DbError::BranchNotFound(branch_id))?;
        let now_ns = self.clock.now_ns();
        let snap = branch.durable_lsn();
        let mut seen_ids: HashSet<u64> = HashSet::new();
        let mut out: Vec<Record> = Vec::new();

        for entry in branch.memtable.export_latest_entries() {
            seen_ids.insert(entry.record_id);
            if !entry.tombstone {
                if let Some(rec) = entry.record {
                    if rec.expires_at_ns == 0 || rec.expires_at_ns > now_ns {
                        out.push(std::sync::Arc::unwrap_or_clone(rec));
                    }
                }
            }
        }

        for seg in &branch.segments {
            for row_idx in 0..seg.meta.record_count {
                let Some(meta) = seg.row_meta(row_idx) else {
                    continue;
                };
                if meta.lsn > snap || !seen_ids.insert(meta.record_id) {
                    continue;
                }
                if meta.payload_len == 0
                    || (meta.expires_at_ns != 0 && meta.expires_at_ns <= now_ns)
                {
                    continue;
                }
                if let Some(rec) = seg.decode_record(row_idx)? {
                    out.push(rec);
                }
            }
        }

        out.sort_unstable_by_key(|r| r.lsn);
        Ok(out)
    }

    pub fn wal_file_path(&self, branch_id: BranchId) -> Result<&Path> {
        Ok(self
            .branches
            .get(&branch_id)
            .ok_or(DbError::BranchNotFound(branch_id))?
            .wal
            .path())
    }

    pub fn wal_write_offset(&self, branch_id: BranchId) -> Result<u64> {
        Ok(self
            .branches
            .get(&branch_id)
            .ok_or(DbError::BranchNotFound(branch_id))?
            .wal
            .write_offset())
    }

    pub fn wal_file_seq(&self, branch_id: BranchId) -> Result<u64> {
        Ok(self
            .branches
            .get(&branch_id)
            .ok_or(DbError::BranchNotFound(branch_id))?
            .manifest
            .state()
            .wal_file_seq)
    }

    /// Removes unreferenced `seg_<shard_id>_*` directories. Never run automatically: a damaged
    /// `MANIFEST` is truncated on open, and its segments would then look unreferenced.
    pub fn gc_orphan_segments(&self) -> Result<Vec<PathBuf>> {
        let referenced = self.union_referenced_segments();
        let prefix = format!("seg_{}_", self.shard_id);
        let mut removed = Vec::new();
        for entry in self.io.list_dir(&self.root)? {
            let Some(rest) = entry
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_prefix(&prefix))
            else {
                continue;
            };
            let unfinished = rest.ends_with(".tmp");
            let orphan = rest
                .parse::<u64>()
                .is_ok_and(|id| !referenced.contains(&id));
            if unfinished || orphan {
                self.io.remove_dir_all(&entry)?;
                removed.push(entry);
            }
        }
        Ok(removed)
    }

    /// Drops any non-`main` child branches whose `expires_at_ns` has elapsed and runs union GC.
    pub fn reclaim_expired_branches(&mut self) -> Result<Vec<BranchId>> {
        let now_ns = self.clock.now_ns();
        let mut expired: Vec<BranchId> = self
            .branches
            .iter()
            .filter_map(|(&bid, br)| {
                let exp = br.policy().expires_at_ns;
                if bid != MAIN_BRANCH_ID && exp != 0 && now_ns >= exp {
                    Some(bid)
                } else {
                    None
                }
            })
            .collect();
        // Youngest first, so an expired child goes before its parent. A branch that still has a
        // child is kept: the child reads the parent's data through it.
        expired.sort_unstable_by(|a, b| b.cmp(a));
        let mut reclaimed = Vec::new();
        for bid in expired {
            if self.first_child(bid).is_none() {
                let _ = self.drop_branch(bid)?;
                reclaimed.push(bid);
            }
        }
        reclaimed.reverse();
        Ok(reclaimed)
    }
}

#[cfg(test)]
mod dst_tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use smallvec::smallvec;

    use super::*;
    use crate::io::{MemoryStorageIo, MockClock};
    use crate::record::AttrVal;

    /// Tiny deterministic xorshift64 PRNG for zero-dependency DST fuzzing.
    struct XorShift64(u64);

    impl XorShift64 {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    fn prod_main_policy() -> BranchPolicy {
        BranchPolicy {
            branch_id: MAIN_BRANCH_ID,
            parent_branch_id: MAIN_BRANCH_ID,
            fork_lsn: 0,
            created_at_ns: 1_000,
            expires_at_ns: 0,
            tombstone_retention_ns: 86_400_000_000_000,
            flags: branch_flags::PROTECTED_PROD,
        }
    }

    fn make_record(id: u64, agent_id: u32, text: String, expires_at_ns: u64) -> Record {
        Record {
            id,
            lsn: 0,
            tenant_id: 1,
            agent_id,
            session_id: 100,
            created_at_ns: 1_000,
            expires_at_ns,
            importance: 0.75,
            attrs: smallvec![(1, AttrVal::Str(format!("tag-{}", id % 4)))],
            text: Some(text),
            vector: None,
            edges: smallvec![],
            blob_ref: None,
        }
    }

    #[test]
    fn zero_copy_branch_isolation_and_destructive_guards() {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(1_000));
        let mut engine =
            ShardEngine::open(io, clock, PathBuf::from("/sim"), 0, prod_main_policy()).unwrap();

        engine
            .put(MAIN_BRANCH_ID, make_record(1, 7, "v1".into(), 0))
            .unwrap();
        engine
            .put(MAIN_BRANCH_ID, make_record(2, 7, "v1".into(), 0))
            .unwrap();

        // Protected main rejects unauthenticated destructive truncate.
        assert!(matches!(
            engine.truncate_branch(MAIN_BRANCH_ID, false),
            Err(DbError::DestructiveBlocked { .. })
        ));

        // Fork an unprotected scratch branch at LSN 2.
        let scratch = engine.create_branch(MAIN_BRANCH_ID, 0, false).unwrap();

        // Main receives record 3 AFTER fork -> must NOT leak into scratch.
        engine
            .put(MAIN_BRANCH_ID, make_record(3, 7, "post-fork".into(), 0))
            .unwrap();
        assert!(engine.get(scratch, 3, None).unwrap().is_none());
        assert!(engine.get(MAIN_BRANCH_ID, 3, None).unwrap().is_some());

        // Scratch deletes record 1 and updates record 2 -> must NOT affect main.
        engine.delete(scratch, 1).unwrap();
        engine
            .put(scratch, make_record(2, 7, "scratch-v2".into(), 0))
            .unwrap();

        assert!(engine.get_owned(scratch, 1, None).unwrap().is_none());
        assert_eq!(
            engine
                .get_owned(scratch, 2, None)
                .unwrap()
                .unwrap()
                .text
                .as_deref(),
            Some("scratch-v2")
        );
        assert_eq!(
            engine
                .get_owned(MAIN_BRANCH_ID, 1, None)
                .unwrap()
                .unwrap()
                .text
                .as_deref(),
            Some("v1")
        );
        assert_eq!(
            engine
                .get_owned(MAIN_BRANCH_ID, 2, None)
                .unwrap()
                .unwrap()
                .text
                .as_deref(),
            Some("v1")
        );

        // Scratch branch allows destructive truncate.
        engine.truncate_branch(scratch, false).unwrap();
    }

    #[test]
    fn dst_seeded_crash_recovery_fuzz_250_seeds() {
        for seed in 1u64..=250 {
            let mut rng = XorShift64(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
            let io = Arc::new(MemoryStorageIo::new());
            let clock = Arc::new(MockClock::new(10_000));
            let root = PathBuf::from(format!("/dst_{seed}"));

            let mut engine = ShardEngine::open(
                Arc::clone(&io),
                Arc::clone(&clock),
                root.clone(),
                0,
                prod_main_policy(),
            )
            .unwrap();

            type Oracle = BTreeMap<u64, Option<(String, u64)>>;
            // Reference oracle for `main`: record_id -> Option<(text, expires_at_ns)>
            let mut oracle: Oracle = BTreeMap::new();
            // Optional live child branch + its frozen snapshot oracle at fork time.
            let mut active_child: Option<(BranchId, Oracle)> = None;

            for step in 0..48 {
                let op = rng.next() % 16;
                let rec_id = (rng.next() % 16) + 1;

                if op < 5 {
                    let ttl = if rng.next().is_multiple_of(5) {
                        clock.now_ns() + 500
                    } else {
                        0
                    };
                    let text = format!("s{seed}-step{step}");
                    engine
                        .put(
                            MAIN_BRANCH_ID,
                            make_record(rec_id, (rec_id % 3) as u32, text.clone(), ttl),
                        )
                        .unwrap();
                    oracle.insert(rec_id, Some((text, ttl)));
                } else if op < 7 {
                    let b_id1 = rec_id;
                    let b_id2 = (rec_id % 16) + 1;
                    let t1 = format!("batch1-s{seed}-{step}");
                    let t2 = format!("batch2-s{seed}-{step}");
                    engine
                        .put_batch(
                            MAIN_BRANCH_ID,
                            vec![
                                make_record(b_id1, 1, t1.clone(), 0),
                                make_record(b_id2, 2, t2.clone(), 0),
                            ],
                        )
                        .unwrap();
                    oracle.insert(b_id1, Some((t1, 0)));
                    oracle.insert(b_id2, Some((t2, 0)));
                } else if op < 9 {
                    engine.delete(MAIN_BRANCH_ID, rec_id).unwrap();
                    oracle.insert(rec_id, None);
                } else if op < 11 {
                    // Flush memtable -> creates L0 Segment Bundle, rotates WAL, unlinks old WAL.
                    let prev_seq = engine.wal_file_seq(MAIN_BRANCH_ID).unwrap();
                    let prev_wal = engine.wal_file_path(MAIN_BRANCH_ID).unwrap().to_path_buf();
                    if engine.flush_memtable(MAIN_BRANCH_ID).unwrap().is_some() {
                        assert_eq!(engine.wal_file_seq(MAIN_BRANCH_ID).unwrap(), prev_seq + 1);
                        assert!(!io.exists(&prev_wal));
                    }
                } else if op == 11 {
                    // Compact L0 -> L1 with branch-aware union GC.
                    let _ = engine.compact_l0_to_l1(MAIN_BRANCH_ID).unwrap();
                } else if op == 12 {
                    // Fork or drop a child branch to exercise segment pinning + union GC.
                    if let Some((child_id, child_oracle)) = active_child.take() {
                        let now = clock.now_ns();
                        for id in 1u64..=16 {
                            let expected = child_oracle.get(&id).and_then(|opt| {
                                opt.as_ref().and_then(|(txt, exp)| {
                                    if *exp != 0 && *exp <= now {
                                        None
                                    } else {
                                        Some(txt.as_str())
                                    }
                                })
                            });
                            let actual = engine
                                .get_owned(child_id, id, None)
                                .unwrap()
                                .and_then(|r| r.text);
                            assert_eq!(
                                actual.as_deref(),
                                expected,
                                "DST child mismatch on seed={seed}, step={step}, id={id}"
                            );
                        }
                        let _ = engine.drop_branch(child_id).unwrap();
                    } else {
                        let child_id = engine.create_branch(MAIN_BRANCH_ID, 0, false).unwrap();
                        active_child = Some((child_id, oracle.clone()));
                    }
                } else {
                    // Simulate an unacknowledged torn tail write + hard crash + reboot
                    // while keeping any live child branch active across reboot!
                    let wal_path = engine.wal_file_path(MAIN_BRANCH_ID).unwrap().to_path_buf();
                    let tail_off = engine.wal_write_offset(MAIN_BRANCH_ID).unwrap();
                    io.write_at(&wal_path, tail_off, b"TORN_IN_FLIGHT_GARBAGE_FRAME")
                        .unwrap();

                    // Drop engine and reboot from disk.
                    drop(engine);
                    engine = ShardEngine::open(
                        Arc::clone(&io),
                        Arc::clone(&clock),
                        root.clone(),
                        0,
                        prod_main_policy(),
                    )
                    .unwrap();

                    // Verify live child branch survived the crash/reboot with exact fork snapshot.
                    if let Some((child_id, ref child_oracle)) = active_child {
                        let now = clock.now_ns();
                        for id in 1u64..=16 {
                            let expected = child_oracle.get(&id).and_then(|opt| {
                                opt.as_ref().and_then(|(txt, exp)| {
                                    if *exp != 0 && *exp <= now {
                                        None
                                    } else {
                                        Some(txt.as_str())
                                    }
                                })
                            });
                            let actual = engine
                                .get_owned(child_id, id, None)
                                .unwrap()
                                .and_then(|r| r.text);
                            assert_eq!(
                                actual.as_deref(),
                                expected,
                                "DST post-reboot child mismatch on seed={seed}, step={step}, id={id}"
                            );
                        }
                    }
                }

                clock.advance_ns(100);
            }

            if let Some((child_id, _)) = active_child.take() {
                let _ = engine.drop_branch(child_id).unwrap();
            }

            // Final reboot verification against reference oracle (memtable + mmap segments).
            drop(engine);
            let recovered = ShardEngine::open(
                Arc::clone(&io),
                Arc::clone(&clock),
                root,
                0,
                prod_main_policy(),
            )
            .unwrap();
            let now = clock.now_ns();

            for id in 1u64..=16 {
                let expected = oracle.get(&id).and_then(|opt| {
                    opt.as_ref().and_then(|(txt, exp)| {
                        if *exp != 0 && *exp <= now {
                            None
                        } else {
                            Some(txt.as_str())
                        }
                    })
                });
                let actual = recovered
                    .get_owned(MAIN_BRANCH_ID, id, None)
                    .unwrap()
                    .and_then(|r| r.text);
                assert_eq!(
                    actual.as_deref(),
                    expected,
                    "DST mismatch on seed={seed}, record_id={id}, now={now}"
                );
            }
        }
    }

    #[test]
    fn flush_memtable_persists_segments_across_reboot_and_branch_reads() {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(1_000));
        let root = PathBuf::from("/flush_test");

        let mut engine = ShardEngine::open(
            Arc::clone(&io),
            Arc::clone(&clock),
            root.clone(),
            0,
            prod_main_policy(),
        )
        .unwrap();

        engine
            .put(MAIN_BRANCH_ID, make_record(1, 7, "flushed-v1".into(), 0))
            .unwrap();
        engine
            .put(MAIN_BRANCH_ID, make_record(2, 7, "flushed-v2".into(), 0))
            .unwrap();

        let seg_ref = engine
            .flush_memtable(MAIN_BRANCH_ID)
            .unwrap()
            .expect("flushed segment");
        assert_eq!(seg_ref.record_count, 2);
        assert_eq!(seg_ref.max_lsn, 2);

        // Post-flush write updates record 2 and adds record 3 in fresh memtable.
        engine
            .put(MAIN_BRANCH_ID, make_record(2, 7, "mem-v3".into(), 0))
            .unwrap();
        engine
            .put(MAIN_BRANCH_ID, make_record(3, 7, "mem-only".into(), 0))
            .unwrap();

        // Reboot shard from disk: segment 1 loads from MANIFEST, LSNs 3..4 replay from WAL.
        drop(engine);
        let recovered = ShardEngine::open(
            Arc::clone(&io),
            Arc::clone(&clock),
            root,
            0,
            prod_main_policy(),
        )
        .unwrap();

        assert_eq!(
            recovered
                .get_owned(MAIN_BRANCH_ID, 1, None)
                .unwrap()
                .and_then(|r| r.text),
            Some("flushed-v1".to_string())
        );
        assert_eq!(
            recovered
                .get_owned(MAIN_BRANCH_ID, 2, None)
                .unwrap()
                .and_then(|r| r.text),
            Some("mem-v3".to_string())
        );
        // Snapshot at LSN 2 still sees the flushed segment version of record 2.
        assert_eq!(
            recovered
                .get_owned(MAIN_BRANCH_ID, 2, Some(2))
                .unwrap()
                .and_then(|r| r.text),
            Some("flushed-v2".to_string())
        );
        assert_eq!(
            recovered
                .get_owned(MAIN_BRANCH_ID, 3, None)
                .unwrap()
                .and_then(|r| r.text),
            Some("mem-only".to_string())
        );
    }

    #[test]
    fn l0_to_l1_compaction_deduplicates_prunes_ttl_and_preserves_branch_pinned_segments() {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(1_000));
        let root = PathBuf::from("/compact_test");

        let mut engine = ShardEngine::open(
            Arc::clone(&io),
            Arc::clone(&clock),
            root.clone(),
            0,
            prod_main_policy(),
        )
        .unwrap();

        // Batch 1 -> flush L0 segment 1.
        engine
            .put(MAIN_BRANCH_ID, make_record(1, 7, "v1".into(), 0))
            .unwrap();
        engine
            .put(MAIN_BRANCH_ID, make_record(2, 7, "to-delete".into(), 0))
            .unwrap();
        engine
            .put(MAIN_BRANCH_ID, make_record(3, 7, "ephemeral".into(), 2_000))
            .unwrap();
        let seg1 = engine.flush_memtable(MAIN_BRANCH_ID).unwrap().unwrap();
        assert_eq!(seg1.segment_id, 1);
        assert_eq!(seg1.level, 0);

        // Fork child branch at LSN 3 -> pins seg_1 in child's MANIFEST.
        let child = engine.create_branch(MAIN_BRANCH_ID, 0, false).unwrap();

        // Batch 2 on main: update rec 1, delete rec 2, add rec 4 -> flush L0 segment 2.
        engine
            .put(MAIN_BRANCH_ID, make_record(1, 7, "v2".into(), 0))
            .unwrap();
        engine.delete(MAIN_BRANCH_ID, 2).unwrap();
        engine
            .put(MAIN_BRANCH_ID, make_record(4, 7, "live-4".into(), 0))
            .unwrap();
        let seg2 = engine.flush_memtable(MAIN_BRANCH_ID).unwrap().unwrap();
        assert_eq!(seg2.segment_id, 2);
        assert_eq!(seg2.level, 0);

        // Advance clock past record 3's TTL (2_000).
        clock.advance_ns(1_500);

        let report = engine
            .compact_l0_to_l1(MAIN_BRANCH_ID)
            .unwrap()
            .expect("compaction report");
        let l1 = report.output_segment.expect("L1 segment");
        assert_eq!(l1.level, 1);
        assert_eq!(l1.record_count, 2); // Only live rec 1 (v2) and rec 4 remain.
        assert_eq!(report.deduplicated_versions, 2); // rec 1 + rec 2 superseded
        assert_eq!(report.dropped_tombstones, 1); // rec 2 tombstone pruned
        assert_eq!(report.dropped_expired, 1); // rec 3 TTL-expired pruned
        assert_eq!(report.unlinked_segment_ids, vec![2]); // seg_2 unlinked
        assert_eq!(report.preserved_pinned_segment_ids, vec![1]); // seg_1 preserved for child!

        // Verify storage state: seg_2 is gone, seg_1 is still on disk for child.
        assert!(!io.exists(&root.join("seg_0_2/segment.meta")));
        assert!(io.exists(&root.join("seg_0_1/segment.meta")));
        assert!(io.exists(&root.join(format!("seg_0_{}/segment.meta", l1.segment_id))));

        // Main reads from L1: rec 1 = v2, rec 2 = None, rec 3 = None, rec 4 = live-4.
        assert_eq!(
            engine
                .get_owned(MAIN_BRANCH_ID, 1, None)
                .unwrap()
                .and_then(|r| r.text),
            Some("v2".to_string())
        );
        assert!(engine.get_owned(MAIN_BRANCH_ID, 2, None).unwrap().is_none());
        assert!(engine.get_owned(MAIN_BRANCH_ID, 3, None).unwrap().is_none());
        assert_eq!(
            engine
                .get_owned(MAIN_BRANCH_ID, 4, None)
                .unwrap()
                .and_then(|r| r.text),
            Some("live-4".to_string())
        );

        // Child branch still reads its pre-compaction snapshot from pinned seg_1!
        assert_eq!(
            engine
                .get_owned(child, 1, None)
                .unwrap()
                .and_then(|r| r.text),
            Some("v1".to_string())
        );
        assert_eq!(
            engine
                .get_owned(child, 2, None)
                .unwrap()
                .and_then(|r| r.text),
            Some("to-delete".to_string())
        );

        // Dropping child releases the pin on seg_1 so union GC unlinks it.
        let unlinked_after_drop = engine.drop_branch(child).unwrap();
        assert_eq!(unlinked_after_drop, vec![1]);
        assert!(!io.exists(&root.join("seg_0_1/segment.meta")));

        // Reboot shard from disk: only L1 remains active in MANIFEST and reads match.
        drop(engine);
        let recovered = ShardEngine::open(
            Arc::clone(&io),
            Arc::clone(&clock),
            root,
            0,
            prod_main_policy(),
        )
        .unwrap();
        assert_eq!(recovered.segments(MAIN_BRANCH_ID).unwrap().len(), 1);
        assert_eq!(recovered.segments(MAIN_BRANCH_ID).unwrap()[0].meta.level, 1);
        assert_eq!(
            recovered
                .get_owned(MAIN_BRANCH_ID, 1, None)
                .unwrap()
                .and_then(|r| r.text),
            Some("v2".to_string())
        );
        assert_eq!(
            recovered
                .get_owned(MAIN_BRANCH_ID, 4, None)
                .unwrap()
                .and_then(|r| r.text),
            Some("live-4".to_string())
        );
    }

    /// Builds the on-disk state of a crash that left branch 1's files without `main` naming them,
    /// reopens, forks again, and checks the new branch owes nothing to the leftover.
    fn assert_fork_ignores_leftover(
        crash: impl FnOnce(
            &mut ShardEngine<Arc<MemoryStorageIo>, Arc<MockClock>>,
            &Arc<MemoryStorageIo>,
        ),
    ) {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(1_000));
        let open = || {
            ShardEngine::open(
                Arc::clone(&io),
                Arc::clone(&clock),
                PathBuf::from("/sim"),
                0,
                prod_main_policy(),
            )
            .unwrap()
        };

        let mut engine = open();
        engine
            .put(MAIN_BRANCH_ID, make_record(1, 7, "before".into(), 0))
            .unwrap();
        engine.flush_memtable(MAIN_BRANCH_ID).unwrap();
        crash(&mut engine, &io);
        drop(engine);

        let mut engine = open();
        assert_eq!(engine.branch_ids(), vec![MAIN_BRANCH_ID]);
        engine
            .put(MAIN_BRANCH_ID, make_record(2, 7, "after".into(), 0))
            .unwrap();
        let child = engine.create_branch(MAIN_BRANCH_ID, 0, false).unwrap();

        let check = |engine: &ShardEngine<Arc<MemoryStorageIo>, Arc<MockClock>>| {
            let policy = engine.branch_policy(child).unwrap();
            assert_eq!(policy.parent_branch_id, MAIN_BRANCH_ID);
            assert_eq!(policy.fork_lsn, 2);
            assert_eq!(policy.expires_at_ns, 0);
            assert_eq!(policy.tombstone_retention_ns, 0);
            assert_eq!(policy.flags, branch_flags::ALLOW_DESTRUCTIVE);
            assert!(engine.get_owned(child, 1, None).unwrap().is_some());
            assert!(engine.get_owned(child, 2, None).unwrap().is_some());
            assert!(engine.get_owned(child, 3, None).unwrap().is_none());
        };
        check(&engine);
        drop(engine);
        check(&open());
    }

    fn main_manifest() -> PathBuf {
        PathBuf::from("/sim/shard_0_branch_0.manifest")
    }

    #[test]
    fn fork_ignores_child_manifest_left_by_interrupted_create() {
        assert_fork_ignores_leftover(|engine, io| {
            let registered_len = io.read_all(&main_manifest()).unwrap().len() as u64;
            engine.create_branch(MAIN_BRANCH_ID, 9_999, true).unwrap();
            // Crash before `AddBranch` reached `main`'s MANIFEST.
            io.set_len(&main_manifest(), registered_len).unwrap();
        });
    }

    #[test]
    fn fork_ignores_torn_child_manifest_header() {
        assert_fork_ignores_leftover(|_, io| {
            let path = PathBuf::from("/sim/shard_0_branch_1.manifest");
            io.write_at(&path, 0, b"ADB_BRN1").unwrap();
        });
    }

    #[test]
    fn fork_ignores_files_left_by_interrupted_drop() {
        assert_fork_ignores_leftover(|engine, io| {
            let child = engine.create_branch(MAIN_BRANCH_ID, 9_999, true).unwrap();
            engine
                .put(child, make_record(3, 7, "dropped".into(), 0))
                .unwrap();
            // Crash after `DropBranch` and before the child's files were unlinked.
            let mut main =
                ManifestLog::open_or_create(Arc::clone(io), main_manifest(), prod_main_policy())
                    .unwrap();
            main.append(ManifestOp::DropBranch { branch_id: child })
                .unwrap();
        });
    }

    /// Databases written by older builds can already hold the WAL of a dropped branch: a child flush
    /// crashed before unlinking it and the drop skipped it. `flushes` picks its `file_seq`.
    fn assert_fork_ignores_wal_of_dropped_branch(flushes: u64) {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(1_000));
        let open = || {
            ShardEngine::open(
                Arc::clone(&io),
                Arc::clone(&clock),
                PathBuf::from("/sim"),
                0,
                prod_main_policy(),
            )
            .unwrap()
        };
        let record = |id: u64| make_record(id, 7, format!("r{id}"), 0);

        let mut engine = open();
        engine.put(MAIN_BRANCH_ID, record(1)).unwrap();
        let dropped = engine.create_branch(MAIN_BRANCH_ID, 0, false).unwrap();
        for _ in 1..flushes {
            engine.put(dropped, record(2)).unwrap();
            engine.flush_memtable(dropped).unwrap();
        }
        engine.put(dropped, record(3)).unwrap();
        let orphan = engine.wal_file_path(dropped).unwrap().to_path_buf();
        let bytes = io.read_all(&orphan).unwrap();
        engine.flush_memtable(dropped).unwrap();
        engine.drop_branch(dropped).unwrap();
        // `drop_branch` now unlinks it, so put it back as an older build would have left it.
        io.write_at(&orphan, 0, &bytes).unwrap();
        drop(engine);

        let mut engine = open();
        let child = engine.create_branch(MAIN_BRANCH_ID, 0, false).unwrap();
        // With more than one flush the orphan sits past the new WAL and needs a frame before it.
        for _ in 1..flushes {
            engine.put(child, record(4)).unwrap();
        }
        let check = |engine: &ShardEngine<Arc<MemoryStorageIo>, Arc<MockClock>>| {
            assert!(engine.get_owned(child, 1, None).unwrap().is_some());
            assert!(engine.get_owned(child, 2, None).unwrap().is_none());
            assert!(engine.get_owned(child, 3, None).unwrap().is_none());
        };
        check(&engine);
        drop(engine);
        check(&open());
    }

    #[test]
    fn fork_ignores_first_wal_of_dropped_branch() {
        assert_fork_ignores_wal_of_dropped_branch(1);
    }

    #[test]
    fn fork_ignores_later_wal_of_dropped_branch() {
        assert_fork_ignores_wal_of_dropped_branch(2);
    }

    #[test]
    fn fork_ignores_wal_left_by_interrupted_flush_of_a_dropped_branch() {
        assert_fork_ignores_leftover(|engine, io| {
            let child = engine.create_branch(MAIN_BRANCH_ID, 0, false).unwrap();
            engine
                .put(child, make_record(4, 7, "first".into(), 0))
                .unwrap();
            engine.flush_memtable(child).unwrap();
            engine
                .put(child, make_record(3, 7, "dropped".into(), 0))
                .unwrap();
            let wal2 = engine.wal_file_path(child).unwrap().to_path_buf();
            let superseded = io.read_all(&wal2).unwrap();
            engine.flush_memtable(child).unwrap();
            // Crash before that flush unlinked the WAL it replaced; the branch is dropped later.
            io.write_at(&wal2, 0, &superseded).unwrap();
            engine.drop_branch(child).unwrap();
            assert!(!io.exists(&wal2));
        });
    }

    #[test]
    fn flush_rotates_and_truncates_old_wal_with_crash_safe_reboot() {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(5_000));
        let root = PathBuf::from("/wal_rotate_test");

        let mut engine = ShardEngine::open(
            Arc::clone(&io),
            Arc::clone(&clock),
            root.clone(),
            0,
            prod_main_policy(),
        )
        .unwrap();

        assert_eq!(engine.wal_file_seq(MAIN_BRANCH_ID).unwrap(), 1);
        let wal1 = engine.wal_file_path(MAIN_BRANCH_ID).unwrap().to_path_buf();

        for id in 1u64..=3 {
            engine
                .put(
                    MAIN_BRANCH_ID,
                    make_record(id, 1, format!("pre-flush-{id}"), 0),
                )
                .unwrap();
        }
        assert!(io.exists(&wal1));
        assert!(engine.wal_write_offset(MAIN_BRANCH_ID).unwrap() > 4_096);

        // Flush rotates WAL to file_seq=2 and unlinks superseded wal_0_b0_1.log.
        let seg = engine.flush_memtable(MAIN_BRANCH_ID).unwrap().unwrap();
        assert_eq!(seg.max_lsn, 3);
        assert_eq!(engine.wal_file_seq(MAIN_BRANCH_ID).unwrap(), 2);
        assert_eq!(engine.durable_lsn(MAIN_BRANCH_ID).unwrap(), 3);
        assert_eq!(engine.wal_write_offset(MAIN_BRANCH_ID).unwrap(), 4_096);
        assert!(!io.exists(&wal1));
        let wal2 = engine.wal_file_path(MAIN_BRANCH_ID).unwrap().to_path_buf();
        assert!(io.exists(&wal2));

        // Post-flush writes land in wal_0_b0_2.log with continuous LSNs 4 and 5.
        let lsn4 = engine
            .put(MAIN_BRANCH_ID, make_record(4, 1, "post-flush-4".into(), 0))
            .unwrap();
        let lsn5 = engine
            .put(MAIN_BRANCH_ID, make_record(5, 1, "post-flush-5".into(), 0))
            .unwrap();
        assert_eq!(lsn4, 4);
        assert_eq!(lsn5, 5);

        // Inject torn tail garbage at the end of rotated wal_2 and reboot.
        let tail_off = engine.wal_write_offset(MAIN_BRANCH_ID).unwrap();
        io.write_at(&wal2, tail_off, b"TORN_AFTER_ROTATION")
            .unwrap();
        drop(engine);

        let mut recovered = ShardEngine::open(
            Arc::clone(&io),
            Arc::clone(&clock),
            root,
            0,
            prod_main_policy(),
        )
        .unwrap();
        assert_eq!(recovered.wal_file_seq(MAIN_BRANCH_ID).unwrap(), 2);
        assert_eq!(recovered.durable_lsn(MAIN_BRANCH_ID).unwrap(), 5);
        for id in 1u64..=3 {
            assert_eq!(
                recovered
                    .get_owned(MAIN_BRANCH_ID, id, None)
                    .unwrap()
                    .and_then(|r| r.text),
                Some(format!("pre-flush-{id}"))
            );
        }
        assert_eq!(
            recovered
                .get_owned(MAIN_BRANCH_ID, 4, None)
                .unwrap()
                .and_then(|r| r.text),
            Some("post-flush-4".to_string())
        );
        assert_eq!(
            recovered
                .get_owned(MAIN_BRANCH_ID, 5, None)
                .unwrap()
                .and_then(|r| r.text),
            Some("post-flush-5".to_string())
        );

        // Subsequent writes continue seamlessly at LSN 6.
        let lsn6 = recovered
            .put(MAIN_BRANCH_ID, make_record(6, 1, "post-reboot-6".into(), 0))
            .unwrap();
        assert_eq!(lsn6, 6);
    }

    #[test]
    fn gc_orphan_segments_reclaims_unreferenced_and_tmp_dirs_on_open() {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(1_000));
        let root = PathBuf::from("/gc_orphan_test");

        let mut engine = ShardEngine::open(
            Arc::clone(&io),
            Arc::clone(&clock),
            root.clone(),
            0,
            prod_main_policy(),
        )
        .unwrap();
        engine
            .put(MAIN_BRANCH_ID, make_record(1, 1, "live".into(), 0))
            .unwrap();
        let seg = engine.flush_memtable(MAIN_BRANCH_ID).unwrap().unwrap();
        drop(engine);

        // Plant an orphan segment directory and a leftover .tmp directory.
        let orphan_seg = root.join("seg_0_999/segment.meta");
        let tmp_dir = root.join("seg_0_1000.tmp/segment.meta");
        io.write_at(&orphan_seg, 0, b"orphan").unwrap();
        io.write_at(&tmp_dir, 0, b"tmp").unwrap();

        let reopened = ShardEngine::open(
            Arc::clone(&io),
            Arc::clone(&clock),
            root.clone(),
            0,
            prod_main_policy(),
        )
        .unwrap();
        // Opening keeps unreferenced directories; removing them is explicit.
        assert!(io.exists(&orphan_seg));
        reopened.gc_orphan_segments().unwrap();
        assert!(!io.exists(&orphan_seg));
        assert!(!io.exists(&tmp_dir));
        assert!(io.exists(&root.join(format!("seg_0_{}/segment.meta", seg.segment_id))));
        assert_eq!(
            reopened
                .get_owned(MAIN_BRANCH_ID, 1, None)
                .unwrap()
                .and_then(|r| r.text),
            Some("live".to_string())
        );
    }

    #[test]
    fn reclaim_expired_branches_drops_expired_children_on_open_and_compaction() {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(1_000));
        let root = PathBuf::from("/expired_branch_test");

        let mut engine = ShardEngine::open(
            Arc::clone(&io),
            Arc::clone(&clock),
            root.clone(),
            0,
            prod_main_policy(),
        )
        .unwrap();
        engine
            .put(MAIN_BRANCH_ID, make_record(1, 1, "v1".into(), 0))
            .unwrap();
        let short_lived = engine.create_branch(MAIN_BRANCH_ID, 2_000, false).unwrap();
        let durable = engine.create_branch(MAIN_BRANCH_ID, 0, false).unwrap();
        assert_eq!(
            engine.branch_ids(),
            vec![MAIN_BRANCH_ID, short_lived, durable]
        );

        // Advance clock past short_lived expiry and reopen.
        clock.advance_ns(1_500);
        drop(engine);

        let reopened = ShardEngine::open(
            Arc::clone(&io),
            Arc::clone(&clock),
            root,
            0,
            prod_main_policy(),
        )
        .unwrap();
        assert_eq!(reopened.branch_ids(), vec![MAIN_BRANCH_ID, durable]);
    }
}

#[cfg(test)]
mod safety_tests {
    use super::*;
    use crate::io::{MemoryStorageIo, MockClock};
    use std::sync::Arc;

    type Engine = ShardEngine<Arc<MemoryStorageIo>, Arc<MockClock>>;

    fn open(io: &Arc<MemoryStorageIo>, clock: &Arc<MockClock>) -> Engine {
        let policy = BranchPolicy {
            branch_id: MAIN_BRANCH_ID,
            parent_branch_id: MAIN_BRANCH_ID,
            fork_lsn: 0,
            created_at_ns: 0,
            expires_at_ns: 0,
            tombstone_retention_ns: 0,
            flags: 0,
        };
        ShardEngine::open(io.clone(), clock.clone(), PathBuf::from("/r"), 0, policy).unwrap()
    }

    fn rec(id: u64, text: &str) -> Record {
        Record {
            id,
            lsn: 0,
            tenant_id: 1,
            agent_id: 1,
            session_id: 1,
            created_at_ns: 1,
            expires_at_ns: 0,
            importance: 1.0,
            attrs: Default::default(),
            text: Some(text.into()),
            vector: None,
            edges: Default::default(),
            blob_ref: None,
        }
    }

    #[test]
    fn damaged_manifest_does_not_delete_segments_on_open() {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(1_000));
        let mut e = open(&io, &clock);
        e.put(MAIN_BRANCH_ID, rec(1, "keep")).unwrap();
        let seg = e.flush_memtable(MAIN_BRANCH_ID).unwrap().unwrap();
        drop(e);
        let manifest = PathBuf::from("/r/shard_0_branch_0.manifest");
        io.write_at(&manifest, 80, &[0xff; 4]).unwrap();
        drop(open(&io, &clock));
        let meta = format!("/r/seg_0_{}/segment.meta", seg.segment_id);
        assert!(io.exists(Path::new(&meta)));
    }

    #[test]
    fn dropping_a_parent_is_refused_while_a_child_reads_through_it() {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(1_000));
        let mut e = open(&io, &clock);
        let parent = e.create_branch(MAIN_BRANCH_ID, 0, false).unwrap();
        e.put(parent, rec(1, "inherited")).unwrap();
        let child = e.create_branch(parent, 0, false).unwrap();

        assert!(matches!(
            e.drop_branch(parent),
            Err(DbError::BranchHasChildren { branch_id, child_id })
                if branch_id == parent && child_id == child
        ));
        assert!(e.get_owned(child, 1, None).unwrap().is_some());
        drop(e);
        let mut e = open(&io, &clock);
        assert!(e.get_owned(child, 1, None).unwrap().is_some());

        e.drop_branch(child).unwrap();
        e.drop_branch(parent).unwrap();
        assert_eq!(e.branch_ids(), vec![MAIN_BRANCH_ID]);
    }

    #[test]
    fn expired_parent_keeps_live_child_data() {
        let io = Arc::new(MemoryStorageIo::new());
        let clock = Arc::new(MockClock::new(1_000));
        let mut e = open(&io, &clock);
        let parent = e.create_branch(MAIN_BRANCH_ID, 2_000, false).unwrap();
        e.put(parent, rec(1, "inherited")).unwrap();
        let child = e.create_branch(parent, 0, false).unwrap();
        clock.advance_ns(5_000);
        drop(e);
        let e = open(&io, &clock);
        assert!(e.get_owned(child, 1, None).unwrap().is_some());
    }
}
