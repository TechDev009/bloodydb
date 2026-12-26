//! CRC32-checked `MANIFEST` & `ADB_BRN1` zero-copy branch manifest log.
//!
//! Matches Section 4 and Section 5 of `docs/STORAGE_FORMAT.md`.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};

use db_primitives::{align_up, checksum_crc32, read_u32_le, read_u64_le};

use crate::error::{DbError, Result};
use crate::io::StorageIo;
use crate::record::BranchPolicy;

pub const BRANCH_MANIFEST_MAGIC: &[u8; 8] = b"ADB_BRN1";
pub const BRANCH_MANIFEST_HEADER_LEN: usize = 80;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentRef {
    pub segment_id: u64,
    pub level: u8,
    pub min_lsn: u64,
    pub max_lsn: u64,
    pub record_count: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManifestOp {
    AddSegment(SegmentRef),
    DropSegment { segment_id: u64 },
    Checkpoint { checkpoint_lsn: u64 },
    WalRotate { file_seq: u64, checkpoint_lsn: u64 },
    AddBranch { branch_id: u64 },
    DropBranch { branch_id: u64 },
    PinSegment(SegmentRef),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestState {
    pub policy: BranchPolicy,
    pub active_segments: BTreeMap<u64, SegmentRef>,
    /// Parent immutable segments pinned at `fork_lsn` (kept separate from branch-owned segments).
    pub pinned_segments: BTreeMap<u64, SegmentRef>,
    /// Live child branch IDs recorded in `main`'s manifest for crash-safe branch recovery.
    pub active_child_branches: BTreeSet<u64>,
    /// Highest ID ever passed to `AddBranch`, dropped branches included. IDs are never reissued:
    /// a dropped branch can leave WAL files behind that its successor would replay.
    pub max_child_branch_id: u64,
    pub checkpoint_lsn: u64,
    pub wal_file_seq: u64,
    pub wal_base_lsn: u64,
}

impl ManifestState {
    pub fn new(policy: BranchPolicy) -> Self {
        Self {
            policy,
            active_segments: BTreeMap::new(),
            pinned_segments: BTreeMap::new(),
            active_child_branches: BTreeSet::new(),
            max_child_branch_id: 0,
            checkpoint_lsn: policy.fork_lsn,
            wal_file_seq: 1,
            wal_base_lsn: policy.fork_lsn + 1,
        }
    }

    pub fn apply(&mut self, op: ManifestOp) {
        match op {
            ManifestOp::AddSegment(seg) => {
                if seg.max_lsn > self.checkpoint_lsn {
                    self.checkpoint_lsn = seg.max_lsn;
                }
                self.active_segments.insert(seg.segment_id, seg);
            }
            ManifestOp::DropSegment { segment_id } => {
                self.active_segments.remove(&segment_id);
                self.pinned_segments.remove(&segment_id);
            }
            ManifestOp::Checkpoint { checkpoint_lsn } => {
                if checkpoint_lsn > self.checkpoint_lsn {
                    self.checkpoint_lsn = checkpoint_lsn;
                }
            }
            ManifestOp::WalRotate {
                file_seq,
                checkpoint_lsn,
            } => {
                self.wal_file_seq = file_seq;
                if checkpoint_lsn > self.checkpoint_lsn {
                    self.checkpoint_lsn = checkpoint_lsn;
                }
                self.wal_base_lsn = checkpoint_lsn + 1;
            }
            ManifestOp::AddBranch { branch_id } => {
                self.active_child_branches.insert(branch_id);
                self.max_child_branch_id = self.max_child_branch_id.max(branch_id);
            }
            ManifestOp::DropBranch { branch_id } => {
                self.active_child_branches.remove(&branch_id);
            }
            ManifestOp::PinSegment(seg) => {
                self.pinned_segments.insert(seg.segment_id, seg);
            }
        }
    }

    /// Computes the union of all `segment_id`s still referenced across `main` and active branches.
    /// Orphan GC and compaction must never unlink any segment present in this set.
    pub fn union_referenced_segments(states: &[&Self]) -> HashSet<u64> {
        let mut referenced = HashSet::new();
        for state in states {
            for &seg_id in state.active_segments.keys() {
                referenced.insert(seg_id);
            }
            for &seg_id in state.pinned_segments.keys() {
                referenced.insert(seg_id);
            }
        }
        referenced
    }
}

pub fn encode_branch_header(policy: &BranchPolicy) -> [u8; BRANCH_MANIFEST_HEADER_LEN] {
    let mut buf = [0u8; BRANCH_MANIFEST_HEADER_LEN];
    buf[0..8].copy_from_slice(BRANCH_MANIFEST_MAGIC);
    buf[8..16].copy_from_slice(&policy.branch_id.to_le_bytes());
    buf[16..24].copy_from_slice(&policy.parent_branch_id.to_le_bytes());
    buf[24..32].copy_from_slice(&policy.fork_lsn.to_le_bytes());
    buf[32..40].copy_from_slice(&policy.created_at_ns.to_le_bytes());
    buf[40..48].copy_from_slice(&policy.expires_at_ns.to_le_bytes());
    buf[48..56].copy_from_slice(&policy.tombstone_retention_ns.to_le_bytes());
    buf[56..60].copy_from_slice(&policy.flags.to_le_bytes());
    let crc = checksum_crc32(&buf[0..76]);
    buf[76..80].copy_from_slice(&crc.to_le_bytes());
    buf
}

pub fn decode_branch_header(bytes: &[u8]) -> Result<BranchPolicy> {
    if bytes.len() < BRANCH_MANIFEST_HEADER_LEN {
        return Err(DbError::CorruptManifest(format!(
            "manifest shorter than 80-byte header ({} bytes)",
            bytes.len()
        )));
    }
    if &bytes[0..8] != BRANCH_MANIFEST_MAGIC {
        return Err(DbError::CorruptManifest(
            "invalid branch manifest magic".to_owned(),
        ));
    }
    let stored_crc = read_u32_le(bytes, 76)
        .ok_or_else(|| DbError::CorruptManifest("missing header crc".to_owned()))?;
    let computed_crc = checksum_crc32(&bytes[0..76]);
    if stored_crc != computed_crc {
        return Err(DbError::CorruptManifest(format!(
            "header crc mismatch: stored {stored_crc:#x} != computed {computed_crc:#x}"
        )));
    }
    Ok(BranchPolicy {
        branch_id: read_u64_le(bytes, 8).unwrap_or(0),
        parent_branch_id: read_u64_le(bytes, 16).unwrap_or(0),
        fork_lsn: read_u64_le(bytes, 24).unwrap_or(0),
        created_at_ns: read_u64_le(bytes, 32).unwrap_or(0),
        expires_at_ns: read_u64_le(bytes, 40).unwrap_or(0),
        tombstone_retention_ns: read_u64_le(bytes, 48).unwrap_or(0),
        flags: read_u32_le(bytes, 56).unwrap_or(0),
    })
}

/// Frame layout (8-byte aligned):
/// `[crc32: u32][payload_len: u32][op_tag: u8][payload...][0..7 pad]`
fn encode_manifest_frame(op: ManifestOp) -> Vec<u8> {
    let mut payload = Vec::with_capacity(32);
    match op {
        ManifestOp::AddSegment(seg) => {
            payload.push(1);
            payload.extend_from_slice(&seg.segment_id.to_le_bytes());
            payload.push(seg.level);
            payload.extend_from_slice(&seg.min_lsn.to_le_bytes());
            payload.extend_from_slice(&seg.max_lsn.to_le_bytes());
            payload.extend_from_slice(&seg.record_count.to_le_bytes());
        }
        ManifestOp::DropSegment { segment_id } => {
            payload.push(2);
            payload.extend_from_slice(&segment_id.to_le_bytes());
        }
        ManifestOp::Checkpoint { checkpoint_lsn } => {
            payload.push(3);
            payload.extend_from_slice(&checkpoint_lsn.to_le_bytes());
        }
        ManifestOp::WalRotate {
            file_seq,
            checkpoint_lsn,
        } => {
            payload.push(4);
            payload.extend_from_slice(&file_seq.to_le_bytes());
            payload.extend_from_slice(&checkpoint_lsn.to_le_bytes());
        }
        ManifestOp::AddBranch { branch_id } => {
            payload.push(5);
            payload.extend_from_slice(&branch_id.to_le_bytes());
        }
        ManifestOp::DropBranch { branch_id } => {
            payload.push(6);
            payload.extend_from_slice(&branch_id.to_le_bytes());
        }
        ManifestOp::PinSegment(seg) => {
            payload.push(7);
            payload.extend_from_slice(&seg.segment_id.to_le_bytes());
            payload.push(seg.level);
            payload.extend_from_slice(&seg.min_lsn.to_le_bytes());
            payload.extend_from_slice(&seg.max_lsn.to_le_bytes());
            payload.extend_from_slice(&seg.record_count.to_le_bytes());
        }
    }

    let raw_len = 8 + payload.len();
    let aligned_len = align_up(raw_len, 8);
    let mut frame = vec![0u8; aligned_len];
    let payload_len = u32::try_from(payload.len()).expect("manifest payload too large");
    frame[4..8].copy_from_slice(&payload_len.to_le_bytes());
    frame[8..raw_len].copy_from_slice(&payload);
    let crc = checksum_crc32(&frame[4..raw_len]);
    frame[0..4].copy_from_slice(&crc.to_le_bytes());
    frame
}

fn decode_manifest_frame(bytes: &[u8], offset: usize) -> Option<(ManifestOp, usize)> {
    if offset + 8 > bytes.len() {
        return None;
    }
    let stored_crc = read_u32_le(bytes, offset)?;
    let payload_len = read_u32_le(bytes, offset + 4)? as usize;
    let raw_end = offset.checked_add(8)?.checked_add(payload_len)?;
    let next_off = align_up(raw_end, 8);
    if next_off > bytes.len() || payload_len == 0 {
        return None;
    }
    if stored_crc != checksum_crc32(&bytes[offset + 4..raw_end]) {
        return None;
    }

    let p = &bytes[offset + 8..raw_end];
    let op = match p[0] {
        1 if p.len() == 30 => ManifestOp::AddSegment(SegmentRef {
            segment_id: read_u64_le(p, 1)?,
            level: p[9],
            min_lsn: read_u64_le(p, 10)?,
            max_lsn: read_u64_le(p, 18)?,
            record_count: read_u32_le(p, 26)?,
        }),
        2 if p.len() == 9 => ManifestOp::DropSegment {
            segment_id: read_u64_le(p, 1)?,
        },
        3 if p.len() == 9 => ManifestOp::Checkpoint {
            checkpoint_lsn: read_u64_le(p, 1)?,
        },
        4 if p.len() == 17 => ManifestOp::WalRotate {
            file_seq: read_u64_le(p, 1)?,
            checkpoint_lsn: read_u64_le(p, 9)?,
        },
        5 if p.len() == 9 => ManifestOp::AddBranch {
            branch_id: read_u64_le(p, 1)?,
        },
        6 if p.len() == 9 => ManifestOp::DropBranch {
            branch_id: read_u64_le(p, 1)?,
        },
        7 if p.len() == 30 => ManifestOp::PinSegment(SegmentRef {
            segment_id: read_u64_le(p, 1)?,
            level: p[9],
            min_lsn: read_u64_le(p, 10)?,
            max_lsn: read_u64_le(p, 18)?,
            record_count: read_u32_le(p, 26)?,
        }),
        _ => return None,
    };
    Some((op, next_off))
}

/// Durable append-only `MANIFEST` writer and replayer for `main` or any child branch.
pub struct ManifestLog<S: StorageIo> {
    io: S,
    path: PathBuf,
    write_offset: u64,
    state: ManifestState,
}

impl<S: StorageIo> ManifestLog<S> {
    /// Creates a new manifest file or replays an existing one (clipping any torn tail frame).
    pub fn open_or_create(io: S, path: PathBuf, default_policy: BranchPolicy) -> Result<Self> {
        if !io.exists(&path) {
            let hdr = encode_branch_header(&default_policy);
            io.write_at(&path, 0, &hdr)?;
            io.sync_file(&path)?;
            return Ok(Self {
                io,
                path,
                write_offset: BRANCH_MANIFEST_HEADER_LEN as u64,
                state: ManifestState::new(default_policy),
            });
        }

        let bytes = io.read_all(&path)?;
        let policy = decode_branch_header(&bytes)?;
        let mut state = ManifestState::new(policy);
        let mut offset = BRANCH_MANIFEST_HEADER_LEN;

        while offset < bytes.len() {
            match decode_manifest_frame(&bytes, offset) {
                Some((op, next_off)) => {
                    state.apply(op);
                    offset = next_off;
                }
                None => {
                    // Clip torn tail frame cleanly so future appends start at a valid boundary.
                    io.set_len(&path, offset as u64)?;
                    io.sync_file(&path)?;
                    break;
                }
            }
        }

        Ok(Self {
            io,
            path,
            write_offset: offset as u64,
            state,
        })
    }

    pub fn append(&mut self, op: ManifestOp) -> Result<()> {
        let frame = encode_manifest_frame(op);
        self.io.write_at(&self.path, self.write_offset, &frame)?;
        self.io.sync_file(&self.path)?;
        self.write_offset += frame.len() as u64;
        self.state.apply(op);
        Ok(())
    }

    pub fn state(&self) -> &ManifestState {
        &self.state
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::io::MemoryStorageIo;
    use crate::record::{branch_flags, MAIN_BRANCH_ID};

    struct SharedMem(Arc<MemoryStorageIo>);

    impl StorageIo for SharedMem {
        fn read_all(&self, path: &Path) -> Result<Vec<u8>> {
            self.0.read_all(path)
        }
        fn write_at(&self, path: &Path, offset: u64, data: &[u8]) -> Result<()> {
            self.0.write_at(path, offset, data)
        }
        fn set_len(&self, path: &Path, len: u64) -> Result<()> {
            self.0.set_len(path, len)
        }
        fn sync_file(&self, path: &Path) -> Result<()> {
            self.0.sync_file(path)
        }
        fn exists(&self, path: &Path) -> bool {
            self.0.exists(path)
        }
    }

    fn main_policy() -> BranchPolicy {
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

    #[test]
    fn manifest_replay_and_torn_tail_clip() {
        let mem = Arc::new(MemoryStorageIo::new());
        let path = PathBuf::from("branch_0.manifest");

        let mut log =
            ManifestLog::open_or_create(SharedMem(Arc::clone(&mem)), path.clone(), main_policy())
                .unwrap();
        log.append(ManifestOp::AddSegment(SegmentRef {
            segment_id: 10,
            level: 0,
            min_lsn: 1,
            max_lsn: 50,
            record_count: 50,
        }))
        .unwrap();
        log.append(ManifestOp::AddSegment(SegmentRef {
            segment_id: 11,
            level: 0,
            min_lsn: 51,
            max_lsn: 100,
            record_count: 50,
        }))
        .unwrap();

        let corrupt_off = log.write_offset as usize;
        log.append(ManifestOp::DropSegment { segment_id: 10 })
            .unwrap();
        // Corrupt the DropSegment frame to simulate a mid-write crash.
        mem.corrupt_byte(&path, corrupt_off + 9);

        let reopened =
            ManifestLog::open_or_create(SharedMem(Arc::clone(&mem)), path, main_policy()).unwrap();
        assert_eq!(reopened.state().checkpoint_lsn, 100);
        assert!(reopened.state().active_segments.contains_key(&10));
        assert!(reopened.state().active_segments.contains_key(&11));
        assert!(reopened.state().policy.blocks_destructive());
    }

    #[test]
    fn union_gc_preserves_segments_pinned_by_branches() {
        let mut main = ManifestState::new(main_policy());
        main.apply(ManifestOp::AddSegment(SegmentRef {
            segment_id: 1,
            level: 0,
            min_lsn: 1,
            max_lsn: 50,
            record_count: 50,
        }));
        main.apply(ManifestOp::AddSegment(SegmentRef {
            segment_id: 2,
            level: 1,
            min_lsn: 1,
            max_lsn: 100,
            record_count: 90,
        }));
        // Main compacted segment 1 into segment 2 and dropped segment 1.
        main.apply(ManifestOp::DropSegment { segment_id: 1 });

        let mut child = ManifestState::new(BranchPolicy {
            branch_id: 2,
            parent_branch_id: MAIN_BRANCH_ID,
            fork_lsn: 50,
            created_at_ns: 2_000,
            expires_at_ns: 9_000,
            tombstone_retention_ns: 0,
            flags: branch_flags::ALLOW_DESTRUCTIVE,
        });
        child.apply(ManifestOp::AddSegment(SegmentRef {
            segment_id: 1,
            level: 0,
            min_lsn: 1,
            max_lsn: 50,
            record_count: 50,
        }));

        let referenced = ManifestState::union_referenced_segments(&[&main, &child]);
        assert!(referenced.contains(&1));
        assert!(referenced.contains(&2));
    }
}
