//! CRC-checked, `prev_lsn`-chained Write-Ahead Log (`ADB_WAL1`) and crash-recovery scanner.
//!
//! Matches the exact byte layout in `docs/STORAGE_FORMAT.md`.

use std::path::{Path, PathBuf};

use db_primitives::{align_up, checksum_crc32, read_u16_le, read_u32_le, read_u64_le};

use crate::error::{DbError, Result};
use crate::io::StorageIo;

pub const WAL_MAGIC: &[u8; 8] = b"ADB_WAL1";
pub const WAL_VERSION: u16 = 1;
pub const WAL_HEADER_LEN: usize = 64;
pub const WAL_HEADER_PADDED_LEN: usize = 4_096;
pub const WAL_FRAME_HEADER_LEN: usize = 32;
pub const MAX_WAL_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;
/// Disk space reserved for a new WAL file without changing its length.
pub const WAL_PREALLOC_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WalOp {
    Put = 1,
    Delete = 2,
    BatchCommit = 3,
    Checkpoint = 4,
    SegCommit = 5,
}

impl WalOp {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Put),
            2 => Some(Self::Delete),
            3 => Some(Self::BatchCommit),
            4 => Some(Self::Checkpoint),
            5 => Some(Self::SegCommit),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalFileHeader {
    pub version: u16,
    pub shard_id: u16,
    pub flags: u32,
    pub file_seq: u64,
    pub base_lsn: u64,
    pub created_at_ns: u64,
}

impl WalFileHeader {
    pub fn encode_padded_4k(&self) -> [u8; WAL_HEADER_PADDED_LEN] {
        let mut buf = [0u8; WAL_HEADER_PADDED_LEN];
        buf[0..8].copy_from_slice(WAL_MAGIC);
        buf[8..10].copy_from_slice(&self.version.to_le_bytes());
        buf[10..12].copy_from_slice(&self.shard_id.to_le_bytes());
        buf[12..16].copy_from_slice(&self.flags.to_le_bytes());
        buf[16..24].copy_from_slice(&self.file_seq.to_le_bytes());
        buf[24..32].copy_from_slice(&self.base_lsn.to_le_bytes());
        buf[32..40].copy_from_slice(&self.created_at_ns.to_le_bytes());
        let crc = checksum_crc32(&buf[0..60]);
        buf[60..64].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    pub fn decode_and_verify(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < WAL_HEADER_PADDED_LEN {
            return Err(DbError::CorruptWalHeader(format!(
                "file shorter than 4096-byte header ({} bytes)",
                bytes.len()
            )));
        }
        if &bytes[0..8] != WAL_MAGIC {
            return Err(DbError::CorruptWalHeader("invalid WAL magic".to_owned()));
        }
        let stored_crc = read_u32_le(bytes, 60)
            .ok_or_else(|| DbError::CorruptWalHeader("missing header crc".to_owned()))?;
        let computed_crc = checksum_crc32(&bytes[0..60]);
        if stored_crc != computed_crc {
            return Err(DbError::CorruptWalHeader(format!(
                "header crc mismatch: stored {stored_crc:#x} != computed {computed_crc:#x}"
            )));
        }
        let version = read_u16_le(bytes, 8).unwrap_or(0);
        if version != WAL_VERSION {
            return Err(DbError::CorruptWalHeader(format!(
                "unsupported WAL version {version}"
            )));
        }
        Ok(Self {
            version,
            shard_id: read_u16_le(bytes, 10).unwrap_or(0),
            flags: read_u32_le(bytes, 12).unwrap_or(0),
            file_seq: read_u64_le(bytes, 16).unwrap_or(0),
            base_lsn: read_u64_le(bytes, 24).unwrap_or(0),
            created_at_ns: read_u64_le(bytes, 32).unwrap_or(0),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalFrame {
    pub lsn: u64,
    pub prev_lsn: u64,
    pub op: WalOp,
    pub codec: u8,
    pub flags: u16,
    pub payload: Vec<u8>,
}

impl WalFrame {
    pub fn encode_aligned_into(&self, out: &mut Vec<u8>) -> Result<()> {
        if self.payload.len() > MAX_WAL_PAYLOAD_BYTES {
            return Err(DbError::PayloadTooLarge {
                len: self.payload.len(),
                max: MAX_WAL_PAYLOAD_BYTES,
            });
        }
        let start = out.len();
        let raw_len = WAL_FRAME_HEADER_LEN + self.payload.len();
        let aligned_len = align_up(raw_len, 8);
        out.resize(start + aligned_len, 0);

        let payload_len_u32 =
            u32::try_from(self.payload.len()).map_err(|_| DbError::PayloadTooLarge {
                len: self.payload.len(),
                max: MAX_WAL_PAYLOAD_BYTES,
            })?;

        let frame = &mut out[start..start + aligned_len];
        frame[4..8].copy_from_slice(&payload_len_u32.to_le_bytes());
        frame[8..16].copy_from_slice(&self.lsn.to_le_bytes());
        frame[16..24].copy_from_slice(&self.prev_lsn.to_le_bytes());
        frame[24] = self.op as u8;
        frame[25] = self.codec;
        frame[26..28].copy_from_slice(&self.flags.to_le_bytes());
        frame[WAL_FRAME_HEADER_LEN..raw_len].copy_from_slice(&self.payload);

        let crc = checksum_crc32(&frame[4..raw_len]);
        frame[0..4].copy_from_slice(&crc.to_le_bytes());
        Ok(())
    }

    /// Decodes one frame at `offset`, returning `(frame, next_aligned_offset)`.
    pub fn decode_at(bytes: &[u8], offset: usize) -> std::result::Result<(Self, usize), String> {
        if offset + WAL_FRAME_HEADER_LEN > bytes.len() {
            return Err("truncated frame header".to_owned());
        }
        let stored_crc = read_u32_le(bytes, offset).ok_or("missing crc")?;
        let payload_len = read_u32_le(bytes, offset + 4).ok_or("missing payload_len")? as usize;
        if payload_len > MAX_WAL_PAYLOAD_BYTES {
            return Err(format!("payload_len {payload_len} exceeds cap"));
        }
        let raw_end = offset
            .checked_add(WAL_FRAME_HEADER_LEN)
            .and_then(|v| v.checked_add(payload_len))
            .ok_or("frame offset overflow")?;
        let next_off = align_up(raw_end, 8);
        if next_off > bytes.len() {
            return Err("truncated frame payload".to_owned());
        }
        let computed_crc = checksum_crc32(&bytes[offset + 4..raw_end]);
        if stored_crc != computed_crc {
            return Err(format!(
                "crc mismatch: stored {stored_crc:#x} != computed {computed_crc:#x}"
            ));
        }
        let lsn = read_u64_le(bytes, offset + 8).ok_or("missing lsn")?;
        let prev_lsn = read_u64_le(bytes, offset + 16).ok_or("missing prev_lsn")?;
        let op = WalOp::from_u8(bytes[offset + 24]).ok_or("unknown wal op")?;
        let codec = bytes[offset + 25];
        let flags = read_u16_le(bytes, offset + 26).ok_or("missing flags")?;
        let payload = bytes[offset + WAL_FRAME_HEADER_LEN..raw_end].to_vec();

        Ok((
            Self {
                lsn,
                prev_lsn,
                op,
                codec,
                flags,
                payload,
            },
            next_off,
        ))
    }
}

/// How far a write has got by the time it is acknowledged.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Durability {
    /// On stable storage.
    #[default]
    Full,
    /// Handed to the operating system and not synced. A write survives a crash of the process, but
    /// a crash of the operating system or a power loss can lose the most recent ones. Flushed
    /// segments and manifests are synced all the same.
    Buffered,
}

/// Group-commit WAL writer for a single shard.
pub struct WalWriter<S: StorageIo> {
    io: S,
    path: PathBuf,
    write_offset: u64,
    last_lsn: u64,
    staging: Vec<u8>,
    durability: Durability,
}

impl<S: StorageIo> WalWriter<S> {
    pub fn create(io: S, path: PathBuf, header: WalFileHeader) -> Result<Self> {
        let encoded_hdr = header.encode_padded_4k();
        io.write_at(&path, 0, &encoded_hdr)?;
        io.preallocate(&path, WAL_PREALLOC_BYTES)?;
        io.sync_file(&path)?;
        Ok(Self {
            io,
            path,
            write_offset: WAL_HEADER_PADDED_LEN as u64,
            last_lsn: header.base_lsn.saturating_sub(1),
            staging: Vec::with_capacity(64 * 1024),
            durability: Durability::Full,
        })
    }

    /// Reopens an existing WAL at the exact `write_offset` and `last_lsn` returned by `recover_wal_file`.
    pub fn open_at(io: S, path: PathBuf, write_offset: u64, last_lsn: u64) -> Self {
        Self {
            io,
            path,
            write_offset,
            last_lsn,
            staging: Vec::with_capacity(64 * 1024),
            durability: Durability::Full,
        }
    }

    pub fn set_durability(&mut self, durability: Durability) {
        self.durability = durability;
    }

    /// Puts every frame written so far on stable storage.
    pub fn sync(&self) -> Result<()> {
        self.io.sync_file(&self.path)
    }

    #[inline]
    pub fn durable_lsn(&self) -> u64 {
        self.last_lsn
    }

    #[inline]
    pub fn write_offset(&self) -> u64 {
        self.write_offset
    }

    pub fn stage_record(&mut self, op: WalOp, flags: u16, payload: Vec<u8>) -> Result<u64> {
        let prev_lsn = self.last_lsn;
        let lsn = prev_lsn + 1;
        let frame = WalFrame {
            lsn,
            prev_lsn,
            op,
            codec: 0,
            flags,
            payload,
        };
        frame.encode_aligned_into(&mut self.staging)?;
        self.last_lsn = lsn;
        Ok(lsn)
    }

    /// Writes all staged frames in one go and, under [`Durability::Full`], syncs them. Returns the
    /// last LSN written.
    pub fn commit_batch(&mut self) -> Result<u64> {
        if self.staging.is_empty() {
            return Ok(self.last_lsn);
        }
        self.io
            .write_at(&self.path, self.write_offset, &self.staging)?;
        if self.durability == Durability::Full {
            self.io.sync_file(&self.path)?;
        }
        self.write_offset += self.staging.len() as u64;
        self.staging.clear();
        Ok(self.last_lsn)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct WalRecoveryReport {
    pub frames: Vec<WalFrame>,
    pub valid_end_offset: u64,
    pub last_valid_lsn: u64,
    pub truncated_tail: bool,
}

/// Scans a WAL file from offset 4096, verifying CRC32 + `prev_lsn` chaining.
///
/// If `is_final_file` is `true`, a torn or zeroed tail is clipped cleanly via `set_len` + `sync_file`.
/// If `is_final_file` is `false`, any mid-history corruption returns `Err(DbError::CorruptWal)`.
pub fn recover_wal_file<S: StorageIo>(
    io: &S,
    path: &Path,
    expected_prev_lsn: u64,
    is_final_file: bool,
) -> Result<WalRecoveryReport> {
    let bytes = io.read_all(path)?;
    let _header = WalFileHeader::decode_and_verify(&bytes)?;

    let mut offset = WAL_HEADER_PADDED_LEN;
    let mut last_lsn = expected_prev_lsn;
    let mut frames = Vec::new();
    let mut truncated_tail = false;

    while offset < bytes.len() {
        // Stop cleanly at zeroed pre-allocated tail space.
        if bytes[offset..bytes.len().min(offset + 8)]
            .iter()
            .all(|&b| b == 0)
        {
            if is_final_file && offset < bytes.len() {
                io.set_len(path, offset as u64)?;
                io.sync_file(path)?;
                truncated_tail = true;
            }
            break;
        }

        match WalFrame::decode_at(&bytes, offset) {
            Ok((frame, next_off)) if frame.prev_lsn == last_lsn && frame.lsn == last_lsn + 1 => {
                last_lsn = frame.lsn;
                frames.push(frame);
                offset = next_off;
            }
            Ok((frame, _)) => {
                if is_final_file {
                    io.set_len(path, offset as u64)?;
                    io.sync_file(path)?;
                    truncated_tail = true;
                    break;
                }
                return Err(DbError::CorruptWal {
                    offset: offset as u64,
                    reason: format!(
                        "broken LSN chain: expected prev={last_lsn}/lsn={}, got prev={}/lsn={}",
                        last_lsn + 1,
                        frame.prev_lsn,
                        frame.lsn
                    ),
                });
            }
            Err(reason) => {
                if is_final_file {
                    io.set_len(path, offset as u64)?;
                    io.sync_file(path)?;
                    truncated_tail = true;
                    break;
                }
                return Err(DbError::CorruptWal {
                    offset: offset as u64,
                    reason,
                });
            }
        }
    }

    Ok(WalRecoveryReport {
        frames,
        valid_end_offset: offset as u64,
        last_valid_lsn: last_lsn,
        truncated_tail,
    })
}

/// Whether `path` holds at least one CRC-valid frame. A WAL after the `MANIFEST`'s `wal_file_seq`
/// belongs to the replay sequence only if it does: a flush that crashed before `WalRotate` leaves a
/// header-only file behind, which must be ignored.
pub(crate) fn wal_has_frames<S: StorageIo>(io: &S, path: &Path) -> Result<bool> {
    if !io.exists(path) {
        return Ok(false);
    }
    Ok(WalFrame::decode_at(&io.read_all(path)?, WAL_HEADER_PADDED_LEN).is_ok())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use super::*;
    use crate::io::MemoryStorageIo;

    struct SharedMem(Arc<MemoryStorageIo>);

    /// Counts syncs.
    struct Counting(Arc<MemoryStorageIo>, Arc<AtomicUsize>);

    impl StorageIo for Counting {
        fn read_all(&self, path: &Path) -> Result<Vec<u8>> {
            self.0.read_all(path)
        }
        fn write_at(&self, path: &Path, offset: u64, data: &[u8]) -> Result<()> {
            self.0.write_at(path, offset, data)
        }
        fn set_len(&self, path: &Path, len: u64) -> Result<()> {
            self.0.set_len(path, len)
        }
        fn sync_file(&self, _path: &Path) -> Result<()> {
            self.1.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn exists(&self, path: &Path) -> bool {
            self.0.exists(path)
        }
    }

    #[test]
    fn buffered_writes_are_not_synced_until_asked() {
        let mem = Arc::new(MemoryStorageIo::new());
        let syncs = Arc::new(AtomicUsize::new(0));
        let path = PathBuf::from("wal_0_1.log");
        let hdr = WalFileHeader {
            version: WAL_VERSION,
            shard_id: 0,
            flags: 0,
            file_seq: 1,
            base_lsn: 1,
            created_at_ns: 1,
        };
        let io = Counting(Arc::clone(&mem), Arc::clone(&syncs));
        let mut writer = WalWriter::create(io, path.clone(), hdr).unwrap();
        let commit = |writer: &mut WalWriter<Counting>| {
            writer.stage_record(WalOp::Put, 0, b"rec".to_vec()).unwrap();
            writer.commit_batch().unwrap();
            syncs.load(Ordering::SeqCst)
        };

        let created = syncs.load(Ordering::SeqCst);
        assert_eq!(commit(&mut writer), created + 1);
        writer.set_durability(Durability::Buffered);
        assert_eq!(commit(&mut writer), created + 1);
        writer.sync().unwrap();
        assert_eq!(syncs.load(Ordering::SeqCst), created + 2);
        let report = recover_wal_file(&*mem, &path, 0, true).unwrap();
        assert_eq!(report.last_valid_lsn, 2);
    }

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

    #[test]
    fn group_commit_and_torn_tail_recovery() {
        let mem = Arc::new(MemoryStorageIo::new());
        let path = PathBuf::from("wal_0_1.log");
        let hdr = WalFileHeader {
            version: WAL_VERSION,
            shard_id: 0,
            flags: 0,
            file_seq: 1,
            base_lsn: 1,
            created_at_ns: 1_700_000_000,
        };

        let mut writer = WalWriter::create(SharedMem(Arc::clone(&mem)), path.clone(), hdr).unwrap();
        assert_eq!(
            writer
                .stage_record(WalOp::Put, 0, b"rec-1".to_vec())
                .unwrap(),
            1
        );
        assert_eq!(
            writer
                .stage_record(WalOp::Put, 1, b"rec-2".to_vec())
                .unwrap(),
            2
        );
        assert_eq!(writer.commit_batch().unwrap(), 2);

        // Append a third record and simulate a torn tail write by flipping a byte inside it.
        let offset_before_third = writer.write_offset as usize;
        assert_eq!(
            writer
                .stage_record(WalOp::Delete, 0, b"rec-3".to_vec())
                .unwrap(),
            3
        );
        assert_eq!(writer.commit_batch().unwrap(), 3);
        mem.corrupt_byte(&path, offset_before_third + 10);

        let report = recover_wal_file(&*mem, &path, 0, true).unwrap();
        assert!(report.truncated_tail);
        assert_eq!(report.last_valid_lsn, 2);
        assert_eq!(report.frames.len(), 2);
        assert_eq!(report.frames[0].payload, b"rec-1");
        assert_eq!(report.frames[1].payload, b"rec-2");
        assert_eq!(report.valid_end_offset, offset_before_third as u64);
    }

    #[test]
    fn corruption_in_non_final_wal_halts_instead_of_truncating() {
        let mem = Arc::new(MemoryStorageIo::new());
        let path = PathBuf::from("wal_0_1.log");
        let hdr = WalFileHeader {
            version: WAL_VERSION,
            shard_id: 0,
            flags: 0,
            file_seq: 1,
            base_lsn: 1,
            created_at_ns: 1_700_000_000,
        };

        let mut writer = WalWriter::create(SharedMem(Arc::clone(&mem)), path.clone(), hdr).unwrap();
        writer
            .stage_record(WalOp::Put, 0, b"ack-1".to_vec())
            .unwrap();
        writer.commit_batch().unwrap();
        mem.corrupt_byte(&path, WAL_HEADER_PADDED_LEN + 20);

        let err = recover_wal_file(&*mem, &path, 0, false).unwrap_err();
        assert!(matches!(err, DbError::CorruptWal { .. }));
    }
}
