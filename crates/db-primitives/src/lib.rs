//! Shared storage, hashing, byte-codec, and token-budgeting primitives for AgenticDB.
//!
//! Currently wraps `fcg-core` so downstream AgenticDB crates never import `fcg-core` directly.
//! Once `fcg-core` splits out its zero-tree-sitter foundation crate, only this crate's
//! `Cargo.toml` changes.

pub use blake3;
pub use fcg_core::budget;
pub use fcg_core::cas::{map_readonly, CasStore, IndexBacking};
pub use roaring;

/// Computes hardware-accelerated CRC32 over `bytes`.
#[inline]
pub fn checksum_crc32(bytes: &[u8]) -> u32 {
    crc32fast::hash(bytes)
}

/// Aligns `offset` up to the nearest multiple of `align` (must be a power of two).
#[inline]
pub const fn align_up(offset: usize, align: usize) -> usize {
    (offset + align - 1) & !(align - 1)
}

/// Bounds-checked little-endian `u16` reader (zero `unsafe`).
#[inline]
pub fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let slice: [u8; 2] = bytes.get(off..off.checked_add(2)?)?.try_into().ok()?;
    Some(u16::from_le_bytes(slice))
}

/// Bounds-checked little-endian `u32` reader (zero `unsafe`).
#[inline]
pub fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let slice: [u8; 4] = bytes.get(off..off.checked_add(4)?)?.try_into().ok()?;
    Some(u32::from_le_bytes(slice))
}

/// Bounds-checked little-endian `u64` reader (zero `unsafe`).
#[inline]
pub fn read_u64_le(bytes: &[u8], off: usize) -> Option<u64> {
    let slice: [u8; 8] = bytes.get(off..off.checked_add(8)?)?.try_into().ok()?;
    Some(u64::from_le_bytes(slice))
}

/// Lowercased 64-bit FNV-1a hash matching `fcg-core`'s sorted-directory key hash.
#[inline]
pub fn fnv1a_64_lower(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.bytes() {
        h ^= u64::from(b.to_ascii_lowercase());
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_reexport_works() {
        let mut w = budget::BudgetedWriter::new("# agenticdb", 64);
        assert!(w.push_line("0.95 | 1 | ok"));
        let out = w.finish(None);
        assert!(out.contains("0.95 | 1 | ok"));
    }

    #[test]
    fn align_up_and_le_readers() {
        assert_eq!(align_up(33, 8), 40);
        assert_eq!(align_up(4096, 4096), 4096);
        let buf = 0x1122_3344_5566_7788u64.to_le_bytes();
        assert_eq!(read_u64_le(&buf, 0), Some(0x1122_3344_5566_7788));
        assert_eq!(read_u32_le(&buf, 0), Some(0x5566_7788));
        assert_eq!(read_u16_le(&buf, 0), Some(0x7788));
        assert_eq!(read_u64_le(&buf, 1), None);
    }
}
