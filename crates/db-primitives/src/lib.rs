//! Shared storage, hashing, byte-codec, and token-budgeting primitives for BloodyDB.
//!
//! Backed by the zero-parser `fcg-primitives` foundation crate so BloodyDB never pulls in
//! `fcg-core` or tree-sitter grammars.

pub use blake3;

/// BLAKE3 of `bytes`, spread across cores when there is enough to split. A cold open checks every
/// byte of every segment, so this bounds how fast it can be.
pub fn blake3_digest(bytes: &[u8]) -> [u8; 32] {
    const PARALLEL_FROM: usize = 1 << 20;
    if bytes.len() < PARALLEL_FROM {
        return *blake3::hash(bytes).as_bytes();
    }
    *blake3::Hasher::new()
        .update_rayon(bytes)
        .finalize()
        .as_bytes()
}
pub use fcg_primitives::budget;
pub use fcg_primitives::{
    fnv1a_64_lower, map_readonly, read_u16_le, read_u32_le, read_u64_le, IndexBacking,
};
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_reexport_works() {
        let mut w = budget::BudgetedWriter::new("# bloodydb", 64);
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
