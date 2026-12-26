//! Shared storage, hashing, byte-codec, and token-budgeting primitives for AgenticDB.
//!
//! Backed by the zero-parser `fcg-primitives` foundation crate so AgenticDB never pulls in
//! `fcg-core` or tree-sitter grammars.

pub use blake3;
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
