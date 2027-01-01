//! Filtered HNSW/DiskANN vector indexing, 64-byte aligned SIMD quantization, and BM25/CSR indexes.
//! See `docs/VECTOR_INDEX.md` for the full specification.

pub mod diskann;
pub mod hnsw;
pub mod quant;
pub mod simd;

pub use diskann::{DiskAnnConfig, DiskAnnDiskReader, DiskAnnIndex, DISKANN_MAGIC};
pub use hnsw::{
    SearchRegime, SearchResult, VectorIndex, ACORN_SELECTIVITY_THRESHOLD, EXACT_SIMD_SCAN_THRESHOLD,
};
pub use quant::{encode_f16_vec, f16_bits_to_f32, f32_to_f16_bits, BinaryVec, QuantizedInt8};
pub use simd::{dot_f16_f32_scalar, dot_f16le_f32, dot_i8_scalar, hamming_u64_scalar, SimdKernels};
