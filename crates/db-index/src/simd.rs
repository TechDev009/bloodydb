//! Runtime-dispatched SIMD distance kernels (ARM64 NEON, x86_64 AVX2, and portable fallback).

use crate::quant::f16_bits_to_f32;

/// Function-pointer dispatch table initialized once based on host CPU features.
#[derive(Debug, Clone, Copy)]
pub struct SimdKernels {
    pub dot_i8: fn(a: &[i8], b: &[i8]) -> i32,
    pub hamming_u64: fn(a: &[u64], b: &[u64]) -> u32,
    pub dot_f16_f32: fn(doc_f16: &[u16], query_f32: &[f32]) -> f32,
    pub backend_name: &'static str,
}

impl SimdKernels {
    /// Detects the fastest available SIMD backend on the current CPU.
    pub fn detect() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self {
                dot_i8: dot_i8_neon,
                hamming_u64: hamming_u64_scalar,
                dot_f16_f32: dot_f16_f32_scalar,
                backend_name: "aarch64-neon",
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                return Self {
                    dot_i8: dot_i8_avx2_wrapper,
                    hamming_u64: hamming_u64_scalar,
                    dot_f16_f32: dot_f16_f32_scalar,
                    backend_name: "x86_64-avx2",
                };
            }
            Self::portable()
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            Self::portable()
        }
    }

    pub const fn portable() -> Self {
        Self {
            dot_i8: dot_i8_scalar,
            hamming_u64: hamming_u64_scalar,
            dot_f16_f32: dot_f16_f32_scalar,
            backend_name: "portable-scalar",
        }
    }
}

/// Portable 8-way unrolled `i8` dot product (exact `i32` sum).
#[inline]
pub fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len(), "dot_i8 slice length mismatch");
    let mut s0 = 0i32;
    let mut s1 = 0i32;
    let mut s2 = 0i32;
    let mut s3 = 0i32;

    let (chunks_a, rem_a) = a.as_chunks::<4>();
    let (chunks_b, rem_b) = b.as_chunks::<4>();

    for (ca, cb) in chunks_a.iter().zip(chunks_b.iter()) {
        s0 += i32::from(ca[0]) * i32::from(cb[0]);
        s1 += i32::from(ca[1]) * i32::from(cb[1]);
        s2 += i32::from(ca[2]) * i32::from(cb[2]);
        s3 += i32::from(ca[3]) * i32::from(cb[3]);
    }
    let mut total = s0 + s1 + s2 + s3;
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        total += i32::from(x) * i32::from(y);
    }
    total
}

/// Hardware `POPCNT`-accelerated Hamming distance over 64-byte padded `u64` words.
#[inline]
pub fn hamming_u64_scalar(a: &[u64], b: &[u64]) -> u32 {
    assert_eq!(a.len(), b.len(), "hamming_u64 slice length mismatch");
    let mut total = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        total += (x ^ y).count_ones();
    }
    total
}

/// Exact `f16` document vs. `f32` query inner product for top-4k reranking.
#[inline]
pub fn dot_f16_f32_scalar(doc_f16: &[u16], query_f32: &[f32]) -> f32 {
    assert_eq!(
        doc_f16.len(),
        query_f32.len(),
        "dot_f16_f32 slice length mismatch"
    );
    let mut acc = 0.0f32;
    for (&h, &q) in doc_f16.iter().zip(query_f32.iter()) {
        acc += f16_bits_to_f32(h) * q;
    }
    acc
}

/// ARM64 NEON `i8` dot product (processes 16 `i8` lanes per iteration via widening `vmull_s8`).
#[cfg(target_arch = "aarch64")]
pub fn dot_i8_neon(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len(), "dot_i8_neon slice length mismatch");
    let len = a.len();
    let simd_len = len & !15;
    // SAFETY: `aarch64` guarantees NEON availability; bounds are checked by `simd_len <= len`.
    let mut total = unsafe { dot_i8_neon_inner(a.as_ptr(), b.as_ptr(), simd_len) };
    if simd_len < len {
        total += dot_i8_scalar(&a[simd_len..], &b[simd_len..]);
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_i8_neon_inner(a: *const i8, b: *const i8, len: usize) -> i32 {
    use std::arch::aarch64::{
        vaddvq_s32, vdupq_n_s32, vget_high_s8, vget_low_s8, vld1q_s8, vmlal_s8, vmull_s8,
        vpadalq_s16,
    };

    let mut acc = vdupq_n_s32(0);
    let mut i = 0usize;
    while i < len {
        // SAFETY: `i + 16 <= len` is guaranteed by `simd_len = len & !15`.
        unsafe {
            let va = vld1q_s8(a.add(i));
            let vb = vld1q_s8(b.add(i));
            let prod_lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
            let prod_both = vmlal_s8(prod_lo, vget_high_s8(va), vget_high_s8(vb));
            acc = vpadalq_s16(acc, prod_both);
        }
        i += 16;
    }
    vaddvq_s32(acc)
}

#[cfg(target_arch = "x86_64")]
fn dot_i8_avx2_wrapper(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len(), "dot_i8_avx2 slice length mismatch");
    let len = a.len();
    let simd_len = len & !15;
    // SAFETY: Caller only selects this wrapper when `is_x86_feature_detected!("avx2")` is true.
    let mut total = unsafe { dot_i8_avx2_inner(a.as_ptr(), b.as_ptr(), simd_len) };
    if simd_len < len {
        total += dot_i8_scalar(&a[simd_len..], &b[simd_len..]);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2_inner(a: *const i8, b: *const i8, len: usize) -> i32 {
    use std::arch::x86_64::{
        _mm256_add_epi32, _mm256_cvtepi8_epi16, _mm256_madd_epi16, _mm256_setzero_si256,
        _mm256_storeu_si256, _mm_loadu_si128,
    };

    let mut acc = _mm256_setzero_si256();
    let mut i = 0usize;
    while i < len {
        // SAFETY: `i + 16 <= len` is guaranteed by `simd_len = len & !15`.
        unsafe {
            let va128 = _mm_loadu_si128(a.add(i).cast());
            let vb128 = _mm_loadu_si128(b.add(i).cast());
            let va16 = _mm256_cvtepi8_epi16(va128);
            let vb16 = _mm256_cvtepi8_epi16(vb128);
            let prod32 = _mm256_madd_epi16(va16, vb16);
            acc = _mm256_add_epi32(acc, prod32);
        }
        i += 16;
    }
    let mut lanes = [0i32; 8];
    // SAFETY: `lanes` is 8 * 4 = 32 bytes.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), acc) };
    lanes.iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_dot_i8_matches_scalar_bit_exact() {
        let kernels = SimdKernels::detect();
        for dim in [64usize, 128, 384, 768, 1536] {
            let a: Vec<i8> = (0..dim)
                .map(|i| ((i * 37) as i32 % 255 - 128) as i8)
                .collect();
            let b: Vec<i8> = (0..dim)
                .map(|i| ((i * 53) as i32 % 255 - 128) as i8)
                .collect();
            let simd = (kernels.dot_i8)(&a, &b);
            let scalar = dot_i8_scalar(&a, &b);
            assert_eq!(
                simd, scalar,
                "mismatch on backend={} dim={dim}",
                kernels.backend_name
            );
        }
    }
}
