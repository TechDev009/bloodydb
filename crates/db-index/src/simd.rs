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
                dot_i8: dot_i8_scalar,
                hamming_u64: hamming_u64_scalar,
                dot_f16_f32: dot_f16_f32_scalar,
                backend_name: "aarch64-autovec",
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
            {
                let hamming = if std::arch::is_x86_feature_detected!("avx512vpopcntdq") {
                    hamming_u64_avx512_wrapper
                } else {
                    hamming_u64_scalar
                };
                return Self {
                    dot_i8: dot_i8_avx512_wrapper,
                    hamming_u64: hamming,
                    dot_f16_f32: dot_f16_f32_scalar,
                    backend_name: "x86_64-avx512",
                };
            }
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

/// `i8` dot product (exact `i32` sum). Left as a plain sum so the compiler can vectorize it: on
/// Apple silicon that uses the dot-product instructions and is twice as fast as a NEON loop.
#[inline]
pub fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len(), "dot_i8 slice length mismatch");
    a.iter()
        .zip(b)
        .map(|(&x, &y)| i32::from(x) * i32::from(y))
        .sum()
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

/// Lanes summed independently: a single running sum would force the loop to stay scalar.
const F16_LANES: usize = 32;

#[inline]
fn dot_halves<T: Copy>(doc: &[T], query: &[f32], bits: impl Fn(T) -> u16) -> f32 {
    let (doc_chunks, doc_rest) = doc.as_chunks::<F16_LANES>();
    let (query_chunks, query_rest) = query.as_chunks::<F16_LANES>();
    let mut lanes = [0.0f32; F16_LANES];
    for (d, q) in doc_chunks.iter().zip(query_chunks) {
        for i in 0..F16_LANES {
            lanes[i] += f16_bits_to_f32(bits(d[i])) * q[i];
        }
    }
    let rest = doc_rest.iter().zip(query_rest);
    lanes.iter().sum::<f32>()
        + rest
            .map(|(&d, &q)| f16_bits_to_f32(bits(d)) * q)
            .sum::<f32>()
}

/// Exact `f16` document vs. `f32` query inner product for top-4k reranking.
#[inline]
pub fn dot_f16_f32_scalar(doc_f16: &[u16], query_f32: &[f32]) -> f32 {
    assert_eq!(
        doc_f16.len(),
        query_f32.len(),
        "dot_f16_f32 slice length mismatch"
    );
    dot_halves(doc_f16, query_f32, |h| h)
}

/// [`dot_f16_f32_scalar`] over the little-endian bytes of a mapped `vec.idx` row.
#[inline]
pub fn dot_f16le_f32(doc: &[u8], query_f32: &[f32]) -> f32 {
    let (halves, _) = doc.as_chunks::<2>();
    assert_eq!(
        halves.len(),
        query_f32.len(),
        "dot_f16_f32 slice length mismatch"
    );
    dot_halves(halves, query_f32, u16::from_le_bytes)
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

#[cfg(target_arch = "x86_64")]
fn dot_i8_avx512_wrapper(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len(), "dot_i8_avx512 slice length mismatch");
    let len = a.len();
    let simd_len = len & !31;
    // SAFETY: Caller only selects this wrapper when avx512f + avx512bw are detected.
    let mut total = unsafe { dot_i8_avx512_inner(a.as_ptr(), b.as_ptr(), simd_len) };
    if simd_len < len {
        total += dot_i8_avx2_wrapper(&a[simd_len..], &b[simd_len..]);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn dot_i8_avx512_inner(a: *const i8, b: *const i8, len: usize) -> i32 {
    use std::arch::x86_64::{
        _mm256_loadu_si256, _mm512_add_epi32, _mm512_cvtepi8_epi16, _mm512_madd_epi16,
        _mm512_reduce_add_epi32, _mm512_setzero_si512,
    };

    let mut acc = _mm512_setzero_si512();
    let mut i = 0usize;
    while i < len {
        // SAFETY: `i + 32 <= len` is guaranteed by `simd_len = len & !31`.
        unsafe {
            let va256 = _mm256_loadu_si256(a.add(i).cast());
            let vb256 = _mm256_loadu_si256(b.add(i).cast());
            let va16 = _mm512_cvtepi8_epi16(va256);
            let vb16 = _mm512_cvtepi8_epi16(vb256);
            let prod32 = _mm512_madd_epi16(va16, vb16);
            acc = _mm512_add_epi32(acc, prod32);
        }
        i += 32;
    }
    _mm512_reduce_add_epi32(acc)
}

#[cfg(target_arch = "x86_64")]
fn hamming_u64_avx512_wrapper(a: &[u64], b: &[u64]) -> u32 {
    assert_eq!(a.len(), b.len(), "hamming_u64_avx512 slice length mismatch");
    let len = a.len();
    let simd_len = len & !7;
    // SAFETY: Caller only selects this wrapper when avx512f + avx512vpopcntdq are detected.
    let mut total = unsafe { hamming_u64_avx512_inner(a.as_ptr(), b.as_ptr(), simd_len) };
    if simd_len < len {
        total += hamming_u64_scalar(&a[simd_len..], &b[simd_len..]);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn hamming_u64_avx512_inner(a: *const u64, b: *const u64, len: usize) -> u32 {
    use std::arch::x86_64::{
        _mm512_add_epi64, _mm512_loadu_si512, _mm512_popcnt_epi64, _mm512_reduce_add_epi64,
        _mm512_setzero_si512, _mm512_xor_si512,
    };

    let mut acc = _mm512_setzero_si512();
    let mut i = 0usize;
    while i < len {
        // SAFETY: `i + 8 <= len` is guaranteed by `simd_len = len & !7`.
        unsafe {
            let va = _mm512_loadu_si512(a.add(i).cast());
            let vb = _mm512_loadu_si512(b.add(i).cast());
            let x = _mm512_xor_si512(va, vb);
            let cnt = _mm512_popcnt_epi64(x);
            acc = _mm512_add_epi64(acc, cnt);
        }
        i += 8;
    }
    _mm512_reduce_add_epi64(acc) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion_is_exact_for_every_input() {
        for h in 0..=u16::MAX {
            let (sign, exp, mant) = (h >> 15, i32::from(h >> 10 & 0x1F), h & 0x3FF);
            let magnitude = match exp {
                0 => f32::from(mant) * 2.0f32.powi(-24),
                31 if mant == 0 => f32::INFINITY,
                31 => f32::NAN,
                _ => f32::from(mant + 1024) * 2.0f32.powi(exp - 25),
            };
            let want = if sign == 1 { -magnitude } else { magnitude };
            let got = f16_bits_to_f32(h);
            assert!(
                got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                "{h:#06x}: {got} != {want}"
            );
        }
    }

    #[test]
    fn f16_dot_matches_a_sequential_sum_at_any_length() {
        for len in [0usize, 1, 31, 32, 33, 384, 1000] {
            let doc: Vec<u16> = (0..len).map(|i| 0x3800 + (i * 37 % 900) as u16).collect();
            let query: Vec<f32> = (0..len).map(|i| (i % 17) as f32 / 40.0 - 0.2).collect();
            let want: f32 = doc
                .iter()
                .zip(&query)
                .map(|(&h, &q)| f16_bits_to_f32(h) * q)
                .sum();
            let bytes: Vec<u8> = doc.iter().flat_map(|h| h.to_le_bytes()).collect();
            let got = dot_f16_f32_scalar(&doc, &query);
            assert!((got - want).abs() < 1e-3, "len {len}: {got} != {want}");
            assert_eq!(got.to_bits(), dot_f16le_f32(&bytes, &query).to_bits());
        }
    }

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

    #[test]
    fn simd_kernels_property_equivalence_across_dims_and_edges() {
        let detected = SimdKernels::detect();
        let portable = SimdKernels::portable();

        // Deterministic splitmix64 PRNG so the property test stays zero-dependency
        // and reproducible across runs.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u64 = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };

        for dim in [1usize, 15, 16, 31, 32, 64, 128, 384, 768, 1536, 3072] {
            // Edge cases for dot_i8: all min, all max, alternating signs.
            let mins = vec![i8::MIN; dim];
            let maxs = vec![i8::MAX; dim];
            assert_eq!(
                (detected.dot_i8)(&mins, &mins),
                (portable.dot_i8)(&mins, &mins)
            );
            assert_eq!(
                (detected.dot_i8)(&mins, &maxs),
                (portable.dot_i8)(&mins, &maxs)
            );
            assert_eq!(
                (detected.dot_i8)(&maxs, &maxs),
                (portable.dot_i8)(&maxs, &maxs)
            );

            let words = dim.div_ceil(64);
            for _ in 0..64 {
                let a_i8: Vec<i8> = (0..dim).map(|_| (next_u64() & 0xff) as i8).collect();
                let b_i8: Vec<i8> = (0..dim).map(|_| (next_u64() & 0xff) as i8).collect();
                assert_eq!(
                    (detected.dot_i8)(&a_i8, &b_i8),
                    (portable.dot_i8)(&a_i8, &b_i8),
                    "dot_i8 mismatch on backend={} dim={dim}",
                    detected.backend_name
                );

                let a_u64: Vec<u64> = (0..words).map(|_| next_u64()).collect();
                let b_u64: Vec<u64> = (0..words).map(|_| next_u64()).collect();
                assert_eq!(
                    (detected.hamming_u64)(&a_u64, &b_u64),
                    (portable.hamming_u64)(&a_u64, &b_u64),
                    "hamming_u64 mismatch on backend={} words={words}",
                    detected.backend_name
                );

                // Finite normalized f16 values (exponent 1..=20) vs bounded f32 queries.
                let doc_f16: Vec<u16> = (0..dim)
                    .map(|_| {
                        let r = next_u64();
                        let sign = ((r & 1) as u16) << 15;
                        let exp = (1 + ((r >> 1) % 20) as u16) << 10;
                        let mant = ((r >> 8) & 0x03ff) as u16;
                        sign | exp | mant
                    })
                    .collect();
                let query_f32: Vec<f32> = (0..dim)
                    .map(|_| (((next_u64() % 2001) as i64) - 1000) as f32 / 1000.0)
                    .collect();
                let d_f16 = (detected.dot_f16_f32)(&doc_f16, &query_f32);
                let p_f16 = (portable.dot_f16_f32)(&doc_f16, &query_f32);
                assert!(
                    (d_f16 - p_f16).abs() <= 1e-4,
                    "dot_f16_f32 mismatch on backend={} dim={dim}: {d_f16} vs {p_f16}",
                    detected.backend_name
                );
            }
        }
    }
}
