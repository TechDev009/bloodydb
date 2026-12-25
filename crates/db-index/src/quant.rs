//! 64-byte aligned asymmetric `int8` scalar quantization, `1-bit` binary quantization,
//! and IEEE-754 `f16` canonical encoding for top-4k reranking.

use db_primitives::align_up;

/// 64-byte padded `int8` quantized vector (`x_i ≈ center + scale * q_i`).
#[derive(Debug, Clone)]
pub struct QuantizedInt8 {
    pub scale: f32,
    pub center: f32,
    pub dim: usize,
    pub sum_q: i32,
    /// Length is always a multiple of 64 bytes; trailing pad bytes are 0.
    pub data: Vec<i8>,
}

impl QuantizedInt8 {
    /// Quantizes `vec` into a 64-byte aligned asymmetric `int8` representation.
    pub fn from_f32(vec: &[f32]) -> Self {
        let dim = vec.len();
        let padded_dim = align_up(dim.max(1), 64);
        let mut data = vec![0i8; padded_dim];

        if dim == 0 {
            return Self {
                scale: 0.0,
                center: 0.0,
                dim: 0,
                sum_q: 0,
                data,
            };
        }

        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &v in vec {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }

        let range = max_v - min_v;
        if range <= f32::EPSILON {
            return Self {
                scale: 0.0,
                center: min_v,
                dim,
                sum_q: 0,
                data,
            };
        }

        let scale = range / 255.0;
        let inv_scale = 255.0 / range;
        let center = min_v + 128.0 * scale;
        let mut sum_q: i32 = 0;

        for (dst, &v) in data.iter_mut().zip(vec.iter()) {
            let q = ((v - min_v) * inv_scale).round() - 128.0;
            let qi = q.clamp(-128.0, 127.0) as i8;
            *dst = qi;
            sum_q += i32::from(qi);
        }

        Self {
            scale,
            center,
            dim,
            sum_q,
            data,
        }
    }

    /// Reconstructs the approximate inner product from an exact `dot_i8(&self.data, &other.data)`.
    ///
    /// Because trailing pad bytes are `0i8`, `raw_dot` over `padded_dim` equals the exact `0..dim` sum.
    #[inline]
    pub fn reconstruct_dot(&self, other: &Self, raw_dot: i32) -> f32 {
        let d = self.dim as f32;
        d * self.center * other.center
            + self.center * other.scale * (other.sum_q as f32)
            + other.center * self.scale * (self.sum_q as f32)
            + self.scale * other.scale * (raw_dot as f32)
    }
}

/// 64-byte aligned `1-bit` binary quantized vector for hardware `POPCNT` Hamming pre-screening.
#[derive(Debug, Clone)]
pub struct BinaryVec {
    pub dim: usize,
    /// Padded to a multiple of 8 `u64` words (64 bytes).
    pub words: Vec<u64>,
}

impl BinaryVec {
    pub fn from_f32(vec: &[f32]) -> Self {
        let dim = vec.len();
        let raw_words = dim.div_ceil(64).max(1);
        let padded_words = align_up(raw_words, 8);
        let mut words = vec![0u64; padded_words];

        for (i, &v) in vec.iter().enumerate() {
            if v >= 0.0 {
                words[i >> 6] |= 1u64 << (i & 63);
            }
        }
        Self { dim, words }
    }
}

/// Encodes a slice of `f32` into compact IEEE-754 binary16 (`u16`) values for canonical reranking.
pub fn encode_f16_vec(vec: &[f32]) -> Vec<u16> {
    vec.iter().copied().map(f32_to_f16_bits).collect()
}

/// Pure-Rust IEEE-754 `f32 -> f16` conversion (handles normals, subnormals, zero, inf, NaN).
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00; // Overflow to Inf
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign; // Underflow to signed zero
        }
        let mant = (frac | 0x0080_0000) >> (1 - new_exp + 13);
        return sign | (mant as u16);
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

/// Pure-Rust IEEE-754 `f16 -> f32` decoding.
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let frac = u32::from(h & 0x03FF);

    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal
            let mut e = -14i32;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::SimdKernels;

    #[test]
    fn int8_quantization_preserves_dot_product_closely() {
        let kernels = SimdKernels::detect();
        let a: Vec<f32> = (0..384).map(|i| ((i as f32) * 0.03).sin()).collect();
        let b: Vec<f32> = (0..384).map(|i| ((i as f32) * 0.05).cos()).collect();

        let exact: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let qa = QuantizedInt8::from_f32(&a);
        let qb = QuantizedInt8::from_f32(&b);
        assert_eq!(qa.data.len() % 64, 0);

        let raw = (kernels.dot_i8)(&qa.data, &qb.data);
        let approx = qa.reconstruct_dot(&qb, raw);
        assert!(
            (exact - approx).abs() < 0.5,
            "exact={exact}, approx={approx}"
        );
    }

    #[test]
    fn f16_roundtrip_accuracy() {
        for v in [-1.0f32, -0.125, 0.0, 0.25, 0.999, 12.5] {
            let decoded = f16_bits_to_f32(f32_to_f16_bits(v));
            assert!((v - decoded).abs() < 1e-2, "v={v}, decoded={decoded}");
        }
    }
}
