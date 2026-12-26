//! Int8 vectors in the byte format `psionic-core` stores.

use psionic_core::store::{int8_dot_cosine, pack_int8_vec, unpack_int8_cosine};

/// A vector scaled to unit length and stored as one signed byte per dimension.
#[derive(Debug, Clone, PartialEq)]
pub struct Int8Vector {
    /// `i8` values reinterpreted as bytes, as in the `vec` columns.
    pub bytes: Vec<u8>,
    /// L2 norm of the original vector.
    pub norm: f64,
}

impl Int8Vector {
    pub fn quantize(vector: &[f32]) -> Self {
        let (bytes, norm) = pack_int8_vec(vector);
        Self { bytes, norm }
    }

    /// Approximate original values.
    pub fn dequantize(&self) -> Vec<f32> {
        let scale = self.norm / 127.0;
        self.bytes
            .iter()
            .map(|&b| (f64::from(b.cast_signed()) * scale) as f32)
            .collect()
    }

    /// Cosine similarity to an unquantized vector; 0 when the dimensions differ.
    pub fn cosine(&self, query: &[f32]) -> f64 {
        unpack_int8_cosine(&self.bytes, query, None)
    }

    /// Cosine similarity to another quantized vector; 0 when the dimensions differ.
    pub fn cosine_int8(&self, other: &Self) -> f64 {
        int8_dot_cosine(&self.bytes, &other.bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic values in [-1, 1).
    fn vector(seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..crate::EMBEDDING_DIM)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 40) as f64 / f64::from(1u32 << 23) - 1.0) as f32
            })
            .collect()
    }

    fn exact_cosine(a: &[f32], b: &[f32]) -> f64 {
        let dot = |x: &[f32], y: &[f32]| -> f64 {
            x.iter()
                .zip(y)
                .map(|(&p, &q)| f64::from(p) * f64::from(q))
                .sum()
        };
        dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
    }

    #[test]
    fn cosine_stays_close_to_float() {
        for seed in 0..50 {
            let a = vector(seed);
            // Mix in `a` so the pairs span low to high similarity.
            let mix = seed as f32 / 50.0;
            let b: Vec<f32> = vector(seed + 1000)
                .iter()
                .zip(&a)
                .map(|(&n, &x)| x * mix + n * (1.0 - mix))
                .collect();
            let exact = exact_cosine(&a, &b);
            let (qa, qb) = (Int8Vector::quantize(&a), Int8Vector::quantize(&b));
            assert!((qa.cosine(&b) - exact).abs() < 0.01, "seed {seed}");
            assert!((qa.cosine_int8(&qb) - exact).abs() < 0.02, "seed {seed}");
        }
    }

    #[test]
    fn round_trip_error_is_at_most_half_a_step() {
        let original = vector(7);
        let quantized = Int8Vector::quantize(&original);
        assert_eq!(quantized.bytes.len(), original.len());
        let half_step = quantized.norm / 127.0 / 2.0 + 1e-6;
        for (a, b) in original.iter().zip(quantized.dequantize()) {
            assert!(f64::from((a - b).abs()) <= half_step, "{a} vs {b}");
        }
    }

    #[test]
    fn extremes_and_degenerate_vectors() {
        let q = Int8Vector::quantize(&[-3.0, 0.0]);
        assert_eq!(q.bytes, vec![(-127i8).cast_unsigned(), 0]);
        assert!((q.cosine(&[-1.0, 0.0]) - 1.0).abs() < 1e-9);
        assert_eq!(q.cosine(&[1.0]), 0.0);

        let zero = Int8Vector::quantize(&[0.0; 4]);
        assert_eq!(zero.dequantize(), vec![0.0; 4]);
        assert_eq!(zero.cosine(&[1.0; 4]), 0.0);
        assert!(Int8Vector::quantize(&[]).bytes.is_empty());
    }
}
