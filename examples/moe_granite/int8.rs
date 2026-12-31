//! Dot products of 8-bit weight rows with one float vector.
//!
//! On Arm processors with float16 arithmetic (every Apple device since the A11) the vector is
//! rounded to float16 once and each instruction handles eight products, twice as many as in
//! float32. The vector is scaled to a largest magnitude of 1 first, so a lane sums at most
//! `columns / 32` products of at most 127: with [`MAX_COLUMNS`] columns that is a quarter of
//! the float16 range. Longer rows, and other processors, use float32 products.

use std::borrow::Cow;

/// Longest row summed in float16. Accuracy sets it, not range: the larger a sum grows, the
/// more of each further product it rounds away.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
const MAX_COLUMNS: usize = 4096;

/// A float vector prepared for any number of rows.
pub enum Input<'a> {
    F32(Cow<'a, [f32]>),
    /// Float16 bits of `x / largest`, and `largest`.
    #[cfg(target_arch = "aarch64")]
    F16(Vec<u16>, f32),
}

impl<'a> Input<'a> {
    pub fn new(x: &'a [f32]) -> Self {
        #[cfg(target_arch = "aarch64")]
        if x.len() <= MAX_COLUMNS && std::arch::is_aarch64_feature_detected!("fp16") {
            use half::slice::HalfFloatSliceExt;
            let largest = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            if largest.is_normal() {
                let scaled: Vec<f32> = x.iter().map(|v| v / largest).collect();
                let mut half = vec![half::f16::ZERO; x.len()];
                half.convert_from_f32_slice(&scaled);
                return Self::F16(half.iter().map(|v| v.to_bits()).collect(), largest);
            }
        }
        Self::F32(Cow::Borrowed(x))
    }

    /// `sum(weights[i] * x[i])`, before the scale of the row.
    pub fn dot(&self, weights: &[u8]) -> f32 {
        match self {
            Self::F32(x) => dot_f32(weights, x),
            #[cfg(target_arch = "aarch64")]
            Self::F16(x, largest) => {
                assert_eq!(weights.len(), x.len());
                // SAFETY: `new` creates this variant only when the processor has fp16.
                unsafe { dot_f16(weights, x) * largest }
            }
        }
    }
}

fn dot_f32(weights: &[u8], x: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 16];
    let (w_chunks, x_chunks) = (weights.chunks_exact(16), x.chunks_exact(16));
    let tail: f32 = w_chunks
        .remainder()
        .iter()
        .zip(x_chunks.remainder())
        .map(|(&w, x)| f32::from(w as i8) * x)
        .sum();
    for (w, x) in w_chunks.zip(x_chunks) {
        for lane in 0..16 {
            lanes[lane] += f32::from(w[lane] as i8) * x[lane];
        }
    }
    lanes.iter().sum::<f32>() + tail
}

/// The same sum with `x` as float16 bits.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
fn dot_f16(weights: &[u8], x: &[u16]) -> f32 {
    use std::arch::aarch64::*;

    let mut sums = [vreinterpretq_f16_u16(vdupq_n_u16(0)); 4];
    let (w_chunks, x_chunks) = (weights.chunks_exact(32), x.chunks_exact(32));
    let tail: f32 = w_chunks
        .remainder()
        .iter()
        .zip(x_chunks.remainder())
        .map(|(&w, &x)| f32::from(w as i8) * half::f16::from_bits(x).to_f32())
        .sum();
    for (w, x) in w_chunks.zip(x_chunks) {
        // SAFETY: both chunks hold exactly the 32 elements that are loaded.
        let (w, x) = unsafe { (vld1q_s8_x2(w.as_ptr().cast()), vld1q_u16_x4(x.as_ptr())) };
        let wide = [
            vmovl_s8(vget_low_s8(w.0)),
            vmovl_high_s8(w.0),
            vmovl_s8(vget_low_s8(w.1)),
            vmovl_high_s8(w.1),
        ];
        for ((sum, w), x) in sums.iter_mut().zip(wide).zip([x.0, x.1, x.2, x.3]) {
            *sum = vfmaq_f16(*sum, vcvtq_f16_s16(w), vreinterpretq_f16_u16(x));
        }
    }
    let total: f32 = sums
        .iter()
        .map(|&sum| {
            vaddvq_f32(vaddq_f32(
                vcvt_f32_f16(vget_low_f16(sum)),
                vcvt_high_f32_f16(sum),
            ))
        })
        .sum();
    total + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_input_matches_the_exact_sum() {
        for columns in [1, 31, 32, 100, 1024, MAX_COLUMNS, 4 * MAX_COLUMNS] {
            // Large and same-signed products: the worst case for a float16 accumulator.
            let weights: Vec<u8> = (0..columns).map(|i| (127 - (i % 3) as i8) as u8).collect();
            let x: Vec<f32> = (0..columns).map(|i| 40.0 - (i % 7) as f32).collect();
            let exact: f64 = weights
                .iter()
                .zip(&x)
                .map(|(&w, &x)| f64::from(w as i8) * f64::from(x))
                .sum();
            let sum = f64::from(Input::new(&x).dot(&weights));
            assert!(
                ((sum - exact) / exact).abs() < 4e-3,
                "{columns} columns: {sum} instead of {exact}"
            );
        }
        assert_eq!(Input::new(&[0.0; 40]).dot(&[7; 40]), 0.0);
    }
}
