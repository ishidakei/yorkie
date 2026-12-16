//! Scalar output-transform and layer kernels (affine / clipped-ReLU /
//! squared-clipped-ReLU / element-wise multiply).
//!
//! The scalar backend, matching the reference engine's NNUE arithmetic. These
//! are the always-available baseline the AVX-512+VNNI kernels in
//! [`crate::simd::avx512_post_ft`] must match bit-for-bit.
//!
//! The reference exposes a whole-`Accumulator` `transformer_ewm`; because this
//! crate's `Accumulator` keeps the two perspectives in colour-indexed buffers
//! and does the side-to-move reordering itself, the output transform is factored
//! here as the per-perspective [`ewm_one_perspective`] helper the caller invokes
//! twice.

use std::mem::MaybeUninit;

use crate::nnue_layout::INPUT_GROUP;
use crate::types::HIDDEN_SIZE;

/// Right-shift applied to the affine output before the clipped ReLU
/// (`kWeightScaleBits`).
const WEIGHT_SCALE_BITS: i32 = 6;

/// Right-shift applied to the squared affine output (`2 * WEIGHT_SCALE_BITS + 7`).
const SQR_SHIFT: i32 = 2 * WEIGHT_SCALE_BITS + 7;

/// FT biases and weights are scaled ×2 at load time, so the post-scale
/// accumulator bound is `[0, 254]`, not `[0, 127]`.
const EWM_CLAMP: i32 = 127 * 2;

/// Right-shift applied to the lane product in the output transform (`/ 512`).
const EWM_SHIFT: i32 = 9;

/// Integer affine transform `output[j] = bias[j] + Σ w(j, i) * input[i]` over
/// weights in the input-group-major order of
/// [`crate::nnue_layout::grouped_weight_at`]: weight `w(j, i)` is
/// `weights[(i / 4 * OUT + j) * 4 + i % 4]`. A group of four inputs that are
/// all zero adds nothing and is skipped.
pub fn affine_grouped<const OUT: usize, const IN: usize>(
    output: &mut [i32; OUT],
    biases: &[i32],
    weights: &[i8],
    input: &[u8; IN],
) {
    debug_assert_eq!(biases.len(), OUT);
    debug_assert_eq!(weights.len(), OUT * IN);
    let (groups, []) = input.as_chunks::<INPUT_GROUP>() else {
        unreachable!("every layer's padded input is a whole number of groups")
    };
    let lines = weights.as_chunks::<INPUT_GROUP>().0.as_chunks::<OUT>().0;
    // One sum per weight of a line, and the group's inputs repeated along the
    // line, so a group is an element-wise multiply-add over the line as it
    // lies in memory, the shape the compiler vectorises; the four sums of each
    // output are added together once, at the end.
    let mut sums = [[0i32; INPUT_GROUP]; OUT];
    for (inputs, line) in groups.iter().zip(lines) {
        if u32::from_ne_bytes(*inputs) == 0 {
            continue;
        }
        let repeated = [*inputs; OUT];
        for ((sum, &w), &x) in sums
            .as_flattened_mut()
            .iter_mut()
            .zip(line.as_flattened())
            .zip(repeated.as_flattened())
        {
            *sum = sum.wrapping_add(i32::from(w) * i32::from(x));
        }
    }
    for ((out, &bias), sum) in output.iter_mut().zip(biases).zip(&sums) {
        *out = sum.iter().fold(bias, |acc, &s| acc.wrapping_add(s));
    }
}

/// Integer affine transform over row-major `[output][padded_in]` weights, of
/// which only the first `in_dims` columns of each row are read: the plain
/// definition the grouped kernels are held against.
#[cfg(test)]
pub fn affine(
    output: &mut [i32],
    biases: &[i32],
    weights: &[i8],
    input: &[u8],
    in_dims: usize,
    padded_in: usize,
) {
    debug_assert_eq!(output.len(), biases.len());
    debug_assert_eq!(weights.len(), output.len() * padded_in);
    debug_assert!(in_dims <= padded_in);
    debug_assert!(input.len() >= in_dims);

    for (j, out_slot) in output.iter_mut().enumerate() {
        let row = j * padded_in;
        let mut acc = biases[j];
        for i in 0..in_dims {
            acc = acc.wrapping_add(weights[row + i] as i32 * input[i] as i32);
        }
        *out_slot = acc;
    }
}

/// Clipped ReLU: `output = clamp(input >> WEIGHT_SCALE_BITS, 0, 127)`.
pub fn clipped_relu(input: &[i32], output: &mut [u8]) {
    debug_assert_eq!(input.len(), output.len());
    for (inp, out) in input.iter().zip(output.iter_mut()) {
        *out = (inp >> WEIGHT_SCALE_BITS).clamp(0, 127) as u8;
    }
}

/// Squared clipped ReLU: `output = clamp(input² >> SQR_SHIFT, 0, 127)`. The
/// `i64` intermediate avoids overflow on the `i32` square.
pub fn sqr_clipped_relu(input: &[i32], output: &mut [u8]) {
    debug_assert_eq!(input.len(), output.len());
    for (inp, out) in input.iter().zip(output.iter_mut()) {
        let sq = (*inp as i64) * (*inp as i64);
        *out = (sq >> SQR_SHIFT).clamp(0, 127) as u8;
    }
}

/// Pairwise element-wise multiply for one perspective: lane `j` pairs with lane
/// `j + HIDDEN_SIZE/2`, each clamped to `[0, EWM_CLAMP]`, multiplied, then
/// shifted right by [`EWM_SHIFT`]. Reads `HIDDEN_SIZE` `i16`s, writes
/// `HIDDEN_SIZE/2` bytes.
///
/// Every lane of `out` is written, so a caller may hand over a buffer it has
/// not initialised.
pub fn ewm_one_perspective(half: &[i16; HIDDEN_SIZE], out: &mut [MaybeUninit<u8>]) {
    const HALF: usize = HIDDEN_SIZE / 2;
    debug_assert_eq!(out.len(), HALF);
    for j in 0..HALF {
        let s0 = (half[j] as i32).clamp(0, EWM_CLAMP);
        let s1 = (half[j + HALF] as i32).clamp(0, EWM_CLAMP);
        out[j].write(((s0 * s1) >> EWM_SHIFT) as u8);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipped_relu_matches_reference_on_boundary_values() {
        let inputs = [
            -1_000_000i32,
            -64,
            -1,
            0,
            1,
            63,
            64,
            8_000,
            8_127,
            8_128,
            i32::MAX,
        ];
        let mut out = [0u8; 11];
        clipped_relu(&inputs, &mut out);
        assert_eq!(out, [0u8, 0, 0, 0, 0, 0, 1, 125, 126, 127, 127]);
    }

    #[test]
    fn sqr_clipped_relu_matches_reference_formula() {
        let inputs = [
            0i32,
            1,
            724,
            725,
            8_191,
            8_192,
            100_000,
            -724,
            -725,
            -100_000,
            i32::MAX,
            i32::MIN,
        ];
        let mut out = [0u8; 12];
        sqr_clipped_relu(&inputs, &mut out);
        assert_eq!(out, [0u8, 0, 0, 1, 127, 127, 127, 0, 1, 127, 127, 127]);
    }

    #[test]
    fn affine_accumulates_bias_plus_dot_product() {
        let biases = [10i32, -5];
        let weights = [2i8, 3, 99, -1, 4, 88];
        let input = [5u8, 7, 0];
        let mut out = [0i32; 2];
        affine(&mut out, &biases, &weights, &input, 2, 3);
        assert_eq!(out[0], 41);
        assert_eq!(out[1], 18);
    }

    #[test]
    fn grouped_affine_matches_the_row_major_definition() {
        use crate::nnue_layout::grouped_weight_at;
        const OUT: usize = 3;
        const IN: usize = 12;
        let biases = [7i32, i32::MAX, i32::MIN];
        let mut row_major = [0i8; OUT * IN];
        let mut grouped = [0i8; OUT * IN];
        for out in 0..OUT {
            for input in 0..IN {
                let w = ((out * 31 + input * 17) % 256) as u8 as i8;
                row_major[out * IN + input] = w;
                grouped[grouped_weight_at(OUT, out, input)] = w;
            }
        }
        // The middle group is all zero, so the grouped kernel skips it.
        let input = [255u8, 1, 0, 127, 0, 0, 0, 0, 3, 0, 200, 9];
        let mut want = [0i32; OUT];
        affine(&mut want, &biases, &row_major, &input, IN, IN);
        let mut got = [0i32; OUT];
        affine_grouped(&mut got, &biases, &grouped, &input);
        assert_eq!(got, want);
    }

    /// Run the kernel over a buffer that starts uninitialised, as the output
    /// transform does, and hand back what it wrote.
    fn ewm_lanes(half: &[i16; HIDDEN_SIZE]) -> [u8; HIDDEN_SIZE / 2] {
        let mut out = [MaybeUninit::<u8>::uninit(); HIDDEN_SIZE / 2];
        ewm_one_perspective(half, &mut out);
        // SAFETY: the kernel writes every lane of `out`.
        *unsafe { out.assume_init_ref() }
            .as_array()
            .expect("the buffer is HIDDEN_SIZE / 2 lanes wide")
    }

    #[test]
    fn ewm_one_perspective_clamps_and_shifts() {
        const HALF: usize = HIDDEN_SIZE / 2;
        let mut half = [0i16; HIDDEN_SIZE];
        // lane 0: (200*100)>>9 = 39.
        half[0] = 200;
        half[HALF] = 100;
        // lane 1: negative s0 clamps to 0.
        half[1] = -1_000;
        half[HALF + 1] = 200;
        // lane 2: both above the ceiling clamp to 254 -> (254*254)>>9 = 126.
        half[2] = 30_000;
        half[HALF + 2] = 30_000;

        let out = ewm_lanes(&half);
        assert_eq!(out[0], 39);
        assert_eq!(out[1], 0);
        assert_eq!(out[2], 126);
        assert!(out[3..].iter().all(|&x| x == 0));
    }
}
