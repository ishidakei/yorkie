//! AVX-512 (F + BW + VNNI) output-transform and layer kernels.
//!
//! Every kernel here is bit-identical to its [`crate::simd::scalar_post_ft`]
//! counterpart. The reference's whole-`Accumulator` `transformer_ewm` becomes
//! the per-perspective [`ewm_one_perspective`], which the caller invokes twice,
//! and [`output_transform_nonzero`], which does both perspectives and lists
//! the nonzero input groups of `fc_0` for the fused chain.
//!
//! As in [`crate::simd::avx512`], this module compiles on every `x86_64` target
//! and only the call sites are compile-time gated. `avx512vnni` is required
//! only for the `dpbusd`-based [`fused_fc_chain`]; the transforms and the
//! element-wise kernels need only F and BW.

use std::arch::x86_64::{
    __m128i, __m256i, __m512i, __mmask16, _mm_add_epi32, _mm_cvtsi128_si32, _mm_extract_epi32,
    _mm_shuffle_epi32, _mm_storeu_si128, _mm_unpackhi_epi64, _mm_unpacklo_epi64,
    _mm256_castsi128_si256, _mm256_castsi256_si128, _mm256_extracti128_si256,
    _mm256_inserti128_si256, _mm256_loadu_si256, _mm256_storeu_si256, _mm512_abs_epi32,
    _mm512_add_epi32, _mm512_castsi512_si256, _mm512_cvtepi16_epi8, _mm512_cvtepi32_epi8,
    _mm512_cvtepi32_epi64, _mm512_cvtepi64_epi8, _mm512_dpbusd_epi32, _mm512_extracti32x4_epi32,
    _mm512_extracti64x4_epi64, _mm512_loadu_si512, _mm512_maskz_compress_epi32,
    _mm512_maskz_cvtepi32_epi8, _mm512_maskz_cvtsepi32_epi8, _mm512_max_epi16, _mm512_max_epi32,
    _mm512_min_epi16, _mm512_min_epi32, _mm512_min_epi64, _mm512_min_epu32, _mm512_mul_epi32,
    _mm512_mulhi_epi16, _mm512_mullo_epi32, _mm512_set1_epi16, _mm512_set1_epi32,
    _mm512_set1_epi64, _mm512_setr_epi32, _mm512_setzero_si512, _mm512_slli_epi16,
    _mm512_srai_epi32, _mm512_srai_epi64, _mm512_srli_epi32, _mm512_storeu_si512,
    _mm512_test_epi64_mask, _mm512_zextsi256_si512,
};
use std::mem::MaybeUninit;

use crate::nnue_layout::INPUT_GROUP;
use crate::simd::scalar_post_ft;
use crate::types::{
    FC_0_INPUT_DIMS, FC_0_OUTPUT_DIMS, FC_0_PADDED_INPUT_DIMS, FC_1_OUTPUT_DIMS,
    FC_1_PADDED_INPUT_DIMS, FC_2_OUTPUT_DIMS, FC_2_PADDED_INPUT_DIMS, HIDDEN_SIZE, HIDDEN1_DIMS,
    NetStack,
};

const VNNI_LANES: usize = 64;
const I32_LANES_PER_M512: usize = 16;
const I16_LANES_PER_M512: usize = 32;
const EWM_HALF: usize = HIDDEN_SIZE / 2;

/// The number of 4-byte input groups of `fc_0`.
pub const FC_0_GROUPS: usize = FC_0_INPUT_DIMS / INPUT_GROUP;

/// How many groups one mask covers in [`output_transform_nonzero`]: two
/// product vectors of eight groups each.
const GROUPS_PER_MASK: usize = 2 * I16_LANES_PER_M512 / INPUT_GROUP;

/// The independent sums `fc_0` spreads its groups over. Two leave consecutive
/// `dpbusd`s waiting on each other and measure slower; four, eight and sixteen
/// measure alike, and four needs the fewest registers and the shortest
/// reduction at the end.
const FC_0_ACCUMULATORS: usize = 4;

/// The lanes of `fc_0`'s output that feed the activations; the last is the
/// shortcut.
const ACTIVATED_LANES: __mmask16 = (1 << HIDDEN1_DIMS) - 1;
const ALL_LANES: __mmask16 = !0;

/// The magnitude past which the squared clipped ReLU is 127 whatever the sum:
/// `8191² >> 19 == 127`.
const SQR_MAGNITUDE_CAP: i32 = 8191;

// The `scalar_post_ft` constants as `u32`, which the shift intrinsics require.
const WEIGHT_SCALE_BITS: u32 = 6;
const SQR_SHIFT: u32 = 19;
const EWM_CLAMP_I16: i16 = 127 * 2;

// `fc_0`'s outputs fill one vector and its weights for one group one line; the
// transform's masks tile each half; the activations fill `fc_1`'s input.
const _: () = assert!(FC_0_OUTPUT_DIMS == I32_LANES_PER_M512);
const _: () = assert!(FC_0_OUTPUT_DIMS * INPUT_GROUP == VNNI_LANES);
const _: () = assert!(EWM_HALF.is_multiple_of(GROUPS_PER_MASK * INPUT_GROUP));
const _: () = assert!(FC_0_GROUPS.is_multiple_of(GROUPS_PER_MASK));
const _: () = assert!(FC_1_PADDED_INPUT_DIMS == 2 * I32_LANES_PER_M512);
const _: () = assert!(FC_1_OUTPUT_DIMS == 2 * I32_LANES_PER_M512);
const _: () = assert!(FC_2_OUTPUT_DIMS == 1 && FC_2_PADDED_INPUT_DIMS == 32);
const _: () = assert!(((SQR_MAGNITUDE_CAP * SQR_MAGNITUDE_CAP) >> SQR_SHIFT) == 127);
const _: () = assert!(FC_0_ACCUMULATORS.is_power_of_two());

// On the `i16` domain, `mulhi(sum0 << 7, sum1) == (sum0 * sum1) >> 9`.
const EWM_PRESHIFT: u32 = 7;

// The element-wise multiply stores whole 32-lane chunks and has no tail path,
// so a width that is not a multiple of one would leave the end of `out`
// unwritten — which its caller, handing over an uninitialised buffer, has no
// way to notice.
const _: () = assert!(EWM_HALF.is_multiple_of(I16_LANES_PER_M512));

/// Pairwise element-wise multiply for one perspective (see the scalar
/// [`scalar_post_ft::ewm_one_perspective`] for the exact semantics). Every lane
/// of `out` is written, so a caller may hand over a buffer it has not
/// initialised.
///
/// # Safety
/// `out` must be `HIDDEN_SIZE / 2` long: the kernel writes that many bytes
/// through a raw pointer rather than through `out` itself.
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn ewm_one_perspective(half: &[i16; HIDDEN_SIZE], out: &mut [MaybeUninit<u8>]) {
    debug_assert_eq!(out.len(), EWM_HALF);
    // SAFETY: `half` holds 2*EWM_HALF i16 and `out` holds EWM_HALF bytes, which
    // the store path may write whether or not they carry a value yet.
    unsafe { ewm_one_perspective_ptr(half.as_ptr(), out.as_mut_ptr().cast::<u8>()) };
}

/// Clipped ReLU with a scalar fallback for lane counts the kernel cannot tile
/// (`< 16` or not a multiple of 16).
///
/// # Safety
/// `input.len()` must equal `output.len()`: a tiled length is taken from the
/// input and written through a raw pointer into the output.
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn clipped_relu(input: &[i32], output: &mut [u8]) {
    debug_assert_eq!(input.len(), output.len());
    if input.len() < I32_LANES_PER_M512 || !input.len().is_multiple_of(I32_LANES_PER_M512) {
        scalar_post_ft::clipped_relu(input, output);
        return;
    }
    // SAFETY: the early return above leaves a length that is a nonzero
    // multiple of 16, and it is the length of both slices.
    unsafe { clipped_relu_kernel(input, output) }
}

/// Squared clipped ReLU with the same scalar fallback as [`clipped_relu`].
///
/// # Safety
/// See [`clipped_relu`].
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn sqr_clipped_relu(input: &[i32], output: &mut [u8]) {
    debug_assert_eq!(input.len(), output.len());
    if input.len() < I32_LANES_PER_M512 || !input.len().is_multiple_of(I32_LANES_PER_M512) {
        scalar_post_ft::sqr_clipped_relu(input, output);
        return;
    }
    // SAFETY: the early return above leaves a length that is a nonzero
    // multiple of 16, and it is the length of both slices.
    unsafe { sqr_clipped_relu_kernel(input, output) }
}

/// The 4-byte input groups of `fc_0` that hold a nonzero byte, in increasing
/// order, as [`output_transform_nonzero`] found them while it wrote the bytes.
///
/// Only that function fills the list, so every index in it is below
/// [`FC_0_GROUPS`] and there are at most that many: [`fused_fc_chain`] reads
/// the weights and inputs an index names without a check of its own.
pub struct NonzeroGroups {
    /// The first `len` are written. The transform stores sixteen at a time and
    /// counts only those it kept, which never reaches past the end: see
    /// [`output_transform_nonzero`].
    indices: [MaybeUninit<u32>; FC_0_GROUPS],
    len: usize,
}

impl NonzeroGroups {
    /// An empty list, its storage left unwritten.
    pub fn new() -> Self {
        Self {
            indices: [MaybeUninit::uninit(); FC_0_GROUPS],
            len: 0,
        }
    }

    pub fn as_slice(&self) -> &[u32] {
        // SAFETY: the first `len` entries are written (the field's invariant).
        unsafe { std::slice::from_raw_parts(self.indices.as_ptr().cast::<u32>(), self.len) }
    }
}

impl Default for NonzeroGroups {
    fn default() -> Self {
        Self::new()
    }
}

/// The output transform of both perspectives — `stm` into the first half of
/// `out`, `other` into the second — which also lists the input groups of
/// `fc_0` it wrote a nonzero byte into. Each half is what
/// [`ewm_one_perspective`] writes; every lane of `out` is written.
///
/// The nonzero groups are found while the products are still in registers:
/// a group is four bytes, which are four 16-bit products, so one 64-bit lane
/// of the product vector holds one group and a `test` gives a bit per group.
/// The bits of two vectors make a 16-bit mask, and a `compress` of the group
/// indices under it lands the nonzero ones side by side.
#[target_feature(enable = "avx512f,avx512bw")]
pub fn output_transform_nonzero(
    stm: &[i16; HIDDEN_SIZE],
    other: &[i16; HIDDEN_SIZE],
    out: &mut [MaybeUninit<u8>; FC_0_INPUT_DIMS],
    nonzero: &mut NonzeroGroups,
) {
    let zero = _mm512_setzero_si512();
    let cap = _mm512_set1_epi16(EWM_CLAMP_I16);
    let step = _mm512_set1_epi32(GROUPS_PER_MASK as i32);
    let mut groups = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let out = out.as_mut_ptr().cast::<u8>();
    let indices = nonzero.indices.as_mut_ptr().cast::<u32>();
    let mut len = 0usize;
    for (perspective, half) in [stm, other].into_iter().enumerate() {
        let half = half.as_ptr();
        for pair in 0..EWM_HALF / (2 * I16_LANES_PER_M512) {
            let mut mask: u16 = 0;
            for k in 0..2 {
                let off = (2 * pair + k) * I16_LANES_PER_M512;
                // SAFETY: `off + 32 <= EWM_HALF`, so both loads stay inside
                // `half`, which holds `2 * EWM_HALF` lanes.
                let (in0, in1) = unsafe {
                    (
                        _mm512_loadu_si512(half.add(off).cast::<__m512i>()),
                        _mm512_loadu_si512(half.add(off + EWM_HALF).cast::<__m512i>()),
                    )
                };
                let sum0 = _mm512_max_epi16(_mm512_min_epi16(in0, cap), zero);
                let sum1 = _mm512_max_epi16(_mm512_min_epi16(in1, cap), zero);
                let product = _mm512_mulhi_epi16(_mm512_slli_epi16::<EWM_PRESHIFT>(sum0), sum1);
                mask |= u16::from(_mm512_test_epi64_mask(product, product)) << (8 * k);
                // SAFETY: `perspective * EWM_HALF + off + 32 <= FC_0_INPUT_DIMS`,
                // the width of `out`.
                unsafe {
                    _mm256_storeu_si256(
                        out.add(perspective * EWM_HALF + off).cast::<__m256i>(),
                        _mm512_cvtepi16_epi8(product),
                    );
                }
            }
            // SAFETY: before this store `len` is at most the number of groups
            // examined so far, `16 * (perspective * 12 + pair)`, so the
            // sixteen indices written end at or before
            // `16 * (perspective * 12 + pair + 1) <= FC_0_GROUPS`.
            unsafe {
                _mm512_storeu_si512(
                    indices.add(len).cast::<__m512i>(),
                    _mm512_maskz_compress_epi32(mask, groups),
                );
            }
            len += mask.count_ones() as usize;
            groups = _mm512_add_epi32(groups, step);
        }
    }
    nonzero.len = len;
}

/// Full `fc_0 → ReLU/SqrReLU → fc_1 → ReLU → fc_2 → shortcut` chain in one
/// `target_feature` body, bit-identical to the per-layer scalar flow. The
/// weights are in the grouped order of
/// [`crate::nnue_layout::grouped_weight_at`], `fc_1`'s inputs placed as
/// [`crate::nnue_layout::fc_1_input_at`] says; the arrays have the SFNN-1536
/// layer-stack shapes the `debug_assert`s below name.
///
/// `fc_0` runs one `dpbusd` per group of `nonzero`, which must list the
/// nonzero groups of `transformed`: the four inputs of a group, broadcast to
/// every lane, against the line holding the sixteen outputs' weights for them
/// adds that group into all sixteen outputs at once. The sums are integer and
/// cannot saturate, so the order they are added in does not matter.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub fn fused_fc_chain(
    transformed: &[u8; FC_0_INPUT_DIMS],
    nonzero: &NonzeroGroups,
    stack: NetStack,
) -> i32 {
    let (fc_0_biases, fc_0_weights) = (stack.fc_0_biases(), stack.fc_0_weights());
    let (fc_1_biases, fc_1_weights) = (stack.fc_1_biases(), stack.fc_1_weights());
    let (fc_2_biases, fc_2_weights) = (stack.fc_2_biases(), stack.fc_2_weights());
    debug_assert_eq!(fc_0_biases.len(), FC_0_OUTPUT_DIMS);
    debug_assert_eq!(
        fc_0_weights.len(),
        FC_0_OUTPUT_DIMS * FC_0_PADDED_INPUT_DIMS
    );
    debug_assert_eq!(fc_1_biases.len(), FC_1_OUTPUT_DIMS);
    debug_assert_eq!(
        fc_1_weights.len(),
        FC_1_OUTPUT_DIMS * FC_1_PADDED_INPUT_DIMS
    );
    debug_assert_eq!(fc_2_biases.len(), FC_2_OUTPUT_DIMS);
    debug_assert_eq!(
        fc_2_weights.len(),
        FC_2_OUTPUT_DIMS * FC_2_PADDED_INPUT_DIMS
    );
    debug_assert!(
        nonzero
            .as_slice()
            .iter()
            .all(|&g| (g as usize) < FC_0_GROUPS)
    );

    let fc_0_out = fc_0_sparse(transformed, nonzero, fc_0_biases, fc_0_weights);
    let shortcut = _mm_extract_epi32::<3>(_mm512_extracti32x4_epi32::<3>(fc_0_out));

    // `fc_1`'s input: the squared activations in the first sixteen bytes, the
    // plain ones in the next sixteen, each in its `fc_0` output's lane; the
    // shortcut's lane in each half is written zero.
    let fc_1_in = _mm256_inserti128_si256::<1>(
        _mm256_castsi128_si256(sqr_clipped_relu_lanes(fc_0_out)),
        clipped_relu_lanes(fc_0_out, ACTIVATED_LANES),
    );
    let fc_1_out = fc_1_grouped(fc_1_in, fc_1_biases, fc_1_weights);

    // `fc_2`: one output over 32 inputs, one `dpbusd` over the low half of a
    // vector whose high half is zero, then the eight sums added together.
    let ac_1 = _mm256_inserti128_si256::<1>(
        _mm256_castsi128_si256(clipped_relu_lanes(fc_1_out[0], ALL_LANES)),
        clipped_relu_lanes(fc_1_out[1], ALL_LANES),
    );
    // SAFETY: `fc_2_weights` is 32 bytes long.
    let w2 = unsafe { _mm256_loadu_si256(fc_2_weights.as_ptr().cast::<__m256i>()) };
    let dot = _mm512_dpbusd_epi32(
        _mm512_setzero_si512(),
        _mm512_zextsi256_si512(ac_1),
        _mm512_zextsi256_si512(w2),
    );
    let dot = _mm512_castsi512_si256(dot);
    let dot = _mm_add_epi32(
        _mm256_castsi256_si128(dot),
        _mm256_extracti128_si256::<1>(dot),
    );
    let dot = _mm_add_epi32(dot, _mm_unpackhi_epi64(dot, dot));
    let dot = _mm_add_epi32(dot, _mm_shuffle_epi32::<0b01>(dot));

    fc_2_biases[0]
        .wrapping_add(_mm_cvtsi128_si32(dot))
        .wrapping_add(shortcut)
}

/// `fc_0` over the nonzero groups: its sixteen outputs, biases included, in
/// one vector. The groups are spread over [`FC_0_ACCUMULATORS`] independent
/// sums so consecutive `dpbusd`s do not wait on each other.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
fn fc_0_sparse(
    transformed: &[u8; FC_0_INPUT_DIMS],
    nonzero: &NonzeroGroups,
    biases: &[i32],
    weights: &[i8],
) -> __m512i {
    let input = transformed.as_ptr();
    let weights = weights.as_ptr();
    // SAFETY (both): `NonzeroGroups` holds only indices below `FC_0_GROUPS`,
    // so the four input bytes at `4 * group` lie inside `transformed`, and the
    // 64 weight bytes at `64 * group` inside `weights`, which is
    // `FC_0_GROUPS * 64` bytes long.
    let add = |acc: __m512i, group: u32| unsafe {
        let group = group as usize;
        let x = _mm512_set1_epi32(
            input
                .add(group * INPUT_GROUP)
                .cast::<i32>()
                .read_unaligned(),
        );
        let w = _mm512_loadu_si512(weights.add(group * VNNI_LANES).cast::<__m512i>());
        _mm512_dpbusd_epi32(acc, x, w)
    };
    let mut acc = [_mm512_setzero_si512(); FC_0_ACCUMULATORS];
    // SAFETY: `biases` holds the sixteen outputs' biases.
    acc[0] = unsafe { _mm512_loadu_si512(biases.as_ptr().cast::<__m512i>()) };
    let (blocks, tail) = nonzero.as_slice().as_chunks::<FC_0_ACCUMULATORS>();
    for block in blocks {
        for (sum, &group) in acc.iter_mut().zip(block) {
            *sum = add(*sum, group);
        }
    }
    for &group in tail {
        acc[0] = add(acc[0], group);
    }
    let mut width = FC_0_ACCUMULATORS;
    while width > 1 {
        width /= 2;
        for i in 0..width {
            acc[i] = _mm512_add_epi32(acc[i], acc[i + width]);
        }
    }
    acc[0]
}

/// `fc_1` over its 32 input bytes: eight groups, each broadcast against the
/// two lines holding the 32 outputs' weights for it. Two pairs of sums keep
/// consecutive `dpbusd`s independent.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
fn fc_1_grouped(input: __m256i, biases: &[i32], weights: &[i8]) -> [__m512i; 2] {
    let mut bytes = [0u32; FC_1_PADDED_INPUT_DIMS / INPUT_GROUP];
    // SAFETY: `bytes` is 32 bytes long.
    unsafe { _mm256_storeu_si256(bytes.as_mut_ptr().cast::<__m256i>(), input) };
    let weights = weights.as_ptr();
    let zero = _mm512_setzero_si512();
    // SAFETY: `biases` holds the 32 outputs' biases.
    let mut lo = [
        unsafe { _mm512_loadu_si512(biases.as_ptr().cast::<__m512i>()) },
        zero,
    ];
    // SAFETY: as above, for the last sixteen.
    let mut hi = [
        unsafe { _mm512_loadu_si512(biases.as_ptr().add(I32_LANES_PER_M512).cast::<__m512i>()) },
        zero,
    ];
    for (group, &x) in bytes.iter().enumerate() {
        let x = _mm512_set1_epi32(x as i32);
        let line = group * 2 * VNNI_LANES;
        // SAFETY: `weights` holds eight groups of two 64-byte lines.
        let (w_lo, w_hi) = unsafe {
            (
                _mm512_loadu_si512(weights.add(line).cast::<__m512i>()),
                _mm512_loadu_si512(weights.add(line + VNNI_LANES).cast::<__m512i>()),
            )
        };
        lo[group % 2] = _mm512_dpbusd_epi32(lo[group % 2], x, w_lo);
        hi[group % 2] = _mm512_dpbusd_epi32(hi[group % 2], x, w_hi);
    }
    [
        _mm512_add_epi32(lo[0], lo[1]),
        _mm512_add_epi32(hi[0], hi[1]),
    ]
}

/// The clipped ReLU of sixteen sums, `clamp(x >> 6, 0, 127)` per lane, as
/// sixteen bytes; a lane outside `keep` is written zero.
#[target_feature(enable = "avx512f,avx512bw")]
fn clipped_relu_lanes(sums: __m512i, keep: __mmask16) -> __m128i {
    let shifted = _mm512_max_epi32(
        _mm512_srai_epi32::<WEIGHT_SCALE_BITS>(sums),
        _mm512_setzero_si512(),
    );
    // The signed saturation to a byte is the clamp at 127.
    _mm512_maskz_cvtsepi32_epi8(keep, shifted)
}

/// The squared clipped ReLU of the first fifteen of sixteen sums,
/// `min(x² >> 19, 127)` per lane, as sixteen bytes, the last written zero.
///
/// A magnitude of 8191 already squares to 127 after the shift, and every
/// magnitude up to it squares inside `i32`, so the magnitude is capped there
/// and the square taken in 32 bits. The cap compares unsigned, which takes
/// `|i32::MIN|` — the one magnitude `abs` leaves negative — as the large
/// value it is.
#[target_feature(enable = "avx512f,avx512bw")]
fn sqr_clipped_relu_lanes(sums: __m512i) -> __m128i {
    let magnitude = _mm512_min_epu32(_mm512_abs_epi32(sums), _mm512_set1_epi32(SQR_MAGNITUDE_CAP));
    let squared = _mm512_srli_epi32::<SQR_SHIFT>(_mm512_mullo_epi32(magnitude, magnitude));
    _mm512_maskz_cvtepi32_epi8(ACTIVATED_LANES, squared)
}

// Reads 2*EWM_HALF i16 from half, writes EWM_HALF u8 to out. See EWM_PRESHIFT for the mulhi trick.
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn ewm_one_perspective_ptr(half: *const i16, out: *mut u8) {
    let zero = _mm512_setzero_si512();
    let cap = _mm512_set1_epi16(EWM_CLAMP_I16);
    let chunks = EWM_HALF / I16_LANES_PER_M512;
    for chunk in 0..chunks {
        let off = chunk * I16_LANES_PER_M512;
        // SAFETY: chunk*32+32 <= EWM_HALF, so both 512-bit unaligned loads stay in range.
        let (in0, in1) = unsafe {
            (
                _mm512_loadu_si512(half.add(off).cast::<__m512i>()),
                _mm512_loadu_si512(half.add(off + EWM_HALF).cast::<__m512i>()),
            )
        };
        let sum0 = _mm512_max_epi16(_mm512_min_epi16(in0, cap), zero);
        let sum1 = _mm512_max_epi16(_mm512_min_epi16(in1, cap), zero);
        let shifted = _mm512_slli_epi16::<EWM_PRESHIFT>(sum0);
        let product = _mm512_mulhi_epi16(shifted, sum1);
        let bytes = _mm512_cvtepi16_epi8(product);
        // SAFETY: chunk*32+32 <= EWM_HALF keeps the 32-byte store in range.
        unsafe { _mm256_storeu_si256(out.add(off).cast::<__m256i>(), bytes) };
    }
}

// input.len() % 16 == 0 only; cvtepi32_epi8 is loss-free because lanes are clamped to [0,127] first.
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn clipped_relu_kernel(input: &[i32], output: &mut [u8]) {
    let chunks = input.len() / I32_LANES_PER_M512;
    let in_ptr = input.as_ptr();
    let out_ptr = output.as_mut_ptr();
    let zero = _mm512_setzero_si512();
    let cap = _mm512_set1_epi32(127);
    for k in 0..chunks {
        let off = k * I32_LANES_PER_M512;
        // SAFETY: chunks*16 == input.len() == output.len(); load + store stay in range.
        let x = unsafe { _mm512_loadu_si512(in_ptr.add(off).cast::<__m512i>()) };
        let shifted = _mm512_srai_epi32::<WEIGHT_SCALE_BITS>(x);
        let clamped_lo = _mm512_max_epi32(shifted, zero);
        let clamped = _mm512_min_epi32(clamped_lo, cap);
        let bytes = _mm512_cvtepi32_epi8(clamped);
        // SAFETY: see the load — same length invariant.
        unsafe { _mm_storeu_si128(out_ptr.add(off).cast::<__m128i>(), bytes) };
    }
}

// input.len() % 16 == 0 only; i64 squaring stays bit-identical to scalar across i32 incl. i32::MIN.
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn sqr_clipped_relu_kernel(input: &[i32], output: &mut [u8]) {
    let chunks = input.len() / I32_LANES_PER_M512;
    let in_ptr = input.as_ptr();
    let out_ptr = output.as_mut_ptr();
    let cap = _mm512_set1_epi64(127);
    for k in 0..chunks {
        let off = k * I32_LANES_PER_M512;
        // SAFETY: chunks*16 == input.len() == output.len(); load + store in range.
        let x = unsafe { _mm512_loadu_si512(in_ptr.add(off).cast::<__m512i>()) };
        let lo_i32: __m256i = _mm512_castsi512_si256(x);
        let hi_i32: __m256i = _mm512_extracti64x4_epi64::<1>(x);
        let lo_i64 = _mm512_cvtepi32_epi64(lo_i32);
        let hi_i64 = _mm512_cvtepi32_epi64(hi_i32);
        let sq_lo = _mm512_mul_epi32(lo_i64, lo_i64);
        let sq_hi = _mm512_mul_epi32(hi_i64, hi_i64);
        let shr_lo = _mm512_srai_epi64::<SQR_SHIFT>(sq_lo);
        let shr_hi = _mm512_srai_epi64::<SQR_SHIFT>(sq_hi);
        let cl_lo = _mm512_min_epi64(shr_lo, cap);
        let cl_hi = _mm512_min_epi64(shr_hi, cap);
        let bytes_lo = _mm512_cvtepi64_epi8(cl_lo);
        let bytes_hi = _mm512_cvtepi64_epi8(cl_hi);
        let combined = _mm_unpacklo_epi64(bytes_lo, bytes_hi);
        // SAFETY: see the load — same length invariant.
        unsafe { _mm_storeu_si128(out_ptr.add(off).cast::<__m128i>(), combined) };
    }
}

#[cfg(test)]
impl NonzeroGroups {
    /// The nonzero groups of a buffer the test made up, found by reading it
    /// back rather than while writing it.
    pub fn scan(bytes: &[u8; FC_0_INPUT_DIMS]) -> Self {
        let mut list = Self::new();
        for (group, inputs) in bytes.as_chunks::<INPUT_GROUP>().0.iter().enumerate() {
            if inputs.iter().any(|&b| b != 0) {
                list.indices[list.len].write(group as u32);
                list.len += 1;
            }
        }
        list
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{FC_1_INPUT_DIMS, FC_2_INPUT_DIMS, NetworkParams, OwnedNetwork};

    macro_rules! require_avx512bw {
        () => {
            if !(std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw"))
            {
                eprintln!("skipping AVX-512 parity test: avx512f/avx512bw unavailable");
                return;
            }
        };
    }

    macro_rules! require_vnni {
        () => {
            if !(std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vnni"))
            {
                eprintln!("skipping AVX-512+VNNI parity test: features unavailable");
                return;
            }
        };
    }

    /// A small deterministic generator, so a failing case can be replayed.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn pick<T: Copy>(&mut self, from: &[T]) -> T {
            from[(self.next() % from.len() as u64) as usize]
        }
    }

    fn seeded_i32_inputs(len: usize, seed: u32) -> Box<[i32]> {
        let mut v = vec![0i32; len].into_boxed_slice();
        for (i, slot) in v.iter_mut().enumerate() {
            *slot = match (i + seed as usize) % 11 {
                0 => 0,
                1 => i32::MAX,
                2 => i32::MIN,
                3 => 8_127,
                4 => 8_128,
                5 => -1,
                6 => 100_000,
                7 => -100_000,
                8 => 725,
                9 => -725,
                _ => (i as i32).wrapping_mul(257).wrapping_sub(seed as i32 * 13),
            };
        }
        v
    }

    fn clipped_relu_parity(input: &[i32]) {
        let mut avx = vec![0u8; input.len()];
        let mut sca = vec![0u8; input.len()];
        // SAFETY: guarded by the caller's `require_avx512bw!`.
        unsafe { clipped_relu(input, &mut avx) };
        scalar_post_ft::clipped_relu(input, &mut sca);
        assert_eq!(avx, sca, "clipped_relu mismatch at len={}", input.len());
    }

    fn sqr_clipped_relu_parity(input: &[i32]) {
        let mut avx = vec![0u8; input.len()];
        let mut sca = vec![0u8; input.len()];
        // SAFETY: guarded by the caller's `require_avx512bw!`.
        unsafe { sqr_clipped_relu(input, &mut avx) };
        scalar_post_ft::sqr_clipped_relu(input, &mut sca);
        assert_eq!(avx, sca, "sqr_clipped_relu mismatch at len={}", input.len());
    }

    /// Sums at and around every boundary the two activations have: the
    /// shift's, the clamp's, the squared one's cap, and the ends of `i32`.
    const BOUNDARY_SUMS: [i32; 32] = [
        i32::MIN,
        i32::MIN + 1,
        -100_000,
        -8_193,
        -8_192,
        -8_191,
        -8_128,
        -725,
        -724,
        -64,
        -63,
        -1,
        0,
        1,
        63,
        64,
        65,
        724,
        725,
        1_000,
        8_000,
        8_127,
        8_128,
        8_129,
        8_190,
        8_191,
        8_192,
        8_193,
        32_767,
        100_000,
        i32::MAX - 1,
        i32::MAX,
    ];

    #[test]
    fn clipped_relu_matches_scalar_on_boundary_values() {
        require_avx512bw!();
        clipped_relu_parity(&BOUNDARY_SUMS[..16]);
        clipped_relu_parity(&BOUNDARY_SUMS);
    }

    #[test]
    fn clipped_relu_falls_back_to_scalar_for_short_input() {
        require_avx512bw!();
        let inputs = seeded_i32_inputs(15, 23);
        clipped_relu_parity(&inputs);
    }

    // i32::MIN / MAX witness the i64-squaring path: mullo_epi32 would wrap.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn sqr_clipped_relu_matches_scalar_on_boundary_values() {
        require_avx512bw!();
        sqr_clipped_relu_parity(&BOUNDARY_SUMS);
    }

    #[test]
    fn sqr_clipped_relu_falls_back_to_scalar_for_short_input() {
        require_avx512bw!();
        let inputs = seeded_i32_inputs(15, 59);
        sqr_clipped_relu_parity(&inputs);
    }

    /// The two in-register activations of the fused chain against the scalar
    /// ones, lane by lane, with the lanes outside the mask zero. Miri does not
    /// implement the masked narrowing they are made of.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn the_fused_chains_activations_match_scalar() {
        require_avx512bw!();
        for sums in BOUNDARY_SUMS.as_chunks::<16>().0 {
            // SAFETY: the 64-byte load reads exactly `sums`; the kernels are
            // guarded by `require_avx512bw!`.
            let (plain, all, sqr) = unsafe {
                let v = _mm512_loadu_si512(sums.as_ptr().cast::<__m512i>());
                (
                    clipped_relu_lanes(v, ACTIVATED_LANES),
                    clipped_relu_lanes(v, ALL_LANES),
                    sqr_clipped_relu_lanes(v),
                )
            };
            let bytes = |v: __m128i| {
                let mut out = [0u8; 16];
                // SAFETY: `out` is sixteen bytes.
                unsafe { _mm_storeu_si128(out.as_mut_ptr().cast::<__m128i>(), v) };
                out
            };
            let mut want_plain = [0u8; 16];
            scalar_post_ft::clipped_relu(sums, &mut want_plain);
            assert_eq!(bytes(all), want_plain);
            want_plain[15] = 0;
            assert_eq!(bytes(plain), want_plain);
            let mut want_sqr = [0u8; 16];
            scalar_post_ft::sqr_clipped_relu(&sums[..15], &mut want_sqr[..15]);
            assert_eq!(bytes(sqr), want_sqr);
        }
    }

    fn seeded_half(seed: u32) -> [i16; HIDDEN_SIZE] {
        let mut half = [0i16; HIDDEN_SIZE];
        for (i, slot) in half.iter_mut().enumerate() {
            *slot = match (i + seed as usize) % 13 {
                0 => i16::MIN,
                1 => i16::MAX,
                2 => 0,
                3 => -1,
                4 => 254,
                5 => 255,
                6 => 253,
                7 => -10_000,
                8 => 30_000,
                9 => 100,
                10 => 200,
                11 => 1,
                _ => (i as i32).wrapping_mul(31).wrapping_sub(seed as i32) as i16,
            };
        }
        half
    }

    #[test]
    fn ewm_one_perspective_matches_scalar() {
        require_avx512bw!();
        const HALF: usize = HIDDEN_SIZE / 2;
        for seed in [1u32, 7, 13, 100] {
            let half = seeded_half(seed);
            let mut avx = [MaybeUninit::<u8>::uninit(); HALF];
            let mut sca = [MaybeUninit::<u8>::uninit(); HALF];
            // SAFETY: guarded by `require_avx512bw!`; slice lengths match.
            unsafe { ewm_one_perspective(&half, &mut avx) };
            scalar_post_ft::ewm_one_perspective(&half, &mut sca);
            // SAFETY: both kernels write every lane of the buffer they are
            // given.
            let (avx, sca) = unsafe { (avx.assume_init_ref(), sca.assume_init_ref()) };
            assert_eq!(avx, sca, "ewm mismatch at seed {seed}");
        }
    }

    /// Accumulator halves of every kind the nonzero list has to handle: all
    /// zero, all at the clamp, patterned, and sparse with a lone nonzero lane
    /// at either end of a group.
    fn transform_cases() -> Vec<[i16; HIDDEN_SIZE]> {
        let mut cases = vec![
            [0i16; HIDDEN_SIZE],
            [i16::MAX; HIDDEN_SIZE],
            [254; HIDDEN_SIZE],
        ];
        cases.extend([1u32, 7, 13, 100].map(seeded_half));
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for density in [1u64, 8, 64] {
            let mut half = [0i16; HIDDEN_SIZE];
            for lane in 0..HIDDEN_SIZE / 2 {
                if rng.next() % 128 < density {
                    // Both factors nonzero, so the product is too, unless the
                    // pair is small enough to shift out.
                    half[lane] = rng.pick(&[1, 3, 23, 200, 254, 300]);
                    half[lane + HIDDEN_SIZE / 2] = rng.pick(&[1, 3, 23, 200, 254, 300]);
                }
            }
            half[0] = 254;
            half[HIDDEN_SIZE / 2] = 254;
            half[HIDDEN_SIZE / 2 - 1] = 254;
            half[HIDDEN_SIZE - 1] = 254;
            cases.push(half);
        }
        cases
    }

    // Miri does not implement `vpcompressd`, nor the masked narrowing the
    // fused chain uses; the kernels these tests reach cannot run under it.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn the_transform_lists_exactly_the_nonzero_groups() {
        require_avx512bw!();
        const HALF: usize = HIDDEN_SIZE / 2;
        let cases = transform_cases();
        for (i, stm) in cases.iter().enumerate() {
            let other = &cases[(i * 5 + 3) % cases.len()];
            let mut avx = [MaybeUninit::<u8>::uninit(); FC_0_INPUT_DIMS];
            let mut nonzero = NonzeroGroups::new();
            // SAFETY: guarded by `require_avx512bw!`.
            unsafe { output_transform_nonzero(stm, other, &mut avx, &mut nonzero) };
            // SAFETY: the transform writes every lane of `out`.
            let avx: [u8; FC_0_INPUT_DIMS] = *unsafe { avx.assume_init_ref() }.as_array().unwrap();

            let mut sca = [MaybeUninit::<u8>::uninit(); FC_0_INPUT_DIMS];
            let (stm_out, other_out) = sca.split_at_mut(HALF);
            scalar_post_ft::ewm_one_perspective(stm, stm_out);
            scalar_post_ft::ewm_one_perspective(other, other_out);
            // SAFETY: the two calls write both halves.
            let sca: [u8; FC_0_INPUT_DIMS] = *unsafe { sca.assume_init_ref() }.as_array().unwrap();

            assert_eq!(avx, sca, "transform mismatch in case {i}");
            assert_eq!(
                nonzero.as_slice(),
                NonzeroGroups::scan(&sca).as_slice(),
                "nonzero groups mismatch in case {i}",
            );
        }
    }

    /// One layer stack's parameters in the source file's plain row-major
    /// form, which the reference flow below reads directly and which
    /// [`Self::network`] writes into the kernel order.
    struct PlainStack {
        fc_0_biases: [i32; FC_0_OUTPUT_DIMS],
        fc_0_weights: Vec<i8>,
        fc_1_biases: [i32; FC_1_OUTPUT_DIMS],
        fc_1_weights: Vec<i8>,
        fc_2_bias: i32,
        fc_2_weights: [i8; FC_2_PADDED_INPUT_DIMS],
    }

    impl PlainStack {
        fn random(rng: &mut Rng, biases: &[i32], weights: &[i8]) -> Self {
            let mut s = PlainStack {
                fc_0_biases: [0; FC_0_OUTPUT_DIMS],
                fc_0_weights: vec![0; FC_0_OUTPUT_DIMS * FC_0_INPUT_DIMS],
                fc_1_biases: [0; FC_1_OUTPUT_DIMS],
                fc_1_weights: vec![0; FC_1_OUTPUT_DIMS * FC_1_INPUT_DIMS],
                fc_2_bias: rng.pick(biases),
                fc_2_weights: [0; FC_2_PADDED_INPUT_DIMS],
            };
            s.fc_0_biases.iter_mut().for_each(|b| *b = rng.pick(biases));
            s.fc_0_weights
                .iter_mut()
                .for_each(|w| *w = rng.pick(weights));
            s.fc_1_biases.iter_mut().for_each(|b| *b = rng.pick(biases));
            s.fc_1_weights
                .iter_mut()
                .for_each(|w| *w = rng.pick(weights));
            s.fc_2_weights
                .iter_mut()
                .for_each(|w| *w = rng.pick(weights));
            s
        }

        /// A network whose stack 0 is this one, in the kernel order. The
        /// padding weights of `fc_1` are filled with something nonzero, which
        /// the kernels must not read.
        fn network(&self) -> OwnedNetwork {
            let mut net = OwnedNetwork::zeroed();
            net.fc_1_weights_mut(0).fill(-77);
            net.fc_0_biases_mut(0).copy_from_slice(&self.fc_0_biases);
            for out in 0..FC_0_OUTPUT_DIMS {
                for input in 0..FC_0_INPUT_DIMS {
                    net.set_fc_0_weight(
                        0,
                        out,
                        input,
                        self.fc_0_weights[out * FC_0_INPUT_DIMS + input],
                    );
                }
            }
            net.fc_1_biases_mut(0).copy_from_slice(&self.fc_1_biases);
            for out in 0..FC_1_OUTPUT_DIMS {
                for input in 0..FC_1_INPUT_DIMS {
                    net.set_fc_1_weight(
                        0,
                        out,
                        input,
                        self.fc_1_weights[out * FC_1_INPUT_DIMS + input],
                    );
                }
            }
            net.fc_2_biases_mut(0)[0] = self.fc_2_bias;
            net.fc_2_weights_mut(0).copy_from_slice(&self.fc_2_weights);
            net
        }

        /// The forward pass as the layers define it, over row-major weights.
        fn reference(&self, transformed: &[u8; FC_0_INPUT_DIMS]) -> i32 {
            let mut fc_0_out = [0i32; FC_0_OUTPUT_DIMS];
            scalar_post_ft::affine(
                &mut fc_0_out,
                &self.fc_0_biases,
                &self.fc_0_weights,
                transformed,
                FC_0_INPUT_DIMS,
                FC_0_INPUT_DIMS,
            );
            let mut fc_1_in = [0u8; FC_1_INPUT_DIMS];
            scalar_post_ft::sqr_clipped_relu(
                &fc_0_out[..HIDDEN1_DIMS],
                &mut fc_1_in[..HIDDEN1_DIMS],
            );
            scalar_post_ft::clipped_relu(&fc_0_out[..HIDDEN1_DIMS], &mut fc_1_in[HIDDEN1_DIMS..]);
            let mut fc_1_out = [0i32; FC_1_OUTPUT_DIMS];
            scalar_post_ft::affine(
                &mut fc_1_out,
                &self.fc_1_biases,
                &self.fc_1_weights,
                &fc_1_in,
                FC_1_INPUT_DIMS,
                FC_1_INPUT_DIMS,
            );
            let mut ac_1 = [0u8; FC_2_INPUT_DIMS];
            scalar_post_ft::clipped_relu(&fc_1_out, &mut ac_1);
            let mut fc_2_out = [0i32; FC_2_OUTPUT_DIMS];
            scalar_post_ft::affine(
                &mut fc_2_out,
                &[self.fc_2_bias],
                &self.fc_2_weights,
                &ac_1,
                FC_2_INPUT_DIMS,
                FC_2_PADDED_INPUT_DIMS,
            );
            fc_2_out[0].wrapping_add(fc_0_out[HIDDEN1_DIMS])
        }
    }

    fn fused(net: &OwnedNetwork, transformed: &[u8; FC_0_INPUT_DIMS]) -> i32 {
        let stack = net.network().stack(0);
        // SAFETY: the callers are guarded by `require_vnni!`.
        unsafe { fused_fc_chain(transformed, &NonzeroGroups::scan(transformed), stack) }
    }

    /// The fused chain against the row-major definition over networks and
    /// inputs drawn at random from the extremes: weights at both ends of a
    /// byte, biases that push every activation into either clamp and the
    /// sums to the ends of `i32`, and inputs all zero, all nonzero, at the
    /// clamp, and sparse. Not under Miri, which cannot run the fused chain.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn fused_fc_chain_matches_the_row_major_definition_over_extreme_inputs() {
        require_vnni!();
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        let networks: [(&[i32], &[i8]); 4] = [
            (&[0], &[0]),
            (
                &[-8_192, -64, 0, 63, 64, 8_191, 8_192],
                &[-128, -1, 0, 1, 127],
            ),
            (&[i32::MIN, i32::MAX, 0, 1, -1], &[-128, 127]),
            (
                &[-100_000, -5_000, 0, 5_000, 100_000],
                &[-128, -77, -3, 0, 2, 64, 127],
            ),
        ];
        for (n, (biases, weights)) in networks.iter().enumerate() {
            for round in 0..3 {
                let plain = PlainStack::random(&mut rng, biases, weights);
                let net = plain.network();
                let mut inputs = vec![
                    [0u8; FC_0_INPUT_DIMS],
                    [255u8; FC_0_INPUT_DIMS],
                    [126u8; FC_0_INPUT_DIMS],
                    [1u8; FC_0_INPUT_DIMS],
                ];
                for density in [1u64, 16, 100, 128] {
                    let mut t = [0u8; FC_0_INPUT_DIMS];
                    for b in t.iter_mut() {
                        if rng.next() % 128 < density {
                            *b = rng.pick(&[1, 2, 63, 126, 127, 128, 255]);
                        }
                    }
                    inputs.push(t);
                }
                for (i, transformed) in inputs.iter().enumerate() {
                    assert_eq!(
                        fused(&net, transformed),
                        plain.reference(transformed),
                        "network kind {n}, round {round}, input {i}",
                    );
                }
            }
        }
    }

    // As above: Miri cannot run the fused chain.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn fused_fc_chain_preserves_shortcut() {
        require_vnni!();
        // Only fc_0_biases[HIDDEN1_DIMS]=K is nonzero, so the shortcut alone must yield exactly K.
        const SHORTCUT_K: i32 = 12_345;
        let mut net = OwnedNetwork::zeroed();
        net.fc_0_biases_mut(0)[HIDDEN1_DIMS] = SHORTCUT_K;
        assert_eq!(fused(&net, &[42u8; FC_0_INPUT_DIMS]), SHORTCUT_K);
    }
}
