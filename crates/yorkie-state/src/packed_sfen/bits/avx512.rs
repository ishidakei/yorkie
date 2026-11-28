//! The string operations on a `__m256i`. This module is compiled only when the
//! whole build targets AVX-512F, VL and VBMI2, which is what makes every
//! intrinsic call below sound: the `unsafe` blocks exist because an
//! intrinsic's `#[target_feature]` is not satisfied by the build-wide feature
//! set in the type system, not because of any memory access beyond the two
//! that say so.

use core::arch::x86_64::*;

use super::Backend;

pub(crate) enum Avx512 {}

#[inline(always)]
fn lane_base() -> __m256i {
    // SAFETY: see the module documentation.
    unsafe { _mm256_setr_epi64x(0, 64, 128, 192) }
}

#[inline(always)]
fn below(n: u32) -> __m256i {
    // SAFETY: see the module documentation.
    unsafe {
        // Per lane, ones shifted left by max(n − 64·lane, 0): a count of 64 or
        // more makes VPSLLVQ yield zero, so whole words come out right.
        let s = _mm256_max_epi64(
            _mm256_sub_epi64(_mm256_set1_epi64x(i64::from(n)), lane_base()),
            _mm256_setzero_si256(),
        );
        let ones = _mm256_set1_epi64x(-1);
        _mm256_xor_si256(ones, _mm256_sllv_epi64(ones, s))
    }
}

#[inline(always)]
fn place(code: u64, off: u32) -> __m256i {
    // SAFETY: see the module documentation.
    unsafe {
        // Lane `w` gets `code << b` and lane `w + 1` gets `code >> (64 − b)`;
        // every other count is negative or ≥ 64 and so yields zero.
        let t = _mm256_sub_epi64(_mm256_set1_epi64x(i64::from(off)), lane_base());
        let c = _mm256_set1_epi64x(code as i64);
        _mm256_or_si256(
            _mm256_sllv_epi64(c, t),
            _mm256_srlv_epi64(c, _mm256_sub_epi64(_mm256_setzero_si256(), t)),
        )
    }
}

/// Left shift by `s` in `0..64`: one funnel shift of each lane with the lane
/// below it.
#[inline(always)]
fn shl(x: __m256i, s: u32) -> __m256i {
    // SAFETY: see the module documentation.
    unsafe {
        let prev = _mm256_maskz_permutex_epi64::<0b10_01_00_00>(0b1110, x);
        _mm256_shldv_epi64(x, prev, _mm256_set1_epi64x(i64::from(s)))
    }
}

/// Right shift by `s` in `0..64`.
#[inline(always)]
fn shr(x: __m256i, s: u32) -> __m256i {
    // SAFETY: see the module documentation.
    unsafe {
        let next = _mm256_maskz_permutex_epi64::<0b11_11_10_01>(0b0111, x);
        _mm256_shrdv_epi64(x, next, _mm256_set1_epi64x(i64::from(s)))
    }
}

/// Shift by `d` in `-63..64`, left when positive.
#[inline(always)]
fn shift(x: __m256i, d: i32) -> __m256i {
    // SAFETY: see the module documentation.
    unsafe {
        // [0, x0, x1, x2] and [x1, x2, x3, 0]: each lane's neighbours.
        let prev = _mm256_maskz_permutex_epi64::<0b10_01_00_00>(0b1110, x);
        let next = _mm256_maskz_permutex_epi64::<0b11_11_10_01>(0b0111, x);
        let l = _mm256_set1_epi64x(i64::from(d.max(0)));
        let r = _mm256_set1_epi64x(i64::from((-d).max(0)));
        // One of the two counts is zero, which returns the lane unchanged, so
        // both run and the direction never branches.
        let left = _mm256_shldv_epi64(x, prev, l);
        let next_l = _mm256_shldv_epi64(next, x, l);
        _mm256_shrdv_epi64(left, next_l, r)
    }
}

impl Backend for Avx512 {
    type V = __m256i;
    #[inline(always)]
    fn load(k: &[u64; 4]) -> Self::V {
        // SAFETY: `k` is 32 readable bytes; the load is unaligned.
        unsafe { _mm256_loadu_si256(k.as_ptr().cast()) }
    }
    #[inline(always)]
    fn store(v: Self::V) -> [u64; 4] {
        let mut k = [0u64; 4];
        // SAFETY: `k` is 32 writable bytes; the store is unaligned.
        unsafe { _mm256_storeu_si256(k.as_mut_ptr().cast(), v) };
        k
    }
    #[inline(always)]
    fn xor_low(v: Self::V, x: u64) -> Self::V {
        // SAFETY: see the module documentation.
        unsafe { _mm256_xor_si256(v, _mm256_setr_epi64x(x as i64, 0, 0, 0)) }
    }
    #[inline(always)]
    fn below(n: u32) -> Self::V {
        below(n)
    }
    #[inline(always)]
    fn and(a: Self::V, b: Self::V) -> Self::V {
        // SAFETY: see the module documentation.
        unsafe { _mm256_and_si256(a, b) }
    }
    #[inline(always)]
    fn or(a: Self::V, b: Self::V) -> Self::V {
        // SAFETY: see the module documentation.
        unsafe { _mm256_or_si256(a, b) }
    }
    #[inline(always)]
    fn andnot(a: Self::V, b: Self::V) -> Self::V {
        // SAFETY: see the module documentation.
        unsafe { _mm256_andnot_si256(b, a) }
    }
    #[inline(always)]
    fn place(code: u64, off: u32) -> Self::V {
        place(code, off)
    }
    #[inline(always)]
    fn shl(v: Self::V, s: u32) -> Self::V {
        shl(v, s)
    }
    #[inline(always)]
    fn shr(v: Self::V, s: u32) -> Self::V {
        shr(v, s)
    }
    #[inline(always)]
    fn shift(v: Self::V, d: i32) -> Self::V {
        shift(v, d)
    }
}
