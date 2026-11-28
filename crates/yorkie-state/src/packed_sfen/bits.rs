//! The 256-bit string operations the incremental update is written in, behind
//! one trait with a scalar and an AVX-512 implementation.
//!
//! Every update moves segments of the string by the length difference of the
//! codes below them, which is at most 8 bits either way. A shift that small is
//! a funnel shift of each word with its neighbour, so no update needs a
//! variable 256-bit shift.

/// The primitives on a 256-bit string held in some register form.
pub(crate) trait Backend {
    type V: Copy;
    fn load(k: &[u64; 4]) -> Self::V;
    fn store(v: Self::V) -> [u64; 4];
    /// XOR `x` into the low word.
    fn xor_low(v: Self::V, x: u64) -> Self::V;
    /// Bits `0..n` set, `n` in `0..=256`.
    fn below(n: u32) -> Self::V;
    fn and(a: Self::V, b: Self::V) -> Self::V;
    fn or(a: Self::V, b: Self::V) -> Self::V;
    /// `a & !b`.
    fn andnot(a: Self::V, b: Self::V) -> Self::V;
    /// `code` (at most 64 bits wide, and not crossing bit 256) placed at `off`.
    fn place(code: u64, off: u32) -> Self::V;
    /// Left shift by `s` in `0..64`.
    fn shl(v: Self::V, s: u32) -> Self::V;
    /// Right shift by `s` in `0..64`.
    fn shr(v: Self::V, s: u32) -> Self::V;
    /// Shift by `d` in `-63..64`, left when positive, without a branch on the
    /// sign.
    fn shift(v: Self::V, d: i32) -> Self::V;
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vl",
    target_feature = "avx512vbmi2",
    not(miri)
))]
mod avx512;
#[cfg(any(
    test,
    not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi2",
        not(miri)
    ))
))]
mod scalar;

#[cfg(test)]
pub(crate) use scalar::Scalar;

/// The backend the build's target features allow: AVX-512 with VBMI2 where the
/// build targets it, the scalar one otherwise.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vl",
    target_feature = "avx512vbmi2",
    not(miri)
))]
pub(crate) use avx512::Avx512 as Native;
#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vl",
    target_feature = "avx512vbmi2",
    not(miri)
)))]
pub(crate) use scalar::Scalar as Native;

#[cfg(test)]
mod tests {
    use super::*;

    fn bit(x: &[u64; 4], i: i32) -> bool {
        (0..256).contains(&i) && x[i as usize / 64] >> (i % 64) & 1 == 1
    }

    const X: [u64; 4] = [
        0x0123_4567_89ab_cdef,
        0xfedc_ba98_7654_3210,
        0x0f0f_f0f0_3c3c_c3c3,
        0x00ff_ff00_aaaa_5555,
    ];

    fn check<B: Backend>() {
        for d in -8..=8 {
            let got = B::store(B::shift(B::load(&X), d));
            for i in 0..256 {
                assert_eq!(bit(&got, i), bit(&X, i - d), "shift {d} bit {i}");
            }
            if d >= 0 {
                assert_eq!(B::store(B::shl(B::load(&X), d as u32)), got);
            } else {
                assert_eq!(B::store(B::shr(B::load(&X), (-d) as u32)), got);
            }
        }
        for n in 0..=256 {
            let m = B::store(B::below(n));
            for i in 0..256 {
                assert_eq!(bit(&m, i), i < n as i32, "below {n} bit {i}");
            }
        }
        for off in 0..=248 {
            let p = B::store(B::place(0xa5, off));
            for i in 0..256 {
                let want = (off as i32..off as i32 + 8).contains(&i)
                    && 0xa5u64 >> (i - off as i32) & 1 == 1;
                assert_eq!(bit(&p, i), want, "place at {off} bit {i}");
            }
        }
    }

    #[test]
    fn scalar_matches_bit_arithmetic() {
        check::<Scalar>();
    }

    #[test]
    fn native_matches_bit_arithmetic() {
        check::<Native>();
    }

    /// The vector backend is compiled exactly where the CPU running the tests
    /// has it, so it cannot drop out of the tests unnoticed.
    #[test]
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    fn avx512_is_compiled_where_the_cpu_has_it() {
        let cpu = std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vbmi2");
        let built = cfg!(all(
            target_feature = "avx512f",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi2"
        ));
        assert_eq!(built, cpu);
    }
}
