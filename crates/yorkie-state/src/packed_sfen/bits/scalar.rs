//! The string operations on four `u64` words.

use super::Backend;

/// Plain `u64` arithmetic.
pub(crate) enum Scalar {}

#[inline(always)]
fn below(n: u32) -> [u64; 4] {
    let mut r = [0; 4];
    for (i, w) in r.iter_mut().enumerate() {
        let s = n as i32 - 64 * i as i32;
        *w = if s >= 64 {
            !0
        } else if s <= 0 {
            0
        } else {
            (1u64 << s) - 1
        };
    }
    r
}

#[inline(always)]
fn shl(x: [u64; 4], s: u32) -> [u64; 4] {
    // `(w >> 1) >> (63 - s)` is `w >> (64 - s)` without the undefined shift
    // by 64 when `s` is zero.
    let c = 63 - s;
    [
        x[0] << s,
        x[1] << s | (x[0] >> 1) >> c,
        x[2] << s | (x[1] >> 1) >> c,
        x[3] << s | (x[2] >> 1) >> c,
    ]
}

#[inline(always)]
fn shr(x: [u64; 4], s: u32) -> [u64; 4] {
    let c = 63 - s;
    [
        x[0] >> s | (x[1] << 1) << c,
        x[1] >> s | (x[2] << 1) << c,
        x[2] >> s | (x[3] << 1) << c,
        x[3] >> s,
    ]
}

impl Backend for Scalar {
    type V = [u64; 4];
    #[inline(always)]
    fn load(k: &[u64; 4]) -> Self::V {
        *k
    }
    #[inline(always)]
    fn store(v: Self::V) -> [u64; 4] {
        v
    }
    #[inline(always)]
    fn xor_low(mut v: Self::V, x: u64) -> Self::V {
        v[0] ^= x;
        v
    }
    #[inline(always)]
    fn below(n: u32) -> Self::V {
        below(n)
    }
    #[inline(always)]
    fn and(a: Self::V, b: Self::V) -> Self::V {
        [a[0] & b[0], a[1] & b[1], a[2] & b[2], a[3] & b[3]]
    }
    #[inline(always)]
    fn or(a: Self::V, b: Self::V) -> Self::V {
        [a[0] | b[0], a[1] | b[1], a[2] | b[2], a[3] | b[3]]
    }
    #[inline(always)]
    fn andnot(a: Self::V, b: Self::V) -> Self::V {
        [a[0] & !b[0], a[1] & !b[1], a[2] & !b[2], a[3] & !b[3]]
    }
    #[inline(always)]
    fn place(code: u64, off: u32) -> Self::V {
        let w = off >> 6;
        let b = off & 63;
        let lo = code << b;
        let hi = (code >> 1) >> (63 - b);
        let mut r = [0; 4];
        for (i, x) in r.iter_mut().enumerate() {
            let i = i as u32;
            *x = if i == w { lo } else { 0 } | if i == w + 1 { hi } else { 0 };
        }
        r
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
        // One of the two shifts is by zero, which keeps the direction out of
        // the branch predictor.
        shr(shl(v, d.max(0) as u32), (-d).max(0) as u32)
    }
}
