//! Layer-stack forward pass, bucket selection, and the public `evaluate` entry
//! point.
//!
//! Ported from `Network::Propagate` and `ComputeScore` /
//! `stack_index_for_nnue`. The accumulator lives in [`crate::transformer`], the
//! kernels in [`crate::simd`].
//!
//! The prose here follows the reference's naming: the **FT layer** is the
//! feature transformer, and **L1 / L2 / L3** are the dense layers after it.
//! The FT layer is never called "L1". In the identifiers below, L1 is `fc_0`,
//! L2 is `fc_1` and L3 is `fc_2`.
//!
//! L1 is a sparse-input affine with 16 outputs: an AVX-512 VNNI build adds in
//! only the 4-byte input groups the output transform wrote a nonzero byte into,
//! and the scalar flow skips the all-zero groups as it goes. The first 15
//! outputs feed two activations whose results concatenate into L2's input; the
//! 16th is raw, pre-ReLU, and is added to L3's single output as a shortcut
//! term. The network output is then divided by the compiled-in [`FV_SCALE`].
//!
//! The three layers' weights are stored input-group-major (see
//! `grouped_weight_at` in the layout definition), the order the sparse L1
//! reads.

use std::mem::MaybeUninit;

use yorkie_state::{Color, Position, Square};

use crate::features::king_square;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
))]
use crate::simd::avx512_post_ft::NonzeroGroups;
use crate::simd::post_ft_kernel;
use crate::transformer::{Accumulator, FT_OUTPUT_DIMS};
use crate::types::{
    FC_0_INPUT_DIMS, FC_0_OUTPUT_DIMS, FC_1_OUTPUT_DIMS, FC_1_PADDED_INPUT_DIMS, FC_2_OUTPUT_DIMS,
    FC_2_PADDED_INPUT_DIMS, HIDDEN1_DIMS, LAYER_STACKS, NetStack, NetworkParams,
};

/// The fixed-point scale applied to the network output to produce the final
/// score — the reference's mutable global `NNUE::FV_SCALE`, compiled in from
/// the `fv_scale` config key. There is no setter: the engine carries no runtime
/// configuration.
pub const FV_SCALE: i32 = crate::config::FV_SCALE as i32;

// The build script range-checks `fv_scale`; this restates the one bound the
// division depends on, in a `const` context.
const _: () = assert!(FV_SCALE >= 1, "FV_SCALE must be at least 1");

/// `k*ToIndex` tables from `stack_index_for_nnue`: the own-king rank contributes
/// the coarse third `{0,3,6}`, the enemy-king rank the fine third `{0,1,2}`.
const F_RANK_TO_INDEX: [usize; 9] = [0, 0, 0, 3, 3, 3, 6, 6, 6];
const E_RANK_TO_INDEX: [usize; 9] = [0, 0, 0, 1, 1, 1, 2, 2, 2];

/// Select the layer-stack index for `pos` (`stack_index_for_nnue`). The
/// own-king rank is taken in the side-to-move's forward frame and the
/// enemy-king rank in the opposite one.
///
/// # Panics
/// Panics if either king is missing.
pub fn layer_stack_index(pos: &Position) -> usize {
    let stm = pos.side_to_move();
    let f_king = king_square(pos, stm);
    let e_king = king_square(pos, stm.flip());

    // White flips its ranks, so both colours reason in an own-side-forward
    // frame.
    let flip = |sq: Square| (Square::RANKS - 1 - sq.rank()) as usize;
    let f_rank = match stm {
        Color::Black => f_king.rank() as usize,
        Color::White => flip(f_king),
    };
    let e_rank = match stm {
        Color::Black => flip(e_king),
        Color::White => e_king.rank() as usize,
    };

    (F_RANK_TO_INDEX[f_rank] + E_RANK_TO_INDEX[e_rank]).min(LAYER_STACKS - 1)
}

/// Static NNUE evaluation of `pos` from the side-to-move perspective, positive
/// meaning that side is better. Rebuilds both accumulator halves from scratch
/// (`Eval::evaluate`).
///
/// The network is passed explicitly: there is no global registry, and the
/// Evaluation layer never reaches up to Protocol for the loaded parameters.
///
/// # Panics
/// Panics if `pos` is missing either king.
pub fn evaluate<N: NetworkParams>(net: N, pos: &Position) -> i32 {
    let mut acc = Accumulator::new();
    acc.refresh(net, pos);
    evaluate_with(net, &acc, pos)
}

/// [`evaluate`] consuming an already-computed accumulator instead of
/// refreshing. `acc` must be the accumulator for `pos`, both perspectives
/// current; `pos` still supplies the side to move and the king ranks.
///
/// # Panics
/// Panics if `pos` is missing either king.
pub fn evaluate_with<N: NetworkParams>(net: N, acc: &Accumulator, pos: &Position) -> i32 {
    let bucket = layer_stack_index(pos);
    let score = forward(acc, pos.side_to_move(), net.stack(bucket));
    // The one site that consumes `FV_SCALE`.
    score / FV_SCALE
}

// A build with AVX-512 VNNI runs the whole chain through one fused kernel, its
// `fc_0` over the nonzero input groups the output transform lists; otherwise
// the unfused per-layer flow below runs. The two are byte-for-byte equivalent.
std::cfg_select! {
    all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vnni"
    ) => {
        /// The output transform of `acc` and the layer-stack forward pass over
        /// it, returning the raw network output before [`FV_SCALE`].
        fn forward(acc: &Accumulator, stm: Color, stack: NetStack) -> i32 {
            let mut buf = [MaybeUninit::<u8>::uninit(); FT_OUTPUT_DIMS];
            let mut nonzero = NonzeroGroups::new();
            let transformed = acc.output_transform_nonzero(stm, &mut buf, &mut nonzero);
            fused_flow(transformed, &nonzero, stack)
        }

        /// The fused chain over `transformed`, whose nonzero groups `nonzero`
        /// lists.
        fn fused_flow(
            transformed: &[u8; FC_0_INPUT_DIMS],
            nonzero: &NonzeroGroups,
            stack: NetStack,
        ) -> i32 {
            // SAFETY: this arm is compiled only into a build enabling exactly
            // the features `fused_fc_chain`'s `#[target_feature]` names, and
            // such a build is `-C target-cpu=native`, so it only ever runs on a
            // host providing them.
            unsafe { crate::simd::avx512_post_ft::fused_fc_chain(transformed, nonzero, stack) }
        }
    }
    _ => {
        /// The output transform of `acc` and the layer-stack forward pass over
        /// it, returning the raw network output before [`FV_SCALE`].
        fn forward(acc: &Accumulator, stm: Color, stack: NetStack) -> i32 {
            let mut buf = [MaybeUninit::<u8>::uninit(); FT_OUTPUT_DIMS];
            per_layer_flow_unfused(acc.output_transform(stm, &mut buf), stack)
        }
    }
}

/// The unfused layer-stack forward pass. Compiled unconditionally so the tests
/// can hold it against the fused chain, which is why a VNNI build needs the
/// `allow(dead_code)`.
#[allow(dead_code)]
fn per_layer_flow_unfused(transformed: &[u8; FC_0_INPUT_DIMS], stack: NetStack) -> i32 {
    let mut fc_0_out = [0i32; FC_0_OUTPUT_DIMS];
    post_ft_kernel::affine_grouped(
        &mut fc_0_out,
        stack.fc_0_biases(),
        stack.fc_0_weights(),
        transformed,
    );

    // `fc_0_out[HIDDEN1_DIMS]` is reserved for the post-`fc_2` shortcut.
    // `fc_1`'s input is `[SqrClippedReLU(15) | 0 | ClippedReLU(15) | 0]`, each
    // activation in the lane of the `fc_0` output it comes from.
    let mut fc_1_in = [0u8; FC_1_PADDED_INPUT_DIMS];
    let (sqr, plain) = fc_1_in.split_at_mut(FC_0_OUTPUT_DIMS);
    post_ft_kernel::sqr_clipped_relu(&fc_0_out[..HIDDEN1_DIMS], &mut sqr[..HIDDEN1_DIMS]);
    post_ft_kernel::clipped_relu(&fc_0_out[..HIDDEN1_DIMS], &mut plain[..HIDDEN1_DIMS]);

    let mut fc_1_out = [0i32; FC_1_OUTPUT_DIMS];
    post_ft_kernel::affine_grouped(
        &mut fc_1_out,
        stack.fc_1_biases(),
        stack.fc_1_weights(),
        &fc_1_in,
    );

    let mut ac_1 = [0u8; FC_2_PADDED_INPUT_DIMS];
    post_ft_kernel::clipped_relu(&fc_1_out, &mut ac_1);

    let mut fc_2_out = [0i32; FC_2_OUTPUT_DIMS];
    post_ft_kernel::affine_grouped(
        &mut fc_2_out,
        stack.fc_2_biases(),
        stack.fc_2_weights(),
        &ac_1,
    );

    // The shortcut term is raw, pre-ReLU, and can be negative.
    fc_2_out[0].wrapping_add(fc_0_out[HIDDEN1_DIMS])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text_str::parse_sfen;
    use crate::types::OwnedNetwork;

    /// The forward pass this build selects, over a buffer the test made up
    /// rather than one an output transform wrote.
    fn per_layer_flow(transformed: &[u8; FC_0_INPUT_DIMS], stack: NetStack) -> i32 {
        std::cfg_select! {
            all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vnni"
            ) => {
                fused_flow(transformed, &NonzeroGroups::scan(transformed), stack)
            }
            _ => {
                per_layer_flow_unfused(transformed, stack)
            }
        }
    }

    // Ignored under Miri in a VNNI build, as are the three tests after it:
    // Miri does not implement the AVX-512 narrowing and compress instructions
    // the fused chain and its output transform are made of (`vpmovsdb`,
    // `vpcompressd`), so a VNNI build's forward pass cannot run there. The
    // same tests run the scalar flow under Miri in a build without VNNI.
    #[cfg_attr(all(miri, target_feature = "avx512vnni"), ignore)]
    #[test]
    fn zero_network_evaluates_to_zero() {
        // `per_layer_flow` ignores the feature transformer.
        let owned = OwnedNetwork::zeroed();
        let transformed = [0u8; FC_0_INPUT_DIMS];
        assert_eq!(per_layer_flow(&transformed, owned.network().stack(0)), 0);
    }

    #[cfg_attr(all(miri, target_feature = "avx512vnni"), ignore)]
    #[test]
    fn forward_wires_shortcut_and_chain() {
        // The reference's `classic_chain_with_ewm_and_shortcut` wiring:
        // transformed[0]=39 drives fc_0_out[0]=50+3*39=167 and the shortcut
        // fc_0_out[15]=100+4*39=256. ac_0[0]=167>>6=2, ac_sqr_0 all 0.
        // fc_1_in[15]=2 -> fc_1_out[0]=30+7*2=44; ac_1[0]=44>>6=0.
        // fc_2_out[0]=1000+256=1256.
        let mut b = OwnedNetwork::zeroed();
        b.fc_0_biases_mut(0)[0] = 50;
        b.set_fc_0_weight(0, 0, 0, 3);
        b.fc_0_biases_mut(0)[HIDDEN1_DIMS] = 100;
        b.set_fc_0_weight(0, HIDDEN1_DIMS, 0, 4);
        b.fc_1_biases_mut(0)[0] = 30;
        b.set_fc_1_weight(0, 0, 15, 7);
        b.fc_2_biases_mut(0)[0] = 1_000;
        let stack = b.network().stack(0);

        let mut transformed = [0u8; FC_0_INPUT_DIMS];
        transformed[0] = 39;

        assert_eq!(per_layer_flow(&transformed, stack), 1_256);
        // The whole-pipeline division by the configured `FV_SCALE`.
        assert_eq!(per_layer_flow(&transformed, stack) / FV_SCALE, 78);
    }

    #[cfg_attr(all(miri, target_feature = "avx512vnni"), ignore)]
    #[test]
    fn selected_forward_path_matches_the_unfused_reference() {
        // On a VNNI build this pits the fused chain against the unfused one; on
        // any other build the two are the same code, and the check merely keeps
        // the unfused form exercised.
        let mut b = OwnedNetwork::zeroed();
        for (i, w) in b.fc_0_weights_mut(0).iter_mut().enumerate() {
            *w = ((i as i32 * 7) % 61 - 30) as i8;
        }
        for (i, bias) in b.fc_0_biases_mut(0).iter_mut().enumerate() {
            *bias = (i as i32 * 37) % 4_001 - 2_000;
        }
        for (i, w) in b.fc_1_weights_mut(0).iter_mut().enumerate() {
            *w = ((i as i32 * 11) % 53 - 26) as i8;
        }
        for (i, bias) in b.fc_1_biases_mut(0).iter_mut().enumerate() {
            *bias = (i as i32 * 101) % 3_001 - 1_500;
        }
        for (i, w) in b.fc_2_weights_mut(0).iter_mut().enumerate() {
            *w = ((i as i32 * 13) % 47 - 23) as i8;
        }
        for (i, bias) in b.fc_2_biases_mut(0).iter_mut().enumerate() {
            *bias = (i as i32 * 211) % 2_001 - 1_000;
        }
        let stack = b.network().stack(0);

        for seed in [0u32, 1, 97] {
            let mut transformed = [0u8; FC_0_INPUT_DIMS];
            for (i, slot) in transformed.iter_mut().enumerate() {
                *slot = ((i as u32).wrapping_mul(11).wrapping_add(seed) % 256) as u8;
            }
            assert_eq!(
                per_layer_flow(&transformed, stack),
                per_layer_flow_unfused(&transformed, stack),
                "selected path disagrees with the unfused reference (seed {seed})",
            );
        }
    }

    #[cfg_attr(all(miri, target_feature = "avx512vnni"), ignore)]
    #[test]
    fn evaluate_zero_network_is_zero_for_both_sides() {
        // Zeroed FT weights, so the refresh's feature-column indexing stays in
        // bounds; the sparse positions below touch few pages.
        let owned = OwnedNetwork::zeroed();
        for sfen in ["8K/9/9/9/9/9/9/9/8k b - 1", "8K/9/9/9/9/9/9/9/8k w - 1"] {
            let pos = parse_sfen(sfen).unwrap();
            assert_eq!(evaluate(owned.network(), &pos), 0, "sfen `{sfen}`");
        }
    }

    /// An SFEN-parsing form of the bucket index, sharing no code with
    /// [`layer_stack_index`].
    fn oracle_bucket(sfen: &str) -> usize {
        let mut parts = sfen.split_whitespace();
        let board = parts.next().unwrap();
        let stm = parts.next().unwrap();

        let mut bk = None;
        let mut wk = None;
        for (rank_idx, rank_str) in board.split('/').enumerate() {
            let mut chars = rank_str.chars().peekable();
            while let Some(c) = chars.next() {
                match c {
                    '1'..='9' => {}
                    '+' => {
                        let _ = chars.next();
                    }
                    'K' => bk = Some(rank_idx),
                    'k' => wk = Some(rank_idx),
                    _ => {}
                }
            }
        }
        let bk = bk.unwrap();
        let wk = wk.unwrap();
        let (f_rank, e_rank) = match stm {
            "b" => (bk, 8 - wk),
            "w" => (8 - wk, bk),
            _ => unreachable!(),
        };
        (F_RANK_TO_INDEX[f_rank] + E_RANK_TO_INDEX[e_rank]).min(LAYER_STACKS - 1)
    }

    const BUCKET_FIXTURES: &[(usize, &str)] = &[
        (0, "8K/9/9/9/9/9/9/9/8k b - 1"),
        (1, "8K/9/9/9/9/8k/9/9/9 b - 1"),
        (2, "8K/9/k8/9/9/9/9/9/9 b - 1"),
        (3, "9/9/9/8K/9/9/9/9/8k b - 1"),
        (4, "9/9/9/8K/9/8k/9/9/9 b - 1"),
        (5, "9/9/k8/8K/9/9/9/9/9 b - 1"),
        (6, "9/9/9/9/9/9/8K/9/8k b - 1"),
        (7, "9/9/9/9/9/k8/8K/9/9 b - 1"),
        (8, "9/9/8k/9/9/9/8K/9/9 b - 1"),
    ];

    #[test]
    fn layer_stack_index_matches_oracle_on_each_bucket() {
        for (expected, sfen) in BUCKET_FIXTURES {
            let oracle = oracle_bucket(sfen);
            assert_eq!(oracle, *expected, "oracle disagrees on `{sfen}`");
            let pos = parse_sfen(sfen).unwrap();
            assert_eq!(
                layer_stack_index(&pos),
                *expected,
                "layer_stack_index mismatch on `{sfen}`"
            );
        }
    }

    #[test]
    fn layer_stack_index_white_to_move_mirrors_ranks() {
        let sfen = "8k/9/9/9/9/9/9/9/8K w - 1";
        assert_eq!(oracle_bucket(sfen), 8);
        assert_eq!(layer_stack_index(&parse_sfen(sfen).unwrap()), 8);
    }

    #[test]
    fn layer_stack_index_startpos_is_eight() {
        let startpos = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";
        assert_eq!(oracle_bucket(startpos), 8);
        assert_eq!(layer_stack_index(&parse_sfen(startpos).unwrap()), 8);
    }

    #[test]
    fn layer_stack_index_is_always_in_range() {
        for (_, sfen) in BUCKET_FIXTURES {
            let got = layer_stack_index(&parse_sfen(sfen).unwrap());
            assert!(got < LAYER_STACKS);
        }
    }
}
