//! Cycle counts for the encoders, run by hand:
//!
//! ```text
//! cargo test --release -p yorkie-state --lib packed_sfen::measure \
//!     -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Every figure is the median of [`REPS`] timed runs of a loop over a sample
//! set, minus the median of the same loop with the operation under test left
//! out (reading the inputs and keeping the result alive stay in both), divided
//! by the sample count. `rdtsc` is fenced with `lfence` on both sides, so the
//! figures are TSC ticks.

use std::hint::black_box;
use std::time::{Duration, Instant};

use super::agreement::{PERFT_ROOTS, Rng, legal_moves, random_game};
use super::bits::{Backend, Native, Scalar};
use super::bitwise::sfen_pack_bitwise;
use super::incremental::Tracker;
use super::*;
use crate::move_::Move;
use crate::position::Undo;
use crate::text::test_text::parse_sfen_str as parse_sfen;

const REPS: usize = 21;
const PER_TYPE: usize = 4096;

/// The positions the engine's default bench searches.
const BENCH_ROOTS: [&str; 4] = [
    "lnsgkgsnl/1r7/p1ppp1bpp/1p3pp2/7P1/2P6/PP1PPPP1P/1B3S1R1/LNSGKG1NL b - 9",
    "l4S2l/4g1gs1/5p1p1/pr2N1pkp/4Gn3/PP3PPPP/2GPP4/1K7/L3r+s2L w BS2N5Pb 1",
    "6n1l/2+S1k4/2lp4p/1np1B2b1/3PP4/1N1S3rP/1P2+pPP+p1/1p1G5/3KG2r1 b GSN2L4Pgs2p 1",
    "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
];

pub(super) fn ticks() -> u64 {
    use core::arch::x86_64::{_mm_lfence, _rdtsc};
    #[allow(unused_unsafe)]
    // SAFETY: `lfence` and `rdtsc` exist on every x86-64 CPU and touch no
    // memory.
    unsafe {
        _mm_lfence();
        let t = _rdtsc();
        _mm_lfence();
        t
    }
}

fn median_ticks(mut f: impl FnMut()) -> u64 {
    f();
    let mut v: Vec<u64> = (0..REPS)
        .map(|_| {
            let t0 = ticks();
            f();
            ticks() - t0
        })
        .collect();
    v.sort_unstable();
    v[REPS / 2]
}

/// Ticks per item of `op` over `n` items, net of `base`.
pub(super) fn net(n: usize, op: impl FnMut(), base: impl FnMut()) -> f64 {
    let a = median_ticks(op) as f64;
    let b = median_ticks(base) as f64;
    (a - b) / n as f64
}

fn tsc_ghz() -> f64 {
    let t0 = Instant::now();
    let c0 = ticks();
    while t0.elapsed() < Duration::from_millis(300) {}
    (ticks() - c0) as f64 / t0.elapsed().as_nanos() as f64
}

/// Keeps `n` uniformly chosen items of a stream.
pub(super) struct Reservoir<T> {
    pub(super) items: Vec<T>,
    seen: usize,
    n: usize,
    rng: Rng,
}

impl<T> Reservoir<T> {
    pub(super) fn new(n: usize, seed: u64) -> Self {
        Self {
            items: Vec::with_capacity(n),
            seen: 0,
            n,
            rng: Rng::new(seed),
        }
    }

    pub(super) fn offer(&mut self, item: impl FnOnce() -> T) {
        self.seen += 1;
        if self.items.len() < self.n {
            self.items.push(item());
        } else {
            let i = self.rng.below(self.seen);
            if i < self.n {
                self.items[i] = item();
            }
        }
    }
}

/// A depth-first walk over every legal move to `depth`, at most `budget`
/// moves, calling `visit` with the position before each move and the move.
pub(super) fn perft_walk(
    pos: &mut Position,
    depth: u32,
    budget: &mut usize,
    visit: &mut impl FnMut(&Position, Move),
) {
    for m in legal_moves(pos) {
        if *budget == 0 {
            return;
        }
        *budget -= 1;
        visit(pos, m);
        if depth > 1 {
            let undo = pos.do_move(m);
            perft_walk(pos, depth - 1, budget, visit);
            pos.undo_move(m, undo);
        }
    }
}

/// The perft trees of the measurements: every legal move to depth 4 from the
/// start position and to depth 3 from each bench position, at most a million
/// moves each.
pub(super) fn perft_trees(visit: &mut impl FnMut(&Position, Move)) {
    let mut budget = 1_000_000;
    perft_walk(
        &mut parse_sfen(PERFT_ROOTS[0]).unwrap(),
        4,
        &mut budget,
        visit,
    );
    for root in BENCH_ROOTS {
        let mut budget = 1_000_000;
        perft_walk(&mut parse_sfen(root).unwrap(), 3, &mut budget, visit);
    }
}

/// `games` random legal games from the start position, at most 256 plies.
pub(super) fn games(n: usize) -> Vec<Vec<Move>> {
    let root = Position::startpos();
    let mut rng = Rng::new(7);
    (0..n).map(|_| random_game(&root, &mut rng, 256)).collect()
}

fn full_encoders(label: &str, set: &[Position]) {
    let n = set.len();
    let base = || {
        for p in black_box(set) {
            black_box(p);
        }
    };
    let new = net(
        n,
        || {
            for p in black_box(set) {
                black_box(sfen_pack(p));
            }
        },
        base,
    );
    let old = net(
        n,
        || {
            for p in black_box(set) {
                black_box(sfen_pack_bitwise(p).0);
            }
        },
        base,
    );
    println!("full | {label} | {n} | code by code {new:.1} | bit by bit {old:.1}");
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MoveType {
    Quiet,
    Promotion,
    Capture,
    Drop,
    KingMove,
    KingCapture,
}

const MOVE_TYPES: [MoveType; 6] = [
    MoveType::Quiet,
    MoveType::Promotion,
    MoveType::Capture,
    MoveType::Drop,
    MoveType::KingMove,
    MoveType::KingCapture,
];

fn move_type(pos: &Position, m: Move) -> MoveType {
    if m.is_drop() {
        return MoveType::Drop;
    }
    let capture = pos.board().get(m.to_sq()).is_some();
    let king = pos.board().get(m.from_sq()).unwrap().kind == PieceKind::King;
    match (king, capture) {
        (true, true) => MoveType::KingCapture,
        (true, false) => MoveType::KingMove,
        (false, true) => MoveType::Capture,
        (false, false) if m.is_promote() => MoveType::Promotion,
        (false, false) => MoveType::Quiet,
    }
}

/// One sample of a per-type set: the position before the move, the value for
/// it, and the move.
type Sample<B> = (Position, Tracker<B>, Move);

fn per_type<B: Backend>(samples: &[Sample<B>]) -> (f64, f64) {
    let n = samples.len();
    let base = || {
        for x in black_box(samples) {
            let t = x.1;
            black_box(t.words());
        }
    };
    let advance = net(
        n,
        || {
            for x in black_box(samples) {
                let mut t = x.1;
                t.advance(&x.0, x.2);
                black_box(t.words());
            }
        },
        base,
    );
    let locate = net(
        n,
        || {
            for x in black_box(samples) {
                let mut t = x.1;
                black_box(t.locate(&x.0, x.2));
                black_box(t.words());
            }
        },
        base,
    );
    (advance, locate)
}

#[derive(Clone, Copy)]
enum Event {
    Do(Move),
    Undo,
}

/// The perft trees as a do / undo event stream.
fn tree_events() -> (Vec<(Position, Vec<Event>)>, usize) {
    fn record(pos: &mut Position, depth: u32, budget: &mut usize, out: &mut Vec<Event>) {
        for m in legal_moves(pos) {
            if *budget == 0 {
                return;
            }
            *budget -= 1;
            out.push(Event::Do(m));
            if depth > 1 {
                let undo = pos.do_move(m);
                record(pos, depth - 1, budget, out);
                pos.undo_move(m, undo);
            } else {
                // A leaf is still made and unmade, as in the parent's loop.
            }
            out.push(Event::Undo);
        }
    }
    let mut trees = Vec::new();
    let mut moves = 0;
    let roots = [(PERFT_ROOTS[0], 4)]
        .into_iter()
        .chain(BENCH_ROOTS.iter().map(|&r| (r, 3)));
    for (root, depth) in roots {
        let mut pos = parse_sfen(root).unwrap();
        let mut events = Vec::new();
        let mut budget = 1_000_000;
        record(&mut pos, depth, &mut budget, &mut events);
        moves += 1_000_000 - budget;
        trees.push((pos, events));
    }
    (trees, moves)
}

/// Ticks per move of replaying the trees with the value carried along, net
/// of replaying them with the bare position.
fn perft_stream<B: Backend>(trees: &[(Position, Vec<Event>)], moves: usize, inverse: bool) -> f64 {
    let bare = || {
        for (root, events) in trees {
            let mut pos = root.clone();
            let mut stack = Vec::with_capacity(8);
            for &e in black_box(events) {
                match e {
                    Event::Do(m) => stack.push((m, pos.do_move(m))),
                    Event::Undo => {
                        let (m, undo) = stack.pop().unwrap();
                        pos.undo_move(m, undo);
                    }
                }
            }
            black_box(&pos);
        }
    };
    let carried = || {
        for (root, events) in trees {
            let mut pos = root.clone();
            let mut t = Tracker::<B>::new(&pos);
            let mut stack = Vec::with_capacity(8);
            for &e in black_box(events) {
                match e {
                    Event::Do(m) => {
                        let saved = t.advance(&pos, m);
                        stack.push((m, pos.do_move(m), saved));
                        black_box(t.words());
                    }
                    Event::Undo => {
                        let (m, undo, saved) = stack.pop().unwrap();
                        if inverse {
                            t.retreat(&pos, m, undo.captured());
                        } else {
                            t.restore(&pos, m, undo.captured(), saved);
                        }
                        pos.undo_move(m, undo);
                    }
                }
            }
            black_box(&pos);
            black_box(t.words());
        }
    };
    net(moves, carried, bare)
}

/// Ticks per move of following random games with the value, each update
/// waiting on the one before, net of the bare games.
fn game_chain<B: Backend>(games: &[Vec<Move>]) -> f64 {
    let moves: usize = games.iter().map(Vec::len).sum();
    let root = Position::startpos();
    let bare = || {
        for line in black_box(games) {
            let mut pos = root.clone();
            for &m in line {
                pos.do_move(m);
            }
            black_box(&pos);
        }
    };
    let carried = || {
        for line in black_box(games) {
            let mut pos = root.clone();
            let mut t = Tracker::<B>::new(&pos);
            for &m in line {
                t.advance(&pos, m);
                pos.do_move(m);
            }
            black_box(&pos);
            black_box(t.words());
        }
    };
    net(moves, carried, bare)
}

/// A game's last position, every move with what undoes it and the bytes before
/// it, and the value at the end.
type GameEnd<B> = (Position, Vec<(Move, Undo, [u64; 4])>, Tracker<B>);

/// Ticks per move of walking random games backwards from their last position,
/// by the inverse or by restoring saved bytes, net of the bare walk back.
fn game_back_chain<B: Backend>(games: &[Vec<Move>], inverse: bool) -> f64 {
    let moves: usize = games.iter().map(Vec::len).sum();
    let ends: Vec<GameEnd<B>> = games
        .iter()
        .map(|line| {
            let mut pos = Position::startpos();
            let mut t = Tracker::<B>::new(&pos);
            let mut stack = Vec::new();
            for &m in line {
                let saved = t.advance(&pos, m);
                stack.push((m, pos.do_move(m), saved));
            }
            (pos, stack, t)
        })
        .collect();
    let bare = || {
        for (end, stack, t) in black_box(&ends) {
            let mut pos = end.clone();
            for &(m, undo, _) in stack.iter().rev() {
                pos.undo_move(m, undo);
            }
            black_box(&pos);
            black_box(t.words());
        }
    };
    let carried = || {
        for (end, stack, t) in black_box(&ends) {
            let mut pos = end.clone();
            let mut t = *t;
            for &(m, undo, saved) in stack.iter().rev() {
                if inverse {
                    t.retreat(&pos, m, undo.captured());
                } else {
                    t.restore(&pos, m, undo.captured(), saved);
                }
                pos.undo_move(m, undo);
            }
            black_box(&pos);
            black_box(t.words());
        }
    };
    net(moves, carried, bare)
}

fn incremental<B: Backend>(
    label: &str,
    per_type_samples: &[(MoveType, Vec<(Position, Move)>)],
    trees: &[(Position, Vec<Event>)],
    tree_moves: usize,
    lines: &[Vec<Move>],
) {
    for (t, samples) in per_type_samples {
        let s: Vec<Sample<B>> = samples
            .iter()
            .map(|(p, m)| (p.clone(), Tracker::<B>::new(p), *m))
            .collect();
        let (advance, locate) = per_type(&s);
        println!(
            "type | {label} | {t:?} | {} | advance {advance:.1} | locate {locate:.1}",
            s.len()
        );
    }
    println!(
        "perft | {label} | {tree_moves} | advance + retreat {:.1} | advance + restore {:.1}",
        perft_stream::<B>(trees, tree_moves, true),
        perft_stream::<B>(trees, tree_moves, false),
    );
    let moves: usize = lines.iter().map(Vec::len).sum();
    println!(
        "chain | {label} | {moves} | advance {:.1} | retreat {:.1} | restore {:.1}",
        game_chain::<B>(lines),
        game_back_chain::<B>(lines, true),
        game_back_chain::<B>(lines, false),
    );
}

/// Every position of `n` random legal games from the start position, sampled
/// down to `keep`.
fn game_positions(n: usize, keep: usize) -> Vec<Position> {
    let mut chain = Reservoir::new(keep, 2);
    for line in &games(n) {
        let mut pos = Position::startpos();
        for &m in line {
            pos.do_move(m);
            chain.offer(|| pos.clone());
        }
    }
    chain.items
}

/// Ticks per pack and per unpack over the positions of random games.
#[test]
#[ignore = "a timing measurement, run by hand"]
fn pack_and_unpack() {
    println!("tsc {:.3} GHz", tsc_ghz());
    let all = game_positions(2000, 24_576);
    for (label, set) in [("all", &all[..]), ("first 512", &all[..512])] {
        pack_and_unpack_over(label, set);
    }
}

fn pack_and_unpack_over(label: &str, set: &[Position]) {
    let packed: Vec<PackedSfen> = set.iter().map(sfen_pack).collect();
    let n = set.len();
    for round in 0..5 {
        let pack = net(
            n,
            || {
                for p in black_box(set) {
                    black_box(sfen_pack(p));
                }
            },
            || {
                for p in black_box(set) {
                    black_box(p);
                }
            },
        );
        let unpack = net(
            n,
            || {
                for b in black_box(&packed) {
                    black_box(position_from_packed_sfen(b).ok());
                }
            },
            || {
                for b in black_box(&packed) {
                    black_box(b);
                }
            },
        );
        println!("{label} | round {round} | {n} | pack {pack:.1} | unpack {unpack:.1}");
    }
}

/// The positions and their bytes the instruction counts run over: 512 game
/// positions, few enough that a counting run stays short.
fn instruction_set() -> (Vec<Position>, Vec<PackedSfen>) {
    let set = game_positions(200, 512);
    let packed = set.iter().map(sfen_pack).collect();
    (set, packed)
}

/// The three loops below are for an instruction counter run over the test
/// binary (`valgrind --tool=cachegrind`, one test at a time): each goes over
/// [`instruction_set`] 100 times, so an operation's total less the base's,
/// divided by 51 200, is the instructions of one call.
#[test]
#[ignore = "an instruction-count measurement, run by hand"]
fn instructions_pack() {
    let (set, _) = instruction_set();
    for _ in 0..100 {
        for p in black_box(&set) {
            black_box(sfen_pack(p));
        }
    }
}

#[test]
#[ignore = "an instruction-count measurement, run by hand"]
fn instructions_unpack() {
    let (_, packed) = instruction_set();
    for _ in 0..100 {
        for b in black_box(&packed) {
            black_box(position_from_packed_sfen(b).ok());
        }
    }
}

#[test]
#[ignore = "an instruction-count measurement, run by hand"]
fn instructions_base() {
    let (set, packed) = instruction_set();
    for _ in 0..100 {
        for p in black_box(&set) {
            black_box(p);
        }
        for b in black_box(&packed) {
            black_box(b);
        }
    }
}

#[test]
#[ignore = "a timing measurement, run by hand"]
fn cycles() {
    println!("tsc {:.3} GHz", tsc_ghz());
    println!(
        "avx512 {}",
        cfg!(all(
            target_feature = "avx512f",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi2"
        ))
    );

    let mut by_type: Vec<(MoveType, Reservoir<(Position, Move)>)> = MOVE_TYPES
        .iter()
        .enumerate()
        .map(|(i, &t)| (t, Reservoir::new(PER_TYPE, 10 + i as u64)))
        .collect();
    let mut tree = Reservoir::new(24_576, 1);
    perft_trees(&mut |pos, m| {
        tree.offer(|| pos.clone());
        let t = move_type(pos, m);
        by_type[t as usize].1.offer(|| (pos.clone(), m));
    });
    let lines = games(2000);
    let mut chain = Reservoir::new(24_576, 2);
    for line in &lines {
        let mut pos = Position::startpos();
        for &m in line {
            pos.do_move(m);
            chain.offer(|| pos.clone());
        }
    }
    full_encoders("perft trees", &tree.items);
    full_encoders("random games", &chain.items);
    full_encoders("perft trees, first 512", &tree.items[..512]);

    let per_type_samples: Vec<(MoveType, Vec<(Position, Move)>)> =
        by_type.into_iter().map(|(t, r)| (t, r.items)).collect();
    let (trees, tree_moves) = tree_events();
    incremental::<Native>("native", &per_type_samples, &trees, tree_moves, &lines);
    if cfg!(all(
        target_feature = "avx512f",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi2"
    )) {
        incremental::<Scalar>("scalar", &per_type_samples, &trees, tree_moves, &lines);
    }
}
