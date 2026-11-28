//! The incremental value against the full encoder after every move, forwards,
//! backwards by the inverse, and backwards by restoring the saved bytes.

use super::super::bits::{Backend, Native, Scalar};
use super::super::incremental::Tracker;
use super::*;

/// The value after every step of a walk: the packed bytes of the position, and
/// the same length sets a fresh value would have.
#[track_caller]
fn assert_follows<B: Backend>(t: &Tracker<B>, pos: &Position) {
    let fresh = Tracker::<B>::new(pos).expect("a position the value covers");
    assert_eq!(t.words(), pack_words(pos).0, "{}", sfen_string(pos));
    assert_eq!(t.packed(), sfen_pack(pos), "{}", sfen_string(pos));
    assert_eq!(*t, fresh, "{}", sfen_string(pos));
}

/// Advance, check, walk on, then take the move back both ways and check that
/// each lands on the value before the move.
fn walk<B: Backend>(pos: &mut Position, t: &mut Tracker<B>, depth: u32) {
    if depth == 0 {
        return;
    }
    for m in legal_moves(pos) {
        let before = *t;
        let saved = t.advance(pos, m);
        assert_eq!(saved, before.words());
        let undo = pos.do_move(m);
        assert_follows(t, pos);
        walk(pos, t, depth - 1);

        let mut restored = *t;
        restored.restore(pos, m, undo.captured(), saved);
        assert_eq!(restored, before);
        t.retreat(pos, m, undo.captured());
        assert_eq!(*t, before, "retreat over {m:?} in {}", sfen_string(pos));
        pos.undo_move(m, undo);
    }
}

fn perft_trees<B: Backend>() {
    let depth = if cfg!(miri) { 1 } else { 2 };
    for root in PERFT_ROOTS.iter().chain(&HANDICAP_ROOTS) {
        let mut pos = parse_sfen(root).unwrap();
        let mut t = Tracker::<B>::new(&pos).unwrap();
        assert_follows(&t, &pos);
        walk(&mut pos, &mut t, depth);
    }
}

/// Forwards through the whole line, then backwards through it by the inverse
/// alone: no value is saved on the way.
fn line_both_ways<B: Backend>(root: &Position, line: &[Move]) {
    let mut pos = root.clone();
    let mut t = Tracker::<B>::new(&pos).unwrap();
    let mut undos = Vec::new();
    for &m in line {
        t.advance(&pos, m);
        undos.push(pos.do_move(m));
        assert_follows(&t, &pos);
    }
    for (&m, undo) in line.iter().zip(undos).rev() {
        t.retreat(&pos, m, undo.captured());
        pos.undo_move(m, undo);
        assert_follows(&t, &pos);
    }
    assert_eq!(t, Tracker::new(root).unwrap());
}

fn fixture_lines<B: Backend>() {
    for (root, line) in fixture_games() {
        line_both_ways::<B>(&root, &line);
    }
}

fn random_lines<B: Backend>() {
    let (games, plies) = if cfg!(miri) { (1, 16) } else { (100, 256) };
    let mut rng = Rng::new(3);
    for root in PERFT_ROOTS.iter().chain(&HANDICAP_ROOTS) {
        let root = parse_sfen(root).unwrap();
        for _ in 0..games {
            let line = random_game(&root, &mut rng, plies);
            line_both_ways::<B>(&root, &line);
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)] // the vector backend is the scalar one under miri
fn scalar_follows_perft_trees() {
    perft_trees::<Scalar>();
}

#[test]
fn native_follows_perft_trees() {
    perft_trees::<Native>();
}

#[test]
#[cfg_attr(miri, ignore)] // the vector backend is the scalar one under miri
fn scalar_follows_fixture_games_both_ways() {
    fixture_lines::<Scalar>();
}

#[test]
fn native_follows_fixture_games_both_ways() {
    fixture_lines::<Native>();
}

#[test]
#[cfg_attr(miri, ignore)] // the vector backend is the scalar one under miri
fn scalar_follows_random_games_both_ways() {
    random_lines::<Scalar>();
}

#[test]
fn native_follows_random_games_both_ways() {
    random_lines::<Native>();
}

#[test]
fn public_value_follows_a_null_move() {
    let mut pos = parse_sfen(PERFT_ROOTS[3]).unwrap();
    let mut t = IncrementalPackedSfen::new(&pos).unwrap();
    pos.do_null_move();
    t.pass();
    assert_eq!(t.packed(), sfen_pack(&pos));
    pos.undo_null_move();
    t.pass();
    assert_eq!(t.packed(), sfen_pack(&pos));
}

#[test]
fn public_value_follows_a_game_and_restores() {
    let root = parse_sfen(PERFT_ROOTS[0]).unwrap();
    let plies = if cfg!(miri) { 12 } else { 120 };
    let line = random_game(&root, &mut Rng::new(4), plies);
    let mut pos = root.clone();
    let mut t = IncrementalPackedSfen::new(&pos).unwrap();
    let mut stack = Vec::new();
    for &m in &line {
        let saved = t.advance(&pos, m);
        stack.push((saved, pos.do_move(m)));
        assert_eq!(t.packed(), sfen_pack(&pos));
    }
    for (&m, (saved, undo)) in line.iter().zip(stack).rev() {
        t.restore(&pos, m, undo.captured(), &saved);
        pos.undo_move(m, undo);
        assert_eq!(t.packed(), sfen_pack(&pos));
        assert_eq!(t.packed(), saved);
    }
    assert_eq!(t, IncrementalPackedSfen::new(&root).unwrap());
}

#[test]
fn covers_handicaps_and_turns_away_what_it_cannot_follow() {
    for sfen in HANDICAP_ROOTS {
        assert!(IncrementalPackedSfen::new(&parse_sfen(sfen).unwrap()).is_some());
    }
    let start = Position::startpos();
    let black_king = start.king_square(Color::Black).unwrap();

    let mut kingless = start.clone();
    kingless.board_mut().set(black_king, None);
    assert!(IncrementalPackedSfen::new(&kingless).is_none());

    let mut two_kings = start.clone();
    two_kings.board_mut().set(
        Square::from_index(40).unwrap(),
        Some(Piece::new(PieceKind::King, Color::Black)),
    );
    assert!(IncrementalPackedSfen::new(&two_kings).is_none());

    let mut nineteen_pawns = start.clone();
    nineteen_pawns
        .hand_mut(Color::Black)
        .increment(PieceKind::Pawn);
    assert!(IncrementalPackedSfen::new(&nineteen_pawns).is_none());

    let mut rng = Rng::new(5);
    for _ in 0..if cfg!(miri) { 20 } else { 5_000 } {
        let pos = random_board(&mut rng);
        if let Some(t) = IncrementalPackedSfen::new(&pos) {
            assert_eq!(t.packed(), sfen_pack_bitwise(&pos).0);
        }
    }
}
