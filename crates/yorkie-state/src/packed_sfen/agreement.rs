//! The word-at-a-time encoder against the bit-by-bit one, on every position
//! set the tests can reach: perft trees, fixture games, starts with pieces in
//! hand, random legal games, and random boards of one king a side and one set
//! of pieces, placed with no regard for legality. Every position holds the
//! whole set on the board or in a hand, as every position of an even game
//! does: a root that leaves pieces out gets them in a hand from
//! [`whole_set`].

mod incremental;

use super::bitwise::sfen_pack_bitwise;
use super::*;
use crate::move_::Move;
use crate::text::test_text::{parse_sfen_str as parse_sfen, sfen_string};

/// Deterministic xorshift64*, so a failure replays.
pub(super) struct Rng(u64);

impl Rng {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    pub(super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    pub(super) fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// The roots of the perft fixtures, each taken through [`whole_set`].
pub(super) const PERFT_ROOTS: [&str; 6] = [
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
    "4k4/9/4r4/9/9/9/4K3B/9/9 b RG2gs2n3p 1",
    "k8/1P7/G8/1N2P4/9/9/9/9/8K b 2PG2pg 1",
    "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
    "4k4/3P3+PL/2N2PR2/1L2BNS2/4N4/9/9/9/4K4 b - 1",
    "9/4k4/9/9/9/9/9/4K4/9 b 9P9p 1",
];

/// Starts with pieces in hand: the initial position with some of White's
/// pieces taken off the board and held by Black.
pub(super) const IN_HAND_ROOTS: [&str; 4] = [
    "lnsgkgsn1/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w L 1",
    "lnsgkgsnl/7b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w R 1",
    "1nsgkgsn1/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w RB2L 1",
    "4k4/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w RB2G2S2N2L 1",
];

/// How many of each kind but the king one set holds, indexed by
/// [`PieceKind::index`].
const SET: [i32; 7] = [18, 4, 4, 4, 4, 2, 2];

/// The position `sfen` spells, with every piece it leaves out of the set put
/// in the hand of the side not to move: its board as a position of an even
/// game.
pub(super) fn whole_set(sfen: &str) -> Position {
    let mut pos = parse_sfen(sfen).unwrap();
    let mut left = SET;
    for piece in pos.board().squares().iter().flatten() {
        if piece.kind != PieceKind::King {
            left[piece.kind.index()] -= 1;
        }
    }
    for color in [Color::Black, Color::White] {
        for kind in HAND_ORDER {
            left[kind.index()] -= i32::from(pos.hand(color).count(kind));
        }
    }
    let defender = pos.side_to_move().flip();
    for kind in HAND_ORDER {
        for _ in 0..left[kind.index()] {
            pos.hand_mut(defender).increment(kind);
        }
    }
    pos.refresh_keys();
    pos
}

/// The search fixtures: each a root, the moves played from it, and the
/// principal variation the search recorded after them.
const SEARCH_FIXTURES: [&str; 26] = [
    include_str!("../../../../tests/fixtures/search/check-evasion.json"),
    include_str!("../../../../tests/fixtures/search/drop-heavy.json"),
    include_str!("../../../../tests/fixtures/search/mid-game-tactical.json"),
    include_str!("../../../../tests/fixtures/search/promotion-zone-edges.json"),
    include_str!("../../../../tests/fixtures/search/sennichite.json"),
    include_str!("../../../../tests/fixtures/search/startpos.json"),
    include_str!("../../../../tests/fixtures/search-depth1/check-evasion.json"),
    include_str!("../../../../tests/fixtures/search-depth1/drop-heavy.json"),
    include_str!("../../../../tests/fixtures/search-depth1/mid-game-tactical.json"),
    include_str!("../../../../tests/fixtures/search-depth1/promotion-zone-edges.json"),
    include_str!("../../../../tests/fixtures/search-depth1/sennichite.json"),
    include_str!("../../../../tests/fixtures/search-depth1/startpos.json"),
    include_str!("../../../../tests/fixtures/search-depth2/startpos-7g7f.json"),
    include_str!("../../../../tests/fixtures/search-depth5/check-evasion.json"),
    include_str!("../../../../tests/fixtures/search-depth5/drop-heavy.json"),
    include_str!("../../../../tests/fixtures/search-depth5/mid-game-tactical.json"),
    include_str!("../../../../tests/fixtures/search-depth5/promotion-zone-edges.json"),
    include_str!("../../../../tests/fixtures/search-depth5/sennichite.json"),
    include_str!("../../../../tests/fixtures/search-depth5/startpos.json"),
    include_str!("../../../../tests/fixtures/search-depth8/check-evasion.json"),
    include_str!("../../../../tests/fixtures/search-depth8/drop-heavy.json"),
    include_str!("../../../../tests/fixtures/search-depth8/mid-game-tactical.json"),
    include_str!("../../../../tests/fixtures/search-depth8/promotion-zone-edges.json"),
    include_str!("../../../../tests/fixtures/search-depth8/sennichite.json"),
    include_str!("../../../../tests/fixtures/search-depth8/startpos.json"),
    include_str!("../../../../tests/fixtures/search-depth16/startpos.json"),
];

/// The fixture games: every search fixture's root followed by its moves and
/// then its principal variation, as the root and the moves. Under miri, the
/// first six alone, one game from each position the fixtures are named for,
/// each to at most its sixth move: the deeper searches from the same
/// positions play more moves of the same kinds, and the one longer game, the
/// sennichite one, walks both kings back and forth.
pub(super) fn fixture_games() -> Vec<(Position, Vec<Move>)> {
    let (fixtures, plies) = if cfg!(miri) {
        (&SEARCH_FIXTURES[..6], 6)
    } else {
        (&SEARCH_FIXTURES[..], usize::MAX)
    };
    fixtures
        .iter()
        .map(|text| {
            let json: serde_json::Value = serde_json::from_str(text).unwrap();
            let root = whole_set(json["sfen"].as_str().unwrap());
            let mut pos = root.clone();
            let mut line = Vec::new();
            let empty = Vec::new();
            let played = json["moves"].as_array().unwrap_or(&empty);
            for usi in played
                .iter()
                .chain(json["pv"].as_array().unwrap())
                .take(plies)
            {
                let m =
                    crate::move_::parse_usi_move(usi.as_str().unwrap().as_bytes(), &pos).unwrap();
                pos.do_move(m);
                line.push(m);
            }
            (root, line)
        })
        .collect()
}

pub(super) fn legal_moves(pos: &Position) -> Vec<Move> {
    let mut out = Vec::with_capacity(128);
    pos.generate_legal_all(&mut out);
    out
}

/// What the encoders branch on in a move: whether it is a drop, whether the
/// king moves, the side moving, whether it promotes, whether it captures and
/// then whether the captured piece is promoted, and whether it moves towards
/// the lower square index.
pub(super) type MoveKind = (bool, bool, Color, bool, Option<bool>, bool);

/// The legal moves a perft walk takes from `pos`: every one natively, and
/// under miri each move of a kind not in `kinds` yet, which it adds. Moves of
/// one kind differ only in the codes they edit and where those lie, so a walk
/// that shares `kinds` across its roots takes every branch of the encoders
/// the whole walk would.
pub(super) fn walked_moves(pos: &Position, kinds: &mut Vec<MoveKind>) -> Vec<Move> {
    let moves = legal_moves(pos);
    if !cfg!(miri) {
        return moves;
    }
    let mover = pos.side_to_move();
    moves
        .into_iter()
        .filter(|&m| {
            let kind = if m.is_drop() {
                (true, false, mover, false, None, false)
            } else {
                (
                    false,
                    m.moved_piece_after().kind == PieceKind::King,
                    mover,
                    m.is_promote(),
                    pos.board().get(m.to_sq()).map(|p| p.promoted),
                    m.to_sq().index() < m.from_sq().index(),
                )
            };
            let new = !kinds.contains(&kind);
            if new {
                kinds.push(kind);
            }
            new
        })
        .collect()
}

/// Every position of a perft walk to `depth`, the root included, along the
/// moves [`walked_moves`] takes with `kinds`.
pub(super) fn perft_positions(root: &str, depth: u32, kinds: &mut Vec<MoveKind>) -> Vec<Position> {
    fn walk(pos: &mut Position, depth: u32, kinds: &mut Vec<MoveKind>, out: &mut Vec<Position>) {
        out.push(pos.clone());
        if depth == 0 {
            return;
        }
        for m in walked_moves(pos, kinds) {
            let undo = pos.do_move(m);
            walk(pos, depth - 1, kinds, out);
            pos.undo_move(m, undo);
        }
    }
    let mut out = Vec::new();
    walk(&mut whole_set(root), depth, kinds, &mut out);
    out
}

/// One random legal game of at most `plies` moves from `root`, as the moves
/// played.
pub(super) fn random_game(root: &Position, rng: &mut Rng, plies: usize) -> Vec<Move> {
    let mut pos = root.clone();
    let mut line = Vec::new();
    for _ in 0..plies {
        let moves = legal_moves(&pos);
        if moves.is_empty() {
            break;
        }
        let m = moves[rng.below(moves.len())];
        pos.do_move(m);
        line.push(m);
    }
    line
}

/// A random arrangement of one set of pieces: a king for each side on random
/// squares, then pieces at random density drawn from what the set has left,
/// any of them promoted, and the rest in random hands. Nothing else about it
/// need be legal — a side not to move may stand in check, a pawn may sit on
/// the last rank.
pub(super) fn random_board(rng: &mut Rng) -> Position {
    let mut pos = Position::empty();
    let mut left = SET;
    let color_of = |rng: &mut Rng| {
        if rng.next() & 1 == 0 {
            Color::Black
        } else {
            Color::White
        }
    };
    {
        let mut board = pos.board_mut();
        let black_king = rng.below(Square::COUNT) as u8;
        let white_king = (black_king as usize + 1 + rng.below(Square::COUNT - 1)) % Square::COUNT;
        for (color, index) in [(Color::Black, black_king), (Color::White, white_king as u8)] {
            board.set(
                Square::from_index(index).unwrap(),
                Some(Piece::new(PieceKind::King, color)),
            );
        }
        let density = rng.below(100);
        for index in 0..Square::COUNT as u8 {
            let sq = Square::from_index(index).unwrap();
            if board.get(sq).is_some() || rng.below(100) >= density {
                continue;
            }
            let kind = HAND_ORDER[rng.below(HAND_ORDER.len())];
            if left[kind.index()] == 0 {
                continue;
            }
            left[kind.index()] -= 1;
            let color = color_of(rng);
            let piece = if kind.can_promote() && rng.next() & 1 == 0 {
                Piece::promoted(kind, color).unwrap()
            } else {
                Piece::new(kind, color)
            };
            board.set(sq, Some(piece));
        }
    }
    for kind in HAND_ORDER {
        for _ in 0..left[kind.index()] {
            pos.hand_mut(color_of(rng)).increment(kind);
        }
    }
    if rng.next() & 1 == 0 {
        pos.set_side_to_move(Color::White);
    }
    pos.refresh_keys();
    pos
}

#[track_caller]
fn assert_same(pos: &Position) {
    let (bitwise, bitwise_len) = sfen_pack_bitwise(pos);
    assert_eq!(
        words_to_bytes(pack_words(pos)),
        bitwise,
        "{}",
        sfen_string(pos)
    );
    assert_eq!(bitwise_len, PACKED_SFEN_BITS, "{}", sfen_string(pos));
}

#[test]
fn matches_the_bitwise_writer_on_perft_trees() {
    let depth = if cfg!(miri) { 1 } else { 2 };
    let mut kinds = Vec::new();
    for root in PERFT_ROOTS.iter().chain(&IN_HAND_ROOTS) {
        for pos in perft_positions(root, depth, &mut kinds) {
            assert_same(&pos);
            assert_eq!(sfen_pack(&pos), sfen_pack_bitwise(&pos).0);
        }
    }
}

#[test]
fn matches_the_bitwise_writer_on_fixture_games() {
    for (mut pos, line) in fixture_games() {
        assert_same(&pos);
        for m in line {
            pos.do_move(m);
            assert_same(&pos);
        }
    }
}

#[test]
fn matches_the_bitwise_writer_on_random_legal_games() {
    let (games, plies) = if cfg!(miri) { (2, 20) } else { (200, 256) };
    let mut rng = Rng::new(1);
    for (i, root) in PERFT_ROOTS.iter().chain(&IN_HAND_ROOTS).enumerate() {
        let root = whole_set(root);
        for _ in 0..games / 10 + usize::from(i == 0) * games {
            let mut pos = root.clone();
            for m in random_game(&root, &mut rng, plies) {
                pos.do_move(m);
                assert_same(&pos);
            }
        }
    }
}

/// Boards no game need reach — kings anywhere, the pieces scattered between the
/// board and the hands at random — still pack as the bit-by-bit writer packs
/// them, and decode back.
#[test]
fn matches_the_bitwise_writer_on_random_boards() {
    let n = if cfg!(miri) { 20 } else { 20_000 };
    let mut rng = Rng::new(2);
    for _ in 0..n {
        let pos = random_board(&mut rng);
        assert_same(&pos);
        let decoded = position_from_packed_sfen(&sfen_pack(&pos)).unwrap();
        let mut at_ply_one = pos.clone();
        at_ply_one.set_ply(1);
        assert_eq!(sfen_string(&decoded), sfen_string(&at_ply_one));
        assert_eq!(decoded.key(), pos.key());
    }
}
