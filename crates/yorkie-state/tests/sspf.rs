//! The SSPFv1 pack, read and flip, against the format's specification, against
//! PackedSfen, over positions from perft trees and random games, and over
//! bytes and positions they are not made for.

mod text_str;

use std::collections::HashMap;

use text_str::parse_sfen;
use yorkie_state::{
    Color, Hand, Move, PackedSfen, Piece, PieceKind, Position, SSPF_LEN, Square, Sspf, SspfError,
    position_from_sspf, sfen_pack, sspf_flip, sspf_pack, sspf_pack_checked,
};

/// The start position with black to move, from the format's specification.
const START: Sspf = [
    0x8A, 0x1E, 0x2F, 0x5A, 0x54, 0x54, 0xB4, 0xE8, 0xF1, 0xA2, 0x2C, 0x12, 0x00, 0x00, 0x00, 0x00,
    0x39, 0x67, 0x92, 0x39, 0x27, 0xF6, 0x6F, 0xF0, 0x3C, 0xCF, 0xB0, 0xCD, 0x31, 0xD3, 0xCC, 0x31,
];

/// Positions with promoted pieces, every kind in hand, and every piece in
/// hand.
const SHAPES: [&str; 4] = [
    "3k3nl/G3n2r1/P1P+LB+B1p1/1G2ppp1p/KP1P1P1P1/p2sP1P1P/5SN2/4G4/L+R6L w 2Ppn2SG 1",
    "lr5nl/3g1kg2/2n1ppsp1/p1pps1p1p/1p5P1/P1PPSPP1P/1PS1P1N2/2GK1G3/LN5RL w Bb 1",
    "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
    "4k4/9/9/9/9/9/9/9/4K4 b 9P2L2N2S2GRB9p2l2n2s2grb 1",
];

/// The positions the engine's default bench searches, roots of perft trees.
const BENCH_ROOTS: [&str; 4] = [
    "lnsgkgsnl/1r7/p1ppp1bpp/1p3pp2/7P1/2P6/PP1PPPP1P/1B3S1R1/LNSGKG1NL b - 9",
    "l4S2l/4g1gs1/5p1p1/pr2N1pkp/4Gn3/PP3PPPP/2GPP4/1K7/L3r+s2L w BS2N5Pb 1",
    "6n1l/2+S1k4/2lp4p/1np1B2b1/3PP4/1N1S3rP/1P2+pPP+p1/1p1G5/3KG2r1 b GSN2L4Pgs2p 1",
    "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
];

/// Deterministic xorshift64*, so a failure replays.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn legal_moves(pos: &Position) -> Vec<Move> {
    let mut out = Vec::with_capacity(128);
    pos.generate_legal_all(&mut out);
    out
}

/// Every position of the perft tree under `pos` to `depth`, `pos` included.
fn perft_walk(pos: &mut Position, depth: u32, out: &mut Vec<Position>) {
    out.push(pos.clone());
    if depth == 0 {
        return;
    }
    for m in legal_moves(pos) {
        let undo = pos.do_move(m);
        perft_walk(pos, depth - 1, out);
        pos.undo_move(m, undo);
    }
}

/// Every position of the perft trees from the start position and from each
/// bench position: to depths 3 and 2, or 1 and 0 under miri.
fn perft_tree_positions() -> Vec<Position> {
    let (start_depth, bench_depth) = if cfg!(miri) { (1, 0) } else { (3, 2) };
    let mut out = Vec::new();
    perft_walk(&mut Position::startpos(), start_depth, &mut out);
    for root in BENCH_ROOTS {
        perft_walk(&mut parse_sfen(root).unwrap(), bench_depth, &mut out);
    }
    out
}

/// Every position of random legal games from the start position, each at
/// most 256 plies: 200 games, or 2 of 40 plies under miri.
fn random_game_positions() -> Vec<Position> {
    let (games, plies) = if cfg!(miri) { (2, 40) } else { (200, 256) };
    let mut rng = Rng::new(7);
    let mut out = Vec::new();
    for _ in 0..games {
        let mut pos = Position::startpos();
        for _ in 0..plies {
            let moves = legal_moves(&pos);
            if moves.is_empty() {
                break;
            }
            pos.do_move(moves[rng.below(moves.len())]);
            out.push(pos.clone());
        }
    }
    out
}

fn shapes() -> Vec<Position> {
    SHAPES.iter().map(|s| parse_sfen(s).unwrap()).collect()
}

fn sets() -> [Vec<Position>; 3] {
    [perft_tree_positions(), random_game_positions(), shapes()]
}

/// Everything the bytes encode, compared field by field — the board, both
/// hands and the side to move — and every key.
#[track_caller]
fn assert_same_position(a: &Position, b: &Position) {
    assert!(a.board() == b.board(), "boards differ");
    for color in [Color::Black, Color::White] {
        assert_eq!(a.hand(color), b.hand(color));
    }
    assert_eq!(a.side_to_move(), b.side_to_move());
    assert_eq!(a.key(), b.key());
    assert_eq!(a.pawn_key(), b.pawn_key());
    assert_eq!(a.minor_piece_key(), b.minor_piece_key());
    for color in [Color::Black, Color::White] {
        assert_eq!(a.non_pawn_key(color), b.non_pawn_key(color));
    }
}

#[track_caller]
fn assert_round_trip(pos: &Position) {
    let bytes = sspf_pack(pos);
    assert_eq!(sspf_pack_checked(pos), Ok(bytes));
    let back = position_from_sspf(&bytes).expect("the writer's bytes read back");
    assert_same_position(&back, pos);
    assert_eq!(back.ply(), 1);
    assert_eq!(sspf_pack(&back), bytes);
}

fn words(bytes: &Sspf) -> [u64; 4] {
    let mut w = [0; 4];
    for (word, chunk) in w.iter_mut().zip(bytes.as_chunks::<8>().0) {
        *word = u64::from_le_bytes(*chunk);
    }
    w
}

fn bytes(w: [u64; 4]) -> Sspf {
    let mut b = [0; SSPF_LEN];
    for (chunk, word) in b.as_chunks_mut::<8>().0.iter_mut().zip(w) {
        *chunk = word.to_le_bytes();
    }
    b
}

/// The position with the board turned 180 degrees, the colours swapped and
/// the other side to move, built through the public setters. Only what the
/// bytes encode is set; the keys are not needed to pack it.
fn flipped(pos: &Position) -> Position {
    let mut out = Position::empty();
    {
        let mut board = out.board_mut();
        for index in 0..Square::COUNT as u8 {
            let sq = Square::from_index(index).unwrap();
            let to = Square::from_index(Square::COUNT as u8 - 1 - index).unwrap();
            board.set(
                to,
                pos.board().get(sq).map(|p| Piece {
                    color: p.color.flip(),
                    ..p
                }),
            );
        }
    }
    for color in [Color::Black, Color::White] {
        *out.hand_mut(color.flip()) = *pos.hand(color);
    }
    out.set_side_to_move(pos.side_to_move().flip());
    out
}

#[test]
fn the_start_position_is_the_specification_vector() {
    assert_eq!(sspf_pack(&Position::startpos()), START);
    assert_same_position(&position_from_sspf(&START).unwrap(), &Position::startpos());
}

#[test]
fn the_square_index_is_the_formats() {
    // 9 × (file − 1) + (rank − 1): 1a is 0, 1i is 8, 9i is 80.
    assert_eq!(Square::new(0, 0).unwrap().index(), 0);
    assert_eq!(Square::new(0, 8).unwrap().index(), 8);
    assert_eq!(Square::new(8, 8).unwrap().index(), 80);
    let start = Position::startpos();
    // The kings of the start position stand on 5i (36 + 8) and 5a (36).
    assert_eq!(start.king_square(Color::Black).index(), 44);
    assert_eq!(start.king_square(Color::White).index(), 36);
    let w = words(&START);
    assert_eq!((w[1] >> 16) & 0x7f, 44);
    assert_eq!((w[1] >> 23) & 0x7f, 36);
}

#[test]
fn hands_put_black_before_white_within_a_kind() {
    // Black holds 2 pawns, a lance and a gold, white a pawn, a knight and a
    // bishop, and the board holds every other piece: the hand colour bits,
    // from the first, are 001 0 1 0 1 after the 31 board pieces.
    let pos =
        parse_sfen("l1sgkgsnl/1r7/pppppppp1/9/9/9/PPPPPPP2/1B5R1/1NS1KGSNL b 2PLGpnb 1").unwrap();
    let w = words(&sspf_pack(&pos));
    assert_eq!(w[3] >> 26 >> 31, 0b1010100);
}

#[test]
fn shapes_round_trip() {
    for pos in shapes() {
        assert_round_trip(&pos);
    }
}

#[test]
fn the_position_sets_round_trip() {
    for set in sets() {
        for pos in &set {
            assert_round_trip(pos);
        }
    }
}

#[test]
fn equal_bytes_exactly_when_packed_sfen_bytes_are_equal() {
    for set in sets() {
        let mut forward: HashMap<Sspf, PackedSfen> = HashMap::new();
        let mut backward: HashMap<PackedSfen, Sspf> = HashMap::new();
        for pos in &set {
            let (s, p) = (sspf_pack(pos), sfen_pack(pos));
            assert_eq!(*forward.entry(s).or_insert(p), p);
            assert_eq!(*backward.entry(p).or_insert(s), s);
        }
        assert_eq!(forward.len(), backward.len());
    }
}

#[test]
fn hand_colours_in_any_order_within_a_kind_read_the_same() {
    let pos = parse_sfen(SHAPES[3]).unwrap();
    let mut w = words(&sspf_pack(&pos));
    // The pawns' 18 colour bits are the first of the hand part: swap the
    // last black one and the first white one.
    w[3] ^= 0b11 << (26 + 8);
    assert_same_position(&position_from_sspf(&bytes(w)).unwrap(), &pos);
}

/// `START` with bit `k` flipped.
fn start_with(k: usize) -> Sspf {
    let mut b = START;
    b[k / 8] ^= 1 << (k % 8);
    b
}

#[test]
fn bad_bytes_are_refused() {
    // The black king field (bits 80–86) set to 81.
    let mut w = words(&START);
    w[1] = (w[1] & !(0x7f << 16)) | 81 << 16;
    assert_eq!(
        position_from_sspf(&bytes(w)),
        Err(SspfError::KingSquare {
            color: Color::Black,
            field: 81
        })
    );
    // The white one at 127.
    let mut w = words(&START);
    w[1] |= 0x7f << 23;
    assert_eq!(
        position_from_sspf(&bytes(w)),
        Err(SspfError::KingSquare {
            color: Color::White,
            field: 127
        })
    );
    // Both kings on the white king's square.
    let mut w = words(&START);
    w[1] = (w[1] & !(0x7f << 16)) | 36 << 16;
    assert_eq!(
        position_from_sspf(&bytes(w)),
        Err(SspfError::KingSquaresCollide(36))
    );
    // A 41st board piece: the first empty non-king square (field bit 3, 1d)
    // set in the occupied field leaves some kind with one more than a set.
    assert!(matches!(
        position_from_sspf(&start_with(4)),
        Err(SspfError::TooMany(_))
    ));
    // The start position has no pieces in hand, so type bit 0's used part is
    // its 38 bits; a promoted bit past the 34 board non-golds, a type bit 1 or
    // 2 past the 20 non-pawns, a type bit 3 past 8, a type bit 4 past 4 do not
    // exist. Setting the last promoted bit promotes a piece instead, so the
    // padding is checked on a position with pieces in hand.
    let base = sspf_pack(&parse_sfen(SHAPES[3]).unwrap());
    for k in [94, 128, 166, 186, 206, 214] {
        let mut b = base;
        b[k / 8] ^= 1 << (k % 8);
        assert_eq!(position_from_sspf(&b), Err(SspfError::Padding), "bit {k}");
    }
}

#[test]
fn a_flipped_bit_of_the_start_position_reads_another_position_or_is_refused() {
    let start = Position::startpos();
    for k in 0..256 {
        if let Ok(pos) = position_from_sspf(&start_with(k)) {
            assert_ne!(pos.key(), start.key(), "bit {k}");
            assert_ne!(sspf_pack(&pos), START, "bit {k}");
        }
    }
}

/// Whatever the bytes, the read answers with a position or a refusal, and the
/// flip answers with bytes; neither panics. A position read back packs to the
/// same bytes when the hand colours are in the writer's order, and reads
/// again as the same position in any case.
#[test]
fn random_bytes_read_or_are_refused_but_never_panic() {
    let mut rng = Rng::new(11);
    let n = if cfg!(miri) { 64 } else { 20_000 };
    let mut read = 0;
    for i in 0..n {
        let mut w = [rng.next(), rng.next(), rng.next(), rng.next()];
        // Half the inputs get real, distinct king squares, so the random bits
        // are spent past the field that guards them.
        if i % 2 == 0 {
            let black = rng.below(Square::COUNT) as u64;
            let white = (black + 1 + rng.below(Square::COUNT - 1) as u64) % Square::COUNT as u64;
            w[1] = (w[1] & !(0x3fff << 16)) | black << 16 | white << 23;
        }
        let b = bytes(w);
        let _ = sspf_flip(&b);
        if let Ok(pos) = position_from_sspf(&b) {
            read += 1;
            let again = position_from_sspf(&sspf_pack(&pos)).unwrap();
            assert_same_position(&again, &pos);
        }
    }
    // The inputs reach past the king check: some are refused later.
    assert!(read < n);
}

/// Bytes that read as a position, from random bits: an empty board but for
/// the kings leaves every padding and count check satisfied whatever the
/// colour field holds, so every such input reads.
#[test]
fn random_hand_colours_read() {
    let mut rng = Rng::new(13);
    let base = words(&sspf_pack(&parse_sfen(SHAPES[3]).unwrap()));
    for _ in 0..if cfg!(miri) { 16 } else { 2_000 } {
        let mut w = base;
        w[3] = (w[3] & low(26)) | rng.next() << 26;
        let pos = position_from_sspf(&bytes(w)).unwrap();
        assert_eq!(
            sspf_flip(&sspf_pack(&pos)),
            sspf_pack(&flipped(&pos)),
            "the flip of bytes the writer wrote"
        );
    }
}

fn low(n: u32) -> u64 {
    (1 << n) - 1
}

#[test]
fn the_flip_of_the_bytes_is_the_bytes_of_the_flip() {
    for set in sets() {
        for pos in &set {
            let b = sspf_pack(pos);
            let flip = sspf_flip(&b);
            let read = position_from_sspf(&b).unwrap();
            assert_eq!(flip, sspf_pack(&flipped(&read)));
            assert_eq!(flip, sspf_pack(&flipped(pos)));
            assert_eq!(sspf_flip(&flip), b);
        }
    }
}

#[test]
fn the_start_position_flipped_is_itself_with_white_to_move() {
    let mut w = words(&START);
    w[0] |= 1;
    assert_eq!(sspf_flip(&START), bytes(w));
}

#[test]
fn the_checked_pack_refuses_what_the_layout_does_not_cover() {
    let refused = [
        (
            "4k4/9/9/9/9/9/9/9/9 b 9P2L2N2S2GRB9p2l2n2s2grb 1",
            SspfError::MissingKing(Color::Black),
        ),
        (
            "9/9/9/9/9/9/9/9/4K4 b 9P2L2N2S2GRB9p2l2n2s2grb 1",
            SspfError::MissingKing(Color::White),
        ),
        (
            "4k4/9/9/9/9/9/9/9/3KK4 b 9P2L2N2S2GRB9p2l2n2s2grb 1",
            SspfError::ExtraKing(Color::Black),
        ),
        // A handicap position: the bishop and the rook are off the game.
        (
            "lnsgkgsnl/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
            SspfError::TooFew(PieceKind::Bishop),
        ),
        (
            "4k4/9/9/9/9/9/9/9/4K4 b 9P2L2N2S2GR2B9p2l2n2s2grb 1",
            SspfError::TooMany(PieceKind::Bishop),
        ),
    ];
    for (sfen, err) in refused {
        let pos = parse_sfen(sfen).unwrap();
        assert_eq!(sspf_pack_checked(&pos), Err(err), "{sfen}");
    }
}

/// Positions the pack is not made for, built through the public setters, as
/// a caller that skipped [`sspf_pack_checked`] could hand it: no king, extra
/// kings, a board full of pawns, full hands on both sides on top of a full
/// board, and fewer pieces than a set. The pack returns bytes for each, with
/// overflow checks on in this build and, under miri, every operation checked
/// for undefined behaviour; what the bytes say is unspecified, so they are
/// only read, and the reader answers either way.
#[test]
fn the_pack_returns_on_positions_it_is_not_made_for() {
    let full_hand = || {
        let mut h = Hand::empty();
        for (kind, n) in [
            (PieceKind::Pawn, 18),
            (PieceKind::Lance, 4),
            (PieceKind::Knight, 4),
            (PieceKind::Silver, 4),
            (PieceKind::Gold, 4),
            (PieceKind::Bishop, 2),
            (PieceKind::Rook, 2),
        ] {
            for _ in 0..n {
                h.increment(kind);
            }
        }
        h
    };
    let fill = |pos: &mut Position, piece: Option<Piece>| {
        let mut board = pos.board_mut();
        for index in 0..Square::COUNT as u8 {
            board.set(Square::from_index(index).unwrap(), piece);
        }
    };
    let mut cases = Vec::new();
    cases.push(Position::empty());
    let mut kings = Position::empty();
    fill(&mut kings, Some(Piece::new(PieceKind::King, Color::White)));
    cases.push(kings);
    let mut pawns = Position::empty();
    fill(&mut pawns, Some(Piece::new(PieceKind::Pawn, Color::Black)));
    *pawns.hand_mut(Color::Black) = full_hand();
    *pawns.hand_mut(Color::White) = full_hand();
    cases.push(pawns.clone());
    pawns.set_side_to_move(Color::White);
    cases.push(pawns);
    let mut golds = Position::empty();
    fill(&mut golds, Some(Piece::new(PieceKind::Gold, Color::White)));
    golds.board_mut().set(
        Square::from_index(3).unwrap(),
        Some(Piece::new(PieceKind::King, Color::Black)),
    );
    *golds.hand_mut(Color::Black) = full_hand();
    cases.push(golds);
    let mut promoted = Position::empty();
    fill(
        &mut promoted,
        Some(Piece {
            kind: PieceKind::Silver,
            color: Color::White,
            promoted: true,
        }),
    );
    cases.push(promoted);
    for sfen in [
        "lnsgkgsnl/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
        "4k4/9/9/9/9/9/9/9/4K4 b - 1",
        "4k4/9/9/9/9/9/9/9/4K4 b 9P2L2N2S2GR2B9p2l2n2s2grb 1",
    ] {
        cases.push(parse_sfen(sfen).unwrap());
    }
    for pos in &cases {
        let b = sspf_pack(pos);
        assert!(sspf_pack_checked(pos).is_err());
        let _ = position_from_sspf(&b);
        let _ = sspf_flip(&b);
    }
}
