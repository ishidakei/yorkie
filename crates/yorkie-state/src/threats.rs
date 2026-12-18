//! The squares the side not to move attacks, by the kind of piece attacking.
//!
//! The search reads them to tell a capture onto a defended square from one
//! onto an undefended square, and to order a quiet move by whether it leaves
//! or enters a square a less valuable enemy piece attacks.
//!
//! The attacks pass through the side to move's own king, as a slider's attack
//! does once the king steps out of its line: a king move along a checking line
//! is then seen to stay attacked.

use crate::bitboard::{
    Bitboard, bishop_attacks, dragon_attacks, gold_attacks, horse_attacks, king_attacks,
    knight_attacks, lance_attacks, pawn_attacks_bb, rook_attacks, silver_attacks,
};
use crate::board::{Board, PATTERN_COUNT, pat, pattern_of};
use crate::color::Color;
use crate::move_::{Move, REF_TO_PIECE_KIND};
use crate::piece::Piece;
use crate::position::Position;
use crate::see::piece_value;

/// The squares the side not to move attacks, per attack pattern (the four
/// promoted minor pieces share the gold's), and all of them together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Threats {
    /// Indexed by the attacker's pattern ([`pat`]).
    by_pattern: [Bitboard; PATTERN_COUNT],
    all: Bitboard,
}

/// For each kind of piece of the side to move, the squares a strictly less
/// valuable enemy piece attacks. A king's is empty: a king move into an
/// attack is not a legal move, and none out of one is ordered by it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LesserThreats {
    /// Indexed by the threatened piece's type code as a move carries it
    /// ([`Move::piece_code_after`]), so a move reads its two maps without
    /// decoding its piece. A code that names no piece holds the empty set.
    by_code: [Bitboard; PIECE_CODES],
}

/// The number of piece-type codes a move's piece field can hold.
const PIECE_CODES: usize = REF_TO_PIECE_KIND.len();

/// The attack pattern of each piece-type code; a code that names no piece is
/// given the king's, whose lesser map is empty.
const CODE_PATTERN: [usize; PIECE_CODES] = {
    let mut t = [pat::KING; PIECE_CODES];
    let mut code = 0;
    while code < PIECE_CODES {
        if let Some((kind, promoted)) = REF_TO_PIECE_KIND[code] {
            t[code] = pattern_of(Piece {
                kind,
                color: Color::Black,
                promoted,
            });
        }
        code += 1;
    }
    t
};

/// The value ([`piece_value`]) of each piece-type code, zero for a code that
/// names no piece.
const CODE_VALUE: [i32; PIECE_CODES] = {
    let mut t = [0; PIECE_CODES];
    let mut code = 0;
    while code < PIECE_CODES {
        if let Some((kind, promoted)) = REF_TO_PIECE_KIND[code] {
            t[code] = piece_value(Piece {
                kind,
                color: Color::Black,
                promoted,
            });
        }
        code += 1;
    }
    t
};

/// The attack patterns other than the king's in increasing order of the
/// piece's value: a horse is worth less than a rook. Every value is distinct,
/// so each pattern's lesser attackers are exactly those before it.
const BY_VALUE: [usize; PATTERN_COUNT - 1] = [
    pat::PAWN,
    pat::LANCE,
    pat::KNIGHT,
    pat::SILVER,
    pat::GOLD,
    pat::BISHOP,
    pat::HORSE,
    pat::ROOK,
    pat::DRAGON,
];

impl Threats {
    /// No square attacked: the threats of a side with no piece on the board.
    pub const EMPTY: Threats = Threats {
        by_pattern: [Bitboard::EMPTY; PATTERN_COUNT],
        all: Bitboard::EMPTY,
    };

    /// The threats of the side not to move in `pos`.
    pub fn of(pos: &Position) -> Threats {
        match pos.side_to_move() {
            Color::Black => Threats::of_side::<false>(pos.board()),
            Color::White => Threats::of_side::<true>(pos.board()),
        }
    }

    /// The threats of Black's pieces on `board` when `THEM_BLACK`, of White's
    /// otherwise, through the other side's king.
    #[inline(always)]
    fn of_side<const THEM_BLACK: bool>(board: &Board) -> Threats {
        let them = if THEM_BLACK {
            Color::Black
        } else {
            Color::White
        };
        let occ = board.occupied() & !board.pieces_pattern(them.flip(), pat::KING);
        let by_pattern = [
            pawn_attacks_bb(them, board.pieces_pattern(them, pat::PAWN)),
            attacks_of::<THEM_BLACK, { pat::LANCE }>(board, occ),
            attacks_of::<THEM_BLACK, { pat::KNIGHT }>(board, occ),
            attacks_of::<THEM_BLACK, { pat::SILVER }>(board, occ),
            attacks_of::<THEM_BLACK, { pat::GOLD }>(board, occ),
            attacks_of::<THEM_BLACK, { pat::BISHOP }>(board, occ),
            attacks_of::<THEM_BLACK, { pat::ROOK }>(board, occ),
            attacks_of::<THEM_BLACK, { pat::HORSE }>(board, occ),
            attacks_of::<THEM_BLACK, { pat::DRAGON }>(board, occ),
            attacks_of::<THEM_BLACK, { pat::KING }>(board, occ),
        ];
        let mut all = Bitboard::EMPTY;
        for attacked in by_pattern {
            all |= attacked;
        }
        Threats { by_pattern, all }
    }

    /// Every square the side not to move attacks.
    #[inline(always)]
    pub fn all(&self) -> Bitboard {
        self.all
    }

    /// The squares the side not to move attacks with the pieces of `piece`'s
    /// attack pattern; `piece`'s colour is not read.
    #[inline(always)]
    pub fn by(&self, piece: Piece) -> Bitboard {
        self.by_pattern[pattern_of(piece)]
    }

    /// The squares each kind of piece of the side to move is attacked on by a
    /// less valuable enemy piece.
    pub fn by_lesser(&self) -> LesserThreats {
        let mut by_pattern = [Bitboard::EMPTY; PATTERN_COUNT];
        let mut lower = Bitboard::EMPTY;
        for pattern in BY_VALUE {
            by_pattern[pattern] = lower;
            lower |= self.by_pattern[pattern];
        }
        LesserThreats {
            by_code: CODE_PATTERN.map(|pattern| by_pattern[pattern]),
        }
    }
}

/// The squares Black's (`THEM_BLACK`) or White's pieces of attack pattern
/// `PATTERN` on `board` attack, sliding over `occ`. The pattern and the colour
/// are fixed at compile time, so the loop over the pieces carries no choice
/// of attack.
#[inline(always)]
fn attacks_of<const THEM_BLACK: bool, const PATTERN: usize>(
    board: &Board,
    occ: Bitboard,
) -> Bitboard {
    let them = if THEM_BLACK {
        Color::Black
    } else {
        Color::White
    };
    let mut attacked = Bitboard::EMPTY;
    for sq in board.pieces_pattern(them, PATTERN) {
        attacked |= match PATTERN {
            pat::LANCE => lance_attacks(them, sq, occ),
            pat::KNIGHT => knight_attacks(them, sq),
            pat::SILVER => silver_attacks(them, sq),
            pat::GOLD => gold_attacks(them, sq),
            pat::BISHOP => bishop_attacks(sq, occ),
            pat::ROOK => rook_attacks(sq, occ),
            pat::HORSE => horse_attacks(sq, occ),
            pat::DRAGON => dragon_attacks(sq, occ),
            _ => king_attacks(them, sq),
        };
    }
    attacked
}

impl LesserThreats {
    /// For the move `m` of the side to move, the value of the piece it moves
    /// as the piece it becomes, positive when the move leaves a square where
    /// a less valuable enemy piece attacks that piece, negative when it enters
    /// one, and zero for both or neither. A promotion leaves as the piece it
    /// was and enters as the piece it becomes; a drop leaves nothing.
    #[inline(always)]
    pub fn crossing(&self, m: Move) -> i32 {
        let after = m.piece_code_after();
        let leaves = !m.is_drop() && self.by_code[m.piece_code_before()].test(m.from_sq());
        let enters = self.by_code[after].test(m.to_sq());
        CODE_VALUE[after] * (leaves as i32 - enters as i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::Color;
    use crate::piece::PieceKind;
    use crate::see::piece_value;
    use crate::square::Square;

    fn pos(sfen: &str) -> Position {
        crate::sfen::parse_sfen(sfen.as_bytes()).expect("valid sfen")
    }

    /// Every square some piece of the side not to move attacks, square by
    /// square, through the side to move's king.
    fn scanned(p: &Position) -> Bitboard {
        let us = p.side_to_move();
        let king = p.king_square(us);
        let mut board = *p.board();
        if let Some(k) = king {
            board.set(k, None);
        }
        let mut all = Bitboard::EMPTY;
        for index in 0..Square::COUNT as u8 {
            let sq = Square::from_index(index).unwrap();
            if crate::movegen::is_attacked_by(&board, sq, us.flip()) {
                all.set(sq);
            }
        }
        all
    }

    #[test]
    fn the_union_is_every_attacked_square_through_the_own_king() {
        for sfen in [
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
            "4k4/9/4r4/9/9/9/9/9/4K4 b - 1",
            "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
            "8l/1l+R2P3/p2pBG1pp/kps1p4/Nn1P2G2/P1P1P2PP/1PS6/1KSG3+r1/LN2+p3L w Sbgn2p 1",
        ] {
            let p = pos(sfen);
            assert_eq!(Threats::of(&p).all(), scanned(&p), "{sfen}");
            let flipped = pos(&sfen.replacen(" b ", " w ", 1).replacen(" w - ", " b - ", 1));
            assert_eq!(Threats::of(&flipped).all(), scanned(&flipped), "{sfen}");
        }
    }

    /// Each pattern's map is the union of its pieces' attacks, square by
    /// square, through the side to move's king.
    #[test]
    fn each_map_is_the_union_of_its_pieces_attacks() {
        use crate::bitboard::{
            bishop_attacks, dragon_attacks, gold_attacks, horse_attacks, king_attacks,
            knight_attacks, lance_attacks, pawn_attacks, rook_attacks, silver_attacks,
        };
        for sfen in [
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
            "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL b RGgsn5p 1",
            "8l/1l+R2P3/p2pBG1pp/kps1p4/Nn1P2G2/P1P1P2PP/1PS6/1KSG3+r1/LN2+p3L w Sbgn2p 1",
            "8l/1l+R2P3/p2pBG1pp/kps1p4/Nn1P2G2/P1P1P2PP/1PS6/1KSG3+r1/LN2+p3L b Sbgn2p 1",
        ] {
            let p = pos(sfen);
            let board = p.board();
            let us = p.side_to_move();
            let them = us.flip();
            let occ = board.occupied() & !board.pieces_pattern(us, pat::KING);
            let threats = Threats::of(&p);
            let mut all = Bitboard::EMPTY;
            for (pattern, &map) in threats.by_pattern.iter().enumerate() {
                let mut expected = Bitboard::EMPTY;
                for sq in board.pieces_pattern(them, pattern) {
                    expected |= match pattern {
                        pat::PAWN => pawn_attacks(them, sq),
                        pat::LANCE => lance_attacks(them, sq, occ),
                        pat::KNIGHT => knight_attacks(them, sq),
                        pat::SILVER => silver_attacks(them, sq),
                        pat::GOLD => gold_attacks(them, sq),
                        pat::BISHOP => bishop_attacks(sq, occ),
                        pat::ROOK => rook_attacks(sq, occ),
                        pat::HORSE => horse_attacks(sq, occ),
                        pat::DRAGON => dragon_attacks(sq, occ),
                        _ => king_attacks(them, sq),
                    };
                }
                assert_eq!(map, expected, "{sfen} {pattern}");
                all |= expected;
            }
            assert_eq!(threats.all(), all, "{sfen}");
        }
    }

    #[test]
    fn a_rook_attacks_through_the_king_it_checks() {
        // The black king on 5h, checked from 5c; 5i lies behind it.
        let p = pos("4k4/9/4r4/9/9/9/9/4K4/9 b - 1");
        let behind = Square::new(4, 8).unwrap();
        let threats = Threats::of(&p);
        assert!(threats.all().test(behind));
        assert!(
            threats
                .by(Piece::new(PieceKind::Rook, Color::White))
                .test(behind)
        );
    }

    #[test]
    fn the_lesser_maps_follow_the_piece_values() {
        let kinds = [
            Piece::new(PieceKind::Pawn, Color::Black),
            Piece::new(PieceKind::Lance, Color::Black),
            Piece::new(PieceKind::Knight, Color::Black),
            Piece::new(PieceKind::Silver, Color::Black),
            Piece::new(PieceKind::Gold, Color::Black),
            Piece::new(PieceKind::Bishop, Color::Black),
            Piece::promoted(PieceKind::Bishop, Color::Black).unwrap(),
            Piece::new(PieceKind::Rook, Color::Black),
            Piece::promoted(PieceKind::Rook, Color::Black).unwrap(),
        ];
        for pair in kinds.windows(2) {
            assert!(piece_value(pair[0]) < piece_value(pair[1]));
        }
        let p = pos("l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL b RGgsn5p 1");
        let threats = Threats::of(&p);
        let lesser = threats.by_lesser();
        for &piece in &kinds {
            let mut expected = Bitboard::EMPTY;
            for &attacker in &kinds {
                if piece_value(attacker) < piece_value(piece) {
                    expected |= threats.by(attacker);
                }
            }
            assert_eq!(lesser_of(&lesser, piece), expected, "{piece:?}");
        }
        for minor in [
            PieceKind::Pawn,
            PieceKind::Lance,
            PieceKind::Knight,
            PieceKind::Silver,
        ] {
            let promoted = Piece::promoted(minor, Color::White).unwrap();
            assert_eq!(
                lesser_of(&lesser, promoted),
                lesser_of(&lesser, Piece::new(PieceKind::Gold, Color::White))
            );
        }
        assert!(lesser_of(&lesser, Piece::new(PieceKind::King, Color::Black)).is_empty());
        for code in [0, PIECE_CODES - 1] {
            assert!(lesser.by_code[code].is_empty());
        }
    }

    /// The lesser map of `piece`'s kind, read at its type code.
    fn lesser_of(lesser: &LesserThreats, piece: Piece) -> Bitboard {
        let code = REF_TO_PIECE_KIND
            .iter()
            .position(|&k| k == Some((piece.kind, piece.promoted)))
            .expect("every piece has a code");
        lesser.by_code[code]
    }

    /// `crossing` against the moved piece read off the board and its value and
    /// map looked up by kind, over every legal move, promotions and drops
    /// included, for both sides to move.
    #[test]
    fn the_crossing_of_a_move_is_read_by_its_piece_codes() {
        let (mut promotions, mut drops, mut nonzero) = (0u32, 0u32, 0u32);
        for sfen in [
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "4k4/9/5s3/4p4/4GG3/9/8P/9/8K b G 1",
            "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
            "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL b RGgsn5p 1",
            "8l/1l+R2P3/p2pBG1pp/kps1p4/Nn1P2G2/P1P1P2PP/1PS6/1KSG3+r1/LN2+p3L w Sbgn2p 1",
            "8l/1l+R2P3/p2pBG1pp/kps1p4/Nn1P2G2/P1P1P2PP/1PS6/1KSG3+r1/LN2+p3L b Sbgn2p 1",
        ] {
            let p = pos(sfen);
            let lesser = Threats::of(&p).by_lesser();
            let mut moves = Vec::new();
            p.generate_legal_all(&mut moves);
            for m in moves {
                let after = m.moved_piece_after();
                let leaves = !m.is_drop()
                    && p.board()
                        .get(m.from_sq())
                        .is_some_and(|before| lesser_of(&lesser, before).test(m.from_sq()));
                let enters = lesser_of(&lesser, after).test(m.to_sq());
                let expected = piece_value(after) * (leaves as i32 - enters as i32);
                assert_eq!(lesser.crossing(m), expected, "{sfen} {m:?}");
                promotions += m.is_promote() as u32;
                drops += m.is_drop() as u32;
                nonzero += (expected != 0) as u32;
            }
        }
        assert!(promotions > 0 && drops > 0 && nonzero > 0);
    }
}
