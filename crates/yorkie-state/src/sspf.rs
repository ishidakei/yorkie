//! SSPFv1 — a fixed 256-bit position layout written and read with BMI2
//! `pext` / `pdep`.
//!
//! The format is the one the sosuupoyo-shogi-packer project specifies (its
//! `README.md`, section SSPFv1), and the pack and the read here follow that
//! project's `src/sspfv1.rs`, `SSPFv1::pack_impl` and `SSPFv1::unpack`. Unlike
//! [`crate::packed_sfen`], every field sits at a fixed offset, so the whole
//! value is a few dozen bit-gather and bit-scatter instructions over the
//! board's piece sets rather than a code-by-code stream.
//!
//! The 256 bits are four `u64` words, each stored little-endian, so bit `k` of
//! the value is bit `k mod 8` of byte `k div 8`. Every field is
//! least-significant-bit first:
//!
//! | field | bits | offset | content |
//! |---|---|---|---|
//! | side to move | 1 | 0 | 0 black, 1 white |
//! | occupied | 79 | 1 | the 79 non-king squares, ascending, the two king squares left out |
//! | kings | 14 | 80 | black king square (7 bits), then white king square (7 bits) |
//! | promoted | 34 | 94 | one bit per non-gold, non-king board piece, in board order |
//! | type bit 0 | 38 | 128 | one bit per non-king board piece, in board order |
//! | type bit 1 | 20 | 166 | one bit per piece whose bit 0 is set |
//! | type bit 2 | 20 | 186 | the same pieces as bit 1 |
//! | type bit 3 | 8 | 206 | one bit per piece whose bits 1 and 2 are set |
//! | type bit 4 | 4 | 214 | one bit per piece whose bit 3 is set |
//! | colour | 38 | 218 | 1 white: the board pieces in board order, then the pieces in hand |
//!
//! The piece type is a prefix code read from bit 0 up: pawn `0`, lance `100`,
//! knight `101`, silver `110`, gold `1110`, bishop `11110`, rook `11111`. A
//! promoted piece keeps its base type and sets its promoted bit. The pieces not
//! on the board — a full set has 38 besides the kings — follow the board
//! pieces in the colour field, ordered pawn, lance, knight, silver, gold,
//! bishop, rook, black's copies of a kind before white's; their type and
//! promoted bits are zero padding, and their number per kind is what the board
//! leaves of one set. Unused bits of every field are zero. The move count is
//! not stored.
//!
//! The square index of the format is `9 × (file − 1) + (rank − 1)`, which is
//! [`Square`]'s own index, and the board's piece sets keep squares 0–62 in one
//! 64-bit lane and 63–80 in the next, as the format's reference code does; the
//! pack gathers from the stored lanes and the read scatters into them.
//!
//! **The layout covers a position with one king a side and exactly the pieces
//! of one set**, on the board or in hand: the even game and every position a
//! legal move leads to from it. Handicap positions are not covered (the
//! format's extension for them is not implemented).
//!
//! - [`sspf_pack`] is for this program's own positions: it takes that shape
//!   for granted and checks nothing. [`sspf_pack_checked`] is for a position
//!   from outside: it checks the shape once, then packs.
//! - [`position_from_sspf`] reads bytes from anywhere, so it checks that they
//!   describe such a position.
//! - [`sspf_flip`] gives the bytes of the colour-flipped position (the board
//!   turned 180 degrees, the colours and the side to move swapped) from the
//!   bytes alone.
//!
//! Without BMI2 in the build, `pext` and `pdep` are computed bit by bit, with
//! the same results.

use core::fmt;

#[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
use core::arch::x86_64::{_pdep_u64, _pext_u64};

use crate::bitboard::Bitboard;
use crate::board::{Board, pat};
use crate::color::Color;
use crate::hand::Hand;
use crate::piece::{Piece, PieceKind};
use crate::position::Position;
use crate::square::Square;

/// Length in bytes of an [`Sspf`].
pub const SSPF_LEN: usize = 32;

/// A position with one king a side and one set of pieces in the SSPFv1
/// layout. The move count is not part of it.
pub type Sspf = [u8; SSPF_LEN];

/// How many of each kind one set holds besides the kings, indexed by
/// [`PieceKind::index`].
const SET: [u8; 7] = [18, 4, 4, 4, 4, 2, 2];

/// The droppable kinds in the order of the hand part of the colour field,
/// which is [`PieceKind::index`] order.
const HAND_ORDER: [PieceKind; 7] = [
    PieceKind::Pawn,
    PieceKind::Lance,
    PieceKind::Knight,
    PieceKind::Silver,
    PieceKind::Gold,
    PieceKind::Bishop,
    PieceKind::Rook,
];

/// Live bits of the first lane of a piece set.
const LANE0: u64 = (1 << 63) - 1;
/// Live bits of the second lane of a piece set.
const LANE1: u64 = (1 << 18) - 1;

const OCCUPIED_BITS: u32 = 79;
const PROMOTED_BITS: u32 = 34;
const PIECE_BITS: u32 = 38;
const TYPE_1_BITS: u32 = 20;
const TYPE_3_BITS: u32 = 8;
const TYPE_4_BITS: u32 = 4;

#[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
#[inline(always)]
pub(crate) fn pext(x: u64, mask: u64) -> u64 {
    // SAFETY: the build targets BMI2 (the `cfg` above), and the instruction
    // touches no memory.
    unsafe { _pext_u64(x, mask) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
#[inline(always)]
pub(crate) fn pdep(x: u64, mask: u64) -> u64 {
    // SAFETY: as `pext`.
    unsafe { _pdep_u64(x, mask) }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
#[inline(always)]
pub(crate) fn pext(x: u64, mask: u64) -> u64 {
    pext_portable(x, mask)
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
#[inline(always)]
pub(crate) fn pdep(x: u64, mask: u64) -> u64 {
    pdep_portable(x, mask)
}

/// `pext` bit by bit: the bits of `x` under `mask`, packed from bit 0.
#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "bmi2"))))]
fn pext_portable(x: u64, mut mask: u64) -> u64 {
    let (mut out, mut bit) = (0, 1u64);
    while mask != 0 {
        if x & mask.isolate_lowest_one() != 0 {
            out |= bit;
        }
        bit <<= 1;
        mask &= mask - 1;
    }
    out
}

/// `pdep` bit by bit: the low bits of `x`, one per set bit of `mask`, from
/// the lowest.
#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "bmi2"))))]
fn pdep_portable(x: u64, mut mask: u64) -> u64 {
    let (mut out, mut bit) = (0, 1u64);
    while mask != 0 {
        if x & bit != 0 {
            out |= mask.isolate_lowest_one();
        }
        bit <<= 1;
        mask &= mask - 1;
    }
    out
}

/// The bits of the piece set `x` under `mask`, packed from bit 0, for a mask
/// of at most 64 squares.
#[inline(always)]
pub(crate) fn gather(x: [u64; 2], mask: [u64; 2]) -> u64 {
    pext(x[0], mask[0]) | pext(x[1], mask[1]) << mask[0].count_ones()
}

/// The inverse of [`gather`]: the low bits of `x`, one per square of `mask`.
#[inline(always)]
pub(crate) fn scatter(x: u64, mask: [u64; 2]) -> [u64; 2] {
    [pdep(x, mask[0]), pdep(x >> mask[0].count_ones(), mask[1])]
}

#[inline(always)]
pub(crate) fn or(a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
    [a[0] | b[0], a[1] | b[1]]
}

#[inline(always)]
pub(crate) fn and(a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
    [a[0] & b[0], a[1] & b[1]]
}

#[inline(always)]
pub(crate) fn xor(a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
    [a[0] ^ b[0], a[1] ^ b[1]]
}

#[inline(always)]
pub(crate) fn popcount(a: [u64; 2]) -> u32 {
    a[0].count_ones() + a[1].count_ones()
}

/// Bits `0..n`, `n` at most 63.
#[inline(always)]
pub(crate) const fn low(n: u32) -> u64 {
    (1 << n) - 1
}

/// Both colours' pieces of one attack pattern, in lanes.
#[inline(always)]
fn pattern(board: &Board, p: usize) -> [u64; 2] {
    or(
        board.pieces_pattern(Color::Black, p).lanes(),
        board.pieces_pattern(Color::White, p).lanes(),
    )
}

/// The pieces of each base kind, indexed by [`PieceKind::index`] (the king's
/// entry is unused), and the promoted ones.
///
/// The board keeps a promoted pawn, lance, knight or silver in the gold
/// pattern's set, together with the golds, so those squares are read one by
/// one.
#[inline(always)]
fn kind_sets(board: &Board) -> ([[u64; 2]; PieceKind::COUNT], [u64; 2]) {
    let horse = pattern(board, pat::HORSE);
    let dragon = pattern(board, pat::DRAGON);
    let mut kinds = [[0; 2]; PieceKind::COUNT];
    kinds[PieceKind::Pawn.index()] = pattern(board, pat::PAWN);
    kinds[PieceKind::Lance.index()] = pattern(board, pat::LANCE);
    kinds[PieceKind::Knight.index()] = pattern(board, pat::KNIGHT);
    kinds[PieceKind::Silver.index()] = pattern(board, pat::SILVER);
    kinds[PieceKind::Bishop.index()] = or(pattern(board, pat::BISHOP), horse);
    kinds[PieceKind::Rook.index()] = or(pattern(board, pat::ROOK), dragon);
    let mut promoted = or(horse, dragon);
    let golds = pattern(board, pat::GOLD);
    for sq in Bitboard::from_lanes(golds).squares() {
        let piece = match board.get(sq) {
            Some(piece) => piece,
            // SAFETY: `sq` is in a piece set of the board, and the board keeps
            // its sets equal to its occupied squares whatever the position.
            None => unsafe { core::hint::unreachable_unchecked() },
        };
        let bit = Bitboard::from_square(sq).lanes();
        let k = &mut kinds[piece.kind.index()];
        *k = or(*k, bit);
        let p = u64::from(piece.promoted);
        promoted = or(promoted, [bit[0] * p, bit[1] * p]);
    }
    (kinds, promoted)
}

/// The colour bits of the pieces in hand, from bit 0: for each kind in
/// [`HAND_ORDER`], black's copies as zeros, then white's as ones.
///
/// The runs' ends are prefix sums of the counts, taken for all kinds at once
/// with one multiply over the counts as bytes, so no run waits on the one
/// before it. Every operation wraps: out of the layout's shape the bits are
/// unspecified, but nothing overflows.
#[inline(always)]
fn hand_colours(black: &Hand, white: &Hand) -> u64 {
    // HAND_ORDER is the index order, so byte k of these is kind k's count.
    let bytes = |h: &Hand| {
        let mut b = [0; 8];
        b[..7].copy_from_slice(&h.counts());
        u64::from_le_bytes(b)
    };
    let (b, w) = (bytes(black), bytes(white));
    // Within the shape, byte k is the copies of kinds up to k in both hands,
    // at most 38: no byte carries into the next.
    let end = b.wrapping_add(w).wrapping_mul(0x0101_0101_0101_0101);
    let start = end.wrapping_sub(w);
    let mut bits = 0u64;
    for k in 0..HAND_ORDER.len() {
        let (s, e) = ((start >> (8 * k)) & 0xff, (end >> (8 * k)) & 0xff);
        bits = bits.wrapping_add(
            1u64.wrapping_shl(e as u32)
                .wrapping_sub(1u64.wrapping_shl(s as u32)),
        );
    }
    bits
}

/// What the pack reads off the board: the piece sets, in lanes.
pub(crate) struct BoardSets {
    pub(crate) occupied: [u64; 2],
    pub(crate) kings: [u64; 2],
    pub(crate) white: [u64; 2],
    /// Indexed by [`PieceKind::index`]; the king's entry is empty.
    pub(crate) kinds: [[u64; 2]; PieceKind::COUNT],
    pub(crate) promoted: [u64; 2],
}

#[inline(always)]
pub(crate) fn board_sets(board: &Board) -> BoardSets {
    let (kinds, promoted) = kind_sets(board);
    BoardSets {
        occupied: board.occupied().lanes(),
        kings: pattern(board, pat::KING),
        white: board.pieces_color(Color::White).lanes(),
        kinds,
        promoted,
    }
}

/// The fields with one bit per piece, each from bit 0, the colour field
/// without the pieces in hand.
pub(crate) struct PieceFields {
    pub(crate) promoted: u64,
    pub(crate) types: [u64; 5],
    pub(crate) colour: u64,
}

/// The per-piece fields of the board `s`, gathered lane by lane with `pext`.
#[inline(always)]
pub(crate) fn piece_fields(s: &BoardSets) -> PieceFields {
    let pieces = xor(s.occupied, s.kings);
    let non_pawns = xor(pieces, s.kinds[PieceKind::Pawn.index()]);
    let gold = s.kinds[PieceKind::Gold.index()];

    // Every type field but the first is indexed by the non-pawn pieces; the
    // lance is the one whose bits are all clear there.
    let knight_bits = gather(s.kinds[PieceKind::Knight.index()], non_pawns);
    let silver_bits = gather(s.kinds[PieceKind::Silver.index()], non_pawns);
    let bishop_bits = gather(s.kinds[PieceKind::Bishop.index()], non_pawns);
    let rook_bits = gather(s.kinds[PieceKind::Rook.index()], non_pawns);
    let gold_bits = gather(gold, non_pawns);
    let major_bits = bishop_bits | rook_bits;
    let type_3_index = major_bits | gold_bits;
    PieceFields {
        promoted: gather(s.promoted, xor(pieces, gold)),
        types: [
            gather(non_pawns, pieces),
            silver_bits | type_3_index,
            knight_bits | type_3_index,
            pext(major_bits, type_3_index),
            pext(rook_bits, major_bits),
        ],
        colour: gather(s.white, pieces),
    }
}

/// The four words of the SSPFv1 value of `pos`, as [`sspf_pack`] describes.
#[inline(always)]
pub(crate) fn pack_words(pos: &Position) -> [u64; 4] {
    let s = board_sets(pos.board());
    assemble(pos, &s, &piece_fields(&s))
}

/// The four words of the SSPFv1 value of `pos`, whose board is `s` and whose
/// per-piece fields are `f`.
#[inline(always)]
pub(crate) fn assemble(pos: &Position, s: &BoardSets, f: &PieceFields) -> [u64; 4] {
    let board = pos.board();
    let (occupied, kings) = (s.occupied, s.kings);
    let [type_0, type_1, type_2, type_3, type_4] = f.types;
    let colour = f.colour
        | hand_colours(pos.hand(Color::Black), pos.hand(Color::White))
            .wrapping_shl(popcount(xor(occupied, kings)));

    let not_kings = [!kings[0] & LANE0, !kings[1] & LANE1];
    let low_squares = not_kings[0].count_ones();
    let occupied_low = pext(occupied[0], not_kings[0]);
    let occupied_high = pext(occupied[1], not_kings[1]);
    // Without a king of a colour this is a square all the same.
    let black_king = u64::from(board.king_square_or_last(Color::Black).index());
    let white_king = u64::from(board.king_square_or_last(Color::White).index());

    [
        (occupied_low | occupied_high << low_squares) << 1 | pos.side_to_move().index() as u64,
        occupied_high >> (63 - low_squares)
            | black_king << 16
            | white_king << 23
            | f.promoted << 30,
        type_0 | type_1 << 38 | type_2 << 58,
        type_2 >> 6 | type_3 << 14 | type_4 << 22 | colour << 26,
    ]
}

/// The SSPFv1 bytes of `pos`.
///
/// For this program's own positions: `pos` has one king a side and exactly
/// the pieces of one set, on the board or in hand — the even game and every
/// position legal moves lead to from it — and nothing of that is checked
/// here. A position from outside goes through [`sspf_pack_checked`].
///
/// On a position without that shape (a missing or an extra king, more or
/// fewer of a kind than one set, a handicap position) the bytes are
/// unspecified: they may read back as another position or be refused by
/// [`position_from_sspf`]. The call still returns, in every build: it does
/// not panic, and its behaviour is defined.
pub fn sspf_pack(pos: &Position) -> Sspf {
    bytes_of(pack_words(pos))
}

/// [`sspf_pack`] for a position from outside the program: the shape the
/// layout covers — one king a side and exactly the pieces of one set — is
/// checked first, and a position without it is refused.
pub fn sspf_pack_checked(pos: &Position) -> Result<Sspf, SspfError> {
    check_shape(pos)?;
    Ok(sspf_pack(pos))
}

/// One king a side, and exactly one set of every other kind on the board and
/// in the hands together.
///
/// The board's counts are the popcounts of its piece sets, but for the gold
/// pattern's set, which holds the golds and the promoted pawns, lances,
/// knights and silvers together: its few squares are read one by one.
fn check_shape(pos: &Position) -> Result<(), SspfError> {
    let board = pos.board();
    for color in [Color::Black, Color::White] {
        match board.pieces_pattern(color, pat::KING).popcount() {
            0 => return Err(SspfError::MissingKing(color)),
            1 => {}
            _ => return Err(SspfError::ExtraKing(color)),
        }
    }
    let both = |p: usize| {
        (board.pieces_pattern(Color::Black, p) | board.pieces_pattern(Color::White, p)).popcount()
    };
    let mut counts = [0u32; PieceKind::COUNT];
    counts[PieceKind::Pawn.index()] = both(pat::PAWN);
    counts[PieceKind::Lance.index()] = both(pat::LANCE);
    counts[PieceKind::Knight.index()] = both(pat::KNIGHT);
    counts[PieceKind::Silver.index()] = both(pat::SILVER);
    counts[PieceKind::Bishop.index()] = both(pat::BISHOP) + both(pat::HORSE);
    counts[PieceKind::Rook.index()] = both(pat::ROOK) + both(pat::DRAGON);
    let golds = board.pieces_pattern(Color::Black, pat::GOLD)
        | board.pieces_pattern(Color::White, pat::GOLD);
    for sq in golds.squares() {
        if let Some(piece) = board.get(sq) {
            counts[piece.kind.index()] += 1;
        }
    }
    let (black, white) = (
        pos.hand(Color::Black).counts(),
        pos.hand(Color::White).counts(),
    );
    for kind in HAND_ORDER {
        let k = kind.index();
        let total = counts[k] + u32::from(black[k]) + u32::from(white[k]);
        let set = u32::from(SET[k]);
        if total > set {
            return Err(SspfError::TooMany(kind));
        }
        if total < set {
            return Err(SspfError::TooFew(kind));
        }
    }
    Ok(())
}

#[inline(always)]
pub(crate) fn bytes_of(w: [u64; 4]) -> Sspf {
    let mut out = [0; SSPF_LEN];
    for (chunk, word) in out.as_chunks_mut::<8>().0.iter_mut().zip(w) {
        *chunk = word.to_le_bytes();
    }
    out
}

#[inline(always)]
pub(crate) fn words_of(bytes: &Sspf) -> [u64; 4] {
    let mut w = [0u64; 4];
    for (word, chunk) in w.iter_mut().zip(bytes.as_chunks::<8>().0) {
        *word = u64::from_le_bytes(*chunk);
    }
    w
}

/// Why a position cannot be packed, or bytes are not the SSPFv1 value of a
/// position with one king a side and one set of pieces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SspfError {
    /// A king-square field reads 81 or more.
    KingSquare { color: Color, field: u8 },
    /// Both king-square fields name the same square.
    KingSquaresCollide(u8),
    /// More of a kind than one set has: on the board, when reading bytes; on
    /// the board and in the hands, when packing a position.
    TooMany(PieceKind),
    /// A bit past the end of a field's used part is set.
    Padding,
    /// The position to pack has no king of this colour.
    MissingKing(Color),
    /// The position to pack has more than one king of this colour.
    ExtraKing(Color),
    /// The position to pack holds fewer of a kind than one set, on the board
    /// and in the hands together (a handicap position, for one).
    TooFew(PieceKind),
}

impl fmt::Display for SspfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            SspfError::KingSquare { color, field } => {
                write!(f, "{color:?} king-square field {field} is not a square")
            }
            SspfError::KingSquaresCollide(sq) => {
                write!(f, "both kings are on square {sq}")
            }
            SspfError::TooMany(kind) => {
                write!(f, "the position holds more {kind:?} than one set has")
            }
            SspfError::Padding => write!(f, "a padding bit is set"),
            SspfError::MissingKing(color) => write!(f, "{color:?} has no king"),
            SspfError::ExtraKing(color) => write!(f, "{color:?} has more than one king"),
            SspfError::TooFew(kind) => {
                write!(f, "the position holds fewer {kind:?} than one set has")
            }
        }
    }
}

impl std::error::Error for SspfError {}

/// The king square in the 7-bit field at `shift` of `word`.
#[inline(always)]
fn king_square(word: u64, shift: u32, color: Color) -> Result<Square, SspfError> {
    let field = ((word >> shift) & 0x7f) as u8;
    Square::from_index(field).ok_or(SspfError::KingSquare { color, field })
}

/// The position whose SSPFv1 bytes are `bytes`.
///
/// The bytes may come from anywhere, so they are checked: both king squares
/// on the board and apart, no more of a kind on the board than one set has,
/// and every padding bit clear. Within a kind, the colour bits of the pieces
/// in hand may come in any order, as the format allows. Nothing about
/// legality beyond that is checked, as for any position read in. No 32 bytes
/// make it panic.
///
/// The move count is not part of the bytes, so the result carries ply 1. The
/// keys and the board's piece sets are rebuilt, so the result is the same as
/// the position parsed from SFEN.
pub fn position_from_sspf(bytes: &Sspf) -> Result<Position, SspfError> {
    decode(bytes).map(|d| build(&d))
}

/// A position read from SSPFv1 bytes, before it is built: the board as piece
/// sets in lanes, and the hands as counts.
pub(crate) struct Decoded {
    side_to_move: Color,
    /// Indexed by [`Color::index`].
    kings: [Square; 2],
    /// The board's non-king pieces of each base kind, indexed by
    /// [`PieceKind::index`]; the king's entry is empty.
    sets: [[u64; 2]; PieceKind::COUNT],
    white: [u64; 2],
    promoted: [u64; 2],
    /// Indexed by [`Color::index`], then by [`PieceKind::index`].
    hands: [[u8; 7]; 2],
}

/// `bytes` checked and read into piece sets and hand counts, as
/// [`position_from_sspf`] describes.
#[inline(always)]
pub(crate) fn decode(bytes: &Sspf) -> Result<Decoded, SspfError> {
    let w = words_of(bytes);

    let black_king = king_square(w[1], 16, Color::Black)?;
    let white_king = king_square(w[1], 23, Color::White)?;
    if black_king == white_king {
        return Err(SspfError::KingSquaresCollide(black_king.index()));
    }
    let kings = or(
        Bitboard::from_square(black_king).lanes(),
        Bitboard::from_square(white_king).lanes(),
    );
    let not_kings = [!kings[0] & LANE0, !kings[1] & LANE1];
    // Two distinct kings leave 61 to 63 squares in the first lane.
    let low_squares = not_kings[0].count_ones();
    let occupied_field = [
        w[0] >> 1 | w[1] << 63,
        (w[1] >> 1) & low(OCCUPIED_BITS - 64),
    ];
    let occupied_high = occupied_field[0] >> low_squares | occupied_field[1] << (64 - low_squares);
    let pieces = [
        pdep(occupied_field[0], not_kings[0]),
        pdep(occupied_high, not_kings[1]),
    ];

    let promoted_field = (w[1] >> 30) & low(PROMOTED_BITS);
    let type_0 = w[2] & low(PIECE_BITS);
    let type_1 = (w[2] >> 38) & low(TYPE_1_BITS);
    let type_2 = (w[2] >> 58 | w[3] << 6) & low(TYPE_1_BITS);
    let type_3 = (w[3] >> 14) & low(TYPE_3_BITS);
    let type_4 = (w[3] >> 22) & low(TYPE_4_BITS);
    let colour = w[3] >> 26;

    let non_pawns = scatter(type_0, pieces);
    let pawns = xor(pieces, non_pawns);
    let bit_1 = scatter(type_1, non_pawns);
    let bit_2 = scatter(type_2, non_pawns);
    let lances = xor(non_pawns, or(bit_1, bit_2));
    let both = and(bit_1, bit_2);
    let knights = xor(bit_2, both);
    let silvers = xor(bit_1, both);
    let majors = scatter(type_3, both);
    let rooks = scatter(type_4, majors);
    let golds = xor(both, majors);
    let bishops = xor(majors, rooks);
    let promoted = scatter(promoted_field, xor(pieces, golds));

    let mut sets = [[0; 2]; PieceKind::COUNT];
    sets[PieceKind::Pawn.index()] = pawns;
    sets[PieceKind::Lance.index()] = lances;
    sets[PieceKind::Knight.index()] = knights;
    sets[PieceKind::Silver.index()] = silvers;
    sets[PieceKind::Gold.index()] = golds;
    sets[PieceKind::Bishop.index()] = bishops;
    sets[PieceKind::Rook.index()] = rooks;
    let mut in_hand = [0u8; 7];
    for k in HAND_ORDER {
        let on_board = popcount(sets[k.index()]);
        if on_board > u32::from(SET[k.index()]) {
            return Err(SspfError::TooMany(k));
        }
        in_hand[k.index()] = SET[k.index()] - on_board as u8;
    }

    // With no kind over its count, the board holds at most 38 pieces, 20 of
    // them non-pawns, 8 of those golds or majors and 4 of those majors, so
    // every count below is a field width or less.
    let n_pieces = popcount(pieces);
    let n_non_pawns = popcount(non_pawns);
    let n_both = popcount(both);
    let n_majors = popcount(majors);
    let n_promotable = n_pieces - popcount(golds);
    if type_0 >> n_pieces != 0
        || type_1 >> n_non_pawns != 0
        || type_2 >> n_non_pawns != 0
        || type_3 >> n_both != 0
        || type_4 >> n_majors != 0
        || promoted_field >> n_promotable != 0
    {
        return Err(SspfError::Padding);
    }

    let white = scatter(colour, pieces);
    let mut hand_colour = colour >> n_pieces;
    let mut white_hand = [0u8; 7];
    for k in HAND_ORDER {
        let n = u32::from(in_hand[k.index()]);
        white_hand[k.index()] = (hand_colour & low(n)).count_ones() as u8;
        hand_colour >>= n;
    }
    let mut black_hand = in_hand;
    for (b, w) in black_hand.iter_mut().zip(white_hand) {
        *b -= w;
    }

    Ok(Decoded {
        side_to_move: if w[0] & 1 == 0 {
            Color::Black
        } else {
            Color::White
        },
        kings: [black_king, white_king],
        sets,
        white,
        promoted,
        hands: [black_hand, white_hand],
    })
}

/// The position `d` describes, with its keys and the board's piece sets.
#[inline(always)]
pub(crate) fn build(d: &Decoded) -> Position {
    let mut pos = Position::empty();
    {
        let mut board = pos.board_mut();
        for color in [Color::Black, Color::White] {
            board.set(
                d.kings[color.index()],
                Some(Piece::new(PieceKind::King, color)),
            );
        }
        let white = Bitboard::from_lanes(d.white);
        let promoted = Bitboard::from_lanes(d.promoted);
        for k in HAND_ORDER {
            for sq in Bitboard::from_lanes(d.sets[k.index()]).squares() {
                let color = if white.test(sq) {
                    Color::White
                } else {
                    Color::Black
                };
                board.set(
                    sq,
                    Some(Piece {
                        kind: k,
                        color,
                        promoted: promoted.test(sq),
                    }),
                );
            }
        }
    }
    for color in [Color::Black, Color::White] {
        *pos.hand_mut(color) = Hand::from_counts(d.hands[color.index()]);
    }
    if d.side_to_move == Color::White {
        pos.set_side_to_move(Color::White);
    }
    pos.refresh_keys();
    pos
}

/// The low `n` bits of `x` in reverse order, for `n` at most 63; the bits of
/// `x` from `n` up are dropped.
#[inline(always)]
fn reversed(x: u64, n: u32) -> u64 {
    (x.reverse_bits() >> 1).wrapping_shr(63u32.wrapping_sub(n))
}

/// Bits `0..n`, wrapping for `n` past 63.
#[inline(always)]
fn low_wrapping(n: u32) -> u64 {
    1u64.wrapping_shl(n).wrapping_sub(1)
}

/// The SSPFv1 bytes of the colour-flipped position of `bytes`: the board
/// turned 180 degrees (square `s` to `80 − s`), every piece's colour swapped,
/// the hands exchanged and the other side to move.
///
/// Computed on the 256 bits, without building a position. The flip reverses
/// board order, so the occupied field and every per-piece field is reversed
/// within its used length, the board part of the colour field is reversed and
/// complemented, and each kind's run in the hand part is written again,
/// black's copies first. The used lengths are counted from the type fields
/// with `popcnt`; no `pdep` is needed.
///
/// For bytes [`position_from_sspf`] reads as a position, the result is
/// exactly [`sspf_pack`] of that position flipped, so a table keyed on the
/// bytes finds a position and its flip by the same key either way; applying
/// it twice gives back bytes [`sspf_pack`] wrote. For bytes it refuses, the
/// result is unspecified, and the call still does not panic.
pub fn sspf_flip(bytes: &Sspf) -> Sspf {
    let w = words_of(bytes);

    let occupied = u128::from(w[0] >> 1) | u128::from(w[1] & low(OCCUPIED_BITS - 63)) << 63;
    let occupied_flipped = occupied.reverse_bits() >> (128 - OCCUPIED_BITS);
    let n_pieces = occupied.count_ones();

    let black_king = (w[1] >> 16) & 0x7f;
    let white_king = (w[1] >> 23) & 0x7f;
    let last = Square::COUNT as u64 - 1;
    let black_king_flipped = last.wrapping_sub(white_king) & 0x7f;
    let white_king_flipped = last.wrapping_sub(black_king) & 0x7f;

    let promoted = (w[1] >> 30) & low(PROMOTED_BITS);
    let type_0 = w[2] & low(PIECE_BITS);
    let type_1 = (w[2] >> 38) & low(TYPE_1_BITS);
    let type_2 = (w[2] >> 58 | w[3] << 6) & low(TYPE_1_BITS);
    let type_3 = (w[3] >> 14) & low(TYPE_3_BITS);
    let type_4 = (w[3] >> 22) & low(TYPE_4_BITS);
    let colour = w[3] >> 26;

    // The board's count of each kind, from the type code.
    let n_non_pawns = type_0.count_ones();
    let n_both = (type_1 & type_2).count_ones();
    let n_majors = type_3.count_ones();
    let n_rooks = type_4.count_ones();
    let n_golds = n_both.wrapping_sub(n_majors);
    let on_board = [
        n_pieces.wrapping_sub(n_non_pawns),
        n_non_pawns.wrapping_sub((type_1 | type_2).count_ones()),
        (type_2 & !type_1).count_ones(),
        (type_1 & !type_2).count_ones(),
        n_golds,
        n_majors.wrapping_sub(n_rooks),
        n_rooks,
    ];

    let mut colour_flipped = reversed(colour, n_pieces) ^ low_wrapping(n_pieces);
    let mut at = n_pieces;
    for k in HAND_ORDER {
        let n = u32::from(SET[k.index()]).wrapping_sub(on_board[k.index()]);
        let whites = (colour.wrapping_shr(at) & low_wrapping(n)).count_ones();
        // The other side's copies: as many blacks as there were whites.
        colour_flipped |= (low_wrapping(n) & !low_wrapping(whites)).wrapping_shl(at);
        at = at.wrapping_add(n);
    }

    let promoted_flipped = reversed(promoted, n_pieces.wrapping_sub(n_golds));
    let type_0_flipped = reversed(type_0, n_pieces);
    let type_1_flipped = reversed(type_1, n_non_pawns);
    let type_2_flipped = reversed(type_2, n_non_pawns);
    let type_3_flipped = reversed(type_3, n_both);
    let type_4_flipped = reversed(type_4, n_majors);

    bytes_of([
        (occupied_flipped as u64) << 1 | ((w[0] & 1) ^ 1),
        (occupied_flipped >> 63) as u64
            | black_king_flipped << 16
            | white_king_flipped << 23
            | promoted_flipped << 30,
        type_0_flipped | type_1_flipped << 38 | type_2_flipped << 58,
        type_2_flipped >> 6 | type_3_flipped << 14 | type_4_flipped << 22 | colour_flipped << 26,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bit-by-bit forms, which a build without BMI2 uses, give what the
    /// instructions give (on a BMI2 build; elsewhere both sides are the
    /// portable form).
    #[test]
    fn portable_pext_and_pdep_agree_with_the_instructions() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };
        for _ in 0..if cfg!(miri) { 64 } else { 10_000 } {
            let (x, mask) = (next(), next() & next());
            assert_eq!(pext_portable(x, mask), pext(x, mask));
            assert_eq!(pdep_portable(x, mask), pdep(x, mask));
            assert_eq!(
                pext_portable(pdep_portable(x, mask), mask),
                x & low_wrapping(mask.count_ones())
            );
        }
        for (x, mask) in [
            (0, 0),
            (u64::MAX, 0),
            (u64::MAX, u64::MAX),
            (1 << 63, 1 << 63),
        ] {
            assert_eq!(pext_portable(x, mask), pext(x, mask));
            assert_eq!(pdep_portable(x, mask), pdep(x, mask));
        }
    }
}
