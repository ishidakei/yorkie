//! Packed 32-bit move encoding.
//!
//! The bit layout matches the reference's exactly, so that move encodings
//! round-trip through TT entries unchanged.
//!
//! ```text
//! bit:  31         21 20    16 15 14 13         7 6          0
//!        │   zero   │ piece  │ P│ D│  from / pt  │     to     │
//!        └──────────┴────────┴──┴──┴─────────────┴────────────┘
//!
//! Bits  0..6   (7 bits): to-square, 0..80 (Square::index)
//! Bits  7..13  (7 bits): from-square 0..80 for board moves;
//!                        OR YaneuraOu PieceType code (1..7) for drops
//! Bit   14            : DROP flag (1 = drop, 0 = board move)
//! Bit   15            : PROMOTE flag (1 = promote, 0 = no promote)
//! Bits 16..20  (5 bits): YaneuraOu Piece code of the piece at `to`
//!                        AFTER the move (the promoted form when PROMOTE=1).
//!                        PAWN=1 .. KING=8; +PIECE_PROMOTE(8); +PIECE_WHITE(16).
//! Bits 21..31         : zero.
//! ```
//!
//! [`PieceKind`] disagrees with the reference's `PieceType` ordering — it puts
//! `Gold` between `Silver` and `Bishop` — so `PIECE_KIND_TO_REF` and its
//! inverse `REF_TO_PIECE_KIND` translate between them.

use core::num::{NonZeroU16, NonZeroU32};

use crate::color::Color;
use crate::piece::{Piece, PieceKind};
use crate::position::Position;
use crate::square::Square;
use crate::text::TextWriter;

/// Reference flag: drop (`MOVE_DROP`).
const FLAG_DROP: u32 = 1 << 14;
/// Reference flag: promote (`MOVE_PROMOTE`).
const FLAG_PROMOTE: u32 = 1 << 15;
/// Reference offset: PIECE_PROMOTE.
const PIECE_PROMOTE: u32 = 8;
/// Reference offset: PIECE_WHITE.
const PIECE_WHITE: u32 = 16;

/// Map our `PieceKind` discriminant to the reference's `PieceType` code (1..8).
const PIECE_KIND_TO_REF: [u32; 8] = [
    1, // Pawn
    2, // Lance
    3, // Knight
    4, // Silver
    7, // Gold
    5, // Bishop
    6, // Rook
    8, // King
];

/// Inverse of [`PIECE_KIND_TO_REF`], indexed by the reference 4-bit `PieceType`
/// code (`pc & 0x0F`). Yields `(PieceKind, promoted)`. `None` for unused codes
/// (`0` = NO_PIECE_TYPE; `15` = a non-move special value in the reference).
pub(crate) const REF_TO_PIECE_KIND: [Option<(PieceKind, bool)>; 16] = [
    None,                             // 0  NO_PIECE_TYPE
    Some((PieceKind::Pawn, false)),   // 1  PAWN
    Some((PieceKind::Lance, false)),  // 2  LANCE
    Some((PieceKind::Knight, false)), // 3  KNIGHT
    Some((PieceKind::Silver, false)), // 4  SILVER
    Some((PieceKind::Bishop, false)), // 5  BISHOP
    Some((PieceKind::Rook, false)),   // 6  ROOK
    Some((PieceKind::Gold, false)),   // 7  GOLD
    Some((PieceKind::King, false)),   // 8  KING
    Some((PieceKind::Pawn, true)),    // 9  PRO_PAWN
    Some((PieceKind::Lance, true)),   // 10 PRO_LANCE
    Some((PieceKind::Knight, true)),  // 11 PRO_KNIGHT
    Some((PieceKind::Silver, true)),  // 12 PRO_SILVER
    Some((PieceKind::Bishop, true)),  // 13 HORSE
    Some((PieceKind::Rook, true)),    // 14 DRAGON
    None,                             // 15 (B_GOLDS / W_GOLDS — never on a Move)
];

const fn piece_to_ref_code(piece: Piece) -> u32 {
    let pt = PIECE_KIND_TO_REF[piece.kind.index()];
    let promote_bit = if piece.promoted { PIECE_PROMOTE } else { 0 };
    let color_bit = match piece.color {
        Color::Black => 0,
        Color::White => PIECE_WHITE,
    };
    pt | promote_bit | color_bit
}

/// Packed 32-bit move whose bit layout matches the YaneuraOu reference.
///
/// The reference's `MOVE_NONE` is the all-zero pattern and every other value
/// it defines — a real move, `MOVE_NULL`, `MOVE_RESIGN`, `MOVE_WIN` — sets at
/// least one bit, so "no move" is spelled `Option<Move>` here rather than as a
/// sentinel value. The wrapper is transparent over [`NonZeroU32`], which makes
/// `Option<Move>` four bytes wide and its `is_none()` the same
/// compare-against-zero the reference writes by hand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Move(NonZeroU32);

const _: () = assert!(size_of::<Move>() == 4);
const _: () = assert!(size_of::<Option<Move>>() == 4);

/// The packed value of a constructed move. Every constructor sets the
/// piece-code field (bits 16..20), whose `PieceType` part is at least `PAWN`,
/// so the result is never the zero pattern the niche claims.
const fn packed(bits: u32) -> NonZeroU32 {
    match NonZeroU32::new(bits) {
        Some(v) => v,
        None => panic!("a constructed move always sets its piece-code field"),
    }
}

impl Move {
    /// `MOVE_NULL` — null-move sentinel (`(1 << 7) + 1`).
    pub const fn null() -> Self {
        Self(packed((1 << 7) + 1))
    }

    /// `MOVE_RESIGN` — resignation sentinel (`(2 << 7) + 2`).
    pub const fn resign() -> Self {
        Self(packed((2 << 7) + 2))
    }

    /// `MOVE_WIN` — declaration-of-win sentinel (`(3 << 7) + 3`).
    pub const fn win() -> Self {
        Self(packed((3 << 7) + 3))
    }

    /// Construct a board move (no promotion). `piece` is the piece on `from`
    /// before (and on `to` after) the move.
    pub fn make(from: Square, to: Square, piece: Piece) -> Self {
        let bits =
            (to.index() as u32) | ((from.index() as u32) << 7) | (piece_to_ref_code(piece) << 16);
        Self(packed(bits))
    }

    /// Construct a board move with promotion. `piece` is the unpromoted piece
    /// on `from`; the upper-bits Piece is stored as the promoted form.
    pub fn make_promote(from: Square, to: Square, piece: Piece) -> Self {
        let promoted_code = piece_to_ref_code(piece) | PIECE_PROMOTE;
        let bits = (to.index() as u32)
            | ((from.index() as u32) << 7)
            | FLAG_PROMOTE
            | (promoted_code << 16);
        Self(packed(bits))
    }

    /// Construct a drop. A king drop is illegal in shogi, but the encoding
    /// does not enforce that.
    pub fn make_drop(kind: PieceKind, color: Color, to: Square) -> Self {
        let pt = PIECE_KIND_TO_REF[kind.index()];
        let color_bit = match color {
            Color::Black => 0,
            Color::White => PIECE_WHITE,
        };
        let bits = (to.index() as u32) | (pt << 7) | FLAG_DROP | ((pt | color_bit) << 16);
        Self(packed(bits))
    }

    /// Wrap a raw u32 (e.g. one read from a TT entry) without translation.
    /// `0` is `MOVE_NONE` and so has no [`Move`] to wrap.
    pub const fn from_bits(bits: u32) -> Option<Self> {
        match NonZeroU32::new(bits) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Raw 32-bit representation.
    pub const fn to_bits(self) -> u32 {
        self.0.get()
    }

    /// The 16-bit move fragment (`Move16`): the packed move without its upper
    /// piece-code bits. This is what a `.ybb` opening book stores per move.
    ///
    /// The fragment of a move whose `from` and `to` fields differ — every move
    /// the generators produce, and every sentinel the reference defines — is
    /// itself non-zero; the raw form is what the file and table formats hold,
    /// so it is what this returns.
    pub const fn move16(self) -> u16 {
        (self.to_bits() & 0xFFFF) as u16
    }

    /// [`Self::move16`] as the storable fragment, `None` where the low half is
    /// all zeros and so indistinguishable from "no move" in a table.
    pub const fn move16_stored(self) -> Option<NonZeroU16> {
        NonZeroU16::new(self.move16())
    }

    /// Drop flag (bit 14).
    pub const fn is_drop(self) -> bool {
        (self.to_bits() & FLAG_DROP) != 0
    }

    /// Promote flag (bit 15).
    pub const fn is_promote(self) -> bool {
        (self.to_bits() & FLAG_PROMOTE) != 0
    }

    /// Reference's `is_ok` predicate. False for `MOVE_NULL/RESIGN/WIN` (and,
    /// where the reference would hold `MOVE_NONE`, there is no `Move` at all),
    /// true for any move constructed via [`make`](Self::make),
    /// [`make_promote`](Self::make_promote), or [`make_drop`](Self::make_drop).
    pub const fn is_ok(self) -> bool {
        (self.to_bits() >> 7) != (self.to_bits() & 0x7f)
    }

    /// Destination square. Always present.
    ///
    /// # Panics
    /// Panics if the encoded `to` index is out of range; this cannot happen
    /// for a `Move` produced by the constructors in this module.
    pub const fn to_sq(self) -> Square {
        Square::from_index((self.to_bits() & 0x7f) as u8).expect("Move::to_sq: malformed move data")
    }

    /// Origin square. Only valid for non-drop moves.
    ///
    /// # Panics
    /// Panics if `self.is_drop()` (the bits hold a `PieceType` code, not a
    /// square) or if the encoded `from` index is out of range.
    pub const fn from_sq(self) -> Square {
        debug_assert!(!self.is_drop(), "Move::from_sq called on a drop");
        Square::from_index(((self.to_bits() >> 7) & 0x7f) as u8)
            .expect("Move::from_sq: malformed move data")
    }

    /// Piece kind being dropped, or `None` for a non-drop or a torn fragment
    /// whose piece field is not a bare droppable code.
    ///
    /// Total over every bit pattern, so it is the safe accessor for
    /// [`Position::to_move`] to consume a possibly-torn TT fragment. A genuine
    /// drop always stores a droppable code, so it rejects only what the
    /// reference trusts never to appear.
    pub fn dropped_piece_kind_checked(self) -> Option<PieceKind> {
        if !self.is_drop() {
            return None;
        }
        let field = ((self.to_bits() >> 7) & 0x7f) as usize;
        if !(1..=7).contains(&field) {
            return None;
        }
        REF_TO_PIECE_KIND[field].map(|(kind, _)| kind)
    }

    /// Piece kind being dropped. Only valid for drops.
    ///
    /// # Panics
    /// Panics if `!self.is_drop()` or if the encoded code is not 1..=7.
    pub const fn dropped_piece_kind(self) -> PieceKind {
        debug_assert!(
            self.is_drop(),
            "Move::dropped_piece_kind called on a non-drop"
        );
        let code = ((self.to_bits() >> 7) & 0x7f) as usize;
        REF_TO_PIECE_KIND[code & 0x0F]
            .expect("Move::dropped_piece_kind: malformed move data")
            .0
    }

    /// The reference's 4-bit `PieceType` code of the piece occupying `to`
    /// *after* the move ([`REF_TO_PIECE_KIND`]'s index), colour left out.
    #[inline(always)]
    pub(crate) const fn piece_code_after(self) -> usize {
        ((self.to_bits() >> 16) & 0x0F) as usize
    }

    /// The same code for the piece before the move: a promotion's code with
    /// its promotion bit cleared.
    #[inline(always)]
    pub(crate) const fn piece_code_before(self) -> usize {
        self.piece_code_after() ^ ((self.is_promote() as usize) * PIECE_PROMOTE as usize)
    }

    /// Piece occupying `to` *after* the move (promoted form when
    /// `is_promote()`).
    ///
    /// # Panics
    /// Panics if the upper 5 bits encode an invalid piece (e.g. on
    /// `MOVE_NONE`, where they are zero).
    pub const fn moved_piece_after(self) -> Piece {
        let code = (self.to_bits() >> 16) & 0x1F;
        let color = if (code & PIECE_WHITE) != 0 {
            Color::White
        } else {
            Color::Black
        };
        let pt_bits = (code & 0x0F) as usize;
        let (kind, promoted) =
            REF_TO_PIECE_KIND[pt_bits].expect("Move::moved_piece_after: malformed move data");
        Piece {
            kind,
            color,
            promoted,
        }
    }
}

/// Flip a 16-bit move fragment to the one that plays the identical move on the
/// board rotated 180° (`flip_move`). A drop keeps its dropped-piece code and
/// flips only the to-square.
///
/// The result is a raw fragment that must still be widened against the real
/// position's legal moves. Fields are masked to 7 bits, so a malformed input
/// simply fails to widen rather than producing out-of-layout bits.
pub const fn flip_move16(m: u16) -> u16 {
    const TO_MASK: u16 = 0x7f;
    let to = m & TO_MASK;
    let flip_to = (80u16.wrapping_sub(to)) & TO_MASK;
    if (m & (FLAG_DROP as u16)) != 0 {
        // Drop: bits 7..13 hold the dropped-piece code, not a square — keep it.
        let pt = (m >> 7) & TO_MASK;
        flip_to | (pt << 7) | (FLAG_DROP as u16)
    } else {
        let from = (m >> 7) & TO_MASK;
        let flip_from = (80u16.wrapping_sub(from)) & TO_MASK;
        let promote = m & (FLAG_PROMOTE as u16);
        flip_to | (flip_from << 7) | promote
    }
}

/// Parse a USI move's text such as `7g7f`, `8h2b+` or `P*5e` into a [`Move`].
///
/// USI files run `1..=9` with file `1` on the right from Black's view, and
/// ranks `a..=i` with rank `a` at the top; internal coordinates are both
/// zero-based, matching the SFEN parser in [`crate::sfen`].
///
/// `pos` supplies the moving piece and the side to move. Legality is the
/// caller's concern: this only decodes syntactically well-formed text.
pub fn parse_usi_move(bytes: &[u8], pos: &Position) -> Result<Move, UsiMoveParseError> {
    if bytes.is_empty() {
        return Err(UsiMoveParseError::Empty);
    }

    if bytes.len() == 4 && bytes[1] == b'*' {
        let kind = parse_drop_piece(bytes[0])?;
        let to = parse_square(bytes[2], bytes[3])?;
        return Ok(Move::make_drop(kind, pos.side_to_move(), to));
    }

    if bytes.len() != 4 && bytes.len() != 5 {
        return Err(UsiMoveParseError::InvalidLength(bytes.len()));
    }

    let from = parse_square(bytes[0], bytes[1])?;
    let to = parse_square(bytes[2], bytes[3])?;
    let promote = match bytes.get(4) {
        None => false,
        Some(b'+') => true,
        Some(&b) => return Err(UsiMoveParseError::InvalidPromotionMarker(b)),
    };

    let piece = pos
        .board()
        .get(from)
        .ok_or(UsiMoveParseError::EmptyFromSquare)?;

    if promote {
        if piece.promoted {
            return Err(UsiMoveParseError::PromoteAlreadyPromoted);
        }
        Ok(Move::make_promote(from, to, piece))
    } else {
        Ok(Move::make(from, to, piece))
    }
}

/// The longest USI move text: two squares and the promotion marker.
pub const MAX_USI_MOVE_LEN: usize = 5;

/// A stack buffer one USI move is written into.
///
/// The text of a move is at most [`MAX_USI_MOVE_LEN`] bytes wide, so a caller
/// that needs it only for as long as it takes to write it out borrows those
/// bytes from here rather than owning a buffer per move.
pub struct UsiMoveBuf {
    bytes: [u8; MAX_USI_MOVE_LEN],
    len: usize,
}

impl UsiMoveBuf {
    pub const fn new() -> Self {
        Self {
            bytes: [0; MAX_USI_MOVE_LEN],
            len: 0,
        }
    }

    /// Write `m` into this buffer and return the text — the inverse of
    /// [`parse_usi_move`].
    ///
    /// Behaviour on a non-move sentinel is unspecified: those values encode no
    /// square or piece in the layout this decodes.
    ///
    /// # Panics
    /// Panics on a king drop, which USI has no notation for.
    pub fn format(&mut self, m: Move) -> &[u8] {
        self.len = 0;
        if m.is_drop() {
            self.push(drop_letter(m.dropped_piece_kind()));
            self.push(b'*');
        } else {
            let from = m.from_sq();
            self.push(file_to_usi(from.file()));
            self.push(rank_to_usi(from.rank()));
        }
        let to = m.to_sq();
        self.push(file_to_usi(to.file()));
        self.push(rank_to_usi(to.rank()));
        // A drop is never a promotion, and `is_promote` reads a bit the drop
        // encoding uses for something else.
        if !m.is_drop() && m.is_promote() {
            self.push(b'+');
        }
        &self.bytes[..self.len]
    }

    fn push(&mut self, byte: u8) {
        self.bytes[self.len] = byte;
        self.len += 1;
    }
}

impl Default for UsiMoveBuf {
    fn default() -> Self {
        Self::new()
    }
}

/// Append `m`'s USI text to `out`, for a caller composing a longer line — a PV,
/// a `bestmove` reply — around it.
///
/// # Panics
/// Panics on a king drop, as [`UsiMoveBuf::format`] does.
pub fn write_usi_move(m: Move, out: &mut TextWriter<'_>) {
    let mut buf = UsiMoveBuf::new();
    out.bytes(buf.format(m));
}

fn drop_letter(kind: PieceKind) -> u8 {
    match kind {
        PieceKind::Pawn => b'P',
        PieceKind::Lance => b'L',
        PieceKind::Knight => b'N',
        PieceKind::Silver => b'S',
        PieceKind::Gold => b'G',
        PieceKind::Bishop => b'B',
        PieceKind::Rook => b'R',
        // USI has no king-drop notation, and movegen never produces one, so
        // treating this as malformed input would mask a bug.
        PieceKind::King => panic!("a King drop has no USI representation"),
    }
}

fn file_to_usi(file: u8) -> u8 {
    debug_assert!(file < Square::FILES, "file out of range");
    b'1' + file
}

fn rank_to_usi(rank: u8) -> u8 {
    debug_assert!(rank < Square::RANKS, "rank out of range");
    b'a' + rank
}

fn parse_square(file_byte: u8, rank_byte: u8) -> Result<Square, UsiMoveParseError> {
    if !(b'1'..=b'9').contains(&file_byte) {
        return Err(UsiMoveParseError::InvalidFile(file_byte));
    }
    if !(b'a'..=b'i').contains(&rank_byte) {
        return Err(UsiMoveParseError::InvalidRank(rank_byte));
    }
    let file = file_byte - b'1';
    let rank = rank_byte - b'a';
    Square::new(file, rank).ok_or(UsiMoveParseError::InvalidFile(file_byte))
}

fn parse_drop_piece(byte: u8) -> Result<PieceKind, UsiMoveParseError> {
    match byte {
        b'P' => Ok(PieceKind::Pawn),
        b'L' => Ok(PieceKind::Lance),
        b'N' => Ok(PieceKind::Knight),
        b'S' => Ok(PieceKind::Silver),
        b'G' => Ok(PieceKind::Gold),
        b'B' => Ok(PieceKind::Bishop),
        b'R' => Ok(PieceKind::Rook),
        other => Err(UsiMoveParseError::InvalidDropPiece(other)),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UsiMoveParseError {
    Empty,
    InvalidLength(usize),
    InvalidFile(u8),
    InvalidRank(u8),
    InvalidDropPiece(u8),
    InvalidPromotionMarker(u8),
    EmptyFromSquare,
    PromoteAlreadyPromoted,
}

impl UsiMoveParseError {
    /// This error's message, as the bytes a diagnostic line carries. An input
    /// byte is quoted the way [`TextWriter::quoted_byte`] quotes one.
    pub fn write_message(&self, out: &mut TextWriter<'_>) {
        out.bytes(b"usi-move: ");
        match self {
            Self::Empty => {
                out.bytes(b"empty input");
            }
            Self::InvalidLength(n) => {
                out.bytes(b"invalid length ")
                    .u64(*n as u64)
                    .bytes(b" (expected 4 or 5)");
            }
            Self::InvalidFile(b) => {
                out.bytes(b"invalid file ").quoted_byte(*b);
            }
            Self::InvalidRank(b) => {
                out.bytes(b"invalid rank ").quoted_byte(*b);
            }
            Self::InvalidDropPiece(b) => {
                out.bytes(b"invalid drop piece ").quoted_byte(*b);
            }
            Self::InvalidPromotionMarker(b) => {
                out.bytes(b"invalid promotion marker ").quoted_byte(*b);
            }
            Self::EmptyFromSquare => {
                out.bytes(b"from-square is empty on the board");
            }
            Self::PromoteAlreadyPromoted => {
                out.bytes(b"cannot promote an already-promoted piece");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each row is derived by hand from the reference's `make_move*` formulas
    /// and the bit layout at the top of this module.
    struct Fixture {
        bits: u32,
        from: Option<(u8, u8)>,
        to: (u8, u8),
        piece_after: Piece,
        is_drop: bool,
        is_promote: bool,
        dropped: Option<PieceKind>,
    }

    fn p(kind: PieceKind, color: Color, promoted: bool) -> Piece {
        Piece {
            kind,
            color,
            promoted,
        }
    }

    fn fixtures() -> Vec<Fixture> {
        vec![
            // 7g7f: B pawn pushes from (file=6,rank=6)=60 to (file=6,rank=5)=59.
            Fixture {
                bits: 0x0001_1E3B,
                from: Some((6, 6)),
                to: (6, 5),
                piece_after: p(PieceKind::Pawn, Color::Black, false),
                is_drop: false,
                is_promote: false,
                dropped: None,
            },
            // 8c8d: W pawn from (file=7,rank=2)=65 to (file=7,rank=3)=66.
            Fixture {
                bits: 0x0011_20C2,
                from: Some((7, 2)),
                to: (7, 3),
                piece_after: p(PieceKind::Pawn, Color::White, false),
                is_drop: false,
                is_promote: false,
                dropped: None,
            },
            // 2h3h: B rook from (file=1,rank=7)=16 to (file=2,rank=7)=25.
            Fixture {
                bits: 0x0006_0819,
                from: Some((1, 7)),
                to: (2, 7),
                piece_after: p(PieceKind::Rook, Color::Black, false),
                is_drop: false,
                is_promote: false,
                dropped: None,
            },
            // 8h2b+: B bishop from 70 to 10, promoted to horse.
            Fixture {
                bits: 0x000D_A30A,
                from: Some((7, 7)),
                to: (1, 1),
                piece_after: p(PieceKind::Bishop, Color::Black, true),
                is_drop: false,
                is_promote: true,
                dropped: None,
            },
            // P*5e (Black): drop pawn at (file=4,rank=4)=40.
            Fixture {
                bits: 0x0001_40A8,
                from: None,
                to: (4, 4),
                piece_after: p(PieceKind::Pawn, Color::Black, false),
                is_drop: true,
                is_promote: false,
                dropped: Some(PieceKind::Pawn),
            },
            // P*5e (White): drop pawn at (file=4,rank=4)=40.
            Fixture {
                bits: 0x0011_40A8,
                from: None,
                to: (4, 4),
                piece_after: p(PieceKind::Pawn, Color::White, false),
                is_drop: true,
                is_promote: false,
                dropped: Some(PieceKind::Pawn),
            },
        ]
    }

    fn build(fx: &Fixture) -> Move {
        let to = Square::new(fx.to.0, fx.to.1).unwrap();
        match (fx.from, fx.is_promote, fx.is_drop) {
            (Some((ff, fr)), false, false) => {
                Move::make(Square::new(ff, fr).unwrap(), to, fx.piece_after)
            }
            (Some((ff, fr)), true, false) => {
                let unpromoted = Piece {
                    promoted: false,
                    ..fx.piece_after
                };
                Move::make_promote(Square::new(ff, fr).unwrap(), to, unpromoted)
            }
            (None, false, true) => Move::make_drop(fx.dropped.unwrap(), fx.piece_after.color, to),
            other => panic!("unsupported fixture shape: {other:?}"),
        }
    }

    #[test]
    fn fixture_encodes_to_reference_bits() {
        for fx in fixtures() {
            let m = build(&fx);
            assert_eq!(
                m.to_bits(),
                fx.bits,
                "encode mismatch for fixture bits=0x{:08X}: got 0x{:08X}",
                fx.bits,
                m.to_bits(),
            );
        }
    }

    #[test]
    fn fixture_decodes_to_components() {
        for fx in fixtures() {
            let m = Move::from_bits(fx.bits).expect("fixture bits are a real move");
            assert_eq!(
                m.is_drop(),
                fx.is_drop,
                "is_drop mismatch for 0x{:08X}",
                fx.bits
            );
            assert_eq!(
                m.is_promote(),
                fx.is_promote,
                "is_promote mismatch for 0x{:08X}",
                fx.bits
            );
            assert_eq!(
                m.to_sq(),
                Square::new(fx.to.0, fx.to.1).unwrap(),
                "to_sq mismatch for 0x{:08X}",
                fx.bits
            );
            if let Some((ff, fr)) = fx.from {
                assert_eq!(
                    m.from_sq(),
                    Square::new(ff, fr).unwrap(),
                    "from_sq mismatch for 0x{:08X}",
                    fx.bits
                );
            }
            if let Some(kind) = fx.dropped {
                assert_eq!(
                    m.dropped_piece_kind(),
                    kind,
                    "dropped_piece_kind mismatch for 0x{:08X}",
                    fx.bits
                );
            }
            assert_eq!(
                m.moved_piece_after(),
                fx.piece_after,
                "moved_piece_after mismatch for 0x{:08X}",
                fx.bits
            );
        }
    }

    #[test]
    fn round_trip_normal_moves_over_all_kinds() {
        let kinds = [
            PieceKind::Pawn,
            PieceKind::Lance,
            PieceKind::Knight,
            PieceKind::Silver,
            PieceKind::Gold,
            PieceKind::Bishop,
            PieceKind::Rook,
            PieceKind::King,
        ];
        let from = Square::new(4, 4).unwrap();
        let to = Square::new(4, 5).unwrap();
        for kind in kinds {
            for color in [Color::Black, Color::White] {
                let piece = Piece::new(kind, color);
                let m = Move::make(from, to, piece);
                assert_eq!(m.from_sq(), from);
                assert_eq!(m.to_sq(), to);
                assert_eq!(m.moved_piece_after(), piece);
                assert!(!m.is_drop());
                assert!(!m.is_promote());
                assert!(m.is_ok());
            }
        }
    }

    #[test]
    fn round_trip_promote_moves_over_promotable_kinds() {
        let promotable = [
            PieceKind::Pawn,
            PieceKind::Lance,
            PieceKind::Knight,
            PieceKind::Silver,
            PieceKind::Bishop,
            PieceKind::Rook,
        ];
        let from = Square::new(7, 7).unwrap();
        let to = Square::new(1, 1).unwrap();
        for kind in promotable {
            for color in [Color::Black, Color::White] {
                let unpromoted = Piece::new(kind, color);
                let m = Move::make_promote(from, to, unpromoted);
                assert_eq!(m.from_sq(), from);
                assert_eq!(m.to_sq(), to);
                assert!(m.is_promote());
                assert!(!m.is_drop());
                let after = m.moved_piece_after();
                assert_eq!(after.kind, kind);
                assert_eq!(after.color, color);
                assert!(after.promoted);
            }
        }
    }

    #[test]
    fn round_trip_drops_over_handable_kinds() {
        let handable = [
            PieceKind::Pawn,
            PieceKind::Lance,
            PieceKind::Knight,
            PieceKind::Silver,
            PieceKind::Gold,
            PieceKind::Bishop,
            PieceKind::Rook,
        ];
        let to = Square::new(4, 4).unwrap();
        for kind in handable {
            for color in [Color::Black, Color::White] {
                let m = Move::make_drop(kind, color, to);
                assert!(m.is_drop());
                assert!(!m.is_promote());
                assert_eq!(m.to_sq(), to);
                assert_eq!(m.dropped_piece_kind(), kind);
                let after = m.moved_piece_after();
                assert_eq!(after.kind, kind);
                assert_eq!(after.color, color);
                assert!(!after.promoted);
                assert!(m.is_ok());
            }
        }
    }

    #[test]
    fn round_trip_boundary_squares() {
        let zero = Square::from_index(0).unwrap();
        let last = Square::from_index(80).unwrap();
        let pawn = Piece::new(PieceKind::Pawn, Color::Black);
        let m = Move::make(zero, last, pawn);
        assert_eq!(m.from_sq(), zero);
        assert_eq!(m.to_sq(), last);
        let m = Move::make(last, zero, pawn);
        assert_eq!(m.from_sq(), last);
        assert_eq!(m.to_sq(), zero);
    }

    #[test]
    fn raw_round_trip() {
        let from = Square::new(2, 3).unwrap();
        let to = Square::new(5, 6).unwrap();
        let piece = Piece::new(PieceKind::Silver, Color::White);
        let m = Move::make(from, to, piece);
        let bits = m.to_bits();
        assert_eq!(Move::from_bits(bits), Some(m));
    }

    #[test]
    fn is_ok_rejects_sentinels_and_accepts_normal_moves() {
        assert!(!Move::null().is_ok());
        assert!(!Move::resign().is_ok());
        assert!(!Move::win().is_ok());

        let normal = Move::make(
            Square::new(6, 6).unwrap(),
            Square::new(6, 5).unwrap(),
            Piece::new(PieceKind::Pawn, Color::Black),
        );
        assert!(normal.is_ok());

        let drop = Move::make_drop(PieceKind::Pawn, Color::Black, Square::new(4, 4).unwrap());
        assert!(drop.is_ok());

        let promote = Move::make_promote(
            Square::new(7, 7).unwrap(),
            Square::new(1, 1).unwrap(),
            Piece::new(PieceKind::Bishop, Color::Black),
        );
        assert!(promote.is_ok());
    }

    #[test]
    fn sentinel_bit_values_match_reference() {
        assert_eq!(Move::from_bits(0), None);
        assert_eq!(Move::null().to_bits(), (1 << 7) + 1);
        assert_eq!(Move::resign().to_bits(), (2 << 7) + 2);
        assert_eq!(Move::win().to_bits(), (3 << 7) + 3);
    }

    mod flip_move16 {
        use super::super::flip_move16;
        use crate::Color;
        use crate::move_::Move;
        use crate::piece::{Piece, PieceKind};
        use crate::square::Square;

        fn sq(file: u8, rank: u8) -> Square {
            Square::new(file, rank).unwrap()
        }

        /// `Flip(sq) = 80 - sq` — the 180° rotation the reference `Flip` applies.
        fn flip_sq(s: Square) -> Square {
            Square::from_index(80 - s.index()).unwrap()
        }

        #[test]
        fn normal_move_flips_from_and_to() {
            // 7g7f: black pawn (6,6)->(6,5).
            let m = Move::make(
                sq(6, 6),
                sq(6, 5),
                Piece::new(PieceKind::Pawn, Color::Black),
            );
            let f = flip_move16(m.move16());
            let expected = Move::make(
                flip_sq(sq(6, 6)),
                flip_sq(sq(6, 5)),
                Piece::new(PieceKind::Pawn, Color::Black),
            );
            assert_eq!(f, expected.move16());
        }

        #[test]
        fn promote_move_flips_and_keeps_promote_flag() {
            // 8h2b+: bishop (7,7)->(1,1) promoting.
            let m = Move::make_promote(
                sq(7, 7),
                sq(1, 1),
                Piece::new(PieceKind::Bishop, Color::Black),
            );
            let f = flip_move16(m.move16());
            let expected = Move::make_promote(
                flip_sq(sq(7, 7)),
                flip_sq(sq(1, 1)),
                Piece::new(PieceKind::Bishop, Color::Black),
            );
            assert_eq!(f, expected.move16());
            assert_ne!(f & (1 << 15), 0);
        }

        #[test]
        fn drop_flips_to_and_keeps_piece_code() {
            // P*5e (black) drop at (4,4).
            let m = Move::make_drop(PieceKind::Pawn, Color::Black, sq(4, 4));
            let f = flip_move16(m.move16());
            let expected = Move::make_drop(PieceKind::Pawn, Color::White, flip_sq(sq(4, 4)));
            // The dropped-piece code and drop flag are colour-independent, so
            // the flipped fragment is a same-kind drop on the flipped square.
            assert_eq!(f, expected.move16());
            assert_ne!(f & (1 << 14), 0);
        }

        #[test]
        fn flip_is_an_involution() {
            for m in [
                Move::make(
                    sq(0, 0),
                    sq(8, 8),
                    Piece::new(PieceKind::Rook, Color::Black),
                )
                .move16(),
                Move::make_promote(
                    sq(2, 6),
                    sq(2, 8),
                    Piece::new(PieceKind::Lance, Color::White),
                )
                .move16(),
                Move::make_drop(PieceKind::Silver, Color::Black, sq(3, 3)).move16(),
            ] {
                assert_eq!(flip_move16(flip_move16(m)), m);
            }
        }
    }

    mod parse_usi_move {
        use super::*;
        use crate::sfen::STARTPOS_SFEN;
        use crate::text::test_text::parse_sfen_str as parse_sfen;

        const SENNICHITE_SFEN: &str = "9/4k4/9/9/9/9/9/4K4/9 b 9P9p 1";

        #[test]
        fn board_move_no_promotion_matches_make() {
            // 7g7f from startpos: Black pawn (file 6, rank 6) → (file 6, rank 5).
            let pos = parse_sfen(STARTPOS_SFEN).unwrap();
            let parsed = parse_usi_move(b"7g7f", &pos).unwrap();
            let expected = Move::make(
                Square::new(6, 6).unwrap(),
                Square::new(6, 5).unwrap(),
                Piece::new(PieceKind::Pawn, Color::Black),
            );
            assert_eq!(parsed, expected);
            assert_eq!(parsed.to_bits(), 0x0001_1E3B);
        }

        #[test]
        fn sennichite_king_shuffle_parses() {
            // 5h4h: Black king at internal (4, 7) → (3, 7).
            let pos = parse_sfen(SENNICHITE_SFEN).unwrap();
            let parsed = parse_usi_move(b"5h4h", &pos).unwrap();
            let expected = Move::make(
                Square::new(4, 7).unwrap(),
                Square::new(3, 7).unwrap(),
                Piece::new(PieceKind::King, Color::Black),
            );
            assert_eq!(parsed, expected);
        }

        #[test]
        fn promote_parses_and_round_trips() {
            // 8h2b+: Black bishop (7,7) → (1,1), promotes to horse.
            let pos = parse_sfen(STARTPOS_SFEN).unwrap();
            let parsed = parse_usi_move(b"8h2b+", &pos).unwrap();
            assert!(parsed.is_promote());
            assert!(!parsed.is_drop());
            assert_eq!(parsed.from_sq(), Square::new(7, 7).unwrap());
            assert_eq!(parsed.to_sq(), Square::new(1, 1).unwrap());
            let after = parsed.moved_piece_after();
            assert_eq!(after.kind, PieceKind::Bishop);
            assert_eq!(after.color, Color::Black);
            assert!(after.promoted);
        }

        #[test]
        fn drop_uses_side_to_move_color() {
            // P*5e on Black-to-move sennichite SFEN → black pawn drop at (4, 4).
            let pos = parse_sfen(SENNICHITE_SFEN).unwrap();
            let parsed = parse_usi_move(b"P*5e", &pos).unwrap();
            assert!(parsed.is_drop());
            assert_eq!(parsed.to_sq(), Square::new(4, 4).unwrap());
            assert_eq!(parsed.dropped_piece_kind(), PieceKind::Pawn);
            assert_eq!(parsed.moved_piece_after().color, Color::Black);
        }

        #[test]
        fn drop_uses_white_when_white_to_move() {
            // Same SFEN but flip side-to-move → drop encodes as white.
            let mut pos = parse_sfen(SENNICHITE_SFEN).unwrap();
            pos.set_side_to_move(Color::White);
            let parsed = parse_usi_move(b"P*5e", &pos).unwrap();
            assert_eq!(parsed.moved_piece_after().color, Color::White);
        }

        #[test]
        fn empty_input_errors() {
            let pos = parse_sfen(STARTPOS_SFEN).unwrap();
            assert_eq!(parse_usi_move(b"", &pos), Err(UsiMoveParseError::Empty));
        }

        #[test]
        fn wrong_length_errors() {
            let pos = parse_sfen(STARTPOS_SFEN).unwrap();
            assert_eq!(
                parse_usi_move(b"7g7", &pos),
                Err(UsiMoveParseError::InvalidLength(3))
            );
            assert_eq!(
                parse_usi_move(b"7g7f7f", &pos),
                Err(UsiMoveParseError::InvalidLength(6))
            );
        }

        #[test]
        fn invalid_file_or_rank_errors() {
            let pos = parse_sfen(STARTPOS_SFEN).unwrap();
            assert_eq!(
                parse_usi_move(b"0a1a", &pos),
                Err(UsiMoveParseError::InvalidFile(b'0'))
            );
            assert_eq!(
                parse_usi_move(b"1j1a", &pos),
                Err(UsiMoveParseError::InvalidRank(b'j'))
            );
        }

        #[test]
        fn fifth_byte_must_be_plus() {
            let pos = parse_sfen(STARTPOS_SFEN).unwrap();
            assert_eq!(
                parse_usi_move(b"7g7fx", &pos),
                Err(UsiMoveParseError::InvalidPromotionMarker(b'x'))
            );
        }

        #[test]
        fn empty_from_square_errors() {
            // 5e5d on startpos: (4, 4) is empty.
            let pos = parse_sfen(STARTPOS_SFEN).unwrap();
            assert_eq!(
                parse_usi_move(b"5e5d", &pos),
                Err(UsiMoveParseError::EmptyFromSquare)
            );
        }

        #[test]
        fn promote_already_promoted_errors() {
            // A promoted bishop on 8h, which cannot promote again.
            let sfen = "9/9/9/9/9/9/9/1+B6K/9 b - 1";
            let pos = parse_sfen(sfen).unwrap();
            assert_eq!(
                parse_usi_move(b"8h2b+", &pos),
                Err(UsiMoveParseError::PromoteAlreadyPromoted)
            );
        }

        #[test]
        fn invalid_drop_piece_errors() {
            let pos = parse_sfen(STARTPOS_SFEN).unwrap();
            assert_eq!(
                parse_usi_move(b"K*5e", &pos),
                Err(UsiMoveParseError::InvalidDropPiece(b'K'))
            );
        }
    }

    mod format_usi_move {
        use super::*;
        use crate::sfen::STARTPOS_SFEN;
        use crate::text::test_text::{format_usi_move, parse_sfen_str as parse_sfen};

        const SENNICHITE_SFEN: &str = "9/4k4/9/9/9/9/9/4K4/9 b 9P9p 1";
        const ALL_DROPS_SFEN: &str = "9/4k4/9/9/9/9/9/4K4/9 b RBGSNLP 1";

        #[test]
        fn board_move_at_startpos_round_trips() {
            let pos = parse_sfen(STARTPOS_SFEN).unwrap();
            let m = parse_usi_move(b"7g7f", &pos).unwrap();
            assert_eq!(format_usi_move(m), "7g7f");
        }

        #[test]
        fn promotion_round_trips() {
            let pos = parse_sfen(STARTPOS_SFEN).unwrap();
            let m = parse_usi_move(b"8h2b+", &pos).unwrap();
            assert_eq!(format_usi_move(m), "8h2b+");
        }

        #[test]
        fn pawn_drop_round_trips() {
            let pos = parse_sfen(SENNICHITE_SFEN).unwrap();
            let m = parse_usi_move(b"P*5e", &pos).unwrap();
            assert_eq!(format_usi_move(m), "P*5e");
        }

        #[test]
        fn every_drop_letter_round_trips() {
            // One of every droppable kind in Black's hand.
            let pos = parse_sfen(ALL_DROPS_SFEN).unwrap();
            let mut moves: Vec<Move> = Vec::new();
            pos.generate_legal_all(&mut moves);
            let mut seen_letters: std::collections::HashSet<char> = Default::default();
            for m in &moves {
                if !m.is_drop() {
                    continue;
                }
                let s = format_usi_move(*m);
                let letter = s.chars().next().unwrap();
                seen_letters.insert(letter);
                let reparsed = parse_usi_move(s.as_bytes(), &pos).unwrap();
                assert_eq!(reparsed, *m, "drop round-trip failed for {s}");
            }
            for expected in ['P', 'L', 'N', 'S', 'G', 'B', 'R'] {
                assert!(
                    seen_letters.contains(&expected),
                    "movegen did not produce a {expected}-drop from ALL_DROPS_SFEN",
                );
            }
        }

        #[test]
        fn every_legal_move_at_startpos_round_trips() {
            let pos = parse_sfen(STARTPOS_SFEN).unwrap();
            let mut moves: Vec<Move> = Vec::new();
            pos.generate_legal_all(&mut moves);
            assert!(!moves.is_empty(), "startpos has legal moves");
            for m in moves {
                let s = format_usi_move(m);
                let reparsed = parse_usi_move(s.as_bytes(), &pos).unwrap();
                assert_eq!(reparsed, m, "round-trip failed for {s}");
            }
        }

        #[test]
        fn corner_squares_format_correctly() {
            // Both extremes of the coordinate mapping.
            let pos = parse_sfen(STARTPOS_SFEN).unwrap();
            let m = Move::make(
                Square::new(0, 0).unwrap(),
                Square::new(8, 8).unwrap(),
                Piece::new(PieceKind::Pawn, Color::Black),
            );
            assert_eq!(format_usi_move(m), "1a9i");
            let m = Move::make(
                Square::new(8, 8).unwrap(),
                Square::new(0, 0).unwrap(),
                Piece::new(PieceKind::Pawn, Color::Black),
            );
            assert_eq!(format_usi_move(m), "9i1a");
            // Every corner square, for the coordinate-mapping boundaries.
            let m = Move::make_drop(PieceKind::Pawn, Color::Black, Square::new(0, 8).unwrap());
            assert_eq!(format_usi_move(m), "P*1i");
            let m = Move::make_drop(PieceKind::Rook, Color::White, Square::new(8, 0).unwrap());
            assert_eq!(format_usi_move(m), "R*9a");
            let _ = pos;
        }

        #[test]
        fn a_reused_buffer_carries_nothing_over() {
            let pos = parse_sfen(SENNICHITE_SFEN).unwrap();
            let mut buf = UsiMoveBuf::new();
            let promoting = Move::make_promote(
                Square::new(0, 0).unwrap(),
                Square::new(8, 8).unwrap(),
                Piece::new(PieceKind::Pawn, Color::Black),
            );
            assert_eq!(buf.format(promoting), b"1a9i+");
            assert_eq!(buf.format(parse_usi_move(b"P*5e", &pos).unwrap()), b"P*5e");
            assert_eq!(buf.format(promoting), b"1a9i+");
        }

        #[test]
        fn the_buffer_agrees_with_the_string_form_for_every_legal_move() {
            let pos = parse_sfen(ALL_DROPS_SFEN).unwrap();
            let mut moves: Vec<Move> = Vec::new();
            pos.generate_legal_all(&mut moves);
            assert!(!moves.is_empty(), "the position has legal moves");
            let mut buf = UsiMoveBuf::new();
            for m in moves {
                assert_eq!(buf.format(m), format_usi_move(m).as_bytes());
            }
        }
    }
}
