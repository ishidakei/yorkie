//! PackedSfen — the 32-byte Huffman position encoding, bit-for-bit
//! YaneuraOu's for every position it covers.
//!
//! A `.ybb` opening-book index keys positions by this exact encoding, so any
//! single-bit divergence from YaneuraOu's writer makes the index binary search
//! miss.
//!
//! Bits are packed least-significant-first within each byte, bytes ascending.
//! The serialization order is side to move, both king squares, the board in
//! square-index order with the kings skipped, both hands in Apery order, then
//! the "piece box" of every piece on neither the board nor in a hand. The box
//! pads the leftover pieces, so the stream is exactly 256 bits.
//!
//! **A `PackedSfen` here is a position with one king a side and no more of a
//! kind than one set of pieces holds** — the even game, every handicap, and
//! every position a legal move leads to from one of them. The 256 bits budget
//! for exactly that shape: both king squares are written outright, every other
//! piece is a code in the stream. YaneuraOu also writes positions with one king
//! or none, marking the missing king with a king-square field of 81 or 82 and
//! growing the stream past 256 bits to make room; those forms are neither
//! written nor read here.
//!
//! The writer, [`sfen_pack`], takes the shape for granted and checks nothing:
//! a position reaches it only through [`check_game_position`], where a
//! position from outside the engine is refused when it lacks the shape, or by
//! legal moves from such a position. The reader,
//! [`position_from_packed_sfen`], takes 32 bytes from anywhere, so it checks
//! what it reads: a king-square field of 81 or more is refused as a missing
//! king, and a stream that runs past its 256 bits or holds more pieces than
//! one set is refused too.
//!
//! Every field is a whole prefix code of at most 8 bits, and a run of hand or
//! piece-box copies of one kind is at most 54 bits, so [`sfen_pack`] appends
//! codes from tables into 64-bit words rather than writing the stream a bit at
//! a time. [`IncrementalPackedSfen`] keeps the same 32 bytes up to date move by
//! move, forwards and backwards, without re-encoding.
//!
//! [`check_game_position`]: crate::sfen::check_game_position

use core::fmt;

use crate::color::Color;
use crate::hand::Hand;
use crate::piece::{Piece, PieceKind};
use crate::position::Position;
use crate::square::Square;

mod bits;
mod incremental;

pub use incremental::IncrementalPackedSfen;

#[cfg(test)]
mod agreement;
#[cfg(test)]
mod bitwise;
#[cfg(all(test, target_arch = "x86_64", not(miri)))]
mod measure;

/// Length in bytes of a [`PackedSfen`].
pub const PACKED_SFEN_LEN: usize = 32;

/// Width in bits of a [`PackedSfen`]: the stream is exactly this long, so it
/// doubles as the end-of-stream mark that terminates the hand and piece-box
/// run.
const PACKED_SFEN_BITS: usize = PACKED_SFEN_LEN * 8;

/// Widest board code in the Huffman table.
const MAX_BOARD_CODE_BITS: u32 = 6;

/// Widest hand code — a board code with its low bit dropped.
const MAX_HAND_CODE_BITS: u32 = MAX_BOARD_CODE_BITS - 1;

/// A shogi position with one king a side packed into 32 bytes.
///
/// The encoding does **not** cover the game ply, so two positions differing
/// only in ply pack to identical bytes.
pub type PackedSfen = [u8; PACKED_SFEN_LEN];

/// Piece kinds in YaneuraOu's Apery order (`to_apery_pieces[]`), which
/// [`PieceKind`]'s discriminants already follow.
const HAND_ORDER: [PieceKind; 7] = [
    PieceKind::Pawn,
    PieceKind::Lance,
    PieceKind::Knight,
    PieceKind::Silver,
    PieceKind::Gold,
    PieceKind::Bishop,
    PieceKind::Rook,
];

/// Starting piece-box counts. A king is never boxed.
const PIECE_BOX_START: [i32; 7] = [18, 4, 4, 4, 4, 2, 2];

/// The on-board and hand Huffman code of a raw piece kind (`huffman_table[]`).
const fn huffman_board(kind: PieceKind) -> (u32, u32) {
    match kind {
        PieceKind::Pawn => (0x01, 2),
        PieceKind::Lance => (0x03, 4),
        PieceKind::Knight => (0x0b, 4),
        PieceKind::Silver => (0x07, 4),
        PieceKind::Gold => (0x0f, 5),
        PieceKind::Bishop => (0x1f, 6),
        PieceKind::Rook => (0x3f, 6),
        // A king is encoded by its square, not the Huffman stream, and never
        // sits in a hand.
        PieceKind::King => panic!("king is not Huffman-coded as a board/hand piece"),
    }
}

/// The piece-box Huffman code of a raw piece kind
/// (`huffman_table_piecebox[]`).
const fn huffman_piece_box(kind: PieceKind) -> (u32, u32) {
    match kind {
        PieceKind::Pawn => (0x02, 2),
        PieceKind::Lance => (0x09, 4),
        PieceKind::Knight => (0x0d, 4),
        PieceKind::Silver => (0x0b, 4),
        PieceKind::Gold => (0x1b, 5),
        PieceKind::Bishop => (0x2f, 6),
        PieceKind::Rook => (0x3f, 6),
        PieceKind::King => panic!("king is never in the piece box"),
    }
}

/// One complete code of the stream: `len` bits, the first of them in bit 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Code {
    bits: u8,
    len: u8,
}

impl Code {
    const NONE: Code = Code { bits: 0, len: 0 };

    /// `self` followed by the single bit `bit`.
    const fn push(self, bit: bool) -> Code {
        Code {
            bits: self.bits | (bit as u8) << self.len,
            len: self.len + 1,
        }
    }

    const fn from_huffman((code, bits): (u32, u32)) -> Code {
        Code {
            bits: code as u8,
            len: bits as u8,
        }
    }
}

/// The empty square's code.
const EMPTY: Code = Code { bits: 0, len: 1 };

/// The table index of a piece: kind, then the promotion flag in bit 3 and the
/// colour in bit 4. Every value is below 32, which the compiler sees from the
/// types of the three fields.
#[inline(always)]
const fn piece_index(piece: Piece) -> usize {
    piece.kind.index() | (piece.promoted as usize) << 3 | piece.color.index() << 4
}

/// The table index of an empty square: a promoted black king's, which no piece
/// has.
const EMPTY_INDEX: usize = piece_index(Piece {
    kind: PieceKind::King,
    color: Color::Black,
    promoted: true,
});

/// The table index of a square's content.
#[inline(always)]
const fn square_index(content: Option<Piece>) -> usize {
    match content {
        Some(piece) => piece_index(piece),
        None => EMPTY_INDEX,
    }
}

const HAND_ORDER_KINDS: usize = HAND_ORDER.len();

/// A board piece's code (`write_board_piece_to_stream`): the Huffman code, a
/// promote bit except for gold, then a colour bit.
const fn board_code(kind: PieceKind, promoted: bool, color: Color) -> Code {
    let mut c = Code::from_huffman(huffman_board(kind));
    if !matches!(kind, PieceKind::Gold) {
        c = c.push(promoted);
    }
    c.push(matches!(color, Color::White))
}

/// A hand piece's code (`write_hand_piece_to_stream`): the board code with its
/// low bit dropped, a promote bit that is always zero except for gold, then a
/// colour bit.
const fn hand_code(kind: PieceKind, color: Color) -> Code {
    let (code, bits) = huffman_board(kind);
    let mut c = Code::from_huffman((code >> 1, bits - 1));
    if !matches!(kind, PieceKind::Gold) {
        c = c.push(false);
    }
    c.push(matches!(color, Color::White))
}

/// A piece-box piece's code (`write_piecebox_piece_to_stream`): the piece-box
/// code, then a zero colour bit except for gold, which encodes its colour
/// implicitly.
const fn piece_box_code(kind: PieceKind) -> Code {
    let c = Code::from_huffman(huffman_piece_box(kind));
    if matches!(kind, PieceKind::Gold) {
        c
    } else {
        c.push(false)
    }
}

/// The board code of every [`square_index`]: the empty square's at
/// [`EMPTY_INDEX`], and a zero-length entry for a king — whose square is
/// written in the header instead — and for the indices no piece takes.
const BOARD_CODES: [Code; 32] = {
    let mut t = [Code::NONE; 32];
    let mut k = 0;
    while k < HAND_ORDER_KINDS {
        let kind = HAND_ORDER[k];
        let mut c = 0;
        while c < 2 {
            let color = if c == 0 { Color::Black } else { Color::White };
            let plain = Piece::new(kind, color);
            t[piece_index(plain)] = board_code(kind, false, color);
            if let Some(promoted) = Piece::promoted(kind, color) {
                t[piece_index(promoted)] = board_code(kind, true, color);
            }
            c += 1;
        }
        k += 1;
    }
    t[EMPTY_INDEX] = EMPTY;
    t
};

/// What a square's content adds to the per-kind piece count of
/// [`pack_words`]: one in the kind's byte for a piece other than a king,
/// nothing for a king or an empty square.
const PIECE_COUNT_STEP: [u64; 32] = {
    let mut t = [0; 32];
    let mut k = 0;
    while k < HAND_ORDER_KINDS {
        let kind = HAND_ORDER[k];
        let mut i = 0;
        while i < 32 {
            if i & 7 == kind.index() && !(kind.index() == PieceKind::Gold.index() && i & 8 != 0) {
                t[i] = 1 << (8 * kind.index());
            }
            i += 1;
        }
        k += 1;
    }
    t
};

/// Hand codes, `[colour][kind]`.
const HAND_CODES: [[Code; HAND_ORDER_KINDS]; 2] = {
    let mut t = [[Code::NONE; HAND_ORDER_KINDS]; 2];
    let mut k = 0;
    while k < HAND_ORDER_KINDS {
        t[0][k] = hand_code(HAND_ORDER[k], Color::Black);
        t[1][k] = hand_code(HAND_ORDER[k], Color::White);
        k += 1;
    }
    t
};

/// Piece-box codes, by kind.
const PIECE_BOX_CODES: [Code; HAND_ORDER_KINDS] = {
    let mut t = [Code::NONE; HAND_ORDER_KINDS];
    let mut k = 0;
    while k < HAND_ORDER_KINDS {
        t[k] = piece_box_code(HAND_ORDER[k]);
        k += 1;
    }
    t
};

/// `c` repeated from bit 0 up, as many whole copies as 64 bits hold. The low
/// `n · len` bits are a run of `n` copies.
const fn repeated(c: Code) -> u64 {
    let len = c.len as u32;
    let mut v = 0;
    let mut at = 0;
    while at + len <= 64 {
        v |= (c.bits as u64) << at;
        at += len;
    }
    v
}

/// [`HAND_CODES`], each [`repeated`].
const HAND_RUNS: [[u64; HAND_ORDER_KINDS]; 2] = {
    let mut t = [[0; HAND_ORDER_KINDS]; 2];
    let mut k = 0;
    while k < HAND_ORDER_KINDS {
        t[0][k] = repeated(HAND_CODES[0][k]);
        t[1][k] = repeated(HAND_CODES[1][k]);
        k += 1;
    }
    t
};

/// [`PIECE_BOX_CODES`], each [`repeated`].
const PIECE_BOX_RUNS: [u64; HAND_ORDER_KINDS] = {
    let mut t = [0; HAND_ORDER_KINDS];
    let mut k = 0;
    while k < HAND_ORDER_KINDS {
        t[k] = repeated(PIECE_BOX_CODES[k]);
        k += 1;
    }
    t
};

/// [`PIECE_BOX_START`] as one byte per kind, the layout of [`kind_counts`].
const PIECE_BOX_START_BYTES: u64 = {
    let mut v = 0;
    let mut k = 0;
    while k < HAND_ORDER_KINDS {
        v |= (PIECE_BOX_START[k] as u64) << (8 * k);
        k += 1;
    }
    v
};

/// A hand's counts as one byte per kind, in [`PieceKind::index`] order.
#[inline(always)]
fn kind_counts(hand: &Hand) -> u64 {
    let c = hand.counts();
    u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], 0])
}

/// A run of `n` copies of the code `len` bits wide whose [`repeated`] form is
/// `pattern`, and its width. A run is at most 18 pawns of 3 bits, so the width
/// stays below 64.
#[inline(always)]
fn run(pattern: u64, len: u8, n: u8) -> (u64, u32) {
    let width = u32::from(n) * u32::from(len);
    debug_assert!(width < 64);
    (pattern & ((1 << width) - 1), width)
}

/// LSB-first writer of whole codes into the four 64-bit words of the stream.
/// A full word is stored once.
struct CodeWriter {
    out: [u64; 4],
    acc: u64,
    fill: u32,
    word: usize,
}

impl CodeWriter {
    /// The writer with the `len` low bits of `bits` already in it.
    #[inline(always)]
    fn new(bits: u64, len: u32) -> Self {
        Self {
            out: [0; 4],
            acc: bits,
            fill: len,
            word: 0,
        }
    }

    /// Append the `len` low bits of `bits`; `len < 64` and nothing above it set.
    #[inline(always)]
    fn put(&mut self, bits: u64, len: u32) {
        debug_assert!(len < 64 && bits >> len == 0);
        self.acc |= bits << self.fill;
        self.fill += len;
        if self.fill >= 64 {
            // The stream is 256 bits, so this fills four words and no more:
            // the mask says so to the compiler, which cannot see it.
            self.out[self.word & 3] = self.acc;
            self.word += 1;
            self.fill -= 64;
            // The bits of `bits` that did not fit; nothing when `fill` is 0.
            self.acc = bits >> (len - self.fill);
        }
    }

    #[inline(always)]
    fn put_code(&mut self, c: Code) {
        self.put(u64::from(c.bits), u32::from(c.len));
    }

    /// The four words. The last code ended the fourth word exactly, so all
    /// four are stored.
    #[inline(always)]
    fn finish(self) -> [u64; 4] {
        debug_assert_eq!(
            (self.word, self.fill),
            (4, 0),
            "a position with one king a side and one set of pieces is 256 bits"
        );
        self.out
    }
}

/// The 32 bytes of four little-endian words.
#[inline(always)]
fn words_to_bytes(w: [u64; 4]) -> PackedSfen {
    let mut b = [0; PACKED_SFEN_LEN];
    for (chunk, w) in b.as_chunks_mut::<8>().0.iter_mut().zip(w) {
        *chunk = w.to_le_bytes();
    }
    b
}

/// The four little-endian words of 32 bytes.
#[inline(always)]
fn bytes_to_words(b: &PackedSfen) -> [u64; 4] {
    let mut w = [0; 4];
    for (w, chunk) in w.iter_mut().zip(b.as_chunks::<8>().0) {
        *w = u64::from_le_bytes(*chunk);
    }
    w
}

/// The encoding as four little-endian words.
///
/// Each square's code and its share of the piece count are two table lookups by
/// [`square_index`], a king's being an empty code and no count, and each hand
/// or piece-box run is one masked append whatever its length, none included.
/// Each king's square is the lowest bit of the board's set of that side's
/// kings, a set with exactly one bit in it.
#[inline(always)]
fn pack_words(pos: &Position) -> [u64; 4] {
    debug_assert_eq!(crate::sfen::check_game_position(pos), Ok(()));
    let board = pos.board();
    let king_field = |color| {
        u64::from(
            board
                .pieces_pattern(color, crate::board::pat::KING)
                .raw()
                .trailing_zeros(),
        )
    };
    let mut w = CodeWriter::new(
        u64::from(pos.side_to_move() == Color::White)
            | king_field(Color::Black) << 1
            | king_field(Color::White) << 8,
        15,
    );

    // One byte per kind: at most 79 on the board plus 36 in the hands.
    let mut counts = 0u64;
    for &content in board.squares() {
        let i = square_index(content);
        w.put_code(BOARD_CODES[i]);
        counts += PIECE_COUNT_STEP[i];
    }

    for (c, color) in [Color::Black, Color::White].into_iter().enumerate() {
        let hand = pos.hand(color);
        counts += kind_counts(hand);
        let held = hand.counts();
        for k in 0..HAND_ORDER_KINDS {
            let (bits, width) = run(HAND_RUNS[c][k], HAND_CODES[c][k].len, held[k]);
            w.put(bits, width);
        }
    }

    // No kind outnumbers its set, so no byte borrows from the next.
    let boxed = PIECE_BOX_START_BYTES - counts;
    for k in 0..HAND_ORDER_KINDS {
        let (bits, width) = run(
            PIECE_BOX_RUNS[k],
            PIECE_BOX_CODES[k].len,
            (boxed >> (8 * k)) as u8,
        );
        w.put(bits, width);
    }

    w.finish()
}

/// Pack a [`Position`] into its 32-byte [`PackedSfen`], bit-identical to
/// YaneuraOu's `Position::sfen_pack`.
///
/// `pos` has one king a side and no more of a kind than one set of pieces
/// holds — what [`check_game_position`] admits, and every position legal moves
/// lead to from one it admitted. Nothing here checks it; a debug build
/// asserts it.
///
/// [`check_game_position`]: crate::sfen::check_game_position
pub fn sfen_pack(pos: &Position) -> PackedSfen {
    words_to_bytes(pack_words(pos))
}

/// LSB-first bit reader over the fixed 32-byte buffer. The bytes come from
/// outside, and a stream holding more pieces than one set can claim more than
/// its 256 bits, so a read past the last one is refused.
struct BitReader<'a> {
    data: &'a PackedSfen,
    cursor: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a PackedSfen) -> Self {
        Self { data, cursor: 0 }
    }

    #[inline]
    fn read_one_bit(&mut self) -> Result<bool, PackedSfenError> {
        if self.cursor >= PACKED_SFEN_BITS {
            return Err(PackedSfenError::StreamOverrun);
        }
        let bit = (self.data[self.cursor / 8] >> (self.cursor & 7)) & 1;
        self.cursor += 1;
        Ok(bit != 0)
    }

    fn read_n_bit(&mut self, n: u32) -> Result<u32, PackedSfenError> {
        let mut value = 0;
        for i in 0..n {
            if self.read_one_bit()? {
                value |= 1 << i;
            }
        }
        Ok(value)
    }

    #[inline]
    fn at_end(&self) -> bool {
        self.cursor >= PACKED_SFEN_BITS
    }
}

/// The kind a board code identifies, if `(code, bits)` is one. Every board code
/// has bit 0 set, so a leading zero bit — the empty-square code — cannot begin
/// one, and the caller reads it before asking.
fn board_kind_of_code(code: u32, bits: u32) -> Option<PieceKind> {
    HAND_ORDER
        .into_iter()
        .find(|&kind| huffman_board(kind) == (code, bits))
}

/// The kind a hand code identifies, if `(code, bits)` is one.
fn hand_kind_of_code(code: u32, bits: u32) -> Option<PieceKind> {
    HAND_ORDER.into_iter().find(|&kind| {
        let (board_code, board_bits) = huffman_board(kind);
        (board_code >> 1, board_bits - 1) == (code, bits)
    })
}

/// One board square, the inverse of [`board_code`]. `None` is an empty
/// square.
fn read_board_piece(r: &mut BitReader) -> Result<Option<Piece>, PackedSfenError> {
    let mut code = 0;
    let mut bits = 0;
    let kind = loop {
        if r.read_one_bit()? {
            code |= 1 << bits;
        }
        bits += 1;
        if code == 0 {
            return Ok(None);
        }
        if let Some(kind) = board_kind_of_code(code, bits) {
            break kind;
        }
        if bits >= MAX_BOARD_CODE_BITS {
            return Err(PackedSfenError::UnknownCode { code, bits });
        }
    };

    let promoted = kind != PieceKind::Gold && r.read_one_bit()?;
    let color = read_color(r)?;
    Ok(Some(if promoted {
        Piece::promoted(kind, color).expect("a promotable kind, gold having no promote bit")
    } else {
        Piece::new(kind, color)
    }))
}

/// One hand or piece-box entry, the inverse of [`hand_code`] and
/// [`piece_box_code`]. The promote bit a hand piece writes as zero is what
/// tells the two apart.
fn read_hand_piece(r: &mut BitReader) -> Result<HandEntry, PackedSfenError> {
    let mut code = 0;
    let mut bits = 0;
    let kind = loop {
        if r.read_one_bit()? {
            code |= 1 << bits;
        }
        bits += 1;
        if let Some(kind) = hand_kind_of_code(code, bits) {
            break kind;
        }
        if bits >= MAX_HAND_CODE_BITS {
            return Err(PackedSfenError::UnknownCode { code, bits });
        }
    };

    let in_piece_box = kind != PieceKind::Gold && r.read_one_bit()?;
    let color = read_color(r)?;
    Ok(HandEntry {
        kind,
        color,
        in_piece_box,
    })
}

/// A hand or piece-box entry as the stream spells it. A boxed gold arrives as a
/// promoted white silver: gold has no promote bit of its own, so the piece box
/// spells it with the silver code and the colour bit that a boxed silver leaves
/// zero. [`Self::piece_box_kind`] undoes that.
struct HandEntry {
    kind: PieceKind,
    color: Color,
    in_piece_box: bool,
}

impl HandEntry {
    fn piece_box_kind(&self) -> PieceKind {
        if self.kind == PieceKind::Silver && self.color == Color::White {
            PieceKind::Gold
        } else {
            self.kind
        }
    }
}

fn read_color(r: &mut BitReader) -> Result<Color, PackedSfenError> {
    Ok(if r.read_one_bit()? {
        Color::White
    } else {
        Color::Black
    })
}

/// Why a [`PackedSfen`] does not decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedSfenError {
    /// A king-square field naming no square: YaneuraOu marks a side that has
    /// no king with 81 or 82 there, and this build does not support a position
    /// without both kings. Every value from 81 up is refused the same way.
    MissingKing { color: Color, field: u32 },
    /// Both kings on one square.
    KingSquaresCollide(u32),
    /// Bits that begin no code in the Huffman table. Both tables are complete
    /// over their widths — every bit path ends at a piece — so this is what
    /// keeps a reader total should one stop being, not something a stream can
    /// say today.
    UnknownCode { code: u32, bits: u32 },
    /// A read past the last bit of the stream.
    StreamOverrun,
    /// More copies of a kind than the piece complement holds.
    TooManyPieces(PieceKind),
    /// Fewer copies of a kind than the piece complement holds — pieces the
    /// stream accounts for neither on the board, nor in a hand, nor in the
    /// piece box.
    MissingPieces(PieceKind),
}

impl fmt::Display for PackedSfenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PackedSfenError::MissingKing { color, field } => write!(
                f,
                "packed sfen: {color:?} king field {field} marks a missing king; \
                 positions without both kings are not supported"
            ),
            PackedSfenError::KingSquaresCollide(sq) => {
                write!(f, "packed sfen: both kings on square {sq}")
            }
            PackedSfenError::UnknownCode { code, bits } => {
                write!(f, "packed sfen: {bits}-bit prefix {code:#x} is not a code")
            }
            PackedSfenError::StreamOverrun => {
                f.write_str("packed sfen: read past the end of the stream")
            }
            PackedSfenError::TooManyPieces(kind) => {
                write!(f, "packed sfen: more {kind:?} than the piece set holds")
            }
            PackedSfenError::MissingPieces(kind) => {
                write!(f, "packed sfen: fewer {kind:?} than the piece set holds")
            }
        }
    }
}

impl std::error::Error for PackedSfenError {}

/// Charge one copy of `kind` against what the piece set has left.
fn take_piece(remaining: &mut [i32; 7], kind: PieceKind) -> Result<(), PackedSfenError> {
    let left = &mut remaining[kind.index()];
    if *left == 0 {
        return Err(PackedSfenError::TooManyPieces(kind));
    }
    *left -= 1;
    Ok(())
}

/// Rebuild the [`Position`] a [`PackedSfen`] encodes, the inverse of
/// [`sfen_pack`] (YaneuraOu's `Position::set_from_packed_sfen`, without its
/// file-flipping `mirror` argument).
///
/// The bytes may come from anywhere, so they are checked as they are read: a
/// king-square field of 81 or more — YaneuraOu's mark for a missing king — is
/// [`PackedSfenError::MissingKing`], refused before anything after it is read,
/// and a stream that runs past its 256 bits or accounts for a different set of
/// pieces than one is refused too.
///
/// The ply is not part of the 32 bytes, so the result carries ply 1; a caller
/// that needs the real one keeps it outside the code. Everything else — the
/// keys and the piece sets the board maintains — is rebuilt, so the result is
/// indistinguishable from the same position parsed from SFEN.
pub fn position_from_packed_sfen(packed: &PackedSfen) -> Result<Position, PackedSfenError> {
    let mut r = BitReader::new(packed);
    let side_to_move = read_color(&mut r)?;

    let mut pos = Position::empty();
    let mut remaining = PIECE_BOX_START;
    {
        // One guard over the whole board phase: it recomputes the check info on
        // drop, which is worth doing once rather than once per square.
        let mut board = pos.board_mut();

        for color in [Color::Black, Color::White] {
            let field = r.read_n_bit(7)?;
            let sq = u8::try_from(field)
                .ok()
                .and_then(Square::from_index)
                .ok_or(PackedSfenError::MissingKing { color, field })?;
            if board.get(sq).is_some() {
                return Err(PackedSfenError::KingSquaresCollide(field));
            }
            board.set(sq, Some(Piece::new(PieceKind::King, color)));
        }

        for index in 0..Square::COUNT as u8 {
            let sq = Square::from_index(index).expect("index < COUNT");
            // The kings are already placed, and the stream skips their squares.
            if board.get(sq).is_some() {
                continue;
            }
            if let Some(piece) = read_board_piece(&mut r)? {
                take_piece(&mut remaining, piece.kind)?;
                board.set(sq, Some(piece));
            }
        }
    }

    while !r.at_end() {
        let entry = read_hand_piece(&mut r)?;
        if entry.in_piece_box {
            take_piece(&mut remaining, entry.piece_box_kind())?;
            continue;
        }
        take_piece(&mut remaining, entry.kind)?;
        pos.hand_mut(entry.color).increment(entry.kind);
    }

    if let Some(kind) = HAND_ORDER
        .into_iter()
        .find(|kind| remaining[kind.index()] != 0)
    {
        return Err(PackedSfenError::MissingPieces(kind));
    }

    pos.set_side_to_move(side_to_move);
    // The board / hand / side mutations above go through the direct setters,
    // which bypass incremental key maintenance; seed the keys once here.
    pos.refresh_keys();
    Ok(pos)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::bitwise::{BitWriter, write_hand_piece};
    use super::*;
    use crate::move_::Move;
    use crate::text::test_text::{parse_sfen_str as parse_sfen, sfen_string as format_sfen};

    /// Parse an SFEN that may omit the trailing ply field, as YaneuraOu's own
    /// test vectors do.
    fn parse(sfen: &str) -> Position {
        let with_ply = if sfen.split(' ').count() == 3 {
            format!("{sfen} 1")
        } else {
            sfen.to_string()
        };
        parse_sfen(&with_ply).expect("valid sfen")
    }

    /// The SFEN minus its ply field — everything the 32 bytes encode.
    fn sfen_without_ply(pos: &Position) -> String {
        let sfen = format_sfen(pos);
        sfen.rsplit_once(' ')
            .expect("format_sfen always writes the ply field")
            .0
            .to_string()
    }

    fn assert_round_trips(pos: &Position, what: &str) {
        let decoded = position_from_packed_sfen(&sfen_pack(pos))
            .unwrap_or_else(|e| panic!("{what} failed to decode: {e}"));
        assert_eq!(sfen_without_ply(&decoded), sfen_without_ply(pos), "{what}");
        assert_eq!(decoded.key(), pos.key(), "key of {what}");
        assert_eq!(decoded.ply(), 1, "ply of {what}");
    }

    /// The eight standard handicaps, plus the two one-lance ones, as the
    /// weaker side sees them: the odds pieces sit in the piece box, which the
    /// even game leaves empty.
    const HANDICAP_SFENS: [&str; 10] = [
        "lnsgkgsn1/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
        "1nsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
        "lnsgkgsnl/1r7/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
        "lnsgkgsnl/7b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
        "lnsgkgsn1/7b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
        "lnsgkgsnl/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
        "1nsgkgsn1/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
        "2sgkgs2/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
        "3gkg3/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
        "4k4/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
    ];

    /// Mate-problem shapes: sparse boards, promoted pieces, both hands full,
    /// and — the two-king budget being what it is — a king for each side.
    const TSUME_SFENS: [&str; 6] = [
        "4k4/9/4r4/9/9/9/4K3B/9/9 b RG2gs2n3p 1",
        "k8/1P7/G8/1N2P4/9/9/9/9/8K b 2PG2pg 1",
        "4k4/3P3+PL/2N2PR2/1L2BNS2/4N4/9/9/9/4K4 b - 1",
        "9/4k4/9/9/9/9/9/4K4/9 b 9P9p 1",
        "4k4/9/9/9/9/9/9/9/4K4 b 2R2B2G2S2N2L9P 1",
        "4k4/3+P+P+P3/9/9/9/9/9/4K4/9 b GSNLRBrb 1",
    ];

    /// Vectors transcribed from YaneuraOu's own PackedSfen unit test, whose
    /// bytes came from a third implementation. They exercise the board, both
    /// hands, and the piece box.
    const CSHOGI_VECTORS: [(&str, [u8; 32]); 4] = [
        (
            "lnsgkgsnl/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w -",
            [
                89, 164, 81, 34, 12, 171, 68, 252, 44, 167, 68, 56, 94, 137, 240, 72, 132, 87, 34,
                60, 167, 68, 56, 86, 137, 248, 88, 70, 137, 48, 188, 126,
            ],
        ),
        (
            "lns1kgsnl/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w -",
            [
                89, 164, 81, 34, 12, 171, 68, 252, 44, 167, 68, 56, 94, 137, 240, 72, 4, 18, 225,
                57, 37, 194, 177, 74, 196, 199, 50, 74, 132, 97, 191, 126,
            ],
        ),
        (
            "lnsgkgsnl/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGK4 w -",
            [
                89, 164, 81, 34, 88, 37, 226, 199, 41, 17, 188, 18, 129, 68, 120, 37, 194, 115, 74,
                132, 99, 149, 136, 143, 101, 148, 8, 67, 106, 107, 191, 126,
            ],
        ),
        (
            "lnsgk4/9/ppppppppp/9/9/9/PPPPPPPPP/9/LNSGK4 w GBRgbr",
            [
                89, 36, 18, 1, 137, 128, 68, 64, 34, 144, 8, 175, 68, 120, 78, 137, 112, 172, 18,
                97, 25, 37, 194, 112, 30, 159, 251, 252, 166, 212, 218, 90,
            ],
        ),
    ];

    #[test]
    fn matches_reference_cshogi_vectors() {
        for (sfen, expected) in CSHOGI_VECTORS {
            let pos = parse(sfen);
            let packed = sfen_pack(&pos);
            assert_eq!(packed, expected, "packed sfen mismatch for {sfen}");
        }
    }

    #[test]
    fn ply_does_not_affect_packing() {
        let a =
            parse_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1").unwrap();
        let b =
            parse_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 99").unwrap();
        assert_eq!(sfen_pack(&a), sfen_pack(&b));
    }

    #[test]
    fn side_to_move_flips_bit0() {
        let black =
            parse_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1").unwrap();
        let white =
            parse_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1").unwrap();
        assert_eq!(sfen_pack(&black)[0] & 1, 0);
        assert_eq!(sfen_pack(&white)[0] & 1, 1);
    }

    #[test]
    fn fixture_sfens_pack_to_full_width() {
        // The parity fixtures reach promoted board pieces, both-colour hands
        // and sparse boards, which the transcribed vectors do not.
        for sfen in [
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "4k4/9/4r4/9/9/9/4K3B/9/9 b RG2gs2n3p 1",
            "k8/1P7/G8/1N2P4/9/9/9/9/8K b 2PG2pg 1",
            "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
            "4k4/3P3+PL/2N2PR2/1L2BNS2/4N4/9/9/9/4K4 b - 1",
            "9/4k4/9/9/9/9/9/4K4/9 b 9P9p 1",
        ] {
            let pos = parse_sfen(sfen).unwrap();
            let packed = sfen_pack(&pos);
            assert_eq!(packed.len(), 32, "sfen {sfen}");
        }
    }

    /// The bit-identity check in the decoding direction: the transcribed bytes
    /// rebuild the positions they were transcribed for.
    #[test]
    fn reference_cshogi_vectors_decode_back() {
        for (sfen, packed) in CSHOGI_VECTORS {
            let decoded = position_from_packed_sfen(&packed).expect("a reference vector decodes");
            // Compared through the parser rather than against the literal: the
            // vectors write a hand in a different order than `format_sfen`.
            assert_eq!(
                sfen_without_ply(&decoded),
                sfen_without_ply(&parse(sfen)),
                "decoded {sfen}"
            );
        }
    }

    #[test]
    fn start_handicap_and_tsume_positions_round_trip() {
        assert_round_trips(&Position::startpos(), "the start position");
        for sfen in HANDICAP_SFENS.into_iter().chain(TSUME_SFENS) {
            assert_round_trips(&parse_sfen(sfen).unwrap(), sfen);
        }
    }

    /// Every position reachable in `depth` plies, the root included.
    fn walk(pos: &mut Position, depth: u32, visit: &mut impl FnMut(&Position)) {
        visit(pos);
        if depth == 0 {
            return;
        }
        let mut moves: Vec<Move> = Vec::with_capacity(64);
        pos.generate_legal_all(&mut moves);
        for m in moves {
            let undo = pos.do_move(m);
            walk(pos, depth - 1, visit);
            pos.undo_move(m, undo);
        }
    }

    /// The property the opening book rests on, over every position three plies
    /// from the start: the code round trips, and two positions never share one.
    #[test]
    #[cfg_attr(miri, ignore)] // ~25k positions packed and decoded; far over the miri budget.
    fn perft_positions_round_trip_and_pack_distinctly() {
        let mut coded: HashMap<PackedSfen, String> = HashMap::new();
        let mut visited = 0;
        let mut visit = |pos: &Position| {
            visited += 1;
            let sfen = sfen_without_ply(pos);
            assert_round_trips(pos, &sfen);
            if let Some(other) = coded.insert(sfen_pack(pos), sfen.clone()) {
                assert_eq!(other, sfen, "two positions share one code");
            }
        };
        walk(&mut Position::startpos(), 3, &mut visit);
        // The perft counts of the first three plies, the root included.
        assert_eq!(visited, 1 + 30 + 900 + 25_470);
    }

    /// Both code tables are complete over their widths — every bit path ends at
    /// a piece — so the readers' `UnknownCode` guard stands unreached. It stays
    /// because the alternative to a total decoder is a panic on a table that
    /// stops being complete.
    #[test]
    fn every_bit_path_decodes_to_a_piece() {
        for width in [MAX_BOARD_CODE_BITS, MAX_HAND_CODE_BITS] {
            let board = width == MAX_BOARD_CODE_BITS;
            for path in 0..(1u32 << width) {
                let mut code = 0;
                let mut decoded = false;
                for bits in 1..=width {
                    code |= path & (1 << (bits - 1));
                    if (board && code == 0)
                        || if board {
                            board_kind_of_code(code, bits).is_some()
                        } else {
                            hand_kind_of_code(code, bits).is_some()
                        }
                    {
                        decoded = true;
                        break;
                    }
                }
                assert!(decoded, "no code on the {width}-bit path {path:#08b}");
            }
        }
    }

    #[test]
    fn code_width_bounds_hold_over_the_table() {
        for kind in HAND_ORDER {
            let (_, bits) = huffman_board(kind);
            assert!(bits <= MAX_BOARD_CODE_BITS, "{kind:?} board code");
            assert!(bits - 1 <= MAX_HAND_CODE_BITS, "{kind:?} hand code");
        }
    }

    /// A king-square field of 81 or more — YaneuraOu's mark for a side with no
    /// king is 81 or 82 — is refused as a missing king, for either side, before
    /// anything after it is read.
    #[test]
    fn rejects_a_missing_king() {
        for field in [81, 82, 127] {
            for color in [Color::Black, Color::White] {
                let mut w = BitWriter::new();
                w.write_one_bit(false);
                let (black, white) = match color {
                    Color::Black => (field, 40),
                    Color::White => (40, field),
                };
                w.write_n_bit(black, 7);
                w.write_n_bit(white, 7);
                let err = position_from_packed_sfen(&w.data).unwrap_err();
                assert_eq!(err, PackedSfenError::MissingKing { color, field });
                let message = err.to_string();
                assert!(
                    message.contains("missing king")
                        && message.contains("positions without both kings are not supported"),
                    "{message}"
                );
            }
        }
    }

    #[test]
    fn rejects_both_kings_on_one_square() {
        let mut w = BitWriter::new();
        w.write_one_bit(false);
        w.write_n_bit(40, 7);
        w.write_n_bit(40, 7);
        assert_eq!(
            position_from_packed_sfen(&w.data),
            Err(PackedSfenError::KingSquaresCollide(40))
        );
    }

    #[test]
    fn rejects_an_all_ones_buffer() {
        assert_eq!(
            position_from_packed_sfen(&[0xff; PACKED_SFEN_LEN]),
            Err(PackedSfenError::MissingKing {
                color: Color::Black,
                field: 127
            })
        );
    }

    #[test]
    fn rejects_a_nineteenth_pawn() {
        let mut w = BitWriter::new();
        w.write_one_bit(false);
        w.write_n_bit(0, 7);
        w.write_n_bit(1, 7);
        for _ in 0..Square::COUNT - 2 {
            w.write_one_bit(false);
        }
        for _ in 0..19 {
            write_hand_piece(&mut w, PieceKind::Pawn, Color::Black);
        }
        assert_eq!(
            position_from_packed_sfen(&w.data),
            Err(PackedSfenError::TooManyPieces(PieceKind::Pawn))
        );
    }

    #[test]
    fn rejects_a_truncated_stream() {
        let mut packed = sfen_pack(&Position::startpos());
        packed[PACKED_SFEN_LEN / 2..].fill(0);
        assert!(position_from_packed_sfen(&packed).is_err());
    }

    /// One set of pieces fills the stream to its last bit, wherever the pieces
    /// are, so only a piece too many can run past it: here every piece but a
    /// pawn sits in Black's hand, which ends three bits short, and a third rook
    /// begins there.
    #[test]
    fn rejects_a_code_that_runs_past_the_stream() {
        let mut w = BitWriter::new();
        w.write_one_bit(false);
        w.write_n_bit(0, 7);
        w.write_n_bit(1, 7);
        for _ in 0..Square::COUNT - 2 {
            w.write_one_bit(false);
        }
        for (kind, n) in [
            (PieceKind::Rook, 2),
            (PieceKind::Bishop, 2),
            (PieceKind::Gold, 4),
            (PieceKind::Silver, 4),
            (PieceKind::Knight, 4),
            (PieceKind::Lance, 4),
            (PieceKind::Pawn, 17),
        ] {
            for _ in 0..n {
                write_hand_piece(&mut w, kind, Color::Black);
            }
        }
        assert_eq!(w.cursor, PACKED_SFEN_BITS - 3);
        write_hand_piece(&mut w, PieceKind::Rook, Color::Black);
        assert_eq!(
            position_from_packed_sfen(&w.data),
            Err(PackedSfenError::StreamOverrun)
        );
    }

    /// Whatever the bits say, the answer is a `Result`. The king squares are
    /// seeded with real ones so the random bits are spent on the board, the
    /// hands and the piece box rather than on the field that guards them.
    #[test]
    #[cfg_attr(miri, ignore)] // 2k decodes; over the miri budget.
    fn random_streams_decode_or_err_but_never_panic() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next_bit = move || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_f491_4f6c_dd1d) & (1 << 33) != 0
        };

        for seed in 0..2000u32 {
            let mut w = BitWriter::new();
            w.write_one_bit(next_bit());
            w.write_n_bit(seed % Square::COUNT as u32, 7);
            w.write_n_bit((seed + 1 + seed / 81) % Square::COUNT as u32, 7);
            while w.cursor < PACKED_SFEN_BITS {
                w.write_one_bit(next_bit());
            }
            let _ = position_from_packed_sfen(&w.data);
        }
    }
}
