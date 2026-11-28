//! [`IncrementalPackedSfen`]: a position's [`PackedSfen`] kept up to date move
//! by move, by editing the 256-bit string in place instead of re-encoding it.
//!
//! The stream is a run of prefix codes, so a move changes at most three of
//! them: the origin square, the destination square, and one hand code. Every
//! move is **one pass** over the string: the edits of the move are applied
//! together, in the coordinates of the string before it, and each segment
//! between two edited codes is moved once by the sum of the length changes
//! below it. The width never changes:
//!
//! - an empty square is one bit, and a piece keeps its code length when it
//!   promotes, so a move without a capture only moves the bits between the
//!   two squares;
//! - a hand code is exactly one bit shorter than the same piece's board code,
//!   so a capture (origin `L → 1`, destination `C → L`, hand `0 → C − 1`) and
//!   a drop (hand `H → 0`, square `1 → H + 1`) both sum to zero, and nothing
//!   above the hand edit moves;
//! - the piece box never changes in a game, so where each hand group starts
//!   follows from the hand counts alone, counted down from the start of the
//!   piece box.
//!
//! The way back is the same pass with the roles of the two squares and the
//! hand edit reversed. Locating the codes takes the four board-code-length
//! sets this value keeps beside the string; the position supplies the pieces
//! and the hand counts.

use core::fmt;
use core::marker::PhantomData;

use super::bits::{Backend, Native};
use super::{
    BOARD_CODES, Code, HAND_CODES, HAND_ORDER, PACKED_SFEN_BITS, PIECE_BOX_CODES, PIECE_BOX_START,
    PackedSfen, bytes_to_words, kind_counts, pack_words, piece_index, words_to_bytes,
};
use crate::color::Color;
use crate::move_::Move;
use crate::piece::{Piece, PieceKind};
use crate::position::Position;

/// Bits 0..15: side to move and the two king squares.
const HEADER_BITS: u32 = 15;

/// The board-code length of each length class: an empty square, a pawn, a
/// lance, knight, silver or gold, a bishop or rook (promoted or not).
const CLASS_LEN: [u32; 4] = [1, 4, 6, 8];

/// The length class of a non-king piece kind.
#[inline(always)]
const fn class_of(kind: PieceKind) -> usize {
    match kind {
        PieceKind::Pawn => 1,
        PieceKind::Bishop | PieceKind::Rook => 3,
        _ => 2,
    }
}

#[inline(always)]
const fn bit(sq: u32) -> u128 {
    1 << sq
}

/// One code replaced by another: `old` bits at `off` become the `new`-bit
/// `code`. Offsets are in the string before the edit.
#[derive(Clone, Copy)]
struct Edit {
    off: u32,
    old: u32,
    new: u32,
    code: u64,
}

impl Edit {
    #[inline(always)]
    const fn new(off: u32, old: u32, code: Code) -> Self {
        Self {
            off,
            old,
            new: code.len as u32,
            code: code.bits as u64,
        }
    }

    /// The code of `old` bits at `off` deleted.
    #[inline(always)]
    const fn delete(off: u32, old: u32) -> Self {
        Self::new(off, old, Code::NONE)
    }

    #[inline(always)]
    const fn delta(self) -> i32 {
        self.new as i32 - self.old as i32
    }

    #[inline(always)]
    const fn end(self) -> u32 {
        self.off + self.old
    }
}

/// The empty square's code.
const EMPTY: Code = Code { bits: 0, len: 1 };

/// The sign of a segment's shift, as far as the call site knows it.
#[derive(Clone, Copy)]
enum Dir {
    Left,
    Right,
    Either,
}

#[inline(always)]
fn shift<B: Backend>(v: B::V, d: i32, dir: Dir) -> B::V {
    match dir {
        Dir::Left => B::shl(v, d as u32),
        Dir::Right => B::shr(v, (-d) as u32),
        Dir::Either => B::shift(v, d),
    }
}

/// Bits `lo..hi` of `v`.
#[inline(always)]
fn segment<B: Backend>(v: B::V, lo: u32, hi: u32) -> B::V {
    B::andnot(B::and(v, B::below(hi)), B::below(lo))
}

/// The bits below `first` and from `last.end()` up, both in place: the edits
/// between them sum to zero.
#[inline(always)]
fn outside<B: Backend>(v: B::V, first: u32, last: Edit) -> B::V {
    B::andnot(v, B::andnot(B::below(last.end()), B::below(first)))
}

/// Two edits in one pass, `e0` ending at or below `e1`, their length changes
/// cancelling.
#[inline(always)]
fn splice2<B: Backend>(v: B::V, e0: Edit, dir0: Dir, e1: Edit) -> B::V {
    debug_assert!(e0.end() <= e1.off);
    debug_assert_eq!(e0.delta() + e1.delta(), 0);
    let d0 = e0.delta();
    let mid = shift::<B>(segment::<B>(v, e0.end(), e1.off), d0, dir0);
    B::or(
        B::or(outside::<B>(v, e0.off, e1), mid),
        B::or(
            B::place(e0.code, e0.off),
            B::place(e1.code, (e1.off as i32 + d0) as u32),
        ),
    )
}

/// Three edits in one pass, in ascending order, their length changes
/// cancelling.
#[inline(always)]
fn splice3<B: Backend>(v: B::V, e0: Edit, dir0: Dir, e1: Edit, dir1: Dir, e2: Edit) -> B::V {
    debug_assert!(e0.end() <= e1.off && e1.end() <= e2.off);
    debug_assert_eq!(e0.delta() + e1.delta() + e2.delta(), 0);
    let d0 = e0.delta();
    let d1 = d0 + e1.delta();
    let mid0 = shift::<B>(segment::<B>(v, e0.end(), e1.off), d0, dir0);
    let mid1 = shift::<B>(segment::<B>(v, e1.end(), e2.off), d1, dir1);
    B::or(
        B::or(outside::<B>(v, e0.off, e2), B::or(mid0, mid1)),
        B::or(
            B::or(
                B::place(e0.code, e0.off),
                B::place(e1.code, (e1.off as i32 + d0) as u32),
            ),
            B::place(e2.code, (e2.off as i32 + d1) as u32),
        ),
    )
}

/// The 14 hand counts as the bytes of a `u128`, byte `7·colour + kind`.
#[inline(always)]
fn hand_counts(pos: &Position) -> u128 {
    u128::from(kind_counts(pos.hand(Color::Black)))
        | u128::from(kind_counts(pos.hand(Color::White))) << (8 * HAND_ORDER.len())
}

const fn bytes(at: &[usize]) -> u128 {
    let mut m = 0;
    let mut i = 0;
    while i < at.len() {
        m |= 0xff << (8 * at[i]);
        i += 1;
    }
    m
}

const NOT_PAWN: u128 = bytes(&[1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]);
const BISHOP_ROOK: u128 = bytes(&[5, 6, 12, 13]);

/// Each count times its hand-code length: 3 for a pawn, 5 for a lance, knight,
/// silver or gold, 7 for a bishop or rook. A weighted byte is at most
/// 18 × 3 = 54 and the inner sum at most 36 before the doubling, so no byte
/// carries into the next.
#[inline(always)]
fn hand_bits(m: u128) -> u128 {
    m + ((m + (m & NOT_PAWN) + (m & BISHOP_ROOK)) << 1)
}

/// The sum of the bytes of `x`. A whole piece set in hand weighs 162 bits, so
/// the sum fits a byte, which one multiply collects.
#[inline(always)]
fn byte_sum(x: u128) -> u32 {
    let s = x as u64 + (x >> 64) as u64;
    (s.wrapping_mul(0x0101_0101_0101_0101) >> 56) as u32
}

/// The generic form of [`IncrementalPackedSfen`], over a string backend.
pub(crate) struct Tracker<B: Backend> {
    words: [u64; 4],
    /// The squares of each length class, by [`CLASS_LEN`]; the kings' squares
    /// are in none, since a king has no board code.
    len_sets: [u128; 4],
    /// Where the piece box starts: 256 less its codes' length.
    top: u32,
    _backend: PhantomData<B>,
}

impl<B: Backend> Clone for Tracker<B> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<B: Backend> Copy for Tracker<B> {}

impl<B: Backend> PartialEq for Tracker<B> {
    fn eq(&self, other: &Self) -> bool {
        self.words == other.words && self.len_sets == other.len_sets && self.top == other.top
    }
}
impl<B: Backend> Eq for Tracker<B> {}

impl<B: Backend> fmt::Debug for Tracker<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IncrementalPackedSfen")
            .field("packed", &self.packed())
            .finish_non_exhaustive()
    }
}

/// What a move did to the board, as the length-set toggles see it.
#[derive(Clone, Copy)]
struct Change {
    from: u32,
    to: u32,
    /// The moving piece before the move; for a drop, the dropped piece.
    piece: Piece,
    captured: Option<Piece>,
    drop: bool,
    promote: bool,
}

impl<B: Backend> Tracker<B> {
    pub(crate) fn new(pos: &Position) -> Option<Self> {
        pos.king_square(Color::Black)?;
        pos.king_square(Color::White)?;
        let mut len_sets = [0u128; 4];
        let mut kings = 0;
        let mut counts = kind_counts(pos.hand(Color::Black)) + kind_counts(pos.hand(Color::White));
        for (sq, square) in pos.board().squares().iter().enumerate() {
            match square {
                None => len_sets[0] |= 1 << sq,
                Some(p) if p.kind == PieceKind::King => kings += 1,
                Some(p) => {
                    len_sets[class_of(p.kind)] |= 1 << sq;
                    counts += 1 << (8 * p.kind.index());
                }
            }
        }
        if kings != 2 {
            return None;
        }
        let mut box_len = 0;
        for (k, &start) in PIECE_BOX_START.iter().enumerate() {
            let left = start - i32::from((counts >> (8 * k)) as u8);
            if left < 0 {
                return None;
            }
            box_len += left as u32 * u32::from(PIECE_BOX_CODES[k].len);
        }
        let (words, len) = pack_words(pos);
        debug_assert_eq!(len, PACKED_SFEN_BITS);
        Some(Self {
            words,
            len_sets,
            top: PACKED_SFEN_BITS as u32 - box_len,
            _backend: PhantomData,
        })
    }

    #[cfg(test)]
    pub(crate) fn words(&self) -> [u64; 4] {
        self.words
    }

    pub(crate) fn packed(&self) -> PackedSfen {
        words_to_bytes(self.words)
    }

    /// Where the code of `sq` starts — or, for a king's square, where it would.
    #[inline(always)]
    fn offset(&self, sq: u32) -> u32 {
        let m = bit(sq) - 1;
        let mut s = HEADER_BITS;
        for (set, len) in self.len_sets.iter().zip(CLASS_LEN) {
            s += (set & m).count_ones() * len;
        }
        s
    }

    /// Where hand group `(color, kind)` starts in `pos`: below the piece box
    /// lie the group, the groups after it, and nothing else.
    #[inline(always)]
    fn hand_start(&self, pos: &Position, color: Color, kind: PieceKind) -> u32 {
        let below = (1u128 << (8 * (color.index() * HAND_ORDER.len() + kind.index()))) - 1;
        self.top - byte_sum(hand_bits(hand_counts(pos) & !below))
    }

    /// Toggle the length sets for `c`. Every change is an XOR, so the same
    /// call undoes it.
    #[inline(always)]
    fn toggle(&mut self, c: Change) {
        let to = bit(c.to);
        if c.drop {
            self.len_sets[0] ^= to;
            self.len_sets[class_of(c.piece.kind)] ^= to;
            return;
        }
        let from = bit(c.from);
        match c.captured {
            None => self.len_sets[0] ^= to,
            Some(cap) => self.len_sets[class_of(cap.kind)] ^= to,
        }
        self.len_sets[0] ^= from;
        if c.piece.kind != PieceKind::King {
            self.len_sets[class_of(c.piece.kind)] ^= from | to;
        }
    }

    /// The king-square field change of a king move by `mover`.
    #[inline(always)]
    fn king_field(mover: Color, c: Change) -> u64 {
        u64::from(c.from ^ c.to) << if mover == Color::Black { 1 } else { 8 }
    }

    /// The string after `c` played by `mover` from the position `before`,
    /// whose string `v` is.
    #[inline(always)]
    fn forward(&self, v: B::V, before: &Position, mover: Color, c: Change) -> B::V {
        let b = self.offset(c.to);
        if c.drop {
            let code = BOARD_CODES[piece_index(c.piece)];
            let hand = HAND_CODES[mover.index()][c.piece.kind.index()];
            let h = self.hand_start(before, mover, c.piece.kind);
            // The hand lies above the board, so the board edit comes first.
            return splice2::<B>(
                v,
                Edit::new(b, 1, code),
                Dir::Left,
                Edit::delete(h, u32::from(hand.len)),
            );
        }
        let a = self.offset(c.from);
        let king = c.piece.kind == PieceKind::King;
        let v = match c.captured {
            None if king => {
                // A zero-length slot at the origin, the destination's empty
                // code deleted; equal offsets put the slot first.
                if a <= b {
                    splice2::<B>(v, Edit::new(a, 0, EMPTY), Dir::Left, Edit::delete(b, 1))
                } else {
                    splice2::<B>(v, Edit::delete(b, 1), Dir::Right, Edit::new(a, 0, EMPTY))
                }
            }
            None => {
                let pc = BOARD_CODES[piece_index(c.piece)];
                let ac = BOARD_CODES[piece_index(self::after_piece(c))];
                let l = u32::from(pc.len);
                if a < b {
                    splice2::<B>(v, Edit::new(a, l, EMPTY), Dir::Right, Edit::new(b, 1, ac))
                } else {
                    splice2::<B>(v, Edit::new(b, 1, ac), Dir::Left, Edit::new(a, l, EMPTY))
                }
            }
            Some(cap) => {
                // Origin, destination and hand insertion. Above the second
                // board edit the shift is the two board changes together,
                // `1 − (captured length)`: always right.
                let cc = u32::from(BOARD_CODES[piece_index(cap)].len);
                let hand = HAND_CODES[mover.index()][cap.kind.index()];
                let h = Edit::new(self.hand_start(before, mover, cap.kind), 0, hand);
                if king {
                    if a <= b {
                        splice3::<B>(
                            v,
                            Edit::new(a, 0, EMPTY),
                            Dir::Left,
                            Edit::delete(b, cc),
                            Dir::Right,
                            h,
                        )
                    } else {
                        splice3::<B>(
                            v,
                            Edit::delete(b, cc),
                            Dir::Right,
                            Edit::new(a, 0, EMPTY),
                            Dir::Right,
                            h,
                        )
                    }
                } else {
                    let pc = BOARD_CODES[piece_index(c.piece)];
                    let ac = BOARD_CODES[piece_index(self::after_piece(c))];
                    let l = u32::from(pc.len);
                    if a < b {
                        splice3::<B>(
                            v,
                            Edit::new(a, l, EMPTY),
                            Dir::Right,
                            Edit::new(b, cc, ac),
                            Dir::Right,
                            h,
                        )
                    } else {
                        // The destination's change alone, `moved − captured`,
                        // has either sign.
                        splice3::<B>(
                            v,
                            Edit::new(b, cc, ac),
                            Dir::Either,
                            Edit::new(a, l, EMPTY),
                            Dir::Right,
                            h,
                        )
                    }
                }
            }
        };
        if king {
            B::xor_low(v, Self::king_field(mover, c))
        } else {
            v
        }
    }

    /// The string before `c`, played by `mover`, from the position `after`
    /// it, whose string `v` is: the edits of [`Self::forward`] with the
    /// squares' roles swapped and the hand edit reversed.
    #[inline(always)]
    fn backward(&self, v: B::V, after: &Position, mover: Color, c: Change) -> B::V {
        // In the string after the move, the destination holds the moved piece
        // (a king: a zero-length slot) and the origin is empty.
        let b = self.offset(c.to);
        if c.drop {
            let code = BOARD_CODES[piece_index(c.piece)];
            let hand = HAND_CODES[mover.index()][c.piece.kind.index()];
            let h = self.hand_start(after, mover, c.piece.kind);
            return splice2::<B>(
                v,
                Edit::new(b, u32::from(code.len), EMPTY),
                Dir::Right,
                Edit::new(h, 0, hand),
            );
        }
        let a = self.offset(c.from);
        let king = c.piece.kind == PieceKind::King;
        let v = match c.captured {
            None if king => {
                if b <= a {
                    splice2::<B>(v, Edit::new(b, 0, EMPTY), Dir::Left, Edit::delete(a, 1))
                } else {
                    splice2::<B>(v, Edit::delete(a, 1), Dir::Right, Edit::new(b, 0, EMPTY))
                }
            }
            None => {
                let pc = BOARD_CODES[piece_index(c.piece)];
                let l = u32::from(pc.len);
                if b < a {
                    splice2::<B>(v, Edit::new(b, l, EMPTY), Dir::Right, Edit::new(a, 1, pc))
                } else {
                    splice2::<B>(v, Edit::new(a, 1, pc), Dir::Left, Edit::new(b, l, EMPTY))
                }
            }
            Some(cap) => {
                // Origin restored, destination back to the captured piece, the
                // hand code removed. Above the second board edit the shift is
                // `(captured length) − 1`: always left.
                let capc = BOARD_CODES[piece_index(cap)];
                let hand = HAND_CODES[mover.index()][cap.kind.index()];
                let h = Edit::delete(self.hand_start(after, mover, cap.kind), u32::from(hand.len));
                if king {
                    if a < b {
                        splice3::<B>(
                            v,
                            Edit::delete(a, 1),
                            Dir::Right,
                            Edit::new(b, 0, capc),
                            Dir::Left,
                            h,
                        )
                    } else {
                        splice3::<B>(
                            v,
                            Edit::new(b, 0, capc),
                            Dir::Left,
                            Edit::delete(a, 1),
                            Dir::Left,
                            h,
                        )
                    }
                } else {
                    let pc = BOARD_CODES[piece_index(c.piece)];
                    let l = u32::from(pc.len);
                    if a < b {
                        splice3::<B>(
                            v,
                            Edit::new(a, 1, pc),
                            Dir::Left,
                            Edit::new(b, l, capc),
                            Dir::Left,
                            h,
                        )
                    } else {
                        splice3::<B>(
                            v,
                            Edit::new(b, l, capc),
                            Dir::Either,
                            Edit::new(a, 1, pc),
                            Dir::Left,
                            h,
                        )
                    }
                }
            }
        };
        if king {
            B::xor_low(v, Self::king_field(mover, c))
        } else {
            v
        }
    }

    /// The change `m` makes, read from the position before it.
    #[inline(always)]
    fn change_before(before: &Position, m: Move) -> Change {
        let to = u32::from(m.to_sq().index());
        if m.is_drop() {
            return Change {
                from: to,
                to,
                piece: Piece::new(m.dropped_piece_kind(), before.side_to_move()),
                captured: None,
                drop: true,
                promote: false,
            };
        }
        let squares = before.board().squares();
        let from = m.from_sq().index();
        Change {
            from: u32::from(from),
            to,
            piece: squares[usize::from(from)].expect("a piece on the origin"),
            captured: squares[to as usize],
            drop: false,
            promote: m.is_promote(),
        }
    }

    /// The change `m` made, read from the position after it and the piece it
    /// captured.
    #[inline(always)]
    fn change_after(after: &Position, m: Move, captured: Option<Piece>) -> Change {
        let to = m.to_sq().index();
        let mover = after.side_to_move().flip();
        if m.is_drop() {
            return Change {
                from: u32::from(to),
                to: u32::from(to),
                piece: Piece::new(m.dropped_piece_kind(), mover),
                captured: None,
                drop: true,
                promote: false,
            };
        }
        let mut piece =
            after.board().squares()[usize::from(to)].expect("a piece on the destination");
        let promote = m.is_promote();
        if promote {
            piece.promoted = false;
        }
        Change {
            from: u32::from(m.from_sq().index()),
            to: u32::from(to),
            piece,
            captured,
            drop: false,
            promote,
        }
    }

    #[inline(always)]
    pub(crate) fn advance(&mut self, before: &Position, m: Move) -> [u64; 4] {
        let saved = self.words;
        let c = Self::change_before(before, m);
        debug_assert!(c.captured.is_none_or(|p| p.kind != PieceKind::King));
        let v = self.forward(B::load(&self.words), before, before.side_to_move(), c);
        // After the offsets: they are those of the string before the move.
        self.toggle(c);
        self.words = B::store(B::xor_low(v, 1));
        saved
    }

    #[inline(always)]
    pub(crate) fn retreat(&mut self, after: &Position, m: Move, captured: Option<Piece>) {
        let c = Self::change_after(after, m, captured);
        let mover = after.side_to_move().flip();
        let v = self.backward(B::load(&self.words), after, mover, c);
        self.toggle(c);
        self.words = B::store(B::xor_low(v, 1));
    }

    #[inline(always)]
    pub(crate) fn restore(
        &mut self,
        after: &Position,
        m: Move,
        captured: Option<Piece>,
        saved: [u64; 4],
    ) {
        self.toggle(Self::change_after(after, m, captured));
        self.words = saved;
    }

    /// What [`Self::advance`] spends before it edits the string: reading the
    /// move, locating the codes it changes, and toggling the length sets. The
    /// sum of the offsets keeps the work alive.
    #[cfg(all(test, target_arch = "x86_64", not(miri)))]
    #[inline(always)]
    pub(crate) fn locate(&mut self, before: &Position, m: Move) -> u32 {
        let c = Self::change_before(before, m);
        let mover = before.side_to_move();
        let mut s = self.offset(c.to);
        if c.drop {
            s += self.hand_start(before, mover, c.piece.kind);
        } else {
            s += self.offset(c.from);
            if let Some(cap) = c.captured {
                s += self.hand_start(before, mover, cap.kind);
            }
        }
        self.toggle(c);
        s
    }

    #[inline(always)]
    pub(crate) fn pass(&mut self) {
        self.words[0] ^= 1;
    }
}

/// The piece on the destination after `c`.
#[inline(always)]
const fn after_piece(c: Change) -> Piece {
    Piece {
        promoted: c.piece.promoted || c.promote,
        ..c.piece
    }
}

/// A position's [`PackedSfen`], kept up to date move by move.
///
/// The value lives beside a [`Position`] rather than inside it: it is created
/// from a position, and each update reads the position on one side of the
/// move for the pieces and hand counts. It keeps the 32 bytes and, to locate a
/// square's code without a scan, the squares of each board-code length. The
/// bytes are always what [`super::sfen_pack`] would return for the position it
/// follows.
///
/// It covers every position with exactly one king per side and no more of a
/// kind than the piece set holds — the even game and every handicap — and
/// every legal move between such positions; [`Self::new`] turns the others
/// away. On a build targeting AVX-512F, VL and VBMI2 the string is edited in
/// one 256-bit register, otherwise in four 64-bit words; the bytes are the
/// same either way.
///
/// ```no_run
/// use yorkie_state::{IncrementalPackedSfen, Position, sfen_pack};
///
/// let mut pos = Position::startpos();
/// let mut packed = IncrementalPackedSfen::new(&pos).unwrap();
/// let mut moves = Vec::new();
/// pos.generate_legal_all(&mut moves);
/// let m = moves[0];
///
/// let saved = packed.advance(&pos, m);
/// let undo = pos.do_move(m);
/// assert_eq!(packed.packed(), sfen_pack(&pos));
///
/// packed.retreat(&pos, m, undo.captured());
/// pos.undo_move(m, undo);
/// assert_eq!(packed.packed(), saved);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IncrementalPackedSfen(Tracker<Native>);

impl IncrementalPackedSfen {
    /// The value for `pos`, or `None` when `pos` lacks a king, has more than
    /// one king on a side, or holds more of a kind than the piece set has.
    pub fn new(pos: &Position) -> Option<Self> {
        Tracker::new(pos).map(Self)
    }

    /// The current 32 bytes.
    #[inline]
    pub fn packed(&self) -> PackedSfen {
        self.0.packed()
    }

    /// Update for `m`, played from `before`, the position before it (the move
    /// not yet made on it). Returns the bytes before the move, which
    /// [`Self::restore`] takes back.
    ///
    /// `m` must be a legal move of `before`; it never captures a king.
    #[inline]
    pub fn advance(&mut self, before: &Position, m: Move) -> PackedSfen {
        words_to_bytes(self.0.advance(before, m))
    }

    /// Take `m` back, from `after`, the position after it (the move not yet
    /// undone on it), and the piece `m` captured (`Undo::captured`). This is
    /// the inverse of [`Self::advance`]: it needs nothing saved.
    #[inline]
    pub fn retreat(&mut self, after: &Position, m: Move, captured: Option<Piece>) {
        self.0.retreat(after, m, captured);
    }

    /// Take `m` back as [`Self::retreat`] does, but by restoring `saved`, the
    /// bytes [`Self::advance`] returned for it.
    #[inline]
    pub fn restore(
        &mut self,
        after: &Position,
        m: Move,
        captured: Option<Piece>,
        saved: &PackedSfen,
    ) {
        self.0.restore(after, m, captured, bytes_to_words(saved));
    }

    /// Update for a null move: only the side to move changes, so this is its
    /// own inverse.
    #[inline]
    pub fn pass(&mut self) {
        self.0.pass();
    }
}
