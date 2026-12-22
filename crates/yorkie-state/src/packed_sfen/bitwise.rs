//! A second PackedSfen writer that emits the stream one bit at a time, square
//! by square, in the reference's own shape. The tests hold [`sfen_pack`] to it
//! byte for byte, and build malformed streams for the decoder with its
//! [`BitWriter`].
//!
//! [`sfen_pack`]: super::sfen_pack

use super::{HAND_ORDER, PACKED_SFEN_LEN, PackedSfen, huffman_board};
use crate::color::Color;
use crate::piece::{Piece, PieceKind};
use crate::position::Position;
use crate::square::Square;

/// LSB-first bit writer over the fixed 32-byte buffer.
pub(super) struct BitWriter {
    pub(super) data: PackedSfen,
    pub(super) cursor: usize,
}

impl BitWriter {
    pub(super) fn new() -> Self {
        Self {
            data: [0; PACKED_SFEN_LEN],
            cursor: 0,
        }
    }

    pub(super) fn write_one_bit(&mut self, b: bool) {
        let byte = self.cursor / 8;
        // An over-populated illegal position would otherwise index past the
        // end; the bits past 256 are dropped, as the encoder drops them.
        if b && byte < PACKED_SFEN_LEN {
            self.data[byte] |= 1 << (self.cursor & 7);
        }
        self.cursor += 1;
    }

    pub(super) fn write_n_bit(&mut self, d: u32, n: u32) {
        for i in 0..n {
            self.write_one_bit((d & (1 << i)) != 0);
        }
    }
}

/// A board piece (`write_board_piece_to_stream`): code, then a promote bit
/// except for gold, then a colour bit.
fn write_board_piece(w: &mut BitWriter, piece: Piece) {
    let (code, bits) = huffman_board(piece.kind);
    w.write_n_bit(code, bits);
    if piece.kind != PieceKind::Gold {
        w.write_one_bit(piece.promoted);
    }
    w.write_one_bit(piece.color == Color::White);
}

/// A hand piece (`write_hand_piece_to_stream`): the board code with its low
/// bit dropped, then a forced-unpromoted bit except for gold, then a colour
/// bit.
pub(super) fn write_hand_piece(w: &mut BitWriter, kind: PieceKind, color: Color) {
    let (code, bits) = huffman_board(kind);
    w.write_n_bit(code >> 1, bits - 1);
    if kind != PieceKind::Gold {
        w.write_one_bit(false);
    }
    w.write_one_bit(color == Color::White);
}

/// Locate a colour's king, or `SQ_NB` when it is absent.
fn king_square(pos: &Position, color: Color) -> u32 {
    for index in 0..Square::COUNT as u8 {
        let sq = Square::from_index(index).expect("index < COUNT");
        if let Some(p) = pos.board().get(sq)
            && p.kind == PieceKind::King
            && p.color == color
        {
            return sq.index() as u32;
        }
    }
    Square::COUNT as u32
}

/// The PackedSfen of `pos`, one bit at a time, with the number of bits the
/// stream asked for (256 for every position with both kings and the whole set
/// on the board or in a hand, which leaves the reference's piece box empty).
pub(super) fn sfen_pack_bitwise(pos: &Position) -> (PackedSfen, usize) {
    let mut w = BitWriter::new();

    w.write_one_bit(pos.side_to_move() == Color::White);

    w.write_n_bit(king_square(pos, Color::Black), 7);
    w.write_n_bit(king_square(pos, Color::White), 7);

    for index in 0..Square::COUNT as u8 {
        let sq = Square::from_index(index).expect("index < COUNT");
        match pos.board().get(sq) {
            Some(p) if p.kind == PieceKind::King => {}
            Some(p) => write_board_piece(&mut w, p),
            None => w.write_one_bit(false),
        }
    }

    for color in [Color::Black, Color::White] {
        for kind in HAND_ORDER {
            for _ in 0..pos.hand(color).count(kind) {
                write_hand_piece(&mut w, kind, color);
            }
        }
    }

    (w.data, w.cursor)
}
