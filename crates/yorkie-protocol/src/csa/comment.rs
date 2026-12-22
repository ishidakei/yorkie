//! The comment a `verbose2` build appends to each move it sends: the search's
//! evaluation and principal variation, in the form floodgate's bridge between
//! a USI engine and a CSA server writes them.
//!
//! The comment follows the move on the same line, after a comma:
//! `+7776FU,'* 30 -3334FU +2726FU`. After `'* ` comes the evaluation in
//! centipawns from Black's point of view, then the principal variation in CSA
//! notation from the move after the one sent, each move preceded by a single
//! space. A server that knows the extension writes what follows the comma into
//! its game record as a comment and judges the move alone; the extension is
//! not part of the protocol, and a server that follows the standard strictly
//! may take the line for an illegal move.
//!
//! What gets a comment, and what is sent in the cases with no plain
//! centipawn figure:
//!
//! - A move the search chose: the comment, from the last principal variation
//!   the search reported for its first line, provided that line starts with
//!   the move sent. A line the search reported for another root gets no
//!   comment rather than a wrong one.
//! - A mate score: [`MATE_CP`], with the winner's sign. The comment has no
//!   notation for a mate distance, and the bridge forwards only a `score cp`;
//!   a figure beyond any centipawn score the evaluation produces says "won"
//!   or "lost" to any reader of the record, and the variation shows the
//!   distance.
//! - A variation with nothing beyond the move sent: the evaluation alone,
//!   `'* 30`. The evaluation is still the search's verdict on the move.
//! - A move in the variation that is not legal where it stands ends the
//!   variation before it, so the server is never sent a move it could not
//!   read. A variation too long for the line is cut at a move boundary.
//! - A book move: no comment. Nothing was searched, and the book's stored
//!   value is not this engine's evaluation of the position.
//! - `%TORYO` and `%KACHI`: no comment. They end the game rather than move in
//!   it, and the extension is defined for moves.

use yorkie_search::VALUE_DECISIVE;
use yorkie_state::{CSA_MOVE_LEN, Color, CsaMoveBuf, Move, Position, TextWriter, parse_csa_move};
use yorkie_storage::Value;

use crate::engine::PAWN_VALUE;

/// The evaluation sent for a mate, signed by the winner from Black's point of
/// view.
pub(crate) const MATE_CP: i64 = 100_000;

/// The search's last reported line and the position it was searched from.
pub(crate) struct Commentary {
    /// The position the owed move is played from.
    root: Option<Position>,
    /// A line has been reported since the move came to be owed.
    reported: bool,
    /// Its score, from the side to move at the root.
    score: Value,
    /// Its moves, the root move first.
    pv: Vec<Move>,
}

impl Commentary {
    /// Nothing reported, and no move owed.
    pub(crate) const fn new() -> Self {
        Self {
            root: None,
            reported: false,
            score: 0,
            pv: Vec::new(),
        }
    }

    /// A move is owed from `root`: what was reported before belongs to another
    /// move.
    pub(crate) fn begin(&mut self, root: &Position) {
        match &mut self.root {
            Some(pos) => pos.clone_from(root),
            None => self.root = Some(root.clone()),
        }
        self.reported = false;
    }

    /// The search reported its first line.
    pub(crate) fn report(&mut self, score: Value, pv: &[Move]) {
        self.reported = true;
        self.score = score;
        self.pv.clear();
        self.pv.extend_from_slice(pv);
    }

    /// Nothing reported so far is to be sent: the reply did not come from the
    /// search.
    pub(crate) fn forget(&mut self) {
        self.reported = false;
    }

    /// Append the comment for `mv` to `out`, a comma first; nothing when no
    /// reported line starts with `mv`, or when the comment would not fit in
    /// `room` bytes of `out`.
    #[expect(
        clippy::needless_range_loop,
        reason = "each move is read from the variation by its index, not held by an iterator over it"
    )]
    pub(crate) fn write(&self, mv: Move, out: &mut TextWriter<'_>, room: usize) {
        let Some(root) = &self.root else {
            return;
        };
        if !self.reported || self.pv.first() != Some(&mv) || !legal(root, mv) {
            return;
        }
        let mut bytes = [0u8; 32];
        let mut head = TextWriter::new(&mut bytes);
        head.bytes(b",'* ")
            .i64(black_cp(self.score, root.side_to_move()));
        if out.len() + head.len() > room {
            return;
        }
        out.bytes(head.as_bytes());
        let mut pos = root.clone();
        let _ = pos.do_move(mv);
        let mut buf = CsaMoveBuf::new();
        for i in 1..self.pv.len() {
            let m = self.pv[i];
            if out.len() + 1 + CSA_MOVE_LEN > room || !legal(&pos, m) {
                break;
            }
            out.byte(b' ').bytes(buf.format(m));
            let _ = pos.do_move(m);
        }
    }
}

/// Whether `m` is a move in `pos` whose CSA text reads back as `m` there.
fn legal(pos: &Position, m: Move) -> bool {
    m.is_ok() && parse_csa_move(CsaMoveBuf::new().format(m), pos) == Ok(m)
}

/// `v`, a score from `side`'s point of view, in centipawns from Black's.
fn black_cp(v: Value, side: Color) -> i64 {
    let cp = if v.abs() >= VALUE_DECISIVE {
        MATE_CP * i64::from(v.signum())
    } else {
        i64::from(100 * v / PAWN_VALUE)
    };
    match side {
        Color::Black => cp,
        Color::White => -cp,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use yorkie_search::VALUE_MATE_FLAT;
    use yorkie_search::csa_wire::COMMENT_BYTES;
    use yorkie_state::parse_usi_move;

    fn moves(pos: &Position, usi: &[&str]) -> Vec<Move> {
        let mut pos = pos.clone();
        usi.iter()
            .map(|t| {
                let m = parse_usi_move(t.as_bytes(), &pos).unwrap();
                let _ = pos.do_move(m);
                m
            })
            .collect()
    }

    fn comment(root: &Position, score: Value, pv: &[Move], room: usize) -> String {
        let mut c = Commentary::new();
        c.begin(root);
        c.report(score, pv);
        let mut bytes = [0u8; 4 * COMMENT_BYTES];
        let mut out = TextWriter::new(&mut bytes);
        c.write(pv[0], &mut out, room);
        String::from_utf8(out.as_bytes().to_vec()).unwrap()
    }

    #[test]
    fn the_score_is_black_s_and_the_variation_follows_the_move_sent() {
        let root = Position::startpos();
        let pv = moves(&root, &["7g7f", "3c3d", "2g2f"]);
        let cp = 100 * 45 / PAWN_VALUE;
        assert_eq!(
            comment(&root, 45, &pv, COMMENT_BYTES),
            format!(",'* {cp} -3334FU +2726FU")
        );

        let mut after = Position::startpos();
        let _ = after.do_move(pv[0]);
        let pv = moves(&after, &["3c3d", "2g2f"]);
        assert_eq!(
            comment(&after, 45, &pv, COMMENT_BYTES),
            format!(",'* -{cp} +2726FU")
        );
    }

    #[test]
    fn a_mate_is_sent_as_the_mate_figure_with_the_winner_s_sign() {
        let root = Position::startpos();
        let pv = moves(&root, &["7g7f"]);
        for (v, want) in [
            (32000 - 3, MATE_CP),
            (-32000 + 2, -MATE_CP),
            (VALUE_MATE_FLAT, MATE_CP),
            (-VALUE_MATE_FLAT, -MATE_CP),
        ] {
            assert_eq!(comment(&root, v, &pv, COMMENT_BYTES), format!(",'* {want}"));
        }
        let mut after = Position::startpos();
        let _ = after.do_move(pv[0]);
        let pv = moves(&after, &["3c3d"]);
        assert_eq!(
            comment(&after, 32000 - 5, &pv, COMMENT_BYTES),
            format!(",'* -{MATE_CP}")
        );
    }

    #[test]
    fn a_variation_of_the_move_alone_sends_the_evaluation_alone() {
        let root = Position::startpos();
        let pv = moves(&root, &["2g2f"]);
        assert_eq!(comment(&root, 0, &pv, COMMENT_BYTES), ",'* 0");
    }

    #[test]
    fn a_move_not_legal_in_sequence_ends_the_variation() {
        let root = Position::startpos();
        let mut pv = moves(&root, &["7g7f", "3c3d"]);
        // Black's 3c3d again, where White's 3c is empty and Black is to move.
        pv.push(pv[1]);
        pv.push(moves(&root, &["2g2f"])[0]);
        assert_eq!(comment(&root, 0, &pv, COMMENT_BYTES), ",'* 0 -3334FU");
        // A sentinel is not a move.
        let pv = [pv[0], Move::null(), pv[1]];
        assert_eq!(comment(&root, 0, &pv, COMMENT_BYTES), ",'* 0");
    }

    #[test]
    fn a_line_that_does_not_start_with_the_move_sent_gets_no_comment() {
        let root = Position::startpos();
        let pv = moves(&root, &["7g7f", "3c3d"]);
        let mut c = Commentary::new();
        c.begin(&root);
        c.report(0, &pv);
        let mut bytes = [0u8; 64];
        let mut out = TextWriter::new(&mut bytes);
        c.write(moves(&root, &["2g2f"])[0], &mut out, 64);
        assert!(out.is_empty());
        // Nor does a move once the line is forgotten, or once another move is
        // owed.
        c.forget();
        c.write(pv[0], &mut out, 64);
        assert!(out.is_empty());
        c.report(0, &pv);
        c.begin(&root);
        c.write(pv[0], &mut out, 64);
        assert!(out.is_empty());
    }

    #[test]
    fn a_variation_too_long_for_the_room_is_cut_at_a_move_boundary() {
        let root = Position::startpos();
        let shuffle = ["2h3h", "8b7b", "3h2h", "7b8b"];
        let usi: Vec<&str> = shuffle.iter().copied().cycle().take(600).collect();
        let pv = moves(&root, &usi);
        let text = comment(&root, 0, &pv, COMMENT_BYTES);
        assert!(text.len() <= COMMENT_BYTES);
        assert!(text.len() + 8 > COMMENT_BYTES);
        let rest = text.strip_prefix(",'* 0").unwrap();
        assert_eq!(rest.len() % 8, 0);
        assert!(rest.as_bytes().chunks(8).all(|m| m[0] == b' '));
        // Room for less than the evaluation: no comment at all.
        assert_eq!(comment(&root, 0, &pv, 3), "");
    }
}
