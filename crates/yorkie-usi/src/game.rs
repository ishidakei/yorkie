//! The positions a USI session names, and the games the bridge offers its
//! client for them.
//!
//! A `position` command is read into a [`PositionSpec`] — the starting
//! position and every move, each checked as the engine checks it — and a
//! search is played as a CSA game whose summary states that position with its
//! moves. A game the client is playing goes on for as long as each `position`
//! adds the client's own move and one reply to it; anything else is another
//! game.

use std::io::Write as _;

use yorkie_state::{
    CSA_POSITION_CAPACITY, Color, CsaMoveBuf, ExtMove, Move, Position, SfenBuf, SfenError,
    TextWriter, format_sfen, parse_game_sfen_into, parse_usi_move, write_csa_position,
};

use crate::clock::Clocks;
use crate::usi::{Limit, Start};

/// The most moves a `position` may carry: the engine refuses a longer game.
pub const MAX_POSITION_MOVES: usize = 1024;

// `MAX_MOVES_TO_DRAW`, compiled in from the build configuration.
include!(concat!(env!("OUT_DIR"), "/bridge_config.rs"));

/// The move limit every summary states, the engine's own: the engine takes it
/// from the same configuration when it is built, and plays no game whose limit
/// is longer than its own. `None` states none.
pub const MAX_MOVES: Option<u64> = match MAX_MOVES_TO_DRAW {
    0 => None,
    n => Some(n),
};

/// Why a `position` was refused, naming what the diagnostic quotes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal<'a> {
    Sfen(SfenError),
    IllegalMove(&'a [u8]),
    TooManyMoves,
}

/// A position as a `position` command gives it.
#[derive(Clone)]
pub struct PositionSpec {
    /// The starting position, with the move number the command gave it.
    pub start: Position,
    /// The starting position as an SFEN, which is what two commands are
    /// compared by.
    pub start_sfen: Vec<u8>,
    /// The moves from the start.
    pub moves: Vec<Move>,
    /// The position after them.
    pub pos: Position,
}

impl PositionSpec {
    /// The initial position, with no moves: where a session starts.
    pub fn startpos() -> Self {
        let mut spec = Self {
            start: Position::startpos(),
            start_sfen: Vec::with_capacity(yorkie_state::SFEN_CAPACITY),
            moves: Vec::with_capacity(MAX_POSITION_MOVES),
            pos: Position::startpos(),
        };
        spec.record_start();
        spec
    }

    fn record_start(&mut self) {
        let mut buf = SfenBuf::new();
        self.start_sfen.clear();
        self.start_sfen
            .extend_from_slice(format_sfen(&self.start, &mut buf));
    }

    /// The side to move after every move.
    pub fn side_to_move(&self) -> Color {
        self.pos.side_to_move()
    }
}

/// Reads `position` commands into the spec it holds, keeping the last one
/// accepted when a command is refused.
pub struct PositionReader {
    current: PositionSpec,
    scratch: PositionSpec,
    pseudo: Vec<ExtMove>,
    legal: Vec<Move>,
    /// The command's SFEN fields joined, as the engine joins them.
    text: Vec<u8>,
}

impl Default for PositionReader {
    fn default() -> Self {
        Self::new()
    }
}

impl PositionReader {
    pub fn new() -> Self {
        Self {
            current: PositionSpec::startpos(),
            scratch: PositionSpec::startpos(),
            pseudo: Vec::with_capacity(600),
            legal: Vec::with_capacity(600),
            text: Vec::with_capacity(yorkie_state::SFEN_CAPACITY),
        }
    }

    /// The position the last accepted command named.
    pub fn current(&self) -> &PositionSpec {
        &self.current
    }

    /// Read a command's start and moves; on a refusal the position the last
    /// accepted command named stays.
    pub fn set<'a>(&mut self, start: Start<'a>, moves: &'a [u8]) -> Result<(), Refusal<'a>> {
        match start {
            Start::StartPos => {
                self.scratch.start.reset_startpos();
                self.scratch.pos.reset_startpos();
            }
            Start::Sfen(fields) => {
                self.text.clear();
                for (i, field) in fields.iter().enumerate() {
                    if i > 0 {
                        self.text.push(b' ');
                    }
                    self.text.extend_from_slice(field);
                }
                parse_game_sfen_into(&mut self.scratch.start, &self.text).map_err(Refusal::Sfen)?;
                parse_game_sfen_into(&mut self.scratch.pos, &self.text).map_err(Refusal::Sfen)?;
            }
        }
        self.scratch.moves.clear();
        for token in yorkie_state::text::tokens(moves) {
            if self.scratch.moves.len() == MAX_POSITION_MOVES {
                return Err(Refusal::TooManyMoves);
            }
            let m = parse_usi_move(token, &self.scratch.pos)
                .map_err(|_| Refusal::IllegalMove(token))?;
            self.legal.clear();
            self.scratch
                .pos
                .generate_legal_all_with(&mut self.pseudo, &mut self.legal);
            if !self.legal.contains(&m) {
                return Err(Refusal::IllegalMove(token));
            }
            self.scratch.pos.do_move(m);
            self.scratch.moves.push(m);
        }
        self.scratch.record_start();
        std::mem::swap(&mut self.current, &mut self.scratch);
        Ok(())
    }

    /// Install `spec` as the current position, as a command naming it would.
    pub fn install(&mut self, spec: &PositionSpec) {
        self.current.clone_from(spec);
    }
}

/// A game the client is playing, as the bridge keeps it.
pub struct Game {
    /// The number in its `Game_ID`.
    pub id: u64,
    /// The side the client plays.
    pub client: Color,
    pub start_sfen: Vec<u8>,
    /// Every move the client has been told of.
    pub played: Vec<Move>,
    /// The position after them: the root of the client's search while it
    /// owes a move.
    pub pos: Position,
    /// The clocks, in a game played on them.
    pub clocks: Option<Clocks>,
    /// The client's move, read and answered, whose relay back to it waits for
    /// the next `go`: that `go` is what says how long it took.
    pub held: Option<Move>,
}

impl Game {
    /// A game from `spec`, the client to move.
    pub fn new(id: u64, spec: &PositionSpec, clocks: Option<Clocks>) -> Self {
        Self {
            id,
            client: spec.side_to_move(),
            start_sfen: spec.start_sfen.clone(),
            played: spec.moves.clone(),
            pos: spec.pos.clone(),
            clocks,
            held: None,
        }
    }

    /// The opponent's reply, when `spec` is this game with the client's held
    /// move and one reply to it played.
    pub fn reply_in(&self, spec: &PositionSpec) -> Option<Move> {
        let held = self.held?;
        let n = self.played.len();
        if spec.start_sfen != self.start_sfen
            || spec.moves.len() != n + 2
            || spec.moves[..n] != self.played[..]
            || spec.moves[n] != held
        {
            return None;
        }
        Some(spec.moves[n + 1])
    }

    /// Play the held move and `reply` onto the game.
    pub fn advance(&mut self, reply: Move) {
        if let Some(held) = self.held.take() {
            self.pos.do_move(held);
            self.played.push(held);
        }
        self.pos.do_move(reply);
        self.played.push(reply);
    }
}

/// What a game summary states besides the position.
pub struct Terms<'a> {
    pub id: u64,
    pub client: Color,
    pub clocks: Option<&'a Clocks>,
    pub limit: Option<Limit>,
}

/// Append the CSA text of `m`.
pub fn write_move(out: &mut Vec<u8>, m: Move) {
    let mut buf = CsaMoveBuf::new();
    out.extend_from_slice(buf.format(m));
}

/// Append the game summary offering the game `terms` describe from `start`
/// with `moves` played.
pub fn write_summary(out: &mut Vec<u8>, terms: &Terms<'_>, start: &Position, moves: &[Move]) {
    let sign = |c: Color| if c == Color::Black { '+' } else { '-' };
    let name = |c: Color| if c == terms.client { "engine" } else { "host" };
    let _ = write!(
        out,
        "BEGIN Game_Summary\n\
         Protocol_Version:1.2\n\
         Protocol_Mode:Server\n\
         Format:Shogi 1.0\n\
         Game_ID:usi-{}\n\
         Name+:{}\n\
         Name-:{}\n\
         Your_Turn:{}\n\
         To_Move:{}\n",
        terms.id,
        name(Color::Black),
        name(Color::White),
        sign(terms.client),
        sign(start.side_to_move()),
    );
    if let Some(n) = MAX_MOVES {
        let _ = writeln!(out, "Max_Moves:{n}");
    }
    match terms.limit {
        Some(Limit::Nodes(n)) => {
            let _ = writeln!(out, "Yorkie_Search_Limit:nodes {n}");
        }
        Some(Limit::Depth(d)) => {
            let _ = writeln!(out, "Yorkie_Search_Limit:depth {d}");
        }
        None => {}
    }
    if let Some(c) = terms.clocks {
        for side in [Color::Black, Color::White] {
            let i = side.index();
            let _ = write!(
                out,
                "BEGIN Time{s}\n\
                 Time_Unit:1msec\n\
                 Total_Time:{}\n\
                 Byoyomi:{}\n\
                 Increment:{}\n\
                 END Time{s}\n",
                c.remaining[i],
                c.byoyomi,
                c.inc[i],
                s = sign(side),
            );
        }
    }
    out.extend_from_slice(b"BEGIN Position\n");
    let mut block = [0u8; CSA_POSITION_CAPACITY];
    let mut text = TextWriter::new(&mut block);
    write_csa_position(start, &mut text);
    out.extend_from_slice(text.as_bytes());
    for &m in moves {
        write_move(out, m);
        out.push(b'\n');
    }
    out.extend_from_slice(b"END Position\nEND Game_Summary\n");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(moves: &[u8]) -> PositionSpec {
        let mut r = PositionReader::new();
        r.set(Start::StartPos, moves).unwrap();
        r.current().clone()
    }

    #[test]
    fn a_refused_position_keeps_the_last_one() {
        let mut r = PositionReader::new();
        r.set(Start::StartPos, b"7g7f").unwrap();
        assert_eq!(
            r.set(Start::StartPos, b"7g7f 7g7f"),
            Err(Refusal::IllegalMove(b"7g7f"))
        );
        assert_eq!(r.current().moves.len(), 1);
        assert!(matches!(
            r.set(Start::Sfen([b"x", b"b", b"-", b"1"]), b""),
            Err(Refusal::Sfen(_))
        ));
        assert_eq!(r.current().moves.len(), 1);
    }

    #[test]
    fn a_game_goes_on_by_the_held_move_and_one_reply() {
        let mut game = Game::new(1, &spec(b"7g7f"), None);
        assert_eq!(game.client, Color::White);
        assert_eq!(game.reply_in(&spec(b"7g7f 3c3d 2g2f")), None);
        let next = spec(b"7g7f 3c3d 2g2f");
        game.held = Some(next.moves[1]);
        let reply = game.reply_in(&next).unwrap();
        assert_eq!(reply, next.moves[2]);
        assert_eq!(game.reply_in(&spec(b"7g7f 3c3d 2g2f 8c8d")), None);
        assert_eq!(game.reply_in(&spec(b"7g7f 8c8d 2g2f")), None);
        game.advance(reply);
        assert_eq!(game.played, next.moves);
        assert_eq!(game.pos.side_to_move(), Color::White);
    }

    #[test]
    fn the_summary_states_the_start_the_moves_and_the_terms() {
        let s = spec(b"7g7f 3c3d");
        let clocks = Clocks {
            remaining: [1000, 2000],
            inc: [10, 20],
            byoyomi: 0,
        };
        let mut out = Vec::new();
        write_summary(
            &mut out,
            &Terms {
                id: 7,
                client: Color::Black,
                clocks: Some(&clocks),
                limit: Some(Limit::Depth(3)),
            },
            &s.start,
            &s.moves,
        );
        let text = String::from_utf8(out).unwrap();
        for want in [
            "Game_ID:usi-7\n",
            "Your_Turn:+\n",
            "To_Move:+\n",
            "Yorkie_Search_Limit:depth 3\n",
            "BEGIN Time-\nTime_Unit:1msec\nTotal_Time:2000\nByoyomi:0\nIncrement:20\nEND Time-\n",
            "P9+KY+KE+GI+KI+OU+KI+GI+KE+KY\n+\n+7776FU\n-3334FU\nEND Position\n",
        ] {
            assert!(text.contains(want), "{want:?} missing from:\n{text}");
        }
        assert!(text.ends_with("END Game_Summary\n"));
        match MAX_MOVES {
            Some(n) => assert!(text.contains(&format!("\nMax_Moves:{n}\n")), "{text}"),
            None => assert!(!text.contains("Max_Moves"), "{text}"),
        }
        assert!(!text.contains("Yorkie_Search_Report"), "{text}");
    }
}
