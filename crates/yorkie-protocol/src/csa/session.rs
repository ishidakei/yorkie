//! The client's side of the protocol as a state machine over received lines.
//!
//! [`Session::on_line`] reads one line from the server and says what it means
//! ([`Step`]); the caller does what that asks of the engine and of the
//! connection. Nothing here touches either, so a whole exchange can be played
//! through it from a transcript.
//!
//! A lost connection is [`Session::connection_lost`]: the session goes back to
//! waiting for the answer to a fresh `LOGIN`, and a game that was agreed or
//! under way is kept as the interrupted one. What the server sends after the
//! new `LOGIN` decides what becomes of it. A summary with the interrupted
//! game's `Game_ID` offers it back, and the game is resumed from that summary
//! — the position, the moves and the clocks the server states, whatever the
//! client remembered. A summary of another game replaces it. A result line
//! ends it. The caller gives up on it when none of these comes
//! ([`Session::abandon_interrupted`]).

use yorkie_state::{Color, CsaError, Move, Position, parse_csa_move};

use super::clock::Clock;
use super::summary::{
    GameSummary, MAX_SUMMARY_BYTES, SummaryError, parse_game_summary, split_move_line,
};
use crate::engine::{GoParams, MAX_POSITION_MOVES};
use yorkie_search::EnteringKingRule;

/// Where the exchange with the server stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    /// `LOGIN` sent, its answer not yet read.
    LoggingIn,
    /// Logged in, no game offered.
    Waiting,
    /// Inside a `BEGIN Game_Summary` block.
    Summary,
    /// The offered game agreed to, `START` not yet read.
    Agreed,
    /// A game under way.
    Playing,
    /// `LOGOUT` sent.
    LoggingOut,
}

/// Why a game ended, from the line the server sends before the result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EndReason {
    Resign,
    TimeUp,
    IllegalMove,
    Sennichite,
    OuteSennichite,
    Jishogi,
    MaxMoves,
    /// A `#` line of no form this client knows.
    Other,
}

impl EndReason {
    fn of(line: &[u8]) -> Self {
        match line {
            b"#RESIGN" => Self::Resign,
            b"#TIME_UP" => Self::TimeUp,
            b"#ILLEGAL_MOVE" => Self::IllegalMove,
            b"#SENNICHITE" => Self::Sennichite,
            b"#OUTE_SENNICHITE" => Self::OuteSennichite,
            b"#JISHOGI" => Self::Jishogi,
            b"#MAX_MOVES" => Self::MaxMoves,
            _ => Self::Other,
        }
    }

    pub(crate) fn name(self) -> &'static [u8] {
        match self {
            Self::Resign => b"resign",
            Self::TimeUp => b"time up",
            Self::IllegalMove => b"illegal move",
            Self::Sennichite => b"sennichite",
            Self::OuteSennichite => b"oute sennichite",
            Self::Jishogi => b"jishogi",
            Self::MaxMoves => b"max moves",
            Self::Other => b"other",
        }
    }
}

/// How a game ended for this client.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GameResult {
    Win,
    Lose,
    Draw,
    /// `#CENSORED`: the game ended without a result, as at the move limit.
    Censored,
    /// `#CHUDAN`: the server broke the game off.
    Chudan,
}

impl GameResult {
    fn of(line: &[u8]) -> Option<Self> {
        Some(match line {
            b"#WIN" => Self::Win,
            b"#LOSE" => Self::Lose,
            b"#DRAW" => Self::Draw,
            b"#CENSORED" => Self::Censored,
            b"#CHUDAN" => Self::Chudan,
            _ => return None,
        })
    }

    pub(crate) fn name(self) -> &'static [u8] {
        match self {
            Self::Win => b"win",
            Self::Lose => b"lose",
            Self::Draw => b"draw",
            Self::Censored => b"censored",
            Self::Chudan => b"chudan",
        }
    }
}

/// The rules this build plays a game under, which a server's summary is held
/// against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BuildRules {
    /// The ply past which the search scores every position a draw
    /// (`max_moves_to_draw`); `None` for no limit.
    pub(crate) move_limit: Option<u64>,
    /// The rule the engine checks before it declares (`entering_king_rule`).
    pub(crate) rule: EnteringKingRule,
}

impl BuildRules {
    /// The rules this binary was built with.
    pub(crate) const COMPILED: Self = Self {
        move_limit: match crate::config::MAX_MOVES_TO_DRAW {
            0 => None,
            n => Some(n as u64),
        },
        rule: EnteringKingRule::from_option(crate::config::ENTERING_KING_RULE.as_bytes()),
    };
}

/// The server's move limit against the build's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LimitCheck {
    Same,
    /// The server ends the game before the build's limit: the engine plans
    /// for moves the game will not have, and loses nothing by it.
    ServerShorter,
    /// The server plays on past the build's limit, into positions the engine
    /// scores as drawn whatever they are: the game is refused.
    ServerLonger,
}

impl LimitCheck {
    fn of(server: Option<u64>, build: Option<u64>) -> Self {
        match (server, build) {
            (s, b) if s == b => Self::Same,
            (_, None) => Self::ServerShorter,
            (Some(s), Some(b)) if s < b => Self::ServerShorter,
            _ => Self::ServerLonger,
        }
    }
}

/// The declaration rule the summary names, against the build's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RuleCheck {
    /// The summary names the build's rule.
    Same,
    /// The summary names another rule, which this one is: a declaration the
    /// engine makes under its own rule may be refused, and lose the game.
    Differs(EnteringKingRule),
    /// The summary names a rule this client does not know.
    Unknown,
    /// The summary names no rule.
    NotNamed,
}

impl RuleCheck {
    fn of(declaration: &[u8], build: EnteringKingRule) -> Self {
        let server = match declaration {
            b"" => return Self::NotNamed,
            // The CSA's own declaration rule, version 1.1: the 27-point rule.
            b"Jishogi 1.1" => EnteringKingRule::Point27,
            _ => return Self::Unknown,
        };
        if server == build {
            Self::Same
        } else {
            Self::Differs(server)
        }
    }
}

/// What an offered game is to the game the lost connection interrupted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Resumption {
    /// No game was interrupted.
    Fresh,
    /// The offer is the interrupted game, given back.
    Resumes,
    /// The offer is another game: the interrupted one is over.
    Replaces,
}

/// What one received line means for the caller.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Step<'a> {
    /// Nothing to do: a blank keep-alive line, a line of a summary still being
    /// read, an extended-mode `##` line, or one the client has no use for.
    Nothing,
    LoginOk,
    LoginRefused,
    LoggedOut,
    /// A game is offered and its summary was read: prepare the engine and
    /// agree to it. What the summary says about the move limit and the
    /// declaration rule, against the build's, is for the log.
    Offered {
        limit: LimitCheck,
        rule: RuleCheck,
    },
    /// A game is offered whose move limit is longer than the build's, or that
    /// has none where the build has one: refuse it.
    LimitTooLong,
    /// A summary that cannot be read: refuse the game.
    Unreadable(SummaryError),
    /// The offered game was refused, by either side.
    Rejected,
    /// The game started.
    Started,
    /// A move was played, by this client when `ours`.
    Moved {
        ours: bool,
    },
    /// The server relayed a move the client's position does not allow. The
    /// server is the authority on the game, so the client stops playing it and
    /// waits for the server to end it.
    Unplayable(&'a [u8], CsaError),
    /// The server relayed a move past the [`MAX_POSITION_MOVES`] moves a game
    /// this client follows may have. The client stops playing it, as for an
    /// unplayable move.
    PastLength(&'a [u8]),
    /// The game ended.
    GameOver {
        reason: Option<EndReason>,
        result: GameResult,
        /// The game ended on a declaration this client made.
        declared: bool,
    },
    /// A line this client did not expect where it came.
    Unexpected(&'a [u8]),
}

/// The game being played: everything the client keeps to answer a move.
pub(crate) struct Game {
    pub(crate) summary: GameSummary,
    pub(crate) clock: Clock,
    /// The position after every move played so far, which each move line is
    /// read against as it arrives.
    pub(crate) pos: Position,
    /// Every move played from [`GameSummary::start`], each legal where it was
    /// played.
    moves: Vec<Move>,
    /// The server relayed a move this client could not play, so it no longer
    /// knows the position.
    lost_track: bool,
}

impl Game {
    fn new(summary: GameSummary) -> Self {
        // Room for the longest game, made once, so that no move line read
        // during the game reaches the allocator.
        let mut game = Self {
            clock: Clock::new(&summary.time),
            pos: summary.start.clone_reserving(MAX_POSITION_MOVES),
            moves: Vec::with_capacity(MAX_POSITION_MOVES),
            lost_track: false,
            summary,
        };
        for i in 0..game.summary.moves.len() {
            let m = game.summary.moves[i].0;
            game.play(m);
        }
        game
    }

    fn play(&mut self, m: Move) {
        self.pos.do_move(m);
        self.moves.push(m);
    }

    /// The side this client plays.
    pub(crate) fn us(&self) -> Color {
        self.summary.your_turn
    }

    /// The number of moves played so far.
    pub(crate) fn ply(&self) -> usize {
        self.moves.len()
    }

    /// Whether this game, as the server states it, continues `earlier` as the
    /// client knew it: the same start, and the moves of one the first moves of
    /// the other.
    pub(crate) fn continues(&self, earlier: &Game) -> bool {
        let (long, short) = if self.moves.len() >= earlier.moves.len() {
            (&self.moves, &earlier.moves)
        } else {
            (&earlier.moves, &self.moves)
        };
        self.summary.start == earlier.summary.start && long.starts_with(short)
    }

    /// Whether the engine owes the server a move now.
    pub(crate) fn our_move(&self) -> bool {
        !self.lost_track && self.pos.side_to_move() == self.us()
    }

    /// The position the game started from, checked where the summary was
    /// read.
    pub(crate) fn start(&self) -> &Position {
        &self.summary.start
    }

    /// The moves played so far, from [`Self::start`].
    pub(crate) fn moves(&self) -> &[Move] {
        &self.moves
    }

    /// The limits for the engine's next move: the summary's search limit when
    /// it has one, the clock otherwise.
    pub(crate) fn go_params(&self) -> GoParams {
        #[cfg(feature = "verbose2")]
        if let Some(limit) = self.summary.limit {
            return limit.go_params();
        }
        self.clock.go_params(self.pos.side_to_move())
    }
}

/// The protocol state: the phase, the summary being read and the game being
/// played.
pub(crate) struct Session {
    build: BuildRules,
    phase: Phase,
    summary: Vec<u8>,
    summary_too_long: bool,
    game: Option<Game>,
    /// The game a lost connection interrupted, until the server offers it
    /// back, offers another or ends it.
    interrupted: Option<Game>,
    reason: Option<EndReason>,
    /// The `%KACHI` the server relayed was this client's.
    declared: bool,
}

impl Session {
    /// A session whose `LOGIN` has been sent, for a build of `build`.
    pub(crate) fn new(build: BuildRules) -> Self {
        Self {
            build,
            phase: Phase::LoggingIn,
            summary: Vec::with_capacity(4096),
            summary_too_long: false,
            game: None,
            interrupted: None,
            reason: None,
            declared: false,
        }
    }

    pub(crate) fn phase(&self) -> Phase {
        self.phase
    }

    /// The game offered or under way.
    pub(crate) fn game(&self) -> Option<&Game> {
        self.game.as_ref()
    }

    /// The game a lost connection interrupted, while the server has not said
    /// what became of it.
    pub(crate) fn interrupted(&self) -> Option<&Game> {
        self.interrupted.as_ref()
    }

    /// Whether a game is agreed, under way, or interrupted by a lost
    /// connection and not yet over.
    pub(crate) fn game_in_progress(&self) -> bool {
        matches!(self.phase, Phase::Agreed | Phase::Playing) || self.interrupted.is_some()
    }

    /// What the game offered last is to the interrupted one.
    pub(crate) fn resumption(&self) -> Resumption {
        match (&self.interrupted, &self.game) {
            (Some(old), Some(new)) if old.summary.game_id == new.summary.game_id => {
                Resumption::Resumes
            }
            (Some(_), Some(_)) => Resumption::Replaces,
            _ => Resumption::Fresh,
        }
    }

    /// The connection was lost; a fresh `LOGIN` is about to be sent. A game
    /// agreed or under way becomes the interrupted one, and one being offered
    /// is forgotten: the server offers it again or not at all.
    pub(crate) fn connection_lost(&mut self) {
        match self.phase {
            Phase::LoggingOut => return,
            Phase::Agreed | Phase::Playing => {
                if let Some(game) = self.game.take() {
                    self.interrupted = Some(game);
                }
            }
            Phase::LoggingIn | Phase::Waiting | Phase::Summary => self.game = None,
        }
        self.reason = None;
        self.declared = false;
        self.phase = Phase::LoggingIn;
    }

    /// The server has not offered the interrupted game back: it is taken as
    /// over.
    pub(crate) fn abandon_interrupted(&mut self) {
        self.interrupted = None;
    }

    /// `LOGOUT` has been sent.
    pub(crate) fn logging_out(&mut self) {
        self.phase = Phase::LoggingOut;
    }

    /// The offered game has been agreed to. It is the interrupted one given
    /// back, or replaces it.
    pub(crate) fn agreed(&mut self) {
        self.phase = Phase::Agreed;
        self.interrupted = None;
    }

    /// The offered game has been refused by this client. An interrupted game
    /// the server offered back, or one it offered another in place of, is
    /// over with it.
    pub(crate) fn refused(&mut self) {
        self.game = None;
        self.interrupted = None;
        self.phase = Phase::Waiting;
    }

    /// Read one line, without its line ending.
    pub(crate) fn on_line<'a>(&mut self, line: &'a [u8]) -> Step<'a> {
        if self.phase == Phase::Summary {
            return self.summary_line(line);
        }
        if line.is_empty() || line.starts_with(b"##") {
            return Step::Nothing;
        }
        if line == b"LOGOUT:completed" {
            self.phase = Phase::LoggingOut;
            return Step::LoggedOut;
        }
        match self.phase {
            Phase::LoggingIn => {
                if line.starts_with(b"LOGIN:") {
                    if line.ends_with(b" OK") {
                        self.phase = Phase::Waiting;
                        return Step::LoginOk;
                    }
                    return Step::LoginRefused;
                }
                Step::Unexpected(line)
            }
            Phase::Waiting | Phase::Agreed => {
                if line == b"BEGIN Game_Summary" {
                    self.phase = Phase::Summary;
                    self.summary.clear();
                    self.summary_too_long = false;
                    self.game = None;
                    return Step::Nothing;
                }
                if self.phase == Phase::Waiting && self.interrupted.is_some() {
                    return self.interrupted_line(line);
                }
                if self.phase == Phase::Agreed {
                    if line.starts_with(b"START:") {
                        self.phase = Phase::Playing;
                        self.reason = None;
                        self.declared = false;
                        return Step::Started;
                    }
                    if line.starts_with(b"REJECT:") {
                        self.refused();
                        return Step::Rejected;
                    }
                }
                Step::Unexpected(line)
            }
            Phase::Playing => self.game_line(line),
            Phase::Summary | Phase::LoggingOut => Step::Nothing,
        }
    }

    /// A line read while the interrupted game's fate is unknown: a result
    /// ends it; anything else of a game's is the old connection's and has
    /// nothing to act on.
    fn interrupted_line<'a>(&mut self, line: &'a [u8]) -> Step<'a> {
        match line[0] {
            b'#' => match GameResult::of(line) {
                Some(result) => {
                    self.interrupted = None;
                    Step::GameOver {
                        reason: self.reason.take(),
                        result,
                        declared: false,
                    }
                }
                None => {
                    self.reason = Some(EndReason::of(line));
                    Step::Nothing
                }
            },
            _ => Step::Unexpected(line),
        }
    }

    fn summary_line<'a>(&mut self, line: &'a [u8]) -> Step<'a> {
        if line != b"END Game_Summary" {
            if self.summary.len() + line.len() + 1 > MAX_SUMMARY_BYTES {
                self.summary_too_long = true;
            } else {
                self.summary.extend_from_slice(line);
                self.summary.push(b'\n');
            }
            return Step::Nothing;
        }
        self.phase = Phase::Waiting;
        if self.summary_too_long {
            return Step::Unreadable(SummaryError::TooLong);
        }
        match parse_game_summary(&self.summary) {
            Ok(summary) => {
                let limit = LimitCheck::of(summary.max_moves, self.build.move_limit);
                let rule = RuleCheck::of(&summary.declaration, self.build.rule);
                self.game = Some(Game::new(summary));
                if limit == LimitCheck::ServerLonger {
                    return Step::LimitTooLong;
                }
                Step::Offered { limit, rule }
            }
            Err(e) => Step::Unreadable(e),
        }
    }

    fn game_line<'a>(&mut self, line: &'a [u8]) -> Step<'a> {
        let game = self.game.as_mut().expect("a game is under way");
        match line[0] {
            b'+' | b'-' => {
                if game.lost_track {
                    return Step::Nothing;
                }
                let Some((text, time)) = split_move_line(line) else {
                    game.lost_track = true;
                    return Step::Unplayable(line, CsaError::MalformedLine);
                };
                // The summary listed at most this many moves, and each move
                // line is held to it here, as it arrives: the engine is handed
                // no game longer than it follows.
                if game.moves.len() == MAX_POSITION_MOVES {
                    game.lost_track = true;
                    return Step::PastLength(line);
                }
                let mover = game.pos.side_to_move();
                match parse_csa_move(text, &game.pos) {
                    Ok(m) => {
                        game.play(m);
                        game.clock.charge(mover, time.unwrap_or(0));
                        Step::Moved {
                            ours: mover == game.us(),
                        }
                    }
                    Err(e) => {
                        game.lost_track = true;
                        Step::Unplayable(line, e)
                    }
                }
            }
            // `%TORYO` and `%KACHI` repeat the move that ends the game; the `#`
            // lines after them say how it ended. The declaration is the side
            // to move's, since a declaration is made in place of a move.
            b'%' => {
                if line == b"%KACHI" {
                    self.declared = !game.lost_track && game.pos.side_to_move() == game.us();
                }
                Step::Nothing
            }
            b'#' => match GameResult::of(line) {
                Some(result) => {
                    self.phase = Phase::Waiting;
                    Step::GameOver {
                        reason: self.reason.take(),
                        result,
                        declared: std::mem::take(&mut self.declared),
                    }
                }
                None => {
                    self.reason = Some(EndReason::of(line));
                    Step::Nothing
                }
            },
            _ => Step::Unexpected(line),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SUMMARY: &str = "\
BEGIN Game_Summary
Protocol_Version:1.2
Protocol_Mode:Server
Format:Shogi 1.0
Game_ID:test-game
Name+:black
Name-:white
Your_Turn:+
To_Move:+
BEGIN Time+
Time_Unit:1sec
Total_Time:180
Increment:2
END Time+
BEGIN Time-
Time_Unit:1sec
Total_Time:600
Increment:2
END Time-
BEGIN Position
PI
+
END Position
END Game_Summary";

    /// A build with no move limit, declaring under the 27-point rule.
    const UNLIMITED: BuildRules = BuildRules {
        move_limit: None,
        rule: EnteringKingRule::Point27,
    };

    /// What [`SUMMARY`] offers a build of [`UNLIMITED`].
    const OFFERED: &str = "Offered { limit: Same, rule: NotNamed }";

    /// The game's moves as USI moves separated by spaces, for the assertions
    /// to read.
    fn usi(game: &Game) -> Vec<u8> {
        let mut bytes = [0u8; 8192];
        let mut out = yorkie_state::TextWriter::new(&mut bytes);
        for (i, &m) in game.moves().iter().enumerate() {
            if i > 0 {
                out.byte(b' ');
            }
            yorkie_state::write_usi_move(m, &mut out);
        }
        out.as_bytes().to_vec()
    }

    /// `n` moves of both kings stepping forward and back, as CSA move lines.
    fn king_shuffle(n: usize) -> String {
        const CYCLE: [&str; 4] = ["+5958OU", "-5152OU", "+5859OU", "-5251OU"];
        (0..n).map(|i| format!("{}\n", CYCLE[i % 4])).collect()
    }

    /// Feed `transcript` line by line and collect what each line asked for,
    /// leaving out the lines that ask for nothing.
    fn run(session: &mut Session, transcript: &str) -> Vec<String> {
        let mut steps = Vec::new();
        for line in transcript.lines() {
            let step = session.on_line(line.as_bytes());
            if step != Step::Nothing {
                steps.push(format!("{step:?}"));
            }
        }
        steps
    }

    fn started() -> Session {
        let mut s = Session::new(UNLIMITED);
        run(&mut s, "LOGIN:black OK");
        run(&mut s, SUMMARY);
        s.agreed();
        assert_eq!(run(&mut s, "START:test-game"), ["Started"]);
        s
    }

    #[test]
    fn login_answers() {
        let mut s = Session::new(UNLIMITED);
        assert_eq!(run(&mut s, "LOGIN:incorrect"), ["LoginRefused"]);
        assert_eq!(s.phase(), Phase::LoggingIn);
        assert_eq!(run(&mut s, "LOGIN:black OK"), ["LoginOk"]);
        assert_eq!(s.phase(), Phase::Waiting);
        s.logging_out();
        assert_eq!(run(&mut s, "LOGOUT:completed"), ["LoggedOut"]);
    }

    #[test]
    fn a_summary_offers_a_game() {
        let mut s = Session::new(UNLIMITED);
        run(&mut s, "LOGIN:black OK");
        assert_eq!(run(&mut s, SUMMARY), [OFFERED]);
        let g = s.game().unwrap();
        assert_eq!(g.summary.game_id, b"test-game");
        assert!(g.our_move());
        assert_eq!(*g.start(), Position::startpos());
        assert!(g.moves().is_empty());
        let p = g.go_params();
        assert_eq!((p.btime, p.wtime), (Some(180_000), Some(600_000)));
    }

    #[test]
    fn a_rejected_offer_goes_back_to_waiting() {
        let mut s = Session::new(UNLIMITED);
        run(&mut s, "LOGIN:black OK");
        run(&mut s, SUMMARY);
        s.agreed();
        assert_eq!(run(&mut s, "REJECT:test-game by white"), ["Rejected"]);
        assert_eq!(s.phase(), Phase::Waiting);
        assert!(s.game().is_none());
        // And a fresh offer after it is read as one.
        assert_eq!(run(&mut s, SUMMARY), [OFFERED]);
    }

    #[test]
    fn an_offer_that_never_starts_is_replaced_by_the_next() {
        let mut s = Session::new(UNLIMITED);
        run(&mut s, "LOGIN:black OK");
        run(&mut s, SUMMARY);
        s.agreed();
        assert_eq!(run(&mut s, SUMMARY), [OFFERED]);
        assert_eq!(s.phase(), Phase::Waiting);
    }

    #[test]
    fn an_unreadable_summary_is_said_so() {
        let mut s = Session::new(UNLIMITED);
        run(&mut s, "LOGIN:black OK");
        let steps = run(
            &mut s,
            "BEGIN Game_Summary\nGame_ID:x\nBEGIN Position\nPI\n+\nEND Position\nEND Game_Summary",
        );
        assert_eq!(
            steps,
            ["Unreadable(Missing([89, 111, 117, 114, 95, 84, 117, 114, 110]))"]
        );
        assert_eq!(s.phase(), Phase::Waiting);
    }

    #[test]
    fn moves_are_played_and_both_clocks_charged() {
        let mut s = started();
        assert_eq!(
            run(&mut s, "+7776FU,T3\n\n-3334FU,T7"),
            ["Moved { ours: true }", "Moved { ours: false }"]
        );
        let g = s.game().unwrap();
        assert_eq!(g.clock.remaining_units(Color::Black), 179);
        assert_eq!(g.clock.remaining_units(Color::White), 595);
        assert_eq!(usi(g), b"7g7f 3c3d");
        assert!(g.our_move());
        let p = g.go_params();
        assert_eq!((p.btime, p.wtime), (Some(179_000), Some(595_000)));
    }

    #[test]
    fn a_move_the_position_does_not_allow_stops_play() {
        let mut s = started();
        let steps = run(&mut s, "+7775FU,T3");
        assert_eq!(steps.len(), 1);
        assert!(steps[0].starts_with("Unplayable"));
        assert!(!s.game().unwrap().our_move());
        // The server's later lines are still read to the end of the game.
        assert_eq!(run(&mut s, "-3334FU,T1"), Vec::<String>::new());
        assert_eq!(
            run(&mut s, "#ILLEGAL_MOVE\n#WIN"),
            ["GameOver { reason: Some(IllegalMove), result: Win, declared: false }"]
        );
    }

    /// Every way `shogi-server` ends a game, as the lines it sends this client.
    #[test]
    fn every_game_end_is_read() {
        let cases: &[(&str, &str)] = &[
            ("%TORYO\n#RESIGN\n#WIN", "Some(Resign), result: Win"),
            ("%TORYO\n#RESIGN\n#LOSE", "Some(Resign), result: Lose"),
            ("#TIME_UP\n#WIN", "Some(TimeUp), result: Win"),
            ("#TIME_UP\n#LOSE", "Some(TimeUp), result: Lose"),
            ("#ILLEGAL_MOVE\n#LOSE", "Some(IllegalMove), result: Lose"),
            (
                "%KACHI\n#ILLEGAL_MOVE\n#LOSE",
                "Some(IllegalMove), result: Lose",
            ),
            ("#SENNICHITE\n#DRAW", "Some(Sennichite), result: Draw"),
            (
                "#OUTE_SENNICHITE\n#WIN",
                "Some(OuteSennichite), result: Win",
            ),
            (
                "#OUTE_SENNICHITE\n#LOSE",
                "Some(OuteSennichite), result: Lose",
            ),
            ("%KACHI\n#JISHOGI\n#WIN", "Some(Jishogi), result: Win"),
            ("%KACHI\n#JISHOGI\n#LOSE", "Some(Jishogi), result: Lose"),
            ("#MAX_MOVES\n#CENSORED", "Some(MaxMoves), result: Censored"),
            ("#CHUDAN", "None, result: Chudan"),
            ("#SOMETHING_NEW\n#DRAW", "Some(Other), result: Draw"),
        ];
        // Under miri, one case for each reason line and each result line: the
        // rest pair a reason and a result two other cases read already.
        let mut read = Vec::new();
        let mut s = started();
        for (lines, want) in cases {
            let mut ends = lines.lines().filter(|l| l.starts_with('#'));
            let (reason, result) = (ends.next(), ends.next_back());
            if cfg!(miri) && read.contains(&reason) && read.contains(&result) {
                continue;
            }
            read.extend([reason, result]);
            run(&mut s, "+7776FU,T1");
            let steps = run(&mut s, lines);
            assert_eq!(
                steps,
                [format!("GameOver {{ reason: {want}, declared: false }}")],
                "{lines}"
            );
            assert_eq!(s.phase(), Phase::Waiting, "{lines}");
            // The next game is offered and read as usual, and is the one the
            // next case ends.
            assert_eq!(run(&mut s, SUMMARY), [OFFERED], "{lines}");
            s.agreed();
            assert_eq!(run(&mut s, "START:test-game"), ["Started"], "{lines}");
        }
    }

    #[test]
    fn a_game_resumed_past_its_start_carries_its_moves() {
        let mut s = Session::new(UNLIMITED);
        run(&mut s, "LOGIN:black OK");
        let summary = SUMMARY.replace("PI\n+\n", "PI\n+\n+7776FU,T1\n-3334FU,T1\n");
        assert_eq!(run(&mut s, &summary), [OFFERED]);
        let g = s.game().unwrap();
        assert_eq!(usi(g), b"7g7f 3c3d");
        assert!(g.our_move());
        // The server starts the clocks afresh at `START`.
        assert_eq!(g.clock.remaining_units(Color::Black), 180);
    }

    /// `Time_Unit:1msec`, with every time in milliseconds, reaches the engine
    /// as it is.
    #[test]
    fn a_clock_in_milliseconds_is_passed_on_as_it_is() {
        let mut s = Session::new(UNLIMITED);
        run(&mut s, "LOGIN:black OK");
        let summary = SUMMARY
            .replace(
                "BEGIN Time+\nTime_Unit:1sec\nTotal_Time:180\nIncrement:2\nEND Time+",
                "BEGIN Time+\nTime_Unit:1msec\nTotal_Time:180500\nByoyomi:1500\nIncrement:250\nEND Time+",
            )
            .replace(
                "BEGIN Time-\nTime_Unit:1sec\nTotal_Time:600\nIncrement:2\nEND Time-",
                "BEGIN Time-\nTime_Unit:1msec\nTotal_Time:600250\nByoyomi:2500\nIncrement:750\nEND Time-",
            );
        assert_eq!(run(&mut s, &summary), [OFFERED]);
        s.agreed();
        run(&mut s, "START:test-game");
        let p = s.game().unwrap().go_params();
        assert_eq!(
            (p.btime, p.wtime, p.binc, p.winc, p.byoyomi),
            (
                Some(180_500),
                Some(600_250),
                Some(250),
                Some(750),
                Some(1500)
            )
        );
        // A move is charged its time in milliseconds, after the increment.
        run(&mut s, "+7776FU,T1234\n-3334FU,T4321");
        let p = s.game().unwrap().go_params();
        assert_eq!(
            (p.btime, p.wtime),
            (Some(180_500 + 250 - 1234), Some(600_250 + 750 - 4321))
        );
    }

    /// A summary's search limit bounds every search of its game in place of
    /// the clock, the moves the summary lists and those played after alike.
    #[cfg(feature = "verbose2")]
    #[test]
    fn a_search_limit_stands_in_for_the_clock_on_every_move() {
        let mut s = Session::new(UNLIMITED);
        run(&mut s, "LOGIN:black OK");
        let summary = SUMMARY
            .replace("To_Move:+\n", "To_Move:+\nYorkie_Search_Limit:nodes 5000\n")
            .replace("PI\n+\n", "PI\n+\n+7776FU\n-3334FU\n");
        assert_eq!(run(&mut s, &summary), [OFFERED]);
        let want = GoParams {
            nodes: Some(5000),
            ..GoParams::default()
        };
        assert_eq!(usi(s.game().unwrap()), b"7g7f 3c3d");
        assert_eq!(s.game().unwrap().go_params(), want);
        s.agreed();
        run(&mut s, "START:test-game");
        run(&mut s, "+2726FU,T3\n-8384FU,T1");
        assert!(s.game().unwrap().our_move());
        assert_eq!(s.game().unwrap().go_params(), want);
    }

    /// A build without the limits refuses the game rather than play it
    /// without the limit, and says why.
    #[cfg(not(feature = "verbose2"))]
    #[test]
    fn a_search_limit_this_build_cannot_take_refuses_the_game() {
        let mut s = Session::new(UNLIMITED);
        run(&mut s, "LOGIN:black OK");
        let summary = SUMMARY.replace("To_Move:+\n", "To_Move:+\nYorkie_Search_Limit:depth 4\n");
        let steps = run(&mut s, &summary);
        assert_eq!(steps.len(), 1);
        assert!(steps[0].starts_with("Unreadable(Unsupported("), "{steps:?}");
        assert_eq!(s.phase(), Phase::Waiting);
    }

    #[test]
    fn a_position_other_than_the_initial_one_is_the_games_start() {
        let mut s = Session::new(UNLIMITED);
        run(&mut s, "LOGIN:black OK");
        // The initial position with Black's bishop in White's hand.
        let board = "P1-KY-KE-GI-KI-OU-KI-GI-KE-KY\n\
                     P2 * -HI *  *  *  *  * -KA * \n\
                     P3-FU-FU-FU-FU-FU-FU-FU-FU-FU\n\
                     P4 *  *  *  *  *  *  *  *  * \n\
                     P5 *  *  *  *  *  *  *  *  * \n\
                     P6 *  *  *  *  *  *  *  *  * \n\
                     P7+FU+FU+FU+FU+FU+FU+FU+FU+FU\n\
                     P8 *  *  *  *  *  *  * +HI * \n\
                     P9+KY+KE+GI+KI+OU+KI+GI+KE+KY\n\
                     P-00KA\n";
        let summary = SUMMARY.replace("PI\n", board);
        assert_eq!(run(&mut s, &summary), [OFFERED]);
        let mut buf = yorkie_state::SfenBuf::new();
        assert_eq!(
            yorkie_state::format_sfen(s.game().unwrap().start(), &mut buf),
            b"lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/7R1/LNSGKGSNL b b 1"
        );
    }

    /// A summary listing more moves than a game this client follows may have
    /// is unreadable; one listing exactly that many is a game like any other.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_summary_of_more_moves_than_a_game_may_have_is_unreadable() {
        let mut s = Session::new(UNLIMITED);
        run(&mut s, "LOGIN:black OK");
        let longest = SUMMARY.replace(
            "PI\n+\n",
            &format!("PI\n+\n{}", king_shuffle(MAX_POSITION_MOVES)),
        );
        assert_eq!(run(&mut s, &longest), [OFFERED]);
        assert_eq!(s.game().unwrap().ply(), MAX_POSITION_MOVES);
        let past = SUMMARY.replace(
            "PI\n+\n",
            &format!("PI\n+\n{}", king_shuffle(MAX_POSITION_MOVES + 1)),
        );
        assert_eq!(run(&mut s, &past), ["Unreadable(TooManyMoves)"]);
        assert!(s.game().is_none());
    }

    /// A move the server relays past the longest game this client follows is
    /// not played: the client stops playing the game, and reads the server's
    /// lines to its end.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_move_past_the_longest_game_stops_play() {
        let mut s = started();
        let steps = run(&mut s, &king_shuffle(MAX_POSITION_MOVES));
        assert_eq!(steps.len(), MAX_POSITION_MOVES);
        assert!(s.game().unwrap().our_move());
        assert_eq!(
            run(&mut s, "+5958OU,T1"),
            ["PastLength([43, 53, 57, 53, 56, 79, 85, 44, 84, 49])"]
        );
        assert!(!s.game().unwrap().our_move());
        assert_eq!(s.game().unwrap().ply(), MAX_POSITION_MOVES);
        assert_eq!(run(&mut s, "-5152OU,T1"), Vec::<String>::new());
        assert_eq!(
            run(&mut s, "#MAX_MOVES\n#CENSORED"),
            ["GameOver { reason: Some(MaxMoves), result: Censored, declared: false }"]
        );
    }

    /// A game summary whose position leaves a piece of the set out is
    /// unreadable: this build plays even games only.
    #[test]
    fn a_position_without_the_whole_set_is_unreadable() {
        let mut s = Session::new(UNLIMITED);
        run(&mut s, "LOGIN:black OK");
        let board = "P1-KY-KE-GI-KI-OU-KI-GI-KE-KY\n\
                     P2 * -HI *  *  *  *  * -KA * \n\
                     P3-FU-FU-FU-FU-FU-FU-FU-FU-FU\n\
                     P4 *  *  *  *  *  *  *  *  * \n\
                     P5 *  *  *  *  *  *  *  *  * \n\
                     P6 *  *  *  *  *  *  *  *  * \n\
                     P7+FU+FU+FU+FU+FU+FU+FU+FU+FU\n\
                     P8 *  *  *  *  *  *  * +HI * \n\
                     P9+KY+KE+GI+KI+OU+KI+GI+KE+KY\n";
        let steps = run(&mut s, &SUMMARY.replace("PI\n", board));
        assert_eq!(
            steps,
            [format!(
                "Unreadable(Position(MissingPieces({:?})))",
                yorkie_state::PieceKind::Bishop
            )]
        );
        assert!(s.game().is_none());
    }

    /// [`SUMMARY`] with `Max_Moves` and `Declaration` lines, each left out
    /// where `None`.
    fn summary_with(max_moves: Option<&str>, declaration: Option<&str>) -> String {
        let mut extra = String::new();
        if let Some(n) = max_moves {
            extra.push_str(&format!("Max_Moves:{n}\n"));
        }
        if let Some(d) = declaration {
            extra.push_str(&format!("Declaration:{d}\n"));
        }
        SUMMARY.replace("To_Move:+\n", &format!("To_Move:+\n{extra}"))
    }

    fn offer(build: BuildRules, summary: &str) -> (Session, Vec<String>) {
        let mut s = Session::new(build);
        run(&mut s, "LOGIN:black OK");
        let steps = run(&mut s, summary);
        (s, steps)
    }

    #[test]
    fn the_servers_move_limit_is_held_against_the_builds() {
        let limited = BuildRules {
            move_limit: Some(256),
            ..UNLIMITED
        };
        let cases: &[(BuildRules, Option<&str>, &str)] = &[
            (
                limited,
                Some("256"),
                "Offered { limit: Same, rule: NotNamed }",
            ),
            (
                limited,
                Some("200"),
                "Offered { limit: ServerShorter, rule: NotNamed }",
            ),
            (limited, Some("300"), "LimitTooLong"),
            (limited, None, "LimitTooLong"),
            (
                UNLIMITED,
                Some("256"),
                "Offered { limit: ServerShorter, rule: NotNamed }",
            ),
            (UNLIMITED, None, "Offered { limit: Same, rule: NotNamed }"),
        ];
        for &(build, max_moves, want) in cases {
            let (s, steps) = offer(build, &summary_with(max_moves, None));
            assert_eq!(steps, [want], "{build:?} {max_moves:?}");
            assert_eq!(s.phase(), Phase::Waiting);
        }
    }

    #[test]
    fn a_game_refused_for_its_move_limit_leaves_the_client_waiting_for_the_next() {
        let limited = BuildRules {
            move_limit: Some(256),
            ..UNLIMITED
        };
        let (mut s, steps) = offer(limited, &summary_with(Some("300"), None));
        assert_eq!(steps, ["LimitTooLong"]);
        assert_eq!(s.game().unwrap().summary.max_moves, Some(300));
        s.refused();
        assert!(s.game().is_none());
        assert_eq!(
            run(&mut s, &summary_with(Some("256"), None)),
            ["Offered { limit: Same, rule: NotNamed }"]
        );
    }

    #[test]
    fn the_declaration_rule_the_summary_names_is_held_against_the_builds() {
        let point24 = BuildRules {
            rule: EnteringKingRule::Point24,
            ..UNLIMITED
        };
        let cases: &[(BuildRules, Option<&str>, &str)] = &[
            (UNLIMITED, Some("Jishogi 1.1"), "Same"),
            (point24, Some("Jishogi 1.1"), "Differs(Point27)"),
            (UNLIMITED, Some("Something 9.9"), "Unknown"),
            (UNLIMITED, None, "NotNamed"),
        ];
        for &(build, declaration, want) in cases {
            let (_, steps) = offer(build, &summary_with(None, declaration));
            assert_eq!(
                steps,
                [format!("Offered {{ limit: Same, rule: {want} }}")],
                "{declaration:?}"
            );
        }
    }

    #[test]
    fn a_declaration_of_ours_the_server_accepts() {
        let mut s = started();
        assert!(s.game().unwrap().our_move());
        assert_eq!(
            run(&mut s, "%KACHI\n#JISHOGI\n#WIN"),
            ["GameOver { reason: Some(Jishogi), result: Win, declared: true }"]
        );
    }

    #[test]
    fn a_declaration_of_ours_the_server_refuses() {
        let mut s = started();
        assert_eq!(
            run(&mut s, "%KACHI\n#ILLEGAL_MOVE\n#LOSE"),
            ["GameOver { reason: Some(IllegalMove), result: Lose, declared: true }"]
        );
    }

    #[test]
    fn a_declaration_of_the_opponents_is_not_ours() {
        let mut s = started();
        run(&mut s, "+7776FU,T1");
        assert_eq!(
            run(&mut s, "%KACHI\n#JISHOGI\n#LOSE"),
            ["GameOver { reason: Some(Jishogi), result: Lose, declared: false }"]
        );
    }

    #[test]
    fn a_declaration_belongs_to_its_own_game_only() {
        let mut s = started();
        run(&mut s, "%KACHI\n#JISHOGI\n#WIN");
        run(&mut s, SUMMARY);
        s.agreed();
        run(&mut s, "START:test-game");
        assert_eq!(
            run(&mut s, "#TIME_UP\n#LOSE"),
            ["GameOver { reason: Some(TimeUp), result: Lose, declared: false }"]
        );
    }

    /// [`SUMMARY`] for the game in progress, as a server offering it back
    /// states it: the moves played, each with its time, and both clocks.
    fn resumed(game_id: &str, moves: &str, black: u64, white: u64) -> String {
        SUMMARY
            .replace("Game_ID:test-game", &format!("Game_ID:{game_id}"))
            .replace(
                "Increment:2\nEND Time+",
                &format!("Increment:2\nRemaining_Time+:{black}\nEND Time+"),
            )
            .replace(
                "Increment:2\nEND Time-",
                &format!("Increment:2\nRemaining_Time-:{white}\nEND Time-"),
            )
            .replace("PI\n+\n", &format!("PI\n+\n{moves}"))
    }

    /// A game two moves in, its connection lost with Black to move, and the
    /// fresh `LOGIN` accepted.
    fn interrupted() -> Session {
        let mut s = started();
        run(&mut s, "+7776FU,T3\n-3334FU,T7");
        s.connection_lost();
        assert_eq!(s.phase(), Phase::LoggingIn);
        assert!(s.game().is_none());
        assert!(s.game_in_progress());
        assert_eq!(run(&mut s, "LOGIN:black OK"), ["LoginOk"]);
        assert_eq!(s.interrupted().unwrap().ply(), 2);
        s
    }

    #[test]
    fn a_game_offered_back_is_resumed_from_the_servers_position_and_clocks() {
        let mut s = interrupted();
        let summary = resumed("test-game", "+7776FU,T3\n-3334FU,T7\n", 170, 590);
        assert_eq!(run(&mut s, &summary), [OFFERED]);
        assert_eq!(s.resumption(), Resumption::Resumes);
        let g = s.game().unwrap();
        assert!(g.continues(s.interrupted().unwrap()));
        assert_eq!(usi(g), b"7g7f 3c3d");
        assert!(g.our_move());
        // The server's clocks, not the 179 and 595 the client had.
        let p = g.go_params();
        assert_eq!((p.btime, p.wtime), (Some(170_000), Some(590_000)));
        s.agreed();
        assert!(s.interrupted().is_none());
        assert_eq!(run(&mut s, "START:test-game"), ["Started"]);
        assert_eq!(run(&mut s, "+2726FU,T4"), ["Moved { ours: true }"]);
        assert_eq!(s.game().unwrap().clock.remaining_units(Color::Black), 168);
    }

    /// The client sent a move and lost the connection before the server
    /// relayed it: the summary says whether the server took it, and only
    /// where it did not is a move owed again.
    #[test]
    fn a_move_sent_but_not_relayed_is_owed_again_only_if_the_server_lacks_it() {
        let mut s = interrupted();
        let taken = resumed(
            "test-game",
            "+7776FU,T3\n-3334FU,T7\n+2726FU,T2\n",
            177,
            595,
        );
        run(&mut s, &taken);
        let g = s.game().unwrap();
        assert!(g.continues(s.interrupted().unwrap()));
        assert_eq!(g.ply(), 3);
        assert!(!g.our_move());

        let mut s = interrupted();
        run(
            &mut s,
            &resumed("test-game", "+7776FU,T3\n-3334FU,T7\n", 179, 595),
        );
        assert!(s.game().unwrap().our_move());
    }

    #[test]
    fn a_position_the_server_states_differently_is_the_one_played() {
        let mut s = interrupted();
        run(
            &mut s,
            &resumed("test-game", "+2726FU,T3\n-8384FU,T7\n", 179, 595),
        );
        assert_eq!(s.resumption(), Resumption::Resumes);
        let g = s.game().unwrap();
        assert!(!g.continues(s.interrupted().unwrap()));
        assert_eq!(usi(g), b"2g2f 8c8d");
    }

    #[test]
    fn a_new_game_offered_in_place_of_the_interrupted_one_replaces_it() {
        let mut s = interrupted();
        let summary = SUMMARY.replace("Game_ID:test-game", "Game_ID:next-game");
        assert_eq!(run(&mut s, &summary), [OFFERED]);
        assert_eq!(s.resumption(), Resumption::Replaces);
        assert_eq!(s.game().unwrap().ply(), 0);
        s.agreed();
        assert!(s.interrupted().is_none());
        assert_eq!(run(&mut s, "START:next-game"), ["Started"]);
    }

    #[test]
    fn a_result_sent_after_the_new_login_ends_the_interrupted_game() {
        let mut s = interrupted();
        assert_eq!(
            run(&mut s, "#TIME_UP\n#LOSE"),
            ["GameOver { reason: Some(TimeUp), result: Lose, declared: false }"]
        );
        assert!(!s.game_in_progress());
        assert_eq!(s.phase(), Phase::Waiting);
    }

    #[test]
    fn a_move_sent_after_the_new_login_without_a_summary_is_not_played() {
        let mut s = interrupted();
        let steps = run(&mut s, "+2726FU,T1");
        assert_eq!(steps.len(), 1);
        assert!(steps[0].starts_with("Unexpected"));
        assert!(s.game().is_none());
        assert_eq!(s.interrupted().unwrap().ply(), 2);
    }

    #[test]
    fn an_interrupted_game_never_offered_back_is_given_up() {
        let mut s = interrupted();
        s.abandon_interrupted();
        assert!(!s.game_in_progress());
        assert_eq!(run(&mut s, SUMMARY), [OFFERED]);
        assert_eq!(s.resumption(), Resumption::Fresh);
    }

    #[test]
    fn a_refused_login_after_the_loss_keeps_the_game_interrupted() {
        let mut s = started();
        run(&mut s, "+7776FU,T3");
        s.connection_lost();
        // `shogi-server` refuses a second login of a player it still counts
        // as in a game.
        assert_eq!(run(&mut s, "LOGIN:incorrect"), ["LoginRefused"]);
        assert!(s.game_in_progress());
        s.connection_lost();
        assert_eq!(s.interrupted().unwrap().ply(), 1);
        assert_eq!(run(&mut s, "LOGIN:black OK"), ["LoginOk"]);
        assert!(s.game_in_progress());
    }

    #[test]
    fn a_connection_lost_between_games_leaves_nothing_in_progress() {
        let mut s = started();
        run(&mut s, "%TORYO\n#RESIGN\n#WIN");
        s.connection_lost();
        assert!(!s.game_in_progress());
        assert!(s.interrupted().is_none());
        assert_eq!(run(&mut s, "LOGIN:black OK"), ["LoginOk"]);
        assert_eq!(run(&mut s, SUMMARY), [OFFERED]);
        assert_eq!(s.resumption(), Resumption::Fresh);
    }

    #[test]
    fn a_summary_half_read_when_the_connection_drops_is_forgotten() {
        let mut s = Session::new(UNLIMITED);
        run(&mut s, "LOGIN:black OK");
        run(&mut s, "BEGIN Game_Summary\nProtocol_Version:1.2");
        s.connection_lost();
        assert!(!s.game_in_progress());
        run(&mut s, "LOGIN:black OK");
        assert_eq!(run(&mut s, SUMMARY), [OFFERED]);
    }

    #[test]
    fn an_agreed_game_not_yet_started_is_interrupted_too() {
        let mut s = Session::new(UNLIMITED);
        run(&mut s, "LOGIN:black OK");
        run(&mut s, SUMMARY);
        s.agreed();
        s.connection_lost();
        assert!(s.game_in_progress());
        run(&mut s, "LOGIN:black OK");
        run(&mut s, SUMMARY);
        assert_eq!(s.resumption(), Resumption::Resumes);
    }

    #[test]
    fn a_loss_while_logging_out_changes_nothing() {
        let mut s = Session::new(UNLIMITED);
        run(&mut s, "LOGIN:black OK");
        s.logging_out();
        s.connection_lost();
        assert_eq!(s.phase(), Phase::LoggingOut);
    }
}
