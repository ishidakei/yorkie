//! The USI commands the bridge reads, parsed the way the engine's own USI
//! front end parses them: the same commands, the same clauses, and the same
//! lines refused as unknown.

use yorkie_state::text::{atoi_u32, atoi_u64, split_token};

/// The longest line read as a command. A longer one is reported and skipped.
pub const MAX_LINE_BYTES: usize = 64 * 1024;

/// Where a `position` command starts: the initial position, or the four
/// fields of an SFEN — board, side to move, hands, move number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start<'a> {
    StartPos,
    Sfen([&'a [u8]; 4]),
}

/// A search limit other than the clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limit {
    Nodes(u64),
    Depth(u32),
}

/// The clauses of a `go` line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Go {
    pub btime: Option<u64>,
    pub wtime: Option<u64>,
    pub binc: Option<u64>,
    pub winc: Option<u64>,
    pub byoyomi: Option<u64>,
    pub nodes: Option<u64>,
    pub depth: Option<u32>,
    pub infinite: bool,
    pub ponder: bool,
    /// The first clause that is not a clock and not `ponder`, as written —
    /// the one a build without search limits names when it refuses the line.
    pub first_limit_clause: Option<&'static [u8]>,
    /// The first clause with no counterpart over the client's connection:
    /// `movetime`, `mate` or `rtime`.
    pub unsupported: Option<&'static [u8]>,
}

impl Go {
    /// Whether the line names a clock at all.
    pub fn clocked(&self) -> bool {
        self.btime.is_some()
            || self.wtime.is_some()
            || self.binc.is_some()
            || self.winc.is_some()
            || self.byoyomi.is_some()
    }

    /// What bounds the search other than a clock: a node count or a depth, or
    /// neither. Both at once has no counterpart over the connection, which
    /// carries one limit.
    pub fn limit(&self) -> Option<Limit> {
        match (self.nodes, self.depth) {
            (Some(n), None) => Some(Limit::Nodes(n)),
            (None, Some(d)) => Some(Limit::Depth(d)),
            _ => None,
        }
    }
}

/// One line of input, parsed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command<'a> {
    Usi,
    IsReady,
    SetOption,
    UsiNewGame,
    Position {
        start: Start<'a>,
        moves: &'a [u8],
    },
    Go(Go),
    Stop,
    PonderHit,
    GameOver,
    Quit,
    /// `bench` and what follows it.
    Bench(&'a [u8]),
    /// A line that is no command, trimmed.
    Unknown(&'a [u8]),
    /// A line longer than [`MAX_LINE_BYTES`].
    TooLong,
}

/// Parse one line, without its line ending.
pub fn parse_line(input: &[u8]) -> Command<'_> {
    if input.len() > MAX_LINE_BYTES {
        return Command::TooLong;
    }
    let trimmed = input.trim_ascii();
    let (head, rest) = split_token(trimmed);
    match head {
        b"usi" => Command::Usi,
        b"isready" => Command::IsReady,
        b"usinewgame" => Command::UsiNewGame,
        b"quit" => Command::Quit,
        b"setoption" => parse_setoption(trimmed, rest),
        b"position" => parse_position(trimmed, rest),
        b"go" => parse_go(trimmed, rest),
        b"stop" => Command::Stop,
        b"gameover" => Command::GameOver,
        b"ponderhit" => Command::PonderHit,
        b"bench" => Command::Bench(rest),
        _ => Command::Unknown(trimmed),
    }
}

fn parse_setoption<'a>(line: &'a [u8], args: &'a [u8]) -> Command<'a> {
    let (keyword, rest) = split_token(args);
    if keyword != b"name" {
        return Command::Unknown(line);
    }
    let (name, rest) = split_token(rest);
    if name.is_empty() {
        return Command::Unknown(line);
    }
    if !rest.is_empty() && split_token(rest).0 != b"value" {
        return Command::Unknown(line);
    }
    Command::SetOption
}

fn parse_position<'a>(line: &'a [u8], args: &'a [u8]) -> Command<'a> {
    let (kind, rest) = split_token(args);
    let (start, after) = match kind {
        b"startpos" => (Start::StartPos, rest),
        b"sfen" => {
            let (board, rest) = split_token(rest);
            let (side, rest) = split_token(rest);
            let (hands, rest) = split_token(rest);
            let (ply, rest) = split_token(rest);
            if ply.is_empty() {
                return Command::Unknown(line);
            }
            (Start::Sfen([board, side, hands, ply]), rest)
        }
        _ => return Command::Unknown(line),
    };
    if after.is_empty() {
        return Command::Position { start, moves: b"" };
    }
    let (keyword, moves) = split_token(after);
    if keyword != b"moves" {
        return Command::Unknown(line);
    }
    Command::Position { start, moves }
}

fn parse_go<'a>(line: &'a [u8], args: &'a [u8]) -> Command<'a> {
    let mut go = Go::default();
    let mut rest = args;
    while !rest.is_empty() {
        let (key, after_key) = split_token(rest);
        let (value, after_value) = split_token(after_key);
        let clause: Option<&'static [u8]> = match key {
            b"infinite" => Some(b"infinite"),
            b"mate" => Some(b"mate"),
            b"depth" => Some(b"depth"),
            b"nodes" => Some(b"nodes"),
            b"movetime" => Some(b"movetime"),
            b"rtime" => Some(b"rtime"),
            _ => None,
        };
        if go.first_limit_clause.is_none() {
            go.first_limit_clause = clause;
        }
        match key {
            b"ponder" => {
                go.ponder = true;
                rest = after_key;
            }
            b"infinite" => {
                go.infinite = true;
                rest = after_key;
            }
            b"mate" => {
                go.unsupported.get_or_insert(b"mate");
                rest = match value {
                    b"" => after_key,
                    b"infinite" => after_value,
                    v if atoi_u64(v).is_some() => after_value,
                    _ => return Command::Unknown(line),
                };
            }
            b"depth" => {
                let Some(v) = atoi_u32(value) else {
                    return Command::Unknown(line);
                };
                go.depth = Some(v);
                rest = after_value;
            }
            b"nodes" | b"movetime" | b"rtime" | b"wtime" | b"btime" | b"winc" | b"binc"
            | b"byoyomi" => {
                let Some(v) = atoi_u64(value) else {
                    return Command::Unknown(line);
                };
                match key {
                    b"nodes" => go.nodes = Some(v),
                    b"movetime" => {
                        go.unsupported.get_or_insert(b"movetime");
                    }
                    b"rtime" => {
                        go.unsupported.get_or_insert(b"rtime");
                    }
                    b"wtime" => go.wtime = Some(v),
                    b"btime" => go.btime = Some(v),
                    b"winc" => go.winc = Some(v),
                    b"binc" => go.binc = Some(v),
                    _ => go.byoyomi = Some(v),
                }
                rest = after_value;
            }
            _ => return Command::Unknown(line),
        }
    }
    Command::Go(go)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_handshake_commands_parse() {
        assert_eq!(parse_line(b"usi"), Command::Usi);
        assert_eq!(parse_line(b"  isready \r"), Command::IsReady);
        assert_eq!(parse_line(b"usinewgame"), Command::UsiNewGame);
        assert_eq!(parse_line(b"gameover win"), Command::GameOver);
        assert_eq!(parse_line(b""), Command::Unknown(b""));
    }

    #[test]
    fn a_position_keeps_its_fields_and_its_moves() {
        assert_eq!(
            parse_line(b"position startpos moves 7g7f 3c3d"),
            Command::Position {
                start: Start::StartPos,
                moves: b"7g7f 3c3d"
            }
        );
        assert_eq!(
            parse_line(b"position sfen 9/9/9/9/9/9/9/9/9 b - 1"),
            Command::Position {
                start: Start::Sfen([b"9/9/9/9/9/9/9/9/9", b"b", b"-", b"1"]),
                moves: b""
            }
        );
        assert_eq!(
            parse_line(b"position startpos 7g7f"),
            Command::Unknown(b"position startpos 7g7f")
        );
        assert_eq!(
            parse_line(b"position sfen 9/9 b -"),
            Command::Unknown(b"position sfen 9/9 b -")
        );
    }

    #[test]
    fn go_reads_clocks_limits_and_ponder() {
        let Command::Go(go) =
            parse_line(b"go ponder btime 1000 wtime 2000 binc 10 winc 20 byoyomi 0")
        else {
            panic!("not a go");
        };
        assert!(go.ponder && go.clocked());
        assert_eq!(
            (go.btime, go.wtime, go.binc, go.winc, go.byoyomi),
            (Some(1000), Some(2000), Some(10), Some(20), Some(0))
        );
        assert_eq!(go.first_limit_clause, None);

        let Command::Go(go) = parse_line(b"go btime 0 depth 6") else {
            panic!("not a go");
        };
        assert_eq!(go.limit(), Some(Limit::Depth(6)));
        assert_eq!(go.first_limit_clause, Some(&b"depth"[..]));

        let Command::Go(go) = parse_line(b"go nodes 5 depth 3") else {
            panic!("not a go");
        };
        assert_eq!(go.limit(), None);

        let Command::Go(go) = parse_line(b"go movetime 100 mate") else {
            panic!("not a go");
        };
        assert_eq!(go.unsupported, Some(&b"movetime"[..]));
    }

    #[test]
    fn a_malformed_go_is_unknown() {
        assert_eq!(
            parse_line(b"go nodes many"),
            Command::Unknown(b"go nodes many")
        );
        assert_eq!(
            parse_line(b"go searchmoves 7g7f"),
            Command::Unknown(b"go searchmoves 7g7f")
        );
    }

    #[test]
    fn setoption_is_read_and_a_malformed_one_is_unknown() {
        assert_eq!(
            parse_line(b"setoption name USI_Hash value 256"),
            Command::SetOption
        );
        assert_eq!(parse_line(b"setoption name Threads"), Command::SetOption);
        assert_eq!(
            parse_line(b"setoption Threads"),
            Command::Unknown(b"setoption Threads")
        );
    }
}
