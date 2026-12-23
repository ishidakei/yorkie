//! The bridge in front of the real engine, in the two builds a host meets: the
//! tournament build, with no verbosity feature, and a `verbose2` build. The
//! bridge works with either and finds out nothing about which it drives; what
//! the host gets differs only by what the engine sends.
//!
//! - The tournament build sends its move alone and takes no search limit: a
//!   `go` on the clock is answered with `bestmove` alone, and each command that
//!   needs a limit with an error line, after which the bridge goes on serving.
//! - A `verbose2` build sends each searched move with the comment that carries
//!   its score, variation, node count and depth: the `bestmove` comes after
//!   one `info` line of them, and `bench`'s summary sums the node counts.
//!
//! Each test is skipped with a notice when this build had no network to
//! convert, and so wrote no evaluation file for the engine to read.

mod common;

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Stdio};

use yorkie_state::{Position, parse_usi_move};

/// A USI session over the bridge on `engine`, its log in a file of its own.
struct Session {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    log: PathBuf,
}

impl Session {
    fn start(engine: &Path, tag: &str) -> Self {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("engine-builds");
        std::fs::create_dir_all(&dir).expect("the log directory can be made");
        let log = dir.join(format!("{tag}-{}.log", std::process::id()));
        let _ = std::fs::remove_file(&log);
        let mut child = common::bridge(engine)
            .current_dir(common::engine_cwd())
            .env("YORKIE_CSA_LOG", &log)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn the bridge");
        let stdin = child.stdin.take().expect("stdin piped");
        let stdout = BufReader::new(child.stdout.take().expect("stdout piped"));
        let mut s = Self {
            child,
            stdin,
            stdout,
            log,
        };
        s.send("usi");
        s.until(|l| l == "usiok");
        s.send("isready");
        s.until(|l| l == "readyok");
        s
    }

    fn send(&mut self, line: &str) {
        writeln!(self.stdin, "{line}").expect("write the bridge's input");
        self.stdin.flush().expect("flush the bridge's input");
    }

    /// The lines up to and including the first one `done` accepts.
    fn until(&mut self, done: impl Fn(&str) -> bool) -> Vec<String> {
        let mut lines = Vec::new();
        loop {
            let mut line = String::new();
            let n = self
                .stdout
                .read_line(&mut line)
                .expect("read the bridge's output");
            assert!(n > 0, "the bridge ended early: {lines:?}");
            let line = line.trim_end_matches(['\r', '\n']).to_string();
            let stop = done(&line);
            lines.push(line);
            if stop {
                return lines;
            }
        }
    }

    /// What the bridge prints for `command`, up to the `readyok` of an
    /// `isready` sent behind it.
    fn answer(&mut self, command: &str) -> Vec<String> {
        self.send(command);
        self.send("isready");
        let mut lines = self.until(|l| l == "readyok");
        lines.pop();
        lines
    }

    /// The games the engine was offered so far, as its log notes them.
    fn offers(&self) -> usize {
        std::fs::read_to_string(&self.log)
            .unwrap_or_default()
            .lines()
            .filter(|l| l.contains(" # offered usi-"))
            .count()
    }

    fn quit(mut self) {
        self.send("quit");
        let status = self.child.wait().expect("wait for the bridge");
        assert!(status.success(), "the bridge exited non-zero: {status:?}");
        let _ = std::fs::remove_file(&self.log);
    }
}

/// The move of `bestmove` in `lines`, which is all that line carries.
fn bestmove(lines: &[String]) -> String {
    let line = lines
        .iter()
        .find(|l| l.starts_with("bestmove "))
        .unwrap_or_else(|| panic!("no bestmove in {lines:?}"));
    let mv = line.strip_prefix("bestmove ").unwrap();
    assert!(!mv.contains(' '), "a bestmove with a ponder move: {line:?}");
    mv.to_string()
}

/// Assert `mv` is a legal move after `moves` from the initial position.
fn assert_legal(moves: &[&str], mv: &str) {
    let mut pos = Position::startpos();
    for m in moves {
        let m = parse_usi_move(m.as_bytes(), &pos).expect("a legal setup move");
        pos.do_move(m);
    }
    let m =
        parse_usi_move(mv.as_bytes(), &pos).unwrap_or_else(|_| panic!("{mv:?} is not a move here"));
    let mut legal = Vec::new();
    pos.generate_legal_all(&mut legal);
    assert!(legal.contains(&m), "{mv} is not legal after {moves:?}");
}

#[cfg_attr(miri, ignore)]
#[test]
fn the_tournament_build_plays_on_the_clock_and_refuses_what_needs_a_limit() {
    let Some(engine) = common::engine_with_network_from(
        "the_tournament_build_plays_on_the_clock_and_refuses_what_needs_a_limit",
        || common::engine_with_features("tournament", "", &[]),
    ) else {
        return;
    };
    let mut s = Session::start(&engine, "tournament");
    s.send("usinewgame");

    // A move on the clock: `bestmove` alone, no `info` line of the search.
    s.send("position startpos");
    s.send("go btime 0 wtime 0 byoyomi 300");
    let lines = s.until(|l| l.starts_with("bestmove "));
    assert!(
        !lines.iter().any(|l| l.starts_with("info")),
        "no info line: {lines:?}"
    );
    let first = bestmove(&lines);
    assert_legal(&[], &first);
    assert_eq!(s.offers(), 1);

    // A `position` that adds the engine's move and one reply continues the
    // game: no new game is offered.
    let mut pos = Position::startpos();
    pos.do_move(parse_usi_move(first.as_bytes(), &pos).unwrap());
    let mut legal = Vec::new();
    pos.generate_legal_all(&mut legal);
    let mut reply = [0u8; 8];
    let mut out = yorkie_state::TextWriter::new(&mut reply);
    yorkie_state::write_usi_move(legal[0], &mut out);
    let reply = String::from_utf8(out.as_bytes().to_vec()).unwrap();
    s.send(&format!("position startpos moves {first} {reply}"));
    s.send("go btime 0 wtime 0 byoyomi 300");
    let lines = s.until(|l| l.starts_with("bestmove "));
    assert!(!lines.iter().any(|l| l.starts_with("info")), "{lines:?}");
    assert_legal(&[&first, &reply], &bestmove(&lines));
    assert_eq!(s.offers(), 1, "the game went on");

    // A `position sfen` that does not continue it is a new game.
    s.send("position sfen lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 2");
    s.send("go btime 0 wtime 0 byoyomi 300");
    let lines = s.until(|l| l.starts_with("bestmove "));
    assert!(!lines.iter().any(|l| l.starts_with("info")), "{lines:?}");
    assert_legal(&["7g7f"], &bestmove(&lines));
    assert_eq!(s.offers(), 2, "a new game");
    s.send("gameover win");

    // Pondering is not the bridge's: both commands are unknown.
    assert_eq!(
        s.answer("go ponder btime 0 wtime 0 byoyomi 300"),
        ["info string unknown command: go ponder btime 0 wtime 0 byoyomi 300"]
    );
    assert_eq!(
        s.answer("ponderhit"),
        ["info string unknown command: ponderhit"]
    );

    // What needs a search limit is refused, and starts no search.
    s.send("position startpos");
    for command in ["go nodes 1000", "go depth 3", "go infinite"] {
        assert_eq!(
            s.answer(command),
            ["info string go error: the engine refused the game; no search started"],
            "{command}"
        );
    }
    let lines = s.answer("bench 16 1 3 default depth");
    assert_eq!(
        lines.last().map(String::as_str),
        Some("info string bench error: the engine refused the game; no search started"),
        "{lines:?}"
    );
    assert!(
        !lines.iter().any(|l| l.starts_with("bestmove")),
        "{lines:?}"
    );

    // And the bridge goes on serving.
    s.send("usinewgame");
    s.send("position startpos");
    s.send("go btime 0 wtime 0 byoyomi 300");
    let lines = s.until(|l| l.starts_with("bestmove "));
    assert_legal(&[], &bestmove(&lines));
    s.quit();
}

#[cfg_attr(miri, ignore)]
#[test]
fn a_verbose2_build_gives_each_move_the_info_line_of_its_comment() {
    let Some(engine) = common::engine_with_network(
        "a_verbose2_build_gives_each_move_the_info_line_of_its_comment",
    ) else {
        return;
    };
    let mut s = Session::start(&engine, "verbose2");
    s.send("usinewgame");
    s.send("position startpos");
    s.send("go btime 0 wtime 0 byoyomi 300");
    let lines = s.until(|l| l.starts_with("bestmove "));
    assert_eq!(lines.len(), 2, "one info line, then bestmove: {lines:?}");
    let info = &lines[0];
    let best = bestmove(&lines);
    assert_legal(&[], &best);
    let (depth, nodes, score, pv) =
        info_fields(info).unwrap_or_else(|| panic!("depth, nodes, score and variation: {info:?}"));
    assert!(depth >= 1 && nodes >= 1, "{info:?}");
    assert!(
        score.starts_with("cp ") || score.starts_with("mate "),
        "{info:?}"
    );
    let pv: Vec<&str> = pv.split(' ').collect();
    assert_eq!(pv[0], best, "the variation starts with the move: {info:?}");
    for (i, m) in pv.iter().enumerate() {
        assert_legal(&pv[..i], m);
    }

    // `bench`'s summary carries the sum of its positions' node counts, which
    // each position's `info` line gives.
    let lines = s.answer("bench 16 1 3 default depth");
    let infos: Vec<u64> = lines
        .iter()
        .filter(|l| l.starts_with("info depth "))
        .map(|l| info_fields(l).unwrap_or_else(|| panic!("{l:?}")).1)
        .collect();
    assert_eq!(infos.len(), 4, "{lines:?}");
    let summary = lines
        .iter()
        .find(|l| l.starts_with("info string bench: positions="))
        .unwrap_or_else(|| panic!("the summary: {lines:?}"));
    let total: u64 = infos.iter().sum();
    assert!(
        summary.starts_with(&format!(
            "info string bench: positions=4 nodes={total} time_ms="
        )),
        "{summary:?}"
    );
    assert!(summary.contains(" nps="), "{summary:?}");
    s.quit();
}

/// The depth, the node count, the score and the variation of an `info` line
/// the bridge prints from a searched move's comment.
fn info_fields(info: &str) -> Option<(u32, u64, &str, &str)> {
    let rest = info.strip_prefix("info depth ")?;
    let (depth, rest) = rest.split_once(" nodes ")?;
    let (nodes, rest) = rest.split_once(" score ")?;
    let (score, pv) = rest.split_once(" pv ")?;
    Some((depth.parse().ok()?, nodes.parse().ok()?, score, pv))
}
