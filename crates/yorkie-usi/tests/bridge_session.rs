//! The bridge driven over USI against a stand-in client: this test binary
//! itself, started by the bridge through a small script, plays the client's
//! part of the protocol — it logs in, agrees to the games it is offered, and
//! plays the first legal move — and records every line it receives, so the
//! tests can read what the bridge sent it. Its mode says which client it
//! stands in for:
//!
//! - `commented`: a client built with `verbose2`, whose move carries the
//!   comment with its score, variation, node count and depth, and which takes
//!   a search limit;
//! - `book`: as `commented`, every move played from a book, its comment
//!   naming the book;
//! - `bare`: a client built without it, whose move is the move alone, and
//!   which refuses a game whose summary asks for a search limit;
//! - `silent`: one whose search does not end by itself, and sends no move;
//! - `slow`: as `commented`, its move sent a moment after the search starts.

use std::io::{BufRead, BufReader, Read as _, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

use yorkie_state::{
    Color, Move, Position, TextWriter, parse_csa_move, parse_csa_position_into, parse_usi_move,
    write_usi_move,
};

const FAKE_VAR: &str = "YORKIE_USI_TEST_FAKE";
const RECORD_VAR: &str = "YORKIE_USI_TEST_RECORD";
const LINE_WAIT: Duration = Duration::from_secs(30);

/// The score, from Black's point of view, the stand-in's comment carries.
const COMMENT_SCORE: i64 = 12;
/// The node count and the depth the stand-in's comment carries.
const COMMENT_NODES: u64 = 1234;
const COMMENT_DEPTH: u32 = 7;

// --- The stand-in client.

fn usi(m: Move) -> String {
    let mut bytes = [0u8; 8];
    let mut out = TextWriter::new(&mut bytes);
    write_usi_move(m, &mut out);
    String::from_utf8(out.as_bytes().to_vec()).unwrap()
}

fn csa(m: Move) -> String {
    let mut buf = yorkie_state::CsaMoveBuf::new();
    String::from_utf8(buf.format(m).to_vec()).unwrap()
}

fn first_legal(pos: &Position) -> Move {
    let mut moves = Vec::new();
    pos.generate_legal_all(&mut moves);
    moves.sort_by_key(|&m| usi(m));
    moves[0]
}

/// The client's part, when the bridge starts this binary as its client.
#[test]
fn stand_in_client() {
    let Some(mode) = std::env::var_os(FAKE_VAR) else {
        return;
    };
    let mode = mode.into_string().unwrap();
    let host = std::env::var("YORKIE_CSA_HOST").unwrap();
    let port = std::env::var("YORKIE_CSA_PORT").unwrap();
    let mut record = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(std::env::var(RECORD_VAR).unwrap())
        .unwrap();
    writeln!(record, "pid {}", std::process::id()).unwrap();
    let stream = TcpStream::connect(format!("{host}:{port}")).unwrap();
    let mut out = stream.try_clone().unwrap();
    out.write_all(b"LOGIN engine bridge\n").unwrap();
    let mut reader = BufReader::new(stream);
    let mut pos = Position::startpos();
    let mut us = Color::Black;
    let mut summary: Option<Vec<String>> = None;
    let mut line = String::new();
    let play = |pos: &mut Position, out: &mut TcpStream| {
        let m = first_legal(pos);
        let line = match mode.as_str() {
            "silent" => return,
            "bare" => format!("{}\n", csa(m)),
            "book" => format!("{},'book=yorkie\n", csa(m)),
            "slow" => {
                std::thread::sleep(Duration::from_millis(300));
                format!("{},'* {COMMENT_SCORE}\n", csa(m))
            }
            _ => {
                let mut after = pos.clone();
                after.do_move(m);
                let reply = csa(first_legal(&after));
                format!(
                    "{},'* {COMMENT_SCORE} {reply} nodes={COMMENT_NODES} depth={COMMENT_DEPTH}\n",
                    csa(m)
                )
            }
        };
        out.write_all(line.as_bytes()).unwrap();
    };
    loop {
        line.clear();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            // As the engine does: a lost connection is made again, and the
            // server may give the game back.
            let Ok(stream) = TcpStream::connect(format!("{host}:{port}")) else {
                return;
            };
            writeln!(record, "reconnected").unwrap();
            out = stream.try_clone().unwrap();
            out.write_all(b"LOGIN engine bridge\n").unwrap();
            reader = BufReader::new(stream);
            summary = None;
            continue;
        }
        let l = line.trim_end_matches(['\r', '\n']).to_string();
        writeln!(record, "{l}").unwrap();
        if let Some(s) = &mut summary {
            if l != "END Game_Summary" {
                s.push(l);
                continue;
            }
            let s = summary.take().unwrap();
            let limited = s.iter().any(|l| l.starts_with("Yorkie_Search_Limit:"));
            if mode == "bare" && limited {
                out.write_all(b"REJECT\n").unwrap();
                continue;
            }
            us = if s.iter().any(|l| l == "Your_Turn:+") {
                Color::Black
            } else {
                Color::White
            };
            let from = s.iter().position(|l| l == "BEGIN Position").unwrap() + 1;
            let to = s.iter().position(|l| l == "END Position").unwrap();
            let block = s[from..to].join("\n") + "\n";
            let rest = parse_csa_position_into(&mut pos, block.as_bytes()).unwrap();
            for mv in String::from_utf8_lossy(rest).lines() {
                if !mv.is_empty() {
                    let m = parse_csa_move(mv.as_bytes(), &pos).unwrap();
                    pos.do_move(m);
                }
            }
            let id = s.iter().find_map(|l| l.strip_prefix("Game_ID:")).unwrap();
            out.write_all(format!("AGREE {id}\n").as_bytes()).unwrap();
            continue;
        }
        match l.as_bytes() {
            b"BEGIN Game_Summary" => summary = Some(Vec::new()),
            [b'S', b'T', b'A', b'R', b'T', b':', ..] if pos.side_to_move() == us => {
                play(&mut pos, &mut out);
            }
            [b'+' | b'-', ..] => {
                let text = l.split(',').next().unwrap();
                let m = parse_csa_move(text.as_bytes(), &pos).unwrap();
                pos.do_move(m);
                if pos.side_to_move() == us {
                    play(&mut pos, &mut out);
                }
            }
            b"LOGOUT:completed" => return,
            _ => {}
        }
    }
}

// --- The tests' side.

struct Session {
    bridge: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
    record: PathBuf,
    dir: PathBuf,
}

impl Session {
    /// The bridge, started on the stand-in client in `mode`.
    fn start(mode: &str, name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("yorkie-usi-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let engine = dir.join("client.sh");
        let exe = std::env::current_exe().unwrap();
        std::fs::write(
            &engine,
            format!(
                "#!/bin/sh\nexec '{}' stand_in_client --exact --nocapture --test-threads 1 >/dev/null\n",
                exe.display()
            ),
        )
        .unwrap();
        let mut perm = std::fs::metadata(&engine).unwrap().permissions();
        std::os::unix::fs::PermissionsExt::set_mode(&mut perm, 0o755);
        std::fs::set_permissions(&engine, perm).unwrap();
        let record = dir.join("record.txt");
        let mut bridge = Command::new(env!("CARGO_BIN_EXE_yorkie-usi"))
            .arg("--engine")
            .arg(&engine)
            .env(FAKE_VAR, mode)
            .env(RECORD_VAR, &record)
            .env("YORKIE_CSA_LOG", dir.join("log.txt"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdin = bridge.stdin.take().unwrap();
        let stdout = bridge.stdout.take().unwrap();
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { return };
                if tx.send(line).is_err() {
                    return;
                }
            }
        });
        Self {
            bridge,
            stdin,
            lines: rx,
            record,
            dir,
        }
    }

    fn send(&mut self, line: &str) {
        writeln!(self.stdin, "{line}").unwrap();
        self.stdin.flush().unwrap();
    }

    /// Lines up to and including the first one `done` accepts.
    fn until(&self, done: impl Fn(&str) -> bool) -> Vec<String> {
        let mut got = Vec::new();
        loop {
            let line = self.lines.recv_timeout(LINE_WAIT).unwrap_or_else(|_| {
                let _ = std::process::Command::new("kill")
                    .arg(self.bridge.id().to_string())
                    .status();
                panic!("no line came; so far {got:?}\nrecord {:?}", self.record())
            });
            let stop = done(&line);
            got.push(line);
            if stop {
                return got;
            }
        }
    }

    fn ready(&mut self) {
        self.send("usi");
        self.until(|l| l == "usiok");
        self.send("isready");
        self.until(|l| l == "readyok");
    }

    fn record(&self) -> Vec<String> {
        std::fs::read_to_string(&self.record)
            .unwrap_or_default()
            .lines()
            .map(str::to_string)
            .collect()
    }

    fn client_pid(&self) -> i32 {
        self.record()
            .iter()
            .find_map(|l| l.strip_prefix("pid ").map(|p| p.parse().unwrap()))
            .expect("the client recorded its pid")
    }

    /// Wait for the bridge to exit; its status.
    fn wait(self) -> (std::process::ExitStatus, Vec<String>, Vec<String>) {
        let Self {
            mut bridge,
            stdin,
            lines,
            record,
            dir,
        } = self;
        drop(stdin);
        let status = bridge.wait().unwrap();
        let rest: Vec<String> = lines.try_iter().collect();
        let record = std::fs::read_to_string(&record)
            .unwrap_or_default()
            .lines()
            .map(str::to_string)
            .collect();
        let _ = std::fs::remove_dir_all(&dir);
        (status, rest, record)
    }
}

fn alive(pid: i32) -> bool {
    Path::new(&format!("/proc/{pid}")).exists()
        && !std::fs::read_to_string(format!("/proc/{pid}/stat"))
            .unwrap_or_default()
            .contains(") Z ")
}

fn spec_move(moves: &str, next: &str) -> Move {
    let mut pos = Position::startpos();
    for m in moves.split_whitespace() {
        let mv = parse_usi_move(m.as_bytes(), &pos).unwrap();
        pos.do_move(mv);
    }
    parse_usi_move(next.as_bytes(), &pos).unwrap()
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_game_on_the_clock_is_one_csa_game_and_the_clocks_follow_each_go() {
    let mut s = Session::start("commented", "clock");
    s.ready();
    s.send("usinewgame");
    s.send("position startpos");
    s.send("go btime 10000 wtime 10000 binc 100 winc 100");
    let lines = s.until(|l| l.starts_with("bestmove"));
    // The comment's score is Black's, and Black is to move; its variation
    // follows the move.
    assert_eq!(
        lines,
        [
            format!(
                "info depth {COMMENT_DEPTH} nodes {COMMENT_NODES} score cp {COMMENT_SCORE} pv 1g1f 1a1b"
            ),
            "bestmove 1g1f".to_string()
        ]
    );
    s.send("position startpos moves 1g1f 1c1d");
    s.send("go btime 9500 wtime 10050 binc 100 winc 100");
    assert_eq!(
        s.until(|l| l.starts_with("bestmove")).last().unwrap(),
        "bestmove 1f1e"
    );
    let record = s.record();
    s.send("quit");
    let (status, _, _) = s.wait();
    assert!(status.success());
    let summaries = record.iter().filter(|l| *l == "BEGIN Game_Summary").count();
    assert_eq!(
        summaries, 1,
        "one game, and nothing offered before it: {record:?}"
    );
    for want in ["Total_Time:10000", "Increment:100", "Time_Unit:1msec"] {
        assert!(
            record.iter().any(|l| l == want),
            "{want} missing: {record:?}"
        );
    }
    assert!(
        !record
            .iter()
            .any(|l| l.starts_with("Yorkie_Search_") || l.starts_with("REJECT")),
        "a game on the clock asks for nothing of the client's own: {record:?}"
    );
    match yorkie_usi::game::MAX_MOVES {
        Some(n) => assert!(record.contains(&format!("Max_Moves:{n}")), "{record:?}"),
        None => assert!(!record.iter().any(|l| l.starts_with("Max_Moves:"))),
    }
    // Black's 10000 + 100 - 600 = 9500 and White's 10000 + 100 - 50 = 10050.
    let own = csa_text("", "1g1f");
    let reply = csa_text("1g1f", "1c1d");
    let at = record.iter().position(|l| *l == format!("{own},T600"));
    assert!(
        at.is_some(),
        "the client's own move charged 600: {record:?}"
    );
    assert_eq!(record[at.unwrap() + 1], format!("{reply},T50"));
}

fn csa_text(before: &str, mv: &str) -> String {
    csa(spec_move(before, mv))
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_position_that_does_not_continue_the_game_starts_another() {
    let mut s = Session::start("commented", "another");
    s.ready();
    s.send("position startpos");
    s.send("go btime 1000 wtime 1000");
    s.until(|l| l.starts_with("bestmove"));
    s.send("position startpos moves 7g7f 3c3d");
    s.send("go btime 1000 wtime 1000");
    s.until(|l| l.starts_with("bestmove"));
    // A clock that grew by more than its increment cannot follow either.
    s.send("position startpos moves 7g7f 3c3d 1g1f 1c1d");
    s.send("go btime 5000 wtime 1000");
    s.until(|l| l.starts_with("bestmove"));
    s.send("quit");
    let (_, _, record) = s.wait();
    let summaries = record.iter().filter(|l| *l == "BEGIN Game_Summary").count();
    assert_eq!(summaries, 3, "three games: {record:?}");
    // Each game ended before the next was offered. The last one ends as the
    // client is told to exit, which may come before it reads the end.
    let games: Vec<&String> = record
        .iter()
        .filter(|l| *l == "#CHUDAN" || *l == "BEGIN Game_Summary")
        .collect();
    assert_eq!(
        games[..4],
        [
            "BEGIN Game_Summary",
            "#CHUDAN",
            "BEGIN Game_Summary",
            "#CHUDAN"
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_limited_search_is_a_game_of_one_move() {
    let mut s = Session::start("commented", "limit");
    s.ready();
    s.send("position startpos moves 7g7f");
    s.send("go nodes 1000");
    // White is to move: the comment's score is turned to White's.
    assert_eq!(
        s.until(|l| l.starts_with("bestmove")),
        [
            format!(
                "info depth {COMMENT_DEPTH} nodes {COMMENT_NODES} score cp {} pv 1a1b 1g1f",
                -COMMENT_SCORE
            ),
            "bestmove 1a1b".to_string()
        ]
    );
    s.send("go depth 3");
    s.until(|l| l.starts_with("bestmove"));
    s.send("quit");
    let (_, _, record) = s.wait();
    assert!(record.iter().any(|l| l == "Yorkie_Search_Limit:nodes 1000"));
    assert!(record.iter().any(|l| l == "Yorkie_Search_Limit:depth 3"));
    assert!(
        record.iter().any(|l| l == "+7776FU"),
        "the history: {record:?}"
    );
    // The first game ended once its move was in, before the second was
    // offered.
    let first = record.iter().position(|l| l == "#CHUDAN").expect("ended");
    assert!(
        record[first..]
            .iter()
            .any(|l| l == "Yorkie_Search_Limit:depth 3")
    );
}

/// A client built without `verbose2` sends its move bare, and refuses a game
/// that asks for a search limit: a clocked `go` is answered with `bestmove`
/// alone, and each command that needs a limit with an error line, after which
/// the bridge goes on serving.
#[test]
#[cfg_attr(miri, ignore)]
fn a_client_without_limits_or_comment_plays_on_the_clock_and_refuses_the_rest() {
    let mut s = Session::start("bare", "bare");
    s.ready();
    s.send("position startpos");
    s.send("go btime 1000 wtime 1000 byoyomi 100");
    assert_eq!(
        s.until(|l| l.starts_with("bestmove")),
        ["bestmove 1g1f"],
        "no info line for a move without the comment"
    );
    for (command, error) in [
        (
            "go nodes 1000",
            "info string go error: the engine refused the game; no search started",
        ),
        (
            "go depth 3",
            "info string go error: the engine refused the game; no search started",
        ),
        (
            "go infinite",
            "info string go error: the engine refused the game; no search started",
        ),
        (
            "go",
            "info string go error: the engine refused the game; no search started",
        ),
        (
            "bench 16 1 3 default depth",
            "info string bench error: the engine refused the game; no search started",
        ),
    ] {
        s.send(command);
        s.send("isready");
        let lines = s.until(|l| l == "readyok");
        assert!(lines.iter().any(|l| l == error), "{command}: {lines:?}");
        assert!(
            !lines.iter().any(|l| l.starts_with("bestmove")),
            "{command}: {lines:?}"
        );
    }
    // Still serving: a game on the clock again.
    s.send("position startpos moves 7g7f 3c3d");
    s.send("go btime 1000 wtime 1000 byoyomi 100");
    assert_eq!(s.until(|l| l.starts_with("bestmove")), ["bestmove 1g1f"]);
    s.send("quit");
    let (status, _, record) = s.wait();
    assert!(status.success());
    assert_eq!(
        record.iter().filter(|l| l.starts_with("START:")).count(),
        2,
        "only the two games on the clock started: {record:?}"
    );
}

/// A `bench` line the bridge cannot read is refused with a line naming why,
/// and runs no position: neither a table size that is not a number nor a limit
/// type that is neither `depth` nor `nodes`. `current` benches the session's
/// position alone.
#[test]
#[cfg_attr(miri, ignore)]
fn bench_refuses_what_it_cannot_read_and_current_is_one_position() {
    let mut s = Session::start("commented", "bench-arguments");
    s.ready();
    for (line, want) in [
        (
            "bench notanumber",
            "info string bench: invalid ttSizeMB `notanumber`",
        ),
        (
            "bench 16 1 5 default perft",
            "info string bench: unsupported limit type `perft`",
        ),
    ] {
        s.send(line);
        s.send("isready");
        let lines = s.until(|l| l == "readyok");
        assert!(
            lines.iter().any(|l| l.starts_with(want)),
            "{line}: {lines:?}"
        );
        assert!(
            !lines
                .iter()
                .any(|l| l.starts_with("info string bench: positions=")),
            "{line} runs no position: {lines:?}"
        );
    }
    s.send("position startpos moves 7g7f");
    s.send("bench 16 1 1000 current nodes");
    let lines = s.until(|l| l.starts_with("info string bench: positions="));
    assert!(lines.last().unwrap().contains("positions=1 "), "{lines:?}");
    s.send("quit");
    let (status, _, _) = s.wait();
    assert!(status.success());
}

/// A `bench` searches every position on what the earlier ones left in the
/// table, which it clears once, before the first. A game offered by the bridge
/// would have the client clear its table, so after the first position each one
/// is the same game given back from the next position, over a new connection.
#[test]
#[cfg_attr(miri, ignore)]
fn bench_keeps_the_client_on_one_game_from_position_to_position() {
    let mut s = Session::start("commented", "bench");
    s.ready();
    s.send("bench 16 1 1000 default nodes");
    let lines = s.until(|l| l.starts_with("info string bench: positions="));
    assert_eq!(
        lines.iter().filter(|l| l.starts_with("bestmove ")).count(),
        4,
        "{lines:?}"
    );
    assert_eq!(
        lines
            .iter()
            .filter(|l| l.starts_with("info depth "))
            .count(),
        4,
        "{lines:?}"
    );
    // The summary sums the node counts of the four moves' comments.
    let summary = lines.last().unwrap();
    let nodes = 4 * COMMENT_NODES;
    assert!(
        summary.starts_with(&format!(
            "info string bench: positions=4 nodes={nodes} time_ms="
        )),
        "{lines:?}"
    );
    let time_ms: u64 = summary
        .split(" time_ms=")
        .nth(1)
        .and_then(|rest| rest.split(' ').next())
        .and_then(|t| t.parse().ok())
        .unwrap_or_else(|| panic!("{summary:?}"));
    assert!(
        summary.ends_with(&format!(" nps={}", 1000 * nodes / time_ms)),
        "{summary:?}"
    );
    // The game's end is sent before the summary line, but `quit` ends the
    // client at once; it is let read the end, on the last position's
    // connection, first, so that the count below holds every end there was.
    let ended = |record: &[String]| {
        let last = record.iter().rposition(|l| l == "reconnected");
        record[last.map_or(0, |i| i + 1)..]
            .iter()
            .any(|l| l == "#CHUDAN")
    };
    let waited = std::time::Instant::now();
    while !ended(&s.record()) {
        assert!(
            waited.elapsed() < LINE_WAIT,
            "the client never read the end: {:?}",
            s.record()
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    s.send("quit");
    let (status, _, record) = s.wait();
    assert!(status.success());
    let ids: Vec<&String> = record
        .iter()
        .filter(|l| l.starts_with("Game_ID:"))
        .collect();
    assert_eq!(ids.len(), 4, "{record:?}");
    assert!(ids.iter().all(|id| *id == ids[0]), "{record:?}");
    assert_eq!(
        record.iter().filter(|l| *l == "reconnected").count(),
        3,
        "{record:?}"
    );
    assert_eq!(
        record.iter().filter(|l| *l == "#CHUDAN").count(),
        1,
        "one end, after the last position: {record:?}"
    );
}

/// A move played from a book carries the book's name and no search: the
/// bridge prints the name as an `info string` line before `bestmove`, and a
/// `bench` of such moves has no node count to sum.
#[test]
#[cfg_attr(miri, ignore)]
fn a_book_move_is_answered_with_its_book_before_bestmove() {
    let mut s = Session::start("book", "book");
    s.ready();
    s.send("position startpos");
    s.send("go btime 1000 wtime 1000 byoyomi 100");
    assert_eq!(
        s.until(|l| l.starts_with("bestmove")),
        ["info string book: yorkie", "bestmove 1g1f"]
    );
    s.send("bench 16 1 1000 default nodes");
    let lines = s.until(|l| l.starts_with("info string bench: positions="));
    let summary = lines.last().unwrap();
    assert!(
        summary.starts_with("info string bench: positions=4 time_ms="),
        "{lines:?}"
    );
    assert!(
        !summary.contains("nodes=") && !summary.contains("nps="),
        "{summary:?}"
    );
    s.send("quit");
    let (status, _, _) = s.wait();
    assert!(status.success());
}

/// `stop` after `go infinite` cannot have the client move: its game is ended
/// and `bestmove resign` answered at once.
#[test]
#[cfg_attr(miri, ignore)]
fn stop_after_go_infinite_ends_the_game_and_answers_resign() {
    let mut s = Session::start("silent", "stop");
    s.ready();
    s.send("position startpos");
    s.send("go infinite");
    s.send("stop");
    assert_eq!(s.until(|l| l.starts_with("bestmove")), ["bestmove resign"]);
    s.send("isready");
    s.until(|l| l == "readyok");
    let waited = std::time::Instant::now();
    while !s.record().iter().any(|l| l == "#CHUDAN") {
        assert!(waited.elapsed() < LINE_WAIT, "the game was not ended");
        std::thread::sleep(Duration::from_millis(10));
    }
    s.send("quit");
    let (_, rest, _) = s.wait();
    assert!(rest.iter().all(|l| !l.starts_with("bestmove")), "{rest:?}");
}

/// `stop` during a search on the clock waits for the move the client sends,
/// and answers it; the game goes on from it.
#[test]
#[cfg_attr(miri, ignore)]
fn stop_on_the_clock_answers_the_move_the_client_sends() {
    let mut s = Session::start("slow", "stop-clock");
    s.ready();
    s.send("position startpos");
    s.send("go btime 10000 wtime 10000");
    s.send("stop");
    assert_eq!(
        s.until(|l| l.starts_with("bestmove")),
        [
            format!("info score cp {COMMENT_SCORE} pv 1g1f"),
            "bestmove 1g1f".to_string()
        ]
    );
    s.send("position startpos moves 1g1f 1c1d");
    s.send("go btime 10000 wtime 10000");
    assert_eq!(
        s.until(|l| l.starts_with("bestmove")).last().unwrap(),
        "bestmove 1f1e"
    );
    s.send("quit");
    let (_, rest, record) = s.wait();
    assert!(rest.iter().all(|l| !l.starts_with("bestmove")), "{rest:?}");
    assert_eq!(
        record.iter().filter(|l| *l == "BEGIN Game_Summary").count(),
        1,
        "{record:?}"
    );
}

/// The bridge names no ponder move, so a host has nothing to ponder on: `go
/// ponder` and `ponderhit` are commands it does not know, and start nothing.
#[test]
#[cfg_attr(miri, ignore)]
fn go_ponder_and_ponderhit_are_unknown_commands() {
    let mut s = Session::start("commented", "ponder");
    s.ready();
    s.send("position startpos moves 1g1f 1c1d");
    s.send("go ponder btime 1000 wtime 1000");
    assert_eq!(
        s.until(|l| l.starts_with("info string")),
        ["info string unknown command: go ponder btime 1000 wtime 1000"]
    );
    s.send("ponderhit");
    assert_eq!(
        s.until(|l| l.starts_with("info string")),
        ["info string unknown command: ponderhit"]
    );
    s.send("quit");
    let (_, rest, record) = s.wait();
    assert!(rest.iter().all(|l| !l.starts_with("bestmove")), "{rest:?}");
    assert!(
        !record.iter().any(|l| l == "BEGIN Game_Summary"),
        "no game was offered: {record:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn quit_and_the_end_of_input_end_the_client() {
    for how in ["quit", "eof"] {
        let mut s = Session::start("commented", how);
        s.ready();
        let pid = s.client_pid();
        assert!(alive(pid));
        if how == "quit" {
            s.send("quit");
        }
        let (status, _, _) = s.wait();
        assert!(status.success());
        assert!(!alive(pid), "the client outlived the bridge ({how})");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn sigterm_ends_the_bridge_and_the_client() {
    let mut s = Session::start("commented", "term");
    s.ready();
    let pid = s.client_pid();
    // SAFETY: a signal to the bridge this test started, which has not been
    // reaped.
    unsafe {
        libc::kill(s.bridge.id() as libc::pid_t, libc::SIGTERM);
    }
    let (status, _, _) = s.wait();
    assert!(status.success());
    assert!(!alive(pid), "the client outlived the bridge");
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_binary_that_does_not_connect_is_refused() {
    let dir = std::env::temp_dir().join(format!("yorkie-usi-noconnect-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let engine = dir.join("usi.sh");
    std::fs::write(&engine, "#!/bin/sh\nexit 0\n").unwrap();
    let mut perm = std::fs::metadata(&engine).unwrap().permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut perm, 0o755);
    std::fs::set_permissions(&engine, perm).unwrap();
    let mut bridge = Command::new(env!("CARGO_BIN_EXE_yorkie-usi"))
        .arg("--engine")
        .arg(&engine)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    bridge
        .stdin
        .take()
        .unwrap()
        .write_all(b"isready\n")
        .unwrap();
    let mut out = String::new();
    bridge
        .stdout
        .take()
        .unwrap()
        .read_to_string(&mut out)
        .unwrap();
    assert_eq!(bridge.wait().unwrap().code(), Some(1));
    assert!(out.contains("exited without connecting"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn print_engine_names_the_binary_beside_the_bridge() {
    let out = Command::new(env!("CARGO_BIN_EXE_yorkie-usi"))
        .arg("--print-engine")
        .env_remove("YORKIE_USI_ENGINE")
        .output()
        .unwrap();
    let path = String::from_utf8(out.stdout).unwrap();
    let want = Path::new(env!("CARGO_BIN_EXE_yorkie-usi")).with_file_name("yorkie");
    assert_eq!(
        Path::new(path.trim()),
        std::fs::canonicalize(&want).unwrap_or(want)
    );
}
