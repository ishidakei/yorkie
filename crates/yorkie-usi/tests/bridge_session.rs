//! The bridge driven over USI against a stand-in client: this test binary
//! itself, started by the bridge through a small script, plays the client's
//! part of the protocol — it logs in, agrees to the games it is offered (or
//! refuses those that ask for a report, when told to), reports one PV line and
//! a statistics line, and plays the first legal move — and records every line
//! it receives, so the tests can read what the bridge sent it.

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
        let text = format!(
            "'info depth 1 seldepth 1 multipv 1 score cp 0 nodes 1 pv {}\n'info string stats nodes=1\n",
            usi(m)
        );
        out.write_all(text.as_bytes()).unwrap();
        if mode != "silent" {
            out.write_all(format!("{}\n", csa(m)).as_bytes()).unwrap();
            // As the engine does: its log has a line after the move, often
            // in the same moment, and then nothing until the server answers.
            eprintln!("2026-01-01T00:00:00.000Z # info string stats nodes=1");
        }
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
            let reports = s.iter().any(|l| l == "Yorkie_Search_Report:YES");
            if mode == "no-report" && reports {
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
    let mut s = Session::start("normal", "clock");
    s.ready();
    s.send("usinewgame");
    s.send("position startpos");
    s.send("go btime 10000 wtime 10000 binc 100 winc 100");
    let lines = s.until(|l| l.starts_with("bestmove"));
    assert_eq!(
        lines[..2],
        [
            "info depth 1 seldepth 1 multipv 1 score cp 0 nodes 1 pv 1g1f",
            "info string stats nodes=1"
        ]
    );
    assert_eq!(lines[2], "bestmove 1g1f");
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
        summaries, 3,
        "two tries at start-up and one game: {record:?}"
    );
    for want in [
        "Total_Time:10000",
        "Increment:100",
        "Time_Unit:1msec",
        "Yorkie_Search_Report:YES",
    ] {
        assert!(
            record.iter().any(|l| l == want),
            "{want} missing: {record:?}"
        );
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
    let mut s = Session::start("normal", "another");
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
    assert_eq!(summaries, 5, "three games after the two tries: {record:?}");
    // Each game ended before the next was offered. The last one ends as the
    // client is told to exit, which may come before it reads the end.
    let games: Vec<&String> = record
        .iter()
        .filter(|l| *l == "#CHUDAN" || *l == "BEGIN Game_Summary")
        .collect();
    assert_eq!(
        games[2..6],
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
    let mut s = Session::start("normal", "limit");
    s.ready();
    s.send("position startpos moves 7g7f");
    s.send("go nodes 1000");
    assert_eq!(
        s.until(|l| l.starts_with("bestmove")).last().unwrap(),
        "bestmove 1a1b"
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

/// A `bench` line the bridge cannot read is refused with a line naming why,
/// and runs no position: neither a table size that is not a number nor a limit
/// type that is neither `depth` nor `nodes`. `current` benches the session's
/// position alone.
#[test]
#[cfg_attr(miri, ignore)]
fn bench_refuses_what_it_cannot_read_and_current_is_one_position() {
    let mut s = Session::start("normal", "bench-arguments");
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
    let mut s = Session::start("normal", "bench");
    s.ready();
    s.send("bench 16 1 1000 default nodes");
    let lines = s.until(|l| l.starts_with("info string bench: positions="));
    assert_eq!(
        lines.iter().filter(|l| l.starts_with("bestmove ")).count(),
        4,
        "{lines:?}"
    );
    assert!(
        lines.last().unwrap().contains("positions=4 nodes=4 "),
        "{lines:?}"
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
    // After the two games offered and refused at start-up.
    let first = record
        .iter()
        .rposition(|l| l.starts_with("REJECT:"))
        .expect("the start-up tries");
    let ids: Vec<&String> = record[first..]
        .iter()
        .filter(|l| l.starts_with("Game_ID:"))
        .collect();
    assert_eq!(ids.len(), 4, "{record:?}");
    assert!(ids.iter().all(|id| *id == ids[0]), "{record:?}");
    let bench = &record[first..];
    assert_eq!(
        bench.iter().filter(|l| *l == "reconnected").count(),
        3,
        "{record:?}"
    );
    assert_eq!(
        bench.iter().filter(|l| *l == "#CHUDAN").count(),
        1,
        "one end, after the last position: {record:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn stop_answers_from_the_last_line_and_ends_the_game() {
    let mut s = Session::start("silent", "stop");
    s.ready();
    s.send("position startpos");
    s.send("go infinite");
    s.until(|l| l.starts_with("info depth"));
    s.send("stop");
    assert_eq!(
        s.until(|l| l.starts_with("bestmove")).last().unwrap(),
        "bestmove 1g1f"
    );
    s.send("go btime 100 wtime 100");
    s.until(|l| l.starts_with("info string stats"));
    s.send("stop");
    assert_eq!(
        s.until(|l| l.starts_with("bestmove")).last().unwrap(),
        "bestmove 1g1f"
    );
    s.send("quit");
    let (_, rest, record) = s.wait();
    assert!(rest.iter().all(|l| !l.starts_with("bestmove")), "{rest:?}");
    // The first game ended before the second was offered; the second ends as
    // the client is told to exit, which may come before it reads the end.
    let at = record
        .iter()
        .position(|l| l == "#CHUDAN")
        .expect("the first game ended");
    assert!(record[at..].iter().any(|l| l == "BEGIN Game_Summary"));
}

#[test]
#[cfg_attr(miri, ignore)]
fn go_ponder_waits_for_ponderhit_and_a_miss_answers_resign() {
    let mut s = Session::start("normal", "ponder");
    s.ready();
    s.send("position startpos moves 1g1f 1c1d");
    s.send("go ponder btime 1000 wtime 1000");
    s.send("stop");
    assert_eq!(
        s.until(|l| l.starts_with("bestmove")),
        ["bestmove resign"],
        "a miss searched nothing"
    );
    s.send("go ponder btime 1000 wtime 1000");
    s.send("ponderhit");
    assert_eq!(
        s.until(|l| l.starts_with("bestmove")).last().unwrap(),
        "bestmove 1f1e"
    );
    s.send("quit");
    let (_, _, record) = s.wait();
    assert_eq!(
        record.iter().filter(|l| *l == "BEGIN Game_Summary").count(),
        3,
        "the miss offered no game: {record:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn quit_and_the_end_of_input_end_the_client() {
    for how in ["quit", "eof"] {
        let mut s = Session::start("normal", how);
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
    let mut s = Session::start("normal", "term");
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
fn a_client_that_does_not_report_is_refused_with_how_to_build_one() {
    let mut s = Session::start("no-report", "refuse");
    s.send("isready");
    let lines = s.until(|l| l.starts_with("info string"));
    assert!(lines.last().unwrap().contains("-F verbose2"), "{lines:?}");
    let (status, rest, _) = s.wait();
    assert_eq!(status.code(), Some(1));
    assert!(!rest.iter().any(|l| l == "readyok"));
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
