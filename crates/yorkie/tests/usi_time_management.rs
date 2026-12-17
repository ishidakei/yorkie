//! End-to-end USI session tests for `go movetime`, the USI engine's own
//! fixed-time clause, driving the built `yorkie` binary as a subprocess: each
//! must terminate promptly with exactly one legal `bestmove`.
//!
//! The whole file is skipped with a notice when this build had no network to
//! convert, and so wrote no evaluation file for the engine to read.
//!
//! Gated on `verbose2`: `go movetime` is an analysis-only `go` clause, and the
//! spawned `yorkie` binary has that feature only when the test binary does.

// A USI session: only the build without `csa` speaks the protocol.
#![cfg(not(feature = "csa"))]
#![cfg(feature = "verbose2")]

mod common;

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

use common::{engine_cwd, engine_has_network, engine_network_path};

/// A live USI session over the spawned engine binary.
struct Engine {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Engine {
    /// Spawn the engine and complete the `usi` / `isready` handshake. Returns
    /// `None` (with a printed notice) when this build had no network to convert,
    /// so callers can skip.
    fn start() -> Option<Self> {
        if !engine_has_network() {
            eprintln!(
                "skipping usi_time_management: {} is not present (this build had no \
                 network to convert; it is obtained out-of-band)",
                engine_network_path().display()
            );
            return None;
        }

        let exe = env!("CARGO_BIN_EXE_yorkie");
        let mut child = Command::new(exe)
            .current_dir(engine_cwd())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn engine");
        let stdin = child.stdin.take().expect("stdin piped");
        let stdout = BufReader::new(child.stdout.take().expect("stdout piped"));

        let mut eng = Engine {
            child,
            stdin,
            stdout,
        };
        eng.send("usi");
        eng.read_until(|l| l == "usiok");
        eng.send("isready");
        eng.read_until(|l| l == "readyok")
            .expect("network must load (readyok)");
        Some(eng)
    }

    fn send(&mut self, cmd: &str) {
        self.stdin
            .write_all(cmd.as_bytes())
            .expect("write engine stdin");
        self.stdin.write_all(b"\n").expect("write newline");
        self.stdin.flush().expect("flush engine stdin");
    }

    /// Read (trimmed) lines until one satisfies `pred`; returns it, or `None` on
    /// EOF.
    fn read_until<F: Fn(&str) -> bool>(&mut self, pred: F) -> Option<String> {
        let mut line = String::new();
        loop {
            line.clear();
            let n = self
                .stdout
                .read_line(&mut line)
                .expect("read engine stdout");
            if n == 0 {
                return None;
            }
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if pred(trimmed) {
                return Some(trimmed.to_string());
            }
        }
    }

    /// Read the next `bestmove` line and return just the move token (dropping any
    /// ` ponder …` suffix).
    fn read_bestmove(&mut self) -> String {
        let line = self
            .read_until(|l| l.starts_with("bestmove "))
            .expect("a bestmove must arrive");
        line.strip_prefix("bestmove ")
            .unwrap()
            .split_whitespace()
            .next()
            .expect("bestmove token")
            .to_string()
    }

    fn quit(mut self) {
        self.send("quit");
        let status = self.child.wait().expect("wait engine");
        assert!(status.success(), "engine exited non-zero: {status:?}");
    }
}

/// Over the compiled-in worker pool: one legal bestmove and prompt termination.
#[cfg_attr(miri, ignore)]
#[test]
fn go_movetime_over_the_compiled_in_pool_terminates() {
    let Some(mut eng) = Engine::start() else {
        return;
    };
    // The deadline is polled only at ~512-node `check_time` checkpoints, and in
    // an unoptimised test build with two workers contending for cores a single
    // checkpoint can be several seconds. This bound is therefore deliberately
    // loose: it proves the search self-terminates near its budget rather than
    // running to the depth ceiling.
    let bound = Duration::from_secs(10);

    eng.send("usinewgame");
    eng.send("position startpos");
    let t = Instant::now();
    eng.send("go movetime 300");
    let best = eng.read_bestmove();
    assert!(t.elapsed() < bound, "go movetime 300 took too long");
    assert_legal_move_after(&[], &best);

    eng.quit();
}

/// Assert `best` is a legal move in the position reached by applying `setup`
/// (USI move strings) from startpos. `resign` / `win` are *rejected* here.
fn assert_legal_move_after(setup: &[String], best: &str) {
    assert!(
        !best.is_empty() && best != "resign" && best != "win",
        "expected a real move, got {best:?}"
    );
    let mut pos = yorkie_state::parse_sfen(yorkie_state::STARTPOS_SFEN).expect("startpos SFEN");
    for m in setup {
        let mv = yorkie_state::parse_usi_move(m.as_bytes(), &pos).expect("legal setup move");
        pos.do_move(mv);
    }
    let mv = yorkie_state::parse_usi_move(best.as_bytes(), &pos)
        .unwrap_or_else(|_| panic!("bestmove {best:?} is not a well-formed USI move"));
    let mut legal = Vec::new();
    pos.generate_legal_all(&mut legal);
    assert!(legal.contains(&mv), "bestmove {best:?} is not legal");
}

#[cfg_attr(miri, ignore)]
#[test]
fn go_movetime_returns_within_a_generous_bound() {
    // Single-worker timing test: the bound below holds at the one worker the
    // test config compiles in, where the ~512-node `check_time` cadence is not
    // slowed by helper CPU contention.
    common::require_test_config();
    let Some(mut eng) = Engine::start() else {
        return;
    };

    eng.send("usinewgame");
    eng.send("position startpos");
    let t = Instant::now();
    eng.send("go movetime 300");
    let best = eng.read_bestmove();
    let elapsed = t.elapsed();

    assert!(
        !best.is_empty() && best != "resign",
        "go movetime on startpos must return a real move, got {best:?}"
    );
    // 300 ms budget; allow ample slack for process scheduling in a debug build.
    assert!(
        elapsed < Duration::from_secs(3),
        "go movetime 300 took too long: {elapsed:?}"
    );

    eng.quit();
}
