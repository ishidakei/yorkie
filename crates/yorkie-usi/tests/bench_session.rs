//! `bench` through the bridge, on the engine searching a real network: each
//! position is answered with the `info` line the engine's move carries and its
//! `bestmove`, the summary sums the positions' node counts, and what the run
//! answers is the same from run to run and from launch to launch.
//!
//! Each test is skipped with a notice when this build had no network to
//! convert, and so wrote no evaluation file for the engine to read.

mod common;

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Stdio};

/// A USI session over the bridge on `engine`, past `isready`.
struct Session {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Session {
    fn start(engine: &Path) -> Self {
        let mut child = common::bridge(engine)
            .current_dir(common::engine_cwd())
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
        };
        s.send("usi");
        s.until("usiok");
        s.send("isready");
        s.until("readyok");
        s
    }

    fn send(&mut self, line: &str) {
        writeln!(self.stdin, "{line}").expect("write the bridge's input");
        self.stdin.flush().expect("flush the bridge's input");
    }

    /// The lines up to and without `last`.
    fn until(&mut self, last: &str) -> Vec<String> {
        let mut lines = Vec::new();
        loop {
            let mut line = String::new();
            let n = self
                .stdout
                .read_line(&mut line)
                .expect("read the bridge's output");
            assert!(n > 0, "the bridge ended before `{last}`: {lines:?}");
            let line = line.trim_end_matches(['\r', '\n']);
            if line == last {
                return lines;
            }
            lines.push(line.to_string());
        }
    }

    /// Everything the bridge prints for `line`, a `bench` command: an
    /// `isready` sent behind it marks where it ends.
    fn bench(&mut self, line: &str) -> String {
        self.send(line);
        self.send("isready");
        self.until("readyok").join("\n")
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

/// The engine built with the usual features under the config's own worker
/// count, if a network is staged.
fn engine(test: &str) -> Option<PathBuf> {
    common::engine_with_network(test)
}

/// The engine built with `features` running `workers` workers, with no worker
/// pinned, so two workers do not take turns on one CPU, if a network is
/// staged.
fn engine_of(test: &str, features: &str, workers: usize) -> Option<PathBuf> {
    let threads = workers.to_string();
    let tag = format!("bench-{}-{workers}", features.replace(['/', ','], "-"));
    common::engine_with_network_from(test, || {
        common::engine_with_features(
            &tag,
            features,
            &[
                ("threads", threads.as_str()),
                ("cpu_assignment", "\"none\""),
            ],
        )
    })
}

/// One `key=value` item of the `bench:` summary line in `out`.
fn summary(out: &str, key: &str) -> u64 {
    let line = out
        .lines()
        .find(|l| l.starts_with("info string bench: positions="))
        .map(|l| &l["info string bench: ".len()..])
        .unwrap_or_else(|| panic!("no bench summary line in:\n{out}"));
    line.split(' ')
        .filter_map(|item| item.split_once('='))
        .find(|(k, _)| *k == key)
        .unwrap_or_else(|| panic!("no {key}= in {line:?}"))
        .1
        .parse()
        .expect("an integer")
}

/// What the run answered each position with: its `info` and `bestmove` lines,
/// in order.
fn answers(out: &str) -> Vec<&str> {
    out.lines()
        .filter(|l| l.starts_with("info depth ") || l.starts_with("bestmove "))
        .collect()
}

/// Every position of a run is answered with one `info` line, the depth, node
/// count, score and variation the engine's move carries, and then the
/// `bestmove` of that move, with no ponder move; the summary's `nodes=` is the
/// sum of the positions' node counts.
fn assert_each_position_answered(out: &str, positions: usize) {
    let answers = answers(out);
    assert_eq!(answers.len(), 2 * positions, "in:\n{out}");
    let mut nodes = 0u64;
    for pair in answers.chunks(2) {
        let (info, best) = (pair[0], pair[1]);
        let n: u64 = info
            .split_once(" nodes ")
            .and_then(|(_, rest)| rest.split(' ').next())
            .and_then(|n| n.parse().ok())
            .unwrap_or_else(|| panic!("a node count in {info:?}"));
        assert!(info.contains(" score "), "in:\n{out}");
        nodes += n;
        let pv = info.split(" pv ").nth(1).expect("a variation");
        let mv = best.strip_prefix("bestmove ").expect("a bestmove");
        assert!(!mv.contains(' '), "no ponder move: {best:?}");
        assert_eq!(pv.split(' ').next(), Some(mv), "in:\n{out}");
    }
    assert_eq!(summary(out, "nodes"), nodes, "in:\n{out}");
    let nps = 1000 * nodes / summary(out, "time_ms");
    assert_eq!(summary(out, "nps"), nps, "in:\n{out}");
}

/// Two runs on one engine answer the same: each clears the table and the
/// histories before its first position.
#[cfg_attr(miri, ignore)]
#[test]
fn two_runs_in_one_session_answer_identically() {
    let Some(engine) = engine("two_runs_in_one_session_answer_identically") else {
        return;
    };
    let mut s = Session::start(&engine);
    let a = s.bench("bench 16 1 3 default depth");
    let b = s.bench("bench 16 1 3 default depth");
    assert_each_position_answered(&a, 4);
    assert_eq!(summary(&a, "positions"), 4, "in:\n{a}");
    assert_eq!(answers(&a), answers(&b), "\n{a}\n\n{b}");
}

/// Two launches with the same input answer the same.
#[cfg_attr(miri, ignore)]
#[test]
fn two_launches_answer_identically() {
    let Some(engine) = engine("two_launches_answer_identically") else {
        return;
    };
    let a = Session::start(&engine).bench("bench 16 1 3 default depth");
    let b = Session::start(&engine).bench("bench 16 1 3 default depth");
    assert_each_position_answered(&a, 4);
    assert_eq!(answers(&a), answers(&b), "\n{a}\n\n{b}");
}

/// An engine of two workers runs all four default positions.
#[cfg_attr(miri, ignore)]
#[test]
fn a_two_worker_engine_benches_every_position() {
    let Some(engine) = engine_of(
        "a_two_worker_engine_benches_every_position",
        "yorkie/verbose2",
        2,
    ) else {
        return;
    };
    let out = Session::start(&engine).bench("bench 16 2 3 default depth");
    assert_eq!(summary(&out, "positions"), 4, "in:\n{out}");
    assert_each_position_answered(&out, 4);
}

/// `default:<i>` runs the default list's position `<i>` alone.
#[cfg_attr(miri, ignore)]
#[test]
fn one_default_position_runs_alone_by_its_index() {
    let Some(engine) = engine("one_default_position_runs_alone_by_its_index") else {
        return;
    };
    let mut s = Session::start(&engine);
    let one = s.bench("bench 16 1 3 default:2 depth");
    assert_eq!(summary(&one, "positions"), 1, "in:\n{one}");
    assert_each_position_answered(&one, 1);
}
