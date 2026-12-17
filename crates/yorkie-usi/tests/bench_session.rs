//! `bench` through the bridge, on the engine searching a real network: the
//! run's node count is the same from run to run and from launch to launch, the
//! summary is followed by the run's statistics, and an engine built with
//! `dupstats` and `verbose3` has its breakdown printed after them, per position
//! and over the run.
//!
//! Each test is skipped with a notice when this build had no network to
//! convert, and so wrote no evaluation file for the engine to read.

mod common;

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Stdio};

/// The features of an engine whose searches report the breakdown.
const BREAKDOWN_FEATURES: &str = "yorkie/verbose3,yorkie/dupstats";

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
    items(line)
        .get(key)
        .unwrap_or_else(|| panic!("no {key}= in {line:?}"))
        .parse()
        .expect("an integer")
}

/// The `key=value` items of the line body `body`, by key.
fn items(body: &str) -> HashMap<&str, &str> {
    body.split(' ')
        .filter_map(|item| item.split_once('='))
        .collect()
}

/// The sum of a comma-separated list of integers.
fn list_sum(list: &str) -> u64 {
    list.split(',')
        .map(|v| v.parse::<u64>().expect("an integer"))
        .sum()
}

/// Two runs on one engine search the same nodes: each clears the table and
/// the histories before its first position.
#[cfg_attr(miri, ignore)]
#[test]
fn two_runs_in_one_session_report_identical_nodes() {
    let Some(engine) = engine("two_runs_in_one_session_report_identical_nodes") else {
        return;
    };
    let mut s = Session::start(&engine);
    let a = s.bench("bench 16 1 3 default depth");
    let b = s.bench("bench 16 1 3 default depth");
    assert!(summary(&a, "nodes") > 0, "a real search:\n{a}");
    assert_eq!(summary(&a, "nodes"), summary(&b, "nodes"), "\n{a}\n\n{b}");
}

/// Two launches with the same input search the same nodes.
#[cfg_attr(miri, ignore)]
#[test]
fn two_launches_report_identical_nodes() {
    let Some(engine) = engine("two_launches_report_identical_nodes") else {
        return;
    };
    let a = Session::start(&engine).bench("bench 16 1 3 default depth");
    let b = Session::start(&engine).bench("bench 16 1 3 default depth");
    assert!(summary(&a, "nodes") > 0, "a real search:\n{a}");
    assert_eq!(summary(&a, "nodes"), summary(&b, "nodes"), "\n{a}\n\n{b}");
}

/// After the summary, one statistics line sums the search counts over every
/// position of the run, so its `nodes` is the summary's; it carries no
/// allocation counts.
#[cfg_attr(miri, ignore)]
#[test]
fn the_summary_is_followed_by_the_runs_statistics() {
    let Some(engine) = engine("the_summary_is_followed_by_the_runs_statistics") else {
        return;
    };
    let out = Session::start(&engine).bench("bench 16 1 6 default depth");
    let lines: Vec<&str> = out.lines().collect();
    let at = lines
        .iter()
        .position(|l| l.starts_with("info string bench: positions="))
        .unwrap_or_else(|| panic!("no bench summary line in:\n{out}"));
    let stats = lines
        .get(at + 1)
        .and_then(|l| l.strip_prefix("info string stats "))
        .unwrap_or_else(|| panic!("a statistics line must follow the summary in:\n{out}"));
    let nodes: u64 = items(stats)["nodes"].parse().expect("an integer");
    assert!(nodes > 0, "a real search:\n{out}");
    assert_eq!(nodes, summary(&out, "nodes"), "in:\n{out}");
    assert!(
        !stats.split(' ').any(|item| item.starts_with("alloc=")),
        "the run's line carries the search counts only: {stats:?}"
    );
    assert!(
        !out.contains(" duphist ") && !out.contains("posstats"),
        "an engine without the breakdown prints none:\n{out}"
    );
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
}

/// The run's statistics of an engine with the breakdown are followed by the
/// histograms of its duplication counts over the whole run: the bucket labels,
/// one line per store outcome, presence outcome and event, and the workers'
/// spread, one search per position. The table outcomes of the node entries add
/// up to them, and the cutoff positions to the cutoffs.
#[cfg_attr(miri, ignore)]
#[test]
fn the_runs_statistics_are_followed_by_the_duplication_histograms() {
    let Some(engine) = engine_of(
        "the_runs_statistics_are_followed_by_the_duplication_histograms",
        BREAKDOWN_FEATURES,
        2,
    ) else {
        return;
    };
    let out = Session::start(&engine).bench("bench 16 2 5 default depth");
    let lines: Vec<&str> = out.lines().collect();
    let at = lines
        .iter()
        .position(|l| l.starts_with("info string bench: positions="))
        .unwrap_or_else(|| panic!("no bench summary line in:\n{out}"));
    let stats = lines[at + 1]
        .strip_prefix("info string stats ")
        .unwrap_or_else(|| panic!("a statistics line must follow the summary in:\n{out}"));
    let stat = items(stats);
    let count = |key: &str| -> u64 { stat.get(key).map_or(0, |n| n.parse().expect("an integer")) };
    assert_eq!(
        count("sp_searches"),
        summary(&out, "positions"),
        "{stats:?}"
    );
    assert!(count("st_new") > 0, "{stats:?}");
    assert!(count("pr_enter") > 0, "{stats:?}");

    let hist: Vec<&str> = lines[at + 2..]
        .iter()
        .map_while(|l| l.strip_prefix("info string duphist "))
        .collect();
    assert_eq!(hist.len(), 1 + 12 + 5 + 19 + 1, "in:\n{out}");
    assert!(hist[0].starts_with("buckets depth="), "{:?}", hist[0]);
    assert!(hist[0].ends_with(" lost=1,2,3,4+"), "{:?}", hist[0]);
    assert!(hist[1].starts_with("st_new depth="), "{:?}", hist[1]);
    assert!(
        hist[18].starts_with("ow_shallow_self depth="),
        "{:?}",
        hist[18]
    );
    assert!(hist[18].contains(" lost="), "{:?}", hist[18]);
    let last = hist.len() - 1;
    assert!(hist[last].starts_with("spread behind="), "{:?}", hist[last]);

    let tt = ["tt_cut", "tt_deep_nocut", "tt_shallow", "tt_miss"].map(count);
    assert!(count("tt_miss") > 0, "{stats:?}");
    // Every node entry deep enough is either cut off by the table or goes on
    // into the presence table.
    assert_eq!(
        tt.iter().sum::<u64>(),
        count("tt_cut") + count("pr_enter"),
        "{stats:?}"
    );
    let cuts = ["cut_first", "cut_2to4", "cut_later"].map(count);
    assert_eq!(cuts.iter().sum::<u64>(), count("cuts"), "{stats:?}");
    assert!(count("cut_first_ttmove") <= count("cut_first"), "{stats:?}");
    let se = [
        "se_ext1",
        "se_ext2plus",
        "se_multicut",
        "se_negative",
        "se_none",
    ]
    .map(count);
    assert_eq!(se.iter().sum::<u64>(), count("se_tried"), "{stats:?}");

    let behind = list_sum(&hist[last]["spread behind=".len()..]);
    assert_eq!(behind, count("sp_workers"), "every worker is in the spread");
}

/// One `info string iter` line, its fields by name.
#[derive(Debug)]
struct IterLine {
    pos: u64,
    worker: u64,
    depth: u64,
    done: bool,
    us: u64,
    nodes: u64,
}

/// Every `iter` line of `out`, in the order printed.
fn iter_lines(out: &str) -> Vec<IterLine> {
    out.lines()
        .filter_map(|l| l.strip_prefix("info string iter "))
        .map(|body| {
            let field = |key: &str| -> &str {
                body.split(' ')
                    .find_map(|item| item.strip_prefix(key)?.strip_prefix('='))
                    .unwrap_or_else(|| panic!("no {key}= in {body:?}"))
            };
            let num = |key: &str| -> u64 { field(key).parse().expect("an integer") };
            for key in ["fl", "fh", "first", "rest", "value"] {
                field(key).parse::<i64>().expect("an integer");
            }
            assert!(
                ["none", "self", "other", "prev", "unknown"].contains(&field("root")),
                "{body:?}"
            );
            assert!(!field("move").is_empty(), "{body:?}");
            assert!(["0", "1"].contains(&field("changed")), "{body:?}");
            IterLine {
                pos: num("pos"),
                worker: num("worker"),
                depth: num("depth"),
                done: field("done") == "1",
                us: num("us"),
                nodes: num("nodes"),
            }
        })
        .collect()
}

/// The lines of one worker in one position's search hold every depth it
/// completed, from 1 and in order, then at most the one it was stopped inside,
/// marked not done — at times that never go back and node counts that only
/// grow. Returns the deepest completed depth, and whether the worker was
/// stopped inside the next one.
fn check_worker_lines(lines: &[&IterLine]) -> (u64, bool) {
    let completed = lines.iter().filter(|l| l.done).count() as u64;
    for (i, l) in lines.iter().enumerate() {
        assert_eq!(l.depth, i as u64 + 1, "{lines:?}");
        assert_eq!(l.done, l.depth <= completed, "{lines:?}");
    }
    assert!(lines.len() as u64 <= completed + 1, "{lines:?}");
    for pair in lines.windows(2) {
        assert!(pair[0].us <= pair[1].us, "{pair:?}");
        assert!(pair[0].nodes < pair[1].nodes, "{pair:?}");
    }
    (completed, lines.len() as u64 > completed)
}

/// The deepest completed depth of each worker of position `pos`'s search, and
/// whether it was stopped inside the next one.
fn completed_by_worker(lines: &[IterLine], pos: u64, workers: u64) -> Vec<(u64, bool)> {
    (0..workers)
        .map(|w| {
            let mine: Vec<&IterLine> = lines
                .iter()
                .filter(|l| l.pos == pos && l.worker == w)
                .collect();
            check_worker_lines(&mine)
        })
        .collect()
}

/// At one worker the breakdown has one `iter` line per completed depth of
/// every position, all of them the main worker's, after the histograms: up to
/// the bench depth, or — under a config whose node limit ends the search first
/// — up to the depth that limit stopped it inside.
#[cfg_attr(miri, ignore)]
#[test]
fn one_worker_writes_one_iteration_line_per_completed_depth() {
    let Some(engine) = engine_of(
        "one_worker_writes_one_iteration_line_per_completed_depth",
        BREAKDOWN_FEATURES,
        1,
    ) else {
        return;
    };
    let out = Session::start(&engine).bench("bench 16 1 4 default depth");
    let lines = iter_lines(&out);
    assert!(lines.iter().all(|l| l.worker == 0), "{lines:?}");
    for pos in 0..4 {
        let [(completed, stopped)] = completed_by_worker(&lines, pos, 1)[..] else {
            unreachable!("one worker");
        };
        assert!(stopped || completed == 4, "position {pos}:\n{out}");
    }
    let all: Vec<&str> = out.lines().collect();
    let last_hist = all
        .iter()
        .rposition(|l| l.starts_with("info string duphist "))
        .expect("histograms");
    let first_iter = all
        .iter()
        .position(|l| l.starts_with("info string iter "))
        .expect("iteration lines");
    assert!(
        last_hist < first_iter,
        "the iterations follow the histograms"
    );
}

/// At two workers every completed depth of every worker has a line, a worker
/// stopped inside an iteration has that one marked not done, and the main
/// worker reaches the bench depth in every position's search it was not
/// stopped in by a node limit.
#[cfg_attr(miri, ignore)]
#[test]
fn two_workers_write_every_workers_iterations() {
    let Some(engine) = engine_of(
        "two_workers_write_every_workers_iterations",
        BREAKDOWN_FEATURES,
        2,
    ) else {
        return;
    };
    let out = Session::start(&engine).bench("bench 16 2 5 default depth");
    let lines = iter_lines(&out);
    for pos in 0..4 {
        let (main_completed, main_stopped) = completed_by_worker(&lines, pos, 2)[0];
        assert!(
            main_stopped || main_completed == 5,
            "position {pos}:\n{out}"
        );
    }
}

/// The breakdown reports each position on its own after the iterations: one
/// `posstats` line, the histograms behind it and one `nodehist` line per
/// worker, whose nodes add up to the position's, and the positions' to the
/// run's. `default:<i>` runs the default list's position `<i>` alone, and the
/// lines name it by that index.
#[cfg_attr(miri, ignore)]
#[test]
fn every_position_is_reported_on_its_own_and_one_runs_alone_by_its_index() {
    for (line, workers, want) in [
        ("bench 16 1 4 default depth", 1u64, vec![0, 1, 2, 3]),
        ("bench 16 2 4 default:3 depth", 2, vec![3]),
    ] {
        let Some(engine) = engine_of(
            "every_position_is_reported_on_its_own_and_one_runs_alone_by_its_index",
            BREAKDOWN_FEATURES,
            workers as usize,
        ) else {
            return;
        };
        let out = Session::start(&engine).bench(line);
        let total = summary(&out, "nodes");
        let positions: Vec<(u64, u64)> = out
            .lines()
            .filter_map(|l| l.strip_prefix("info string posstats "))
            .map(|body| {
                let it = items(body);
                assert!(it["time_ms"].parse::<u64>().is_ok(), "{body}");
                assert_eq!(it["nodes"], it["bench_nodes"], "{body}");
                let pos = it["pos"].parse().expect("an integer");
                (pos, it["bench_nodes"].parse().expect("an integer"))
            })
            .collect();
        let indices: Vec<u64> = positions.iter().map(|(p, _)| *p).collect();
        assert_eq!(indices, want, "{line}:\n{out}");
        let sum: u64 = positions.iter().map(|(_, n)| n).sum();
        assert_eq!(sum, total, "{line}");
        for (pos, nodes) in &positions {
            let by_worker: Vec<(u64, u64)> = out
                .lines()
                .filter_map(|l| l.strip_prefix("info string nodehist "))
                .map(items)
                .filter(|it| it["pos"] == pos.to_string())
                .map(|it| {
                    let n: u64 = it["nodes"].parse().expect("an integer");
                    for row in ["ply", "depth", "type"] {
                        assert_eq!(list_sum(it[row]), n, "{line}: the {row} row");
                    }
                    (it["worker"].parse().expect("an integer"), n)
                })
                .collect();
            let ids: Vec<u64> = by_worker.iter().map(|(w, _)| *w).collect();
            assert_eq!(ids, (0..workers).collect::<Vec<u64>>(), "{line}");
            let sum: u64 = by_worker.iter().map(|(_, n)| n).sum();
            assert_eq!(sum, *nodes, "{line}");
            let lead = format!("info string pos={pos} duphist ");
            assert!(out.lines().any(|l| l.starts_with(&lead)), "{line}: {lead}");
        }
        for body in out
            .lines()
            .filter_map(|l| l.strip_prefix("info string iter "))
        {
            let it = items(body);
            let pos: u64 = it["pos"].parse().expect("an integer");
            assert!(want.contains(&pos), "{body}");
            let named: u64 = it["split"]
                .split(',')
                .filter(|s| *s != "none")
                .map(|s| {
                    let (_, n) = s.rsplit_once(':').expect("move:nodes");
                    n.parse::<u64>().expect("an integer")
                })
                .sum();
            let other: u64 = it["other"].parse().expect("an integer");
            let first: u64 = it["first"].parse().expect("an integer");
            let rest: u64 = it["rest"].parse().expect("an integer");
            assert_eq!(named + other, first + rest, "{body}");
        }
    }
}
