//! NPS scaling measurement (Lazy SMP).
//!
//! Measures aggregate nodes-per-second at one and two workers for three
//! positions, through the bridge's `bench`. The worker count is a compile-time
//! constant, and the bridge does not pass `bench`'s thread count on, so each
//! worker count is an engine of its own: the selected config with `threads` set
//! to it, and with no worker pinned, so two workers do not take turns on one
//! CPU. A search over the bridge is bounded by nodes or depth, not by time, so
//! each run searches a fixed number of nodes and the rate is the one `bench`
//! reports.
//!
//! This is a **measurement, not a threshold**: it prints a table and never
//! asserts a scaling factor. On a host whose two logical CPUs are SMT siblings a
//! ratio well under 2× is normal, so any threshold would encode the machine
//! rather than the engine.
//!
//! `#[ignore]`-gated, and it needs the real network staged locally; when the
//! network is absent it prints a notice and passes. Run it in a release build:
//!
//! ```text
//! cargo test --release -p yorkie-usi --test nps_scaling -- --ignored --nocapture
//! ```

mod common;

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Stdio};

use common::engine_cwd;

/// The nodes each run searches: about five seconds of one worker in a release
/// build.
const BENCH_NODES: u64 = 5_000_000;
/// The table size `bench` is given, in MiB; read and dropped, as the table's
/// size is the build's.
const BENCH_TT_MB: u64 = 1024;
const RUNS: usize = 3;

/// (label, SFEN). Startpos plus two positions from the existing depth-5 parity
/// fixtures.
const POSITIONS: &[(&str, &str)] = &[
    (
        "startpos",
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
    ),
    (
        "mid-game-tactical",
        "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
    ),
    ("check-evasion", "4k4/9/4r4/9/9/9/4K3B/9/9 b RG2gs2n3p 1"),
];

fn send(stdin: &mut ChildStdin, cmd: &str) {
    stdin.write_all(cmd.as_bytes()).expect("write engine stdin");
    stdin.write_all(b"\n").expect("write newline");
    stdin.flush().expect("flush engine stdin");
}

fn read_until<F: Fn(&str) -> bool>(reader: &mut BufReader<ChildStdout>, pred: F) -> Option<String> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line).expect("read engine stdout");
        if n == 0 {
            return None;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if pred(trimmed) {
            return Some(trimmed.to_string());
        }
    }
}

/// Parse the `nps=<N>` field out of a `bench:` summary line.
fn parse_bench_nps(summary: &str) -> Option<u64> {
    summary
        .split_whitespace()
        .find_map(|t| t.strip_prefix("nps="))
        .and_then(|n| n.parse::<u64>().ok())
}

/// Run one `bench … current nodes` for `sfen` and return the rate off its
/// summary line.
fn measure_nps(stdin: &mut ChildStdin, reader: &mut BufReader<ChildStdout>, sfen: &str) -> u64 {
    send(stdin, &format!("position sfen {sfen}"));
    send(
        stdin,
        &format!("bench {BENCH_TT_MB} 1 {BENCH_NODES} current nodes"),
    );
    let summary = read_until(reader, |l| l.contains("bench: positions="))
        .expect("a bench summary line must arrive");
    parse_bench_nps(&summary)
        .unwrap_or_else(|| panic!("no nps= field in bench summary: {summary:?}"))
}

fn median3(mut v: [u64; RUNS]) -> u64 {
    v.sort_unstable();
    v[RUNS / 2]
}

fn start_engine(engine: &Path) -> (Child, ChildStdin, BufReader<ChildStdout>) {
    let mut child: Child = common::bridge(engine)
        .current_dir(engine_cwd())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn the bridge");
    let mut stdin = child.stdin.take().expect("stdin piped");
    let mut reader = BufReader::new(child.stdout.take().expect("stdout piped"));

    send(&mut stdin, "usi");
    read_until(&mut reader, |l| l == "usiok").expect("usiok");
    send(&mut stdin, "isready");
    let ack = read_until(&mut reader, |l| l == "readyok").expect("readyok");
    assert_eq!(ack, "readyok", "real network must load");
    (child, stdin, reader)
}

/// The engine with `threads` workers.
fn engine_of(threads: u32) -> PathBuf {
    let value = threads.to_string();
    common::engine_with(
        &format!("threads{threads}"),
        &[("threads", value.as_str()), ("cpu_assignment", "\"none\"")],
    )
}

#[test]
#[ignore = "spawns the engine and searches about 90 s; run explicitly"]
fn nps_threads1_vs_threads2() {
    let Some(engine1) =
        common::engine_with_network_from("nps_threads1_vs_threads2", || engine_of(1))
    else {
        return;
    };
    let engine2 = engine_of(2);

    // median NPS per (position index, threads-1 or threads-2).
    let mut medians: Vec<(&str, f64, f64)> = Vec::new();

    for &(label, sfen) in POSITIONS {
        let nps_for = |engine: &Path| -> f64 {
            let (mut child, mut stdin, mut reader) = start_engine(engine);
            let mut runs = [0u64; RUNS];
            for r in runs.iter_mut() {
                *r = measure_nps(&mut stdin, &mut reader, sfen);
            }
            send(&mut stdin, "quit");
            drop(stdin);
            let _ = child.wait();
            median3(runs) as f64
        };
        let nps1 = nps_for(&engine1);
        let nps2 = nps_for(&engine2);
        medians.push((label, nps1, nps2));
    }

    eprintln!("\nNPS scaling (median of {RUNS} runs, bench nodes {BENCH_NODES}):");
    eprintln!(
        "{:<20} {:>14} {:>14} {:>8}",
        "position", "1-worker NPS", "2-worker NPS", "ratio"
    );
    for (label, nps1, nps2) in &medians {
        let ratio = if *nps1 > 0.0 { nps2 / nps1 } else { 0.0 };
        eprintln!("{label:<20} {nps1:>14.0} {nps2:>14.0} {ratio:>8.2}");
    }

    // Measurement only — assert we actually got numbers, never a scaling factor.
    assert!(
        medians.iter().all(|(_, n1, n2)| *n1 > 0.0 && *n2 > 0.0),
        "every measurement must produce a positive node count"
    );
}
