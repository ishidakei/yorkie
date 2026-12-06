//! Cross-crate smoke test: spawn the built `yorkie` binary, drive a multi-
//! cycle USI session through stdin, capture stdout, assert each `bestmove`
//! line is well-formed and the binary exits 0. Confirms the `main` ↔
//! `UsiEngine` wiring carries the new position/go path end-to-end.

// A USI session: only the build without `csa` speaks the protocol.
#![cfg(not(feature = "csa"))]

use std::io::Write;
use std::process::{Command, Stdio};

mod common;

fn is_well_formed_usi_move(s: &str) -> bool {
    if s == "resign" {
        return true;
    }
    let b = s.as_bytes();
    if b.len() == 4 && b[1] == b'*' {
        return matches!(b[0], b'P' | b'L' | b'N' | b'S' | b'G' | b'B' | b'R')
            && (b'1'..=b'9').contains(&b[2])
            && (b'a'..=b'i').contains(&b[3]);
    }
    if b.len() != 4 && b.len() != 5 {
        return false;
    }
    let file_ok = |c: u8| (b'1'..=b'9').contains(&c);
    let rank_ok = |c: u8| (b'a'..=b'i').contains(&c);
    if !(file_ok(b[0]) && rank_ok(b[1]) && file_ok(b[2]) && rank_ok(b[3])) {
        return false;
    }
    if b.len() == 5 && b[4] != b'+' {
        return false;
    }
    true
}

#[cfg_attr(miri, ignore)]
#[test]
fn multi_cycle_play_via_spawned_binary() {
    let exe = env!("CARGO_BIN_EXE_yorkie");
    let mut child = Command::new(exe)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn engine");

    {
        let stdin = child.stdin.as_mut().expect("stdin piped");
        stdin
            .write_all(
                // Clock-clause `go`s, not `go depth 1`, so this covers the
                // surface the default build ships. The wiring it proves is the
                // same either way: no network is loaded, so each `go` resigns
                // immediately whatever bounds it carries.
                b"usi\n\
                  isready\n\
                  position startpos\n\
                  go btime 1000 wtime 1000 byoyomi 100\n\
                  position startpos moves 7g7f\n\
                  go btime 1000 wtime 1000 byoyomi 100\n\
                  quit\n",
            )
            .expect("write stdin");
    }

    let out = child.wait_with_output().expect("wait");
    assert!(
        out.status.success(),
        "engine exited non-zero: {:?}",
        out.status
    );

    let stdout = String::from_utf8(out.stdout).expect("utf-8 stdout");
    assert!(stdout.contains("usiok\n"), "missing usiok in:\n{stdout}");

    // The move itself, without the `ponder <move>` a real search appends.
    let bestmoves: Vec<&str> = stdout
        .lines()
        .filter_map(|l| l.strip_prefix("bestmove "))
        .map(|l| l.split_whitespace().next().unwrap_or(l))
        .collect();
    if common::engine_has_network() {
        // The engine reads the evaluation file beside the binary, so both `go`s
        // are real searches and answer with a move of their own.
        assert!(stdout.contains("readyok"), "missing readyok in:\n{stdout}");
        assert_eq!(
            bestmoves.len(),
            2,
            "expected one bestmove per cycle in:\n{stdout}"
        );
    } else {
        // A build that had no network to convert wrote no evaluation file, so
        // the load fails, `readyok` is withheld, and each `go` resigns. The
        // wiring this proves — `main` ↔ `UsiEngine`, end to end — is the same
        // either way.
        assert!(
            stdout.contains("info string eval load failed:"),
            "missing eval-load-failure notice in:\n{stdout}"
        );
        assert!(
            !stdout.contains("readyok"),
            "unexpected readyok in:\n{stdout}"
        );
        assert_eq!(
            bestmoves,
            vec!["resign", "resign"],
            "expected two resign bestmoves in:\n{stdout}"
        );
    }
    for m in &bestmoves {
        assert!(
            is_well_formed_usi_move(m),
            "malformed bestmove {m:?} in:\n{stdout}",
        );
    }
}
