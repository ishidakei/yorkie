//! The built `yorkie` binary's `perft` subcommand: the leaf count of a move tree
//! on standard output, and a usage message with status 2 for arguments it
//! cannot read.

use std::process::{Command, Output};

fn yorkie(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_yorkie"))
        .args(args)
        .output()
        .expect("run the binary")
}

/// The count, alone on its line, for each form of the position.
#[cfg_attr(miri, ignore)]
#[test]
fn perft_prints_the_leaf_count() {
    const STARTPOS: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";
    for (args, count) in [
        (&["perft", "startpos", "1"][..], "30\n"),
        (&["perft", "startpos", "2"], "900\n"),
        (&["perft", "sfen", STARTPOS, "2"], "900\n"),
        (&["perft", "sfen", STARTPOS, "moves", "7g7f", "1"], "30\n"),
        (&["perft", "startpos", "0"], "1\n"),
    ] {
        let out = yorkie(args);
        assert!(
            out.status.success(),
            "{args:?}: {:?}\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout), count, "{args:?}");
    }
}

/// Arguments it cannot read, and a subcommand it does not have, are refused
/// with the reason and the usage, on standard error, and status 2.
#[cfg_attr(miri, ignore)]
#[test]
fn unreadable_arguments_are_refused_with_the_usage() {
    for (args, reason) in [
        (&["perft", "startpos", "two"][..], "depth must be"),
        (&["perft", "sfen", "not-a-board b - 1", "1"], "invalid sfen"),
        (
            &[
                "perft",
                "sfen",
                "4k4/9/9/9/9/9/9/9/4K4 b - 1",
                "moves",
                "9z9z",
                "1",
            ],
            "invalid usi move `9z9z`",
        ),
        (&["perft"], "perft expects"),
        (&["perfect"], "unknown subcommand `perfect`"),
    ] {
        let out = yorkie(args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(out.stdout.is_empty(), "{args:?}");
        assert!(stderr.contains(reason), "{args:?}: {stderr}");
        assert!(
            stderr.contains("yorkie perft startpos <depth>"),
            "{args:?}: {stderr}"
        );
    }
}
