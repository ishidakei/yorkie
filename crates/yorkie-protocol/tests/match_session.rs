//! The command surface a rated game actually uses, and what the default
//! (tournament) build does with the commands it does not.
//!
//! A bridge in a rated game sends only `usi`, `isready`, `setoption`,
//! `usinewgame`, `position`, a clock-clause `go`, `stop`, `ponderhit`,
//! `gameover` and `quit`; everything else arrives with a verbosity feature.
//!
//! [`match_shaped_session_is_byte_identical`] is deliberately *not*
//! feature-gated: it runs in every build and pins the same bytes, which is the
//! "adding a verbosity feature changes nothing a game can see" claim. The two
//! gated modules below compile only without the feature whose absence they pin,
//! and hold the refusals.
//!
//! The diagnostic lines are composed through `common::diag_line`, so the
//! transcripts stay byte-exact with and without `verbose1`. The per-reply
//! statistics line, whose number counts what the process allocated and so
//! differs from run to run, is taken out through `common::without_stats`
//! instead: what these transcripts pin is what the engine decided.
//!
//! No network is loaded, so every `go` resolves through the no-eval path — the
//! one search outcome that is deterministic to the byte.

// A USI session: only the build without `csa` speaks the protocol.
#![cfg(not(feature = "csa"))]

mod common;

use common::{diag_line, drive, without_stats};

/// The play part of a game-shaped session, byte-for-byte — the same expectation
/// in every build on the verbosity axis.
///
/// The handshake in front of it, where the builds legitimately differ, is pinned
/// separately by [`whole_session_including_the_handshake`].
///
/// The no-network notice is a diagnostic, so it is present exactly when
/// `verbose1` is; the `bestmove` lines themselves are unconditional.
fn play_output() -> String {
    let notice = diag_line("no eval network loaded; run isready");
    format!("{notice}bestmove resign\n{notice}bestmove resign\n")
}

/// The commands behind [`PLAY_OUTPUT`], minus the terminating `quit`.
const PLAY_SESSION: &str = "\
usinewgame\n\
position startpos moves 7g7f 3c3d\n\
go btime 60000 wtime 60000 binc 1000 winc 1000\n\
stop\n\
position startpos moves 7g7f 3c3d 2g2f 8c8d\n\
go btime 58000 wtime 58000 byoyomi 5000\n\
gameover lose\n";

#[cfg_attr(miri, ignore)]
#[test]
fn match_shaped_session_is_byte_identical() {
    let _session = common::serial_session();
    assert_eq!(
        without_stats(&drive(&format!("{PLAY_SESSION}quit\n"))),
        play_output()
    );
}

/// The same session with the handshake a bridge actually sends in front of it:
/// `usi`, then a `setoption`, which bridges send whether or not the engine asked
/// for any.
///
/// Both builds reply identically: the `usi` reply advertises nothing, and
/// neither replies to the `setoption`.
#[cfg_attr(miri, ignore)]
#[test]
fn whole_session_including_the_handshake() {
    let _session = common::serial_session();
    let out = drive(&format!(
        "usi\nsetoption name USI_Hash value 256\n{PLAY_SESSION}quit\n"
    ));
    assert_eq!(
        without_stats(&out),
        format!(
            "id name Yorkie 3.4.0\n\
             id author Kei Ishida <ishida.kei@gmail.com>\n\
             usiok\n\
             {}",
            play_output()
        )
    );
}

/// A bridge may still send `go ponder` and `ponderhit`, and both are match
/// commands: the `go` is answered exactly as the same line without the token
/// would be, and the `ponderhit` selects nothing and is answered with nothing.
#[cfg_attr(miri, ignore)]
#[test]
fn go_ponder_and_ponderhit_are_match_commands() {
    let _session = common::serial_session();
    let session = "\
        usinewgame\n\
        position startpos moves 7g7f\n\
        go ponder btime 60000 wtime 60000\n\
        ponderhit\n\
        quit\n";
    assert_eq!(
        without_stats(&drive(session)),
        format!(
            "{}bestmove resign\n",
            diag_line("no eval network loaded; run isready")
        )
    );
}

/// `tt` is not a command token in any build: a line starting with it takes the
/// ordinary unknown-command path — reported from `verbose1` up, and skipped
/// without a byte of output in the tournament build.
#[cfg_attr(miri, ignore)]
#[test]
fn tt_is_an_unknown_command_in_every_build() {
    let _session = common::serial_session();
    for line in [
        "tt probe sfen lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        "tt probe startpos",
        "tt store startpos move 7g7f value 0 depth 1 bound exact eval 0",
        "tt children startpos",
        "tt",
    ] {
        assert_eq!(
            drive(&format!("{line}\nquit\n")),
            diag_line(&format!("unknown command: {line}")),
        );
    }
}

/// Below `verbose3`: `bench` is not a command token at all — it lands in the
/// ordinary unknown-command path.
#[cfg(not(feature = "verbose3"))]
mod below_verbose3 {
    use super::{diag_line, drive};

    #[cfg_attr(miri, ignore)]
    #[test]
    fn bench_is_an_unknown_command() {
        let _session = crate::common::serial_session();
        assert_eq!(drive("bench\nquit\n"), diag_line("unknown command: bench"));
        assert_eq!(
            drive("bench 16 1 6 default depth\nquit\n"),
            diag_line("unknown command: bench 16 1 6 default depth")
        );
    }
}

/// Below `verbose2`: the non-match `go` clauses are gone, and they go out
/// loudly.
#[cfg(not(feature = "verbose2"))]
mod below_verbose2 {
    use super::{diag_line, drive, without_stats};

    /// Every gated `go` clause is refused by name, and no search starts: no
    /// `bestmove`, no `info` beyond the one error line. Silently dropping the
    /// clause would turn `go depth 4` into an unbounded, clock-less search in
    /// the middle of a game.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn gated_go_clauses_are_refused_and_start_no_search() {
        let _session = crate::common::serial_session();
        for clause in [
            "depth 4",
            "nodes 1000",
            "mate 5000",
            "movetime 250",
            "rtime 100",
        ] {
            let name = clause.split_whitespace().next().expect("clause name");
            assert_eq!(
                drive(&format!("position startpos\ngo {clause}\nquit\n")),
                diag_line(&format!(
                    "go error: `{name}` requires a verbose2 build; no search started"
                )),
            );
        }
        assert_eq!(
            drive("position startpos\ngo infinite\nquit\n"),
            diag_line("go error: `infinite` requires a verbose2 build; no search started")
        );
    }

    /// A gated clause riding along with legitimate clock clauses is refused too:
    /// the `go` is not quietly downgraded to the subset this build understands.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_gated_clause_poisons_the_whole_go_line() {
        let _session = crate::common::serial_session();
        assert_eq!(
            drive("go btime 60000 wtime 60000 depth 4\nquit\n"),
            diag_line("go error: `depth` requires a verbose2 build; no search started")
        );
    }

    /// A refusal is not a wedge: the very next match-shaped `go` searches
    /// normally.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_refused_go_leaves_the_session_usable() {
        let _session = crate::common::serial_session();
        let session = "\
            usinewgame\n\
            position startpos\n\
            go depth 4\n\
            go btime 60000 wtime 60000 byoyomi 5000\n\
            quit\n";
        assert_eq!(
            without_stats(&drive(session)),
            format!(
                "{}{}bestmove resign\n",
                diag_line("go error: `depth` requires a verbose2 build; no search started"),
                diag_line("no eval network loaded; run isready"),
            )
        );
    }
}
