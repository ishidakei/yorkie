//! Session tests for the search limits a build compiles in: the `depth_limit`
//! and `nodes_limit` seeds, and the `max_moves_to_draw` horizon.
//!
//! The CSA client in this process plays each search as a game the test server
//! (`common::server`) offers, against a synthetic all-zero network staged at
//! the compiled-in `EvalDir`, so the tests are hermetic. Every game is a new
//! one, so each search starts from an empty transposition table and fresh
//! histories.
//!
//! These settings are compile-time constants, so each test asserts what the
//! value it was *built* with implies, branching on the constant: with
//! `configs/test.toml` the three limits are off, and with
//! `configs/test-limits.toml` they are on.
//!
//! Gated on `verbose2`: a search limit is what a build without that feature
//! refuses, and every assertion here reads the per-iteration `info depth …`
//! lines the search writes to the client's log.

#![cfg(feature = "verbose2")]

mod common;
mod late_ply;

use common::server::{Limit, TestServer, clocks};
use common::{
    NOISY_EVALUATION, bestmove_lines, evaluation_is_noise_free, stage_configured_eval_dir,
};
use late_ply::position_at_ply;
use yorkie_protocol::config;

/// The third rank of a gold-drop head mate for Black: with the White king on
/// 9a, `G*8a` mates (the gold on 9c covers 9b and 8b, the knight on 7c covers
/// 8a), and the White king is not itself in check.
const MATE_RANK_C: &str = "G1N6";

/// A clock no search here comes near: ten minutes each and a five-second
/// byoyomi.
fn long_clock() -> yorkie_usi::clock::Clocks {
    clocks(600_000, 600_000, [0, 0], 5_000)
}

/// Stage the synthetic network and start a client on it.
fn start() -> TestServer {
    stage_configured_eval_dir();
    TestServer::start_default()
}

/// Drop the clock-derived `nps` / `time` fields from an `info` line. Two
/// searches over an identical node sequence report identical everything else,
/// but each measures its own wall clock, so a comparison has to leave those two
/// out. Scanning stops at `pv`, whose tail is moves.
fn without_clock_fields(line: &str) -> String {
    let mut kept: Vec<&str> = Vec::new();
    let mut toks = line.split_whitespace();
    while let Some(tok) = toks.next() {
        match tok {
            "nps" | "time" => {
                toks.next();
            }
            "pv" => {
                kept.push(tok);
                kept.extend(toks);
                break;
            }
            _ => kept.push(tok),
        }
    }
    kept.join(" ")
}

/// A search's last `info depth …` line, minus its wall-clock fields, joined
/// with its `bestmove …` line.
///
/// Which `info` line ends up last is only meaningful when the PV is not
/// throttled: under a non-zero `PvInterval` the per-iteration PV is gated on the
/// wall clock, so two searches over an identical node sequence can print
/// different final lines. A comparison test skips itself under such a config.
fn summary(out: &str) -> String {
    let info = out
        .lines()
        .rfind(|l| l.starts_with("info depth"))
        .unwrap_or("");
    let best = out
        .lines()
        .find(|l| l.starts_with("bestmove"))
        .unwrap_or_else(|| panic!("no bestmove in:\n{out}"));
    format!("{}\n{best}", without_clock_fields(info))
}

/// Whether a transcript comparison is meaningful in this build.
fn pv_is_deterministic() -> bool {
    config::PV_INTERVAL == 0
}

// DepthLimit / NodesLimit.

#[cfg_attr(miri, ignore)]
#[test]
fn depth_limit_caps_a_time_bounded_search_and_yields_to_an_explicit_depth() {
    if !common::in_own_process(
        "depth_limit_caps_a_time_bounded_search_and_yields_to_an_explicit_depth",
    ) {
        return;
    }
    let _session = common::serial_session();
    let limit = config::DEPTH_LIMIT;
    if limit == 0 {
        eprintln!("skipped: this build compiled in no DepthLimit");
        return;
    }
    if !pv_is_deterministic() {
        eprintln!("skipped: PvInterval is non-zero, so transcripts are wall-clock dependent");
        return;
    }
    // The searches compared below are separate games, which is where a build
    // carrying the evaluation noise changes what it evaluates.
    if !evaluation_is_noise_free() {
        eprintln!("{NOISY_EVALUATION}");
        return;
    }

    // A game on a generous clock, seeded by the compiled-in DepthLimit, must
    // stop at the limit — and produce exactly what a game limited to that depth
    // produces. A game limited two plies deeper then goes deeper, proving an
    // explicit limit overwrites the seed.
    let mut server = start();
    server.position("startpos");
    let plain = server.search_limited(Limit::Depth(limit as u32));
    let capped = server.search(None, Some(&long_clock()));
    let deeper = limit + 2;
    let overridden = server.search_limited(Limit::Depth(deeper as u32));
    server.finish();

    let past = limit + 1;
    assert!(
        !capped
            .lines()
            .any(|l| l.starts_with(&format!("info depth {past} "))),
        "DepthLimit {limit} must stop there (no info depth {past}) in:\n{capped}"
    );
    assert!(
        overridden
            .lines()
            .any(|l| l.starts_with(&format!("info depth {deeper} "))),
        "a depth {deeper} limit must reach it despite DepthLimit {limit} in:\n{overridden}"
    );
    assert_eq!(
        summary(&plain),
        summary(&capped),
        "DepthLimit {limit} must match a depth {limit} limit:\n{plain}\n---\n{capped}"
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn nodes_limit_matches_the_same_node_limit() {
    if !common::in_own_process("nodes_limit_matches_the_same_node_limit") {
        return;
    }
    let _session = common::serial_session();
    let limit = config::NODES_LIMIT;
    if limit == 0 {
        eprintln!("skipped: this build compiled in no NodesLimit");
        return;
    }
    if !pv_is_deterministic() {
        eprintln!("skipped: PvInterval is non-zero, so transcripts are wall-clock dependent");
        return;
    }
    // Same reason as above: the two node-capped searches are separate games.
    if !evaluation_is_noise_free() {
        eprintln!("{NOISY_EVALUATION}");
        return;
    }

    // The compiled-in NodesLimit caps a game on the clock exactly as an explicit
    // node limit does: same final info line (nodes) and same bestmove.
    let mut server = start();
    server.position("startpos");
    let explicit = server.search_limited(Limit::Nodes(limit as u64));
    let seeded = server.search(None, Some(&long_clock()));
    server.finish();

    assert_eq!(
        summary(&explicit),
        summary(&seeded),
        "NodesLimit {limit} must behave exactly as a {limit}-node limit:\n{explicit}\n---\n{seeded}"
    );
}

// MaxMovesToDraw.

#[cfg_attr(miri, ignore)]
#[test]
fn max_moves_to_draw_adjudicates_a_draw_past_the_horizon() {
    if !common::in_own_process("max_moves_to_draw_adjudicates_a_draw_past_the_horizon") {
        return;
    }
    let _session = common::serial_session();
    // A mate-in-1 position at game ply 100. Unlimited, the search finds the
    // mate; with a horizon below the game ply every node adjudicates a draw
    // before the mate is seen, so the score collapses to a draw-band `cp` value.
    let horizon = config::MAX_MOVES_TO_DRAW;
    let mut server = start();
    server.position(&position_at_ply(100, true, MATE_RANK_C, "G"));
    let out = server.search_limited(Limit::Depth(2));
    server.finish();

    if horizon == 0 || horizon > 100 {
        assert!(
            out.lines().any(|l| l.contains("score mate")),
            "an unreached MaxMovesToDraw horizon must let the mate stand in:\n{out}"
        );
        assert_eq!(
            bestmove_lines(&out)[0],
            "G*8a",
            "the unbounded search plays the mating drop in:\n{out}"
        );
    } else {
        assert!(
            !out.lines().any(|l| l.contains("score mate")),
            "MaxMovesToDraw {horizon} must suppress the mate in:\n{out}"
        );
        assert!(
            out.lines().any(|l| l.contains("score cp")),
            "the capped search must report a draw-adjudicated cp score in:\n{out}"
        );
        assert_eq!(
            bestmove_lines(&out).len(),
            1,
            "the capped search still terminates with one bestmove in:\n{out}"
        );
    }
}

#[cfg_attr(miri, ignore)]
#[test]
fn a_mate_on_the_last_move_is_worth_what_mate_on_max_move_says() {
    if !common::in_own_process("a_mate_on_the_last_move_is_worth_what_mate_on_max_move_says") {
        return;
    }
    let _session = common::serial_session();
    // The same mate in one, at the horizon's own ply: the mating drop is the
    // last move the limit allows, and the mated position sits one ply past it.
    // `mate_on_max_move = "draw"` makes that position the move-limit draw;
    // `"win"` lets the mate stand. Unlimited, it is a plain mate.
    let horizon = config::MAX_MOVES_TO_DRAW;
    let ply = if horizon == 0 { 100 } else { horizon as u32 };
    let mut server = start();
    server.position(&position_at_ply(ply, true, MATE_RANK_C, "G"));
    let out = server.search_limited(Limit::Depth(2));
    server.finish();

    if horizon == 0 || config::MATE_ON_MAX_MOVE == "win" {
        assert!(
            out.lines().any(|l| l.contains("score mate")),
            "a mate on the last move must stand in:\n{out}"
        );
        assert_eq!(
            bestmove_lines(&out)[0],
            "G*8a",
            "the search plays the mating drop in:\n{out}"
        );
    } else {
        assert!(
            !out.lines().any(|l| l.contains("score mate")),
            "mate_on_max_move = \"draw\" must suppress the mate in:\n{out}"
        );
        assert!(
            out.lines().any(|l| l.contains("score cp")),
            "the root must report a draw-adjudicated cp score in:\n{out}"
        );
    }
}
