//! Session tests for the behaviour group: the compiled-in `DrawValueBlack` /
//! `DrawValueWhite` and `ResignValue`.
//!
//! The CSA client in this process plays each search as a game the test server
//! (`common::server`) offers under a depth limit, against a synthetic all-zero
//! network staged at the compiled-in `EvalDir`, so the tests are hermetic.
//!
//! The behaviour settings are compile-time constants, so each test asserts what
//! the value it was *built* with implies, branching on the constant, and stays
//! meaningful under either checked-in config.
//!
//! Gated on `verbose2`: a search limit is what a build without that feature
//! refuses, and the assertions read a search `info` line.

#![cfg(feature = "verbose2")]

mod common;
mod late_ply;

use common::server::{Limit, TestServer};
use common::{bestmove_lines, stage_configured_eval_dir};
use late_ply::position_at_ply;
use yorkie_protocol::config;

/// Black to move, forced mated-in-2 by White: the Black king on 9i is boxed in
/// (every escape covered by the White gold on 9g / knight on 7g), and Black's
/// only legal move is the 5e pawn push; White, holding every other piece of the
/// set, then drops `g*8i` for mate. A real search returns a decisive mated
/// score, so `ResignValue` can fire.
const MATED_IN_2_BLACK: &str = "8k/9/9/9/4P4/9/g1n6/9/K8 b 2r2b3g4s3n4l17p 1";

/// The `cp` value of the last `info ... score cp N ...` line in `text`, if any.
fn last_score_cp(text: &str) -> Option<i64> {
    let mut found = None;
    for line in text.lines() {
        if let Some(rest) = line.split(" score cp ").nth(1)
            && let Some(tok) = rest.split_whitespace().next()
            && let Ok(v) = tok.parse::<i64>()
        {
            found = Some(v);
        }
    }
    found
}

/// Whether every child of a ply-100 root adjudicates a draw in this build, which
/// is what collapses the reported root score to the draw contempt.
fn draw_horizon_reached_at_ply_100() -> bool {
    let h = config::MAX_MOVES_TO_DRAW;
    h != 0 && h < 100
}

/// Stage the synthetic network and start a client on it.
fn start() -> TestServer {
    stage_configured_eval_dir();
    TestServer::start_default()
}

// DrawValueBlack / DrawValueWhite.

#[cfg_attr(miri, ignore)]
#[test]
fn the_configured_draw_contempt_shows_up_in_the_root_side_score() {
    let _session = common::serial_session();
    // At ply 100 with the draw horizon behind us — a quiet position of two
    // kings and a gold, reached by moves — every child adjudicates a
    // draw, so the root reports the root side's draw contempt: `value * Pawn /
    // 100`. A quiet default (`-2` ⇒ `-1 cp`) reports a small non-positive cp; a
    // loud one (`500` ⇒ `450`) reports around `+500 cp`. The other colour's value
    // never enters, which is what pins the per-side wiring.
    if !draw_horizon_reached_at_ply_100() {
        eprintln!("skipped: this build's MaxMovesToDraw is not below the fixture's ply");
        return;
    }
    let mut server = start();

    for (black_to_move, own) in [
        (true, config::DRAW_VALUE_BLACK),
        (false, config::DRAW_VALUE_WHITE),
    ] {
        server.position(&position_at_ply(100, black_to_move, "9", "-"));
        let leg = server.search_limited(Limit::Depth(2));
        let cp = last_score_cp(&leg).expect("a cp score for an adjudicated-draw root");
        let want = own * 90 / 100;
        assert!(
            (cp - want).abs() <= 100,
            "root score {cp} must track the configured contempt {want} in:\n{leg}"
        );
    }
    server.finish();
}

// ResignValue.

#[cfg_attr(miri, ignore)]
#[test]
fn a_lost_position_is_resigned_exactly_when_the_configured_threshold_is_reachable() {
    let _session = common::serial_session();
    // A forced mated-in-2 for the side to move. With a reachable `ResignValue`
    // the search's decisive negative score drops below `-value cp`, so the reply
    // is `bestmove resign`; with the unreachable default it plays its one legal
    // move instead.
    let mut server = start();
    server.position(&format!("sfen {MATED_IN_2_BLACK}"));
    let out = server.search_limited(Limit::Depth(3));
    server.finish();
    let bm = bestmove_lines(&out)[0].to_string();

    if config::RESIGN_VALUE >= 99_999 {
        assert_ne!(
            bm, "resign",
            "an unreachable ResignValue must not resign a searchable position:\n{out}"
        );
        assert!(
            bm.starts_with("5e5d"),
            "the only legal move is 5e5d, got {bm} in:\n{out}"
        );
    } else {
        assert_eq!(
            bm,
            "resign",
            "ResignValue {} must resign a lost position:\n{out}",
            config::RESIGN_VALUE
        );
        // The final PV must precede `bestmove resign` (in the reference: the
        // PV-output condition includes `|| resign_by_value`), so the host can
        // see the score the resignation was decided on.
        let before_bestmove = out
            .split_once("bestmove")
            .map(|(head, _)| head)
            .unwrap_or(&out);
        assert!(
            before_bestmove
                .lines()
                .any(|l| l.starts_with("info ") && l.contains(" score ")),
            "resigning by value must print the deciding PV first:\n{out}"
        );
    }
}
