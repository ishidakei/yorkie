//! The hand-over between a search's coordinator and its helpers, driven hard:
//! many short searches in a row at the build's own worker count, each started
//! and stopped within a few milliseconds, so that a stop often lands before a
//! helper has picked its job up, while it is searching, or just as it hands
//! its result back.
//!
//! A helper waits for its job, and the coordinator for each helper's result,
//! on the slot's state word alone. A wake-up lost in either direction would
//! leave one of them asleep for good: a search that never replies, which the
//! deadline below turns into a failure naming the round.
//!
//! It needs a build of more than one worker, and skips (recording that it did)
//! in a build of one.

// A USI session: the CSA client does not compile one.
#![cfg(not(feature = "csa"))]

mod common;
#[path = "../../yorkie-search/tests/workers/mod.rs"]
mod workers;

use common::{StreamHarness, bestmove_lines, serial_session, stage_configured_eval_dir};
use workers::build_runs;

/// How many searches the session runs.
const ROUNDS: usize = 200;

/// How long one search may take to reply. A search here is stopped within a
/// few milliseconds of starting; this bounds a hang, not the engine's speed.
const REPLY_DEADLINE_MS: u64 = 30_000;

#[cfg_attr(miri, ignore)]
#[test]
fn many_short_searches_each_reply_once_at_the_builds_worker_count() {
    let _session = serial_session();
    if !build_runs(2) {
        return;
    }
    stage_configured_eval_dir();
    let h = StreamHarness::start();
    h.send("usi");
    h.send("isready");
    assert!(
        h.wait_until(REPLY_DEADLINE_MS, |o| o.contains("readyok")),
        "the network loads and the engine answers readyok"
    );
    h.send("usinewgame");
    for round in 1..=ROUNDS {
        h.send("position startpos");
        h.send("go btime 600000 wtime 600000 byoyomi 0");
        // From at once to a few milliseconds in: before the helpers have
        // their jobs, while they search, and as they finish.
        std::thread::sleep(std::time::Duration::from_micros((round as u64 * 37) % 4000));
        h.send("stop");
        assert!(
            h.wait_until(REPLY_DEADLINE_MS, |o| bestmove_lines(o).len() == round),
            "search {round} of {ROUNDS} replies once:\n{}",
            h.output()
                .lines()
                .rev()
                .take(20)
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
    let out = h.quit_join();
    let replies = bestmove_lines(&out);
    assert_eq!(replies.len(), ROUNDS, "no search replies twice");
    assert!(
        replies.iter().all(|l| !l.contains("resign")),
        "the opening position always has a move to play"
    );
}
