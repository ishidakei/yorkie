//! The hand-over between a search's coordinator and its helpers, driven hard:
//! many short searches in a row at the build's own worker count, each started
//! and ended within a few milliseconds, so that the end often lands before a
//! helper has picked its job up, while it is searching, or just as it hands
//! its result back.
//!
//! Each search is a game the test server in this process (`common::server`)
//! offers on a long clock and ends a few milliseconds after it starts; the
//! client stops its search and joins its helpers before it reads the next
//! offer, which it then agrees to.
//!
//! A helper waits for its job, and the coordinator for each helper's result,
//! on the slot's state word alone. A wake-up lost in either direction would
//! leave one of them asleep for good: a client that never agrees to the next
//! game, which the server's wait for a line turns into a failure.
//!
//! It needs a build of more than one worker, and skips (recording that it did)
//! in a build of one.

mod common;
#[path = "../../yorkie-search/tests/workers/mod.rs"]
mod workers;

use common::server::{TestServer, clocks};
use common::{bestmove_lines, serial_session, stage_configured_eval_dir};
use workers::build_runs;
use yorkie_state::{Color, Position};
use yorkie_usi::game::{Terms, write_summary};

/// How many searches the session runs.
const ROUNDS: u64 = 200;

/// Offer game `id` from the initial position on a ten-minute clock, start it,
/// and end it after `after`: the client is mid-search, or about to be.
fn search_briefly(server: &mut TestServer, id: u64, after: std::time::Duration) {
    let clock = clocks(600_000, 600_000, [0, 0], 0);
    let max_moves = match yorkie_protocol::config::MAX_MOVES_TO_DRAW {
        0 => None,
        n => Some(n as u64),
    };
    let terms = Terms {
        id,
        client: Color::Black,
        clocks: Some(&clock),
        limit: None,
        max_moves,
        report: false,
    };
    let mut summary = Vec::new();
    write_summary(&mut summary, &terms, &Position::startpos(), &[]);
    let summary = String::from_utf8(summary).expect("a summary is text");
    server.send(summary.trim_end());
    assert_eq!(
        server.protocol_line(),
        format!("AGREE usi-{id}"),
        "the client agrees to game {id} of {ROUNDS}, which it reads once the \
         search before it has ended"
    );
    server.send(&format!("START:usi-{id}"));
    std::thread::sleep(after);
    server.send("#CHUDAN");
}

#[cfg_attr(miri, ignore)]
#[test]
fn many_short_searches_each_end_at_the_builds_worker_count() {
    let _session = serial_session();
    if !build_runs(2)
        || !common::in_own_process("many_short_searches_each_end_at_the_builds_worker_count")
    {
        return;
    }
    stage_configured_eval_dir();
    let mut server = TestServer::start_default();
    for round in 1..=ROUNDS {
        // From at once to a few milliseconds in: before the helpers have
        // their jobs, while they search, and as they finish.
        let after = std::time::Duration::from_micros((round * 37) % 4000);
        // The server's own games count from 1; these are numbered past any it
        // will offer.
        search_briefly(&mut server, 1_000_000 + round, after);
    }
    // The last search ended too: the client plays a game after it.
    server.position("startpos");
    let transcript = server.search(None, Some(&clocks(1000, 1000, [0, 0], 0)));
    let replies = bestmove_lines(&transcript);
    assert_eq!(replies.len(), 1, "{transcript}");
    assert_ne!(
        replies[0], "resign",
        "the opening position always has a move to play"
    );
    server.finish();
}
