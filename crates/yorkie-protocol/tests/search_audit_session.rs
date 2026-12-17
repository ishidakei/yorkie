//! Sessions that probe inputs known to break other engines of the same
//! lineage, kept as tests that pin what this engine does with them today.
//!
//! Each test plays the engine's CSA client from the test server in this
//! process (`common::server`), against the synthetic all-zero network, so the
//! sessions are hermetic. Each test name says whether the pinned behaviour is
//! the right one.
//!
//! - A depth-1 search at the start of a game, and depth-1 searches of the
//!   default bench positions: an engine that reads the move to think about next
//!   from a table entry that holds no move can hand that missing move to its
//!   legality check. This engine answers each with a legal move (the server
//!   plays every move it is sent, and an illegal one fails the test).
//!
//! Gated on `verbose2`, the feature that lets a game bound its search by depth.

#![cfg(feature = "verbose2")]

mod common;

use common::server::{Limit, TestServer};
use common::{bestmove_lines, stage_configured_eval_dir};

/// A new game's first depth-1 search answers with a move. Right.
#[cfg_attr(miri, ignore)]
#[test]
fn a_fresh_depth_one_search_plays_a_legal_move() {
    if !common::in_own_process("a_fresh_depth_one_search_plays_a_legal_move") {
        return;
    }
    let _session = common::serial_session();
    stage_configured_eval_dir();
    let mut server = TestServer::start_default();
    server.position("startpos");
    let out = server.search_limited(Limit::Depth(1));
    server.finish();
    let bestmoves = bestmove_lines(&out);
    assert_eq!(bestmoves.len(), 1, "{out}");
    assert!(
        !matches!(bestmoves[0], "resign" | "win"),
        "the start position is searched and a move played: {out}"
    );
}

/// Depth-1 searches of the default bench positions, each in a game of its
/// own on one thread, each answer with a move or a resignation. Right.
#[cfg_attr(miri, ignore)]
#[test]
fn depth_one_searches_of_the_default_bench_positions_complete() {
    if !common::in_own_process("depth_one_searches_of_the_default_bench_positions_complete") {
        return;
    }
    let _session = common::serial_session();
    stage_configured_eval_dir();
    let mut server = TestServer::start_default();
    for sfen in yorkie_usi::bench::DEFAULT_POSITIONS {
        let sfen = std::str::from_utf8(sfen).expect("ASCII");
        server.position(&format!("sfen {sfen}"));
        let out = server.search_limited(Limit::Depth(1));
        assert_eq!(bestmove_lines(&out).len(), 1, "{sfen}: {out}");
    }
    server.finish();
}
