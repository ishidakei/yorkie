//! Session tests for what thinking ahead does to the clock: the time the
//! search after the engine's move spent on the move the opponent then played is
//! counted, in `ponder_credit` percent, as already elapsed by the engine's next
//! move, which then comes sooner.
//!
//! The games are played against the test server in this process
//! (`common::server`), on a synthetic all-zero network.
//!
//! The fixture forces both moves around that search. Black, the engine, has one
//! legal move, and after it White has one move in the search's root list — a
//! rook capture that promotes — so that move takes all of the search's effort,
//! while its non-promoting twin is legal but never searched at all.
//!
//! The clock is chosen so the two outcomes cannot overlap. With 3000 ms left
//! to each side and a 1000 ms increment, an uncredited search spends its
//! minimum think time, 1880 ms (2000 ms less the 120 ms network delay), and its
//! whole budget is the same 1880 ms. A credit larger than the 1000 ms between
//! that budget and the first wall second's 880 ms ends the search at its first
//! check after one iteration, and the move goes out at 880 ms. The credited
//! move is asserted to come within three quarters of the uncredited one's
//! floor, 1410 ms: 530 ms above where it lands, and 470 ms below the earliest
//! an uncredited move can come.
//!
//! Whether the engine thinks ahead, and how much of that time it credits, are
//! compile-time constants, so each test asserts what the values this build
//! carries imply. With either off, the assertion is that every move comes no
//! sooner than the floor.
//!
//! Gated on `verbose1` for the two notes a search after a move logs when it
//! starts and stops.

#![cfg(feature = "verbose1")]

mod common;

use std::time::{Duration, Instant};

use common::server::{TestServer, clocks};
use common::{bestmove_lines, legal, parse, stage_configured_eval_dir};
use yorkie_protocol::config;
use yorkie_usi::clock::Clocks;
mod text_str;

use text_str::parse_usi_move;

/// Black to move and in check from the silver on 2d, whose only legal move is
/// to take it with the king: every other square is covered or blocked, no other
/// black piece reaches 2d, and a check from an adjacent piece cannot be blocked,
/// by a drop from Black's hand either.
/// The king stepping off file 1 opens the lance on 1d onto the White king on
/// 1a, and White's only answer is the rook on 1h taking the lance, promoting or
/// not. Both sides keep a camp of pieces that touch none of this, so the search
/// after the engine's move has a real game to read.
const FORCED: &str = "lnsg2gpk/1b4s2/pppp3PK/7sL/9/9/PPPP5/1B6r/LNSG5 b RG2NL8P 1";
const ENGINE_MOVE: &str = "1c2d";
/// The reply the search after the engine's move searches: its only root move.
const SEARCHED_REPLY: &str = "1h1d+";
/// The same capture without promoting: legal, but not a move the root list
/// carries, so nothing is ever searched below it.
const UNSEARCHED_REPLY: &str = "1h1d";

/// 3000 ms left to each side, and a 1000 ms increment.
fn clock() -> Clocks {
    clocks(3000, 3000, [1000, 1000], 0)
}
/// What each move is charged, so that with the increment each side has the
/// same 3000 ms again at its next move.
const CHARGE_MS: u64 = 1000;
/// The earliest an uncredited move under [`clock`] can come, in ms.
const FLOOR_MS: u128 = 1880;
/// The latest a credited move under [`clock`] may come, in ms: three quarters
/// of [`FLOOR_MS`].
const CREDITED_BOUND_MS: u128 = FLOOR_MS * 3 / 4;
/// How long the search after the engine's move is left to run, in real time.
/// At the effort a single root move takes, that is well over the 1000 ms
/// credit the early move needs.
const PONDER_MS: u64 = 3000;

const PONDER_START: &str = "info string ponder start";
const PONDER_STOP: &str = "info string ponder stop";

/// Whether this build credits a searched reply with enough to answer at the
/// first wall second: it thinks ahead, and credits at least half of that time.
fn credits() -> bool {
    config::PONDER && config::PONDER_CREDIT >= 50
}

/// Whether this build's settings are the ones the bounds are computed from: the
/// time settings above, no depth or node ceiling that would end a clocked
/// search before the clock does, and a root list that leaves the unsearched
/// reply out.
fn bounds_apply() -> bool {
    // Only a `verbose2` build has either ceiling.
    #[cfg(feature = "verbose2")]
    let (depth_limit, nodes_limit) = (config::DEPTH_LIMIT, config::NODES_LIMIT);
    #[cfg(not(feature = "verbose2"))]
    let (depth_limit, nodes_limit) = (0, 0);
    let settings = (
        config::NETWORK_DELAY,
        config::NETWORK_DELAY2,
        config::MINIMUM_THINKING_TIME,
        config::SLOW_MOVER,
        config::ROUND_UP_TO_FULL_SECOND,
        depth_limit,
        nodes_limit,
        config::GENERATE_ALL_LEGAL_MOVES,
    );
    if settings == (120, 1120, 2000, 100, true, 0, 0, false) {
        return true;
    }
    eprintln!("skipped: the bounds here assume other time, limit or move-generation settings");
    false
}

/// The fixture is what the module comment says it is.
fn check_fixture() {
    let mut pos = parse(FORCED);
    let mv = parse_usi_move(ENGINE_MOVE, &pos).expect("well-formed");
    assert_eq!(legal(&pos), vec![mv], "the engine has one legal move");
    pos.do_move(mv);
    let legal_replies = legal(&pos);
    assert_eq!(legal_replies.len(), 2, "the opponent has two answers");
    for reply in [SEARCHED_REPLY, UNSEARCHED_REPLY] {
        let mv = parse_usi_move(reply, &pos).expect("well-formed");
        assert!(legal_replies.contains(&mv), "{reply} is one of them");
    }
}

fn logged(server: &TestServer, note: &str) -> bool {
    server.notices().iter().any(|n| n == note)
}

/// Start a client, offer it a game on the fixture, take the engine's forced
/// move and let the search after it run for [`PONDER_MS`] if this build starts
/// one; the game is left open. `None` when the bounds do not apply to this
/// build, and where this call has run the test named `test` in a process of
/// its own ([`common::in_own_process`]).
fn play_the_forced_move_and_think_ahead(test: &str) -> Option<TestServer> {
    check_fixture();
    if !bounds_apply() || !common::in_own_process(test) {
        return None;
    }
    stage_configured_eval_dir();
    let mut server = TestServer::start_default();
    server.position(&format!("sfen {FORCED}"));
    let transcript = server.search_and_keep(None, Some(&clock()));
    assert_eq!(bestmove_lines(&transcript), [ENGINE_MOVE], "{transcript}");
    if config::PONDER {
        let deadline = Instant::now() + Duration::from_secs(2);
        while !logged(&server, PONDER_START) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            logged(&server, PONDER_START),
            "a build with ponder = true searches after its move:\n{}",
            server.log()
        );
        std::thread::sleep(Duration::from_millis(PONDER_MS));
        assert!(
            !logged(&server, PONDER_STOP),
            "the search after the move must still be running when the reply \
             comes, or it ran for less than the time the bounds assume:\n{}",
            server.log()
        );
    }
    Some(server)
}

/// How long `next` took to bring the engine's next move, which it must return
/// as a transcript.
fn time_the_next_move(
    server: &mut TestServer,
    next: impl FnOnce(&mut TestServer) -> String,
) -> u128 {
    let sent = Instant::now();
    let transcript = next(server);
    let elapsed = sent.elapsed().as_millis();
    assert_eq!(
        bestmove_lines(&transcript).len(),
        1,
        "the engine must move again:\n{transcript}"
    );
    elapsed
}

/// In the game left open, the engine's move and `reply` are relayed, each
/// charged [`CHARGE_MS`].
fn relay(reply: &'static str) -> impl FnOnce(&mut TestServer) -> String {
    move |server| server.reply(reply, CHARGE_MS, CHARGE_MS)
}

fn assert_uncredited(elapsed: u128, why: &str, server: TestServer) {
    let log = server.log();
    server.finish();
    assert!(
        elapsed >= FLOOR_MS,
        "{why}: the move took {elapsed} ms, below the {FLOOR_MS} ms an \
         uncredited search spends:\n{log}"
    );
}

// 1. The reply the search after the engine's move searched: credited, so the
//    engine moves well before the uncredited floor.

#[cfg_attr(miri, ignore)]
#[test]
fn the_searched_reply_is_answered_sooner() {
    let _session = common::serial_session();
    let Some(mut server) =
        play_the_forced_move_and_think_ahead("the_searched_reply_is_answered_sooner")
    else {
        return;
    };
    let elapsed = time_the_next_move(&mut server, relay(SEARCHED_REPLY));
    if !credits() {
        if config::PONDER && config::PONDER_CREDIT > 0 {
            eprintln!(
                "skipped: ponder_credit = {} is too small a share for the bound here",
                config::PONDER_CREDIT
            );
            server.finish();
            return;
        }
        assert_uncredited(elapsed, "nothing is credited in this build", server);
        return;
    }
    let log = server.log();
    server.finish();
    assert!(
        log.contains(PONDER_STOP),
        "the opponent's move ends the search:\n{log}"
    );
    assert!(
        elapsed < CREDITED_BOUND_MS,
        "a credited move must come within {CREDITED_BOUND_MS} ms, and took \
         {elapsed} ms:\n{log}"
    );
}

// 2. A reply the search never reached earns no credit: the engine moves as
//    though it had not thought ahead at all.

#[cfg_attr(miri, ignore)]
#[test]
fn a_reply_the_search_never_reached_is_not_credited() {
    let _session = common::serial_session();
    let Some(mut server) =
        play_the_forced_move_and_think_ahead("a_reply_the_search_never_reached_is_not_credited")
    else {
        return;
    };
    let elapsed = time_the_next_move(&mut server, relay(UNSEARCHED_REPLY));
    assert_uncredited(elapsed, "a reply with no effort below it", server);
}

// 3. A new game in between: the same position, reached again, is the new
//    game's and owes nothing to the last game's search.

#[cfg_attr(miri, ignore)]
#[test]
fn a_new_game_in_between_gets_no_credit() {
    let _session = common::serial_session();
    let Some(mut server) =
        play_the_forced_move_and_think_ahead("a_new_game_in_between_gets_no_credit")
    else {
        return;
    };
    server.position(&format!(
        "sfen {FORCED} moves {ENGINE_MOVE} {SEARCHED_REPLY}"
    ));
    let elapsed = time_the_next_move(&mut server, |server| server.search(None, Some(&clock())));
    assert_uncredited(elapsed, "the position offered as a new game", server);
}
