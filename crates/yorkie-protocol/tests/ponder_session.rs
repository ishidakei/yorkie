//! Session tests for thinking ahead: once the engine has played a clocked move,
//! it searches the position its own move reached until the server relays the
//! opponent's move or ends the game, and that search never sends a move.
//!
//! Each test plays games against the test server in this process
//! (`common::server`) on a synthetic all-zero network, so they are hermetic.
//! The search is watched through the two notes a `verbose1` build logs when one
//! starts and ends, and the moves through the lines the client logs as sent.
//!
//! Whether the engine thinks ahead at all is a compile-time constant, so each
//! test asserts what the value this build carries implies: with it off the
//! assertion is that nothing starts, which is the guarantee a measurement run
//! relies on.
//!
//! Gated on `verbose1` for the notes; the games under a search limit need
//! `verbose2` as well.

#![cfg(feature = "verbose1")]

mod common;

use std::time::{Duration, Instant};

use common::server::{TestServer, clocks, usi_text};
use common::{bestmove_lines, legal, parse, stage_configured_eval_dir};
use yorkie_protocol::config;
use yorkie_usi::clock::Clocks;
mod text_str;

use text_str::parse_usi_move;

const STARTPOS: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";

/// Black to move with a mate-in-1: `G*8a` mates the White king on 9a. After
/// that move the position has no legal reply at all.
const MATE_IN_1_BLACK: &str = "k8/9/G1N6/9/9/9/9/9/8K b G2r2b2g4s3n4l18p 1";

/// Black to move, forced mated-in-2 by White: Black's only legal move is the 5e
/// pawn push, and White then drops `g*8i` for mate. The position the engine's
/// move reaches is therefore a mate the search proves and then stops on.
const MATED_IN_2_BLACK: &str = "8k/9/9/9/4P4/9/g1n6/9/K8 b 2r2b3g4s3n4l17p 1";

/// Black to move and checkmated: no legal move, so the reply is a resignation.
const MATED_BLACK: &str = "4K4/3ggg3/4k4/9/9/9/9/9/9 b 2r2bg4s4n4l18p 1";

/// A CSA-27-point-declarable position for the side to move, whose reply is a
/// declaration of the win.
const DECLARABLE_SFEN: &str = "+R+R+B+B5/3GKG3/2SGSGSS1/9/9/9/9/9/4k4 b 2P4n4l16p 1";

/// A game clock small enough that the move comes promptly: the budget is
/// clamped to what is left after the network delay, which is the floor.
fn game_clock() -> Clocks {
    clocks(1000, 1000, [0, 0], 0)
}

const PONDER_START: &str = "info string ponder start";
const PONDER_STOP: &str = "info string ponder stop";

/// Stage the synthetic network and start a client on it, in a process that
/// runs the test named `test` alone; `None` where this call has run it in one
/// ([`common::in_own_process`]).
fn start(test: &str) -> Option<TestServer> {
    if !common::in_own_process(test) {
        return None;
    }
    stage_configured_eval_dir();
    Some(TestServer::start_default())
}

/// How many times the client has logged `note`.
fn logged(server: &TestServer, note: &str) -> usize {
    server.notices().iter().filter(|n| *n == note).count()
}

/// Whether the client logs `note` for the `n`th time within `ms`.
fn logged_within(server: &TestServer, ms: u64, note: &str, n: usize) -> bool {
    let deadline = Instant::now() + Duration::from_millis(ms);
    loop {
        if logged(server, note) >= n {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The moves (and resignations and declarations) the client has sent, as it
/// logged them.
fn sent_moves(server: &TestServer) -> Vec<String> {
    server
        .log()
        .lines()
        .filter_map(|l| l.split_once(" > ").map(|(_, sent)| sent))
        .filter(|sent| sent.starts_with(['+', '-', '%']))
        .map(str::to_owned)
        .collect()
}

/// Assert the client has sent exactly `n` moves, letting a move that was going
/// to come do so.
fn assert_sent_moves(server: &TestServer, n: usize, why: &str) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while sent_moves(server).len() < n && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(sent_moves(server).len(), n, "{why}:\n{}", server.log());
}

/// The one move in a transcript.
fn only_move(transcript: &str) -> String {
    let moves = bestmove_lines(transcript);
    assert_eq!(moves.len(), 1, "one move per search:\n{transcript}");
    moves[0].to_owned()
}

/// Whether the `n`th search after a reply announced itself, waiting long enough
/// for one that was going to start to have done so.
fn started_thinking_ahead(server: &TestServer, n: usize) -> bool {
    logged_within(server, 2_000, PONDER_START, n)
}

/// Assert the engine is thinking ahead for the `n`th time, in a build that does
/// that at all.
fn assert_thinking_ahead(server: &TestServer, n: usize) {
    assert_eq!(
        started_thinking_ahead(server, n),
        config::PONDER,
        "a build with ponder = {} must {}start a search after its move:\n{}",
        config::PONDER,
        if config::PONDER { "" } else { "not " },
        server.log()
    );
}

/// Assert no search was started after the move, whatever this build's setting.
fn assert_no_search_after_the_move(server: &TestServer, why: &str) {
    assert!(
        !started_thinking_ahead(server, 1),
        "nothing may be searched after {why}:\n{}",
        server.log()
    );
}

// 1. A clocked move: the engine keeps searching, and the opponent's move ends
//    that search and is answered with exactly one more move.

#[cfg_attr(miri, ignore)]
#[test]
fn a_clocked_move_is_followed_by_a_search_the_opponents_move_ends() {
    let _session = common::serial_session();
    let Some(mut server) = start("a_clocked_move_is_followed_by_a_search_the_opponents_move_ends")
    else {
        return;
    };
    server.position("startpos");
    let first = only_move(&server.search_and_keep(None, Some(&game_clock())));
    assert_thinking_ahead(&server, 1);
    assert_sent_moves(&server, 1, "the search after a move never sends one");

    let mut pos = parse(STARTPOS);
    pos.do_move(parse_usi_move(&first, &pos).expect("a USI move"));
    let reply = legal(&pos)[0];
    pos.do_move(reply);
    let second = only_move(&server.reply(&usi_text(reply), 0, 0));
    if config::PONDER {
        assert!(
            logged_within(&server, 30_000, PONDER_STOP, 1),
            "the opponent's move must end the search:\n{}",
            server.log()
        );
    }
    assert_sent_moves(&server, 2, "one move per turn, and none from anything else");
    let mv = parse_usi_move(&second, &pos)
        .unwrap_or_else(|_| panic!("{second:?} is not a well-formed USI move"));
    assert!(legal(&pos).contains(&mv), "{second:?} is not legal");
    server.finish();
}

// 2. A search bounded by something other than the clock is an analysis, and
//    nothing follows it — which is what keeps a measurement run's output the
//    same whatever this setting says.

#[cfg(feature = "verbose2")]
#[cfg_attr(miri, ignore)]
#[test]
fn a_fixed_depth_or_node_search_is_not_followed_by_a_search() {
    use common::server::Limit;
    let _session = common::serial_session();
    let Some(mut server) = start("a_fixed_depth_or_node_search_is_not_followed_by_a_search") else {
        return;
    };
    server.position("startpos");
    only_move(&server.search_and_keep(Some(Limit::Depth(2)), None));
    assert_no_search_after_the_move(&server, "a depth-limited search");
    server.end_game();

    server.position("startpos");
    only_move(&server.search_and_keep(Some(Limit::Nodes(500)), None));
    assert_no_search_after_the_move(&server, "a node-limited search");
    assert_sent_moves(&server, 2, "one move per game");
    server.finish();
}

// 3. A search that ends by itself — here by proving the mate its own move walked
//    into — says so and sends nothing.
//
//    A build whose `ResignValue` is reachable resigns this position instead of
//    playing into the mate, and then there is nothing to search past at all.

#[cfg_attr(miri, ignore)]
#[test]
fn a_search_that_proves_a_mate_ends_by_itself_and_sends_nothing() {
    let _session = common::serial_session();
    let Some(mut server) = start("a_search_that_proves_a_mate_ends_by_itself_and_sends_nothing")
    else {
        return;
    };
    server.position(&format!("sfen {MATED_IN_2_BLACK}"));
    let played = only_move(&server.search_and_keep(None, Some(&game_clock())));
    if config::RESIGN_VALUE < 99_999 {
        assert_eq!(
            played, "resign",
            "a reachable ResignValue resigns a lost position"
        );
        assert_no_search_after_the_move(&server, "a resignation");
        server.finish();
        return;
    }
    assert_eq!(played, "5e5d", "the only legal move is 5e5d");
    assert_thinking_ahead(&server, 1);
    if config::PONDER {
        assert!(
            logged_within(&server, 30_000, PONDER_STOP, 1),
            "a proved mate ends the search with nothing from the server:\n{}",
            server.log()
        );
    }
    assert_sent_moves(
        &server,
        1,
        "a search that ends by itself still sends nothing",
    );
    server.finish();
}

// 4. The end of the game ends it, and so does the end of the session: the
//    client's thread joins, which is what `finish` waits for — a search left
//    running would hang there rather than fail.

#[cfg_attr(miri, ignore)]
#[test]
fn the_end_of_the_game_ends_the_search_after_a_move() {
    let _session = common::serial_session();
    let Some(mut server) = start("the_end_of_the_game_ends_the_search_after_a_move") else {
        return;
    };
    server.position("startpos");
    only_move(&server.search_and_keep(None, Some(&game_clock())));
    assert_thinking_ahead(&server, 1);

    server.end_game();
    if config::PONDER {
        assert!(
            logged_within(&server, 30_000, PONDER_STOP, 1),
            "the end of the game must end the search:\n{}",
            server.log()
        );
    }
    assert_sent_moves(&server, 1, "the end of the game sends nothing");
    server.finish();
}

#[cfg_attr(miri, ignore)]
#[test]
fn the_end_of_the_session_ends_the_search_after_a_move() {
    let _session = common::serial_session();
    let Some(mut server) = start("the_end_of_the_session_ends_the_search_after_a_move") else {
        return;
    };
    server.position("startpos");
    only_move(&server.search_and_keep(None, Some(&game_clock())));
    assert_thinking_ahead(&server, 1);
    server.finish();
}

// 5. Nothing is searched past a move that ends the game, nor past a move that
//    leaves the opponent without one.

#[cfg_attr(miri, ignore)]
#[test]
fn a_resigned_position_is_not_searched_past() {
    let _session = common::serial_session();
    let Some(mut server) = start("a_resigned_position_is_not_searched_past") else {
        return;
    };
    server.position(&format!("sfen {MATED_BLACK}"));
    assert_eq!(
        only_move(&server.search_and_keep(None, Some(&game_clock()))),
        "resign"
    );
    assert_no_search_after_the_move(&server, "a resignation");
    server.finish();
}

#[cfg_attr(miri, ignore)]
#[test]
fn a_declared_win_is_not_searched_past() {
    let _session = common::serial_session();
    assert_eq!(
        config::ENTERING_KING_RULE,
        "CSARule27",
        "this fixture is 27-point declarable; another configured rule needs \
         another fixture"
    );
    let Some(mut server) = start("a_declared_win_is_not_searched_past") else {
        return;
    };
    server.position(&format!("sfen {DECLARABLE_SFEN}"));
    assert_eq!(
        only_move(&server.search_and_keep(None, Some(&game_clock()))),
        "win"
    );
    assert_no_search_after_the_move(&server, "a declared win");
    server.finish();
}

#[cfg_attr(miri, ignore)]
#[test]
fn a_mating_move_is_not_searched_past() {
    let _session = common::serial_session();
    let Some(mut server) = start("a_mating_move_is_not_searched_past") else {
        return;
    };
    server.position(&format!("sfen {MATE_IN_1_BLACK}"));
    let played = only_move(&server.search_and_keep(None, Some(&game_clock())));

    let mut pos = parse(MATE_IN_1_BLACK);
    let mv = parse_usi_move(&played, &pos).expect("the move is a USI move");
    pos.do_move(mv);
    assert!(
        legal(&pos).is_empty(),
        "this fixture is mate in 1, and {played} must deliver it"
    );
    assert_no_search_after_the_move(&server, "a move that leaves no legal reply");
    server.finish();
}

// 6. How wide the search after a move reads its root is that search's own
//    setting: once a new game has ended it and cleared what it left behind, a
//    node-limited search answers exactly as one in a game that followed no
//    search past a move, which is the single-line search every move runs.
//    (A process runs one client, so both games are played in its session; the
//    first is the session's first game.)

#[cfg(feature = "verbose2")]
#[cfg_attr(miri, ignore)]
#[test]
fn a_search_after_thinking_ahead_answers_as_one_in_a_fresh_game() {
    use common::server::Limit;
    const POSITION: &str = "startpos moves 7g7f";
    const NODES: Limit = Limit::Nodes(3000);
    if !common::evaluation_is_noise_free() {
        eprintln!("{}", common::NOISY_EVALUATION);
        return;
    }
    let _session = common::serial_session();
    let Some(mut server) = start("a_search_after_thinking_ahead_answers_as_one_in_a_fresh_game")
    else {
        return;
    };
    server.position(POSITION);
    let expected = only_move(&server.search_limited(NODES));
    assert_no_search_after_the_move(&server, "a node-limited search");

    server.position("startpos");
    only_move(&server.search_and_keep(None, Some(&game_clock())));
    assert_thinking_ahead(&server, 1);
    server.position(POSITION);
    let transcript = server.search_limited(NODES);
    assert_eq!(
        only_move(&transcript),
        expected,
        "the search answers as it does in a fresh game:\n{transcript}"
    );
    server.finish();
}
