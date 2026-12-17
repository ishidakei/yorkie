//! Rated games as the engine plays them, and what a build without search
//! limits does with a game that asks for one.
//!
//! The clocked games run in every build: a game is played move after move
//! against the test server in this process (`common::server`), on a synthetic
//! all-zero network, under each kind of clock a rated game uses — sudden
//! death, an increment, and byoyomi — and every move is legal and comes before
//! the clock of the side to move runs out, give or take the search's clock
//! checkpoints. A move's time is what the client's
//! log stamps between the line that put it to move and the move it sent, and
//! the server charges that, so the clocks run down as in a real game.
//!
//! The module gated below compiles only without `verbose2`, whose absence it
//! pins: a game under a search limit is refused.

mod common;

use std::time::{Duration, Instant};

use common::server::{TestServer, clocks, usi_text};
use common::{bestmove_lines, legal, stage_configured_eval_dir};
use yorkie_state::Position;
use yorkie_usi::clock::Clocks;
mod text_str;

use text_str::parse_usi_move;

/// How many moves of each game the engine plays.
const MOVES: usize = 3;

/// How far past its clock a move may come. The search reads the clock only at
/// checkpoints some hundreds of nodes apart, and in an unoptimised test build,
/// on a machine running other tests beside this one, one checkpoint can be
/// seconds of compute. A search that ignored the clock would not end at all.
const CHECKPOINT_SLACK_MS: u64 = 5000;

/// Milliseconds since midnight of a log line's `2026-12-17T07:54:07.860Z`
/// stamp.
fn stamp_ms(line: &str) -> u64 {
    let time = &line[11..23];
    let field =
        |at: usize, len: usize| -> u64 { time[at..at + len].parse().expect("a time stamp") };
    ((field(0, 2) * 60 + field(3, 2)) * 60 + field(6, 2)) * 1000 + field(9, 3)
}

/// How long each of the engine's moves took on its own clock, as its log
/// stamps them: from the line that put it to move (the start of the game, or
/// the opponent's move) to the move it sent. The engine plays Black.
fn think_times(log: &str) -> Vec<u64> {
    let mut times = Vec::new();
    let mut to_move = None;
    for line in log.lines() {
        let Some((_, rest)) = line.split_once(' ') else {
            continue;
        };
        if rest.starts_with("< START:") || rest.starts_with("< -") {
            to_move = Some(stamp_ms(line));
        } else if rest.starts_with("> +") {
            let from = to_move
                .take()
                .expect("the engine moved when it was to move");
            times.push((stamp_ms(line) + 86_400_000 - from) % 86_400_000);
        }
    }
    times
}

/// The time the `n`th move took, once the client has logged it.
fn think_time(server: &TestServer, n: usize) -> u64 {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(&ms) = think_times(&server.log()).get(n - 1) {
            return ms;
        }
        assert!(
            Instant::now() < deadline,
            "move {n} is logged:\n{}",
            server.log()
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Play [`MOVES`] moves of a game from the initial position under `start`, the
/// engine Black, the opponent answering each with its first legal move at no
/// cost to its clock; assert each move is legal and in time. `test` names the
/// test, which runs in a process of its own ([`common::in_own_process`]).
fn play_a_game(test: &str, start: Clocks) {
    let _session = common::serial_session();
    if !common::in_own_process(test) {
        return;
    }
    stage_configured_eval_dir();
    let mut server = TestServer::start_default();
    server.position("startpos");
    let mut pos = Position::startpos();
    let mut clock = start;
    let mut transcript = server.search_and_keep(None, Some(&clock));
    for n in 1..=MOVES {
        let elapsed = think_time(&server, n);
        let played = bestmove_lines(&transcript);
        assert_eq!(played.len(), 1, "one move per turn:\n{transcript}");
        assert!(
            !matches!(played[0], "resign" | "win"),
            "the engine plays on from an even game:\n{transcript}"
        );
        let available = clock.remaining[0] + clock.inc[0] + clock.byoyomi;
        assert!(
            elapsed < available + CHECKPOINT_SLACK_MS,
            "move {n} took {elapsed} ms of the {available} ms left to it:\n{}",
            server.log()
        );
        if n == MOVES {
            break;
        }
        // What the server leaves each side after the move it charges.
        let left = clock.remaining[0] + clock.inc[0];
        clock.remaining[0] = left.saturating_sub(elapsed);
        clock.remaining[1] += clock.inc[1];
        pos.do_move(parse_usi_move(played[0], &pos).expect("a USI move"));
        let reply = legal(&pos)[0];
        pos.do_move(reply);
        transcript = server.reply(&usi_text(reply), elapsed, 0);
    }
    server.finish();
}

#[cfg_attr(miri, ignore)]
#[test]
fn a_sudden_death_game_is_played_move_after_move_in_time() {
    play_a_game(
        "a_sudden_death_game_is_played_move_after_move_in_time",
        clocks(3000, 3000, [0, 0], 0),
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn an_increment_game_is_played_move_after_move_in_time() {
    play_a_game(
        "an_increment_game_is_played_move_after_move_in_time",
        clocks(2000, 2000, [1000, 1000], 0),
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn a_byoyomi_game_is_played_move_after_move_in_time() {
    play_a_game(
        "a_byoyomi_game_is_played_move_after_move_in_time",
        clocks(0, 0, [0, 0], 1000),
    );
}

/// Below `verbose2`: a search limit is not part of the build, and a game that
/// asks for one is refused rather than played as a clocked game.
#[cfg(not(feature = "verbose2"))]
mod below_verbose2 {
    use crate::common::server::{Answer, Limit, TestServer, clocks};
    use crate::common::{
        bestmove_lines, in_own_process, serial_session, stage_configured_eval_dir,
    };

    /// A client on the synthetic network, in a process that runs the test
    /// named `test` (of this module) alone; `None` where this call has run it
    /// in one.
    fn start(test: &str) -> Option<TestServer> {
        if !in_own_process(&format!("below_verbose2::{test}")) {
            return None;
        }
        stage_configured_eval_dir();
        Some(TestServer::start_default())
    }

    /// Silently dropping the limit would turn a depth-4 analysis into an
    /// unbounded, clock-less search.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_game_under_a_search_limit_is_refused() {
        let _session = serial_session();
        let Some(mut server) = start("a_game_under_a_search_limit_is_refused") else {
            return;
        };
        server.position("startpos");
        for limit in [Limit::Depth(4), Limit::Nodes(1000)] {
            assert_eq!(server.offer(Some(limit), None), Answer::Rejected);
        }
        server.finish();
    }

    /// A limit offered beside a clock is refused too: the game is not quietly
    /// played on the part of its terms this build understands.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_limit_beside_a_clock_refuses_the_whole_game() {
        let _session = serial_session();
        let Some(mut server) = start("a_limit_beside_a_clock_refuses_the_whole_game") else {
            return;
        };
        server.position("startpos");
        assert_eq!(
            server.offer(
                Some(Limit::Depth(4)),
                Some(&clocks(60000, 60000, [0, 0], 0))
            ),
            Answer::Rejected
        );
        server.finish();
    }

    /// A refusal is not a wedge: the very next clocked game is played.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_refused_game_leaves_the_session_usable() {
        let _session = serial_session();
        let Some(mut server) = start("a_refused_game_leaves_the_session_usable") else {
            return;
        };
        server.position("startpos");
        assert_eq!(server.offer(Some(Limit::Depth(4)), None), Answer::Rejected);
        let transcript = server.search(None, Some(&clocks(1000, 1000, [0, 0], 0)));
        assert_eq!(bestmove_lines(&transcript).len(), 1, "{transcript}");
        server.finish();
    }
}
