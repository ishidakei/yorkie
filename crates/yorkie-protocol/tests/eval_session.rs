//! Client sessions against a **synthetic** SFNN-1536 network.
//!
//! These are hermetic: they write an evaluation file this build accepts into a
//! directory of their own and play games in-process against the client on it,
//! so they run everywhere, not just where the real network is staged.
//! `eval_dir` cannot be pointed anywhere at run time, so what a test chooses is
//! the directory it resolves against — see [`common::stage_configured_eval_dir`].
//!
//! The synthetic network is all zeros, so every position evaluates to the same
//! constant and the chosen move is fully deterministic. That lets the tests
//! assert the client's move equals a direct [`QSearch::run_root`] call. The
//! comparison holds because the config compiles in a single worker; Lazy-SMP
//! with more is deliberately not reproducible move-for-move.
//!
//! Gated on `verbose2`: these games carry a depth limit, which a build without
//! that feature refuses, and the assertions on the search read the
//! `info depth …` lines, which only a `verbose2` build writes to its log.
//!
//! A process runs one client — the client's log takes one file for the rest
//! of the process — so each test runs in a process of its own
//! ([`common::in_own_process`]).

#![cfg(feature = "verbose2")]

mod common;

use common::server::{Limit, TestServer};
use common::{
    NOISY_EVALUATION, evaluation_is_noise_free, in_own_process, stage_configured_eval_dir,
};
use yorkie_eval::{Region, network_file};
use yorkie_protocol::config;
use yorkie_search::{QSearch, RootKind, RootOutcome};
mod text_str;

use text_str::{format_usi_move, parse_sfen, parse_usi_move};
use yorkie_state::{Move, Position};
use yorkie_storage::TranspositionTable;

/// The one transposition table, emptied — what a game the client plays and a
/// direct `run_root` each start from if their results are to be compared.
///
/// The table is a `static`, so the direct search below and the client's use
/// the very same one; a new game empties it, and so does this before each
/// direct search.
fn cleared_tt() {
    TranspositionTable::shared().clear();
}

/// Put the evaluation file at `path` in the region the engine reads it from,
/// and report the network there.
///
/// The region is a `static`, so this is the same one the client started
/// afterwards fills with the same file — which is what makes the two searches
/// comparable, exactly as the shared table above does. The type is the one the
/// client's own workers are compiled for, so the direct searches below run the
/// very same instantiation.
fn place_network(path: &std::path::Path) -> Region<0> {
    // SAFETY: the client has not started, and no other search is running in
    // this test executable, so nothing is reading the region.
    unsafe {
        if network_file::SHARED_MAPPING {
            network_file::map_shared(path)
        } else {
            network_file::load_into_region(0, path)
        }
    }
    .expect("the synthetic network opens");
    Region::new()
}

/// The USI-string form of a `run_root` outcome's bestmove (the synthetic
/// positions never hit the declaration-win exit, but the mapping is exhaustive).
fn bestmove_usi(outcome: &RootOutcome) -> String {
    match outcome.kind {
        RootKind::Resign => "resign".to_string(),
        RootKind::DeclarationWin => "win".to_string(),
        RootKind::Normal => format_usi_move(outcome.best_move),
    }
}

fn legal_moves(p: &Position) -> Vec<Move> {
    let mut moves = Vec::new();
    p.generate_legal_all(&mut moves);
    moves
}

fn bestmove_lines(out: &str) -> Vec<&str> {
    out.lines()
        .filter_map(|l| l.strip_prefix("bestmove "))
        .collect()
}

/// The client's move in a new game from `position` (the arguments of a USI
/// `position` command) under a depth-1 limit, and the transcript of it.
fn depth1(server: &mut TestServer, position: &str) -> (String, String) {
    server.position(position);
    let out = server.search_limited(Limit::Depth(1));
    let bestmoves = bestmove_lines(&out);
    assert_eq!(bestmoves.len(), 1, "expected one bestmove in:\n{out}");
    (bestmoves[0].to_string(), out)
}

#[cfg_attr(miri, ignore)]
#[test]
fn synthetic_network_session_matches_direct_search_choice() {
    let _session = common::serial_session();
    if !in_own_process("synthetic_network_session_matches_direct_search_choice") {
        return;
    }
    // The direct `run_root` below installs no game seed, so it is the plain
    // evaluation's choice; only a build whose games make the same one can be
    // compared against it.
    if !evaluation_is_noise_free() {
        eprintln!("{NOISY_EVALUATION}");
        return;
    }
    let path = stage_configured_eval_dir();

    // Independent, direct depth-1 root-search choice for the same network +
    // startpos, on the same table the client will use. The client started
    // below places the very same file in the very same region, so what it
    // evaluates with is what this reads.
    let startpos = parse_sfen(yorkie_state::STARTPOS_SFEN).expect("startpos SFEN");
    let expected_usi = {
        let net = place_network(&path);
        cleared_tt();
        let outcome = QSearch::new(net).run_root(&startpos, 1);
        bestmove_usi(&outcome)
    };

    let mut server = TestServer::start_default();
    let log = server.log();
    assert!(
        log.contains("engine ready") && !log.contains("eval load failed"),
        "the client must load the network:\n{log}"
    );

    let (bestmove, out) = depth1(&mut server, "startpos");
    // The search reported its depth-1 progress.
    assert!(
        out.lines().any(|l| l.starts_with("info depth 1 ")),
        "missing search info report in:\n{out}"
    );
    // The move equals the direct search choice, and is legal.
    assert_eq!(
        bestmove, expected_usi,
        "the client's move must equal yorkie-search's direct choice"
    );
    let parsed = parse_usi_move(&bestmove, &startpos).expect("well-formed USI");
    assert!(
        legal_moves(&startpos).contains(&parsed),
        "{bestmove} is not a legal startpos move"
    );
    server.finish();
}

#[cfg_attr(miri, ignore)]
#[test]
fn synthetic_network_reuse_reset_and_mate_resign() {
    let _session = common::serial_session();
    if !in_own_process("synthetic_network_reuse_reset_and_mate_resign") {
        return;
    }
    // Same reason as above, doubled: the session's second game is a new game,
    // which is exactly where the noise changes.
    if !evaluation_is_noise_free() {
        eprintln!("{NOISY_EVALUATION}");
        return;
    }
    let file = stage_configured_eval_dir();

    let mut post_7g7f = parse_sfen(yorkie_state::STARTPOS_SFEN).expect("startpos");
    let m = parse_usi_move("7g7f", &post_7g7f).expect("legal 7g7f");
    post_7g7f.do_move(m);
    let startpos = parse_sfen(yorkie_state::STARTPOS_SFEN).expect("startpos");

    // Independent depth-1 root-search choices, each from an empty table, as
    // each new game the client plays starts from one.
    let (expected_after_7g7f, expected_startpos) = {
        let net = place_network(&file);
        cleared_tt();
        let e1 = bestmove_usi(&QSearch::new(net).run_root(&post_7g7f, 1));
        cleared_tt();
        let e2 = bestmove_usi(&QSearch::new(net).run_root(&startpos, 1));
        (e1, e2)
    };

    // A mate for the side to move (White): no legal move → the client resigns.
    // Black holds every other piece of the set.
    let mate = "4k4/4G4/3S5/9/9/9/9/9/4K4 w 2R2B3G3S4N4L18P 1";

    // A depth-1 limit pins each search to the depth-1 root path, so the choice
    // is the deterministic `run_root(pos, 1)` above.
    let mut server = TestServer::start_default();
    // 1) post-7g7f position (White to move).
    let (first, out) = depth1(&mut server, "startpos moves 7g7f");
    assert_eq!(
        first, expected_after_7g7f,
        "the first game must reflect the post-7g7f position:\n{out}"
    );
    // 2) a new game from the initial position (Black to move).
    let (second, out) = depth1(&mut server, "startpos");
    assert_eq!(
        second, expected_startpos,
        "the second game must start from the initial position:\n{out}"
    );
    // 3) mate → the search finds no legal move → resign.
    let (third, out) = depth1(&mut server, &format!("sfen {mate}"));
    assert_eq!(third, "resign", "a mated position must resign:\n{out}");

    // The one load at readiness served all three games.
    let loads = server
        .notices()
        .iter()
        .filter(|n| n.starts_with("info string evaluation network: "))
        .count();
    assert_eq!(loads, 1, "one load, at readiness:\n{}", server.log());
    server.finish();
}

/// A CSA-27-point-declarable position for the side to move (Black king walled
/// into the enemy field with 12 own pieces there; White holds the knights,
/// lances and pawns Black has not).
const DECLARABLE_SFEN: &str = "+R+R+B+B5/3GKG3/2SGSGSS1/9/9/9/9/9/4k4 b 2P4n4l16p 1";

/// The rule this build declares under. The other rules are not reachable from
/// a session: `EnteringKingRule` is a compile-time constant, and
/// `yorkie-search`'s own `declaration_win` tests run under the rule their
/// build compiles, as this one does.
#[cfg_attr(miri, ignore)]
#[test]
fn entering_king_configured_rule_declares_win_without_searching() {
    let _session = common::serial_session();
    if !in_own_process("entering_king_configured_rule_declares_win_without_searching") {
        return;
    }
    // A 27-point-declarable position under the configured rule is answered
    // with a declaration and no search `info` line (the pre-search
    // declaration shortcut fires before any worker runs).
    assert_eq!(
        config::ENTERING_KING_RULE,
        "CSARule27",
        "this fixture is 27-point declarable; another configured rule needs \
         another fixture"
    );
    stage_configured_eval_dir();

    let mut server = TestServer::start_default();
    let (bestmove, out) = depth1(&mut server, &format!("sfen {DECLARABLE_SFEN}"));
    assert_eq!(
        bestmove, "win",
        "the configured rule must declare in:\n{out}"
    );
    assert!(
        !out.lines().any(|l| l.starts_with("info depth ")),
        "the declaration shortcut must not run a search in:\n{out}"
    );
    server.finish();
}
