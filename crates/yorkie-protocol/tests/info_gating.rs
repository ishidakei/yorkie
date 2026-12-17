//! What the verbosity features gate on the output side, from the outside: a real
//! search in the default (tournament) build sends its move and nothing else,
//! while the initialisation-phase notices are logged in every build.
//!
//! The engine is the CSA client, driven by the test server in this process
//! (`common::server`), which reads what the client reports about a search the
//! way a USI host reads it: a game whose summary asks for its search to be
//! reported gets the report lines before the move. The server asks for that in
//! every build that has a report to send, which is every build from `verbose1`
//! up. The initialisation-phase notices go to the client's log, which the
//! server reads back.
//!
//! The three build shapes this file distinguishes:
//!
//! | build | search `info` | diagnostic `info string` | per-reply `info string stats` | init-phase notices |
//! |---|---|---|---|---|
//! | no feature | — | — | — | yes |
//! | `verbose1` | — | yes | yes | yes |
//! | `verbose2` | yes | yes | yes | yes |
//!
//! The positive side is pinned by the session tests; this file pins the negative
//! side, which no other test can make.
//!
//! Deliberately ungated: the search here is bounded by the game's clock, so the
//! file runs in every build shape.

mod common;

use common::server::{TestServer, clocks};
use common::{TempDir, stage_configured_eval_dir};
use yorkie_protocol::csa::{CsaEngine, CsaSettings};

/// A line that is part of the `info` output surface (`info …`, including
/// `info string …`).
fn info_lines(out: &str) -> Vec<&str> {
    out.lines().filter(|l| l.starts_with("info")).collect()
}

/// A client with no network where it looks for one fails its readiness and
/// says why in its log, before it connects anywhere. That notice is how a bad
/// deployment is diagnosed at all, so it is there in the default build too.
#[cfg_attr(miri, ignore)]
#[test]
fn the_load_failure_notice_is_logged_in_every_build() {
    if !common::in_own_process("the_load_failure_notice_is_logged_in_every_build") {
        return;
    }
    let _session = common::serial_session();
    let empty = TempDir::new("no-network");
    let log = empty.path().join("client.log");
    // SAFETY: the tests that start a client hold the session lock, and no
    // other thread of this process reads or writes the environment while
    // one starts.
    let settings = unsafe {
        std::env::set_var("YORKIE_CSA_HOST", "127.0.0.1");
        // The client fails before it connects; no server listens here.
        std::env::set_var("YORKIE_CSA_PORT", "9");
        std::env::set_var("YORKIE_CSA_ID", "engine");
        std::env::set_var("YORKIE_CSA_PASSWORD", "test");
        std::env::set_var("YORKIE_CSA_LOG", &log);
        std::env::remove_var("YORKIE_CSA_STARTUP_COMMAND");
        std::env::remove_var("YORKIE_CSA_AFTER_GAME_COMMAND");
        CsaSettings::from_env().expect("settings")
    };
    let result = CsaEngine::new(settings)
        .expect("the client is built")
        .with_eval_root(empty.path().to_path_buf())
        .run();
    let text = std::fs::read_to_string(&log).unwrap_or_default();
    assert!(
        result.is_err(),
        "a client with no network must not start:\n{text}"
    );
    assert!(
        text.contains("eval load failed: "),
        "the initialisation-phase notice must be logged in every build, got:\n{text}"
    );
    assert!(
        !text.contains("connecting to the server"),
        "a client that is not ready must not connect, got:\n{text}"
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn search_output_is_bestmove_only_below_verbose2() {
    if !common::in_own_process("search_output_is_bestmove_only_below_verbose2") {
        return;
    }
    let _session = common::serial_session();
    stage_configured_eval_dir();
    let mut server = TestServer::start_default();
    server.position("startpos moves 7g7f");
    let out = server.search(None, Some(&clocks(10_000, 10_000, [100, 100], 0)));
    let notices = server.notices();
    server.finish();

    let bestmoves = common::bestmove_lines(&out);
    assert_eq!(bestmoves.len(), 1, "expected one bestmove in:\n{out}");

    // The client reports at readiness which CPUs its workers are pinned to,
    // where it placed the transposition table, and where it put the
    // evaluation network. Initialisation-phase lines, so all three are logged
    // in every build.
    let placement: Vec<&String> = notices
        .iter()
        .filter(|l| {
            l.starts_with("info string workers on CPUs ")
                || *l == "info string workers unpinned"
                || l.starts_with("info string transposition table: ")
                || l.starts_with("info string evaluation network: ")
        })
        .collect();
    assert_eq!(
        placement.len(),
        3,
        "readiness logs the workers' CPUs and the table's and the network's \
         placement in every build, got {notices:?}"
    );
    // The line says what the table's pages were given: the node set this
    // binary's workers sit on, as one node the table prefers or the several it
    // is interleaved over. Which of the two this build gets depends on its CPU
    // assignment and the layout it was built for, so the assertion accepts
    // either and insists that one is named. A build that pins no worker has no
    // node to name and says so instead.
    assert!(
        placement[1].contains("; preferred on node ")
            || placement[1].contains("; interleave on nodes ")
            || (!yorkie_protocol::config::WORKERS_PINNED
                && placement[1].contains("; no node policy;")),
        "the placement line says what the pages were given, got {:?}",
        placement[1]
    );
    // The network's line says the same about its own memory: the one mapping
    // every reader on a single-node machine shares, or the copy per node the
    // workers read it from.
    assert!(
        placement[2].contains("; one shared mapping;")
            || placement[2].contains("; one copy on ")
            || (!yorkie_protocol::config::WORKERS_PINNED
                && placement[2].contains("; one copy, no node policy,")),
        "the network line says where the parameters went, got {:?}",
        placement[2]
    );

    let infos = info_lines(&out);
    if cfg!(feature = "verbose2") {
        assert!(
            infos.iter().any(|l| l.starts_with("info depth ")),
            "a verbose2 build must report the search in:\n{out}"
        );
    } else {
        // The whole claim of a build below `verbose2`, in one assertion: a
        // search that ran, produced a move, and reported not one `info` line
        // about itself. `verbose1` adds the per-reply statistics line before
        // the move, which reports what the process allocated and the
        // interval's counts, and nothing else.
        let stats: Vec<&&str> = infos
            .iter()
            .filter(|l| l.starts_with("info string stats "))
            .collect();
        assert_eq!(
            stats.len(),
            usize::from(cfg!(feature = "verbose1")),
            "the statistics line arrives with `verbose1` and with nothing \
             below it, got {infos:?} in:\n{out}"
        );
        assert_eq!(
            infos.len(),
            stats.len(),
            "a build without `verbose2` must report no info line about the \
             search itself, got {infos:?} in:\n{out}"
        );
    }
}
