//! Sessions that tell which book each reply was played from.
//!
//! From `verbose1` up a book reply is reported with `info string book: yorkie`
//! or `info string book: ybb` ahead of it, naming the book that answered; a
//! searched reply carries neither. A tournament build reports no such line.
//!
//! The yorkie book and the `.ybb` book are named per session through
//! [`common::server::Options::yorkie_books`] and
//! [`common::server::Options::book_file`]; the network is the synthetic
//! all-zero one ([`common::stage_configured_eval_dir`]).

mod common;

use std::path::{Path, PathBuf};

use common::server::{Options, TestServer, clocks};
use common::{
    TEST_BOOK_SEED, TempDir, YkEntry, bestmove_lines, reply_books, serial_session,
    stage_configured_eval_dir, write_ybb, yorkie_book_bytes,
};
use yorkie_protocol::config;
use yorkie_protocol::csa::{CsaEngine, CsaSettings};

/// The position `2g2f 8c8d` reaches, at its ply.
const AFTER_2G2F_8C8D: &str = "lnsgkgsnl/1r5b1/p1ppppppp/1p7/9/7P1/PPPPPPP1P/1B5R1/LNSGKGSNL b - 3";

/// The settings that let a loaded book answer a game in these sessions.
fn require_book_is_consulted() {
    if !config::USI_OWN_BOOK {
        panic!("these sessions need `usi_own_book = true`");
    }
    assert_eq!(
        config::BOOK_IGNORE_RATE,
        0,
        "these sessions need `book_ignore_rate = 0`"
    );
    if config::BOOK_MOVES < 3 {
        panic!("these sessions need the `.ybb` book consulted at ply 3");
    }
}

/// A yorkie book answering the initial position with `2g2f`, and a `.ybb`
/// book answering the position `2g2f 8c8d` reaches with `2f2e`, staged in
/// `dir`.
fn stage_books(dir: &TempDir) -> (PathBuf, PathBuf) {
    let shared: Vec<YkEntry<'_>> = vec![(&[], vec![("2g2f", 0)], vec![])];
    let yorkie = dir.path().join("opening.ykb");
    std::fs::write(&yorkie, yorkie_book_bytes(&shared, &[])).expect("write yorkie book");
    let ybb = dir.path().join("user_book1.ybb");
    // A deep, even entry, so no depth floor or eval cutoff drops it.
    write_ybb(&ybb, &[(AFTER_2G2F_8C8D, vec![("2f2e", 0, 64)])]);
    (yorkie, ybb)
}

/// A client reading the `.ybb` book `ybb` and the yorkie books `yorkie`, with
/// the book seed pinned.
fn start_with(ybb: &Path, yorkie: &[&Path]) -> TestServer {
    TestServer::start(Options {
        book_seed: Some(TEST_BOOK_SEED),
        yorkie_books: Some(yorkie.iter().map(|&path| (path.to_path_buf(), 1)).collect()),
        book_file: Some(ybb.to_path_buf()),
        ..Options::default()
    })
}

/// One game from the position `args` (the arguments of a USI `position`
/// command) under ten seconds a side; the transcript of the client's reply.
fn play(server: &mut TestServer, args: &str) -> String {
    server.position(args);
    server.search(None, Some(&clocks(10_000, 10_000, [0, 0], 0)))
}

/// The yorkie book answers the first position, the `.ybb` book the second, and
/// the third, which neither holds, is searched: each reply names its book, or
/// none.
#[cfg_attr(miri, ignore)]
#[test]
fn each_book_reply_names_the_book_it_came_from() {
    if !common::in_own_process("each_book_reply_names_the_book_it_came_from") {
        return;
    }
    require_book_is_consulted();
    let _session = serial_session();
    stage_configured_eval_dir();
    let dir = TempDir::new("book-source");
    let (yorkie, ybb) = stage_books(&dir);

    let mut server = start_with(&ybb, &[yorkie.as_path()]);
    let mut out = play(&mut server, "startpos");
    out += &play(&mut server, "startpos moves 2g2f 8c8d");
    out += &play(&mut server, "startpos moves 7g7f 3c3d");
    server.finish();
    let played = bestmove_lines(&out);
    assert_eq!(played.len(), 3, "{out}");
    assert_eq!(&played[..2], ["2g2f", "2f2e"], "{out}");
    if cfg!(feature = "verbose1") {
        assert_eq!(
            reply_books(&out),
            vec![Some("yorkie"), Some("ybb"), None],
            "{out}"
        );
    } else {
        assert!(!out.contains("info string book: "), "{out}");
    }
}

/// The notes of `notes` that report a book's load.
fn book_reports(notes: &[String]) -> Vec<&str> {
    notes
        .iter()
        .map(String::as_str)
        .filter(|l| l.contains("book loaded : ") || l.contains("book load failed : "))
        .collect()
}

/// The client's start-up logs the yorkie book first and the `.ybb` book after
/// it, the order a game probes them in, and the `.ybb` notice names its file
/// without the directory. Every build logs both.
#[cfg_attr(miri, ignore)]
#[test]
fn the_start_logs_the_yorkie_book_then_the_ybb_book_by_name() {
    if !common::in_own_process("the_start_logs_the_yorkie_book_then_the_ybb_book_by_name") {
        return;
    }
    let _session = serial_session();
    stage_configured_eval_dir();
    let dir = TempDir::new("book-reports");
    let (yorkie, ybb) = stage_books(&dir);

    let server = start_with(&ybb, &[yorkie.as_path()]);
    let notices = server.notices();
    server.finish();
    assert_eq!(
        book_reports(&notices),
        [
            format!(
                "info string yorkie book loaded : {}, 1 shared + 0 path-dependent entries",
                yorkie.display()
            ),
            "info string ybb book loaded : user_book1.ybb, 1 positions".to_owned(),
        ],
        "{notices:?}"
    );
}

/// With two yorkie books listed, the start-up logs each by the name the list
/// gives it, in the order of the list, then the `.ybb` book.
#[cfg_attr(miri, ignore)]
#[test]
fn the_start_names_each_listed_yorkie_book() {
    if !common::in_own_process("the_start_names_each_listed_yorkie_book") {
        return;
    }
    let _session = serial_session();
    stage_configured_eval_dir();
    let dir = TempDir::new("book-reports-two");
    let (yorkie, ybb) = stage_books(&dir);
    let pathdep: Vec<YkEntry<'_>> = vec![(
        &["2g2f", "3c3d", "7g7f"],
        vec![("5a4b", 0)],
        vec![&["2g2f"]],
    )];
    let second = dir.path().join("second.ykb");
    std::fs::write(&second, yorkie_book_bytes(&[], &pathdep)).expect("write yorkie book");

    let server = start_with(&ybb, &[yorkie.as_path(), second.as_path()]);
    let notices = server.notices();
    server.finish();
    assert_eq!(
        book_reports(&notices),
        [
            format!(
                "info string yorkie book loaded : {}, 1 shared + 0 path-dependent entries",
                yorkie.display()
            ),
            format!(
                "info string yorkie book loaded : {}, 0 shared + 1 path-dependent entries",
                second.display()
            ),
            "info string ybb book loaded : user_book1.ybb, 1 positions".to_owned(),
        ],
        "{notices:?}"
    );
}

/// A `.ybb` book that fails to open is logged by its file name and the
/// reason, after the yorkie book, and the client still starts.
#[cfg_attr(miri, ignore)]
#[test]
fn a_ybb_book_that_fails_to_load_is_reported_by_name() {
    if !common::in_own_process("a_ybb_book_that_fails_to_load_is_reported_by_name") {
        return;
    }
    let _session = serial_session();
    stage_configured_eval_dir();
    let dir = TempDir::new("book-reports-ybb-fail");
    let (yorkie, ybb) = stage_books(&dir);
    std::fs::write(&ybb, b"not a book").expect("overwrite the .ybb book");

    let server = start_with(&ybb, &[yorkie.as_path()]);
    let notices = server.notices();
    server.finish();
    let reports = book_reports(&notices);
    assert_eq!(reports.len(), 2, "{notices:?}");
    assert_eq!(
        reports[0],
        format!(
            "info string yorkie book loaded : {}, 1 shared + 0 path-dependent entries",
            yorkie.display()
        ),
        "{notices:?}"
    );
    let reason = reports[1]
        .strip_prefix("info string ybb book load failed : user_book1.ybb, ")
        .unwrap_or_else(|| panic!("no .ybb failure line in:\n{notices:?}"));
    assert!(!reason.is_empty(), "{notices:?}");
}

/// Start a client reading the `.ybb` book `ybb` and the yorkie book `yorkie`,
/// which is expected to refuse to get ready and so never connect; the notes
/// of its log, each without the time and the tag before it.
fn refused_start(ybb: PathBuf, yorkie: PathBuf) -> Vec<String> {
    let log = std::env::temp_dir().join(format!("book-source-refusal-{}.log", std::process::id()));
    let _ = std::fs::remove_file(&log);
    // SAFETY: the tests that start a client hold the session lock, and no
    // other thread of this process reads or writes the environment while one
    // starts.
    let settings = unsafe {
        std::env::set_var("YORKIE_CSA_HOST", "127.0.0.1");
        std::env::set_var("YORKIE_CSA_PORT", "1");
        std::env::set_var("YORKIE_CSA_ID", "engine");
        std::env::set_var("YORKIE_CSA_PASSWORD", "test");
        std::env::set_var("YORKIE_CSA_LOG", &log);
        std::env::remove_var("YORKIE_CSA_STARTUP_COMMAND");
        std::env::remove_var("YORKIE_CSA_AFTER_GAME_COMMAND");
        CsaSettings::from_env().expect("settings")
    };
    let mut client = CsaEngine::with_book_seed(settings, TEST_BOOK_SEED)
        .expect("the client is built")
        .with_yorkie_books(vec![(yorkie, 1)])
        .with_book_file(ybb);
    if let Some(root) = common::EVAL_ROOT.get() {
        client = client.with_eval_root(root.clone());
    }
    let outcome = std::thread::spawn(move || client.run())
        .join()
        .expect("the client thread");
    let text = std::fs::read_to_string(&log).unwrap_or_default();
    let _ = std::fs::remove_file(&log);
    assert!(outcome.is_err(), "the client started:\n{text}");
    text.lines()
        .filter_map(|l| l.split_once(" # ").map(|(_, note)| note.to_owned()))
        .collect()
}

/// A yorkie book that fails to load keeps the client from starting, and the
/// `.ybb` book is still loaded and logged ahead of the refusal.
#[cfg_attr(miri, ignore)]
#[test]
fn a_failed_yorkie_book_still_loads_the_ybb_book() {
    if !common::in_own_process("a_failed_yorkie_book_still_loads_the_ybb_book") {
        return;
    }
    let _session = serial_session();
    stage_configured_eval_dir();
    let dir = TempDir::new("book-reports-yorkie-fail");
    let (yorkie, ybb) = stage_books(&dir);
    std::fs::write(&yorkie, b"not a book").expect("overwrite the yorkie book");

    let notes = refused_start(ybb, yorkie.clone());
    let reports = book_reports(&notes);
    assert_eq!(reports.len(), 2, "{notes:?}");
    assert_eq!(
        reports[0], "info string ybb book loaded : user_book1.ybb, 1 positions",
        "{notes:?}"
    );
    assert!(
        reports[1].starts_with(&format!("yorkie book load failed : {}, ", yorkie.display())),
        "{notes:?}"
    );
}

/// With no book loaded no reply names one, whatever the build reports.
#[cfg_attr(miri, ignore)]
#[test]
fn a_session_without_a_book_names_none() {
    if !common::in_own_process("a_session_without_a_book_names_none") {
        return;
    }
    let _session = serial_session();
    stage_configured_eval_dir();
    assert_eq!(
        config::BOOK_FILE,
        "no_book",
        "this session needs no `.ybb` book"
    );
    assert!(
        config::YORKIE_BOOK_FILES.is_empty(),
        "this session needs no yorkie book"
    );
    let mut server = TestServer::start(Options {
        book_seed: Some(TEST_BOOK_SEED),
        ..Options::default()
    });
    let out = play(&mut server, "startpos");
    server.finish();
    assert_eq!(bestmove_lines(&out).len(), 1, "{out}");
    assert!(!out.contains("info string book: "), "{out}");
}
