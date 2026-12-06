//! Driver-level sessions that tell which book each reply was played from.
//!
//! From `verbose1` up a book reply is preceded by `info string book: yorkie`
//! or `info string book: ybb`, naming the book that answered; a searched reply
//! carries neither. A tournament build prints no such line.
//!
//! The yorkie book and the `.ybb` book are named per session through
//! [`yorkie_protocol::UsiEngine::with_yorkie_books`] and
//! [`yorkie_protocol::UsiEngine::with_book_file`]; the network is the synthetic
//! all-zero one ([`common::stage_configured_eval_dir`]).

// A USI session: only the build without `csa` speaks the protocol.
#![cfg(not(feature = "csa"))]

mod common;

use common::{
    TEST_BOOK_SEED, TempDir, YkEntry, bestmove_lines, drive_with_books, drive_with_seed,
    reply_books, serial_session, stage_configured_eval_dir, write_ybb, yorkie_book_bytes,
};
use yorkie_protocol::config;

const GO: &str = "go btime 10000 wtime 10000 byoyomi 0\n";

/// The position `2g2f 8c8d` reaches, at its ply.
const AFTER_2G2F_8C8D: &str = "lnsgkgsnl/1r5b1/p1ppppppp/1p7/9/7P1/PPPPPPP1P/1B5R1/LNSGKGSNL b - 3";

/// The settings that let a loaded book answer a `go` in these sessions.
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
fn stage_books(dir: &TempDir) -> (std::path::PathBuf, std::path::PathBuf) {
    let shared: Vec<YkEntry<'_>> = vec![(&[], vec![("2g2f", 0)], vec![])];
    let yorkie = dir.path().join("opening.ykb");
    std::fs::write(&yorkie, yorkie_book_bytes(&shared, &[])).expect("write yorkie book");
    let ybb = dir.path().join("user_book1.ybb");
    // A deep, even entry, so no depth floor or eval cutoff drops it.
    write_ybb(&ybb, &[(AFTER_2G2F_8C8D, vec![("2f2e", 0, 64)])]);
    (yorkie, ybb)
}

/// The yorkie book answers the first position, the `.ybb` book the second, and
/// the third, which neither holds, is searched: each reply names its book, or
/// none.
#[cfg_attr(miri, ignore)]
#[test]
fn each_book_reply_names_the_book_it_came_from() {
    require_book_is_consulted();
    let _session = serial_session();
    stage_configured_eval_dir();
    let dir = TempDir::new("book-source");
    let (yorkie, ybb) = stage_books(&dir);

    let out = drive_with_books(
        &format!(
            "isready\n\
             usinewgame\n\
             position startpos\n\
             {GO}\
             position startpos moves 2g2f 8c8d\n\
             {GO}\
             position startpos moves 7g7f 3c3d\n\
             {GO}\
             quit\n"
        ),
        TEST_BOOK_SEED,
        &ybb,
        &[(&yorkie, 1)],
    );
    assert!(out.contains("readyok\n"), "{out}");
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

/// The `info string` lines of `out` that report a book's load.
fn book_reports(out: &str) -> Vec<&str> {
    out.lines()
        .filter(|l| l.contains("book loaded : ") || l.contains("book load failed : "))
        .collect()
}

/// The readiness handshake reports the yorkie book first and the `.ybb` book
/// after it, the order a game probes them in, and the `.ybb` report names its
/// file without the directory. Every build prints both.
#[cfg_attr(miri, ignore)]
#[test]
fn isready_reports_the_yorkie_book_then_the_ybb_book_by_name() {
    let _session = serial_session();
    stage_configured_eval_dir();
    let dir = TempDir::new("book-reports");
    let (yorkie, ybb) = stage_books(&dir);

    let out = drive_with_books("isready\nquit\n", TEST_BOOK_SEED, &ybb, &[(&yorkie, 1)]);
    assert!(out.contains("readyok\n"), "{out}");
    assert_eq!(
        book_reports(&out),
        [
            format!(
                "info string yorkie book loaded : {}, 1 shared + 0 path-dependent entries",
                yorkie.display()
            ),
            "info string ybb book loaded : user_book1.ybb, 1 positions".to_owned(),
        ],
        "{out}"
    );
}

/// With two yorkie books listed, the readiness handshake reports each by the
/// name the list gives it, in the order of the list, then the `.ybb` book.
#[cfg_attr(miri, ignore)]
#[test]
fn isready_names_each_listed_yorkie_book() {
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

    let out = drive_with_books(
        "isready\nquit\n",
        TEST_BOOK_SEED,
        &ybb,
        &[(&yorkie, 1), (&second, 1)],
    );
    assert!(out.contains("readyok\n"), "{out}");
    assert_eq!(
        book_reports(&out),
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
        "{out}"
    );
}

/// A `.ybb` book that fails to open is reported by its file name and the
/// reason, after the yorkie book, and the session is still ready.
#[cfg_attr(miri, ignore)]
#[test]
fn a_ybb_book_that_fails_to_load_is_reported_by_name() {
    let _session = serial_session();
    stage_configured_eval_dir();
    let dir = TempDir::new("book-reports-ybb-fail");
    let (yorkie, ybb) = stage_books(&dir);
    std::fs::write(&ybb, b"not a book").expect("overwrite the .ybb book");

    let out = drive_with_books("isready\nquit\n", TEST_BOOK_SEED, &ybb, &[(&yorkie, 1)]);
    assert!(out.contains("readyok\n"), "{out}");
    let reports = book_reports(&out);
    assert_eq!(reports.len(), 2, "{out}");
    assert_eq!(
        reports[0],
        format!(
            "info string yorkie book loaded : {}, 1 shared + 0 path-dependent entries",
            yorkie.display()
        ),
        "{out}"
    );
    let reason = reports[1]
        .strip_prefix("info string ybb book load failed : user_book1.ybb, ")
        .unwrap_or_else(|| panic!("no .ybb failure line in:\n{out}"));
    assert!(!reason.is_empty(), "{out}");
}

/// A yorkie book that fails to load refuses the handshake, and the
/// `.ybb` book is still loaded and reported ahead of the refusal.
#[cfg_attr(miri, ignore)]
#[test]
fn a_failed_yorkie_book_still_loads_the_ybb_book() {
    let _session = serial_session();
    stage_configured_eval_dir();
    let dir = TempDir::new("book-reports-yorkie-fail");
    let (yorkie, ybb) = stage_books(&dir);
    std::fs::write(&yorkie, b"not a book").expect("overwrite the yorkie book");

    let out = drive_with_books("isready\nquit\n", TEST_BOOK_SEED, &ybb, &[(&yorkie, 1)]);
    assert!(!out.contains("readyok\n"), "{out}");
    let reports = book_reports(&out);
    assert_eq!(reports.len(), 2, "{out}");
    assert_eq!(
        reports[0], "info string ybb book loaded : user_book1.ybb, 1 positions",
        "{out}"
    );
    assert!(
        reports[1].starts_with(&format!(
            "info string yorkie book load failed : {}, ",
            yorkie.display()
        )),
        "{out}"
    );
}

/// With no book loaded no reply names one, whatever the build prints.
#[cfg_attr(miri, ignore)]
#[test]
fn a_session_without_a_book_names_none() {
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
    let out = drive_with_seed(
        &format!("isready\nusinewgame\nposition startpos\n{GO}quit\n"),
        TEST_BOOK_SEED,
    );
    assert_eq!(bestmove_lines(&out).len(), 1, "{out}");
    assert!(!out.contains("info string book: "), "{out}");
}
