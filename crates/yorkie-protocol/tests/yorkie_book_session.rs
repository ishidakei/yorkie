//! Sessions against a yorkie book: the client's start-up, which loads it, each
//! game, which draws one from the list, and the moves it answers with.
//!
//! `yorkie_book_files` is compiled in, so each session names its own book files
//! through [`common::server::Options::yorkie_books`]. The network is the
//! synthetic all-zero one ([`common::stage_configured_eval_dir`]).

mod common;

use std::path::PathBuf;

use common::server::{Options, TestServer, clocks};
use common::{
    TEST_BOOK_SEED, TempDir, YkEntry, bestmove_lines, last_reply_searched, reseal_yorkie_book,
    seal_yorkie_book, serial_session, stage_configured_eval_dir, yorkie_book_bytes,
};
use yorkie_protocol::csa::{CsaEngine, CsaSettings};

/// Two shared entries — the initial position answers `2g2f`, the position after
/// `2g2f 8c8d` answers `2f2e` — and a path-dependent entry for the position
/// `7g7f 3c3d 2g2f` reaches, which applies only if the post-`7g7f` position
/// occurred.
fn book_image() -> Vec<u8> {
    let shared: Vec<YkEntry<'_>> = vec![
        (&[], vec![("2g2f", 0)], vec![]),
        (&["2g2f", "8c8d"], vec![("2f2e", 0)], vec![]),
    ];
    let pathdep: Vec<YkEntry<'_>> = vec![(
        &["7g7f", "3c3d", "2g2f"],
        vec![("8c8d", 0)],
        vec![&["7g7f"]],
    )];
    yorkie_book_bytes(&shared, &pathdep)
}

fn write(dir: &TempDir, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.path().join(name);
    std::fs::write(&path, bytes).expect("write yorkie book");
    path
}

/// A client reading the yorkie books `books`, with the book seed pinned.
fn start_with(books: &[(&PathBuf, u32)]) -> TestServer {
    TestServer::start(Options {
        book_seed: Some(TEST_BOOK_SEED),
        yorkie_books: Some(books.iter().map(|&(path, w)| (path.clone(), w)).collect()),
        ..Options::default()
    })
}

/// One game from the position `args` (the arguments of a USI `position`
/// command) under ten seconds a side; the transcript of the client's reply.
fn play(server: &mut TestServer, args: &str) -> String {
    server.position(args);
    server.search(None, Some(&clocks(10_000, 10_000, [0, 0], 0)))
}

#[cfg_attr(miri, ignore)]
#[test]
fn a_loaded_yorkie_book_answers_shared_and_path_dependent_positions() {
    if !common::in_own_process("a_loaded_yorkie_book_answers_shared_and_path_dependent_positions") {
        return;
    }
    let _session = serial_session();
    stage_configured_eval_dir();
    let dir = TempDir::new("yorkie-hit");
    let path = write(&dir, "best.ykb", &book_image());

    let mut server = start_with(&[(&path, 1)]);
    let mut out = play(&mut server, "startpos");
    out += &play(&mut server, "startpos moves 2g2f 8c8d");
    out += &play(&mut server, "startpos moves 7g7f 3c3d 2g2f");
    let notices = server.notices();
    server.finish();
    assert!(
        notices.contains(&format!(
            "info string yorkie book loaded : {}, 2 shared + 1 path-dependent entries",
            path.display()
        )),
        "{notices:?}"
    );
    // Past `book_moves` or not, every answer is the book's: the yorkie book
    // has no ply limit, and the third position is only in its path-dependent
    // section.
    assert_eq!(bestmove_lines(&out), vec!["2g2f", "2f2e", "8c8d"], "{out}");
}

/// A book whose only entry is path-dependent: the position `2g2f 3c3d 7g7f`
/// reaches answers [`TRANSPOSED_BOOK_MOVE`], provided the post-`2g2f` position
/// occurred.
fn transposed_book_image() -> Vec<u8> {
    let pathdep: Vec<YkEntry<'_>> = vec![(
        &["2g2f", "3c3d", "7g7f"],
        vec![(TRANSPOSED_BOOK_MOVE, 0)],
        vec![&["2g2f"]],
    )];
    yorkie_book_bytes(&[], &pathdep)
}

/// The entry's answer, a king step.
const TRANSPOSED_BOOK_MOVE: &str = "5a4b";

/// A path-dependent entry answers its position only when the game passed
/// through the position its support names: reached by `2g2f 3c3d 7g7f` it
/// fires, reached by the transposition `7g7f 3c3d 2g2f` it does not, and the
/// reply is the one a session with no yorkie book gives.
#[cfg_attr(miri, ignore)]
#[test]
fn a_path_dependent_entry_misses_a_transposition_that_skips_its_support() {
    const NAME: &str = "a_path_dependent_entry_misses_a_transposition_that_skips_its_support";
    if common::this_part(NAME).is_some() {
        // The session without a book, in a process of its own: a process runs
        // one client.
        let _session = serial_session();
        stage_configured_eval_dir();
        let mut server = TestServer::start(Options {
            book_seed: Some(TEST_BOOK_SEED),
            ..Options::default()
        });
        let without = play(&mut server, "startpos moves 7g7f 3c3d 2g2f");
        server.finish();
        common::hand_back(&without);
        return;
    }
    if !common::in_own_process(NAME) {
        return;
    }
    let _session = serial_session();
    stage_configured_eval_dir();
    let dir = TempDir::new("yorkie-transposed");
    let path = write(&dir, "transposed.ykb", &transposed_book_image());
    let transposed = ["7g7f", "3c3d", "2g2f"];

    let mut server = start_with(&[(&path, 1)]);
    let first = play(&mut server, "startpos moves 2g2f 3c3d 7g7f");
    let second = play(&mut server, "startpos moves 7g7f 3c3d 2g2f");
    // A search may choose the entry's move too, so the miss is told by the
    // reply having been searched, not by the move it carries.
    let searched = last_reply_searched(&second, &transposed);
    let notices = server.notices();
    server.finish();
    assert!(
        notices.contains(&format!(
            "info string yorkie book loaded : {}, 0 shared + 1 path-dependent entries",
            path.display()
        )),
        "{notices:?}"
    );
    assert_eq!(
        bestmove_lines(&first),
        vec![TRANSPOSED_BOOK_MOVE],
        "the support occurred: {first}"
    );
    assert!(searched, "the support never occurred: {second}");
    let played = bestmove_lines(&second);
    assert_eq!(played.len(), 1, "{second}");

    // Each game draws its evaluation noise from process entropy, so two noisy
    // sessions run different searches and their replies are not comparable.
    #[cfg(feature = "random")]
    if yorkie_protocol::config::RANDOM != 0 {
        eprintln!("skipped: this build's evaluation noise differs between the two sessions");
        return;
    }
    let without = common::run_part(NAME, "without");
    assert_eq!(bestmove_lines(&without), played, "{second}\n{without}");
}

/// A book whose only entry answers the initial position with `mv`.
fn opening_book(mv: &str) -> Vec<u8> {
    let shared: Vec<YkEntry<'_>> = vec![(&[], vec![(mv, 0)], vec![])];
    yorkie_book_bytes(&shared, &[])
}

/// The files the client's `info string yorkie book:` notices name, in order.
fn drawn_books(notices: &[String]) -> Vec<&str> {
    notices
        .iter()
        .filter_map(|l| l.strip_prefix("info string yorkie book: "))
        .collect()
}

/// Of two books that answer the initial position differently, each game plays
/// from the one drawn at its start: with the seed pinned, the two games below
/// draw different files and play different first moves.
#[cfg_attr(miri, ignore)]
#[test]
fn each_game_plays_from_the_yorkie_book_it_draws() {
    if !common::in_own_process("each_game_plays_from_the_yorkie_book_it_draws") {
        return;
    }
    let _session = serial_session();
    stage_configured_eval_dir();
    let dir = TempDir::new("yorkie-draw");
    let left = write(&dir, "left.ykb", &opening_book("2g2f"));
    let right = write(&dir, "right.ykb", &opening_book("7g7f"));

    let mut server = start_with(&[(&left, 1), (&right, 1)]);
    let mut out = play(&mut server, "startpos");
    out += &play(&mut server, "startpos");
    let notices = server.notices();
    server.finish();
    let drawn = drawn_books(&notices);
    assert_eq!(drawn.len(), 2, "one notice per game: {notices:?}");
    assert_ne!(
        drawn[0], drawn[1],
        "the seed draws each file once: {notices:?}"
    );
    let played = bestmove_lines(&out);
    assert_eq!(played.len(), 2, "{out}");
    for (file, played) in drawn.iter().zip(&played) {
        let book_move = if file.ends_with("left.ykb") {
            "2g2f"
        } else {
            assert!(file.ends_with("right.ykb"), "{file}");
            "7g7f"
        };
        assert_eq!(*played, book_move, "the game drawing {file}: {out}");
    }
}

/// Each listed file's load notice names it as the draw at the start of a game
/// does, in the order of the list, so the counts of the book a game plays from
/// can be read off the log.
#[cfg_attr(miri, ignore)]
#[test]
fn each_yorkie_book_load_notice_names_the_file_its_draw_names() {
    if !common::in_own_process("each_yorkie_book_load_notice_names_the_file_its_draw_names") {
        return;
    }
    let _session = serial_session();
    stage_configured_eval_dir();
    let dir = TempDir::new("yorkie-load-names");
    let left = write(&dir, "left.ykb", &opening_book("2g2f"));
    let right = write(&dir, "right.ykb", &book_image());

    let mut server = start_with(&[(&left, 1), (&right, 1)]);
    play(&mut server, "startpos");
    play(&mut server, "startpos");
    let notices = server.notices();
    server.finish();
    let loaded: Vec<(&str, &str)> = notices
        .iter()
        .filter_map(|l| l.strip_prefix("info string yorkie book loaded : "))
        .map(|l| l.split_once(", ").unwrap_or_else(|| panic!("{l}")))
        .collect();
    assert_eq!(
        loaded,
        [
            (
                left.to_str().expect("a UTF-8 path"),
                "1 shared + 0 path-dependent entries"
            ),
            (
                right.to_str().expect("a UTF-8 path"),
                "2 shared + 1 path-dependent entries"
            ),
        ],
        "{notices:?}"
    );
    let drawn = drawn_books(&notices);
    assert_eq!(drawn.len(), 2, "{notices:?}");
    for file in drawn {
        assert!(
            loaded.iter().any(|(name, _)| *name == file),
            "the draw of {file} matches a load notice: {notices:?}"
        );
    }
}

/// Start a client reading the yorkie books `books`, which is expected to
/// refuse to get ready and so never connect; the notes of its log, each
/// without the time and the tag before it.
fn refused_start(books: Vec<(PathBuf, u32)>) -> Vec<String> {
    let log = std::env::temp_dir().join(format!("yorkie-book-refusal-{}.log", std::process::id()));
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
        .with_yorkie_books(books);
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

/// The note in `notes` that refuses a yorkie book.
fn refusal(notes: &[String]) -> &str {
    notes
        .iter()
        .find(|l| l.starts_with("yorkie book load failed : "))
        .unwrap_or_else(|| panic!("no refusal in:\n{notes:?}"))
}

/// Every listed file is checked: a faulty one keeps the client from starting
/// wherever it stands in the list, and the refusal names it.
#[cfg_attr(miri, ignore)]
#[test]
fn a_faulty_file_anywhere_in_the_list_refuses_the_start() {
    if !common::in_own_process("a_faulty_file_anywhere_in_the_list_refuses_the_start") {
        return;
    }
    let _session = serial_session();
    stage_configured_eval_dir();
    let dir = TempDir::new("yorkie-list-reject");
    let good = write(&dir, "good.ykb", &book_image());
    let missing = dir.path().join("missing.ykb");

    let notes = refused_start(vec![(good, 1), (missing, 1)]);
    let line = refusal(&notes);
    assert!(line.contains("missing.ykb"), "the file is named: {line}");
}

/// The refusal of the yorkie book at `path`.
fn refusal_of(path: PathBuf) -> String {
    refusal(&refused_start(vec![(path, 1)])).to_owned()
}

/// A well-formed version 1 file — the 64-byte header that declares its own
/// length and offsets for both tables, and no entries — is refused by its
/// version, not read as some other fault.
#[cfg_attr(miri, ignore)]
#[test]
fn a_version_1_yorkie_book_is_refused_by_its_version() {
    if !common::in_own_process("a_version_1_yorkie_book_is_refused_by_its_version") {
        return;
    }
    let _session = serial_session();
    let dir = TempDir::new("yorkie-v1");
    let mut header = vec![0u8; 64];
    header[..8].copy_from_slice(b"YKBOOK01");
    header[8..10].copy_from_slice(&1u16.to_le_bytes());
    header[12..16].copy_from_slice(&64u32.to_le_bytes());
    header[32..40].copy_from_slice(&64u64.to_le_bytes());
    header[40..48].copy_from_slice(&64u64.to_le_bytes());
    let path = write(&dir, "v1.ykb", &seal_yorkie_book(header));

    let line = refusal_of(path);
    assert!(line.contains("v1.ykb"), "the file is named: {line}");
    assert!(
        line.contains("unsupported version 1 (this reader parses versions 3 and 4)"),
        "{line}"
    );
}

/// A well-formed version 2 file — the same layout, its weights parts of
/// 10,000 — is refused by its version.
#[cfg_attr(miri, ignore)]
#[test]
fn a_version_2_yorkie_book_is_refused_by_its_version() {
    if !common::in_own_process("a_version_2_yorkie_book_is_refused_by_its_version") {
        return;
    }
    let _session = serial_session();
    let dir = TempDir::new("yorkie-v2");
    let shared: Vec<YkEntry<'_>> = vec![(&[], vec![("2g2f", 7_000), ("7g7f", 3_000)], vec![])];
    let pathdep: Vec<YkEntry<'_>> = vec![(
        &["7g7f", "3c3d", "2g2f"],
        vec![("8c8d", 10_000)],
        vec![&["7g7f"]],
    )];
    let mut image = yorkie_book_bytes(&shared, &pathdep);
    image[8..10].copy_from_slice(&2u16.to_le_bytes());
    let path = write(&dir, "v2.ykb", &reseal_yorkie_book(image));

    let line = refusal_of(path);
    assert!(line.contains("v2.ykb"), "the file is named: {line}");
    assert!(
        line.contains("unsupported version 2 (this reader parses versions 3 and 4)"),
        "{line}"
    );
}

/// Every way a configured yorkie book is refused: a log note naming the
/// fault, and a client that does not start.
#[cfg_attr(miri, ignore)]
#[test]
fn a_faulty_yorkie_book_refuses_the_start() {
    const NAME: &str = "a_faulty_yorkie_book_refuses_the_start";
    // The file of each case and the reason its refusal gives.
    const CASES: [(&str, &str); 7] = [
        ("missing.ykb", "i/o error"),
        ("magic.ykb", "bad magic"),
        ("trailer.ykb", "bad trailer magic"),
        ("version.ykb", "unsupported version 5"),
        ("checksum.ykb", "SHA-256 mismatch"),
        ("offsets.ykb", "outside the file"),
        ("order.ykb", "keys out of order"),
    ];
    let Some(part) = common::this_part(NAME) else {
        // A process runs one client: each case is a process of its own.
        for (i, (name, reason)) in CASES.iter().enumerate() {
            let line = common::run_part(NAME, &i.to_string());
            assert!(line.contains(name), "{name}: the file is named: {line}");
            assert!(line.contains(reason), "{name}: `{reason}` in: {line}");
        }
        return;
    };
    let case: usize = part.parse().expect("a case");
    let _session = serial_session();
    let dir = TempDir::new("yorkie-reject");
    let good = book_image();

    let mut bad_magic = good.clone();
    bad_magic[0] = b'X';
    let mut bad_trailer = good.clone();
    let n = bad_trailer.len();
    bad_trailer[n - 1] = b'X';
    let mut version = good.clone();
    version[8] = 5;
    let mut checksum = good.clone();
    checksum[70] ^= 1;
    let mut offsets = good.clone();
    offsets[16] = 0xFF;
    // Swap the two shared offsets, so the keys run backwards.
    let mut order = good.clone();
    let (first, second) = order[40..56].split_at_mut(8);
    first.swap_with_slice(second);

    let images = [
        None,
        Some(bad_magic),
        Some(bad_trailer),
        Some(reseal_yorkie_book(version)),
        Some(checksum),
        Some(reseal_yorkie_book(offsets)),
        Some(reseal_yorkie_book(order)),
    ];
    let name = CASES[case].0;
    let path = match &images[case] {
        Some(bytes) => write(&dir, name, bytes),
        None => dir.path().join(name),
    };
    common::hand_back(&refusal_of(path));
}

/// A book the game below never hits: a shared entry and a path-dependent
/// entry, each for a position with White to move, which the client, playing
/// Black, is never asked to answer.
#[cfg(feature = "verbose2")]
fn missed_book_image() -> Vec<u8> {
    let shared: Vec<YkEntry<'_>> = vec![(&["5g5f"], vec![("8c8d", 0)], vec![])];
    let pathdep: Vec<YkEntry<'_>> = vec![(
        &["2g2f", "3c3d", "7g7f"],
        vec![("8c8d", 0)],
        vec![&["2g2f"]],
    )];
    yorkie_book_bytes(&shared, &pathdep)
}

/// The `alloc=` count of every `info string stats` line in `out`, an omitted
/// item counting as zero.
#[cfg(feature = "verbose2")]
fn reply_allocations(out: &str) -> Vec<u64> {
    out.lines()
        .filter_map(|l| l.strip_prefix("info string stats "))
        .map(|items| {
            items
                .split(' ')
                .find_map(|item| item.strip_prefix("alloc="))
                .map_or(0, |n| n.parse().expect("a count"))
        })
        .collect()
}

/// The opponent's moves in [`one_game`].
#[cfg(feature = "verbose2")]
const OPPONENT: [&str; 5] = ["3c3d", "8c8d", "8d8e", "4a3b", "7a7b"];

/// One game from the initial position, the client Black, each of its replies
/// a search of 500 nodes, the opponent answering with [`OPPONENT`]; the
/// transcript of every reply, and the client's notices.
#[cfg(feature = "verbose2")]
fn one_game(books: Option<Vec<(PathBuf, u32)>>) -> (String, Vec<String>) {
    use common::server::Limit;
    let mut server = TestServer::start(Options {
        book_seed: Some(TEST_BOOK_SEED),
        yorkie_books: books,
        ..Options::default()
    });
    server.position("startpos");
    // Room for the whole game, so that collecting it allocates nothing the
    // replies' counts would take in.
    let mut out = String::with_capacity(1 << 16);
    out += &server.search_and_keep(Some(Limit::Nodes(500)), None);
    for reply in OPPONENT {
        out += &server.reply(reply, 0, 0);
    }
    assert!(out.len() < 1 << 16, "the transcript outgrew its room");
    let notices = server.notices();
    server.finish();
    (out, notices)
}

/// Recording and handing over the game path takes no allocation once the game
/// has started: over one game, every reply of a session reading a yorkie book
/// allocates no more than the same reply without one.
///
/// Every reply searches a fixed number of nodes rather than to a clock: a
/// clocked search ends where the time manager stops it, so two sessions under a
/// loaded machine search different trees and allocate different amounts with
/// or without a book. A node bound needs `verbose2`; the book is probed and
/// the game path recorded for it all the same.
///
/// The counts are the whole process's, so the sessions run in a process that
/// runs this test alone ([`common::in_own_process`]).
#[cfg(feature = "verbose2")]
#[cfg_attr(miri, ignore)]
#[test]
fn a_loaded_yorkie_book_adds_no_allocation_to_a_reply() {
    const NAME: &str = "a_loaded_yorkie_book_adds_no_allocation_to_a_reply";
    // Each game draws its evaluation noise from process entropy, so two noisy
    // sessions run different searches and their counts are not comparable.
    #[cfg(feature = "random")]
    if yorkie_protocol::config::RANDOM != 0 {
        eprintln!("skipped: this build's evaluation noise differs between the two sessions");
        return;
    }
    if let Some(part) = common::this_part(NAME) {
        let _session = serial_session();
        stage_configured_eval_dir();
        let dir = TempDir::new("yorkie-alloc");
        let path = write(&dir, "missed.ykb", &missed_book_image());
        let books = (part == "book").then(|| vec![(path.clone(), 1)]);
        let (out, notices) = one_game(books);
        if part == "book" {
            assert!(
                notices.contains(&format!(
                    "info string yorkie book loaded : {}, 1 shared + 1 path-dependent entries",
                    path.display()
                )),
                "{notices:?}"
            );
        }
        common::hand_back(&out);
        return;
    }
    // A process runs one client, and what a process allocates once would be
    // counted in its first game's replies: each game is a process of its own.
    let with_book = common::run_part(NAME, "book");
    let without = common::run_part(NAME, "without");
    assert_eq!(
        bestmove_lines(&with_book),
        bestmove_lines(&without),
        "a book the game never hits leaves every reply as it was"
    );
    let replies = OPPONENT.len() + 1;
    let (with_book, without) = (reply_allocations(&with_book), reply_allocations(&without));
    assert_eq!(with_book.len(), replies, "one count per reply");
    assert_eq!(without.len(), replies, "one count per reply");
    for (reply, (with_book, without)) in with_book.iter().zip(&without).enumerate() {
        assert!(
            with_book <= without,
            "reply {reply}: {with_book} allocations with the yorkie book, {without} without"
        );
    }
}
