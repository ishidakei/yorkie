//! The yorkie book's game path leaving out the first moves of each game's
//! position, for games whose server plays a fixed preamble first: four king
//! moves, `5i5h 5a5b 5h5i 5b5a`, which return the board to the initial
//! position.
//!
//! How many moves are left out is the compile-time `yorkie_book_path_skip_moves`
//! setting, so each session here names its own count through
//! [`common::server::Options::path_skip`], as it names its yorkie book through
//! [`common::server::Options::yorkie_books`]. The network is the synthetic
//! all-zero one ([`common::stage_configured_eval_dir`]).

mod common;

use common::server::{Options, TestServer, clocks};
use common::{
    TEST_BOOK_SEED, TempDir, YkEntry, bestmove_lines, last_reply_searched, serial_session,
    stage_configured_eval_dir, startpos_after, yorkie_book_bytes,
};
use yorkie_protocol::config;
use yorkie_state::sfen_pack;

/// The four king moves a server plays before the game proper.
const PREAMBLE: [&str; 4] = ["5i5h", "5a5b", "5h5i", "5b5a"];

/// The preamble's length: the count a tournament that plays it sets.
const PREAMBLE_SKIP: usize = PREAMBLE.len();

/// The preamble followed by `moves`.
fn after_preamble<'a>(moves: &[&'a str]) -> Vec<&'a str> {
    PREAMBLE
        .iter()
        .copied()
        .chain(moves.iter().copied())
        .collect()
}

/// The arguments of a USI `position` command for the game `moves`.
fn position(moves: &[&str]) -> String {
    if moves.is_empty() {
        "startpos".to_string()
    } else {
        format!("startpos moves {}", moves.join(" "))
    }
}

/// One game from the position `moves` reaches, under ten seconds a side; the
/// transcript of the client's reply.
fn play(server: &mut TestServer, moves: &[&str]) -> String {
    server.position(&position(moves));
    server.search(None, Some(&clocks(10_000, 10_000, [0, 0], 0)))
}

fn write(dir: &TempDir, name: &str, bytes: &[u8]) -> std::path::PathBuf {
    let path = dir.path().join(name);
    std::fs::write(&path, bytes).expect("write book");
    path
}

/// The settings that let a loaded yorkie book answer a game: the book is
/// consulted at all, never skipped at random, and no `.ybb` book stands behind
/// it.
fn require_book_settings() {
    // A run-time check rather than a `const` one: a build of another config
    // fails these tests alone, not the whole binary.
    if !config::USI_OWN_BOOK {
        panic!("these sessions need `usi_own_book = true`");
    }
    assert_eq!(
        config::BOOK_IGNORE_RATE,
        0,
        "these sessions need `book_ignore_rate = 0`"
    );
    assert_eq!(
        config::BOOK_FILE,
        "no_book",
        "these sessions need `book_file = \"no_book\"`"
    );
}

/// The entries' answer, a king step.
const PATH_DEPENDENT_MOVE: &str = "5a4b";

/// The game the path-dependent entries below sit at the end of.
fn target() -> Vec<&'static str> {
    after_preamble(&["7g7f", "3c3d", "2g2f"])
}

/// One game, [`target`], played from a single path-dependent entry at its end
/// whose support is the position `support` reaches, with the first
/// `skip_moves` moves of the game's position left out of the game path.
/// Returns the move played and whether a search, rather than the entry, chose
/// it.
fn play_with_support(support: &[&str], skip_moves: usize) -> (String, bool) {
    let dir = TempDir::new(&format!("path-skip-{}-{skip_moves}", support.len()));
    let target = target();
    let pathdep: Vec<YkEntry<'_>> = vec![(&target, vec![(PATH_DEPENDENT_MOVE, 0)], vec![support])];
    let path = write(&dir, "pathdep.ykb", &yorkie_book_bytes(&[], &pathdep));
    let mut server = TestServer::start(Options {
        book_seed: Some(TEST_BOOK_SEED),
        yorkie_books: Some(vec![(path.clone(), 1)]),
        path_skip: Some(skip_moves),
        ..Options::default()
    });
    let out = play(&mut server, &target);
    let searched = last_reply_searched(&out, &target);
    let notices = server.notices();
    server.finish();
    assert!(
        notices.contains(&format!(
            "info string yorkie book loaded : {}, 0 shared + 1 path-dependent entries",
            path.display()
        )),
        "{notices:?}"
    );
    let played = bestmove_lines(&out);
    assert_eq!(played.len(), 1, "{out}");
    (played[0].to_string(), searched)
}

/// [`play_with_support`] in a process of its own, a process runs one client:
/// the test named `test` run again as the part `skip_moves`, which plays the
/// game ([`played_apart`]) and hands back its result.
fn play_apart(test: &str, skip_moves: usize) -> (String, bool) {
    let handed = common::run_part(test, &skip_moves.to_string());
    let (played, searched) = handed
        .split_once(' ')
        .expect("the move and whether searched");
    (played.to_string(), searched == "true")
}

/// In a process [`play_apart`] started for the test named `test`, play its
/// game from `support` and hand back the result. Whether this is such a
/// process.
fn played_apart(test: &str, support: &[&str]) -> bool {
    let Some(part) = common::this_part(test) else {
        return false;
    };
    let _session = serial_session();
    stage_configured_eval_dir();
    let (played, searched) = play_with_support(support, part.parse().expect("a move count"));
    common::hand_back(&format!("{played} {searched}"));
    true
}

/// With the preamble left out, an entry whose support is a position only the
/// preamble passes through — the one after `5i5h` — does not apply; with
/// nothing left out it does.
#[cfg_attr(miri, ignore)]
#[test]
fn a_support_inside_the_preamble_counts_only_when_nothing_is_skipped() {
    const NAME: &str = "a_support_inside_the_preamble_counts_only_when_nothing_is_skipped";
    let support = ["5i5h"];
    if played_apart(NAME, &support) {
        return;
    }
    require_book_settings();
    assert_ne!(
        sfen_pack(&startpos_after(&support)),
        sfen_pack(&startpos_after(&target()[..PREAMBLE_SKIP])),
        "the support is not the board the preamble ends on"
    );

    // A search may choose the entry's move too, so the miss is told by the
    // reply having been searched, not by the move it carries.
    assert!(
        play_apart(NAME, PREAMBLE_SKIP).1,
        "a preamble position does not count once the preamble is skipped"
    );
    assert_eq!(
        play_apart(NAME, 0).0,
        PATH_DEPENDENT_MOVE,
        "with nothing skipped every position of the game counts"
    );
}

/// With the preamble left out, an entry whose support is a position reached
/// after the preamble still applies.
#[cfg_attr(miri, ignore)]
#[test]
fn a_support_after_the_preamble_counts_when_the_preamble_is_skipped() {
    if !common::in_own_process("a_support_after_the_preamble_counts_when_the_preamble_is_skipped") {
        return;
    }
    require_book_settings();
    let _session = serial_session();
    stage_configured_eval_dir();
    let support = after_preamble(&["7g7f"]);
    assert_eq!(
        play_with_support(&support, PREAMBLE_SKIP).0,
        PATH_DEPENDENT_MOVE,
        "the support occurred after the preamble"
    );
}

/// A shared entry reads no game path, so it answers at the end of the
/// preamble, and after it, whether the preamble is left out or not.
#[cfg_attr(miri, ignore)]
#[test]
fn a_shared_entry_answers_whatever_is_skipped() {
    const NAME: &str = "a_shared_entry_answers_whatever_is_skipped";
    let Some(part) = common::this_part(NAME) else {
        // A process runs one client: each count is a process of its own.
        require_book_settings();
        for skip_moves in [0, PREAMBLE_SKIP] {
            let played = common::run_part(NAME, &skip_moves.to_string());
            assert_eq!(played, "2g2f 8h2b+", "skipping {skip_moves} moves");
        }
        return;
    };
    let skip_moves: usize = part.parse().expect("a move count");
    let _session = serial_session();
    stage_configured_eval_dir();
    let dir = TempDir::new("path-skip-shared");
    let after_two = after_preamble(&["7g7f", "3c3d"]);
    let shared: Vec<YkEntry<'_>> = vec![
        (&[], vec![("2g2f", 0)], vec![]),
        (&after_two, vec![("8h2b+", 0)], vec![]),
    ];
    let path = write(&dir, "shared.ykb", &yorkie_book_bytes(&shared, &[]));

    let mut server = TestServer::start(Options {
        book_seed: Some(TEST_BOOK_SEED),
        yorkie_books: Some(vec![(path.clone(), 1)]),
        path_skip: Some(skip_moves),
        ..Options::default()
    });
    let mut out = play(&mut server, &PREAMBLE);
    out += &play(&mut server, &after_two);
    server.finish();
    common::hand_back(&bestmove_lines(&out).join(" "));
}
