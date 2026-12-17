//! Games that open with a fixed preamble: four king moves, `5i5h 5a5b 5h5i
//! 5b5a`, which return the board to the initial position, so the first position
//! the engine is asked about is the initial board at ply 5. The preamble arrives
//! as ordinary moves of the game the server offers.
//!
//! Every setting these tests rely on is named and checked in the test that
//! relies on it, rather than taken on trust from whichever config the build
//! read. The yorkie books are named per session through the test server's
//! options ([`common::server::Options`]); the network is the synthetic
//! all-zero one ([`common::stage_configured_eval_dir`]).
//!
//! The `.ybb` book a session reads is fixed when the engine is built, and the
//! test configs build none, so where the yorkie book and a `.ybb` book meet,
//! the probe the engine runs for a move is driven directly, with its settings
//! spelled out.
//!
//! A process runs one client — the client's log takes one file for the rest
//! of the process — so each test that starts one runs in a process of its own
//! ([`common::in_own_process`]).

mod common;

use std::path::PathBuf;

use common::server::{Options, TestServer, clocks};
use common::{
    TEST_BOOK_SEED, TempDir, YkEntry, bestmove_lines, in_own_process, last_reply_searched, legal,
    serial_session, stage_configured_eval_dir, startpos_after, write_ybb, yorkie_book_bytes,
};
use yorkie_protocol::config;
use yorkie_search::book::{BookConfig, GAME_PATH, GAME_PATH_LEN, Prng, probe_book};
use yorkie_state::{Move, PackedSfen, Position, sfen_pack};
use yorkie_storage::{Book, YorkieBook};

/// The four king moves a server plays before the game proper.
const PREAMBLE: [&str; 4] = ["5i5h", "5a5b", "5h5i", "5b5a"];

/// The preamble followed by `moves`.
fn after_preamble<'a>(moves: &[&'a str]) -> Vec<&'a str> {
    PREAMBLE
        .iter()
        .copied()
        .chain(moves.iter().copied())
        .collect()
}

/// The game `moves` as the arguments of a USI `position` command.
fn position(moves: &[&str]) -> String {
    if moves.is_empty() {
        "startpos".to_string()
    } else {
        format!("startpos moves {}", moves.join(" "))
    }
}

/// A client on the synthetic network, with the book seed fixed and the yorkie
/// books `books` in place of the configured ones.
fn start_with_yorkie_books(books: Vec<(PathBuf, u32)>) -> TestServer {
    stage_configured_eval_dir();
    TestServer::start(Options {
        book_seed: Some(TEST_BOOK_SEED),
        yorkie_books: Some(books),
        ..Options::default()
    })
}

/// A new game from the game `moves`, on a clock of ten seconds a side and no
/// byoyomi: the transcript of the client's move.
fn play_out(server: &mut TestServer, moves: &[&str]) -> String {
    server.position(&position(moves));
    server.search(None, Some(&clocks(10_000, 10_000, [0, 0], 0)))
}

/// [`play_out`], and the move the client played.
fn play(server: &mut TestServer, moves: &[&str]) -> String {
    let out = play_out(server, moves);
    let played = bestmove_lines(&out);
    assert_eq!(played.len(), 1, "{out}");
    played[0].to_string()
}

fn write(dir: &TempDir, name: &str, bytes: &[u8]) -> std::path::PathBuf {
    let path = dir.path().join(name);
    std::fs::write(&path, bytes).expect("write book");
    path
}

/// The settings that let a loaded yorkie book answer for a move: the book is
/// consulted at all, and never skipped at random.
fn require_book_is_consulted() {
    // A run-time check rather than a `const` one: a build of another config
    // fails this test alone, not the whole binary.
    if !config::USI_OWN_BOOK {
        panic!("these sessions need `usi_own_book = true`");
    }
    assert_eq!(
        config::BOOK_IGNORE_RATE,
        0,
        "these sessions need `book_ignore_rate = 0`"
    );
}

/// The setting that leaves a session with no `.ybb` book.
fn require_no_ybb_book() {
    assert_eq!(
        config::BOOK_FILE,
        "no_book",
        "these sessions need `book_file = \"no_book\"`"
    );
}

/// The preamble returns the board to the initial position, side to move
/// included; only the ply differs.
#[test]
fn the_preamble_returns_to_the_initial_board_at_ply_5() {
    let start = Position::startpos();
    let after = startpos_after(&PREAMBLE);
    assert_eq!(sfen_pack(&after), sfen_pack(&start));
    assert_eq!(start.ply(), 1);
    assert_eq!(after.ply(), 5);
}

/// A shared entry for the initial board answers at ply 5, behind the preamble,
/// as it does at ply 1.
#[cfg_attr(miri, ignore)]
#[test]
fn a_shared_yorkie_book_entry_for_the_initial_board_answers_after_the_preamble() {
    require_book_is_consulted();
    require_no_ybb_book();
    let _session = serial_session();
    if !in_own_process(
        "a_shared_yorkie_book_entry_for_the_initial_board_answers_after_the_preamble",
    ) {
        return;
    }
    let dir = TempDir::new("preamble-shared");
    let shared: Vec<YkEntry<'_>> = vec![(&[], vec![("2g2f", 0)], vec![])];
    let path = write(&dir, "shared.ykb", &yorkie_book_bytes(&shared, &[]));

    let mut server = start_with_yorkie_books(vec![(path, 1)]);
    assert_eq!(play(&mut server, &[]), "2g2f");
    assert_eq!(play(&mut server, &PREAMBLE), "2g2f");
    server.finish();
}

/// The entry's answer, a king step.
const PATH_DEPENDENT_MOVE: &str = "5a4b";

/// A path-dependent entry whose support is a position reached after the
/// preamble applies in a game that passed through that position, and not in
/// one that reaches the entry's position by a transposition that skips it.
#[cfg_attr(miri, ignore)]
#[test]
fn a_path_dependent_yorkie_book_entry_applies_once_its_support_occurred_after_the_preamble() {
    require_book_is_consulted();
    require_no_ybb_book();
    let _session = serial_session();
    if !in_own_process(
        "a_path_dependent_yorkie_book_entry_applies_once_its_support_occurred_after_the_preamble",
    ) {
        return;
    }
    let dir = TempDir::new("preamble-pathdep");
    let target = after_preamble(&["7g7f", "3c3d", "2g2f"]);
    let support = after_preamble(&["7g7f"]);
    let pathdep: Vec<YkEntry<'_>> = vec![(&target, vec![(PATH_DEPENDENT_MOVE, 0)], vec![&support])];
    let path = write(&dir, "pathdep.ykb", &yorkie_book_bytes(&[], &pathdep));

    let transposed = after_preamble(&["2g2f", "3c3d", "7g7f"]);
    assert_eq!(
        sfen_pack(&startpos_after(&transposed)),
        sfen_pack(&startpos_after(&target)),
        "both orders reach the entry's position"
    );
    let mut server = start_with_yorkie_books(vec![(path.clone(), 1)]);
    let loaded = format!(
        "info string yorkie book loaded : {}, 0 shared + 1 path-dependent entries",
        path.display()
    );
    assert!(server.notices().contains(&loaded), "{:?}", server.notices());
    assert_eq!(
        play(&mut server, &target),
        PATH_DEPENDENT_MOVE,
        "the support occurred"
    );
    let out = play_out(&mut server, &transposed);
    // A search may choose the entry's move too, so the miss is told by the
    // reply having been searched, not by the move it carries.
    assert!(
        last_reply_searched(&out, &transposed),
        "the support never occurred: {out}"
    );
    server.finish();
}

/// The `.ybb` selection settings, every one spelled out: the book is consulted
/// up to ply `book_moves`, never skipped, and no entry below is filtered away.
fn book_config(book_moves: i64) -> BookConfig {
    BookConfig {
        book_options_v2: false,
        narrow_book: false,
        book_moves,
        ignore_rate: 0,
        eval_diff: 30,
        eval_black_diff: 0,
        eval_white_diff: 0,
        eval_black_limit: 0,
        eval_white_limit: 0,
        depth_limit: 0,
        depth_black_limit: 0,
        depth_white_limit: 0,
        consider_move_count: false,
        #[cfg(feature = "verbose2")]
        pv_moves: 8,
        flipped_book: false,
        repetition_ply: 1,
        ignore_repeated_root: false,
        repeated_root_skip_moves: 0,
    }
}

/// The initial board in SFEN, at `ply`.
fn initial_board_at(ply: u16) -> String {
    format!("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - {ply}")
}

/// Every position the game `moves` reaches, the initial one included, as the
/// engine hands them to the yorkie book.
fn game_path(moves: &[&str]) -> Vec<PackedSfen> {
    (0..=moves.len())
        .map(|n| sfen_pack(&startpos_after(&moves[..n])))
        .collect()
}

/// What the probe the client runs for a move plays at the position the game `moves` reaches,
/// given the yorkie book `yorkie` and the `.ybb` book `ybb`, with the
/// ply-matching rule `ignore_book_ply` and the ply limit `book_moves`.
///
/// The game is written where the probe reads it, under `serial_session()`,
/// which every test of this binary that writes or reads it holds.
fn probe_game(
    moves: &[&str],
    yorkie: Option<&YorkieBook>,
    ybb: &Book,
    ignore_book_ply: bool,
    book_moves: i64,
) -> Option<Move> {
    let pos = startpos_after(moves);
    let _session = serial_session();
    for (i, position) in game_path(moves).into_iter().enumerate() {
        // SAFETY: the session lock keeps every other writer and reader out.
        unsafe { GAME_PATH[i] = position };
    }
    // SAFETY: as above.
    unsafe { GAME_PATH_LEN = moves.len() + 1 };
    probe_book(
        yorkie,
        std::slice::from_ref(ybb),
        ignore_book_ply,
        &pos,
        &book_config(book_moves),
        &mut Prng::new(TEST_BOOK_SEED),
    )
    .hit
    .map(|hit| hit.best)
}

/// [`probe_game`] at the position behind the preamble, consulting the `.ybb`
/// book up to ply 16.
fn probe_after_preamble(
    yorkie: Option<&YorkieBook>,
    ybb: &Book,
    ignore_book_ply: bool,
) -> Option<Move> {
    probe_game(&PREAMBLE, yorkie, ybb, ignore_book_ply, 16)
}

/// A `.ybb` book whose one entry is the initial board recorded at `ply`,
/// answering `7g7f`.
fn initial_board_ybb(dir: &TempDir, ply: u16) -> Book {
    let path = dir.path().join(format!("ply{ply}.ybb"));
    write_ybb(&path, &[(&initial_board_at(ply), vec![("7g7f", 0, 0)])]);
    Book::open_in_memory(&path).expect("open the .ybb book")
}

/// The move `usi` in the position behind the preamble.
fn preamble_move(usi: &str) -> Move {
    let pos = startpos_after(&PREAMBLE);
    yorkie_state::parse_usi_move(usi.as_bytes(), &pos).expect("legal move")
}

/// Behind the preamble, where the yorkie book and a `.ybb` book both answer the
/// initial board, the yorkie book's move is the one played; where only the
/// `.ybb` book answers, its move is. The `.ybb` book answers through an entry
/// recorded at ply 5 with the ply checked, and through an entry recorded at
/// ply 1 with the ply ignored.
#[cfg_attr(miri, ignore)]
#[test]
fn behind_the_preamble_the_yorkie_book_is_probed_ahead_of_the_ybb_book() {
    let dir = TempDir::new("preamble-ybb");
    let at_ply_5 = initial_board_ybb(&dir, 5);
    let at_ply_1 = initial_board_ybb(&dir, 1);

    let answering: Vec<YkEntry<'_>> = vec![(&[], vec![("2g2f", 0)], vec![])];
    let answering = YorkieBook::from_bytes(yorkie_book_bytes(&answering, &[]))
        .expect("a well-formed yorkie book");
    // A yorkie book with an entry, but none for the initial board.
    let silent: Vec<YkEntry<'_>> = vec![(&["5g5f"], vec![("8c8d", 0)], vec![])];
    let silent =
        YorkieBook::from_bytes(yorkie_book_bytes(&silent, &[])).expect("a well-formed yorkie book");

    let yorkie_move = preamble_move("2g2f");
    let ybb_move = preamble_move("7g7f");
    for (ybb, ignore_book_ply, what) in [
        (&at_ply_5, false, "a ply-5 entry, ply checked"),
        (&at_ply_1, true, "a ply-1 entry, ply ignored"),
    ] {
        assert_eq!(
            probe_after_preamble(Some(&answering), ybb, ignore_book_ply),
            Some(yorkie_move),
            "both books answer ({what}): the yorkie book's move"
        );
        assert_eq!(
            probe_after_preamble(Some(&silent), ybb, ignore_book_ply),
            Some(ybb_move),
            "only the .ybb book answers ({what}): its move"
        );
        assert_eq!(
            probe_after_preamble(None, ybb, ignore_book_ply),
            Some(ybb_move),
            "no yorkie book ({what}): the .ybb book's move"
        );
    }
    // The ply-1 entry is not the ply-5 position's while the ply is checked.
    assert_eq!(probe_after_preamble(None, &at_ply_1, false), None);
}

/// Behind the preamble, with the `.ybb` book consulted at every ply
/// (`book_moves = 10000`), an entry recorded for the initial board at ply 1
/// answers the initial board at ply 5 when the recorded ply is ignored
/// (`ignore_book_ply = true`), and misses when it is compared
/// (`ignore_book_ply = false`).
#[cfg_attr(miri, ignore)]
#[test]
fn behind_the_preamble_a_ply_1_ybb_entry_answers_only_with_ignore_book_ply() {
    let dir = TempDir::new("preamble-ignore-ply");
    let at_ply_1 = initial_board_ybb(&dir, 1);
    let ybb_move = preamble_move("7g7f");

    assert_eq!(
        probe_game(&PREAMBLE, None, &at_ply_1, true, 10_000),
        Some(ybb_move),
        "ignore_book_ply = true: the ply-1 entry answers at ply 5"
    );
    assert_eq!(
        probe_game(&PREAMBLE, None, &at_ply_1, false, 10_000),
        None,
        "ignore_book_ply = false: the ply-1 entry misses at ply 5"
    );
}

/// The preamble played five times over: twenty king moves that leave the
/// initial board at ply 21.
fn five_preambles() -> Vec<&'static str> {
    PREAMBLE.iter().copied().cycle().take(20).collect()
}

/// A `.ybb` entry is found at a game ply above 16 when the book is consulted at
/// every ply (`book_moves = 10000`), and not when it is consulted only up to
/// ply 16 (`book_moves = 16`) — whether the entry matches through its recorded
/// ply (`ignore_book_ply = false`, an entry recorded at ply 21) or regardless
/// of it (`ignore_book_ply = true`, an entry recorded at ply 1).
#[cfg_attr(miri, ignore)]
#[test]
fn a_ybb_entry_answers_past_ply_16_only_with_book_moves_10000() {
    let moves = five_preambles();
    let pos = startpos_after(&moves);
    assert_eq!(pos.ply(), 21);
    assert_eq!(sfen_pack(&pos), sfen_pack(&Position::startpos()));
    let ybb_move = yorkie_state::parse_usi_move("7g7f".as_bytes(), &pos).expect("legal move");

    let dir = TempDir::new("ybb-past-ply-16");
    for (ybb, ignore_book_ply, what) in [
        (
            initial_board_ybb(&dir, 21),
            false,
            "a ply-21 entry, ply checked",
        ),
        (
            initial_board_ybb(&dir, 1),
            true,
            "a ply-1 entry, ply ignored",
        ),
    ] {
        assert_eq!(
            probe_game(&moves, None, &ybb, ignore_book_ply, 10_000),
            Some(ybb_move),
            "book_moves = 10000 ({what}): found at ply 21"
        );
        assert_eq!(
            probe_game(&moves, None, &ybb, ignore_book_ply, 16),
            None,
            "book_moves = 16 ({what}): not consulted at ply 21"
        );
    }
}

/// Whether `reply` is a legal move in the position the game `moves` reaches.
fn is_legal_after(moves: &[&str], reply: &str) -> bool {
    let pos = startpos_after(moves);
    yorkie_state::parse_usi_move(reply.as_bytes(), &pos).is_ok_and(|mv| legal(&pos).contains(&mv))
}

/// With no book at all, a game behind the preamble is searched and answered
/// with a legal move — not a resignation, not a win declaration — for the side
/// to move at ply 5, and, one move later, for the other side.
#[cfg_attr(miri, ignore)]
#[test]
fn without_a_book_a_game_behind_the_preamble_searches_a_legal_move_for_either_side() {
    require_no_ybb_book();
    let _session = serial_session();
    if !in_own_process(
        "without_a_book_a_game_behind_the_preamble_searches_a_legal_move_for_either_side",
    ) {
        return;
    }

    let black = PREAMBLE.to_vec();
    let white = after_preamble(&["7g7f"]);
    let mut server = start_with_yorkie_books(Vec::new());
    assert!(
        !server
            .notices()
            .iter()
            .any(|n| n.starts_with("info string yorkie book loaded")),
        "no yorkie book: {:?}",
        server.notices()
    );
    for (moves, side) in [(&black, "black"), (&white, "white")] {
        let reply = play(&mut server, moves);
        assert_ne!(reply, "resign", "{side}");
        assert_ne!(reply, "win", "{side}");
        assert!(
            is_legal_after(moves, &reply),
            "{side}: `{reply}` is not a legal move"
        );
    }
    server.finish();
}

/// What the `.ybb` book alone plays at the position the game `moves` reaches,
/// with the repeated-root check on and the game's first `skip_moves` moves
/// left out of it. The book is consulted at every ply, and its entries match
/// whatever ply they were recorded at.
fn probe_repeated_root(moves: &[&str], ybb: &Book, skip_moves: usize) -> Option<Move> {
    let pos = startpos_after(moves);
    let config = BookConfig {
        ignore_repeated_root: true,
        repeated_root_skip_moves: skip_moves,
        ..book_config(10_000)
    };
    probe_book(
        None,
        std::slice::from_ref(ybb),
        true,
        &pos,
        &config,
        &mut Prng::new(TEST_BOOK_SEED),
    )
    .hit
    .map(|hit| hit.best)
}

/// The move `usi` in the position the game `moves` reaches.
fn move_after(moves: &[&str], usi: &str) -> Move {
    yorkie_state::parse_usi_move(usi.as_bytes(), &startpos_after(moves)).expect("legal move")
}

/// Behind the preamble the initial board has occurred twice in the game: as
/// its starting position and after the preamble's last
/// move. With the preamble's four moves left out, the second is the first
/// occurrence and the `.ybb` entry for the initial board is played; with
/// nothing left out, the root is a repeated one and the book stands aside.
#[cfg_attr(miri, ignore)]
#[test]
fn a_preamble_left_out_is_not_a_repeated_root_for_the_ybb_book() {
    let dir = TempDir::new("preamble-repeated-root");
    let ybb = initial_board_ybb(&dir, 1);

    assert_eq!(
        probe_repeated_root(&PREAMBLE, &ybb, 4),
        Some(preamble_move("7g7f")),
        "skip 4: the initial board behind the preamble is played from the book"
    );
    assert_eq!(
        probe_repeated_root(&PREAMBLE, &ybb, 0),
        None,
        "skip 0: the initial board behind the preamble is a repeated root"
    );
}

/// With the preamble left out, a position that recurs in the game proper is
/// still a repeated root: here the position after `7g7f 3c3d`, reached again
/// by four rook moves.
#[cfg_attr(miri, ignore)]
#[test]
fn a_repetition_in_the_game_proper_is_a_repeated_root_with_the_preamble_left_out() {
    let dir = TempDir::new("game-proper-repeated-root");
    let path = dir.path().join("opened.ybb");
    write_ybb(
        &path,
        &[(
            "lnsgkgsnl/1r5b1/pppppp1pp/6p2/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b - 1",
            vec![("2g2f", 0, 0)],
        )],
    );
    let ybb = Book::open_in_memory(&path).expect("open the .ybb book");

    let opened = after_preamble(&["7g7f", "3c3d"]);
    assert_eq!(
        probe_repeated_root(&opened, &ybb, 4),
        Some(move_after(&opened, "2g2f")),
        "the first occurrence is played from the book"
    );

    let repeated = after_preamble(&["7g7f", "3c3d", "2h3h", "8b7b", "3h2h", "7b8b"]);
    assert_eq!(
        sfen_pack(&startpos_after(&repeated)),
        sfen_pack(&startpos_after(&opened))
    );
    assert_eq!(
        probe_repeated_root(&repeated, &ybb, 4),
        None,
        "the second occurrence is a repeated root"
    );
}

/// The initial board reached again in the game proper is a repeated root with
/// the preamble left out: the position the preamble ends on counts once, as
/// the first occurrence.
#[cfg_attr(miri, ignore)]
#[test]
fn the_initial_board_reached_again_after_the_preamble_is_a_repeated_root() {
    let dir = TempDir::new("initial-board-again");
    let ybb = initial_board_ybb(&dir, 1);

    let again = after_preamble(&["2h3h", "8b7b", "3h2h", "7b8b"]);
    assert_eq!(
        sfen_pack(&startpos_after(&again)),
        sfen_pack(&Position::startpos())
    );
    assert_eq!(
        probe_repeated_root(&again, &ybb, 4),
        None,
        "the end of the preamble is an earlier occurrence"
    );
    // With the game proper's first four moves left out too, only the initial
    // board they end on counts, and the book answers it.
    assert_eq!(
        probe_repeated_root(&again, &ybb, 8),
        Some(move_after(&again, "7g7f"))
    );
}
