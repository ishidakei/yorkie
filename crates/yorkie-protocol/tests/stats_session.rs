//! The per-reply statistics line, from the outside: where it sits in what the
//! engine writes about a reply and what one reply's number covers.
//!
//! Each test plays the engine's CSA client from the test server in this process
//! (`common::server`). The transcript the server returns for a reply is what
//! the client logged about it — the search's `info` lines, then the
//! statistics line the client logs once the move is sent — followed by the
//! move as a `bestmove` line.
//!
//! Gated on `verbose1`, which is the feature that installs the counting
//! allocator and writes the line at all; a build without it is covered by
//! `info_gating.rs`, which pins that no such line appears.
//!
//! Beside `alloc` the line counts what the searches of the interval did —
//! `nodes`, `tt_update`, `eval_dup`, `evals` and `eval_tt_hits` — and leaves
//! out any of them that is zero, as a reply that ran no search shows.
//!
//! The line is written by taking the counter, so what the previous reply
//! reported can never be reported again — the two numbers below being drawn from
//! two separate intervals is the observable form of that.
//!
//! The three items a `verbose3` build adds — the value marks of the score the
//! reply rests on — are in the `value_marks` module at the end, gated on that
//! feature.

#![cfg(feature = "verbose1")]

mod common;

use common::server::{Limit, TestServer, clocks};
use common::stage_configured_eval_dir;
use yorkie_usi::clock::Clocks;

const STATS_PREFIX: &str = "info string stats ";

/// The `key=value` items of an `info string stats` line, or `None` for any
/// other line.
fn stats_items(line: &str) -> Option<Vec<&str>> {
    Some(line.strip_prefix(STATS_PREFIX)?.split(' ').collect())
}

/// The six counted items, in the order the line writes them.
const COUNT_KEYS: [&str; 6] = [
    "alloc",
    "nodes",
    "tt_update",
    "eval_dup",
    "evals",
    "eval_tt_hits",
];

/// The value of the `key` item on the statistics line `line`. An omitted item
/// is a zero one.
fn stats_count(line: &str, key: &str) -> u64 {
    let items = stats_items(line).unwrap_or_else(|| panic!("{line:?} is no statistics line"));
    items
        .iter()
        .find_map(|item| item.strip_prefix(key)?.strip_prefix('='))
        .map_or(0, |n| {
            n.parse()
                .unwrap_or_else(|e| panic!("{line:?} must carry a count for {key}: {e}"))
        })
}

/// The `(index, alloc count)` of every `info string stats` line in `out`.
fn stats_lines(out: &str) -> Vec<(usize, u64)> {
    out.lines()
        .enumerate()
        .filter(|(_, l)| l.starts_with(STATS_PREFIX))
        .map(|(i, l)| (i, stats_count(l, "alloc")))
        .collect()
}

/// The counted items of a statistics line, as `(key, value)` in the order they
/// were written.
fn counted_items(line: &str) -> Vec<(&str, &str)> {
    stats_items(line)
        .unwrap_or_else(|| panic!("{line:?} is no statistics line"))
        .into_iter()
        .filter_map(|item| item.split_once('='))
        .filter(|(key, _)| COUNT_KEYS.contains(key))
        .collect()
}

fn bestmove_indices(out: &str) -> Vec<usize> {
    out.lines()
        .enumerate()
        .filter(|(_, l)| l.starts_with("bestmove "))
        .map(|(i, _)| i)
        .collect()
}

/// The statistics line of the one reply in `out`.
fn the_stats_line(out: &str) -> &str {
    out.lines()
        .find(|l| l.starts_with(STATS_PREFIX))
        .unwrap_or_else(|| panic!("a statistics line must be in:\n{out}"))
}

/// A game with a second of byoyomi and no main time on either side.
fn one_second_byoyomi() -> Clocks {
    clocks(0, 0, [0, 0], 1000)
}

/// Start a client on the synthetic network and search `position` (the
/// arguments of a USI `position` command) in a new game under `limit`, or a
/// second of byoyomi when that is `None`; the session's transcript.
fn searched(position: &str, limit: Option<Limit>) -> String {
    stage_configured_eval_dir();
    let mut server = TestServer::start_default();
    server.position(position);
    let out = match limit {
        Some(limit) => server.search_limited(limit),
        None => server.search(None, Some(&one_second_byoyomi())),
    };
    server.finish();
    out
}

/// How many blocks the test allocates on its own thread between two replies:
/// far more than one reply of a one-second search allocates anywhere in the
/// process.
const PLANTED_BLOCKS: u64 = 1_000_000;

/// The first legal move in `pos`, as a USI move.
fn any_legal_move(pos: &yorkie_state::Position) -> String {
    let moves = common::legal(pos);
    common::server::usi_text(*moves.first().expect("the game goes on"))
}

/// Each reply ends the interval its statistics line reports, and the next
/// reply's interval starts there. A new game starts one too: what setting the
/// game up allocated is counted against no reply.
///
/// The `alloc` count is the whole process's: in this test that is the client's
/// session thread, its search workers, and the test server's own thread, which
/// allocates as it reads the client's log — so a count of zero is not what a
/// reply can show here, whatever the engine allocates. What the test pins
/// instead is which interval a block is counted in. Three replies of one game,
/// each to a second of byoyomi, are compared: the blocks the test allocates
/// itself between the first reply and the second are counted by the second
/// and by no other, so the second count holds all of them and the first and
/// the third fall short of their number.
///
/// The counts are the whole process's, so the test runs in a process that runs
/// it alone ([`common::in_own_process`]).
#[cfg_attr(miri, ignore)]
#[test]
fn every_reply_reports_the_allocations_of_its_own_interval() {
    if !common::in_own_process("every_reply_reports_the_allocations_of_its_own_interval") {
        return;
    }
    let _session = common::serial_session();
    stage_configured_eval_dir();
    let mut server = TestServer::start_default();
    server.position("startpos moves 7g7f 3c3d");
    let mut pos = common::startpos_after(&["7g7f", "3c3d"]);
    let mut replies = Vec::new();
    let mut out = server.search_and_keep(None, Some(&one_second_byoyomi()));
    for reply in 0..3 {
        let played = common::bestmove_lines(&out)
            .last()
            .map(|m| m.to_string())
            .unwrap_or_else(|| panic!("a reply in:\n{out}"));
        replies.push(out);
        if reply == 2 {
            break;
        }
        let m = yorkie_state::parse_usi_move(played.as_bytes(), &pos)
            .unwrap_or_else(|_| panic!("{played} is a move"));
        pos.do_move(m);
        let answer = any_legal_move(&pos);
        let m = yorkie_state::parse_usi_move(answer.as_bytes(), &pos).expect("a legal move");
        pos.do_move(m);
        if reply == 0 {
            for i in 0..PLANTED_BLOCKS {
                drop(std::hint::black_box(Box::new(i)));
            }
        }
        out = server.reply(&answer, 0, 0);
    }
    server.finish();

    let mut counts = Vec::new();
    for out in &replies {
        let bestmoves = bestmove_indices(out);
        assert_eq!(bestmoves.len(), 1, "expected one reply in:\n{out}");
        let stats = stats_lines(out);
        assert_eq!(
            stats.len(),
            1,
            "expected one statistics line per reply in:\n{out}"
        );
        let (stats_at, count) = stats[0];
        assert_eq!(
            stats_at + 1,
            bestmoves[0],
            "the statistics line must be the line immediately before its \
             bestmove in:\n{out}"
        );
        counts.push(count);
    }
    assert!(
        counts[1] >= PLANTED_BLOCKS,
        "the second reply counts the {PLANTED_BLOCKS} blocks allocated before it, \
         got {counts:?} in:\n{replies:?}"
    );
    assert!(
        counts[0] < PLANTED_BLOCKS && counts[2] < PLANTED_BLOCKS,
        "the first and the third reply count only their own intervals, \
         got {counts:?} in:\n{replies:?}"
    );
}

/// A reply that searched reports what its search did: nodes searched and
/// entries written. Every item the line carries is a non-zero count, in the
/// line's order — a zero one is left out rather than written.
#[cfg_attr(miri, ignore)]
#[test]
fn a_searched_reply_reports_its_nodes_and_table_updates() {
    if !common::in_own_process("a_searched_reply_reports_its_nodes_and_table_updates") {
        return;
    }
    let _session = common::serial_session();
    let out = searched("startpos moves 7g7f 3c3d", None);
    let line = the_stats_line(&out);

    assert!(stats_count(line, "nodes") > 0, "{line:?} in:\n{out}");
    assert!(stats_count(line, "tt_update") > 0, "{line:?} in:\n{out}");

    let items = counted_items(line);
    let mut order = items
        .iter()
        .map(|(key, _)| COUNT_KEYS.iter().position(|k| k == key));
    assert!(
        order.clone().is_sorted(),
        "the counted items come in the order {COUNT_KEYS:?}, got {line:?}"
    );
    assert!(
        order.all(|at| at.is_some()),
        "only known items, got {line:?}"
    );
    for (key, value) in items {
        assert_ne!(value, "0", "a zero {key} is omitted, got {line:?}");
    }
}

/// With one search thread, the reply's `nodes` is the count the search's own
/// last `info` line reported: a search that completes its depth prints its
/// last line when it has searched every node, and the statistics line reports
/// every search of the interval, which here is that one. A search stopped
/// inside an iteration prints that iteration no line, and does not print the
/// completed iteration's line a second time, so its last line can carry fewer
/// nodes than the search. The search here is one ply deep, which completes in
/// a few hundred nodes with the three PVs of `configs/test-limits.toml`, inside
/// that config's cap of 3000 (`config::NODES_LIMIT`); two plies with three PVs
/// do not.
#[cfg(feature = "verbose2")]
#[cfg_attr(miri, ignore)]
#[test]
fn a_single_threaded_replys_nodes_are_its_last_info_lines() {
    if !common::in_own_process("a_single_threaded_replys_nodes_are_its_last_info_lines") {
        return;
    }
    use yorkie_protocol::config;

    assert_eq!(config::THREADS, 1, "this pins a single-threaded search");
    let _session = common::serial_session();
    let out = searched("startpos moves 7g7f 3c3d", Some(Limit::Depth(1)));

    let info_nodes = out
        .lines()
        .filter(|l| l.starts_with("info depth "))
        .filter_map(|l| {
            let mut words = l.split(' ');
            words.find(|w| *w == "nodes")?;
            words.next()?.parse::<u64>().ok()
        })
        .next_back()
        .unwrap_or_else(|| panic!("the search must report its nodes in:\n{out}"));
    let line = the_stats_line(&out);
    assert_eq!(stats_count(line, "nodes"), info_nodes, "in:\n{out}");
}

/// A searched reply counts the static evaluations its search made and the ones
/// it took from the table. With one search thread no other worker can write a
/// node's eval between its probe and its store, and this search leaves no other
/// way for a store to find one, so no store is a duplicate.
#[cfg_attr(miri, ignore)]
#[test]
fn a_single_threaded_reply_counts_its_evaluations_and_no_duplicate() {
    if !common::in_own_process("a_single_threaded_reply_counts_its_evaluations_and_no_duplicate") {
        return;
    }
    use yorkie_protocol::config;

    assert_eq!(config::THREADS, 1, "this pins a single-threaded search");
    let _session = common::serial_session();
    // A fixed node count where the build accepts a search limit; a build
    // without `verbose2` refuses a game that asks for one, so there the search
    // is bounded by the clock.
    let limit = cfg!(feature = "verbose2").then_some(Limit::Nodes(20_000));
    let out = searched("startpos moves 7g7f 3c3d", limit);
    let line = the_stats_line(&out);
    assert!(line.contains(" evals="), "{line:?} in:\n{out}");
    assert!(line.contains(" eval_tt_hits="), "{line:?} in:\n{out}");
    assert!(
        stats_count(line, "evals") + stats_count(line, "eval_tt_hits") > 0,
        "{line:?} in:\n{out}"
    );
    assert!(!line.contains("eval_dup"), "{line:?} in:\n{out}");
}

/// A `dupstats` build's line also totals how the workers repeated each other's
/// work. With one search thread every store finds its own work or none, and no
/// node entry finds another worker inside its position, so every count that
/// names another worker is zero and left off the line.
#[cfg(feature = "dupstats")]
#[cfg_attr(miri, ignore)]
#[test]
fn a_single_threaded_reply_counts_its_stores_and_no_other_worker() {
    if !common::in_own_process("a_single_threaded_reply_counts_its_stores_and_no_other_worker") {
        return;
    }
    use yorkie_protocol::config;

    assert_eq!(config::THREADS, 1, "this pins a single-threaded search");
    let _session = common::serial_session();
    let out = searched("startpos moves 7g7f 3c3d", None);
    let line = the_stats_line(&out);
    for key in ["st_new", "pr_enter", "sp_searches", "sp_workers"] {
        assert!(stats_count(line, key) > 0, "{key} in {line:?}");
    }
    assert_eq!(stats_count(line, "sp_searches"), 1, "{line:?}");
    assert_eq!(stats_count(line, "sp_workers"), 1, "{line:?}");
    for key in [
        "st_deep_other",
        "st_there_other",
        "pr_deeper",
        "pr_equal",
        "pr_shallower",
        "dup_nodes",
        "sp_behind",
        "ow_shallow_other",
    ] {
        assert!(
            !line.contains(&format!(" {key}=")),
            "{key} must be zero in {line:?}"
        );
    }
}

/// White to move and checkmated: the gold on 5b, guarded by the pawn on 5c,
/// covers every square the king could step to. Black holds every other piece
/// of the set.
const WHITE_CHECKMATED: &str = "4k4/4G4/4P4/9/9/9/9/9/4K4 w 2R2B3G4S4N4L17P 1";

/// A reply that starts no search — the position has no move, so the client
/// resigns — still ends its interval with a statistics line.
#[cfg_attr(miri, ignore)]
#[test]
fn a_reply_that_starts_no_search_still_reports_its_interval() {
    if !common::in_own_process("a_reply_that_starts_no_search_still_reports_its_interval") {
        return;
    }
    let _session = common::serial_session();
    let out = searched(&format!("sfen {WHITE_CHECKMATED}"), None);
    let bestmoves = bestmove_indices(&out);
    assert_eq!(bestmoves.len(), 1, "expected one reply in:\n{out}");
    assert!(out.ends_with("bestmove resign\n"), "{out}");
    let stats = stats_lines(&out);
    assert_eq!(stats.len(), 1, "expected one statistics line in:\n{out}");
    assert_eq!(
        stats[0].0 + 1,
        bestmoves[0],
        "the statistics line must directly precede the bestmove in:\n{out}"
    );
    // No search ran, so its counts are zero and left off the line.
    let line = out.lines().nth(stats[0].0).expect("the statistics line");
    for key in ["nodes", "tt_update", "eval_dup", "evals", "eval_tt_hits"] {
        assert_eq!(stats_count(line, key), 0, "{line:?} in:\n{out}");
        assert!(!line.contains(key), "a zero {key} is omitted, got {line:?}");
    }
}

/// Below `verbose3` the line carries no mark and no cause, even for a reply
/// whose value a repetition judgement produced: the boxed-in king's one move
/// makes a repetition draw, which a `verbose3` build reports as `pathdep=1`
/// with the repeated position.
#[cfg(not(feature = "verbose3"))]
#[cfg_attr(miri, ignore)]
#[test]
fn below_verbose3_a_repetition_reply_carries_no_mark_and_no_cause() {
    if !common::in_own_process("below_verbose3_a_repetition_reply_carries_no_mark_and_no_cause") {
        return;
    }
    let _session = common::serial_session();
    let out = searched(
        "sfen 4k4/9/9/4P4/9/9/9/9/3LKL3 b 2R2B4G4S4N2L17P 1 moves 5i5h 5a5b 5h5i 5b5a 5i5h 5a5b 5h5i",
        None,
    );
    let bestmoves = bestmove_indices(&out);
    assert_eq!(bestmoves.len(), 1, "expected one reply in:\n{out}");
    let line = out
        .lines()
        .nth(bestmoves[0] - 1)
        .expect("a line before the reply");
    let items = stats_items(line).unwrap_or_else(|| panic!("{line:?} is the statistics line"));
    assert!(
        !items.iter().any(|item| item.starts_with("pathdep")),
        "no mark and no cause below verbose3, got {line:?}"
    );
}

/// The three items a `verbose3` build adds: what the value the reply rests on —
/// the score of the root move the engine plays — was derived through. A caller
/// recording the reply keeps them beside the move, so the positions a change of
/// repetition path, declaration rule or move limit would put back in doubt can
/// be searched again later.
#[cfg(feature = "verbose3")]
mod value_marks {
    use super::*;
    use yorkie_protocol::config;

    /// A Black rook checks a shuffling White king along the far file, and the
    /// four-ply cycle has already run twice, so White's escape back to 5a makes
    /// the position a fourfold one ply into the search. The perpetually-checking
    /// side loses that repetition, which makes the escape White's winning move
    /// and its value a repetition judgement's.
    const PERPETUAL_CHECK: &str = "4k4/R8/9/9/9/9/9/9/8K b R2B4G4S4N4L18P 1";
    const PERPETUAL_CYCLE: &str = "9b9a 5a5b 9a9b 5b5a 9b9a 5a5b 9a9b 5b5a 9b9a 5a5b 9a9b";

    /// Black's king on 5b with twelve pieces in the enemy field and two pawns
    /// in hand — 30 points, past either point rule's threshold — against a lone
    /// White king in the far corner, with Black to move. The reply is the
    /// declaration itself.
    const BLACK_TO_MOVE_AND_DECLARING: &str = "+R+R+B+B5/3GKG3/2SGSGSS1/9/9/9/9/9/8k b 2P4n4l16p 1";

    /// Two kings and three pawns a side, on files of their own, with six more
    /// pawns a side in hand for [`sixty_ply_game`] to drop from, and every other
    /// piece of the set in Black's hand.
    const PAWNS_AND_HANDS: &str = "4k4/9/ppp6/9/9/9/6PPP/9/4K4 b 2R2B4G4S4N4L6P6p 1";

    /// The ten moves one side plays on `file` in [`sixty_ply_game`]: the
    /// pawn there steps along `first` and promotes on its last rank, the first
    /// of the promotion zone; then a pawn dropped on the first rank of
    /// `second` — no unpromoted pawn of the side is left on the file — steps
    /// along it, to stop below the promoted one. Every other step stays out
    /// of the promotion zone.
    fn pawn_cycle(file: char, first: [char; 5], second: [char; 6]) -> Vec<String> {
        let step = |path: &[char], at: usize| format!("{file}{}{file}{}", path[at], path[at + 1]);
        let mut moves: Vec<String> = (0..3).map(|at| step(&first, at)).collect();
        moves.push(format!("{}+", step(&first, 3)));
        moves.push(format!("P*{file}{}", second[0]));
        moves.extend((0..5).map(|at| step(&second, at)));
        moves
    }

    /// Fifty-nine moves from [`PAWNS_AND_HANDS`], each a drop, a promotion or
    /// a pawn's step forward, which leave White to move at game ply 60 — past
    /// `configs/test-limits.toml`'s move limit, where every move the search
    /// can make draws by that rule. No move of the game can be undone, so no
    /// position of it can come again, in the game or in the search, and the
    /// reply rests on no repetition. A game's starting position carries no ply
    /// of its own, so the ply is reached by playing to it.
    fn sixty_ply_game() -> String {
        let black: Vec<String> = ['1', '2', '3']
            .into_iter()
            .flat_map(|file| {
                pawn_cycle(
                    file,
                    ['g', 'f', 'e', 'd', 'c'],
                    ['i', 'h', 'g', 'f', 'e', 'd'],
                )
            })
            .collect();
        let mut white: Vec<String> = ['9', '8', '7']
            .into_iter()
            .flat_map(|file| {
                pawn_cycle(
                    file,
                    ['c', 'd', 'e', 'f', 'g'],
                    ['a', 'b', 'c', 'd', 'e', 'f'],
                )
            })
            .collect();
        white.pop();
        assert_eq!((black.len(), white.len()), (30, 29));
        let mut moves = Vec::new();
        for (i, b) in black.iter().enumerate() {
            moves.push(b.as_str());
            if let Some(w) = white.get(i) {
                moves.push(w.as_str());
            }
        }
        moves.join(" ")
    }

    /// The statistics line that precedes the first `bestmove` of `out`, as its
    /// items.
    fn reply_items(out: &str) -> Vec<&str> {
        let at = out
            .lines()
            .position(|l| l.starts_with("bestmove "))
            .unwrap_or_else(|| panic!("a reply must be in:\n{out}"));
        let line = out.lines().nth(at - 1).expect("a line before the reply");
        stats_items(line)
            .unwrap_or_else(|| panic!("{line:?} must be the statistics line in:\n{out}"))
    }

    /// Whether `key` is one of the counts a `dupstats` build adds — how the
    /// search workers repeated each other's work, and what each one's search
    /// did with the table and in its move loop. No key is, in a build without
    /// it.
    fn is_dup_key(key: &str) -> bool {
        const TABLE_KEYS: [&str; 4] = ["tt_cut", "tt_deep_nocut", "tt_shallow", "tt_miss"];
        cfg!(feature = "dupstats")
            && (["st_", "pr_", "sp_", "ow_", "se_", "cut_"]
                .iter()
                .any(|p| key.starts_with(p))
                || TABLE_KEYS.contains(&key)
                || key == "cuts"
                || key == "dup_nodes"
                || key == "wt_replaced")
    }

    /// Whether the reply's statistics line carries each mark, in the order
    /// `pathdep`, `declrule`, `movelimit`.
    fn reply_marks(out: &str) -> [bool; 3] {
        let items = reply_items(out);
        ["pathdep=1", "declrule=1", "movelimit=1"].map(|item| items.contains(&item))
    }

    /// The reply's `pathdep` causes: the listed plies (empty when the item is
    /// left off) and whether `pathdep_open=1` is written.
    fn reply_causes(out: &str) -> (Vec<u32>, bool) {
        let items = reply_items(out);
        let plies = items
            .iter()
            .find_map(|item| item.strip_prefix("pathdep_plies="))
            .map_or_else(Vec::new, |list| {
                list.split(',')
                    .map(|n| n.parse().expect("a listed ply is a number"))
                    .collect()
            });
        (plies, items.contains(&"pathdep_open=1"))
    }

    /// The move of the first `bestmove` in `out`.
    fn played(out: &str) -> &str {
        out.lines()
            .find_map(|l| l.strip_prefix("bestmove "))
            .and_then(|rest| rest.split(' ').next())
            .unwrap_or_else(|| panic!("a reply must be in:\n{out}"))
    }

    /// Search `position` to depth 2 in a new game and return the transcript.
    fn depth_two(position: &str) -> String {
        searched(position, Some(Limit::Depth(2)))
    }

    /// The perpetual-check verdict: White's escape to 5a makes the position
    /// after the twelfth move, which stood last after the eighth — so the reply
    /// rests on that position, and on nothing else of the game.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_perpetual_check_names_the_position_it_repeats() {
        if !common::in_own_process("value_marks::a_perpetual_check_names_the_position_it_repeats") {
            return;
        }
        let _session = common::serial_session();
        let out = depth_two(&format!("sfen {PERPETUAL_CHECK} moves {PERPETUAL_CYCLE}"));
        assert_eq!(played(&out), "5b5a", "the escape wins, in:\n{out}");
        assert_eq!(
            reply_causes(&out),
            (vec![8], false),
            "the repeated position is the one after the eighth move, in:\n{out}"
        );
    }

    /// The draw: the two kings shuffle, White's boxed in on file 5 by Black's
    /// lances on files 4 and 6 and the pawn on 5d. Stepping back to 5a — its
    /// one move — makes the position that stood after the fourth move again,
    /// and the reply names that position.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_repetition_draw_names_the_position_it_repeats() {
        if !common::in_own_process("value_marks::a_repetition_draw_names_the_position_it_repeats") {
            return;
        }
        let _session = common::serial_session();
        let out = depth_two(
            "sfen 4k4/9/9/4P4/9/9/9/9/3LKL3 b 2R2B4G4S4N2L17P 1 moves 5i5h 5a5b 5h5i 5b5a 5i5h 5a5b 5h5i",
        );
        assert_eq!(played(&out), "5b5a", "White's one move, in:\n{out}");
        assert_eq!(reply_marks(&out), [true, false, false], "in:\n{out}");
        assert_eq!(reply_causes(&out), (vec![4], false), "in:\n{out}");
    }

    /// The inferior verdict, which compares hands, at a child of the root:
    /// Black dropped a pawn White's king took, and with the king's walk back
    /// to 5a the board would be the starting one again, Black to move and a
    /// pawn short of what it held there. Every earlier occurrence of a root
    /// child's board lies in the game before the root, and there the search
    /// does not take the inferior verdict, so the reply does not rest on that
    /// start, ply 0.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn an_inferior_recurrence_at_a_root_child_names_nothing() {
        if !common::in_own_process(
            "value_marks::an_inferior_recurrence_at_a_root_child_names_nothing",
        ) {
            return;
        }
        let _session = common::serial_session();
        let out = depth_two(
            "sfen 4k4/9/9/9/9/9/9/9/4K4 b 2R2B4G4S4N4L18P 1 moves P*5b 5a5b 5i5h 5b4a 5h5i",
        );
        let (plies, _) = reply_causes(&out);
        assert!(!plies.contains(&0), "in:\n{out}");
    }

    /// The superior verdict: White dropped a pawn Black's king took, and with
    /// both kings back the board is the starting one, Black to move with a pawn
    /// more than it held there. White, boxed in as in the draw above, has that
    /// step back as its one move, so the reply rests on the verdict and names
    /// the start, ply 0. The verdict's score is far below any resign
    /// threshold, so a config that resigns answers `resign` instead — which
    /// reports the same move's marks and causes.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_superior_recurrence_names_the_position_with_the_other_hands() {
        if !common::in_own_process(
            "value_marks::a_superior_recurrence_names_the_position_with_the_other_hands",
        ) {
            return;
        }
        let _session = common::serial_session();
        let out = depth_two(
            "sfen 4k4/9/9/4P4/9/9/9/9/3LKL3 b 2R2B4G4S4N2L16Pp 1 moves 5i4h P*5h 4h5h 5a5b 5h5i",
        );
        assert!(
            matches!(played(&out), "5b5a" | "resign"),
            "White's one move, or a resignation on its score, in:\n{out}"
        );
        assert_eq!(reply_marks(&out), [true, false, false], "in:\n{out}");
        assert_eq!(reply_causes(&out), (vec![0], false), "in:\n{out}");
    }

    /// A reply with no repetition behind it lists no cause either.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_reply_without_the_mark_lists_no_cause() {
        if !common::in_own_process("value_marks::a_reply_without_the_mark_lists_no_cause") {
            return;
        }
        let _session = common::serial_session();
        let out = depth_two("startpos moves 7g7f 3c3d");
        if reply_marks(&out)[0] {
            return;
        }
        let items = reply_items(&out);
        assert!(
            !items.iter().any(|item| item.starts_with("pathdep_")),
            "no cause without the mark, in:\n{out}"
        );
    }

    /// A reply whose move was chosen on a value a repetition judgement produced
    /// says so.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_repetition_behind_the_played_move_marks_the_reply() {
        if !common::in_own_process(
            "value_marks::a_repetition_behind_the_played_move_marks_the_reply",
        ) {
            return;
        }
        let _session = common::serial_session();
        let out = depth_two(&format!("sfen {PERPETUAL_CHECK} moves {PERPETUAL_CYCLE}"));
        assert_eq!(
            reply_marks(&out),
            [true, false, false],
            "the played move's value came through a repetition, in:\n{out}"
        );
    }

    /// `bestmove win` is the declaration rule's own outcome, so it carries that
    /// rule's mark.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_declaration_marks_the_reply_it_is() {
        if !common::in_own_process("value_marks::a_declaration_marks_the_reply_it_is") {
            return;
        }
        let _session = common::serial_session();
        let out = depth_two(&format!("sfen {BLACK_TO_MOVE_AND_DECLARING}"));
        assert!(
            out.contains("bestmove win\n"),
            "this position is declared, not searched, in:\n{out}"
        );
        assert_eq!(
            reply_marks(&out),
            [false, true, false],
            "a declaration reports the declaration rule, in:\n{out}"
        );
    }

    /// The move-limit draw, which only a build whose `MaxMovesToDraw` is below
    /// the game's ply can reach: `0` means unlimited, and under such a config
    /// the same search meets no rule at all.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_reply_past_the_move_limit_marks_it() {
        if !common::in_own_process("value_marks::a_reply_past_the_move_limit_marks_it") {
            return;
        }
        let _session = common::serial_session();
        let horizon = config::MAX_MOVES_TO_DRAW;
        let out = depth_two(&format!(
            "sfen {PAWNS_AND_HANDS} moves {}",
            sixty_ply_game()
        ));
        let expected = horizon != 0 && horizon < 60;
        assert_eq!(
            reply_marks(&out),
            [false, false, expected],
            "movelimit under MaxMovesToDraw {horizon}, in:\n{out}"
        );
    }

    /// A reply whose value met none of the three prints the line every build
    /// prints: the items exist, but an unset one is written no more than a zero
    /// count is.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_reply_that_met_no_rule_prints_the_line_unchanged() {
        if !common::in_own_process(
            "value_marks::a_reply_that_met_no_rule_prints_the_line_unchanged",
        ) {
            return;
        }
        let _session = common::serial_session();
        let out = depth_two("startpos");
        let items = reply_items(&out);
        assert!(
            items.iter().any(|item| item.starts_with("alloc=")),
            "the line carries its counts, in:\n{out}"
        );
        assert!(
            items.iter().all(|item| item
                .split_once('=')
                .is_some_and(|(key, _)| COUNT_KEYS.contains(&key) || is_dup_key(key))),
            "and nothing but its counts, in:\n{out}"
        );
    }
}
