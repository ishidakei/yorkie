//! Search parity on a position where the entering-king declaration arises
//! inside the search.
//!
//! Black's king has entered and Black holds the points to declare, but has one
//! piece too few in the enemy camp. A silver one step outside it completes the
//! count, and White has drops to check with, which keep a declaring side from
//! declaring. So the search meets declaring positions below the root in both
//! the main search and the quiescence search, stores the declaration wins in
//! the transposition table, and reads them back.
//!
//! Runs the `go depth` root search ([`QSearch::run_root`]) against the
//! reference-captured fixtures under `tests/fixtures/search-declaration/` and
//! asserts **bestmove, score, and nodes** as one set. The fixtures were
//! captured under the reference's default entering-king rule, the CSA 27-point
//! rule, with Threads=1, no book and `usinewgame` before each position, and the
//! test needs a build whose `entering_king_rule` is `"CSARule27"`. Skipped
//! with a notice when `nn.bin` is absent.
//!
//! Not compiled under `tt-entry16`, for the reason the other parity tests give:
//! that layout keeps two entries in a cluster instead of three, which changes
//! which position a full cluster keeps, and the fixtures are the reference's
//! numbers.

#![cfg(not(feature = "tt-entry16"))]

use std::path::PathBuf;

use serde::Deserialize;
use yorkie_search::{EnteringKingConfig, QSearch, RootKind, declaration_win};
mod text_str;

use text_str::{format_usi_move, parse_sfen, parse_usi_move};
use yorkie_state::{Move, Position};
use yorkie_storage::TranspositionTable;

/// `VALUE_MATE`.
const VALUE_MATE: i32 = 32000;
/// `VALUE_TB_WIN_IN_MAX_PLY`: the `is_decisive` threshold.
const VALUE_TB_WIN_IN_MAX_PLY: i32 = VALUE_MATE - 246;
/// `Eval::PawnValue` (`NormalizeToPawnValue`).
const PAWN_VALUE: i32 = 90;

/// Each fixture, with a line from its root to a position where the side to
/// move declares.
const FIXTURES: &[(&str, &[&str])] = &[("one-piece-short.json", &["3d2c+", "5i5h"])];

#[derive(Debug, Deserialize)]
struct FixtureJson {
    sfen: String,
    #[serde(default)]
    moves: Vec<String>,
    depth: i32,
    bestmove: String,
    score: ScoreJson,
    nodes: u64,
    /// The principal variation (desirable but not gated).
    #[serde(default)]
    pv: Vec<String>,
}

/// Fixture score: exactly one of `cp` or `mate` is present.
#[derive(Debug, Deserialize, PartialEq)]
struct ScoreJson {
    #[serde(default)]
    cp: Option<i32>,
    #[serde(default)]
    mate: Option<i32>,
}

fn nn_bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../eval/nn.bin")
}

fn load_fixture(name: &str) -> FixtureJson {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/search-declaration")
        .join(name);
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read fixture {}: {e}", path.display()));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse fixture {name}: {e}"))
}

fn play(mut pos: Position, moves: impl IntoIterator<Item = impl AsRef<str>>) -> Position {
    for usi in moves {
        let usi = usi.as_ref();
        let m = parse_usi_move(usi, &pos).unwrap_or_else(|e| panic!("bad move {usi}: {e:?}"));
        pos.do_move(m);
    }
    pos
}

fn bestmove_usi(best_move: Move, kind: RootKind) -> String {
    match kind {
        RootKind::Resign => "resign".to_string(),
        RootKind::DeclarationWin => "win".to_string(),
        RootKind::Normal => format_usi_move(best_move),
    }
}

/// The reference USI layer's `format_score`: a mate distance for decisive
/// scores, else `100 * v / PawnValue` centipawns (C++ truncating division).
fn format_score(v: i32) -> ScoreJson {
    if v.abs() >= VALUE_TB_WIN_IN_MAX_PLY {
        let distance = VALUE_MATE - v.abs();
        ScoreJson {
            cp: None,
            mate: Some(if v > 0 { distance } else { -distance }),
        }
    } else {
        ScoreJson {
            cp: Some(100 * v / PAWN_VALUE),
            mate: None,
        }
    }
}

fn assert_fixture<N: yorkie_eval::NetworkParams>(name: &str, to_declaration: &[&str], net: N) {
    let json = load_fixture(name);
    let root = play(
        parse_sfen(&json.sfen).expect("valid fixture SFEN"),
        &json.moves,
    );

    // The fixture is what it claims to be: the root cannot declare, and a
    // position below it can.
    assert!(
        declaration_win(&root, &EnteringKingConfig::new(&root)).is_none(),
        "{name}: the root must not declare"
    );
    let below = play(root.clone(), to_declaration);
    assert_eq!(
        declaration_win(&below, &EnteringKingConfig::new(&root)),
        Some(Move::win()),
        "{name}: {to_declaration:?} must reach a declaration under the CSA 27-point rule"
    );

    // usinewgame: clear the table (also resets the generation to 0).
    TranspositionTable::shared().clear();
    let outcome = {
        let mut search = QSearch::new(net);
        search.run_root(&root, json.depth)
    };

    let got_best = bestmove_usi(outcome.best_move, outcome.kind);
    assert_eq!(got_best, json.bestmove, "{name}: bestmove mismatch");
    let got_score = format_score(outcome.score);
    assert_eq!(
        got_score, json.score,
        "{name}: score mismatch (raw value {})",
        outcome.score
    );
    assert_eq!(
        outcome.nodes, json.nodes,
        "{name}: node count mismatch (got {}, want {})",
        outcome.nodes, json.nodes
    );

    let got_pv: Vec<String> = outcome.pv.iter().map(|&m| format_usi_move(m)).collect();
    if got_pv != json.pv {
        eprintln!(
            "{name}: pv differs (got {got_pv:?}, want {:?}) — not gated",
            json.pv
        );
    }
}

#[cfg_attr(miri, ignore)]
#[test]
fn declaration_search_matches_reference_fixtures() {
    let path = nn_bin_path();
    if !path.exists() {
        eprintln!(
            "skipping declaration_search_matches_reference_fixtures: {} is not present (obtained out-of-band)",
            path.display()
        );
        return;
    }

    let owned = yorkie_eval::load_network(&path).expect("real nn.bin should load and validate");
    let net = owned.network();

    for (name, to_declaration) in FIXTURES {
        assert_fixture(name, to_declaration, net);
    }
}
