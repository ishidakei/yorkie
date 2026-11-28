//! A search over whichever transposition-table layout the build carries. The
//! fixture tests that pin node counts compile only for the default layout,
//! whose table is the reference's; the `tt-entry16` layout searches a
//! different tree by design, so what is pinned for it here is only that a
//! search to a fixed depth runs on it and returns a legal move. Skipped with a
//! notice when `nn.bin` is absent.

use std::path::PathBuf;

use yorkie_search::{QSearch, RootKind};
mod text_str;

use text_str::parse_sfen;
use yorkie_storage::TranspositionTable;

const STARTPOS: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";

fn nn_bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../eval/nn.bin")
}

#[cfg_attr(miri, ignore)]
#[test]
fn a_depth_8_search_from_the_start_returns_a_legal_move() {
    let path = nn_bin_path();
    if !path.exists() {
        eprintln!("skipping: {} is not present", path.display());
        return;
    }
    let owned = yorkie_eval::load_network(&path).expect("real nn.bin should load and validate");

    TranspositionTable::shared().clear();
    let pos = parse_sfen(STARTPOS).expect("valid SFEN");
    let outcome = QSearch::new(owned.network()).run_root(&pos, 8);

    assert_eq!(outcome.kind, RootKind::Normal);
    assert_eq!(outcome.depth, 8, "the search completes its depth");
    let mut legal = Vec::new();
    pos.generate_legal_all(&mut legal);
    assert!(
        legal.contains(&outcome.best_move),
        "the best move is legal at the start"
    );
}
