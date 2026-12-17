//! Shared helpers for the tests that spawn the built `yorkie` binary.
//!
//! A spawned engine reads the evaluation file the build laid out for it, beside
//! the binary, and no build has a runtime option surface to point it anywhere
//! else. So there is nothing for a test to stage: what it can ask is whether
//! that file is there at all, which it is exactly when a network was staged
//! when this build ran.

use std::path::PathBuf;

/// The evaluation file a spawned engine reads: the compiled-in `eval_dir`,
/// resolved against the binary's own directory.
pub fn engine_network_path() -> PathBuf {
    let exe = PathBuf::from(env!("CARGO_BIN_EXE_yorkie"));
    let dir = exe
        .parent()
        .expect("the engine binary lives under <target>/<profile>");
    yorkie_eval::network_file::network_path(dir)
}

/// Whether this build had a network to convert, and so whether a spawned engine
/// can be made ready.
///
/// The network is staged out-of-band and never committed, so a fresh checkout
/// has none; a test that needs one checks the other outcome instead.
pub fn engine_has_network() -> bool {
    engine_network_path().is_file()
}
