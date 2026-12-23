//! Compile in the move limit the game summary states: the engine's
//! `max_moves_to_draw`, read at build time from the same configuration file
//! the engine is built from, by the same reader.
//!
//! The file is chosen as the engine's build chooses it: the `YORKIE_CONFIG`
//! environment variable, a path resolved against the repository root when
//! relative, and `configs/default.toml` when it is unset. The result is
//! `$OUT_DIR/bridge_config.rs`, which `src/game.rs` includes.

// The engine's configuration reader, whole; the bridge reads one key of it.
#![allow(dead_code)]

include!("../yorkie-protocol/build_config.rs");

/// The key the summary's `Max_Moves` comes from.
const MAX_MOVES_KEY: &str = "max_moves_to_draw";

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../yorkie-protocol/build_config.rs");
    println!("cargo:rerun-if-env-changed={CONFIG_ENV}");
    let manifest = PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set by cargo"),
    );
    let repo_root = manifest
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or(manifest);
    let path = config_path(&repo_root, std::env::var_os(CONFIG_ENV));
    println!("cargo:rerun-if-changed={}", path.display());
    let label = display_source(&repo_root, &path);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| fail(&format!("cannot read the config {label}: {e}")));
    let entries = parse_config(&text, &label).unwrap_or_else(|e| fail(&e));
    let max_moves = match entries.get(MAX_MOVES_KEY).map(|e| &e.value) {
        Some(Value::Int(n)) if *n >= 0 => *n as u64,
        Some(_) => fail(&format!("{label}: `{MAX_MOVES_KEY}` is not a move count")),
        None => fail(&format!("{label}: `{MAX_MOVES_KEY}` is missing")),
    };
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR is set by cargo"))
        .join("bridge_config.rs");
    let code = format!(
        "/// The engine's `{MAX_MOVES_KEY}` in the configuration the bridge was built\n\
         /// from (`{label}`); 0 is no limit.\n\
         pub const MAX_MOVES_TO_DRAW: u64 = {max_moves};\n"
    );
    std::fs::write(&out, code)
        .unwrap_or_else(|e| fail(&format!("cannot write {}: {e}", out.display())));
}

/// Report a build-stopping error and exit.
fn fail(msg: &str) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1);
}
