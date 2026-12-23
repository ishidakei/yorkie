//! Shared helpers for the tests that play the engine through the bridge.
//!
//! The build that made this test binary made the bridge, but not necessarily
//! the engine a test needs behind it: most send a `go` with a search limit,
//! which only a `yorkie` built with `verbose2` takes, and read the `info` line
//! of the comment that build's moves carry. So the engine is built here, by
//! cargo, into a target directory of its own under this package's scratch
//! directory: the same profile as this test binary, the config this test
//! binary was built under, and the features the test names (`verbose2` unless
//! it names others, or none for the tournament engine). The rest of the environment is this test's own, `RUSTFLAGS`
//! included, so the engine is compiled for the machines this test binary is.
//! After the first test, cargo finds it fresh and the build is a check; tests
//! that run at once wait on cargo's own lock.
//!
//! The engine reads the evaluation file its build laid out beside it. The
//! network is staged out-of-band and never committed; whether there is one is
//! read from this build's own layout, which converts the same network the
//! engine's build does, so a test that needs one skips before building
//! anything.

#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

/// The features of the engine a test plays through the bridge unless it names
/// others.
const ENGINE_FEATURES: &str = "yorkie/verbose2";

/// The config file named when this test binary was built, if any.
const CONFIG: Option<&str> = option_env!("YORKIE_CONFIG");

/// The config used when none is named, as the engine's build script takes it.
const DEFAULT_CONFIG: &str = "configs/default.toml";

/// The message a test that is pinned to the test config's values fails with when
/// the engine was built from another config.
const WRONG_CONFIG: &str = "this test requires the test config \
     — build with `YORKIE_CONFIG=configs/test.toml`";

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("the crate sits two levels below the workspace root")
        .to_path_buf()
}

/// The config file the engine is built from: the one this test binary was
/// built under, a relative path taken against the workspace root as the
/// build script takes it.
fn config_path() -> PathBuf {
    let raw = Path::new(CONFIG.unwrap_or(DEFAULT_CONFIG));
    if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        workspace_root().join(raw)
    }
}

/// The value of `key` in the config, as written (quotes and all).
fn config_value(text: &str, key: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let (k, v) = line.split_once('=')?;
        (k.trim() == key).then(|| v.trim().to_string())
    })
}

/// Assert that the engine is built with the three values the pinned assertions
/// were captured under (`configs/test.toml`: `usi_hash = 16`, `threads = 1`,
/// `pv_interval = 0`).
///
/// A test whose expectations only hold under those values calls this first, so
/// a run that forgot `YORKIE_CONFIG` fails naming the fix rather than as an
/// unexplained node-count mismatch. It never skips: a suite that quietly passed
/// by running nothing would be worse than a red one.
pub fn require_test_config() {
    let path = config_path();
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read the config {}: {e}", path.display()));
    for (key, want) in [("usi_hash", "16"), ("threads", "1"), ("pv_interval", "0")] {
        assert_eq!(
            config_value(&text, key).as_deref(),
            Some(want),
            "{WRONG_CONFIG} ({} sets `{key}` otherwise)",
            path.display()
        );
    }
}

/// The engine, built from the config this test binary was built under.
pub fn engine() -> PathBuf {
    build_engine("selected", ENGINE_FEATURES, &[])
}

/// The engine, built from the config this test binary was built under with
/// each key of `overrides` set to its value, into the directory `tag` names.
/// A tag names one set of overrides: two builds that share it would rebuild
/// each other's binary.
pub fn engine_with(tag: &str, overrides: &[(&str, &str)]) -> PathBuf {
    build_engine(tag, ENGINE_FEATURES, overrides)
}

/// [`engine_with`] for an engine built with `features` (a cargo `-F` list;
/// empty for none) in place of the usual ones.
pub fn engine_with_features(tag: &str, features: &str, overrides: &[(&str, &str)]) -> PathBuf {
    build_engine(tag, features, overrides)
}

fn build_engine(tag: &str, features: &str, overrides: &[(&str, &str)]) -> PathBuf {
    let root = workspace_root();
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("bridged-engine")
        .join(tag);
    std::fs::create_dir_all(&scratch).expect("the scratch directory can be made");
    let config = if overrides.is_empty() {
        config_path()
    } else {
        let path = scratch.join("config.toml");
        let contents = rewritten_config(overrides);
        // Rewritten only when it changed, so an unchanged config does not make
        // the build scripts that read it run again.
        if std::fs::read_to_string(&path).ok().as_deref() != Some(contents.as_str()) {
            std::fs::write(&path, contents).expect("the scratch config can be written");
        }
        path
    };
    let target = scratch.join("target");
    let mut cmd = Command::new(env!("CARGO"));
    cmd.current_dir(&root)
        .args(["build", "--offline", "-p", "yorkie"])
        .arg("--target-dir")
        .arg(&target)
        .env("YORKIE_CONFIG", &config)
        .env("CARGO_TERM_COLOR", "never");
    if !features.is_empty() {
        cmd.args(["-F", features]);
    }
    if !cfg!(debug_assertions) {
        cmd.arg("--release");
    }
    // Where the binary lands depends on the profile and on whether the build
    // names its target, so it is read from what cargo reports.
    cmd.arg("--message-format=json-render-diagnostics");
    let output = cmd.output().expect("cargo can be started");
    assert!(
        output.status.success(),
        "the engine behind the bridge ({features}, config {}) did not build:\n{}",
        config.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|message| message["target"]["name"] == "yorkie")
        .find_map(|message| message["executable"].as_str().map(PathBuf::from))
        .expect("cargo reports the engine's executable")
}

/// The selected config with each key of `overrides` set to its value.
fn rewritten_config(overrides: &[(&str, &str)]) -> String {
    let path = config_path();
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read the config {}: {e}", path.display()));
    let mut found = vec![0usize; overrides.len()];
    let lines: Vec<String> = text
        .lines()
        .map(|line| {
            let key = line.split_once('=').map(|(k, _)| k.trim());
            match overrides.iter().position(|(k, _)| Some(*k) == key) {
                Some(i) => {
                    found[i] += 1;
                    format!("{} = {}", overrides[i].0, overrides[i].1)
                }
                None => line.to_string(),
            }
        })
        .collect();
    for (i, (key, _)) in overrides.iter().enumerate() {
        assert_eq!(found[i], 1, "{} names `{key}` once", path.display());
    }
    lines.join("\n") + "\n"
}

/// The evaluation file the engine at `engine` reads: the compiled-in
/// `eval_dir`, resolved against the binary's own directory.
pub fn engine_network_path(engine: &Path) -> PathBuf {
    yorkie_eval::network_file::network_path(engine.parent().expect("the engine has a directory"))
}

/// The evaluation file this build laid out, beside the bridge.
fn staged_network_path() -> PathBuf {
    engine_network_path(Path::new(env!("CARGO_BIN_EXE_yorkie-usi")))
}

/// Whether a network was staged when this build ran, and so whether the
/// engine's build has one to lay out beside it.
pub fn network_staged() -> bool {
    staged_network_path().is_file()
}

/// The engine, when a network is staged; otherwise a notice naming `test`, and
/// `None`, which the test takes as a pass.
pub fn engine_with_network(test: &str) -> Option<PathBuf> {
    engine_with_network_from(test, engine)
}

/// [`engine_with_network`] for an engine `build` makes.
pub fn engine_with_network_from(test: &str, build: impl FnOnce() -> PathBuf) -> Option<PathBuf> {
    if !network_staged() {
        eprintln!(
            "skipping {test}: {} is not present (this build had no network to convert; \
             it is obtained out-of-band)",
            staged_network_path().display()
        );
        return None;
    }
    let engine = build();
    assert!(
        engine_network_path(&engine).is_file(),
        "this build laid out a network but the engine's build did not: {}",
        engine_network_path(&engine).display()
    );
    Some(engine)
}

/// The bridge, ready to be started on `engine`. Neither the variable that
/// names an engine nor the one that names a log reaches it from the
/// environment the tests run in.
pub fn bridge(engine: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_yorkie-usi"));
    cmd.arg("--engine")
        .arg(engine)
        .env_remove("YORKIE_USI_ENGINE")
        .env_remove("YORKIE_CSA_LOG");
    cmd
}

/// A scratch working directory for a session, under this package's scratch
/// directory. The engine reads its network from beside its binary whatever its
/// working directory is, so this only keeps what a session might leave there
/// out of the source tree.
pub fn engine_cwd() -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("yorkie-engine-cwd");
    std::fs::create_dir_all(&dir).expect("create the engine working directory");
    dir
}
