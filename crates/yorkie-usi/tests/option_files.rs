//! That the engine does NOT read the option-override files on disk.
//!
//! `engine_options.txt` and `<EvalDir>/eval_options.txt` were the reference's
//! way to reconfigure an engine without a rebuild. This engine takes every
//! setting from the TOML config compiled into it, so it must not read either
//! file: a file on disk that claims to set `USI_Hash` has no authority here.
//!
//! `engine_options.txt` would resolve against the process working directory,
//! which a single-process test cannot change safely, so this starts the bridge
//! in a working directory of its own, and the engine it starts inherits it.

mod common;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;

/// A temp directory removed on drop.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("yorkie-option-files-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// What one session in `cwd` gave: the bridge's exit status, its standard
/// output, and the engine's log.
struct Drive {
    success: bool,
    stdout: String,
    log: String,
}

/// Run the bridge on `engine` in `cwd`, feed it `input`.
fn drive_in(engine: &Path, cwd: &Path, input: &[u8]) -> Drive {
    let logs = TempDir::new(&format!(
        "log-{}",
        cwd.file_name().unwrap().to_string_lossy()
    ));
    let log = logs.path().join("engine.log");
    let mut child = common::bridge(engine)
        .current_dir(cwd)
        .env("YORKIE_CSA_LOG", &log)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn the bridge");
    {
        let stdin = child.stdin.as_mut().expect("stdin piped");
        stdin.write_all(input).expect("write stdin");
    }
    let out = child.wait_with_output().expect("wait");
    Drive {
        success: out.status.success(),
        stdout: String::from_utf8(out.stdout).expect("utf-8 stdout"),
        log: std::fs::read_to_string(&log).unwrap_or_default(),
    }
}

/// An override file the reference implementation would visibly act on.
fn write_engine_options(dir: &Path) {
    std::fs::write(dir.join("engine_options.txt"), "USI_Hash 16\nMultiPV 3\n")
        .expect("write engine_options.txt");
}

/// No build opens the file, so none says anything about it — neither to the
/// host nor in its log — and the `isready` that follows is byte-identical to
/// the one produced in a directory where no such file exists.
///
/// Without a network the engine exits at start-up and the bridge says so: the
/// same refusal in both directories, which is what is compared then.
#[cfg_attr(miri, ignore)]
#[test]
fn engine_options_txt_is_not_read() {
    let engine = common::engine();
    let with_file = TempDir::new("with-file");
    write_engine_options(with_file.path());
    let with = drive_in(&engine, with_file.path(), b"isready\nquit\n");

    for text in [&with.stdout, &with.log] {
        assert!(
            !text.contains("read engine options"),
            "no build may read engine_options.txt:\n{text}"
        );
        assert!(
            !text.contains("engine option override"),
            "no build may apply an override:\n{text}"
        );
    }
    if common::network_staged() {
        assert!(with.success, "the session failed:\n{}", with.stdout);
    }

    let without_file = TempDir::new("without-file");
    let without = drive_in(&engine, without_file.path(), b"isready\nquit\n");
    assert_eq!(
        (with.success, with.stdout),
        (without.success, without.stdout),
        "the presence of engine_options.txt must make no difference at all"
    );
}
