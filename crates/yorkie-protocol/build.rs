//! Compile the engine's settings in.
//!
//! The engine carries no runtime configuration: every setting is read from one
//! TOML file at build time and emitted as a `pub const` into
//! `$OUT_DIR/engine_config.rs`, which `src/config.rs` includes. The optimizer
//! therefore sees literals, and `if config::CONSIDERATION_MODE` is folded away
//! rather than branched on.
//!
//! Which file is read is chosen by the `YORKIE_CONFIG` environment variable, a
//! path resolved against the repository root when relative. Unset, the build
//! reads `configs/default.toml`.
//!
//! Every failure is a hard build error. There is no fallback value for a missing
//! key, no default for a malformed one, and no tolerance for a key outside the
//! schema: a config that does not say exactly what the engine will do must not
//! produce a binary at all. A key the engine implements only with a verbosity
//! feature is refused the same way when a build without that feature gives it
//! anything but the value that build is fixed to — a setting that cannot take
//! effect is an error, never something quietly ignored.
//!
//! Two settings are not values in the file but facts about the machine. The
//! NUMA layout is read off the building host and compiled in, so the engine's
//! memory placement is fixed before it starts rather than discovered while it
//! runs. The CPU each worker thread pins itself to is chosen here too, from the
//! CPUs no earlier build on the same machine has taken, and recorded in a ledger so
//! the next build picks different ones.
//!
//! A few settings compile code in or out rather than only setting a constant,
//! and are passed to the compiler as a `cfg` as well: the switches the search
//! shares with this crate, and `csa_after_game = "exit"`, whose
//! `csa_exit_after_game` gives the CSA client its exit after a played game.
//!
//! This file is the impure half — environment, filesystem, exit code. The
//! schema, parser, code generator and path resolution live in
//! `build_config.rs`, the machine's layout in `build_numa.rs`, the CPU
//! assignment in `build_cpus.rs`, and where the binary sits in
//! `build_exe_dir.rs`.

include!("build_config.rs");
include!("build_numa.rs");
include!("build_cpus.rs");
include!("build_exe_dir.rs");
include!("build_regions.rs");

/// Report a build-stopping configuration error and exit. `process::exit` rather
/// than `panic!` so the message cargo surfaces is the message, without a
/// backtrace header wrapped around it.
fn fail(msg: &str) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1);
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build_config.rs");
    println!("cargo:rerun-if-changed=build_numa.rs");
    println!("cargo:rerun-if-changed=build_cpus.rs");
    println!("cargo:rerun-if-changed=build_exe_dir.rs");
    println!("cargo:rerun-if-env-changed={CONFIG_ENV}");
    println!("cargo:rerun-if-changed=build_regions.rs");
    emit_region_placement();

    let repo_root = repo_root();
    let path = config_path(&repo_root, std::env::var_os(CONFIG_ENV));
    println!("cargo:rerun-if-changed={}", path.display());

    let contents = match std::fs::read_to_string(&path) {
        Ok(c) => c,
        Err(e) => fail(&format!(
            "cannot read the engine config `{}`: {e}\n       \
             set {CONFIG_ENV} to a readable config file, or leave it unset to use \
             `{DEFAULT_CONFIG}`",
            path.display()
        )),
    };

    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR is set by cargo"));
    // The binary's directory is what tells two builds apart in the CPU ledger:
    // two binaries in one directory are the same binary, and one in another
    // directory is another one, whichever features or profile produced it.
    let exe_dir = exe_dir(&out_dir).unwrap_or_else(|e| fail(&e));
    let identity = BuildIdentity {
        out_dir: exe_dir.display().to_string(),
        config: display_source(&repo_root, &path),
        version: std::env::var("CARGO_PKG_VERSION").unwrap_or_default(),
    };

    let label = path.display().to_string();
    let gates = active_gates();
    let generated = match compile_config(
        &contents,
        &label,
        &display_source(&repo_root, &path),
        &config_name(&path),
        &Gating::Features(&gates),
        &Layout::Resolve(&resolve_numa_layout),
        &Assignment::Resolve(&|request| resolve_cpu_assignment(request, &identity, &repo_root)),
    ) {
        Ok(g) => g,
        Err(e) => fail(&e),
    };
    for warning in &generated.warnings {
        println!("cargo:warning={warning}");
    }
    emit_switch_cfgs(&generated.cfgs);
    println!("cargo::rustc-check-cfg=cfg({CSA_EXIT_AFTER_GAME_CFG})");
    if generated.cfgs.contains(&CSA_EXIT_AFTER_GAME_CFG) {
        println!("cargo::rustc-cfg={CSA_EXIT_AFTER_GAME_CFG}");
    }

    let out = out_dir.join("engine_config.rs");
    if let Err(e) = std::fs::write(&out, generated.code) {
        fail(&format!(
            "cannot write the generated config `{}`: {e}",
            out.display()
        ));
    }
}

/// The gating features this build carries. Cargo exports one
/// `CARGO_FEATURE_<NAME>` variable per enabled feature to the build script, and
/// the verbosity features imply one another, so a `verbose3` build reports all
/// three.
fn active_gates() -> Vec<&'static str> {
    GATE_FEATURES
        .iter()
        .copied()
        .filter(|feature| {
            std::env::var_os(format!("CARGO_FEATURE_{}", feature.to_ascii_uppercase())).is_some()
        })
        .collect()
}

/// Set the `cfg` of every [`CFG_SWITCHES`] entry the config turns on, or whose
/// same-named Cargo feature (`lazy_smp_spread` ↔ `lazy-smp-spread`,
/// `low_priority_worker` ↔ `low-priority-worker`) this build
/// carries. The feature compiles a switch's code in without the config turning
/// it on, which is how the tests reach code no test config enables.
fn emit_switch_cfgs(on: &[&str]) {
    for (_, cfg) in CFG_SWITCHES {
        println!("cargo::rustc-check-cfg=cfg({cfg})");
        let feature = format!("CARGO_FEATURE_{}", cfg.to_ascii_uppercase());
        if on.contains(cfg) || std::env::var_os(feature).is_some() {
            println!("cargo::rustc-cfg={cfg}");
        }
    }
}

/// The repository root: two levels above this crate (`crates/yorkie-protocol`).
fn repo_root() -> PathBuf {
    let manifest = PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set by cargo"),
    );
    manifest
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or(manifest)
}
