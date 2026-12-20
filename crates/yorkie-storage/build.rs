//! Compile the engine's settings into the storage layer.
//!
//! The storage layer needs three settings. `usi_hash` is the size of the
//! transposition table; the table is a `static`, so its cluster count is an
//! array length — a value that has to exist before the crate is compiled, not
//! one a caller can hand over. `flatten_winning_mate` decides where the table's
//! miss sentinel sits, above every score the search can store.
//! `tt_replace_depth_margin` is the depth margin of the table's replacement
//! rule.
//!
//! The schema, parser, code generator and path resolution are shared verbatim
//! with the protocol crate's build script, so the two builds cannot read the
//! same file and disagree about what it says. That sharing is an `include!`
//! because a build script cannot depend on a member of the workspace it is
//! building.
//!
//! The generated module carries every schema key it can render on its own, not
//! just those two: the generator renders the schema as a whole, and allowing
//! the unused ones is cheaper than a second, divergent code path here. The one
//! it leaves out is the NUMA layout, which is not a value in the file but the
//! machine's own, and which only the crate that plans thread binding compiles
//! in.

include!("../yorkie-protocol/build_config.rs");
include!("../yorkie-protocol/build_regions.rs");

/// Report a build-stopping configuration error and exit. `process::exit` rather
/// than `panic!`, so cargo surfaces the message without a backtrace header
/// wrapped around it.
fn fail(msg: &str) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1);
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../yorkie-protocol/build_config.rs");
    println!("cargo:rerun-if-env-changed={CONFIG_ENV}");
    println!("cargo:rerun-if-changed=../yorkie-protocol/build_regions.rs");
    emit_region_placement();
    require_static_relocation();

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

    let label = path.display().to_string();
    let generated = match compile_config(
        &contents,
        &label,
        &display_source(&repo_root, &path),
        &config_name(&path),
        // This crate reads only keys no feature gates; the crate that declares
        // the gating features is where a config a build cannot honour is
        // refused or reported.
        &Gating::Absent,
        // Nothing here places memory per node, so this crate compiles in no NUMA
        // layout and reads none.
        &Layout::Absent,
        // Exactly one build script per binary may take CPUs from the ledger, and
        // it is not this one.
        &Assignment::Absent,
    ) {
        Ok(g) => g,
        Err(e) => fail(&e),
    };

    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR is set by cargo"))
        .join("engine_config.rs");
    if let Err(e) = std::fs::write(&out, generated.code) {
        fail(&format!(
            "cannot write the generated config `{}`: {e}",
            out.display()
        ));
    }
}

/// Refuse a build that is not compiled with `-C relocation-model=static`.
///
/// The engine is linked as an executable at a fixed address, and the large
/// regions' accessors depend on it (see `large_page_bss!`, § Near and far
/// storage): compiled position-independent, a near region would be reached
/// through the global offset table instead of by its address, and a far region's
/// 64-bit immediate cannot be linked into a position-independent executable at
/// all. `.cargo/config.toml` gives the flag to every build; this stops one that
/// replaces those flags without it (a `RUSTFLAGS` in the environment, say) with
/// a message saying so, rather than a link error or a slower binary. The flags
/// are read from what cargo passes to rustc, so the check and the relocation
/// model cannot disagree. Miri compiles no machine code, so it is not checked.
fn require_static_relocation() {
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    if std::env::var_os("CARGO_CFG_MIRI").is_some() {
        return;
    }
    let flags = std::env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
    let flags: Vec<&str> = flags.split('\x1f').collect();
    let model = flags.iter().enumerate().rev().find_map(|(i, flag)| {
        let value = flag
            .strip_prefix("-C")
            .filter(|rest| !rest.is_empty())
            .or_else(|| {
                (*flag == "-C" || *flag == "--codegen")
                    .then(|| flags.get(i + 1).copied())
                    .flatten()
            })?;
        value.strip_prefix("relocation-model=")
    });
    if model != Some("static") {
        fail(&format!(
            "the engine is built with `-C relocation-model=static`, and these rustflags \
             do not give it (relocation model: {})\n       \
             `.cargo/config.toml` gives it to every build; a `RUSTFLAGS` or \
             `CARGO_ENCODED_RUSTFLAGS` in the environment replaces that list, so add \
             `-C relocation-model=static` to it",
            model.unwrap_or("the target's default, position-independent"),
        ));
    }
}

/// The repository root: two levels above this crate (`crates/yorkie-storage`).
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
