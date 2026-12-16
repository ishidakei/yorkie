// Where the engine's large regions live, as every build script of a crate that
// declares or names one reads it.
//
// A build is one of two kinds, chosen when it is compiled:
//
// - unset, empty or `bss`: the regions are in the binary's BSS, placed by the
//   linker, and reached through their symbols;
// - `mapped`: each region has an address written in the source as a constant,
//   and the binary maps it there at start-up or exits at once with
//   `REFUSED_STATUS` (see `yorkie_storage::fixed`).
//
// The choice reaches the crates as the `yorkie_regions = "mapped"` cfg, which
// is set or not in each of them by the same variable, so no two crates of one
// build disagree about it. `include!`d for the reason `build_config.rs` is: a
// build script cannot depend on a member of the workspace it is building.

/// The environment variable that selects where the large regions live.
const REGIONS_ENV: &str = "YORKIE_REGIONS";

/// Read [`REGIONS_ENV`] and tell cargo what it selects. Stops the build on a
/// value that names neither placement.
fn emit_region_placement() {
    println!("cargo:rerun-if-env-changed={REGIONS_ENV}");
    println!("cargo::rustc-check-cfg=cfg(yorkie_regions, values(\"mapped\"))");
    let value = std::env::var_os(REGIONS_ENV).unwrap_or_default();
    if value == "mapped" {
        println!("cargo::rustc-cfg=yorkie_regions=\"mapped\"");
    } else if !(value.is_empty() || value == "bss") {
        eprintln!(
            "error: {REGIONS_ENV} is `{}`; it selects where the large regions live and is \
             `bss` (the default, also when unset or empty) or `mapped`",
            value.to_string_lossy()
        );
        std::process::exit(1);
    }
}
