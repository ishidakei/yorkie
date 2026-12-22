//! The engine config's schema and parser: what it accepts, and how loudly it
//! refuses everything else.
//!
//! `build_config.rs` and `build_exe_dir.rs` are `include!`d here exactly as
//! `build.rs` includes them, so these tests exercise the same code that decides
//! whether a build happens. The whole design rests on one promise: a config the
//! engine cannot make sense of never becomes a binary.

#![allow(dead_code)]

include!(concat!(env!("CARGO_MANIFEST_DIR"), "/build_config.rs"));
include!(concat!(env!("CARGO_MANIFEST_DIR"), "/build_exe_dir.rs"));

/// The play config — the real thing, read off disk, so these tests are a live
/// check that `configs/default.toml` still satisfies the schema.
fn default_config_text() -> String {
    config_text("configs/default.toml")
}

fn config_text(rel: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{rel} is readable: {e}"))
}

/// Every checked-in config, by repository-relative path. A new one must be added
/// here so the two whole-file tests below cover it.
const CHECKED_IN_CONFIGS: &[&str] = &[
    "configs/default.toml",
    "configs/test.toml",
    "configs/test-limits.toml",
    "configs/tune.toml",
];

/// Compile a config body as the build with every gating feature on sees it —
/// every gated key live — returning the generated Rust or the error message.
fn compile(text: &str) -> Result<String, String> {
    compile_at(text, GATE_FEATURES).map(|g| g.code)
}

/// Compile a config body as a build carrying `features` sees it, keeping the
/// warnings.
fn compile_at(text: &str, features: &[&str]) -> Result<Generated, String> {
    compile_on(text, features, &machine_with(1))
}

/// Compile a config body as a build carrying `features` sees it, on a given
/// machine.
fn compile_on(
    text: &str,
    features: &[&str],
    machine: &dyn Fn() -> Result<ResolvedLayout, String>,
) -> Result<Generated, String> {
    compile_config(
        text,
        "test.toml",
        "test.toml",
        "test",
        &Gating::Features(features),
        &Layout::Resolve(machine),
        &Assignment::Resolve(&assign_one_cpu),
    )
}

/// A stand-in for the machine a build runs on: one that resolves to `nodes`
/// NUMA nodes. These tests are about what the schema does with an answer, so no
/// `/sys` is read for one.
fn machine_with(nodes: usize) -> impl Fn() -> Result<ResolvedLayout, String> {
    move || {
        Ok(ResolvedLayout {
            nodes,
            items: "pub const NUMA_NODE_CPUS: &[&[usize]] = &[&[0]];".to_string(),
        })
    }
}

/// A stand-in for the CPU assignment: one CPU per worker, taken from 0 upwards.
/// The picking and the ledger are the CPU-assignment tests' subject; here the
/// only question is what the schema does with the answer.
fn assign_one_cpu(request: &AssignmentRequest) -> Result<ResolvedAssignment, String> {
    let cpus: Vec<String> = (0..request.threads).map(|c| c.to_string()).collect();
    Ok(ResolvedAssignment {
        items: format!(
            "pub const WORKER_CPUS: &[usize] = &[{}];\n\
             pub const WORKER_SYSTEM_NODES: &[usize] = &[{}];",
            cpus.join(", "),
            vec!["0"; cpus.len()].join(", ")
        ),
    })
}

/// The checked-in config with one key's line replaced (or removed, if
/// `replacement` is `None`).
fn default_with(key: &str, replacement: Option<&str>) -> String {
    let text = default_config_text();
    let mut out = String::new();
    let mut hit = false;
    for line in text.lines() {
        let is_target = line
            .split_once('=')
            .is_some_and(|(k, _)| k.trim() == key && !line.trim_start().starts_with('#'));
        if is_target {
            hit = true;
            if let Some(r) = replacement {
                out.push_str(r);
                out.push('\n');
            }
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    assert!(hit, "key `{key}` not found in configs/default.toml");
    out
}

// --- The checked-in configs are valid -------------------------------------

#[cfg_attr(miri, ignore)]
#[test]
fn every_checked_in_config_compiles() {
    for rel in CHECKED_IN_CONFIGS {
        let out = compile(&config_text(rel)).unwrap_or_else(|e| panic!("{rel} must compile: {e}"));
        assert!(out.contains("pub const USI_HASH: i64 ="), "{rel}");
        assert!(
            out.contains("pub const CONFIG_NAME: &str = \"test\";"),
            "{rel}"
        );
    }
}

/// The configs carry different values — the play config is sized for a real
/// machine, and the second test config diverges on purpose — but their *schema*
/// never may, and the day one does this is the test that says so.
#[cfg_attr(miri, ignore)]
#[test]
fn every_checked_in_config_declares_the_same_key_set() {
    let base = parse_config(&default_config_text(), "default").expect("default parses");
    let want: Vec<&str> = base.keys().map(String::as_str).collect();
    for rel in CHECKED_IN_CONFIGS {
        let got = parse_config(&config_text(rel), rel).unwrap_or_else(|e| panic!("{rel}: {e}"));
        let got: Vec<&str> = got.keys().map(String::as_str).collect();
        assert_eq!(got, want, "{rel} declares a different key set");
    }
}

/// Every generated constant is a `pub const` of the type the accessor layer
/// expects — one line per schema key, plus the header and `CONFIG_NAME`.
#[cfg_attr(miri, ignore)]
#[test]
fn generation_covers_the_whole_schema() {
    let out = compile(&default_config_text()).expect("compiles");
    for spec in SCHEMA {
        let name = spec.key.to_ascii_uppercase();
        assert!(
            out.contains(&format!("pub const {name}: ")),
            "constant {name} was not generated"
        );
        assert!(
            out.contains(&format!("/// USI option `{}`.", spec.usi)),
            "constant {name} lost its option-name doc comment"
        );
    }
}

// --- Fail-loud: the schema is exact ---------------------------------------

#[cfg_attr(miri, ignore)]
#[test]
fn a_missing_key_is_an_error() {
    let err = compile(&default_with("slow_mover", None)).expect_err("missing key must fail");
    assert!(
        err.contains("required key `slow_mover` is missing"),
        "unhelpful message: {err}"
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn an_unknown_key_is_an_error() {
    let text = format!("{}\nnot_a_setting = 1\n", default_config_text());
    let err = compile(&text).expect_err("unknown key must fail");
    assert!(
        err.contains("unknown key(s): not_a_setting"),
        "unhelpful message: {err}"
    );
}

/// A typo'd key is the interesting case: it is reported as the unknown key it
/// is, not as the schema key it displaced going missing.
#[cfg_attr(miri, ignore)]
#[test]
fn a_typoed_key_is_reported_as_unknown() {
    let err =
        compile(&default_with("slow_mover", Some("slowmover = 100"))).expect_err("typo must fail");
    assert!(
        err.contains("unknown key(s): slowmover"),
        "a typo must name itself, not the key it displaced: {err}"
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn a_duplicate_key_is_an_error() {
    let text = format!("{}\nslow_mover = 200\n", default_config_text());
    let err = compile(&text).expect_err("duplicate key must fail");
    assert!(err.contains("`slow_mover` is set twice"), "message: {err}");
}

// --- Fail-loud: types and ranges ------------------------------------------

#[cfg_attr(miri, ignore)]
#[test]
fn a_mistyped_value_is_an_error() {
    for (line, want) in [
        (
            "usi_hash = true",
            "`usi_hash` must be an integer, got boolean",
        ),
        (
            "usi_hash = \"1024\"",
            "`usi_hash` must be an integer, got string",
        ),
    ] {
        let err = compile(&default_with("usi_hash", Some(line))).expect_err("must fail");
        assert!(err.contains(want), "expected {want:?}, got {err}");
    }

    let err =
        compile(&default_with("flipped_book", Some("flipped_book = 1"))).expect_err("must fail");
    assert!(
        err.contains("`flipped_book` must be a boolean, got integer"),
        "message: {err}"
    );

    let err = compile(&default_with("eval_dir", Some("eval_dir = 3"))).expect_err("must fail");
    assert!(
        err.contains("`eval_dir` must be a string, got integer"),
        "message: {err}"
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn an_out_of_range_value_is_an_error() {
    for (line, want) in [
        ("usi_hash = 0", "`usi_hash` = 0 is outside [1, 33554432]"),
        ("usi_hash = 33554433", "is outside [1, 33554432]"),
    ] {
        let err = compile(&default_with("usi_hash", Some(line))).expect_err("must fail");
        assert!(err.contains(want), "expected {want:?}, got {err}");
    }

    let err = compile(&default_with("threads", Some("threads = 0"))).expect_err("must fail");
    assert!(err.contains("`threads` = 0 is outside"), "message: {err}");

    let err = compile(&default_with(
        "draw_value_black",
        Some("draw_value_black = -30001"),
    ))
    .expect_err("must fail");
    assert!(err.contains("is outside [-30000, 30000]"), "message: {err}");
}

#[cfg_attr(miri, ignore)]
#[test]
fn book_file_takes_any_ybb_file_name() {
    for name in [
        // Every name the reference's `BookFile` combo lists.
        "standard_book.ybb",
        "yaneura_book1.ybb",
        "yaneura_book2.ybb",
        "yaneura_book3.ybb",
        "yaneura_book4.ybb",
        "user_book1.ybb",
        "user_book2.ybb",
        "user_book3.ybb",
        "book.ybb",
        // Any other name, the extension matched without regard to case as the
        // engine matches it.
        "opening-2026.ybb",
        "my.book.ybb",
        "SHOUT.YBB",
        // The sentinel inside a longer name is an ordinary file: the engine
        // compares the whole name against `no_book`.
        "no_book.ybb",
        // A name shaped like a member of a numbered series is a base of its
        // own: the engine probes `book-000-000.ybb`, … and then the file itself.
        "book-000.ybb",
    ] {
        let out = compile(&default_with(
            "book_file",
            Some(&format!("book_file = \"{name}\"")),
        ))
        .unwrap_or_else(|e| panic!("`{name}` must be accepted: {e}"));
        assert!(
            out.contains(&format!("pub const BOOK_FILE: &str = \"{name}\";")),
            "`{name}` must be generated as written:\n{out}"
        );
    }

    let out = compile(&default_with("book_file", Some("book_file = \"no_book\"")))
        .expect("the bookless sentinel is accepted");
    assert!(out.contains("pub const BOOK_FILE: &str = \"no_book\";"));
}

#[cfg_attr(miri, ignore)]
#[test]
fn book_file_refuses_what_the_reader_cannot_open() {
    for (value, why) in [
        ("", "is empty"),
        (
            "books/main.ybb",
            "is a path, not a file name (`book_dir` names the directory)",
        ),
        ("/abs/main.ybb", "is a path, not a file name"),
        (
            "my_book.db",
            "has the extension `.db`, which the book reader does not open",
        ),
        ("main.ykb", "has the extension `.ykb`"),
        ("no_book2", "has no `.ybb` extension"),
        ("No_Book", "has no `.ybb` extension"),
        (".ybb", "has no `.ybb` extension"),
        ("book.", "has no `.ybb` extension"),
    ] {
        let err = compile(&default_with(
            "book_file",
            Some(&format!("book_file = \"{value}\"")),
        ))
        .expect_err(&format!("`{value}` must be refused"));
        assert!(
            err.contains(&format!("`book_file` = \"{value}\" {why}")),
            "the message must name the key, the value and the reason: {err}"
        );
        assert!(
            err.contains("\"no_book\" for no book, or the name of a `.ybb` file inside `book_dir`"),
            "the message must say what the key accepts: {err}"
        );
    }

    let err = compile(&default_with("book_file", Some("book_file = 1"))).expect_err("must fail");
    assert!(
        err.contains("`book_file` must be a string, got integer"),
        "message: {err}"
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn an_unlisted_combo_choice_is_an_error() {
    let err = compile(&default_with(
        "entering_king_rule",
        Some("entering_king_rule = \"CSARule99\""),
    ))
    .expect_err("must fail");
    assert!(
        err.contains("is not one of: NoEnteringKing,"),
        "message: {err}"
    );

    for removed in ["CSARule24H", "CSARule27H"] {
        let err = compile(&default_with(
            "entering_king_rule",
            Some(&format!("entering_king_rule = \"{removed}\"")),
        ))
        .expect_err("must fail");
        assert!(
            err.contains("the handicap-aware rules are not supported")
                && err.contains("use one of: NoEnteringKing, CSARule24, CSARule27, TryRule"),
            "the message must say the handicap-aware rules are not supported and name the \
             values that remain: {err}"
        );
    }

    let err = compile(&default_with(
        "mate_on_max_move",
        Some("mate_on_max_move = \"loss\""),
    ))
    .expect_err("must fail");
    assert!(
        err.contains("`mate_on_max_move` = \"loss\" is not one of: draw, win"),
        "the message must name the key and list the choices: {err}"
    );
}

/// `csa_after_game` takes its two values, and only `"exit"` sets the `cfg`
/// that compiles the CSA client's exit after a played game in.
#[cfg_attr(miri, ignore)]
#[test]
fn csa_after_game_exit_alone_sets_its_cfg() {
    let reconnect = compile_at(&default_config_text(), GATE_FEATURES).expect("play config");
    assert!(
        reconnect
            .code
            .contains("pub const CSA_AFTER_GAME: &str = \"reconnect\";"),
        "{}",
        reconnect.code
    );
    assert!(!reconnect.cfgs.contains(&"csa_exit_after_game"));

    let exit = compile_at(
        &default_with("csa_after_game", Some("csa_after_game = \"exit\"")),
        GATE_FEATURES,
    )
    .expect("an exit build");
    assert!(
        exit.code
            .contains("pub const CSA_AFTER_GAME: &str = \"exit\";")
    );
    assert!(exit.cfgs.contains(&"csa_exit_after_game"));

    let err = compile(&default_with(
        "csa_after_game",
        Some("csa_after_game = \"stay\""),
    ))
    .expect_err("must fail");
    assert!(
        err.contains("`csa_after_game` = \"stay\" is not one of: reconnect, exit"),
        "message: {err}"
    );
}

// --- Fail-loud: a setting the build's features do not implement -----------

/// A key the engine implements only with a verbosity feature may not carry a
/// value a build without it would have to ignore. `MultiPV` is one: without
/// `verbose2` nothing can report a second principal variation, so the root
/// search is single-line and only `multi_pv = 1` builds.
#[cfg_attr(miri, ignore)]
#[test]
fn a_gated_key_off_its_fixed_value_is_refused_without_its_feature() {
    let text = default_with("multi_pv", Some("multi_pv = 3"));
    for features in [&[][..], &["verbose1"][..]] {
        let err = compile_at(&text, features).expect_err("must fail without the feature");
        assert!(
            err.contains("`multi_pv` = 3 needs a `verbose2` build"),
            "the message must name the key and the feature: {err}"
        );
        assert!(
            err.contains("This build does not have that feature"),
            "the message must say this build lacks it: {err}"
        );
        assert!(
            err.contains("the only value it accepts is 1"),
            "the message must say which value does build: {err}"
        );
    }
    for features in [&["verbose2"][..], GATE_FEATURES] {
        compile_at(&text, features).expect("the feature that implements it accepts any value");
    }
}

/// The two search ceilings are gated the same way, and for the same kind of
/// reason: a ceiling bounds a search by something other than the clock, which is
/// what an analysis session asks for and a rated game never does, so the `go`
/// clause and the config key that set one share a feature. A build without it
/// takes `0` — no ceiling — and nothing else.
#[cfg_attr(miri, ignore)]
#[test]
fn the_two_search_ceilings_need_verbose2() {
    for (key, value) in [("depth_limit", 4), ("nodes_limit", 1000)] {
        let text = default_with(key, Some(&format!("{key} = {value}")));
        for features in [&[][..], &["verbose1"][..]] {
            let err = compile_at(&text, features).expect_err("must fail without the feature");
            assert!(
                err.contains(&format!("`{key}` = {value} needs a `verbose2` build")),
                "the message must name the key and the feature: {err}"
            );
            assert!(
                err.contains("the only value it accepts is 0"),
                "the message must say which value does build: {err}"
            );
        }
        for features in [&["verbose2"][..], GATE_FEATURES] {
            compile_at(&text, features).expect("the feature that implements it accepts a ceiling");
        }
    }
}

/// The fixed value is what every build accepts, with the feature or without —
/// that is the whole point of gating the *setting* rather than the config file.
#[cfg_attr(miri, ignore)]
#[test]
fn a_gated_key_at_its_fixed_value_compiles_in_every_build() {
    let text = default_with("multi_pv", Some("multi_pv = 1"));
    for features in [&[][..], &["verbose1"][..], &["verbose2"][..], GATE_FEATURES] {
        compile_at(&text, features).expect("the fixed value builds everywhere");
    }
}

/// The generated constant carries its gate's `cfg`, so the build without the
/// feature does not merely leave the setting unread — it does not have it.
#[cfg_attr(miri, ignore)]
#[test]
fn a_gated_keys_constant_is_generated_behind_its_cfg() {
    let out = compile(&default_config_text()).expect("compiles");
    for spec in SCHEMA {
        let Some(gate) = &spec.gate else { continue };
        let name = spec.key.to_ascii_uppercase();
        assert!(
            out.contains(&format!(
                "#[cfg(feature = \"{}\")]\npub const {name}: ",
                gate.feature()
            )),
            "constant {name} must be generated behind `{}`:\n{out}",
            gate.feature()
        );
    }
}

// --- The one setting the machine, not the file, answers -------------------

/// `"auto"` takes the machine's own layout, whatever it is, and the count it
/// resolved to is what the binary carries — alongside the layout itself.
#[cfg_attr(miri, ignore)]
#[test]
fn an_auto_node_count_takes_whatever_the_machine_has() {
    for nodes in [1usize, 4] {
        let out = compile_on(&default_config_text(), GATE_FEATURES, &machine_with(nodes))
            .expect("`auto` accepts any machine")
            .code;
        assert!(
            out.contains(&format!("pub const NUMA_NODES: usize = {nodes};")),
            "the resolved count is generated: {out}"
        );
        assert!(
            out.contains("pub const NUMA_NODE_CPUS: &[&[usize]] ="),
            "the layout itself is generated too: {out}"
        );
    }
}

/// A pinned count is a promise about the machine, and a build on another one
/// breaks it loudly rather than producing a binary for a layout that is not
/// there.
#[cfg_attr(miri, ignore)]
#[test]
fn a_pinned_node_count_must_be_what_the_machine_resolves_to() {
    let text = default_with("numa_nodes", Some("numa_nodes = 3"));
    compile_on(&text, GATE_FEATURES, &machine_with(3)).expect("3 nodes is 3 nodes");

    let err = compile_on(&text, GATE_FEATURES, &machine_with(1))
        .expect_err("a one-node machine must not build a three-node binary");
    for want in ["`numa_nodes` = 3", "resolves to 1", "\"auto\""] {
        assert!(err.contains(want), "the message must carry {want:?}: {err}");
    }
}

/// A machine whose layout cannot be read produces no binary — there is no
/// fallback to one node, because a guessed layout is a wrong one rather than a
/// missing one.
#[cfg_attr(miri, ignore)]
#[test]
fn a_machine_that_cannot_be_read_is_a_build_error() {
    let unreadable = || Err("cannot read `/sys/devices/system/node/online`".to_string());
    let err = compile_on(&default_config_text(), GATE_FEATURES, &unreadable)
        .expect_err("no layout, no binary");
    assert!(
        err.contains("cannot resolve the NUMA layout of this host"),
        "{err}"
    );
    assert!(err.contains("Linux host whose sysfs reports one"), "{err}");
}

/// The key takes an integer or `"auto"`, and nothing else.
#[cfg_attr(miri, ignore)]
#[test]
fn a_node_count_outside_the_accepted_values_is_an_error() {
    for (line, want) in [
        ("numa_nodes = 0", "is outside [1, 1024]"),
        ("numa_nodes = 2048", "is outside [1, 1024]"),
        ("numa_nodes = \"all\"", "must be an integer or \"auto\""),
        ("numa_nodes = true", "must be an integer or \"auto\""),
    ] {
        let err = compile(&default_with("numa_nodes", Some(line))).expect_err("must fail");
        assert!(
            err.contains(want),
            "for {line:?} expected {want:?}, got {err}"
        );
    }
}

/// A crate that places no memory per node and pins no worker compiles neither
/// the layout nor the assignment in: both keys are still type-checked for it, but
/// nothing about the machine reaches its generated module — and, crucially, it
/// takes no CPU from the ledger, which exactly one build script per binary may
/// do.
#[cfg_attr(miri, ignore)]
#[test]
fn a_build_without_a_layout_or_an_assignment_generates_neither() {
    let out = compile_config(
        &default_config_text(),
        "test.toml",
        "test.toml",
        "test",
        &Gating::Absent,
        &Layout::Absent,
        &Assignment::Absent,
    )
    .expect("compiles")
    .code;
    assert!(
        out.contains("pub const FV_SCALE: "),
        "the keys it reads: {out}"
    );
    for absent in [
        "NUMA_NODES",
        "NUMA_NODE_CPUS",
        "NUMA_SYSTEM_NODES",
        "CPU_ASSIGNMENT",
        "WORKERS_PINNED",
        "WORKER_CPUS",
        "WORKER_SYSTEM_NODES",
    ] {
        assert!(
            !out.contains(absent),
            "{absent} must not reach a build that compiles neither in: {out}"
        );
    }
}

// --- The other setting the machine answers: which CPU each worker runs on --

/// The setting the build asked for, and the CPUs it came back with, are both
/// compiled in.
#[cfg_attr(miri, ignore)]
#[test]
fn a_cpu_assignment_generates_the_setting_and_the_cpus_it_resolved_to() {
    let out = compile(&default_with("threads", Some("threads = 3"))).expect("compiles");
    assert!(
        out.contains("pub const CPU_ASSIGNMENT: &str = \"auto\";"),
        "{out}"
    );
    assert!(
        out.contains("pub const WORKER_CPUS: &[usize] = &[0, 1, 2];"),
        "one CPU per worker: {out}"
    );
    assert!(
        out.contains("pub const WORKER_SYSTEM_NODES: &[usize] = &[0, 0, 0];"),
        "one node per worker: {out}"
    );
}

/// The key takes a string, and a resolver that refuses is a build error carrying
/// the reason it gave.
#[cfg_attr(miri, ignore)]
#[test]
fn a_cpu_assignment_that_is_not_a_string_or_not_resolvable_is_an_error() {
    let err = compile(&default_with("cpu_assignment", Some("cpu_assignment = 3")))
        .expect_err("must fail");
    assert!(
        err.contains(
            "`cpu_assignment` must be \"auto\", \"none\" or a CPU list such as \"0,2,4-7\""
        ),
        "message: {err}"
    );

    let refuses = |_: &AssignmentRequest| Err("no free CPU is left".to_string());
    let err = compile_config(
        &default_config_text(),
        "test.toml",
        "test.toml",
        "test",
        &Gating::Features(GATE_FEATURES),
        &Layout::Resolve(&machine_with(1)),
        &Assignment::Resolve(&refuses),
    )
    .expect_err("no CPUs, no binary");
    assert!(err.contains("no free CPU is left"), "message: {err}");
    assert!(err.starts_with("test.toml:"), "message: {err}");
}

// --- Report-loud: a setting an orthogonal feature owns ---------------------

/// A key an off-by-default feature owns is not refused without the feature — the
/// same config file has to build both shapes — but it is not ignored in silence
/// either: the build that cannot honour it says so, naming the key, its value
/// and the feature.
#[cfg_attr(miri, ignore)]
#[test]
fn a_feature_gated_key_off_its_inert_value_warns_without_the_feature() {
    let text = default_with("random", Some("random = 50"));
    let warnings = compile_at(&text, &[])
        .expect("a config the feature is off for still builds")
        .warnings;
    assert_eq!(warnings.len(), 1, "exactly one warning: {warnings:?}");
    for want in [
        "`random` = 50",
        "the `random` feature is off",
        "--features random",
    ] {
        assert!(
            warnings[0].contains(want),
            "the warning must contain {want:?}: {}",
            warnings[0]
        );
    }
}

/// With the feature on the setting takes effect, so there is nothing to report.
/// Its inert value is silent in either build — that is what makes it the value a
/// build without the feature can ignore.
#[cfg_attr(miri, ignore)]
#[test]
fn a_feature_gated_key_is_silent_when_honoured_or_inert() {
    let loud = default_with("random", Some("random = 50"));
    assert!(
        compile_at(&loud, &["random"])
            .expect("compiles")
            .warnings
            .is_empty()
    );
    let inert = default_with("random", Some("random = 0"));
    for features in [&[][..], &["random"][..]] {
        assert!(
            compile_at(&inert, features)
                .expect("compiles")
                .warnings
                .is_empty()
        );
    }
}

/// The range is still a range: the warning path is for a value the schema
/// accepts, not an escape from checking it.
#[cfg_attr(miri, ignore)]
#[test]
fn a_feature_gated_key_out_of_range_is_an_error_in_either_build() {
    for features in [&[][..], &["random"][..]] {
        let err = compile_at(&default_with("random", Some("random = 101")), features)
            .expect_err("must fail");
        assert!(err.contains("`random` = 101 is outside [0, 100]"), "{err}");
        let err = compile_at(&default_with("random", Some("random = -1")), features)
            .expect_err("must fail");
        assert!(err.contains("`random` = -1 is outside [0, 100]"), "{err}");
    }
}

/// An ungated key's constant carries no `cfg` — every build has it.
#[cfg_attr(miri, ignore)]
#[test]
fn an_ungated_keys_constant_carries_no_cfg() {
    let out = compile(&default_config_text()).expect("compiles");
    assert!(out.contains("/// USI option `USI_Hash`.\npub const USI_HASH: "));
}

// --- Fail-loud: the accepted TOML subset ----------------------------------

#[cfg_attr(miri, ignore)]
#[test]
fn syntax_outside_the_accepted_subset_is_an_error() {
    for (body, want) in [
        (
            "[engine]\nusi_hash = 1024\n",
            "table headers are not supported",
        ),
        ("usi_hash\n", "expected `key = value`"),
        ("usi_hash =\n", "missing value after `=`"),
        (
            "usi_hash = 12abc\n",
            "is not an integer, a boolean, or a quoted string",
        ),
        ("eval_dir = \"eval\n", "unterminated string value"),
        (
            "eval_dir = \"a\\\\b\"\n",
            "escape sequences are not supported",
        ),
        ("USI_HASH = 1\n", "is not a valid key"),
        ("eval-dir = \"eval\"\n", "is not a valid key"),
        (
            "book_file = [\"a\"]\n",
            "is not an inline table; an array element is `{ key = value, ... }`",
        ),
        (
            "yorkie_book_files = [\n  { file = \"a.ykb\", weight = 1 },\n",
            "unterminated array value",
        ),
        (
            "yorkie_book_files = [{ file = \"a.ykb\" weight = 1 }]\n",
            "two fields of an inline table must be separated by `,`",
        ),
        (
            "yorkie_book_files = [{ file = [\"a.ykb\"], weight = 1 }]\n",
            "an inline table holds only integers, booleans and quoted strings",
        ),
        (
            "yorkie_book_files = [{ file = \"a.ykb\", file = \"b.ykb\" }]\n",
            "key `file` is set twice in one inline table",
        ),
    ] {
        let err = compile(body).expect_err("must fail on: {body}");
        assert!(
            err.contains(want),
            "for {body:?} expected {want:?}, got {err}"
        );
    }
}

/// The line number in a message is the line the operator has to go and fix.
#[cfg_attr(miri, ignore)]
#[test]
fn errors_carry_the_source_line() {
    let err = compile("# a comment\n\nusi_hash = true\n").expect_err("must fail");
    assert!(err.starts_with("test.toml:3: "), "message: {err}");
}

// --- The accepted subset really is accepted -------------------------------

#[cfg_attr(miri, ignore)]
#[test]
fn comments_underscores_and_spacing_are_accepted() {
    // A `#` inside a string is content, not a comment; digit separators are
    // stripped; whitespace around `=` is free.
    let text = default_with(
        "book_dir",
        Some("book_dir = \"book#1\"   # trailing comment"),
    );
    // Rewrite whatever `usi_hash` the checked-in file carries, with a digit
    // separator and no spacing around `=`.
    let text = text
        .lines()
        .map(|line| {
            let is_target = line.split_once('=').is_some_and(|(k, _)| {
                k.trim() == "usi_hash" && !line.trim_start().starts_with('#')
            });
            if is_target { "usi_hash=1_024" } else { line }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let out = compile(&text).expect("must compile");
    assert!(out.contains("pub const BOOK_DIR: &str = \"book#1\";"));
    assert!(out.contains("pub const USI_HASH: i64 = 1024;"));
}

/// The yorkie-book list is an array of `{ file, weight }` tables, over one line
/// or several, and generates `(file, weight)` pairs in the order written; an
/// empty array generates an empty list.
#[cfg_attr(miri, ignore)]
#[test]
fn a_yorkie_book_list_generates_its_files_and_weights() {
    let out = compile(&default_with(
        "yorkie_book_files",
        Some(
            "yorkie_book_files = [   # the books\n\
             \x20 { file = \"best.ykb\", weight = 70 },\n\
             \x20 # a comment between entries\n\
             \x20 { weight = 3_0, file = \"wide.ykb\" },\n\
             ]",
        ),
    ))
    .expect("must compile");
    assert!(
        out.contains(
            "pub const YORKIE_BOOK_FILES: &[(&str, u32)] = &[(\"best.ykb\", 70), (\"wide.ykb\", 30)];"
        ),
        "{out}"
    );

    let out = compile(&default_with(
        "yorkie_book_files",
        Some("yorkie_book_files = [{ file = \"only.ykb\", weight = 1 }]"),
    ))
    .expect("must compile");
    assert!(
        out.contains("pub const YORKIE_BOOK_FILES: &[(&str, u32)] = &[(\"only.ykb\", 1)];"),
        "{out}"
    );

    let out = compile(&default_with(
        "yorkie_book_files",
        Some("yorkie_book_files = []"),
    ))
    .expect("must compile");
    assert!(
        out.contains("pub const YORKIE_BOOK_FILES: &[(&str, u32)] = &[];"),
        "{out}"
    );
}

/// A weight below 1, an empty file, a file named twice and a malformed entry
/// each fail the build, with a message naming the key.
#[cfg_attr(miri, ignore)]
#[test]
fn a_faulty_yorkie_book_list_is_an_error() {
    for (entries, want) in [
        (
            "{ file = \"a.ykb\", weight = 0 }",
            "`yorkie_book_files` entry 1: `weight` = 0 is outside [1, 4294967295]",
        ),
        (
            "{ file = \"a.ykb\", weight = 1 }, { file = \"b.ykb\", weight = -5 }",
            "`yorkie_book_files` entry 2: `weight` = -5 is outside [1, 4294967295]",
        ),
        (
            "{ file = \"a.ykb\", weight = 4294967296 }",
            "`yorkie_book_files` entry 1: `weight` = 4294967296 is outside [1, 4294967295]",
        ),
        (
            "{ file = \"\", weight = 1 }",
            "`yorkie_book_files` entry 1: `file` is empty",
        ),
        (
            "{ file = \"a.ykb\", weight = 7 }, { file = \"b.ykb\", weight = 1 }, \
             { file = \"a.ykb\", weight = 3 }",
            "`yorkie_book_files` names `a.ykb` twice (entries 1 and 3)",
        ),
        (
            "{ file = \"a.ykb\" }",
            "`yorkie_book_files` entry 1 has no `weight`",
        ),
        (
            "{ weight = 1 }",
            "`yorkie_book_files` entry 1 has no `file`",
        ),
        (
            "{ file = \"a.ykb\", weight = \"1\" }",
            "`yorkie_book_files` entry 1: `weight` must be an integer, got string",
        ),
        (
            "{ file = 3, weight = 1 }",
            "`yorkie_book_files` entry 1: `file` must be a string, got integer",
        ),
        (
            "{ file = \"a.ykb\", weight = 1, depth = 2 }",
            "`yorkie_book_files` entry 1: unknown field `depth`",
        ),
    ] {
        let line = format!("yorkie_book_files = [{entries}]");
        let err = compile(&default_with("yorkie_book_files", Some(&line)))
            .expect_err("must fail on: {line}");
        assert!(
            err.contains(want),
            "for {line:?} expected {want:?}, got {err}"
        );
    }

    let err = compile(&default_with(
        "yorkie_book_files",
        Some("yorkie_book_files = \"best.ykb\""),
    ))
    .expect_err("a string is not a list");
    assert!(
        err.contains(
            "`yorkie_book_files` must be an array of `{ file = \"<name>\", weight = <n> }` \
             tables, got string"
        ),
        "message: {err}"
    );

    let err = compile(&default_with("book_dir", Some("book_dir = []")))
        .expect_err("an array is not a string");
    assert!(
        err.contains("`book_dir` must be a string, got array"),
        "message: {err}"
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn negative_values_round_trip() {
    let out = compile(&default_with(
        "draw_value_black",
        Some("draw_value_black = -240"),
    ))
    .expect("compiles");
    assert!(out.contains("pub const BOOK_EVAL_WHITE_LIMIT: i64 = -140;"));
    assert!(out.contains("pub const DRAW_VALUE_BLACK: i64 = -240;"));
}

/// The default takes a draw as worth nothing to either colour; a game that
/// counts a draw unevenly sets the two values in its own config.
#[cfg_attr(miri, ignore)]
#[test]
fn the_default_scores_a_draw_zero_for_both_colours() {
    let out = compile(&default_config_text()).expect("compiles");
    assert!(out.contains("pub const DRAW_VALUE_BLACK: i64 = 0;"));
    assert!(out.contains("pub const DRAW_VALUE_WHITE: i64 = 0;"));
}

/// The play config consults the `.ybb` book at every ply and matches its
/// entries whatever ply they were recorded at, so a server that plays moves
/// before the game proper, shifting the game ply, misses no entry.
#[cfg_attr(miri, ignore)]
#[test]
fn the_play_config_consults_the_ybb_book_regardless_of_ply() {
    let out = compile(&default_config_text()).expect("compiles");
    assert!(
        out.contains("pub const IGNORE_BOOK_PLY: bool = true;"),
        "{out}"
    );
    assert!(out.contains("pub const BOOK_MOVES: i64 = 10000;"), "{out}");
}

// --- Which file a build selects -------------------------------------------

#[test]
fn config_path_resolution() {
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};

    let root = Path::new("/repo");

    // Unset: the checked-in play config, under the repository root.
    assert_eq!(
        config_path(root, None),
        PathBuf::from("/repo/configs/default.toml")
    );

    // Relative: resolved against the repository root, NOT the build script's
    // working directory (which is the package directory, and would therefore
    // name a different file).
    assert_eq!(
        config_path(root, Some(OsString::from("configs/test.toml"))),
        PathBuf::from("/repo/configs/test.toml")
    );

    // Absolute: used as given, so a config outside the tree is selectable.
    assert_eq!(
        config_path(root, Some(OsString::from("/etc/yorkie/event.toml"))),
        PathBuf::from("/etc/yorkie/event.toml")
    );
}

#[test]
fn the_generated_header_records_a_repository_relative_source() {
    use std::path::Path;

    let root = Path::new("/repo");
    assert_eq!(
        display_source(root, Path::new("/repo/configs/test.toml")),
        "configs/test.toml"
    );
    // A config outside the repository keeps its full path — there is no shorter
    // way to say which file it was.
    assert_eq!(
        display_source(root, Path::new("/etc/yorkie/event.toml")),
        "/etc/yorkie/event.toml"
    );
    assert_eq!(config_name(Path::new("/repo/configs/test.toml")), "test");
}

#[test]
fn the_binary_directory_is_found_under_either_out_dir_layout() {
    use std::path::Path;

    // `<pkg>-<hash>/out`.
    assert_eq!(
        exe_dir(Path::new(
            "/repo/target/release/build/yorkie-eval-0123abcd/out"
        )),
        Ok(PathBuf::from("/repo/target/release"))
    );
    assert_eq!(
        exe_dir(Path::new(
            "/repo/target/x86_64-unknown-linux-gnu/release/build/yorkie-eval-0123abcd/out"
        )),
        Ok(PathBuf::from(
            "/repo/target/x86_64-unknown-linux-gnu/release"
        ))
    );
    // `<pkg>/<hash>/out`, one level deeper; the binary has not moved.
    assert_eq!(
        exe_dir(Path::new(
            "/repo/target/release/build/yorkie-eval/0123abcd/out"
        )),
        Ok(PathBuf::from("/repo/target/release"))
    );
    assert_eq!(
        exe_dir(Path::new(
            "/repo/target/x86_64-unknown-linux-gnu/release/build/yorkie-eval/0123abcd/out"
        )),
        Ok(PathBuf::from(
            "/repo/target/x86_64-unknown-linux-gnu/release"
        ))
    );
    // A `build` further up than the profile's is not the one that counts.
    assert_eq!(
        exe_dir(Path::new(
            "/build/repo/target/release/build/yorkie-eval-0123abcd/out"
        )),
        Ok(PathBuf::from("/build/repo/target/release"))
    );
}

#[test]
fn an_out_dir_with_no_build_ancestor_is_an_error() {
    use std::path::Path;

    let err = exe_dir(Path::new("/repo/target/release/yorkie-eval-0123abcd/out"))
        .expect_err("no `build` ancestor");
    assert!(
        err.contains("/repo/target/release/yorkie-eval-0123abcd/out"),
        "the message names OUT_DIR: {err}"
    );
    assert!(err.contains("not a layout"), "{err}");
    // `OUT_DIR` itself named `build` is not its own ancestor.
    assert!(exe_dir(Path::new("/repo/out/build")).is_err());
}
