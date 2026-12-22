// The engine config's schema, parser and code generator — the pure half of
// `build.rs`.
//
// Nothing here touches the environment, the filesystem, or the process; every
// failure is a returned `Err(String)`, which is what lets
// `tests/config_schema.rs` assert on the fail-loud behaviour instead of only
// observing it by breaking a build on purpose.
//
// It is `include!`d rather than shared as a crate because a build script cannot
// depend on a member of the workspace it is building.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// The environment variable naming the config file to compile in.
const CONFIG_ENV: &str = "YORKIE_CONFIG";

/// The config compiled in when [`CONFIG_ENV`] is unset, relative to the
/// repository root.
const DEFAULT_CONFIG: &str = "configs/default.toml";

/// `Threads`' real ceiling is machine-dependent (`max(1024, 4 · cores)`), so it
/// cannot be checked exactly at build time. This is a sanity bound: it catches a
/// slipped digit while leaving room for any machine the engine could plausibly
/// run on. A value the target machine cannot actually honour is the operator's
/// to get right.
const MAX_THREADS_SANITY: i64 = 4096;

/// A sanity bound on the pinned NUMA-node count, in the spirit of
/// [`MAX_THREADS_SANITY`]: the real answer is the building machine's, which the
/// resolution below produces exactly, so this only catches a slipped digit
/// before the machine is consulted at all.
const MAX_NUMA_NODES_SANITY: i64 = 1024;

/// The `EnteringKingRule` choice list: the reference's `EKR_STRINGS` in its
/// order, without the two handicap-aware rules ([`REMOVED_ENTERING_KING_RULES`]).
const ENTERING_KING_RULE_CHOICES: &[&str] = &["NoEnteringKing", "CSARule24", "CSARule27", "TryRule"];

/// The reference's handicap-aware `EnteringKingRule` values. This engine plays
/// even games only, so nothing adjusts the declaration points for a handicap;
/// a config that names one of these is refused with a message that says so,
/// rather than with the generic list of choices.
const REMOVED_ENTERING_KING_RULES: &[&str] = &["CSARule24H", "CSARule27H"];

/// The `mate_on_max_move` choice list: a mate on the last move the move limit
/// allows is the move-limit draw, or a win for the side that mates.
const MATE_ON_MAX_MOVE_CHOICES: &[&str] = &["draw", "win"];

/// The `csa_after_game` choice list: after a game it has played, the CSA client
/// connects again and waits for the next game, or logs out and exits.
const CSA_AFTER_GAME_CHOICES: &[&str] = &["reconnect", "exit"];

/// The `csa_after_game` value that compiles in the client's exit after a played
/// game, behind [`CSA_EXIT_AFTER_GAME_CFG`].
const CSA_AFTER_GAME_EXIT: &str = "exit";

/// The `cfg` behind which the CSA client logs out and exits once a game it
/// played is over. A build without it carries no such exit, and one with it
/// carries no reconnection after a played game.
const CSA_EXIT_AFTER_GAME_CFG: &str = "csa_exit_after_game";

/// The `book_file` value that means no `.ybb` book. The engine compares the
/// whole name against it, so a file whose name merely contains it is an
/// ordinary book.
const NO_BOOK: &str = "no_book";

/// The one extension the `.ybb` reader opens, matched without regard to case
/// as the engine matches it.
const BOOK_FILE_EXT: &str = "ybb";

/// What a schema key accepts, and what it generates.
enum Kind {
    /// `i64`, inside an inclusive range. The bounds mirror the corresponding
    /// USI spin option's `min` / `max`.
    Int { min: i64, max: i64 },
    /// `bool`.
    Bool,
    /// `&'static str`, any content.
    Text,
    /// `&'static str`, restricted to a fixed list — the corresponding USI combo
    /// option's choices.
    Choice(&'static [&'static str]),
    /// The expected number of NUMA nodes: an integer, or the string `"auto"`
    /// for whatever the building machine has. Either way the layout is resolved
    /// from that machine and generated as constants; an integer also has to
    /// equal what was resolved, so a binary meant for one machine cannot be
    /// built on another by accident.
    NodeCount,
    /// Which logical CPU each worker is pinned to: the string `"auto"` for a
    /// pick made from the CPUs no earlier build on the same machine has taken
    /// and recorded in the ledger, an explicit CPU list, or `"none"` for no
    /// pinning at all. The chosen CPUs, none for `"none"`, are generated as
    /// constants.
    CpuAssignment,
    /// A list of files, each with a selection weight: an array of
    /// `{ file = "<name>", weight = <n> }` tables, generated as
    /// `&[(&str, u32)]` in the order written. Every `file` is non-empty and
    /// named once, and every `weight` is in `[1, u32::MAX]`.
    WeightedFiles,
    /// `&'static str`: the `.ybb` book's file name inside the book directory,
    /// or [`NO_BOOK`] for none. Any other value is a non-empty file name — no
    /// `/`, no NUL — with a `.ybb` extension and a non-empty stem.
    BookFile,
}

/// Every Cargo feature the schema conditions a constant on: the verbosity
/// features, each implying the one before it, then the features orthogonal to
/// that axis. Which of them are on is the caller's to determine — cargo tells a
/// build script through its `CARGO_FEATURE_*` variables.
///
/// Each including build script uses the half of the gating machinery its crate
/// needs — one declares these features, the other declares none — so an item
/// only the other one constructs is not dead code.
#[allow(dead_code)]
const GATE_FEATURES: &[&str] = &["verbose1", "verbose2", "verbose3", "random"];

/// How a build script treats the feature-gated keys (see [`Gate`]).
#[allow(dead_code)]
enum Gating<'a> {
    /// The crate declares the gating features: those in the list are on, the
    /// gated key's constant is generated behind its feature's `cfg`, and a value
    /// a build without that feature cannot honour meets the gate's own rule.
    Features(&'a [&'a str]),
    /// The crate declares none of the gating features, so it has no `cfg` to
    /// name and no build shape to judge a value against. Every key is rendered
    /// plainly; such a crate reads only ungated ones, and the crate that owns
    /// the features judges the config the whole build shares.
    Absent,
}

/// The NUMA layout of the machine a build ran on, as the resolver handed it
/// back.
///
/// The count is what a pinned `numa_nodes` is checked against; the items are the
/// generated constants describing the layout itself — the CPU list of every node
/// and the system node each one is — which the engine places its memory from,
/// without ever reading `/sys`.
#[allow(dead_code)]
struct ResolvedLayout {
    /// The number of NUMA nodes resolved.
    nodes: usize,
    /// The generated items describing the layout, appended to the generated
    /// module after the node count itself.
    items: String,
}

/// How a build script comes by the layout behind the `numa_nodes` key.
#[allow(dead_code)]
enum Layout<'a> {
    /// Resolve it from the machine doing the building. The crate that compiles
    /// the layout in passes this.
    Resolve(&'a dyn Fn() -> Result<ResolvedLayout, String>),
    /// The crate compiles no layout in, so it neither resolves one nor
    /// generates the constants describing it. Such a crate reads no layout, and
    /// the crate that does is where a `numa_nodes` the machine does not satisfy
    /// is refused.
    Absent,
}

/// What resolving `cpu_assignment` needs: the setting itself, the ledger it is
/// taken against, and how many workers want a CPU.
#[allow(dead_code)]
struct AssignmentRequest<'a> {
    /// The `cpu_assignment` value: `"auto"`, `"none"` or an explicit CPU list.
    spec: &'a str,
    /// The `cpu_ledger` value, as the config wrote it.
    ledger: &'a str,
    /// The `threads` value: how many CPUs the assignment must cover.
    threads: i64,
    /// The `low_priority_worker` value: whether the last worker runs at low
    /// priority on the CPU the machine's non-search threads share.
    low_priority: bool,
}

/// The worker → CPU assignment a build resolved.
#[allow(dead_code)]
struct ResolvedAssignment {
    /// The generated items naming the assigned CPUs and their system nodes,
    /// appended to the generated module after the setting itself.
    items: String,
}

/// How a build script comes by the assignment behind the `cpu_assignment` key.
#[allow(dead_code)]
enum Assignment<'a> {
    /// Resolve it against the machine doing the building and its ledger. Only
    /// the crate that compiles the assignment in passes this, so exactly one
    /// build script per binary takes CPUs from the ledger.
    Resolve(&'a dyn Fn(&AssignmentRequest) -> Result<ResolvedAssignment, String>),
    /// The crate compiles no assignment in, so it neither takes CPUs nor
    /// generates the constants naming them.
    Absent,
}

/// A setting whose constant is conditioned on a Cargo feature: the generated
/// constant carries that feature's `cfg`, so a build without the feature does
/// not merely leave the setting unread — it does not have it. The variants
/// differ in what such a build may put in the config file.
enum Gate {
    /// A setting the engine implements only with a verbosity feature. A build
    /// without it accepts only the one value its code is fixed to, so a setting
    /// that could not take effect is refused rather than silently ignored.
    Verbosity {
        /// The Cargo feature the key needs.
        feature: &'static str,
        /// The only value a build without `feature` accepts.
        fixed: i64,
        /// Why the lower build is fixed to that value, as the second sentence of
        /// the error message.
        because: &'static str,
    },
    /// A setting an off-by-default feature owns, orthogonal to the verbosity
    /// axis. One config file has to build every shape, so a build without the
    /// feature takes any value the range allows; anything but the inert one is
    /// reported as a build warning, since nothing in that build reads it.
    Feature {
        /// The Cargo feature the key needs.
        feature: &'static str,
        /// The value that makes the setting a no-op, and so the one value a
        /// build without the feature ignores without losing anything.
        inert: i64,
    },
}

impl Gate {
    /// The Cargo feature the generated constant's `cfg` names.
    fn feature(&self) -> &'static str {
        match self {
            Gate::Verbosity { feature, .. } | Gate::Feature { feature, .. } => feature,
        }
    }
}

/// One schema entry. `key` is the TOML key; the generated constant's name is
/// that key upper-cased. `usi` names the runtime option the constant replaces,
/// and is carried into the generated doc comment so the mapping is readable
/// from either side.
struct Spec {
    key: &'static str,
    usi: &'static str,
    kind: Kind,
    gate: Option<Gate>,
}

const fn int(key: &'static str, usi: &'static str, min: i64, max: i64) -> Spec {
    Spec {
        key,
        usi,
        kind: Kind::Int { min, max },
        gate: None,
    }
}

/// An `int` key that only takes effect with `feature` (see [`Gate::Verbosity`]).
const fn gated_int(
    key: &'static str,
    usi: &'static str,
    min: i64,
    max: i64,
    feature: &'static str,
    fixed: i64,
    because: &'static str,
) -> Spec {
    Spec {
        key,
        usi,
        kind: Kind::Int { min, max },
        gate: Some(Gate::Verbosity {
            feature,
            fixed,
            because,
        }),
    }
}

/// An `int` key an orthogonal feature owns (see [`Gate::Feature`]).
const fn feature_int(
    key: &'static str,
    usi: &'static str,
    min: i64,
    max: i64,
    feature: &'static str,
    inert: i64,
) -> Spec {
    Spec {
        key,
        usi,
        kind: Kind::Int { min, max },
        gate: Some(Gate::Feature { feature, inert }),
    }
}

/// The `numa_nodes` key: the layout expectation (see [`Kind::NodeCount`]).
const fn node_count(key: &'static str, usi: &'static str) -> Spec {
    Spec {
        key,
        usi,
        kind: Kind::NodeCount,
        gate: None,
    }
}

/// The `cpu_assignment` key: which CPU each worker runs on (see
/// [`Kind::CpuAssignment`]).
const fn cpu_assignment(key: &'static str, usi: &'static str) -> Spec {
    Spec {
        key,
        usi,
        kind: Kind::CpuAssignment,
        gate: None,
    }
}

/// A list of weighted files (see [`Kind::WeightedFiles`]).
const fn weighted_files(key: &'static str, usi: &'static str) -> Spec {
    Spec {
        key,
        usi,
        kind: Kind::WeightedFiles,
        gate: None,
    }
}

/// The `.ybb` book's file name (see [`Kind::BookFile`]).
const fn book_file_name(key: &'static str, usi: &'static str) -> Spec {
    Spec {
        key,
        usi,
        kind: Kind::BookFile,
        gate: None,
    }
}

const fn boolean(key: &'static str, usi: &'static str) -> Spec {
    Spec {
        key,
        usi,
        kind: Kind::Bool,
        gate: None,
    }
}

const fn text(key: &'static str, usi: &'static str) -> Spec {
    Spec {
        key,
        usi,
        kind: Kind::Text,
        gate: None,
    }
}

const fn choice(key: &'static str, usi: &'static str, choices: &'static [&'static str]) -> Spec {
    Spec {
        key,
        usi,
        kind: Kind::Choice(choices),
        gate: None,
    }
}

/// The exact key set a config file must carry — no more, no less.
///
/// Ranges are the runtime declarations' own `min` / `max`, so a value this
/// schema accepts is a value a `setoption`-driven engine would have accepted,
/// and the compiled-in setting cannot drift outside what the option allows.
const SCHEMA: &[Spec] = &[
    // --- Engine core.
    int("usi_hash", "USI_Hash", 1, 33_554_432),
    int("threads", "Threads", 1, MAX_THREADS_SANITY),
    gated_int(
        "multi_pv",
        "MultiPV",
        1,
        600,
        "verbose2",
        1,
        "a build that prints no search `info` line has no way to report a second principal \
         variation, so its root search is single-line",
    ),
    text(
        "original_eval_dir",
        "(none: the directory the network a build converts is read from)",
    ),
    text("eval_dir", "EvalDir"),
    int("fv_scale", "FV_SCALE", 1, 128),
    cpu_assignment(
        "cpu_assignment",
        "(none: the logical CPU each worker thread is pinned to)",
    ),
    text(
        "cpu_ledger",
        "(none: the file recording which CPUs earlier builds on the same machine took)",
    ),
    boolean(
        "low_priority_worker",
        "(none: the last worker runs at low priority on the CPU the non-search threads share)",
    ),
    node_count(
        "numa_nodes",
        "(none: the NUMA-node count the build host must have)",
    ),
    boolean(
        "ponder",
        "(none: keep searching after the engine's own move until the next command)",
    ),
    // --- Opening book. `book_options_v2` is the one key with no USI option
    // behind it: it stands in for the reference's pre-handshake profile file,
    // which no build of this engine reads.
    boolean("book_options_v2", "(none: the book-option profile selector)"),
    boolean("usi_own_book", "USI_OwnBook"),
    boolean("narrow_book", "NarrowBook"),
    int("book_moves", "BookMoves", 0, 10_000),
    int("book_ignore_rate", "BookIgnoreRate", 0, 100),
    book_file_name("book_file", "BookFile"),
    text("book_dir", "BookDir"),
    weighted_files(
        "yorkie_book_files",
        "(none: the yorkie books probed ahead of `BookFile`, one drawn per game by weight)",
    ),
    int(
        "yorkie_book_path_skip_moves",
        "(none: leading moves of the `position` command the yorkie-book path leaves out)",
        0,
        1_024,
    ),
    int("book_eval_diff", "BookEvalDiff", 0, 99_999),
    int("book_eval_black_diff", "BookEvalBlackDiff", 0, 99_999),
    int("book_eval_white_diff", "BookEvalWhiteDiff", 0, 99_999),
    int(
        "book_eval_black_limit",
        "BookEvalBlackLimit",
        -99_999,
        99_999,
    ),
    int(
        "book_eval_white_limit",
        "BookEvalWhiteLimit",
        -99_999,
        99_999,
    ),
    int("book_depth_limit", "BookDepthLimit", 0, 99_999),
    int("book_depth_black_limit", "BookDepthBlackLimit", 0, 99_999),
    int("book_depth_white_limit", "BookDepthWhiteLimit", 0, 99_999),
    boolean("book_on_the_fly", "BookOnTheFly"),
    boolean("consider_book_move_count", "ConsiderBookMoveCount"),
    int("book_pv_moves", "BookPvMoves", 1, 246),
    boolean("ignore_book_ply", "IgnoreBookPly"),
    boolean("flipped_book", "FlippedBook"),
    int(
        "book_repetition_ply",
        "(none: plies of the `.ybb` book's own line followed from each candidate for a repetition draw)",
        1,
        64,
    ),
    boolean(
        "book_ignore_repeated_root",
        "(none: leave the `.ybb` book at a root the game has already reached)",
    ),
    // --- Search behaviour.
    choice(
        "entering_king_rule",
        "EnteringKingRule",
        ENTERING_KING_RULE_CHOICES,
    ),
    gated_int(
        "depth_limit",
        "DepthLimit",
        0,
        2_147_483_647,
        "verbose2",
        0,
        "a search-depth ceiling is an analysis device, and the `go depth` clause that is its only \
         other source needs the same feature, so a build without it carries no depth ceiling at \
         all and bounds every search by the clock",
    ),
    gated_int(
        "nodes_limit",
        "NodesLimit",
        0,
        i64::MAX,
        "verbose2",
        0,
        "a node ceiling is an analysis device, and the `go nodes` clause that is its only other \
         source needs the same feature, so a build without it carries no node ceiling at all and \
         bounds every search by the clock",
    ),
    int("max_moves_to_draw", "MaxMovesToDraw", 0, 100_000),
    choice(
        "mate_on_max_move",
        "(none: what a mate delivered by the last move the move limit allows is worth)",
        MATE_ON_MAX_MOVE_CHOICES,
    ),
    int(
        "repetition_look_back",
        "(none: how many plies back the search looks for a repetition, 0 for no limit)",
        0,
        100_000,
    ),
    boolean(
        "flatten_winning_mate",
        "(none: score every forced mate the engine delivers with one flat value)",
    ),
    int("pv_interval", "PvInterval", 0, 100_000_000),
    boolean("consideration_mode", "ConsiderationMode"),
    boolean("output_fail_lh_pv", "OutputFailLHPV"),
    int("draw_value_black", "DrawValueBlack", -30_000, 30_000),
    int("draw_value_white", "DrawValueWhite", -30_000, 30_000),
    int("resign_value", "ResignValue", 0, 99_999),
    boolean("generate_all_legal_moves", "GenerateAllLegalMoves"),
    feature_int(
        "random",
        "(none: the static-evaluation noise amplitude)",
        0,
        100,
        "random",
        0,
    ),
    int(
        "ponder_root_moves",
        "(none: root moves the search after the engine's own move reads unreduced)",
        0,
        255,
    ),
    int(
        "ponder_root_margin",
        "(none: score margin, in centipawns, past which that search reduces a root move)",
        1,
        30_000,
    ),
    int(
        "ponder_credit",
        "(none: percent of that search's time on the opponent's reply counted as spent)",
        0,
        100,
    ),
    boolean(
        "lazy_smp_spread",
        "(none: a parallel worker that keeps meeting other workers' results shifts its move order)",
    ),
    boolean(
        "lazy_smp_defer",
        "(none: a parallel worker puts off a move another worker is searching)",
    ),
    int(
        "tt_replace_depth_margin",
        "(none: how much shallower a store may be and still overwrite a same-position entry)",
        0,
        8,
    ),
    // --- Time management.
    int("network_delay", "NetworkDelay", 0, 10_000),
    int("network_delay2", "NetworkDelay2", 0, 10_000),
    int("minimum_thinking_time", "MinimumThinkingTime", 1, 100_000),
    int("slow_mover", "SlowMover", 1, 1_000),
    boolean("round_up_to_full_second", "RoundUpToFullSecond"),
    // --- Search parameters. The search crate's build script reads the file this
    // names unless `YORKIE_SPSA_CONFIG` names another.
    text(
        "spsa_config",
        "(none: the SPSA settings file the search and time-allocation parameters' values are read from)",
    ),
    // --- CSA client. Read by a `csa` build only; the USI engine has no
    // connection to make again.
    choice(
        "csa_after_game",
        "(none: whether the CSA client connects again after a game it played, or exits)",
        CSA_AFTER_GAME_CHOICES,
    ),
];

/// A parsed scalar, with the source line it came from for diagnostics.
struct Entry {
    value: Value,
    line: usize,
}

enum Value {
    Int(i64),
    Bool(bool),
    Str(String),
    /// An array of inline tables, the only array the subset has.
    Array(Vec<Table>),
}

/// An inline table's `key = value` pairs in the order written. Its values are
/// scalars.
type Table = Vec<(String, Value)>;

impl Value {
    fn type_name(&self) -> &'static str {
        match self {
            Value::Int(_) => "integer",
            Value::Bool(_) => "boolean",
            Value::Str(_) => "string",
            Value::Array(_) => "array",
        }
    }
}

/// Parse the accepted TOML subset into `key -> entry`: `key = value` pairs
/// whose values are integers, booleans, basic strings or arrays of inline
/// tables, plus `#` comments and blank lines. An array may run over several
/// lines, up to the one that closes it.
///
/// Anything else is an error rather than something quietly skipped, because a
/// line the engine config does not understand is a setting the operator believes
/// they made.
///
/// `label` is the file name used in messages.
fn parse_config(contents: &str, label: &str) -> Result<BTreeMap<String, Entry>, String> {
    let mut entries: BTreeMap<String, Entry> = BTreeMap::new();

    let mut lines = contents.lines().enumerate();
    while let Some((idx, raw)) = lines.next() {
        let line_no = idx + 1;
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            return Err(at(
                label,
                line_no,
                "table headers are not supported; the engine config is a flat key = value list",
            ));
        }
        let Some((key, value)) = line.split_once('=') else {
            return Err(at(label, line_no, "expected `key = value`"));
        };
        let key = key.trim();
        if key.is_empty() || !key.bytes().all(is_key_byte) {
            return Err(at(
                label,
                line_no,
                &format!("`{key}` is not a valid key (lowercase letters, digits and `_` only)"),
            ));
        }
        let mut value = value.trim().to_string();
        if value.starts_with('[') {
            while bracket_depth(&value) > 0 {
                let Some((_, next)) = lines.next() else {
                    return Err(at(label, line_no, "unterminated array value"));
                };
                value.push(' ');
                value.push_str(strip_comment(next).trim());
            }
        }
        let value = parse_value(&value, label, line_no)?;
        if let Some(prev) = entries.insert(
            key.to_string(),
            Entry {
                value,
                line: line_no,
            },
        ) {
            return Err(at(
                label,
                line_no,
                &format!("key `{key}` is set twice (first at line {})", prev.line),
            ));
        }
    }

    Ok(entries)
}

fn is_key_byte(b: u8) -> bool {
    b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'
}

/// Drop a trailing `#` comment, leaving `#` inside a basic string alone.
fn strip_comment(line: &str) -> &str {
    let mut in_string = false;
    for (i, &b) in line.as_bytes().iter().enumerate() {
        match b {
            b'"' => in_string = !in_string,
            b'#' if !in_string => return &line[..i],
            _ => {}
        }
    }
    line
}

/// How many `[` outside a string are still open at the end of `text`.
fn bracket_depth(text: &str) -> i64 {
    let mut in_string = false;
    let mut depth = 0;
    for b in text.bytes() {
        match b {
            b'"' => in_string = !in_string,
            b'[' if !in_string => depth += 1,
            b']' if !in_string => depth -= 1,
            _ => {}
        }
    }
    depth
}

/// Split `text` at every `sep` that is outside a string and outside any
/// bracket or brace.
fn split_top_level(text: &str, sep: u8) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut in_string = false;
    let mut depth = 0i64;
    let mut start = 0;
    for (i, b) in text.bytes().enumerate() {
        match b {
            b'"' => in_string = !in_string,
            b'[' | b'{' if !in_string => depth += 1,
            b']' | b'}' if !in_string => depth -= 1,
            _ if b == sep && !in_string && depth == 0 => {
                parts.push(&text[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(&text[start..]);
    parts
}

/// Parse the inside of an array's brackets: inline tables separated by
/// commas, with a trailing comma allowed.
fn parse_array(body: &str, label: &str, line_no: usize) -> Result<Value, String> {
    let mut parts: Vec<&str> = split_top_level(body, b',')
        .into_iter()
        .map(str::trim)
        .collect();
    if parts.last().is_some_and(|last| last.is_empty()) {
        parts.pop();
    }
    let mut tables = Vec::with_capacity(parts.len());
    for part in parts {
        let Some(inner) = part
            .strip_prefix('{')
            .and_then(|rest| rest.strip_suffix('}'))
        else {
            return Err(at(
                label,
                line_no,
                &format!(
                    "`{part}` is not an inline table; an array element is \
                     `{{ key = value, ... }}`"
                ),
            ));
        };
        tables.push(parse_table(inner, label, line_no)?);
    }
    Ok(Value::Array(tables))
}

/// Parse the inside of an inline table's braces: scalar `key = value` pairs
/// separated by commas.
fn parse_table(body: &str, label: &str, line_no: usize) -> Result<Table, String> {
    let mut table: Table = Vec::new();
    for pair in split_top_level(body, b',') {
        let Some((key, value)) = pair.split_once('=') else {
            return Err(at(
                label,
                line_no,
                &format!("expected `key = value` in an inline table, got `{}`", pair.trim()),
            ));
        };
        let key = key.trim();
        if key.is_empty() || !key.bytes().all(is_key_byte) {
            return Err(at(
                label,
                line_no,
                &format!("`{key}` is not a valid key (lowercase letters, digits and `_` only)"),
            ));
        }
        let value = value.trim();
        if split_top_level(value, b'=').len() > 1 {
            return Err(at(
                label,
                line_no,
                "two fields of an inline table must be separated by `,`",
            ));
        }
        if value.starts_with('[') || value.starts_with('{') {
            return Err(at(
                label,
                line_no,
                "an inline table holds only integers, booleans and quoted strings",
            ));
        }
        if table.iter().any(|(k, _)| k == key) {
            return Err(at(
                label,
                line_no,
                &format!("key `{key}` is set twice in one inline table"),
            ));
        }
        table.push((key.to_string(), parse_value(value, label, line_no)?));
    }
    Ok(table)
}

fn parse_value(raw: &str, label: &str, line_no: usize) -> Result<Value, String> {
    if raw.is_empty() {
        return Err(at(label, line_no, "missing value after `=`"));
    }
    if let Some(rest) = raw.strip_prefix('[') {
        let Some(body) = rest.strip_suffix(']') else {
            return Err(at(label, line_no, "an array value must end with `]`"));
        };
        return parse_array(body, label, line_no);
    }
    if let Some(rest) = raw.strip_prefix('"') {
        let Some(body) = rest.strip_suffix('"') else {
            return Err(at(label, line_no, "unterminated string value"));
        };
        if body.contains('"') {
            return Err(at(label, line_no, "a string value may not contain a quote"));
        }
        if body.contains('\\') {
            return Err(at(
                label,
                line_no,
                "escape sequences are not supported in a string value",
            ));
        }
        return Ok(Value::Str(body.to_string()));
    }
    match raw {
        "true" => return Ok(Value::Bool(true)),
        "false" => return Ok(Value::Bool(false)),
        _ => {}
    }
    let digits: String = raw.chars().filter(|c| *c != '_').collect();
    match digits.parse::<i64>() {
        Ok(v) => Ok(Value::Int(v)),
        Err(_) => Err(at(
            label,
            line_no,
            &format!("`{raw}` is not an integer, a boolean, or a quoted string"),
        )),
    }
}

fn at(label: &str, line: usize, msg: &str) -> String {
    format!("{label}:{line}: {msg}")
}

/// The pure pipeline's output.
#[derive(Debug)]
struct Generated {
    /// The generated Rust module.
    code: String,
    /// Settings this build compiles but cannot honour, for the including build
    /// script to surface. Only the build script whose crate declares the gating
    /// features can produce, or has to report, any.
    #[allow(dead_code)]
    warnings: Vec<String>,
    /// The `cfg` names of the [`CFG_SWITCHES`] this config turns on, for the
    /// build scripts whose crates hold code behind them.
    #[allow(dead_code)]
    cfgs: Vec<&'static str>,
}

/// The boolean keys whose `true` compiles code in rather than only setting a
/// constant: each with the `cfg` name a build script sets for it. A switch whose
/// code reshapes data structures cannot be folded away behind a constant, and a
/// build with the switch off has to be exactly the build without the code.
#[allow(dead_code)]
const CFG_SWITCHES: &[(&str, &str)] = &[
    ("lazy_smp_spread", "lazy_smp_spread"),
    ("lazy_smp_defer", "lazy_smp_defer"),
    ("low_priority_worker", "low_priority_worker"),
];

/// The `repetition_look_back` the search judges with its plain twenty-ply
/// walk alone (the search state's `REPETITION_WINDOW`, which a build script
/// cannot import). Any other value — a different window or none at all — compiles
/// in the index of the game before the search root, behind
/// [`REPETITION_INDEX_CFG`], which only the search's build script sets.
const REPETITION_LOOK_BACK_WALKED: i64 = 20;

/// The `cfg` behind which the search carries the index of the game before its
/// root (see [`REPETITION_LOOK_BACK_WALKED`]).
const REPETITION_INDEX_CFG: &str = "repetition_index";

/// Type-check and range-check every schema key against the parsed file, reject
/// anything left over, and render the generated module.
///
/// `label` names the file in messages, `source` is the path recorded in the
/// generated header, and `name` is the config's identity (its file stem).
/// `gating` says how this build treats the feature-gated keys, `layout` how it
/// comes by the machine's NUMA layout, and `assignment` how it comes by the CPU
/// each worker is pinned to.
fn generate(
    entries: &BTreeMap<String, Entry>,
    label: &str,
    source: &str,
    name: &str,
    gating: &Gating,
    layout: &Layout,
    assignment: &Assignment,
) -> Result<Generated, String> {
    // Unknown keys first: a typo'd key would otherwise be reported as the schema
    // key it was meant to be, going missing.
    let unknown: Vec<&str> = entries
        .keys()
        .map(String::as_str)
        .filter(|k| !SCHEMA.iter().any(|s| s.key == *k))
        .collect();
    if !unknown.is_empty() {
        return Err(format!(
            "{label}: unknown key(s): {}\n       \
             the engine config schema is exact — remove them, or add them to SCHEMA in \
             this crate's build_config.rs",
            unknown.join(", ")
        ));
    }

    let mut warnings = Vec::new();
    let mut out = String::new();
    let _ = write!(
        out,
        "// @generated from `{source}`. Do not edit: edit the config and rebuild.\n\n\
         /// The file-stem of the config instance compiled into this binary.\n\
         pub const CONFIG_NAME: &str = \"{}\";\n\n",
        escape(name)
    );

    for spec in SCHEMA {
        let Some(entry) = entries.get(spec.key) else {
            return Err(format!("{label}: required key `{}` is missing", spec.key));
        };
        let const_name = spec.key.to_ascii_uppercase();
        if let Gating::Features(active) = gating
            && let Some(gate) = &spec.gate
            && let Value::Int(v) = &entry.value
            && !active.contains(&gate.feature())
        {
            match gate {
                Gate::Verbosity {
                    feature,
                    fixed,
                    because,
                } if *v != *fixed => {
                    return Err(at(
                        label,
                        entry.line,
                        &format!(
                            "`{}` = {v} needs a `{feature}` build: {because}. This build does not \
                             have that feature, so the only value it accepts is {fixed} — set the \
                             key to that, or build with `--features {feature}`",
                            spec.key
                        ),
                    ));
                }
                Gate::Feature { feature, inert } if *v != *inert => {
                    warnings.push(at(
                        label,
                        entry.line,
                        &format!(
                            "`{}` = {v} has no effect: the `{feature}` feature is off in this \
                             build, so nothing reads the setting — build with \
                             `--features {feature}`, or set the key to {inert}",
                            spec.key
                        ),
                    ));
                }
                _ => {}
            }
        }
        let rendered = match (&spec.kind, &entry.value) {
            (Kind::Int { min, max }, Value::Int(v)) => {
                if v < min || v > max {
                    return Err(at(
                        label,
                        entry.line,
                        &format!("`{}` = {v} is outside [{min}, {max}]", spec.key),
                    ));
                }
                format!("pub const {const_name}: i64 = {v};")
            }
            (Kind::Bool, Value::Bool(v)) => format!("pub const {const_name}: bool = {v};"),
            (Kind::Text, Value::Str(v)) => {
                format!("pub const {const_name}: &str = \"{}\";", escape(v))
            }
            (Kind::Choice(choices), Value::Str(v)) => {
                if spec.key == "entering_king_rule"
                    && REMOVED_ENTERING_KING_RULES.contains(&v.as_str())
                {
                    return Err(at(
                        label,
                        entry.line,
                        &format!(
                            "`{}` = \"{v}\": the handicap-aware rules are not supported, since \
                             this engine plays even games only; use one of: {}",
                            spec.key,
                            choices.join(", ")
                        ),
                    ));
                }
                if !choices.contains(&v.as_str()) {
                    return Err(at(
                        label,
                        entry.line,
                        &format!(
                            "`{}` = \"{v}\" is not one of: {}",
                            spec.key,
                            choices.join(", ")
                        ),
                    ));
                }
                format!("pub const {const_name}: &str = \"{}\";", escape(v))
            }
            (Kind::BookFile, Value::Str(v)) => {
                book_file_of(spec.key, v).map_err(|e| at(label, entry.line, &e))?;
                format!("pub const {const_name}: &str = \"{}\";", escape(v))
            }
            (Kind::NodeCount, value) => {
                let Layout::Resolve(resolve) = layout else {
                    // This crate compiles no layout in, so there is nothing to
                    // resolve it against and no constant to generate from it.
                    continue;
                };
                let pinned = match value {
                    Value::Str(s) if s == "auto" => None,
                    Value::Int(v) if (1..=MAX_NUMA_NODES_SANITY).contains(v) => Some(*v),
                    Value::Int(v) => {
                        return Err(at(
                            label,
                            entry.line,
                            &format!(
                                "`{}` = {v} is outside [1, {MAX_NUMA_NODES_SANITY}]",
                                spec.key
                            ),
                        ));
                    }
                    other => {
                        return Err(at(
                            label,
                            entry.line,
                            &format!(
                                "`{}` must be an integer or \"auto\", got {}",
                                spec.key,
                                other.type_name()
                            ),
                        ));
                    }
                };
                let resolved = resolve().map_err(|e| {
                    at(
                        label,
                        entry.line,
                        &format!(
                            "cannot resolve the NUMA layout of this host: {e}\n       \
                             the engine compiles the layout of the machine it is built on into \
                             the binary, so building it needs a Linux host whose sysfs reports \
                             one, or reports none at all (no `devices/system/node` \
                             directory), which counts as one node"
                        ),
                    )
                })?;
                if let Some(pinned) = pinned
                    && pinned as usize != resolved.nodes
                {
                    return Err(at(
                        label,
                        entry.line,
                        &format!(
                            "`{}` = {pinned} is not what this host has: it resolves to {} \
                             NUMA node(s) — build on a machine with {pinned}, or set the key to \
                             \"auto\"",
                            spec.key, resolved.nodes
                        ),
                    ));
                }
                format!(
                    "pub const {const_name}: usize = {};\n{}",
                    resolved.nodes, resolved.items
                )
            }
            (Kind::CpuAssignment, value) => {
                let Assignment::Resolve(resolve) = assignment else {
                    // This crate pins no worker, so it takes no CPU from the
                    // ledger and generates no constant naming one.
                    continue;
                };
                let Value::Str(spec_value) = value else {
                    return Err(at(
                        label,
                        entry.line,
                        &format!(
                            "`{}` must be \"auto\", \"none\" or a CPU list such as \"0,2,4-7\", \
                             got {}",
                            spec.key,
                            value.type_name()
                        ),
                    ));
                };
                let Some(Value::Str(ledger)) = entries.get("cpu_ledger").map(|e| &e.value) else {
                    return Err(at(
                        label,
                        entry.line,
                        &format!(
                            "`{}` is taken against `cpu_ledger`, which this config does not give \
                             as a string",
                            spec.key
                        ),
                    ));
                };
                let Some(Value::Int(threads)) = entries.get("threads").map(|e| &e.value) else {
                    return Err(at(
                        label,
                        entry.line,
                        &format!(
                            "`{}` covers one CPU per `threads`, which this config does not give \
                             as an integer",
                            spec.key
                        ),
                    ));
                };
                let Some(Value::Bool(low_priority)) =
                    entries.get("low_priority_worker").map(|e| &e.value)
                else {
                    return Err(at(
                        label,
                        entry.line,
                        &format!(
                            "`{}` places the worker `low_priority_worker` lowers, which this \
                             config does not give as a boolean",
                            spec.key
                        ),
                    ));
                };
                let resolved = resolve(&AssignmentRequest {
                    spec: spec_value,
                    ledger,
                    threads: *threads,
                    low_priority: *low_priority,
                })
                .map_err(|e| at(label, entry.line, &e))?;
                format!(
                    "pub const {const_name}: &str = \"{}\";\n{}",
                    escape(spec_value),
                    resolved.items
                )
            }
            (Kind::WeightedFiles, Value::Array(tables)) => {
                let files = weighted_files_of(spec.key, tables)
                    .map_err(|e| at(label, entry.line, &e))?;
                let items: Vec<String> = files
                    .iter()
                    .map(|(file, weight)| format!("(\"{}\", {weight})", escape(file)))
                    .collect();
                format!(
                    "pub const {const_name}: &[(&str, u32)] = &[{}];",
                    items.join(", ")
                )
            }
            (kind, value) => {
                return Err(at(
                    label,
                    entry.line,
                    &format!(
                        "`{}` must be {}, got {}",
                        spec.key,
                        expected(kind),
                        value.type_name()
                    ),
                ));
            }
        };
        let _ = writeln!(out, "/// USI option `{}`.", spec.usi);
        if let Gating::Features(_) = gating
            && let Some(gate) = &spec.gate
        {
            let _ = writeln!(out, "#[cfg(feature = \"{}\")]", gate.feature());
        }
        let _ = writeln!(out, "{rendered}");
    }

    let mut cfgs: Vec<&'static str> = CFG_SWITCHES
        .iter()
        .filter(|(key, _)| matches!(entries.get(*key), Some(Entry { value: Value::Bool(true), .. })))
        .map(|(_, cfg)| *cfg)
        .collect();
    if matches!(
        entries.get("repetition_look_back"),
        Some(Entry { value: Value::Int(look_back), .. })
            if *look_back != REPETITION_LOOK_BACK_WALKED
    ) {
        cfgs.push(REPETITION_INDEX_CFG);
    }
    if matches!(
        entries.get("csa_after_game"),
        Some(Entry { value: Value::Str(v), .. }) if v == CSA_AFTER_GAME_EXIT
    ) {
        cfgs.push(CSA_EXIT_AFTER_GAME_CFG);
    }

    Ok(Generated {
        code: out,
        warnings,
        cfgs,
    })
}

fn expected(kind: &Kind) -> &'static str {
    match kind {
        Kind::Int { .. } => "an integer",
        Kind::Bool => "a boolean",
        Kind::Text | Kind::Choice(_) | Kind::BookFile => "a string",
        Kind::NodeCount => "an integer or \"auto\"",
        Kind::CpuAssignment => "\"auto\", \"none\" or a CPU list",
        Kind::WeightedFiles => "an array of `{ file = \"<name>\", weight = <n> }` tables",
    }
}

/// The `(file, weight)` pairs of a [`Kind::WeightedFiles`] key, in the order
/// written, or why the array is refused. Entries are numbered from 1 in the
/// message, as the operator counts them.
fn weighted_files_of(key: &str, tables: &[Table]) -> Result<Vec<(String, u32)>, String> {
    let mut files: Vec<(String, u32)> = Vec::with_capacity(tables.len());
    for (i, table) in tables.iter().enumerate() {
        let n = i + 1;
        let mut file = None;
        let mut weight = None;
        for (field, value) in table {
            match (field.as_str(), value) {
                ("file", Value::Str(s)) => file = Some(s),
                ("weight", Value::Int(w)) => weight = Some(*w),
                ("file", other) => {
                    return Err(format!(
                        "`{key}` entry {n}: `file` must be a string, got {}",
                        other.type_name()
                    ));
                }
                ("weight", other) => {
                    return Err(format!(
                        "`{key}` entry {n}: `weight` must be an integer, got {}",
                        other.type_name()
                    ));
                }
                (other, _) => {
                    return Err(format!(
                        "`{key}` entry {n}: unknown field `{other}`; an entry is \
                         `{{ file = \"<name>\", weight = <n> }}`"
                    ));
                }
            }
        }
        let Some(file) = file else {
            return Err(format!("`{key}` entry {n} has no `file`"));
        };
        let Some(weight) = weight else {
            return Err(format!("`{key}` entry {n} has no `weight`"));
        };
        if file.is_empty() {
            return Err(format!("`{key}` entry {n}: `file` is empty"));
        }
        let Ok(weight) = u32::try_from(weight) else {
            return Err(format!(
                "`{key}` entry {n}: `weight` = {weight} is outside [1, {}]",
                u32::MAX
            ));
        };
        if weight < 1 {
            return Err(format!(
                "`{key}` entry {n}: `weight` = {weight} is outside [1, {}]",
                u32::MAX
            ));
        }
        if let Some(first) = files.iter().position(|(f, _)| f == file) {
            return Err(format!(
                "`{key}` names `{file}` twice (entries {} and {n})",
                first + 1
            ));
        }
        files.push((file.clone(), weight));
    }
    Ok(files)
}

/// Why a [`Kind::BookFile`] value is refused, if it is.
///
/// The value is joined onto the book directory as one path component, so a
/// separator would reach outside it, and only a `.ybb` name is ever opened: any
/// other extension would build a binary that reports an unsupported format at
/// every `isready` and plays bookless.
fn book_file_of(key: &str, name: &str) -> Result<(), String> {
    if name == NO_BOOK {
        return Ok(());
    }
    let refuse = |why: &str| {
        Err(format!(
            "`{key}` = \"{name}\" {why}; the value is \"{NO_BOOK}\" for no book, or the \
             name of a `.{BOOK_FILE_EXT}` file inside `book_dir`"
        ))
    };
    if name.is_empty() {
        return refuse("is empty");
    }
    if name.contains('/') {
        return refuse("is a path, not a file name (`book_dir` names the directory)");
    }
    if name.contains('\0') {
        return refuse("contains a NUL byte");
    }
    match name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() && ext.eq_ignore_ascii_case(BOOK_FILE_EXT) => Ok(()),
        Some(("", _) | (_, "")) | None => refuse(&format!("has no `.{BOOK_FILE_EXT}` extension")),
        Some((_, ext)) => refuse(&format!(
            "has the extension `.{ext}`, which the book reader does not open"
        )),
    }
}

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Parse and render in one step — the whole pure pipeline, for a caller that has
/// already read the bytes.
fn compile_config(
    contents: &str,
    label: &str,
    source: &str,
    name: &str,
    gating: &Gating,
    layout: &Layout,
    assignment: &Assignment,
) -> Result<Generated, String> {
    let entries = parse_config(contents, label)?;
    generate(&entries, label, source, name, gating, layout, assignment)
}

// The config-path resolution is kept here, and kept pure — the caller reads the
// environment — so it is covered by the same tests as the schema. Getting it
// wrong is the quiet failure mode the whole mechanism has to avoid: a build that
// silently reads a config the operator did not mean to select.

/// Resolve the config file to read from the raw `YORKIE_CONFIG` value. Unset
/// selects the checked-in play config.
///
/// A relative path is taken against the repository root, so
/// `YORKIE_CONFIG=configs/test.toml` means the same thing from any working
/// directory: cargo runs a build script with the package directory as its cwd,
/// so a cwd-relative rule would name a different file depending on which crate
/// triggered the build.
fn config_path(repo_root: &Path, raw: Option<OsString>) -> PathBuf {
    let raw = raw
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_CONFIG));
    if raw.is_absolute() {
        raw
    } else {
        repo_root.join(raw)
    }
}

/// The config's file stem — the identity a build records for itself.
fn config_name(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "unnamed".to_string())
}

/// The config path as it appears in the generated header: repository-relative
/// when it lives inside the repository, so the generated file does not bake an
/// absolute build-machine path into an otherwise reproducible artefact.
fn display_source(repo_root: &Path, path: &Path) -> String {
    path.trim_prefix(repo_root).display().to_string()
}
