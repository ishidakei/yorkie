# Changelog

## Unreleased

The toolchain pin moves to Rust
1.100.1. Every crate declares Rust 1.100
as its minimum (`rust-version`), and
cargo refuses to build the workspace
with an older toolchain.

The yorkie book is read in its version 4
layout as well as version 3, specified
in `specs/yorkie-book-format.md`. In
version 4 the top 2 bits of an entry's
move count name which side, once the
game leaves the yorkie book from that
entry, stops consulting the `.ybb` book
for the rest of the game; a file whose
entry holds 3 there is refused. The
engine does not yet act on the value.

## 3.4.0

A build speaks one protocol: the `csa`
feature makes the `yorkie` binary a
client of the CSA server protocol
(version 1.2.1) in place of the USI
engine. The client reads its server and
login from `YORKIE_CSA_*` environment
variables, holds the server's move
limit and declaration rule against the
build's, logs in again after a lost
connection and resumes the game the
server offers back, and in `verbose2`
builds sends the evaluation and the
principal variation as a comment on
each searched move. The `tune` feature
and `YORKIE_TUNE` are gone: the search
and time-allocation parameters are
compiled in from an SPSA settings file
named by the new `spsa_config` key or
by `YORKIE_SPSA_CONFIG`.
`configs/spsa/yaneuraou.toml` holds
YaneuraOu's values and
`configs/spsa/yorkie.toml`, which the
default config names, the tuned values
the engine plays with. The search
follows YaneuraOu's V9.96 search and
the upstream changes after it,
including its entering-king declaration
checks, its packed transposition-table
cluster and the side to move as bit 0
of every key. The default config values
a draw at 0 for both colours.
`quick_draw` is gone: the sixteen-ply
repetition check is always on, and the
new `repetition_look_back` sets its
window (16 by default). New keys:
`mate_on_max_move` (`"draw"` or `"win"`
for a mate delivered by the last move
`max_moves_to_draw` allows; `"draw"` by
default), and `book_repetition_ply` and
`book_ignore_repeated_root` (the `.ybb`
probe values a candidate whose book line
repeats as a draw, and leaves the book
at a position the game has already
reached; both on by default), the
latter also leaving out the moves
`yorkie_book_path_skip_moves` names.
`book_file` takes any `.ybb` file name.
The yorkie book is read in its version 3
layout only, specified in
`specs/yorkie-book-format.md`.
`isready`'s book reports name the
format and the file, a `verbose1` build
names the book a book move came from,
and a `verbose2` search stopped inside
an iteration prints none of that
iteration's PV lines. On AVX-512 the
feature-transformer weights are packed
to a byte each, accumulator updates run
in register tiles, and the bishop and
rook attacks have their own kernels.
The accumulator is derived at the first
evaluation instead of at every move,
the search's history tables live in
large-page blocks per worker and per
NUMA node, the pawn-drop mask follows
yaneurao/YaneuraOu#358, and functions
are aligned to 32 bytes, raising search
throughput. The toolchain pin moves to
Rust 1.100.0.

## 3.3.0

The play config now consults the `.ybb`
book at every ply and matches its
entries by board alone, scores a draw
-240 for black and +240 for white, and
ends a game at move 512. A second book
format, the yorkie book, is probed ahead
of the `.ybb` book with the whole game
path: `yorkie_book_files` lists weighted
files, one drawn at each `usinewgame`
and named on an `info string`, and
`yorkie_book_path_skip_moves` leaves a
server's opening preamble out of the
path. New build-time keys:
`flatten_winning_mate` and `quick_draw`
(both on in the play config),
`ponder_root_moves` and
`ponder_root_margin` (the ponder search
reads its root moves to full depth),
`ponder_credit` (pondered time counts
against the next search),
`low_priority_worker` (the last worker
at nice 19 beside the engine's other
threads, which are now pinned to the
lowest-numbered CPU),
`tt_replace_depth_margin`, and
`lazy_smp_spread` and `lazy_smp_defer`
(off by default). `cpu_assignment`
accepts `"none"` to pin nothing. A
one-ply mate is stored in the table
relative to its position. `verbose1`'s
statistics line adds `evals` and
`eval_tt_hits`, and a `verbose3` bench
ends with one. New measuring features:
`tune` (search parameters set from
`YORKIE_TUNE`) and `dupstats` (how
parallel workers duplicate each other's
work). The evaluation's accumulator
updates write each child directly and
run column by column, raising search
throughput on unchanged node counts.

## 3.2.0

Settings are compiled in from a TOML
file under `configs/` (a plain build
reads the play config); the engine has
no USI options, reads no option files,
and ignores `setoption`. Commands and
output are chosen by three Cargo
features, `verbose1` to `verbose3`: the
build with none of them is the match
build and prints only `bestmove`;
MultiPV and the analysis `go` limits
need `verbose2`, `bench` needs
`verbose3`. `bestmove` carries the move
alone. USI pondering is replaced by a
`ponder` setting that keeps searching
after the reply until the next command.
Search `info` lines report `nps`,
`time` and `hashfull`, and drop a zero
`seldepth`; `verbose1` adds a per-reply
statistics line. The NUMA layout and
each worker's logical CPU are fixed at
build time, and `isready` refuses a
machine that differs. The network is
converted at build time into a
kernel-ready file; the transposition
table is a build-time-sized static. New
off-by-default features: `tt-entry16`
(full 64-bit table keys) and `random`
(per-game evaluation noise). Hot-path
work (inline buffers, no allocation per
`go` or `position`, settings read as
constants, `-C jump-tables=no`) raises
search throughput on unchanged node
counts. Release builds keep the line
table. Toolchain pinned to Rust 1.98.1.

## 3.1.0

Global allocator switched to mimalloc
(~+2% NPS measured at 1-2 threads; the
allocator-contention benefit grows with
thread count). Toolchain pinned to Rust
1.98.0. Test coverage expanded with
property tests (do/undo round-trip,
move-generation invariants,
incremental-vs-refresh eval parity);
quality gates tightened. Module layout
modernized (sibling-file form,
lint-enforced).

## 3.0.0

The tree is replaced wholesale with the
YaneuraOu Rust port, imported from
attic-shogi. The apery_rust-based tree
it replaces is preserved as v2.0.0 in this
repository's history.

## 2.0.0

apery_rust-based engine. Entered
Denryu-sen 7 TSEC part 1.
