//! Search layer: the alpha-beta search, its move ordering and histories, the
//! root move list, time management and the opening book probe.
//!
//! Search may depend on Evaluation (`yorkie-eval`) and State
//! (`yorkie-state`), never on Protocol; Protocol calls into this crate and
//! never reaches Evaluation directly.
//!
//! [`QSearch`] is one worker's search; [`QSearch::new`] builds it over a
//! loaded network.

pub mod book;
// The positions a path-dependent value rests on: only a build that reports
// them.
#[cfg(feature = "verbose3")]
pub mod causes;
// What each parallel worker takes from the others: only a build that measures
// it.
#[cfg(feature = "dupstats")]
pub mod channels;
mod config;
// The CSA client's log, which the main worker's PV lines are written to in a
// `csa` build: only that build.
#[cfg(feature = "csa")]
pub mod csa_log;
// The CSA client's connection, which the main worker's PV lines are sent over
// in a game that asks for its search to be reported: only a `csa` build.
#[cfg(feature = "csa")]
pub mod csa_wire;
// Parallel workers putting off a move another worker is searching: only a
// build that asks for it, through the config or the feature.
#[cfg(lazy_smp_defer)]
pub mod defer;
// How parallel workers repeat each other's work: only a build that measures it.
#[cfg(feature = "dupstats")]
pub mod dupstats;
pub mod history;
pub mod movepick;
pub mod params;
// The pairs of functions that show a parameter compiles to its constant: only
// the build of the binary that carries them.
#[cfg(feature = "param-probes")]
#[doc(hidden)]
pub mod probes;
// Where the main worker's PV lines go, and how one is rendered: only a build
// that prints them.
#[cfg(feature = "verbose2")]
pub mod pv_sink;
pub mod qsearch;
pub mod root;
// Parallel workers shifting their move order apart: only a build that asks for
// it, through the config or the feature.
#[cfg(lazy_smp_spread)]
pub mod spread;
/// The text forms this crate's own unit tests read through.
///
/// The engine speaks bytes: an SFEN and a USI move are `&[u8]` everywhere it
/// handles them. Fixtures and assertion messages here are written as text
/// instead, so this is the one place a fixture becomes the bytes a parser takes
/// and a rendered move or notice becomes a string an assertion can print.
#[cfg(test)]
mod text_str;
pub mod timeman;
// When each worker finished each root iteration: only a build that measures it.
#[cfg(feature = "dupstats")]
pub mod timeline;
pub mod update;
pub mod worker_block;

pub use book::{BookConfig, BookHit, BookProbeResult, Prng, probe_book};
// The book probe's diagnostic notices: only a build that prints them.
#[cfg(feature = "verbose1")]
pub use book::BookDiagnostic;
// The book hit's per-candidate `info` lines: only a build that prints them.
#[cfg(feature = "verbose2")]
pub use book::BookInfoLine;
pub use timeman::{TimeInput, TimeManagement};

pub use history::{
    ButterflyHistory, CapturePieceToHistory, ContinuationCorrectionHistory, ContinuationHistory,
    CorrChannel, LOW_PLY_HISTORY_SIZE, LowPlyHistory, PieceToHistory, SharedHistories,
    TtMoveHistory, apply_gravity,
};
pub use movepick::PickerScratch;
#[cfg(feature = "verbose2")]
pub use qsearch::NODE_TALLY;
pub use qsearch::{
    BEST_MOVE_TALLY, QSearch, QSearchOutcome, RootWidth, SearchControl, TallySlot, TimeControl,
    VALUE_INFINITE, VALUE_MATE_FLAT, WorkerResult, WorkerSearch,
};
// The per-game evaluation noise: only a build that carries it.
#[cfg(feature = "random")]
pub use qsearch::{new_game_seed, noise};
// The PV-output surface: only a build that prints a search `info` line has it.
#[cfg(all(feature = "verbose2", not(feature = "csa")))]
pub use pv_sink::PvOut;
#[cfg(feature = "verbose2")]
pub use pv_sink::{INFO_BYTES, PvSink, VALUE_DECISIVE, write_pv_info, write_score};
#[cfg(feature = "verbose2")]
pub use qsearch::{PvBound, PvInfo, PvOutputConfig, fail_lh_pv_gate};
pub use root::{
    EnteringKingConfig, EnteringKingRule, RootKind, RootMove, RootOutcome, WorkerVote,
    declaration_win, generate_root_moves, select_best_worker,
};
pub use update::{Histories, SearchStackCell, WorkerHistories};
