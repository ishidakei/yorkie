//! Storage layer: a substrate that may depend on std and utility crates only,
//! never on the State, Evaluation, Search, or Protocol layers.
//!
//! It hosts the transposition table ([`tt`]), the two opening-book readers —
//! `.ybb` ([`book`]) and the path-dependent yorkie book ([`yorkie_book`]) —
//! the huge-page-backed allocator ([`large_page`]) the other layers use for
//! their big allocations, and the read-only file mapping ([`mapped`]) that puts
//! the evaluation network's pages at an address the caller chose. It also
//! declares the process-wide `#[global_allocator]` ([`allocator`]) — a
//! whole-program property rather than a Storage concern, placed here for the
//! reason those module docs give. Where the large regions live — in BSS, or
//! mapped at addresses written in the source — is chosen when the binary is
//! built ([`fixed`]).
//!
//! The transposition table's size is a setting, and the table is a `static`,
//! so this crate compiles that setting in the same way the rest of the engine
//! does: `build.rs` reads the one TOML config and generates the `config`
//! module.

pub mod allocator;
pub mod arena;
pub mod book;
mod config;
#[cfg(feature = "dupstats")]
pub mod cut;
pub mod fixed;
pub mod large_page;
pub mod mapped;
#[cfg(feature = "dupstats")]
pub mod startup;
pub mod tt;
pub mod yorkie_book;

#[cfg(feature = "verbose1")]
pub use allocator::{CountingAlloc, clear_alloc_count, take_alloc_count, take_thread_alloc_count};
pub use arena::{ARENA_SUB_ALIGN, ArenaLayout, ArenaSlice, LargePageArena, Section};
pub use book::{Book, BookError, BookMove};
pub use large_page::{LARGE_PAGE_ALIGN, LargePageAlloc, Zeroable, advise_huge_pages};
pub use mapped::map_file_onto;
#[cfg(feature = "verbose3")]
pub use tt::ValueMarks;
pub use tt::{
    Bound, CLUSTER_COUNT, DEPTH_NONE, Depth, REPLACE_DEPTH_MARGIN, TABLE_BYTES, TT_ALIGN, TTData,
    TTWriter, TranspositionTable, TtSlot, VALUE_NONE, Value,
};
pub use yorkie_book::{YorkieBook, YorkieBookError, YorkieEntry, YorkieMove};
