//! The protocol layer: the engine a session drives, and the client of the CSA
//! server protocol (the `csa` module) it speaks to the outside world through.

/// The `info` lines a book hit is reported with: only a build that prints
/// them.
#[cfg(feature = "verbose2")]
pub(crate) mod book_info;
pub mod config;
pub mod csa;
pub mod engine;
#[cfg(all(yorkie_regions = "mapped", not(miri)))]
pub mod fixed_regions;
pub(crate) mod futex;
pub(crate) mod node_block;
pub(crate) mod settings;
/// The per-reply statistics line, which only a `verbose1` build writes.
#[cfg(feature = "verbose1")]
pub(crate) mod stats;

pub use engine::{Engine, EngineSink, GoOutcome, GoParams, PositionSfen, ReadyOutcome, Reply};

/// The engine's name as it introduces itself: the first note of the CSA
/// client's log.
///
/// The version part is this project's own generation number (see
/// `CHANGELOG.md`), not an upstream-tracking number.
pub const ENGINE_NAME: &[u8] = b"Yorkie 3.4.0";

/// Map the large regions at their fixed addresses, in a build made with
/// `YORKIE_REGIONS=mapped`, or exit with
/// [`yorkie_storage::fixed::REFUSED_STATUS`] when one of them cannot be
/// mapped. In a BSS build — the default — the regions are part of the binary
/// and this expands to nothing.
///
/// The binary invokes it first thing in `main`, while the process has one
/// thread and has written nothing.
#[cfg(not(all(yorkie_regions = "mapped", not(miri))))]
#[macro_export]
macro_rules! map_fixed_regions {
    () => {};
}

/// See the BSS build's definition.
#[cfg(all(yorkie_regions = "mapped", not(miri)))]
#[macro_export]
macro_rules! map_fixed_regions {
    () => {
        $crate::fixed_regions::map_all_or_exit()
    };
}

/// Read the environment variables a `dupstats` build's measurements are
/// steered by: which channels between the workers are cut, and where the
/// records go. A process that never calls it measures with every channel open
/// and writes no record.
///
/// # Safety
///
/// No other thread of the process exists: the binary calls this first thing,
/// before it builds an engine.
#[cfg(feature = "dupstats")]
pub unsafe fn read_dupstats_env() {
    // SAFETY: the caller's promise.
    unsafe {
        yorkie_storage::cut::read_env();
        yorkie_search::channels::read_env();
    }
}

/// Serialises the tests that build an engine or a worker pool.
///
/// A session's state is the process's: the transposition table, which every
/// new game empties whole, and the flags, counters and helper slots a search
/// runs on, which every `go` arms and every pool parks its helpers on. Two such tests running as threads of one binary would clear and
/// overwrite them under each other. Under `cargo nextest` each test is its own
/// process and the lock is never contended; under a plain `cargo test` it is
/// what keeps them apart.
#[cfg(test)]
static SESSION_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Exclusive use of the process's session state, held until the returned guard
/// goes out of scope. A panicking test leaves the lock poisoned; the next test
/// wants the state, not the panic, and the session it drives arms everything it
/// uses before searching anything.
#[cfg(test)]
pub(crate) fn serial_session() -> std::sync::MutexGuard<'static, ()> {
    SESSION_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}
