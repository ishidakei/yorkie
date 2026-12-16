//! The protocol layer: the engine a session drives, and the one front end this
//! build speaks to the outside world.
//!
//! A build speaks one protocol. Without the `csa` feature it is the USI engine
//! (the `usi` module and the line parser, formatter and `bestmove` composer it
//! reads and writes through); with it, it is the client of the CSA server
//! protocol (the `csa` module), and none of the USI front end is compiled.

/// The feature-gated `bench` command — present only under `verbose3`, and only
/// in the USI engine, whose command it is.
#[cfg(all(feature = "verbose3", not(feature = "csa")))]
pub mod bench;
#[cfg(not(feature = "csa"))]
pub(crate) mod bestmove;
/// The `info` lines a book hit is reported with: only a build that prints
/// them.
#[cfg(feature = "verbose2")]
pub(crate) mod book_info;
pub mod config;
// The CSA server-protocol client — present only under `csa`.
#[cfg(feature = "csa")]
pub mod csa;
pub mod engine;
#[cfg(all(yorkie_regions = "mapped", not(miri)))]
pub mod fixed_regions;
#[cfg(not(feature = "csa"))]
pub mod formatter;
pub(crate) mod futex;
pub(crate) mod node_block;
#[cfg(not(feature = "csa"))]
pub mod parser;
pub(crate) mod settings;
/// The per-reply statistics line, which only a `verbose1` build writes.
#[cfg(feature = "verbose1")]
pub(crate) mod stats;
#[cfg(not(feature = "csa"))]
pub mod usi;

#[cfg(all(feature = "verbose3", not(feature = "csa")))]
pub use bench::{BENCH_DEFAULT_POSITIONS, BenchConfig, BenchParseError, parse_bench};
pub use engine::{Engine, EngineSink, GoOutcome, GoParams, PositionSfen, ReadyOutcome, Reply};
#[cfg(not(feature = "csa"))]
pub use formatter::Formatter;
#[cfg(not(feature = "csa"))]
pub use parser::{Command, parse_line};
#[cfg(not(feature = "csa"))]
pub use usi::{Stdout, UsiEngine, UsiOutput};

/// The engine's name as it introduces itself: the USI `id name`, and the first
/// note of the CSA client's log.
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
/// session that reaches `usinewgame` empties whole, and the flags, counters and
/// helper slots a search runs on, which every `go` arms and every pool parks its
/// helpers on. Two such tests running as threads of one binary would clear and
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

/// A session's output kept in memory for a test to read back: the
/// buffer-backed [`UsiOutput`].
#[cfg(all(test, not(feature = "csa")))]
#[derive(Clone, Default)]
pub(crate) struct Buffer(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

#[cfg(all(test, not(feature = "csa")))]
impl Buffer {
    /// Everything written so far.
    pub(crate) fn bytes(&self) -> Vec<u8> {
        self.lock().clone()
    }
}

#[cfg(all(test, not(feature = "csa")))]
impl UsiOutput for Buffer {
    type Writer = Vec<u8>;
    type Guard<'a> = std::sync::MutexGuard<'a, Vec<u8>>;

    /// A writer that panicked mid-line leaves the lock poisoned; the test
    /// reading the transcript back still wants it.
    fn lock(&self) -> Self::Guard<'_> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The main worker keeps its PV lines in a buffer of its own while it
    /// searches; they join this one when the search is over.
    #[cfg(feature = "verbose2")]
    fn pv_out(&self) -> yorkie_search::PvOut {
        yorkie_search::PvOut::Memory(Vec::new())
    }

    #[cfg(feature = "verbose2")]
    fn pv_written(&self, out: yorkie_search::PvOut) {
        if let yorkie_search::PvOut::Memory(kept) = out {
            self.lock().extend_from_slice(&kept);
        }
    }
}

/// `n` legal moves from the initial position: both kings stepping onto the
/// square in front of them and back, for as long as asked.
#[cfg(all(test, not(feature = "csa")))]
pub(crate) fn king_shuffle(n: usize) -> String {
    const CYCLE: [&str; 4] = ["5i5h", "5a5b", "5h5i", "5b5a"];
    let mut line = String::new();
    for i in 0..n {
        if i > 0 {
            line.push(' ');
        }
        line.push_str(CYCLE[i % CYCLE.len()]);
    }
    line
}
