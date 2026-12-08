//! Whether this build runs as many workers as a test needs, recorded.
//!
//! A worker's tables are in its block of the build's static storage, and a
//! build has one block per configured worker, so a test of two workers in a
//! build of one cannot run. It says so and returns early, which the test runner
//! counts as a pass. To keep such a test from passing everywhere unseen, each
//! answer is also appended to the file `YORKIE_WORKER_NEED_LOG` names, when it
//! names one: a test run of a one-worker build lists the tests it skipped, and
//! a run of a build with more workers shows each of them running.
//!
//! One line per answer, tab-separated: package, test binary, test, workers
//! needed, workers built, then `ran` or `skipped`.

use std::io::Write;

/// Whether the build runs `workers` workers; when it does not, the test says so
/// and does nothing. Either way the answer is recorded (see the module docs).
pub fn build_runs(workers: usize) -> bool {
    let built = yorkie_search::worker_block::WORKER_BLOCKS;
    let runs = workers <= built;
    if !runs {
        eprintln!("skipping: {workers} workers need a build configured for {workers}");
    }
    record(workers, built, runs);
    runs
}

fn record(workers: usize, built: usize, runs: bool) {
    let Some(path) = std::env::var_os("YORKIE_WORKER_NEED_LOG") else {
        return;
    };
    let line = format!(
        "{}\t{}\t{}\t{workers}\t{built}\t{}\n",
        env!("CARGO_PKG_NAME"),
        env!("CARGO_CRATE_NAME"),
        std::thread::current().name().unwrap_or("?"),
        if runs { "ran" } else { "skipped" },
    );
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut f| f.write_all(line.as_bytes()))
        .unwrap_or_else(|e| panic!("cannot record a worker need in {path:?}: {e}"));
}
