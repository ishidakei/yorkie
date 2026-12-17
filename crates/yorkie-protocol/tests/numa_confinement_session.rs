//! Starting a client as a process confined to part of the machine.
//!
//! A `taskset` or a cgroup cpuset around the engine hides CPUs from the process.
//! Every worker of every build pins itself to one logical CPU chosen when the
//! binary was built, so a confinement that hides one of those CPUs takes a
//! worker's seat away — the client names the difference in its log and does not
//! connect, rather than letting the pin fail mid-game inside a spawned worker. A
//! confinement that leaves them alone costs nothing, and the client is made
//! ready and connects as usual: that is what a set of engines pinned to
//! individual CPUs of one many-core machine relies on.
//!
//! A build with `cpu_assignment = "none"` pins no worker, so no confinement takes
//! anything from it: it is made ready under any `taskset` at all, which is what
//! lets many processes of that one binary share a machine.
//!
//! The confinement is presented to the client rather than imposed on the test
//! process, which shares its CPUs with the rest of the suite.
//!
//! A process runs one client — the client's log takes one file for the rest
//! of the process — so each test runs in a process of its own
//! ([`common::in_own_process`]).

mod common;

use std::collections::BTreeSet;
use std::net::TcpListener;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use common::server::{Options, TestServer};
use common::{in_own_process, stage_configured_eval_dir};
use yorkie_protocol::config;
use yorkie_protocol::csa::{CsaEngine, CsaSettings};

/// The CPUs this build's workers are pinned to.
fn worker_cpus() -> BTreeSet<usize> {
    config::WORKER_CPUS.iter().copied().collect()
}

/// Every CPU the compiled layout holds.
fn compiled_cpus() -> BTreeSet<usize> {
    config::NUMA_NODE_CPUS
        .iter()
        .flat_map(|cpus| cpus.iter().copied())
        .collect()
}

/// The directory the staged network sits under, which the client reads
/// `eval_dir` against.
fn staged_eval_root() -> PathBuf {
    stage_configured_eval_dir()
        .parent()
        .and_then(std::path::Path::parent)
        .expect("the staged network sits under <root>/<eval_dir>")
        .to_path_buf()
}

/// A client allowed on `cpus` alone, on the staged network, made ready and
/// logged in.
fn start_confined(cpus: BTreeSet<usize>) -> TestServer {
    stage_configured_eval_dir();
    TestServer::start(Options {
        startup_affinity: Some(cpus),
        ..Options::default()
    })
}

/// How long a client is given to give up before the test fails.
const GIVE_UP_WAIT: Duration = Duration::from_secs(120);

/// Start a client allowed on `cpus` alone, on the staged network, with a
/// server listening where it would connect once ready, and return what it
/// logged by the time its run ended. The run must end with an error and
/// without a connection.
fn refused_confined(cpus: BTreeSet<usize>) -> String {
    let eval_root = staged_eval_root();
    let listener = TcpListener::bind("127.0.0.1:0").expect("listen");
    listener.set_nonblocking(true).expect("non-blocking");
    let port = listener.local_addr().expect("address").port();
    let log = std::env::temp_dir().join(format!("csa-confined-{}.log", std::process::id()));
    let _ = std::fs::remove_file(&log);
    // SAFETY: the caller holds the session lock, and no other thread of this
    // process reads or writes the environment while a client starts.
    let settings = unsafe {
        std::env::set_var("YORKIE_CSA_HOST", "127.0.0.1");
        std::env::set_var("YORKIE_CSA_PORT", port.to_string());
        std::env::set_var("YORKIE_CSA_ID", "engine");
        std::env::set_var("YORKIE_CSA_PASSWORD", "test");
        std::env::set_var("YORKIE_CSA_LOG", &log);
        std::env::remove_var("YORKIE_CSA_STARTUP_COMMAND");
        std::env::remove_var("YORKIE_CSA_AFTER_GAME_COMMAND");
        CsaSettings::from_env().expect("settings")
    };
    let client = CsaEngine::new(settings)
        .expect("the client is built")
        .with_eval_root(eval_root)
        .with_startup_affinity(cpus);
    let handle = std::thread::spawn(move || client.run());
    let deadline = Instant::now() + GIVE_UP_WAIT;
    while !handle.is_finished() {
        if let Ok((stream, _)) = listener.accept() {
            // The client was made ready. A SIGTERM and a closed connection
            // end its session, so the thread can be joined before failing.
            // SAFETY: the client installed its handler before it connected;
            // the signal raises its flag and nothing else.
            unsafe { libc::raise(libc::SIGTERM) };
            drop(stream);
            let _ = handle.join();
            panic!(
                "the client was made ready and connected; its log:\n{}",
                std::fs::read_to_string(&log).unwrap_or_default()
            );
        }
        assert!(
            Instant::now() < deadline,
            "the client neither gave up nor connected"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let result = handle.join().expect("the client thread");
    let text = std::fs::read_to_string(&log).unwrap_or_default();
    let _ = std::fs::remove_file(&log);
    assert!(result.is_err(), "the run must end with an error: {text}");
    assert!(
        !text.contains("connecting to the server"),
        "a client that is not ready must not connect: {text}"
    );
    text
}

#[cfg_attr(miri, ignore)]
#[test]
fn a_start_denied_a_workers_cpu_is_refused() {
    let _session = common::serial_session();
    if !in_own_process("a_start_denied_a_workers_cpu_is_refused") {
        return;
    }
    if !config::WORKERS_PINNED {
        eprintln!("skipped: this build pins no worker, so no confinement denies one a CPU");
        return;
    }
    let workers = worker_cpus();
    let allowed: BTreeSet<usize> = compiled_cpus().difference(&workers).copied().collect();
    if allowed.is_empty() {
        // The workers cover every CPU the machine has, so there is no
        // confinement left to present that still names a real CPU.
        eprintln!("skipped: this build's workers cover every CPU of the machine");
        return;
    }

    let log = refused_confined(allowed);
    assert!(
        log.contains("NUMA layout mismatch:"),
        "a process denied a worker's CPU must be refused, got: {log}"
    );
    assert!(
        log.contains("which its workers are pinned to"),
        "the refusal must say what the missing CPUs are for, got: {log}"
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn a_start_confined_to_exactly_the_workers_cpus_readies() {
    let _session = common::serial_session();
    if !in_own_process("a_start_confined_to_exactly_the_workers_cpus_readies") {
        return;
    }
    if !config::WORKERS_PINNED {
        eprintln!("skipped: this build pins no worker, so it has no CPUs to be confined to");
        return;
    }
    // The narrowest confinement that still leaves every worker its seat: nothing
    // beyond the assignment is needed, since each worker narrows itself to one
    // CPU anyway.
    let server = start_confined(worker_cpus());
    let log = server.log();
    assert!(
        !log.contains("NUMA layout mismatch"),
        "an affinity covering every worker's CPU takes nothing away, got: {log}"
    );
    let named = format!("info string workers on CPUs {}", cpu_list(worker_cpus()));
    assert!(
        server.notices().iter().any(|n| n.starts_with(&named)),
        "the client names the CPUs it plays on, got: {log}"
    );
    server.finish();
}

/// Confined to the single CPU `pick` chooses out of the compiled layout — so
/// every CPU but one is hidden and a worker's CPU is among the hidden ones
/// whenever a worker has one — a client is made ready exactly when no worker is
/// pinned to a hidden CPU: always, in a build that pins none. `test` is the
/// calling test's name.
fn single_cpu_confinement(test: &str, pick: impl FnOnce(&BTreeSet<usize>) -> usize) {
    let _session = common::serial_session();
    if !in_own_process(test) {
        return;
    }
    let compiled = compiled_cpus();
    if compiled.len() < 2 {
        eprintln!("skipped: a one-CPU machine has no confinement that hides a CPU");
        return;
    }
    let cpu = pick(&compiled);
    let allowed = BTreeSet::from([cpu]);
    let readies = !config::WORKERS_PINNED || worker_cpus().is_subset(&allowed);
    if readies {
        let server = start_confined(allowed);
        let log = server.log();
        assert!(
            !log.contains("NUMA layout mismatch"),
            "confined to CPU {cpu}, pinned = {}: {log}",
            config::WORKERS_PINNED
        );
        if !config::WORKERS_PINNED {
            assert!(
                server
                    .notices()
                    .iter()
                    .any(|n| n.starts_with("info string workers unpinned")),
                "an unpinned build says so: {log}"
            );
        }
        server.finish();
    } else {
        let log = refused_confined(allowed);
        assert!(
            log.contains("NUMA layout mismatch:"),
            "a client that is not made ready says why, confined to CPU {cpu}: {log}"
        );
    }
}

#[cfg_attr(miri, ignore)]
#[test]
fn a_confinement_to_the_lowest_cpu_readies_unless_it_hides_a_workers_cpu() {
    single_cpu_confinement(
        "a_confinement_to_the_lowest_cpu_readies_unless_it_hides_a_workers_cpu",
        |cpus| *cpus.first().expect("non-empty"),
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn a_confinement_to_the_highest_cpu_readies_unless_it_hides_a_workers_cpu() {
    single_cpu_confinement(
        "a_confinement_to_the_highest_cpu_readies_unless_it_hides_a_workers_cpu",
        |cpus| *cpus.last().expect("non-empty"),
    );
}

/// A CPU list in the shortened sysfs form, as the notice above writes it.
fn cpu_list(cpus: impl IntoIterator<Item = usize>) -> String {
    let mut out = Vec::new();
    yorkie_numa::write_cpu_list(cpus, |fragment| out.extend_from_slice(fragment));
    String::from_utf8(out).expect("a CPU list is ASCII")
}
