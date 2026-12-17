//! Readiness: what the client does before it connects to the server.
//!
//! The client loads its network and checks the machine first, so that it is
//! ready the moment a game is offered; a client that cannot be made ready says
//! why in its log, never connects, and its run ends with an error. The refusal
//! notices belong to the initialisation phase, which no verbosity feature
//! gates, so they are asserted in every build.
//!
//! A process runs one client — the client's log takes one file for the rest
//! of the process — so each test runs in a process of its own
//! ([`common::in_own_process`]).

mod common;

use std::net::TcpListener;
use std::time::{Duration, Instant};

use common::{TempDir, in_own_process, serial_session};
use yorkie_protocol::csa::{CsaEngine, CsaSettings};

/// How long a client is given to give up before the test fails.
const GIVE_UP_WAIT: Duration = Duration::from_secs(120);

/// Start a client set up by `configure`, with a server listening where it
/// would connect once ready, and return what it logged by the time its run
/// ended. The run must end with an error and without a connection.
fn refused_start(configure: impl FnOnce(CsaEngine) -> CsaEngine) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("listen");
    listener.set_nonblocking(true).expect("non-blocking");
    let port = listener.local_addr().expect("address").port();
    let log = std::env::temp_dir().join(format!("csa-readiness-{}.log", std::process::id()));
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
    let client = configure(CsaEngine::new(settings).expect("the client is built"));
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

/// With no evaluation file where the client looks, the load fails: an
/// `eval load failed:` notice, and no connection.
#[cfg_attr(miri, ignore)]
#[test]
fn a_client_without_a_network_reports_the_load_failure_and_does_not_connect() {
    let _session = serial_session();
    if !in_own_process("a_client_without_a_network_reports_the_load_failure_and_does_not_connect") {
        return;
    }
    let empty = TempDir::new("no-network");
    let root = empty.path().to_path_buf();
    let log = refused_start(|client| client.with_eval_root(root));
    assert!(
        log.contains("eval load failed:"),
        "expected the load-failure notice, got: {log}"
    );
    assert!(
        !log.contains("engine ready"),
        "a failed load is not readiness: {log}"
    );
}

/// A binary plans its worker binding from the layout of the machine it was
/// built on, so a machine laid out differently is one it must not play on: the
/// client names the difference and does not connect, before it has allocated
/// anything for a machine that is not there.
///
/// The machine is presented through a sysfs tree describing CPUs no host has,
/// so the difference is certain whatever the host running the test looks like.
#[cfg_attr(miri, ignore)]
#[test]
fn a_client_refuses_a_machine_that_is_not_the_one_the_binary_was_built_for() {
    let _session = serial_session();
    if !in_own_process("a_client_refuses_a_machine_that_is_not_the_one_the_binary_was_built_for") {
        return;
    }
    let sysfs = TempDir::new("numa-check");
    let root = sysfs.path().to_path_buf();
    let cpu = root.join("devices/system/cpu");
    let node = root.join("devices/system/node");
    std::fs::create_dir_all(cpu.join("cpu900")).expect("mkdir cpu900");
    std::fs::create_dir_all(node.join("node0")).expect("mkdir node0");
    std::fs::create_dir_all(node.join("node1")).expect("mkdir node1");
    std::fs::write(cpu.join("online"), "900-901\n").expect("write cpu online");
    std::fs::write(node.join("online"), "0-1\n").expect("write node online");
    std::fs::write(node.join("node0/cpulist"), "900\n").expect("write node0");
    std::fs::write(node.join("node1/cpulist"), "901\n").expect("write node1");

    // No network either: the layout check comes first, so its refusal is the
    // only one.
    let empty = TempDir::new("numa-check-no-network");
    let eval_root = empty.path().to_path_buf();
    let log = refused_start(|client| client.with_sysfs_root(root).with_eval_root(eval_root));

    assert!(
        log.contains("NUMA layout mismatch:"),
        "expected the layout notice, got: {log}"
    );
    assert!(
        !log.contains("eval load failed"),
        "the check runs before anything is loaded: {log}"
    );
}
