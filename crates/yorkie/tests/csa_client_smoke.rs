//! Smoke tests of the built `yorkie` binary as the CSA client: the test is the
//! server, on a local port, and the binary is spawned with the environment that
//! names it. One game of two moves each, then a `SIGTERM` that ends the session.
//!
//! The binary reads the evaluation file the build laid out beside it. A build
//! that had no network to convert wrote none, so the engine cannot be made
//! ready: the client then never connects, and exits with an error naming the
//! failed load in its log. Both outcomes are checked, whichever this build has.

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

mod common;

/// How long the server waits for the client to connect, for any one line, and
/// for the process to exit.
const WAIT: Duration = Duration::from_secs(60);

/// The client's environment variables that are optional, removed so that the
/// environment the tests run in cannot add a command or a log of its own.
const OPTIONAL_VARS: [&str; 3] = [
    "YORKIE_CSA_LOG",
    "YORKIE_CSA_STARTUP_COMMAND",
    "YORKIE_CSA_AFTER_GAME_COMMAND",
];

/// The binary with none of the client's settings in its environment.
fn bare_client() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_yorkie"));
    for var in [
        "YORKIE_CSA_HOST",
        "YORKIE_CSA_PORT",
        "YORKIE_CSA_ID",
        "YORKIE_CSA_PASSWORD",
    ]
    .into_iter()
    .chain(OPTIONAL_VARS)
    {
        cmd.env_remove(var);
    }
    cmd.stdin(Stdio::null()).stdout(Stdio::null());
    cmd
}

/// A fresh log file for the client of test `name`.
fn log_path(name: &str) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("{name}-{}.log", std::process::id()));
    let _ = std::fs::remove_file(&path);
    path
}

/// Wait for `child` to exit, killing it and failing the test past [`WAIT`].
fn wait_for_exit(child: &mut Child) -> ExitStatus {
    let deadline = Instant::now() + WAIT;
    loop {
        if let Some(status) = child.try_wait().expect("poll the client") {
            return status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            panic!("the client did not exit within {WAIT:?}");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The server's side of the connection.
struct Server {
    reader: BufReader<TcpStream>,
    writer: TcpStream,
}

impl Server {
    /// Accept the client's connection, giving up when `child` exits first or
    /// nothing connects within [`WAIT`].
    fn accept(listener: &TcpListener, child: &mut Child) -> Self {
        listener.set_nonblocking(true).expect("non-blocking listen");
        let deadline = Instant::now() + WAIT;
        let stream = loop {
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                Err(e) => panic!("accept: {e}"),
            }
            if let Some(status) = child.try_wait().expect("poll the client") {
                panic!("the client exited before it connected: {status:?}");
            }
            assert!(Instant::now() < deadline, "the client did not connect");
            std::thread::sleep(Duration::from_millis(20));
        };
        stream.set_nonblocking(false).expect("blocking stream");
        stream.set_read_timeout(Some(WAIT)).expect("timeout");
        Server {
            reader: BufReader::new(stream.try_clone().expect("clone")),
            writer: stream,
        }
    }

    fn send(&mut self, text: &str) {
        self.writer.write_all(text.as_bytes()).expect("send");
        self.writer.write_all(b"\n").expect("send");
    }

    /// The next line that is not a keep-alive, without its line feed.
    fn line(&mut self) -> String {
        loop {
            let mut line = String::new();
            let n = self.reader.read_line(&mut line).expect("read a line");
            assert!(n > 0, "the client closed the connection");
            let line = line.trim_end_matches(['\r', '\n']);
            if !line.is_empty() {
                return line.to_owned();
            }
        }
    }

    /// The client's move, without the comment a `verbose2` build appends;
    /// relayed back with its time, as a server does.
    fn relay_move(&mut self) -> String {
        let line = self.line();
        let mv = line.split(',').next().expect("a move").to_owned();
        self.send(&format!("{mv},T0"));
        mv
    }
}

/// The summary of game `id`: the initial position, Black to move and played
/// by the client, a second on each side's clock and 100 ms a move after it.
fn summary(id: &str) -> String {
    format!(
        "BEGIN Game_Summary\n\
         Protocol_Version:1.2\n\
         Protocol_Mode:Server\n\
         Format:Shogi 1.0\n\
         Game_ID:{id}\n\
         Name+:tester\n\
         Name-:server\n\
         Your_Turn:+\n\
         To_Move:+\n\
         BEGIN Time\n\
         Time_Unit:1msec\n\
         Total_Time:1000\n\
         Byoyomi:100\n\
         END Time\n\
         BEGIN Position\n\
         PI\n\
         +\n\
         END Position\n\
         END Game_Summary"
    )
}

/// Whether `mv` is a move of Black's in CSA form: `+`, the square moved from
/// (`00` for a drop), the square moved to, and the piece after the move.
fn is_black_csa_move(mv: &str) -> bool {
    const PIECES: [&str; 14] = [
        "FU", "KY", "KE", "GI", "KI", "KA", "HI", "OU", "TO", "NY", "NK", "NG", "UM", "RY",
    ];
    let Some(rest) = mv.strip_prefix('+') else {
        return false;
    };
    let b = rest.as_bytes();
    let square = |f: u8, r: u8| (b'1'..=b'9').contains(&f) && (b'1'..=b'9').contains(&r);
    b.len() == 6
        && (square(b[0], b[1]) || (b[0] == b'0' && b[1] == b'0'))
        && square(b[2], b[3])
        && PIECES.contains(&&rest[4..])
}

/// The client logs in, agrees to the game it is offered, answers each of the
/// server's moves with one of its own, and logs out on a `SIGTERM` once the
/// game is over.
#[cfg_attr(miri, ignore)]
#[test]
fn the_client_plays_a_game_against_a_local_server() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("listen");
    let port = listener.local_addr().expect("address").port();
    let log = log_path("csa-client-game");
    let mut child = bare_client()
        .env("YORKIE_CSA_HOST", "127.0.0.1")
        .env("YORKIE_CSA_PORT", port.to_string())
        .env("YORKIE_CSA_ID", "tester")
        .env("YORKIE_CSA_PASSWORD", "pw")
        .env("YORKIE_CSA_LOG", &log)
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn the client");

    if !common::engine_has_network() {
        let status = wait_for_exit(&mut child);
        let text = std::fs::read_to_string(&log).expect("the client's log");
        let stderr = std::io::read_to_string(child.stderr.take().expect("stderr piped"))
            .expect("the client's standard error");
        assert_eq!(status.code(), Some(1), "log:\n{text}\nstderr:\n{stderr}");
        assert!(text.contains("# eval load failed: "), "log:\n{text}");
        assert!(
            !text.contains("connecting to the server"),
            "a client that is not ready must not connect; log:\n{text}"
        );
        assert!(stderr.contains("csa session ended"), "stderr:\n{stderr}");
        let _ = std::fs::remove_file(&log);
        return;
    }

    let mut server = Server::accept(&listener, &mut child);
    assert_eq!(server.line(), "LOGIN tester pw");
    server.send("LOGIN:tester OK");
    server.send(&summary("smoke"));
    assert_eq!(server.line(), "AGREE smoke");
    server.send("START:smoke");

    let first = server.relay_move();
    assert!(is_black_csa_move(&first), "the first move: {first}");
    // Nothing Black moves first reaches 3d, so this reply is always legal.
    server.send("-3334FU,T0");
    let second = server.relay_move();
    assert!(is_black_csa_move(&second), "the second move: {second}");
    server.send("#CHUDAN");

    let status = Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .status()
        .expect("run kill");
    assert!(status.success(), "kill -TERM: {status:?}");
    assert_eq!(server.line(), "LOGOUT");
    server.send("LOGOUT:completed");
    drop(server);
    let status = wait_for_exit(&mut child);
    let text = std::fs::read_to_string(&log).expect("the client's log");
    assert!(status.success(), "exit status {status:?}; log:\n{text}");
    assert!(text.contains("# engine ready"), "log:\n{text}");
    let _ = std::fs::remove_file(&log);
}

/// Started without the settings it needs, the client names the first one
/// missing, prints its usage, and exits with status 2 before doing anything
/// else.
#[cfg_attr(miri, ignore)]
#[test]
fn the_client_refuses_to_start_without_its_settings() {
    let out = bare_client()
        .stderr(Stdio::piped())
        .output()
        .expect("run the client");
    let stderr = String::from_utf8(out.stderr).expect("utf-8 stderr");
    assert_eq!(out.status.code(), Some(2), "stderr:\n{stderr}");
    assert!(
        stderr.contains("error: YORKIE_CSA_HOST is not set"),
        "stderr:\n{stderr}"
    );
    assert!(stderr.contains("usage:"), "stderr:\n{stderr}");
    assert!(stderr.contains("YORKIE_CSA_PORT"), "stderr:\n{stderr}");
}

/// The binary takes no arguments: one is refused, named, with the client's
/// usage line, and status 2, before any setting is read.
#[cfg_attr(miri, ignore)]
#[test]
fn an_argument_is_refused_with_the_usage() {
    for arg in ["perft", "--help"] {
        let out = bare_client()
            .arg(arg)
            .stderr(Stdio::piped())
            .output()
            .expect("run the binary");
        let stderr = String::from_utf8(out.stderr).expect("utf-8 stderr");
        assert_eq!(out.status.code(), Some(2), "{arg}: {stderr}");
        assert!(
            stderr.contains(&format!("unknown subcommand `{arg}`")),
            "{arg}: {stderr}"
        );
        assert!(
            stderr.contains("connect to the CSA server and play"),
            "{arg}: {stderr}"
        );
    }
}
