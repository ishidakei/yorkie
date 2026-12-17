//! The CSA client against a server on the same machine that drives searches: the
//! game summary asks for a search limit (`Yorkie_Search_Limit`) and for the
//! search to be reported over the connection as it runs
//! (`Yorkie_Search_Report`). The test is the server; the client runs in this
//! process, searching with the synthetic all-zero network.
//!
//! One process plays three games on one connection:
//!
//! 1. A search bounded by a node count it cannot reach. The server must see a
//!    report line while that search runs — before any move, which it could
//!    only send once the search is over — and then ends the game.
//! 2. A depth-limited search from a position given with its move history:
//!    report lines, the statistics line last, then the move.
//! 3. A game whose summary asks for neither: the move alone, as the client
//!    sends it to any server.
//!
//! Gated on `verbose2`, the build that has the limits.

#![cfg(feature = "verbose2")]

#[path = "common/network.rs"]
mod network;

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

use yorkie_eval::network_file;
use yorkie_protocol::csa::{CsaEngine, CsaSettings};

/// How long the server waits for any one line before the test fails.
const LINE_WAIT: Duration = Duration::from_secs(60);

/// The server's side of the connection.
struct Server {
    reader: BufReader<TcpStream>,
    writer: TcpStream,
}

impl Server {
    fn send(&mut self, text: &str) {
        self.writer.write_all(text.as_bytes()).expect("send");
        self.writer.write_all(b"\n").expect("send");
    }

    /// The next line, without its line feed; keep-alives included.
    fn line(&mut self) -> String {
        let mut line = String::new();
        let n = self.reader.read_line(&mut line).expect("read a line");
        assert!(n > 0, "the client closed the connection");
        line.trim_end_matches(['\r', '\n']).to_owned()
    }

    /// The next line that is not a keep-alive or a report line.
    fn protocol_line(&mut self) -> String {
        loop {
            let line = self.line();
            if !line.is_empty() && !line.starts_with('\'') {
                return line;
            }
        }
    }

    /// Offer the game `summary` describes and start it.
    fn play(&mut self, id: &str, summary: &str) {
        self.send(summary);
        assert_eq!(self.protocol_line(), format!("AGREE {id}"));
        self.send(&format!("START:{id}"));
    }
}

/// The summary of game `id`, Black to move and played by the client, with
/// `top` among its top-level keys and `moves` after the position. Its move
/// limit is the build's, which the client plays as is (it refuses a game with
/// none where the build has one).
fn summary(id: &str, top: &str, moves: &str) -> String {
    let max_moves = match yorkie_protocol::config::MAX_MOVES_TO_DRAW {
        0 => String::new(),
        n => format!("Max_Moves:{n}\n"),
    };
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
         {max_moves}\
         {top}\
         BEGIN Time\n\
         Time_Unit:1msec\n\
         Total_Time:0\n\
         Byoyomi:500\n\
         END Time\n\
         BEGIN Position\n\
         PI\n\
         +\n\
         {moves}\
         END Position\n\
         END Game_Summary"
    )
}

/// The synthetic network, where the client looks for it: beside this
/// executable.
fn stage_network() {
    let path = network_file::network_path(&network_file::executable_directory());
    if !network::staged_file_matches_this_build(&path) {
        std::fs::create_dir_all(path.parent().expect("a directory")).expect("create eval dir");
        let tmp = path.with_extension(format!("tmp{}", std::process::id()));
        network::write_synthetic_evaluation_file(&tmp);
        std::fs::rename(&tmp, &path).expect("publish the network");
    }
}

#[cfg_attr(miri, ignore)]
#[test]
fn a_local_server_drives_limited_searches_and_sees_them_reported_as_they_run() {
    stage_network();
    let listener = TcpListener::bind("127.0.0.1:0").expect("listen");
    let port = listener.local_addr().expect("address").port();
    let log = std::env::temp_dir().join(format!("csa-report-session-{}.log", std::process::id()));
    // SAFETY: this test is the only one in its binary, and no other thread
    // reads or writes the environment while it does.
    let settings = unsafe {
        std::env::set_var("YORKIE_CSA_HOST", "127.0.0.1");
        std::env::set_var("YORKIE_CSA_PORT", port.to_string());
        std::env::set_var("YORKIE_CSA_ID", "tester");
        std::env::set_var("YORKIE_CSA_PASSWORD", "pw");
        std::env::set_var("YORKIE_CSA_LOG", &log);
        CsaSettings::from_env().expect("settings")
    };
    let client = std::thread::spawn(move || CsaEngine::new(settings).and_then(CsaEngine::run));

    let (stream, _) = listener.accept().expect("the client connects");
    stream.set_read_timeout(Some(LINE_WAIT)).expect("timeout");
    let mut server = Server {
        reader: BufReader::new(stream.try_clone().expect("clone")),
        writer: stream,
    };
    assert_eq!(server.protocol_line(), "LOGIN tester pw");
    server.send("LOGIN:tester OK");

    // 1. A line arrives while the search runs: the search is bounded by a node
    //    count it does not reach, so nothing but the end of the game ends it,
    //    and the server ends the game only once it has the line.
    server.play(
        "unbounded",
        &summary(
            "unbounded",
            "Yorkie_Search_Limit:nodes 1000000000000\nYorkie_Search_Report:YES\n",
            "",
        ),
    );
    let started = Instant::now();
    let first = loop {
        let line = server.line();
        assert!(
            !line.starts_with('+') && !line.starts_with('-') && !line.starts_with('%'),
            "a move before any report line: {line}"
        );
        if line.starts_with("'info depth ") {
            break line;
        }
    };
    assert!(
        first.contains(" multipv 1 ") && first.contains(" pv "),
        "{first}"
    );
    assert!(started.elapsed() < LINE_WAIT);
    server.send("#CHUDAN");

    // 2. A depth-limited search from a position with its history: the lines
    //    the USI engine prints for `go depth 3`, each as it is produced, the
    //    statistics line last, and then the move.
    server.play(
        "limited",
        &summary(
            "limited",
            "Yorkie_Search_Limit:depth 3\nYorkie_Search_Report:YES\n",
            "+5958OU\n-5152OU\n+5859OU\n-5251OU\n",
        ),
    );
    let mut reported = Vec::new();
    let reply = loop {
        let line = server.line();
        if line.is_empty() {
            continue;
        }
        match line.strip_prefix('\'') {
            Some(text) => reported.push(text.to_owned()),
            None => break line,
        }
    };
    assert!(reply.starts_with('+'), "the move: {reply}");
    let depths: Vec<&str> = reported
        .iter()
        .filter(|l| l.starts_with("info depth "))
        .map(|l| l.split(' ').nth(2).expect("a depth"))
        .collect();
    // A build with a configured node ceiling keeps it under a depth limit, and
    // may stop before the third iteration completes.
    let ceiling = yorkie_protocol::config::NODES_LIMIT != 0;
    assert!(
        depths.contains(&"1") && (ceiling || depths.contains(&"3")),
        "{reported:#?}"
    );
    assert!(!depths.contains(&"4"), "{reported:#?}");
    assert!(
        reported
            .last()
            .is_some_and(|l| l.starts_with("info string stats ")),
        "the statistics line comes last: {reported:#?}"
    );
    server.send(&format!("{},T0", reply.split(',').next().expect("a move")));
    server.send("#CHUDAN");

    // 3. A game that asks for nothing: the move alone.
    server.play("plain", &summary("plain", "", ""));
    let reply = loop {
        let line = server.line();
        assert!(!line.starts_with('\''), "a report line: {line}");
        if !line.is_empty() {
            break line;
        }
    };
    assert!(reply.starts_with('+'), "the move: {reply}");
    server.send("%TORYO");
    server.send("#RESIGN");
    server.send("#LOSE");

    // A SIGTERM between games: the client logs out, and the session ends.
    // SAFETY: the client installed its handler before it connected.
    unsafe { libc::raise(libc::SIGTERM) };
    assert_eq!(server.protocol_line(), "LOGOUT");
    server.send("LOGOUT:completed");
    client
        .join()
        .expect("the client thread")
        .expect("the session ends cleanly");
    let _ = std::fs::remove_file(&log);
}
