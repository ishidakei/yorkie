//! A test server for the engine's CSA client, which runs in this process.
//!
//! The test plays the server's part of the protocol, the way the USI bridge
//! does: each search is a game it offers, from a position given as the
//! arguments of a USI `position` command, under a search limit or a clock, and
//! with the search reported as it runs. What comes back is the client's report
//! lines — the lines the USI bridge prints for that search — and its move as a
//! `bestmove` line, so a test reads the same transcript a USI host would.
//!
//! The client searches with whatever network the test staged
//! ([`super::stage_configured_eval_dir`] or [`super::stage_engine_eval_root`]),
//! and logs to a file of its own, which [`TestServer::log`] reads back.
//!
//! A process runs one client at a time: its connection, its log and the search
//! state are the process's. A test takes [`super::serial_session`] before it
//! starts one, and [`TestServer::finish`] (or dropping the server) ends it.

#![allow(dead_code)]

use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use yorkie_protocol::csa::{CsaEngine, CsaSettings};
use yorkie_state::{Color, Move, Position, TextWriter, parse_csa_move, write_usi_move};
use yorkie_usi::clock::Clocks;
use yorkie_usi::game::{PositionReader, Terms, write_move, write_summary};
use yorkie_usi::usi::{Command, parse_line};

pub use yorkie_usi::usi::Limit;

/// Whether the games offered ask for the search to be reported: in every build
/// that has a report to send.
const REPORT: bool = cfg!(feature = "verbose1");

/// How long the server waits for any one line before the test fails.
const LINE_WAIT: Duration = Duration::from_secs(120);

/// The room kept for reading a line: longer than any line a client sends.
const LINE_ROOM: usize = 1 << 16;

/// The room taken for one reply's transcript: more than a search of a few
/// thousand nodes reports.
const TRANSCRIPT_ROOM: usize = 1 << 16;

/// What a test sets on the client before it starts, beside the network.
#[derive(Default)]
pub struct Options {
    /// The book PRNG seed; process entropy when `None`.
    pub book_seed: Option<u64>,
    /// The yorkie books, as `(file, weight)`, in place of the configured ones.
    pub yorkie_books: Option<Vec<(PathBuf, u32)>>,
    /// The `.ybb` book in place of the configured one.
    pub book_file: Option<PathBuf>,
    /// How many leading moves of a position the yorkie book's game path
    /// leaves out, in place of the configured count.
    pub path_skip: Option<usize>,
    /// The sysfs root the readiness layout check reads.
    pub sysfs_root: Option<PathBuf>,
    /// The CPU set the readiness layout check takes for the startup affinity.
    pub startup_affinity: Option<BTreeSet<usize>>,
}

/// How the client answered a game it was offered.
#[derive(Debug, PartialEq, Eq)]
pub enum Answer {
    /// It agreed, searched, and the transcript is what it reported and moved.
    Played(String),
    /// It refused the game.
    Rejected,
}

/// The server's side of one client session.
pub struct TestServer {
    reader: BufReader<TcpStream>,
    writer: TcpStream,
    client: Option<JoinHandle<std::io::Result<()>>>,
    log: PathBuf,
    games: u64,
    positions: PositionReader,
    /// The client's last move.
    held: Option<Move>,
    /// The line being read, its room kept from line to line: the process's
    /// allocations are counted, and reading a client's reply allocates the
    /// same whether its bytes arrive at once or in pieces.
    buf: String,
    /// The game in progress, kept open after its move by
    /// [`TestServer::search_and_keep`]: its position after the client's move,
    /// and the side the client plays.
    open: Option<(Position, Color)>,
}

impl TestServer {
    /// Start a client with `options` on the staged network, and log it in.
    pub fn start(options: Options) -> Self {
        static SESSIONS: AtomicU32 = AtomicU32::new(0);
        let session = SESSIONS.fetch_add(1, Ordering::Relaxed);
        assert_eq!(
            session, 0,
            "a process runs one client: begin the test with \
             `if !common::in_own_process(\"<its name>\") {{ return; }}`"
        );
        let listener = TcpListener::bind("127.0.0.1:0").expect("listen");
        let port = listener.local_addr().expect("address").port();
        let log = std::env::temp_dir().join(format!(
            "csa-test-server-{}-{session}.log",
            std::process::id(),
        ));
        let _ = std::fs::remove_file(&log);
        // SAFETY: the tests that start a client hold the session lock, and no
        // other thread of this process reads or writes the environment while
        // one starts.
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
        let mut client = match options.book_seed {
            Some(seed) => CsaEngine::with_book_seed(settings, seed),
            None => CsaEngine::new(settings),
        }
        .expect("the client is built");
        if let Some(root) = super::EVAL_ROOT.get() {
            client = client.with_eval_root(root.clone());
        }
        if let Some(books) = options.yorkie_books {
            client = client.with_yorkie_books(books);
        }
        if let Some(path) = options.book_file {
            client = client.with_book_file(path);
        }
        if let Some(n) = options.path_skip {
            client = client.with_yorkie_book_path_skip_moves(n);
        }
        if let Some(root) = options.sysfs_root {
            client = client.with_sysfs_root(root);
        }
        if let Some(cpus) = options.startup_affinity {
            client = client.with_startup_affinity(cpus);
        }
        let handle = std::thread::spawn(move || client.run());
        let (stream, _) = listener.accept().expect("the client connects");
        stream.set_read_timeout(Some(LINE_WAIT)).expect("timeout");
        let mut server = Self {
            reader: BufReader::new(stream.try_clone().expect("clone")),
            writer: stream,
            client: Some(handle),
            log,
            games: 0,
            positions: PositionReader::new(),
            held: None,
            buf: String::with_capacity(LINE_ROOM),
            open: None,
        };
        let login = server.protocol_line();
        assert_eq!(login, "LOGIN engine test");
        server.send("LOGIN:engine OK");
        server
    }

    /// Start a client with no options beside the staged network.
    pub fn start_default() -> Self {
        Self::start(Options::default())
    }

    /// Send one line.
    pub fn send(&mut self, text: &str) {
        self.writer.write_all(text.as_bytes()).expect("send");
        self.writer.write_all(b"\n").expect("send");
    }

    /// The next line, without its line feed; keep-alives included.
    pub fn line(&mut self) -> String {
        self.read_into_buf().to_owned()
    }

    /// Read the next line into the kept room; the line, without its line feed.
    fn read_into_buf(&mut self) -> &str {
        self.buf.clear();
        let n = self.reader.read_line(&mut self.buf).expect("read a line");
        assert!(n > 0, "the client closed the connection");
        self.buf.trim_end_matches(['\r', '\n'])
    }

    /// The next line that is not a keep-alive or a report line.
    pub fn protocol_line(&mut self) -> String {
        loop {
            let line = self.line();
            if !line.is_empty() && !line.starts_with('\'') {
                return line;
            }
        }
    }

    /// Set the position the next game starts from, from the arguments of a
    /// USI `position` command: `startpos [moves …]` or `sfen <sfen> [moves …]`.
    pub fn position(&mut self, args: &str) {
        let line = format!("position {args}");
        let Command::Position { start, moves } = parse_line(line.as_bytes()) else {
            panic!("not a position: {args}");
        };
        if self.positions.set(start, moves).is_err() {
            panic!("the position is refused: {args}");
        }
    }

    /// The current position, with the moves that reached it.
    pub fn current(&self) -> &Position {
        &self.positions.current().pos
    }

    /// Offer a game from the current position, the client to move, under
    /// `limit` or `clocks` (both `None`: a game with no clock and no limit),
    /// with its search reported in a build that has a report (`verbose1` and
    /// up; the tournament build refuses a game that asks for one); play it to
    /// the client's move and end it.
    pub fn offer(&mut self, limit: Option<Limit>, clocks: Option<&Clocks>) -> Answer {
        self.offer_with(limit, clocks, REPORT, false)
    }

    /// [`Self::offer`] for a game the client is expected to agree to.
    pub fn search(&mut self, limit: Option<Limit>, clocks: Option<&Clocks>) -> String {
        match self.offer(limit, clocks) {
            Answer::Played(transcript) => transcript,
            Answer::Rejected => panic!("the client refused the game; its log:\n{}", self.log()),
        }
    }

    /// [`Self::search`] under a search limit alone.
    pub fn search_limited(&mut self, limit: Limit) -> String {
        self.search(Some(limit), None)
    }

    /// [`Self::search`], with the game kept open after the client's move, so
    /// that [`Self::reply`] carries it on with the opponent's move.
    pub fn search_and_keep(&mut self, limit: Option<Limit>, clocks: Option<&Clocks>) -> String {
        match self.offer_with(limit, clocks, REPORT, true) {
            Answer::Played(transcript) => transcript,
            Answer::Rejected => panic!("the client refused the game; its log:\n{}", self.log()),
        }
    }

    /// In the game kept open, relay the client's move back with `spent_ms`
    /// charged to it, then the opponent's `usi` move with `opponent_ms`
    /// charged; the client searches again, and its report and move come back
    /// as from [`Self::search`]. The game stays open.
    pub fn reply(&mut self, usi: &str, spent_ms: u64, opponent_ms: u64) -> String {
        let (mut pos, client) = self.open.take().expect("a game kept open");
        let mut text = Vec::new();
        let last = *self.held.as_ref().expect("the client's move");
        write_move(&mut text, last);
        text.extend_from_slice(format!(",T{spent_ms}\n").as_bytes());
        let reply = yorkie_state::parse_usi_move(usi.as_bytes(), &pos).expect("a legal reply");
        pos.do_move(reply);
        write_move(&mut text, reply);
        text.extend_from_slice(format!(",T{opponent_ms}\n").as_bytes());
        self.writer.write_all(&text).expect("send");
        let transcript = self.collect(&mut pos);
        self.open = Some((pos, client));
        transcript
    }

    /// End the game kept open.
    pub fn end_game(&mut self) {
        if self.open.take().is_some() {
            self.send("#CHUDAN");
        }
    }

    fn offer_with(
        &mut self,
        limit: Option<Limit>,
        clocks: Option<&Clocks>,
        report: bool,
        keep: bool,
    ) -> Answer {
        self.end_game();
        self.games += 1;
        let spec = self.positions.current();
        let client = spec.pos.side_to_move();
        let max_moves = match yorkie_protocol::config::MAX_MOVES_TO_DRAW {
            0 => None,
            n => Some(n as u64),
        };
        let terms = Terms {
            id: self.games,
            client,
            clocks,
            limit,
            max_moves,
            report,
        };
        let mut summary = Vec::new();
        write_summary(&mut summary, &terms, &spec.start, &spec.moves);
        let mut pos = spec.pos.clone();
        self.writer.write_all(&summary).expect("send");
        let answer = self.protocol_line();
        if answer.starts_with("REJECT") {
            return Answer::Rejected;
        }
        assert_eq!(answer, format!("AGREE usi-{}", self.games));
        self.send(&format!("START:usi-{}", self.games));
        let transcript = self.collect(&mut pos);
        if keep
            && !transcript.ends_with("bestmove resign\n")
            && !transcript.ends_with("bestmove win\n")
        {
            self.open = Some((pos, client));
        } else {
            self.send("#CHUDAN");
        }
        Answer::Played(transcript)
    }

    /// Read the client's report lines and its move; the move is played on
    /// `pos` and kept for [`Self::reply`].
    fn collect(&mut self, pos: &mut Position) -> String {
        // The report's length varies with its time fields; with its room taken
        // at once, collecting a reply allocates the same however long it is.
        let mut transcript = String::with_capacity(TRANSCRIPT_ROOM);
        loop {
            let line = self.read_into_buf();
            if line.is_empty() {
                self.send("");
                continue;
            }
            if let Some(report) = line.strip_prefix('\'') {
                transcript.push_str(report);
                transcript.push('\n');
                continue;
            }
            let line = line.to_owned();
            let usi = match line.as_str() {
                "%TORYO" => "resign".to_owned(),
                "%KACHI" => "win".to_owned(),
                _ => {
                    let csa = line.split(',').next().unwrap_or(&line);
                    let m = parse_csa_move(csa.as_bytes(), pos)
                        .unwrap_or_else(|_| panic!("an illegal move from the client: {line}"));
                    self.held = Some(m);
                    pos.do_move(m);
                    usi_text(m)
                }
            };
            transcript.push_str("bestmove ");
            transcript.push_str(&usi);
            transcript.push('\n');
            return transcript;
        }
    }

    /// Everything the client has logged so far.
    pub fn log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    /// The `info string` notes the client has logged so far — its start-up
    /// and new-game notices among them — each without the time and the tag
    /// before it.
    pub fn notices(&self) -> Vec<String> {
        self.log()
            .lines()
            .filter_map(|l| l.split_once(" # ").map(|(_, note)| note))
            .filter(|note| note.starts_with("info string "))
            .map(str::to_owned)
            .collect()
    }

    /// End the session: the game in progress ends, the client is asked to log
    /// out, and its thread is joined.
    pub fn finish(mut self) {
        self.stop();
    }

    fn stop(&mut self) {
        let Some(client) = self.client.take() else {
            return;
        };
        self.end_game();
        // SAFETY: the client installed its handler before it connected; the
        // signal raises its flag and nothing else.
        unsafe { libc::raise(libc::SIGTERM) };
        // The client's `LOGOUT` is answered as a server would; the rest is
        // read past.
        loop {
            let mut line = String::new();
            match self.reader.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) if line.trim_end() == "LOGOUT" => {
                    let _ = self.writer.write_all(b"LOGOUT:completed\n");
                }
                Ok(_) => {}
            }
        }
        client
            .join()
            .expect("the client thread")
            .expect("the session ends cleanly");
        let _ = std::fs::remove_file(&self.log);
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }
        self.stop();
    }
}

/// `m` as a USI move.
pub fn usi_text(m: Move) -> String {
    let mut bytes = [0u8; 8];
    let mut out = TextWriter::new(&mut bytes);
    write_usi_move(m, &mut out);
    String::from_utf8(out.as_bytes().to_vec()).expect("ASCII")
}

/// Clocks for a game: each side's remaining time, increment and the byoyomi,
/// in milliseconds.
pub fn clocks(black_ms: u64, white_ms: u64, inc_ms: [u64; 2], byoyomi_ms: u64) -> Clocks {
    Clocks {
        remaining: [black_ms, white_ms],
        inc: inc_ms,
        byoyomi: byoyomi_ms,
    }
}
