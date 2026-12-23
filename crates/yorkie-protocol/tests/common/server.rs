//! A test server for the engine's CSA client, which runs in this process.
//!
//! The test plays the server's part of the protocol, the way the USI bridge
//! does: each search is a game it offers, from a position given as the
//! arguments of a USI `position` command, under a search limit or a clock.
//! What comes back is a transcript of the search in USI form: the `info` lines
//! the client logged while it searched — its PV lines and its diagnostic `info
//! string` lines, in a build that writes them — then the statistics line it
//! logged for the reply, in a build that writes one, and its move as a
//! `bestmove` line.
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

/// How long the server waits for any one line before the test fails.
const LINE_WAIT: Duration = Duration::from_secs(120);

/// The room kept for reading a line: longer than any line a client sends.
const LINE_ROOM: usize = 1 << 16;

/// The room taken for one reply's transcript: more than a search of a few
/// thousand nodes logs.
const TRANSCRIPT_ROOM: usize = 1 << 16;

/// How long the server waits for a reply's statistics line to reach the log
/// in a game it keeps open: the client logs it after its move, and a reply
/// whose every count is zero writes none.
const STATS_WAIT: Duration = Duration::from_secs(3);

/// How often the log is read again while the server waits on it.
const LOG_POLL: Duration = Duration::from_millis(5);

/// Room for what the client logs past a mark while a test waits on it.
const LOG_ROOM: usize = 1 << 20;

/// What starts a note in the log, after its timestamp.
const NOTE: &str = " # ";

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
    /// It agreed, searched, and the transcript is what it logged and moved.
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

    /// The next line that is not a keep-alive. The client sends nothing but
    /// the lines of the protocol.
    pub fn protocol_line(&mut self) -> String {
        loop {
            let line = self.line();
            assert!(
                !line.starts_with('\''),
                "a line outside the protocol: {line}"
            );
            if !line.is_empty() {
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
    /// `limit` or `clocks` (both `None`: a game with no clock and no limit);
    /// play it to the client's move and end it.
    pub fn offer(&mut self, limit: Option<Limit>, clocks: Option<&Clocks>) -> Answer {
        self.offer_with(limit, clocks, false)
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
        match self.offer_with(limit, clocks, true) {
            Answer::Played(transcript) => transcript,
            Answer::Rejected => panic!("the client refused the game; its log:\n{}", self.log()),
        }
    }

    /// In the game kept open, relay the client's move back with `spent_ms`
    /// charged to it, then the opponent's `usi` move with `opponent_ms`
    /// charged; the client searches again, and the transcript of that search
    /// comes back as from [`Self::search`]. The game stays open.
    pub fn reply(&mut self, usi: &str, spent_ms: u64, opponent_ms: u64) -> String {
        let (mut pos, client) = self.open.take().expect("a game kept open");
        let mark = self.log_len();
        let mut text = Vec::new();
        let last = *self.held.as_ref().expect("the client's move");
        write_move(&mut text, last);
        text.extend_from_slice(format!(",T{spent_ms}\n").as_bytes());
        let reply = yorkie_state::parse_usi_move(usi.as_bytes(), &pos).expect("a legal reply");
        pos.do_move(reply);
        write_move(&mut text, reply);
        text.extend_from_slice(format!(",T{opponent_ms}\n").as_bytes());
        self.writer.write_all(&text).expect("send");
        let transcript = self.collect(&mut pos, mark, None, false);
        self.open = Some((pos, client));
        transcript
    }

    /// End the game kept open.
    pub fn end_game(&mut self) {
        if self.open.take().is_some() {
            self.send("#CHUDAN");
        }
    }

    fn offer_with(&mut self, limit: Option<Limit>, clocks: Option<&Clocks>, keep: bool) -> Answer {
        self.end_game();
        self.games += 1;
        let spec = self.positions.current();
        let client = spec.pos.side_to_move();
        let terms = Terms {
            id: self.games,
            client,
            clocks,
            limit,
        };
        let mut summary = Vec::new();
        write_summary(&mut summary, &terms, &spec.start, &spec.moves);
        let mut pos = spec.pos.clone();
        let mark = self.log_len();
        self.writer.write_all(&summary).expect("send");
        let answer = self.protocol_line();
        if answer.starts_with("REJECT") {
            return Answer::Rejected;
        }
        assert_eq!(answer, format!("AGREE usi-{}", self.games));
        let start = format!("START:usi-{}", self.games);
        self.send(&start);
        let transcript = self.collect(&mut pos, mark, Some(&start), !keep);
        if keep
            && !transcript.ends_with("bestmove resign\n")
            && !transcript.ends_with("bestmove win\n")
        {
            self.open = Some((pos, client));
        } else if keep {
            self.send("#CHUDAN");
        }
        Answer::Played(transcript)
    }

    /// Read the client's move, and the transcript of the search it ends from
    /// the log past `mark`; the move is played on `pos` and kept for
    /// [`Self::reply`]. The search's lines are the `info` notes logged after
    /// the line `start` was received (from `mark` itself when `None`) and
    /// before the move was sent; its statistics line is the first logged after
    /// the move. With `end`, the game is ended once the move is in, and the log
    /// is read once the client has noted the game over, by which time its
    /// search has been joined and everything about the reply is in.
    fn collect(&mut self, pos: &mut Position, mark: u64, start: Option<&str>, end: bool) -> String {
        let line = loop {
            let line = self.read_into_buf();
            if line.is_empty() {
                self.send("");
                continue;
            }
            break line.to_owned();
        };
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
        let sent = format!(" > {line}");
        let log = if end {
            self.send("#CHUDAN");
            self.wait_for_log(mark, LINE_WAIT, |tail| tail.contains(" # game over: "))
                .unwrap_or_else(|| panic!("the client never noted the game over"))
        } else if cfg!(feature = "verbose1") {
            let stats = |tail: &str| {
                tail.split_once(sent.as_str())
                    .is_some_and(|(_, after)| after.contains(" # info string stats "))
            };
            self.wait_for_log(mark, STATS_WAIT, stats)
                .unwrap_or_else(|| self.log_from(mark))
        } else {
            self.log_from(mark)
        };
        // The transcript's room is taken at once, so collecting a reply
        // allocates the same however long it is.
        let mut transcript = String::with_capacity(TRANSCRIPT_ROOM);
        let started = start.map(|s| format!(" < {s}"));
        let mut searching = started.is_none();
        let mut moved = false;
        for logged in log.lines() {
            if !searching {
                searching = started.as_deref().is_some_and(|s| logged.ends_with(s));
                continue;
            }
            if !moved {
                if logged.ends_with(sent.as_str()) {
                    moved = true;
                } else if let Some((_, note)) = logged.split_once(NOTE)
                    && note.starts_with("info ")
                {
                    transcript.push_str(note);
                    transcript.push('\n');
                }
                continue;
            }
            if let Some((_, note)) = logged.split_once(NOTE)
                && note.starts_with("info string stats ")
            {
                transcript.push_str(note);
                transcript.push('\n');
                break;
            }
        }
        transcript.push_str("bestmove ");
        transcript.push_str(&usi);
        transcript.push('\n');
        transcript
    }

    /// How long the client's log is now, in bytes.
    fn log_len(&self) -> u64 {
        std::fs::metadata(&self.log).map_or(0, |m| m.len())
    }

    /// What the client logged past `mark`.
    fn log_from(&self, mark: u64) -> String {
        let bytes = std::fs::read(&self.log).unwrap_or_default();
        let from = (mark as usize).min(bytes.len());
        String::from_utf8_lossy(&bytes[from..]).into_owned()
    }

    /// What the client logged past `mark`, once `done` holds of it; `None`
    /// when it does not within `wait`.
    ///
    /// The client counts the whole process's allocations into the reply that
    /// follows, and how many times this polls depends on how fast the client
    /// is: the polls read into room taken once, so that they allocate nothing.
    fn wait_for_log(
        &self,
        mark: u64,
        wait: Duration,
        done: impl Fn(&str) -> bool,
    ) -> Option<String> {
        use std::io::{Read, Seek, SeekFrom};
        let until = std::time::Instant::now() + wait;
        let mut room = vec![0u8; LOG_ROOM];
        loop {
            let mut len = 0;
            if let Ok(mut file) = std::fs::File::open(&self.log)
                && file.seek(SeekFrom::Start(mark)).is_ok()
            {
                while len < room.len() {
                    match file.read(&mut room[len..]) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => len += n,
                    }
                }
            }
            assert!(len < room.len(), "the client's log outgrew its room");
            // A line the client is still writing may end mid-character.
            let tail = match std::str::from_utf8(&room[..len]) {
                Ok(tail) => tail,
                Err(e) => std::str::from_utf8(&room[..e.valid_up_to()]).unwrap_or_default(),
            };
            if done(tail) {
                return Some(tail.to_owned());
            }
            if std::time::Instant::now() >= until {
                return None;
            }
            std::thread::sleep(LOG_POLL);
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
