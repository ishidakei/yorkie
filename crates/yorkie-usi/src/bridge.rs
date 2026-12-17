//! The bridge itself: one thread that waits, with `poll`, on the USI host's
//! commands, the client's connection, the client's log and a `SIGTERM`, and
//! handles whichever is ready.
//!
//! # How a USI session is played over CSA
//!
//! - `isready` starts the client and answers `readyok` once it has logged in
//!   and has shown it can report its search (and whether it takes a search
//!   limit). While it starts, a bare line goes out every 5 seconds, so that a
//!   host waiting on a slow start does not take the engine for hung.
//! - A `go` with clocks plays one move of a CSA game. The first such `go`
//!   after `usinewgame` offers the game: the summary states the position with
//!   its moves, both clocks as `Time_Unit:1msec` totals, the increments and the
//!   byoyomi. The client's move is answered at once as `bestmove`, and is
//!   relayed back to it only with the next `go`, together with the opponent's
//!   reply: the time charged to each is what brings the client's clocks to the
//!   `btime` / `wtime` of that `go`, to the millisecond. A `position` that does
//!   not add the client's move and one reply, or clocks that cannot be reached
//!   that way, end the game, and a new one is offered from the position as
//!   given; the bridge logs that it did.
//! - `go nodes`, `go depth`, `go infinite` and a `go` with no clause each play
//!   a game of one move under the summary's search limit, which the bridge
//!   ends once the move is in. After `go infinite` the move is held until
//!   `stop`, as USI requires of `go infinite`.
//! - `stop` answers `bestmove` with the first move of the last principal
//!   variation the client reported (`resign` when there was none) and ends the
//!   game.
//! - `go ponder` starts nothing: the client thinks on the opponent's time by
//!   itself. `ponderhit` then plays the `go` as if it had come at that moment,
//!   its clocks those the `go ponder` line gave — the time spent pondering is
//!   charged to no one — and `stop` after `go ponder` answers `bestmove
//!   resign`, which a host that stopped a ponder throws away.
//! - The lines the client reports, each prefixed with `'` on the connection,
//!   are printed without it the moment they are read. The client's log is read
//!   too: an `info string` the engine prints outside a search (start-up and
//!   new-game notices, the diagnostics after a move) is printed from there.

use std::ffi::OsStr;
use std::fs::{File, OpenOptions};
use std::io::{self, Write as _};
use std::mem::ManuallyDrop;
use std::net::{TcpListener, TcpStream};
use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
use std::os::unix::ffi::OsStrExt as _;
use std::path::PathBuf;
use std::process::{Child, ChildStderr};
use std::time::{Duration, Instant};

use yorkie_state::{Color, Move, SfenBuf, TextWriter, format_sfen, parse_csa_move, write_usi_move};

use crate::bench::{self, BREAKDOWN_LEAD, Breakdown, Totals};
use crate::child;
use crate::clock::{Clocks, GoClock};
use crate::game::{Game, PositionReader, Refusal, Terms, write_move, write_summary};
use crate::lines::{LineBuf, Next};
use crate::usi::{Command, Go, Limit, MAX_LINE_BYTES, Start, parse_line};

/// The `id name` line's name: the engine's, which carries the version the
/// bridge and the engine are built at together.
pub const ENGINE_NAME: &str = concat!("Yorkie ", env!("CARGO_PKG_VERSION"));
/// The `id author` line's value.
pub const ENGINE_AUTHOR: &str = "Kei Ishida <ishida.kei@gmail.com>";

/// How often a bare line goes to the host while the client starts.
const START_KEEP_ALIVE: Duration = Duration::from_secs(5);
/// How long the bridge stays silent on the connection before it sends a bare
/// line. The client takes the connection as lost after 60 seconds without a
/// line from its server, and a search that reports keeps it from sending a
/// keep-alive of its own for the bridge to answer.
const CONNECTION_KEEP_ALIVE: Duration = Duration::from_secs(30);
/// How long the client is given to log out and exit once asked to.
const EXIT_WAIT: Duration = Duration::from_secs(10);
/// Room for a line the client sends or logs: its report lines are the USI
/// engine's, of which the longest is a long principal variation.
const CLIENT_LINE_BYTES: usize = 64 * 1024;

/// What the bridge is told when it starts.
pub struct Settings {
    /// The client binary.
    pub engine: PathBuf,
    /// Where the client's log, and the bridge's own notes, are appended.
    pub log: Option<PathBuf>,
}

/// Why the bridge ends other than by `quit` or the end of its input.
#[derive(Debug)]
pub enum Fault {
    /// Writing or reading failed.
    Io(io::Error),
    /// A `SIGTERM` came.
    Terminated,
    /// The client exited, or closed its connection, on its own.
    EngineGone,
    /// The binary is not a client the bridge can drive; why.
    Refused(&'static str),
}

impl From<io::Error> for Fault {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

type Result<T> = std::result::Result<T, Fault>;

/// What the client owes, as far as the host is concerned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Owed {
    Nothing,
    /// `go ponder` came; nothing is searched until `ponderhit`.
    Pondering(Go),
    /// The client is searching for a move.
    Search(Kind),
    /// A `go infinite`'s move is in, and is printed on `stop`.
    Held,
}

/// What kind of `go` the client is searching for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// A move of a game on the clock.
    Clocked,
    /// A search bounded by a limit, which the bridge ends once its move is in.
    Limited,
    /// `go infinite`: as [`Self::Limited`], its move held until `stop`.
    Infinite,
    /// A position of `bench`.
    Bench,
}

/// The client's answer to the last summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Answer {
    Pending,
    Agreed,
    Rejected,
}

/// The client process and its log.
struct Client {
    child: Child,
    stderr: ChildStderr,
    log_buf: LineBuf,
    /// Its standard error is closed: it has exited.
    gone: bool,
}

/// The connection to the client.
struct Conn {
    stream: TcpStream,
    buf: LineBuf,
    last_sent: Instant,
    closed: bool,
}

/// The longest USI move.
const MOVE_TEXT: usize = 8;

pub struct Bridge {
    settings: Settings,
    sigterm: OwnedFd,
    input: LineBuf,
    input_closed: bool,
    quit: bool,
    log: Option<File>,
    client: Option<Client>,
    listener: Option<TcpListener>,
    conn: Option<Conn>,
    logged_in: bool,
    logged_out: bool,
    answer: Answer,
    /// The engine takes a search limit (`verbose2` and up).
    limits: bool,
    /// The move limit to state: the one the engine is built with.
    max_moves: Option<u64>,
    positions: PositionReader,
    bench_positions: PositionReader,
    game: Option<Game>,
    games: u64,
    owed: Owed,
    /// The client's report lines are printed.
    reporting: bool,
    /// `info string` lines of the client's log are printed (not while it is
    /// tried out at start-up).
    notices: bool,
    /// The first move of the last principal variation reported.
    last_pv: [u8; MOVE_TEXT],
    last_pv_len: usize,
    /// The held `bestmove` of a finished `go infinite`.
    held: [u8; MOVE_TEXT],
    held_len: usize,
    /// The statistics lines of a `bench` run, while one runs.
    totals: Option<Totals>,
    /// The breakdown lines of a `bench` run, while one runs.
    breakdown: Option<Breakdown>,
    shutting_down: bool,
    send_buf: Vec<u8>,
}

/// The host's standard input, read without the standard library's buffer: what
/// `poll` says is ready must be all there is to read.
fn stdin_file() -> ManuallyDrop<File> {
    // SAFETY: descriptor 0 is the process's for as long as it runs, and the
    // `File` is never dropped, so it is never closed.
    ManuallyDrop::new(unsafe { File::from_raw_fd(0) })
}

impl Bridge {
    pub fn new(settings: Settings) -> io::Result<Self> {
        let log = match &settings.log {
            Some(path) => Some(OpenOptions::new().create(true).append(true).open(path)?),
            None => None,
        };
        Ok(Self {
            settings,
            sigterm: child::sigterm_fd()?,
            input: LineBuf::new(MAX_LINE_BYTES + 2),
            input_closed: false,
            quit: false,
            log,
            client: None,
            listener: None,
            conn: None,
            logged_in: false,
            logged_out: false,
            answer: Answer::Pending,
            limits: false,
            max_moves: None,
            positions: PositionReader::new(),
            bench_positions: PositionReader::new(),
            game: None,
            games: 0,
            owed: Owed::Nothing,
            reporting: false,
            notices: true,
            last_pv: [0; MOVE_TEXT],
            last_pv_len: 0,
            held: [0; MOVE_TEXT],
            held_len: 0,
            totals: None,
            breakdown: None,
            shutting_down: false,
            send_buf: Vec::with_capacity(64 * 1024),
        })
    }

    /// Serve the host until `quit`, the end of its input, or a fault; then end
    /// the client.
    pub fn run(mut self) -> Result<()> {
        let mut outcome = Ok(());
        while !self.quit && !self.input_closed {
            if let Err(e) = self.pump(true, None) {
                outcome = Err(e);
                break;
            }
        }
        self.shutdown();
        match outcome {
            Err(Fault::Terminated) => Ok(()),
            other => other,
        }
    }

    // --- Output.

    /// One line to the host.
    fn print(&self, parts: &[&[u8]]) -> Result<()> {
        let mut out = io::stdout().lock();
        for part in parts {
            out.write_all(part)?;
        }
        out.write_all(b"\n")?;
        Ok(())
    }

    fn info_string(&self, parts: &[&[u8]]) -> Result<()> {
        let mut out = io::stdout().lock();
        out.write_all(b"info string ")?;
        for part in parts {
            out.write_all(part)?;
        }
        out.write_all(b"\n")?;
        Ok(())
    }

    /// A note of the bridge's own, to the log.
    fn note(&mut self, parts: &[&[u8]]) {
        let mut bytes = [0u8; 1024];
        let mut out = TextWriter::new(&mut bytes);
        out.bytes(b"usi bridge: ");
        for part in parts {
            out.bytes(part);
        }
        out.byte(b'\n');
        let text = out.as_bytes();
        let _ = match &mut self.log {
            Some(file) => file.write_all(text),
            None => io::stderr().write_all(text),
        };
    }

    /// Send `text`, one or more whole lines, to the client.
    fn send(&mut self, text: &[u8]) -> Result<()> {
        let Some(conn) = &mut self.conn else {
            return Err(Fault::EngineGone);
        };
        conn.last_sent = Instant::now();
        if let Err(e) = conn.stream.write_all(text) {
            if self.shutting_down {
                return Ok(());
            }
            return Err(e.into());
        }
        Ok(())
    }

    /// Send what [`Self::send_buf`] holds.
    fn send_composed(&mut self) -> Result<()> {
        let text = std::mem::take(&mut self.send_buf);
        let sent = self.send(&text);
        self.send_buf = text;
        self.send_buf.clear();
        sent
    }

    // --- Waiting.

    /// Wait for whatever is ready first, at most `timeout`, and handle it. The
    /// host's input is read only when `input` is set: a command being handled
    /// waits for the client without reading the next one, so commands are
    /// handled in the order the host sent them.
    fn pump(&mut self, input: bool, timeout: Option<Duration>) -> Result<()> {
        let mut fds = [libc::pollfd {
            fd: -1,
            events: libc::POLLIN,
            revents: 0,
        }; 5];
        const SIG: usize = 0;
        const CONN: usize = 1;
        const LOG: usize = 2;
        const LISTEN: usize = 3;
        const INPUT: usize = 4;
        fds[SIG].fd = self.sigterm.as_raw_fd();
        if let Some(conn) = &self.conn
            && !conn.closed
        {
            fds[CONN].fd = conn.stream.as_raw_fd();
        }
        if let Some(client) = &self.client
            && !client.gone
        {
            fds[LOG].fd = client.stderr.as_raw_fd();
        }
        if let Some(l) = &self.listener
            && self.conn.is_none()
        {
            fds[LISTEN].fd = l.as_raw_fd();
        }
        if input && !self.input_closed {
            fds[INPUT].fd = 0;
        }
        let mut wait = timeout;
        if let Some(conn) = &self.conn {
            let due = CONNECTION_KEEP_ALIVE.saturating_sub(conn.last_sent.elapsed());
            wait = Some(wait.map_or(due, |w| w.min(due)));
        }
        let ms = wait.map_or(-1, |w| w.as_millis().min(i32::MAX as u128) as i32);
        // SAFETY: `fds` is a live array of `fds.len()` entries.
        let n = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, ms) };
        if n < 0 {
            let e = io::Error::last_os_error();
            if e.kind() == io::ErrorKind::Interrupted {
                return Ok(());
            }
            return Err(e.into());
        }
        let ready = |i: usize| fds[i].fd >= 0 && fds[i].revents != 0;
        if ready(SIG) {
            child::take_signal(&self.sigterm);
            if !self.shutting_down {
                return Err(Fault::Terminated);
            }
        }
        if ready(CONN) {
            self.read_conn()?;
        }
        // The client's move, handled above, drains the log first, so what the
        // poll saw there may be gone: a plain read would block until the client
        // logs again, and the client is waiting for the bridge.
        if ready(LOG) {
            self.drain_log()?;
        }
        if ready(LISTEN) {
            self.accept()?;
        }
        if let Some(conn) = &self.conn
            && !conn.closed
            && conn.last_sent.elapsed() >= CONNECTION_KEEP_ALIVE
        {
            self.send(b"\n")?;
        }
        if ready(INPUT) {
            self.read_input()?;
        }
        Ok(())
    }

    /// Pump until `done` holds, without reading the host's input. With
    /// `keep_alive`, a bare line goes to the host every
    /// [`START_KEEP_ALIVE`] meanwhile.
    fn wait_until(&mut self, keep_alive: bool, done: impl Fn(&Self) -> bool) -> Result<()> {
        let mut last = Instant::now();
        while !done(self) {
            if !self.shutting_down && self.client.as_ref().is_none_or(|c| c.gone) {
                return Err(Fault::EngineGone);
            }
            if keep_alive {
                let left = START_KEEP_ALIVE.saturating_sub(last.elapsed());
                if left.is_zero() {
                    self.print(&[])?;
                    last = Instant::now();
                    continue;
                }
                self.pump(false, Some(left))?;
            } else {
                self.pump(false, None)?;
            }
        }
        Ok(())
    }

    /// Read what the client's log holds right now, so that what it logged
    /// before a line it then sent is handled before that line.
    fn drain_log(&mut self) -> Result<()> {
        loop {
            let Some(client) = &self.client else {
                return Ok(());
            };
            if client.gone {
                return Ok(());
            }
            let mut fd = libc::pollfd {
                fd: client.stderr.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: one live entry.
            if unsafe { libc::poll(&mut fd, 1, 0) } <= 0 {
                return Ok(());
            }
            self.read_log()?;
        }
    }

    // --- Reading.

    fn read_input(&mut self) -> Result<()> {
        let mut buf = std::mem::take(&mut self.input);
        let read = buf.fill(&mut *stdin_file());
        let result = match read {
            Ok(0) => {
                self.input_closed = true;
                Ok(())
            }
            Ok(_) => self.input_lines(&mut buf),
            Err(e) => Err(e.into()),
        };
        self.input = buf;
        result
    }

    fn input_lines(&mut self, buf: &mut LineBuf) -> Result<()> {
        while !self.quit {
            match buf.next_line() {
                Next::Line(a, b) => self.command(buf.slice(a, b))?,
                Next::TooLong => self.info_string(&[b"command too long"])?,
                Next::Partial => return Ok(()),
            }
        }
        Ok(())
    }

    fn read_conn(&mut self) -> Result<()> {
        let Some(conn) = &mut self.conn else {
            return Ok(());
        };
        let mut buf = std::mem::take(&mut conn.buf);
        let read = buf.fill(&mut conn.stream);
        let result = match read {
            Ok(0) => {
                conn.closed = true;
                if self.shutting_down {
                    Ok(())
                } else {
                    Err(Fault::EngineGone)
                }
            }
            Ok(_) => self.conn_lines(&mut buf),
            Err(e) if self.shutting_down => {
                conn.closed = true;
                let _ = e;
                Ok(())
            }
            Err(e) => Err(e.into()),
        };
        if let Some(conn) = &mut self.conn {
            conn.buf = buf;
        }
        result
    }

    fn conn_lines(&mut self, buf: &mut LineBuf) -> Result<()> {
        loop {
            match buf.next_line() {
                Next::Line(a, b) => self.client_line(buf.slice(a, b))?,
                Next::TooLong => self.note(&[b"the engine sent a line too long to read"]),
                Next::Partial => return Ok(()),
            }
        }
    }

    fn read_log(&mut self) -> Result<()> {
        let Some(client) = &mut self.client else {
            return Ok(());
        };
        let mut buf = std::mem::take(&mut client.log_buf);
        let read = buf.fill(&mut client.stderr);
        let result = match read {
            Ok(0) | Err(_) => {
                client.gone = true;
                Ok(())
            }
            Ok(_) => self.log_lines(&mut buf),
        };
        if let Some(client) = &mut self.client {
            client.log_buf = buf;
        }
        result
    }

    fn log_lines(&mut self, buf: &mut LineBuf) -> Result<()> {
        loop {
            match buf.next_line() {
                Next::Line(a, b) => self.log_line(buf.slice(a, b))?,
                Next::TooLong => {}
                Next::Partial => return Ok(()),
            }
        }
    }

    fn accept(&mut self) -> Result<()> {
        let Some(listener) = &self.listener else {
            return Ok(());
        };
        let (stream, _) = listener.accept()?;
        stream.set_nodelay(true)?;
        self.conn = Some(Conn {
            stream,
            buf: LineBuf::new(CLIENT_LINE_BYTES),
            last_sent: Instant::now(),
            closed: false,
        });
        Ok(())
    }

    // --- The client's lines.

    fn client_line(&mut self, line: &[u8]) -> Result<()> {
        match line {
            [] => self.send(b"\n"),
            [b'\'', report @ ..] => {
                if self.reporting {
                    self.report(report)?;
                }
                Ok(())
            }
            [b'+' | b'-' | b'%', ..] => self.client_move(line),
            b"LOGOUT" => {
                self.logged_out = true;
                self.send(b"LOGOUT:completed\n")
            }
            _ if line.starts_with(b"LOGIN ") => {
                self.logged_in = true;
                let mut bytes = [0u8; 64];
                let mut out = TextWriter::new(&mut bytes);
                out.bytes(b"LOGIN:")
                    .bytes(child::LOGIN_ID.as_bytes())
                    .bytes(b" OK\n");
                let len = out.len();
                self.send(&bytes[..len])
            }
            _ if line.starts_with(b"AGREE") => {
                self.answer = Answer::Agreed;
                Ok(())
            }
            _ if line.starts_with(b"REJECT") => {
                self.answer = Answer::Rejected;
                Ok(())
            }
            _ => {
                self.note(&[b"not expected from the engine: ", line]);
                Ok(())
            }
        }
    }

    /// A line the client reported: printed as it is, and kept from where a
    /// later answer needs it. A breakdown line is kept for the `bench` run it
    /// belongs to and printed at its end, and dropped outside one.
    fn report(&mut self, text: &[u8]) -> Result<()> {
        if let Some(line) = text.strip_prefix(BREAKDOWN_LEAD) {
            if let Some(breakdown) = &mut self.breakdown {
                breakdown.line(line);
            }
            return Ok(());
        }
        self.print(&[text])?;
        if text.starts_with(b"info string stats") {
            if let Some(totals) = &mut self.totals {
                totals.add(text);
            }
        } else if text.starts_with(b"info ")
            && let Some(mv) = first_pv_move(text)
            && mv.len() <= MOVE_TEXT
        {
            self.last_pv[..mv.len()].copy_from_slice(mv);
            self.last_pv_len = mv.len();
        }
        Ok(())
    }

    /// The client's move: answered as `bestmove`, and its game carried on or
    /// ended as the `go` it answers calls for.
    fn client_move(&mut self, line: &[u8]) -> Result<()> {
        let Owed::Search(kind) = self.owed else {
            // A move sent before the client read that its game was over.
            return Ok(());
        };
        self.drain_log()?;
        self.reporting = false;
        let mut bytes = [0u8; MOVE_TEXT];
        let (text, played): (&[u8], Option<Move>) = match line {
            b"%TORYO" => (b"resign", None),
            b"%KACHI" => (b"win", None),
            _ => {
                let csa = line.split(|&b| b == b',').next().unwrap_or(line);
                let Some(game) = &self.game else {
                    return Ok(());
                };
                match parse_csa_move(csa, &game.pos) {
                    Ok(m) => {
                        let mut out = TextWriter::new(&mut bytes);
                        write_usi_move(m, &mut out);
                        let len = out.len();
                        (&bytes[..len], Some(m))
                    }
                    Err(_) => {
                        self.note(&[
                            b"the engine sent a move this position does not allow: ",
                            line,
                        ]);
                        (b"resign", None)
                    }
                }
            }
        };
        match (kind, played) {
            (Kind::Infinite, _) => {
                self.held[..text.len()].copy_from_slice(text);
                self.held_len = text.len();
                self.owed = Owed::Held;
                self.end_game()?;
            }
            (Kind::Clocked, Some(m)) => {
                self.owed = Owed::Nothing;
                self.print(&[b"bestmove ", text])?;
                if let Some(game) = &mut self.game {
                    game.held = Some(m);
                }
            }
            // `bench` gives the game back from its next position, or ends it.
            (Kind::Bench, Some(_)) => {
                self.owed = Owed::Nothing;
                self.print(&[b"bestmove ", text])?;
            }
            _ => {
                self.owed = Owed::Nothing;
                self.print(&[b"bestmove ", text])?;
                self.end_game()?;
            }
        }
        Ok(())
    }

    /// A line of the client's log: copied to the bridge's log, and an `info
    /// string` the engine prints outside a search printed to the host.
    fn log_line(&mut self, line: &[u8]) -> Result<()> {
        if let Some(file) = &mut self.log {
            let _ = file.write_all(line);
            let _ = file.write_all(b"\n");
        }
        // `<time> # <note>`
        let (_, rest) = yorkie_state::text::split_token(line);
        let (tag, note) = yorkie_state::text::split_token(rest);
        if tag != b"#" {
            return Ok(());
        }
        if let Some(rest) = note.strip_prefix(b"move limit: the server's ")
            && let Some(at) = find(rest, b"this build's ")
        {
            let value = yorkie_state::text::split_token(&rest[at + 13..]).0;
            let value = value.strip_suffix(b";").unwrap_or(value);
            self.max_moves = yorkie_state::text::atoi_u64(value);
        }
        if self.notices
            && !self.reporting
            && note.starts_with(b"info string ")
            && !note.starts_with(b"info string stats")
        {
            self.print(&[note])?;
        }
        Ok(())
    }

    // --- Games.

    /// Offer the game `terms` describe from the current position, or from
    /// the bench position, and wait for the client's answer.
    fn offer(&mut self, terms: &Terms<'_>, bench: bool) -> Result<Answer> {
        let spec = if bench {
            self.bench_positions.current()
        } else {
            self.positions.current()
        };
        self.send_buf.clear();
        write_summary(&mut self.send_buf, terms, &spec.start, &spec.moves);
        self.answer = Answer::Pending;
        self.send_composed()?;
        self.wait_until(false, |b| b.answer != Answer::Pending)?;
        Ok(self.answer)
    }

    /// Offer a game from the current position (or the bench one) and start
    /// it: the client is to move, and owes a move of `kind`.
    fn open_game(
        &mut self,
        kind: Kind,
        limit: Option<Limit>,
        clocks: Option<Clocks>,
    ) -> Result<()> {
        self.end_game()?;
        self.games += 1;
        if self.propose(kind, limit, clocks)? {
            self.begin(kind, clocks)?;
        }
        Ok(())
    }

    /// Offer game [`Self::games`] from the current position (or the bench
    /// one), the client to move; whether the client agreed to it.
    fn propose(
        &mut self,
        kind: Kind,
        limit: Option<Limit>,
        clocks: Option<Clocks>,
    ) -> Result<bool> {
        let bench = kind == Kind::Bench;
        let client = if bench {
            self.bench_positions.current().side_to_move()
        } else {
            self.positions.current().side_to_move()
        };
        let terms = Terms {
            id: self.games,
            client,
            clocks: clocks.as_ref(),
            limit,
            max_moves: self.max_moves,
            report: true,
        };
        if self.offer(&terms, bench)? == Answer::Rejected {
            self.note(&[b"the engine refused the game; its log says why"]);
            self.info_string(&[b"the engine refused the game; no search started"])?;
            return Ok(false);
        }
        Ok(true)
    }

    /// Start the game the client agreed to: it owes a move of `kind`.
    fn begin(&mut self, kind: Kind, clocks: Option<Clocks>) -> Result<()> {
        let id = self.games;
        let spec = if kind == Kind::Bench {
            self.bench_positions.current()
        } else {
            self.positions.current()
        };
        self.game = Some(Game::new(id, spec, clocks));
        self.last_pv_len = 0;
        self.owed = Owed::Search(kind);
        self.reporting = true;
        self.send_buf.clear();
        let _ = writeln!(self.send_buf, "START:usi-{id}");
        self.send_composed()
    }

    /// Give the client the bench game it played the last position in back,
    /// from the next bench position: the connection is closed with the game
    /// under way, and once the client has logged in again the same game is
    /// offered from that position. The client takes a game given back as the
    /// one it was playing and keeps its table and its histories from one
    /// position to the next; a new game would clear them. Whether the client
    /// agreed.
    fn resume_bench_game(&mut self, limit: Limit) -> Result<bool> {
        self.game = None;
        self.reporting = false;
        if let Some(conn) = self.conn.take() {
            let _ = conn.stream.shutdown(std::net::Shutdown::Both);
        }
        self.logged_in = false;
        self.wait_until(false, |b| b.logged_in)?;
        self.propose(Kind::Bench, Some(limit), None)
    }

    /// End the game in progress, if there is one.
    fn end_game(&mut self) -> Result<()> {
        if self.game.take().is_some() {
            self.reporting = false;
            self.send(b"#CHUDAN\n")?;
        }
        Ok(())
    }

    /// Play a clocked `go` on in the game in progress, if the current position
    /// and the clocks allow; whether it did.
    fn carry_on(&mut self, clock: &GoClock) -> Result<bool> {
        let Some(game) = &mut self.game else {
            return Ok(false);
        };
        let spec = self.positions.current();
        let (Some(clocks), Some(held)) = (game.clocks, game.held) else {
            return Ok(false);
        };
        let Some(reply) = game.reply_in(spec) else {
            self.note(&[
                b"the position does not continue the game in progress; offering a new game from it",
            ]);
            return Ok(false);
        };
        let Some(charges) = clocks.charges(game.client, clock) else {
            self.note(&[b"the clocks of this go cannot follow from the game in progress; offering a new game from its position"]);
            return Ok(false);
        };
        if let Some(clocks) = &mut game.clocks {
            clocks.charge(game.client, charges);
        }
        game.advance(reply);
        self.send_buf.clear();
        write_move(&mut self.send_buf, held);
        let _ = writeln!(self.send_buf, ",T{}", charges[0]);
        write_move(&mut self.send_buf, reply);
        let _ = writeln!(self.send_buf, ",T{}", charges[1]);
        self.last_pv_len = 0;
        self.owed = Owed::Search(Kind::Clocked);
        self.reporting = true;
        self.send_composed()?;
        Ok(true)
    }

    // --- Commands.

    fn command(&mut self, line: &[u8]) -> Result<()> {
        match parse_line(line) {
            Command::Usi => {
                self.print(&[b"id name ", ENGINE_NAME.as_bytes()])?;
                self.print(&[b"id author ", ENGINE_AUTHOR.as_bytes()])?;
                self.print(&[b"usiok"])
            }
            Command::IsReady => self.isready(),
            Command::SetOption => Ok(()),
            Command::UsiNewGame => {
                self.stop_quietly()?;
                self.end_game()
            }
            Command::Position { start, moves } => self.position(start, moves),
            Command::Go(go) if go.ponder => {
                self.stop()?;
                self.owed = Owed::Pondering(go);
                Ok(())
            }
            Command::Go(go) => {
                self.stop()?;
                self.go(go)
            }
            Command::Stop => self.stop(),
            Command::PonderHit => match self.owed {
                Owed::Pondering(go) => {
                    self.owed = Owed::Nothing;
                    self.go(go)
                }
                _ => Ok(()),
            },
            Command::GameOver => {
                self.stop()?;
                self.end_game()
            }
            Command::Quit => {
                self.quit = true;
                Ok(())
            }
            Command::Bench(args) if self.limits => self.bench(args),
            Command::Bench(_) => self.info_string(&[b"unknown command: ", line.trim_ascii()]),
            Command::Unknown(text) => self.info_string(&[b"unknown command: ", text]),
            Command::TooLong => self.info_string(&[b"command too long"]),
        }
    }

    fn isready(&mut self) -> Result<()> {
        if self.client.is_none() {
            self.start_client()?;
        }
        self.drain_log()?;
        self.print(&[b"readyok"])
    }

    /// Start the client, wait for its login, and try it out.
    fn start_client(&mut self) -> Result<()> {
        let listener = child::listen()?;
        let port = listener.local_addr()?.port();
        let child = child::spawn(&self.settings.engine, port)
            .map_err(|_| Fault::Refused("it could not be started"))?;
        let mut child = child;
        let stderr = child.stderr.take().expect("a piped standard error");
        self.client = Some(Client {
            child,
            stderr,
            log_buf: LineBuf::new(CLIENT_LINE_BYTES),
            gone: false,
        });
        self.listener = Some(listener);
        let started = self.wait_until(true, |b| b.logged_in);
        if !self.logged_in {
            return match started {
                Err(Fault::EngineGone) => Err(Fault::Refused("it exited without connecting")),
                other => other,
            };
        }
        self.try_out()
    }

    /// Offer the client two games it is not to move in, and refuse each once
    /// it has answered: whether it reports its search, which the bridge needs,
    /// and whether it takes a search limit. The first states a move limit of
    /// one, which every client plays under, and its log names the engine's
    /// own, which every later game states.
    fn try_out(&mut self) -> Result<()> {
        self.notices = false;
        let probe = |b: &mut Self, limit: Option<Limit>| -> Result<bool> {
            b.games += 1;
            let terms = Terms {
                id: b.games,
                client: Color::White,
                clocks: None,
                limit,
                max_moves: Some(1),
                report: true,
            };
            let saved = std::mem::take(&mut b.positions);
            let answer = b.offer(&terms, false);
            b.positions = saved;
            let agreed = answer? == Answer::Agreed;
            if agreed {
                let mut bytes = [0u8; 64];
                let mut out = TextWriter::new(&mut bytes);
                out.bytes(b"REJECT:usi-").u64(b.games).bytes(b" by host\n");
                let len = out.len();
                b.send(&bytes[..len])?;
            }
            b.drain_log()?;
            Ok(agreed)
        };
        if !probe(self, None)? {
            return Err(Fault::Refused("it does not report its search"));
        }
        self.limits = probe(self, Some(Limit::Depth(1)))?;
        self.notices = true;
        Ok(())
    }

    fn position(&mut self, start: Start<'_>, moves: &[u8]) -> Result<()> {
        match self.positions.set(start, moves) {
            Ok(()) => Ok(()),
            Err(Refusal::Sfen(e)) => {
                let mut bytes = [0u8; 1024];
                let mut out = TextWriter::new(&mut bytes);
                e.write_message(&mut out);
                let len = out.len();
                self.info_string(&[b"position parse error: ", &bytes[..len]])
            }
            Err(Refusal::IllegalMove(mv)) => self.info_string(&[b"illegal move: ", mv]),
            Err(Refusal::TooManyMoves) => {
                let mut bytes = [0u8; 128];
                let mut out = TextWriter::new(&mut bytes);
                out.bytes(b"position error: more than ")
                    .u64(crate::game::MAX_POSITION_MOVES as u64)
                    .bytes(b" moves; position unchanged");
                let len = out.len();
                self.info_string(&[&bytes[..len]])
            }
        }
    }

    fn go(&mut self, go: Go) -> Result<()> {
        if !self.limits
            && let Some(clause) = go.first_limit_clause
        {
            return self.info_string(&[
                b"go error: `",
                clause,
                b"` requires a verbose2 build; no search started",
            ]);
        }
        if let Some(clause) = go.unsupported {
            return self.info_string(&[
                b"go error: `",
                clause,
                b"` is not available through the USI bridge; no search started",
            ]);
        }
        if go.nodes.is_some() && go.depth.is_some() {
            return self.info_string(&[
                b"go error: `nodes` with `depth` is not available through the USI bridge; no search started",
            ]);
        }
        if let Some(limit) = go.limit() {
            let kind = if go.infinite {
                Kind::Infinite
            } else {
                Kind::Limited
            };
            return self.open_game(kind, Some(limit), None);
        }
        if go.infinite || !go.clocked() {
            if !self.limits {
                return self.info_string(&[
                    b"go error: a `go` with no clock requires a verbose2 build; no search started",
                ]);
            }
            let kind = if go.infinite {
                Kind::Infinite
            } else {
                Kind::Limited
            };
            return self.open_game(kind, Some(Limit::Nodes(u64::MAX)), None);
        }
        let clock = GoClock::of(&go);
        if self.carry_on(&clock)? {
            return Ok(());
        }
        self.open_game(Kind::Clocked, None, Some(Clocks::opening(&clock)))
    }

    /// `stop`: answer what is owed, and end a search's game.
    fn stop(&mut self) -> Result<()> {
        match self.owed {
            Owed::Nothing => Ok(()),
            Owed::Pondering(_) => {
                self.owed = Owed::Nothing;
                self.print(&[b"bestmove resign"])
            }
            Owed::Held => {
                self.owed = Owed::Nothing;
                let held = self.held;
                self.print(&[b"bestmove ", &held[..self.held_len]])
            }
            Owed::Search(_) => {
                self.owed = Owed::Nothing;
                self.reporting = false;
                let last = self.last_pv;
                let mv: &[u8] = if self.last_pv_len == 0 {
                    b"resign"
                } else {
                    &last[..self.last_pv_len]
                };
                self.print(&[b"bestmove ", mv])?;
                self.end_game()
            }
        }
    }

    /// End whatever is owed without answering it: a new game begins.
    fn stop_quietly(&mut self) -> Result<()> {
        if let Owed::Search(_) = self.owed {
            self.end_game()?;
        }
        self.owed = Owed::Nothing;
        Ok(())
    }

    /// `bench`: each position searched as a game of its own, then the summary
    /// line and the statistics totals the engine prints.
    fn bench(&mut self, args: &[u8]) -> Result<()> {
        let config = match bench::parse(args) {
            Ok(c) => c,
            Err(e) => {
                let mut bytes = [0u8; 1024];
                let mut out = TextWriter::new(&mut bytes);
                e.write_message(&mut out);
                let len = out.len();
                return self.info_string(&[b"bench: ", &bytes[..len]]);
            }
        };
        let mut sfens: Vec<Vec<u8>> = Vec::new();
        // The index the breakdown gives the first position.
        let mut first_index = 0u64;
        match config.source {
            bench::Source::Default => {
                sfens.extend(bench::DEFAULT_POSITIONS.iter().map(|s| s.to_vec()));
            }
            bench::Source::DefaultOne(i) => {
                sfens.push(bench::DEFAULT_POSITIONS[i].to_vec());
                first_index = i as u64;
            }
            bench::Source::Current => {
                let mut buf = SfenBuf::new();
                sfens.push(format_sfen(&self.positions.current().pos, &mut buf).to_vec());
            }
            bench::Source::File(path) => {
                match std::fs::read(OsStr::from_bytes(path)) {
                    Ok(text) => {
                        for line in text.split(|&b| b == b'\n') {
                            let line = line.trim_ascii();
                            let line = line.strip_prefix(b"sfen ").unwrap_or(line);
                            if !line.is_empty() {
                                sfens.push(line.to_vec());
                            }
                        }
                    }
                    Err(e) => {
                        let mut bytes = [0u8; 32];
                        let mut out = TextWriter::new(&mut bytes);
                        match e.raw_os_error() {
                            Some(n) => out.i64(i64::from(n)),
                            None => out.bytes(b"unknown"),
                        };
                        let len = out.len();
                        return self.info_string(&[
                            b"bench: unable to open file `",
                            path,
                            b"`: errno ",
                            &bytes[..len],
                        ]);
                    }
                }
                if sfens.is_empty() {
                    return self.info_string(&[b"bench: no positions in file `", path, b"`"]);
                }
            }
        }
        self.info_string(&[
            b"bench: threads `",
            config.threads,
            b"` is not used; the engine runs on the workers it was built with",
        ])?;
        self.end_game()?;
        // A `bench` clears the table once, before its clock starts: at the
        // first position's offer, which the client clears for before it
        // agrees.
        let mut start: Option<Instant> = None;
        self.totals = Some(Totals::default());
        self.breakdown = Some(Breakdown::default());
        let mut positions = 0u64;
        for (index, sfen) in sfens.iter().enumerate() {
            let fields: Vec<&[u8]> = yorkie_state::text::tokens(sfen).collect();
            let start_pos = match fields[..] {
                [board, side, hands, ply] => Start::Sfen([board, side, hands, ply]),
                [board, side, hands] => Start::Sfen([board, side, hands, b"1"]),
                _ => Start::Sfen([sfen, b"", b"", b""]),
            };
            if let Err(Refusal::Sfen(e)) = self.bench_positions.set(start_pos, b"") {
                let mut bytes = [0u8; 1024];
                let mut out = TextWriter::new(&mut bytes);
                e.write_message(&mut out);
                let len = out.len();
                self.info_string(&[
                    b"bench: skipping bad position `",
                    sfen,
                    b"`: ",
                    &bytes[..len],
                ])?;
                continue;
            }
            positions += 1;
            let agreed = if self.game.is_some() {
                self.resume_bench_game(config.limit)?
            } else {
                self.games += 1;
                self.propose(Kind::Bench, Some(config.limit), None)?
            };
            if !agreed {
                continue;
            }
            start.get_or_insert_with(Instant::now);
            let searched = Instant::now();
            let nodes_before = self.totals.as_ref().map_or(0, |t| t.get(b"nodes"));
            if let Some(breakdown) = &mut self.breakdown {
                breakdown.start(first_index + index as u64);
            }
            self.begin(Kind::Bench, None)?;
            self.wait_until(false, |b| b.owed == Owed::Nothing)?;
            let nodes = self.totals.as_ref().map_or(0, |t| t.get(b"nodes")) - nodes_before;
            if let Some(breakdown) = &mut self.breakdown {
                breakdown.finish(searched.elapsed().as_millis() as u64, nodes);
            }
        }
        self.end_game()?;
        let totals = self.totals.take().unwrap_or_default();
        let breakdown = self.breakdown.take().unwrap_or_default();
        let nodes = totals.get(b"nodes");
        let time_ms = start.map_or(0, |t| t.elapsed().as_millis() as u64) + 1;
        let mut bytes = [0u8; 256];
        let mut out = TextWriter::new(&mut bytes);
        out.bytes(b"bench: positions=")
            .u64(positions)
            .bytes(b" nodes=")
            .u64(nodes)
            .bytes(b" time_ms=")
            .u64(time_ms)
            .bytes(b" nps=")
            .u64(1000 * nodes / time_ms);
        let len = out.len();
        self.info_string(&[&bytes[..len]])?;
        let mut bytes = [0u8; 4096];
        let mut out = TextWriter::new(&mut bytes);
        if totals.write_line(&mut out) {
            let len = out.len();
            self.print(&[&bytes[..len]])?;
        }
        breakdown.write_lines(|line| self.info_string(&[line]))
    }

    // --- The end.

    /// End the client: its game ended, asked to log out and exit, and killed
    /// if it has not within [`EXIT_WAIT`].
    fn shutdown(&mut self) {
        self.shutting_down = true;
        self.reporting = false;
        self.notices = false;
        let _ = self.end_game();
        let Some(client) = &self.client else {
            return;
        };
        child::terminate(&client.child);
        let deadline = Instant::now() + EXIT_WAIT;
        while self.client.as_ref().is_some_and(|c| !c.gone) {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() || self.pump(false, Some(left)).is_err() {
                break;
            }
        }
        if let Some(mut client) = self.client.take() {
            if !client.gone {
                let _ = client.child.kill();
            }
            let _ = client.child.wait();
        }
    }
}

/// The first move of the principal variation an `info` line carries, if it
/// is the first line of a multi-PV block or there is no block.
fn first_pv_move(line: &[u8]) -> Option<&[u8]> {
    let mut tokens = yorkie_state::text::tokens(line);
    let mut multipv_one = true;
    while let Some(t) = tokens.next() {
        match t {
            b"multipv" => multipv_one = tokens.next() == Some(b"1"),
            b"pv" => return if multipv_one { tokens.next() } else { None },
            b"string" => return None,
            _ => {}
        }
    }
    None
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pv_move_is_read_from_the_first_line_of_a_block() {
        assert_eq!(
            first_pv_move(b"info depth 3 seldepth 4 score cp 31 nodes 812 pv 7g7f 3c3d"),
            Some(&b"7g7f"[..])
        );
        assert_eq!(
            first_pv_move(b"info depth 3 multipv 2 score cp 1 pv 2g2f"),
            None
        );
        assert_eq!(
            first_pv_move(b"info depth 3 multipv 1 score cp 1 pv 2g2f"),
            Some(&b"2g2f"[..])
        );
        assert_eq!(first_pv_move(b"info string pv 7g7f"), None);
    }

    #[test]
    fn the_name_is_the_engines() {
        assert_eq!(ENGINE_NAME, format!("Yorkie {}", env!("CARGO_PKG_VERSION")));
    }
}
