//! The bridge itself: one thread that waits, with `poll`, on the USI host's
//! commands, the client's connection, the client's exit and a `SIGTERM`, and
//! handles whichever is ready.
//!
//! # How a USI session is played over CSA
//!
//! The client sends what it was built to send, to this server as to any
//! other: the lines of the protocol, and each move with the comment a client
//! built with `verbose2` appends to it (`+7776FU,'* 30 -3334FU nodes=5120
//! depth=9`: the score in centipawns from Black's point of view, the variation
//! after the move, the search's node count and depth; `+7776FU,'book=yorkie`
//! for a move played from a book).
//! The bridge does not find out what the client was built with, and reads
//! nothing of it but its connection.
//!
//! - `isready` starts the client and answers `readyok` once it has logged in.
//!   While it starts, a bare line goes out every 5 seconds, so that a host
//!   waiting on a slow start does not take the engine for hung.
//! - A `go` with clocks plays one move of a CSA game. The first such `go`
//!   after `usinewgame` offers the game: the summary states the position with
//!   its moves, both clocks as `Time_Unit:1msec` totals, the increments and the
//!   byoyomi, and the move limit the bridge was built with. The client's move
//!   is answered at once as `bestmove`, and is relayed back to it only with the
//!   next `go`, together with the opponent's reply: the time charged to each is
//!   what brings the client's clocks to the `btime` / `wtime` of that `go`, to
//!   the millisecond. A `position` that does not add the client's move and one
//!   reply, or clocks that cannot be reached that way, end the game, and a new
//!   one is offered from the position as given; the bridge logs that it did.
//! - A move that carries the comment is answered with one `info` line — the
//!   depth, the node count, the score, from the side to move as USI has it, and
//!   the variation from the move on — and then `bestmove`; a book move with
//!   `info string book: <name>` and then `bestmove`; a move without a comment,
//!   with `bestmove` alone.
//!   `bestmove` names no ponder move: the client thinks on the opponent's time
//!   by itself. `%TORYO` is answered `bestmove resign`, `%KACHI` `bestmove
//!   win`.
//! - `go nodes`, `go depth`, `go infinite` and a `go` with no clause each play
//!   a game of one move under the summary's search limit, which the bridge
//!   ends once the move is in. After `go infinite` the move is held until
//!   `stop`, as USI requires of `go infinite`. A client that takes no search
//!   limit refuses such a game, and the `go` is answered with an error line.
//! - `stop` during a search waits for the move the client sends and answers
//!   it as above: the CSA protocol has no line that makes a player move at
//!   once, and a search on the clock or under a node or depth limit ends by
//!   itself. A search after `go infinite` does not end by itself, so `stop`
//!   ends its game and answers `bestmove resign`.
//! - The client's log goes to the file the bridge's own notes go to, or to
//!   standard error; the bridge does not read it.

use std::ffi::OsStr;
use std::fs::{File, OpenOptions};
use std::io::{self, Write as _};
use std::mem::ManuallyDrop;
use std::net::{TcpListener, TcpStream};
use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
use std::os::unix::ffi::OsStrExt as _;
use std::path::PathBuf;
use std::process::Child;
use std::time::{Duration, Instant};

use yorkie_state::text::{atoi_i64, tokens};
use yorkie_state::{
    Color, Move, Position, SfenBuf, TextWriter, format_sfen, parse_csa_move, write_usi_move,
};

use crate::bench;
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
/// line from its server.
const CONNECTION_KEEP_ALIVE: Duration = Duration::from_secs(30);
/// How long the client is given to log out and exit once asked to.
const EXIT_WAIT: Duration = Duration::from_secs(10);
/// Room for a line the client sends: the longest is a move with the comment
/// on it.
const CLIENT_LINE_BYTES: usize = 64 * 1024;

/// The score the comment on a move carries for a mate, signed by the winner:
/// the comment has no notation for a mate's distance.
const COMMENT_MATE: i64 = 100_000;

/// Room the `info` line of a move's comment is composed in: the comment's
/// variation in USI moves, which are no longer than its CSA moves.
const INFO_LINE_BYTES: usize = 8 * 1024;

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
    /// The client could not be started, or exited before it connected; how.
    NotStarted(&'static str),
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

/// The client process.
struct Client {
    child: Child,
    /// Readable once the process has exited.
    exited: OwnedFd,
    /// It has exited.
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
    positions: PositionReader,
    bench_positions: PositionReader,
    game: Option<Game>,
    games: u64,
    owed: Owed,
    /// The held `bestmove` of a finished `go infinite`.
    held: [u8; MOVE_TEXT],
    held_len: usize,
    /// The node count the comment on the client's last move carried.
    last_nodes: Option<u64>,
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
            positions: PositionReader::new(),
            bench_positions: PositionReader::new(),
            game: None,
            games: 0,
            owed: Owed::Nothing,
            held: [0; MOVE_TEXT],
            held_len: 0,
            last_nodes: None,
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
        const EXIT: usize = 2;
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
            fds[EXIT].fd = client.exited.as_raw_fd();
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
        if ready(EXIT)
            && let Some(client) = &mut self.client
        {
            client.gone = true;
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

    /// The client's move: its comment printed as an `info` line, the move
    /// answered as `bestmove`, and its game carried on or ended as the `go` it
    /// answers calls for.
    fn client_move(&mut self, line: &[u8]) -> Result<()> {
        let Owed::Search(kind) = self.owed else {
            // A move sent before the client read that its game was over.
            return Ok(());
        };
        let mut bytes = [0u8; MOVE_TEXT];
        let (text, played): (&[u8], Option<Move>) = match line {
            b"%TORYO" => (b"resign", None),
            b"%KACHI" => (b"win", None),
            _ => {
                let (csa, comment) = match line.iter().position(|&b| b == b',') {
                    Some(i) => (&line[..i], &line[i + 1..]),
                    None => (line, &b""[..]),
                };
                let Some(game) = &self.game else {
                    return Ok(());
                };
                match parse_csa_move(csa, &game.pos) {
                    Ok(m) => {
                        let mut info = [0u8; INFO_LINE_BYTES];
                        let mut out = TextWriter::new(&mut info);
                        let read = write_comment_info(&mut out, comment, m, &game.pos);
                        self.last_nodes = read.nodes;
                        if read.line {
                            let len = out.len();
                            self.print(&[&info[..len]])?;
                        }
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
        } else {
            self.info_string(&[b"go error: the engine refused the game; no search started"])?;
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
        };
        if self.offer(&terms, bench)? == Answer::Rejected {
            self.note(&[b"the engine refused the game; its log says why"]);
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
        self.owed = Owed::Search(kind);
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
        let (Some(clocks), Some(held)) = (game.clocks, game.held) else {
            return Ok(false);
        };
        let Some(reply) = game.reply_in(self.positions.current()) else {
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
        self.owed = Owed::Search(Kind::Clocked);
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
            Command::Go(go) => {
                self.stop()?;
                self.go(go)
            }
            Command::Stop => self.stop(),
            Command::GameOver => {
                self.stop()?;
                self.end_game()
            }
            Command::Quit => {
                self.quit = true;
                Ok(())
            }
            Command::Bench(args) => self.bench(args),
            Command::Unknown(text) => self.info_string(&[b"unknown command: ", text]),
            Command::TooLong => self.info_string(&[b"command too long"]),
        }
    }

    fn isready(&mut self) -> Result<()> {
        if self.client.is_none() {
            self.start_client()?;
        }
        self.print(&[b"readyok"])
    }

    /// Start the client and wait for its login.
    fn start_client(&mut self) -> Result<()> {
        let listener = child::listen()?;
        let port = listener.local_addr()?.port();
        let child = child::spawn(&self.settings.engine, port, self.settings.log.as_deref())
            .map_err(|_| Fault::NotStarted("could not be started"))?;
        let exited = match child::exit_fd(&child) {
            Ok(fd) => fd,
            Err(e) => {
                let mut child = child;
                let _ = child.kill();
                let _ = child.wait();
                return Err(e.into());
            }
        };
        self.client = Some(Client {
            child,
            exited,
            gone: false,
        });
        self.listener = Some(listener);
        let started = self.wait_until(true, |b| b.logged_in);
        if !self.logged_in {
            return match started {
                Err(Fault::EngineGone) => Err(Fault::NotStarted("exited without connecting")),
                other => other,
            };
        }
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
            Owed::Held => {
                self.owed = Owed::Nothing;
                let held = self.held;
                self.print(&[b"bestmove ", &held[..self.held_len]])
            }
            // Nothing ends this search but its game.
            Owed::Search(Kind::Infinite) => {
                self.owed = Owed::Nothing;
                self.print(&[b"bestmove resign"])?;
                self.end_game()
            }
            // The search ends by itself, and its move is answered as it comes.
            Owed::Search(_) => self.wait_until(false, |b| b.owed == Owed::Nothing),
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
    /// line.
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
        match config.source {
            bench::Source::Default => {
                sfens.extend(bench::DEFAULT_POSITIONS.iter().map(|s| s.to_vec()));
            }
            bench::Source::DefaultOne(i) => {
                sfens.push(bench::DEFAULT_POSITIONS[i].to_vec());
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
                            let line = line.trim_prefix(b"sfen ");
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
        let mut positions = 0u64;
        // Known while every position's move has carried its count.
        let mut nodes = Some(0u64);
        for sfen in &sfens {
            let fields: Vec<&[u8]> = tokens(sfen).collect();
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
            let agreed = if self.game.is_some() {
                self.resume_bench_game(config.limit)?
            } else {
                self.games += 1;
                self.propose(Kind::Bench, Some(config.limit), None)?
            };
            if !agreed {
                // The engine takes no search limit, or not this one: no
                // position of the run can be searched.
                self.end_game()?;
                return self.info_string(&[
                    b"bench error: the engine refused the game; no search started",
                ]);
            }
            positions += 1;
            start.get_or_insert_with(Instant::now);
            self.last_nodes = None;
            self.begin(Kind::Bench, None)?;
            self.wait_until(false, |b| b.owed == Owed::Nothing)?;
            nodes = nodes.zip(self.last_nodes).map(|(sum, n)| sum + n);
        }
        self.end_game()?;
        let time_ms = start.map_or(0, |t| t.elapsed().as_millis() as u64) + 1;
        let mut bytes = [0u8; 256];
        let mut out = TextWriter::new(&mut bytes);
        out.bytes(b"bench: positions=").u64(positions);
        if let Some(nodes) = nodes {
            out.bytes(b" nodes=").u64(nodes);
        }
        out.bytes(b" time_ms=").u64(time_ms);
        if let Some(nodes) = nodes {
            out.bytes(b" nps=").u64(1000 * nodes / time_ms);
        }
        let len = out.len();
        self.info_string(&[&bytes[..len]])
    }

    // --- The end.

    /// End the client: its game ended, asked to log out and exit, and killed
    /// if it has not within [`EXIT_WAIT`].
    fn shutdown(&mut self) {
        self.shutting_down = true;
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

/// What the comment on a move gave.
struct CommentRead {
    /// An `info` line was written.
    line: bool,
    /// The comment's node count, if it had one.
    nodes: Option<u64>,
}

/// Write the line the comment on the client's move `played` carries, `pos`
/// the position the move was played in.
///
/// A searched move's comment, `'* <score> <variation> nodes=<n> depth=<d>`,
/// gives `info depth <d> nodes <n> score cp <n> pv <played> <variation>`, with
/// `score mate +` / `score mate -` for a mate, and without `depth` or `nodes`
/// when the comment has no such field. A book move's comment, `'book=<name>`,
/// gives `info string book: <name>`. Any other comment gives no line.
///
/// The comment's score is from Black's point of view; USI's is from the side
/// to move. Its variation follows the move in CSA moves, and is read up to the
/// first move that is not one in the position it is played in. A field is a
/// word with an `=` in it, which no CSA move has.
fn write_comment_info(
    out: &mut TextWriter<'_>,
    comment: &[u8],
    played: Move,
    pos: &Position,
) -> CommentRead {
    const NONE: CommentRead = CommentRead {
        line: false,
        nodes: None,
    };
    if let Some(name) = comment.strip_prefix(b"'book=") {
        if name.is_empty() || name.contains(&b' ') {
            return NONE;
        }
        out.bytes(b"info string book: ").bytes(name);
        return CommentRead {
            line: !out.overflowed(),
            nodes: None,
        };
    }
    let Some(body) = comment.strip_prefix(b"'* ") else {
        return NONE;
    };
    let mut fields = tokens(body);
    let Some(black) = fields.next().and_then(atoi_i64) else {
        return NONE;
    };
    let mut nodes = None;
    let mut depth = None;
    for field in tokens(body).skip(1) {
        if let Some(n) = field.strip_prefix(b"nodes=") {
            nodes = atoi_i64(n).and_then(|n| u64::try_from(n).ok());
        } else if let Some(d) = field.strip_prefix(b"depth=") {
            depth = atoi_i64(d);
        }
    }
    let score = match pos.side_to_move() {
        Color::Black => black,
        Color::White => -black,
    };
    out.bytes(b"info ");
    if let Some(depth) = depth {
        out.bytes(b"depth ").i64(depth).byte(b' ');
    }
    if let Some(nodes) = nodes {
        out.bytes(b"nodes ").u64(nodes).byte(b' ');
    }
    out.bytes(b"score ");
    if score >= COMMENT_MATE {
        out.bytes(b"mate +");
    } else if score <= -COMMENT_MATE {
        out.bytes(b"mate -");
    } else {
        out.bytes(b"cp ").i64(score);
    }
    out.bytes(b" pv ");
    write_usi_move(played, out);
    let mut pos = pos.clone();
    let _ = pos.do_move(played);
    for text in fields {
        let Ok(m) = parse_csa_move(text, &pos) else {
            break;
        };
        out.byte(b' ');
        write_usi_move(m, out);
        let _ = pos.do_move(m);
    }
    CommentRead {
        line: !out.overflowed(),
        nodes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `info` line of `comment` on `played` (a CSA move) in `pos`.
    fn info(pos: &Position, played: &[u8], comment: &[u8]) -> Option<String> {
        let m = parse_csa_move(played, pos).unwrap();
        let mut bytes = [0u8; INFO_LINE_BYTES];
        let mut out = TextWriter::new(&mut bytes);
        write_comment_info(&mut out, comment, m, pos)
            .line
            .then(|| String::from_utf8(out.as_bytes().to_vec()).unwrap())
    }

    /// The node count `comment` on `played` in `pos` gives.
    fn nodes(pos: &Position, played: &[u8], comment: &[u8]) -> Option<u64> {
        let m = parse_csa_move(played, pos).unwrap();
        let mut bytes = [0u8; INFO_LINE_BYTES];
        let mut out = TextWriter::new(&mut bytes);
        write_comment_info(&mut out, comment, m, pos).nodes
    }

    #[test]
    fn the_depth_and_nodes_after_the_variation_go_on_the_info_line() {
        let pos = Position::startpos();
        let comment = b"'* 31 -3334FU +2726FU nodes=622041 depth=14";
        assert_eq!(
            info(&pos, b"+7776FU", comment).as_deref(),
            Some("info depth 14 nodes 622041 score cp 31 pv 7g7f 3c3d 2g2f")
        );
        assert_eq!(nodes(&pos, b"+7776FU", comment), Some(622_041));
        // The evaluation alone, then the counts.
        assert_eq!(
            info(&pos, b"+2726FU", b"'* -5 nodes=7 depth=1").as_deref(),
            Some("info depth 1 nodes 7 score cp -5 pv 2g2f")
        );
        assert_eq!(nodes(&pos, b"+7776FU", b"'* 31 -3334FU"), None);
    }

    #[test]
    fn a_book_move_s_comment_names_its_book() {
        let pos = Position::startpos();
        assert_eq!(
            info(&pos, b"+7776FU", b"'book=yorkie").as_deref(),
            Some("info string book: yorkie")
        );
        assert_eq!(
            info(&pos, b"+7776FU", b"'book=ybb").as_deref(),
            Some("info string book: ybb")
        );
        assert_eq!(nodes(&pos, b"+7776FU", b"'book=ybb"), None);
        assert_eq!(info(&pos, b"+7776FU", b"'book="), None);
    }

    #[test]
    fn the_comment_on_a_move_is_its_score_and_variation_in_usi() {
        let pos = Position::startpos();
        assert_eq!(
            info(&pos, b"+7776FU", b"'* 31 -3334FU +2726FU").as_deref(),
            Some("info score cp 31 pv 7g7f 3c3d 2g2f")
        );
        // The evaluation alone.
        assert_eq!(
            info(&pos, b"+2726FU", b"'* -5").as_deref(),
            Some("info score cp -5 pv 2g2f")
        );
        // No comment, or another one.
        assert_eq!(info(&pos, b"+7776FU", b""), None);
        assert_eq!(info(&pos, b"+7776FU", b"'note"), None);
    }

    #[test]
    fn the_score_is_turned_to_the_side_to_move() {
        let mut pos = Position::startpos();
        let first = parse_csa_move(b"+7776FU", &pos).unwrap();
        let _ = pos.do_move(first);
        assert_eq!(
            info(&pos, b"-3334FU", b"'* 120 +2726FU").as_deref(),
            Some("info score cp -120 pv 3c3d 2g2f")
        );
        assert_eq!(
            info(&pos, b"-3334FU", b"'* -100000").as_deref(),
            Some("info score mate + pv 3c3d")
        );
        assert_eq!(
            info(&pos, b"-3334FU", b"'* 100000").as_deref(),
            Some("info score mate - pv 3c3d")
        );
    }

    #[test]
    fn the_variation_stops_at_a_move_the_position_does_not_allow() {
        let pos = Position::startpos();
        assert_eq!(
            info(&pos, b"+7776FU", b"'* 0 -3334FU -2234KA +2726FU").as_deref(),
            Some("info score cp 0 pv 7g7f 3c3d")
        );
    }

    #[test]
    fn the_name_is_the_engines() {
        assert_eq!(ENGINE_NAME, format!("Yorkie {}", env!("CARGO_PKG_VERSION")));
    }
}
