//! The CSA server-protocol client (protocol version 1.2.1): it connects to a
//! game server over plain TCP, logs in, plays the games the server offers and
//! logs out.
//!
//! [`CsaEngine`] drives the [`Engine`] through [`CsaSink`], its
//! [`EngineSink`]. The session's own thread reads the server's lines and
//! answers them; the engine's search thread sends its move itself the moment
//! it has one, so no hand-over sits between a finished search and the wire.
//!
//! The connection is blocking I/O on the session's thread, with a read timeout
//! that wakes it regularly to send the keep-alive and to look at the shutdown
//! flag. No async runtime is involved, and the search path is untouched: the
//! reply is the only thing the search hands this layer.
//!
//! What a game needs from the server is read from it: the clock is the
//! server's, from the time control in the summary and the `,T<n>` on every
//! move it relays, and a move it relays that the client's position does not
//! allow is logged and followed by the server's verdict rather than argued
//! with. A game the engine resigns ends with `%TORYO`, and one it wins by the
//! entering-king declaration ends with `%KACHI`, sent in place of a move when
//! the engine's search finds the declaration available under the rule the
//! build selects (`entering_king_rule`). The server judges the declaration by
//! its own rule; where the summary names that rule (`Declaration`) and it is
//! not the build's, the client says so in the log when the game is offered.
//!
//! A build with `verbose2`, the one whose search reports its score and
//! principal variation, appends them to each move the search chose, as the
//! comment floodgate defines (`+7776FU,'* 30 -3334FU`); the comment module
//! says what is sent in each case. Every other build sends the bare move.
//!
//! A server on the same machine can drive searches through the client rather
//! than play games against it, with two keys of the client's own in the game
//! summary (the summary module names them):
//!
//! - `Yorkie_Search_Limit:nodes <N>` or `Yorkie_Search_Limit:depth <N>`
//!   bounds every search of the game in place of the clock: a search to that
//!   many nodes or to that depth, as a USI host asks for with `go nodes <N>`
//!   or `go depth <N>`. A build without `verbose2` has no limits, and refuses
//!   such a game.
//! - `Yorkie_Search_Report:YES` sends, during each search of the game, every
//!   line the search renders, in USI form — the PV lines, a book hit's lines,
//!   the diagnostic `info string` lines and the statistics line — each the
//!   moment it is rendered, as one line prefixed with `'`,
//!   which no CSA move or command starts with. They are sent while the move
//!   is owed and before it: nothing after the move, nothing once the game is
//!   over. The move itself goes out as in any game, and maps onto USI's
//!   `bestmove` (`%TORYO` its `resign`, `%KACHI` its `win`); the reply the
//!   engine expects after it is the second move of the last PV line. A build
//!   without `verbose1` renders nothing to report, and refuses such a game.
//!
//! Neither key changes anything else. A game's position comes with its moves,
//! so repetitions are judged over the history as after a USI `position …
//! moves …`; every new game empties the transposition table and the histories
//! through the same reset as a USI `usinewgame`; a game given back after a
//! lost connection keeps them.
//!
//! The move limit is compiled in (`max_moves_to_draw`) and the engine cannot
//! take the server's at run time. A game whose `Max_Moves` is the build's is
//! played as is. One whose limit is shorter is played too, with a note in the
//! log: the server ends it as a draw before the engine's limit, which costs the
//! engine nothing it could lose. One whose limit is longer, or that has none
//! where the build has one, is refused with `REJECT`: past its own limit the
//! engine scores every position a draw, and could lose the game unawares.
//!
//! A lost connection is logged in again. The loss is a read that returns end
//! of file or an error, a write that fails, or a server silent for longer than
//! 60 seconds. The client reconnects at once, then at growing intervals
//! up to 4 seconds, for as long as a game is in progress or no
//! `SIGTERM` has asked it to stop. Before it reconnects, it stops a running
//! search and drops whatever reply the search still gives: no move is owed
//! across the gap. The transposition table and the histories are kept. After
//! the new `LOGIN`, a summary with the interrupted game's `Game_ID` resumes
//! that game from the position and the clocks the summary states, and the
//! engine moves again only if that position leaves it to move. A summary of
//! another game is played as that game. With no offer within 30 seconds,
//! the interrupted game is taken as over.
//!
//! `shogi-server` itself never offers a game back. It ends the game of a player
//! whose connection closes: at once, as a resignation, when that player is to
//! move, and at the opponent's next move otherwise. It refuses (`LOGIN:incorrect`)
//! a second login under a name it still counts as playing. That is why a refused
//! re-login is tried again rather than taken as final, and why the client waits
//! for an offer for those 30 seconds only.
//!
//! Two commands of the operator's own can be run at fixed points of the
//! session, each named by a setting that is empty by default: the startup
//! command once, after the engine is ready and before the first connection,
//! and the after-game command each time a game is over — its result received
//! and handled, or an interrupted game taken as over — before anything else is
//! read from the server and before any later connection. Neither runs while a
//! game's clock runs. The session's thread waits for the command, for at most
//! 20 seconds, and kills it when that runs out; its exit status and what
//! it wrote go to the log. A command that fails, is killed or cannot be
//! started costs the session nothing: the client goes on as it would have.
//!
//! What follows a game is chosen when the client is built (`csa_after_game`).
//! A `"reconnect"` build plays game after game in one process, as described
//! above. An `"exit"` build plays one: once a game is over and the after-game
//! command has run, it logs out and the session ends with status 0, whatever
//! the game's result; a connection the server closes after the game ends it
//! the same way. A connection lost before any game has started is made again
//! in either build, and an interrupted game is waited for and resumed in
//! either build too, as above. The choice is a `cfg` of the build
//! (`csa_exit_after_game`): neither build carries the other's code.

mod clock;
mod command;
#[cfg(feature = "verbose2")]
mod comment;
mod session;
mod summary;
mod wire;

use std::ffi::{OsStr, OsString};
use std::io::{self, Read};
use std::net::{TcpStream, ToSocketAddrs as _};
use std::os::unix::ffi::{OsStrExt as _, OsStringExt as _};
use std::os::unix::process::ExitStatusExt as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[cfg(feature = "verbose3")]
use yorkie_search::causes::ReplyMarks;
#[cfg(feature = "verbose1")]
use yorkie_search::csa_log::LOG_LINE_BYTES;
use yorkie_search::{BookHit, EnteringKingRule};
#[cfg(feature = "verbose2")]
use yorkie_search::{INFO_BYTES, PvInfo, PvSink, write_pv_info};
use yorkie_state::text::atoi_u16;
use yorkie_state::{Color, TextWriter};
#[cfg(feature = "verbose1")]
use yorkie_storage::clear_alloc_count;

use crate::ENGINE_NAME;
#[cfg(feature = "verbose2")]
use crate::book_info;
use crate::engine::{
    Engine, EngineSink, GoOutcome, NOTICE_BYTES, PositionSfen, ReadyOutcome, Reply,
};
use session::{BuildRules, EndReason, LimitCheck, Phase, Resumption, RuleCheck, Session, Step};
#[cfg(feature = "verbose2")]
use summary::SearchLimit;
use summary::SideTime;

use wire::{LOG, MAX_CREDENTIAL_BYTES, WIRE, send_reply, write_io_error};

/// The environment variables the connection settings are read from.
pub const HOST_VAR: &str = "YORKIE_CSA_HOST";
pub const PORT_VAR: &str = "YORKIE_CSA_PORT";
pub const ID_VAR: &str = "YORKIE_CSA_ID";
pub const PASSWORD_VAR: &str = "YORKIE_CSA_PASSWORD";
/// The file the log is appended to; standard error when unset.
pub const LOG_VAR: &str = "YORKIE_CSA_LOG";
/// A command run once at start-up, before the first connection; none when
/// unset or empty.
pub const STARTUP_COMMAND_VAR: &str = "YORKIE_CSA_STARTUP_COMMAND";
/// A command run after each game; none when unset or empty.
pub const AFTER_GAME_COMMAND_VAR: &str = "YORKIE_CSA_AFTER_GAME_COMMAND";

/// What the client does after a game, as its usage text says it: the one
/// sentence this build carries.
#[cfg(not(csa_exit_after_game))]
pub const AFTER_GAME_USAGE: &[u8] = b"\
After a game the client waits for the next one, connecting again when the
server closes the connection, until the server or a SIGTERM ends the session.
";
/// What the client does after a game, as its usage text says it: the one
/// sentence this build carries.
#[cfg(csa_exit_after_game)]
pub const AFTER_GAME_USAGE: &[u8] = b"\
After one game the client logs out and exits with status 0, whatever the
result. It connects again only when a connection is lost before a game has
started, or during the game.
";

// The `cfg` is set from the constant, and the two never disagree.
#[cfg(not(csa_exit_after_game))]
const _: () = assert!(matches!(
    crate::config::CSA_AFTER_GAME.as_bytes(),
    b"reconnect"
));
#[cfg(csa_exit_after_game)]
const _: () = assert!(matches!(crate::config::CSA_AFTER_GAME.as_bytes(), b"exit"));

/// How long the startup and after-game commands may run before they are
/// killed. The after-game command runs while the client is still connected,
/// its session's thread waiting for it and reading nothing, so its run counts
/// towards [`SILENCE_LIMIT`]. Within [`KEEP_ALIVE_IDLE`], the keep-alive sent
/// once the command is over still has its answer back in time. A command that
/// takes one measurement over the network and exits needs a few seconds of
/// it; the rest is room for a slow answer.
const COMMAND_LIMIT: Duration = Duration::from_secs(20);

/// How long the client stays silent before it sends a bare line feed. The
/// protocol forbids sending them more often than every 30 seconds.
const KEEP_ALIVE_IDLE: Duration = Duration::from_secs(40);

/// How long the server may stay silent before the connection is taken as lost.
/// `shogi-server` answers every blank line at once with one of its own, in a
/// game and out of one, and the client sends one after [`KEEP_ALIVE_IDLE`]
/// without sending anything. So a live server is heard from at least that often.
/// The rest of the limit is the time its answer may take.
const SILENCE_LIMIT: Duration = Duration::from_secs(60);

/// How long a connection attempt may take.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);

/// The first wait between reconnection attempts after the immediate one. Each
/// wait doubles it, up to [`BACKOFF_CEILING`].
const BACKOFF_FIRST: Duration = Duration::from_millis(250);

/// The longest wait between reconnection attempts.
const BACKOFF_CEILING: Duration = Duration::from_secs(4);

/// How long, after logging in again, the client waits for the server to offer
/// the interrupted game back before it takes that game as over.
const RESUME_WAIT: Duration = Duration::from_secs(30);

/// How often a blocked read gives the session's thread back, to send the
/// keep-alive and to look at the shutdown flag.
const READ_TIMEOUT: Duration = Duration::from_millis(500);

/// How long the client waits for the answer to its `LOGOUT` before it closes
/// the connection anyway.
const LOGOUT_WAIT: Duration = Duration::from_secs(10);

/// Room for one received line. Every line the protocol defines is far shorter;
/// a longer one is logged as such and skipped.
const LINE_BYTES: usize = 4096;

/// What the connection settings lack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsError {
    /// The variable is not set, or is empty.
    Missing(&'static str),
    /// The variable's value is not one the setting takes.
    Invalid(&'static str),
}

impl SettingsError {
    /// This error's message.
    pub fn write_message(&self, out: &mut TextWriter<'_>) {
        match self {
            Self::Missing(var) => {
                out.bytes(var.as_bytes()).bytes(b" is not set");
            }
            Self::Invalid(var) => {
                out.bytes(var.as_bytes()).bytes(b" is not valid");
            }
        }
    }
}

/// Where to connect and who to log in as, read at start-up from the
/// environment.
///
/// The password is held in memory for as long as the client runs, since every
/// reconnection logs in with it again, and is overwritten when the settings are
/// dropped. It is never logged. The variable itself is removed from the
/// process environment as it is read, so no child process and no later reader
/// of the environment table sees it; the copy the kernel placed in the
/// process's initial stack at `exec` is outside this program's reach.
pub struct CsaSettings {
    host: OsString,
    port: u16,
    id: Vec<u8>,
    password: Vec<u8>,
    log: Option<PathBuf>,
    startup_command: Option<OsString>,
    after_game_command: Option<OsString>,
}

impl CsaSettings {
    /// Read the settings from [`HOST_VAR`], [`PORT_VAR`], [`ID_VAR`],
    /// [`PASSWORD_VAR`] and, optionally, [`LOG_VAR`],
    /// [`STARTUP_COMMAND_VAR`] and [`AFTER_GAME_COMMAND_VAR`].
    ///
    /// # Safety
    ///
    /// Removes [`PASSWORD_VAR`] from the environment, so no other thread may
    /// be reading or writing the environment while this runs: call it at the
    /// start of `main`, before any thread is started.
    pub unsafe fn from_env() -> Result<Self, SettingsError> {
        let var = |name: &'static str| match std::env::var_os(name) {
            Some(v) if !v.is_empty() => Ok(v),
            _ => Err(SettingsError::Missing(name)),
        };
        let host = var(HOST_VAR)?;
        let port = var(PORT_VAR)?;
        let id = var(ID_VAR)?;
        let password = var(PASSWORD_VAR)?;
        // SAFETY: the caller guarantees no other thread touches the
        // environment.
        unsafe { std::env::remove_var(PASSWORD_VAR) };
        let port = atoi_u16(port.as_bytes())
            .filter(|&p| p != 0)
            .ok_or(SettingsError::Invalid(PORT_VAR))?;
        if host.to_str().is_none() {
            return Err(SettingsError::Invalid(HOST_VAR));
        }
        Ok(Self {
            host,
            port,
            id: credential(id, ID_VAR)?,
            password: credential(password, PASSWORD_VAR)?,
            log: std::env::var_os(LOG_VAR)
                .filter(|v| !v.is_empty())
                .map(PathBuf::from),
            startup_command: std::env::var_os(STARTUP_COMMAND_VAR).filter(|v| !v.is_empty()),
            after_game_command: std::env::var_os(AFTER_GAME_COMMAND_VAR).filter(|v| !v.is_empty()),
        })
    }
}

/// A login name or password as the `LOGIN` line carries it: printable ASCII
/// with no space, at most [`MAX_CREDENTIAL_BYTES`] long. Anything else in it —
/// the comma of a `<game name>,<password>` password among it — is sent as it
/// is.
fn credential(v: OsString, name: &'static str) -> Result<Vec<u8>, SettingsError> {
    let bytes = v.into_vec();
    let fits = bytes.len() <= MAX_CREDENTIAL_BYTES;
    if fits && bytes.iter().all(|&b| b.is_ascii_graphic()) {
        Ok(bytes)
    } else {
        Err(SettingsError::Invalid(name))
    }
}

impl Drop for CsaSettings {
    fn drop(&mut self) {
        self.password.fill(0);
        std::hint::black_box(&self.password);
    }
}

/// The wait before reconnection attempt `attempt`, counted from 0: none for
/// the first, then [`BACKOFF_FIRST`] doubling to [`BACKOFF_CEILING`].
fn backoff(attempt: u32) -> Duration {
    match attempt {
        0 => Duration::ZERO,
        n => BACKOFF_FIRST
            .saturating_mul(1 << (n - 1).min(16))
            .min(BACKOFF_CEILING),
    }
}

/// Raised by the `SIGTERM` handler; read by the session between lines.
static TERM_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn on_sigterm(_: libc::c_int) {
    TERM_REQUESTED.store(true, Ordering::Relaxed);
}

/// Catch `SIGTERM` into [`TERM_REQUESTED`] instead of dying on it. Until the
/// handler is installed a `SIGTERM` ends the process, so the flag starts the
/// session lowered: a raised one is left from an earlier session of this
/// process.
fn install_sigterm_handler() -> io::Result<()> {
    TERM_REQUESTED.store(false, Ordering::Relaxed);
    // SAFETY: the handler only stores to an atomic, which is
    // async-signal-safe; the struct is fully initialised before the call.
    let rc = unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = on_sigterm as extern "C" fn(libc::c_int) as libc::sighandler_t;
        libc::sigemptyset(&mut action.sa_mask);
        action.sa_flags = libc::SA_RESTART;
        libc::sigaction(libc::SIGTERM, &action, std::ptr::null_mut())
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Where the engine's output goes in this client: its move to the server
/// through the client's connection (`WIRE`), and everything else to its log
/// (`LOG`) — and, in a game whose summary asks for its search to be reported,
/// to the server as well, as report lines. Zero-sized, so a clone is nothing at
/// all.
///
/// In such a game the server is sent, during each search, every line the
/// search renders, in USI form: the PV lines as the main worker produces them,
/// the final PV block, a book hit's lines, the diagnostic `info string` lines
/// and the statistics line. Each goes out the moment it is rendered, and all
/// of them before the move.
#[derive(Clone, Copy)]
pub struct CsaSink;

impl CsaSink {
    /// The per-reply statistics line, rendered into `bytes`; its length.
    #[cfg(feature = "verbose1")]
    fn stats(
        &self,
        bytes: &mut [u8; LOG_LINE_BYTES],
        #[cfg(feature = "verbose3")] marks: ReplyMarks,
    ) -> usize {
        let mut cursor = io::Cursor::new(&mut bytes[..]);
        crate::stats::emit_stats(
            &mut cursor,
            #[cfg(feature = "verbose3")]
            marks,
        );
        cursor.position() as usize
    }

    /// Send `reply`, with the statistics line of the search it ends: in a
    /// game that reports its searches, the line goes to the server before the
    /// move, where a USI host reads it before `bestmove`; otherwise the move
    /// goes out first, and the line only to the log.
    fn answer(&self, reply: Reply, #[cfg(feature = "verbose3")] marks: ReplyMarks) {
        #[cfg(feature = "verbose1")]
        let mut bytes = [0u8; LOG_LINE_BYTES];
        #[cfg(feature = "verbose1")]
        if WIRE.reporting() {
            let len = self.stats(
                &mut bytes,
                #[cfg(feature = "verbose3")]
                marks,
            );
            WIRE.report(&bytes[..len]);
            send_reply(reply);
            LOG.notes(&bytes[..len]);
            return;
        }
        // The move goes out first; what the log says about it can wait.
        send_reply(reply);
        #[cfg(feature = "verbose1")]
        {
            let len = self.stats(
                &mut bytes,
                #[cfg(feature = "verbose3")]
                marks,
            );
            LOG.notes(&bytes[..len]);
        }
    }

    /// One PV line of the final block, to the server if the game reports its
    /// searches, and to the log; the first line is also what the comment on
    /// the move is composed from. The lines the main worker writes while it
    /// searches take the same way through the search's [`PvSink`].
    #[cfg(feature = "verbose2")]
    fn log_pv(&self, info: &PvInfo) {
        if info.multipv == 1 {
            wire::report_line(info.score, &info.pv);
        }
        let mut bytes = [0u8; INFO_BYTES + 64];
        let mut cursor = io::Cursor::new(&mut bytes[..]);
        let _ = write_pv_info(&mut cursor, info);
        let len = cursor.position() as usize;
        WIRE.report(&bytes[..len]);
        LOG.notes(&bytes[..len]);
    }
}

impl EngineSink for CsaSink {
    fn notice(&self, msg: &[u8]) -> io::Result<()> {
        LOG.note(&[b"info string ", msg]);
        Ok(())
    }

    #[cfg(feature = "verbose1")]
    fn diagnostic(&self, msg: &[u8]) {
        WIRE.report_parts(&[b"info string ", msg]);
        LOG.note(&[b"info string ", msg]);
    }

    fn reply(&self, reply: Reply, #[cfg(feature = "verbose3")] marks: ReplyMarks) {
        self.answer(
            reply,
            #[cfg(feature = "verbose3")]
            marks,
        );
    }

    /// A book hit's candidate lines are reported to a server that asks for
    /// the search; this client's log records the move it chose, which is the
    /// reply.
    #[cfg(feature = "verbose2")]
    fn book_candidates(&self, hit: &BookHit, hashfull: u32, time_ms: u64) {
        if !WIRE.reporting() {
            return;
        }
        let mut bytes = [0u8; INFO_BYTES];
        for line in &hit.info_lines {
            let mut body = TextWriter::new(&mut bytes);
            book_info::write_candidate(&mut body, line, hashfull, time_ms);
            WIRE.report_parts(&[b"info ", body.as_bytes()]);
        }
    }

    fn book_reply(
        &self,
        hit: &BookHit,
        #[cfg(feature = "verbose2")] hashfull: u32,
        #[cfg(feature = "verbose2")] time_ms: u64,
    ) {
        #[cfg(feature = "verbose2")]
        wire::forget_line();
        #[cfg(feature = "verbose2")]
        if WIRE.reporting() {
            let mut bytes = [0u8; INFO_BYTES];
            let mut body = TextWriter::new(&mut bytes);
            book_info::write_played(&mut body, hit, hashfull, time_ms);
            WIRE.report_parts(&[b"info ", body.as_bytes()]);
        }
        self.answer(
            Reply::BestMove { mv: hit.best },
            #[cfg(feature = "verbose3")]
            ReplyMarks::NONE,
        );
    }

    #[cfg(feature = "verbose2")]
    fn pv_block(&self, infos: &[PvInfo]) {
        for info in infos {
            self.log_pv(info);
        }
    }

    /// The main worker logs its PV lines while it searches, sends them to a
    /// server that asks for them, and keeps the last first line, which
    /// [`Self::searched`] hands on to the comment.
    #[cfg(feature = "verbose2")]
    fn pv_sink(&self) -> PvSink {
        PvSink::default()
    }

    #[cfg(feature = "verbose2")]
    fn searched(&self, sink: PvSink) {
        if let Some((score, pv)) = sink.first_line() {
            wire::report_line(score, pv);
        }
    }

    /// Sent to a server that asks for the search, before the statistics line;
    /// the log has the statistics line alone.
    #[cfg(all(feature = "dupstats", feature = "verbose3"))]
    fn breakdown(&self, results: &[yorkie_search::WorkerResult]) {
        if WIRE.reporting() {
            crate::stats::breakdown(results, |line| WIRE.report(line));
        }
    }
}

/// What one read of the connection produced.
enum Received {
    /// A line of that many bytes, read at that instant.
    Line(usize, Instant),
    /// A line too long to hold, skipped to its end.
    TooLong,
    /// Nothing arrived before the read timed out.
    Idle,
    /// The server closed the connection.
    Closed,
}

/// The receiving half: lines out of the byte stream, each stamped with the
/// moment the read that completed it returned.
struct LineReader<R> {
    inner: R,
    buf: Vec<u8>,
    start: usize,
    end: usize,
    /// Inside a line too long to hold, dropping bytes until its end.
    skipping: bool,
    stamp: Instant,
}

impl<R: Read> LineReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            buf: vec![0; 4 * LINE_BYTES],
            start: 0,
            end: 0,
            skipping: false,
            stamp: Instant::now(),
        }
    }

    /// The next line into `line`, without its `\n` or `\r\n`.
    fn next(&mut self, line: &mut [u8; LINE_BYTES]) -> io::Result<Received> {
        loop {
            if let Some(i) = self.buf[self.start..self.end]
                .iter()
                .position(|&b| b == b'\n')
            {
                let from = self.start;
                let mut to = from + i;
                self.start = to + 1;
                if std::mem::take(&mut self.skipping) {
                    return Ok(Received::TooLong);
                }
                if to > from && self.buf[to - 1] == b'\r' {
                    to -= 1;
                }
                let len = to - from;
                if len > LINE_BYTES {
                    return Ok(Received::TooLong);
                }
                line[..len].copy_from_slice(&self.buf[from..to]);
                return Ok(Received::Line(len, self.stamp));
            }
            if self.start > 0 {
                self.buf.copy_within(self.start..self.end, 0);
                self.end -= self.start;
                self.start = 0;
            }
            if self.end == self.buf.len() {
                self.skipping = true;
                self.end = 0;
            }
            match self.inner.read(&mut self.buf[self.end..]) {
                Ok(0) => return Ok(Received::Closed),
                Ok(n) => {
                    self.end += n;
                    self.stamp = Instant::now();
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock
                            | io::ErrorKind::TimedOut
                            | io::ErrorKind::Interrupted
                    ) =>
                {
                    return Ok(Received::Idle);
                }
                Err(e) => return Err(e),
            }
        }
    }
}

/// The CSA client: the connection, the protocol state and the engine they
/// drive.
pub struct CsaEngine {
    settings: CsaSettings,
    engine: Engine<CsaSink>,
    session: Session,
    /// Connection attempts since the client was last logged in, which the
    /// wait before the next one grows with.
    attempts: u32,
    /// The client has been logged in before on an earlier connection.
    relogin: bool,
    /// A game is over and its after-game command has run: the session ends.
    #[cfg(csa_exit_after_game)]
    played: bool,
}

/// How serving one connection ended.
enum Served {
    /// The session is over: logged out, or ended by the server.
    Done,
    /// The connection was lost, and is to be made again.
    Lost,
}

impl Drop for CsaEngine {
    /// The session is over, however it ended. The search is stopped and joined
    /// first, so nothing replies through the wire once the client is gone, and
    /// then the connection is taken off the wire and closed; the wire itself is
    /// static and outlives the client, with nothing attached.
    fn drop(&mut self) {
        WIRE.disarm();
        self.engine.stop();
        self.engine.finish_search_join();
        if let Some(stream) = WIRE.detach() {
            let _ = stream.shutdown(std::net::Shutdown::Both);
        }
    }
}

impl CsaEngine {
    /// The process's client for `settings`, its engine built but not yet
    /// initialised. Fails only when the log file cannot be opened.
    ///
    /// A process builds one client: the client's connection and log are the
    /// process's (`WIRE` and `LOG`), and the log is handed its file here, before the
    /// engine starts a thread that could log.
    pub fn new(settings: CsaSettings) -> io::Result<Self> {
        Self::build(settings, Engine::new)
    }

    /// A client whose book PRNG stream is seeded with `book_seed`. [`Self::new`]
    /// draws one from process entropy instead; tests inject a fixed seed for
    /// deterministic book selection.
    pub fn with_book_seed(settings: CsaSettings, book_seed: u64) -> io::Result<Self> {
        Self::build(settings, |sink| Engine::with_book_seed(sink, book_seed))
    }

    /// The shared half of the two constructors.
    fn build(
        settings: CsaSettings,
        engine: impl FnOnce(CsaSink) -> Engine<CsaSink>,
    ) -> io::Result<Self> {
        if let Some(path) = &settings.log {
            LOG.to_file(
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)?,
            );
        }
        let engine = engine(CsaSink);
        Ok(Self {
            settings,
            engine,
            session: Session::new(BuildRules::COMPILED),
            attempts: 0,
            relogin: false,
            #[cfg(csa_exit_after_game)]
            played: false,
        })
    }

    /// Override the directory a relative `eval_dir` resolves against — see
    /// [`Engine::set_eval_root`].
    pub fn with_eval_root(mut self, root: PathBuf) -> Self {
        self.engine.set_eval_root(root);
        self
    }

    /// Override the yorkie book list — see [`Engine::set_yorkie_books`].
    pub fn with_yorkie_books(mut self, books: Vec<(PathBuf, u32)>) -> Self {
        self.engine.set_yorkie_books(books);
        self
    }

    /// Read the `.ybb` book at `path` instead of the configured one — see
    /// [`Engine::set_book_file`].
    pub fn with_book_file(mut self, path: PathBuf) -> Self {
        self.engine.set_book_file(path);
        self
    }

    /// Override how many leading moves of a game's position the yorkie book's
    /// game path leaves out — see [`Engine::set_yorkie_book_path_skip_moves`].
    pub fn with_yorkie_book_path_skip_moves(mut self, moves: usize) -> Self {
        self.engine.set_yorkie_book_path_skip_moves(moves);
        self
    }

    /// Override the sysfs root the readiness layout check reads — see
    /// [`Engine::set_sysfs_root`].
    pub fn with_sysfs_root(mut self, root: PathBuf) -> Self {
        self.engine.set_sysfs_root(root);
        self
    }

    /// Override the CPU set the readiness layout check takes for this
    /// process's startup affinity — see [`Engine::set_startup_affinity`].
    pub fn with_startup_affinity(mut self, cpus: std::collections::BTreeSet<usize>) -> Self {
        self.engine.set_startup_affinity(cpus);
        self
    }

    /// Initialise the engine, connect, log in and play until the server or a
    /// `SIGTERM` ends the session — or, in a `csa_after_game = "exit"` build,
    /// until one game is over.
    ///
    /// A `SIGTERM` between games logs out and returns. During a game — or once
    /// a game has been agreed to — the game is played to its end first, and
    /// the client logs out as soon as it is over. An `"exit"` build logs out
    /// the same way once a game is over and its after-game command has run,
    /// and returns without logging out when the connection is lost then.
    ///
    /// The first connection failing, or the first `LOGIN` refused, ends the
    /// session with an error. A connection lost after that is made again, for
    /// as long as a game is in progress or no `SIGTERM` has come; one lost with
    /// no game in progress after a `SIGTERM` ends the session.
    pub fn run(mut self) -> io::Result<()> {
        install_sigterm_handler()?;
        // This thread reads the server; it runs where the host keeps its
        // non-search work.
        self.engine.pin_to_shared_cpu();
        LOG.note(&[b"starting ", ENGINE_NAME]);
        self.ready()?;
        if let Some(command) = &self.settings.startup_command {
            run_command(b"startup command", command);
        }
        let mut stream = self.connect()?;
        loop {
            if let Served::Done = self.serve(stream)? {
                self.engine.finish_search_join();
                return Ok(());
            }
            self.drop_connection();
            if self.session.phase() == Phase::LoggingOut {
                LOG.note(&[b"connection closed while logging out"]);
                return Ok(());
            }
            #[cfg(csa_exit_after_game)]
            if self.played && !self.session.game_in_progress() {
                LOG.note(&[b"the game is over and this build plays one game: not reconnecting"]);
                return Ok(());
            }
            match self.reconnect() {
                Some(s) => stream = s,
                None => return Ok(()),
            }
        }
    }

    /// Log in on `stream` and play over it until the session is over or the
    /// connection is lost.
    fn serve(&mut self, stream: TcpStream) -> io::Result<Served> {
        let mut reader = LineReader::new(stream.try_clone()?);
        WIRE.attach(stream);
        let login = WIRE.send_login(&self.settings.id, &self.settings.password);
        if let Err(e) = login {
            write_io_error(b"sending LOGIN failed", &e);
            return self.lost_or(e);
        }

        let mut line = [0u8; LINE_BYTES];
        let mut logout_deadline = None;
        let mut resume_deadline: Option<Instant> = None;
        let mut last_received = Instant::now();
        loop {
            if logout_deadline.is_none()
                && matches!(self.session.phase(), Phase::LoggingIn | Phase::Waiting)
                && !self.session.game_in_progress()
                && let Some(why) = leaving(
                    #[cfg(csa_exit_after_game)]
                    self.played,
                )
            {
                LOG.note(&[why]);
                self.session.logging_out();
                if let Err(e) = WIRE.send(b"LOGOUT") {
                    return self.lost_or(e);
                }
                logout_deadline = Some(Instant::now() + LOGOUT_WAIT);
            }
            if logout_deadline.is_some_and(|d| Instant::now() >= d) {
                LOG.note(&[b"no answer to LOGOUT; closing"]);
                return Ok(Served::Done);
            }
            self.watch_resumption(&mut resume_deadline);
            if WIRE.is_broken() {
                LOG.note(&[b"a write to the server failed"]);
                return Ok(Served::Lost);
            }
            match reader.next(&mut line) {
                Ok(Received::Line(len, at)) => {
                    last_received = at;
                    let text = &line[..len];
                    LOG.line(b'<', &[text]);
                    let step = self.session.on_line(text);
                    match self.act(step, at) {
                        Ok(Some(served)) => return Ok(served),
                        Ok(None) => {}
                        Err(e) => return self.lost_or(e),
                    }
                }
                Ok(Received::TooLong) => {
                    last_received = Instant::now();
                    LOG.note(&[b"received a line too long to read"]);
                }
                Ok(Received::Idle) => {}
                Ok(Received::Closed) => {
                    LOG.note(&[b"the server closed the connection"]);
                    return Ok(Served::Lost);
                }
                Err(e) => {
                    write_io_error(b"reading from the server failed", &e);
                    return Ok(Served::Lost);
                }
            }
            if last_received.elapsed() > SILENCE_LIMIT {
                LOG.note(&[b"nothing from the server for too long; the connection is lost"]);
                return Ok(Served::Lost);
            }
            // A blank line before the login is answered would be read as a
            // malformed `LOGIN`.
            if self.session.phase() != Phase::LoggingIn
                && let Err(e) = WIRE.keep_alive(KEEP_ALIVE_IDLE)
            {
                write_io_error(b"keep-alive failed", &e);
                return Ok(Served::Lost);
            }
        }
    }

    /// An error while serving a connection: the connection lost, if a write
    /// to it failed; the error itself otherwise.
    fn lost_or(&self, e: io::Error) -> io::Result<Served> {
        if WIRE.is_broken() {
            Ok(Served::Lost)
        } else {
            Err(e)
        }
    }

    /// Start the wait for the interrupted game to be offered back once the
    /// login is answered, and give the game up when the wait runs out.
    fn watch_resumption(&mut self, deadline: &mut Option<Instant>) {
        let waiting =
            self.session.phase() == Phase::Waiting && self.session.interrupted().is_some();
        match *deadline {
            _ if !waiting => *deadline = None,
            None => *deadline = Some(Instant::now() + RESUME_WAIT),
            Some(d) if Instant::now() >= d => {
                self.log_interrupted(b"the server has not offered ", b" back; taking it as over");
                self.session.abandon_interrupted();
                *deadline = None;
                self.after_game();
            }
            Some(_) => {}
        }
    }

    /// A game is over: run the after-game command, if there is one. In an
    /// `"exit"` build the session ends after it.
    fn after_game(&mut self) {
        if let Some(command) = &self.settings.after_game_command {
            run_command(b"after-game command", command);
        }
        #[cfg(csa_exit_after_game)]
        {
            self.played = true;
        }
    }

    /// The connection is lost: stop the search, close the connection and
    /// keep the game it interrupted.
    fn drop_connection(&mut self) {
        WIRE.disarm();
        self.engine.stop();
        self.engine.finish_search_join();
        if let Some(stream) = WIRE.detach() {
            let _ = stream.shutdown(std::net::Shutdown::Both);
        }
        self.session.connection_lost();
        if self.session.interrupted().is_some() {
            self.log_interrupted(b"connection lost during ", b"");
        } else {
            LOG.note(&[b"connection lost with no game in progress"]);
        }
    }

    /// Connect again, after the wait the attempts so far call for, until a
    /// connection is made. `None` when a `SIGTERM` has asked the client to
    /// stop and no game is in progress.
    fn reconnect(&mut self) -> Option<TcpStream> {
        loop {
            let wait = backoff(self.attempts);
            let until = Instant::now() + wait;
            loop {
                if TERM_REQUESTED.load(Ordering::Relaxed) && !self.session.game_in_progress() {
                    LOG.note(&[b"SIGTERM with no game in progress: not reconnecting"]);
                    return None;
                }
                let left = until.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break;
                }
                std::thread::sleep(left.min(Duration::from_millis(100)));
            }
            self.attempts = self.attempts.saturating_add(1);
            let mut bytes = [0u8; 128];
            let mut out = TextWriter::new(&mut bytes);
            out.bytes(b"reconnecting: attempt ")
                .u64(u64::from(self.attempts))
                .bytes(b", after waiting ")
                .u64(wait.as_millis() as u64)
                .bytes(b" ms");
            LOG.note(&[out.as_bytes()]);
            if let Ok(stream) = self.connect() {
                self.relogin = true;
                return Some(stream);
            }
        }
    }

    /// A note about the interrupted game: `before`, its id and the move it
    /// stood at, `after`.
    fn log_interrupted(&self, before: &[u8], after: &[u8]) {
        let Some(game) = self.session.interrupted() else {
            return;
        };
        let mut bytes = [0u8; 512];
        let mut out = TextWriter::new(&mut bytes);
        out.bytes(before)
            .bytes(b"game ")
            .bytes(&game.summary.game_id)
            .bytes(b" after move ")
            .u64(game.ply() as u64)
            .bytes(after);
        LOG.note(&[out.as_bytes()]);
    }

    /// The heavy initialisation, before the client logs in, so that the engine
    /// is ready the moment a game is offered.
    fn ready(&mut self) -> io::Result<()> {
        let mut bytes = [0u8; NOTICE_BYTES];
        let mut out = TextWriter::new(&mut bytes);
        match self.engine.ready()? {
            ReadyOutcome::Ready => {
                // What initialisation allocated belongs to no reply.
                #[cfg(feature = "verbose1")]
                {
                    clear_alloc_count();
                    crate::stats::clear_search_counts();
                }
                LOG.note(&[b"engine ready"]);
                return Ok(());
            }
            ReadyOutcome::LoadFailed(reason) => {
                out.bytes(b"eval load failed: ");
                reason.write_message(&mut out);
            }
            ReadyOutcome::LayoutMismatch(reason) => {
                out.bytes(b"NUMA layout mismatch: ");
                reason.write_message(&mut out);
            }
            ReadyOutcome::YorkieBookFailed(name, reason) => {
                out.bytes(b"yorkie book load failed : ")
                    .path(&name)
                    .bytes(b", ");
                reason.write_message(|fragment| {
                    out.bytes(fragment);
                });
            }
        }
        LOG.note(&[out.as_bytes()]);
        Err(io::Error::other("the engine could not be made ready"))
    }

    /// Open the connection: plain TCP, `TCP_NODELAY` so a move goes out the
    /// moment it is written, and a read timeout so the session's thread wakes
    /// up regularly. Each address the host resolves to is tried in turn, for
    /// at most [`CONNECT_TIMEOUT`] each. The address is not logged.
    fn connect(&self) -> io::Result<TcpStream> {
        LOG.note(&[b"connecting to the server"]);
        let host = OsStr::to_str(&self.settings.host).unwrap_or_default();
        let stream = Self::open(host, self.settings.port).inspect_err(|e| {
            write_io_error(b"connecting failed", e);
        })?;
        LOG.note(&[b"connected"]);
        Ok(stream)
    }

    fn open(host: &str, port: u16) -> io::Result<TcpStream> {
        let mut last = io::Error::from(io::ErrorKind::NotFound);
        for addr in (host, port).to_socket_addrs()? {
            match TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT) {
                Ok(stream) => {
                    stream.set_nodelay(true)?;
                    stream.set_read_timeout(Some(READ_TIMEOUT))?;
                    return Ok(stream);
                }
                Err(e) => last = e,
            }
        }
        Err(last)
    }

    /// Do what `step` asks. Returns how serving the connection ended, if it
    /// did.
    fn act(&mut self, step: Step<'_>, at: Instant) -> io::Result<Option<Served>> {
        match step {
            Step::Nothing => {}
            Step::LoginOk => {
                self.attempts = 0;
                if self.relogin {
                    LOG.note(&[b"logged in again"]);
                    self.log_interrupted(b"waiting for the server to offer ", b" back");
                } else {
                    LOG.note(&[b"logged in"]);
                }
            }
            Step::LoginRefused if self.relogin => {
                // `shogi-server` refuses a name it still counts as playing,
                // until it has noticed the old connection is gone.
                LOG.note(&[b"login refused; the server may still hold the lost connection"]);
                return Ok(Some(Served::Lost));
            }
            Step::LoginRefused => {
                LOG.note(&[b"login refused"]);
                return Err(io::Error::from(io::ErrorKind::PermissionDenied));
            }
            Step::LoggedOut => {
                LOG.note(&[b"logged out"]);
                return Ok(Some(Served::Done));
            }
            Step::Offered { limit, rule } => {
                self.log_offer();
                self.log_limit(limit);
                self.log_rule(rule);
                // A game given back keeps what the engine learned in it.
                if self.log_resumption() != Resumption::Resumes {
                    self.engine.new_game()?;
                }
                let game = self.session.game().expect("an offered game");
                #[cfg(feature = "verbose1")]
                WIRE.set_reporting(game.summary.report);
                let mut bytes = [0u8; 512];
                let mut agree = TextWriter::new(&mut bytes);
                agree.bytes(b"AGREE ").bytes(&game.summary.game_id);
                if agree.overflowed() {
                    WIRE.send(b"AGREE")?;
                } else {
                    WIRE.send(agree.as_bytes())?;
                }
                self.session.agreed();
            }
            Step::Unreadable(e) => {
                let mut bytes = [0u8; 256];
                let mut out = TextWriter::new(&mut bytes);
                #[cfg(not(feature = "verbose2"))]
                if let summary::SummaryError::Unsupported(..) = e {
                    out.bytes(b"the game summary asks for what this build lacks: ");
                }
                if out.is_empty() {
                    out.bytes(b"unreadable game summary: ");
                }
                e.write_message(&mut out);
                LOG.note(&[out.as_bytes(), b"; refusing the game"]);
                WIRE.send(b"REJECT")?;
                self.session.refused();
            }
            Step::LimitTooLong => {
                self.log_offer();
                self.log_limit(LimitCheck::ServerLonger);
                WIRE.send(b"REJECT")?;
                self.session.refused();
            }
            Step::Rejected => LOG.note(&[b"the game was refused"]),
            Step::Started => {
                self.log_clock();
                self.move_if_owed(at);
            }
            Step::Moved { ours } => {
                self.log_clock();
                if !ours {
                    self.move_if_owed(at);
                }
            }
            Step::Unplayable(line, e) => {
                let mut bytes = [0u8; 256];
                let mut out = TextWriter::new(&mut bytes);
                e.write_message(&mut out);
                LOG.note(&[
                    b"the server relayed ",
                    line,
                    b", which this position does not allow (",
                    out.as_bytes(),
                    b"); following the server",
                ]);
                WIRE.disarm();
                self.engine.stop();
            }
            Step::GameOver {
                reason,
                result,
                declared,
            } => {
                WIRE.disarm();
                self.engine.stop();
                self.engine.finish_search_join();
                LOG.note(&[
                    b"game over: ",
                    result.name(),
                    b" (",
                    reason.map_or(&b"no reason given"[..], |r| r.name()),
                    b")",
                ]);
                if declared {
                    self.log_declaration_answer(reason);
                }
                self.after_game();
            }
            Step::Unexpected(_) => LOG.note(&[b"(not expected here; ignored)"]),
        }
        Ok(None)
    }

    /// What the offered game is to the interrupted one, and, for the
    /// interrupted game given back, how the server's statement of it compares
    /// with what this client remembered.
    fn log_resumption(&self) -> Resumption {
        let resumption = self.session.resumption();
        let (Some(game), Some(old)) = (self.session.game(), self.session.interrupted()) else {
            return resumption;
        };
        let mut bytes = [0u8; 512];
        let mut out = TextWriter::new(&mut bytes);
        match resumption {
            Resumption::Fresh => return resumption,
            Resumption::Replaces => {
                out.bytes(b"the server offers another game in place of ")
                    .bytes(&old.summary.game_id)
                    .bytes(b", which is over");
            }
            Resumption::Resumes => {
                out.bytes(b"resuming ")
                    .bytes(&game.summary.game_id)
                    .bytes(b" after move ")
                    .u64(game.ply() as u64)
                    .bytes(b" with the server's clock +")
                    .u64(game.clock.remaining_units(Color::Black))
                    .bytes(b" -")
                    .u64(game.clock.remaining_units(Color::White))
                    .bytes(b"; this client had move ")
                    .u64(old.ply() as u64)
                    .bytes(b", clock +")
                    .u64(old.clock.remaining_units(Color::Black))
                    .bytes(b" -")
                    .u64(old.clock.remaining_units(Color::White));
                if !game.continues(old) {
                    out.bytes(b"; the server's moves are not this client's: playing the server's");
                }
            }
        }
        LOG.note(&[out.as_bytes()]);
        resumption
    }

    /// Search and answer, if the engine owes the server a move.
    fn move_if_owed(&mut self, at: Instant) {
        let Self {
            session, engine, ..
        } = self;
        let Some(game) = session.game() else {
            return;
        };
        if !game.our_move() {
            return;
        }
        // The last search replied before this move came to be owed, and at
        // most thinks past that reply now; ending it here, as the new
        // position would, leaves the wire's commentary and connection this
        // thread's own until the search below starts.
        engine.finish_search_join();
        let sfen = match game.start_fields() {
            None => PositionSfen::StartPos,
            Some(fields) => PositionSfen::Sfen(fields),
        };
        WIRE.arm();
        #[cfg(feature = "verbose2")]
        wire::comment_from(&game.pos);
        if engine.set_position(sfen, game.usi_moves()).is_err() {
            // The moves were each checked as they arrived, so only the length
            // of the game, or a starting position without one king a side or
            // with more pieces than one set, can be refused; there is nothing
            // left to search.
            LOG.note(&[b"the engine refused the game's position; resigning"]);
            send_reply(Reply::Resign);
            return;
        }
        match engine.go_at(game.go_params(), at) {
            GoOutcome::Started => {}
            GoOutcome::NoNetwork => {
                LOG.note(&[b"no evaluation network loaded; resigning"]);
                send_reply(Reply::Resign);
            }
        }
    }

    /// What the server made of this client's `%KACHI`.
    fn log_declaration_answer(&self, reason: Option<EndReason>) {
        match reason {
            Some(EndReason::Jishogi) => LOG.note(&[b"the server accepted the declaration"]),
            Some(EndReason::IllegalMove) => LOG.note(&[
                b"the server refused the declaration made under ",
                rule_name(BuildRules::COMPILED.rule),
                b": the server's rule, or its reading of the position, is not this build's",
            ]),
            _ => LOG.note(&[b"the server ended the game after the declaration"]),
        }
    }

    /// The server's move limit against the build's.
    fn log_limit(&self, limit: LimitCheck) {
        let Some(game) = self.session.game() else {
            return;
        };
        let mut bytes = [0u8; 256];
        let mut out = TextWriter::new(&mut bytes);
        out.bytes(b"move limit: the server's ");
        write_limit(&mut out, game.summary.max_moves);
        out.bytes(b", this build's ");
        write_limit(&mut out, BuildRules::COMPILED.move_limit);
        out.bytes(match limit {
            LimitCheck::Same => b"",
            LimitCheck::ServerShorter => {
                b"; the game ends before the build's limit and is played under the server's"
            }
            LimitCheck::ServerLonger => {
                b"; the game runs past the build's limit, where the engine scores every \
                  position a draw: refusing the game"
            }
        });
        LOG.note(&[out.as_bytes()]);
    }

    /// The declaration rule the summary names, against the build's.
    fn log_rule(&self, rule: RuleCheck) {
        let ours = rule_name(BuildRules::COMPILED.rule);
        match rule {
            RuleCheck::Same => {
                LOG.note(&[b"declaration rule: ", ours, b", the server's as well"]);
            }
            RuleCheck::Differs(theirs) => LOG.note(&[
                b"declaration rule MISMATCH: this build declares under ",
                ours,
                b", the server judges by ",
                rule_name(theirs),
                b"; a declaration the server refuses loses the game",
            ]),
            RuleCheck::Unknown => {
                let named = self
                    .session
                    .game()
                    .map_or(&b""[..], |g| &g.summary.declaration[..]);
                LOG.note(&[
                    b"declaration rule: this build declares under ",
                    ours,
                    b"; the server names ",
                    named,
                    b", a rule this client does not know",
                ]);
            }
            RuleCheck::NotNamed => LOG.note(&[
                b"declaration rule: this build declares under ",
                ours,
                b"; the summary does not name the server's",
            ]),
        }
    }

    /// Both clocks as the client now holds them, in the server's unit: the
    /// figures a game's record is checked against.
    fn log_clock(&self) {
        let Some(game) = self.session.game() else {
            return;
        };
        let mut bytes = [0u8; 128];
        let mut out = TextWriter::new(&mut bytes);
        out.bytes(b"clock +")
            .u64(game.clock.remaining_units(Color::Black))
            .bytes(b" -")
            .u64(game.clock.remaining_units(Color::White));
        LOG.note(&[out.as_bytes()]);
    }

    /// What the offered game is, for the log.
    fn log_offer(&self) {
        let Some(game) = self.session.game() else {
            return;
        };
        let s = &game.summary;
        let mut bytes = [0u8; 1024];
        let mut out = TextWriter::new(&mut bytes);
        out.bytes(b"offered ")
            .bytes(&s.game_id)
            .bytes(b": protocol ")
            .bytes(&s.protocol_version)
            .bytes(b", format ")
            .bytes(&s.format)
            .bytes(b"; playing ")
            .byte(sign(s.your_turn))
            .bytes(b" against ")
            .bytes(&s.names[s.your_turn.flip().index()]);
        for side in [Color::Black, Color::White] {
            out.bytes(b"; time ").byte(sign(side)).byte(b' ');
            write_side_time(&mut out, &s.time[side.index()]);
        }
        match s.max_moves {
            Some(n) => out.bytes(b"; max moves ").u64(n),
            None => out.bytes(b"; no move limit"),
        };
        if !s.moves.is_empty() {
            out.bytes(b"; ")
                .u64(s.moves.len() as u64)
                .bytes(b" moves already played");
        }
        #[cfg(feature = "verbose2")]
        match s.limit {
            Some(SearchLimit::Nodes(n)) => {
                out.bytes(b"; every search to ").u64(n).bytes(b" nodes");
            }
            Some(SearchLimit::Depth(d)) => {
                out.bytes(b"; every search to depth ").u64(u64::from(d));
            }
            None => {}
        }
        #[cfg(feature = "verbose1")]
        if s.report {
            out.bytes(b"; every search reported to the server");
        }
        LOG.note(&[out.as_bytes()]);
    }
}

/// What the log says as the client logs out between games, if it is to: once
/// a `SIGTERM` has come, and in an `"exit"` build once a game has been
/// `played`.
fn leaving(#[cfg(csa_exit_after_game)] played: bool) -> Option<&'static [u8]> {
    #[cfg(csa_exit_after_game)]
    if played {
        return Some(&b"the game is over and this build plays one game: logging out"[..]);
    }
    TERM_REQUESTED
        .load(Ordering::Relaxed)
        .then_some(&b"SIGTERM: logging out"[..])
}

/// Run `command`, named `what` in the log, for at most [`COMMAND_LIMIT`], and
/// log how it went and what it wrote. Whatever happens, the caller goes on.
fn run_command(what: &[u8], command: &OsStr) {
    LOG.note(&[b"running the ", what]);
    let run = match command::run(command, COMMAND_LIMIT) {
        Ok(run) => run,
        Err(e) => {
            let mut bytes = [0u8; 64];
            let mut out = TextWriter::new(&mut bytes);
            out.bytes(what).bytes(b" FAILED: it could not be started");
            write_io_error(out.as_bytes(), &e);
            return;
        }
    };
    for line in run.output.split(|&b| b == b'\n') {
        if !line.is_empty() {
            LOG.note(&[what, b" output: ", line]);
        }
    }
    let mut bytes = [0u8; 256];
    let mut out = TextWriter::new(&mut bytes);
    out.bytes(what);
    match run.ended {
        command::Ended::Exited(status) if status.success() => {
            out.bytes(b" exited with status 0");
        }
        command::Ended::Exited(status) => {
            out.bytes(b" FAILED: ");
            match (status.code(), status.signal()) {
                (Some(code), _) => out.bytes(b"exit status ").i64(i64::from(code)),
                (None, Some(signal)) => out.bytes(b"ended by signal ").i64(i64::from(signal)),
                (None, None) => out.bytes(b"ended"),
            };
        }
        command::Ended::Killed => {
            out.bytes(b" FAILED: still running at its limit of ")
                .u64(COMMAND_LIMIT.as_millis() as u64)
                .bytes(b" ms; killed");
        }
    }
    out.bytes(b" after ")
        .u64(run.elapsed.as_millis() as u64)
        .bytes(b" ms");
    if run.dropped > 0 {
        out.bytes(b"; ")
            .u64(run.dropped as u64)
            .bytes(b" more bytes of output not logged");
    }
    LOG.note(&[out.as_bytes()]);
}

/// The `entering_king_rule` spelling of `rule`.
fn rule_name(rule: EnteringKingRule) -> &'static [u8] {
    use EnteringKingRule as R;
    let i = match rule {
        R::None => 0,
        R::Point24 => 1,
        R::Point24H => 2,
        R::Point27 => 3,
        R::Point27H => 4,
        R::Try => 5,
    };
    EnteringKingRule::SPELLINGS[i]
}

fn sign(side: Color) -> u8 {
    match side {
        Color::Black => b'+',
        Color::White => b'-',
    }
}

fn write_limit(out: &mut TextWriter<'_>, limit: Option<u64>) {
    match limit {
        Some(n) => out.u64(n),
        None => out.bytes(b"none"),
    };
}

fn write_side_time(out: &mut TextWriter<'_>, t: &SideTime) {
    out.bytes(b"total ")
        .u64(t.total)
        .bytes(b" byoyomi ")
        .u64(t.byoyomi)
        .bytes(b" increment ")
        .u64(t.increment)
        .bytes(b" least ")
        .u64(t.least)
        .bytes(b" (unit ")
        .u64(t.unit_ms)
        .bytes(b" ms)");
    if let Some(r) = t.remaining {
        out.bytes(b" remaining ").u64(r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reader handing out its chunks one per read, then reporting a timeout,
    /// then the end of the stream.
    struct Chunks(Vec<&'static [u8]>, bool);

    impl Read for Chunks {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.0.is_empty() {
                if std::mem::take(&mut self.1) {
                    return Err(io::Error::from(io::ErrorKind::WouldBlock));
                }
                return Ok(0);
            }
            let chunk = self.0[0];
            let n = chunk.len().min(buf.len());
            buf[..n].copy_from_slice(&chunk[..n]);
            if n == chunk.len() {
                self.0.remove(0);
            } else {
                self.0[0] = &chunk[n..];
            }
            Ok(n)
        }
    }

    fn lines(chunks: Vec<&'static [u8]>) -> Vec<String> {
        let mut r = LineReader::new(Chunks(chunks, true));
        let mut line = [0u8; LINE_BYTES];
        let mut out = Vec::new();
        loop {
            match r.next(&mut line).unwrap() {
                Received::Line(n, _) => out.push(String::from_utf8_lossy(&line[..n]).into_owned()),
                Received::TooLong => out.push("<too long>".into()),
                Received::Idle => out.push("<idle>".into()),
                Received::Closed => return out,
            }
        }
    }

    #[test]
    fn lines_are_cut_wherever_the_reads_split_them() {
        assert_eq!(
            lines(vec![b"LOGIN:a OK\r\n+77", b"76FU,T1\n\n-33", b"34FU,T2\n"]),
            ["LOGIN:a OK", "+7776FU,T1", "", "-3334FU,T2", "<idle>"]
        );
    }

    #[test]
    fn a_password_carrying_a_game_name_is_taken_as_it_is() {
        let v = OsString::from("floodgate-300-10F,s3cret");
        assert_eq!(
            credential(v, PASSWORD_VAR).unwrap(),
            b"floodgate-300-10F,s3cret"
        );
        let spaced = OsString::from("a b");
        assert_eq!(
            credential(spaced, PASSWORD_VAR),
            Err(SettingsError::Invalid(PASSWORD_VAR))
        );
    }

    #[test]
    fn reconnection_starts_at_once_and_backs_off_to_a_ceiling() {
        let ms: Vec<u128> = (0..8).map(|n| backoff(n).as_millis()).collect();
        assert_eq!(ms, [0, 250, 500, 1000, 2000, 4000, 4000, 4000]);
        assert_eq!(backoff(u32::MAX), BACKOFF_CEILING);
    }

    #[test]
    fn a_live_server_is_heard_from_well_inside_the_silence_limit() {
        // Its answer to a keep-alive must have time to arrive.
        assert!(SILENCE_LIMIT >= KEEP_ALIVE_IDLE + Duration::from_secs(10));
    }

    #[test]
    fn a_command_after_a_game_leaves_the_keep_alive_in_time() {
        // The keep-alive, not the command, decides when the server is next
        // asked to answer.
        assert!(COMMAND_LIMIT <= KEEP_ALIVE_IDLE);
    }

    #[test]
    fn a_line_too_long_is_skipped_to_its_end() {
        static LONG: [u8; 5 * LINE_BYTES] = [b'x'; 5 * LINE_BYTES];
        assert_eq!(
            lines(vec![b"a\n", &LONG, b"y\nb\n"]),
            ["a", "<too long>", "b", "<idle>"]
        );
    }
}
