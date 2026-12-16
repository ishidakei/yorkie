//! The CSA client's connection: its sending half, the one place a line is sent
//! from.
//!
//! [`Wire`] is used by the session's thread and by the search thread alike: the
//! session sends its own lines, the search thread its move and, in a game that
//! asks for it, the lines that report the search as it runs. Every line goes
//! out whole in one write by the one thread that holds the connection at the
//! time, so a keep-alive can never land inside a move; the `Wire` type says
//! how. A move is sent only while one is owed ([`Wire::arm`]): a search stopped
//! because its game ended still replies, and that reply must not reach a server
//! that has moved on.
//!
//! It lives in this crate rather than beside the client because the search
//! writes to it too: in a game that asks for its search to be reported, the
//! main worker sends each PV line over the connection the moment it has it
//! (the `pv_sink` module). The client's log is here for the same reason.
//!
//! What is sent is logged ([`LOG`]): every line, the password masked, except
//! the report lines, whose text the log already holds as notes.

use std::cell::UnsafeCell;
use std::io::{self, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use yorkie_state::TextWriter;

use crate::csa_log::{LOG, LOG_LINE_BYTES};

/// The client's connection. A process runs one client, and the client sends to
/// this wire for as long as the process lives, through every connection it
/// makes, so the wire is static and each use names it: the client's session,
/// its engine's reply and the search's PV sink. Its connection is attached and
/// detached as the client connects and loses it.
pub static WIRE: Wire<TcpStream> = Wire::new();

/// The longest login name or password accepted.
pub const MAX_CREDENTIAL_BYTES: usize = 256;

/// Room a `LOGIN` is composed in: a name and a password, each bounded by
/// [`MAX_CREDENTIAL_BYTES`].
const LOGIN_LINE_BYTES: usize = 2 * MAX_CREDENTIAL_BYTES + 16;

/// Room the comment a `verbose2` build appends to a move is composed in, its
/// comma included: some 250 moves of variation, far more than a search
/// reports in a game.
#[cfg(feature = "verbose2")]
pub const COMMENT_BYTES: usize = 2048;

/// Room one sent line is composed in: the widest is a `LOGIN`.
#[cfg(not(feature = "verbose2"))]
const SEND_LINE_BYTES: usize = LOGIN_LINE_BYTES;

/// Room one sent line is composed in: the widest is a `LOGIN`, or a move with
/// its comment and the line feed.
#[cfg(feature = "verbose2")]
const SEND_LINE_BYTES: usize = {
    let reply = yorkie_state::CSA_MOVE_LEN + COMMENT_BYTES + 1;
    if reply > LOGIN_LINE_BYTES {
        reply
    } else {
        LOGIN_LINE_BYTES
    }
};

/// The longest text a reply line may carry: the move and its comment.
pub const REPLY_TEXT_BYTES: usize = SEND_LINE_BYTES - 1;

// A sent line, comment included, is logged whole.
const _: () = assert!(SEND_LINE_BYTES + 64 <= LOG_LINE_BYTES);

/// What starts every report line: a byte no CSA move or command starts with.
#[cfg(feature = "verbose1")]
pub const REPORT_PREFIX: u8 = b'\'';

/// Room one report line is composed in: the prefix, the widest line the
/// search renders, and the line feed.
#[cfg(feature = "verbose1")]
const REPORT_LINE_BYTES: usize = LOG_LINE_BYTES;

// A PV line, the widest the search renders, fits a report line whole.
#[cfg(feature = "verbose2")]
const _: () = assert!(crate::pv_sink::INFO_BYTES + 64 <= REPORT_LINE_BYTES);

/// [`Wire::state`]: a move is owed, and the next reply the engine gives is sent.
const OWED: u32 = 1;
/// [`Wire::state`]: the session's thread holds the connection, to send a
/// keep-alive.
const KEEP_ALIVE: u32 = 2;
/// [`Wire::state`]: the sender of the owed reply, or of a report line, holds
/// the connection.
const REPLY: u32 = 4;
/// [`Wire::state`]: the owed reply is in [`Wire::mail`], left there for the
/// keep-alive's sender to send.
const MAILED: u32 = 8;
/// [`Wire::state`]: a write to the connection failed, and it is taken as lost.
const BROKEN: u32 = 16;
/// [`Wire::state`]: the game in progress asked for its searches to be
/// reported.
#[cfg(feature = "verbose1")]
const REPORT: u32 = 32;

/// What the thread holding the connection owns.
struct Conn<W> {
    /// The connection, once there is one.
    out: Option<W>,
    /// When the last line went out, or the connection was attached; `None`
    /// before the first connection.
    last_sent: Option<Instant>,
}

impl<W: Write> Conn<W> {
    /// Write `bytes`, a whole line, in one write.
    fn send(&mut self, bytes: &[u8]) -> io::Result<()> {
        let result = match self.out.as_mut() {
            Some(w) => w.write_all(bytes).and_then(|()| w.flush()),
            None => Err(io::Error::from(io::ErrorKind::NotConnected)),
        };
        self.last_sent = Some(Instant::now());
        result
    }
}

/// A line and its line feed, composed for one write.
struct Line {
    bytes: [u8; SEND_LINE_BYTES],
    /// The bytes in use, the line feed included.
    len: usize,
}

impl Line {
    const fn new() -> Self {
        Self {
            bytes: [0; SEND_LINE_BYTES],
            len: 0,
        }
    }

    /// Compose `text` and its line feed; `false` when they do not fit.
    fn compose(&mut self, text: &[u8]) -> bool {
        let mut out = TextWriter::new(&mut self.bytes);
        out.bytes(text).byte(b'\n');
        self.len = out.len();
        !out.overflowed()
    }

    /// What is sent.
    fn sent(&self) -> &[u8] {
        &self.bytes[..self.len]
    }

    /// What is logged: the line without its line feed.
    fn text(&self) -> &[u8] {
        &self.bytes[..self.len - 1]
    }
}

/// How a reply was sent.
enum Sent {
    /// No move was owed, and nothing was sent.
    NotOwed,
    /// Its sender wrote it, with this outcome.
    Written(io::Result<()>),
    /// The keep-alive's sender held the connection, and sends it before it lets
    /// go.
    Mailed,
}

/// The sending half of the connection, shared by the session and the search.
///
/// Who owns what, and when:
///
/// - The connection and when a line last went out (`conn`) are held by one
///   thread at a time. The session's thread holds them whenever no search
///   thread exists — which is when it attaches and detaches a connection,
///   logs in and out, agrees to or refuses a game and resigns on its own: each
///   of those comes after the last search thread was joined, or before the
///   next is started — and, while a search thread may exist, only under
///   `KEEP_ALIVE`. The sender of the owed reply, or of a report line, holds
///   them under `REPLY`. Either bit is taken by a compare-and-swap that
///   succeeds only while neither is set, so at most one thread holds the
///   connection.
/// - The session's thread never waits for the search thread to let go of it. A
///   keep-alive that finds `REPLY` set is not sent: a line is going out anyway.
///   A reply that finds `KEEP_ALIVE` set is left in `mail`, and the
///   compare-and-swap that settles the debt also sets `MAILED`; the session's
///   thread sends whatever it finds mailed before it clears `KEEP_ALIVE`, and
///   the clear is a compare-and-swap that fails while `MAILED` is set, so a
///   mailed reply is never left behind.
/// - A report line that finds `KEEP_ALIVE` set waits for it to clear: every
///   line the search reports has to arrive, in order, and the keep-alive holds
///   the connection for one short write. The keep-alive's sender waits for
///   nothing while it holds it, so the wait ends.
/// - `mail` is the reply's sender's until it sets `MAILED`, and the session's
///   until it clears it; the next reply's sender writes it only after the next
///   [`Self::arm`], which the session's thread makes after that clear.
///
/// Each bit that hands something over is set with a release and read with an
/// acquire, so what was written before is seen whole.
pub struct Wire<W> {
    /// `OWED`, `KEEP_ALIVE`, `REPLY`, `MAILED`, `BROKEN` and, in a build that
    /// reports, `REPORT`.
    state: AtomicU32,
    conn: UnsafeCell<Conn<W>>,
    /// A reply left for the keep-alive's sender.
    mail: UnsafeCell<Line>,
}

// SAFETY: the cells are touched only by the thread `Wire` gives them to at the
// time, and the connection may be moved between threads.
unsafe impl<W: Send> Sync for Wire<W> {}

impl<W: Write> Wire<W> {
    /// A wire with nothing to send to yet. A constant, so the client's wire
    /// can be a `static`.
    const fn new() -> Self {
        Self {
            state: AtomicU32::new(0),
            conn: UnsafeCell::new(Conn {
                out: None,
                last_sent: None,
            }),
            mail: UnsafeCell::new(Line::new()),
        }
    }

    /// The connection, for the session's thread while no search thread exists.
    ///
    /// # Safety
    ///
    /// The caller is the session's thread, and no search thread exists.
    #[allow(clippy::mut_from_ref)]
    unsafe fn session_conn(&self) -> &mut Conn<W> {
        debug_assert_eq!(
            self.state.load(Ordering::Relaxed) & (KEEP_ALIVE | REPLY),
            0,
            "nobody else holds the connection"
        );
        // SAFETY: the caller's promise: nobody else can hold it.
        unsafe { &mut *self.conn.get() }
    }

    /// Send to `out` from now on.
    pub fn attach(&self, out: W) {
        // SAFETY: the client attaches a connection between searches.
        let conn = unsafe { self.session_conn() };
        conn.out = Some(out);
        conn.last_sent = Some(Instant::now());
        self.state.fetch_and(!BROKEN, Ordering::Relaxed);
    }

    /// Stop sending to the connection, which is lost, and hand it back to be
    /// closed. No move is owed across the gap: a reply the engine gives before
    /// the next connection is attached and a move is owed again is dropped.
    pub fn detach(&self) -> Option<W> {
        self.state.fetch_and(!(OWED | BROKEN), Ordering::Relaxed);
        // SAFETY: the client detaches the connection once it has joined the
        // search.
        unsafe { self.session_conn() }.out.take()
    }

    /// Whether a write to the connection has failed since it was attached.
    pub fn is_broken(&self) -> bool {
        self.state.load(Ordering::Relaxed) & BROKEN != 0
    }

    /// Send one line of the session's own, at once.
    ///
    /// The session's thread sends such lines only while no search thread
    /// exists, so the connection is its own.
    fn write_now(&self, text: &[u8]) -> io::Result<()> {
        let mut line = Line::new();
        let result = if line.compose(text) {
            // SAFETY: as above.
            unsafe { self.session_conn() }.send(line.sent())
        } else {
            Err(io::Error::from(io::ErrorKind::InvalidInput))
        };
        line.bytes.fill(0);
        std::hint::black_box(&line.bytes);
        if result.is_err() {
            self.state.fetch_or(BROKEN, Ordering::Relaxed);
        }
        result
    }

    /// Send the owed reply `text`, or leave it for the keep-alive's sender,
    /// and settle the debt; or do nothing, when no move is owed.
    fn write_owed(&self, text: &[u8]) -> Sent {
        let mut line = Line::new();
        let fits = line.compose(text);
        let mut seen = self.state.load(Ordering::Acquire);
        loop {
            if seen & OWED == 0 {
                return Sent::NotOwed;
            }
            let settled = seen & !OWED;
            if !fits {
                match self.state.compare_exchange(
                    seen,
                    settled,
                    Ordering::Relaxed,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        return Sent::Written(Err(io::Error::from(io::ErrorKind::InvalidInput)));
                    }
                    Err(now) => seen = now,
                }
            } else if seen & KEEP_ALIVE != 0 {
                // SAFETY: `mail` is the reply's sender's until it sets
                // `MAILED`, and nobody reads it before.
                unsafe { (*self.mail.get()).bytes = line.bytes };
                // SAFETY: as above.
                unsafe { (*self.mail.get()).len = line.len };
                match self.state.compare_exchange(
                    seen,
                    settled | MAILED,
                    Ordering::Release,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return Sent::Mailed,
                    Err(now) => seen = now,
                }
            } else {
                match self.state.compare_exchange(
                    seen,
                    settled | REPLY,
                    Ordering::Acquire,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        // SAFETY: `REPLY` is held, so the connection is ours.
                        let result = unsafe { (*self.conn.get()).send(line.sent()) };
                        if result.is_err() {
                            self.state.fetch_or(BROKEN, Ordering::Relaxed);
                        }
                        self.state.fetch_and(!REPLY, Ordering::Release);
                        return Sent::Written(result);
                    }
                    Err(now) => seen = now,
                }
            }
        }
    }

    /// Send one line, and log it.
    pub fn send(&self, line: &[u8]) -> io::Result<()> {
        let result = self.write_now(line);
        LOG.line(b'>', &[line]);
        result
    }

    /// Send `LOGIN <name> <password>`, logging it with the password masked.
    pub fn send_login(&self, name: &[u8], password: &[u8]) -> io::Result<()> {
        let mut bytes = [0u8; LOGIN_LINE_BYTES];
        let mut line = TextWriter::new(&mut bytes);
        line.bytes(b"LOGIN ").bytes(name).byte(b' ').bytes(password);
        let len = line.len();
        let overflowed = line.overflowed();
        let result = if overflowed {
            Err(io::Error::from(io::ErrorKind::InvalidInput))
        } else {
            self.write_now(&bytes[..len])
        };
        bytes.fill(0);
        std::hint::black_box(&bytes);
        LOG.line(b'>', &[b"LOGIN ", name, b" ********"]);
        result
    }

    /// A move is owed: the engine's next reply goes out.
    pub fn arm(&self) {
        self.state.fetch_or(OWED, Ordering::Release);
    }

    /// No move is owed any more; a reply that arrives now is dropped.
    pub fn disarm(&self) {
        self.state.fetch_and(!OWED, Ordering::Relaxed);
    }

    /// Send the engine's reply `text` — a move, with its comment if it has
    /// one, `%TORYO` or `%KACHI` — if a move is owed, and log it.
    pub fn send_reply(&self, text: &[u8]) {
        match self.write_owed(text) {
            Sent::NotOwed => LOG.note(&[b"reply ", text, b" dropped: no move is owed"]),
            Sent::Written(result) => {
                LOG.line(b'>', &[text]);
                if let Err(e) = result {
                    write_io_error(b"sending the move failed", &e);
                }
            }
            // The keep-alive's sender sends it, and logs it.
            Sent::Mailed => {}
        }
    }

    /// Whether the game in progress asks for its searches to be reported.
    #[cfg(feature = "verbose1")]
    pub fn reporting(&self) -> bool {
        self.state.load(Ordering::Relaxed) & REPORT != 0
    }

    /// Report the searches of the game agreed to from now on, or not. The
    /// session's thread sets it when a game is offered, while no search runs.
    #[cfg(feature = "verbose1")]
    pub fn set_reporting(&self, on: bool) {
        if on {
            self.state.fetch_or(REPORT, Ordering::Relaxed);
        } else {
            self.state.fetch_and(!REPORT, Ordering::Relaxed);
        }
    }

    /// Send each line of `text` as a report line, [`REPORT_PREFIX`] first, at
    /// once — if the game asks for reporting and a move is owed: a line
    /// produced after the reply, or once the game is over, is not sent. A line
    /// too long to compose is left out, with a note in the log.
    #[cfg(feature = "verbose1")]
    pub fn report(&self, text: &[u8]) {
        if self.state.load(Ordering::Relaxed) & (OWED | REPORT) != OWED | REPORT {
            return;
        }
        for line in text.split(|&b| b == b'\n') {
            if !line.is_empty() {
                self.report_line(line);
            }
        }
    }

    /// One report line, the parts of its text joined.
    #[cfg(feature = "verbose1")]
    pub fn report_parts(&self, parts: &[&[u8]]) {
        if self.state.load(Ordering::Relaxed) & (OWED | REPORT) != OWED | REPORT {
            return;
        }
        let mut bytes = [0u8; REPORT_LINE_BYTES];
        let mut out = TextWriter::new(&mut bytes);
        for part in parts {
            out.bytes(part);
        }
        if out.overflowed() {
            LOG.note(&[b"a report line too long to send was left out"]);
            return;
        }
        let len = out.len();
        self.report_line(&bytes[..len]);
    }

    #[cfg(feature = "verbose1")]
    fn report_line(&self, text: &[u8]) {
        let mut bytes = [0u8; REPORT_LINE_BYTES];
        let mut out = TextWriter::new(&mut bytes);
        out.byte(REPORT_PREFIX).bytes(text).byte(b'\n');
        if out.overflowed() {
            LOG.note(&[b"a report line too long to send was left out"]);
            return;
        }
        let len = out.len();
        let mut seen = self.state.load(Ordering::Acquire);
        loop {
            if seen & (OWED | REPORT) != OWED | REPORT {
                return;
            }
            if seen & (KEEP_ALIVE | REPLY) != 0 {
                std::hint::spin_loop();
                seen = self.state.load(Ordering::Acquire);
                continue;
            }
            match self.state.compare_exchange(
                seen,
                seen | REPLY,
                Ordering::Acquire,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(now) => seen = now,
            }
        }
        // SAFETY: `REPLY` is held, so the connection is ours.
        let result = unsafe { (*self.conn.get()).send(&bytes[..len]) };
        if result.is_err() {
            self.state.fetch_or(BROKEN, Ordering::Relaxed);
        }
        self.state.fetch_and(!REPLY, Ordering::Release);
    }

    /// Send a bare line feed if nothing has been sent for `idle`. The session's
    /// thread calls this between the lines it reads, a search running or not.
    pub fn keep_alive(&self, idle: Duration) -> io::Result<()> {
        // A reply holding the connection is a line going out: no keep-alive is
        // needed beside it.
        if self
            .state
            .try_update(Ordering::Acquire, Ordering::Relaxed, |s| {
                (s & REPLY == 0).then_some(s | KEEP_ALIVE)
            })
            .is_err()
        {
            return Ok(());
        }
        // SAFETY: `KEEP_ALIVE` is held, so the connection is this thread's.
        let conn = unsafe { &mut *self.conn.get() };
        let due = conn.out.is_some() && !conn.last_sent.is_some_and(|t| t.elapsed() < idle);
        let result = due.then(|| conn.send(b"\n"));
        let mut failed = matches!(result, Some(Err(_)));
        let mut mailed = Line::new();
        let mut mail_result = None;
        let mut seen = self.state.load(Ordering::Acquire);
        loop {
            if seen & MAILED != 0 {
                // SAFETY: `MAILED` is set, so the reply's sender has handed
                // `mail` over, whole.
                let mail = unsafe { &*self.mail.get() };
                let sent = conn.send(mail.sent());
                failed |= sent.is_err();
                mailed.bytes = mail.bytes;
                mailed.len = mail.len;
                mail_result = Some(sent);
                seen = self.state.fetch_and(!MAILED, Ordering::Relaxed) & !MAILED;
            }
            let released = (seen & !KEEP_ALIVE) | if failed { BROKEN } else { 0 };
            match self
                .state
                .compare_exchange(seen, released, Ordering::Release, Ordering::Acquire)
            {
                Ok(_) => break,
                Err(now) => seen = now,
            }
        }
        if let Some(sent) = mail_result {
            LOG.line(b'>', &[mailed.text()]);
            if let Err(e) = sent {
                write_io_error(b"sending the move failed", &e);
            }
        }
        match result {
            Some(result) => {
                LOG.line(b'>', &[b"(keep-alive)"]);
                result
            }
            None => Ok(()),
        }
    }
}

/// Log an I/O failure, naming its errno when it has one.
pub fn write_io_error(what: &[u8], e: &io::Error) {
    let mut bytes = [0u8; 64];
    let mut out = TextWriter::new(&mut bytes);
    match e.raw_os_error() {
        Some(errno) => {
            out.bytes(b": errno ").i64(i64::from(errno));
        }
        None => {
            out.bytes(b": ").bytes(kind_name(e.kind()));
        }
    }
    LOG.note(&[what, out.as_bytes()]);
}

fn kind_name(kind: io::ErrorKind) -> &'static [u8] {
    match kind {
        io::ErrorKind::NotConnected => b"not connected",
        io::ErrorKind::InvalidInput => b"line too long",
        io::ErrorKind::UnexpectedEof => b"connection closed",
        io::ErrorKind::TimedOut => b"timed out",
        _ => b"i/o error",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard};

    #[cfg(not(miri))]
    use crate::csa_log::tail::Tail;

    /// The lines logged as sent since `tail` was taken, each without its
    /// timestamp.
    #[cfg(not(miri))]
    fn sent_lines(tail: &Tail) -> Vec<String> {
        tail.text()
            .lines()
            .map(|l| l[25..].to_owned())
            .filter(|l| l.starts_with("> "))
            .collect()
    }

    /// The tests of this binary log to the one log, and under `cargo test`
    /// run as threads of one process, so a wire test holds its turn for its
    /// whole body: the lines it reads back are its own.
    fn turn() -> MutexGuard<'static, ()> {
        static TURN: Mutex<()> = Mutex::new(());
        TURN.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wire() -> (MutexGuard<'static, ()>, Wire<Vec<u8>>) {
        let turn = turn();
        let w = Wire::new();
        w.attach(Vec::new());
        (turn, w)
    }

    fn sent(w: &Wire<Vec<u8>>) -> Vec<u8> {
        // SAFETY: the test's thread is the only one using `w`.
        unsafe { w.session_conn() }.out.clone().unwrap()
    }

    #[test]
    fn the_password_is_sent_and_never_logged() {
        let (_turn, w) = wire();
        #[cfg(not(miri))]
        let tail = Tail::here();
        w.send_login(b"me", b"s3cret-pass").unwrap();
        assert_eq!(sent(&w), b"LOGIN me s3cret-pass\n");
        #[cfg(not(miri))]
        {
            assert!(!tail.text().contains("s3cret-pass"));
            assert_eq!(sent_lines(&tail), ["> LOGIN me ********"]);
        }
    }

    #[test]
    fn a_password_with_a_comma_goes_out_as_it_is_in_one_login_line() {
        // The floodgate login puts the game name in the password field:
        // `<game name>,<password>`.
        let (_turn, w) = wire();
        #[cfg(not(miri))]
        let tail = Tail::here();
        w.send_login(b"me", b"floodgate-300-10F,s3cret").unwrap();
        assert_eq!(sent(&w), b"LOGIN me floodgate-300-10F,s3cret\n");
        #[cfg(not(miri))]
        assert_eq!(sent_lines(&tail), ["> LOGIN me ********"]);
    }

    #[test]
    fn a_reply_is_sent_and_logged_as_one_line() {
        let (_turn, w) = wire();
        #[cfg(not(miri))]
        let tail = Tail::here();
        for reply in [&b"+7776FU,'* 100 -3334FU"[..], b"%TORYO", b"%KACHI"] {
            w.arm();
            w.send_reply(reply);
        }
        assert_eq!(sent(&w), b"+7776FU,'* 100 -3334FU\n%TORYO\n%KACHI\n");
        #[cfg(not(miri))]
        assert_eq!(
            sent_lines(&tail),
            ["> +7776FU,'* 100 -3334FU", "> %TORYO", "> %KACHI"]
        );
    }

    #[test]
    fn the_longest_reply_fits_one_sent_line() {
        let (_turn, w) = wire();
        let text = vec![b'x'; REPLY_TEXT_BYTES];
        w.arm();
        w.send_reply(&text);
        let line = sent(&w);
        assert_eq!(line.len(), SEND_LINE_BYTES);
        assert_eq!(line.iter().filter(|&&b| b == b'\n').count(), 1);
    }

    #[test]
    fn a_reply_goes_out_only_while_a_move_is_owed() {
        let (_turn, w) = wire();
        w.send_reply(b"+7776FU");
        assert_eq!(sent(&w), b"");
        w.arm();
        w.send_reply(b"+7776FU");
        // Only one reply per arming.
        w.send_reply(b"+7776FU");
        assert_eq!(sent(&w), b"+7776FU\n");
        w.arm();
        w.disarm();
        w.send_reply(b"%TORYO");
        w.arm();
        w.send_reply(b"%TORYO");
        assert_eq!(sent(&w), b"+7776FU\n%TORYO\n");
    }

    #[test]
    fn a_reply_that_finds_a_keep_alive_sending_is_sent_by_it() {
        let (_turn, w) = wire();
        w.arm();
        // The session's thread is inside a keep-alive.
        w.state.fetch_or(KEEP_ALIVE, Ordering::Relaxed);
        w.send_reply(b"+7776FU");
        assert_eq!(w.state.load(Ordering::Relaxed) & (OWED | MAILED), MAILED);
        w.state.fetch_and(!KEEP_ALIVE, Ordering::Relaxed);
        assert_eq!(sent(&w), b"", "the reply waits in the mailbox");
        // Not idle long enough for a line feed of its own, but the mailed
        // reply goes out before the keep-alive lets go of the connection.
        w.keep_alive(Duration::from_secs(3600)).unwrap();
        assert_eq!(sent(&w), b"+7776FU\n");
        assert_eq!(w.state.load(Ordering::Relaxed), 0);
    }

    /// The session's thread sending keep-alives as fast as it can while the
    /// search thread replies: every reply goes out exactly once and whole,
    /// either by its own sender or through the mailbox, and nothing lands
    /// inside one.
    #[test]
    fn replies_and_keep_alives_racing_never_interleave() {
        let (_turn, w) = wire();
        let rounds = if cfg!(miri) { 4 } else { 500 };
        for _ in 0..rounds {
            w.arm();
            std::thread::scope(|s| {
                let reply = s.spawn(|| w.send_reply(b"+7776FU"));
                while !reply.is_finished() {
                    w.keep_alive(Duration::ZERO).unwrap();
                }
            });
            // Whatever the race left in the mailbox goes out here.
            w.keep_alive(Duration::ZERO).unwrap();
            assert_eq!(w.state.load(Ordering::Relaxed), 0, "nothing held or owed");
        }
        let out = sent(&w);
        let lines: Vec<&[u8]> = out.split(|&b| b == b'\n').collect();
        assert!(lines.iter().all(|l| l.is_empty() || *l == b"+7776FU"));
        assert_eq!(lines.iter().filter(|l| !l.is_empty()).count(), rounds);
    }

    #[test]
    fn a_declaration_goes_out_as_kachi_in_place_of_a_move() {
        let (_turn, w) = wire();
        w.arm();
        w.send_reply(b"%KACHI");
        // The declaration is the reply the arming owed; nothing follows it.
        w.send_reply(b"%TORYO");
        assert_eq!(sent(&w), b"%KACHI\n");
    }

    #[test]
    fn a_keep_alive_is_a_bare_line_and_only_after_the_idle_time() {
        let (_turn, w) = wire();
        w.keep_alive(Duration::from_secs(3600)).unwrap();
        assert_eq!(sent(&w), b"");
        w.keep_alive(Duration::ZERO).unwrap();
        assert_eq!(sent(&w), b"\n");
    }

    /// A connection whose writes all fail.
    struct Dead;

    impl Write for Dead {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::Error::from(io::ErrorKind::BrokenPipe))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_failed_write_marks_the_connection_lost_until_another_is_attached() {
        let _turn = turn();
        let w = Wire::new();
        w.attach(Dead);
        assert!(!w.is_broken());
        assert!(w.send(b"AGREE").is_err());
        assert!(w.is_broken());
        w.attach(Dead);
        assert!(!w.is_broken());
        // The search thread's reply fails the same way.
        w.arm();
        w.send_reply(b"%TORYO");
        assert!(w.is_broken());
        assert!(w.detach().is_some());
        assert!(!w.is_broken());
    }

    #[test]
    fn nothing_is_owed_across_a_lost_connection() {
        let (_turn, w) = wire();
        w.arm();
        let old = w.detach().unwrap();
        assert_eq!(old, b"");
        w.attach(Vec::new());
        // A reply the stopped search gives now reaches neither connection.
        w.send_reply(b"%TORYO");
        assert_eq!(sent(&w), b"");
    }

    /// A report line goes out only in a game that asks for reporting, and only
    /// while a move is owed; each line of the text is its own line, the prefix
    /// first, and the reply follows them.
    #[cfg(feature = "verbose1")]
    #[test]
    fn report_lines_go_out_only_while_a_reported_move_is_owed() {
        let (_turn, w) = wire();
        #[cfg(not(miri))]
        let tail = Tail::here();
        // Not asked for.
        w.arm();
        w.report(b"info depth 1 multipv 1 score cp 0 nodes 1 nps 1 hashfull 0 time 1 pv 7g7f\n");
        w.send_reply(b"+7776FU");
        assert_eq!(sent(&w), b"+7776FU\n");
        // Asked for, but no move owed.
        w.set_reporting(true);
        assert!(w.reporting());
        w.report(b"info string stats nodes=1");
        assert_eq!(sent(&w), b"+7776FU\n");
        // Asked for, and a move owed.
        w.arm();
        w.report(b"info depth 1 multipv 1 score cp 0\ninfo depth 1 multipv 2 score cp -5\n");
        w.report_parts(&[b"info string ", b"stats nodes=1"]);
        w.send_reply(b"-3334FU");
        // After the reply, nothing more.
        w.report(b"info string ponder start");
        assert_eq!(
            sent(&w),
            &b"+7776FU\n\
               'info depth 1 multipv 1 score cp 0\n\
               'info depth 1 multipv 2 score cp -5\n\
               'info string stats nodes=1\n\
               -3334FU\n"[..]
        );
        // The report lines are not logged as sent; the log holds their text
        // as the notes it writes for them.
        #[cfg(not(miri))]
        assert_eq!(sent_lines(&tail), ["> +7776FU", "> -3334FU"]);
        w.set_reporting(false);
        assert!(!w.reporting());
        w.arm();
        w.report(b"info string stats nodes=1");
        w.send_reply(b"+2726FU");
        assert!(sent(&w).ends_with(b"-3334FU\n+2726FU\n"));
    }

    /// A report line waits for a keep-alive to let go of the connection
    /// rather than being dropped or landing inside it, and every line arrives
    /// whole and in order.
    #[cfg(feature = "verbose1")]
    #[test]
    fn report_lines_and_keep_alives_racing_never_interleave() {
        let (_turn, w) = wire();
        w.set_reporting(true);
        let rounds = if cfg!(miri) { 4 } else { 200 };
        for _ in 0..rounds {
            w.arm();
            std::thread::scope(|s| {
                let search = s.spawn(|| {
                    w.report(b"info depth 1\ninfo depth 2");
                    w.report(b"info string stats nodes=1");
                    w.send_reply(b"+7776FU");
                });
                while !search.is_finished() {
                    w.keep_alive(Duration::ZERO).unwrap();
                }
            });
            w.keep_alive(Duration::ZERO).unwrap();
            assert_eq!(
                w.state.load(Ordering::Relaxed) & !REPORT,
                0,
                "nothing held or owed"
            );
        }
        let out = sent(&w);
        let lines: Vec<&[u8]> = out
            .split(|&b| b == b'\n')
            .filter(|l| !l.is_empty())
            .collect();
        let round: [&[u8]; 4] = [
            b"'info depth 1",
            b"'info depth 2",
            b"'info string stats nodes=1",
            b"+7776FU",
        ];
        assert_eq!(lines.len(), 4 * rounds);
        for chunk in lines.chunks(4) {
            assert_eq!(chunk, round);
        }
    }
}
