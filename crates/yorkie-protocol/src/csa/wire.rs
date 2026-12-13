//! The connection's sending half and the client's log.
//!
//! [`Wire`] is the one place a line is sent from, by the session's thread and
//! by the search thread replying with a move alike. Every line goes out whole
//! in one write by the one thread that holds the connection at the time, so a
//! keep-alive can never land inside a move; neither thread ever waits for the
//! other to let go of it (the `Wire` type says how). A move is sent only while
//! one is owed ([`Wire::arm`]): a search stopped because its game ended still
//! replies, and that reply must not reach a server that has moved on.
//!
//! In a `verbose2` build a move the search chose carries the search's
//! evaluation and principal variation as a comment on the same line (the
//! `comment` module beside this one). The comment is composed before the line is written,
//! so the move and its comment go out in the one write.
//!
//! [`LOG`] is the record of the exchange: every line received and sent, each
//! with a timestamp, and the client's own notes, one line each, enough to
//! reconstruct a game afterwards. The password never reaches it. The log is
//! the search crate's, because in a `verbose2` build the search writes its PV
//! lines to it as well.

use std::cell::UnsafeCell;
use std::io::{self, Write};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

pub(crate) use yorkie_search::csa_log::{LOG, LOG_LINE_BYTES};
use yorkie_state::{CsaMoveBuf, TextWriter};
#[cfg(feature = "verbose2")]
use yorkie_state::{Move, Position};
#[cfg(feature = "verbose2")]
use yorkie_storage::Value;

#[cfg(feature = "verbose2")]
use super::comment::{COMMENT_BYTES, Commentary};
use crate::engine::Reply;

/// Room a `LOGIN` is composed in: a name and a password, each bounded by
/// [`MAX_CREDENTIAL_BYTES`].
const LOGIN_LINE_BYTES: usize = 2 * MAX_CREDENTIAL_BYTES + 16;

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

// A sent line, comment included, is logged whole.
const _: () = assert!(SEND_LINE_BYTES + 64 <= LOG_LINE_BYTES);

/// The longest login name or password accepted.
pub(crate) const MAX_CREDENTIAL_BYTES: usize = 256;

/// [`Wire::state`]: a move is owed, and the next reply the engine gives is sent.
const OWED: u32 = 1;
/// [`Wire::state`]: the session's thread holds the connection, to send a
/// keep-alive.
const KEEP_ALIVE: u32 = 2;
/// [`Wire::state`]: the sender of the owed reply holds the connection.
const REPLY: u32 = 4;
/// [`Wire::state`]: the owed reply is in [`Wire::mail`], left there for the
/// keep-alive's sender to send.
const MAILED: u32 = 8;
/// [`Wire::state`]: a write to the connection failed, and it is taken as lost.
const BROKEN: u32 = 16;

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
///   `KEEP_ALIVE`. The sender of the owed reply holds them under `REPLY`.
///   Either bit is taken by a compare-and-swap that succeeds only while
///   neither is set, so at most one thread holds the connection.
/// - Neither thread waits for the other to let go of it. A keep-alive that
///   finds `REPLY` set is not sent: a line is going out anyway. A reply that
///   finds `KEEP_ALIVE` set is left in `mail`, and the compare-and-swap that
///   settles the debt also sets `MAILED`; the session's thread sends whatever
///   it finds mailed before it clears `KEEP_ALIVE`, and the clear is a
///   compare-and-swap that fails while `MAILED` is set, so a mailed reply is
///   never left behind.
/// - `mail` is the reply's sender's until it sets `MAILED`, and the session's
///   until it clears it; the next reply's sender writes it only after the next
///   [`Self::arm`], which the session's thread makes after that clear.
/// - The commentary is the session's while no search runs (it begins the
///   comment before it starts the search), and the search thread's from its
///   start until it has sent its reply. The session touches it again only
///   after it has joined that thread.
///
/// Each bit that hands something over is set with a release and read with an
/// acquire, so what was written before is seen whole.
pub(crate) struct Wire<W> {
    /// `OWED`, `KEEP_ALIVE`, `REPLY`, `MAILED` and `BROKEN`.
    state: AtomicU32,
    conn: UnsafeCell<Conn<W>>,
    /// A reply left for the keep-alive's sender.
    mail: UnsafeCell<Line>,
    /// What the comment on the owed move is composed from.
    #[cfg(feature = "verbose2")]
    commentary: UnsafeCell<Commentary>,
}

// SAFETY: the cells are touched only by the thread `Wire` gives them to at the
// time, and the connection may be moved between threads.
unsafe impl<W: Send> Sync for Wire<W> {}

impl<W: Write> Wire<W> {
    /// A wire with nothing to send to yet. A constant, so the client's wire
    /// can be a `static`.
    pub(crate) const fn new() -> Self {
        Self {
            state: AtomicU32::new(0),
            conn: UnsafeCell::new(Conn {
                out: None,
                last_sent: None,
            }),
            mail: UnsafeCell::new(Line::new()),
            #[cfg(feature = "verbose2")]
            commentary: UnsafeCell::new(Commentary::new()),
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
    pub(crate) fn attach(&self, out: W) {
        // SAFETY: the client attaches a connection between searches.
        let conn = unsafe { self.session_conn() };
        conn.out = Some(out);
        conn.last_sent = Some(Instant::now());
        self.state.fetch_and(!BROKEN, Ordering::Relaxed);
    }

    /// Stop sending to the connection, which is lost, and hand it back to be
    /// closed. No move is owed across the gap: a reply the engine gives before
    /// the next connection is attached and a move is owed again is dropped.
    pub(crate) fn detach(&self) -> Option<W> {
        self.state.fetch_and(!(OWED | BROKEN), Ordering::Relaxed);
        // SAFETY: the client detaches the connection once it has joined the
        // search.
        unsafe { self.session_conn() }.out.take()
    }

    /// Whether a write to the connection has failed since it was attached.
    pub(crate) fn is_broken(&self) -> bool {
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
    pub(crate) fn send(&self, line: &[u8]) -> io::Result<()> {
        let result = self.write_now(line);
        LOG.line(b'>', &[line]);
        result
    }

    /// Send `LOGIN <name> <password>`, logging it with the password masked.
    pub(crate) fn send_login(&self, name: &[u8], password: &[u8]) -> io::Result<()> {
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
    pub(crate) fn arm(&self) {
        self.state.fetch_or(OWED, Ordering::Release);
    }

    /// No move is owed any more; a reply that arrives now is dropped.
    pub(crate) fn disarm(&self) {
        self.state.fetch_and(!OWED, Ordering::Relaxed);
    }

    /// The owed move is played from `root`; the lines the search reports from
    /// now on are what its comment is made of. The session's thread calls
    /// this before it starts the search.
    #[cfg(feature = "verbose2")]
    pub(crate) fn comment_from(&self, root: &Position) {
        // SAFETY: no search runs, so the commentary is the session's.
        unsafe { (*self.commentary.get()).begin(root) };
    }

    /// The search reported its first line: `score` from the side to move at
    /// the root, and the variation, the root move first. The search thread
    /// calls this before its reply.
    #[cfg(feature = "verbose2")]
    pub(crate) fn report_line(&self, score: Value, pv: &[Move]) {
        // SAFETY: the commentary is the search thread's until its reply.
        unsafe { (*self.commentary.get()).report(score, pv) };
    }

    /// The reply about to be sent was not searched, and carries no comment.
    /// The search thread calls this before its reply.
    #[cfg(feature = "verbose2")]
    pub(crate) fn forget_line(&self) {
        // SAFETY: as for `report_line`.
        unsafe { (*self.commentary.get()).forget() };
    }

    /// `text`, the reply's own, followed by the comment the reply carries,
    /// composed in `line`.
    #[cfg(feature = "verbose2")]
    fn commented<'a>(
        &self,
        reply: Reply,
        text: &'a [u8],
        line: &'a mut [u8; SEND_LINE_BYTES],
    ) -> &'a [u8] {
        let Reply::BestMove { mv } = reply else {
            return text;
        };
        let mut out = TextWriter::new(line);
        out.bytes(text);
        // The line feed the send adds needs its byte.
        // SAFETY: the reply is composed by the thread the commentary is given
        // to: the search thread before its reply, or the session's thread when
        // no search runs.
        unsafe { (*self.commentary.get()).write(mv, &mut out, SEND_LINE_BYTES - 1) };
        let len = out.len();
        &line[..len]
    }

    /// Send the engine's reply, if a move is owed.
    pub(crate) fn send_reply(&self, reply: Reply) {
        let mut buf = CsaMoveBuf::new();
        let text: &[u8] = match reply {
            Reply::BestMove { mv } => buf.format(mv),
            Reply::Resign => b"%TORYO",
            Reply::Win => b"%KACHI",
        };
        #[cfg(feature = "verbose2")]
        let mut line = [0u8; SEND_LINE_BYTES];
        #[cfg(feature = "verbose2")]
        let text = self.commented(reply, text, &mut line);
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

    /// Send a bare line feed if nothing has been sent for `idle`. The session's
    /// thread calls this between the lines it reads, a search running or not.
    pub(crate) fn keep_alive(&self, idle: Duration) -> io::Result<()> {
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
pub(crate) fn write_io_error(what: &[u8], e: &io::Error) {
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
    use std::fs::File;
    use std::os::unix::fs::FileExt as _;
    use std::sync::{Mutex, MutexGuard, OnceLock};

    use yorkie_state::{Position, parse_usi_move};

    /// What [`LOG`] writes in this test binary, read back.
    ///
    /// The first use hands the log a file, as the client does, and keeps a
    /// second handle on it to read with; the file's name is removed at once,
    /// so nothing is left behind. Miri's isolation has no files, so under Miri
    /// the tests check what was sent and not what was logged.
    #[cfg(not(miri))]
    struct Tail(u64);

    #[cfg(not(miri))]
    impl Tail {
        fn reader() -> &'static File {
            static READER: OnceLock<File> = OnceLock::new();
            READER.get_or_init(|| {
                let path = std::env::temp_dir().join(format!(
                    "yorkie-protocol-csa-log-test-{}",
                    std::process::id()
                ));
                let file = File::create(&path).expect("create the test log");
                let reader = File::open(&path).expect("open the test log");
                let _ = std::fs::remove_file(&path);
                LOG.to_file(file);
                reader
            })
        }

        /// From where the log stands now.
        fn here() -> Self {
            Self(Self::reader().metadata().expect("test log size").len())
        }

        /// The lines logged since [`Self::here`], each without its timestamp.
        fn lines(&self) -> Vec<String> {
            let file = Self::reader();
            let end = file.metadata().expect("test log size").len();
            let mut buf = vec![0u8; (end - self.0) as usize];
            file.read_exact_at(&mut buf, self.0)
                .expect("read the test log");
            String::from_utf8(buf)
                .expect("ASCII")
                .lines()
                .map(|l| l[25..].to_owned())
                .collect()
        }

        /// The lines logged as sent since [`Self::here`].
        fn sent_lines(&self) -> Vec<String> {
            let mut lines = self.lines();
            lines.retain(|l| l.starts_with("> "));
            lines
        }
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
            assert!(!tail.lines().iter().any(|l| l.contains("s3cret-pass")));
            assert_eq!(tail.sent_lines(), ["> LOGIN me ********"]);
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
        assert_eq!(tail.sent_lines(), ["> LOGIN me ********"]);
    }

    /// A build without `verbose2` reports no score and no variation, so every
    /// reply goes out as the bare protocol line.
    #[cfg(not(feature = "verbose2"))]
    #[test]
    fn without_verbose2_a_reply_is_the_bare_protocol_line() {
        let (_turn, w) = wire();
        #[cfg(not(miri))]
        let tail = Tail::here();
        let pos = Position::startpos();
        let mv = parse_usi_move(b"7g7f", &pos).unwrap();
        for reply in [Reply::BestMove { mv }, Reply::Resign, Reply::Win] {
            w.arm();
            w.send_reply(reply);
        }
        assert_eq!(sent(&w), b"+7776FU\n%TORYO\n%KACHI\n");
        #[cfg(not(miri))]
        assert_eq!(tail.sent_lines(), ["> +7776FU", "> %TORYO", "> %KACHI"]);
    }

    #[cfg(feature = "verbose2")]
    fn usi_moves(pos: &Position, usi: &[&str]) -> Vec<Move> {
        let mut pos = pos.clone();
        usi.iter()
            .map(|t| {
                let m = parse_usi_move(t.as_bytes(), &pos).unwrap();
                let _ = pos.do_move(m);
                m
            })
            .collect()
    }

    #[cfg(feature = "verbose2")]
    #[test]
    fn a_searched_move_carries_its_comment_in_the_same_line_and_the_log() {
        let (_turn, w) = wire();
        #[cfg(not(miri))]
        let tail = Tail::here();
        let root = Position::startpos();
        let pv = usi_moves(&root, &["7g7f", "3c3d", "2g2f"]);
        w.arm();
        w.comment_from(&root);
        w.report_line(90, &pv);
        w.send_reply(Reply::BestMove { mv: pv[0] });
        assert_eq!(sent(&w), b"+7776FU,'* 100 -3334FU +2726FU\n");
        #[cfg(not(miri))]
        assert_eq!(tail.sent_lines(), ["> +7776FU,'* 100 -3334FU +2726FU"]);
    }

    #[cfg(feature = "verbose2")]
    #[test]
    fn resigning_declaring_and_a_book_move_carry_no_comment() {
        let (_turn, w) = wire();
        let root = Position::startpos();
        let pv = usi_moves(&root, &["7g7f", "3c3d"]);
        for reply in [Reply::Resign, Reply::Win] {
            w.arm();
            w.comment_from(&root);
            w.report_line(90, &pv);
            w.send_reply(reply);
        }
        // A book move, even one a stale line happens to start with.
        w.arm();
        w.comment_from(&root);
        w.report_line(90, &pv);
        w.forget_line();
        w.send_reply(Reply::BestMove { mv: pv[0] });
        // And a move with no line reported since it came to be owed.
        w.arm();
        w.comment_from(&root);
        w.send_reply(Reply::BestMove { mv: pv[0] });
        assert_eq!(sent(&w), b"%TORYO\n%KACHI\n+7776FU\n+7776FU\n");
    }

    #[cfg(feature = "verbose2")]
    #[test]
    fn the_longest_comment_fits_one_sent_line() {
        let (_turn, w) = wire();
        #[cfg(not(miri))]
        let tail = Tail::here();
        let root = Position::startpos();
        let shuffle = ["2h3h", "8b7b", "3h2h", "7b8b"];
        let usi: Vec<&str> = shuffle.iter().copied().cycle().take(1000).collect();
        let pv = usi_moves(&root, &usi);
        w.arm();
        w.comment_from(&root);
        w.report_line(0, &pv);
        w.send_reply(Reply::BestMove { mv: pv[0] });
        let line = sent(&w);
        assert!(line.len() <= SEND_LINE_BYTES);
        assert!(line.starts_with(b"+2838HI,'* 0 -8272HI +3828HI"));
        assert_eq!(line.iter().filter(|&&b| b == b'\n').count(), 1);
        // The log holds the whole line.
        #[cfg(not(miri))]
        {
            let line = String::from_utf8(line).expect("ASCII");
            assert_eq!(tail.sent_lines(), [format!("> {}", line.trim_end())]);
        }
    }

    #[test]
    fn a_reply_goes_out_only_while_a_move_is_owed() {
        let (_turn, w) = wire();
        let pos = Position::startpos();
        let mv = parse_usi_move(b"7g7f", &pos).unwrap();
        w.send_reply(Reply::BestMove { mv });
        assert_eq!(sent(&w), b"");
        w.arm();
        w.send_reply(Reply::BestMove { mv });
        // Only one reply per arming.
        w.send_reply(Reply::BestMove { mv });
        assert_eq!(sent(&w), b"+7776FU\n");
        w.arm();
        w.disarm();
        w.send_reply(Reply::Resign);
        w.arm();
        w.send_reply(Reply::Resign);
        assert_eq!(sent(&w), b"+7776FU\n%TORYO\n");
    }

    #[test]
    fn a_reply_that_finds_a_keep_alive_sending_is_sent_by_it() {
        let (_turn, w) = wire();
        let pos = Position::startpos();
        let mv = parse_usi_move(b"7g7f", &pos).unwrap();
        w.arm();
        // The session's thread is inside a keep-alive.
        w.state.fetch_or(KEEP_ALIVE, Ordering::Relaxed);
        w.send_reply(Reply::BestMove { mv });
        assert_eq!(w.state.load(Ordering::Relaxed) & (OWED | MAILED), MAILED);
        w.state.fetch_and(!KEEP_ALIVE, Ordering::Relaxed);
        assert_eq!(sent(&w), b"", "the reply waits in the mailbox");
        // Not idle long enough for a line feed of its own, but the mailed
        // reply goes out before the keep-alive lets go of the connection.
        w.keep_alive(std::time::Duration::from_secs(3600)).unwrap();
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
        let pos = Position::startpos();
        let mv = parse_usi_move(b"7g7f", &pos).unwrap();
        let rounds = if cfg!(miri) { 4 } else { 500 };
        for _ in 0..rounds {
            w.arm();
            std::thread::scope(|s| {
                let reply = s.spawn(|| w.send_reply(Reply::BestMove { mv }));
                while !reply.is_finished() {
                    w.keep_alive(std::time::Duration::ZERO).unwrap();
                }
            });
            // Whatever the race left in the mailbox goes out here.
            w.keep_alive(std::time::Duration::ZERO).unwrap();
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
        w.send_reply(Reply::Win);
        // The declaration is the reply the arming owed; nothing follows it.
        w.send_reply(Reply::Resign);
        assert_eq!(sent(&w), b"%KACHI\n");
    }

    #[test]
    fn a_keep_alive_is_a_bare_line_and_only_after_the_idle_time() {
        let (_turn, w) = wire();
        w.keep_alive(std::time::Duration::from_secs(3600)).unwrap();
        assert_eq!(sent(&w), b"");
        w.keep_alive(std::time::Duration::ZERO).unwrap();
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
        w.send_reply(Reply::Resign);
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
        w.send_reply(Reply::Resign);
        assert_eq!(sent(&w), b"");
    }
}
