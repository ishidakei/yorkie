//! The CSA client's log: every line it received and sent, each with a
//! timestamp, and the client's own notes, one line each, enough to reconstruct
//! a game afterwards.
//!
//! It lives in this crate rather than beside the client because the search
//! writes to it too: in a `csa` build with `verbose2`, the main worker's PV
//! lines go to this log as notes while it searches (the `pv_sink` module).

use std::fs::File;
use std::io::{self, Write};
use std::mem::ManuallyDrop;
use std::os::fd::{AsRawFd as _, FromRawFd as _, IntoRawFd as _};
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use yorkie_state::TextWriter;

/// Room one log line is composed in. A line wider than this is cut short.
pub const LOG_LINE_BYTES: usize = 4096;

/// The client's log. A process runs one client, so it has one log, and each
/// writer names this static: the client's session and connection, and the
/// search's PV sink. It writes to standard error until the client hands it a
/// file ([`Log::to_file`]), before any thread logs.
pub static LOG: Log = Log(AtomicI32::new(NO_FILE));

/// Where the log goes: the descriptor of the file it writes to, or `NO_FILE`
/// while it writes to standard error. The log owns the descriptor and never
/// closes it: the file is the log's for the rest of the process.
pub struct Log(AtomicI32);

/// [`Log`]'s descriptor while the log has no file.
const NO_FILE: i32 = -1;

impl Log {
    /// Write to `file` from now on; it stays open for the rest of the process.
    /// The client hands its log one file, once, before anything is logged.
    pub fn to_file(&self, file: File) {
        let old = self.0.swap(file.into_raw_fd(), Ordering::Release);
        debug_assert_eq!(old, NO_FILE, "the log is handed one file");
    }

    /// One log line: the time, a tag saying what the line is (`<` received,
    /// `>` sent, `#` a note of the client's own) and the line.
    pub fn line(&self, tag: u8, parts: &[&[u8]]) {
        let mut bytes = [0u8; LOG_LINE_BYTES];
        let mut out = TextWriter::new(&mut bytes);
        // Miri's isolation withholds the wall clock, so a test run under it
        // stamps every line with the epoch.
        #[cfg(not(miri))]
        let now = SystemTime::now();
        #[cfg(miri)]
        let now = UNIX_EPOCH;
        write_timestamp(&mut out, now);
        out.byte(b' ').byte(tag).byte(b' ');
        for part in parts {
            out.bytes(part);
        }
        // The line ending is kept even when the line was cut short.
        let len = out.len().min(LOG_LINE_BYTES - 1);
        bytes[len] = b'\n';
        let line = &bytes[..=len];
        // One write per line, straight to the descriptor, so lines the two
        // threads log never interleave and neither waits for the other: a
        // line fits in what the kernel writes whole to a file opened for
        // appending, or to a pipe.
        let raw = match self.0.load(Ordering::Acquire) {
            NO_FILE => io::stderr().as_raw_fd(),
            raw => raw,
        };
        // SAFETY: `raw` is standard error, or the descriptor `to_file` took
        // over from its `File`; nothing closes either, and the `File` made here
        // is never dropped.
        let file = ManuallyDrop::new(unsafe { File::from_raw_fd(raw) });
        let _ = (&*file).write_all(line);
    }

    /// A note of the client's own.
    pub fn note(&self, parts: &[&[u8]]) {
        self.line(b'#', parts);
    }

    /// Each line of `text` as a note — for the statistics and PV lines, which
    /// are rendered as the USI engine renders them.
    #[cfg(feature = "verbose1")]
    pub fn notes(&self, text: &[u8]) {
        for line in text.split(|&b| b == b'\n') {
            if !line.is_empty() {
                self.note(&[line]);
            }
        }
    }
}

/// Append `now` as UTC to the millisecond, `2026-11-27T12:34:56.789Z`.
fn write_timestamp(out: &mut TextWriter<'_>, now: SystemTime) {
    let since = now.duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = since.as_secs();
    let (y, m, d) = civil_from_days((secs / 86_400) as i64);
    let in_day = secs % 86_400;
    out.u64_padded(y as u64, 4)
        .byte(b'-')
        .u64_padded(m, 2)
        .byte(b'-')
        .u64_padded(d, 2)
        .byte(b'T')
        .u64_padded(in_day / 3600, 2)
        .byte(b':')
        .u64_padded(in_day / 60 % 60, 2)
        .byte(b':')
        .u64_padded(in_day % 60, 2)
        .byte(b'.')
        .u64_padded(u64::from(since.subsec_millis()), 3)
        .byte(b'Z');
}

/// The proleptic Gregorian date `days` after 1970-01-01.
fn civil_from_days(days: i64) -> (i64, u64, u64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u64;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u64;
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

/// What this test binary's [`LOG`] writes, read back.
///
/// The first use hands the log a file, as the client does, and keeps a second
/// handle on it to read with; the file's name is removed at once, so nothing is
/// left behind. Every test of the binary writes to the one log, and under
/// `cargo test` they run as threads of one process, so a test reads only what
/// was written since its [`Tail::here`] and picks out its own lines. Miri's
/// isolation has no files, so the tests that read the log do not run under it.
#[cfg(test)]
pub(crate) mod tail {
    use std::fs::File;
    use std::os::unix::fs::FileExt as _;
    use std::sync::OnceLock;

    fn reader() -> &'static File {
        static READER: OnceLock<File> = OnceLock::new();
        READER.get_or_init(|| {
            let path = std::env::temp_dir()
                .join(format!("yorkie-search-csa-log-test-{}", std::process::id()));
            let file = File::create(&path).expect("create the test log");
            let reader = File::open(&path).expect("open the test log");
            let _ = std::fs::remove_file(&path);
            super::LOG.to_file(file);
            reader
        })
    }

    /// Where the log stood when the test started reading it.
    pub(crate) struct Tail(u64);

    impl Tail {
        pub(crate) fn here() -> Self {
            Self(reader().metadata().expect("test log size").len())
        }

        /// Every line written since [`Self::here`].
        pub(crate) fn text(&self) -> String {
            let file = reader();
            let end = file.metadata().expect("test log size").len();
            let mut buf = vec![0u8; (end - self.0) as usize];
            file.read_exact_at(&mut buf, self.0)
                .expect("read the test log");
            String::from_utf8(buf).expect("ASCII")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamps_are_utc_to_the_millisecond() {
        let mut bytes = [0u8; 64];
        let mut out = TextWriter::new(&mut bytes);
        let t = UNIX_EPOCH + std::time::Duration::from_millis(1_795_000_496_789);
        write_timestamp(&mut out, t);
        assert_eq!(out.as_bytes(), b"2026-11-18T11:14:56.789Z");
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(19_782), (2024, 2, 29));
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_line_is_stamped_tagged_and_ended() {
        let tail = tail::Tail::here();
        LOG.note(&[b"engine ", b"ready, ", b"stamped and tagged"]);
        let text = tail.text();
        let line = text
            .split_inclusive('\n')
            .find(|l| l.ends_with(" # engine ready, stamped and tagged\n"))
            .expect("the note is logged");
        assert_eq!(
            line.len(),
            24 + " # engine ready, stamped and tagged\n".len()
        );
        assert_eq!(&line[23..24], "Z");
    }
}
