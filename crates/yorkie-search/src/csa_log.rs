//! The CSA client's log: every line it received and sent, each with a
//! timestamp, and the client's own notes, one line each, enough to reconstruct
//! a game afterwards.
//!
//! It lives in this crate rather than beside the client because the search
//! writes to it too: in a `csa` build with `verbose2`, the main worker's PV
//! lines go to this log as notes while it searches (the `pv_sink` module).

use std::fs::File;
use std::io::{self, Write};
#[cfg(any(test, feature = "capture"))]
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use yorkie_state::TextWriter;

/// Room one log line is composed in. A line wider than this is cut short.
pub const LOG_LINE_BYTES: usize = 4096;

/// Where the log goes.
pub enum Log {
    Stderr,
    File(File),
    /// Kept in memory for a test to read back.
    #[cfg(any(test, feature = "capture"))]
    Memory(Mutex<Vec<u8>>),
}

impl Log {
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
        // One write per line, so lines the two threads log never interleave.
        let _ = match self {
            Self::Stderr => io::stderr().lock().write_all(line),
            Self::File(f) => (&*f).write_all(line),
            #[cfg(any(test, feature = "capture"))]
            Self::Memory(m) => {
                m.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend_from_slice(line);
                Ok(())
            }
        };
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

    /// Everything logged so far.
    #[cfg(any(test, feature = "capture"))]
    pub fn bytes(&self) -> Vec<u8> {
        match self {
            Self::Memory(m) => m.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            _ => Vec::new(),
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
    fn a_line_is_stamped_tagged_and_ended() {
        let log = Log::Memory(Mutex::new(Vec::new()));
        log.note(&[b"engine ", b"ready"]);
        let text = log.bytes();
        assert_eq!(text.len(), 24 + " # engine ready\n".len());
        assert!(text.ends_with(b"Z # engine ready\n"));
    }
}
