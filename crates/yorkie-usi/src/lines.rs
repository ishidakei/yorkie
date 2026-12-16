//! Lines out of a byte stream that is read only when it is ready, so a read
//! takes what has arrived and never waits for the rest of a line.

use std::io::{self, Read};

/// What the buffer holds next.
pub enum Next {
    /// A complete line: its bounds in the buffer, without the line ending.
    Line(usize, usize),
    /// A line longer than the buffer, consumed to its end.
    TooLong,
    /// No complete line yet.
    Partial,
}

/// A fixed buffer of the bytes read so far, from which whole lines are taken.
pub struct LineBuf {
    buf: Box<[u8]>,
    start: usize,
    end: usize,
    /// Inside a line too long to hold, dropping bytes until its end.
    skipping: bool,
}

impl Default for LineBuf {
    /// An empty buffer that holds nothing: the placeholder left while a
    /// buffer's lines are being handled.
    fn default() -> Self {
        Self {
            buf: Box::default(),
            start: 0,
            end: 0,
            skipping: false,
        }
    }
}

impl LineBuf {
    pub fn new(capacity: usize) -> Self {
        Self {
            buf: vec![0; capacity].into_boxed_slice(),
            start: 0,
            end: 0,
            skipping: false,
        }
    }

    /// One read from `source` into the room left; how many bytes it gave, 0 at
    /// end of input.
    pub fn fill(&mut self, source: &mut impl Read) -> io::Result<usize> {
        if self.start > 0 {
            self.buf.copy_within(self.start..self.end, 0);
            self.end -= self.start;
            self.start = 0;
        }
        if self.end == self.buf.len() {
            self.skipping = true;
            self.end = 0;
        }
        loop {
            match source.read(&mut self.buf[self.end..]) {
                Ok(n) => {
                    self.end += n;
                    return Ok(n);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
    }

    /// The next complete line, taken out of the buffer.
    pub fn next_line(&mut self) -> Next {
        let Some(i) = self.buf[self.start..self.end]
            .iter()
            .position(|&b| b == b'\n')
        else {
            return Next::Partial;
        };
        let (from, mut to) = (self.start, self.start + i);
        self.start = to + 1;
        if std::mem::take(&mut self.skipping) {
            return Next::TooLong;
        }
        if to > from && self.buf[to - 1] == b'\r' {
            to -= 1;
        }
        Next::Line(from, to)
    }

    /// The bytes between `from` and `to`, as [`Self::next_line`] gave them.
    pub fn slice(&self, from: usize, to: usize) -> &[u8] {
        &self.buf[from..to]
    }

    /// Whether anything is buffered that is not yet a whole line.
    pub fn has_partial(&self) -> bool {
        self.end > self.start
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(buf: &mut LineBuf) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        loop {
            match buf.next_line() {
                Next::Line(a, b) => out.push(buf.slice(a, b).to_vec()),
                Next::TooLong => out.push(b"<too long>".to_vec()),
                Next::Partial => return out,
            }
        }
    }

    #[test]
    fn lines_come_whole_and_a_partial_one_waits() {
        let mut buf = LineBuf::new(64);
        let mut src: &[u8] = b"usi\r\nisready\npos";
        buf.fill(&mut src).unwrap();
        assert_eq!(lines(&mut buf), [b"usi".to_vec(), b"isready".to_vec()]);
        assert!(buf.has_partial());
        let mut src: &[u8] = b"ition startpos\n";
        buf.fill(&mut src).unwrap();
        assert_eq!(lines(&mut buf), [b"position startpos".to_vec()]);
    }

    #[test]
    fn a_line_longer_than_the_buffer_is_skipped_to_its_end() {
        let mut buf = LineBuf::new(8);
        let mut src: &[u8] = b"0123456789abcdef\nok\n";
        let mut all = Vec::new();
        while buf.fill(&mut src).unwrap() > 0 {
            all.extend(lines(&mut buf));
        }
        assert_eq!(all, [b"<too long>".to_vec(), b"ok".to_vec()]);
    }
}
