//! `bench`: the engine's measurement command, run by the bridge as one limited
//! search per position, all in one game the client is given back from each
//! next position, so that its table carries from one position to the next.
//!
//! ```text
//! bench [ttSizeMB] [threads] [limit] [default|default:<i>|current|<fenFile>] [limitType]
//! ```
//!
//! The arguments are those of the reference engine's `bench`, with its
//! defaults; anything after the fifth is ignored, as the reference ignores it.
//! The table size is read and dropped: the table's size is fixed when the
//! engine is built. The thread count cannot reach the engine over its
//! connection, so a search runs on the workers the engine was built with, and
//! every run says so. Searches are bounded by `depth` or `nodes`; `movetime`
//! has no counterpart over the connection. `default:<i>` is the default list's
//! position `<i>` (from 0) alone. Each search ends when the engine's main
//! worker finishes its depth or its nodes.
//!
//! Each search ends in its `bestmove`, with the `info` line of the depth, node
//! count, score and variation the engine sent with its move, and the run in a
//! summary line, `bench: positions=<p> nodes=<n> time_ms=<t> nps=<r>`: the
//! positions searched, the sum of their node counts, the time they took and
//! `1000 * n / t`. When a position's move carried no node count (a book move,
//! or an engine that sends no comment), the run has no node total, and the
//! line has neither `nodes=` nor `nps=`.

use yorkie_state::TextWriter;
use yorkie_state::text::{atoi_i64, atoi_u64};

use crate::usi::Limit;

/// The default bench positions: the reference engine's, in its order.
pub const DEFAULT_POSITIONS: [&[u8]; 4] = [
    b"lnsgkgsnl/1r7/p1ppp1bpp/1p3pp2/7P1/2P6/PP1PPPP1P/1B3S1R1/LNSGKG1NL b - 9",
    b"l4S2l/4g1gs1/5p1p1/pr2N1pkp/4Gn3/PP3PPPP/2GPP4/1K7/L3r+s2L w BS2N5Pb 1",
    b"6n1l/2+S1k4/2lp4p/1np1B2b1/3PP4/1N1S3rP/1P2+pPP+p1/1p1G5/3KG2r1 b GSN2L4Pgs2p 1",
    b"l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
];

/// Where the positions come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source<'a> {
    Default,
    /// One position of the default list, named by `default:<i>`: its index.
    DefaultOne(usize),
    Current,
    File(&'a [u8]),
}

/// A `bench` line, read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bench<'a> {
    pub limit: Limit,
    pub source: Source<'a>,
    /// The thread count as given: read, and not passed on.
    pub threads: &'a [u8],
}

/// Why a `bench` line was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BenchError<'a> {
    InvalidTtSize(&'a [u8]),
    InvalidThreads(&'a [u8]),
    InvalidLimit(&'a [u8]),
    DepthOutOfRange(u64),
    UnsupportedLimitType(&'a [u8]),
    /// A `default:<i>` source whose `<i>` is not an index of the default list.
    NoSuchDefault(&'a [u8]),
}

impl BenchError<'_> {
    pub fn write_message(&self, out: &mut TextWriter<'_>) {
        match self {
            Self::InvalidTtSize(t) => out.bytes(b"invalid ttSizeMB `").bytes(t).bytes(b"`"),
            Self::InvalidThreads(t) => out.bytes(b"invalid threads `").bytes(t).bytes(b"`"),
            Self::InvalidLimit(t) => out.bytes(b"invalid limit `").bytes(t).bytes(b"`"),
            Self::DepthOutOfRange(n) => {
                out.bytes(b"depth limit out of range `").u64(*n).bytes(b"`")
            }
            Self::UnsupportedLimitType(t) => out
                .bytes(b"unsupported limit type `")
                .bytes(t)
                .bytes(b"` (supported through the USI bridge: depth, nodes)"),
            Self::NoSuchDefault(t) => out
                .bytes(b"no default position `")
                .bytes(t)
                .bytes(b"` (the default list has ")
                .u64(DEFAULT_POSITIONS.len() as u64)
                .bytes(b", from 0)"),
        };
    }
}

/// Read the arguments after `bench`.
pub fn parse(args: &[u8]) -> Result<Bench<'_>, BenchError<'_>> {
    let mut tokens = yorkie_state::text::tokens(args);
    let tt = tokens.next().unwrap_or(b"1024");
    let threads = tokens.next().unwrap_or(b"1");
    let limit = tokens.next().unwrap_or(b"15000");
    let source = tokens.next().unwrap_or(b"default");
    let kind = tokens.next().unwrap_or(b"movetime");
    if atoi_i64(tt).is_none() {
        return Err(BenchError::InvalidTtSize(tt));
    }
    if atoi_i64(threads).is_none() {
        return Err(BenchError::InvalidThreads(threads));
    }
    let n = atoi_u64(limit).ok_or(BenchError::InvalidLimit(limit))?;
    let limit = match kind {
        b"depth" => Limit::Depth(u32::try_from(n).map_err(|_| BenchError::DepthOutOfRange(n))?),
        b"nodes" => Limit::Nodes(n),
        _ => return Err(BenchError::UnsupportedLimitType(kind)),
    };
    let source = match source {
        b"default" => Source::Default,
        b"current" => Source::Current,
        one if one.starts_with(b"default:") => {
            let index = &one[b"default:".len()..];
            let i = atoi_u64(index)
                .and_then(|i| usize::try_from(i).ok())
                .filter(|&i| i < DEFAULT_POSITIONS.len());
            let Some(i) = i else {
                return Err(BenchError::NoSuchDefault(index));
            };
            Source::DefaultOne(i)
        }
        path => Source::File(path),
    };
    Ok(Bench {
        limit,
        source,
        threads,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_engine_defaults_fill_what_the_line_leaves_out() {
        assert_eq!(
            parse(b"1024 1 13 default depth"),
            Ok(Bench {
                limit: Limit::Depth(13),
                source: Source::Default,
                threads: b"1",
            })
        );
        assert_eq!(
            parse(b""),
            Err(BenchError::UnsupportedLimitType(b"movetime"))
        );
        assert_eq!(parse(b"x"), Err(BenchError::InvalidTtSize(b"x")));
        assert_eq!(
            parse(b"16 1 5000 current nodes"),
            Ok(Bench {
                limit: Limit::Nodes(5000),
                source: Source::Current,
                threads: b"1",
            })
        );
    }

    #[test]
    fn the_thread_count_is_kept_as_given() {
        assert_eq!(
            parse(b"16 8 5 default depth").map(|b| b.threads),
            Ok(&b"8"[..])
        );
        assert_eq!(
            parse(b"16 x 5 default depth"),
            Err(BenchError::InvalidThreads(b"x"))
        );
    }

    #[test]
    fn arguments_past_the_fifth_are_ignored() {
        assert_eq!(
            parse(b"16 1 5 default depth first"),
            parse(b"16 1 5 default depth")
        );
    }

    #[test]
    fn a_default_index_names_one_default_position() {
        for i in 0..DEFAULT_POSITIONS.len() {
            let mut bytes = [0u8; 32];
            let mut arg = TextWriter::new(&mut bytes);
            arg.bytes(b"16 1 5 default:").u64(i as u64).bytes(b" depth");
            assert_eq!(
                parse(arg.as_bytes()).map(|b| b.source),
                Ok(Source::DefaultOne(i))
            );
        }
        for bad in [&b"4"[..], b"", b"x", b"-1"] {
            let mut bytes = [0u8; 32];
            let mut arg = TextWriter::new(&mut bytes);
            arg.bytes(b"16 1 5 default:").bytes(bad).bytes(b" depth");
            assert_eq!(
                parse(arg.as_bytes()).map(|b| b.source),
                Err(BenchError::NoSuchDefault(bad))
            );
        }
        let mut bytes = [0u8; 256];
        let mut out = TextWriter::new(&mut bytes);
        BenchError::NoSuchDefault(b"4").write_message(&mut out);
        assert_eq!(
            out.as_bytes(),
            b"no default position `4` (the default list has 4, from 0)"
        );
    }
}
