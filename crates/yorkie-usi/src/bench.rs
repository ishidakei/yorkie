//! `bench`: the engine's measurement command, run by the bridge as one limited
//! search per position, all in one game the client is given back from each
//! next position, so that its table carries from one position to the next as
//! in the engine's own `bench`.
//!
//! ```text
//! bench [ttSizeMB] [threads] [limit] [default|default:<i>|current|<fenFile>] [limitType] [stop]
//! ```
//!
//! The arguments are the engine's own, with its defaults. The table size is
//! read and dropped, as the engine drops it: the table's size is fixed when
//! the engine is built. The thread count cannot reach the engine over its
//! connection, so a search runs on the workers the engine was built with, and
//! every run says so. Searches are bounded by `depth` or `nodes`; `movetime`
//! has no counterpart over the connection. `default:<i>` is the default list's
//! position `<i>` (from 0) alone. `stop` is `main` (the default): a search over
//! the connection ends when the engine's main worker finishes, so `first`,
//! which ends it at whichever worker finishes first, is refused.

use yorkie_state::TextWriter;
use yorkie_state::text::{atoi_i64, atoi_u64};

use crate::usi::Limit;

/// The engine's default bench positions, in its order.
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
    /// One position of the default list, named by `default:<i>`.
    DefaultOne(&'static [u8]),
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
    /// `stop first`, which the connection cannot ask for.
    StopFirst,
    /// A `stop` argument other than `main` or `first`.
    UnsupportedStop(&'a [u8]),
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
            Self::StopFirst => out.bytes(
                b"stop `first` is not available through the USI bridge: a search over the \
                  connection ends when the engine's main worker finishes; no search started",
            ),
            Self::UnsupportedStop(t) => out
                .bytes(b"unsupported stop `")
                .bytes(t)
                .bytes(b"` (supported through the USI bridge: main)"),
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
    match tokens.next().unwrap_or(b"main") {
        b"main" => {}
        b"first" => return Err(BenchError::StopFirst),
        other => return Err(BenchError::UnsupportedStop(other)),
    }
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
            let sfen = atoi_u64(index)
                .and_then(|i| usize::try_from(i).ok())
                .and_then(|i| DEFAULT_POSITIONS.get(i));
            let Some(sfen) = sfen else {
                return Err(BenchError::NoSuchDefault(index));
            };
            Source::DefaultOne(sfen)
        }
        path => Source::File(path),
    };
    Ok(Bench {
        limit,
        source,
        threads,
    })
}

/// The items the statistics line of every search of a run adds up to: what the
/// engine prints after its summary line, from the per-search lines.
///
/// Every item that counts something is summed; `alloc`, which the engine
/// leaves off the totals, and the marks of a single search's value are not.
#[derive(Default)]
pub struct Totals {
    items: Vec<(Vec<u8>, u64)>,
}

/// The items a total leaves out: the allocation count and a value's marks.
const NOT_SUMMED: [&[u8]; 6] = [
    b"alloc",
    b"pathdep",
    b"pathdep_plies",
    b"pathdep_open",
    b"declrule",
    b"movelimit",
];

impl Totals {
    /// Add the items of one statistics line, `info string stats …`.
    pub fn add(&mut self, line: &[u8]) {
        let items = line.strip_prefix(b"info string stats").unwrap_or(line);
        for item in yorkie_state::text::tokens(items) {
            let Some(eq) = item.iter().position(|&b| b == b'=') else {
                continue;
            };
            let (key, value) = (&item[..eq], &item[eq + 1..]);
            let Some(value) = atoi_u64(value) else {
                continue;
            };
            if NOT_SUMMED.contains(&key) {
                continue;
            }
            match self.items.iter_mut().find(|(k, _)| k == key) {
                Some((_, total)) if key.ends_with(b"_peak") => *total = (*total).max(value),
                Some((_, total)) => *total += value,
                None => self.items.push((key.to_vec(), value)),
            }
        }
    }

    /// A count summed so far.
    pub fn get(&self, key: &[u8]) -> u64 {
        self.items
            .iter()
            .find(|(k, _)| k == key)
            .map_or(0, |(_, v)| *v)
    }

    /// The totals line, or nothing when no search reported a count.
    pub fn write_line(&self, out: &mut TextWriter<'_>) -> bool {
        if self.items.is_empty() {
            return false;
        }
        out.bytes(b"info string stats");
        for (key, value) in &self.items {
            out.byte(b' ').bytes(key).byte(b'=').u64(*value);
        }
        true
    }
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
    fn the_stop_argument_is_main_and_first_is_refused() {
        assert!(parse(b"16 1 5 default depth").is_ok());
        assert!(parse(b"16 1 5 default depth main").is_ok());
        assert_eq!(
            parse(b"16 1 5 default depth first"),
            Err(BenchError::StopFirst)
        );
        assert_eq!(
            parse(b"16 1 5 default depth last"),
            Err(BenchError::UnsupportedStop(b"last"))
        );
        let mut bytes = [0u8; 256];
        let mut out = TextWriter::new(&mut bytes);
        BenchError::UnsupportedStop(b"last").write_message(&mut out);
        assert_eq!(
            out.as_bytes(),
            b"unsupported stop `last` (supported through the USI bridge: main)"
        );
    }

    #[test]
    fn a_default_index_names_one_default_position() {
        for (i, sfen) in DEFAULT_POSITIONS.iter().enumerate() {
            let mut bytes = [0u8; 32];
            let mut arg = TextWriter::new(&mut bytes);
            arg.bytes(b"16 1 5 default:").u64(i as u64).bytes(b" depth");
            assert_eq!(
                parse(arg.as_bytes()).map(|b| b.source),
                Ok(Source::DefaultOne(sfen))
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

    #[test]
    fn totals_sum_the_counts_and_leave_out_alloc_and_marks() {
        let mut t = Totals::default();
        t.add(b"info string stats alloc=3 nodes=100 evals=40 pathdep=1 pathdep_plies=2,4");
        t.add(b"info string stats alloc=5 nodes=50 tt_update=7");
        let mut bytes = [0u8; 256];
        let mut out = TextWriter::new(&mut bytes);
        assert!(t.write_line(&mut out));
        assert_eq!(
            out.as_bytes(),
            b"info string stats nodes=150 evals=40 tt_update=7"
        );
        assert_eq!(t.get(b"nodes"), 150);
    }

    /// The positions are the engine's: its source is read for them.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_default_positions_are_the_engines() {
        let text = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../yorkie-protocol/src/bench.rs"
        ))
        .expect("the engine's bench source");
        let block = &text[text.find("pub const BENCH_DEFAULT_POSITIONS").unwrap()..];
        let block = &block[..block.find("\n];").unwrap()];
        let engine: Vec<&str> = block
            .split("b\"")
            .skip(1)
            .map(|s| &s[..s.find('"').unwrap()])
            .collect();
        let ours: Vec<&str> = DEFAULT_POSITIONS
            .iter()
            .map(|p| std::str::from_utf8(p).unwrap())
            .collect();
        assert_eq!(ours, engine);
    }
}
