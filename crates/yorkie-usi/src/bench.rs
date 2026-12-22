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
//! After the summary line and the totals of the statistics lines comes, for an
//! engine built with `dupstats` and `verbose3`, the breakdown of how its
//! parallel workers repeated each other's work ([`Breakdown`]).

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
        let items = line.trim_prefix(b"info string stats");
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
    #[expect(
        clippy::needless_range_loop,
        reason = "each item is named by its path where it is read, not held by an iterator over it"
    )]
    pub fn write_line(&self, out: &mut TextWriter<'_>) -> bool {
        if self.items.is_empty() {
            return false;
        }
        out.bytes(b"info string stats");
        for i in 0..self.items.len() {
            out.byte(b' ')
                .bytes(&self.items[i].0)
                .byte(b'=')
                .u64(self.items[i].1);
        }
        true
    }
}

/// What every breakdown line the engine reports starts with.
pub const BREAKDOWN_LEAD: &[u8] = b"dupstats ";

/// The breakdown of a `bench` run on an engine built with `dupstats` and
/// `verbose3`, gathered from the lines the engine reports before each move
/// (each after [`BREAKDOWN_LEAD`]) and printed after the run's totals.
///
/// The engine reports, for each search: `posstats<items>`, its search counts
/// without the allocations; its `duphist` histogram lines; each worker's
/// `iter worker=<w> …` lines; each worker's `nodehist worker=<w> …` line. A
/// search names no position, so the lines are kept under the index of the
/// position the bridge was searching (its place in the run's list, from the
/// `default:<i>` index for one default position), and printed as:
///
/// - the `duphist` lines over the whole run, each the sum of the positions'
///   lines of the same key;
/// - `iter pos=<p> worker=<w> …`, every position, worker and iteration;
/// - for each position, `posstats pos=<p> time_ms=<t> bench_nodes=<n><items>`,
///   its own `pos=<p> duphist …` lines, and `nodehist pos=<p> worker=<w> …` for
///   each worker.
///
/// An engine without the feature reports none of it, and nothing is printed.
#[derive(Default)]
pub struct Breakdown {
    positions: Vec<PositionLines>,
    /// The position being searched, until its move is in.
    current: Option<PositionLines>,
}

/// One position's breakdown lines.
#[derive(Default)]
struct PositionLines {
    index: u64,
    time_ms: u64,
    nodes: u64,
    /// The `posstats` items, from the space before the first.
    items: Vec<u8>,
    hist: Vec<Vec<u8>>,
    /// The `iter` lines, each from `worker=`.
    iters: Vec<Vec<u8>>,
    /// The `nodehist` lines, each from `worker=`.
    node_hists: Vec<Vec<u8>>,
    /// Whether the engine reported anything for it.
    reported: bool,
}

impl Breakdown {
    /// The search of position `index` starts.
    pub fn start(&mut self, index: u64) {
        self.current = Some(PositionLines {
            index,
            ..PositionLines::default()
        });
    }

    /// A breakdown line of the search under way, after its lead.
    pub fn line(&mut self, line: &[u8]) {
        let Some(pos) = &mut self.current else {
            return;
        };
        pos.reported = true;
        if let Some(items) = line.strip_prefix(b"posstats") {
            pos.items = items.to_vec();
        } else if line.starts_with(b"duphist ") {
            pos.hist.push(line.to_vec());
        } else if let Some(rest) = line.strip_prefix(b"iter ") {
            pos.iters.push(rest.to_vec());
        } else if let Some(rest) = line.strip_prefix(b"nodehist ") {
            pos.node_hists.push(rest.to_vec());
        }
    }

    /// The search under way answered, after `time_ms` and `nodes` nodes.
    pub fn finish(&mut self, time_ms: u64, nodes: u64) {
        if let Some(mut pos) = self.current.take()
            && pos.reported
        {
            pos.time_ms = time_ms;
            pos.nodes = nodes;
            self.positions.push(pos);
        }
    }

    /// Hand `emit` each line to print after `info string `, in order.
    #[expect(
        clippy::needless_range_loop,
        reason = "each line is named by its path where it is read, not held by an iterator over it"
    )]
    pub fn write_lines<E>(&self, mut emit: impl FnMut(&[u8]) -> Result<(), E>) -> Result<(), E> {
        if self.positions.is_empty() {
            return Ok(());
        }
        let mut run: Vec<Vec<u8>> = Vec::new();
        for p in 0..self.positions.len() {
            for i in 0..self.positions[p].hist.len() {
                match run.get_mut(i) {
                    Some(sum) => add_counts(sum, &self.positions[p].hist[i]),
                    None => run.push(self.positions[p].hist[i].clone()),
                }
            }
        }
        for line in &run {
            emit(line)?;
        }
        let mut out = Vec::new();
        for p in 0..self.positions.len() {
            for i in 0..self.positions[p].iters.len() {
                out.clear();
                out.extend_from_slice(b"iter pos=");
                push_u64(&mut out, self.positions[p].index);
                out.push(b' ');
                out.extend_from_slice(&self.positions[p].iters[i]);
                emit(&out)?;
            }
        }
        for p in 0..self.positions.len() {
            out.clear();
            out.extend_from_slice(b"posstats pos=");
            push_u64(&mut out, self.positions[p].index);
            out.extend_from_slice(b" time_ms=");
            push_u64(&mut out, self.positions[p].time_ms);
            out.extend_from_slice(b" bench_nodes=");
            push_u64(&mut out, self.positions[p].nodes);
            out.extend_from_slice(&self.positions[p].items);
            emit(&out)?;
            for i in 0..self.positions[p].hist.len() {
                out.clear();
                out.extend_from_slice(b"pos=");
                push_u64(&mut out, self.positions[p].index);
                out.push(b' ');
                out.extend_from_slice(&self.positions[p].hist[i]);
                emit(&out)?;
            }
            for i in 0..self.positions[p].node_hists.len() {
                out.clear();
                out.extend_from_slice(b"nodehist pos=");
                push_u64(&mut out, self.positions[p].index);
                out.push(b' ');
                out.extend_from_slice(&self.positions[p].node_hists[i]);
                emit(&out)?;
            }
        }
        Ok(())
    }
}

fn push_u64(out: &mut Vec<u8>, n: u64) {
    let mut bytes = [0u8; 20];
    let mut text = TextWriter::new(&mut bytes);
    text.u64(n);
    out.extend_from_slice(text.as_bytes());
}

/// Add the counts of the histogram line `line` to `sum`, a line of the same
/// key and shape: each `name=<n>,<n>,…` whose values are all numbers is summed
/// value by value; anything else (the key, the bucket labels) is kept.
fn add_counts(sum: &mut Vec<u8>, line: &[u8]) {
    let mut out = Vec::with_capacity(sum.len());
    let mut theirs = yorkie_state::text::tokens(line);
    for (i, ours) in yorkie_state::text::tokens(sum).enumerate() {
        if i != 0 {
            out.push(b' ');
        }
        let other = theirs.next().unwrap_or(b"");
        let split = |t: &[u8]| -> Option<(Vec<u8>, Vec<u64>)> {
            let eq = t.iter().position(|&b| b == b'=')?;
            let values: Option<Vec<u64>> =
                t[eq + 1..].split(|&b| b == b',').map(atoi_u64).collect();
            Some((t[..=eq].to_vec(), values?))
        };
        match (split(ours), split(other)) {
            (Some((name, a)), Some((other_name, b)))
                if name == other_name && a.len() == b.len() =>
            {
                out.extend_from_slice(&name);
                for (j, (x, y)) in a.iter().zip(&b).enumerate() {
                    if j != 0 {
                        out.push(b',');
                    }
                    push_u64(&mut out, x + y);
                }
            }
            _ => out.extend_from_slice(ours),
        }
    }
    *sum = out;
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

    /// The breakdown of two positions, as the engine reports it for each
    /// search, comes out in the order and form the measurement reads: the
    /// run's histograms summed, every `iter` line, then each position's lines.
    #[test]
    fn the_breakdown_names_each_position_and_sums_the_run() {
        let mut b = Breakdown::default();
        for (index, nodes, hist) in [(2, 30, "1,0"), (3, 12, "4,5")] {
            b.start(index);
            b.line(b"posstats nodes=7 st_new=1");
            b.line(b"duphist buckets depth=1-2,3-5");
            b.line(format!("duphist st_new depth={hist}").as_bytes());
            b.line(b"iter worker=0 depth=1 done=1");
            b.line(b"iter worker=1 depth=1 done=0");
            b.line(b"nodehist worker=0 nodes=5 ply=5");
            b.line(b"nodehist worker=1 nodes=2 ply=2");
            b.finish(9, nodes);
        }
        // A search the engine reported nothing for leaves no position.
        b.start(4);
        b.finish(1, 1);
        let mut lines = Vec::new();
        b.write_lines::<()>(|l| {
            lines.push(String::from_utf8(l.to_vec()).unwrap());
            Ok(())
        })
        .unwrap();
        assert_eq!(
            lines,
            [
                "duphist buckets depth=1-2,3-5",
                "duphist st_new depth=5,5",
                "iter pos=2 worker=0 depth=1 done=1",
                "iter pos=2 worker=1 depth=1 done=0",
                "iter pos=3 worker=0 depth=1 done=1",
                "iter pos=3 worker=1 depth=1 done=0",
                "posstats pos=2 time_ms=9 bench_nodes=30 nodes=7 st_new=1",
                "pos=2 duphist buckets depth=1-2,3-5",
                "pos=2 duphist st_new depth=1,0",
                "nodehist pos=2 worker=0 nodes=5 ply=5",
                "nodehist pos=2 worker=1 nodes=2 ply=2",
                "posstats pos=3 time_ms=9 bench_nodes=12 nodes=7 st_new=1",
                "pos=3 duphist buckets depth=1-2,3-5",
                "pos=3 duphist st_new depth=4,5",
                "nodehist pos=3 worker=0 nodes=5 ply=5",
                "nodehist pos=3 worker=1 nodes=2 ply=2",
            ]
        );
    }

    #[test]
    fn an_engine_without_the_breakdown_prints_none() {
        let mut b = Breakdown::default();
        b.start(0);
        b.finish(5, 100);
        let mut called = false;
        b.write_lines::<()>(|_| {
            called = true;
            Ok(())
        })
        .unwrap();
        assert!(!called);
    }
}
