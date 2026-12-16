//! Where the main worker's PV lines go while it searches, and how one is
//! rendered.
//!
//! A build speaks one protocol, so it has one place for those lines, and
//! [`PvSink`] is that one concrete type; the search calls it directly, with no
//! trait object and no type parameter:
//!
//! - a build without the `csa` feature is the USI engine, and writes each line
//!   to standard output, where the GUI reads it;
//! - a `csa` build is the client of the CSA server protocol, and writes each
//!   line as a note to the client's log (the `csa_log` module); in a game whose
//!   summary asks for the search to be reported, it also sends the line to the
//!   server at once (the `csa_wire` module). It keeps the last first line
//!   (`multipv 1`) it was handed, which is what the client composes the
//!   comment on its move from.
//!
//! Either way the line is a USI `info` line, rendered by [`write_pv_info`]: the
//! CSA client's log records the search the way the USI engine prints it.
//!
//! Only the main worker is handed a sink, through
//! [`QSearch::run_worker_with_pv`](crate::qsearch::QSearch::run_worker_with_pv),
//! and only for that search.
//!
//! All of it exists only to produce those lines, so it is `verbose2` only.

use std::io::{self, Write};

#[cfg(feature = "csa")]
use yorkie_state::Move;
use yorkie_state::{MAX_USI_MOVE_LEN, TextWriter, write_usi_move};
use yorkie_storage::Value;

#[cfg(feature = "csa")]
use crate::csa_log::LOG;
#[cfg(feature = "csa")]
use crate::csa_wire::WIRE;
use crate::qsearch::{PAWN_VALUE, PvBound, PvInfo, VALUE_MATE, VALUE_MATE_FLAT};

/// Room a PV or book `info` body is composed in: the fixed fields, then a
/// principal variation as deep as the search can return.
pub const INFO_BYTES: usize = 128 + (MAX_USI_MOVE_LEN + 1) * 256;

/// `VALUE_TB_WIN_IN_MAX_PLY`: the smallest magnitude of a score rendered as a
/// mate distance.
pub const VALUE_DECISIVE: Value = yorkie_storage::tt::VALUE_DECISIVE;

/// Where a USI engine's PV lines are written.
#[cfg(not(feature = "csa"))]
pub enum PvOut {
    /// The process's standard output, which is what a USI session writes to.
    Stdout,
    /// The lines kept in memory rather than written anywhere, for a test to
    /// read back: the sink is the main worker's alone while it searches, and
    /// goes back whole to whoever made it once the search is over
    /// ([`PvSink::into_out`]).
    #[cfg(any(test, feature = "capture"))]
    Memory(Vec<u8>),
}

/// The main worker's PV-line destination for one search. A `csa` build's sink
/// writes to the client's log, and is made with `PvSink::default()`.
#[cfg_attr(feature = "csa", derive(Default))]
pub struct PvSink {
    #[cfg(not(feature = "csa"))]
    out: PvOut,
    /// The score and moves of the last `multipv 1` line handed over, once
    /// there is one.
    #[cfg(feature = "csa")]
    first_line: Option<(Value, Vec<Move>)>,
}

impl PvSink {
    /// A sink writing to `out`.
    #[cfg(not(feature = "csa"))]
    pub fn new(out: PvOut) -> Self {
        Self { out }
    }

    /// Write one PV line. A failed write is dropped: the search goes on, and
    /// the reply that follows is what the host waits for.
    #[cfg(not(feature = "csa"))]
    pub(crate) fn emit(&mut self, info: &PvInfo) {
        match &mut self.out {
            PvOut::Stdout => {
                let _ = write_pv_info(&mut io::stdout().lock(), info);
            }
            #[cfg(any(test, feature = "capture"))]
            PvOut::Memory(kept) => {
                let _ = write_pv_info(kept, info);
            }
        }
    }

    /// Where the sink wrote, with whatever it kept.
    #[cfg(not(feature = "csa"))]
    pub fn into_out(self) -> PvOut {
        self.out
    }

    /// Log one PV line, send it to the server when the game asks for its
    /// search to be reported, and keep it when it is the first line.
    #[cfg(feature = "csa")]
    pub(crate) fn emit(&mut self, info: &PvInfo) {
        if info.multipv == 1 {
            let (score, pv) = self.first_line.get_or_insert_with(|| (0, Vec::new()));
            *score = info.score;
            pv.clear();
            pv.extend_from_slice(&info.pv);
        }
        let mut bytes = [0u8; INFO_BYTES + 64];
        let mut cursor = io::Cursor::new(&mut bytes[..]);
        let _ = write_pv_info(&mut cursor, info);
        let len = cursor.position() as usize;
        // The server waits on it; the log can wait for the server.
        WIRE.report(&bytes[..len]);
        LOG.notes(&bytes[..len]);
    }

    /// The score and moves (the root move first) of the last `multipv 1` line
    /// this sink was handed, if any.
    #[cfg(feature = "csa")]
    pub fn first_line(&self) -> Option<(Value, &[Move])> {
        self.first_line
            .as_ref()
            .map(|(score, pv)| (*score, pv.as_slice()))
    }
}

/// Append a search value to `out` the way the reference USI layer formats it: a
/// mate distance for decisive scores, else centipawns.
pub fn write_score(out: &mut TextWriter<'_>, v: Value) {
    if v.abs() >= VALUE_DECISIVE {
        let distance = VALUE_MATE - v.abs();
        let mate = if v > 0 { distance } else { -distance };
        out.bytes(b"mate ").i64(i64::from(mate));
    } else {
        out.bytes(b"cp ").i64(i64::from(100 * v / PAWN_VALUE));
    }
}

/// Append the score of one PV line: [`write_score`], except for a mate the
/// engine delivers under `flatten_winning_mate`, whose value carries no
/// distance. Its distance is read off the PV instead, as the first ply at or
/// past the PV's end on which the mate can fall — odd when the side to move at
/// the root delivers it, even when that side suffers it. The PV can stop one
/// ply short of the mate, where a shortcut proved the last move without
/// playing it.
fn write_pv_score(out: &mut TextWriter<'_>, v: Value, pv_len: usize) {
    if crate::config::FLATTEN_WINNING_MATE && v.abs() == VALUE_MATE_FLAT {
        let plies = pv_len as i64;
        let mate = if v > 0 {
            plies | 1
        } else {
            -((plies + 1) & !1).max(2)
        };
        out.bytes(b"mate ").i64(mate);
    } else {
        write_score(out, v);
    }
}

/// Write one PV `info` line from a [`PvInfo`] — the reference's
/// `on_update_full` as this port surfaces it, carrying every field the
/// reference prints and in its order: `nodes nps hashfull time pv`. `seldepth`
/// is written only when it is non-zero, as the reference does — a line with no
/// search behind it (a book hit, a root with no legal move) reads badly with a
/// ` seldepth 0` on it.
pub fn write_pv_info<W: Write + ?Sized>(w: &mut W, info: &PvInfo) -> io::Result<()> {
    let mut bytes = [0u8; INFO_BYTES];
    let mut body = TextWriter::new(&mut bytes);
    body.bytes(b"depth ").i64(i64::from(info.depth));
    if info.sel_depth != 0 {
        body.bytes(b" seldepth ").i64(i64::from(info.sel_depth));
    }
    body.bytes(b" multipv ").u64(info.multipv as u64);
    body.bytes(b" score ");
    write_pv_score(&mut body, info.score, info.pv.len());
    match info.bound {
        PvBound::Lower => {
            body.bytes(b" lowerbound");
        }
        PvBound::Upper => {
            body.bytes(b" upperbound");
        }
        PvBound::Exact => {}
    }
    body.bytes(b" nodes ")
        .u64(info.nodes)
        .bytes(b" nps ")
        .u64(info.nps)
        .bytes(b" hashfull ")
        .u64(u64::from(info.hashfull))
        .bytes(b" time ")
        .u64(info.time_ms);
    if !info.pv.is_empty() {
        body.bytes(b" pv");
        for m in &info.pv {
            body.byte(b' ');
            write_usi_move(*m, &mut body);
        }
    }
    w.write_all(b"info ")?;
    w.write_all(body.as_bytes())?;
    w.write_all(b"\n")?;
    w.flush()
}

/// How a test reads back what a sink wrote: a USI build's test sink keeps its
/// lines in memory, and a `csa` build's sink writes to the client's log and
/// keeps its first line itself.
#[cfg(test)]
pub(crate) struct Capture;

#[cfg(test)]
impl Capture {
    /// A sink whose lines this reads back.
    pub(crate) fn sink(&self) -> PvSink {
        #[cfg(not(feature = "csa"))]
        return PvSink::new(PvOut::Memory(Vec::new()));
        #[cfg(feature = "csa")]
        return PvSink::default();
    }

    /// The first move of the last `multipv 1` line `sink` wrote, read in
    /// `root`.
    pub(crate) fn last_first_move(
        &self,
        sink: &PvSink,
        root: &yorkie_state::Position,
    ) -> Option<yorkie_state::Move> {
        #[cfg(not(feature = "csa"))]
        {
            let PvOut::Memory(kept) = &sink.out else {
                panic!("a test sink keeps its lines");
            };
            let text = String::from_utf8(kept.clone()).expect("ASCII");
            let line = text.lines().rev().find(|l| l.contains(" multipv 1 "))?;
            let first = line.split(" pv ").nth(1)?.split(' ').next()?;
            yorkie_state::parse_usi_move(first.as_bytes(), root).ok()
        }
        #[cfg(feature = "csa")]
        {
            let _ = root;
            sink.first_line().and_then(|(_, pv)| pv.first().copied())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use yorkie_state::{Position, parse_usi_move};

    /// Render one PV line exactly as [`write_pv_info`] puts it on the wire.
    fn pv_line(info: &PvInfo) -> String {
        let mut buf = Vec::<u8>::new();
        write_pv_info(&mut buf, info).expect("write to Vec cannot fail");
        String::from_utf8(buf).expect("utf-8")
    }

    fn pv_info_fixture(score: Value, bound: PvBound, pv: &[&str]) -> PvInfo {
        let pos = Position::startpos();
        PvInfo {
            depth: 12,
            sel_depth: 19,
            multipv: 2,
            score,
            bound,
            nodes: 1_234_567_890,
            nps: 2_469_135_780,
            hashfull: 314,
            time_ms: 500,
            pv: pv
                .iter()
                .map(|s| parse_usi_move(s.as_bytes(), &pos).expect("fixture move parses"))
                .collect(),
        }
    }

    /// The `info` PV line is byte-exact. `write_pv_info` assembles it from
    /// `NumBuffer`-backed digits rather than `format!` temporaries, so pin the
    /// full wire bytes for every branch of the line (cp / mate, both signs, the
    /// three bounds, and an empty PV) rather than just the fields' presence.
    #[test]
    fn pv_info_line_is_byte_exact() {
        assert_eq!(
            pv_line(&pv_info_fixture(90, PvBound::Exact, &["7g7f", "3c3d"])),
            "info depth 12 seldepth 19 multipv 2 score cp 100 nodes 1234567890 nps 2469135780 hashfull 314 time 500 pv 7g7f 3c3d\n"
        );
        // Truncating division toward zero, negative side.
        assert_eq!(
            pv_line(&pv_info_fixture(-95, PvBound::Lower, &["7g7f"])),
            "info depth 12 seldepth 19 multipv 2 score cp -105 lowerbound nodes 1234567890 nps 2469135780 hashfull 314 time 500 pv 7g7f\n"
        );
        assert_eq!(
            pv_line(&pv_info_fixture(0, PvBound::Upper, &[])),
            "info depth 12 seldepth 19 multipv 2 score cp 0 upperbound nodes 1234567890 nps 2469135780 hashfull 314 time 500\n"
        );
        // Decisive scores switch to `mate <distance>`, signed by the side.
        assert_eq!(
            pv_line(&pv_info_fixture(VALUE_MATE - 5, PvBound::Exact, &["7g7f"])),
            "info depth 12 seldepth 19 multipv 2 score mate 5 nodes 1234567890 nps 2469135780 hashfull 314 time 500 pv 7g7f\n"
        );
        assert_eq!(
            pv_line(&pv_info_fixture(
                -(VALUE_MATE - 5),
                PvBound::Exact,
                &["7g7f"]
            )),
            "info depth 12 seldepth 19 multipv 2 score mate -5 nodes 1234567890 nps 2469135780 hashfull 314 time 500 pv 7g7f\n"
        );
    }

    /// Under `flatten_winning_mate` the flat mate's distance is the PV's: the
    /// first ply of the right parity at or past its end, so a PV stopped one
    /// ply short of the mating move still reports the mate it proves. A
    /// gradient build never produces the flat value, and renders its
    /// neighbours by distance as before.
    #[test]
    fn a_flat_mate_reports_the_distance_its_pv_shows() {
        let score = |v: Value, pv: &[&str]| {
            let mut bytes = [0u8; 64];
            let mut out = TextWriter::new(&mut bytes);
            write_pv_score(&mut out, v, pv.len());
            String::from_utf8(out.as_bytes().to_vec()).expect("ASCII")
        };
        let three = ["7g7f", "3c3d", "2g2f"];
        if crate::config::FLATTEN_WINNING_MATE {
            assert_eq!(score(VALUE_MATE_FLAT, &three), "mate 3");
            assert_eq!(score(VALUE_MATE_FLAT, &three[..2]), "mate 3");
            assert_eq!(score(VALUE_MATE_FLAT, &three[..1]), "mate 1");
            assert_eq!(score(-VALUE_MATE_FLAT, &three[..2]), "mate -2");
            assert_eq!(score(-VALUE_MATE_FLAT, &three), "mate -4");
            assert_eq!(score(-VALUE_MATE_FLAT, &three[..1]), "mate -2");
        }
        assert_eq!(score(VALUE_MATE - 5, &three), "mate 5");
        assert_eq!(score(-(VALUE_MATE - 4), &three), "mate -4");
        assert_eq!(score(100, &three), "cp 111");
    }

    /// A drop move, the `depth 0` / `nodes 0` / `nps 0` extremes, the floored
    /// `time 1`, and both ends of the `hashfull` permille range still round-trip
    /// byte-for-byte (the digit paths that `NumBuffer` owns). A zero
    /// `sel_depth` drops the field entirely, which is what the reference prints.
    #[test]
    fn pv_info_line_covers_zero_and_drop_extremes() {
        let mut info = pv_info_fixture(0, PvBound::Exact, &[]);
        info.depth = 0;
        info.sel_depth = 0;
        info.multipv = 1;
        info.nodes = 0;
        info.nps = 0;
        info.hashfull = 0;
        info.time_ms = 1;
        assert_eq!(
            pv_line(&info),
            "info depth 0 multipv 1 score cp 0 nodes 0 nps 0 hashfull 0 time 1\n"
        );

        let pos = yorkie_state::parse_sfen(b"4k4/9/9/9/9/9/9/9/4K4 b P 1").expect("sfen parses");
        info.pv = vec![parse_usi_move(b"P*5e", &pos).expect("drop parses")];
        info.hashfull = 1000;
        assert_eq!(
            pv_line(&info),
            "info depth 0 multipv 1 score cp 0 nodes 0 nps 0 hashfull 1000 time 1 pv P*5e\n"
        );
    }

    /// The CSA client's sink logs every line it is handed, and keeps the last
    /// first line for the comment on the move. Under Miri, which has no files
    /// to read the log back from, only the line kept is checked.
    #[cfg(feature = "csa")]
    #[test]
    fn a_csa_sink_logs_each_line_and_keeps_the_last_first_line() {
        #[cfg(not(miri))]
        let tail = crate::csa_log::tail::Tail::here();
        let mut sink = PvSink::default();
        assert!(sink.first_line().is_none());
        let mut first = pv_info_fixture(90, PvBound::Exact, &["7g7f", "3c3d"]);
        first.multipv = 1;
        let second = pv_info_fixture(-30, PvBound::Exact, &["2g2f"]);
        sink.emit(&first);
        sink.emit(&second);
        let (score, pv) = sink.first_line().expect("a first line");
        assert_eq!((score, pv), (90, first.pv.as_slice()));
        // The other tests of this binary write to the same log, so this one
        // picks out the lines carrying its fixture's node count.
        #[cfg(not(miri))]
        let text = tail.text();
        #[cfg(not(miri))]
        let notes: Vec<&str> = text
            .lines()
            .filter(|l| l.contains(" nodes 1234567890 "))
            .map(|l| &l[25..])
            .collect();
        #[cfg(not(miri))]
        assert_eq!(
            notes,
            [
                "# info depth 12 seldepth 19 multipv 1 score cp 100 nodes 1234567890 nps 2469135780 hashfull 314 time 500 pv 7g7f 3c3d",
                "# info depth 12 seldepth 19 multipv 2 score cp -33 nodes 1234567890 nps 2469135780 hashfull 314 time 500 pv 2g2f",
            ]
        );
    }
}
