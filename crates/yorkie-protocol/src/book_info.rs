//! The `info` lines a book hit is reported with, as USI writes them: one for
//! each surviving candidate, and one for the move played. The USI engine prints
//! them; the CSA client sends them to a server that asks for its search to be
//! reported.
//!
//! Each function writes a line's body, the text after `info `.

use yorkie_search::{BookHit, BookInfoLine, write_score};
use yorkie_state::{Move, TextWriter, write_usi_move};
use yorkie_storage::Value;

/// The body of one candidate's line.
pub(crate) fn write_candidate(
    body: &mut TextWriter<'_>,
    line: &BookInfoLine,
    hashfull: u32,
    time_ms: u64,
) {
    body.bytes(b"depth ")
        .u64(u64::from(line.depth))
        .bytes(b" multipv ")
        .u64(line.multipv as u64)
        .bytes(b" score ");
    write_score(body, Value::from(line.score));
    write_tail(body, hashfull, time_ms, &line.pv);
}

/// The body of the line for the move the hit plays, with the reply the book
/// expects after it when it has one.
pub(crate) fn write_played(body: &mut TextWriter<'_>, hit: &BookHit, hashfull: u32, time_ms: u64) {
    body.bytes(b"depth 0 multipv 1 score ");
    write_score(body, Value::from(hit.value));
    let mut pv = [hit.best; 2];
    let pv = match hit.ponder {
        Some(p) => {
            pv[1] = p;
            &pv[..2]
        }
        None => &pv[..1],
    };
    write_tail(body, hashfull, time_ms, pv);
}

/// The fields every book `info` line ends with: the counters a book hit has no
/// numbers for, the occupancy and the clock, then the book PV.
fn write_tail(out: &mut TextWriter<'_>, hashfull: u32, time_ms: u64, pv: &[Move]) {
    out.bytes(b" nodes 0 nps 0 hashfull ")
        .u64(u64::from(hashfull))
        .bytes(b" time ")
        .u64(time_ms)
        .bytes(b" pv");
    for m in pv {
        out.byte(b' ');
        write_usi_move(*m, out);
    }
}
