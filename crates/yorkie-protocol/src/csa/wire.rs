//! What the client sends as its reply, and the log and connection it goes
//! through.
//!
//! The connection's sending half ([`WIRE`]) and the client's log ([`LOG`]) are
//! the search crate's, because the search writes to both; this module composes
//! the line a reply goes out as.
//!
//! In a `verbose2` build a move the search chose carries the search's
//! evaluation, principal variation, node count and depth as a comment on the
//! same line, and a book move the book it came from (the `comment` module
//! beside this one). The comment is composed before the line is
//! written, so the move and its comment go out in the one write.

#[cfg(feature = "verbose2")]
use std::cell::UnsafeCell;

#[cfg(feature = "verbose2")]
use yorkie_search::book::BookSource;
pub(crate) use yorkie_search::csa_log::LOG;
#[cfg(feature = "verbose2")]
use yorkie_search::csa_wire::REPLY_TEXT_BYTES;
pub(crate) use yorkie_search::csa_wire::{MAX_CREDENTIAL_BYTES, WIRE, write_io_error};
use yorkie_state::CsaMoveBuf;
#[cfg(feature = "verbose2")]
use yorkie_state::{Move, Position, TextWriter};
#[cfg(feature = "verbose2")]
use yorkie_storage::Value;

#[cfg(feature = "verbose2")]
use super::comment::Commentary;
use crate::engine::Reply;

/// What the comment on the owed move is composed from, beside [`WIRE`].
///
/// It is the session's while no search runs (it begins the comment before it
/// starts the search), and the search thread's from its start until it has
/// sent its reply. The session touches it again only after it has joined that
/// thread.
#[cfg(feature = "verbose2")]
struct CommentarySlot(UnsafeCell<Commentary>);

// SAFETY: the commentary is touched only by the thread it is given to at the
// time, as the type says.
#[cfg(feature = "verbose2")]
unsafe impl Sync for CommentarySlot {}

/// The client's commentary. A process runs one client, so it has one, and each
/// use names it.
#[cfg(feature = "verbose2")]
static COMMENTARY: CommentarySlot = CommentarySlot(UnsafeCell::new(Commentary::new()));

/// The owed move is played from `root`; the lines the search reports from now
/// on are what its comment is made of. The session's thread calls this before
/// it starts the search.
#[cfg(feature = "verbose2")]
pub(crate) fn comment_from(root: &Position) {
    // SAFETY: no search runs, so the commentary is the session's.
    unsafe { (*COMMENTARY.0.get()).begin(root) };
}

/// The search reported its first line: `score` from the side to move at the
/// root, and the variation, the root move first. The search thread calls this
/// before its reply.
#[cfg(feature = "verbose2")]
pub(crate) fn report_line(score: Value, pv: &[Move]) {
    // SAFETY: the commentary is the search thread's until its reply.
    unsafe { (*COMMENTARY.0.get()).report(score, pv) };
}

/// The search ended: every worker searched `nodes` nodes, and the worker whose
/// move is played completed `depth`. The search thread calls this before its
/// reply.
#[cfg(feature = "verbose2")]
pub(crate) fn report_counts(nodes: u64, depth: i32) {
    // SAFETY: as for `report_line`.
    unsafe { (*COMMENTARY.0.get()).counts(nodes, depth) };
}

/// The reply about to be sent was not searched but played from `source`, and
/// its comment names that book. The search thread calls this before its
/// reply.
#[cfg(feature = "verbose2")]
pub(crate) fn book_line(source: BookSource) {
    // SAFETY: as for `report_line`.
    unsafe { (*COMMENTARY.0.get()).book(source) };
}

/// Send the engine's reply, if a move is owed.
pub(crate) fn send_reply(reply: Reply) {
    let mut buf = CsaMoveBuf::new();
    #[cfg(feature = "verbose2")]
    let mut line = [0u8; REPLY_TEXT_BYTES];
    #[cfg(feature = "verbose2")]
    // SAFETY: the reply is composed by the thread the commentary is given to:
    // the search thread before its reply, or the session's thread when no
    // search runs.
    let text = unsafe { (*COMMENTARY.0.get()).reply_line(reply, &mut buf, &mut line) };
    #[cfg(not(feature = "verbose2"))]
    let text = reply_text(reply, &mut buf);
    WIRE.send_reply(text);
}

/// The protocol's own text of `reply`.
fn reply_text(reply: Reply, buf: &mut CsaMoveBuf) -> &[u8] {
    match reply {
        Reply::BestMove { mv } => buf.format(mv),
        Reply::Resign => b"%TORYO",
        Reply::Win => b"%KACHI",
    }
}

#[cfg(feature = "verbose2")]
impl Commentary {
    /// `reply`'s text followed by the comment this gives a searched move,
    /// composed in `line`.
    fn reply_line<'a>(
        &self,
        reply: Reply,
        buf: &'a mut CsaMoveBuf,
        line: &'a mut [u8; REPLY_TEXT_BYTES],
    ) -> &'a [u8] {
        let text = reply_text(reply, buf);
        let Reply::BestMove { mv } = reply else {
            return text;
        };
        let mut out = TextWriter::new(line);
        out.bytes(text);
        self.write(mv, &mut out, REPLY_TEXT_BYTES);
        let len = out.len();
        &line[..len]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "verbose2")]
    use yorkie_state::parse_usi_move;

    /// A build without `verbose2` reports no score and no variation, so every
    /// reply is the bare protocol line.
    #[cfg(not(feature = "verbose2"))]
    #[test]
    fn without_verbose2_a_reply_is_the_bare_protocol_line() {
        let pos = yorkie_state::Position::startpos();
        let mv = yorkie_state::parse_usi_move(b"7g7f", &pos).unwrap();
        let mut texts = Vec::new();
        for reply in [Reply::BestMove { mv }, Reply::Resign, Reply::Win] {
            let mut buf = CsaMoveBuf::new();
            texts.push(reply_text(reply, &mut buf).to_vec());
        }
        assert_eq!(texts, [&b"+7776FU"[..], b"%TORYO", b"%KACHI"]);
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
    fn composed(reply: Reply, commentary: &Commentary) -> Vec<u8> {
        let mut buf = CsaMoveBuf::new();
        let mut line = [0u8; REPLY_TEXT_BYTES];
        commentary.reply_line(reply, &mut buf, &mut line).to_vec()
    }

    #[cfg(feature = "verbose2")]
    #[test]
    fn a_searched_move_carries_its_comment_in_the_same_line() {
        let root = Position::startpos();
        let pv = usi_moves(&root, &["7g7f", "3c3d", "2g2f"]);
        let mut c = Commentary::new();
        c.begin(&root);
        c.report(90, &pv);
        c.counts(4321, 9);
        assert_eq!(
            composed(Reply::BestMove { mv: pv[0] }, &c),
            b"+7776FU,'* 100 -3334FU +2726FU nodes=4321 depth=9"
        );
    }

    #[cfg(feature = "verbose2")]
    #[test]
    fn resigning_and_declaring_carry_no_comment_and_a_book_move_its_book() {
        let root = Position::startpos();
        let pv = usi_moves(&root, &["7g7f", "3c3d"]);
        let mut c = Commentary::new();
        c.begin(&root);
        c.report(90, &pv);
        c.counts(1000, 5);
        assert_eq!(composed(Reply::Resign, &c), b"%TORYO");
        assert_eq!(composed(Reply::Win, &c), b"%KACHI");
        // A book move, even one a stale line happens to start with.
        c.book(BookSource::Ybb);
        assert_eq!(
            composed(Reply::BestMove { mv: pv[0] }, &c),
            b"+7776FU,'book=ybb"
        );
        // And a move with no line reported since it came to be owed.
        c.report(90, &pv);
        c.begin(&root);
        assert_eq!(composed(Reply::BestMove { mv: pv[0] }, &c), b"+7776FU");
    }

    #[cfg(feature = "verbose2")]
    #[test]
    fn the_longest_comment_fits_one_reply() {
        let root = Position::startpos();
        let shuffle = ["2h3h", "8b7b", "3h2h", "7b8b"];
        let usi: Vec<&str> = shuffle.iter().copied().cycle().take(1000).collect();
        let pv = usi_moves(&root, &usi);
        let mut c = Commentary::new();
        c.begin(&root);
        c.report(0, &pv);
        c.counts(u64::MAX, i32::MAX);
        let line = composed(Reply::BestMove { mv: pv[0] }, &c);
        assert!(line.len() <= REPLY_TEXT_BYTES);
        assert!(line.starts_with(b"+2838HI,'* 0 -8272HI +3828HI"));
        let counts = format!(" nodes={} depth={}", u64::MAX, i32::MAX);
        assert!(line.ends_with(counts.as_bytes()));
        assert!(!line.contains(&b'\n'));
    }
}
