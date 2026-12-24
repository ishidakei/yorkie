//! Opening-book probe and move-selection policy.
//!
//! This is the Search-layer half of the opening book: it turns raw `.ybb`
//! readers ([`yorkie_storage::Book`]) plus a [`Position`] into a chosen book
//! move, porting `BookMoveSelector::probe_impl` /
//! `BookMoveSelector::find_in_books` / `MemoryBook::find`.
//!
//! A yorkie book ([`yorkie_storage::YorkieBook`]), when one is loaded, is
//! probed ahead of every `.ybb`. Its path-dependent entries apply only when
//! certain earlier positions have occurred in the game, so its probe takes the
//! game's positions as well as the current one ([`GAME_PATH`]). A hit there
//! answers the position; a miss falls through to the `.ybb` probe, unless an
//! entry's `ybb_stop` value has stopped the engine consulting the `.ybb` book
//! for the rest of the game ([`YBB_STOPPED`]).
//! Of the book settings, only `USI_OwnBook` (the caller's gate),
//! `BookIgnoreRate` and `BookPvMoves` apply to it: it has no mirrored probe and
//! no ply in its key, so it is consulted at any ply and no `.ybb` filter
//! touches it.
//!
//! The raw reader speaks only packed keys and move fragments; everything that
//! needs [`Position`] or movegen knowledge — packing, flipping, widening a
//! `move16` into a validated [`Move`], the eval / depth / narrow filters, and
//! the random selection — lives here, above Storage.
//!
//! The option surface itself is registered in the Protocol layer; this module
//! consumes an already-parsed [`BookConfig`] snapshot and an injectable
//! [`Prng`] so selection is deterministic under test.

use core::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};
#[cfg(feature = "verbose1")]
use yorkie_state::TextWriter;
use yorkie_state::{
    Color, HistoryIndex, Move, PackedSfen, Piece, PieceKind, Position, RepetitionState, Square,
    flip_move16, sfen_pack,
};
use yorkie_storage::{Book, BookMove, YbbStop, YorkieBook};

/// Moves one game handed to the engine may carry. A shogi game reaches its
/// result in a few hundred plies — a build that sets a draw ply cap stops one
/// far sooner — so the bound is out of a game's reach, and a game that exceeds
/// it is refused where it enters the engine, before a position of it is kept.
pub const MAX_POSITION_MOVES: usize = 1024;

/// Positions one game path holds: the starting position and one after each of
/// at most [`MAX_POSITION_MOVES`] moves. A longer game is refused before it is
/// recorded, so a path never needs more room than this.
pub const GAME_PATH_CAPACITY: usize = MAX_POSITION_MOVES + 1;

/// Every position of the game a yorkie book is probed for, as packed keys, in
/// game order: its first [`GAME_PATH_LEN`] entries, the last of them the
/// position being probed. What a path-dependent entry's support positions are
/// looked up in.
///
/// One game is played at a time, so there is one path, in static storage of
/// the size the move bound gives. It takes no lock: the thread that handles
/// the engine's commands writes it while no search is running — after the
/// previous search's coordinator has been joined, before the next one is
/// started — and only that coordinator reads it, in its book probe. Starting
/// the coordinator's thread is what hands the path over, so every write
/// happens before every read of the search it is written for.
pub static mut GAME_PATH: [PackedSfen; GAME_PATH_CAPACITY] =
    [[0; yorkie_state::PACKED_SFEN_LEN]; GAME_PATH_CAPACITY];

/// How many of [`GAME_PATH`]'s entries are the game: at most
/// [`GAME_PATH_CAPACITY`], written and read on the terms the path is.
pub static mut GAME_PATH_LEN: usize = 0;

/// The `ybb_stop` value of the yorkie-book entry the engine's last reply in
/// this game came from, as a [`YbbStop`] discriminant; meaningful only while
/// [`REPLIED_FROM_YORKIE`] is set.
///
/// This and the two flags below belong to the game, as [`GAME_PATH`] does:
/// the command thread clears them ([`clear_ybb_fallback`]) while no search
/// runs, and otherwise only the probing coordinator reads and writes them.
/// Starting and joining that thread is what orders the accesses, so they are
/// relaxed.
pub static YORKIE_LAST_STOP: AtomicU8 = AtomicU8::new(0);

/// Whether the engine's previous reply in this game came from the yorkie book.
pub static REPLIED_FROM_YORKIE: AtomicBool = AtomicBool::new(false);

/// Whether the engine has stopped consulting the `.ybb` book for the rest of
/// this game. Set when the game leaves the yorkie book and either the entry
/// the engine last answered from has `ybb_stop` 1 (the side to move there, the
/// engine, stops), or the entry for the position one ply back — the opponent
/// to move — has `ybb_stop` 2 (the side not to move there, the engine, stops).
/// Once set it stays set until the game's recorded positions are cleared.
pub static YBB_STOPPED: AtomicBool = AtomicBool::new(false);

/// Clear the game's `.ybb` fallback state: the game consults the `.ybb` book
/// behind the yorkie book, and no reply of it came from the yorkie book.
/// Called wherever the game's recorded positions are cleared, while no search
/// runs.
pub fn clear_ybb_fallback() {
    YORKIE_LAST_STOP.store(0, Relaxed);
    REPLIED_FROM_YORKIE.store(false, Relaxed);
    YBB_STOPPED.store(false, Relaxed);
}

/// Whether the game, just out of the yorkie book on the engine's turn, stops
/// the engine consulting the `.ybb` book: the entry the engine last answered
/// from has `ybb_stop` 1, or the position one ply back, the opponent to move,
/// has an entry — its support judged against [`GAME_PATH`] — with `ybb_stop`
/// 2. The move the opponent played from that entry is not looked at.
fn left_yorkie_stops_ybb(yorkie: &YorkieBook) -> bool {
    if YORKIE_LAST_STOP.load(Relaxed) == YbbStop::SideToMove as u8 {
        return true;
    }
    // SAFETY: the path is read only by the probing coordinator, after the
    // command thread's last write to it (see `GAME_PATH`).
    let len = unsafe { GAME_PATH_LEN };
    if len < 2 {
        return false;
    }
    // SAFETY: the writer never records more than the path's room.
    unsafe { std::hint::assert_unchecked(len <= GAME_PATH_CAPACITY) };
    // SAFETY: as for the length above.
    let before = unsafe { GAME_PATH[len - 2] };
    yorkie
        .probe(&before, on_game_path)
        .is_some_and(|entry| entry.ybb_stop == YbbStop::SideNotToMove)
}

/// Whether `key` is one of the positions of [`GAME_PATH`].
fn on_game_path(key: &PackedSfen) -> bool {
    // SAFETY: the path is read only by the probing coordinator, after the
    // command thread's last write to it (see `GAME_PATH`).
    let len = unsafe { GAME_PATH_LEN };
    // SAFETY: the writer never records more than the path's room.
    unsafe { std::hint::assert_unchecked(len <= GAME_PATH_CAPACITY) };
    // SAFETY: as for the length above.
    (0..len).any(|i| unsafe { GAME_PATH[i] == *key })
}

/// The name of the option a filter consulted, carried alongside its value so a
/// diagnostic can quote it. The name has no other reader, so below `verbose1` —
/// where there is no diagnostic — it is the unit type and none of the option-name
/// literals is compiled.
#[cfg(feature = "verbose1")]
type OptionName = &'static [u8];
#[cfg(not(feature = "verbose1"))]
type OptionName = ();

/// One option name, as [`OptionName`]: the literal itself where a diagnostic can
/// print it, nothing without that feature.
macro_rules! option_name {
    ($name:literal) => {{
        #[cfg(feature = "verbose1")]
        {
            $name
        }
        #[cfg(not(feature = "verbose1"))]
        {}
    }};
}

/// Piece kinds in Apery hand order (Pawn..=Rook), used when swapping hands to
/// build the color-flipped position.
const HAND_KINDS: [PieceKind; 7] = [
    PieceKind::Pawn,
    PieceKind::Lance,
    PieceKind::Knight,
    PieceKind::Silver,
    PieceKind::Gold,
    PieceKind::Bishop,
    PieceKind::Rook,
];

/// A small, seedable xorshift64* PRNG for book move selection.
///
/// Random-bit parity with the reference is explicitly not required, but the
/// seed must be injectable so tests are deterministic.
#[derive(Clone, Debug)]
pub struct Prng(u64);

impl Prng {
    /// Seed the generator. A zero seed would make xorshift degenerate, so it is
    /// nudged to a fixed nonzero constant.
    pub fn new(seed: u64) -> Self {
        Prng(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    /// A fresh process-entropy seed, mixing the wall clock, an ASLR-varied
    /// stack address, and a process-monotonic counter so two seeds drawn in the
    /// same nanosecond still differ. Dependency-free entropy is sufficient:
    /// book randomness is not security-sensitive.
    pub fn random_seed() -> u64 {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::{SystemTime, UNIX_EPOCH};

        // A per-call sequence: guarantees two seeds differ even within one clock tick.
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);

        // A stack address: ASLR makes it vary across process runs (the reference's
        // `(this << 32)`).
        let anchor = 0u8;
        let addr = &anchor as *const u8 as u64;

        nanos ^ addr.rotate_left(32) ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    /// A generator seeded from process entropy ([`Self::random_seed`]) — the
    /// port's stand-in for the reference's default-constructed `PRNG` /
    /// `AsyncPRNG`. Tests inject a fixed seed via [`Self::new`] for
    /// determinism.
    pub fn from_entropy() -> Self {
        Prng::new(Self::random_seed())
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A uniform 16-bit value: the top bits of one step, the best-mixed bits
    /// of xorshift64*.
    pub fn rand_u16(&mut self) -> u16 {
        (self.next_u64() >> 48) as u16
    }

    /// A uniform draw in `[0, n)`. Returns `0` when `n == 0`.
    pub fn rand(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { self.next_u64() % n }
    }
}

/// A snapshot of the book-relevant USI options for one probe.
///
/// `ignore_book_ply` is *not* here: the reference captures it at load time, so
/// it travels with the loaded book rather than the per-`go` config.
///
/// `book_options_v2` selects between the V1 fields and the V2 `*_black_*` /
/// `*_white_*` pairs, as the reference resolves the option name at probe time
/// from the root side to move.
#[derive(Clone, Debug)]
pub struct BookConfig {
    /// Whether the options were registered under `BOOK_OPTIONS=V2`.
    pub book_options_v2: bool,
    /// `NarrowBook` — drop moves under 10% adoption (no-op without counts).
    /// V1 only; forced false under V2.
    pub narrow_book: bool,
    /// `BookMoves` — maximum game ply at which the book is consulted.
    pub book_moves: i64,
    /// `BookIgnoreRate` — percentage chance (0..=100) to ignore the book.
    pub ignore_rate: i64,
    /// `BookEvalDiff` — allowed eval gap below the best move (V1 only).
    pub eval_diff: i64,
    /// `BookEvalBlackDiff` — the V2 eval gap when Black is to move.
    pub eval_black_diff: i64,
    /// `BookEvalWhiteDiff` — the V2 eval gap when White is to move.
    pub eval_white_diff: i64,
    /// `BookEvalBlackLimit` — eval floor when Black is to move.
    pub eval_black_limit: i64,
    /// `BookEvalWhiteLimit` — eval floor when White is to move.
    pub eval_white_limit: i64,
    /// `BookDepthLimit` — clear the whole entry if the best move's depth is
    /// below this (0 disables). V1 only.
    pub depth_limit: i64,
    /// `BookDepthBlackLimit` — the V2 depth floor when Black is to move.
    pub depth_black_limit: i64,
    /// `BookDepthWhiteLimit` — the V2 depth floor when White is to move.
    pub depth_white_limit: i64,
    /// `ConsiderBookMoveCount` — weight selection by adoption count. V1 only;
    /// forced false under V2.
    pub consider_move_count: bool,
    /// `BookPvMoves` — how many plies of book PV to build for the info lines.
    /// Those lines are the only thing it shapes, so it exists only in a build
    /// that prints them.
    #[cfg(feature = "verbose2")]
    pub pv_moves: i64,
    /// `FlippedBook` — also probe the 180°-rotated position on a miss.
    pub flipped_book: bool,
    /// How many plies of the book's own line each candidate is followed for,
    /// the candidate itself being ply 1, in search of a repetition draw. `1`
    /// follows nothing and checks nothing.
    pub repetition_ply: u16,
    /// Leave the book when the root position has already occurred in the game.
    pub ignore_repeated_root: bool,
    /// How many leading moves of the game the repeated-root check leaves out:
    /// the game's starting position and the positions after its first
    /// `n - 1` moves are not earlier occurrences of the root. A preamble a
    /// server plays before the game proper is left out this way; `0` leaves
    /// nothing out.
    pub repeated_root_skip_moves: usize,
}

impl BookConfig {
    /// `NarrowBook`, forced false under V2.
    fn narrow_book_active(&self) -> bool {
        !self.book_options_v2 && self.narrow_book
    }

    /// `ConsiderBookMoveCount`, forced false under V2.
    fn consider_move_count_active(&self) -> bool {
        !self.book_options_v2 && self.consider_move_count
    }

    /// The depth-floor option actually consulted at the root, as a
    /// `(name, value)` pair. Under V2 the NAME is side-to-move dependent and
    /// the name is what the info string reports.
    fn depth_limit_for(&self, stm: Color) -> (OptionName, i64) {
        match (self.book_options_v2, stm) {
            (false, _) => (option_name!(b"BookDepthLimit"), self.depth_limit),
            (true, Color::Black) => (option_name!(b"BookDepthBlackLimit"), self.depth_black_limit),
            (true, Color::White) => (option_name!(b"BookDepthWhiteLimit"), self.depth_white_limit),
        }
    }

    /// The eval-gap option actually consulted at the root, likewise.
    fn eval_diff_for(&self, stm: Color) -> (OptionName, i64) {
        match (self.book_options_v2, stm) {
            (false, _) => (option_name!(b"BookEvalDiff"), self.eval_diff),
            (true, Color::Black) => (option_name!(b"BookEvalBlackDiff"), self.eval_black_diff),
            (true, Color::White) => (option_name!(b"BookEvalWhiteDiff"), self.eval_white_diff),
        }
    }

    /// The per-side eval floor and its option name — unchanged between profiles
    /// (already side-to-move dependent under V1).
    fn eval_limit_for(&self, stm: Color) -> (OptionName, i64) {
        if stm == Color::Black {
            (option_name!(b"BookEvalBlackLimit"), self.eval_black_limit)
        } else {
            (option_name!(b"BookEvalWhiteLimit"), self.eval_white_limit)
        }
    }
}

/// One `info` line's worth of book-PV data for a surviving candidate (the
/// reference `isRoot` multipv block). Exact string equality with the reference
/// is not required; the field shape must match USI.
///
/// Nothing but the `info` lines reads it, so a build that prints none compiles
/// neither this type nor the walk that fills it.
#[cfg(feature = "verbose2")]
#[derive(Clone, Debug)]
pub struct BookInfoLine {
    /// 1-based candidate index (`multipv`).
    pub multipv: usize,
    /// Stored eval of the candidate.
    pub score: i16,
    /// Stored search depth of the candidate.
    pub depth: u16,
    /// Book PV: the candidate move followed by best-move continuations.
    pub pv: Vec<Move>,
}

/// A successful book probe: the chosen move, its score, and the ponder move and
/// per-candidate info lines to emit at the root.
#[derive(Clone, Debug)]
pub struct BookHit {
    /// The selected (legal, widened) book move.
    pub best: Move,
    /// The ponder move (legal in the post-best position), if any. The reply
    /// names the chosen move and nothing else, so the only reader is the root
    /// `pv` line; a build that does not print that line never looks the move up.
    #[cfg(feature = "verbose2")]
    pub ponder: Option<Move>,
    /// Stored eval of the selected move.
    pub value: i16,
    /// One info line per surviving candidate, best-first.
    #[cfg(feature = "verbose2")]
    pub info_lines: Vec<BookInfoLine>,
    /// Which of the two books answered. The reply's `info string book:` line
    /// is its only reader, so a build that prints no diagnostic carries none.
    #[cfg(feature = "verbose1")]
    pub source: BookSource,
}

/// The book a hit came from: the yorkie book, probed first, or the `.ybb`
/// priority list behind it.
#[cfg(feature = "verbose1")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BookSource {
    /// The yorkie book.
    Yorkie,
    /// A `.ybb` book.
    Ybb,
}

#[cfg(feature = "verbose1")]
impl BookSource {
    /// The word the `info string book: <word>` line names this book by.
    pub fn name(self) -> &'static [u8] {
        match self {
            Self::Yorkie => b"yorkie",
            Self::Ybb => b"ybb",
        }
    }
}

/// One thing a probe has to say about what it found — the illegal-entry,
/// narrow-book and eval/depth-filter notices the reference emits.
///
/// A probe carries what happened rather than a composed sentence, and
/// [`Self::write_message`] spells it; the driver prefixes the result with
/// `info string `. They are the diagnostic surface itself, so a build that
/// prints no diagnostic compiles neither this type nor the wording in it.
#[cfg(feature = "verbose1")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BookDiagnostic {
    /// A stored move fragment matched no legal move, so the book is not a
    /// subset of what this position allows.
    IllegalMoveInDb { move16: u16 },
    /// `NarrowBook` dropped the moves under 10% adoption.
    NarrowBook { before: usize, after: usize },
    /// The depth floor cleared the whole entry.
    BelowDepthLimit { option: OptionName },
    /// The eval cutoffs dropped some of the moves.
    EvalFiltered {
        diff_option: OptionName,
        diff: i64,
        limit_option: OptionName,
        limit: i64,
        before: usize,
        after: usize,
    },
    /// The book's line from a candidate reaches a repetition draw, so the
    /// candidate's value is taken as the draw value.
    RepetitionDraw {
        mv: Move,
        book_value: i16,
        draw_value: i16,
        ply: u16,
    },
    /// The root position has occurred before in the game, so the book is left.
    RepeatedRoot { occurrences: usize },
}

#[cfg(feature = "verbose1")]
impl BookDiagnostic {
    /// Append this notice's message to `out`.
    pub fn write_message(&self, out: &mut TextWriter<'_>) {
        match self {
            Self::IllegalMoveInDb { move16 } => {
                out.bytes(b"Error! : Illegal Move In Book DB : move16 = 0x")
                    .hex_padded(u64::from(*move16), 4);
            }
            Self::NarrowBook { before, after } => {
                out.bytes(b"NarrowBook : ")
                    .u64(*before as u64)
                    .bytes(b" moves to ")
                    .u64(*after as u64)
                    .bytes(b" moves.");
            }
            Self::BelowDepthLimit { option } => {
                out.bytes(option)
                    .bytes(b" is lower than the depth of this node.");
            }
            Self::EvalFiltered {
                diff_option,
                diff,
                limit_option,
                limit,
                before,
                after,
            } => {
                out.bytes(diff_option)
                    .bytes(b" = ")
                    .i64(*diff)
                    .bytes(b" , ")
                    .bytes(limit_option)
                    .bytes(b" = ")
                    .i64(*limit)
                    .bytes(b" , ")
                    .u64(*before as u64)
                    .bytes(b" moves to ")
                    .u64(*after as u64)
                    .bytes(b" moves.");
            }
            Self::RepetitionDraw {
                mv,
                book_value,
                draw_value,
                ply,
            } => {
                out.bytes(b"BookRepetition : ");
                yorkie_state::write_usi_move(*mv, out);
                out.bytes(b" book_value ")
                    .i64(i64::from(*book_value))
                    .bytes(b" -> ")
                    .i64(i64::from(*draw_value))
                    .bytes(b" (draw line in ")
                    .u64(u64::from(*ply))
                    .bytes(b" plies)");
            }
            Self::RepeatedRoot { occurrences } => {
                out.bytes(b"BookRepetition : root position occurred ")
                    .u64(*occurrences as u64)
                    .bytes(b" times in this game, ignoring book.");
            }
        }
    }
}

/// The outcome of a probe: an optional hit plus anything the probe has to say
/// about what it found.
#[derive(Clone, Debug, Default)]
pub struct BookProbeResult {
    /// The chosen move, or `None` on a miss.
    pub hit: Option<BookHit>,
    /// What the probe has to say, in the order it found it out. A build that
    /// prints no diagnostic neither collects nor composes any.
    #[cfg(feature = "verbose1")]
    pub diagnostics: Vec<BookDiagnostic>,
}

/// A book move already widened to a legal [`Move`], carrying its stored stats.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    mv: Move,
    /// The value the probe selects by: the stored one, or the draw value when
    /// the book's line from this move reaches a repetition draw.
    value: i16,
    /// The stored value, which the eval-gap filter keeps reading.
    book_value: i16,
    /// Whether `value` was taken as the draw value.
    drawn: bool,
    depth: u16,
    count: u16,
}

/// Probe the yorkie book, then `books`, for `pos` and select a move under
/// `config` — for the `.ybb` leg, the reference's
/// `BookMoveSelector::probe_impl` for the root case.
///
/// `yorkie`, when given, is consulted first and at any ply, its path-dependent
/// entries against the game in [`GAME_PATH`]; a hit there is the answer. The
/// caller has written that path for this probe. Once [`YBB_STOPPED`] is set in
/// the game, a miss there is a miss: `books` is not probed. `books` is the Multiple Book priority list; every lookup goes
/// through `find_in_books`, which returns the first non-empty hit and never
/// merges across books.
///
/// The `USI_OwnBook` gate is the caller's responsibility. Returns a miss for
/// every early-out the reference takes: ignore-rate skip (which skips the
/// yorkie book too), past `BookMoves`, key/ply miss, or an empty surviving
/// candidate set.
pub fn probe_book(
    yorkie: Option<&YorkieBook>,
    books: &[Book],
    ignore_book_ply: bool,
    pos: &Position,
    config: &BookConfig,
    prng: &mut Prng,
) -> BookProbeResult {
    let mut result = BookProbeResult::default();

    // Random skip (`BookIgnoreRate`). Rate 0 never skips; rate 100 always does.
    // The reply is then not the yorkie book's.
    if config.ignore_rate > 0 && (prng.rand(100) as i64) < config.ignore_rate {
        REPLIED_FROM_YORKIE.store(false, Relaxed);
        return result;
    }

    // The yorkie book draws nothing from `prng`, so a build without a yorkie
    // book, or a position it lacks, selects among the `.ybb` moves exactly as
    // it would with no yorkie book at all — until an entry's `ybb_stop` value
    // stops the `.ybb` book for the rest of the game.
    if let Some(yorkie) = yorkie {
        if let Some((hit, stop)) = probe_yorkie(
            yorkie,
            #[cfg(feature = "verbose2")]
            books,
            #[cfg(feature = "verbose2")]
            ignore_book_ply,
            pos,
            #[cfg(feature = "verbose2")]
            config,
            #[cfg(feature = "verbose1")]
            &mut result,
        ) {
            YORKIE_LAST_STOP.store(stop as u8, Relaxed);
            REPLIED_FROM_YORKIE.store(true, Relaxed);
            result.hit = Some(hit);
            return result;
        }
        if REPLIED_FROM_YORKIE.swap(false, Relaxed)
            && !YBB_STOPPED.load(Relaxed)
            && left_yorkie_stops_ybb(yorkie)
        {
            YBB_STOPPED.store(true, Relaxed);
        }
        if YBB_STOPPED.load(Relaxed) {
            return result;
        }
    }

    // Past the book horizon (`game_ply > BookMoves`).
    if i64::from(pos.ply()) > config.book_moves {
        return result;
    }

    // `find_in_books`: walk the priority list, first non-empty hit wins.
    let Some(raw) = find_in_books(books, ignore_book_ply, pos, config.flipped_book) else {
        return result;
    };
    if raw.is_empty() {
        return result;
    }

    // A root the game has already reached means the book's answer here did not
    // break the cycle last time, so the search answers instead. The leading
    // moves of a server's preamble are not the game, and are left out of the
    // count. Checked only once an entry is found, so a miss costs nothing more.
    if config.ignore_repeated_root {
        let occurrences = pos.occurrences_on_line_from(config.repeated_root_skip_moves);
        if occurrences >= 2 {
            #[cfg(feature = "verbose1")]
            result
                .diagnostics
                .push(BookDiagnostic::RepeatedRoot { occurrences });
            return result;
        }
    }

    // Legality filter: widen each stored `move16` against the root's legal
    // moves. An entry that does not widen is a subset-violating illegal move and
    // is dropped with a diagnostic.
    let mut legal: Vec<Move> = Vec::new();
    pos.generate_legal_all(&mut legal);
    let mut candidates: Vec<Candidate> = Vec::with_capacity(raw.len());
    for bm in &raw {
        match widen(&legal, bm.move16) {
            Some(mv) => candidates.push(Candidate {
                mv,
                value: bm.value,
                book_value: bm.value,
                drawn: false,
                depth: bm.depth,
                count: bm.count,
            }),
            #[cfg(feature = "verbose1")]
            None => result
                .diagnostics
                .push(BookDiagnostic::IllegalMoveInDb { move16: bm.move16 }),
            // The entry is dropped either way; only the report is gated.
            #[cfg(not(feature = "verbose1"))]
            None => {}
        }
    }
    if candidates.is_empty() {
        return result;
    }

    // A cycle of waiting moves inside the book is invisible to a one-ply check
    // when the opponent is the side that completes each repetition, so each
    // candidate is followed along the book's own line. This measure, the
    // repeated-root check above and the selection rule below follow Nagisa
    // (`keinoda/YaneuraOu`).
    if config.repetition_ply >= 2 {
        let draw_value =
            i16::try_from(crate::qsearch::root_draw_value(pos.side_to_move())).unwrap_or(0);
        let mut work = pos.clone();
        for c in &mut candidates {
            let Some(ply) = book_line_draw_ply(
                books,
                ignore_book_ply,
                &mut work,
                config.flipped_book,
                c.mv,
                config.repetition_ply,
                &mut legal,
            ) else {
                continue;
            };
            #[cfg(feature = "verbose1")]
            result.diagnostics.push(BookDiagnostic::RepetitionDraw {
                mv: c.mv,
                book_value: c.book_value,
                draw_value,
                ply,
            });
            #[cfg(not(feature = "verbose1"))]
            let _ = ply;
            c.value = draw_value;
            c.drawn = true;
        }
    }

    // Info lines are built from the post-legality candidate set, before any
    // narrow/eval/depth filtering removes moves.
    #[cfg(feature = "verbose2")]
    let info_lines = build_info_lines(books, ignore_book_ply, pos, config, &candidates);

    let move_count_total: u64 = candidates.iter().map(|c| u64::from(c.count)).sum();
    let has_move_count = move_count_total != 0;

    // NarrowBook: drop moves under 10% adoption (only with real counts).
    if config.narrow_book_active() && has_move_count {
        #[cfg(feature = "verbose1")]
        let before = candidates.len();
        candidates.retain(|c| f64::from(c.count) / move_count_total as f64 >= 0.1);
        #[cfg(feature = "verbose1")]
        if candidates.len() != before {
            result.diagnostics.push(BookDiagnostic::NarrowBook {
                before,
                after: candidates.len(),
            });
        }
    }
    if candidates.is_empty() {
        return result;
    }

    // The depth floor clears the whole entry when the best move's depth is below
    // the limit (a per-position skip, not a per-move filter). Otherwise apply the
    // eval cutoffs. Under V2 both the depth floor and the eval gap come from the
    // side-to-move-specific option, and the info strings name the option used.
    let stm = pos.side_to_move();
    // The option names are carried only for the reports below, so a build with
    // no reports binds the values alone.
    #[cfg(feature = "verbose1")]
    let (depth_limit_name, depth_limit) = config.depth_limit_for(stm);
    #[cfg(not(feature = "verbose1"))]
    let (_, depth_limit) = config.depth_limit_for(stm);
    if depth_limit != 0 && i64::from(candidates[0].depth) < depth_limit {
        #[cfg(feature = "verbose1")]
        result.diagnostics.push(BookDiagnostic::BelowDepthLimit {
            option: depth_limit_name,
        });
        candidates.clear();
    } else {
        // The gap is measured on the stored values, so a move whose value was
        // taken as a draw does not lift a weak move into the surviving set; the
        // floor is applied to the values the probe selects by.
        let best_value = i64::from(candidates[0].book_value);
        #[cfg(feature = "verbose1")]
        let (eval_diff_name, eval_diff) = config.eval_diff_for(stm);
        #[cfg(not(feature = "verbose1"))]
        let (_, eval_diff) = config.eval_diff_for(stm);
        let value_limit1 = best_value - eval_diff;
        #[cfg(feature = "verbose1")]
        let (limit_name, value_limit2) = config.eval_limit_for(stm);
        #[cfg(not(feature = "verbose1"))]
        let (_, value_limit2) = config.eval_limit_for(stm);
        #[cfg(feature = "verbose1")]
        let before = candidates.len();
        candidates.retain(|c| {
            i64::from(c.book_value) >= value_limit1 && i64::from(c.value) >= value_limit2
        });
        #[cfg(feature = "verbose1")]
        if candidates.len() != before {
            result.diagnostics.push(BookDiagnostic::EvalFiltered {
                diff_option: eval_diff_name,
                diff: eval_diff,
                limit_option: limit_name,
                limit: value_limit2,
                before,
                after: candidates.len(),
            });
        }
    }
    if candidates.is_empty() {
        return result;
    }

    // A move whose line draws is played only when its draw value beats every
    // other surviving move, and then without a draw; otherwise it leaves the
    // set, so the random pick cannot land on a draw a better move avoids.
    let mut forced = None;
    if candidates.iter().any(|c| c.drawn) {
        let best_of = |drawn: bool| {
            candidates
                .iter()
                .filter(|c| c.drawn == drawn)
                .map(|c| c.value)
                .max()
        };
        match (best_of(true), best_of(false)) {
            (Some(d), normal) if normal.is_none_or(|n| n < d) => {
                forced = candidates.iter().copied().find(|c| c.drawn && c.value == d);
            }
            _ => candidates.retain(|c| !c.drawn),
        }
    }

    // Selection: a uniform baseline, refined to an adoption-count-weighted pick
    // when `ConsiderBookMoveCount` is on (with the all-zero-counts => all-ones
    // rule). `forceHit` is never set on this root path.
    let mut best = match forced {
        Some(c) => c,
        None => candidates[prng.rand(candidates.len() as u64) as usize],
    };
    if forced.is_none() && config.consider_move_count_active() {
        let sum: u64 = candidates.iter().map(|c| u64::from(c.count)).sum();
        let mut acc: u64 = 0;
        for c in &candidates {
            let w = if sum == 0 { 1 } else { u64::from(c.count) };
            acc += w;
            if acc != 0 && prng.rand(acc) < w {
                best = *c;
            }
        }
    }

    // Ponder fallback: `.ybb` stores no ponder, so play the best move and take
    // the first sorted move of the resulting position, validated for legality
    // there.
    #[cfg(feature = "verbose2")]
    let ponder = ponder_move(books, ignore_book_ply, pos, config.flipped_book, best.mv);

    result.hit = Some(BookHit {
        best: best.mv,
        #[cfg(feature = "verbose2")]
        ponder,
        value: best.value,
        #[cfg(feature = "verbose2")]
        info_lines,
        #[cfg(feature = "verbose1")]
        source: BookSource::Ybb,
    });
    result
}

/// The yorkie-book leg of [`probe_book`]: the applying entry for `pos`, and
/// the move decided for it before the game ([`YorkieBook::decide`]). This leg
/// draws nothing: the draw, one move per entry with probability
/// `weight / 65,536`, was made when the game was prepared.
///
/// `None` when no entry applies, or when the decided move is not legal here — a
/// book that is not a subset of what the position allows is reported and
/// passed over rather than trusted. A hit comes with its entry's `ybb_stop`.
///
/// The `.ybb` books and the config only shape the hit's PV, and the result only
/// collects diagnostics, so each is passed only to a build that prints those.
fn probe_yorkie(
    yorkie: &YorkieBook,
    #[cfg(feature = "verbose2")] books: &[Book],
    #[cfg(feature = "verbose2")] ignore_book_ply: bool,
    pos: &Position,
    #[cfg(feature = "verbose2")] config: &BookConfig,
    #[cfg(feature = "verbose1")] result: &mut BookProbeResult,
) -> Option<(BookHit, YbbStop)> {
    let key = sfen_pack(pos);
    let entry = yorkie.probe(&key, on_game_path)?;

    let mut legal: Vec<Move> = Vec::new();
    pos.generate_legal_all(&mut legal);
    let Some(best) = widen(&legal, entry.decided) else {
        #[cfg(feature = "verbose1")]
        result.diagnostics.push(BookDiagnostic::IllegalMoveInDb {
            move16: entry.decided,
        });
        return None;
    };
    // A yorkie-book entry records no score and no depth, so a hit reports
    // `score cp 0` at depth 0.
    let value = 0;

    #[cfg(feature = "verbose2")]
    let pv_moves = config.pv_moves.max(1) as usize;
    #[cfg(feature = "verbose2")]
    let info_lines = entry
        .moves()
        .filter_map(|m| widen(&legal, m))
        .enumerate()
        .map(|(i, mv)| BookInfoLine {
            multipv: i + 1,
            score: value,
            depth: 0,
            pv: build_yorkie_pv(
                yorkie,
                books,
                ignore_book_ply,
                pos,
                config.flipped_book,
                mv,
                entry.ybb_stop,
                pv_moves,
            ),
        })
        .collect();
    #[cfg(feature = "verbose2")]
    let ponder = build_yorkie_pv(
        yorkie,
        books,
        ignore_book_ply,
        pos,
        config.flipped_book,
        best,
        entry.ybb_stop,
        2,
    )
    .get(1)
    .copied();

    Some((
        BookHit {
            best,
            #[cfg(feature = "verbose2")]
            ponder,
            value,
            #[cfg(feature = "verbose2")]
            info_lines,
            #[cfg(feature = "verbose1")]
            source: BookSource::Yorkie,
        },
        entry.ybb_stop,
    ))
}

/// A book PV from a yorkie-book hit, starting with `first`, a move of the
/// root's entry, whose `ybb_stop` is `stop`: each following position is probed
/// with the game path extended by the moves walked so far, taking the yorkie
/// book's first (heaviest) move, or on a miss there the first sorted `.ybb`
/// move — the same two-stage order the root probe uses. Its second move is the
/// hit's ponder move.
///
/// The line consults the `.ybb` book only where the game would: where it
/// leaves the yorkie book with the root's side to move, that side's last move
/// having come from the yorkie book, that side's last entry having `ybb_stop`
/// 1 or the entry one ply back having `ybb_stop` 2 stops the `.ybb` book, and
/// from then on — or from the root, when [`YBB_STOPPED`] is already set — the
/// line ends at its next yorkie-book miss.
#[cfg(feature = "verbose2")]
#[expect(clippy::too_many_arguments)]
fn build_yorkie_pv(
    yorkie: &YorkieBook,
    books: &[Book],
    ignore_book_ply: bool,
    pos: &Position,
    flipped: bool,
    first: Move,
    stop: YbbStop,
    pv_moves: usize,
) -> Vec<Move> {
    let engine = pos.side_to_move();
    let mut stopped = YBB_STOPPED.load(Relaxed);
    // The `ybb_stop` of the root side's last entry along the line, while that
    // side's last move came from the yorkie book; and that of the entry of the
    // position one ply back, when it had one.
    let mut own_last = Some(stop);
    let mut one_back = Some(stop);
    let mut line = Vec::with_capacity(pv_moves);
    let mut pv = vec![first];
    let mut work = pos.clone();
    work.do_move(first);
    line.push(sfen_pack(&work));
    while pv.len() < pv_moves {
        let key = sfen_pack(&work);
        let own = work.side_to_move() == engine;
        let next = match yorkie.probe(&key, |k| on_game_path(k) || line.contains(k)) {
            Some(entry) => {
                if own {
                    own_last = Some(entry.ybb_stop);
                }
                one_back = Some(entry.ybb_stop);
                entry.moves().next()
            }
            None => {
                if own
                    && let Some(last) = own_last.take()
                    && (last == YbbStop::SideToMove || one_back == Some(YbbStop::SideNotToMove))
                {
                    stopped = true;
                }
                one_back = None;
                if stopped {
                    break;
                }
                find_in_books(books, ignore_book_ply, &work, flipped)
                    .and_then(|moves| moves.first().map(|m| m.move16))
            }
        };
        let Some(m16) = next else {
            break;
        };
        let mut legal: Vec<Move> = Vec::new();
        work.generate_legal_all(&mut legal);
        let Some(mv) = widen(&legal, m16) else {
            break;
        };
        pv.push(mv);
        work.do_move(mv);
        line.push(sfen_pack(&work));
    }
    pv
}

/// The ply at which the book's own line from `first` reaches a repetition
/// draw, `first` being ply 1, or `None` when it does not within `limit` plies.
///
/// After `first`, each side plays the first legal move of the entry
/// [`find_in_books`] gives — the best stored value. A position is a repetition
/// against the whole game behind `pos` as well as the line itself. The walk
/// gives up without a verdict when the line leaves the book, and when a
/// repetition other than a draw appears: whether perpetual check or a superior
/// or inferior position is ever reached depends on choices the line does not
/// make. `pos` is returned as it was given.
fn book_line_draw_ply(
    books: &[Book],
    ignore_book_ply: bool,
    pos: &mut Position,
    flipped: bool,
    first: Move,
    limit: u16,
    legal: &mut Vec<Move>,
) -> Option<u16> {
    let mut played = Vec::with_capacity(usize::from(limit));
    played.push((first, pos.do_move(first)));
    let mut found = None;
    loop {
        match pos.is_repetition_within(0, &HistoryIndex::default()) {
            RepetitionState::None => {}
            RepetitionState::Draw => {
                found = Some(played.len() as u16);
                break;
            }
            _ => break,
        }
        if played.len() >= usize::from(limit) {
            break;
        }
        let Some(moves) = find_in_books(books, ignore_book_ply, pos, flipped) else {
            break;
        };
        legal.clear();
        pos.generate_legal_all(legal);
        let Some(next) = moves.iter().find_map(|m| widen(legal, m.move16)) else {
            break;
        };
        played.push((next, pos.do_move(next)));
    }
    while let Some((mv, undo)) = played.pop() {
        pos.undo_move(mv, undo);
    }
    found
}

/// The ponder move for `best`: probe the post-`best` position, take its first
/// sorted move, and keep it only if it is legal there.
#[cfg(feature = "verbose2")]
fn ponder_move(
    books: &[Book],
    ignore_book_ply: bool,
    pos: &Position,
    flipped: bool,
    best: Move,
) -> Option<Move> {
    let mut child = pos.clone();
    child.do_move(best);
    let moves = find_in_books(books, ignore_book_ply, &child, flipped)?;
    let first = moves.first()?;
    let mut legal: Vec<Move> = Vec::new();
    child.generate_legal_all(&mut legal);
    widen(&legal, first.move16)
}

/// Build the per-candidate book-PV info lines (the `isRoot` multipv block).
#[cfg(feature = "verbose2")]
fn build_info_lines(
    books: &[Book],
    ignore_book_ply: bool,
    pos: &Position,
    config: &BookConfig,
    candidates: &[Candidate],
) -> Vec<BookInfoLine> {
    let pv_moves = config.pv_moves.max(1) as usize;
    candidates
        .iter()
        .enumerate()
        .map(|(i, c)| BookInfoLine {
            multipv: i + 1,
            score: c.value,
            depth: c.depth,
            pv: build_pv(
                books,
                ignore_book_ply,
                pos,
                config.flipped_book,
                c.mv,
                pv_moves,
            ),
        })
        .collect()
}

/// Build a book PV starting with `first`: walk best (first-sorted) book moves
/// forward for up to `pv_moves` plies. A deterministic simplification of the
/// reference `pv_builder` (which force-hits and may randomize); exact PV content
/// is not gated, only its USI shape.
///
/// The info lines are its only caller, so it follows them.
#[cfg(feature = "verbose2")]
fn build_pv(
    books: &[Book],
    ignore_book_ply: bool,
    pos: &Position,
    flipped: bool,
    first: Move,
    pv_moves: usize,
) -> Vec<Move> {
    let mut pv = vec![first];
    let mut work = pos.clone();
    work.do_move(first);
    let mut remaining = pv_moves.saturating_sub(1);
    while remaining > 0 {
        let Some(moves) = find_in_books(books, ignore_book_ply, &work, flipped) else {
            break;
        };
        let Some(next) = moves.first() else {
            break;
        };
        let mut legal: Vec<Move> = Vec::new();
        work.generate_legal_all(&mut legal);
        let Some(mv) = widen(&legal, next.move16) else {
            break;
        };
        pv.push(mv);
        work.do_move(mv);
        remaining -= 1;
    }
    pv
}

/// `BookMoveSelector::find_in_books`: consult the books in priority order and
/// return the first non-empty hit.
///
/// A hit in an upper book never falls through to a lower one and results are
/// never merged, so a position present in book 0 is answered by book 0 alone.
/// The per-book flipped-position fallback lives inside [`find_in_book`], so a
/// flipped hit in book 0 also stops the walk.
fn find_in_books(
    books: &[Book],
    ignore_book_ply: bool,
    pos: &Position,
    flipped: bool,
) -> Option<Vec<BookMove>> {
    for book in books {
        if let Some(moves) = find_in_book(book, ignore_book_ply, pos, flipped)
            && !moves.is_empty()
        {
            return Some(moves);
        }
    }
    None
}

/// `MemoryBook::find` for the `.ybb` case: pack `pos`, probe; on a miss and when
/// `flipped` is set, probe the color-flipped position and flip its moves back.
/// The returned list is sorted best-first (count desc, then value desc).
fn find_in_book(
    book: &Book,
    ignore_book_ply: bool,
    pos: &Position,
    flipped: bool,
) -> Option<Vec<BookMove>> {
    let packed = sfen_pack(pos);
    if let Ok(Some(mut moves)) = book.probe(&packed, pos.ply(), ignore_book_ply) {
        sort_book_moves(&mut moves);
        return Some(moves);
    }
    if flipped {
        let fpacked = flipped_packed(pos);
        if let Ok(Some(mut moves)) = book.probe(&fpacked, pos.ply(), ignore_book_ply) {
            for m in &mut moves {
                m.move16 = flip_move16(m.move16);
            }
            sort_book_moves(&mut moves);
            return Some(moves);
        }
    }
    None
}

/// Stable sort matching `BookMove::operator<`: move_count descending, ties
/// broken by value descending. `.ybb` stores no counts (all 0), so this is
/// value-descending with stored order preserved on ties.
fn sort_book_moves(moves: &mut [BookMove]) {
    moves.sort_by(|a, b| b.count.cmp(&a.count).then(b.value.cmp(&a.value)));
}

/// Find the legal move whose `move16` equals `m16` (the widen-gate: an accepted
/// book move is always a member of the generated legal-move set — a raw `Move`
/// is never constructed from stored bits).
fn widen(legal: &[Move], m16: u16) -> Option<Move> {
    legal.iter().copied().find(|m| m.move16() == m16)
}

/// Pack the 180°-rotated, color-swapped image of `pos` — the Rust equivalent of
/// `PackedSfen::flipped()`. Board squares map by `Flip(sq) = 80 - sq` with the
/// piece's color inverted, the two hands swap, and the side to move flips.
fn flipped_packed(pos: &Position) -> PackedSfen {
    let mut f = Position::empty();
    for idx in 0..Square::COUNT as u8 {
        let sq = Square::from_index(idx).expect("idx < COUNT");
        if let Some(p) = pos.board().get(sq) {
            let fsq = Square::from_index(80 - idx).expect("80 - idx < COUNT");
            f.board_mut().set(
                fsq,
                Some(Piece {
                    kind: p.kind,
                    color: p.color.flip(),
                    promoted: p.promoted,
                }),
            );
        }
    }
    for kind in HAND_KINDS {
        for _ in 0..pos.hand(Color::Black).count(kind) {
            f.hand_mut(Color::White).increment(kind);
        }
        for _ in 0..pos.hand(Color::White).count(kind) {
            f.hand_mut(Color::Black).increment(kind);
        }
    }
    f.set_side_to_move(pos.side_to_move().flip());
    sfen_pack(&f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text_str::{parse_sfen, parse_usi_move};

    // Two independently constructed entropy-seeded streams differ (the time /
    // address / counter mix), mirroring the reference's per-process `PRNG()` seed.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn entropy_seeds_differ_across_constructions() {
        let a = Prng::random_seed();
        let b = Prng::random_seed();
        assert_ne!(a, b, "two entropy seeds must differ");

        let mut pa = Prng::from_entropy();
        let mut pb = Prng::from_entropy();
        let sa = Vec::from_fn(4, |_| pa.rand(u64::MAX));
        let sb = Vec::from_fn(4, |_| pb.rand(u64::MAX));
        assert_ne!(sa, sb, "two entropy-seeded streams must diverge");
    }

    // Seed injection is fully reproducible — the determinism tests and the
    // production seed-injection path both rely on this.
    #[test]
    fn injected_seed_reproduces_exactly() {
        let seq = |seed| {
            let mut p = Prng::new(seed);
            Vec::from_fn(8, |_| p.rand(1000))
        };
        assert_eq!(seq(12345), seq(12345), "same seed => identical sequence");
        assert_ne!(seq(1), seq(2), "different seeds => different sequences");
    }

    const STARTPOS_B: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";
    const STARTPOS_W: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1";

    /// One raw move: `(move16, value, depth)`. `.ybb` stores no per-move count.
    type RawMove = (u16, i16, u16);
    /// One record: `(packed key, ply, moves)`.
    type RawRecord = (PackedSfen, u16, Vec<RawMove>);

    /// Build a well-formed `.ybb` byte image (depth-carrying) from records,
    /// sorted by packed key as the format requires.
    fn build_ybb(records: &[RawRecord]) -> Vec<u8> {
        const MAGIC: &[u8; 16] = b"YANE-BINBOOK-V1\0";
        let mut sorted = records.to_vec();
        sorted.sort_by_key(|r| r.0);

        let mut header = Vec::new();
        header.extend_from_slice(MAGIC);
        header.extend_from_slice(&(sorted.len() as u64).to_le_bytes());
        header.extend_from_slice(&1u64.to_le_bytes()); // flags: move-depth present

        let mut index = Vec::new();
        let mut moves = Vec::new();
        for (packed, ply, mvs) in &sorted {
            let moves_offset = moves.len() as u64;
            index.extend_from_slice(packed);
            index.extend_from_slice(&moves_offset.to_le_bytes());
            index.extend_from_slice(&ply.to_le_bytes());
            index.extend_from_slice(&(mvs.len() as u16).to_le_bytes());
            for (m, v, d) in mvs {
                moves.extend_from_slice(&m.to_le_bytes());
                moves.extend_from_slice(&(*v as u16).to_le_bytes());
                moves.extend_from_slice(&d.to_le_bytes());
            }
        }
        let mut out = header;
        out.extend_from_slice(&index);
        out.extend_from_slice(&moves);
        out
    }

    fn pos(sfen: &str) -> Position {
        parse_sfen(sfen).expect("valid sfen")
    }

    fn m16(sfen: &str, usi: &str) -> u16 {
        let p = pos(sfen);
        parse_usi_move(usi, &p).expect("valid move").move16()
    }

    /// A permissive V1 config: no filtering, book always consulted.
    fn cfg() -> BookConfig {
        BookConfig {
            book_options_v2: false,
            narrow_book: false,
            book_moves: 10000,
            ignore_rate: 0,
            eval_diff: 99999,
            eval_black_diff: 99999,
            eval_white_diff: 99999,
            eval_black_limit: -99999,
            eval_white_limit: -99999,
            depth_limit: 0,
            depth_black_limit: 0,
            depth_white_limit: 0,
            consider_move_count: false,
            #[cfg(feature = "verbose2")]
            pv_moves: 8,
            flipped_book: false,
            repetition_ply: 1,
            ignore_repeated_root: false,
            repeated_root_skip_moves: 0,
        }
    }

    /// The same, under the V2 profile.
    fn cfg_v2() -> BookConfig {
        BookConfig {
            book_options_v2: true,
            ..cfg()
        }
    }

    /// A three-move startpos book: 7g7f(v100,d20), 2g2f(v50,d18), 6i7h(v5,d16).
    fn three_move_book() -> Book {
        let key = sfen_pack(&pos(STARTPOS_B));
        let recs = vec![(
            key,
            1u16,
            vec![
                (m16(STARTPOS_B, "7g7f"), 100, 20),
                (m16(STARTPOS_B, "2g2f"), 50, 18),
                (m16(STARTPOS_B, "6i7h"), 5, 16),
            ],
        )];
        Book::from_memory(build_ybb(&recs)).expect("valid ybb")
    }

    /// A three-move White-root book: 3c3d(v100,d20), 8c8d(v50,d18), 4a3b(v5,d16).
    fn three_move_book_white() -> Book {
        let key = sfen_pack(&pos(STARTPOS_W));
        let recs = vec![(
            key,
            1u16,
            vec![
                (m16(STARTPOS_W, "3c3d"), 100, 20),
                (m16(STARTPOS_W, "8c8d"), 50, 18),
                (m16(STARTPOS_W, "4a3b"), 5, 16),
            ],
        )];
        Book::from_memory(build_ybb(&recs)).expect("valid ybb")
    }

    fn usi(m: Move) -> String {
        crate::text_str::format_usi_move(m)
    }

    /// One diagnostic's message, so an assertion can read it as text.
    #[cfg(feature = "verbose1")]
    fn message(diagnostic: &BookDiagnostic) -> String {
        crate::text_str::book_diagnostic_message(diagnostic)
    }

    /// A one-element priority list: the single-loaded-book shape.
    fn one(book: &Book) -> &[Book] {
        std::slice::from_ref(book)
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn eval_diff_zero_keeps_only_the_best_value_move() {
        let book = three_move_book();
        let mut c = cfg();
        c.eval_diff = 0; // only the top value (100) survives → deterministic pick.
        // Any seed picks the sole survivor.
        for seed in [1u64, 2, 12345, 0xDEAD_BEEF] {
            let mut prng = Prng::new(seed);
            let r = probe_book(None, one(&book), false, &pos(STARTPOS_B), &c, &mut prng);
            let hit = r.hit.expect("hit");
            assert_eq!(usi(hit.best), "7g7f", "seed {seed}");
            assert_eq!(hit.value, 100);
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn wide_eval_diff_selects_within_the_surviving_set() {
        let book = three_move_book();
        let c = cfg(); // eval_diff 99999 → all three survive.
        let allowed = ["7g7f", "2g2f", "6i7h"];
        for seed in [1u64, 7, 99, 4321] {
            let mut prng = Prng::new(seed);
            let hit = probe_book(None, one(&book), false, &pos(STARTPOS_B), &c, &mut prng)
                .hit
                .expect("hit");
            assert!(allowed.contains(&usi(hit.best).as_str()), "seed {seed}");
        }
        // The info block reports every surviving candidate, best-first — in a
        // build that has one.
        #[cfg(feature = "verbose2")]
        {
            let mut prng = Prng::new(1);
            let hit = probe_book(None, one(&book), false, &pos(STARTPOS_B), &c, &mut prng)
                .hit
                .expect("hit");
            assert_eq!(hit.info_lines.len(), 3);
            assert_eq!(hit.info_lines[0].multipv, 1);
            assert_eq!(usi(hit.info_lines[0].pv[0]), "7g7f");
            assert_eq!(hit.info_lines[0].score, 100);
            assert_eq!(hit.info_lines[0].depth, 20);
        }
    }

    #[test]
    fn per_side_eval_limit_can_filter_everything() {
        let book = three_move_book();
        let mut c = cfg();
        // Black to move; a floor above every stored value drops all moves.
        c.eval_black_limit = 200;
        let mut prng = Prng::new(1);
        let r = probe_book(None, one(&book), false, &pos(STARTPOS_B), &c, &mut prng);
        assert!(r.hit.is_none(), "all moves below the per-side floor → miss");
    }

    #[test]
    fn depth_limit_clears_the_whole_entry() {
        let book = three_move_book();
        let mut c = cfg();
        // Best move depth is 20; a limit above it clears the entry (per-position).
        c.depth_limit = 25;
        let mut prng = Prng::new(1);
        assert!(
            probe_book(None, one(&book), false, &pos(STARTPOS_B), &c, &mut prng)
                .hit
                .is_none()
        );
        // A limit at/below the best depth keeps the entry.
        c.depth_limit = 20;
        let mut prng = Prng::new(1);
        assert!(
            probe_book(None, one(&book), false, &pos(STARTPOS_B), &c, &mut prng)
                .hit
                .is_some()
        );
    }

    // --- BookOptions V2. ---

    /// The names exist only to be quoted in a diagnostic, so this holds only
    /// where the diagnostics do.
    #[cfg(feature = "verbose1")]
    #[test]
    fn v2_resolves_option_names_by_side_to_move() {
        let v1 = cfg();
        assert_eq!(v1.depth_limit_for(Color::Black).0, b"BookDepthLimit");
        assert_eq!(v1.depth_limit_for(Color::White).0, b"BookDepthLimit");
        assert_eq!(v1.eval_diff_for(Color::Black).0, b"BookEvalDiff");
        assert_eq!(v1.eval_diff_for(Color::White).0, b"BookEvalDiff");

        let v2 = cfg_v2();
        assert_eq!(v2.depth_limit_for(Color::Black).0, b"BookDepthBlackLimit");
        assert_eq!(v2.depth_limit_for(Color::White).0, b"BookDepthWhiteLimit");
        assert_eq!(v2.eval_diff_for(Color::Black).0, b"BookEvalBlackDiff");
        assert_eq!(v2.eval_diff_for(Color::White).0, b"BookEvalWhiteDiff");

        // The eval FLOOR is already per-side under V1 and unchanged under V2.
        for c in [&v1, &v2] {
            assert_eq!(c.eval_limit_for(Color::Black).0, b"BookEvalBlackLimit");
            assert_eq!(c.eval_limit_for(Color::White).0, b"BookEvalWhiteLimit");
        }
    }

    #[test]
    fn v2_forces_narrow_book_and_consider_move_count_off() {
        let mut v1 = cfg();
        v1.narrow_book = true;
        v1.consider_move_count = true;
        assert!(v1.narrow_book_active());
        assert!(v1.consider_move_count_active());

        let v2 = BookConfig {
            book_options_v2: true,
            ..v1
        };
        assert!(
            !v2.narrow_book_active(),
            "NarrowBook is always off under V2"
        );
        assert!(
            !v2.consider_move_count_active(),
            "ConsiderBookMoveCount is always off under V2"
        );
    }

    #[test]
    fn v2_eval_diff_uses_the_black_option_at_a_black_root() {
        let book = three_move_book();
        let mut c = cfg_v2();
        // The Black gap is tight, the White one wide: only the top value (100)
        // may survive at this Black root.
        c.eval_black_diff = 0;
        c.eval_white_diff = 99999;
        let mut prng = Prng::new(1);
        let r = probe_book(None, one(&book), false, &pos(STARTPOS_B), &c, &mut prng);
        let hit = r.hit.expect("hit");
        assert_eq!(usi(hit.best), "7g7f");
        #[cfg(feature = "verbose1")]
        assert!(
            r.diagnostics
                .iter()
                .map(message)
                .any(|d| { d.starts_with("BookEvalBlackDiff = 0 , BookEvalBlackLimit = ") }),
            "expected a BookEvalBlackDiff notice, got {:?}",
            r.diagnostics
        );

        // Swapped: the wide Black gap governs, so every move survives.
        c.eval_black_diff = 99999;
        c.eval_white_diff = 0;
        let allowed = ["7g7f", "2g2f", "6i7h"];
        for seed in [1u64, 7, 99, 4321] {
            let mut prng = Prng::new(seed);
            let hit = probe_book(None, one(&book), false, &pos(STARTPOS_B), &c, &mut prng)
                .hit
                .expect("hit");
            assert!(allowed.contains(&usi(hit.best).as_str()), "seed {seed}");
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn v2_eval_diff_uses_the_white_option_at_a_white_root() {
        let book = three_move_book_white();
        let mut c = cfg_v2();
        c.eval_black_diff = 99999;
        c.eval_white_diff = 0;
        let mut prng = Prng::new(1);
        let r = probe_book(None, one(&book), false, &pos(STARTPOS_W), &c, &mut prng);
        let hit = r.hit.expect("hit");
        assert_eq!(usi(hit.best), "3c3d");
        #[cfg(feature = "verbose1")]
        assert!(
            r.diagnostics
                .iter()
                .map(message)
                .any(|d| { d.starts_with("BookEvalWhiteDiff = 0 , BookEvalWhiteLimit = ") }),
            "expected a BookEvalWhiteDiff notice, got {:?}",
            r.diagnostics
        );

        // The Black gap is inert at a White root.
        c.eval_black_diff = 0;
        c.eval_white_diff = 99999;
        let allowed = ["3c3d", "8c8d", "4a3b"];
        for seed in [1u64, 7, 99, 4321] {
            let mut prng = Prng::new(seed);
            let hit = probe_book(None, one(&book), false, &pos(STARTPOS_W), &c, &mut prng)
                .hit
                .expect("hit");
            assert!(allowed.contains(&usi(hit.best).as_str()), "seed {seed}");
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn v2_depth_limit_uses_the_side_to_move_option() {
        // Best-move depth is 20 in both books.
        let black_book = three_move_book();
        let white_book = three_move_book_white();

        // Black root: only BookDepthBlackLimit bites.
        let mut c = cfg_v2();
        c.depth_black_limit = 25;
        c.depth_white_limit = 0;
        let mut prng = Prng::new(1);
        let r = probe_book(
            None,
            one(&black_book),
            false,
            &pos(STARTPOS_B),
            &c,
            &mut prng,
        );
        assert!(r.hit.is_none(), "Black depth floor above 20 → miss");
        #[cfg(feature = "verbose1")]
        assert!(
            r.diagnostics
                .iter()
                .map(message)
                .any(|d| d == "BookDepthBlackLimit is lower than the depth of this node."),
            "expected a BookDepthBlackLimit notice, got {:?}",
            r.diagnostics
        );

        c.depth_black_limit = 0;
        c.depth_white_limit = 25;
        let mut prng = Prng::new(1);
        assert!(
            probe_book(
                None,
                one(&black_book),
                false,
                &pos(STARTPOS_B),
                &c,
                &mut prng
            )
            .hit
            .is_some(),
            "the White depth floor is inert at a Black root"
        );

        // White root: the mirror image.
        let mut prng = Prng::new(1);
        let r = probe_book(
            None,
            one(&white_book),
            false,
            &pos(STARTPOS_W),
            &c,
            &mut prng,
        );
        assert!(r.hit.is_none(), "White depth floor above 20 → miss");
        #[cfg(feature = "verbose1")]
        assert!(
            r.diagnostics
                .iter()
                .map(message)
                .any(|d| d == "BookDepthWhiteLimit is lower than the depth of this node."),
            "expected a BookDepthWhiteLimit notice, got {:?}",
            r.diagnostics
        );

        c.depth_black_limit = 25;
        c.depth_white_limit = 0;
        let mut prng = Prng::new(1);
        assert!(
            probe_book(
                None,
                one(&white_book),
                false,
                &pos(STARTPOS_W),
                &c,
                &mut prng
            )
            .hit
            .is_some(),
            "the Black depth floor is inert at a White root"
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn v2_ignores_the_v1_only_filter_values() {
        // A V1-only eval gap / depth floor that would filter everything must have
        // no effect once the V2 profile is active.
        let book = three_move_book();
        let mut c = cfg_v2();
        c.eval_diff = 0;
        c.depth_limit = 25;
        let allowed = ["7g7f", "2g2f", "6i7h"];
        for seed in [1u64, 2, 3, 4] {
            let mut prng = Prng::new(seed);
            let hit = probe_book(None, one(&book), false, &pos(STARTPOS_B), &c, &mut prng)
                .hit
                .expect("V1 fields are inert under V2");
            assert!(allowed.contains(&usi(hit.best).as_str()), "seed {seed}");
        }
    }

    // --- Multiple Book: first-hit probe over the priority list. ---

    /// Priority book 0: only the Black startpos, answering `7g7f`.
    fn priority_book_0() -> Book {
        let recs = vec![(
            sfen_pack(&pos(STARTPOS_B)),
            1u16,
            vec![(m16(STARTPOS_B, "7g7f"), 100, 20)],
        )];
        Book::from_memory(build_ybb(&recs)).expect("valid ybb")
    }

    /// Priority book 1: the Black startpos with a DIFFERENT move (`2g2f`), plus a
    /// White-startpos entry that book 0 does not carry.
    fn priority_book_1() -> Book {
        let recs = vec![
            (
                sfen_pack(&pos(STARTPOS_B)),
                1u16,
                vec![(m16(STARTPOS_B, "2g2f"), 100, 20)],
            ),
            (
                sfen_pack(&pos(STARTPOS_W)),
                1u16,
                vec![(m16(STARTPOS_W, "3c3d"), 100, 20)],
            ),
        ];
        Book::from_memory(build_ybb(&recs)).expect("valid ybb")
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn first_hit_wins_and_never_merges_across_books() {
        let books = vec![priority_book_0(), priority_book_1()];
        let c = cfg();

        // Present in book 0 AND book 1 with different moves → book 0 answers,
        // for every seed (no fall-through, no merged candidate set).
        for seed in [1u64, 2, 99, 4321] {
            let mut prng = Prng::new(seed);
            let hit = probe_book(None, &books, false, &pos(STARTPOS_B), &c, &mut prng)
                .hit
                .expect("hit");
            assert_eq!(usi(hit.best), "7g7f", "seed {seed}");
            #[cfg(feature = "verbose2")]
            assert_eq!(
                hit.info_lines.len(),
                1,
                "book 1's move must not be merged in: {:?}",
                hit.info_lines
                    .iter()
                    .map(|l| usi(l.pv[0]))
                    .collect::<Vec<_>>()
            );
        }

        // Reversing the priority order reverses the answer — the list order is
        // what decides, not the file contents.
        let reversed = vec![priority_book_1(), priority_book_0()];
        let mut prng = Prng::new(1);
        let hit = probe_book(None, &reversed, false, &pos(STARTPOS_B), &c, &mut prng)
            .hit
            .expect("hit");
        assert_eq!(usi(hit.best), "2g2f");
    }

    #[test]
    fn a_miss_in_book_0_falls_through_to_book_1() {
        let books = vec![priority_book_0(), priority_book_1()];
        let c = cfg(); // flipped_book off, so the White root cannot hit book 0.
        let mut prng = Prng::new(1);
        let hit = probe_book(None, &books, false, &pos(STARTPOS_W), &c, &mut prng)
            .hit
            .expect("book 1 answers what book 0 lacks");
        assert_eq!(usi(hit.best), "3c3d");
    }

    #[test]
    fn absent_everywhere_is_a_miss() {
        let books = vec![priority_book_0(), priority_book_1()];
        // The post-7g7f position is in neither book.
        let after = {
            let mut p = pos(STARTPOS_B);
            p.do_move(parse_usi_move("7g7f", &p).unwrap());
            p
        };
        let mut prng = Prng::new(1);
        assert!(
            probe_book(None, &books, false, &after, &cfg(), &mut prng)
                .hit
                .is_none()
        );

        // An empty priority list is a miss too (the bookless engine).
        let mut prng = Prng::new(1);
        assert!(
            probe_book(None, &[], false, &pos(STARTPOS_B), &cfg(), &mut prng)
                .hit
                .is_none()
        );
    }

    #[cfg(feature = "verbose2")]
    #[test]
    fn pv_and_ponder_follow_the_same_first_hit_path() {
        // Book 0 has the root only; book 1 has the root's child. The PV walk and
        // the ponder lookup both continue into book 1 once book 0 misses.
        let after = {
            let mut p = pos(STARTPOS_B);
            p.do_move(parse_usi_move("7g7f", &p).unwrap());
            p
        };
        let child = vec![(
            sfen_pack(&after),
            after.ply(),
            vec![(parse_usi_move("3c3d", &after).unwrap().move16(), 80, 18)],
        )];
        let books = vec![
            priority_book_0(),
            Book::from_memory(build_ybb(&child)).expect("valid ybb"),
        ];
        let mut prng = Prng::new(1);
        let hit = probe_book(None, &books, false, &pos(STARTPOS_B), &cfg(), &mut prng)
            .hit
            .expect("hit");
        assert_eq!(usi(hit.best), "7g7f");
        assert_eq!(hit.ponder.map(usi), Some("3c3d".to_string()));
        assert_eq!(
            hit.info_lines[0]
                .pv
                .iter()
                .copied()
                .map(usi)
                .collect::<Vec<_>>(),
            vec!["7g7f".to_string(), "3c3d".to_string()],
            "the book PV crosses into the lower-priority book"
        );
    }

    #[test]
    fn illegal_entries_are_rejected_with_a_diagnostic() {
        // 7g5g is a syntactically valid but illegal startpos move (pawn jump).
        // Give it the highest value so it would be chosen if not rejected.
        let key = sfen_pack(&pos(STARTPOS_B));
        let recs = vec![(
            key,
            1u16,
            vec![
                (m16(STARTPOS_B, "7g5g"), 999, 30),
                (m16(STARTPOS_B, "7g7f"), 100, 20),
            ],
        )];
        let book = Book::from_memory(build_ybb(&recs)).expect("valid ybb");
        let mut c = cfg();
        c.eval_diff = 0; // only the best legal value survives.
        let mut prng = Prng::new(1);
        let r = probe_book(None, one(&book), false, &pos(STARTPOS_B), &c, &mut prng);
        let hit = r.hit.expect("legal move still selectable");
        assert_eq!(usi(hit.best), "7g7f");
        #[cfg(feature = "verbose1")]
        assert!(
            r.diagnostics
                .iter()
                .map(message)
                .any(|d| d.contains("Illegal Move")),
            "expected an illegal-move diagnostic, got {:?}",
            r.diagnostics
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn consider_move_count_all_zero_counts_stays_in_set() {
        // `.ybb` has no counts → the all-zero-counts rule weights every move 1.
        let book = three_move_book();
        let mut c = cfg();
        c.consider_move_count = true;
        let allowed = ["7g7f", "2g2f", "6i7h"];
        for seed in [1u64, 2, 3, 4, 5] {
            let mut prng = Prng::new(seed);
            let hit = probe_book(None, one(&book), false, &pos(STARTPOS_B), &c, &mut prng)
                .hit
                .expect("hit");
            assert!(allowed.contains(&usi(hit.best).as_str()), "seed {seed}");
        }
    }

    #[test]
    fn game_ply_past_book_moves_misses() {
        let book = three_move_book();
        let mut c = cfg();
        c.book_moves = 0; // ply 1 > 0 → miss.
        let mut prng = Prng::new(1);
        assert!(
            probe_book(None, one(&book), false, &pos(STARTPOS_B), &c, &mut prng)
                .hit
                .is_none()
        );
    }

    #[test]
    fn ignore_rate_100_always_skips() {
        let book = three_move_book();
        let mut c = cfg();
        c.ignore_rate = 100;
        for seed in [1u64, 2, 3] {
            let mut prng = Prng::new(seed);
            assert!(
                probe_book(None, one(&book), false, &pos(STARTPOS_B), &c, &mut prng)
                    .hit
                    .is_none()
            );
        }
    }

    #[test]
    fn wrong_ply_misses_unless_ignore_book_ply() {
        // Book keyed at ply 1; probe the same board at ply 2.
        let book = three_move_book();
        let at_ply_2 = pos("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 2");
        let c = cfg();
        let mut prng = Prng::new(1);
        assert!(
            probe_book(None, one(&book), false, &at_ply_2, &c, &mut prng)
                .hit
                .is_none(),
            "ply mismatch → miss when enforced"
        );
        let mut prng = Prng::new(1);
        assert!(
            probe_book(None, one(&book), true, &at_ply_2, &c, &mut prng)
                .hit
                .is_some(),
            "ply ignored → hit"
        );
    }

    #[test]
    fn flipped_book_hits_the_rotated_position() {
        // Startpos is symmetric under 180°-rotation + color swap, so the flip of
        // the White-to-move startpos packs to the Black-to-move key. Book the
        // Black key; probe White.
        let book = three_move_book();
        let mut c = cfg();
        c.eval_diff = 0; // isolate the flipped best move (7g7f → 3c3d).
        c.flipped_book = true;
        let mut prng = Prng::new(1);
        let hit = probe_book(None, one(&book), false, &pos(STARTPOS_W), &c, &mut prng)
            .hit
            .expect("flipped hit");
        assert_eq!(usi(hit.best), "3c3d", "7g7f mirrored 180° is 3c3d");

        // With FlippedBook off, the rotated position misses.
        c.flipped_book = false;
        let mut prng = Prng::new(1);
        assert!(
            probe_book(None, one(&book), false, &pos(STARTPOS_W), &c, &mut prng)
                .hit
                .is_none()
        );
    }

    #[cfg(feature = "verbose2")]
    #[test]
    fn ponder_fallback_reads_the_child_positions_best() {
        // Two chained entries: startpos → 7g7f, and the post-7g7f position →
        // 3c3d. The ponder for 7g7f is the child's first sorted move (3c3d).
        let after = {
            let mut p = pos(STARTPOS_B);
            p.do_move(parse_usi_move("7g7f", &p).unwrap());
            p
        };
        let mut sfen_buf = yorkie_state::SfenBuf::new();
        let after_sfen =
            String::from_utf8(yorkie_state::format_sfen(&after, &mut sfen_buf).to_vec())
                .expect("an SFEN is ASCII");
        let recs = vec![
            (
                sfen_pack(&pos(STARTPOS_B)),
                1u16,
                vec![(m16(STARTPOS_B, "7g7f"), 100, 20)],
            ),
            (
                sfen_pack(&after),
                after.ply(),
                vec![(parse_usi_move("3c3d", &after).unwrap().move16(), 80, 18)],
            ),
        ];
        let book = Book::from_memory(build_ybb(&recs)).expect("valid ybb");
        let mut prng = Prng::new(1);
        let hit = probe_book(None, one(&book), false, &pos(STARTPOS_B), &cfg(), &mut prng)
            .hit
            .expect("hit");
        assert_eq!(usi(hit.best), "7g7f");
        assert_eq!(
            hit.ponder.map(usi),
            Some("3c3d".to_string()),
            "ponder from child of {after_sfen}"
        );

        // A leaf (no child entry) yields no ponder.
        let solo = vec![(
            sfen_pack(&pos(STARTPOS_B)),
            1u16,
            vec![(m16(STARTPOS_B, "7g7f"), 100, 20)],
        )];
        let leaf_book = Book::from_memory(build_ybb(&solo)).expect("valid ybb");
        let mut prng = Prng::new(1);
        let hit = probe_book(
            None,
            one(&leaf_book),
            false,
            &pos(STARTPOS_B),
            &cfg(),
            &mut prng,
        )
        .hit
        .expect("hit");
        assert_eq!(hit.ponder, None, "no child entry → no ponder");
    }

    // --- Yorkie book: probed ahead of the `.ybb` books. ---

    /// One yorkie-book entry: `(key, moves as (usi, weight), support)`, the
    /// moves written in the order given (descending weight, as the format
    /// requires of a real book).
    type YkEntry = (PackedSfen, Vec<(u16, u16)>, Vec<PackedSfen>);

    /// Build a well-formed yorkie-book image from shared and path-dependent
    /// entries. Each section is sorted by key; the sort is stable, so
    /// path-dependent entries sharing a key keep the order given.
    fn build_ykb(shared: &[YkEntry], pathdep: &[YkEntry]) -> YorkieBook {
        build_ykb_version(3, shared, pathdep, |_| 0)
    }

    /// [`build_ykb`] as a file of format `version`, each entry's `ybb_stop`
    /// (version 4 only) the value `stop` gives for its key.
    fn build_ykb_version(
        version: u16,
        shared: &[YkEntry],
        pathdep: &[YkEntry],
        stop: impl Fn(&PackedSfen) -> u16,
    ) -> YorkieBook {
        let mut out = vec![0u8; 40];
        out[..8].copy_from_slice(b"YKBOOK01");
        out[8..10].copy_from_slice(&version.to_le_bytes());
        out[16..24].copy_from_slice(&(shared.len() as u64).to_le_bytes());
        out[24..32].copy_from_slice(&(pathdep.len() as u64).to_le_bytes());
        for (is_pathdep, entries) in [(false, shared), (true, pathdep)] {
            let mut sorted = entries.to_vec();
            sorted.sort_by_key(|e| e.0);
            let table = out.len();
            if is_pathdep {
                out[32..40].copy_from_slice(&(table as u64).to_le_bytes());
            }
            out.resize(table + sorted.len() * 8, 0);
            for (i, (key, moves, support)) in sorted.iter().enumerate() {
                let off = out.len() as u64;
                out[table + i * 8..table + i * 8 + 8].copy_from_slice(&off.to_le_bytes());
                out.extend_from_slice(key);
                let n_moves = moves.len() as u16 | (stop(key) << 14);
                out.extend_from_slice(&n_moves.to_le_bytes());
                out.extend_from_slice(&(support.len() as u16).to_le_bytes());
                for (m, w) in moves {
                    out.extend_from_slice(&m.to_le_bytes());
                    out.extend_from_slice(&w.to_le_bytes());
                }
                for s in support {
                    out.extend_from_slice(s);
                }
            }
        }
        let digest = yorkie_storage::yorkie_book::sha256(&out);
        out.extend_from_slice(&digest);
        out.extend_from_slice(b"YKBOOKED");
        YorkieBook::from_bytes(out).expect("valid yorkie book")
    }

    /// `sfen` with `moves` played, and every position along the way packed —
    /// the game path the driver hands the probe.
    fn walk(sfen: &str, moves: &[&str]) -> (Position, Vec<PackedSfen>) {
        let mut p = pos(sfen);
        let mut path = vec![sfen_pack(&p)];
        for usi in moves {
            let mv = parse_usi_move(usi, &p).expect("legal move");
            p.do_move(mv);
            path.push(sfen_pack(&p));
        }
        (p, path)
    }

    /// What every test that writes the game path holds for its whole run:
    /// the path is one static, and `cargo test` runs this binary's tests as
    /// threads of one process. The game's `.ybb` fallback state is as static,
    /// so each holder starts a fresh game.
    fn game_path_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_ybb_fallback();
        guard
    }

    /// `book`, probed for the game `path`: the path written where a probe
    /// reads it. The caller holds [`game_path_lock`].
    fn yprobe<'a>(book: &'a YorkieBook, path: &[PackedSfen]) -> &'a YorkieBook {
        assert!(path.len() <= GAME_PATH_CAPACITY);
        for (i, position) in path.iter().enumerate() {
            // SAFETY: the caller holds the lock every writer and reader of the
            // path in this binary holds.
            unsafe { GAME_PATH[i] = *position };
        }
        // SAFETY: as above.
        unsafe { GAME_PATH_LEN = path.len() };
        book
    }

    #[test]
    fn a_shared_yorkie_entry_answers_the_position() {
        let _path = game_path_lock();
        let (root, path) = walk(STARTPOS_B, &[]);
        let book = build_ykb(
            &[(path[0], vec![(m16(STARTPOS_B, "2g2f"), 0)], vec![])],
            &[],
        );
        let mut prng = Prng::new(1);
        let r = probe_book(
            Some(yprobe(&book, &path)),
            &[],
            false,
            &root,
            &cfg(),
            &mut prng,
        );
        let hit = r.hit.expect("yorkie hit");
        assert_eq!(usi(hit.best), "2g2f");
        // The entry records no score.
        assert_eq!(hit.value, 0);
        #[cfg(feature = "verbose1")]
        assert!(r.diagnostics.is_empty());
    }

    /// A position reached by two move orders: 7g7f 3c3d 2g2f and 2g2f 3c3d
    /// 7g7f. Its path-dependent entries can tell them apart.
    const TRANSPOSED: [&str; 3] = ["7g7f", "3c3d", "2g2f"];

    #[test]
    fn a_path_dependent_entry_applies_only_when_its_support_was_seen() {
        let _path = game_path_lock();
        let (here, path) = walk(STARTPOS_B, &TRANSPOSED);
        let (_, other_path) = walk(STARTPOS_B, &["2g2f", "3c3d", "7g7f"]);
        let key = sfen_pack(&here);
        assert_eq!(key, *other_path.last().unwrap(), "both orders transpose");
        let after_7g7f = path[1];

        let book = build_ykb(
            &[],
            &[(
                key,
                vec![(parse_usi_move("8c8d", &here).unwrap().move16(), 0)],
                vec![path[0], after_7g7f],
            )],
        );
        let mut prng = Prng::new(1);
        let hit = probe_book(
            Some(yprobe(&book, &path)),
            &[],
            false,
            &here,
            &cfg(),
            &mut prng,
        )
        .hit
        .expect("every support seen → hit");
        assert_eq!(usi(hit.best), "8c8d");

        // The other order never passed through the post-7g7f position.
        let mut prng = Prng::new(1);
        assert!(
            probe_book(
                Some(yprobe(&book, &other_path)),
                &[],
                false,
                &here,
                &cfg(),
                &mut prng
            )
            .hit
            .is_none(),
            "one support missing → miss"
        );
    }

    #[test]
    fn the_first_applying_path_dependent_entry_wins() {
        let _path = game_path_lock();
        let (here, path) = walk(STARTPOS_B, &TRANSPOSED);
        let key = sfen_pack(&here);
        let mv = |usi| parse_usi_move(usi, &here).unwrap().move16();
        let never_seen = sfen_pack(&pos(STARTPOS_W));
        let book = build_ykb(
            &[],
            &[
                (key, vec![(mv("8c8d"), 0)], vec![never_seen]),
                (key, vec![(mv("4a3b"), 0)], vec![path[1]]),
                (key, vec![(mv("2b8h+"), 0)], vec![path[0]]),
            ],
        );
        for seed in [1u64, 2, 99] {
            let mut prng = Prng::new(seed);
            let hit = probe_book(
                Some(yprobe(&book, &path)),
                &[],
                false,
                &here,
                &cfg(),
                &mut prng,
            )
            .hit
            .expect("hit");
            assert_eq!(usi(hit.best), "4a3b", "seed {seed}");
        }
    }

    #[test]
    fn a_yorkie_miss_falls_through_and_a_hit_shadows_the_ybb() {
        let _path = game_path_lock();
        let ybb = three_move_book();
        let mut c = cfg();
        c.eval_diff = 0; // the `.ybb` answer is 7g7f alone.
        let (root, path) = walk(STARTPOS_B, &[]);

        // A book that lacks the position: the `.ybb` answers.
        let elsewhere = sfen_pack(&pos(STARTPOS_W));
        let missing = build_ykb(
            &[(elsewhere, vec![(m16(STARTPOS_W, "3c3d"), 0)], vec![])],
            &[],
        );
        let mut prng = Prng::new(1);
        let hit = probe_book(
            Some(yprobe(&missing, &path)),
            one(&ybb),
            false,
            &root,
            &c,
            &mut prng,
        )
        .hit
        .expect("ybb hit");
        assert_eq!(usi(hit.best), "7g7f");

        // A book that has it: the yorkie book answers, whatever the `.ybb` says.
        let present = build_ykb(
            &[(path[0], vec![(m16(STARTPOS_B, "5g5f"), 0)], vec![])],
            &[],
        );
        let mut prng = Prng::new(1);
        let hit = probe_book(
            Some(yprobe(&present, &path)),
            one(&ybb),
            false,
            &root,
            &c,
            &mut prng,
        )
        .hit
        .expect("yorkie hit");
        assert_eq!(usi(hit.best), "5g5f");
        #[cfg(feature = "verbose2")]
        assert_eq!(hit.info_lines.len(), 1, "the .ybb moves are not merged in");
    }

    // --- A yorkie-book entry's `ybb_stop` value. ---

    /// A game the engine plays as Black: its turns are the positions after 0,
    /// 2, 4 and 6 of these moves (P0, P2, P4, P6).
    const STOP_GAME: [&str; 6] = ["7g7f", "3c3d", "2g2f", "8c8d", "2f2e", "8d8e"];

    /// The position after the first `n` moves of [`STOP_GAME`], and the game
    /// path to it.
    fn stop_game(n: usize) -> (Position, Vec<PackedSfen>) {
        walk(STARTPOS_B, &STOP_GAME[..n])
    }

    /// The move of [`STOP_GAME`] played from its position `n`, as a book move.
    fn stop_game_move(n: usize) -> u16 {
        let (here, _) = stop_game(n);
        parse_usi_move(STOP_GAME[n], &here).unwrap().move16()
    }

    /// A `.ybb` book answering the engine's two later turns: 2f2e at P4 and
    /// 6i7h at P6, and 8c8d at P3, a position of the opponent's.
    fn stop_game_ybb() -> Book {
        let rec = |n: usize, usi: &str| {
            let (here, _) = stop_game(n);
            let mv = parse_usi_move(usi, &here).unwrap().move16();
            (sfen_pack(&here), here.ply(), vec![(mv, 0, 0)])
        };
        let recs = vec![rec(3, "8c8d"), rec(4, "2f2e"), rec(6, "6i7h")];
        Book::from_memory(build_ybb(&recs)).expect("valid ybb")
    }

    /// A yorkie-book entry for position `n` of [`STOP_GAME`] playing the game's
    /// move there, with `support`.
    fn stop_entry(n: usize, support: Vec<PackedSfen>) -> YkEntry {
        let (_, path) = stop_game(n);
        (path[n], vec![(stop_game_move(n), 0)], support)
    }

    /// The key of position `n` of [`STOP_GAME`].
    fn stop_key(n: usize) -> PackedSfen {
        stop_game(n).1[n]
    }

    /// The engine's replies at P0, P2, P4 and P6 of one game of [`STOP_GAME`]
    /// from `book` and [`stop_game_ybb`]: each book move, or `None` where the
    /// engine searches. The caller holds [`game_path_lock`] and has started
    /// the game.
    fn play_stop_game(book: &YorkieBook) -> Vec<Option<String>> {
        let ybb = stop_game_ybb();
        [0, 2, 4, 6]
            .into_iter()
            .map(|n| {
                let (here, path) = stop_game(n);
                let mut prng = Prng::new(1);
                probe_book(
                    Some(yprobe(book, &path)),
                    one(&ybb),
                    false,
                    &here,
                    &cfg(),
                    &mut prng,
                )
                .hit
                .map(|hit| usi(hit.best))
            })
            .collect()
    }

    /// `Some` of each of `moves`, a reply; `None` for `"-"`, a search.
    fn replies(moves: &[&str]) -> Vec<Option<String>> {
        moves
            .iter()
            .map(|m| (*m != "-").then(|| (*m).to_string()))
            .collect()
    }

    /// A version-4 book with entries for P0 and P2, the stop of each key the
    /// value `stops` gives, and `extra` entries in the sections given.
    fn stop_book(
        stops: &[(usize, u16)],
        shared_extra: &[YkEntry],
        pathdep_extra: &[YkEntry],
    ) -> YorkieBook {
        let mut shared = vec![stop_entry(0, vec![]), stop_entry(2, vec![])];
        shared.extend_from_slice(shared_extra);
        let stops: Vec<(PackedSfen, u16)> = stops.iter().map(|&(n, s)| (stop_key(n), s)).collect();
        build_ykb_version(4, &shared, pathdep_extra, |key| {
            stops.iter().find(|(k, _)| k == key).map_or(0, |&(_, s)| s)
        })
    }

    #[test]
    fn a_side_to_move_stop_ends_the_ybb_for_the_rest_of_the_game() {
        let _path = game_path_lock();
        let book = stop_book(&[(2, 1)], &[], &[]);
        assert_eq!(
            play_stop_game(&book),
            replies(&["7g7f", "2g2f", "-", "-"]),
            "the .ybb book answers neither later turn"
        );

        // The next game consults the `.ybb` book again.
        clear_ybb_fallback();
        let (here, path) = stop_game(4);
        let ybb = stop_game_ybb();
        let mut prng = Prng::new(1);
        let hit = probe_book(
            Some(yprobe(&book, &path)),
            one(&ybb),
            false,
            &here,
            &cfg(),
            &mut prng,
        )
        .hit
        .expect("ybb hit");
        assert_eq!(usi(hit.best), "2f2e");
    }

    #[test]
    fn a_stopped_ybb_leaves_the_yorkie_book_answering() {
        let _path = game_path_lock();
        let (p6, _) = stop_game(6);
        let at_p6 = (
            sfen_pack(&p6),
            vec![(parse_usi_move("3i4h", &p6).unwrap().move16(), 0)],
            vec![],
        );
        let book = stop_book(&[(2, 1)], &[at_p6], &[]);
        assert_eq!(
            play_stop_game(&book),
            replies(&["7g7f", "2g2f", "-", "3i4h"]),
            "the yorkie book answers a later turn, the .ybb book none"
        );
    }

    #[test]
    fn a_side_not_to_move_stop_one_ply_back_ends_the_ybb() {
        let _path = game_path_lock();
        let shared = stop_book(&[(3, 2)], &[stop_entry(3, vec![])], &[]);
        assert_eq!(
            play_stop_game(&shared),
            replies(&["7g7f", "2g2f", "-", "-"]),
            "shared entry"
        );

        clear_ybb_fallback();
        let after_7g7f = stop_key(1);
        let seen = stop_book(&[(3, 2)], &[], &[stop_entry(3, vec![after_7g7f])]);
        assert_eq!(
            play_stop_game(&seen),
            replies(&["7g7f", "2g2f", "-", "-"]),
            "path-dependent entry, support seen"
        );

        clear_ybb_fallback();
        let never_seen = sfen_pack(&pos(STARTPOS_W));
        let unseen = stop_book(&[(3, 2)], &[], &[stop_entry(3, vec![never_seen])]);
        assert_eq!(
            play_stop_game(&unseen),
            replies(&["7g7f", "2g2f", "2f2e", "6i7h"]),
            "path-dependent entry, support not seen"
        );
    }

    #[test]
    fn no_stop_on_leaving_the_yorkie_book_keeps_the_ybb() {
        let _path = game_path_lock();
        let today = replies(&["7g7f", "2g2f", "2f2e", "6i7h"]);
        assert_eq!(
            play_stop_game(&stop_book(&[], &[], &[])),
            today,
            "no entry one ply back"
        );
        for one_back in [0, 1] {
            clear_ybb_fallback();
            let book = stop_book(&[(3, one_back)], &[stop_entry(3, vec![])], &[]);
            assert_eq!(
                play_stop_game(&book),
                today,
                "value {one_back} one ply back"
            );
        }
    }

    #[test]
    fn only_the_last_entry_before_the_miss_counts() {
        let _path = game_path_lock();
        let book = stop_book(&[(0, 1), (2, 0)], &[], &[]);
        assert_eq!(
            play_stop_game(&book),
            replies(&["7g7f", "2g2f", "2f2e", "6i7h"])
        );
    }

    #[test]
    fn a_version_3_file_and_an_all_zero_version_4_file_play_alike() {
        let _path = game_path_lock();
        let entries = [
            stop_entry(0, vec![]),
            stop_entry(2, vec![]),
            stop_entry(3, vec![]),
        ];
        let v3 = build_ykb(&entries, &[]);
        let v3_replies = play_stop_game(&v3);
        assert_eq!(v3_replies, replies(&["7g7f", "2g2f", "2f2e", "6i7h"]));
        clear_ybb_fallback();
        let v4 = build_ykb_version(4, &entries, &[], |_| 0);
        assert_eq!(play_stop_game(&v4), v3_replies);
    }

    /// The PV of the yorkie-book hit at P2: the `.ybb` move at P3, the
    /// opponent's, then the line ends at P4 when the stop has ended the `.ybb`
    /// book there, and goes on with the `.ybb` move otherwise.
    #[cfg(feature = "verbose2")]
    #[test]
    fn the_yorkie_pv_obeys_the_stop() {
        let _path = game_path_lock();
        let ybb = stop_game_ybb();
        let pv_at_p2 = |book: &YorkieBook| {
            clear_ybb_fallback();
            let (here, path) = stop_game(2);
            let mut prng = Prng::new(1);
            let hit = probe_book(
                Some(yprobe(book, &path)),
                one(&ybb),
                false,
                &here,
                &cfg(),
                &mut prng,
            )
            .hit
            .expect("yorkie hit");
            hit.info_lines[0]
                .pv
                .iter()
                .map(|&m| usi(m))
                .collect::<Vec<_>>()
        };
        assert_eq!(pv_at_p2(&stop_book(&[(2, 1)], &[], &[])), ["2g2f", "8c8d"]);
        assert_eq!(
            pv_at_p2(&stop_book(&[(2, 0)], &[], &[])),
            ["2g2f", "8c8d", "2f2e"]
        );
    }

    /// Startpos with three weighted moves.
    fn weighted_book(path: &[PackedSfen]) -> YorkieBook {
        build_ykb(
            &[(
                path[0],
                vec![
                    (m16(STARTPOS_B, "7g7f"), 39_322),
                    (m16(STARTPOS_B, "2g2f"), 19_661),
                    (m16(STARTPOS_B, "5g5f"), 6_553),
                ],
                vec![],
            )],
            &[],
        )
    }

    /// `book` decided as a game prepared from `seed` decides it.
    fn decide(book: &YorkieBook, seed: u64) {
        let mut prng = Prng::new(seed);
        book.decide(|| prng.rand_u16());
    }

    /// Once decided, an entry answers every probe of the game with the same
    /// move, whatever generator the probe is given; the same seed decides the
    /// same move again.
    #[test]
    fn a_decided_entry_answers_every_probe_alike() {
        let _path = game_path_lock();
        let (root, path) = walk(STARTPOS_B, &[]);
        let book = weighted_book(&path);
        let answers = |seed| {
            decide(&book, seed);
            (0..8u64)
                .map(|probe_seed| {
                    let mut prng = Prng::new(probe_seed);
                    usi(probe_book(
                        Some(yprobe(&book, &path)),
                        &[],
                        false,
                        &root,
                        &cfg(),
                        &mut prng,
                    )
                    .hit
                    .expect("hit")
                    .best)
                })
                .collect::<Vec<_>>()
        };
        for seed in [1u64, 12345, 99] {
            let first = answers(seed);
            assert!(
                first.iter().all(|mv| *mv == first[0]),
                "seed {seed}: {first:?}"
            );
            assert_eq!(answers(seed), first, "seed {seed}");
        }
    }

    /// The yorkie leg takes nothing from the probe's generator: what the
    /// generator gives next is what it would have given untouched.
    #[test]
    fn a_yorkie_hit_draws_nothing() {
        let _path = game_path_lock();
        let (root, path) = walk(STARTPOS_B, &[]);
        let book = weighted_book(&path);
        decide(&book, 5);
        let mut prng = Prng::new(31);
        probe_book(
            Some(yprobe(&book, &path)),
            &[],
            false,
            &root,
            &cfg(),
            &mut prng,
        )
        .hit
        .expect("hit");
        assert_eq!(prng.rand(u64::MAX), Prng::new(31).rand(u64::MAX));
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn decisions_follow_the_weights() {
        let _path = game_path_lock();
        let (root, path) = walk(STARTPOS_B, &[]);
        let book = weighted_book(&path);
        let n = 4000u32;
        let mut counts = std::collections::HashMap::<String, u32>::new();
        for seed in 1..=u64::from(n) {
            decide(&book, seed);
            let mut prng = Prng::new(1);
            let hit = probe_book(
                Some(yprobe(&book, &path)),
                &[],
                false,
                &root,
                &cfg(),
                &mut prng,
            )
            .hit
            .expect("hit");
            *counts.entry(usi(hit.best)).or_default() += 1;
        }
        for (mv, weight) in [("7g7f", 0.6), ("2g2f", 0.3), ("5g5f", 0.1)] {
            let share = f64::from(counts[mv]) / f64::from(n);
            assert!(
                (share - weight).abs() < 0.03,
                "{mv}: decided {share:.3}, weight {weight}"
            );
        }
    }

    /// Decide `book` for `n` games from one fixed-seed generator and probe the
    /// initial position once in each, counting the moves played.
    fn draw_counts(book: &YorkieBook, n: u32) -> std::collections::HashMap<String, u32> {
        let (root, path) = walk(STARTPOS_B, &[]);
        let mut games = Prng::new(20_261_201);
        let mut prng = Prng::new(1);
        let mut counts = std::collections::HashMap::new();
        for _ in 0..n {
            book.decide(|| games.rand_u16());
            let hit = probe_book(
                Some(yprobe(book, &path)),
                &[],
                false,
                &root,
                &cfg(),
                &mut prng,
            )
            .hit
            .expect("hit");
            *counts.entry(usi(hit.best)).or_default() += 1;
        }
        counts
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_two_move_entry_is_drawn_in_proportion_to_its_weights() {
        let _path = game_path_lock();
        let (_, path) = walk(STARTPOS_B, &[]);
        // 3/4 and 1/4 of 65,536.
        let book = build_ykb(
            &[(
                path[0],
                vec![
                    (m16(STARTPOS_B, "7g7f"), 49_152),
                    (m16(STARTPOS_B, "2g2f"), 16_384),
                ],
                vec![],
            )],
            &[],
        );
        let n = 20_000;
        let counts = draw_counts(&book, n);
        assert_eq!(counts.len(), 2, "{counts:?}");
        // Three standard deviations of a 3/4 share over 20,000 draws are
        // about 184 draws.
        let expected = n * 3 / 4;
        assert!(
            counts["7g7f"].abs_diff(expected) <= 184,
            "7g7f drawn {} times of {n}, expected about {expected}",
            counts["7g7f"]
        );
        assert_eq!(counts["7g7f"] + counts["2g2f"], n);
    }

    #[test]
    fn a_one_move_entry_weighted_0_is_always_drawn() {
        let _path = game_path_lock();
        let (_, path) = walk(STARTPOS_B, &[]);
        let book = build_ykb(
            &[(path[0], vec![(m16(STARTPOS_B, "5g5f"), 0)], vec![])],
            &[],
        );
        // Every draw takes the same path through the entry, so under miri a
        // few of them reach what all of them do.
        let n = if cfg!(miri) { 16 } else { 256 };
        let counts = draw_counts(&book, n);
        assert_eq!(counts.get("5g5f"), Some(&n), "{counts:?}");
    }

    #[test]
    fn the_yorkie_book_has_no_ply_limit() {
        let _path = game_path_lock();
        let (here, path) = walk(STARTPOS_B, &TRANSPOSED);
        let book = build_ykb(
            &[(
                sfen_pack(&here),
                vec![(parse_usi_move("8c8d", &here).unwrap().move16(), 0)],
                vec![],
            )],
            &[],
        );
        let mut c = cfg();
        c.book_moves = 0; // the `.ybb` would not be consulted at ply 4.
        let mut prng = Prng::new(1);
        let hit = probe_book(Some(yprobe(&book, &path)), &[], false, &here, &c, &mut prng)
            .hit
            .expect("a yorkie hit past BookMoves still plays");
        assert_eq!(usi(hit.best), "8c8d");
    }

    #[test]
    fn ignore_rate_100_skips_the_yorkie_book_too() {
        let _path = game_path_lock();
        let (root, path) = walk(STARTPOS_B, &[]);
        let book = weighted_book(&path);
        let mut c = cfg();
        c.ignore_rate = 100;
        for seed in [1u64, 2, 3] {
            let mut prng = Prng::new(seed);
            assert!(
                probe_book(Some(yprobe(&book, &path)), &[], false, &root, &c, &mut prng)
                    .hit
                    .is_none()
            );
        }
    }

    #[cfg(feature = "verbose2")]
    #[test]
    fn the_pv_and_ponder_follow_the_extended_path() {
        let _path = game_path_lock();
        // Root → 7g7f (yorkie, shared); after 7g7f → 3c3d (yorkie, path-dependent
        // on the root, which only the extended path carries); after 3c3d → 2g2f
        // (a `.ybb` entry, reached once the yorkie book misses).
        let (root, path) = walk(STARTPOS_B, &[]);
        let (one_ply, p1) = walk(STARTPOS_B, &["7g7f"]);
        let (two_ply, _) = walk(STARTPOS_B, &["7g7f", "3c3d"]);
        let book = build_ykb(
            &[(path[0], vec![(m16(STARTPOS_B, "7g7f"), 0)], vec![])],
            &[(
                p1[1],
                vec![(parse_usi_move("3c3d", &one_ply).unwrap().move16(), 0)],
                vec![path[0]],
            )],
        );
        let ybb = Book::from_memory(build_ybb(&[(
            sfen_pack(&two_ply),
            two_ply.ply(),
            vec![(parse_usi_move("2g2f", &two_ply).unwrap().move16(), 50, 10)],
        )]))
        .expect("valid ybb");

        let mut prng = Prng::new(1);
        let hit = probe_book(
            Some(yprobe(&book, &path)),
            one(&ybb),
            false,
            &root,
            &cfg(),
            &mut prng,
        )
        .hit
        .expect("hit");
        assert_eq!(usi(hit.best), "7g7f");
        assert_eq!(hit.ponder.map(usi), Some("3c3d".to_string()));
        assert_eq!(
            hit.info_lines[0]
                .pv
                .iter()
                .copied()
                .map(usi)
                .collect::<Vec<_>>(),
            vec!["7g7f", "3c3d", "2g2f"]
        );
        assert_eq!(hit.info_lines[0].depth, 0);
        assert_eq!(hit.info_lines[0].score, 0);
    }

    /// The example file of the published format specification's section for
    /// the version read: the code block after that section's hex-dump heading,
    /// one line per 16 bytes, each led by its offset.
    fn documented_example() -> YorkieBook {
        let doc = include_str!("../../../specs/yorkie-book-format.md");
        let mut lines = doc
            .lines()
            .skip_while(|l| *l != "## `YKBOOK01` バージョン 3")
            .skip(1)
            .take_while(|l| !l.starts_with("## "))
            .skip_while(|l| *l != "#### 16 進ダンプ")
            .skip(1);
        lines
            .by_ref()
            .find(|l| l.starts_with("```"))
            .expect("a code block after the heading");
        let bytes: Vec<u8> = lines
            .take_while(|l| !l.starts_with("```"))
            .flat_map(|l| l.split_whitespace().skip(1))
            .map(|b| u8::from_str_radix(b, 16).expect("a hex byte"))
            .collect();
        YorkieBook::from_bytes(bytes).expect("the documented example is valid")
    }

    /// The specification's example file, probed from real game paths: its
    /// entries answer as the example describes them, its keys are these
    /// positions packed, and its moves widen to these legal moves.
    #[test]
    fn the_documented_example_answers_as_its_entries_describe() {
        let _path = game_path_lock();
        let book = documented_example();
        let probe = |moves: &[&str], start: &str| {
            let (here, path) = walk(start, moves);
            let mut prng = Prng::new(7);
            probe_book(
                Some(yprobe(&book, &path)),
                &[],
                false,
                &here,
                &cfg(),
                &mut prng,
            )
            .hit
            .map(|h| usi(h.best))
        };

        // The shared entry: a 16-bit draw below 39,322 picks 7g7f, the rest
        // 2g2f, decided before the game from its first draw. Under miri, the
        // first seed for each of the two: every seed that draws a move takes
        // the path the first one did.
        let mut drawn = Vec::new();
        for seed in 1..=64u64 {
            let expected = if Prng::new(seed).rand_u16() < 39_322 {
                "7g7f"
            } else {
                "2g2f"
            };
            if cfg!(miri) && drawn.contains(&expected) {
                continue;
            }
            drawn.push(expected);
            let (root, path) = walk(STARTPOS_B, &[]);
            decide(&book, seed);
            let mut prng = Prng::new(seed);
            let hit = probe_book(
                Some(yprobe(&book, &path)),
                &[],
                false,
                &root,
                &cfg(),
                &mut prng,
            )
            .hit
            .expect("shared hit");
            assert_eq!(usi(hit.best), expected, "seed {seed}");
        }
        assert!(
            drawn.contains(&"7g7f") && drawn.contains(&"2g2f"),
            "the seeds draw both moves"
        );

        assert_eq!(
            probe(&["2g2f", "3c3d", "7g7f"], STARTPOS_B).as_deref(),
            Some("8c8d")
        );
        assert_eq!(
            probe(&["7g7f", "3c3d", "2g2f"], STARTPOS_B).as_deref(),
            Some("4a3b")
        );
        let (p, _) = walk(STARTPOS_B, &["7g7f", "3c3d", "2g2f"]);
        let p_sfen = "lnsgkgsnl/1r5b1/pppppp1pp/6p2/9/2P4P1/PP1PPPP1P/1B5R1/LNSGKGSNL w - 4";
        assert_eq!(sfen_pack(&pos(p_sfen)), sfen_pack(&p));
        assert_eq!(
            probe(&[], p_sfen),
            None,
            "a game that starts at the position has seen neither support"
        );
        assert_eq!(probe(&["7g7f"], STARTPOS_B), None);
    }

    // --- Repetition through the book's own lines. ---

    /// The king shuffle that returns the initial board to itself.
    const KING_CYCLE: [&str; 4] = ["5i5h", "5a5b", "5h5i", "5b5a"];

    /// A book in which the initial position offers `5i5h` (50) and `7g7f`
    /// (`quiet`), and the line after `5i5h` is the king shuffle, the best move of
    /// each of its positions, back to the initial position. With `complete`
    /// unset the book lacks the shuffle's last position, so its line leaves the
    /// book there.
    fn king_cycle_book(quiet: i16, complete: bool) -> Book {
        let mut recs = vec![(
            sfen_pack(&pos(STARTPOS_B)),
            1u16,
            vec![
                (m16(STARTPOS_B, "5i5h"), 50, 20),
                (m16(STARTPOS_B, "7g7f"), quiet, 20),
            ],
        )];
        let steps = if complete { 3 } else { 2 };
        for n in 1..=steps {
            let (p, _) = walk(STARTPOS_B, &KING_CYCLE[..n]);
            let mv = parse_usi_move(KING_CYCLE[n], &p).expect("legal").move16();
            let value = if n % 2 == 0 { 50 } else { -50 };
            recs.push((sfen_pack(&p), p.ply(), vec![(mv, value, 20)]));
        }
        Book::from_memory(build_ybb(&recs)).expect("valid ybb")
    }

    /// A config whose eval gap keeps both root moves of [`king_cycle_book`].
    fn cycle_cfg(repetition_ply: u16) -> BookConfig {
        BookConfig {
            eval_diff: 30,
            repetition_ply,
            ..cfg()
        }
    }

    fn picks(book: &Book, root: &Position, c: &BookConfig, seed: u64) -> Option<String> {
        let mut prng = Prng::new(seed);
        probe_book(None, one(book), true, root, c, &mut prng)
            .hit
            .map(|hit| usi(hit.best))
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_king_cycle_in_the_book_is_avoided_when_another_move_is_left() {
        let book = king_cycle_book(40, true);
        let root = pos(STARTPOS_B);

        // Without the look-ahead both moves are drawn from.
        let old = (1u64..=64)
            .find(|&seed| picks(&book, &root, &cycle_cfg(1), seed).as_deref() == Some("5i5h"))
            .expect("some seed draws the king move");
        assert_eq!(
            picks(&book, &root, &cycle_cfg(1), old).as_deref(),
            Some("5i5h"),
            "the ply limit at 1 is the old probe"
        );

        // The line after 5i5h is back at the root on ply 4.
        for seed in (1u64..=64).chain([old]) {
            assert_eq!(
                picks(&book, &root, &cycle_cfg(16), seed).as_deref(),
                Some("7g7f"),
                "seed {seed}"
            );
            assert_eq!(
                picks(&book, &root, &cycle_cfg(4), seed).as_deref(),
                Some("7g7f"),
                "seed {seed}"
            );
        }
        assert_eq!(
            picks(&book, &root, &cycle_cfg(3), old).as_deref(),
            Some("5i5h"),
            "a line cut off before the draw keeps the value"
        );

        #[cfg(feature = "verbose1")]
        {
            let mut prng = Prng::new(old);
            let r = probe_book(None, one(&book), true, &root, &cycle_cfg(16), &mut prng);
            let draw = crate::qsearch::root_draw_value(Color::Black);
            assert_eq!(
                r.diagnostics.iter().map(message).collect::<Vec<_>>(),
                vec![format!(
                    "BookRepetition : 5i5h book_value 50 -> {draw} (draw line in 4 plies)"
                )]
            );
            let mut prng = Prng::new(old);
            let r = probe_book(None, one(&book), true, &root, &cycle_cfg(1), &mut prng);
            assert!(r.diagnostics.is_empty(), "{:?}", r.diagnostics);
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_line_that_leaves_the_book_keeps_its_value() {
        let book = king_cycle_book(40, false);
        let root = pos(STARTPOS_B);
        let drawn: Vec<_> = (1u64..=64)
            .filter_map(|seed| picks(&book, &root, &cycle_cfg(16), seed))
            .collect();
        assert!(drawn.iter().any(|m| m == "5i5h"), "{drawn:?}");
        assert!(drawn.iter().any(|m| m == "7g7f"), "{drawn:?}");
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_draw_better_than_every_other_move_is_played() {
        // 7g7f is worth less than the draw, so the cycle is the best there is.
        let book = king_cycle_book(-100, true);
        let root = pos(STARTPOS_B);
        let c = BookConfig {
            eval_diff: 99_999,
            ..cycle_cfg(16)
        };
        for seed in 1u64..=16 {
            assert_eq!(
                picks(&book, &root, &c, seed).as_deref(),
                Some("5i5h"),
                "seed {seed}"
            );
        }
    }

    #[test]
    fn a_repeated_root_leaves_the_book_only_when_asked() {
        let book = three_move_book();
        let (root, _) = walk(STARTPOS_B, &KING_CYCLE);
        let mut c = cfg();
        c.eval_diff = 0;

        let mut prng = Prng::new(1);
        let r = probe_book(None, one(&book), true, &root, &c, &mut prng);
        assert_eq!(r.hit.map(|hit| usi(hit.best)).as_deref(), Some("7g7f"));

        c.ignore_repeated_root = true;
        let mut prng = Prng::new(1);
        let r = probe_book(None, one(&book), true, &root, &c, &mut prng);
        assert!(r.hit.is_none(), "a repeated root is left to the search");
        #[cfg(feature = "verbose1")]
        assert_eq!(
            r.diagnostics.iter().map(message).collect::<Vec<_>>(),
            vec!["BookRepetition : root position occurred 2 times in this game, ignoring book."]
        );

        // A root reached for the first time is answered as before.
        let mut prng = Prng::new(1);
        let r = probe_book(None, one(&book), true, &pos(STARTPOS_B), &c, &mut prng);
        assert_eq!(r.hit.map(|hit| usi(hit.best)).as_deref(), Some("7g7f"));
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn the_yorkie_book_answers_as_before_with_both_measures_on() {
        let _path = game_path_lock();
        // The root has occurred before, and the `.ybb` book has the king cycle
        // in it, so both measures would act on a `.ybb` answer.
        let (root, path) = walk(STARTPOS_B, &KING_CYCLE);
        let ybb = king_cycle_book(40, true);
        let yorkie = weighted_book(&path);
        let off = cycle_cfg(1);
        let on = BookConfig {
            ignore_repeated_root: true,
            ..cycle_cfg(16)
        };

        let mut prng = Prng::new(1);
        assert!(
            probe_book(None, one(&ybb), true, &root, &on, &mut prng)
                .hit
                .is_none(),
            "the `.ybb` book alone is left at this root"
        );

        for seed in 1u64..=32 {
            let answer = |c: &BookConfig| {
                let mut prng = Prng::new(seed);
                let r = probe_book(
                    Some(yprobe(&yorkie, &path)),
                    one(&ybb),
                    true,
                    &root,
                    c,
                    &mut prng,
                );
                #[cfg(feature = "verbose1")]
                assert!(r.diagnostics.is_empty(), "{:?}", r.diagnostics);
                let hit = r.hit.expect("yorkie hit");
                #[cfg(feature = "verbose1")]
                assert_eq!(hit.source, BookSource::Yorkie);
                (usi(hit.best), hit.value, prng.rand(u64::MAX))
            };
            assert_eq!(answer(&on), answer(&off), "seed {seed}");
        }
    }
}
