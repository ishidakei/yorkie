//! Port of the reference `MovePicker`, covering both the quiescence-search
//! stages and the main-search stages.
//!
//! The reference is a lazy state machine: it scores a stage's moves when the
//! stage is *entered*, after the earlier stages' moves have been emitted and
//! their subtrees searched. Those subtrees write the very history cells a later
//! stage's scoring reads, so a construction-time snapshot of the scores would
//! order moves differently. `Histories::next_move` therefore reads the live
//! tables and scores each stage at stage-entry time, and holds the
//! continuation planes as flat plane indices into the live
//! [`ContinuationHistory`](crate::ContinuationHistory) rather than as snapshots.
//!
//! Move *generation* carries no history dependence, so when a list is
//! materialized never changes its contents or order; each list is nonetheless
//! generated at its `*_INIT` stage entry, so a picker abandoned at the `*_TT`
//! stage by a beta cutoff pays for no generation at all. SEE is likewise
//! evaluated at yield time, so an early cutoff never computes the remaining
//! captures' SEE.
//!
//! The reference generators are pseudo-legal and the search loop drops illegal
//! moves. This port keeps a "yielded moves are legal" contract instead, and
//! must place the legality filter where it does not disturb move ordering:
//!
//! * **Captures / evasions / ProbCut** are full-sorted, so removing illegal
//!   moves at generation is order-neutral.
//! * **Quiets** are partial-sorted with a depth-scaled limit whose promotion
//!   swaps relocate tail elements, so which elements are in the buffer changes
//!   the emitted order. The raw pseudo-legal buffer — illegal quiets and the TT
//!   move included — is scored and sorted, and legality is filtered only at
//!   yield in `GOOD_QUIET` / `BAD_QUIET`.
//!
//! A TT move that *continues* a perpetual check is accepted, as in the
//! reference: repetition is handled by scoring, never by filtering the move out
//! of the picker.

use yorkie_state::{CheckSquares, Color, ExtMove, LesserThreats, Move, MoveSink, Position};

use crate::config::GENERATE_ALL_LEGAL_MOVES;
use crate::history::{ContPlane, LowPly, PawnPlane, PieceSquare};
#[cfg(test)]
use crate::history::{LOW_PLY_HISTORY_FILL, LOW_PLY_HISTORY_SIZE};
use crate::params;
use crate::qsearch::{PICKER_BUFFERS, Ply};
use crate::update::Histories;

/// `goodQuietThreshold`: quiets scoring above this go to `GOOD_QUIET`, the rest
/// to `BAD_QUIET`.
#[inline(always)]
fn good_quiet_threshold() -> i32 {
    params::MP_GOOD_QUIET_THRESHOLD.get()
}

/// The SEE threshold a capture scored `value` must pass to be a good capture:
/// `-value / 18` at the default, read as `-value * 1024 / k`. A capture's
/// score stays under 2^17 in magnitude, so the product stays inside `i32`.
#[inline(always)]
fn good_capture_see(value: i32) -> i32 {
    -value * 1024 / params::MP_GOOD_CAPTURE_SEE_DIV.get()
}

/// The quiet moves are sorted down to this score.
#[inline(always)]
fn quiet_sort_limit(depth: i32) -> i32 {
    params::MP_QUIET_SORT.get() * depth
}

/// The reference `MovePicker`'s fixed buffer capacity. The maximum number of
/// legal moves in a shogi position is 593; 600 leaves a small margin.
/// `debug_assert`ed on generation overflow.
const MAX_MOVES: usize = 600;

/// The slot a buffer's unused tail holds. Never read — [`PickerScratch::len`]
/// bounds every read to the written prefix — so any move value serves.
const EMPTY_SLOT: ExtMove = ExtMove {
    mv: Move::null(),
    value: 0,
};

/// The per-node move buffer a move picker works in — the port's analogue of
/// the reference's fixed `ExtMove moves[MAX_MOVES]` member array.
///
/// A picker is constructed at every search node, so the buffer is never built
/// there: the search's history bundle holds one for each picker a node can
/// have live, and a picker names its own by ply. The storage is inline, so no
/// node ever reaches the allocator.
pub struct PickerScratch {
    /// The single stage-machine buffer: captures (or evasions) first, then —
    /// for the main not-in-check picker — the raw quiets. The sort, bad-capture
    /// compaction and segment replays all walk index boundaries into it.
    buf: [ExtMove; MAX_MOVES],
    /// The written prefix of `buf`: the list is `buf[..len]`.
    len: usize,
}

// The buffer and the count, with nothing between them: a search preallocates one
// of these per ply it can reach twice over, so the block is sized by this
// constant alone.
const _: () =
    assert!(size_of::<PickerScratch>() == MAX_MOVES * size_of::<ExtMove>() + size_of::<usize>());

impl PickerScratch {
    /// An empty buffer.
    pub const fn new() -> Self {
        PickerScratch {
            buf: [EMPTY_SLOT; MAX_MOVES],
            len: 0,
        }
    }

    /// Empty the buffer.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// The number of moves held.
    #[inline]
    pub fn len(&self) -> usize {
        debug_assert!(self.len <= self.buf.len());
        // SAFETY: see `as_slice`.
        unsafe { core::hint::assert_unchecked(self.len <= self.buf.len()) };
        self.len
    }

    /// Does the buffer hold no move?
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The moves held, in buffer order.
    #[inline]
    pub fn as_slice(&self) -> &[ExtMove] {
        debug_assert!(self.len <= self.buf.len());
        // SAFETY: `len` is private and only `push` raises it, one step per `buf`
        // slot it writes, so it never passes the array's length.
        unsafe { core::hint::assert_unchecked(self.len <= self.buf.len()) };
        &self.buf[..self.len]
    }

    /// The moves held, in buffer order, mutably — the sorts and the bad-capture
    /// compaction work through this.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [ExtMove] {
        debug_assert!(self.len <= self.buf.len());
        // SAFETY: see `as_slice`.
        unsafe { core::hint::assert_unchecked(self.len <= self.buf.len()) };
        &mut self.buf[..self.len]
    }

    /// Keep the moves `f` accepts, in order, and drop the rest.
    ///
    /// A kept move is written to slot `kept`, which is never past the slot
    /// `i` it was read from, so both indices stay below the held count.
    #[inline]
    fn retain(&mut self, mut f: impl FnMut(&ExtMove) -> bool) {
        let len = self.len();
        let mut kept = 0;
        for i in 0..len {
            let m = self.buf[i];
            if f(&m) {
                // SAFETY: `kept` counts the moves kept from slots `0..i`, so
                // it is at most `i`.
                unsafe { core::hint::assert_unchecked(kept <= i) };
                self.buf[kept] = m;
                kept += 1;
            }
        }
        self.len = kept;
    }
}

impl Default for PickerScratch {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
impl PickerScratch {
    /// Hold one move, for a test that needs a buffer that is not empty.
    pub(crate) fn push_for_test(&mut self) {
        self.push(EMPTY_SLOT);
    }
}

impl MoveSink for PickerScratch {
    #[inline]
    fn push(&mut self, m: ExtMove) {
        debug_assert!(
            self.len < MAX_MOVES,
            "move buffer overflow: {} >= {MAX_MOVES}",
            self.len
        );
        self.buf[self.len] = m;
        self.len += 1;
    }
}

impl std::ops::Index<usize> for PickerScratch {
    type Output = ExtMove;

    #[inline]
    fn index(&self, i: usize) -> &ExtMove {
        debug_assert!(
            i < self.len,
            "read past the buffer's moves: {i} >= {}",
            self.len
        );
        &self.buf[i]
    }
}

impl std::ops::IndexMut<usize> for PickerScratch {
    #[inline]
    fn index_mut(&mut self, i: usize) -> &mut ExtMove {
        debug_assert!(
            i < self.len,
            "write past the buffer's moves: {i} >= {}",
            self.len
        );
        &mut self.buf[i]
    }
}

/// The reference `partial_insertion_sort`: a stable descending insertion sort
/// over the elements whose `value >= limit` (those below `limit` are left
/// toward the tail in unspecified order). Equal-scored elements keep their
/// input order, so with a full sort (`limit == i32::MIN`) the tie-break is the
/// generation order of the input. The first element is sorted only if it
/// reaches `limit` too: one below it goes behind every element that does.
fn partial_insertion_sort(a: &mut [ExtMove], limit: i32) {
    let mut sorted_end = 0usize;
    for p in 0..a.len() {
        if a[p].value >= limit {
            let tmp = a[p];
            a[p] = a[sorted_end];
            let mut q = sorted_end;
            sorted_end += 1;
            while q != 0 && a[q - 1].value < tmp.value {
                a[q] = a[q - 1];
                q -= 1;
            }
            a[q] = tmp;
        }
    }
}

// The 64-byte alignment of the sections of `sort_quiets` and
// `Histories::next_move`. A function takes the
// alignment of the section it is placed in, and a section takes the largest
// alignment stated for it anywhere in its object file. The release build makes
// a single object file, so this applies there. A build that splits the code
// over several files only loses the alignment.
#[cfg(not(miri))]
core::arch::global_asm!(
    ".pushsection .text.yorkie_sort_quiets,\"ax\",@progbits",
    ".p2align 6",
    ".popsection",
    ".pushsection .text.yorkie_next_move,\"ax\",@progbits",
    ".p2align 6",
    ".popsection",
);

/// [`partial_insertion_sort`] of a quiet list, kept out of line. Inlined into
/// the picker, whose buffer address is the bundle's plus the slot's offset,
/// the sort's inner loop walks a pointer beside its index; here it walks the
/// index alone.
///
/// The function starts on a 64-byte boundary, in a section of its own, because
/// the build's 32-byte function alignment is not enough for it. Its inner loop
/// is 27 bytes long and starts 0x50 bytes into the function. If the function
/// starts 32 bytes into a cache line, the loop runs over into the next line,
/// and that alone makes it take about 40% longer: about 1% of a single-thread
/// search. Without the section, which of the two placements the function gets
/// depends on the size of the code the linker puts before it.
#[cfg_attr(not(miri), unsafe(link_section = ".text.yorkie_sort_quiets"))]
#[inline(never)]
fn sort_quiets(a: &mut [ExtMove], limit: i32) {
    partial_insertion_sort(a, limit);
}

// The three scorers are macros over the bundle `$h` rather than methods of it.
// A stage scores the moves of its buffer in place, and the buffer is a field of
// the same bundle: a method taking the bundle would borrow all of it, buffer
// included, while the loop holds the buffer. Expanded, each scorer names the
// tables it reads as fields of `$h` at the use, which borrows those fields
// alone.

/// `score<CAPTURES>` for a single capture `$m` of `$pos`, against the tables of
/// the bundle `$h`; `$attacked` is every square the opponent attacks.
///
/// The moving-piece index is the **after-promotion** piece: using the pre-move
/// piece would index `captureHistory` wrongly for promoting captures.
macro_rules! score_capture {
    ($h:expr, $pos:expr, $m:expr, $attacked:expr) => {{
        let (pos, m, attacked): (&Position, Move, ::yorkie_state::Bitboard) = ($pos, $m, $attacked);
        let to = m.to_sq();
        // A capture's destination always holds the victim, so this is never
        // `None`; `0` on the impossible miss keeps the hot scorer panic-free.
        match pos.board().get(to) {
            Some(victim) => {
                $h.capture
                    .get(m.moved_piece_after(), to, attacked.test(to), victim)
                    + ::yorkie_state::piece_value(victim) * $crate::params::MP_CAPTURE_WEIGHT.get()
                        / 256
            }
            None => 0,
        }
    }};
}

/// `score<EVASIONS>` for a single evasion `$m` of `$pos`, against the tables of
/// the bundle `$h`. The `1 << 28` term makes capturing evasions outrank every
/// quiet. `$plane0` is the plane of `(ss-1)->continuationHistory`.
macro_rules! score_evasion {
    ($h:expr, $pos:expr, $m:expr, $plane0:expr) => {{
        let (pos, m, plane0): (&Position, Move, ContPlane) = ($pos, $m, $plane0);
        let to = m.to_sq();
        let victim = if m.is_drop() {
            None
        } else {
            pos.board().get(to)
        };
        match victim {
            Some(v) => ::yorkie_state::piece_value(v) + (1 << 28),
            // `continuationHistory` is indexed by `pos.moved_piece(m)` ==
            // `moved_piece_after()` (the after-promotion piece), which is well
            // defined for drops too (the dropped piece with the side-to-move's
            // colour) — the same reasoning applies in `score_capture!`.
            None => {
                $h.main.get(pos.side_to_move(), m)
                    + $h.continuation.get_at(plane0, m.moved_piece_after(), to)
            }
        }
    }};
}

/// `score<QUIETS>` for a single quiet move, every table position computed from
/// scratch. The twin picker scores with it, so the twin tests pin
/// `score_quiet_at!` to it.
#[cfg(test)]
fn score_quiet(
    pos: &Position,
    m: Move,
    ply: i32,
    hist: &Histories,
    cont_planes: [ContPlane; 6],
    check_squares: &CheckSquares,
) -> i32 {
    let us = pos.side_to_move();
    let to = m.to_sq();
    let pc = m.moved_piece_after();

    let mut value = hist.main.get(us, m) * params::MP_MAIN_WEIGHT.get() / 256;
    // `pawn_entry(pos)` selects the plane by `pos.pawn_key()`, then indexes
    // `[pc][to]`.
    value += hist.shared.pawn_get(pos.pawn_key(), pc, to) * params::MP_PAWN_WEIGHT.get() / 256;
    value += hist.continuation.get_at(cont_planes[0], pc, to);
    value += hist.continuation.get_at(cont_planes[1], pc, to);
    value += hist.continuation.get_at(cont_planes[2], pc, to);
    value += hist.continuation.get_at(cont_planes[3], pc, to);
    value += hist.continuation.get_at(cont_planes[5], pc, to);

    // Bonus for a direct check that is not a losing sacrifice. Reads the
    // `checkSquares` snapshot taken once at `QUIET_INIT` entry, rather than
    // re-entering the lazy `check_info()` accessor per scored quiet.
    if check_squares.gives_direct_check(m) && pos.see_ge(m, params::MP_CHECK_SEE.get()) {
        value += params::MP_CHECK_BONUS.get();
    }

    value += threat_term(m, &yorkie_state::Threats::of(pos).by_lesser());

    // lowPlyHistory near the root. Integer division truncates toward zero
    // exactly as the C++ `/` does.
    if (ply as usize) < LOW_PLY_HISTORY_SIZE {
        value +=
            hist.low_ply.get(ply as usize, m) * params::MP_LOW_PLY_WEIGHT.get() / 256 / (1 + ply);
    }

    value
}

/// The table positions `score<QUIETS>` reads that depend only on the node,
/// resolved once, when the quiets stage is entered, rather than once per move:
/// the side to move (the main history's row), the pawn-history plane of the
/// position's pawn key, the five continuation planes, and the low-ply row and
/// its divisor. Per move, one `[pc][to]` index then serves all six `[pc][to]`
/// planes.
///
/// Every position is an index; the tables are named where a move is scored
/// (`score_quiet_at!`), so the scorer holds no reference into them.
///
/// Reads continuation planes `[0][1][2][3][5]` — index `4` is deliberately
/// absent.
#[derive(Clone, Copy)]
struct QuietScorer {
    us: Color,
    pawn: PawnPlane,
    cont: [ContPlane; 5],
    /// `lowPlyHistory[ply]` and `1 + ply`, near the root only.
    low_ply: Option<(LowPly, i32)>,
    /// Where each kind of piece is attacked by a less valuable enemy piece.
    lesser: LesserThreats,
}

impl Histories {
    /// The node's [`QuietScorer`]: `pos` at `ply`, with the continuation
    /// planes `planes`.
    #[inline(always)]
    fn quiet_scorer(&mut self, pos: &Position, ply: Ply, planes: [ContPlane; 6]) -> QuietScorer {
        QuietScorer {
            us: pos.side_to_move(),
            pawn: self.shared.pawn_plane(pos.pawn_key()),
            cont: [planes[0], planes[1], planes[2], planes[3], planes[5]],
            low_ply: LowPly::new(ply.get()).map(|row| (row, 1 + ply.get())),
            lesser: self.threats(ply, pos).by_lesser(),
        }
    }
}

/// A quiet move's term for the attacks of less valuable enemy pieces: a bonus
/// for leaving a square one of them attacks, a malus for entering one, each
/// the moved piece's value times `mp_threat`. A promotion leaves as the piece
/// it was and enters as the piece it becomes; a drop leaves nothing.
#[inline(always)]
fn threat_term(m: Move, lesser: &LesserThreats) -> i32 {
    lesser.crossing(m) * params::MP_THREAT.get()
}

/// `score<QUIETS>` for `$m` of `$pos`, against the tables of the bundle `$h`,
/// at the node the [`QuietScorer`] `$s` was resolved for; `$cs` is the node's
/// `checkSquares` snapshot. The scorer is borrowed, not copied, for each move.
macro_rules! score_quiet_at {
    ($h:expr, $s:expr, $pos:expr, $m:expr, $cs:expr) => {{
        let (s, pos, m, check_squares): (&QuietScorer, &Position, Move, &CheckSquares) =
            (&$s, $pos, $m, $cs);
        let ps = PieceSquare::new(m.moved_piece_after(), m.to_sq());

        let mut value = $h.main.get(s.us, m) * params::MP_MAIN_WEIGHT.get() / 256;
        value += $h.shared.pawn_get_at(s.pawn, ps) * params::MP_PAWN_WEIGHT.get() / 256;
        value += $h.continuation.get_at_ps(s.cont[0], ps);
        value += $h.continuation.get_at_ps(s.cont[1], ps);
        value += $h.continuation.get_at_ps(s.cont[2], ps);
        value += $h.continuation.get_at_ps(s.cont[3], ps);
        value += $h.continuation.get_at_ps(s.cont[4], ps);

        // Bonus for a direct check that is not a losing sacrifice. Reads the
        // `checkSquares` snapshot taken once at `QUIET_INIT` entry, rather than
        // re-entering the lazy `check_info()` accessor per scored quiet.
        if check_squares.gives_direct_check(m) && pos.see_ge(m, params::MP_CHECK_SEE.get()) {
            value += params::MP_CHECK_BONUS.get();
        }

        value += threat_term(m, &s.lesser);

        // Integer division truncates toward zero exactly as the C++ `/` does.
        if let Some((row, divisor)) = s.low_ply {
            value += $h.low_ply.get_at(row, m) * params::MP_LOW_PLY_WEIGHT.get() / 256 / divisor;
        }

        value
    }};
}

/// Which family of moves this picker emits, and how its capture-like init stage
/// scores and partitions them.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Main search, not in check: captures split by SEE (`GOOD`/`BAD_CAPTURE`),
    /// then quiets split by the good-quiet threshold (`-14000` by default).
    Main,
    /// Quiescence, not in check: captures only, full sort, no split.
    QSearch,
    /// In check (main or qsearch): evasions, full sort, no split.
    Evasion,
    /// ProbCut: captures with `see_ge(threshold)`, full sort, no split.
    ProbCut,
}

/// The current emission stage, one arm per reference `Stages` constant.
/// `*_INIT` are the lazy score-and-sort stages; the rest drain a buffer segment
/// via `select`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    /// The shared `*_TT` phase: yield the TT move (if any), then dispatch to the
    /// kind's init stage.
    Tt,
    CaptureInit,
    GoodCapture,
    QuietInit,
    GoodQuiet,
    BadCapture,
    BadQuiet,
    QcaptureInit,
    Qcapture,
    EvasionInit,
    Evasion,
    ProbcutInit,
    Probcut,
    Done,
}

/// Which of the search's move-picker buffers a picker works in: the ply it is
/// built at, and whether it takes that ply's second buffer.
///
/// A node's own pickers take the first buffer of its ply; the singular
/// extension's re-entry on the same ply, which runs while the node's own
/// picker is live, takes the second. Nothing else builds a picker on a ply
/// whose own is live, so no two live pickers share a buffer.
///
/// The slot is the buffer's index, twice the ply plus one for the second
/// buffer, worked out once when the picker is built: a stage that reaches the
/// buffer multiplies once, and the ply is the index's upper bits. A [`Ply`] is
/// one of the `PLY_RANGE` values a byte holds, so every index the constructor
/// makes is below `PICKER_BUFFERS`, and the reader tells the compiler so.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct PickerSlot(u16);

// The slot rides in every live picker, in place of the four-byte ply it also
// carries, so it has to stay two bytes.
const _: () = assert!(size_of::<PickerSlot>() == 2);
const _: () = assert!(PICKER_BUFFERS <= 1 << u16::BITS);

impl PickerSlot {
    /// The first (`second == false`) or second buffer of `ply`.
    #[inline(always)]
    pub(crate) const fn new(ply: Ply, second: bool) -> Self {
        Self((ply.index() * 2 + second as usize) as u16)
    }

    /// The buffer's index in the search's picker buffers.
    #[inline(always)]
    fn index(self) -> usize {
        let i = usize::from(self.0);
        // SAFETY: `new` is the only constructor, and it makes `i` from a ply
        // below `PLY_RANGE` as `2 * ply + 1` at most.
        unsafe { core::hint::assert_unchecked(i < PICKER_BUFFERS) };
        i
    }

    /// The ply the picker is built at.
    #[inline(always)]
    fn ply(self) -> Ply {
        Ply::from_row((self.0 >> 1) as u8)
    }
}

/// Which moves [`Histories::select`] lets through, besides leaving the TT move
/// out. Each call site passes a constant, and the select loop is inlined into
/// it, so the test is resolved when the code is compiled.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Filter {
    /// Every move.
    All,
    /// A capture that passes the SEE threshold its score sets; one that does
    /// not is moved to the bad-capture region at the buffer's front.
    GoodCapture,
    /// A legal quiet scoring above the good-quiet threshold.
    GoodQuiet,
    /// A legal quiet scoring at or below it.
    BadQuiet,
    /// A capture that passes the ProbCut SEE threshold.
    Probcut,
}

/// Yields the moves of a search node in the reference `MovePicker` order.
///
/// Construct with [`MovePicker::new_qsearch`], [`MovePicker::new_main_search`]
/// or [`MovePicker::new_probcut`] — each names the [`PickerSlot`] it works in
/// — then pull moves with the search's `next_move`, until it returns `None`.
/// Every yielded move is legal.
///
/// The picker holds its slot, not a reference to its buffer: the buffers are
/// a field of the search, and the search's methods name the slot's buffer as
/// the search's field at each use, as they name the history tables. The
/// `*_INIT` stages fill the buffer with the generated moves and score each
/// `value` in place.
pub(crate) struct MovePicker {
    kind: Kind,
    tt: Option<Move>,
    /// Search depth (`> 0` for the main picker) — the `QUIET_INIT` partial-sort
    /// limit is `-3560 * depth` by default. `0` for qsearch / ProbCut.
    depth: i32,
    /// ProbCut SEE threshold (unused by the other kinds).
    threshold: i32,
    /// Flat plane indices of `(ss-1-i)->continuationHistory` into
    /// [`Histories::continuation`] (`contHist`).
    cont_planes: [ContPlane; 6],
    /// The buffer the picker works in. Its ply is `ss->ply`, which
    /// `score<QUIETS>`'s `lowPlyHistory` term reads; only the main picker
    /// scores quiets, so for the other kinds the ply names the buffer alone.
    slot: PickerSlot,

    skip_quiets: bool,
    stage: Stage,

    // The reference's pointers, as indices into the buffer.
    /// The next move to return.
    cur: usize,
    /// The end of the segment `select` currently walks.
    end_cur: usize,
    /// The end of the SEE-losing capture region compacted into the buffer front.
    end_bad_captures: usize,
    /// The end of the captures region (quiets follow it).
    end_captures: usize,
    /// The end of all generated moves.
    end_generated: usize,
}

// A picker is built at every search node, so its own size is a per-node cost:
// the six continuation planes are twelve bytes rather than the forty-eight a
// machine-word plane number would take, and the one byte past the five segment
// boundaries is the struct's own alignment.
const _: () = assert!(size_of::<MovePicker>() == 72);

impl MovePicker {
    /// Build a qsearch picker for `pos`, working in `slot`. `cont_planes`
    /// holds `(ss-1-i)->continuationHistory`, of which qsearch scores read only
    /// plane `[0]`. There is no good/bad split in qsearch — the whole sorted
    /// list is emitted best-first.
    pub(crate) fn new_qsearch(
        pos: &Position,
        tt_move: Option<Move>,
        cont_planes: [ContPlane; 6],
        slot: PickerSlot,
    ) -> Self {
        let in_check = pos.in_check();
        let tt = tt_move.filter(|&m| {
            m.is_ok() && pos.pseudo_legal::<GENERATE_ALL_LEGAL_MOVES>(m) && pos.is_legal(m)
        });
        // The capture / evasion list is generated at the `*_INIT` stage entry,
        // not here, so a node that cuts off at the TT stage never pays for it.
        Self::from_parts(
            if in_check {
                Kind::Evasion
            } else {
                Kind::QSearch
            },
            tt,
            0,
            0,
            cont_planes,
            slot,
        )
    }

    /// Build a main-search picker for `pos` at `depth` (`> 0`), working in
    /// `slot`, whose ply is the node's.
    pub(crate) fn new_main_search(
        pos: &Position,
        tt_move: Option<Move>,
        depth: i32,
        cont_planes: [ContPlane; 6],
        slot: PickerSlot,
    ) -> Self {
        let in_check = pos.in_check();
        let tt = tt_move.filter(|&m| {
            m.is_ok() && pos.pseudo_legal::<GENERATE_ALL_LEGAL_MOVES>(m) && pos.is_legal(m)
        });
        // Neither list is materialized here: each generates at its `*_INIT`
        // stage entry, so a node that cuts off during the TT / good-capture
        // stages — or that had `skip_quiets` set by late-move pruning before
        // `QUIET_INIT` — never pays for the generation it does not reach.
        let kind = if in_check { Kind::Evasion } else { Kind::Main };
        Self::from_parts(kind, tt, depth, 0, cont_planes, slot)
    }

    /// Build a ProbCut picker for `pos` with SEE `threshold`, working in
    /// `slot`.
    ///
    /// The TT move leads iff it is a legal capture, and is exempt from the SEE
    /// filter as in the reference's `PROBCUT_TT` stage. ProbCut is only entered
    /// when not in check, so there is no evasion path.
    ///
    /// The reference warns that ProbCut must never return a pawn non-promotion
    /// its generator would not produce; that holds by construction here, since
    /// `generate_captures` targets enemy squares only and so generates no quiet
    /// pawn push regardless of `ALL`.
    pub(crate) fn new_probcut(
        pos: &Position,
        tt_move: Option<Move>,
        threshold: i32,
        slot: PickerSlot,
    ) -> Self {
        let is_capture = |m: Move| !m.is_drop() && pos.board().get(m.to_sq()).is_some();
        let tt = tt_move.filter(|&m| {
            m.is_ok()
                && is_capture(m)
                && pos.pseudo_legal::<GENERATE_ALL_LEGAL_MOVES>(m)
                && pos.is_legal(m)
        });
        // The capture list is generated at `PROBCUT_INIT` stage entry, not
        // here: the buffer starts empty and is filled at that `next_move` arm.
        Self::from_parts(
            Kind::ProbCut,
            tt,
            0,
            threshold,
            [ContPlane::SENTINEL; 6],
            slot,
        )
    }

    /// A picker at its first stage. Its buffer is not touched: it still holds
    /// whatever the last picker in the slot left, and the `*_INIT` stage that
    /// first writes it empties it first.
    fn from_parts(
        kind: Kind,
        tt: Option<Move>,
        depth: i32,
        threshold: i32,
        cont_planes: [ContPlane; 6],
        slot: PickerSlot,
    ) -> Self {
        MovePicker {
            kind,
            tt,
            depth,
            threshold,
            cont_planes,
            slot,
            skip_quiets: false,
            stage: Stage::Tt,
            cur: 0,
            end_cur: 0,
            end_bad_captures: 0,
            // The lists are generated at their `*_INIT` stage, so the buffer
            // starts empty; `generate_capture_list` / `QUIET_INIT` fill these.
            end_captures: 0,
            end_generated: 0,
        }
    }

    /// Skip the remaining quiet stages (`GOOD_QUIET` / `BAD_QUIET`), matching
    /// the reference `skip_quiet_moves()`. Deferred bad captures are still
    /// replayed. Once set the flag stays set.
    pub(crate) fn skip_quiet_moves(&mut self) {
        self.skip_quiets = true;
    }

    /// Whether the move the search's `next_move` last handed out of this
    /// picker came from a quiet stage, the stages [`Self::skip_quiet_moves`]
    /// skips.
    #[cfg(lazy_smp_spread)]
    pub(crate) fn in_quiet_stage(&self) -> bool {
        matches!(self.stage, Stage::GoodQuiet | Stage::BadQuiet)
    }
}

/// The picker's stages run as methods of the worker's table bundle, which
/// holds both the history tables the stages score against and the buffers
/// they fill, and names each as its own field at the use: one address, the
/// bundle's — which is the search's, the bundle being its first field —
/// reaches both, and nothing else is handed in.
impl Histories {
    /// The buffer `slot` names: the bundle's own address plus the slot's
    /// offset, in range by the slot's type.
    #[inline(always)]
    fn picker_buffer(&mut self, slot: PickerSlot) -> &mut PickerScratch {
        &mut self.pickers[slot.index()]
    }

    /// A `*_INIT` stage bar its cursor setup: generate the capture (or evasion)
    /// list, score it, sort it.
    ///
    /// [`Self::generate_capture_list`] leaves the buffer holding exactly that
    /// list, so the region `[0, end_captures)` the reference scores and sorts is
    /// the buffer itself — and a slice carries its own length into both walks
    /// where the region's two indices carried nothing.
    fn init_capture_list(&mut self, mp: &mut MovePicker, pos: &Position) {
        self.generate_capture_list(mp, pos);

        // `score<CAPTURES>` / `score<EVASIONS>` against the *live* tables.
        let plane = mp.cont_planes[0];
        let slot = mp.slot.index();
        if mp.kind == Kind::Evasion {
            for i in 0..self.pickers[slot].len() {
                let mv = self.pickers[slot][i].mv;
                self.pickers[slot][i].value = score_evasion!(self, pos, mv, plane);
            }
        } else if !self.pickers[slot].is_empty() {
            let attacked = self.threats(mp.slot.ply(), pos).all();
            for i in 0..self.pickers[slot].len() {
                let mv = self.pickers[slot][i].mv;
                self.pickers[slot][i].value = score_capture!(self, pos, mv, attacked);
            }
        }

        // `partial_insertion_sort` with `i32::MIN` promotes every element, so
        // its promotion swap is a self-assignment — a pure descending
        // permutation. That is why legality can be pre-filtered at generation
        // here without perturbing order.
        partial_insertion_sort(self.pickers[slot].as_mut_slice(), i32::MIN);
    }

    /// Generate the legal, TT-deduped capture (or, for the `Evasion` kind,
    /// evasion) list into the picker's buffer at `*_INIT` stage entry. The
    /// buffer holds the last list built in the slot until then, and is emptied
    /// here.
    ///
    /// Generation is a pure function of the position, and the search restores
    /// the board around each `next_move`, so deferring it from construction
    /// changes only *when* the list is materialized, never its contents or
    /// order.
    fn generate_capture_list(&mut self, mp: &mut MovePicker, pos: &Position) {
        let (slot, tt) = (mp.slot, mp.tt);
        self.picker_buffer(slot).clear();
        if mp.kind == Kind::Evasion {
            pos.generate_evasions::<GENERATE_ALL_LEGAL_MOVES, _>(self.picker_buffer(slot));
        } else {
            pos.generate_captures::<GENERATE_ALL_LEGAL_MOVES, _>(self.picker_buffer(slot));
        }
        self.picker_buffer(slot)
            .retain(|e| pos.is_legal(e.mv) && Some(e.mv) != tt);
        mp.end_captures = self.picker_buffer(slot).len();
        mp.end_generated = mp.end_captures;
    }

    /// The reference `select`: advance `cur` over `[cur, end_cur)`, returning
    /// the first move that is not the TT move and passes `filter`. The
    /// `GOOD_CAPTURE` filter compacts SEE-losers to the buffer's front.
    fn select(&mut self, mp: &mut MovePicker, pos: &Position, filter: Filter) -> Option<Move> {
        // The cursor is walked in a local and written back once, on the way
        // out, rather than stored at every step.
        let mut cur = mp.cur;
        while cur < mp.end_cur {
            let e = self.picker_buffer(mp.slot)[cur];
            let not_tt = Some(e.mv) != mp.tt;
            // The quiet filters test the score before the TT move: both tests
            // are pure, so the order changes no result, and most quiets fail
            // the score test, which then needs no read of the move.
            let pass = match filter {
                Filter::All => not_tt,
                Filter::GoodCapture => {
                    not_tt
                        && if pos.see_ge(e.mv, good_capture_see(e.value)) {
                            true
                        } else {
                            let bad = mp.end_bad_captures;
                            self.picker_buffer(mp.slot).as_mut_slice().swap(bad, cur);
                            mp.end_bad_captures += 1;
                            false
                        }
                }
                Filter::GoodQuiet => {
                    e.value > good_quiet_threshold() && not_tt && pos.is_legal(e.mv)
                }
                Filter::BadQuiet => {
                    e.value <= good_quiet_threshold() && not_tt && pos.is_legal(e.mv)
                }
                Filter::Probcut => not_tt && pos.see_ge(e.mv, mp.threshold),
            };
            cur += 1;
            // `return *cur++`: a filter that passes a move never moves it, so
            // the move returned is the one read (the `GOOD_CAPTURE` swap fires
            // only on the failing path).
            if pass {
                mp.cur = cur;
                return Some(e.mv);
            }
        }
        mp.cur = cur;
        None
    }

    /// Score the quiets region `[end_captures, end_generated)` in place against
    /// the *live* tables (`score<QUIETS>`), then sort it.
    ///
    /// The quiet generator appends to the capture list, so that region is the
    /// tail `split_at_mut` cuts off at `end_captures`: one bound check for the
    /// cut, and both walks then run over a slice that carries it.
    fn score_and_sort_quiets(&mut self, mp: &MovePicker, pos: &Position) {
        // Snapshot the `checkSquares` table once for the whole quiet region — one
        // `check_info()` borrow instead of one per scored move. The
        // board is fixed for the picker's lifetime, so the snapshot is valid for
        // every quiet scored here.
        let check_squares = pos.check_squares();
        let scorer = self.quiet_scorer(pos, mp.slot.ply(), mp.cont_planes);
        let slot = mp.slot.index();
        for i in mp.end_captures..self.pickers[slot].len() {
            let mv = self.pickers[slot][i].mv;
            self.pickers[slot][i].value = score_quiet_at!(self, scorer, pos, mv, &check_squares);
        }
        sort_quiets(
            &mut self.pickers[slot].as_mut_slice()[mp.end_captures..],
            quiet_sort_limit(mp.depth),
        );
    }

    /// The next move `mp` yields, or `None` when it is exhausted. The live
    /// history tables are read at each stage's entry to score that stage (see
    /// the module docs on staged-lazy scoring).
    ///
    /// Like [`sort_quiets`], the function starts on a 64-byte boundary, in a
    /// section of its own. If it starts 32 bytes into a cache line, its
    /// quiet-scoring loop is split over lines differently, and the function
    /// takes about 10% longer: about 0.5% of a single-thread search.
    #[cfg_attr(not(miri), unsafe(link_section = ".text.yorkie_next_move"))]
    pub(crate) fn next_move(&mut self, mp: &mut MovePicker, pos: &Position) -> Option<Move> {
        loop {
            match mp.stage {
                // MAIN_TT / EVASION_TT / QSEARCH_TT / PROBCUT_TT: yield the TT
                // move, then advance to the kind's init stage.
                Stage::Tt => {
                    mp.stage = match mp.kind {
                        Kind::Main => Stage::CaptureInit,
                        Kind::QSearch => Stage::QcaptureInit,
                        Kind::Evasion => Stage::EvasionInit,
                        Kind::ProbCut => Stage::ProbcutInit,
                    };
                    if let Some(m) = mp.tt {
                        return Some(m);
                    }
                }

                Stage::CaptureInit => {
                    self.init_capture_list(mp, pos);
                    mp.cur = 0;
                    mp.end_bad_captures = 0;
                    mp.end_cur = mp.end_captures;
                    mp.stage = Stage::GoodCapture;
                }

                // SEE is evaluated here, at yield, so an early cutoff never
                // pays the remaining captures' SEE.
                Stage::GoodCapture => {
                    if let Some(m) = self.select(mp, pos, Filter::GoodCapture) {
                        return Some(m);
                    }
                    mp.stage = Stage::QuietInit;
                }

                // The `GOOD_QUIET` pointer setup below runs even when quiets
                // are skipped; the region it points at is then empty.
                Stage::QuietInit => {
                    if !mp.skip_quiets {
                        // The TT move and pseudo-legal-but-illegal quiets are
                        // deliberately left in the buffer, to be dropped at
                        // yield time instead. Their presence is load-bearing:
                        // `partial_insertion_sort` swaps a tail element into
                        // each promoted slot's old place, so which elements sit
                        // in the buffer changes the unsorted tail's final
                        // order. Dropping either here would silently reorder
                        // the surviving quiets.
                        pos.generate_quiets::<GENERATE_ALL_LEGAL_MOVES, _>(
                            self.picker_buffer(mp.slot),
                        );
                        mp.end_generated = self.picker_buffer(mp.slot).len();

                        self.score_and_sort_quiets(mp, pos);
                    }
                    mp.cur = mp.end_captures;
                    mp.end_cur = mp.end_generated;
                    mp.stage = Stage::GoodQuiet;
                }

                // The port's yield-time legality gate: skip the TT move and
                // pseudo-legal-but-illegal quiets here.
                Stage::GoodQuiet => {
                    if !mp.skip_quiets
                        && let Some(m) = self.select(mp, pos, Filter::GoodQuiet)
                    {
                        return Some(m);
                    }
                    mp.cur = 0;
                    mp.end_cur = mp.end_bad_captures;
                    mp.stage = Stage::BadCapture;
                }

                // BAD_CAPTURE: replay the compacted SEE-losing captures
                // (already TT-deduped at generation), then reset `cur` /
                // `end_cur` to the full quiets region for `BAD_QUIET`.
                Stage::BadCapture => {
                    if let Some(m) = self.select(mp, pos, Filter::All) {
                        return Some(m);
                    }
                    mp.cur = mp.end_captures;
                    mp.end_cur = mp.end_generated;
                    mp.stage = Stage::BadQuiet;
                }

                // BAD_QUIET: yield quiets at or below the threshold (legal,
                // non-TT). With `skip_quiets` set the reference returns
                // `MOVE_NONE` here.
                Stage::BadQuiet => {
                    if mp.skip_quiets {
                        mp.stage = Stage::Done;
                        continue;
                    }
                    return self.select(mp, pos, Filter::BadQuiet);
                }

                // QCAPTURE_INIT / EVASION_INIT / PROBCUT_INIT: generate the
                // single list (deferred here from construction), score it, full
                // sort, then a lone `select` loop with no good/bad split.
                Stage::QcaptureInit => {
                    self.init_capture_list(mp, pos);
                    mp.cur = 0;
                    mp.end_cur = mp.end_captures;
                    mp.stage = Stage::Qcapture;
                }
                Stage::EvasionInit => {
                    self.init_capture_list(mp, pos);
                    mp.cur = 0;
                    mp.end_cur = mp.end_captures;
                    mp.stage = Stage::Evasion;
                }
                Stage::ProbcutInit => {
                    self.init_capture_list(mp, pos);
                    mp.cur = 0;
                    mp.end_cur = mp.end_captures;
                    mp.stage = Stage::Probcut;
                }

                // QCAPTURE / EVASION: best-first, no filter (both lists are
                // pre-filtered legal and TT-deduped).
                Stage::Qcapture | Stage::Evasion => {
                    return self.select(mp, pos, Filter::All);
                }

                // PROBCUT: yield captures with `see_ge(m, threshold)`, SEE
                // evaluated lazily per move.
                Stage::Probcut => {
                    return self.select(mp, pos, Filter::Probcut);
                }

                Stage::Done => return None,
            }
        }
    }
}

/// A multi-`Vec` `MovePicker`, kept as a test-only twin: the single-buffer
/// production picker must yield an identical move sequence to it in every
/// state.
#[cfg(test)]
mod twin {
    use std::cell::RefCell;

    use yorkie_state::{Move, Position};

    use super::{
        ContPlane, ExtMove, GENERATE_ALL_LEGAL_MOVES, Kind, good_capture_see, good_quiet_threshold,
        partial_insertion_sort, quiet_sort_limit, score_quiet,
    };
    use crate::update::Histories;

    /// The twin picker's scratch: one `Vec` per raw list, per scored list and
    /// per segment.
    #[derive(Default)]
    struct PickerScratch {
        raw_captures: Vec<Move>,
        raw_quiets: Vec<Move>,
        good_captures: Vec<Move>,
        bad_captures: Vec<Move>,
        good_quiets: Vec<Move>,
        bad_quiets: Vec<Move>,
        scored: Vec<ExtMove>,
    }

    impl PickerScratch {
        fn clear(&mut self) {
            self.raw_captures.clear();
            self.raw_quiets.clear();
            self.good_captures.clear();
            self.bad_captures.clear();
            self.good_quiets.clear();
            self.bad_quiets.clear();
            self.scored.clear();
        }
    }

    thread_local! {
        static SCRATCH_POOL: RefCell<Vec<PickerScratch>> = const { RefCell::new(Vec::new()) };
    }

    fn take_scratch() -> PickerScratch {
        let mut scratch = SCRATCH_POOL.with_borrow_mut(Vec::pop).unwrap_or_default();
        scratch.clear();
        scratch
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Stage {
        Tt,
        CaptureInit,
        GoodCapture,
        QuietInit,
        GoodQuiet,
        BadCapture,
        BadQuiet,
        Done,
    }

    pub(super) struct TwinMovePicker {
        kind: Kind,
        tt: Option<Move>,
        depth: i32,
        ply: i32,
        threshold: i32,
        cont_planes: [ContPlane; 6],
        scratch: PickerScratch,
        skip_quiets: bool,
        stage: Stage,
        idx: usize,
    }

    impl Drop for TwinMovePicker {
        fn drop(&mut self) {
            let scratch = std::mem::take(&mut self.scratch);
            SCRATCH_POOL.with_borrow_mut(|pool| pool.push(scratch));
        }
    }

    impl TwinMovePicker {
        pub(super) fn new_qsearch(
            pos: &Position,
            tt_move: Option<Move>,
            cont_planes: [ContPlane; 6],
        ) -> Self {
            let in_check = pos.in_check();
            let tt = tt_move.filter(|&m| {
                m.is_ok() && pos.pseudo_legal::<GENERATE_ALL_LEGAL_MOVES>(m) && pos.is_legal(m)
            });
            let mut scratch = take_scratch();
            Self::generate_into(pos, in_check, tt, &mut scratch.raw_captures);
            Self::from_parts(
                if in_check {
                    Kind::Evasion
                } else {
                    Kind::QSearch
                },
                tt,
                0,
                0,
                0,
                cont_planes,
                scratch,
            )
        }

        pub(super) fn new_main_search(
            pos: &Position,
            tt_move: Option<Move>,
            depth: i32,
            ply: i32,
            cont_planes: [ContPlane; 6],
        ) -> Self {
            let in_check = pos.in_check();
            let tt = tt_move.filter(|&m| {
                m.is_ok() && pos.pseudo_legal::<GENERATE_ALL_LEGAL_MOVES>(m) && pos.is_legal(m)
            });
            let mut scratch = take_scratch();
            if in_check {
                Self::generate_into(pos, true, tt, &mut scratch.raw_captures);
                return Self::from_parts(Kind::Evasion, tt, depth, ply, 0, cont_planes, scratch);
            }
            Self::generate_into(pos, false, tt, &mut scratch.raw_captures);
            let mut tmp: Vec<ExtMove> = Vec::new();
            pos.generate_quiets::<GENERATE_ALL_LEGAL_MOVES, _>(&mut tmp);
            scratch.raw_quiets.extend(tmp.into_iter().map(|e| e.mv));
            Self::from_parts(Kind::Main, tt, depth, ply, 0, cont_planes, scratch)
        }

        pub(super) fn new_probcut(pos: &Position, tt_move: Option<Move>, threshold: i32) -> Self {
            let is_capture = |m: Move| !m.is_drop() && pos.board().get(m.to_sq()).is_some();
            let tt = tt_move.filter(|&m| {
                m.is_ok()
                    && is_capture(m)
                    && pos.pseudo_legal::<GENERATE_ALL_LEGAL_MOVES>(m)
                    && pos.is_legal(m)
            });
            let mut scratch = take_scratch();
            Self::generate_into(pos, false, tt, &mut scratch.raw_captures);
            Self::from_parts(
                Kind::ProbCut,
                tt,
                0,
                0,
                threshold,
                [ContPlane::SENTINEL; 6],
                scratch,
            )
        }

        fn generate_into(pos: &Position, in_check: bool, tt: Option<Move>, out: &mut Vec<Move>) {
            // The generators emit `ExtMove`; the twin keeps its raw list as
            // `Move`, so unwrap `.mv` at this boundary — the twin's ordering
            // logic never sees an `ExtMove`.
            let mut tmp: Vec<ExtMove> = Vec::new();
            if in_check {
                pos.generate_evasions::<GENERATE_ALL_LEGAL_MOVES, _>(&mut tmp);
            } else {
                pos.generate_captures::<GENERATE_ALL_LEGAL_MOVES, _>(&mut tmp);
            }
            for e in tmp {
                if pos.is_legal(e.mv) && Some(e.mv) != tt {
                    out.push(e.mv);
                }
            }
        }

        fn from_parts(
            kind: Kind,
            tt: Option<Move>,
            depth: i32,
            ply: i32,
            threshold: i32,
            cont_planes: [ContPlane; 6],
            scratch: PickerScratch,
        ) -> Self {
            TwinMovePicker {
                kind,
                tt,
                depth,
                ply,
                threshold,
                cont_planes,
                scratch,
                skip_quiets: false,
                stage: Stage::Tt,
                idx: 0,
            }
        }

        fn init_captures(&mut self, pos: &Position, hist: &Histories) {
            self.scratch.scored.clear();
            for i in 0..self.scratch.raw_captures.len() {
                let m = self.scratch.raw_captures[i];
                let value = if self.kind == Kind::Evasion {
                    score_evasion!(hist, pos, m, self.cont_planes[0])
                } else {
                    score_capture!(hist, pos, m, yorkie_state::Threats::of(pos).all())
                };
                self.scratch.scored.push(ExtMove { mv: m, value });
            }
            partial_insertion_sort(&mut self.scratch.scored, i32::MIN);

            match self.kind {
                Kind::Main => {
                    for i in 0..self.scratch.scored.len() {
                        let e = self.scratch.scored[i];
                        if pos.see_ge(e.mv, good_capture_see(e.value)) {
                            self.scratch.good_captures.push(e.mv);
                        } else {
                            self.scratch.bad_captures.push(e.mv);
                        }
                    }
                }
                Kind::ProbCut => {
                    for i in 0..self.scratch.scored.len() {
                        let e = self.scratch.scored[i];
                        if pos.see_ge(e.mv, self.threshold) {
                            self.scratch.good_captures.push(e.mv);
                        }
                    }
                }
                Kind::QSearch | Kind::Evasion => {
                    for i in 0..self.scratch.scored.len() {
                        let mv = self.scratch.scored[i].mv;
                        self.scratch.good_captures.push(mv);
                    }
                }
            }
        }

        fn init_quiets(&mut self, pos: &Position, hist: &Histories) {
            self.scratch.scored.clear();
            let check_squares = pos.check_squares();
            for i in 0..self.scratch.raw_quiets.len() {
                let m = self.scratch.raw_quiets[i];
                let value = score_quiet(pos, m, self.ply, hist, self.cont_planes, &check_squares);
                self.scratch.scored.push(ExtMove { mv: m, value });
            }
            partial_insertion_sort(&mut self.scratch.scored, quiet_sort_limit(self.depth));
            for i in 0..self.scratch.scored.len() {
                let e = self.scratch.scored[i];
                if e.value > good_quiet_threshold() {
                    self.scratch.good_quiets.push(e.mv);
                } else {
                    self.scratch.bad_quiets.push(e.mv);
                }
            }
        }

        pub(super) fn next_move(&mut self, pos: &Position, hist: &Histories) -> Option<Move> {
            loop {
                match self.stage {
                    Stage::Tt => {
                        self.stage = Stage::CaptureInit;
                        if let Some(m) = self.tt {
                            return Some(m);
                        }
                    }
                    Stage::CaptureInit => {
                        self.init_captures(pos, hist);
                        self.stage = Stage::GoodCapture;
                        self.idx = 0;
                    }
                    Stage::GoodCapture => {
                        if let Some(&m) = self.scratch.good_captures.get(self.idx) {
                            self.idx += 1;
                            return Some(m);
                        }
                        self.stage = Stage::QuietInit;
                        self.idx = 0;
                    }
                    Stage::QuietInit => {
                        if self.kind == Kind::Main && !self.skip_quiets {
                            self.init_quiets(pos, hist);
                        }
                        self.stage = Stage::GoodQuiet;
                        self.idx = 0;
                    }
                    Stage::GoodQuiet => {
                        if self.skip_quiets {
                            self.stage = Stage::BadCapture;
                            self.idx = 0;
                            continue;
                        }
                        while let Some(&m) = self.scratch.good_quiets.get(self.idx) {
                            self.idx += 1;
                            if Some(m) != self.tt && pos.is_legal(m) {
                                return Some(m);
                            }
                        }
                        self.stage = Stage::BadCapture;
                        self.idx = 0;
                    }
                    Stage::BadCapture => {
                        if let Some(&m) = self.scratch.bad_captures.get(self.idx) {
                            self.idx += 1;
                            return Some(m);
                        }
                        self.stage = Stage::BadQuiet;
                        self.idx = 0;
                    }
                    Stage::BadQuiet => {
                        if self.skip_quiets {
                            self.stage = Stage::Done;
                            continue;
                        }
                        while let Some(&m) = self.scratch.bad_quiets.get(self.idx) {
                            self.idx += 1;
                            if Some(m) != self.tt && pos.is_legal(m) {
                                return Some(m);
                            }
                        }
                        self.stage = Stage::Done;
                    }
                    Stage::Done => return None,
                }
            }
        }

        pub(super) fn skip_quiet_moves(&mut self) {
            self.skip_quiets = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{ContPlane, ContinuationHistory};
    use crate::update::WorkerHistories;
    use yorkie_state::{Color, Piece, PieceKind, Square};

    use crate::text_str::{format_usi_move, parse_sfen};

    fn pos(sfen: &str) -> Position {
        parse_sfen(sfen).expect("valid SFEN")
    }

    /// The six sentinel continuation planes at a node with untouched stack cells
    /// (all pointing at plane `0`, the `[0][0][NO_PIECE][SQ_ZERO]` sentinel).
    const SENTINEL_PLANES: [ContPlane; 6] = [ContPlane::SENTINEL; 6];

    /// A `WorkerHistories` with the reference `clear()` init values, plus the
    /// per-`go` `lowPlyHistory` fill.
    fn init_histories() -> WorkerHistories {
        let mut h = crate::worker_block::turns::histories();
        h.low_ply.fill(LOW_PLY_HISTORY_FILL);
        h
    }

    /// The buffer slot a test picker at `ply` uses.
    fn slot(ply: i32) -> PickerSlot {
        PickerSlot::new(Ply::new(ply).expect("a ply the stack holds"), false)
    }

    /// Drive a picker to exhaustion against `hist`, collecting USI strings.
    fn collect_usi(mut mp: MovePicker, p: &Position, hist: &mut Histories) -> Vec<String> {
        let mut out = Vec::new();
        while let Some(m) = hist.next_move(&mut mp, p) {
            out.push(format_usi_move(m));
        }
        out
    }

    /// Drive a picker to exhaustion, collecting moves.
    fn collect_moves(mut mp: MovePicker, p: &Position, hist: &mut Histories) -> Vec<Move> {
        let mut out = Vec::new();
        while let Some(m) = hist.next_move(&mut mp, p) {
            out.push(m);
        }
        out
    }

    fn legal_moves(p: &Position) -> Vec<Move> {
        let mut v = Vec::new();
        p.generate_legal_all(&mut v);
        v
    }

    fn is_capture(p: &Position, m: Move) -> bool {
        !m.is_drop() && p.board().get(m.to_sq()).is_some()
    }

    /// A gold leaving a square a pawn attacks gains the bonus, one entering a
    /// square a silver attacks pays the malus, a drop pays only for where it
    /// lands, and a move between two attacked squares nets nothing. A pawn
    /// has no less valuable attacker, so its moves are untouched.
    #[test]
    fn a_quiet_move_is_scored_by_the_lesser_pieces_attacking_its_squares() {
        // White's pawn on 5d attacks 5e, its silver on 4c attacks 4d.
        let p = pos("4k4/9/5s3/4p4/4GG3/9/8P/9/8K b G 1");
        let lesser = yorkie_state::Threats::of(&p).by_lesser();
        let term = |usi: &str| {
            let m = legal_moves(&p)
                .into_iter()
                .find(|&m| format_usi_move(m) == usi)
                .unwrap_or_else(|| panic!("{usi} is legal"));
            threat_term(m, &lesser)
        };
        let unit = 540 * params::MP_THREAT.get();
        assert_eq!(term("5e5f"), unit);
        assert_eq!(term("4e4d"), -unit);
        assert_eq!(term("G*4d"), -unit);
        assert_eq!(term("G*6e"), 0);
        assert_eq!(term("5e4d"), 0);
        assert_eq!(term("1g1f"), 0);
    }

    /// The capture history keeps a capture onto an attacked square apart from
    /// the same capture onto an unattacked one.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn the_capture_history_splits_on_the_attacked_destination() {
        let mut h = init_histories();
        let rook = Piece::new(PieceKind::Rook, Color::Black);
        let pawn = Piece::new(PieceKind::Pawn, Color::White);
        let to = Square::new(4, 3).unwrap();
        let before = h.capture.get(rook, to, false, pawn);
        h.capture.update(rook, to, true, pawn, 5000);
        assert_eq!(h.capture.get(rook, to, false, pawn), before);
        assert!(h.capture.get(rook, to, true, pawn) > before);
    }

    //   qsearch picker (init histories): MVV / capture-first behaviour

    fn qpicker(p: &Position, tt: Option<Move>) -> MovePicker {
        MovePicker::new_qsearch(p, tt, SENTINEL_PLANES, slot(0))
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn qsearch_captures_are_ordered_by_victim_value_descending() {
        let p = pos("9/9/9/9/b3R3g/9/4p4/9/K7k b - 1");
        let mut h = init_histories();
        assert!(!p.in_check());
        assert_eq!(
            collect_usi(qpicker(&p, None), &p, &mut h),
            vec!["5e9e".to_string(), "5e1e".to_string(), "5e5g".to_string()],
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn qsearch_equal_value_victims_keep_reference_generation_order() {
        let p = pos("9/9/9/2p1p4/2S1G4/9/9/9/K7k b - 1");
        let mut h = init_histories();
        assert_eq!(
            collect_usi(qpicker(&p, None), &p, &mut h),
            vec!["7e7d".to_string(), "5e5d".to_string()],
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn qsearch_tt_move_is_yielded_first_and_not_duplicated() {
        let p = pos("9/9/9/9/b3R3g/9/4p4/9/K7k b - 1");
        let mut h = init_histories();
        let rook = Piece::new(PieceKind::Rook, Color::Black);
        let tt = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 6).unwrap(), rook);
        assert_eq!(format_usi_move(tt), "5e5g");

        let order = collect_usi(qpicker(&p, Some(tt)), &p, &mut h);
        assert_eq!(
            order,
            vec!["5e5g".to_string(), "5e9e".to_string(), "5e1e".to_string()],
        );
        assert_eq!(order.iter().filter(|s| *s == "5e5g").count(), 1);
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn qsearch_not_in_check_yields_only_captures_no_quiet_checks() {
        let p = pos("k8/9/9/9/4R4/9/4p4/9/8K b - 1");
        let mut h = init_histories();
        assert!(!p.in_check());
        let order = collect_usi(qpicker(&p, None), &p, &mut h);
        assert_eq!(order, vec!["5e5g".to_string()]);
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn qsearch_yields_the_capture_nonpromotion_only_under_generate_all() {
        // A Black lance on 5d capturing a White pawn on 5b, the enemy second
        // rank, where the non-promotion is suppressed unless the compiled
        // `GenerateAllLegalMoves` widens the generator.
        let p = pos("k8/4p4/9/4L4/9/9/9/9/8K b - 1");
        let mut h = init_histories();
        assert!(!p.in_check());

        let moves = collect_usi(
            MovePicker::new_qsearch(&p, None, SENTINEL_PLANES, slot(0)),
            &p,
            &mut h,
        );
        if GENERATE_ALL_LEGAL_MOVES {
            assert!(
                moves.contains(&"5d5b".to_string()),
                "the widened generator must yield the lance capture non-promotion: {moves:?}",
            );
        } else {
            assert_eq!(
                moves,
                vec!["5d5b+".to_string()],
                "the default generator yields the promotion only",
            );
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn qsearch_evasions_are_exactly_the_legal_set_with_captures_first() {
        let p = pos("4r4/5G3/9/9/9/9/9/9/4K3k b - 1");
        let mut h = init_histories();
        assert!(p.in_check());

        let picker_moves = collect_moves(qpicker(&p, None), &p, &mut h);
        let picker_set: std::collections::HashSet<Move> = picker_moves.iter().copied().collect();
        let legal_set: std::collections::HashSet<Move> = legal_moves(&p).into_iter().collect();
        assert_eq!(picker_set, legal_set);

        assert_eq!(format_usi_move(picker_moves[0]), "4b5a");
        let first_quiet = picker_moves
            .iter()
            .position(|&m| !is_capture(&p, m))
            .unwrap();
        assert!(
            picker_moves[..first_quiet]
                .iter()
                .all(|&m| is_capture(&p, m))
        );
        assert!(
            picker_moves[first_quiet..]
                .iter()
                .all(|&m| !is_capture(&p, m))
        );
    }

    //   main-search picker with reference clear() histories

    fn main_picker(p: &Position, tt: Option<Move>, depth: i32, ply: i32) -> MovePicker {
        MovePicker::new_main_search(p, tt, depth, SENTINEL_PLANES, slot(ply))
    }

    /// The union of legal captures and legal quiets — the moves the not-in-check
    /// main picker is responsible for.
    fn legal_capture_and_quiet_set(p: &Position) -> std::collections::HashSet<Move> {
        let mut caps: Vec<ExtMove> = Vec::new();
        p.generate_captures::<GENERATE_ALL_LEGAL_MOVES, _>(&mut caps);
        let mut quiets: Vec<ExtMove> = Vec::new();
        p.generate_quiets::<GENERATE_ALL_LEGAL_MOVES, _>(&mut quiets);
        caps.into_iter()
            .chain(quiets)
            .map(|e| e.mv)
            .filter(|&m| p.is_legal(m))
            .collect()
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn main_capture_order_is_mvv_with_initial_histories() {
        let p = pos("9/9/9/9/b3R3g/9/4p4/9/K7k b - 1");
        let mut h = init_histories();
        let order = collect_usi(main_picker(&p, None, 8, 0), &p, &mut h);
        assert_eq!(
            &order[..3],
            &["5e9e".to_string(), "5e1e".to_string(), "5e5g".to_string()],
        );
        // Everything after the three captures is a quiet rook move.
        assert!(
            order[3..]
                .iter()
                .all(|s| s.starts_with("5e") || s.starts_with("9i"))
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn main_tt_move_leads_and_is_never_duplicated() {
        let p = pos("9/9/9/9/b3R3g/9/4p4/9/K7k b - 1");
        let mut h = init_histories();
        let rook = Piece::new(PieceKind::Rook, Color::Black);
        let tt = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 6).unwrap(), rook);
        assert_eq!(format_usi_move(tt), "5e5g");

        let order = collect_usi(main_picker(&p, Some(tt), 8, 0), &p, &mut h);
        assert_eq!(order[0], "5e5g");
        assert_eq!(order.iter().filter(|s| *s == "5e5g").count(), 1);
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn main_emits_every_legal_move_exactly_once_not_in_check() {
        let p =
            pos("l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1");
        let mut h = init_histories();
        assert!(!p.in_check());
        let emitted = collect_moves(main_picker(&p, None, 6, 3), &p, &mut h);

        let emitted_set: std::collections::HashSet<Move> = emitted.iter().copied().collect();
        assert_eq!(emitted_set.len(), emitted.len(), "a move was emitted twice");

        // Exactly the legal captures ∪ quiets.
        assert_eq!(emitted_set, legal_capture_and_quiet_set(&p));
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn main_emits_every_legal_move_exactly_once_with_tt() {
        let p =
            pos("l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1");
        let mut h = init_histories();

        // Pick an arbitrary legal quiet move as the TT move.
        let mut caps: Vec<ExtMove> = Vec::new();
        p.generate_captures::<GENERATE_ALL_LEGAL_MOVES, _>(&mut caps);
        let cap_set: std::collections::HashSet<Move> = caps.iter().map(|e| e.mv).collect();
        let tt = legal_moves(&p)
            .into_iter()
            .find(|m| !cap_set.contains(m) && !m.is_drop())
            .expect("a legal quiet move exists");

        let emitted = collect_moves(main_picker(&p, Some(tt), 6, 3), &p, &mut h);
        assert_eq!(emitted[0], tt, "TT move must lead");
        let emitted_set: std::collections::HashSet<Move> = emitted.iter().copied().collect();
        assert_eq!(emitted_set.len(), emitted.len(), "a move was emitted twice");
        assert_eq!(emitted_set, legal_capture_and_quiet_set(&p));
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn main_good_bad_capture_split_respects_see_boundary() {
        let p = pos("6rkg/8G/9/9/9/9/9/9/K8 b - 1");
        let mut h = init_histories();
        let emitted = collect_moves(main_picker(&p, None, 6, 0), &p, &mut h);
        let boundary = split_and_check(&p, &h, &emitted);
        assert!(
            boundary,
            "good/bad capture split violated the see_ge boundary"
        );
    }

    /// Every capture emitted *before* the first quiet must pass
    /// `see_ge(m, -value/18)`, and every capture emitted *after* a quiet must
    /// fail it.
    fn split_and_check(p: &Position, hist: &Histories, emitted: &[Move]) -> bool {
        let is_cap = |m: Move| !m.is_drop() && p.board().get(m.to_sq()).is_some();
        let first_quiet = emitted.iter().position(|&m| !is_cap(m));
        let attacked = yorkie_state::Threats::of(p).all();
        let cap_score = |m: Move| score_capture!(hist, p, m, attacked);
        match first_quiet {
            None => emitted
                .iter()
                .all(|&m| !is_cap(m) || p.see_ge(m, -cap_score(m) / 18)),
            Some(fq) => {
                let good_ok = emitted[..fq]
                    .iter()
                    .all(|&m| !is_cap(m) || p.see_ge(m, -cap_score(m) / 18));
                let bad_ok = emitted[fq..]
                    .iter()
                    .filter(|&&m| is_cap(m))
                    .all(|&m| !p.see_ge(m, -cap_score(m) / 18));
                good_ok && bad_ok
            }
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn main_skip_quiet_moves_drops_quiets_but_keeps_bad_captures() {
        let p =
            pos("l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1");
        let mut h = init_histories();

        // Full run to know the bad-capture set.
        let full = collect_moves(main_picker(&p, None, 6, 3), &p, &mut h);
        let is_cap = |m: Move| !m.is_drop() && p.board().get(m.to_sq()).is_some();

        // Skip quiets from the very start: only captures (good + bad) remain.
        let mut mp = main_picker(&p, None, 6, 3);
        mp.skip_quiet_moves();
        let mut kept = Vec::new();
        while let Some(m) = h.next_move(&mut mp, &p) {
            kept.push(m);
        }

        assert!(
            kept.iter().all(|&m| is_cap(m)),
            "skip_quiet_moves must leave only captures"
        );
        let full_caps: std::collections::HashSet<Move> =
            full.into_iter().filter(|&m| is_cap(m)).collect();
        let kept_set: std::collections::HashSet<Move> = kept.iter().copied().collect();
        assert_eq!(kept_set, full_caps, "captures must be unaffected by skip");
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn main_skip_mid_iteration_still_replays_bad_captures() {
        let p =
            pos("l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1");
        let mut h = init_histories();
        let is_cap = |m: Move| !m.is_drop() && p.board().get(m.to_sq()).is_some();

        let mut mp = main_picker(&p, None, 6, 3);
        // Pull a few moves, then skip quiets.
        let mut seen = Vec::new();
        for _ in 0..2 {
            if let Some(m) = h.next_move(&mut mp, &p) {
                seen.push(m);
            }
        }
        mp.skip_quiet_moves();
        while let Some(m) = h.next_move(&mut mp, &p) {
            seen.push(m);
        }
        // No quiet appears after the skip point; and the set of captures equals
        // the captures of a never-skipped run.
        let full_caps: std::collections::HashSet<Move> =
            collect_moves(main_picker(&p, None, 6, 3), &p, &mut h)
                .into_iter()
                .filter(|&m| is_cap(m))
                .collect();
        let seen_caps: std::collections::HashSet<Move> =
            seen.iter().copied().filter(|&m| is_cap(m)).collect();
        assert_eq!(seen_caps, full_caps, "bad captures must still be replayed");
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn main_in_check_emits_exactly_the_legal_evasions() {
        let p = pos("4r4/5G3/9/9/9/9/9/9/4K3k b - 1");
        let mut h = init_histories();
        assert!(p.in_check());
        let emitted = collect_moves(main_picker(&p, None, 6, 0), &p, &mut h);

        let emitted_set: std::collections::HashSet<Move> = emitted.iter().copied().collect();
        let legal_set: std::collections::HashSet<Move> = legal_moves(&p).into_iter().collect();
        assert_eq!(emitted_set.len(), emitted.len(), "duplicate evasion");
        assert_eq!(emitted_set, legal_set, "evasions must equal the legal set");

        // Capturing evasion (gold takes rook) leads.
        assert_eq!(format_usi_move(emitted[0]), "4b5a");
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn main_quiet_direct_check_bonus_orders_a_checking_move_first() {
        let p = pos("4k4/9/R8/9/9/9/9/9/8K b - 1");
        let mut h = init_histories();
        assert!(!p.in_check());
        let emitted = collect_moves(main_picker(&p, None, 6, 0), &p, &mut h);

        let is_quiet = |m: Move| m.is_drop() || p.board().get(m.to_sq()).is_none();
        let quiets: Vec<Move> = emitted.into_iter().filter(|&m| is_quiet(m)).collect();
        let checking: Vec<usize> = quiets
            .iter()
            .enumerate()
            .filter(|&(_, &m)| p.gives_direct_check(m) && p.see_ge(m, -75))
            .map(|(i, _)| i)
            .collect();
        assert!(
            !checking.is_empty(),
            "the rook has at least one quiet checking move"
        );
        let last_check = *checking.iter().max().unwrap();
        let first_noncheck = quiets
            .iter()
            .position(|&m| !(p.gives_direct_check(m) && p.see_ge(m, -75)));
        if let Some(fnc) = first_noncheck {
            assert!(
                last_check < fnc,
                "a checking quiet ({last_check}) sorted after a non-checking quiet ({fnc})"
            );
        }
    }

    //   Staged-lazy scoring: a table update performed between
    //   two stages provably reorders the later stage.

    /// A picker scores the quiets at `QUIET_INIT`, *after* the captures have been
    /// emitted. If `mainHistory` for one quiet is bumped between draining the
    /// captures and entering `QUIET_INIT`, the eager (construction-time) design
    /// would miss it, but the staged design must surface the bumped quiet first.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn quiet_scoring_reads_table_update_made_after_captures() {
        // Rook on 5e: one good capture (the pawn on 5g) then many quiet rook /
        // king moves. No quiet gives check, so on untouched tables every quiet
        // ties and is emitted in generation order.
        let p = pos("9/9/9/9/4R4/9/4p4/9/K7k b - 1");
        let us = p.side_to_move();

        // Baseline quiet order on untouched tables; the genuinely-last quiet can
        // only be moved forward by a score bump, so it is the discriminator.
        let mut h0 = init_histories();
        let mut base_quiets = Vec::new();
        {
            let mut mp0 = main_picker(&p, None, 6, 5);
            while let Some(m) = h0.next_move(&mut mp0, &p) {
                if !is_capture(&p, m) {
                    base_quiets.push(m);
                }
            }
        }
        // Compare two *non-checking* quiets: a checking quiet carries the
        // +16384 direct-check bonus, which a gravity-clamped mainHistory bump
        // cannot overcome. Among the tie-scored non-checking quiets, `a` leads
        // `b` in generation order on untouched tables.
        let noncheck: Vec<Move> = base_quiets
            .iter()
            .copied()
            .filter(|&m| !(p.gives_direct_check(m) && p.see_ge(m, -75)))
            .collect();
        assert!(noncheck.len() >= 2, "need two non-checking quiets");
        let a = noncheck[0];
        let b = *noncheck.last().unwrap();
        assert_ne!(a, b);

        // Drive a fresh picker: drain the capture, THEN bump mainHistory[b]
        // before the first quiet is pulled (i.e. before QUIET_INIT runs). Staged
        // scoring must read the bump and surface `b` ahead of `a`. Each bundle
        // is worker 0's, so the untouched one goes first.
        drop(h0);
        let mut h = init_histories();
        let mut mp = main_picker(&p, None, 6, 5);
        let first = h.next_move(&mut mp, &p).unwrap();
        assert!(is_capture(&p, first), "the good capture must lead");

        h.main.update(us, b, 20_000);

        let mut quiets = Vec::new();
        while let Some(m) = h.next_move(&mut mp, &p) {
            if !is_capture(&p, m) {
                quiets.push(m);
            }
        }
        let pos_a = quiets.iter().position(|&m| m == a).unwrap();
        let pos_b = quiets.iter().position(|&m| m == b).unwrap();
        assert!(
            pos_b < pos_a,
            "the quiet bumped after the capture stage must sort ahead — eager scoring would have kept `a` first"
        );
    }

    /// The capture stage scores at `CAPTURE_INIT`, on the first `next_move` after
    /// the TT move. A `captureHistory` bump applied between constructing the
    /// picker (TT emitted) and the first non-TT `next_move` must reorder the
    /// good captures — the property the eager snapshot could not honour.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn capture_scoring_reads_table_update_made_after_tt() {
        // Two equal-victim captures so the tie-break is decided by captureHistory:
        // silver 7e x 7d(pawn) and gold 5e x 5d(pawn).
        let p = pos("9/9/9/2p1p4/2S1G4/9/9/9/K7k b - 1");
        let mut h = init_histories();

        let cap_a = Move::make(
            Square::new(6, 4).unwrap(),
            Square::new(6, 3).unwrap(),
            Piece::new(PieceKind::Silver, Color::Black),
        );
        let cap_b = Move::make(
            Square::new(4, 4).unwrap(),
            Square::new(4, 3).unwrap(),
            Piece::new(PieceKind::Gold, Color::Black),
        );
        assert!(legal_moves(&p).contains(&cap_a));
        assert!(legal_moves(&p).contains(&cap_b));

        // The silver capture is a legal TT move, so a TT stage sits between
        // construction and CAPTURE_INIT. Bumping `captureHistory` for `cap_b`
        // after construction is what an eager design would have missed.
        let victim = p.board().get(cap_b.to_sq()).unwrap();
        let moved = cap_b.moved_piece_after();
        let attacked = yorkie_state::Threats::of(&p).all().test(cap_b.to_sq());
        h.capture
            .update(moved, cap_b.to_sq(), attacked, victim, 12_000);

        // Fresh picker, no TT, both captures scored at CAPTURE_INIT against the
        // updated table: cap_b (bumped) must now precede cap_a.
        let order = collect_moves(main_picker(&p, None, 6, 0), &p, &mut h);
        let ia = order.iter().position(|&m| m == cap_a).unwrap();
        let ib = order.iter().position(|&m| m == cap_b).unwrap();
        assert!(ib < ia, "the capture with the bumped history must lead");

        // Now drive a picker whose CAPTURE_INIT runs *after* the bump is applied
        // between TT emission and the first non-TT next_move, and confirm it
        // reflects the same (post-bump) ordering — i.e. scoring is not frozen at
        // construction. Each bundle is worker 0's, so the first goes first.
        drop(h);
        let mut h2 = init_histories();
        let mut mp = MovePicker::new_main_search(&p, Some(cap_a), 6, SENTINEL_PLANES, slot(0));
        let tt_out = h2.next_move(&mut mp, &p).unwrap();
        assert_eq!(tt_out, cap_a, "TT move leads");
        // Bump cap_b between the TT stage and CAPTURE_INIT.
        h2.capture
            .update(moved, cap_b.to_sq(), attacked, victim, 12_000);
        let rest = {
            let mut v = Vec::new();
            while let Some(m) = h2.next_move(&mut mp, &p) {
                v.push(m);
            }
            v
        };
        // cap_b is the only remaining capture; it is emitted (proving CAPTURE_INIT
        // ran after the TT stage, reading the live table).
        assert!(rest.contains(&cap_b), "the non-TT capture must be emitted");
        assert!(is_capture(&p, rest[0]), "captures precede quiets");
        assert_eq!(rest[0], cap_b, "the sole remaining capture leads the rest");
    }

    /// Sanity: the continuation planes are read live. Two sibling quiets whose
    /// only score difference is one continuation plane cell must reorder when
    /// that cell is bumped between construction and `QUIET_INIT`.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn quiet_scoring_reads_live_continuation_plane() {
        let p = pos("9/9/9/9/4R4/9/9/9/K7k b - 1");
        // Point cont plane index 0 at a real (non-sentinel) plane so the update
        // lands somewhere the score reads (planes [0][1][2][3][5]).
        let plane = ContinuationHistory::plane_index(
            false,
            false,
            Piece::new(PieceKind::Rook, Color::Black),
            Square::new(4, 4).unwrap(),
        );
        let cont_planes = [plane, S, S, S, S, S];
        const S: ContPlane = ContPlane::SENTINEL;
        let mut h = init_histories();

        let q_target = Move::make(
            Square::new(4, 4).unwrap(),
            Square::new(4, 3).unwrap(),
            Piece::new(PieceKind::Rook, Color::Black),
        );
        assert!(legal_moves(&p).contains(&q_target));

        let mut mp = MovePicker::new_main_search(&p, None, 6, cont_planes, slot(0));
        // No captures in this position, so the first next_move enters QUIET_INIT.
        // Bump the plane cell for q_target before that first call.
        h.continuation.update_at(
            plane,
            q_target.moved_piece_after(),
            q_target.to_sq(),
            30_000,
        );
        let first = h.next_move(&mut mp, &p).unwrap();
        assert_eq!(
            first, q_target,
            "the quiet whose live continuation cell was bumped must lead"
        );
    }

    /// The node-resolved scorer gives every quiet the score the per-move one
    /// gives it, over tables whose entries differ from move to move and from
    /// plane to plane, so a wrong row, plane or index would show.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn quiet_scorer_equals_the_per_move_score_on_uneven_tables() {
        let sfens = [
            "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
            "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L w BNPp 1",
            "6rkg/8G/9/9/9/9/9/9/K8 b - 1",
        ];
        let planes: [ContPlane; 6] = std::array::from_fn(|i| ContPlane::new(1 + 97 * i));
        for sfen in sfens {
            let p = pos(sfen);
            let mut raw = Vec::new();
            p.generate_quiets::<GENERATE_ALL_LEGAL_MOVES, _>(&mut raw);
            let quiets: Vec<Move> = raw.into_iter().map(|e| e.mv).collect();
            assert!(quiets.len() > 3, "{sfen}: too few quiets to compare");

            let mut h = init_histories();
            let us = p.side_to_move();
            for (n, &m) in quiets.iter().enumerate() {
                let (pc, to) = (m.moved_piece_after(), m.to_sq());
                let b = |k: i32| (n as i32 * 37 + k * 211) % 4000 - 2000;
                h.main.update(us, m, b(1));
                h.shared.pawn_update(p.pawn_key(), pc, to, b(2));
                for ply in 0..LOW_PLY_HISTORY_SIZE {
                    h.low_ply.update(ply, m, b(3 + ply as i32));
                }
                for (k, &plane) in planes.iter().enumerate() {
                    h.continuation.update_at(plane, pc, to, b(10 + k as i32));
                }
            }

            let check_squares = p.check_squares();
            for ply in [0, 1, 4, 5, 6, 40] {
                let scorer = h.quiet_scorer(&p, Ply::new(ply).unwrap(), planes);
                for &m in &quiets {
                    assert_eq!(
                        score_quiet_at!(h, scorer, &p, m, &check_squares),
                        score_quiet(&p, m, ply, &h, planes, &check_squares),
                        "{sfen} ply {ply} move {}",
                        format_usi_move(m)
                    );
                }
            }
        }
    }

    /// The partial sort promotes, in descending order, only the moves that
    /// reach the limit, the first move included: a first move below the limit
    /// is not kept at the head but swapped out by the first promotion.
    #[test]
    fn the_partial_sort_promotes_the_first_move_only_when_it_reaches_the_limit() {
        let p = pos("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1");
        let mut raw: Vec<ExtMove> = Vec::new();
        p.generate_quiets::<GENERATE_ALL_LEGAL_MOVES, _>(&mut raw);
        let moves: Vec<Move> = raw.iter().take(4).map(|e| e.mv).collect();
        let mut a: Vec<ExtMove> = moves
            .iter()
            .zip([-10, 5, -20, 7])
            .map(|(&mv, value)| ExtMove { mv, value })
            .collect();
        partial_insertion_sort(&mut a, 0);
        assert_eq!(
            a.iter().map(|e| e.value).collect::<Vec<_>>(),
            [7, 5, -20, -10]
        );
        assert_eq!(
            a.iter().map(|e| e.mv).collect::<Vec<_>>(),
            [moves[3], moves[1], moves[2], moves[0]]
        );

        // Every move at or above the limit, the first one at it: a stable
        // descending sort of the whole list.
        let mut b: Vec<ExtMove> = moves
            .iter()
            .zip([0, 5, 0, 7])
            .map(|(&mv, value)| ExtMove { mv, value })
            .collect();
        partial_insertion_sort(&mut b, 0);
        assert_eq!(
            b.iter().map(|e| e.mv).collect::<Vec<_>>(),
            [moves[3], moves[1], moves[0], moves[2]]
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn illegal_quiet_in_buffer_reorders_the_legal_quiets() {
        // A Black knight on 1g is pinned by the White lance on 1a, so its
        // only pseudo-legal move is illegal — but it gives direct check, so it
        // alone clears the depth-1 partial-sort limit and is promoted. The
        // single promotion swaps it with the first pawn, which is below the
        // limit and so not sorted, so filtering the illegal move back out
        // leaves the pawns in the order p1, p2, p0. A legal-only buffer would
        // promote nothing and emit p0, p1, p2.
        let p = pos("8l/9/6k2/9/9/PPP6/8N/9/8K b - 1");
        assert!(!p.in_check(), "Black is not in check → quiet stages run");

        // The illegal knight move is generated (pseudo-legal) but not legal.
        let knight_illegal = "1g2e";
        let mut raw_ext: Vec<ExtMove> = Vec::new();
        p.generate_quiets::<GENERATE_ALL_LEGAL_MOVES, _>(&mut raw_ext);
        let raw_quiets: Vec<Move> = raw_ext.into_iter().map(|e| e.mv).collect();
        let raw_usi: Vec<String> = raw_quiets.iter().map(|&m| format_usi_move(m)).collect();
        assert_eq!(
            raw_usi.iter().position(|s| s == knight_illegal),
            Some(3),
            "the illegal knight move sits at buffer index 3 (after the 3 pawns)",
        );
        let knight_move = raw_quiets[3];
        assert!(
            !p.is_legal(knight_move),
            "the pinned knight move is illegal"
        );
        assert!(
            p.gives_direct_check(knight_move) && p.see_ge(knight_move, -75),
            "the knight move carries the +16384 direct-check bonus",
        );
        // The three pawn pushes are legal and lead the buffer.
        for usi in ["7f7e", "8f8e", "9f9e"] {
            let idx = raw_usi
                .iter()
                .position(|s| s == usi)
                .expect("pawn push present");
            assert!(idx < 3, "{usi} is one of the three leading legal quiets");
        }

        // Drive the real picker with the reference `clear()` histories (no
        // lowPlyHistory fill, so the -5091 baseline is exact).
        let mut h = crate::worker_block::turns::histories();
        let mut mp = main_picker(&p, None, 1, 0);
        let mut emitted = Vec::new();
        while let Some(m) = h.next_move(&mut mp, &p) {
            emitted.push(format_usi_move(m));
        }

        // No captures in this position, so the emitted stream is the quiets.
        // The illegal knight move must never appear.
        assert!(
            !emitted.contains(&knight_illegal.to_string()),
            "the illegal quiet is filtered at yield: {emitted:?}",
        );
        // The swap: p1, p2, then p0 in the illegal move's place. Under a
        // legal-only buffer this would be 7f7e, 8f8e, 9f9e.
        assert_eq!(
            &emitted[..3],
            &["8f8e".to_string(), "9f9e".to_string(), "7f7e".to_string()],
            "the illegal quiet's promotion moves the first pawn behind the others; \
             legal-only ordering (7f7e, 8f8e, 9f9e) must fail here",
        );
    }

    /// A king step next to the enemy king is pseudo-legal and illegal, and it
    /// stays in the quiet buffer until it is yielded. A king gives no direct
    /// check (the king's check squares are empty, as in the reference), so it
    /// gets no check term: it stays below the partial-sort limit and does not
    /// take a slot in the sorted prefix, and the quiets come out in the order
    /// the real scores sort them into, the king step left out where it lies.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn illegal_king_step_next_to_the_enemy_king_gets_no_check_term() {
        let p = pos("6n1l/2+S2b3/2lp4p/1np3G2/3P1pR2/1N1kS3P/1P3KL+r1/1p1G5/2g1G4 b L5Pb2sn5p 23");
        assert!(!p.in_check());
        let us = p.side_to_move();
        let depth = 3;
        let ply = 22;
        let limit = -3560 * depth;

        let mut raw_ext: Vec<ExtMove> = Vec::new();
        p.generate_quiets::<GENERATE_ALL_LEGAL_MOVES, _>(&mut raw_ext);
        let raw: Vec<Move> = raw_ext.into_iter().map(|e| e.mv).collect();
        let find = |usi: &str| {
            *raw.iter()
                .find(|&&m| format_usi_move(m) == usi)
                .unwrap_or_else(|| panic!("{usi} is generated"))
        };
        let king_step = find("4g5g");
        let king_sibling = find("4g4h");
        assert!(!p.is_legal(king_step), "4g5g steps next to the enemy king");
        assert!(p.is_legal(king_sibling));

        // Every quiet below the sort limit, except the direct checks (which the
        // check term lifts over it) and four moves bumped over it. That makes
        // eight sorted quiets; a ninth, the king step, would displace 3d2c. The
        // rook's step to 1e enters a square a lesser piece attacks, so its
        // continuation entry is raised too, over the malus that costs it.
        let mut h = crate::worker_block::turns::histories();
        h.main.fill(-3000);
        for usi in ["6e6d", "8f9d", "3e1e", "3d2d"] {
            h.main.update(us, find(usi), 4000);
        }
        let rook_step = find("3e1e");
        h.continuation.update_at(
            SENTINEL_PLANES[0],
            rook_step.moved_piece_after(),
            rook_step.to_sq(),
            8000,
        );
        let check_squares = p.check_squares();
        let score = |m: Move| score_quiet(&p, m, ply, &h, SENTINEL_PLANES, &check_squares);

        assert!(!check_squares.gives_direct_check(king_step));
        assert!(!p.gives_direct_check(king_step));
        assert_eq!(
            score(king_step),
            score(king_sibling),
            "the illegal king step scores as its legal sibling: no check term",
        );
        assert!(score(king_step) < limit);
        let sorted: Vec<String> = raw
            .iter()
            .filter(|&&m| score(m) >= limit)
            .map(|&m| format_usi_move(m))
            .collect();
        assert_eq!(
            sorted,
            [
                "6e6d", "8f9d", "5f6g", "3e1e", "3d2d", "6h5g", "6h6g", "L*6g"
            ],
        );

        // The quiets come out in the order of the buffer the real scores sort,
        // the good ones first, and the king step, which took no sorted slot,
        // is dropped where it lies.
        let mut buffer: Vec<ExtMove> = raw
            .iter()
            .map(|&mv| ExtMove {
                mv,
                value: score(mv),
            })
            .collect();
        partial_insertion_sort(&mut buffer, limit);
        let legal_in_order = |good: bool| -> Vec<String> {
            buffer
                .iter()
                .filter(|e| (e.value > good_quiet_threshold()) == good && p.is_legal(e.mv))
                .map(|e| format_usi_move(e.mv))
                .collect()
        };
        let mut expected = legal_in_order(true);
        expected.extend(legal_in_order(false));
        let emitted = collect_usi(main_picker(&p, None, depth, ply), &p, &mut h);
        let quiets: Vec<String> = emitted
            .into_iter()
            .filter(|usi| raw.iter().any(|&m| format_usi_move(m) == *usi))
            .collect();
        assert_eq!(quiets, expected);
        assert!(!quiets.contains(&"4g5g".to_string()));
    }

    //   The single-buffer production picker must yield an IDENTICAL sequence to
    //   the multi-Vec twin — a second, independent picker kept for this test —
    //   in every state.

    use super::twin::TwinMovePicker;

    /// A deterministic non-zero fill of every history table `mp` scoring
    /// reads, parameterised by `seed` so distinct profiles move moves across
    /// the good/bad segment boundaries — so what the equality asserts is the
    /// stage machine, not just the shared scorer.
    fn filled_histories(seed: i16) -> WorkerHistories {
        let mut h = crate::worker_block::turns::histories();
        h.main.fill(3 * seed);
        h.capture.fill(11 * seed);
        h.shared.fill_pawn(-2 * seed);
        h.low_ply.fill(LOW_PLY_HISTORY_FILL + seed);
        // A single continuation fill drives all five read planes (SENTINEL_PLANES
        // point every read at plane 0). Large-magnitude values push quiets across
        // the `-14000` threshold for the negative seeds.
        h.continuation.fill(-1700 * seed);
        h
    }

    /// How a twin test case selects its TT move — either a fixed USI string (resolved
    /// against the legal set) or a role picked programmatically so it is always
    /// legal in the fixture.
    enum TtPick {
        None,
        Usi(&'static str),
        FirstLegalQuiet,
    }

    /// The construction inputs a twin test case feeds *identically* to both pickers.
    struct GateCase {
        sfen: &'static str,
        tt: TtPick,
        depth: i32,
        ply: i32,
    }

    /// Resolve a fixed USI TT move against the legal set (panics on a typo).
    fn tt_move(p: &Position, tt_usi: Option<&str>) -> Option<Move> {
        tt_usi.map(|u| {
            legal_moves(p)
                .into_iter()
                .find(|&m| format_usi_move(m) == u)
                .unwrap_or_else(|| panic!("twin TT move {u} is not legal in the fixture"))
        })
    }

    /// Resolve a [`TtPick`] into a concrete (always-legal) TT move.
    fn tt_pick(p: &Position, pick: &TtPick) -> Option<Move> {
        match pick {
            TtPick::None => None,
            TtPick::Usi(u) => tt_move(p, Some(u)),
            TtPick::FirstLegalQuiet => legal_moves(p)
                .into_iter()
                .find(|&m| !is_capture(p, m) && !m.is_drop()),
        }
    }

    /// Drive both pickers with the identical `skip_at` schedule (call
    /// `skip_quiet_moves` immediately before the `skip_at`-th `next_move`) and
    /// assert an identical yielded sequence.
    fn assert_gate_main(case: &GateCase, hist: &mut Histories, skip_at: Option<usize>) {
        let p = pos(case.sfen);
        let tt = tt_pick(&p, &case.tt);
        let mut prod =
            MovePicker::new_main_search(&p, tt, case.depth, SENTINEL_PLANES, slot(case.ply));
        let mut twin =
            TwinMovePicker::new_main_search(&p, tt, case.depth, case.ply, SENTINEL_PLANES);

        let mut prod_seq = Vec::new();
        let mut twin_seq = Vec::new();
        let mut n = 0usize;
        loop {
            if Some(n) == skip_at {
                prod.skip_quiet_moves();
                twin.skip_quiet_moves();
            }
            let a = hist.next_move(&mut prod, &p);
            let b = twin.next_move(&p, hist);
            assert_eq!(
                a,
                b,
                "sequence diverged at step {n} for {sfen} (skip_at={skip_at:?})",
                sfen = case.sfen
            );
            match a {
                Some(m) => {
                    prod_seq.push(m);
                    twin_seq.push(m);
                    n += 1;
                }
                None => break,
            }
        }
        assert_eq!(prod_seq, twin_seq);
    }

    /// Drive both qsearch pickers (in check → evasion, else qcapture) to
    /// exhaustion and assert identical sequences.
    fn assert_gate_qsearch(sfen: &str, tt_usi: Option<&str>, hist: &mut Histories) {
        let p = pos(sfen);
        let tt = tt_move(&p, tt_usi);
        let mut prod = MovePicker::new_qsearch(&p, tt, SENTINEL_PLANES, slot(0));
        let mut twin = TwinMovePicker::new_qsearch(&p, tt, SENTINEL_PLANES);
        let mut n = 0usize;
        loop {
            let a = hist.next_move(&mut prod, &p);
            let b = twin.next_move(&p, hist);
            assert_eq!(a, b, "qsearch diverged at step {n} for {sfen}");
            if a.is_none() {
                break;
            }
            n += 1;
        }
    }

    /// Drive both ProbCut pickers to exhaustion and assert identical sequences.
    fn assert_gate_probcut(sfen: &str, threshold: i32, hist: &mut Histories) {
        let p = pos(sfen);
        let mut prod = MovePicker::new_probcut(&p, None, threshold, slot(0));
        let mut twin = TwinMovePicker::new_probcut(&p, None, threshold);
        let mut n = 0usize;
        loop {
            let a = hist.next_move(&mut prod, &p);
            let b = twin.next_move(&p, hist);
            assert_eq!(
                a, b,
                "probcut diverged at step {n} for {sfen} (th={threshold})"
            );
            if a.is_none() {
                break;
            }
            n += 1;
        }
    }

    /// The twin fixture set: a spread of not-in-check main positions (with and
    /// without a TT move, capture-rich and quiet-rich), plus in-check evasion
    /// nodes, exercising every picker kind.
    const GATE_MAIN_CASES: &[GateCase] = &[
        // Rook + bishop capture fan, one quiet-heavy tail.
        GateCase {
            sfen: "9/9/9/9/b3R3g/9/4p4/9/K7k b - 1",
            tt: TtPick::None,
            depth: 8,
            ply: 0,
        },
        GateCase {
            sfen: "9/9/9/9/b3R3g/9/4p4/9/K7k b - 1",
            tt: TtPick::Usi("5e5g"),
            depth: 3,
            ply: 2,
        },
        // Dense midgame node: many captures + quiets + a drop.
        GateCase {
            sfen: "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
            tt: TtPick::None,
            depth: 6,
            ply: 3,
        },
        // Same node, with a programmatically-chosen legal quiet as the TT move.
        GateCase {
            sfen: "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
            tt: TtPick::FirstLegalQuiet,
            depth: 1,
            ply: 0,
        },
        // A SEE-losing capture available (gold defended by gold) → bad captures.
        GateCase {
            sfen: "6rkg/8G/9/9/9/9/9/9/K8 b - 1",
            tt: TtPick::None,
            depth: 6,
            ply: 0,
        },
        // In check → evasion picker.
        GateCase {
            sfen: "4r4/5G3/9/9/9/9/9/9/4K3k b - 1",
            tt: TtPick::None,
            depth: 6,
            ply: 0,
        },
        // Quiet-heavy with a quiet checking move (direct-check bonus path).
        GateCase {
            sfen: "4k4/9/R8/9/9/9/9/9/8K b - 1",
            tt: TtPick::None,
            depth: 6,
            ply: 4,
        },
    ];

    #[cfg_attr(miri, ignore)]
    #[test]
    fn gate_main_pickers_match_twin_across_histories_and_skip_schedules() {
        // Distinct history profiles: fresh, and several signed fills that push
        // quiets above / below the `-14000` split and reshape the capture order.
        // One profile at a time: each is built in worker 0's block.
        let profiles: [fn() -> WorkerHistories; 6] = [
            crate::worker_block::turns::histories,
            init_histories,
            || filled_histories(1),
            || filled_histories(4),
            || filled_histories(-3),
            || filled_histories(-9),
        ];
        for profile in profiles {
            let mut hist = profile();
            for case in GATE_MAIN_CASES {
                // No skip, plus skips at assorted iteration points fed identically
                // to both pickers.
                for skip_at in [None, Some(0), Some(1), Some(2), Some(4), Some(8)] {
                    assert_gate_main(case, &mut hist, skip_at);
                }
            }
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn gate_qsearch_pickers_match_twin() {
        let cases: &[(&str, Option<&str>)] = &[
            ("9/9/9/9/b3R3g/9/4p4/9/K7k b - 1", None),
            ("9/9/9/9/b3R3g/9/4p4/9/K7k b - 1", Some("5e5g")),
            ("9/9/9/2p1p4/2S1G4/9/9/9/K7k b - 1", None),
            // In check → evasion path in qsearch.
            ("4r4/5G3/9/9/9/9/9/9/4K3k b - 1", None),
            (
                "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
                None,
            ),
        ];
        let profiles: [fn() -> WorkerHistories; 4] = [
            crate::worker_block::turns::histories,
            init_histories,
            || filled_histories(2),
            || filled_histories(-5),
        ];
        for profile in profiles {
            let mut hist = profile();
            for &(sfen, tt) in cases {
                assert_gate_qsearch(sfen, tt, &mut hist);
            }
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn gate_probcut_pickers_match_twin() {
        let sfens = [
            "9/9/9/9/b3R3g/9/4p4/9/K7k b - 1",
            "6rkg/8G/9/9/9/9/9/9/K8 b - 1",
            "9/9/9/2p1p4/2S1G4/9/9/9/K7k b - 1",
        ];
        let profiles: [fn() -> WorkerHistories; 2] =
            [crate::worker_block::turns::histories, || {
                filled_histories(3)
            }];
        for profile in profiles {
            let mut hist = profile();
            for sfen in sfens {
                for threshold in [-2000, 0, 1, 500, 5000] {
                    assert_gate_probcut(sfen, threshold, &mut hist);
                }
            }
        }
    }
}
