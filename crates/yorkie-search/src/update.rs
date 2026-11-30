//! History-table **update** machinery — a port of the reference
//! `update_all_stats`, `update_quiet_histories`,
//! `update_continuation_histories` and `update_correction_history`.
//!
//! These functions are decoupled from the search body: they operate on a
//! self-contained [`WorkerHistories`] bundle and a slice of
//! [`SearchStackCell`]s, with the reference's `(ss-N)->continuationHistory`
//! pointers modelled as flat indices into the continuation tables. `qsearch`
//! reconciles [`SearchStackCell`] with its live search stack and supplies the
//! real plane indices.

use yorkie_state::{Color, Move, Piece, Position, Square};
use yorkie_storage::{VALUE_NONE, Value};

use crate::history::{
    ButterflyHistory, CapturePieceToHistory, ContPlane, ContinuationCorrectionHistory,
    ContinuationHistory, CorrChannel, CorrPlane, LOW_PLY_HISTORY_SIZE, LowPlyHistory,
    SharedHistories, TtMoveHistory,
};
use crate::params;
use crate::worker_block::{BlockClaim, SearchTables};

// The reference `clear()` init values. Each parameter's range lies inside
// `i16`, so the narrowing is exact.
fn main_history_init() -> i16 {
    params::MAIN_HISTORY_INIT.get() as i16
}
fn capture_history_init() -> i16 {
    params::CAPTURE_HISTORY_INIT.get() as i16
}
fn continuation_init() -> i16 {
    params::CONTINUATION_HISTORY_INIT.get() as i16
}
fn continuation_correction_init() -> i16 {
    params::CONT_CORRECTION_INIT.get() as i16
}
/// The pawn-history init is applied by the shared table
/// ([`SharedHistories::new`]); the tests below assert the bundle exposes it.
#[cfg(test)]
fn pawn_history_init() -> i16 {
    params::PAWN_HISTORY_INIT.get() as i16
}

/// Capacity of a searched-move list (`SEARCHEDLIST_CAPACITY`): both
/// `quietsSearched` and `capturesSearched` hold at most 32 moves.
pub const SEARCHED_LIST_CAPACITY: usize = 32;

/// A fixed-capacity list of the moves tried at a node (the reference's
/// `SearchedList quietsSearched` / `capturesSearched`), inline so it costs no
/// per-node heap allocation. The search only pushes while
/// `move_count <= SEARCHED_LIST_CAPACITY`, so it never overflows.
#[derive(Clone)]
pub struct SearchedList {
    moves: [Option<Move>; SEARCHED_LIST_CAPACITY],
    len: usize,
}

// The moves plus the count, with nothing between them: `Move` is a non-zero
// packed word, so the absent move costs no tag of its own and the array is the
// capacity times the width of a move.
const _: () = assert!(
    size_of::<SearchedList>() == SEARCHED_LIST_CAPACITY * size_of::<Move>() + size_of::<usize>()
);

impl Default for SearchedList {
    fn default() -> Self {
        SearchedList {
            moves: [None; SEARCHED_LIST_CAPACITY],
            len: 0,
        }
    }
}

impl SearchedList {
    /// A new, empty list.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append `mv`. The caller guarantees at most [`SEARCHED_LIST_CAPACITY`]
    /// pushes per node (`moveCount <= SEARCHED_LIST_CAPACITY`), matching the
    /// reference's bounded `push_back`.
    pub fn push(&mut self, mv: Move) {
        debug_assert!(self.len < SEARCHED_LIST_CAPACITY, "searched list overflow");
        self.moves[self.len] = Some(mv);
        self.len += 1;
    }

    /// The pushed moves in order.
    pub fn as_slice(&self) -> &[Option<Move>] {
        debug_assert!(self.len <= self.moves.len());
        // SAFETY: `len` is private and only `push` raises it, one step per
        // `moves` slot it writes, so it never passes the array's length.
        unsafe { core::hint::assert_unchecked(self.len <= self.moves.len()) };
        &self.moves[..self.len]
    }
}

/// The full set of history tables an update touches — the reference's
/// per-worker tables plus a handle to the node-shared correction / pawn tables.
///
/// The pawn and correction tables are shared between the worker threads of one
/// NUMA node and reached through [`Self::shared`]. At `thread_count == 1` they
/// are byte-identical to per-worker copies, so single-thread search is
/// unaffected by the sharing.
pub struct WorkerHistories {
    /// `mainHistory[us][move.raw16]` (init `0`).
    pub main: ButterflyHistory,
    /// `lowPlyHistory[ply][move.raw16]`. The reference re-fills this per `go`
    /// (to [`LOW_PLY_HISTORY_FILL`](crate::history::LOW_PLY_HISTORY_FILL)); `clear()` itself leaves it, so this bundle leaves it zero and
    /// the per-`go` fill happens at the root.
    pub low_ply: LowPlyHistory,
    /// `captureHistory[pc][to][captured type]` (init `-742` by default).
    pub capture: CapturePieceToHistory,
    /// `continuationHistory[in_check][capture][pc][to]` planes (init `-586` by default).
    pub continuation: ContinuationHistory,
    /// `continuationCorrectionHistory[pc][to]` planes (init `5`).
    pub continuation_correction: ContinuationCorrectionHistory,
    /// `ttMoveHistory` — a single gravity entry (init `0`).
    pub tt_move: TtMoveHistory,
    /// The node-shared `correctionHistory` and `pawnHistory`. Every
    /// pawn / correction read and update routes here, so an interior update on
    /// one worker is visible to every worker on the same node. The handle sits
    /// in the bundle itself, so a lookup reads the table's base and mask from
    /// the worker's own state and goes straight to the entry.
    pub shared: SharedHistories,
    /// The game up to the current search's root, indexed for the repetition
    /// judgement. Not a history table: it rides in this bundle because the
    /// bundle is what a worker keeps from one search to the next, so the room
    /// the index is built in is allocated once, with the bundle, rather than
    /// in every search.
    #[cfg(repetition_index)]
    pub history_index: yorkie_state::HistoryIndex,
    /// Whether the tables hold their initial fill. A bundle over a worker's
    /// block is built without it, so that the first write to the block is its
    /// owner's ([`Self::fill_if_pending`]).
    ///
    /// A `u8`, `0` or `1`, rather than a `bool`: the bundle's largest niche
    /// would be the `bool`'s, and rustc places the field with the largest
    /// niche first, so the search, which holds the bundle inline, would be
    /// laid out with the bundle ahead of its stack, accumulator and finny
    /// pointers instead of after them.
    filled: u8,
    /// The worker's block the tables above are carved from, or `None` when
    /// they are on the heap. The block is given back once neither this claim
    /// nor any box over the block is left, whichever goes last.
    block: Option<BlockClaim>,
}

// Five large-page boxes (one pointer each: the allocator is zero-sized and the
// layout comes from the type), the shared-table handle, and in the last word
// the single gravity entry, the fill flag and the four-byte block claim. The
// bundle sits inline in the search, so a wider one moves every field the
// search lays out after it. The bundle is per-worker and reached once per
// update, so its own lines are never contended — what a helper shares with its
// node is the tables `shared` addresses, whose entries are atomic.
#[cfg(not(repetition_index))]
const _: () = assert!(size_of::<WorkerHistories>() == 48 + size_of::<SharedHistories>());
#[cfg(repetition_index)]
const _: () = assert!(
    size_of::<WorkerHistories>()
        == 48 + size_of::<SharedHistories>() + size_of::<yorkie_state::HistoryIndex>()
);

impl Default for WorkerHistories {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkerHistories {
    /// A fresh bundle with its own single-thread [`SharedHistories`]. The
    /// driver's multi-thread path uses [`Self::with_shared`] instead, to hand
    /// each worker its node's shared tables.
    pub fn new() -> Self {
        Self::with_shared(SharedHistories::new(1))
    }

    /// A fresh bundle of per-worker tables (reference `clear()` init) attached to
    /// the given node-shared tables. The driver builds one [`SharedHistories`]
    /// per NUMA node and hands each worker on that node a clone of it.
    ///
    /// The tables are on the heap and filled here, on the calling thread.
    pub fn with_shared(shared: SharedHistories) -> Self {
        let mut bundle = Self::assemble(
            ButterflyHistory::new(),
            LowPlyHistory::new(),
            CapturePieceToHistory::new(),
            ContinuationHistory::new(),
            ContinuationCorrectionHistory::new(),
            shared,
            None,
        );
        bundle.fill_if_pending();
        bundle
    }

    /// Worker `worker`'s bundle, over that worker's block of static storage
    /// when the build has one for it and nobody holds it, and on the heap
    /// (filled, as [`Self::with_shared`]'s) otherwise.
    ///
    /// Over the block nothing is written here: the tables get their initial
    /// fill from [`Self::fill_if_pending`], which the search runs on the
    /// worker's own thread before it reads them, so the block's pages are first
    /// touched there. A new owner of a block that was held before finds the
    /// last owner's values in it, and the fill overwrites every one of them, so
    /// the bundle starts exactly as a freshly allocated one does.
    pub fn for_worker(worker: usize, shared: SharedHistories) -> Self {
        let Some((claim, tables)) = BlockClaim::claim(worker) else {
            return Self::with_shared(shared);
        };
        Self::assemble(
            ButterflyHistory::over(tables.main),
            LowPlyHistory::over(tables.low_ply),
            CapturePieceToHistory::over(tables.capture),
            ContinuationHistory::over(tables.continuation),
            ContinuationCorrectionHistory::over(tables.continuation_correction),
            shared,
            Some(claim),
        )
    }

    /// The bundle over the given tables, unfilled.
    fn assemble(
        main: ButterflyHistory,
        low_ply: LowPlyHistory,
        capture: CapturePieceToHistory,
        continuation: ContinuationHistory,
        continuation_correction: ContinuationCorrectionHistory,
        shared: SharedHistories,
        block: Option<BlockClaim>,
    ) -> Self {
        Self {
            main,
            low_ply,
            capture,
            continuation,
            continuation_correction,
            tt_move: TtMoveHistory::new(),
            shared,
            // Room for a game of a thousand plies before the root. A window of
            // sixteen never reads the index, so it gets none.
            #[cfg(repetition_index)]
            history_index: if crate::config::REPETITION_LOOK_BACK == 16 {
                yorkie_state::HistoryIndex::default()
            } else {
                yorkie_state::HistoryIndex::with_capacity(1024)
            },
            filled: 0,
            block,
        }
    }

    /// Give the tables their initial fill (reference `clear()` init), unless
    /// they hold it already. Called by the search on the worker's own thread,
    /// so a bundle over a worker's block is first written there.
    ///
    /// `lowPlyHistory` starts at zero, which a heap table is already; a table
    /// in a block may hold its last owner's values, so it is zeroed there.
    pub fn fill_if_pending(&mut self) {
        if self.filled != 0 {
            return;
        }
        self.main.fill(main_history_init());
        self.capture.fill(capture_history_init());
        self.continuation.fill(continuation_init());
        self.continuation_correction
            .fill(continuation_correction_init());
        if self.block.is_some() {
            self.low_ply.fill(0);
        }
        self.filled = 1;
    }

    /// Fresh tables for one search: carved from the bundle's block when it
    /// has one, on the heap otherwise.
    ///
    /// # Safety
    ///
    /// No table an earlier call returned may be left, since a block's search
    /// tables are written over again for each search.
    pub(crate) unsafe fn lend_search_tables(&mut self) -> SearchTables {
        match &mut self.block {
            // SAFETY: the caller's guarantee is the one the block asks for.
            Some(block) => unsafe { block.lend_search_tables() },
            None => SearchTables::heap(),
        }
    }

    /// The worker's block this bundle is carved from, if it is.
    pub fn block(&self) -> Option<&BlockClaim> {
        self.block.as_ref()
    }

    /// The `(address, byte length)` of every large-page block backing this
    /// worker's **private** tables, in declaration order.
    ///
    /// Exists for NUMA placement: when a bundle is built by one thread and then
    /// handed to a worker pinned to a different node, first-touch has already
    /// happened and only an explicit `mbind` can still move the pages. Every
    /// block comes from the large-page allocator, so each address is 2
    /// MiB-aligned and each length is the rounded allocation size.
    ///
    /// [`Self::shared`] is deliberately absent: those tables are shared by every
    /// worker of a node and placed by whoever builds them.
    ///
    /// A bundle over a worker's block names the whole block instead, which
    /// holds every one of those tables and is a whole number of large pages.
    pub fn backing_regions(&self) -> Vec<(usize, usize)> {
        if let Some(block) = &self.block {
            return vec![block.backing_region()];
        }
        vec![
            self.main.backing_region(),
            self.low_ply.backing_region(),
            self.capture.backing_region(),
            self.continuation.backing_region(),
            self.continuation_correction.backing_region(),
        ]
    }

    /// Swap in a different node's shared tables, leaving the per-worker tables
    /// untouched. The driver calls this on a pool rebuild so the session
    /// (coordinator) worker keeps its game-scoped per-worker tables while picking
    /// up freshly (re)built shared tables for its assigned node.
    pub fn set_shared(&mut self, shared: SharedHistories) {
        self.shared = shared;
    }
}

/// One cell of the search stack, holding exactly the fields the update /
/// correction functions read across plies.
///
/// `cont_hist` / `cont_corr` are the flat plane indices the reference stores as
/// `continuationHistory` / `continuationCorrectionHistory` *pointers*, and
/// default to the sentinel planes.
#[derive(Clone, Debug)]
pub struct SearchStackCell {
    /// `ss->currentMove` — the move played from this ply (`None` when unset; a
    /// null move counts as not-`is_ok`).
    pub current_move: Option<Move>,
    /// `ss->inCheck` — whether the side to move at this ply is in check.
    pub in_check: bool,
    /// `ss->ttHit` — whether the TT probe at this ply hit.
    pub tt_hit: bool,
    /// `ss->ttPv` — whether this ply is on a TT principal variation. Persistent
    /// across probes; the interior search reads `(ss-1)->ttPv` at fail-low.
    pub tt_pv: bool,
    /// `ss->moveCount` — moves tried at this ply.
    pub move_count: i32,
    /// `ss->statScore` — the reference default is `0`.
    pub stat_score: i32,
    /// `ss->ply` — distance from the search root.
    pub ply: i32,
    /// `ss->staticEval` — the (corrected) static evaluation at this ply, read
    /// across plies (`(ss-1)`/`(ss-2)`) by the interior search's improving /
    /// hindsight / fail-low logic. Defaults to `VALUE_NONE`.
    pub static_eval: Value,
    /// `ss->reduction` — the reduction applied to this ply's move (read back as
    /// `(ss-1)->reduction` = `priorReduction`).
    pub reduction: i32,
    /// `ss->cutoffCnt` — how many beta cutoffs happened at this ply; the parent
    /// reads `(ss+1)->cutoffCnt` when scaling reductions.
    pub cutoff_cnt: i32,
    /// `ss->excludedMove` — the singular-extension excluded move.
    pub excluded_move: Option<Move>,
    /// `ss->followPV` — whether this ply follows the previous iteration's PV.
    pub follow_pv: bool,
    /// `ss->pv` — the principal variation collected from this ply.
    pub pv: Vec<Move>,
    /// Plane index into [`ContinuationHistory`] this cell points at
    /// (`ss->continuationHistory`).
    pub cont_hist: ContPlane,
    /// Plane index into [`ContinuationCorrectionHistory`] this cell points at
    /// (`ss->continuationCorrectionHistory`).
    pub cont_corr: CorrPlane,
}

// The cell is exactly one cache line, and holds no padding: the interior search
// reads `current_move`, `in_check`, `static_eval`, `ply`, `move_count`,
// `cutoff_cnt`, `reduction` and both plane indices at every node, and one line
// covers all of them together with the rest. A field added here costs a second
// line per ply, so the size is pinned rather than left to drift.
const _: () = assert!(size_of::<SearchStackCell>() == 64);

impl Default for SearchStackCell {
    fn default() -> Self {
        Self {
            current_move: None,
            in_check: false,
            tt_hit: false,
            tt_pv: false,
            move_count: 0,
            stat_score: 0,
            ply: 0,
            // `VALUE_NONE` — the reference pre-root sentinel.
            static_eval: VALUE_NONE,
            reduction: 0,
            cutoff_cnt: 0,
            excluded_move: None,
            follow_pv: false,
            pv: Vec::new(),
            cont_hist: ContPlane::SENTINEL,
            cont_corr: CorrPlane::SENTINEL,
        }
    }
}

/// Weights for [`update_continuation_histories`]: each entry pairs a distance
/// back from the current cell, starting at `ss - 1`, with the weight of the
/// plane formed there. The plane five plies back takes no update.
///
/// The weights are constants, and the table is one `static` the walk reads
/// rather than an array assembled on each call.
#[inline(always)]
fn conthist_bonuses() -> &'static [(usize, i32); 5] {
    const WEIGHTS: [(usize, i32); 5] = [
        (1, params::CONT_WEIGHT_1.get()),
        (2, params::CONT_WEIGHT_2.get()),
        (3, params::CONT_WEIGHT_3.get()),
        (4, params::CONT_WEIGHT_4.get()),
        (6, params::CONT_WEIGHT_6.get()),
    ];
    &WEIGHTS
}

/// The multiplier of one continuation-history update, in 1024ths, indexed by
/// how many of the planes updated so far, this one included, held a positive
/// entry before their update.
#[inline(always)]
fn conthist_multipliers() -> &'static [i32; 6] {
    const MULTIPLIERS: [i32; 6] = [
        params::CONT_MULT_0.get(),
        params::CONT_MULT_1.get(),
        params::CONT_MULT_2.get(),
        params::CONT_MULT_3.get(),
        params::CONT_MULT_4.get(),
        params::CONT_MULT_5.get(),
    ];
    &MULTIPLIERS
}

/// A *plain* capture test (`Position::capture`): a non-drop landing on an
/// occupied square. In this engine `capture_stage == capture`, so this is the
/// exact predicate `update_all_stats` uses.
fn is_capture(pos: &Position, m: Move) -> bool {
    !m.is_drop() && pos.board().get(m.to_sq()).is_some()
}

/// `update_continuation_histories(ss, pc, to, bonus)`: fold `bonus` into the
/// continuation planes of the previous plies formed with the current
/// `(pc, to)`.
///
/// `ss` is the index of the *current* cell in `stack`. The caller must ensure
/// `ss >= 6` so `stack[ss - i]` is in range; the reference guarantees this with
/// its `stack + 7` sentinel base.
pub fn update_continuation_histories(
    hist: &mut WorkerHistories,
    stack: &[SearchStackCell],
    ss: usize,
    pc: Piece,
    to: Square,
    bonus: i32,
) {
    let weights = conthist_bonuses();
    let multipliers = conthist_multipliers();
    let in_check = stack[ss].in_check;
    // Every distance a weight names is at most six, so the six cells below
    // `ss` hold each cell the walk reads.
    let recent = &stack[ss - 6..ss];
    let mut positive = 0;
    for &(i, weight) in weights {
        // Only update the first 2 continuation histories if we are in check.
        if in_check && i > 2 {
            break;
        }
        let prev = &recent[6 - i];
        if prev.current_move.is_some_and(Move::is_ok) {
            positive += usize::from(hist.continuation.get_at(prev.cont_hist, pc, to) > 0);
            // In `i64`: the bonus times the weight and the multiplier leaves
            // `i32` under the registered ranges; the quotient fits it again.
            let scaled =
                i64::from(bonus) * i64::from(weight) * i64::from(multipliers[positive]) / 65536;
            let value = scaled as i32 + params::CONT_NEAR_PLY.get() * (i < 2) as i32;
            hist.continuation.update_at(prev.cont_hist, pc, to, value);
        }
    }
}

/// `update_quiet_histories(pos, ss, w, move, bonus)`: the reference's
/// quiet-move heuristic bump. `ss` is the current cell index in `stack`.
pub fn update_quiet_histories(
    hist: &mut WorkerHistories,
    pos: &Position,
    stack: &[SearchStackCell],
    ss: usize,
    m: Move,
    bonus: i32,
) {
    let us = pos.side_to_move();
    hist.main.update(us, m, bonus);

    let ply = stack[ss].ply;
    if (ply as usize) < LOW_PLY_HISTORY_SIZE {
        hist.low_ply
            .update(ply as usize, m, bonus * params::LOW_PLY_BONUS.get() / 1024);
    }

    // `pos.moved_piece(move)` is `moved_piece_after` in this engine.
    let moved = m.moved_piece_after();
    update_continuation_histories(
        hist,
        stack,
        ss,
        moved,
        m.to_sq(),
        bonus * params::CONT_BONUS.get() / 1024,
    );

    // Asymmetric pawn-history bump: one share of a bonus above
    // `pawn_bonus_split`, another of the rest.
    let pawn_bonus = bonus
        * if bonus > params::PAWN_BONUS_SPLIT.get() {
            params::PAWN_BONUS.get()
        } else {
            params::PAWN_MALUS.get()
        }
        / 1024;
    hist.shared
        .pawn_update(pos.pawn_key(), moved, m.to_sq(), pawn_bonus);
}

/// `update_all_stats(...)`: the post-search history-statistics update run when
/// a best move is found.
///
/// `ss` must be at least `7`, so the refutation penalty's
/// `update_continuation_histories(ss - 1, …)` stays in range. `prior_capture`
/// is a caller argument because this module does not model the Position's
/// captured-piece stack.
#[expect(clippy::too_many_arguments)]
pub fn update_all_stats(
    hist: &mut WorkerHistories,
    pos: &Position,
    stack: &[SearchStackCell],
    ss: usize,
    best_move: Move,
    prev_sq: Option<Square>,
    quiets_searched: &[Option<Move>],
    captures_searched: &[Option<Move>],
    depth: i32,
    tt_move: Option<Move>,
    prior_capture: bool,
) {
    let moved_piece = best_move.moved_piece_after();
    let prev = &stack[ss - 1];

    let mut bonus = (params::STAT_BONUS_DEPTH.get() * depth + params::STAT_BONUS_OFFSET.get())
        .min(params::STAT_BONUS_MAX.get())
        + params::STAT_BONUS_TT_MOVE.get() * (Some(best_move) == tt_move) as i32
        + prev.stat_score / params::STAT_BONUS_PARENT_DIV.get();
    let malus = (params::STAT_MALUS_DEPTH.get() * depth + params::STAT_MALUS_OFFSET.get())
        .min(params::STAT_MALUS_MAX.get());
    // The bonus grows with the moves searched besides the best one,
    // `stat_bonus_searched` 65536ths of it per move. The reference multiplies a
    // negative bonus as an unsigned 64-bit number and truncates the quotient
    // back to 32 bits, which rounds it toward negative infinity: the floor
    // division here is that quotient.
    let searched = (quiets_searched.len() + captures_searched.len()) as i64;
    bonus += (i64::from(bonus) * searched * i64::from(params::STAT_BONUS_SEARCHED.get()))
        .div_euclid(65536) as i32;

    if !is_capture(pos, best_move) {
        update_quiet_histories(
            hist,
            pos,
            stack,
            ss,
            best_move,
            bonus * params::QUIET_BONUS_SCALE.get() / 1024,
        );

        // Decrease stats for all non-best quiet moves.
        let mut actual_malus = malus * params::QUIET_MALUS_SCALE.get() / 1024;
        for mv in quiets_searched.iter().flatten() {
            actual_malus = actual_malus * params::QUIET_MALUS_DECAY.get() / 1024;
            update_quiet_histories(hist, pos, stack, ss, *mv, -actual_malus);
        }
    } else if let Some(captured) = pos.board().get(best_move.to_sq()) {
        // Increase stats for the best move when it was a capture. A capture's
        // destination is always occupied, so the `if let` never falls through;
        // it just keeps the site panic-free instead of an `expect`.
        hist.capture.update(
            moved_piece,
            best_move.to_sq(),
            captured,
            bonus * params::CAPTURE_BONUS_SCALE.get() / 1024,
        );
    }

    // Extra penalty for a quiet early move that was not a TT move in the
    // previous ply when it gets refuted.
    if let Some(prev_sq) = prev_sq
        && prev.move_count == 1 + prev.tt_hit as i32
        && !prior_capture
        && let Some(prev_piece) = pos.board().get(prev_sq)
    {
        update_continuation_histories(
            hist,
            stack,
            ss - 1,
            prev_piece,
            prev_sq,
            -malus * params::REFUTATION_PENALTY.get() / 1024,
        );
    }

    // Decrease stats for all non-best capture moves.
    for &mv in captures_searched.iter().flatten() {
        let moved = mv.moved_piece_after();
        if let Some(captured) = pos.board().get(mv.to_sq()) {
            hist.capture.update(
                moved,
                mv.to_sq(),
                captured,
                -malus * params::CAPTURE_MALUS_SCALE.get() / 1024,
            );
        }
    }
}

/// `update_correction_history(pos, ss, w, bonus)`: fold `bonus` into the
/// correction channels. `ss` is the current cell index in `stack` (`ss >= 4`).
pub fn update_correction_history(
    hist: &mut WorkerHistories,
    pos: &Position,
    stack: &[SearchStackCell],
    ss: usize,
    bonus: i32,
) {
    let us = pos.side_to_move();

    hist.shared
        .correction_update(pos.pawn_key(), us, CorrChannel::Pawn, bonus);
    hist.shared.correction_update(
        pos.minor_piece_key(),
        us,
        CorrChannel::Minor,
        bonus * params::CORR_UPDATE_MINOR.get() / 128,
    );
    hist.shared.correction_update(
        pos.non_pawn_key(Color::White),
        us,
        CorrChannel::NonPawnWhite,
        bonus * params::CORR_UPDATE_NON_PAWN.get() / 128,
    );
    hist.shared.correction_update(
        pos.non_pawn_key(Color::Black),
        us,
        CorrChannel::NonPawnBlack,
        bonus * params::CORR_UPDATE_NON_PAWN.get() / 128,
    );

    // `ss - 1`, `ss - 2`, `ss - 4` and `ss - 6` all sit in the six cells below
    // `ss`, so one window carries the bound for all four: the window's length
    // is the constant 6, against which the offsets into it are checked at
    // compile time.
    let recent = &stack[ss - 6..ss];
    let (prev1, prev2, prev4, prev6) = (&recent[5], &recent[4], &recent[2], &recent[0]);
    if let Some(m) = prev1.current_move
        && m.is_ok()
    {
        let to = m.to_sq();
        if let Some(pc) = pos.board().get(to) {
            hist.continuation_correction.update_at(
                prev2.cont_corr,
                pc,
                to,
                bonus * params::CORR_UPDATE_CONT_2.get() / 128,
            );
            hist.continuation_correction.update_at(
                prev4.cont_corr,
                pc,
                to,
                bonus * params::CORR_UPDATE_CONT_4.get() / 128,
            );
            hist.continuation_correction.update_at(
                prev6.cont_corr,
                pc,
                to,
                bonus * params::CORR_UPDATE_CONT_6.get() / 128,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{
        CAPTURE_HISTORY_D, CONTINUATION_HISTORY_D, CORRECTION_HISTORY_D, MAIN_HISTORY_D,
        PAWN_HISTORY_D, apply_gravity,
    };
    use yorkie_state::{Move, PieceKind, Square};

    use crate::text_str::parse_sfen;

    // ---- NUMA placement surface -------------------------------------------

    /// `miri, ignore`: the bundle allocates ~68 MiB across five large-page
    /// blocks and `with_shared` fills every entry, which miri walks one element
    /// at a time. Nothing here is a UB question — it is pointer arithmetic the
    /// allocator already proves — so skipping it loses no coverage.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn backing_regions_cover_every_private_table_exactly_once() {
        let h = WorkerHistories::new();
        let regions = h.backing_regions();

        // One per private table: main, low_ply, capture, continuation,
        // continuation_correction. `tt_move` is inline and `shared` is not this
        // worker's to place.
        assert_eq!(regions.len(), 5, "one region per private large-page table");

        for &(addr, len) in &regions {
            assert_ne!(addr, 0);
            assert!(len > 0);
            assert_eq!(
                addr % yorkie_storage::LARGE_PAGE_ALIGN,
                0,
                "mbind needs a page-aligned base: {addr:#x}"
            );
            assert_eq!(
                len % yorkie_storage::LARGE_PAGE_ALIGN,
                0,
                "the length must be the rounded allocation size: {len}"
            );
        }

        // Distinct allocations, so no two regions overlap — a placement call on
        // one can never re-place another.
        let mut sorted = regions.clone();
        sorted.sort_unstable();
        for pair in sorted.windows(2) {
            let (a_addr, a_len) = pair[0];
            let (b_addr, _) = pair[1];
            assert!(
                a_addr + a_len <= b_addr,
                "regions {a_addr:#x}+{a_len} and {b_addr:#x} overlap"
            );
        }

        // The continuation history is the dominant block (~54 MiB), which is
        // what makes the placement worth doing at all.
        let biggest = regions
            .iter()
            .map(|&(_, len)| len)
            .max()
            .expect("non-empty");
        assert_eq!(biggest, h.continuation.backing_region().1);
    }

    // ---- gravity primitive ------------------------------------------------

    /// A small deterministic xorshift64* — kept dependency-free and
    /// deterministic.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
    }

    #[test]
    fn gravity_never_exceeds_d_over_random_walk() {
        // Property: repeatedly applying random bonuses keeps |entry| <= D.
        for &d in &[
            MAIN_HISTORY_D,
            CAPTURE_HISTORY_D,
            CONTINUATION_HISTORY_D,
            PAWN_HISTORY_D,
            CORRECTION_HISTORY_D,
        ] {
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ d as u64);
            let mut entry: i16 = 0;
            for _ in 0..5000 {
                // Bonuses spanning well beyond [-D, D] to exercise the clamp.
                let bonus = (rng.next() as i64 % (4 * d as i64 + 1) - 2 * d as i64) as i32;
                entry = apply_gravity(entry, bonus, d);
                assert!(
                    (entry as i32).abs() <= d,
                    "entry {entry} exceeded D={d} after bonus",
                );
            }
        }
    }

    #[test]
    fn gravity_bonus_equal_to_d_pins_entry_to_d() {
        // bonus == D ⇒ entry becomes exactly D (regardless of prior value):
        //   val + D - val*D/D == val + D - val == D.
        for &d in &[MAIN_HISTORY_D, CONTINUATION_HISTORY_D, CORRECTION_HISTORY_D] {
            for &start in &[-d as i16 as i32, -37, 0, 91, d] {
                let e = apply_gravity(start as i16, d, d);
                assert_eq!(e as i32, d, "bonus=D must pin entry to D (start {start})");
                let e = apply_gravity(start as i16, -d, d);
                assert_eq!(
                    e as i32, -d,
                    "bonus=-D must pin entry to -D (start {start})"
                );
            }
        }
    }

    #[test]
    fn gravity_hand_computed_sequence() {
        // D = 1024. Start at 0.
        //   << 512:  0 + 512 - 0        = 512
        //   << 512:  512 + 512 - 512*512/1024 = 1024 - 256 = 768
        //   << -256: 768 - 256 - 768*256/1024 = 512 - 192 = 320
        let d = 1024;
        let mut e = 0i16;
        e = apply_gravity(e, 512, d);
        assert_eq!(e, 512);
        e = apply_gravity(e, 512, d);
        assert_eq!(e, 768);
        e = apply_gravity(e, -256, d);
        assert_eq!(e, 320);
    }

    #[test]
    fn gravity_clamps_out_of_range_bonus() {
        // bonus far above D is clamped to D before the update, so from 0 it
        // still pins to D.
        assert_eq!(apply_gravity(0, 1_000_000, 1024) as i32, 1024);
        assert_eq!(apply_gravity(0, -1_000_000, 1024) as i32, -1024);
    }

    // ---- WorkerHistories init/clear under the large-page allocation -------

    #[cfg_attr(miri, ignore)]
    #[test]
    fn worker_histories_new_applies_reference_init_values() {
        // The tables live on the shared huge-page allocator, so this pins that
        // the allocation path does not disturb the init values. Uniform fills
        // make any index representative.
        let hist = WorkerHistories::new();

        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        let bs = Piece::new(PieceKind::Silver, Color::White);
        let to = Square::new(4, 3).unwrap();
        let m = Move::make(Square::new(4, 4).unwrap(), to, bp);

        // mainHistory init 0 (both a low and a high index).
        assert_eq!(hist.main.get(Color::Black, m), main_history_init() as i32);
        assert_eq!(hist.main.get(Color::White, m), main_history_init() as i32);
        // lowPlyHistory left zero by clear() (per-`go` fill is elsewhere).
        assert_eq!(hist.low_ply.get(0, m), 0);
        assert_eq!(hist.low_ply.get(LOW_PLY_HISTORY_SIZE - 1, m), 0);
        // captureHistory init -742 (occupied-victim and empty-victim slots).
        assert_eq!(hist.capture.get(bs, to, bp), capture_history_init() as i32);
        assert_eq!(
            hist.capture.get_empty(bs, to),
            capture_history_init() as i32
        );
        // pawnHistory init -1338, across distinct pawn-key planes.
        assert_eq!(hist.shared.pawn_get(0, bs, to), pawn_history_init() as i32);
        assert_eq!(
            hist.shared.pawn_get(0xFFFF, bs, to),
            pawn_history_init() as i32
        );
        // continuationHistory init -586, across distinct planes.
        assert_eq!(
            hist.continuation.get_at(ContPlane::SENTINEL, bs, to),
            continuation_init() as i32
        );
        let last_plane = ContinuationHistory::plane_index(true, true, bs, to);
        assert_eq!(
            hist.continuation.get_at(last_plane, bs, to),
            continuation_init() as i32
        );
        // correctionHistory init -5 across all four channels and both colors.
        for &color in &[Color::Black, Color::White] {
            for &ch in &[
                CorrChannel::Pawn,
                CorrChannel::Minor,
                CorrChannel::NonPawnWhite,
                CorrChannel::NonPawnBlack,
            ] {
                assert_eq!(hist.shared.correction_get(0, color, ch), -5);
                assert_eq!(hist.shared.correction_get(0xFFFF, color, ch), -5);
            }
        }
        // continuationCorrectionHistory init 5, sentinel and a deep plane.
        assert_eq!(
            hist.continuation_correction
                .get_at(CorrPlane::SENTINEL, bs, to),
            continuation_correction_init() as i32,
        );
        let deep = ContinuationCorrectionHistory::plane_index(bs, to);
        assert_eq!(
            hist.continuation_correction.get_at(deep, bs, to),
            continuation_correction_init() as i32,
        );
        // ttMoveHistory init 0.
        assert_eq!(hist.tt_move.get(), 0);
    }

    /// Every per-worker table of `hist`, as bytes.
    fn table_bytes(hist: &WorkerHistories) -> [&[u8]; 5] {
        [
            hist.main.as_bytes(),
            hist.low_ply.as_bytes(),
            hist.capture.as_bytes(),
            hist.continuation.as_bytes(),
            hist.continuation_correction.as_bytes(),
        ]
    }

    /// A bundle over worker 0's block, once filled by its owner, holds what a
    /// freshly built heap bundle holds — and so does the next one over the
    /// same block after a game has written every table of it, which is what
    /// a new game's bundle is.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_bundle_over_a_block_starts_as_a_fresh_heap_bundle_does() {
        let _lock = crate::worker_block::claim_lock();
        let shared = SharedHistories::new(1);
        let fresh = WorkerHistories::with_shared(shared.clone());
        assert!(fresh.block().is_none());
        for game in 0..2 {
            let mut hist = WorkerHistories::for_worker(0, shared.clone());
            assert!(hist.block().is_some(), "game {game}: block 0 is free");
            hist.fill_if_pending();
            assert!(
                table_bytes(&hist) == table_bytes(&fresh),
                "game {game}: a table differs from a fresh bundle's"
            );
            assert_eq!(hist.tt_move.get(), fresh.tt_move.get());
            hist.main.fill(7);
            hist.low_ply.fill(9);
            hist.capture.fill(1);
            hist.continuation.fill(2);
            hist.continuation_correction.fill(3);
            hist.tt_move.update(500);
        }
    }

    /// A bundle for a worker the build has no block for, or whose block is
    /// held, is a filled heap bundle.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_bundle_without_a_free_block_is_on_the_heap_and_filled() {
        let _lock = crate::worker_block::claim_lock();
        let shared = SharedHistories::new(1);
        let fresh = WorkerHistories::with_shared(shared.clone());
        let past = WorkerHistories::for_worker(crate::worker_block::WORKER_BLOCKS, shared.clone());
        assert!(past.block().is_none());
        assert!(table_bytes(&past) == table_bytes(&fresh));
        let held = WorkerHistories::for_worker(0, shared.clone());
        let second = WorkerHistories::for_worker(0, shared.clone());
        assert!(held.block().is_some());
        assert!(second.block().is_none(), "block 0 is held");
        assert!(table_bytes(&second) == table_bytes(&fresh));
    }

    /// A worker over its block takes none of its nine fixed-size tables from
    /// the allocator — the five history tables and the four a search lends —
    /// where the same worker on the heap takes one block for each. What both
    /// still allocate are the vectors inside the tables (the stack cells' PVs,
    /// the finny table's feature lists), whose lengths are run-time values.
    ///
    /// Both bundles are built on this thread alone, so the test counts this
    /// thread's blocks: the process-wide tally also holds whatever the other
    /// tests of the binary allocate meanwhile when they run as threads of one
    /// process.
    #[cfg(all(feature = "verbose1", not(miri)))]
    #[test]
    fn a_worker_over_its_block_allocates_none_of_its_tables() {
        let _lock = crate::worker_block::claim_lock();
        let shared = SharedHistories::new(1);
        yorkie_storage::take_thread_alloc_count();
        let mut on_heap = WorkerHistories::with_shared(shared.clone());
        // SAFETY: nothing has been lent out of this bundle.
        let heap_tables = unsafe { on_heap.lend_search_tables() };
        let heap_count = yorkie_storage::take_thread_alloc_count();
        let mut in_block = WorkerHistories::for_worker(0, shared.clone());
        assert!(in_block.block().is_some(), "block 0 is free");
        in_block.fill_if_pending();
        // SAFETY: nothing has been lent out of this bundle.
        let block_tables = unsafe { in_block.lend_search_tables() };
        let block_count = yorkie_storage::take_thread_alloc_count();
        eprintln!("allocations per worker: heap {heap_count}, block {block_count}");
        assert_eq!(heap_count - block_count, 9);
        drop((heap_tables, block_tables));
    }

    // ---- fixtures for the update-function scenarios -----------------------

    /// A two-king board plus a black pawn on 5e, black to move — a simple,
    /// fully-determined position for the quiet/correction scenarios.
    fn simple_pos() -> Position {
        parse_sfen("4k4/9/9/9/4P4/9/9/9/4K4 b - 1").unwrap()
    }

    /// A minimal stack with `base` sentinel cells before the working cell, all
    /// defaulted. Returns the vector; index `base` is the "current" cell.
    fn fresh_stack(len: usize) -> Vec<SearchStackCell> {
        vec![SearchStackCell::default(); len]
    }

    // ---- update_continuation_histories ------------------------------------

    #[cfg_attr(miri, ignore)]
    #[test]
    fn continuation_histories_writes_expected_cells() {
        // A stack where (ss-1)..(ss-6) all have distinct ok currentMoves and
        // distinct continuation planes, current cell NOT in check. Verify each
        // weighted plane receives its share with the near-ply constant only on
        // i==1, the plane five plies back none. Every entry starts negative, so
        // every update takes the first multiplier.
        let mut hist = WorkerHistories::new();
        let ss = 7usize;
        let mut stack = fresh_stack(ss + 1);

        let pawn = Piece::new(PieceKind::Pawn, Color::Black);
        let dummy = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), pawn);
        // Give each of the six previous plies an ok move and a unique plane.
        for i in 1..=6 {
            stack[ss - i].current_move = Some(dummy);
            stack[ss - i].cont_hist = ContPlane::new(i); // distinct planes 1..=6
        }
        stack[ss].in_check = false;

        let pc = Piece::new(PieceKind::Silver, Color::Black);
        let to = Square::new(3, 3).unwrap();
        let bonus = 1000;

        // Pre-values are all the -586 continuation init.
        let pre: Vec<i32> = (1..=6)
            .map(|i| hist.continuation.get_at(ContPlane::new(i), pc, to))
            .collect();

        update_continuation_histories(&mut hist, &stack, ss, pc, to, bonus);

        assert!(pre.iter().all(|&v| v <= 0));
        for (idx, i) in (1..=6).enumerate() {
            let expected = match conthist_bonuses().iter().find(|(d, _)| *d == i) {
                Some(&(_, weight)) => {
                    let write = (bonus * weight * conthist_multipliers()[0] / 65536)
                        + params::CONT_NEAR_PLY.get() * (i < 2) as i32;
                    apply_gravity(pre[idx] as i16, write, CONTINUATION_HISTORY_D) as i32
                }
                None => pre[idx],
            };
            assert_eq!(
                hist.continuation.get_at(ContPlane::new(i), pc, to),
                expected,
                "continuation plane {i} mismatch",
            );
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn each_positive_plane_raises_the_multiplier_of_the_planes_from_it_on() {
        let mut hist = WorkerHistories::new();
        let ss = 7usize;
        let mut stack = fresh_stack(ss + 1);
        let pawn = Piece::new(PieceKind::Pawn, Color::Black);
        let dummy = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), pawn);
        for i in 1..=6 {
            stack[ss - i].current_move = Some(dummy);
            stack[ss - i].cont_hist = ContPlane::new(i);
        }
        let pc = Piece::new(PieceKind::Silver, Color::Black);
        let to = Square::new(3, 3).unwrap();
        // Planes 2 and 4 hold a positive entry, the rest the negative init.
        for i in [2, 4] {
            hist.continuation.update_at(ContPlane::new(i), pc, to, 5000);
        }
        let pre: Vec<i32> = (1..=6)
            .map(|i| hist.continuation.get_at(ContPlane::new(i), pc, to))
            .collect();
        let bonus = 1000;
        update_continuation_histories(&mut hist, &stack, ss, pc, to, bonus);

        // How many planes held a positive entry, counting up to each one.
        for (i, positive) in [(1, 0), (2, 1), (3, 1), (4, 2), (6, 2)] {
            let &(_, weight) = conthist_bonuses()
                .iter()
                .find(|(d, _)| *d == i)
                .expect("a weighted plane");
            let write = (bonus * weight * conthist_multipliers()[positive] / 65536)
                + params::CONT_NEAR_PLY.get() * (i < 2) as i32;
            let expected = apply_gravity(pre[i - 1] as i16, write, CONTINUATION_HISTORY_D) as i32;
            assert_eq!(
                hist.continuation.get_at(ContPlane::new(i), pc, to),
                expected,
                "continuation plane {i} mismatch",
            );
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn continuation_histories_skips_deep_plies_when_in_check() {
        // With the current cell in check, only i <= 2 are updated.
        let mut hist = WorkerHistories::new();
        let ss = 7usize;
        let mut stack = fresh_stack(ss + 1);
        let pawn = Piece::new(PieceKind::Pawn, Color::Black);
        let dummy = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), pawn);
        for i in 1..=6 {
            stack[ss - i].current_move = Some(dummy);
            stack[ss - i].cont_hist = ContPlane::new(i);
        }
        stack[ss].in_check = true;

        let pc = Piece::new(PieceKind::Silver, Color::Black);
        let to = Square::new(3, 3).unwrap();
        update_continuation_histories(&mut hist, &stack, ss, pc, to, 1000);

        // Planes 1,2 changed; 3..6 remain at the -586 init.
        assert_ne!(
            hist.continuation.get_at(ContPlane::new(1), pc, to),
            continuation_init() as i32
        );
        assert_ne!(
            hist.continuation.get_at(ContPlane::new(2), pc, to),
            continuation_init() as i32
        );
        for i in 3..=6 {
            assert_eq!(
                hist.continuation.get_at(ContPlane::new(i), pc, to),
                continuation_init() as i32,
                "plane {i} must be untouched in check",
            );
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn continuation_histories_skips_null_prev_moves() {
        // A ply whose currentMove is not ok is skipped.
        let mut hist = WorkerHistories::new();
        let ss = 7usize;
        let mut stack = fresh_stack(ss + 1);
        // Only (ss-1) has an ok move; the rest keep `None`.
        let pawn = Piece::new(PieceKind::Pawn, Color::Black);
        stack[ss - 1].current_move = Some(Move::make(
            Square::new(4, 4).unwrap(),
            Square::new(4, 3).unwrap(),
            pawn,
        ));
        stack[ss - 1].cont_hist = ContPlane::new(1);

        let pc = Piece::new(PieceKind::Silver, Color::Black);
        let to = Square::new(3, 3).unwrap();
        update_continuation_histories(&mut hist, &stack, ss, pc, to, 1000);

        assert_ne!(
            hist.continuation.get_at(ContPlane::new(1), pc, to),
            continuation_init() as i32
        );
        // Plane 0 (the sentinel the other cells point at) is untouched.
        assert_eq!(
            hist.continuation.get_at(ContPlane::SENTINEL, pc, to),
            continuation_init() as i32
        );
    }

    // ---- update_quiet_histories -------------------------------------------

    #[cfg_attr(miri, ignore)]
    #[test]
    fn quiet_histories_hand_computed() {
        let mut hist = WorkerHistories::new();
        let pos = simple_pos();
        let ss = 7usize;
        let mut stack = fresh_stack(ss + 1);
        stack[ss].ply = 2; // < LOW_PLY_HISTORY_SIZE, so lowPlyHistory updates.
        // Give (ss-1) an ok move + plane so a continuation write lands.
        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        stack[ss - 1].current_move = Some(Move::make(
            Square::new(0, 6).unwrap(),
            Square::new(0, 5).unwrap(),
            bp,
        ));
        stack[ss - 1].cont_hist = ContPlane::new(3);

        // The quiet move under test: black pawn 5e->5d (quiet, no capture).
        let mv = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), bp);
        let bonus = 800;

        let us = pos.side_to_move();
        let pk = pos.pawn_key();
        let moved = mv.moved_piece_after();
        let to = mv.to_sq();

        let main_pre = hist.main.get(us, mv) as i16;
        let low_pre = hist.low_ply.get(2, mv) as i16;
        let pawn_pre = hist.shared.pawn_get(pk, moved, to) as i16;
        let cont_pre = hist.continuation.get_at(ContPlane::new(3), moved, to) as i16;

        update_quiet_histories(&mut hist, &pos, &stack, ss, mv, bonus);

        assert_eq!(
            hist.main.get(us, mv),
            apply_gravity(main_pre, bonus, MAIN_HISTORY_D) as i32,
        );
        assert_eq!(
            hist.low_ply.get(2, mv),
            apply_gravity(low_pre, bonus * 712 / 1024, MAIN_HISTORY_D) as i32,
        );
        // continuation write uses bonus*750/1024 at plane 3, at the first
        // plane's weight and the multiplier of no positive entry, plus the
        // near-ply constant since i==1.
        let cont_write = (bonus * 750 / 1024 * conthist_bonuses()[0].1 * conthist_multipliers()[0]
            / 65536)
            + params::CONT_NEAR_PLY.get();
        assert_eq!(
            hist.continuation.get_at(ContPlane::new(3), moved, to),
            apply_gravity(cont_pre, cont_write, CONTINUATION_HISTORY_D) as i32,
        );
        // pawn write: bonus>0 ⇒ *1104/1024.
        assert_eq!(
            hist.shared.pawn_get(pk, moved, to),
            apply_gravity(pawn_pre, bonus * 1104 / 1024, PAWN_HISTORY_D) as i32,
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn quiet_histories_negative_bonus_uses_459_pawn_scale() {
        let mut hist = WorkerHistories::new();
        let pos = simple_pos();
        let ss = 7usize;
        let stack = fresh_stack(ss + 1);
        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        let mv = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), bp);
        let bonus = -800;
        let pk = pos.pawn_key();
        let moved = mv.moved_piece_after();
        let to = mv.to_sq();
        let pawn_pre = hist.shared.pawn_get(pk, moved, to) as i16;
        update_quiet_histories(&mut hist, &pos, &stack, ss, mv, bonus);
        assert_eq!(
            hist.shared.pawn_get(pk, moved, to),
            apply_gravity(pawn_pre, bonus * 459 / 1024, PAWN_HISTORY_D) as i32,
        );
    }

    // ---- update_all_stats -------------------------------------------------

    #[cfg_attr(miri, ignore)]
    #[test]
    fn all_stats_capture_best_updates_capture_history() {
        // Black rook on 5e captures a white pawn on 5d. bestMove is a capture,
        // so the capture branch runs: captureHistory[rook][5d][pawn] gets the
        // +bonus*1427/1024 bump; no quiet updates.
        let pos = parse_sfen("4k4/9/9/4p4/4R4/9/9/9/4K4 b - 1").unwrap();
        let mut hist = WorkerHistories::new();
        let ss = 8usize;
        let stack = fresh_stack(ss + 1);

        let rook = Piece::new(PieceKind::Rook, Color::Black);
        let from = Square::new(4, 4).unwrap();
        let to = Square::new(4, 3).unwrap();
        let best = Move::make(from, to, rook);
        let captured = pos.board().get(to).unwrap();
        assert_eq!(captured.kind, PieceKind::Pawn);

        let depth = 6;
        // bestMove != ttMove here (ttMove is none), so the +364 term is 0.
        let bonus = (133 * depth - 81).min(1487) + stack[ss - 1].stat_score / 28;
        let pre = hist.capture.get(rook, to, captured) as i16;

        update_all_stats(
            &mut hist,
            &pos,
            &stack,
            ss,
            best,
            None,
            &[],
            &[],
            depth,
            None,
            false,
        );

        assert_eq!(
            hist.capture.get(rook, to, captured),
            apply_gravity(pre, bonus * 1427 / 1024, CAPTURE_HISTORY_D) as i32,
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn all_stats_quiet_best_bumps_best_and_decays_others() {
        // bestMove is a quiet pawn push; one other quiet was searched. The best
        // gets +bonus*899/1024; the other gets the decayed negated malus.
        let pos = simple_pos();
        let mut hist = WorkerHistories::new();
        let ss = 8usize;
        let stack = fresh_stack(ss + 1);

        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        let best = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), bp);
        // Another quiet: black king step 5i->4i.
        let bk = Piece::new(PieceKind::King, Color::Black);
        let other = Move::make(Square::new(4, 8).unwrap(), Square::new(3, 8).unwrap(), bk);

        let depth = 5;
        let tt_move = best; // bestMove == ttMove ⇒ +364 in the bonus.
        let bonus = (133 * depth - 81).min(1487) + 364 + stack[ss - 1].stat_score / 28;
        // One other move was searched, so the bonus grows by a 256th.
        let bonus = bonus + bonus / 256;
        let malus = (968 * depth - 235).min(2244);

        let us = pos.side_to_move();
        let best_main_pre = hist.main.get(us, best) as i16;
        let other_main_pre = hist.main.get(us, other) as i16;

        update_all_stats(
            &mut hist,
            &pos,
            &stack,
            ss,
            best,
            None,
            &[Some(other)],
            &[],
            depth,
            Some(tt_move),
            false,
        );

        // Best move mainHistory: +bonus*899/1024.
        assert_eq!(
            hist.main.get(us, best),
            apply_gravity(best_main_pre, bonus * 899 / 1024, MAIN_HISTORY_D) as i32,
        );
        // The single non-best quiet: actualMalus starts malus*1159/1024, then
        // is decayed *921/1024 once, applied negated.
        let actual_malus = (malus * 1159 / 1024) * 921 / 1024;
        assert_eq!(
            hist.main.get(us, other),
            apply_gravity(other_main_pre, -actual_malus, MAIN_HISTORY_D) as i32,
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn the_best_moves_bonus_grows_with_the_moves_searched_rounded_down() {
        let pos = simple_pos();
        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        let best = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), bp);
        let bk = Piece::new(PieceKind::King, Color::Black);
        let other = Move::make(Square::new(4, 8).unwrap(), Square::new(3, 8).unwrap(), bk);
        let depth = 5;
        let us = pos.side_to_move();
        // A parent statistics score of 0 leaves the bonus positive; one of
        // -60000 makes it -1558, whose growth over two moves, -12.17, rounds
        // down to -13 rather than toward zero.
        for (parent_stat, expected_bonus) in [(0, 584 + 584 * 2 / 256), (-60000, -1558 - 13)] {
            let mut stack = fresh_stack(9);
            stack[7].stat_score = parent_stat;
            let bonus = (133 * depth - 81).min(1487) + parent_stat / 28;
            assert_eq!(bonus, if parent_stat == 0 { 584 } else { -1558 });
            let mut hist = WorkerHistories::new();
            let pre = hist.main.get(us, best) as i16;
            update_all_stats(
                &mut hist,
                &pos,
                &stack,
                8,
                best,
                None,
                &[Some(other)],
                &[Some(other)],
                depth,
                None,
                false,
            );
            assert_eq!(
                hist.main.get(us, best),
                apply_gravity(pre, expected_bonus * 899 / 1024, MAIN_HISTORY_D) as i32,
                "parent statistics score {parent_stat}",
            );
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn all_stats_non_best_capture_gets_malus() {
        // A non-best capture in capturesSearched gets captureHistory
        // -malus*1489/1024. Best is a quiet so the quiet branch runs for it.
        let pos = parse_sfen("4k4/9/9/4p4/3RR4/9/9/9/4K4 b - 1").unwrap();
        let mut hist = WorkerHistories::new();
        let ss = 8usize;
        let stack = fresh_stack(ss + 1);

        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        // Best: a quiet king move so the quiet branch runs.
        let bk = Piece::new(PieceKind::King, Color::Black);
        let best = Move::make(Square::new(4, 8).unwrap(), Square::new(3, 8).unwrap(), bk);
        let _ = bp;

        // A non-best capture: rook 5e->5d takes the white pawn.
        let rook = Piece::new(PieceKind::Rook, Color::Black);
        let cto = Square::new(4, 3).unwrap();
        let cap = Move::make(Square::new(4, 4).unwrap(), cto, rook);
        let captured = pos.board().get(cto).unwrap();

        let depth = 4;
        let malus = (968 * depth - 235).min(2244);
        let pre = hist.capture.get(rook, cto, captured) as i16;

        update_all_stats(
            &mut hist,
            &pos,
            &stack,
            ss,
            best,
            None,
            &[],
            &[Some(cap)],
            depth,
            None,
            false,
        );

        assert_eq!(
            hist.capture.get(rook, cto, captured),
            apply_gravity(pre, -malus * 1489 / 1024, CAPTURE_HISTORY_D) as i32,
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn all_stats_refutation_penalty_hits_prev_ply_continuation() {
        // prevSq real, (ss-1).moveCount == 1 + ttHit, !priorCapture ⇒ the
        // previous ply's continuation plane is penalised at [piece_on(prevSq)]
        // [prevSq] with -malus*713/1024.
        let pos = simple_pos();
        let mut hist = WorkerHistories::new();
        let ss = 8usize;
        let mut stack = fresh_stack(ss + 1);

        // prevSq = 5e, occupied by the black pawn.
        let prev_sq = Square::new(4, 4).unwrap();
        let prev_piece = pos.board().get(prev_sq).unwrap();

        // (ss-1) is the refuted ply: moveCount 1, ttHit false ⇒ 1 == 1+0.
        stack[ss - 1].move_count = 1;
        stack[ss - 1].tt_hit = false;
        // update_continuation_histories(ss-1, ...) reads (ss-1).in_check and
        // (ss-1-i).currentMove/cont_hist. Give (ss-2) an ok move + plane.
        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        stack[ss - 2].current_move = Some(Move::make(
            Square::new(0, 6).unwrap(),
            Square::new(0, 5).unwrap(),
            bp,
        ));
        stack[ss - 2].cont_hist = ContPlane::new(5);

        // Best is a quiet so the quiet branch runs; depth for malus.
        let bk = Piece::new(PieceKind::King, Color::Black);
        let best = Move::make(Square::new(4, 8).unwrap(), Square::new(3, 8).unwrap(), bk);
        let depth = 4;
        let malus = (968 * depth - 235).min(2244);

        // (ss-1) continuation write: pc=prev_piece, to=prev_sq, plane from
        // (ss-2).cont_hist (=5), at the first plane's weight and multiplier,
        // plus the near-ply constant.
        let pre = hist
            .continuation
            .get_at(ContPlane::new(5), prev_piece, prev_sq) as i16;

        update_all_stats(
            &mut hist,
            &pos,
            &stack,
            ss,
            best,
            Some(prev_sq),
            &[],
            &[],
            depth,
            None,
            false,
        );

        let write = (-malus * 713 / 1024 * conthist_bonuses()[0].1 * conthist_multipliers()[0]
            / 65536)
            + params::CONT_NEAR_PLY.get();
        assert_eq!(
            hist.continuation
                .get_at(ContPlane::new(5), prev_piece, prev_sq),
            apply_gravity(pre, write, CONTINUATION_HISTORY_D) as i32,
        );
    }

    // ---- update_correction_history ----------------------------------------

    #[cfg_attr(miri, ignore)]
    #[test]
    fn correction_history_hand_computed() {
        // A position with a black pawn already on 5d, so that (ss-1)'s move
        // landing there has `piece_on(to) == Some` (the continuation-correction
        // reads it). Parsed via SFEN so the partial keys are consistent.
        let pos2 = parse_sfen("4k4/9/9/4P4/9/9/9/9/4K4 b - 1").unwrap();
        let mut hist = WorkerHistories::new();
        let ss = 7usize;
        let mut stack = fresh_stack(ss + 1);

        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        let to = Square::new(4, 3).unwrap(); // 5d
        assert_eq!(
            pos2.board().get(to),
            Some(bp),
            "fixture places a pawn on 5d"
        );
        stack[ss - 1].current_move = Some(Move::make(Square::new(4, 4).unwrap(), to, bp));
        stack[ss - 2].cont_corr = ContinuationCorrectionHistory::plane_index(bp, to);
        stack[ss - 4].cont_corr = ContinuationCorrectionHistory::plane_index(bp, to);
        let six_plane = ContinuationCorrectionHistory::plane_index(
            Piece::new(PieceKind::Silver, Color::White),
            to,
        );
        stack[ss - 6].cont_corr = six_plane;

        let us = pos2.side_to_move();
        let bonus = 200;
        let six_pre = hist.continuation_correction.get_at(six_plane, bp, to) as i16;

        let pawn_pre = hist
            .shared
            .correction_get(pos2.pawn_key(), us, CorrChannel::Pawn) as i16;
        let minor_pre =
            hist.shared
                .correction_get(pos2.minor_piece_key(), us, CorrChannel::Minor) as i16;
        let wnp_pre = hist.shared.correction_get(
            pos2.non_pawn_key(Color::White),
            us,
            CorrChannel::NonPawnWhite,
        ) as i16;
        let bnp_pre = hist.shared.correction_get(
            pos2.non_pawn_key(Color::Black),
            us,
            CorrChannel::NonPawnBlack,
        ) as i16;
        let plane = ContinuationCorrectionHistory::plane_index(bp, to);
        let cc_pre = hist.continuation_correction.get_at(plane, bp, to) as i16;

        update_correction_history(&mut hist, &pos2, &stack, ss, bonus);

        assert_eq!(
            hist.shared
                .correction_get(pos2.pawn_key(), us, CorrChannel::Pawn),
            apply_gravity(pawn_pre, bonus, CORRECTION_HISTORY_D) as i32,
        );
        assert_eq!(
            hist.shared
                .correction_get(pos2.minor_piece_key(), us, CorrChannel::Minor),
            apply_gravity(minor_pre, bonus * 150 / 128, CORRECTION_HISTORY_D) as i32,
        );
        assert_eq!(
            hist.shared.correction_get(
                pos2.non_pawn_key(Color::White),
                us,
                CorrChannel::NonPawnWhite
            ),
            apply_gravity(wnp_pre, bonus * 186 / 128, CORRECTION_HISTORY_D) as i32,
        );
        assert_eq!(
            hist.shared.correction_get(
                pos2.non_pawn_key(Color::Black),
                us,
                CorrChannel::NonPawnBlack
            ),
            apply_gravity(bnp_pre, bonus * 186 / 128, CORRECTION_HISTORY_D) as i32,
        );
        // The two continuation-correction planes are the same plane here, so the
        // 130/128 write then the 70/128 write compose.
        let after_130 = apply_gravity(cc_pre, bonus * 130 / 128, CORRECTION_HISTORY_D);
        let after_70 = apply_gravity(after_130, bonus * 70 / 128, CORRECTION_HISTORY_D);
        assert_eq!(
            hist.continuation_correction.get_at(plane, bp, to),
            after_70 as i32,
        );
        // The plane six plies back takes its own share.
        assert_eq!(
            hist.continuation_correction.get_at(six_plane, bp, to),
            apply_gravity(six_pre, bonus * 35 / 128, CORRECTION_HISTORY_D) as i32,
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn correction_history_skips_continuation_when_prev_move_not_ok() {
        // With (ss-1).currentMove not ok, only the four channel writes fire.
        let pos = simple_pos();
        let mut hist = WorkerHistories::new();
        let ss = 7usize;
        let stack = fresh_stack(ss + 1);
        let us = pos.side_to_move();
        let bonus = 128;
        let pawn_pre = hist
            .shared
            .correction_get(pos.pawn_key(), us, CorrChannel::Pawn) as i16;

        update_correction_history(&mut hist, &pos, &stack, ss, bonus);

        assert_eq!(
            hist.shared
                .correction_get(pos.pawn_key(), us, CorrChannel::Pawn),
            apply_gravity(pawn_pre, bonus, CORRECTION_HISTORY_D) as i32,
        );
        // The sentinel continuation-correction plane is untouched (fill 6).
        let sentinel = CorrPlane::SENTINEL;
        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        assert_eq!(
            hist.continuation_correction
                .get_at(sentinel, bp, Square::new(4, 3).unwrap()),
            continuation_correction_init() as i32,
        );
    }
}
