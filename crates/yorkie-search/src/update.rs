//! History-table **update** machinery — a port of the reference
//! `update_all_stats`, `update_quiet_histories`,
//! `update_continuation_histories` and `update_correction_history`.
//!
//! The updates are methods of the search: they read its stack of
//! [`SearchStackCell`]s and write its [`Histories`] bundle, both fields of the
//! search, with the reference's `(ss-N)->continuationHistory` pointers
//! modelled as flat indices into the continuation tables.

use yorkie_eval::NetworkParams;
use yorkie_state::{Color, Move, Piece, Position, Square, Threats};
use yorkie_storage::{VALUE_NONE, Value};

use crate::history::{
    ButterflyHistory, CapturePieceToHistory, ContPlane, ContinuationCorrectionHistory,
    ContinuationHistory, CorrChannel, CorrPlane, LowPly, LowPlyHistory, PieceSquare,
    SharedHistories, Spaced, TtMoveHistory,
};
use crate::params;
use crate::qsearch::{PLY_RANGE, PickerStack, Ply, QSearch};
pub use crate::worker_block::WorkerHistories;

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
/// ([`SharedHistories::build`]); the tests below assert the bundle exposes it.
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
///
/// The tables are inline, and a bundle is never built as a value: it exists
/// only at the start of a worker's block of static storage, written there in
/// place by the worker's own thread ([`WorkerHistories::fill_if_pending`]) and
/// reached through the [`WorkerHistories`] that holds the block, or as the
/// first field of the search that runs over it. Its alignment is the
/// large-page size, which is what makes it that first field whatever else
/// the search holds, so a table's address is the search's own plus a constant.
#[repr(C, align(2097152))]
pub struct Histories {
    /// `captureHistory[pc][to][captured type]` (init `-731` by default).
    pub capture: CapturePieceToHistory,
    /// `lowPlyHistory[ply][move.raw16]`. The reference re-fills this per `go`
    /// (to [`LOW_PLY_HISTORY_FILL`](crate::history::LOW_PLY_HISTORY_FILL));
    /// `clear()` itself leaves it, so a new bundle zeroes it and the per-`go`
    /// fill happens at the root.
    pub low_ply: LowPlyHistory,
    /// `mainHistory[us][move.raw16]` (init `0`).
    pub main: ButterflyHistory,
    /// `continuationCorrectionHistory[pc][to]` planes (init `5`).
    pub continuation_correction: ContinuationCorrectionHistory,
    /// `continuationHistory[in_check][capture][pc][to]` planes (init `-553` by default).
    pub continuation: ContinuationHistory,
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
    /// The threat maps of the position each ply stands on, computed the
    /// first time the node asks for them ([`Self::threats`]). Not a history
    /// table: they ride in this bundle because the picker's stages, methods of
    /// the bundle, read them beside the tables, and the search reads them
    /// from the same node's moves.
    threats: [ThreatSlot; PLY_RANGE],
    /// The [`MovePicker`](crate::movepick::MovePicker) buffers, two per ply
    /// ([`PickerStack`]). Not a history table either: they ride in this bundle
    /// because the picker's stages are methods of it, which fill a buffer with
    /// moves and score them against the tables beside it, and name both as
    /// fields of the bundle at the use. A live picker holds the
    /// [`PickerSlot`](crate::movepick::PickerSlot) of its buffer, so a buffer
    /// is the bundle's own address — the search's — plus a constant and an
    /// offset the slot's types keep in range.
    ///
    /// What a buffer holds between two pickers is never read: the stage that
    /// first writes a buffer empties it first.
    pub(crate) pickers: Spaced<PickerStack>,
}

/// The [`Threats`] of one ply's position, with the board key they were
/// computed for.
#[derive(Clone, Copy)]
struct ThreatSlot {
    board_key: u64,
    threats: Threats,
}

impl ThreatSlot {
    /// The empty board with Black to move, whose board key is zero: nothing on
    /// it is attacked.
    const EMPTY_BOARD: ThreatSlot = ThreatSlot {
        board_key: 0,
        threats: Threats::EMPTY,
    };
}

// Each table starts on its own 64 KiB boundary, in the order declared.
const _: () = assert!(core::mem::offset_of!(Histories, capture) == 0);
const _: () = assert!(
    core::mem::offset_of!(Histories, continuation).is_multiple_of(crate::history::TABLE_SPACING)
);
const _: () = assert!(align_of::<Histories>() == yorkie_storage::LARGE_PAGE_ALIGN);

impl Histories {
    /// Write a fresh bundle — every per-worker table at the reference
    /// `clear()` init, attached to `shared` — over whatever `at` holds,
    /// without reading or dropping it.
    ///
    /// The small fields are written first, through the raw pointer, so no
    /// reference to the bundle exists while one of them is not yet a valid
    /// value; the tables are integer arrays, valid whatever bytes they hold,
    /// and are filled after.
    ///
    /// `lowPlyHistory` is zeroed: the block may hold its last owner's values.
    ///
    /// # Safety
    ///
    /// `at` must be valid for writes of one `Histories` and aligned for it,
    /// and nothing else may read or write that memory while this runs.
    pub(crate) unsafe fn write_new(at: *mut Self, shared: SharedHistories) {
        // SAFETY: the caller hands over `at` as writable, aligned, unshared
        // storage; each small field is written once through the raw pointer,
        // after which every field holds a valid value (the tables are plain
        // integers), so the reference below is to a valid bundle.
        unsafe {
            (&raw mut (*at).tt_move).write(TtMoveHistory::with_value(
                params::TT_MOVE_HISTORY_INIT.get() as i16,
            ));
            (&raw mut (*at).shared).write(shared);
            crate::worker_block::write_picker_stack(&raw mut (*at).pickers.0);
            // Room for a game of a thousand plies before the root. The plain
            // walk's window never reads the index, so it gets none.
            #[cfg(repetition_index)]
            (&raw mut (*at).history_index).write(
                if crate::config::REPETITION_LOOK_BACK as u32 == yorkie_state::REPETITION_WINDOW {
                    yorkie_state::HistoryIndex::default()
                } else {
                    yorkie_state::HistoryIndex::with_capacity(1024)
                },
            );
            let bundle = &mut *at;
            bundle.main.fill(main_history_init());
            bundle.capture.fill(capture_history_init());
            bundle.continuation.fill(continuation_init());
            bundle
                .continuation_correction
                .fill(continuation_correction_init());
            bundle.low_ply.fill(0);
            bundle.threats.fill(ThreatSlot::EMPTY_BOARD);
        }
    }

    /// The threat maps of `pos`, the position the node at `ply` stands on.
    ///
    /// A slot is keyed by the board key it was computed for, so a ply that has
    /// moved on to another position recomputes them, and every ask on the same
    /// node after the first is a read. The board key is the board and the side
    /// to move, which is all the maps depend on.
    #[inline(always)]
    pub(crate) fn threats(&mut self, ply: Ply, pos: &Position) -> &Threats {
        let i = ply.index();
        if self.threats[i].board_key != pos.board_key() {
            self.threats[i] = ThreatSlot {
                board_key: pos.board_key(),
                threats: Threats::of(pos),
            };
        }
        &self.threats[i].threats
    }

    /// Swap in a different node's shared tables, leaving the per-worker tables
    /// untouched.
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

/// Weights for [`QSearch::update_continuation_histories`]: each entry pairs a distance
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

/// The history updates are methods of the search: each reads the search stack
/// and writes the history tables, both fields of the search, named at the use.
/// A node is given as its `Ply`, and a stack cell the walk reads is that
/// ply's cell less a distance of at most six (seven for the parent's walk), so
/// every index lies inside the stack by the ply's type.
impl<N: NetworkParams> QSearch<N> {
    /// `update_continuation_histories(ss, pc, to, bonus)`: fold `bonus` into
    /// the continuation planes of the previous plies formed with the current
    /// `(pc, to)`.
    ///
    /// `ss` is `node`'s cell less `BACK`: `0` for the node's own walk, `1` for
    /// the walk from its parent's cell. Every distance a weight names is at
    /// most six, and the stack holds seven sentinel cells below the root's,
    /// so each cell the walk reads is in the stack.
    pub(crate) fn update_continuation_histories<const BACK: usize>(
        &mut self,
        node: Ply,
        pc: Piece,
        to: Square,
        bonus: i32,
    ) {
        const { assert!(BACK <= 1) };
        let ss = node.cell() - BACK;
        let in_check = self.stack[ss].in_check;
        // The entry's place in a plane, the same in every plane updated.
        let ps = PieceSquare::new(pc, to);
        let mut positive = 0;
        for &(i, weight) in conthist_bonuses() {
            // Only update the first 2 continuation histories if we are in check.
            if in_check && i > 2 {
                break;
            }
            if self.stack[ss - i].current_move.is_some_and(Move::is_ok) {
                let plane = self.stack[ss - i].cont_hist;
                positive += usize::from(self.histories.continuation.get_at_ps(plane, ps) > 0);
                // In `i64`: the bonus times the weight and the multiplier leaves
                // `i32` under the registered ranges; the quotient fits it again.
                let scaled = i64::from(bonus)
                    * i64::from(weight)
                    * i64::from(conthist_multipliers()[positive])
                    / 65536;
                let value = scaled as i32 + params::CONT_NEAR_PLY.get() * (i < 2) as i32;
                self.histories.continuation.update_at_ps(plane, ps, value);
            }
        }
    }

    /// `update_quiet_histories(pos, ss, w, move, bonus)`: the reference's
    /// quiet-move heuristic bump, at `node`.
    pub(crate) fn update_quiet_histories(
        &mut self,
        pos: &Position,
        node: Ply,
        m: Move,
        bonus: i32,
    ) {
        let us = pos.side_to_move();
        self.histories.main.update(us, m, bonus);

        if let Some(row) = LowPly::new(self.stack[node.cell()].ply) {
            self.histories
                .low_ply
                .update_at(row, m, bonus * params::LOW_PLY_BONUS.get() / 1024);
        }

        // `pos.moved_piece(move)` is `moved_piece_after` in this engine.
        let moved = m.moved_piece_after();
        self.update_continuation_histories::<0>(
            node,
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
        self.histories
            .shared
            .pawn_update(pos.pawn_key(), moved, m.to_sq(), pawn_bonus);
    }

    /// `update_all_stats(...)`: the post-search history-statistics update run
    /// when a best move is found at `node`.
    ///
    /// The refutation penalty walks from the parent's cell. `prior_capture` is
    /// a caller argument because this module does not model the Position's
    /// captured-piece stack. The two searched lists are the node's own, on the
    /// caller's stack frame.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn update_all_stats(
        &mut self,
        pos: &Position,
        node: Ply,
        best_move: Move,
        prev_sq: Option<Square>,
        quiets_searched: &[Option<Move>],
        captures_searched: &[Option<Move>],
        depth: i32,
        tt_move: Option<Move>,
        prior_capture: bool,
    ) {
        let moved_piece = best_move.moved_piece_after();
        let prev = node.cell() - 1;
        let threats = self.histories.threats(node, pos).all();

        let mut bonus = (params::STAT_BONUS_DEPTH.get() * depth + params::STAT_BONUS_OFFSET.get())
            .min(params::STAT_BONUS_MAX.get())
            + params::STAT_BONUS_TT_MOVE.get() * (Some(best_move) == tt_move) as i32
            + params::STAT_BONUS_PARENT.get() * self.stack[prev].stat_score / 1024;
        let malus = (params::STAT_MALUS_DEPTH.get() * depth + params::STAT_MALUS_OFFSET.get())
            .min(params::STAT_MALUS_MAX.get());
        // The bonus grows with the moves searched besides the best one,
        // `stat_bonus_searched` 65536ths of it per move. The reference
        // multiplies a negative bonus as an unsigned 64-bit number and
        // truncates the quotient back to 32 bits, which rounds it toward
        // negative infinity: the floor division here is that quotient.
        let searched = (quiets_searched.len() + captures_searched.len()) as i64;
        bonus += (i64::from(bonus) * searched * i64::from(params::STAT_BONUS_SEARCHED.get()))
            .div_euclid(65536) as i32;

        if !is_capture(pos, best_move) {
            self.update_quiet_histories(
                pos,
                node,
                best_move,
                bonus * params::QUIET_BONUS_SCALE.get() / 1024,
            );

            // Decrease stats for all non-best quiet moves.
            let mut actual_malus = malus * params::QUIET_MALUS_SCALE.get() / 1024;
            for mv in quiets_searched.iter().flatten() {
                actual_malus = actual_malus * params::QUIET_MALUS_DECAY.get() / 1024;
                self.update_quiet_histories(pos, node, *mv, -actual_malus);
            }
        } else if let Some(captured) = pos.board().get(best_move.to_sq()) {
            // Increase stats for the best move when it was a capture. A
            // capture's destination is always occupied, so the `if let` never
            // falls through; it just keeps the site panic-free instead of an
            // `expect`.
            self.histories.capture.update(
                moved_piece,
                best_move.to_sq(),
                threats.test(best_move.to_sq()),
                captured,
                bonus * params::CAPTURE_BONUS_SCALE.get() / 1024,
            );
        }

        // Extra penalty for a quiet early move that was not a TT move in the
        // previous ply when it gets refuted.
        if let Some(prev_sq) = prev_sq
            && self.stack[prev].move_count == 1 + self.stack[prev].tt_hit as i32
            && !prior_capture
            && let Some(prev_piece) = pos.board().get(prev_sq)
        {
            self.update_continuation_histories::<1>(
                node,
                prev_piece,
                prev_sq,
                -malus * params::REFUTATION_PENALTY.get() / 1024,
            );
        }

        // Decrease stats for all non-best capture moves.
        for &mv in captures_searched.iter().flatten() {
            let moved = mv.moved_piece_after();
            if let Some(captured) = pos.board().get(mv.to_sq()) {
                self.histories.capture.update(
                    moved,
                    mv.to_sq(),
                    threats.test(mv.to_sq()),
                    captured,
                    -malus * params::CAPTURE_MALUS_SCALE.get() / 1024,
                );
            }
        }
    }

    /// `update_correction_history(pos, ss, w, bonus)`: fold `bonus` into the
    /// correction channels, at `node`.
    pub(crate) fn update_correction_history(&mut self, pos: &Position, node: Ply, bonus: i32) {
        self.histories
            .shared
            .correction_update(pos.pawn_key(), CorrChannel::Pawn, bonus);
        self.histories.shared.correction_update(
            pos.minor_piece_key(),
            CorrChannel::Minor,
            bonus * params::CORR_UPDATE_MINOR.get() / 128,
        );
        self.histories.shared.correction_update(
            pos.non_pawn_key(Color::White),
            CorrChannel::NonPawnWhite,
            bonus * params::CORR_UPDATE_NON_PAWN.get() / 128,
        );
        self.histories.shared.correction_update(
            pos.non_pawn_key(Color::Black),
            CorrChannel::NonPawnBlack,
            bonus * params::CORR_UPDATE_NON_PAWN.get() / 128,
        );

        // `(ss-1)`, `(ss-2)`, `(ss-4)` and `(ss-6)`.
        let ss = node.cell();
        if let Some(m) = self.stack[ss - 1].current_move
            && m.is_ok()
        {
            let to = m.to_sq();
            if let Some(pc) = pos.board().get(to) {
                self.histories.continuation_correction.update_at(
                    self.stack[ss - 2].cont_corr,
                    pc,
                    to,
                    bonus * params::CORR_UPDATE_CONT_2.get() / 128,
                );
                self.histories.continuation_correction.update_at(
                    self.stack[ss - 4].cont_corr,
                    pc,
                    to,
                    bonus * params::CORR_UPDATE_CONT_4.get() / 128,
                );
                self.histories.continuation_correction.update_at(
                    self.stack[ss - 6].cont_corr,
                    pc,
                    to,
                    bonus * params::CORR_UPDATE_CONT_6.get() / 128,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{
        CAPTURE_HISTORY_D, CONTINUATION_HISTORY_D, CORRECTION_HISTORY_D, LOW_PLY_HISTORY_SIZE,
        MAIN_HISTORY_D, PAWN_HISTORY_D, apply_gravity,
    };
    use yorkie_state::{Move, PieceKind, Square};

    use crate::text_str::parse_sfen;

    // ---- NUMA placement surface -------------------------------------------

    /// `miri, ignore`: the bundle fills ~56 MiB of tables, which miri walks
    /// one element at a time. Nothing here is a UB question — it is address
    /// arithmetic over one static region — so skipping it loses no coverage.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn the_backing_region_is_whole_pages_holding_every_private_table() {
        let h = crate::worker_block::turns::histories();
        let (addr, len) = h.backing_region();
        assert_ne!(addr, 0);
        assert_eq!(
            addr % yorkie_storage::LARGE_PAGE_ALIGN,
            0,
            "mbind needs a page-aligned base: {addr:#x}"
        );
        assert_eq!(
            len % yorkie_storage::LARGE_PAGE_ALIGN,
            0,
            "the length must be whole large pages: {len}"
        );
        // Every private table, `tt_move` included, lies inside it; `shared` is
        // not this worker's to place.
        let inside = |at: usize, bytes: usize| at >= addr && at + bytes <= addr + len;
        assert!(inside(
            std::ptr::from_ref(&h.main).addr(),
            size_of_val(&h.main)
        ));
        assert!(inside(
            std::ptr::from_ref(&h.low_ply).addr(),
            size_of_val(&h.low_ply)
        ));
        assert!(inside(
            std::ptr::from_ref(&h.capture).addr(),
            size_of_val(&h.capture)
        ));
        assert!(inside(
            std::ptr::from_ref(&h.continuation).addr(),
            size_of_val(&h.continuation)
        ));
        assert!(inside(
            std::ptr::from_ref(&h.continuation_correction).addr(),
            size_of_val(&h.continuation_correction)
        ));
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
        let hist = crate::worker_block::turns::histories();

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
        // captureHistory init -731 (occupied-victim and empty-victim slots).
        for attacked in [false, true] {
            assert_eq!(
                hist.capture.get(bs, to, attacked, bp),
                capture_history_init() as i32
            );
            assert_eq!(
                hist.capture.get_empty(bs, to, attacked),
                capture_history_init() as i32
            );
        }
        // pawnHistory init -1292, across distinct pawn-key planes.
        assert_eq!(hist.shared.pawn_get(0, bs, to), pawn_history_init() as i32);
        assert_eq!(
            hist.shared.pawn_get(0xFFFF, bs, to),
            pawn_history_init() as i32
        );
        // continuationHistory init -553, across distinct planes.
        assert_eq!(
            hist.continuation.get_at(ContPlane::SENTINEL, bs, to),
            continuation_init() as i32
        );
        let last_plane = ContinuationHistory::plane_index(true, true, bs, to);
        assert_eq!(
            hist.continuation.get_at(last_plane, bs, to),
            continuation_init() as i32
        );
        // correctionHistory init -5 across all four channels and both sides.
        for &side in &[0u64, 1] {
            for &ch in &[
                CorrChannel::Pawn,
                CorrChannel::Minor,
                CorrChannel::NonPawnWhite,
                CorrChannel::NonPawnBlack,
            ] {
                assert_eq!(hist.shared.correction_get(side, ch), -5);
                assert_eq!(hist.shared.correction_get(0x1_FFFE | side, ch), -5);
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
        // ttMoveHistory init -40.
        assert_eq!(hist.tt_move.get(), -40);
        assert_eq!(hist.tt_move.get(), params::TT_MOVE_HISTORY_INIT.get());
    }

    /// Whether every entry of `bytes`, read as `i16`s, is `value`.
    fn all_entries_are(bytes: &[u8], value: i16) -> bool {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .all(|&e| i16::from_ne_bytes(e) == value)
    }

    /// A new owner of a block finds every table at its init value, even after
    /// the last owner wrote every table of it — which is what a new game's
    /// bundle is.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_new_owner_of_a_block_finds_every_table_at_its_init_value() {
        for game in 0..2 {
            let mut hist = crate::worker_block::turns::histories();
            assert!(
                all_entries_are(hist.main.as_bytes(), main_history_init()),
                "game {game}: main"
            );
            assert!(
                all_entries_are(hist.low_ply.as_bytes(), 0),
                "game {game}: low ply"
            );
            assert!(
                all_entries_are(hist.capture.as_bytes(), capture_history_init()),
                "game {game}: capture"
            );
            assert!(
                all_entries_are(hist.continuation.as_bytes(), continuation_init()),
                "game {game}: continuation"
            );
            assert!(
                all_entries_are(
                    hist.continuation_correction.as_bytes(),
                    continuation_correction_init()
                ),
                "game {game}: continuation correction"
            );
            assert_eq!(hist.tt_move.get(), params::TT_MOVE_HISTORY_INIT.get());
            hist.main.fill(7);
            hist.low_ply.fill(9);
            hist.capture.fill(1);
            hist.continuation.fill(2);
            hist.continuation_correction.fill(3);
            hist.tt_move.update(500);
        }
    }

    // ---- fixtures for the update-function scenarios -----------------------

    /// A two-king board plus a black pawn on 5e, black to move — a simple,
    /// fully-determined position for the quiet/correction scenarios.
    fn simple_pos() -> Position {
        parse_sfen("4k4/9/9/9/4P4/9/9/9/4K4 b - 1").unwrap()
    }

    /// A fresh search over the all-zero network in worker 0's block, every
    /// stack cell at its default and every table at its `clear()` init —
    /// `lowPlyHistory` zero, as a new bundle leaves it.
    fn test_search() -> crate::WorkerSearch<yorkie_eval::PtrNetwork> {
        let mut q = crate::worker_block::turns::zero_search();
        q.histories.low_ply.fill(0);
        q
    }

    /// The node whose stack cell is `ss`: the root's cell is the first after
    /// the seven sentinels.
    fn node(ss: usize) -> Ply {
        Ply::new(ss as i32 - 7).expect("a cell a ply owns")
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
        let mut q = test_search();
        let ss = 7usize;

        let pawn = Piece::new(PieceKind::Pawn, Color::Black);
        let dummy = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), pawn);
        // Give each of the six previous plies an ok move and a unique plane.
        for i in 1..=6 {
            q.stack[ss - i].current_move = Some(dummy);
            q.stack[ss - i].cont_hist = ContPlane::new(i); // distinct planes 1..=6
        }
        q.stack[ss].in_check = false;

        let pc = Piece::new(PieceKind::Silver, Color::Black);
        let to = Square::new(3, 3).unwrap();
        let bonus = 1000;

        // Pre-values are all the -553 continuation init.
        let pre: Vec<i32> = (1..=6)
            .map(|i| q.histories.continuation.get_at(ContPlane::new(i), pc, to))
            .collect();

        q.update_continuation_histories::<0>(node(ss), pc, to, bonus);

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
                q.histories.continuation.get_at(ContPlane::new(i), pc, to),
                expected,
                "continuation plane {i} mismatch",
            );
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn each_positive_plane_raises_the_multiplier_of_the_planes_from_it_on() {
        let mut q = test_search();
        let ss = 7usize;
        let pawn = Piece::new(PieceKind::Pawn, Color::Black);
        let dummy = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), pawn);
        for i in 1..=6 {
            q.stack[ss - i].current_move = Some(dummy);
            q.stack[ss - i].cont_hist = ContPlane::new(i);
        }
        let pc = Piece::new(PieceKind::Silver, Color::Black);
        let to = Square::new(3, 3).unwrap();
        // Planes 2 and 4 hold a positive entry, the rest the negative init.
        for i in [2, 4] {
            q.histories
                .continuation
                .update_at(ContPlane::new(i), pc, to, 5000);
        }
        let pre: Vec<i32> = (1..=6)
            .map(|i| q.histories.continuation.get_at(ContPlane::new(i), pc, to))
            .collect();
        let bonus = 1000;
        q.update_continuation_histories::<0>(node(ss), pc, to, bonus);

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
                q.histories.continuation.get_at(ContPlane::new(i), pc, to),
                expected,
                "continuation plane {i} mismatch",
            );
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn continuation_histories_skips_deep_plies_when_in_check() {
        // With the current cell in check, only i <= 2 are updated.
        let mut q = test_search();
        let ss = 7usize;
        let pawn = Piece::new(PieceKind::Pawn, Color::Black);
        let dummy = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), pawn);
        for i in 1..=6 {
            q.stack[ss - i].current_move = Some(dummy);
            q.stack[ss - i].cont_hist = ContPlane::new(i);
        }
        q.stack[ss].in_check = true;

        let pc = Piece::new(PieceKind::Silver, Color::Black);
        let to = Square::new(3, 3).unwrap();
        q.update_continuation_histories::<0>(node(ss), pc, to, 1000);

        // Planes 1,2 changed; 3..6 remain at the -553 init.
        assert_ne!(
            q.histories.continuation.get_at(ContPlane::new(1), pc, to),
            continuation_init() as i32
        );
        assert_ne!(
            q.histories.continuation.get_at(ContPlane::new(2), pc, to),
            continuation_init() as i32
        );
        for i in 3..=6 {
            assert_eq!(
                q.histories.continuation.get_at(ContPlane::new(i), pc, to),
                continuation_init() as i32,
                "plane {i} must be untouched in check",
            );
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn continuation_histories_skips_null_prev_moves() {
        // A ply whose currentMove is not ok is skipped.
        let mut q = test_search();
        let ss = 7usize;
        // Only (ss-1) has an ok move; the rest keep `None`.
        let pawn = Piece::new(PieceKind::Pawn, Color::Black);
        q.stack[ss - 1].current_move = Some(Move::make(
            Square::new(4, 4).unwrap(),
            Square::new(4, 3).unwrap(),
            pawn,
        ));
        q.stack[ss - 1].cont_hist = ContPlane::new(1);

        let pc = Piece::new(PieceKind::Silver, Color::Black);
        let to = Square::new(3, 3).unwrap();
        q.update_continuation_histories::<0>(node(ss), pc, to, 1000);

        assert_ne!(
            q.histories.continuation.get_at(ContPlane::new(1), pc, to),
            continuation_init() as i32
        );
        // Plane 0 (the sentinel the other cells point at) is untouched.
        assert_eq!(
            q.histories.continuation.get_at(ContPlane::SENTINEL, pc, to),
            continuation_init() as i32
        );
    }

    // ---- update_quiet_histories -------------------------------------------

    #[cfg_attr(miri, ignore)]
    #[test]
    fn quiet_histories_hand_computed() {
        let mut q = test_search();
        let pos = simple_pos();
        let ss = 7usize;
        q.stack[ss].ply = 2; // < LOW_PLY_HISTORY_SIZE, so lowPlyHistory updates.
        // Give (ss-1) an ok move + plane so a continuation write lands.
        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        q.stack[ss - 1].current_move = Some(Move::make(
            Square::new(0, 6).unwrap(),
            Square::new(0, 5).unwrap(),
            bp,
        ));
        q.stack[ss - 1].cont_hist = ContPlane::new(3);

        // The quiet move under test: black pawn 5e->5d (quiet, no capture).
        let mv = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), bp);
        let bonus = 800;

        let us = pos.side_to_move();
        let pk = pos.pawn_key();
        let moved = mv.moved_piece_after();
        let to = mv.to_sq();

        let main_pre = q.histories.main.get(us, mv) as i16;
        let low_pre = q.histories.low_ply.get(2, mv) as i16;
        let pawn_pre = q.histories.shared.pawn_get(pk, moved, to) as i16;
        let cont_pre = q
            .histories
            .continuation
            .get_at(ContPlane::new(3), moved, to) as i16;

        q.update_quiet_histories(&pos, node(ss), mv, bonus);

        assert_eq!(
            q.histories.main.get(us, mv),
            apply_gravity(main_pre, bonus, MAIN_HISTORY_D) as i32,
        );
        assert_eq!(
            q.histories.low_ply.get(2, mv),
            apply_gravity(low_pre, bonus * 734 / 1024, MAIN_HISTORY_D) as i32,
        );
        // continuation write uses bonus*795/1024 at plane 3, at the first
        // plane's weight and the multiplier of no positive entry, plus the
        // near-ply constant since i==1.
        let cont_write = (bonus * 795 / 1024 * conthist_bonuses()[0].1 * conthist_multipliers()[0]
            / 65536)
            + params::CONT_NEAR_PLY.get();
        assert_eq!(
            q.histories
                .continuation
                .get_at(ContPlane::new(3), moved, to),
            apply_gravity(cont_pre, cont_write, CONTINUATION_HISTORY_D) as i32,
        );
        // pawn write: bonus>0 ⇒ *1056/1024.
        assert_eq!(
            q.histories.shared.pawn_get(pk, moved, to),
            apply_gravity(pawn_pre, bonus * 1056 / 1024, PAWN_HISTORY_D) as i32,
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn quiet_histories_negative_bonus_uses_the_malus_pawn_scale() {
        let mut q = test_search();
        let pos = simple_pos();
        let ss = 7usize;
        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        let mv = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), bp);
        let bonus = -800;
        let pk = pos.pawn_key();
        let moved = mv.moved_piece_after();
        let to = mv.to_sq();
        let pawn_pre = q.histories.shared.pawn_get(pk, moved, to) as i16;
        q.update_quiet_histories(&pos, node(ss), mv, bonus);
        assert_eq!(
            q.histories.shared.pawn_get(pk, moved, to),
            apply_gravity(pawn_pre, bonus * 423 / 1024, PAWN_HISTORY_D) as i32,
        );
    }

    // ---- update_all_stats -------------------------------------------------

    #[cfg_attr(miri, ignore)]
    #[test]
    fn all_stats_capture_best_updates_capture_history() {
        // Black rook on 5e captures a white pawn on 5d. bestMove is a capture,
        // so the capture branch runs: captureHistory[rook][5d][pawn] gets the
        // +bonus*1423/1024 bump; no quiet updates.
        let pos = parse_sfen("4k4/9/9/4p4/4R4/9/9/9/4K4 b - 1").unwrap();
        let mut q = test_search();
        let ss = 8usize;

        let rook = Piece::new(PieceKind::Rook, Color::Black);
        let from = Square::new(4, 4).unwrap();
        let to = Square::new(4, 3).unwrap();
        let best = Move::make(from, to, rook);
        let captured = pos.board().get(to).unwrap();
        assert_eq!(captured.kind, PieceKind::Pawn);

        let depth = 6;
        // bestMove != ttMove here (ttMove is none), so the +378 term is 0.
        let bonus = (133 * depth - 85).min(1379) + 38 * q.stack[ss - 1].stat_score / 1024;
        let attacked = yorkie_state::Threats::of(&pos).all().test(to);
        let pre = q.histories.capture.get(rook, to, attacked, captured) as i16;

        q.update_all_stats(&pos, node(ss), best, None, &[], &[], depth, None, false);

        assert_eq!(
            q.histories.capture.get(rook, to, attacked, captured),
            apply_gravity(pre, bonus * 1423 / 1024, CAPTURE_HISTORY_D) as i32,
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn all_stats_quiet_best_bumps_best_and_decays_others() {
        // bestMove is a quiet pawn push; one other quiet was searched. The best
        // gets +bonus*903/1024; the other gets the decayed negated malus.
        let pos = simple_pos();
        let mut q = test_search();
        let ss = 8usize;

        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        let best = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), bp);
        // Another quiet: black king step 5i->4i.
        let bk = Piece::new(PieceKind::King, Color::Black);
        let other = Move::make(Square::new(4, 8).unwrap(), Square::new(3, 8).unwrap(), bk);

        let depth = 5;
        let tt_move = best; // bestMove == ttMove ⇒ +378 in the bonus.
        let bonus = (133 * depth - 85).min(1379) + 378 + 38 * q.stack[ss - 1].stat_score / 1024;
        // One other move was searched, so the bonus grows by a 256th.
        let bonus = bonus + bonus / 256;
        let malus = (968 * depth - 235).min(2244);

        let us = pos.side_to_move();
        let best_main_pre = q.histories.main.get(us, best) as i16;
        let other_main_pre = q.histories.main.get(us, other) as i16;

        q.update_all_stats(
            &pos,
            node(ss),
            best,
            None,
            &[Some(other)],
            &[],
            depth,
            Some(tt_move),
            false,
        );

        // Best move mainHistory: +bonus*903/1024.
        assert_eq!(
            q.histories.main.get(us, best),
            apply_gravity(best_main_pre, bonus * 903 / 1024, MAIN_HISTORY_D) as i32,
        );
        // The single non-best quiet: actualMalus starts malus*1168/1024, then
        // is decayed *922/1024 once, applied negated.
        let actual_malus = (malus * 1168 / 1024) * 922 / 1024;
        assert_eq!(
            q.histories.main.get(us, other),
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
        // -60000 makes it -1646, whose growth over two moves, -12.86, rounds
        // down to -13 rather than toward zero.
        for (parent_stat, expected_bonus) in [(0, 580 + 580 * 2 / 256), (-60000, -1646 - 13)] {
            let mut q = test_search();
            q.stack[7].stat_score = parent_stat;
            let bonus = (133 * depth - 85).min(1379) + 38 * parent_stat / 1024;
            assert_eq!(bonus, if parent_stat == 0 { 580 } else { -1646 });
            let pre = q.histories.main.get(us, best) as i16;
            q.update_all_stats(
                &pos,
                node(8),
                best,
                None,
                &[Some(other)],
                &[Some(other)],
                depth,
                None,
                false,
            );
            assert_eq!(
                q.histories.main.get(us, best),
                apply_gravity(pre, expected_bonus * 903 / 1024, MAIN_HISTORY_D) as i32,
                "parent statistics score {parent_stat}",
            );
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn all_stats_non_best_capture_gets_malus() {
        // A non-best capture in capturesSearched gets captureHistory
        // -malus*1380/1024. Best is a quiet so the quiet branch runs for it.
        let pos = parse_sfen("4k4/9/9/4p4/3RR4/9/9/9/4K4 b - 1").unwrap();
        let mut q = test_search();
        let ss = 8usize;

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
        let attacked = yorkie_state::Threats::of(&pos).all().test(cto);
        let pre = q.histories.capture.get(rook, cto, attacked, captured) as i16;

        q.update_all_stats(
            &pos,
            node(ss),
            best,
            None,
            &[],
            &[Some(cap)],
            depth,
            None,
            false,
        );

        assert_eq!(
            q.histories.capture.get(rook, cto, attacked, captured),
            apply_gravity(pre, -malus * 1380 / 1024, CAPTURE_HISTORY_D) as i32,
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn all_stats_refutation_penalty_hits_prev_ply_continuation() {
        // prevSq real, (ss-1).moveCount == 1 + ttHit, !priorCapture ⇒ the
        // previous ply's continuation plane is penalised at [piece_on(prevSq)]
        // [prevSq] with -malus*704/1024.
        let pos = simple_pos();
        let mut q = test_search();
        let ss = 8usize;

        // prevSq = 5e, occupied by the black pawn.
        let prev_sq = Square::new(4, 4).unwrap();
        let prev_piece = pos.board().get(prev_sq).unwrap();

        // (ss-1) is the refuted ply: moveCount 1, ttHit false ⇒ 1 == 1+0.
        q.stack[ss - 1].move_count = 1;
        q.stack[ss - 1].tt_hit = false;
        // update_continuation_histories(ss-1, ...) reads (ss-1).in_check and
        // (ss-1-i).currentMove/cont_hist. Give (ss-2) an ok move + plane.
        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        q.stack[ss - 2].current_move = Some(Move::make(
            Square::new(0, 6).unwrap(),
            Square::new(0, 5).unwrap(),
            bp,
        ));
        q.stack[ss - 2].cont_hist = ContPlane::new(5);

        // Best is a quiet so the quiet branch runs; depth for malus.
        let bk = Piece::new(PieceKind::King, Color::Black);
        let best = Move::make(Square::new(4, 8).unwrap(), Square::new(3, 8).unwrap(), bk);
        let depth = 4;
        let malus = (968 * depth - 235).min(2244);

        // (ss-1) continuation write: pc=prev_piece, to=prev_sq, plane from
        // (ss-2).cont_hist (=5), at the first plane's weight and multiplier,
        // plus the near-ply constant.
        let pre = q
            .histories
            .continuation
            .get_at(ContPlane::new(5), prev_piece, prev_sq) as i16;

        q.update_all_stats(
            &pos,
            node(ss),
            best,
            Some(prev_sq),
            &[],
            &[],
            depth,
            None,
            false,
        );

        let write = (-malus * 704 / 1024 * conthist_bonuses()[0].1 * conthist_multipliers()[0]
            / 65536)
            + params::CONT_NEAR_PLY.get();
        assert_eq!(
            q.histories
                .continuation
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
        let mut q = test_search();
        let ss = 7usize;

        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        let to = Square::new(4, 3).unwrap(); // 5d
        assert_eq!(
            pos2.board().get(to),
            Some(bp),
            "fixture places a pawn on 5d"
        );
        q.stack[ss - 1].current_move = Some(Move::make(Square::new(4, 4).unwrap(), to, bp));
        q.stack[ss - 2].cont_corr = ContinuationCorrectionHistory::plane_index(bp, to);
        q.stack[ss - 4].cont_corr = ContinuationCorrectionHistory::plane_index(bp, to);
        let six_plane = ContinuationCorrectionHistory::plane_index(
            Piece::new(PieceKind::Silver, Color::White),
            to,
        );
        q.stack[ss - 6].cont_corr = six_plane;

        let bonus = 200;
        let six_pre = q
            .histories
            .continuation_correction
            .get_at(six_plane, bp, to) as i16;

        let pawn_pre = q
            .histories
            .shared
            .correction_get(pos2.pawn_key(), CorrChannel::Pawn) as i16;
        let minor_pre =
            q.histories
                .shared
                .correction_get(pos2.minor_piece_key(), CorrChannel::Minor) as i16;
        let wnp_pre = q
            .histories
            .shared
            .correction_get(pos2.non_pawn_key(Color::White), CorrChannel::NonPawnWhite)
            as i16;
        let bnp_pre = q
            .histories
            .shared
            .correction_get(pos2.non_pawn_key(Color::Black), CorrChannel::NonPawnBlack)
            as i16;
        let plane = ContinuationCorrectionHistory::plane_index(bp, to);
        let cc_pre = q.histories.continuation_correction.get_at(plane, bp, to) as i16;

        q.update_correction_history(&pos2, node(ss), bonus);

        assert_eq!(
            q.histories
                .shared
                .correction_get(pos2.pawn_key(), CorrChannel::Pawn),
            apply_gravity(pawn_pre, bonus, CORRECTION_HISTORY_D) as i32,
        );
        assert_eq!(
            q.histories
                .shared
                .correction_get(pos2.minor_piece_key(), CorrChannel::Minor),
            apply_gravity(minor_pre, bonus * 144 / 128, CORRECTION_HISTORY_D) as i32,
        );
        assert_eq!(
            q.histories
                .shared
                .correction_get(pos2.non_pawn_key(Color::White), CorrChannel::NonPawnWhite),
            apply_gravity(wnp_pre, bonus * 179 / 128, CORRECTION_HISTORY_D) as i32,
        );
        assert_eq!(
            q.histories
                .shared
                .correction_get(pos2.non_pawn_key(Color::Black), CorrChannel::NonPawnBlack),
            apply_gravity(bnp_pre, bonus * 179 / 128, CORRECTION_HISTORY_D) as i32,
        );
        // The two continuation-correction planes are the same plane here, so the
        // 124/128 write then the 70/128 write compose.
        let after_124 = apply_gravity(cc_pre, bonus * 124 / 128, CORRECTION_HISTORY_D);
        let after_70 = apply_gravity(after_124, bonus * 70 / 128, CORRECTION_HISTORY_D);
        assert_eq!(
            q.histories.continuation_correction.get_at(plane, bp, to),
            after_70 as i32,
        );
        // The plane six plies back takes its own share.
        assert_eq!(
            q.histories
                .continuation_correction
                .get_at(six_plane, bp, to),
            apply_gravity(six_pre, bonus * 32 / 128, CORRECTION_HISTORY_D) as i32,
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn correction_history_skips_continuation_when_prev_move_not_ok() {
        // With (ss-1).currentMove not ok, only the four channel writes fire.
        let pos = simple_pos();
        let mut q = test_search();
        let ss = 7usize;
        let bonus = 128;
        let pawn_pre = q
            .histories
            .shared
            .correction_get(pos.pawn_key(), CorrChannel::Pawn) as i16;

        q.update_correction_history(&pos, node(ss), bonus);

        assert_eq!(
            q.histories
                .shared
                .correction_get(pos.pawn_key(), CorrChannel::Pawn),
            apply_gravity(pawn_pre, bonus, CORRECTION_HISTORY_D) as i32,
        );
        // The sentinel continuation-correction plane is untouched (fill 6).
        let sentinel = CorrPlane::SENTINEL;
        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        assert_eq!(
            q.histories
                .continuation_correction
                .get_at(sentinel, bp, Square::new(4, 3).unwrap()),
            continuation_correction_init() as i32,
        );
    }
}
