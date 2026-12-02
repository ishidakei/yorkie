//! Search-oriented move generation: the `CAPTURES` / `QUIETS` / `EVASIONS` /
//! `NON_EVASIONS` candidate lists the `MovePicker` consumes, plus the
//! `gives_check` / `in_check` / `is_legal` predicates. Ports `generate_general`
//! / `generate_evasions` / `generate<LEGAL_ALL>`; the emission order is
//! reproduced move-for-move because node-count parity depends on it.
//!
//! The per-stage generators emit **pseudo-legal** moves — king safety is not
//! checked, and callers filter with [`Position::is_legal`].
//! [`Position::generate_legal_all`] is the engine's only legal-move generator,
//! and is repetition-blind like the reference (no sennichite term).

use core::num::NonZeroU16;

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::board::pat;
use crate::color::Color;
use crate::move_::Move;
#[cfg(test)]
use crate::movegen::{dr_sign_for, movement, step_signed};
use crate::movegen::{is_attacked_by, is_in_promotion_zone, try_find_king};
use crate::piece::{Piece, PieceKind};
use crate::position::Position;
use crate::square::Square;

/// A move paired with its ordering score (reference `ExtMove`). Generators emit
/// into the `MovePicker`'s buffer with `value` at `0`; the picker fills it in
/// at its scoring stage.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ExtMove {
    pub mv: Move,
    pub value: i32,
}

// A move and its score, with nothing between them: the picker's buffer holds 600
// of these and both the sort and the compaction move them one whole element at a
// time.
const _: () = assert!(size_of::<ExtMove>() == size_of::<Move>() + size_of::<i32>());

/// Where a generator appends the moves it produces.
///
/// Appending is all a generator asks of its output, and the search's move
/// buffer is a fixed-capacity array rather than a growable one, so the
/// generators take any sink instead of a `Vec`.
pub trait MoveSink {
    /// Append one generated move.
    fn push(&mut self, m: ExtMove);
}

impl MoveSink for Vec<ExtMove> {
    #[inline]
    fn push(&mut self, m: ExtMove) {
        Vec::push(self, m);
    }
}

/// Scan-based twins of the four search generators, derived independently of the
/// bitboard tables, against which the production generators are pinned
/// move-for-move.
#[cfg(test)]
mod scan_oracle;

/// Droppable kinds in the order `GenerateDropMoves` lays them into `drops[]`.
/// Pawn drops are generated separately, and first.
const DROP_ORDER: [PieceKind; 6] = [
    PieceKind::Knight,
    PieceKind::Lance,
    PieceKind::Silver,
    PieceKind::Gold,
    PieceKind::Bishop,
    PieceKind::Rook,
];

/// Apply `m` to a bare `board` for `mover` — the board half of
/// [`Position::do_move`], with no keys, hands or history.
#[cfg(test)]
fn apply_to_board(board: &mut Board, m: Move, mover: Color) {
    let to = m.to_sq();
    if m.is_drop() {
        board.set(to, Some(Piece::new(m.dropped_piece_kind(), mover)));
    } else {
        board.set(to, Some(m.moved_piece_after()));
        board.set(m.from_sq(), None);
    }
}

/// The identity for the evasion destination restriction, passed by every
/// generator that imposes no mask.
const ALL_SQUARES: Bitboard = Bitboard::FULL;

/// Which destination squares a generator keeps — the `generate_general`
/// `target` bitboard.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Target {
    /// Enemy pieces only (`CAPTURES`).
    Captures,
    /// Empty squares only (`QUIETS`).
    Quiets,
    /// Empty *and* enemy squares — the `EVASIONS` block-or-capture set.
    BlockOrCapture,
}

/// The pseudo-legal destinations of the piece standing on `from`, ascending by
/// square index.
fn reachable(board: &Board, from: Square, piece: Piece, target: Target) -> Bitboard {
    let occ = board.occupied();
    let attacks = attacks_bb(from, piece, occ);
    match target {
        Target::Captures => attacks & board.pieces_color(piece.color.flip()),
        Target::Quiets => attacks & !occ,
        Target::BlockOrCapture => attacks & !board.pieces_color(piece.color),
    }
}

/// A movement-walk form of [`reachable`], derived independently of the bitboard
/// tables.
#[cfg(test)]
fn reachable_scan(board: &Board, from: Square, piece: Piece, target: Target) -> Vec<Square> {
    let mut out: Vec<Square> = Vec::new();
    let dr_sign = dr_sign_for(piece.color);
    let (steps, slides) = movement(piece);
    for &(df, dr) in steps {
        if let Some(to) = step_signed(from, df, dr * dr_sign) {
            match board.get(to) {
                None => {
                    if target != Target::Captures {
                        out.push(to);
                    }
                }
                Some(p) => {
                    if p.color != piece.color && target != Target::Quiets {
                        out.push(to);
                    }
                }
            }
        }
    }
    for &(df, dr) in slides {
        let mut cur = from;
        loop {
            cur = match step_signed(cur, df, dr * dr_sign) {
                Some(s) => s,
                None => break,
            };
            match board.get(cur) {
                None => {
                    if target != Target::Captures {
                        out.push(cur);
                    }
                }
                Some(p) => {
                    if p.color != piece.color && target != Target::Quiets {
                        out.push(cur);
                    }
                    break;
                }
            }
        }
    }
    out.sort_unstable_by_key(|s| s.index());
    out
}

fn push_promote<S: MoveSink>(from: Square, to: Square, piece: Piece, out: &mut S) {
    out.push(ExtMove {
        mv: Move::make_promote(from, to, piece),
        value: 0,
    });
}

fn push_plain<S: MoveSink>(from: Square, to: Square, piece: Piece, out: &mut S) {
    out.push(ExtMove {
        mv: Move::make(from, to, piece),
        value: 0,
    });
}

/// The last rank a piece of `color` can reach — where a pawn / lance
/// non-promotion is always illegal (Black rank 0, White rank 8).
fn last_rank(color: Color) -> u8 {
    match color {
        Color::Black => 0,
        Color::White => 8,
    }
}

/// Non-promotion is allowed for a knight landing on `to` — suppressed on the
/// enemy first two ranks, where a non-promoted knight would be stuck. Unlike
/// the other guards this one carries no `All` term.
fn nonpromote_rank_ok(to: Square, color: Color) -> bool {
    match color {
        Color::Black => to.rank() >= 2,
        Color::White => to.rank() <= 6,
    }
}

/// Non-promotion is allowed for a lance landing on `to`. `ALL == false`
/// suppresses the enemy first two ranks, `ALL == true` only the last rank where
/// the lance would be stuck (`ForwardRanksBB`).
fn lance_nonpromote_rank_ok<const ALL: bool>(to: Square, color: Color) -> bool {
    if ALL {
        match color {
            Color::Black => to.rank() >= 1,
            Color::White => to.rank() <= 7,
        }
    } else {
        nonpromote_rank_ok(to, color)
    }
}

/// Emit a pawn's move to its single forward `to`.
fn emit_pawn<const ALL: bool, S: MoveSink>(
    from: Square,
    targets: Bitboard,
    piece: Piece,
    out: &mut S,
) {
    for to in targets.squares() {
        if is_in_promotion_zone(to, piece.color) {
            push_promote(from, to, piece, out);
            if ALL && to.rank() != last_rank(piece.color) {
                push_plain(from, to, piece, out);
            }
        } else {
            push_plain(from, to, piece, out);
        }
    }
}

/// Emit a lance's moves: all promotions into the enemy field first, then the
/// rank-masked non-promotions.
fn emit_lance<const ALL: bool, S: MoveSink>(
    from: Square,
    targets: Bitboard,
    piece: Piece,
    out: &mut S,
) {
    for to in targets.squares() {
        if is_in_promotion_zone(to, piece.color) {
            push_promote(from, to, piece, out);
        }
    }
    for to in targets.squares() {
        if lance_nonpromote_rank_ok::<ALL>(to, piece.color) {
            push_plain(from, to, piece, out);
        }
    }
}

/// Emit a knight's moves.
fn emit_knight<S: MoveSink>(from: Square, targets: Bitboard, piece: Piece, out: &mut S) {
    for to in targets.squares() {
        if is_in_promotion_zone(to, piece.color) {
            push_promote(from, to, piece, out);
        }
        if nonpromote_rank_ok(to, piece.color) {
            push_plain(from, to, piece, out);
        }
    }
}

/// Emit a silver's moves. When `from` is outside the enemy field the reference
/// emits the into-zone destinations before the rest, so this runs as two
/// passes.
fn emit_silver<S: MoveSink>(from: Square, targets: Bitboard, piece: Piece, out: &mut S) {
    if is_in_promotion_zone(from, piece.color) {
        for to in targets.squares() {
            push_promote(from, to, piece, out);
            push_plain(from, to, piece, out);
        }
    } else {
        for to in targets.squares() {
            if is_in_promotion_zone(to, piece.color) {
                push_promote(from, to, piece, out);
                push_plain(from, to, piece, out);
            }
        }
        for to in targets.squares() {
            if !is_in_promotion_zone(to, piece.color) {
                push_plain(from, to, piece, out);
            }
        }
    }
}

/// Emit a bishop's / rook's moves. The in-zone non-promotion is `ALL`-only, and
/// is interleaved right after each promotion rather than batched into the
/// second pass.
fn emit_bishop_rook<const ALL: bool, S: MoveSink>(
    from: Square,
    targets: Bitboard,
    piece: Piece,
    out: &mut S,
) {
    if is_in_promotion_zone(from, piece.color) {
        for to in targets.squares() {
            push_promote(from, to, piece, out);
            if ALL {
                push_plain(from, to, piece, out);
            }
        }
    } else {
        for to in targets.squares() {
            if is_in_promotion_zone(to, piece.color) {
                push_promote(from, to, piece, out);
                if ALL {
                    push_plain(from, to, piece, out);
                }
            }
        }
        for to in targets.squares() {
            if !is_in_promotion_zone(to, piece.color) {
                push_plain(from, to, piece, out);
            }
        }
    }
}

/// Emit a never-promoting piece's moves — gold-likes, horse, dragon, king.
fn emit_plain_only<S: MoveSink>(from: Square, targets: Bitboard, piece: Piece, out: &mut S) {
    for to in targets.squares() {
        push_plain(from, to, piece, out);
    }
}

/// The reference `generate_general` piece groups, in emission order. `king`
/// records whether the gold-group carries the king: it does for `CAPTURES`
/// (`GPM_GHDK`), but not for `EVASIONS` (`GPM_GHD` — the king was emitted
/// first).
///
/// The runtime, `match`-dispatched counterpart of [`GroupSpec`], kept as the
/// oracle for [`emit_group_scan`].
#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Group {
    Pawn,
    Lance,
    Knight,
    Silver,
    BishopRook,
    GoldHdk { king: bool },
}

#[cfg(test)]
impl Group {
    /// Does `piece`, already known to be the side to move's, belong to this
    /// group?
    #[cfg(test)]
    fn contains(self, piece: Piece) -> bool {
        match self {
            Group::Pawn => piece.kind == PieceKind::Pawn && !piece.promoted,
            Group::Lance => piece.kind == PieceKind::Lance && !piece.promoted,
            Group::Knight => piece.kind == PieceKind::Knight && !piece.promoted,
            Group::Silver => piece.kind == PieceKind::Silver && !piece.promoted,
            Group::BishopRook => {
                matches!(piece.kind, PieceKind::Bishop | PieceKind::Rook) && !piece.promoted
            }
            Group::GoldHdk { king } => {
                if piece.kind == PieceKind::King {
                    king
                } else {
                    piece.promoted || piece.kind == PieceKind::Gold
                }
            }
        }
    }

    fn emit(
        self,
        from: Square,
        targets: Bitboard,
        piece: Piece,
        all: bool,
        out: &mut Vec<ExtMove>,
    ) {
        match (self, all) {
            (Group::Pawn, false) => emit_pawn::<false, _>(from, targets, piece, out),
            (Group::Pawn, true) => emit_pawn::<true, _>(from, targets, piece, out),
            (Group::Lance, false) => emit_lance::<false, _>(from, targets, piece, out),
            (Group::Lance, true) => emit_lance::<true, _>(from, targets, piece, out),
            (Group::Knight, _) => emit_knight(from, targets, piece, out),
            (Group::Silver, _) => emit_silver(from, targets, piece, out),
            (Group::BishopRook, false) => emit_bishop_rook::<false, _>(from, targets, piece, out),
            (Group::BishopRook, true) => emit_bishop_rook::<true, _>(from, targets, piece, out),
            (Group::GoldHdk { .. }, _) => emit_plain_only(from, targets, piece, out),
        }
    }
}

/// Compile-time specialization of one piece group's emit pipeline, mirroring
/// the reference's `GeneratePieceMoves<…, Pt, …>` template specializations.
/// Naming a concrete type per call site keeps the per-from-square loop free of
/// an indirect branch.
trait GroupSpec {
    /// The side-to-move's pieces belonging to this group, read from the board's
    /// incrementally maintained pattern sets.
    fn pieces(board: &Board, stm: Color) -> Bitboard;

    /// Emit one `from`-square piece's pseudo-moves onto `targets`. `ALL` is the
    /// `GenerateAllLegalMoves` setting, which the engine compiles in, so the
    /// non-promotion widening it decides is resolved before the loop is entered.
    fn emit<const ALL: bool, S: MoveSink>(
        from: Square,
        targets: Bitboard,
        piece: Piece,
        out: &mut S,
    );
}

/// `KING` says whether the gold group carries the king: it does for `CAPTURES` /
/// `QUIETS` / `NON_EVASIONS`, but not for `EVASIONS`, where the king was emitted
/// first.
enum PawnG {}
enum LanceG {}
enum KnightG {}
enum SilverG {}
enum BishopRookG {}
enum GoldHdkG<const KING: bool> {}

impl GroupSpec for PawnG {
    fn pieces(board: &Board, stm: Color) -> Bitboard {
        board.pieces_pattern(stm, pat::PAWN)
    }
    fn emit<const ALL: bool, S: MoveSink>(
        from: Square,
        targets: Bitboard,
        piece: Piece,
        out: &mut S,
    ) {
        emit_pawn::<ALL, _>(from, targets, piece, out);
    }
}

impl GroupSpec for LanceG {
    fn pieces(board: &Board, stm: Color) -> Bitboard {
        board.pieces_pattern(stm, pat::LANCE)
    }
    fn emit<const ALL: bool, S: MoveSink>(
        from: Square,
        targets: Bitboard,
        piece: Piece,
        out: &mut S,
    ) {
        emit_lance::<ALL, _>(from, targets, piece, out);
    }
}

impl GroupSpec for KnightG {
    fn pieces(board: &Board, stm: Color) -> Bitboard {
        board.pieces_pattern(stm, pat::KNIGHT)
    }
    fn emit<const ALL: bool, S: MoveSink>(
        from: Square,
        targets: Bitboard,
        piece: Piece,
        out: &mut S,
    ) {
        emit_knight(from, targets, piece, out);
    }
}

impl GroupSpec for SilverG {
    fn pieces(board: &Board, stm: Color) -> Bitboard {
        board.pieces_pattern(stm, pat::SILVER)
    }
    fn emit<const ALL: bool, S: MoveSink>(
        from: Square,
        targets: Bitboard,
        piece: Piece,
        out: &mut S,
    ) {
        emit_silver(from, targets, piece, out);
    }
}

impl GroupSpec for BishopRookG {
    fn pieces(board: &Board, stm: Color) -> Bitboard {
        board.pieces_pattern(stm, pat::BISHOP) | board.pieces_pattern(stm, pat::ROOK)
    }
    fn emit<const ALL: bool, S: MoveSink>(
        from: Square,
        targets: Bitboard,
        piece: Piece,
        out: &mut S,
    ) {
        emit_bishop_rook::<ALL, _>(from, targets, piece, out);
    }
}

impl<const KING: bool> GroupSpec for GoldHdkG<KING> {
    fn pieces(board: &Board, stm: Color) -> Bitboard {
        let mut bb = board.pieces_pattern(stm, pat::GOLD)
            | board.pieces_pattern(stm, pat::HORSE)
            | board.pieces_pattern(stm, pat::DRAGON);
        if KING {
            bb |= board.pieces_pattern(stm, pat::KING);
        }
        bb
    }
    fn emit<const ALL: bool, S: MoveSink>(
        from: Square,
        targets: Bitboard,
        piece: Piece,
        out: &mut S,
    ) {
        emit_plain_only(from, targets, piece, out);
    }
}

/// Iterate the side-to-move's group-`G` pieces by ascending square and emit
/// their pseudo-moves onto the `target` squares. `ALL` is the
/// `GenerateAllLegalMoves` flag, widening the suppressed non-promotions.
fn emit_group<G: GroupSpec, const ALL: bool, S: MoveSink>(
    board: &Board,
    stm: Color,
    target: Target,
    out: &mut S,
) {
    emit_group_masked::<G, ALL, _>(board, stm, target, ALL_SQUARES, out);
}

/// [`emit_group`] with the reachable destinations additionally intersected with
/// `restrict` — the reference `target2` mask the evasion generator threads in.
/// Because `restrict` only removes destinations, the emission stays a
/// subsequence of the unrestricted one and so keeps its order.
fn emit_group_masked<G: GroupSpec, const ALL: bool, S: MoveSink>(
    board: &Board,
    stm: Color,
    target: Target,
    restrict: Bitboard,
    out: &mut S,
) {
    for from in G::pieces(board, stm).squares() {
        let piece = board
            .get(from)
            .expect("group_pieces bit implies a piece stands on the square");
        let targets = reachable(board, from, piece, target) & restrict;
        G::emit::<ALL, _>(from, targets, piece, out);
    }
}

/// A 0..81 scan form of [`emit_group`]. Uses [`reachable_scan`], so it shares
/// no code with the production destination path.
#[cfg(test)]
fn emit_group_scan(
    board: &Board,
    stm: Color,
    group: Group,
    target: Target,
    all: bool,
    out: &mut Vec<ExtMove>,
) {
    for index in 0..Square::COUNT as u8 {
        let from = Square::from_index(index).unwrap();
        let piece = match board.get(from) {
            Some(p) if p.color == stm && group.contains(p) => p,
            _ => continue,
        };
        let mut targets = Bitboard::empty();
        for sq in reachable_scan(board, from, piece, target) {
            targets.set(sq);
        }
        group.emit(from, targets, piece, all, out);
    }
}

/// `file → the side to move already holds an own un-promoted pawn on it` — the
/// nifu (二歩) mask. A promoted pawn lives in the GOLD slot and does not count.
#[cfg(test)]
fn nifu_blocked_files(board: &Board, stm: Color) -> [bool; Square::FILES as usize] {
    use crate::bitboard::file_mask;
    let own_pawns = board.pieces_pattern(stm, crate::board::pat::PAWN);
    let mut blocked = [false; Square::FILES as usize];
    for (file, b) in blocked.iter_mut().enumerate() {
        *b = !(own_pawns & file_mask(file as u8)).is_empty();
    }
    blocked
}

/// A nine-rank-per-file scan form of [`nifu_blocked_files`].
#[cfg(test)]
fn nifu_blocked_files_scan(board: &Board, stm: Color) -> [bool; Square::FILES as usize] {
    let mut blocked = [false; Square::FILES as usize];
    for (file, b) in blocked.iter_mut().enumerate() {
        for rank in 0..Square::RANKS {
            let sq = Square::new(file as u8, rank).unwrap();
            if let Some(p) = board.get(sq)
                && p.color == stm
                && p.kind == PieceKind::Pawn
                && !p.promoted
            {
                *b = true;
                break;
            }
        }
    }
    blocked
}

// Per-position-state check info, ported from `Position::set_check_info`.

/// The number of distinct check-attack patterns keyed by [`check_pattern`].
const CHECK_PATTERN_COUNT: usize = crate::board::PATTERN_COUNT;

/// Map a concrete piece to its `checkSquares` pattern slot.
fn check_pattern(piece: Piece) -> usize {
    crate::board::pattern_of(piece)
}

/// The set of squares `piece`, standing on `from`, attacks under occupancy
/// `occ`. A slider's ray stops at and includes the first occupied square.
fn attacks_bb(from: Square, piece: Piece, occ: Bitboard) -> Bitboard {
    use crate::bitboard::{
        bishop_attacks, dragon_attacks, gold_attacks, horse_attacks, king_attacks, knight_attacks,
        lance_attacks, pawn_attacks, rook_attacks, silver_attacks,
    };
    let c = piece.color;
    match (piece.kind, piece.promoted) {
        (PieceKind::Pawn, false) => pawn_attacks(c, from),
        (PieceKind::Lance, false) => lance_attacks(c, from, occ),
        (PieceKind::Knight, false) => knight_attacks(c, from),
        (PieceKind::Silver, false) => silver_attacks(c, from),
        (PieceKind::Gold, _)
        | (PieceKind::Pawn | PieceKind::Lance | PieceKind::Knight | PieceKind::Silver, true) => {
            gold_attacks(c, from)
        }
        (PieceKind::Bishop, false) => bishop_attacks(from, occ),
        (PieceKind::Bishop, true) => horse_attacks(from, occ),
        (PieceKind::Rook, false) => rook_attacks(from, occ),
        (PieceKind::Rook, true) => dragon_attacks(from, occ),
        (PieceKind::King, _) => king_attacks(c, from),
    }
}

/// A board-scanning form of [`attacks_bb`], derived independently of the
/// bitboard tables.
#[cfg(test)]
fn attack_set_from_scan(board: &Board, from: Square, piece: Piece) -> Bitboard {
    let mut set = Bitboard::empty();
    let dr_sign = dr_sign_for(piece.color);
    let (steps, slides) = movement(piece);
    for &(df, dr) in steps {
        if let Some(to) = step_signed(from, df, dr * dr_sign) {
            set |= Bitboard::from_square(to);
        }
    }
    for &(df, dr) in slides {
        let mut cur = from;
        loop {
            cur = match step_signed(cur, df, dr * dr_sign) {
                Some(s) => s,
                None => break,
            };
            set |= Bitboard::from_square(cur);
            if board.get(cur).is_some() {
                break;
            }
        }
    }
    set
}

/// The unit ray direction from `king` to `sq` when the two lie on one of the
/// eight queen-lines, else `None` (`Effect8::directions_of`).
fn ray_dir(king: Square, sq: Square) -> Option<(i8, i8)> {
    crate::bitboard::ray_dir(king, sq)
}

/// The reference `aligned(s1, s2, ksq)`: are `s1` and `s2` on the same ray
/// *emanating from* `king`? A straight line passing through the king does not
/// count — the two must be on the same side of it.
fn aligned(king: Square, s1: Square, s2: Square) -> bool {
    match (ray_dir(king, s1), ray_dir(king, s2)) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

/// The reference `between_bb(a, b)`: the squares strictly between `a` and `b`
/// when the two lie on one of the eight queen-lines, else empty.
fn between_set(a: Square, b: Square) -> Bitboard {
    crate::bitboard::between(a, b)
}

/// The reference `is_non_promotable_piece(pc)` (`type_of(pc) >= GOLD`): a piece
/// that can never promote — gold, king, or any already-promoted piece.
fn is_non_promotable_piece(pc: Piece) -> bool {
    pc.promoted || matches!(pc.kind, PieceKind::Gold | PieceKind::King)
}

/// The per-position-state check info cached on [`Position`], ported from
/// `StateInfo::{checkSquares, blockersForKing}`. Recomputed wherever the state
/// changes, so the predicates that read it are constant-time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CheckInfo {
    /// The `board_key` this info was computed against; a debug guard against a
    /// stale cache slipping through an unmaintained mutation path.
    pub(crate) board_key: u64,
    /// The enemy (opponent-of-side-to-move) king square, if present.
    enemy_king: Option<Square>,
    /// The side-to-move's own king square, if present.
    own_king: Option<Square>,
    /// Whether the side to move is currently in check.
    in_check: bool,
    /// `checkSquares[pattern]`: squares from which a side-to-move piece of the
    /// given [`check_pattern`] checks the enemy king, under the current
    /// occupancy.
    check_squares: [Bitboard; CHECK_PATTERN_COUNT],
    /// `blockersForKing[color]`: the pieces singly blocking a slider check on
    /// `color`'s king. Indexed by [`Color::index`].
    blockers: [Bitboard; Color::COUNT],
    /// `pinners[color]`: the enemy sliders pinning a `color`-blocker to
    /// `color`'s king. Indexed by [`Color::index`].
    pinners: [Bitboard; Color::COUNT],
    /// `checkersBB`: the squares of the enemy pieces giving check to the side to
    /// move's king. Empty unless [`Self::in_check`].
    checkers: Bitboard,
}

// Four cache lines exactly, of which the bitboard sets take 240 bytes; the key,
// the two king squares and the check flag fill 13 of the 16 that remain, so a
// predicate that reads a king square alongside a blocker set touches no line it
// was not going to touch anyway.
const _: () = assert!(size_of::<CheckInfo>() == 256);
const _: () = assert!(align_of::<CheckInfo>() == align_of::<Bitboard>());

impl CheckInfo {
    /// The check info of the empty board — what [`Position::empty`] seeds its
    /// `check_info` field with, recomputed on the first state change.
    pub(crate) const EMPTY: CheckInfo = CheckInfo {
        board_key: 0,
        enemy_king: None,
        own_king: None,
        in_check: false,
        check_squares: [Bitboard::EMPTY; CHECK_PATTERN_COUNT],
        blockers: [Bitboard::EMPTY; Color::COUNT],
        pinners: [Bitboard::EMPTY; Color::COUNT],
        checkers: Bitboard::EMPTY,
    };

    /// The enemy (opponent-of-side-to-move) king square, if present.
    pub(crate) fn enemy_king(&self) -> Option<Square> {
        self.enemy_king
    }

    /// The side-to-move's own king square, if present.
    pub(crate) fn own_king(&self) -> Option<Square> {
        self.own_king
    }

    /// `blockersForKing[color]`: the pieces singly blocking a slider check on
    /// `color`'s king.
    pub(crate) fn blockers(&self, color: Color) -> Bitboard {
        self.blockers[color.index()]
    }

    /// `pinners[color]`: the enemy sliders pinning a `color`-blocker to
    /// `color`'s king.
    pub(crate) fn pinners(&self, color: Color) -> Bitboard {
        self.pinners[color.index()]
    }
}

/// A by-value snapshot of a position's `checkSquares` table, taken once so the
/// per-move direct-check test touches no `Position`. `checkSquares` is a pure
/// function of the position, and the position is unchanged for a `MovePicker`'s
/// whole lifetime.
#[derive(Clone, Copy, Debug)]
pub struct CheckSquares {
    /// The snapshotted `checkSquares[pattern]` table, keyed by [`check_pattern`].
    table: [Bitboard; CHECK_PATTERN_COUNT],
}

impl CheckSquares {
    /// True iff `m` gives a **direct** check by the moved piece —
    /// [`Position::gives_direct_check`] read off the snapshot.
    ///
    /// The move picker's quiet scoring calls this once per quiet move, and
    /// left to itself the inliner keeps the call there; the hint folds it into
    /// the scoring loop.
    #[inline]
    pub fn gives_direct_check(&self, m: Move) -> bool {
        self.table[check_pattern(m.moved_piece_after())].test(m.to_sq())
    }
}

impl Position {
    /// Compute this position's [`CheckInfo`] from scratch — the port of
    /// `Position::set_check_info`, with `in_check` probed from the board.
    /// Called once per position state, never on the per-move path.
    pub(crate) fn compute_check_info(&self) -> CheckInfo {
        self.compute_check_info_impl(None, None)
    }

    /// Check info for the child position reached by a move whose check status is
    /// already known — `in_check` is taken from `gives_check` instead of a fresh
    /// `is_attacked_by` probe (a null move injects `false`).
    pub(crate) fn compute_check_info_with_in_check(&self, in_check: bool) -> CheckInfo {
        self.compute_check_info_impl(Some(in_check), None)
    }

    /// Like [`Self::compute_check_info_with_in_check`], but the child
    /// `checkersBB` is also supplied by the caller — built differentially from
    /// the parent check info and the move — instead of re-derived here by a full
    /// reverse-attack probe.
    pub(crate) fn compute_check_info_with_in_check_and_checkers(
        &self,
        in_check: bool,
        checkers: Bitboard,
    ) -> CheckInfo {
        self.compute_check_info_impl(Some(in_check), Some(checkers))
    }

    fn compute_check_info_impl(
        &self,
        injected_in_check: Option<bool>,
        injected_checkers: Option<Bitboard>,
    ) -> CheckInfo {
        let board = self.board();
        let stm = self.side_to_move();
        let enemy = stm.flip();
        let own_king = try_find_king(board, stm);
        let enemy_king = try_find_king(board, enemy);

        // checkSquares[pt]: an enemy-coloured `pt` piece placed on the enemy
        // king attacks exactly the squares from which a side-to-move `pt` piece
        // checks that king (attack reverse-symmetry).
        //
        // The KING slot stays empty, as in the reference: a king never gives a
        // direct check. A legal king move cannot stand next to the enemy king,
        // but the generators emit pseudo-legal king steps that do, and the move
        // picker scores them before legality is tested; a ring here would give
        // such an illegal step the quiet score's check term and reorder the
        // partially sorted buffer away from the reference's.
        let occ = board.occupied();
        let mut check_squares = [Bitboard::EMPTY; CHECK_PATTERN_COUNT];
        if let Some(eks) = enemy_king {
            use crate::bitboard::{
                bishop_attacks, gold_attacks, king_attacks, knight_attacks, lance_attacks,
                pawn_attacks, rook_attacks, silver_attacks,
            };
            let bishop = bishop_attacks(eks, occ);
            let rook = rook_attacks(eks, occ);
            let king_ring = king_attacks(enemy, eks);
            check_squares[check_pattern(Piece::new(PieceKind::Pawn, enemy))] =
                pawn_attacks(enemy, eks);
            check_squares[check_pattern(Piece::new(PieceKind::Lance, enemy))] =
                lance_attacks(enemy, eks, occ);
            check_squares[check_pattern(Piece::new(PieceKind::Knight, enemy))] =
                knight_attacks(enemy, eks);
            check_squares[check_pattern(Piece::new(PieceKind::Silver, enemy))] =
                silver_attacks(enemy, eks);
            check_squares[check_pattern(Piece::new(PieceKind::Gold, enemy))] =
                gold_attacks(enemy, eks);
            check_squares[check_pattern(Piece::new(PieceKind::Bishop, enemy))] = bishop;
            check_squares[check_pattern(Piece::new(PieceKind::Rook, enemy))] = rook;
            check_squares[check_pattern(Piece::promoted(PieceKind::Bishop, enemy).unwrap())] =
                bishop | king_ring;
            check_squares[check_pattern(Piece::promoted(PieceKind::Rook, enemy).unwrap())] =
                rook | king_ring;
        }

        // `slider_blockers(c)` returns `(blockersForKing[c], pinners[~c])`, so
        // the pinners half from `slider_blockers(Black)` is `pinners[White]`.
        let (blk_black, pin_white) = crate::see::slider_blockers(board, Color::Black);
        let (blk_white, pin_black) = crate::see::slider_blockers(board, Color::White);
        let mut blockers = [Bitboard::EMPTY; Color::COUNT];
        blockers[Color::Black.index()] = blk_black;
        blockers[Color::White.index()] = blk_white;
        let mut pinners = [Bitboard::EMPTY; Color::COUNT];
        pinners[Color::Black.index()] = pin_black;
        pinners[Color::White.index()] = pin_white;

        // The debug oracle is one-directional: a claimed check must be a real
        // check, but the reverse legitimately differs on the illegal scratch and
        // fixture positions where the side to move was already in check before
        // the move that reached here.
        let in_check = match injected_in_check {
            Some(v) => {
                #[cfg(debug_assertions)]
                {
                    let derived = own_king.is_some_and(|k| is_attacked_by(board, k, enemy));
                    debug_assert!(
                        !v || derived,
                        "injected in_check was set but the board shows no attacker \
                         on the side-to-move king",
                    );
                }
                v
            }
            None => own_king.is_some_and(|k| is_attacked_by(board, k, enemy)),
        };

        // `checkersBB` is only meaningful when the side to move is in check.
        let checkers = match injected_checkers {
            Some(c) => c,
            None => {
                if in_check {
                    let oks = own_king.expect("in_check implies the side to move has a king");
                    crate::movegen::attackers_bb(board, oks, enemy)
                } else {
                    Bitboard::EMPTY
                }
            }
        };

        CheckInfo {
            board_key: self.board_key(),
            enemy_king,
            own_king,
            in_check,
            check_squares,
            blockers,
            pinners,
            checkers,
        }
    }

    /// Build the child state's `checkersBB` differentially from the parent
    /// check info and the move just played, mirroring `do_move_impl`. `self` is
    /// already advanced to the post-move position while `parent` is still the
    /// pre-move info, so `parent`'s `enemy_king` / `check_squares` / `blockers`
    /// describe `mover`'s frame.
    pub(crate) fn differential_child_checkers(
        &self,
        m: Move,
        mover: Color,
        parent: &CheckInfo,
    ) -> Bitboard {
        let board = self.board();
        let to = m.to_sq();

        // Direct check: `{to}` iff the landed piece's type checks from `to`.
        let mut checkers = if parent.check_squares[check_pattern(m.moved_piece_after())].test(to) {
            Bitboard::from_square(to)
        } else {
            Bitboard::EMPTY
        };

        // Discovered check (board moves only): the from-square singly blocks one
        // of the mover's sliders aimed at the enemy king, and the move leaves
        // that ray.
        if let Some(eks) = parent.enemy_king
            && !m.is_drop()
            && parent.blockers(mover.flip()).test(m.from_sq())
            && !aligned(eks, m.from_sq(), to)
        {
            let from = m.from_sq();
            let occ = board.occupied();
            let (df, dr) =
                ray_dir(eks, from).expect("a blocker for the enemy king is aligned with it");
            // Orthogonal vs diagonal ray → rook- vs bishop-shaped slider.
            let slider = if df != 0 && dr != 0 {
                crate::bitboard::bishop_attacks(eks, occ)
            } else {
                crate::bitboard::rook_attacks(eks, occ)
            };
            checkers |= slider & crate::bitboard::ray_toward(eks, from) & board.pieces_color(mover);
        }

        checkers
    }

    /// True iff the side to move's king is currently attacked
    /// (`Position::in_check`).
    pub fn in_check(&self) -> bool {
        self.check_info().in_check
    }

    /// True iff `sq` is attacked by any piece of `attacker`, with `discount`
    /// treated as empty — `effected_to(attacker, sq, discount)`.
    ///
    /// Removing `discount` models the moving king vacating its from-square: it
    /// drops the king as a defender and reveals any enemy slider the king was
    /// blocking.
    pub fn is_attacked_discounting(&self, sq: Square, attacker: Color, discount: Square) -> bool {
        let mut board = *self.board();
        board.set(discount, None);
        is_attacked_by(&board, sq, attacker)
    }

    /// True iff playing `m` would leave the opponent's king in check —
    /// `Position::gives_check`, covering direct checks, discovered checks and
    /// checking drops. If `m` captures the opponent's king — a pseudo-legal
    /// probe move, never a real one — there is no king left to check and the
    /// result is `false`.
    pub fn gives_check(&self, m: Move) -> bool {
        let ci = self.check_info();
        let to = m.to_sq();

        if ci.enemy_king == Some(to) {
            return false;
        }

        // Direct check: a piece of the moved type, on `to`, attacks the king.
        if ci.check_squares[check_pattern(m.moved_piece_after())].test(to) {
            return true;
        }

        // Discovered check: board moves only. `from` must singly block one of
        // our sliders from the enemy king, and the move must leave that ray.
        if m.is_drop() {
            return false;
        }
        let Some(eks) = ci.enemy_king else {
            return false;
        };
        let from = m.from_sq();
        let enemy = self.side_to_move().flip();
        ci.blockers[enemy.index()].test(from) && !aligned(eks, from, to)
    }

    /// True iff `m` gives a **direct** check by the moved piece — the
    /// quiet-ordering term `check_squares(type_of(moved_piece(m))) & to`.
    /// Computed against the occupancy *before* the move, so a slider whose
    /// vacated from-square lay on the ray does not count, and discovered checks
    /// are not detected.
    pub fn gives_direct_check(&self, m: Move) -> bool {
        let ci = self.check_info();
        ci.check_squares[check_pattern(m.moved_piece_after())].test(m.to_sq())
    }

    /// Snapshot the cached `checkSquares` table by value into a
    /// [`CheckSquares`].
    pub fn check_squares(&self) -> CheckSquares {
        CheckSquares {
            table: self.check_info().check_squares,
        }
    }

    /// True iff `m` leaves the mover's own king out of check — the reference
    /// `Position::legal`. Repetition-blind, like the reference; uchifuzume is
    /// enforced at generation instead, so no drop-pawn-mate ever reaches this
    /// predicate.
    ///
    /// **Contract.** `m` must come from a search move generator matching the
    /// current check state (evasions when in check, captures / quiets /
    /// non-evasions when not), or have passed [`Position::pseudo_legal`]. Both
    /// restrict an in-check move to capture-the-checker-or-interpose, which is
    /// what lets the drop and board-move arms below skip re-testing that.
    pub fn is_legal(&self, m: Move) -> bool {
        let us = self.side_to_move();

        // King move: unattacked destination with the from-square vacated.
        if !m.is_drop() && m.moved_piece_after().kind == PieceKind::King {
            return !self.is_attacked_discounting(m.to_sq(), us.flip(), m.from_sq());
        }

        // A drop adds a piece and can never expose the king.
        if m.is_drop() {
            return true;
        }

        // A board move exposes the king only by moving a sole slider-blocker
        // off its pin ray.
        let (own_king, pinned) = {
            let ci = self.check_info();
            (ci.own_king, ci.blockers[us.index()])
        };
        let from = m.from_sq();
        let Some(oks) = own_king else {
            return false;
        };
        !pinned.test(from) || aligned(oks, from, m.to_sq())
    }

    /// True iff playing `m` leaves the side to move's own king unattacked — a
    /// copy-apply-scan form of [`Self::is_legal`].
    #[cfg(test)]
    fn leaves_own_king_safe(&self, m: Move) -> bool {
        let mover = self.side_to_move();
        let mut board = *self.board();
        apply_to_board(&mut board, m, mover);
        match try_find_king(&board, mover) {
            Some(king_sq) => !is_attacked_by(&board, king_sq, mover.flip()),
            None => false,
        }
    }

    /// Widen a stored 16-bit TT fragment into a full [`Move`] — the reference
    /// `Position::to_move(Move16)`. Attaches the moving-piece bits the `move16`
    /// layout drops; it does not prove legality.
    ///
    /// A non-`is_ok` fragment (`MOVE_WIN`, `from == to`) comes back verbatim as
    /// `Some` rather than folding to `None`, so the search's `tt_move.is_none()`
    /// gates agree with the reference's `!ttData.move`.
    ///
    /// The TT admits torn fragments, so unlike the reference this is total: an
    /// out-of-range field returns `None` rather than indexing a table.
    pub fn to_move(&self, fragment: NonZeroU16) -> Option<Move> {
        let m16 = fragment.get();
        // A non-zero fragment is a non-zero packed move.
        let m = Move::from_bits(m16 as u32)?;
        if !m.is_ok() {
            return Some(m);
        }
        let stm = self.side_to_move();

        // A torn fragment can carry a to-square in 81..127, which `Move::to_sq`
        // would panic on.
        let to = Square::from_index((m16 & 0x7f) as u8)?;

        if m.is_drop() {
            let kind = m.dropped_piece_kind_checked()?;
            return Some(Move::make_drop(kind, stm, to));
        }

        let from = Square::from_index(((m16 >> 7) & 0x7f) as u8)?;
        let moved = self.board().get(from)?;
        if moved.color != stm {
            return None;
        }
        if m.is_promote() {
            if is_non_promotable_piece(moved) {
                return None;
            }
            return Some(Move::make_promote(from, to, moved));
        }
        Some(Move::make(from, to, moved))
    }

    /// True iff `m` is pseudo-legal for the side to move —
    /// `pseudo_legal_s<All>`. Pseudo-legal still allows a king suicide; it is
    /// the pre-`do_move` guard for a TT or killer move, deciding whether the
    /// fragment is even well-shaped for this position.
    ///
    /// `ALL` is the `GenerateAllLegalMoves` flag, widening which non-promotions
    /// are banned. Always `false` for a non-`is_ok` move, and total on any
    /// well-formed move.
    pub fn pseudo_legal<const ALL: bool>(&self, m: Move) -> bool {
        // Also keeps `moved_piece_after` below off the sentinel bit patterns.
        if !m.is_ok() {
            return false;
        }
        let us = self.side_to_move();
        let to = m.to_sq();
        let board = self.board();

        if m.is_drop() {
            let Some(pr) = m.dropped_piece_kind_checked() else {
                return false;
            };
            if m.moved_piece_after() != Piece::new(pr, us) {
                return false;
            }
            if board.get(to).is_some() || self.hand(us).count(pr) == 0 {
                return false;
            }
            // In check: the drop must interpose on the single checker's ray;
            // double check rejects every drop.
            let (in_check, checkers, own_king) = {
                let ci = self.check_info();
                (ci.in_check, ci.checkers, ci.own_king)
            };
            if in_check {
                if checkers.popcount() != 1 {
                    return false;
                }
                let checksq = checkers.squares().next().unwrap();
                let Some(oks) = own_king else {
                    return false;
                };
                if !between_set(checksq, oks).test(to) {
                    return false;
                }
            }
            if pr == PieceKind::Pawn && !self.legal_pawn_drop(us, to) {
                return false;
            }
            return true;
        }

        let pc = match board.get(m.from_sq()) {
            Some(p) if p.color == us => p,
            _ => return false,
        };
        if !attacks_bb(m.from_sq(), pc, board.occupied()).test(to) {
            return false;
        }
        if board.get(to).is_some_and(|t| t.color == us) {
            return false;
        }

        if m.is_promote() {
            if is_non_promotable_piece(pc) {
                return false;
            }
            let Some(promoted) = Piece::promoted(pc.kind, pc.color) else {
                return false;
            };
            if m.moved_piece_after() != promoted {
                return false;
            }
        } else {
            if m.moved_piece_after() != pc {
                return false;
            }
            // Non-promotion bans (`pseudo_legal_s`'s `All` switch).
            if ALL {
                // Pawn / lance may not sit un-promoted on the last rank.
                if matches!(pc.kind, PieceKind::Pawn | PieceKind::Lance) && !pc.promoted {
                    let last_rank = if us == Color::Black { 0 } else { 8 };
                    if to.rank() == last_rank {
                        return false;
                    }
                }
            } else {
                match (pc.kind, pc.promoted) {
                    // Pawn: no un-promoted move into the enemy field.
                    (PieceKind::Pawn, false) if is_in_promotion_zone(to, us) => return false,
                    // Lance: no un-promoted move into the enemy first two ranks.
                    (PieceKind::Lance, false) => {
                        let banned = if us == Color::Black {
                            to.rank() <= 1
                        } else {
                            to.rank() >= 7
                        };
                        if banned {
                            return false;
                        }
                    }
                    // Bishop / rook: no un-promoted move touching the enemy field
                    // (from or to).
                    (PieceKind::Bishop, false) | (PieceKind::Rook, false)
                        if is_in_promotion_zone(m.from_sq(), us)
                            || is_in_promotion_zone(to, us) =>
                    {
                        return false;
                    }
                    _ => {}
                }
            }
        }

        // King moves fall through: their suicide check is [`Self::is_legal`]'s.
        if pc.kind != PieceKind::King {
            let (in_check, checkers, own_king) = {
                let ci = self.check_info();
                (ci.in_check, ci.checkers, ci.own_king)
            };
            if in_check {
                if checkers.popcount() > 1 {
                    return false;
                }
                let checksq = checkers.squares().next().unwrap();
                let Some(oks) = own_king else {
                    return false;
                };
                let target = between_set(checksq, oks) | Bitboard::from_square(checksq);
                if !target.test(to) {
                    return false;
                }
            }
        }

        true
    }

    /// The reference `legal_pawn_drop(us, to)`: a pawn drop on `to` is legal
    /// iff it is not nifu (二歩 — no own un-promoted pawn already on the file)
    /// and not uchifuzume (打ち歩詰め — an unanswerable drop-pawn-mate). Reuses the
    /// same drop-pawn-mate probe the generators use
    /// ([`Self::pawn_drop_is_uchifuzume`]), fired only when the dropped pawn
    /// would actually attack the enemy king.
    fn legal_pawn_drop(&self, us: Color, to: Square) -> bool {
        let board = self.board();
        // Nifu: an own un-promoted pawn already stands on this file.
        for rank in 0..Square::RANKS {
            let sq = Square::new(to.file(), rank).unwrap();
            if let Some(p) = board.get(sq)
                && p.color == us
                && p.kind == PieceKind::Pawn
                && !p.promoted
            {
                return false;
            }
        }
        // Uchifuzume: only possible when the dropped pawn checks the enemy king,
        // i.e. `to` is the unique square from which our pawn attacks that king.
        if let Some(ek) = try_find_king(board, us.flip()) {
            // The range check is the whole bound, so the cast is cheaper here
            // than `checked_add_signed`'s overflow test.
            let dr: i16 = if us == Color::Black { 1 } else { -1 };
            let r = ek.rank() as i16 + dr;
            if (0..Square::RANKS as i16).contains(&r)
                && Square::new(ek.file(), r as u8) == Some(to)
                && self.pawn_drop_is_uchifuzume(to)
            {
                return false;
            }
        }
        true
    }

    /// Append the pseudo-legal `CAPTURES` candidates to `out`
    /// (`generate_general<CAPTURES>`). No drops, and no non-capturing pawn
    /// promotion — that is `CAPTURES_PRO_PLUS`.
    pub fn generate_captures<const ALL: bool, S: MoveSink>(&self, out: &mut S) {
        let board = self.board();
        let stm = self.side_to_move();
        emit_group::<PawnG, ALL, _>(board, stm, Target::Captures, out);
        emit_group::<LanceG, ALL, _>(board, stm, Target::Captures, out);
        emit_group::<KnightG, ALL, _>(board, stm, Target::Captures, out);
        emit_group::<SilverG, ALL, _>(board, stm, Target::Captures, out);
        emit_group::<BishopRookG, ALL, _>(board, stm, Target::Captures, out);
        emit_group::<GoldHdkG<true>, ALL, _>(board, stm, Target::Captures, out);
    }

    /// Append the pseudo-legal `QUIETS` candidates to `out`
    /// (`generate_general<QUIETS>`) — piece moves onto empty squares, then
    /// every drop. Non-capturing pawn promotions belong here, not to
    /// [`Position::generate_captures`], so the two generators partition the
    /// destinations with no overlap.
    pub fn generate_quiets<const ALL: bool, S: MoveSink>(&self, out: &mut S) {
        let board = self.board();
        let stm = self.side_to_move();
        emit_group::<PawnG, ALL, _>(board, stm, Target::Quiets, out);
        emit_group::<LanceG, ALL, _>(board, stm, Target::Quiets, out);
        emit_group::<KnightG, ALL, _>(board, stm, Target::Quiets, out);
        emit_group::<SilverG, ALL, _>(board, stm, Target::Quiets, out);
        emit_group::<BishopRookG, ALL, _>(board, stm, Target::Quiets, out);
        emit_group::<GoldHdkG<true>, ALL, _>(board, stm, Target::Quiets, out);
        self.emit_drops(out);
    }

    /// Append the pseudo-legal `EVASIONS` candidates to `out`
    /// (`generate_evasions`): king moves first, then — on a single check — the
    /// non-king moves restricted to capture-or-interpose, then interposition
    /// drops. [`Position::is_legal`] removes the remaining suicide king steps.
    ///
    /// **Entry contract:** the side to move is in check.
    pub fn generate_evasions<const ALL: bool, S: MoveSink>(&self, out: &mut S) {
        let board = self.board();
        let stm = self.side_to_move();

        let (ksq, checkers) = {
            let ci = self.check_info();
            debug_assert!(
                ci.in_check,
                "generate_evasions requires the side to move to be in check"
            );
            (ci.own_king, ci.checkers)
        };
        let Some(ksq) = ksq else {
            return;
        };
        let king = board.get(ksq).unwrap();

        // sliderAttacks: the union of every checker's attack rays, so the king
        // cannot step onto a still-attacked square. Accumulated under the
        // current occupancy rather than the reference's king-removed one, so a
        // ray stops at the king and the square directly behind it survives this
        // mask; that step is a suicide, which `is_legal` rejects anyway, leaving
        // both forms with the same legal king moves in the same order.
        let occ = board.occupied();
        let mut slider_attacks = Bitboard::empty();
        for checksq in checkers.squares() {
            let cp = board
                .get(checksq)
                .expect("a checker square holds an enemy piece");
            slider_attacks |= attacks_bb(checksq, cp, occ);
        }

        let king_targets = reachable(board, ksq, king, Target::BlockOrCapture) & !slider_attacks;
        for to in king_targets.squares() {
            push_plain(ksq, to, king, out);
        }

        // Double check: only king moves evade.
        if checkers.popcount() >= 2 {
            return;
        }

        let checksq = checkers
            .squares()
            .next()
            .expect("in check implies at least one checker");
        let target1 = crate::bitboard::between(checksq, ksq); // interposition squares
        let target2 = target1 | Bitboard::from_square(checksq); // + capture the checker

        // The gold group excludes the king, which was emitted above.
        emit_group_masked::<PawnG, ALL, _>(board, stm, Target::BlockOrCapture, target2, out);
        emit_group_masked::<LanceG, ALL, _>(board, stm, Target::BlockOrCapture, target2, out);
        emit_group_masked::<KnightG, ALL, _>(board, stm, Target::BlockOrCapture, target2, out);
        emit_group_masked::<SilverG, ALL, _>(board, stm, Target::BlockOrCapture, target2, out);
        emit_group_masked::<BishopRookG, ALL, _>(board, stm, Target::BlockOrCapture, target2, out);
        emit_group_masked::<GoldHdkG<false>, ALL, _>(
            board,
            stm,
            Target::BlockOrCapture,
            target2,
            out,
        );

        self.emit_drops_masked(target1, out);
    }

    /// Append the pseudo-legal `NON_EVASIONS` candidates to `out`
    /// (`generate_general<NON_EVASIONS>`). The single target `~pieces(Us)`
    /// interleaves captures and quiets per piece and per destination;
    /// concatenating [`Position::generate_captures`] and
    /// [`Position::generate_quiets`] would put every capture first and change
    /// which move the root search sees as its first legal one.
    pub fn generate_non_evasions<const ALL: bool, S: MoveSink>(&self, out: &mut S) {
        let board = self.board();
        let stm = self.side_to_move();
        emit_group::<PawnG, ALL, _>(board, stm, Target::BlockOrCapture, out);
        emit_group::<LanceG, ALL, _>(board, stm, Target::BlockOrCapture, out);
        emit_group::<KnightG, ALL, _>(board, stm, Target::BlockOrCapture, out);
        emit_group::<SilverG, ALL, _>(board, stm, Target::BlockOrCapture, out);
        emit_group::<BishopRookG, ALL, _>(board, stm, Target::BlockOrCapture, out);
        emit_group::<GoldHdkG<true>, ALL, _>(board, stm, Target::BlockOrCapture, out);
        self.emit_drops(out);
    }

    /// Append every legal move for the side to move to `out` — the reference
    /// `generate<LEGAL_ALL>`. The buffer is **not** cleared first, so a caller
    /// may reuse it across calls.
    ///
    /// Repetition-blind, like the reference: a repetition makes the game drawn
    /// rather than the move illegal, and the search scores it. Uchifuzume and
    /// nifu are excluded at drop generation instead.
    pub fn generate_legal_all(&self, out: &mut Vec<Move>) {
        let mut pseudo: Vec<ExtMove> = Vec::with_capacity(64);
        self.generate_legal_all_with(&mut pseudo, out);
    }

    /// [`Position::generate_legal_all`] filtering through the caller's `pseudo`
    /// buffer, which it empties first: a caller generating position after
    /// position — replaying a game, walking a move list — takes the buffer once
    /// instead of once per position.
    pub fn generate_legal_all_with(&self, pseudo: &mut Vec<ExtMove>, out: &mut Vec<Move>) {
        pseudo.clear();
        if self.in_check() {
            self.generate_evasions::<true, _>(pseudo);
        } else {
            self.generate_non_evasions::<true, _>(pseudo);
        }
        for em in pseudo.iter() {
            if self.is_legal(em.mv) {
                out.push(em.mv);
            }
        }
    }

    /// Emit the pseudo-legal drops on empty squares in `GenerateDropMoves`
    /// order: pawn drops first, then the other kinds in rank bands.
    fn emit_drops<S: MoveSink>(&self, out: &mut S) {
        self.emit_drops_masked(ALL_SQUARES, out);
    }

    /// [`Position::emit_drops`] with the empty-square drop target additionally
    /// intersected with `restrict` — the reference `target1` the evasion
    /// generator threads in. Because `restrict` only removes squares, the
    /// emission stays a subsequence of the unrestricted one.
    fn emit_drops_masked<S: MoveSink>(&self, restrict: Bitboard, out: &mut S) {
        use crate::bitboard::rank_mask;

        let board = self.board();
        let stm = self.side_to_move();
        let hand = self.hand(stm);

        let base = restrict & !board.occupied();

        let (back_rank, second_rank): (u8, u8) = if stm == Color::Black { (0, 1) } else { (8, 7) };

        // Pawn drops: empty, not the last rank, not a nifu file, and not
        // uchifuzume. `is_legal` is uchifuzume-blind, so a pawn-drop-mate
        // emitted here would reach the caller as an illegal move.
        if hand.count(PieceKind::Pawn) > 0 {
            // Nifu (二歩): a promoted pawn lives in the GOLD slot and does not
            // block its file.
            let own_pawns = board.pieces_pattern(stm, crate::board::pat::PAWN);
            let mut pawn_target = base & crate::bitboard::pawn_drop_mask(stm, own_pawns);

            // A dropped pawn checks only the square directly ahead of it, so the
            // one square it could ever mate from is the one directly behind the
            // enemy king along our line of advance. Probing just that square
            // keeps uchifuzume at one mate probe per node.
            let uchi_candidate = try_find_king(board, stm.flip()).and_then(|ek| {
                let dr: i16 = if stm == Color::Black { 1 } else { -1 };
                let r = ek.rank() as i16 + dr;
                if (0..Square::RANKS as i16).contains(&r) {
                    Square::new(ek.file(), r as u8)
                } else {
                    None
                }
            });
            if let Some(c) = uchi_candidate
                && pawn_target.test(c)
                && self.pawn_drop_is_uchifuzume(c)
            {
                pawn_target.clear(c);
            }

            for sq in pawn_target.squares() {
                out.push(ExtMove {
                    mv: Move::make_drop(PieceKind::Pawn, stm, sq),
                    value: 0,
                });
            }
        }

        // The other kinds go out in rank bands, so that lance and knight are
        // excluded from the ranks on which they would be stuck.
        let mut drops_buf = [PieceKind::Knight; DROP_ORDER.len()];
        let mut drops_len = 0usize;
        for &kind in &DROP_ORDER {
            if hand.count(kind) > 0 {
                drops_buf[drops_len] = kind;
                drops_len += 1;
            }
        }
        let drops = &drops_buf[..drops_len];
        if drops.is_empty() {
            return;
        }
        // The reference's `nextToKnight` / `nextToLance`: an index just past the
        // leading knight / knight+lance entries.
        let next_to_knight = usize::from(drops.first() == Some(&PieceKind::Knight));
        let next_to_lance =
            next_to_knight + usize::from(drops.get(next_to_knight) == Some(&PieceKind::Lance));

        if next_to_lance == 0 {
            // No lance or knight in hand: every kind goes on every empty square.
            for sq in base.squares() {
                for &kind in drops {
                    out.push(ExtMove {
                        mv: Move::make_drop(kind, stm, sq),
                        value: 0,
                    });
                }
            }
            return;
        }

        // Band 1 — own back rank: neither lance nor knight may sit there.
        // Each band skips a prefix counted off `drops` itself, so the count can
        // never run past the end; `skip` says that to the compiler, where a
        // range expression would leave a check in the square loop.
        for sq in (base & rank_mask(back_rank)).squares() {
            for &kind in drops.iter().skip(next_to_lance) {
                out.push(ExtMove {
                    mv: Move::make_drop(kind, stm, sq),
                    value: 0,
                });
            }
        }
        // Band 2 — own second rank: lance too, but not knight.
        for sq in (base & rank_mask(second_rank)).squares() {
            for &kind in drops.iter().skip(next_to_knight) {
                out.push(ExtMove {
                    mv: Move::make_drop(kind, stm, sq),
                    value: 0,
                });
            }
        }
        // Band 3 — the remaining ranks: every kind.
        let band3 = base & !(rank_mask(back_rank) | rank_mask(second_rank));
        for sq in band3.squares() {
            for &kind in drops {
                out.push(ExtMove {
                    mv: Move::make_drop(kind, stm, sq),
                    value: 0,
                });
            }
        }
    }

    /// An 81-square band-scanning form of [`Position::emit_drops_masked`].
    #[cfg(test)]
    fn emit_drops_masked_scan(&self, restrict: Bitboard, out: &mut Vec<Move>) {
        let board = self.board();
        let stm = self.side_to_move();
        let hand = self.hand(stm);

        if hand.count(PieceKind::Pawn) > 0 {
            let nifu_file = nifu_blocked_files(board, stm);
            let last_rank = if stm == Color::Black { 0 } else { 8 };

            let uchi_candidate = try_find_king(board, stm.flip()).and_then(|ek| {
                let dr: i16 = if stm == Color::Black { 1 } else { -1 };
                let r = ek.rank() as i16 + dr;
                if (0..Square::RANKS as i16).contains(&r) {
                    Square::new(ek.file(), r as u8)
                } else {
                    None
                }
            });

            for index in 0..Square::COUNT as u8 {
                let sq = Square::from_index(index).unwrap();
                if restrict.test(sq)
                    && board.get(sq).is_none()
                    && sq.rank() != last_rank
                    && !nifu_file[sq.file() as usize]
                    && !(Some(sq) == uchi_candidate && self.pawn_drop_is_uchifuzume(sq))
                {
                    out.push(Move::make_drop(PieceKind::Pawn, stm, sq));
                }
            }
        }

        let mut drops_buf = [PieceKind::Knight; DROP_ORDER.len()];
        let mut drops_len = 0usize;
        for &kind in &DROP_ORDER {
            if hand.count(kind) > 0 {
                drops_buf[drops_len] = kind;
                drops_len += 1;
            }
        }
        let drops = &drops_buf[..drops_len];
        if drops.is_empty() {
            return;
        }
        let next_to_knight = usize::from(drops.first() == Some(&PieceKind::Knight));
        let next_to_lance =
            next_to_knight + usize::from(drops.get(next_to_knight) == Some(&PieceKind::Lance));

        let (back_rank, second_rank): (u8, u8) = if stm == Color::Black { (0, 1) } else { (8, 7) };
        let in_band3 = |rank: u8| {
            if stm == Color::Black {
                rank >= 2
            } else {
                rank <= 6
            }
        };

        if next_to_lance == 0 {
            for index in 0..Square::COUNT as u8 {
                let sq = Square::from_index(index).unwrap();
                if restrict.test(sq) && board.get(sq).is_none() {
                    for &kind in drops {
                        out.push(Move::make_drop(kind, stm, sq));
                    }
                }
            }
            return;
        }

        for index in 0..Square::COUNT as u8 {
            let sq = Square::from_index(index).unwrap();
            if sq.rank() == back_rank && restrict.test(sq) && board.get(sq).is_none() {
                for &kind in &drops[next_to_lance..] {
                    out.push(Move::make_drop(kind, stm, sq));
                }
            }
        }
        for index in 0..Square::COUNT as u8 {
            let sq = Square::from_index(index).unwrap();
            if sq.rank() == second_rank && restrict.test(sq) && board.get(sq).is_none() {
                for &kind in &drops[next_to_knight..] {
                    out.push(Move::make_drop(kind, stm, sq));
                }
            }
        }
        for index in 0..Square::COUNT as u8 {
            let sq = Square::from_index(index).unwrap();
            if in_band3(sq.rank()) && restrict.test(sq) && board.get(sq).is_none() {
                for &kind in drops {
                    out.push(Move::make_drop(kind, stm, sq));
                }
            }
        }
    }

    /// True iff dropping a side-to-move pawn on `sq` is uchifuzume (打ち歩詰め)
    /// — the unanswerable pawn-drop mate the rules forbid.
    fn pawn_drop_is_uchifuzume(&self, sq: Square) -> bool {
        let m = Move::make_drop(PieceKind::Pawn, self.side_to_move(), sq);
        crate::movegen::drop_is_uchifuzume(self, m)
    }
}

/// Copy-apply-scan forms of the three predicates, derived independently of the
/// cached check info.
#[cfg(test)]
impl Position {
    /// Apply `m` to a scratch board and test the enemy king against the full
    /// attacker scan. A moved king is left out of the attackers: under the
    /// reference's rule a king gives no direct check, which only matters for
    /// the pseudo-legal (and illegal) king steps next to the enemy king.
    pub(crate) fn gives_check_reference(&self, m: Move) -> bool {
        let mover = self.side_to_move();
        let mut board = *self.board();
        apply_to_board(&mut board, m, mover);
        match try_find_king(&board, mover.flip()) {
            Some(king_sq) => {
                let mut attackers = crate::movegen::attackers_bb(&board, king_sq, mover);
                if m.moved_piece_after().kind == PieceKind::King {
                    attackers &= !Bitboard::from_square(m.to_sq());
                }
                !attackers.is_empty()
            }
            None => false,
        }
    }

    /// Does a piece of the moved type, standing on `to`, attack the enemy king
    /// under the pre-move occupancy? Never for a king, by the reference's rule.
    pub(crate) fn gives_direct_check_reference(&self, m: Move) -> bool {
        let board = self.board();
        let stm = self.side_to_move();
        let Some(eks) = try_find_king(board, stm.flip()) else {
            return false;
        };
        let piece = m.moved_piece_after();
        if piece.kind == PieceKind::King {
            return false;
        }
        let to = m.to_sq();
        let dr_sign = dr_sign_for(piece.color);
        let (steps, slides) = movement(piece);
        for &(df, dr) in steps {
            if step_signed(to, df, dr * dr_sign) == Some(eks) {
                return true;
            }
        }
        for &(df, dr) in slides {
            let mut cur = to;
            loop {
                cur = match step_signed(cur, df, dr * dr_sign) {
                    Some(s) => s,
                    None => break,
                };
                if cur == eks {
                    return true;
                }
                if board.get(cur).is_some() {
                    break;
                }
            }
        }
        false
    }

    /// Apply `m` to a scratch board and test that the mover's own king is not
    /// left in check.
    pub(crate) fn is_legal_reference(&self, m: Move) -> bool {
        let mover = self.side_to_move();
        let mut board = *self.board();
        apply_to_board(&mut board, m, mover);
        match try_find_king(&board, mover) {
            Some(king_sq) => !is_attacked_by(&board, king_sq, mover.flip()),
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::test_text::format_usi_move;
    use crate::text::test_text::parse_sfen_str as parse_sfen;

    fn pos(sfen: &str) -> Position {
        parse_sfen(sfen).expect("valid SFEN")
    }

    fn unwrap_ext(v: Vec<ExtMove>) -> Vec<Move> {
        v.into_iter().map(|e| e.mv).collect()
    }

    /// The special moves are refused at the check's entry, out of check and
    /// in it, so a caller that hands one over by mistake gets `false` rather
    /// than a read of the board through the sentinel's bits. A table entry that
    /// holds no move has no `Move` to hand over: it reads as `None`.
    #[test]
    fn pseudo_legal_refuses_every_special_move() {
        let quiet = Position::startpos();
        let in_check = pos("4k4/9/9/9/9/9/9/4r4/4K4 b - 1");
        assert!(in_check.in_check());
        for p in [&quiet, &in_check] {
            for m in [Move::null(), Move::resign(), Move::win()] {
                assert!(!p.pseudo_legal::<false>(m), "{m:?}");
                assert!(!p.pseudo_legal::<true>(m), "{m:?}");
            }
        }
    }

    fn captures(p: &Position) -> Vec<Move> {
        let mut v = Vec::new();
        p.generate_captures::<false, _>(&mut v);
        unwrap_ext(v)
    }

    fn captures_all(p: &Position) -> Vec<Move> {
        let mut v = Vec::new();
        p.generate_captures::<true, _>(&mut v);
        unwrap_ext(v)
    }

    fn quiets_all(p: &Position) -> Vec<Move> {
        let mut v = Vec::new();
        p.generate_quiets::<true, _>(&mut v);
        unwrap_ext(v)
    }

    fn legal_captures(p: &Position) -> Vec<Move> {
        captures(p).into_iter().filter(|&m| p.is_legal(m)).collect()
    }

    fn evasions(p: &Position) -> Vec<Move> {
        let mut v = Vec::new();
        p.generate_evasions::<false, _>(&mut v);
        unwrap_ext(v)
    }

    fn legal_moves(p: &Position) -> Vec<Move> {
        let mut v = Vec::new();
        p.generate_legal_all(&mut v);
        v
    }

    fn usi(moves: &[Move]) -> Vec<String> {
        moves.iter().map(|&m| format_usi_move(m)).collect()
    }

    const FIXTURE_SFENS: &[&str] = &[
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        "4k4/9/4r4/9/9/9/4K3B/9/9 b RG2gs2n3p 1",
        "k8/1P7/G8/1N2P4/9/9/9/9/8K b 2PG2pg 1",
        "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
        "4k4/3P3+PL/2N2PR2/1L2BNS2/4N4/9/9/9/4K4 b - 1",
        "9/4k4/9/9/9/9/9/4K4/9 b 9P9p 1",
    ];

    /// Deterministic xorshift64*, so a failing playout replays.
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
        fn pick(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// Whether the position is in check after `m` is played, via a
    /// `do_move`/`undo_move` round trip so it shares no code with
    /// `gives_check`'s bare-board application.
    fn gives_check_oracle(p: &Position, m: Move) -> bool {
        let mut scratch = p.clone();
        let undo = scratch.do_move(m);
        let checked = scratch.in_check();
        scratch.undo_move(m, undo);
        checked
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn gives_check_matches_oracle_over_random_playouts() {
        const MIN_PLIES: usize = 30;
        for (fi, sfen) in FIXTURE_SFENS.iter().enumerate() {
            let mut p = pos(sfen);
            let mut rng = Rng(0xD1B5_4A32_D192_ED03 ^ (fi as u64).wrapping_add(1));
            let mut stack: Vec<(Move, crate::position::Undo)> = Vec::new();
            let mut plies = 0usize;
            while plies < MIN_PLIES {
                let legal = legal_moves(&p);
                if legal.is_empty() {
                    while let Some((m, u)) = stack.pop() {
                        p.undo_move(m, u);
                    }
                    continue;
                }
                for &m in &legal {
                    assert_eq!(
                        p.gives_check(m),
                        gives_check_oracle(&p, m),
                        "fixture {fi} ply {plies}: gives_check disagrees with oracle for {}",
                        format_usi_move(m),
                    );
                }
                let m = legal[rng.pick(legal.len())];
                let u = p.do_move(m);
                stack.push((m, u));
                plies += 1;
            }
        }
    }

    /// Every pseudo-legal move the generators can emit at `p`, across both `all`
    /// settings, concatenated.
    fn all_generator_moves(p: &Position) -> Vec<Move> {
        fn one<const ALL: bool>(p: &Position, ext: &mut Vec<ExtMove>) {
            p.generate_captures::<ALL, _>(ext);
            p.generate_quiets::<ALL, _>(ext);
            if p.in_check() {
                p.generate_evasions::<ALL, _>(ext);
            }
            p.generate_non_evasions::<ALL, _>(ext);
        }
        let mut ext: Vec<ExtMove> = Vec::new();
        one::<false>(p, &mut ext);
        one::<true>(p, &mut ext);
        let mut v = unwrap_ext(ext);
        p.generate_legal_all(&mut v);
        v
    }

    /// The moves `is_legal`'s contract admits at `p`. Outside this set it may
    /// legitimately disagree with the copy-apply-scan form — a
    /// non-check-resolving in-check drop, say — so the test must not exercise it
    /// there.
    fn is_legal_contract_moves(p: &Position) -> Vec<Move> {
        fn one<const ALL: bool>(p: &Position, ext: &mut Vec<ExtMove>) {
            if p.in_check() {
                p.generate_evasions::<ALL, _>(ext);
            } else {
                p.generate_captures::<ALL, _>(ext);
                p.generate_quiets::<ALL, _>(ext);
                p.generate_non_evasions::<ALL, _>(ext);
            }
        }
        let mut ext: Vec<ExtMove> = Vec::new();
        one::<false>(p, &mut ext);
        one::<true>(p, &mut ext);
        let mut v = unwrap_ext(ext);
        // The TT-widened candidates the search validates through `pseudo_legal`
        // before calling `is_legal`.
        for m in all_generator_moves(p) {
            if p.pseudo_legal::<false>(m) || p.pseudo_legal::<true>(m) {
                v.push(m);
            }
        }
        v
    }

    /// `is_legal` is exercised only over its contract set (see
    /// [`is_legal_contract_moves`]).
    #[cfg_attr(miri, ignore)]
    #[test]
    fn cached_check_info_predicates_match_scratch_oracles_over_playouts() {
        const MIN_PLIES: usize = 30;
        for (fi, sfen) in FIXTURE_SFENS.iter().enumerate() {
            let mut p = pos(sfen);
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (fi as u64).wrapping_add(1));
            let mut stack: Vec<(Move, crate::position::Undo)> = Vec::new();
            let mut plies = 0usize;
            while plies < MIN_PLIES {
                for &m in &all_generator_moves(&p) {
                    assert_eq!(
                        p.gives_check(m),
                        p.gives_check_reference(m),
                        "fixture {fi} ply {plies}: gives_check mismatch for {}",
                        format_usi_move(m),
                    );
                    assert_eq!(
                        p.gives_direct_check(m),
                        p.gives_direct_check_reference(m),
                        "fixture {fi} ply {plies}: gives_direct_check mismatch for {}",
                        format_usi_move(m),
                    );
                }
                for &m in &is_legal_contract_moves(&p) {
                    assert_eq!(
                        p.is_legal(m),
                        p.is_legal_reference(m),
                        "fixture {fi} ply {plies}: is_legal mismatch for {}",
                        format_usi_move(m),
                    );
                }

                let legal = legal_moves(&p);
                if legal.is_empty() {
                    while let Some((m, u)) = stack.pop() {
                        p.undo_move(m, u);
                    }
                    continue;
                }
                let m = legal[rng.pick(legal.len())];
                let u = p.do_move(m);
                stack.push((m, u));
                plies += 1;
            }
        }
    }

    #[test]
    fn in_check_true_only_when_king_attacked() {
        // A white rook on the 5-file, then the same board with it one file over.
        let checked = pos("4r4/9/9/9/9/9/9/9/4K4 b - 1");
        assert!(checked.in_check());
        let quiet = pos("3r5/9/9/9/9/9/9/9/4K4 b - 1");
        assert!(!quiet.in_check());
    }

    #[test]
    fn is_legal_agrees_with_legal_set_for_pin_and_king_step() {
        // Black king 5a, black silver 5b, white rook 5i on the open 5-file, so
        // the silver is pinned.
        let p = pos("4K3k/4S4/9/9/9/9/9/9/4r4 b - 1");
        let legal: std::collections::HashSet<Move> = legal_moves(&p).into_iter().collect();

        let silver = Piece::new(PieceKind::Silver, Color::Black);
        let off_ray = Move::make(
            Square::new(4, 1).unwrap(),
            Square::new(3, 2).unwrap(),
            silver,
        );
        assert!(
            !p.is_legal(off_ray),
            "moving the pinned silver off the file must be illegal"
        );
        assert!(!legal.contains(&off_ray));

        let king = Piece::new(PieceKind::King, Color::Black);
        let king_step = Move::make(Square::new(4, 0).unwrap(), Square::new(5, 0).unwrap(), king);
        assert!(p.is_legal(king_step), "a safe king step must be legal");
        assert!(legal.contains(&king_step));
    }

    #[test]
    fn pawn_capture_in_zone_is_promotion_only() {
        // Black pawn 5c captures a white pawn 5b, inside the zone.
        let p = pos("k8/4p4/4P4/9/9/9/9/9/8K b - 1");
        let caps = captures(&p);
        assert_eq!(caps.len(), 1, "expected one capture, got {:?}", usi(&caps));
        assert!(
            caps[0].is_promote(),
            "pawn capture into zone must promote: {:?}",
            usi(&caps)
        );
        assert_eq!(format_usi_move(caps[0]), "5c5b+");
    }

    #[test]
    fn lance_capture_on_enemy_second_rank_is_promotion_only() {
        // Black lance 5d captures a white piece on the enemy second rank.
        let p = pos("k8/4p4/9/4L4/9/9/9/9/8K b - 1");
        let caps = captures(&p);
        assert_eq!(caps.len(), 1, "got {:?}", usi(&caps));
        assert!(caps[0].is_promote());
        assert_eq!(format_usi_move(caps[0]), "5d5b+");
    }

    #[test]
    fn lance_capture_on_enemy_third_rank_keeps_both_variants() {
        // Black lance 5e captures a white piece on the enemy third rank.
        let p = pos("k8/9/4p4/9/4L4/9/9/9/8K b - 1");
        let caps = captures(&p);
        assert_eq!(usi(&caps), vec!["5e5c+".to_string(), "5e5c".to_string()]);
    }

    #[test]
    fn all_pawn_capture_in_zone_adds_nonpromotion() {
        // The `pawn_capture_in_zone_is_promotion_only` position, on the enemy
        // second rank rather than the last.
        let p = pos("k8/4p4/4P4/9/9/9/9/9/8K b - 1");
        assert_eq!(usi(&captures(&p)), vec!["5c5b+".to_string()]);
        assert_eq!(
            usi(&captures_all(&p)),
            vec!["5c5b+".to_string(), "5c5b".to_string()],
            "all-mode adds the pawn non-promotion",
        );
    }

    #[test]
    fn all_lance_capture_on_enemy_second_rank_adds_nonpromotion() {
        // The `lance_capture_on_enemy_second_rank_is_promotion_only` position;
        // `all` narrows the suppression to the last rank alone.
        let p = pos("k8/4p4/9/4L4/9/9/9/9/8K b - 1");
        assert_eq!(usi(&captures(&p)), vec!["5d5b+".to_string()]);
        assert_eq!(
            usi(&captures_all(&p)),
            vec!["5d5b+".to_string(), "5d5b".to_string()],
            "all-mode adds the lance non-promotion on the enemy second rank",
        );
    }

    #[test]
    fn all_pawn_last_rank_push_is_still_promotion_only() {
        // A Black pawn pushing onto the last rank, where a non-promotion would
        // be a stuck pawn.
        let p = pos("k8/4P4/9/9/9/9/9/9/8K b - 1");
        let promo = "5b5a+".to_string();
        assert_eq!(
            usi(&quiets_all(&p))
                .into_iter()
                .filter(|s| s.starts_with("5b5a"))
                .collect::<Vec<_>>(),
            vec![promo],
            "last-rank pawn push stays promotion-only even in all-mode",
        );
    }

    #[test]
    fn all_bishop_promotion_interleaves_nonpromotion() {
        // Black bishop 5e, white pawn 3c on a diagonal inside the zone.
        let p = pos("k8/9/6p2/9/4B4/9/9/9/8K b - 1");
        let off: Vec<String> = usi(&captures(&p));
        let on: Vec<String> = usi(&captures_all(&p));
        assert!(
            off.contains(&"5e3c+".to_string()) && !off.contains(&"5e3c".to_string()),
            "default: promotion only, got {off:?}",
        );
        let i = on
            .iter()
            .position(|s| s == "5e3c+")
            .expect("promotion present");
        assert_eq!(
            on.get(i + 1).map(String::as_str),
            Some("5e3c"),
            "all-mode interleaves the bishop non-promotion after the promotion: {on:?}",
        );
    }

    #[test]
    fn captures_are_piece_type_major_and_carry_no_drops() {
        // Pawn-, silver- and gold-on-gold captures on files 9, 7 and 5, all
        // outside the promotion zone so each is a single non-promoting move.
        // Black also holds a pawn in hand.
        let p = pos("k8/9/9/9/p1s1g4/P1S1G4/9/9/7K1 b P 1");
        let caps = captures(&p);
        assert_eq!(
            usi(&caps),
            vec!["9f9e".to_string(), "7f7e".to_string(), "5f5e".to_string()],
            "captures must be piece-type-major with no drops",
        );
        assert!(
            caps.iter().all(|m| !m.is_drop()),
            "CAPTURES must not include drops"
        );
    }

    #[test]
    fn captures_equal_legal_captures_when_none_are_promotions() {
        let p =
            pos("l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1");
        let board = p.board();
        for &m in &captures(&p) {
            assert!(!m.is_drop());
            let victim = board.get(m.to_sq());
            assert!(
                victim.is_some_and(|v| v.color != p.side_to_move()),
                "CAPTURES move {} does not land on an enemy piece",
                format_usi_move(m),
            );
        }
        let legal: std::collections::HashSet<Move> = legal_moves(&p).into_iter().collect();
        for &m in &legal_captures(&p) {
            assert!(
                legal.contains(&m),
                "legal capture {} missing from legal set",
                format_usi_move(m)
            );
        }
    }

    #[test]
    fn evasions_are_generated_only_when_in_check() {
        let quiet = pos("4k4/9/9/9/9/9/9/9/4K4 b - 1");
        assert!(!quiet.in_check());
        let checked = pos("4r4/9/9/9/9/9/9/9/4K4 b - 1");
        assert!(checked.in_check());
        let legal_ev: Vec<Move> = evasions(&checked)
            .into_iter()
            .filter(|&m| checked.is_legal(m))
            .collect();
        assert!(
            !legal_ev.is_empty(),
            "an in-check position must have legal evasions"
        );
    }

    #[test]
    fn evasion_king_moves_come_first_and_set_matches_legal() {
        // Black king 5i checked by a white rook down the 5-file, which can here
        // be neither captured nor blocked.
        let p = pos("4r4/9/9/9/9/9/9/9/4K4 b - 1");
        let legal_ev: Vec<Move> = evasions(&p)
            .into_iter()
            .filter(|&m| p.is_legal(m))
            .collect();
        let legal_all: std::collections::HashSet<Move> = legal_moves(&p).into_iter().collect();
        let ev_set: std::collections::HashSet<Move> = legal_ev.iter().copied().collect();
        assert_eq!(
            ev_set, legal_all,
            "legal evasions must equal the legal move set"
        );
        let king_from = Square::new(4, 8).unwrap();
        assert!(
            legal_ev
                .iter()
                .all(|m| !m.is_drop() && m.from_sq() == king_from),
            "every evasion here is a king move: {:?}",
            usi(&legal_ev),
        );
    }

    #[test]
    fn evasions_include_blocking_drops_in_check() {
        // Black king 5i, white rook 5a checking down the open 5-file, black
        // holding a gold — seven interposition squares.
        let p = pos("4r4/9/9/9/9/9/9/9/4K4 b G 1");
        let legal_ev: Vec<Move> = evasions(&p)
            .into_iter()
            .filter(|&m| p.is_legal(m))
            .collect();
        let drops: Vec<Move> = legal_ev.iter().copied().filter(|m| m.is_drop()).collect();
        assert_eq!(
            drops.len(),
            7,
            "seven blocking gold-drops expected: {:?}",
            usi(&drops)
        );
        assert!(
            drops
                .iter()
                .all(|m| m.to_sq().file() == 4 && (1..=7).contains(&m.to_sq().rank())),
            "gold drops must interpose on the 5-file: {:?}",
            usi(&drops),
        );
        let first_drop = legal_ev.iter().position(|m| m.is_drop()).unwrap();
        assert!(
            legal_ev[..first_drop].iter().all(|m| !m.is_drop()),
            "king / piece moves must precede drops: {:?}",
            usi(&legal_ev),
        );
    }

    #[test]
    fn drop_generation_excludes_uchifuzume() {
        // A Black pawn dropped at (8,1), directly in front of the White king on
        // 8a, is an unanswerable pawn-drop mate. `is_legal` is uchifuzume-blind,
        // so leaving it in would surface an illegal move.
        let p = pos("k8/9/G1N6/9/9/9/9/9/8K b P 1");
        assert!(!p.in_check());
        let qs = quiets(&p);

        let mating_drop =
            Move::make_drop(PieceKind::Pawn, Color::Black, Square::new(8, 1).unwrap());
        assert!(
            !qs.contains(&mating_drop),
            "uchifuzume pawn drop leaked into drop generation: {:?}",
            usi(&qs),
        );

        let other_drop = Move::make_drop(PieceKind::Pawn, Color::Black, Square::new(8, 3).unwrap());
        assert!(
            qs.contains(&other_drop),
            "a non-uchifuzume pawn drop was wrongly excluded: {:?}",
            usi(&qs),
        );
    }

    fn quiets(p: &Position) -> Vec<Move> {
        let mut v = Vec::new();
        p.generate_quiets::<false, _>(&mut v);
        unwrap_ext(v)
    }

    #[test]
    fn quiets_land_only_on_empty_squares_and_include_drops() {
        // Black rook 5e, a black pawn in hand, and an enemy pawn on 5g the rook
        // could capture.
        let p = pos("k8/9/9/9/4R4/9/4p4/9/8K b P 1");
        let qs = quiets(&p);
        for &m in &qs {
            if !m.is_drop() {
                assert!(
                    p.board().get(m.to_sq()).is_none(),
                    "quiet {} lands on an occupied square",
                    format_usi_move(m),
                );
            }
        }
        let cap = Move::make(
            Square::new(4, 4).unwrap(),
            Square::new(4, 6).unwrap(),
            Piece::new(PieceKind::Rook, Color::Black),
        );
        assert!(!qs.contains(&cap), "a capture leaked into QUIETS");
        assert!(
            qs.iter().any(|m| m.is_drop()),
            "expected pawn drops among the quiets"
        );
    }

    #[test]
    fn quiets_include_non_capturing_pawn_promotion() {
        // Black pawn 5d pushes onto the empty 5c inside the zone. Plain
        // CAPTURES, targeting enemy pieces only, would miss it.
        let p = pos("k8/9/9/4P4/9/9/9/9/8K b - 1");
        let qs = quiets(&p);
        let promo = Move::make_promote(
            Square::new(4, 3).unwrap(),
            Square::new(4, 2).unwrap(),
            Piece::new(PieceKind::Pawn, Color::Black),
        );
        assert_eq!(format_usi_move(promo), "5d5c+");
        assert!(
            qs.contains(&promo),
            "non-capturing pawn promotion missing from QUIETS: {:?}",
            usi(&qs),
        );
    }

    #[test]
    fn captures_and_quiets_partition_the_legal_moves_no_divergence() {
        // A position free of promotion-suppression divergence (golds, kings,
        // and pieces outside the promotion zone): the legal captures ∪ legal
        // quiets equal the full legal move set, and the two are disjoint.
        let p = pos("9/9/3g1g3/9/4G4/9/9/9/K7k b G 1");
        let legal: std::collections::HashSet<Move> = legal_moves(&p).into_iter().collect();
        let lc: std::collections::HashSet<Move> = legal_captures(&p).into_iter().collect();
        let lq: std::collections::HashSet<Move> =
            quiets(&p).into_iter().filter(|&m| p.is_legal(m)).collect();
        assert!(lc.is_disjoint(&lq), "a move is both a capture and a quiet");
        let union: std::collections::HashSet<Move> = lc.union(&lq).copied().collect();
        assert_eq!(union, legal, "captures ∪ quiets must equal the legal set");
    }

    #[test]
    fn gives_direct_check_true_for_quiet_rook_check() {
        // Black rook 9c, white king 5a, the 5-file empty.
        let p = pos("4k4/9/R8/9/9/9/9/9/8K b - 1");
        let check = Move::make(
            Square::new(8, 2).unwrap(),
            Square::new(4, 2).unwrap(),
            Piece::new(PieceKind::Rook, Color::Black),
        );
        assert_eq!(format_usi_move(check), "9c5c");
        assert!(p.gives_direct_check(check));
        let quiet = Move::make(
            Square::new(8, 2).unwrap(),
            Square::new(7, 2).unwrap(),
            Piece::new(PieceKind::Rook, Color::Black),
        );
        assert!(!p.gives_direct_check(quiet));
    }

    #[test]
    fn gives_direct_check_ignores_discovered_checks() {
        // Black rook 5e behind a black gold 5c, white king 5a on the same file,
        // so moving the gold off the file uncovers the rook.
        let p = pos("4k4/9/4G4/9/4R4/9/9/9/8K b - 1");
        let discover = Move::make(
            Square::new(4, 2).unwrap(),
            Square::new(3, 2).unwrap(),
            Piece::new(PieceKind::Gold, Color::Black),
        );
        assert_eq!(format_usi_move(discover), "5c4c");
        assert!(p.is_legal(discover));
        assert!(
            !p.gives_direct_check(discover),
            "a discovered check is not a direct check"
        );
        assert!(p.gives_check(discover));
    }

    #[test]
    fn a_king_gives_no_direct_check_but_can_discover_one() {
        // Black king 5c blocks the black rook 5i from the white king 5a.
        let p = pos("4k4/9/4K4/9/9/9/9/9/4R4 b - 1");
        let king = Piece::new(PieceKind::King, Color::Black);
        let next_to_king = Move::make(Square::new(4, 2).unwrap(), Square::new(4, 1).unwrap(), king);
        assert_eq!(format_usi_move(next_to_king), "5c5b");
        assert!(!p.is_legal(next_to_king), "5b is next to the white king");
        assert!(!p.gives_direct_check(next_to_king));
        assert!(!p.check_squares().gives_direct_check(next_to_king));
        assert!(!p.gives_check(next_to_king));
        assert!(!p.gives_direct_check_reference(next_to_king));
        assert!(!p.gives_check_reference(next_to_king));

        let discover = Move::make(Square::new(4, 2).unwrap(), Square::new(3, 2).unwrap(), king);
        assert_eq!(format_usi_move(discover), "5c4c");
        assert!(p.is_legal(discover));
        assert!(!p.gives_direct_check(discover));
        assert!(
            p.gives_check(discover),
            "stepping off the file uncovers the rook"
        );
        assert!(p.gives_check_reference(discover));
    }

    #[test]
    fn non_evasions_set_equals_captures_union_quiets() {
        for sfen in FIXTURE_SFENS {
            let p = pos(sfen);
            if p.in_check() {
                continue;
            }
            let mut non_ev = Vec::new();
            p.generate_non_evasions::<false, _>(&mut non_ev);
            let non_ev = unwrap_ext(non_ev);
            let mut caps = Vec::new();
            p.generate_captures::<false, _>(&mut caps);
            let caps = unwrap_ext(caps);
            let mut quiets = Vec::new();
            p.generate_quiets::<false, _>(&mut quiets);
            let quiets = unwrap_ext(quiets);

            let ne_set: std::collections::HashSet<Move> = non_ev.iter().copied().collect();
            let cq_set: std::collections::HashSet<Move> =
                caps.iter().chain(quiets.iter()).copied().collect();
            assert_eq!(
                ne_set.len(),
                non_ev.len(),
                "{sfen}: NON_EVASIONS has a duplicate"
            );
            assert_eq!(
                ne_set, cq_set,
                "{sfen}: NON_EVASIONS set must equal CAPTURES ∪ QUIETS"
            );
            let ne_legal: std::collections::HashSet<Move> =
                non_ev.into_iter().filter(|&m| p.is_legal(m)).collect();
            let cq_legal: std::collections::HashSet<Move> = caps
                .into_iter()
                .chain(quiets)
                .filter(|&m| p.is_legal(m))
                .collect();
            assert_eq!(
                ne_legal, cq_legal,
                "{sfen}: legal NON_EVASIONS set mismatch"
            );
        }
    }

    /// The interleaved order is what fixes the root search's `rootMoves[0]`.
    #[test]
    fn non_evasions_interleaves_rather_than_concatenating() {
        let p =
            pos("l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1");
        assert!(!p.in_check());

        let mut caps = Vec::new();
        p.generate_captures::<false, _>(&mut caps);
        let caps = unwrap_ext(caps);
        assert!(!caps.is_empty(), "fixture must offer at least one capture");

        let mut non_ev = Vec::new();
        p.generate_non_evasions::<false, _>(&mut non_ev);
        let non_ev = unwrap_ext(non_ev);
        let concat: Vec<Move> = {
            let mut quiets = Vec::new();
            p.generate_quiets::<false, _>(&mut quiets);
            let quiets = unwrap_ext(quiets);
            caps.iter().chain(quiets.iter()).copied().collect()
        };

        assert_eq!(non_ev.len(), concat.len(), "same move count");
        assert_ne!(
            usi(&non_ev),
            usi(&concat),
            "NON_EVASIONS must interleave captures and quiets, not concatenate them"
        );
    }
}

#[cfg(test)]
mod attack_query_equivalence {
    use super::{CHECK_PATTERN_COUNT, attack_set_from_scan, attacks_bb, check_pattern};
    use crate::bitboard::Bitboard;
    use crate::board::{Board, PATTERN_COUNT, pattern_of};
    use crate::color::Color;
    use crate::movegen::{attackers_bb, is_attacked_by, is_attacked_by_scan, try_find_king};
    use crate::piece::{Piece, PieceKind};
    use crate::position::Position;
    use crate::square::Square;
    use crate::text::test_text::parse_sfen_str as parse_sfen;

    const FIXTURES: &[&str] = &[
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
        "4k4/3P3+PL/2N2PR2/1L2BNS2/4N4/9/9/9/4K4 b - 1",
        "9/4k4/9/9/9/9/9/4K4/9 b 9P9p 1",
        "k8/1P7/G8/1N2P4/9/9/9/9/8K b 2PG2pg 1",
        "4k4/9/4r4/9/9/9/4K3B/9/9 b RG2gs2n3p 1",
        "lnsgkgsnl/1r7/p1ppp1bpp/1p3pp2/7P1/2P6/PP1PPPP1P/1B3S1R1/LNSGKG1NL b - 9",
        "l4S2l/4g1gs1/5p1p1/pr2N1pkp/4Gn3/PP3PPPP/2GPP4/1K7/L3r+s2L w BS2N5Pb 1",
        "6n1l/2+S1k4/2lp4p/1np1B2b1/3PP4/1N1S3rP/1P2+pPP+p1/1p1G5/3KG2r1 b GSN2L4Pgs2p 1",
        "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
    ];

    fn all_squares() -> impl Iterator<Item = Square> {
        (0..Square::COUNT as u8).map(|i| Square::from_index(i).unwrap())
    }

    /// Rebuild `(occupied, by_color, by_pattern)` by scanning the board.
    fn scan_sets(board: &Board) -> (Bitboard, [Bitboard; 2], [[Bitboard; PATTERN_COUNT]; 2]) {
        let mut occ = Bitboard::empty();
        let mut by_color = [Bitboard::empty(); 2];
        let mut by_pattern = [[Bitboard::empty(); PATTERN_COUNT]; 2];
        for sq in all_squares() {
            if let Some(p) = board.get(sq) {
                let bit = Bitboard::from_square(sq);
                occ |= bit;
                by_color[p.color.index()] |= bit;
                by_pattern[p.color.index()][pattern_of(p)] |= bit;
            }
        }
        (occ, by_color, by_pattern)
    }

    /// The incrementally maintained sets equal a from-scratch scan.
    fn assert_sets_consistent(pos: &Position, ctx: &str) {
        let board = pos.board();
        let (occ, by_color, by_pattern) = scan_sets(board);
        assert_eq!(board.occupied(), occ, "occupied @ {ctx}");
        for color in [Color::Black, Color::White] {
            assert_eq!(
                board.pieces_color(color),
                by_color[color.index()],
                "by_color {color:?} @ {ctx}",
            );
            for (pat, &expected) in by_pattern[color.index()].iter().enumerate() {
                assert_eq!(
                    board.pieces_pattern(color, pat),
                    expected,
                    "by_pattern {color:?} {pat} @ {ctx}",
                );
            }
        }
    }

    /// A checkers scan, the reverse of `attack_set_from_scan`.
    fn checkers_scan(board: &Board, king: Square, enemy: Color) -> Bitboard {
        let king_bb = Bitboard::from_square(king);
        let mut set = Bitboard::empty();
        for sq in all_squares() {
            if let Some(p) = board.get(sq)
                && p.color == enemy
                && !(attack_set_from_scan(board, sq, p) & king_bb).is_empty()
            {
                set |= Bitboard::from_square(sq);
            }
        }
        set
    }

    /// Every attack query equals its scanning oracle at `pos`.
    fn assert_attack_equiv(pos: &Position, ctx: &str) {
        let board = pos.board();
        let occ = board.occupied();

        for sq in all_squares() {
            for attacker in [Color::Black, Color::White] {
                assert_eq!(
                    is_attacked_by(board, sq, attacker),
                    is_attacked_by_scan(board, sq, attacker),
                    "is_attacked_by {sq:?} {attacker:?} @ {ctx}",
                );
            }
        }

        for discount in all_squares() {
            if board.get(discount).is_none() {
                continue;
            }
            let mut vacated = *board;
            vacated.set(discount, None);
            for sq in all_squares() {
                for attacker in [Color::Black, Color::White] {
                    assert_eq!(
                        pos.is_attacked_discounting(sq, attacker, discount),
                        is_attacked_by_scan(&vacated, sq, attacker),
                        "is_attacked_discounting {sq:?} {attacker:?} discount {discount:?} @ {ctx}",
                    );
                }
            }
        }

        for from in all_squares() {
            if let Some(p) = board.get(from) {
                assert_eq!(
                    attacks_bb(from, p, occ),
                    attack_set_from_scan(board, from, p),
                    "attacks_bb piece {p:?} from {from:?} @ {ctx}",
                );
            }
        }
        for enemy in [Color::Black, Color::White] {
            if let Some(eks) = try_find_king(board, enemy) {
                // The ten pieces the check-info fill imagines on the enemy king.
                let reps = [
                    Piece::new(PieceKind::Pawn, enemy),
                    Piece::new(PieceKind::Lance, enemy),
                    Piece::new(PieceKind::Knight, enemy),
                    Piece::new(PieceKind::Silver, enemy),
                    Piece::new(PieceKind::Gold, enemy),
                    Piece::new(PieceKind::Bishop, enemy),
                    Piece::new(PieceKind::Rook, enemy),
                    Piece::promoted(PieceKind::Bishop, enemy).unwrap(),
                    Piece::promoted(PieceKind::Rook, enemy).unwrap(),
                    Piece::new(PieceKind::King, enemy),
                ];
                for p in reps {
                    assert_eq!(
                        attacks_bb(eks, p, occ),
                        attack_set_from_scan(board, eks, p),
                        "attacks_bb check-pattern {p:?} on king {eks:?} @ {ctx}",
                    );
                }
            }
        }

        for color in [Color::Black, Color::White] {
            if let Some(king) = try_find_king(board, color) {
                assert_eq!(
                    attackers_bb(board, king, color.flip()),
                    checkers_scan(board, king, color.flip()),
                    "attackers_bb (checkers) king {color:?} @ {ctx}",
                );
            }
        }

        assert_eq!(CHECK_PATTERN_COUNT, PATTERN_COUNT);
        for p in [
            Piece::new(PieceKind::Gold, Color::Black),
            Piece::promoted(PieceKind::Pawn, Color::White).unwrap(),
            Piece::promoted(PieceKind::Rook, Color::Black).unwrap(),
        ] {
            assert_eq!(check_pattern(p), pattern_of(p));
        }
    }

    fn assert_all(pos: &Position, ctx: &str) {
        assert_sets_consistent(pos, ctx);
        assert_attack_equiv(pos, ctx);
    }

    /// Deterministic LCG, so a failing playout replays.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn gate_set_consistency_and_attack_equivalence_along_playouts() {
        const PLIES: usize = 32;
        for (fx, sfen) in FIXTURES.iter().enumerate() {
            let mut pos = parse_sfen(sfen).unwrap_or_else(|e| panic!("fixture {sfen}: {e:?}"));
            let mut rng = Lcg(0x9E3779B97F4A7C15 ^ (fx as u64).wrapping_mul(0x1000_0001));
            let mut buf = Vec::new();
            for ply in 0..PLIES {
                let ctx = format!("fx{fx} ply{ply}");
                assert_all(&pos, &ctx);

                if !pos.in_check() {
                    pos.do_null_move();
                    assert_sets_consistent(&pos, &format!("{ctx} post-null"));
                    pos.undo_null_move();
                    assert_sets_consistent(&pos, &format!("{ctx} post-null-undo"));
                }

                buf.clear();
                pos.generate_legal_all(&mut buf);
                if buf.is_empty() {
                    break;
                }
                let m = buf[(rng.next() >> 33) as usize % buf.len()];

                let undo = pos.do_move(m);
                assert_sets_consistent(&pos, &format!("{ctx} post-do {m:?}"));
                pos.undo_move(m, undo);
                assert_sets_consistent(&pos, &format!("{ctx} post-undo {m:?}"));

                pos.do_move(m);
            }
        }
    }
}

// Node-count parity depends on the exact order moves come out, so the piece-set
// generators must emit the byte-identical move Vec the scanning twins do.
#[cfg(test)]
mod nifu_files_equivalence {
    use super::{ExtMove, nifu_blocked_files, nifu_blocked_files_scan};
    use crate::color::Color;
    use crate::move_::Move;
    use crate::position::{Position, Undo};
    use crate::text::test_text::format_usi_move;
    use crate::text::test_text::parse_sfen_str as parse_sfen;

    /// The second fixture starts in check, so the evasion generator runs from
    /// ply 0.
    const FIXTURE_SFENS: &[&str] = &[
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        "4k4/9/4r4/9/9/9/4K3B/9/9 b RG2gs2n3p 1",
        "k8/1P7/G8/1N2P4/9/9/9/9/8K b 2PG2pg 1",
        "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
        "4k4/3P3+PL/2N2PR2/1L2BNS2/4N4/9/9/9/4K4 b - 1",
        "9/4k4/9/9/9/9/9/4K4/9 b 9P9p 1",
    ];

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
        fn pick(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// The four search generators, keyed by index, run for a given `all`.
    fn production(p: &Position, which: usize, all: bool) -> Vec<Move> {
        fn one<const ALL: bool>(p: &Position, which: usize, v: &mut Vec<ExtMove>) {
            match which {
                0 => p.generate_captures::<ALL, _>(v),
                1 => p.generate_quiets::<ALL, _>(v),
                2 => p.generate_evasions::<ALL, _>(v),
                3 => p.generate_non_evasions::<ALL, _>(v),
                _ => unreachable!(),
            }
        }
        let mut v: Vec<ExtMove> = Vec::new();
        if all {
            one::<true>(p, which, &mut v);
        } else {
            one::<false>(p, which, &mut v);
        }
        v.into_iter().map(|e| e.mv).collect()
    }

    /// The matching scanning oracle for generator `which`.
    fn scan(p: &Position, which: usize, all: bool) -> Vec<Move> {
        let mut v: Vec<ExtMove> = Vec::new();
        match which {
            0 => p.generate_captures_scan(all, &mut v),
            1 => p.generate_quiets_scan(all, &mut v),
            2 => p.generate_evasions_scan(all, &mut v),
            3 => p.generate_non_evasions_scan(all, &mut v),
            _ => unreachable!(),
        }
        v.into_iter().map(|e| e.mv).collect()
    }

    const GEN_NAMES: [&str; 4] = ["captures", "quiets", "evasions", "non_evasions"];

    /// The evasion generator is target-restricted, so its raw emission is only a
    /// subsequence of the unrestricted scan twin; the two are compared after
    /// legality filtering instead.
    fn assert_all_generators_match(p: &Position, ctx: &str) {
        for (which, name) in GEN_NAMES.iter().enumerate() {
            let is_evasions = which == 2;
            if is_evasions && !p.in_check() {
                continue;
            }
            for all in [false, true] {
                let mut prod = production(p, which, all);
                let mut scanned = scan(p, which, all);
                if is_evasions {
                    prod.retain(|&m| p.is_legal(m));
                    scanned.retain(|&m| p.leaves_own_king_safe(m));
                }
                assert_eq!(
                    prod.len(),
                    scanned.len(),
                    "{ctx}: {name} (all={all}) length differs — prod {:?} vs scan {:?}",
                    prod.iter().map(|&m| format_usi_move(m)).collect::<Vec<_>>(),
                    scanned
                        .iter()
                        .map(|&m| format_usi_move(m))
                        .collect::<Vec<_>>(),
                );
                for (i, (&a, &b)) in prod.iter().zip(scanned.iter()).enumerate() {
                    assert_eq!(
                        a,
                        b,
                        "{ctx}: {name} (all={all}) diverges at index {i}: prod {} vs scan {}",
                        format_usi_move(a),
                        format_usi_move(b),
                    );
                }
            }
        }
        for stm in [Color::Black, Color::White] {
            assert_eq!(
                nifu_blocked_files(p.board(), stm),
                nifu_blocked_files_scan(p.board(), stm),
                "{ctx}: nifu mask ({stm:?}) differs from scan",
            );
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn generators_emit_byte_identical_sequences_over_playouts() {
        const MIN_PLIES: usize = 30;
        let mut in_check_visits = 0usize;
        for (fi, sfen) in FIXTURE_SFENS.iter().enumerate() {
            let mut p = parse_sfen(sfen).expect("valid SFEN");
            let mut rng = Rng(0x1D8E_3A55_9C6B_2F17 ^ (fi as u64).wrapping_add(1));
            let mut stack: Vec<(Move, Undo)> = Vec::new();
            let mut plies = 0usize;
            while plies < MIN_PLIES {
                if p.in_check() {
                    in_check_visits += 1;
                }
                assert_all_generators_match(&p, &format!("fixture {fi} ply {plies}"));

                let mut legal = Vec::new();
                p.generate_legal_all(&mut legal);
                if legal.is_empty() {
                    // Terminal — unwind and continue the walk.
                    match stack.pop() {
                        Some((m, u)) => {
                            p.undo_move(m, u);
                            continue;
                        }
                        None => break,
                    }
                }
                let m = legal[rng.pick(legal.len())];
                let u = p.do_move(m);
                stack.push((m, u));
                plies += 1;
            }
        }
        assert!(
            in_check_visits > 0,
            "playout never visited an in-check position — evasion path unexercised",
        );
    }
}

// The subtraction-scheme pawn-drop mask against the per-pawn file walk it
// stands in for.
#[cfg(test)]
mod pawn_drop_mask_equivalence {
    use crate::bitboard::{Bitboard, file_mask, pawn_drop_mask, rank_mask};
    use crate::board::pat::PAWN;
    use crate::color::Color;
    use crate::move_::{Move, parse_usi_move};
    use crate::position::Position;
    use crate::square::Square;
    use crate::text::test_text::parse_sfen_str as parse_sfen;

    /// Every rank but `color`'s last, on every file without a pawn of `pawns`.
    fn by_files(color: Color, pawns: Bitboard) -> Bitboard {
        let last = if color == Color::Black { 0 } else { 8 };
        let mut blocked = Bitboard::empty();
        for sq in pawns.squares() {
            blocked |= file_mask(sq.file());
        }
        !rank_mask(last) & !blocked
    }

    fn assert_position(p: &Position, ctx: &str) {
        for color in [Color::Black, Color::White] {
            let pawns = p.board().pieces_pattern(color, PAWN);
            assert_eq!(
                pawn_drop_mask(color, pawns),
                by_files(color, pawns),
                "{ctx}: {color:?}",
            );
        }
    }

    const PERFT_FIXTURES: [&str; 6] = [
        include_str!("../../../tests/fixtures/perft/startpos.json"),
        include_str!("../../../tests/fixtures/perft/drop-heavy.json"),
        include_str!("../../../tests/fixtures/perft/mid-game-tactical.json"),
        include_str!("../../../tests/fixtures/perft/check-evasion.json"),
        include_str!("../../../tests/fixtures/perft/promotion-zone-edges.json"),
        include_str!("../../../tests/fixtures/perft/sennichite.json"),
    ];

    const SEARCH_FIXTURES: [&str; 6] = [
        include_str!("../../../tests/fixtures/search-depth8/check-evasion.json"),
        include_str!("../../../tests/fixtures/search-depth8/drop-heavy.json"),
        include_str!("../../../tests/fixtures/search-depth8/mid-game-tactical.json"),
        include_str!("../../../tests/fixtures/search-depth8/promotion-zone-edges.json"),
        include_str!("../../../tests/fixtures/search-depth8/sennichite.json"),
        include_str!("../../../tests/fixtures/search-depth8/startpos.json"),
    ];

    /// A fixture's root with its `moves` (and `pv`, when it has one) played,
    /// every position on the way visited.
    fn replay(text: &str, visit: &mut impl FnMut(&Position)) -> Position {
        let json: serde_json::Value = serde_json::from_str(text).unwrap();
        let mut pos = parse_sfen(json["sfen"].as_str().unwrap()).unwrap();
        let empty = Vec::new();
        let played = json["moves"].as_array().unwrap_or(&empty);
        let pv = json["pv"].as_array().unwrap_or(&empty);
        visit(&pos);
        for usi in played.iter().chain(pv) {
            let m = parse_usi_move(usi.as_str().unwrap().as_bytes(), &pos).unwrap();
            pos.do_move(m);
            visit(&pos);
        }
        pos
    }

    fn perft_walk(pos: &mut Position, depth: u32, visit: &mut impl FnMut(&Position)) {
        visit(pos);
        if depth == 0 {
            return;
        }
        let mut moves: Vec<Move> = Vec::new();
        pos.generate_legal_all(&mut moves);
        for m in moves {
            let undo = pos.do_move(m);
            perft_walk(pos, depth - 1, visit);
            pos.undo_move(m, undo);
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn matches_the_file_walk_on_the_perft_trees_and_fixture_lines() {
        let mut n = 0usize;
        for (i, text) in PERFT_FIXTURES.iter().enumerate() {
            let mut visit = |p: &Position| {
                n += 1;
                assert_position(p, &format!("perft fixture {i}"));
            };
            let mut root = replay(text, &mut visit);
            perft_walk(&mut root, 2, &mut visit);
        }
        for (i, text) in SEARCH_FIXTURES.iter().enumerate() {
            replay(text, &mut |p| {
                n += 1;
                assert_position(p, &format!("search fixture {i}"));
            });
        }
        assert!(n > 10_000, "only {n} positions visited");
    }

    /// Random pawn sets, up to two pawns on a file, never on the colour's last
    /// rank — every file pattern a legal position can hold and some it cannot.
    #[test]
    fn matches_the_file_walk_on_random_pawn_placements() {
        let mut x: u64 = 0x5DEE_CE66_D1CE_4E5B;
        let mut next = || {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let trials = if cfg!(miri) { 64 } else { 20_000 };
        for color in [Color::Black, Color::White] {
            let legal_ranks: [u8; 8] = if color == Color::Black {
                [1, 2, 3, 4, 5, 6, 7, 8]
            } else {
                [0, 1, 2, 3, 4, 5, 6, 7]
            };
            for _ in 0..trials {
                let mut pawns = Bitboard::empty();
                for file in 0..Square::FILES {
                    for _ in 0..(next() % 3) {
                        let rank = legal_ranks[(next() % 8) as usize];
                        pawns.set(Square::new(file, rank).unwrap());
                    }
                }
                assert_eq!(
                    pawn_drop_mask(color, pawns),
                    by_files(color, pawns),
                    "{color:?} pawns {pawns:?}",
                );
            }
            assert_eq!(
                pawn_drop_mask(color, Bitboard::empty()),
                by_files(color, Bitboard::empty()),
            );
            for &rank in &legal_ranks {
                let pawns = Bitboard::FULL & rank_mask(rank);
                assert!(
                    pawn_drop_mask(color, pawns).is_empty(),
                    "{color:?} rank {rank}"
                );
            }
        }
    }
}

// `emit_drops_masked` against its scan twin, on both restriction masks and in
// positions where the nifu and uchifuzume exclusions fire.
#[cfg(test)]
mod drop_emitter_equivalence {
    use super::{ALL_SQUARES, ExtMove, nifu_blocked_files};
    use crate::bitboard::Bitboard;
    use crate::move_::Move;
    use crate::piece::PieceKind;
    use crate::position::{Position, Undo};
    use crate::text::test_text::format_usi_move;
    use crate::text::test_text::parse_sfen_str as parse_sfen;

    const FIXTURE_SFENS: &[&str] = &[
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        "4k4/9/4r4/9/9/9/4K3B/9/9 b RG2gs2n3p 1",
        "k8/1P7/G8/1N2P4/9/9/9/9/8K b 2PG2pg 1",
        "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
        "4k4/3P3+PL/2N2PR2/1L2BNS2/4N4/9/9/9/4K4 b - 1",
        "9/4k4/9/9/9/9/9/4K4/9 b 9P9p 1",
        // Lance + knight + pawn in hand with an own pawn already on file 5, so
        // every rank band pass runs and the nifu exclusion fires. The perft
        // fixtures above never carry a lance or knight for the side to move.
        "4k4/9/9/9/4P4/9/9/9/4K4 b LN2P 1",
    ];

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
        fn pick(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// Coverage witnesses accumulated across the playouts, asserted non-zero at
    /// the end so the test can never silently skip a required exclusion path.
    #[derive(Default)]
    struct Coverage {
        with_pawn: usize,
        with_lance: usize,
        with_knight: usize,
        empty_hand: usize,
        single_check: usize,
        nifu_fired: usize,
    }

    /// Assert the bitboard emitter and the scan twin emit the identical Vec for
    /// `restrict`, and return it.
    fn assert_drops_match(p: &Position, restrict: Bitboard, ctx: &str) -> Vec<Move> {
        let mut prod_ext: Vec<ExtMove> = Vec::new();
        p.emit_drops_masked(restrict, &mut prod_ext);
        let prod: Vec<Move> = prod_ext.into_iter().map(|e| e.mv).collect();
        let mut scanned = Vec::new();
        p.emit_drops_masked_scan(restrict, &mut scanned);
        assert_eq!(
            prod.len(),
            scanned.len(),
            "{ctx}: drop count differs — bitboard {:?} vs scan {:?}",
            prod.iter().map(|&m| format_usi_move(m)).collect::<Vec<_>>(),
            scanned
                .iter()
                .map(|&m| format_usi_move(m))
                .collect::<Vec<_>>(),
        );
        for (i, (&a, &b)) in prod.iter().zip(scanned.iter()).enumerate() {
            assert_eq!(
                a,
                b,
                "{ctx}: drops diverge at index {i}: bitboard {} vs scan {}",
                format_usi_move(a),
                format_usi_move(b),
            );
        }
        prod
    }

    /// The single-checker interposition mask (`target1`) the evasion generator
    /// threads into `emit_drops_masked`, or `None` when not a single-check state.
    fn interposition_mask(p: &Position) -> Option<Bitboard> {
        let ci = p.check_info();
        if !ci.in_check {
            return None;
        }
        let checkers = ci.checkers;
        if checkers.popcount() != 1 {
            return None;
        }
        let ksq = ci.own_king.expect("in check implies own king on board");
        let checksq = checkers.squares().next().unwrap();
        Some(crate::bitboard::between(checksq, ksq))
    }

    /// Record which exclusion and hand conditions this position exercises, so
    /// the end-of-test assertions can prove every path was visited.
    fn note_coverage(p: &Position, cov: &mut Coverage) {
        let stm = p.side_to_move();
        let hand = p.hand(stm);
        if hand.count(PieceKind::Pawn) > 0 {
            cov.with_pawn += 1;
        }
        if hand.count(PieceKind::Lance) > 0 {
            cov.with_lance += 1;
        }
        if hand.count(PieceKind::Knight) > 0 {
            cov.with_knight += 1;
        }
        if DROP_KINDS.iter().all(|&k| hand.count(k) == 0) {
            cov.empty_hand += 1;
        }
        if interposition_mask(p).is_some() {
            cov.single_check += 1;
        }
        if hand.count(PieceKind::Pawn) > 0 {
            let blocked = nifu_blocked_files(p.board(), stm);
            if blocked.iter().any(|&b| b) {
                cov.nifu_fired += 1;
            }
        }
    }

    const DROP_KINDS: [PieceKind; 7] = [
        PieceKind::Pawn,
        PieceKind::Lance,
        PieceKind::Knight,
        PieceKind::Silver,
        PieceKind::Gold,
        PieceKind::Bishop,
        PieceKind::Rook,
    ];

    #[cfg_attr(miri, ignore)]
    #[test]
    fn drop_emitter_matches_scan_over_playouts() {
        const MIN_PLIES: usize = 40;
        let mut cov = Coverage::default();
        for (fi, sfen) in FIXTURE_SFENS.iter().enumerate() {
            let mut p = parse_sfen(sfen).expect("valid SFEN");
            let mut rng = Rng(0x51ED_270B_9C6E_D14D ^ (fi as u64).wrapping_add(1));
            let mut stack: Vec<(Move, Undo)> = Vec::new();
            let mut plies = 0usize;
            while plies < MIN_PLIES {
                note_coverage(&p, &mut cov);
                assert_drops_match(&p, ALL_SQUARES, &format!("fixture {fi} ply {plies} [all]"));
                if let Some(target1) = interposition_mask(&p) {
                    assert_drops_match(
                        &p,
                        target1,
                        &format!("fixture {fi} ply {plies} [interpose]"),
                    );
                }

                let mut legal = Vec::new();
                p.generate_legal_all(&mut legal);
                if legal.is_empty() {
                    match stack.pop() {
                        Some((m, u)) => {
                            p.undo_move(m, u);
                            continue;
                        }
                        None => break,
                    }
                }
                let m = legal[rng.pick(legal.len())];
                let u = p.do_move(m);
                stack.push((m, u));
                plies += 1;
            }
        }
        assert!(cov.with_pawn > 0, "no pawn-in-hand position visited");
        assert!(cov.with_lance > 0, "no lance-in-hand position visited");
        assert!(cov.with_knight > 0, "no knight-in-hand position visited");
        assert!(cov.empty_hand > 0, "no empty-hand position visited");
        assert!(
            cov.single_check > 0,
            "no single-check interposition visited"
        );
        assert!(cov.nifu_fired > 0, "nifu exclusion never fired");
    }

    #[test]
    fn nifu_and_uchifuzume_exclusions_fire_and_match() {
        // A black pawn already on file 5, with a pawn in hand.
        let p = parse_sfen("4k4/9/9/9/4P4/9/9/9/4K4 b P 1").expect("valid SFEN");
        let drops = assert_drops_match(&p, ALL_SQUARES, "nifu fixture");
        assert!(
            drops.iter().any(|&m| m.is_drop()),
            "nifu fixture should still emit pawn drops on other files",
        );
        assert!(
            !drops.iter().any(|&m| m.is_drop()
                && m.dropped_piece_kind() == PieceKind::Pawn
                && m.to_sq().file() == 4),
            "nifu exclusion failed: a pawn drop landed on the occupied file",
        );

        // Dropping a pawn in front of the cornered white king is mate.
        let p = parse_sfen("k8/9/G1N6/9/9/9/9/9/8K b P 1").expect("valid SFEN");
        let mate_sq = crate::square::Square::new(8, 1).unwrap(); // 9b, in front of 9a king
        let drops = assert_drops_match(&p, ALL_SQUARES, "uchifuzume fixture");
        assert!(
            !drops.iter().any(|&m| m.is_drop() && m.to_sq() == mate_sq),
            "uchifuzume exclusion failed: the pawn-drop-mate square was emitted",
        );
        assert!(
            drops.iter().any(|&m| m.is_drop()
                && m.dropped_piece_kind() == PieceKind::Pawn
                && m.to_sq() != mate_sq),
            "uchifuzume fixture emitted no other pawn drops — exclusion untested",
        );
    }
}
