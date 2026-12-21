use crate::piece::PieceKind;

const HAND_KINDS: usize = 7;

const MAX_BY_KIND: [u8; HAND_KINDS] = [18, 4, 4, 4, 4, 2, 2];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Hand([u8; HAND_KINDS]);

// One byte per droppable kind and no more: a pair of hands rides in every
// per-ply state record, and the repetition look-back compares them whole.
const _: () = assert!(size_of::<Hand>() == HAND_KINDS);
const _: () = assert!(align_of::<Hand>() == 1);

impl Hand {
    pub const fn empty() -> Self {
        Self([0; HAND_KINDS])
    }

    pub const fn count(&self, kind: PieceKind) -> u8 {
        match Self::slot(kind) {
            Some(idx) => self.0[idx],
            None => 0,
        }
    }

    /// The count of every droppable kind, indexed by [`PieceKind::index`].
    pub(crate) const fn counts(&self) -> [u8; HAND_KINDS] {
        self.0
    }

    /// The hand holding `counts[k]` of the kind whose [`PieceKind::index`] is
    /// `k`. The caller keeps every count within one set.
    pub(crate) const fn from_counts(counts: [u8; HAND_KINDS]) -> Self {
        Self(counts)
    }

    /// One more `kind` in hand, for a position being read in: the count stops
    /// at the kind's total in one set.
    pub fn increment(&mut self, kind: PieceKind) {
        if let Some(idx) = Self::slot(kind) {
            let cap = MAX_BY_KIND[idx];
            if self.0[idx] < cap {
                self.0[idx] += 1;
            }
        }
    }

    /// One more `kind` in hand, for a move made or unmade: a capture, or an
    /// undone drop. A position is let into the engine with no more pieces of
    /// a kind than one set has, and moves only pass pieces between the board
    /// and the hands, so the count never passes that total and is not capped
    /// here.
    #[inline]
    pub(crate) fn add_one(&mut self, kind: PieceKind) {
        if let Some(idx) = Self::slot(kind) {
            debug_assert!(
                self.0[idx] < MAX_BY_KIND[idx],
                "more {kind:?} than one set has"
            );
            self.0[idx] += 1;
        }
    }

    /// One fewer `kind` in hand, for a move made or unmade: a drop, or an
    /// undone capture. Both take a piece the hand holds, so the count is
    /// never zero here.
    #[inline]
    pub(crate) fn remove_one(&mut self, kind: PieceKind) {
        if let Some(idx) = Self::slot(kind) {
            debug_assert!(self.0[idx] > 0, "no {kind:?} in hand to take");
            self.0[idx] -= 1;
        }
    }

    const fn slot(kind: PieceKind) -> Option<usize> {
        match kind {
            PieceKind::Pawn => Some(0),
            PieceKind::Lance => Some(1),
            PieceKind::Knight => Some(2),
            PieceKind::Silver => Some(3),
            PieceKind::Gold => Some(4),
            PieceKind::Bishop => Some(5),
            PieceKind::Rook => Some(6),
            PieceKind::King => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_has_zero_counts() {
        let h = Hand::empty();
        for kind in [
            PieceKind::Pawn,
            PieceKind::Lance,
            PieceKind::Knight,
            PieceKind::Silver,
            PieceKind::Gold,
            PieceKind::Bishop,
            PieceKind::Rook,
        ] {
            assert_eq!(h.count(kind), 0);
        }
    }

    #[test]
    fn increment_clamps_at_pawn_cap() {
        let mut h = Hand::empty();
        for _ in 0..30 {
            h.increment(PieceKind::Pawn);
        }
        assert_eq!(h.count(PieceKind::Pawn), 18);
    }

    #[test]
    fn increment_clamps_at_rook_cap() {
        let mut h = Hand::empty();
        for _ in 0..10 {
            h.increment(PieceKind::Rook);
        }
        assert_eq!(h.count(PieceKind::Rook), 2);
    }

    #[test]
    fn king_is_not_held_in_hand() {
        let mut h = Hand::empty();
        h.increment(PieceKind::King);
        assert_eq!(h.count(PieceKind::King), 0);
    }
}
