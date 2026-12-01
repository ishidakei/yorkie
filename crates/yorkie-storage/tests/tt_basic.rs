//! The transposition table, against the semantics of the reference.
//!
//! # The one table
//!
//! The table is a `static` sized when the binary was built, so these tests do
//! not make one: they take the shared table, empty it, and hold a lock for as
//! long as they read what they wrote. Under `cargo nextest` each test is its
//! own process and the lock is never contended; under a plain `cargo test` it
//! is what keeps two tests from clearing each other's entries.
//!
//! # The addressing model these tests use
//!
//! The table holds [`CLUSTER_COUNT`] clusters — a power of two for every
//! `usi_hash` the configs use — so with `CLUSTER_BITS = log2(CLUSTER_COUNT)`,
//!
//! ```text
//! cluster_index_pre_side = mul_hi64(key, CLUSTER_COUNT) = key >> (64 - CLUSTER_BITS)
//! side_to_move           = key & 1
//! in_cluster_key_frag    = key & 0x1f_ffff
//! ```
//!
//! The top `CLUSTER_BITS` bits select the cluster and the low 21 are the stored
//! key fragment — disjoint ranges, so [`key`] sets each independently. Bit 0 of
//! a key is the side to move, and the table makes it cluster-index bit 0, so
//! [`key`] puts the fragment it is given in bits 1 and up and leaves bit 0 to
//! [`sided`]. Fixing `hi` **and** the side keeps a family of keys in one
//! cluster while the fragment varies.
//!
//! The bits between are read by neither, which is why [`key_mid`] exists: a key
//! varying only there is indistinguishable from its sibling to the default
//! build and distinguishable to a `tt-entry16` one. That is the whole
//! observable difference between the two layouts.
//!
//! A cluster holds 3 entries by default and 2 under `tt-entry16`, so the two
//! tests whose walk-through only reads correctly for one count carry a
//! `cfg`-selected pair of bodies rather than skipping under the other.
//!
//! Every test here is ignored under miri: each starts by clearing the table,
//! and a clear touches every entry there is — six interpreted atomic writes
//! apiece, tens of thousands of entries even at the small cluster count a miri
//! build fixes. What the `static` itself has to be is covered there by the
//! crate's own unit tests, which only read it.

use std::num::NonZeroU16;
use std::ops::Deref;
use std::sync::{Mutex, MutexGuard};

#[cfg(feature = "verbose3")]
use yorkie_storage::ValueMarks;
use yorkie_storage::{Bound, CLUSTER_COUNT, DEPTH_NONE, TT_ALIGN, TTData, TranspositionTable};

/// Entries per 32-byte cluster, restating the crate-private `CLUSTER_SIZE`.
const CLUSTER_ENTRIES: usize = if cfg!(feature = "tt-entry16") { 2 } else { 3 };

/// Bits of the key the default layout keeps in an entry.
const TAG_BITS: u32 = 21;

/// [`TAG_BITS`] as a mask.
const TAG_MASK: u64 = (1 << TAG_BITS) - 1;

/// How many key bits select a cluster.
const CLUSTER_BITS: u32 = CLUSTER_COUNT.trailing_zeros();

/// Where the cluster-selecting bits start.
const CLUSTER_SHIFT: u32 = 64 - CLUSTER_BITS;

/// Serialises the tests against the one shared table (see the module docs).
static TT_LOCK: Mutex<()> = Mutex::new(());

/// Exclusive use of the emptied table, released when the binding goes out of
/// scope. Derefs to the table, so a test writes `&tt` where a
/// `&TranspositionTable` is wanted.
struct TtHandle {
    _guard: MutexGuard<'static, ()>,
    tt: &'static TranspositionTable,
}

impl Deref for TtHandle {
    type Target = TranspositionTable;

    fn deref(&self) -> &TranspositionTable {
        self.tt
    }
}

fn fresh_tt() -> TtHandle {
    // A panicking test leaves the lock poisoned; the next test wants the table,
    // not the panic, and empties it before reading anything.
    let guard = TT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tt = TranspositionTable::shared();
    tt.clear();
    TtHandle { _guard: guard, tt }
}

/// Build a key that lands in cluster `hi` (before the side fold) with
/// in-cluster fragment `frag`. Requires `hi < 2^CLUSTER_BITS`.
fn key(hi: u64, frag: u16) -> u64 {
    key_mid(hi, 0, frag)
}

/// [`key`] with the otherwise-unused middle bits set to `mid`.
fn key_mid(hi: u64, mid: u64, frag: u16) -> u64 {
    assert!(
        CLUSTER_COUNT.is_power_of_two(),
        "this addressing model needs a power-of-two cluster count, got {CLUSTER_COUNT}"
    );
    assert!(hi < (1 << CLUSTER_BITS));
    assert!(mid < (1 << (CLUSTER_SHIFT - TAG_BITS)));
    (hi << CLUSTER_SHIFT) | (mid << TAG_BITS) | (frag as u64) << 1
}

/// `k` with `side` (0 or 1) as its side-to-move bit.
fn sided(k: u64, side: u8) -> u64 {
    (k & !1) | (side as u64 & 1)
}

/// The probe predicate of a caller for which every stored move rebuilds.
fn any(_: NonZeroU16) -> bool {
    true
}

/// Probe `k` and store through the returned writer, at the table's current
/// generation, leaving the entry unmarked.
#[expect(clippy::too_many_arguments)]
fn store(
    tt: &TranspositionTable,
    k: u64,
    side: u8,
    value: i32,
    pv: bool,
    bound: Bound,
    depth: i32,
    mv: u16,
    eval: i32,
) {
    let k = sided(k, side);
    let generation = tt.generation();
    let (_, _, w) = tt.probe(k, any);
    w.write(
        k,
        value,
        pv,
        bound,
        depth,
        NonZeroU16::new(mv),
        eval,
        generation,
        #[cfg(feature = "verbose3")]
        ValueMarks::NONE,
        #[cfg(feature = "verbose1")]
        &mut 0,
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn store_probe_round_trip_every_field() {
    let tt = fresh_tt();

    let k = key(100, 0x1234);
    let side = 0;

    // Miss on an empty table.
    let (found, data, w) = tt.probe(sided(k, side), any);
    assert!(!found);
    assert_eq!(data, miss_sentinel());
    w.write(
        k,
        -321,
        true,
        Bound::Lower,
        17,
        NonZeroU16::new(0x0abc),
        -654,
        tt_generation_zero(),
        #[cfg(feature = "verbose3")]
        ValueMarks::NONE,
        #[cfg(feature = "verbose1")]
        &mut 0,
    );

    // Hit: every field survives the round trip.
    let (found, data, _) = tt.probe(sided(k, side), any);
    assert!(found);
    assert_eq!(data.value, -321);
    assert_eq!(data.eval, -654);
    assert_eq!(data.depth, 17);
    assert_eq!(data.bound, Bound::Lower);
    assert!(data.is_pv);
    assert_eq!(data.move16, NonZeroU16::new(0x0abc));
}

#[cfg_attr(miri, ignore)]
#[test]
fn every_bound_and_pv_combination_round_trips() {
    let tt = fresh_tt();
    let side = 1;

    for (i, bound) in [Bound::None, Bound::Upper, Bound::Lower, Bound::Exact]
        .into_iter()
        .enumerate()
    {
        for pv in [false, true] {
            // Distinct fragment per case so they don't overwrite each other.
            let frag = 0x100 + (i as u16) * 2 + pv as u16;
            let k = key(7, frag);
            store(&tt, k, side, 10 + i as i32, pv, bound, 5, frag, -10);
            let (found, data, _) = tt.probe(sided(k, side), any);
            assert!(found, "bound={bound:?} pv={pv} should be found");
            assert_eq!(data.bound, bound);
            assert_eq!(data.is_pv, pv);
            assert_eq!(data.value, 10 + i as i32);
        }
    }
}

#[cfg_attr(miri, ignore)]
#[test]
fn miss_on_wrong_key() {
    let tt = fresh_tt();
    let side = 0;

    let stored = key(42, 0xBEEF);
    store(&tt, stored, side, 100, false, Bound::Exact, 8, 0x0111, 100);

    // Same cluster, different fragment → miss.
    let (found, data, _) = tt.probe(sided(key(42, 0xBEE0), side), any);
    assert!(!found);
    assert_eq!(data, miss_sentinel());

    // Different cluster entirely → miss.
    let (found, _, _) = tt.probe(sided(key(99, 0xBEEF), side), any);
    assert!(!found);

    // Same key but opposite side lands in a different cluster → miss.
    let (found, _, _) = tt.probe(sided(stored, 1), any);
    assert!(!found);
}

#[cfg_attr(miri, ignore)]
#[test]
#[cfg(not(feature = "tt-entry16"))]
fn replacement_evicts_lowest_priority_entry() {
    // Fill one three-entry cluster, all written at generation 0 so every
    // relative_age is 0 and replace_priority == depth8 == depth − DEPTH_NONE.
    //
    //   slot 0: frag 1, depth 10 → depth8 13, priority 13
    //   slot 1: frag 2, depth  5 → depth8  8, priority  8   ← lowest
    //   slot 2: frag 3, depth 20 → depth8 23, priority 23
    //
    // A miss then replaces the lowest-priority entry, i.e. slot 1 (frag 2).
    let tt = fresh_tt();
    let side = 0;
    let hi = 100;

    store(&tt, key(hi, 1), side, 0, false, Bound::Lower, 10, 1, 0);
    store(&tt, key(hi, 2), side, 0, false, Bound::Lower, 5, 2, 0);
    store(&tt, key(hi, 3), side, 0, false, Bound::Lower, 20, 3, 0);

    // All three present before the eviction.
    assert!(tt.probe(sided(key(hi, 1), side), any).0);
    assert!(tt.probe(sided(key(hi, 2), side), any).0);
    assert!(tt.probe(sided(key(hi, 3), side), any).0);

    // Miss on frag 4 → writer targets the evicted slot; write frag 4 there.
    store(&tt, key(hi, 4), side, 0, false, Bound::Lower, 1, 4, 0);

    // frag 2 (depth 5) was the least valuable and is gone; frags 1, 3, 4 remain.
    assert!(
        !tt.probe(sided(key(hi, 2), side), any).0,
        "frag 2 should have been evicted"
    );
    assert!(
        tt.probe(sided(key(hi, 1), side), any).0,
        "frag 1 should survive"
    );
    assert!(
        tt.probe(sided(key(hi, 3), side), any).0,
        "frag 3 should survive"
    );
    assert!(
        tt.probe(sided(key(hi, 4), side), any).0,
        "frag 4 should now be present"
    );
}

/// The `tt-entry16` counterpart: the same replacement scan over a **2**-entry
/// cluster. Two entries fill it, and the third store evicts the shallower one.
#[cfg_attr(miri, ignore)]
#[test]
#[cfg(feature = "tt-entry16")]
fn replacement_evicts_lowest_priority_entry() {
    // Both written at generation 0, so every relative_age is 0 and
    // replace_priority == depth8 == depth − DEPTH_NONE.
    //
    //   slot 0: frag 2, depth 10 → depth8 13, priority 13
    //   slot 1: frag 4, depth  5 → depth8  8, priority  8   ← lowest
    //
    // The cluster is now full, so a miss replaces slot 1 (frag 4).
    let tt = fresh_tt();
    let side = 0;
    let hi = 100;

    store(&tt, key(hi, 8), side, 0, false, Bound::Lower, 10, 1, 0);
    store(&tt, key(hi, 16), side, 0, false, Bound::Lower, 5, 2, 0);

    // Both present before the eviction.
    assert!(tt.probe(sided(key(hi, 8), side), any).0);
    assert!(tt.probe(sided(key(hi, 16), side), any).0);

    // Miss on frag 24 → writer targets the evicted slot; write frag 24 there.
    store(&tt, key(hi, 24), side, 0, false, Bound::Lower, 1, 3, 0);

    assert!(
        !tt.probe(sided(key(hi, 16), side), any).0,
        "frag 16 (depth 5) should have been evicted"
    );
    assert!(
        tt.probe(sided(key(hi, 8), side), any).0,
        "frag 8 should survive"
    );
    assert!(
        tt.probe(sided(key(hi, 24), side), any).0,
        "frag 24 should now be present"
    );
}

#[cfg_attr(miri, ignore)]
#[test]
#[cfg(not(feature = "tt-entry16"))]
fn generation_aging_lowers_replacement_priority() {
    // A deep-but-old entry loses to a shallow-but-fresh one once enough
    // generations pass, because replace_priority = depth8 − 8·relative_age.
    //
    // After three new_search() bumps the table is at generation 3:
    //   P: frag 1, depth 20, gen 0 → depth8 23, age 3, priority 23 − 24 = −1  ← lowest
    //   Q: frag 2, depth  3, gen 3 → depth8  6, age 0, priority  6
    //   R: frag 3, depth  8, gen 3 → depth8 11, age 0, priority 11
    //
    // Without aging P's priority would be 23 (highest, never evicted); aging
    // flips it to the lowest, so the miss evicts P.
    let tt = fresh_tt();
    let side = 0;
    let hi = 200;

    // P written at generation 0.
    assert_eq!(tt.generation(), 0);
    store(&tt, key(hi, 1), side, 0, false, Bound::Lower, 20, 1, 0);

    // Advance to generation 3, then write Q and R.
    tt.new_search();
    tt.new_search();
    tt.new_search();
    assert_eq!(tt.generation(), 3);
    store(&tt, key(hi, 2), side, 0, false, Bound::Lower, 3, 2, 0);
    store(&tt, key(hi, 3), side, 0, false, Bound::Lower, 8, 3, 0);

    // Sanity: all three occupy the cluster.
    assert!(tt.probe(sided(key(hi, 1), side), any).0);
    assert!(tt.probe(sided(key(hi, 2), side), any).0);
    assert!(tt.probe(sided(key(hi, 3), side), any).0);

    // Miss → evicts the aged, deep entry P (frag 1).
    store(&tt, key(hi, 4), side, 0, false, Bound::Lower, 1, 4, 3);
    assert!(
        !tt.probe(sided(key(hi, 1), side), any).0,
        "aged deep entry P should be evicted"
    );
    assert!(
        tt.probe(sided(key(hi, 2), side), any).0,
        "fresh shallow entry Q should survive"
    );
    assert!(
        tt.probe(sided(key(hi, 3), side), any).0,
        "fresh entry R should survive"
    );
}

/// The `tt-entry16` counterpart: the same generation arithmetic over a
/// **2**-entry cluster. `relative_age` and the `− 8·age` weighting are shared
/// code, so what this pins is that the smaller scan still applies them.
#[cfg_attr(miri, ignore)]
#[test]
#[cfg(feature = "tt-entry16")]
fn generation_aging_lowers_replacement_priority() {
    // After three new_search() bumps the table is at generation 3:
    //   P: frag 8, depth 20, gen 0 → depth8 23, age 3, priority 23 − 24 = −1  ← lowest
    //   Q: frag 16, depth  3, gen 3 → depth8  6, age 0, priority  6
    //
    // Without aging P's priority would be 23 — higher than Q's 6, so Q would be
    // the victim. Aging flips the order and the miss evicts P instead.
    let tt = fresh_tt();
    let side = 0;
    let hi = 200;

    // P written at generation 0.
    assert_eq!(tt.generation(), 0);
    store(&tt, key(hi, 8), side, 0, false, Bound::Lower, 20, 1, 0);

    // Advance to generation 3, then write Q.
    tt.new_search();
    tt.new_search();
    tt.new_search();
    assert_eq!(tt.generation(), 3);
    store(&tt, key(hi, 16), side, 0, false, Bound::Lower, 3, 2, 0);

    // Sanity: both occupy the cluster.
    assert!(tt.probe(sided(key(hi, 8), side), any).0);
    assert!(tt.probe(sided(key(hi, 16), side), any).0);

    // Miss → evicts the aged, deep entry P (frag 8), not the shallow fresh Q.
    store(&tt, key(hi, 24), side, 0, false, Bound::Lower, 1, 3, 3);
    assert!(
        !tt.probe(sided(key(hi, 8), side), any).0,
        "aged deep entry P should be evicted"
    );
    assert!(
        tt.probe(sided(key(hi, 16), side), any).0,
        "fresh shallow entry Q should survive"
    );
    assert!(
        tt.probe(sided(key(hi, 24), side), any).0,
        "frag 24 should now be present"
    );
}

/// The entry-count half of the `tt-entry16` trade, as behaviour rather than a
/// layout constant.
#[cfg_attr(miri, ignore)]
#[test]
fn a_cluster_holds_exactly_cluster_size_positions() {
    let tt = fresh_tt();
    let side = 0;
    let hi = 555;

    let frag = |i: u16| i * 8;

    // Equal depth throughout, so nothing is preferentially retained and the
    // test turns purely on capacity.
    for i in 1..=CLUSTER_ENTRIES as u16 {
        let f = frag(i);
        store(&tt, key(hi, f), side, 0, false, Bound::Lower, 7, f, 0);
    }
    for i in 1..=CLUSTER_ENTRIES as u16 {
        let f = frag(i);
        assert!(
            tt.probe(sided(key(hi, f), side), any).0,
            "a full cluster must retain all {CLUSTER_ENTRIES} of its entries (frag {f} missing)"
        );
    }

    // One more distinct position than the cluster can hold: it is stored, and
    // exactly one of the previous occupants is gone.
    let extra = frag(CLUSTER_ENTRIES as u16 + 1);
    store(
        &tt,
        key(hi, extra),
        side,
        0,
        false,
        Bound::Lower,
        7,
        extra,
        0,
    );
    assert!(
        tt.probe(sided(key(hi, extra), side), any).0,
        "the new entry is present"
    );
    let survivors = (1..=CLUSTER_ENTRIES as u16)
        .filter(|&i| tt.probe(sided(key(hi, frag(i)), side), any).0)
        .count();
    assert_eq!(
        survivors,
        CLUSTER_ENTRIES - 1,
        "storing a {}th position must displace exactly one",
        CLUSTER_ENTRIES + 1
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn save_preserves_move_when_new_move_absent() {
    // The reference keeps the old move when the incoming one is none and the
    // key still matches.
    let tt = fresh_tt();
    let side = 0;
    let k = key(300, 0x55);

    store(&tt, k, side, 1, false, Bound::Lower, 10, 0x0777, 1);
    // Same key, mv = 0, deeper: refreshes value, keeps move.
    store(&tt, k, side, 2, false, Bound::Lower, 12, 0, 2);

    let (found, data, _) = tt.probe(sided(k, side), any);
    assert!(found);
    assert_eq!(
        data.move16,
        NonZeroU16::new(0x0777),
        "old move retained when new move is absent"
    );
    assert_eq!(data.value, 2, "value refreshed");
    assert_eq!(data.depth, 12, "depth refreshed");
}

/// The replacement rule and the aging, run through one store sequence that
/// reads the same in both layouts: the cluster is filled to however many
/// entries it holds, the shallowest of them is the victim of a new position
/// one search later, and a declined store ages the mate bound beside it by one
/// ply in either layout.
#[cfg_attr(miri, ignore)]
#[test]
fn the_replacement_rule_and_the_aging_are_the_same_in_both_layouts() {
    const MATE_BOUND: i32 = 31990;
    let tt = fresh_tt();
    let side = 1;
    let hi = 777;
    let family: Vec<u64> = (0..CLUSTER_ENTRIES as u16)
        .map(|i| key(hi, 0x100 + i))
        .collect();
    // Slot 0 shallow, slot 1 a deep mate bound, any further slot deeper still.
    for (i, &k) in family.iter().enumerate() {
        let (depth, value) = match i {
            0 => (6, 0),
            1 => (20, MATE_BOUND),
            _ => (30, 0),
        };
        store(&tt, k, side, value, false, Bound::Lower, depth, 0x10, 0);
    }

    // A shallow store of the mate bound's own position is declined, and ages
    // it instead.
    store(
        &tt,
        family[1],
        side,
        MATE_BOUND,
        false,
        Bound::Lower,
        1,
        0x10,
        0,
    );
    let (found, data, _) = tt.probe(sided(family[1], side), any);
    assert!(found);
    assert_eq!(data.value, MATE_BOUND, "the store was declined");
    assert_eq!(data.depth, 19, "and aged the bound by one");

    // The same store over a bound that is not decisive changes nothing.
    store(&tt, family[0], side, 0, false, Bound::Lower, 1, 0x10, 0);
    assert_eq!(tt.probe(sided(family[0], side), any).1.depth, 6);

    // One search later a new position takes the shallowest entry.
    tt.new_search();
    let newcomer = key(hi, 0x200);
    store(&tt, newcomer, side, 5, false, Bound::Lower, 3, 0x20, 0);
    assert!(tt.probe(sided(newcomer, side), any).0);
    assert!(
        !tt.probe(sided(family[0], side), any).0,
        "the depth-6 entry went"
    );
    for &k in &family[1..] {
        assert!(tt.probe(sided(k, side), any).0, "the deeper entries stay");
    }
}

/// `penalize` lowers the depth of the entry a probe found, by whatever it is
/// given, and an entry penalised to nothing is empty.
#[cfg_attr(miri, ignore)]
#[test]
fn penalize_lowers_the_found_entrys_depth() {
    let tt = fresh_tt();
    let side = 0;
    let k = key(55, 0x0abc);
    store(&tt, k, side, 7, false, Bound::Lower, 12, 0x11, 7);

    let (_, _, slot) = tt.locate(sided(k, side), any);
    tt.penalize_at(slot, 2);
    let (found, data, w) = tt.probe(sided(k, side), any);
    assert!(found);
    assert_eq!(data.depth, 10);
    assert_eq!(data.value, 7, "the payload stays");

    w.penalize(100);
    assert!(
        !tt.probe(sided(k, side), any).0,
        "nothing is left of the entry"
    );
}

/// Probe `k` through `fits` and store a lower bound through the writer the
/// probe returned, whether it hit or missed.
#[cfg(not(feature = "tt-entry16"))]
fn store_through(
    tt: &TranspositionTable,
    k: u64,
    side: u8,
    fits: impl Fn(NonZeroU16) -> bool,
    value: i32,
    depth: i32,
    mv: u16,
) {
    let k = sided(k, side);
    let generation = tt.generation();
    let (_, _, w) = tt.probe(k, fits);
    w.write(
        k,
        value,
        false,
        Bound::Lower,
        depth,
        NonZeroU16::new(mv),
        value,
        generation,
        #[cfg(feature = "verbose3")]
        ValueMarks::NONE,
        #[cfg(feature = "verbose1")]
        &mut 0,
    );
}

/// A key match whose move the probing position cannot rebuild is a miss, in
/// either layout.
#[cfg_attr(miri, ignore)]
#[test]
fn a_match_whose_move_does_not_fit_is_a_miss() {
    let tt = fresh_tt();
    let side = 1;
    let k = key(500, 0x4321);
    store(&tt, k, side, 77, false, Bound::Exact, 9, 0x0111, 70);

    let (found, data, _) = tt.probe(sided(k, side), |m| m.get() != 0x0111);
    assert!(!found);
    assert_eq!(data, miss_sentinel());

    let (found, data, _) = tt.probe(sided(k, side), |m| m.get() == 0x0111);
    assert!(found);
    assert_eq!(data.value, 77);
}

/// Two positions in one cluster under one 21-bit tag: what the default
/// layout's probe makes of the collision. A `tt-entry16` build tells them
/// apart by the whole key, so the collision does not arise there.
#[cfg(not(feature = "tt-entry16"))]
mod tag_collisions {
    use super::*;

    const HI: u64 = 600;
    const TAG: u16 = 0x2468;
    const SIDE: u8 = 0;
    const A_MOVE: u16 = 0x0111;
    const B_MOVE: u16 = 0x0222;

    /// Position A, the entry already stored.
    fn a() -> u64 {
        key_mid(HI, 1, TAG)
    }
    /// Position B, probing: same cluster, same tag, another key.
    fn b() -> u64 {
        key_mid(HI, 2, TAG)
    }
    /// B's predicate: A's move does not rebuild in B, anything else does.
    fn b_fits(m: NonZeroU16) -> bool {
        m.get() != A_MOVE
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn the_probe_skips_the_first_match_and_finds_the_second() {
        let tt = fresh_tt();
        store(&tt, a(), SIDE, 100, false, Bound::Lower, 10, A_MOVE, 100);

        // B misses past A's entry and stores beside it.
        let (found, _, _) = tt.probe(sided(b(), SIDE), b_fits);
        assert!(!found, "A's entry must not answer B's probe");
        store_through(&tt, b(), SIDE, b_fits, 200, 6, B_MOVE);

        let (found, data, _) = tt.probe(sided(b(), SIDE), b_fits);
        assert!(found, "B's own entry, second in the cluster, is found");
        assert_eq!(data.value, 200);
        assert_eq!(data.move16, NonZeroU16::new(B_MOVE));

        // A, with a predicate that rejects B's move, still reads its own.
        let (found, data, _) = tt.probe(sided(a(), SIDE), |m| m.get() != B_MOVE);
        assert!(found);
        assert_eq!(data.value, 100);
    }

    /// With the cluster full, the miss's writer is the entry the replacement
    /// rule picks over all three, the skipped match among them. Here A's
    /// entry is the shallowest, so B's store replaces it.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_miss_past_a_shallow_match_replaces_that_match() {
        let tt = fresh_tt();
        store(&tt, a(), SIDE, 100, false, Bound::Lower, 2, A_MOVE, 100);
        store(&tt, key(HI, 1), SIDE, 1, false, Bound::Lower, 10, 1, 0);
        store(&tt, key(HI, 3), SIDE, 3, false, Bound::Lower, 20, 3, 0);

        store_through(&tt, b(), SIDE, b_fits, 200, 1, B_MOVE);

        let (found, data, _) = tt.probe(sided(a(), SIDE), any);
        assert!(found);
        assert_eq!(data.value, 200, "B's store went into A's slot");
        assert!(tt.probe(sided(key(HI, 1), SIDE), any).0);
        assert!(tt.probe(sided(key(HI, 3), SIDE), any).0);
    }

    /// Here A's entry is the deepest, so B's store replaces the shallowest of
    /// the other two and A's survives.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_miss_past_a_deep_match_replaces_the_shallowest_other() {
        let tt = fresh_tt();
        store(&tt, a(), SIDE, 100, false, Bound::Lower, 20, A_MOVE, 100);
        store(&tt, key(HI, 1), SIDE, 1, false, Bound::Lower, 5, 1, 0);
        store(&tt, key(HI, 3), SIDE, 3, false, Bound::Lower, 10, 3, 0);

        store_through(&tt, b(), SIDE, b_fits, 200, 1, B_MOVE);

        assert!(
            !tt.probe(sided(key(HI, 1), SIDE), any).0,
            "the depth-5 entry went"
        );
        assert!(tt.probe(sided(key(HI, 3), SIDE), any).0);
        let (found, data, _) = tt.probe(sided(a(), SIDE), |m| m.get() == A_MOVE);
        assert!(found);
        assert_eq!(data.value, 100, "A's entry survives");
        let (found, data, _) = tt.probe(sided(b(), SIDE), b_fits);
        assert!(found);
        assert_eq!(data.value, 200);
    }

    /// An entry with no move gives nothing to test, so it answers B's probe
    /// as before, whatever the predicate.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_match_without_a_move_is_a_hit() {
        let tt = fresh_tt();
        store(&tt, a(), SIDE, 100, false, Bound::Lower, 10, 0, 100);

        let (found, data, _) = tt.probe(sided(b(), SIDE), |_| false);
        assert!(found);
        assert_eq!(data.value, 100);
        assert_eq!(data.move16, None);
    }
}

/// The table's size and placement, as a caller outside the crate sees them:
/// the reference's `clusterCount = mb · 1024 · 1024 / sizeof(Cluster = 32)`,
/// on a huge-page boundary, with nothing able to move either.
#[cfg_attr(miri, ignore)]
#[test]
fn the_table_is_sized_and_aligned_before_anything_runs() {
    let tt = fresh_tt();
    let (addr, bytes) = tt.backing_region();

    // A miri build fixes the count instead of folding it from `usi_hash`, so
    // the MiB it is a whole number of is not a property it has.
    #[cfg(not(miri))]
    assert_eq!(
        CLUSTER_COUNT % 32_768,
        0,
        "a whole number of MiB of clusters"
    );
    #[cfg(miri)]
    assert_eq!(CLUSTER_COUNT, 8192, "the count a miri build fixes");
    assert_eq!(addr % TT_ALIGN, 0, "the table starts on a huge page");
    assert_eq!(bytes % TT_ALIGN, 0, "and covers whole ones");
    assert!(bytes >= CLUSTER_COUNT * 32);
}

#[cfg_attr(miri, ignore)]
#[test]
fn clear_zeroes_entries_and_generation() {
    let tt = fresh_tt();
    tt.new_search();
    let k = key(11, 0x22);
    store(&tt, k, 0, 5, false, Bound::Exact, 9, 0x22, 5);
    assert!(tt.probe(sided(k, 0), any).0);

    tt.clear();
    assert_eq!(tt.generation(), 0, "clear resets generation");
    assert!(!tt.probe(sided(k, 0), any).0, "clear empties every entry");
}

#[cfg_attr(miri, ignore)]
#[test]
fn new_search_wraps_within_five_bits() {
    let tt = fresh_tt();
    // 32 bumps wrap 0 → 0 (generation is 5 bits: 0..=31).
    for _ in 0..31 {
        tt.new_search();
    }
    assert_eq!(tt.generation(), 31);
    tt.new_search();
    assert_eq!(tt.generation(), 0, "generation wraps at 2^5");
}

#[cfg_attr(miri, ignore)]
#[test]
fn determinism_identical_sequences_yield_identical_tables() {
    fn run(tt: &TranspositionTable) -> (Vec<(bool, TTData)>, u8) {
        tt.clear();
        let entry = |f: u16| {
            (
                key((f as u64) * 3, f.wrapping_mul(37).wrapping_add(1)),
                (f & 1) as u8,
            )
        };
        for round in 0..4 {
            tt.new_search();
            for f in 1..=6u16 {
                let (k, side) = entry(f);
                store(
                    tt,
                    k,
                    side,
                    (round * 100 + f as i32) - 250,
                    f % 2 == 0,
                    Bound::Lower,
                    (f as i32) + round,
                    f,
                    round * 10,
                );
            }
        }
        let read = (1..=6u16)
            .map(|f| {
                let (k, side) = entry(f);
                let (found, data, _) = tt.probe(sided(k, side), any);
                (found, data)
            })
            .collect();
        (read, tt.generation())
    }

    // The same sequence twice on the one table, each from the emptied state.
    let tt = fresh_tt();
    assert_eq!(run(&tt), run(&tt));
}

#[cfg_attr(miri, ignore)]
#[test]
fn a_cleared_table_reads_back_all_misses() {
    let tt = fresh_tt();
    for hi in 0..2048u64 {
        for side in 0..2u8 {
            // A nonzero fragment cannot match a zeroed entry's `key == 0`, so
            // the probe takes the true miss path.
            let k = key(hi, (hi as u16).wrapping_mul(7) | 8);
            let (found, data, _) = tt.probe(sided(k, side), any);
            assert!(!found, "cleared table entry occupied at hi={hi}");
            assert_eq!(data, miss_sentinel());
        }
    }
}

#[cfg_attr(miri, ignore)]
#[test]
fn many_clear_and_store_cycles_preserve_semantics() {
    // A game after a game after a game: each `usinewgame` empties the table and
    // the next search fills it again.
    let tt = fresh_tt();
    for i in 0..40u64 {
        tt.clear();
        let k = key(i, i as u16);
        store(&tt, k, 0, 3, false, Bound::Exact, 5, i as u16, 3);
        assert!(tt.probe(sided(k, 0), any).0);
        if i > 0 {
            let previous = key(i - 1, (i - 1) as u16);
            assert!(
                !tt.probe(sided(previous, 0), any).0,
                "the clear emptied the last game"
            );
        }
    }
}

/// A diagnostic, not an assertion: report the table's `AnonHugePages` figure
/// from `/proc/self/smaps`. Never fails, since transparent huge pages may be
/// disabled — and the `static` carries no hint of its own until a session's
/// `isready` advises one, so a bare test run is expected to read zero.
#[cfg_attr(miri, ignore)]
#[test]
#[cfg(target_os = "linux")]
fn thp_uptake_diagnostic() {
    use std::fs;

    let tt = fresh_tt();
    let (base, _bytes) = tt.backing_region();
    assert_ne!(base, 0);

    let smaps = match fs::read_to_string("/proc/self/smaps") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("THP diagnostic: /proc/self/smaps unreadable ({e}); skipping");
            return;
        }
    };

    // smaps is a sequence of blocks, each headed by `start-end perms ...`.
    fn header_contains(line: &str, base: u64) -> Option<bool> {
        let range = line
            .split_once(' ')
            .map(|(r, _)| r)
            .filter(|r| r.contains('-'))?;
        let (start, end) = range.split_once('-')?;
        let s = u64::from_str_radix(start, 16).ok()?;
        let e = u64::from_str_radix(end, 16).ok()?;
        Some((s..e).contains(&base))
    }

    let mut in_region = false;
    let mut anon_huge_kb: Option<u64> = None;
    for line in smaps.lines() {
        if let Some(contains) = header_contains(line, base as u64) {
            in_region = contains;
        } else if in_region && let Some(rest) = line.strip_prefix("AnonHugePages:") {
            anon_huge_kb = rest
                .trim()
                .strip_suffix(" kB")
                .and_then(|n| n.trim().parse::<u64>().ok());
            break;
        }
    }

    match anon_huge_kb {
        Some(kb) => eprintln!(
            "THP diagnostic: TT region at {base:#x} backed by {kb} kB AnonHugePages \
             (0 means THP disabled or not yet faulted in)"
        ),
        None => eprintln!(
            "THP diagnostic: no AnonHugePages line found for TT region at {base:#x} \
             (kernel without THP accounting); skipping"
        ),
    }
    // No assertion: huge-page availability is environmental.
}

/// The `TTData` a miss returns.
fn miss_sentinel() -> TTData {
    TTData {
        move16: None,
        value: yorkie_storage::VALUE_NONE,
        eval: yorkie_storage::VALUE_NONE,
        depth: DEPTH_NONE,
        bound: Bound::None,
        is_pv: false,
        #[cfg(feature = "verbose3")]
        marks: ValueMarks::NONE,
    }
}

/// The generation a freshly-resized table starts at.
fn tt_generation_zero() -> u8 {
    0
}

// The two modules below assert the same scenarios against the two layouts, so
// a regression in either direction is a red test rather than a still-green
// suite. Only the aliasing verdict differs: where the wide layout keeps two
// entries apart, the narrow one merges them.

/// Identity under `tt-entry16`: the entry stores the whole 64-bit key, so a hit
/// is exact and no two distinct positions can be mistaken for one another.
#[cfg(feature = "tt-entry16")]
mod wide_key_identity {
    use super::*;

    /// Keys sharing their tag bits but landing in **different** clusters:
    /// neither can be reached by probing the other.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn equal_tags_in_different_clusters_do_not_alias() {
        let tt = fresh_tt();
        let side = 0;

        let a = key(10, 0xBEEF);
        let b = key(20, 0xBEEF);
        assert_eq!(a & TAG_MASK, b & TAG_MASK, "the pair shares its tag bits");

        store(&tt, a, side, 111, false, Bound::Exact, 9, 0x11, 111);
        assert!(
            !tt.probe(sided(b, side), any).0,
            "b must not read a's entry"
        );

        store(&tt, b, side, 222, false, Bound::Exact, 9, 0x22, 222);
        assert_eq!(
            tt.probe(sided(a, side), any).1.value,
            111,
            "a keeps its own payload"
        );
        assert_eq!(
            tt.probe(sided(b, side), any).1.value,
            222,
            "b keeps its own payload"
        );
    }

    /// Keys sharing their tag bits **and** their cluster, differing only in
    /// the middle bits neither the index nor a 21-bit fragment reads.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn same_cluster_and_tag_do_not_alias() {
        let tt = fresh_tt();
        let side = 0;

        let a = key_mid(300, 0, 0xABCD);
        let b = key_mid(300, 1, 0xABCD);
        assert_ne!(a, b);
        assert_eq!(a & TAG_MASK, b & TAG_MASK, "the pair shares its tag bits");
        assert_eq!(a >> CLUSTER_SHIFT, b >> CLUSTER_SHIFT, "and its cluster");

        store(&tt, a, side, 111, false, Bound::Exact, 9, 0x11, 111);
        assert!(
            !tt.probe(sided(b, side), any).0,
            "a 64-bit key must not be matched by a sibling that differs above the tag bits"
        );

        store(&tt, b, side, 222, true, Bound::Lower, 12, 0x22, 222);

        let (found_a, data_a, _) = tt.probe(sided(a, side), any);
        assert!(found_a, "a survives — b took the cluster's other entry");
        assert_eq!(data_a.value, 111);
        assert_eq!(data_a.move16, NonZeroU16::new(0x11));
        assert_eq!(data_a.depth, 9);

        let (found_b, data_b, _) = tt.probe(sided(b, side), any);
        assert!(found_b);
        assert_eq!(data_b.value, 222);
        assert_eq!(data_b.move16, NonZeroU16::new(0x22));
        assert_eq!(data_b.depth, 12);
    }

    /// Every middle bit is load-bearing, one at a time.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn every_middle_bit_participates_in_identity() {
        let tt = fresh_tt();
        let side = 0;
        let hi = 4000;

        for bit in 16..CLUSTER_SHIFT {
            // Earlier iterations may still occupy the cluster's other entry,
            // but every key here has a zero middle part while every sibling has
            // a nonzero one, so no leftover can be mistaken for a sibling.
            let base = key_mid(hi, 0, (bit as u16).wrapping_mul(7) | 1);
            let sibling = base | (1u64 << bit);
            assert_ne!(base, sibling);
            assert_eq!(base as u16, sibling as u16);
            assert_eq!(base >> CLUSTER_SHIFT, sibling >> CLUSTER_SHIFT);

            store(&tt, base, side, 5, false, Bound::Exact, 9, 0x33, 5);
            assert!(
                !tt.probe(sided(sibling, side), any).0,
                "key bit {bit} must take part in the identity check"
            );
        }
    }
}

/// Identity in the default layout, where a hit is a 21-bit match and a
/// same-cluster sibling *does* alias. This is the reference's behaviour, and
/// the reason the search validates every TT move against the position.
#[cfg(not(feature = "tt-entry16"))]
mod narrow_key_identity {
    use super::*;

    /// Keys sharing their tag bits but landing in different clusters still
    /// do not alias: this half of identity is layout-independent.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn equal_tags_in_different_clusters_do_not_alias() {
        let tt = fresh_tt();
        let side = 0;

        let a = key(10, 0xBEEF);
        let b = key(20, 0xBEEF);
        assert_eq!(a & TAG_MASK, b & TAG_MASK, "the pair shares its tag bits");

        store(&tt, a, side, 111, false, Bound::Exact, 9, 0x11, 111);
        assert!(
            !tt.probe(sided(b, side), any).0,
            "b must not read a's entry"
        );

        store(&tt, b, side, 222, false, Bound::Exact, 9, 0x22, 222);
        assert_eq!(
            tt.probe(sided(a, side), any).1.value,
            111,
            "a keeps its own payload"
        );
        assert_eq!(
            tt.probe(sided(b, side), any).1.value,
            222,
            "b keeps its own payload"
        );
    }

    /// Keys sharing their cluster and their tag bits **do** alias here — the
    /// ~1/2²¹-per-entry false hit the reference lives with.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn same_cluster_and_tag_alias() {
        let tt = fresh_tt();
        let side = 0;

        let a = key_mid(300, 0, 0xABCD);
        let b = key_mid(300, 1, 0xABCD);
        assert_ne!(a, b);

        store(&tt, a, side, 111, false, Bound::Exact, 9, 0x11, 111);

        let (found_b, data_b, _) = tt.probe(sided(b, side), any);
        assert!(found_b, "a 21-bit key cannot tell b from a");
        assert_eq!(data_b.value, 111, "b reads a's payload");

        // Writing through b lands in the same entry, so a now reads b's data.
        store(&tt, b, side, 222, true, Bound::Lower, 12, 0x22, 222);
        let (found_a, data_a, _) = tt.probe(sided(a, side), any);
        assert!(found_a);
        assert_eq!(data_a.value, 222, "the two share one entry");
        assert_eq!(data_a.move16, NonZeroU16::new(0x22));
    }
}

/// The per-entry value marks, which exist only at `verbose3`. The search's
/// rule for *when* an entry is marked is the Search layer's; what is pinned
/// here is that marks written for one entry come back for that entry and no
/// other, follow the payload through the replacement policy, and go when the
/// table is cleared.
#[cfg(feature = "verbose3")]
mod value_marks {
    use super::*;

    /// One flag set and the other two clear, so a test naming a flag cannot
    /// pass on a layout that confuses it with its neighbour.
    const PATH_DEP: ValueMarks = ValueMarks {
        path_dep: true,
        decl_rule: false,
        move_limit: false,
    };
    const DECL_RULE: ValueMarks = ValueMarks {
        path_dep: false,
        decl_rule: true,
        move_limit: false,
    };
    const MOVE_LIMIT: ValueMarks = ValueMarks {
        path_dep: false,
        decl_rule: false,
        move_limit: true,
    };
    const ALL: ValueMarks = ValueMarks {
        path_dep: true,
        decl_rule: true,
        move_limit: true,
    };

    /// [`store`], with the marks it leaves clear spelled out.
    #[expect(clippy::too_many_arguments)]
    fn store_marked(
        tt: &TranspositionTable,
        k: u64,
        side: u8,
        value: i32,
        pv: bool,
        bound: Bound,
        depth: i32,
        mv: u16,
        eval: i32,
        marks: ValueMarks,
    ) {
        let k = sided(k, side);
        let generation = tt.generation();
        let (_, _, w) = tt.probe(k, any);
        w.write(
            k,
            value,
            pv,
            bound,
            depth,
            NonZeroU16::new(mv),
            eval,
            generation,
            marks,
            &mut 0,
        );
    }

    /// `CLUSTER_ENTRIES` keys that share one cluster.
    fn cluster_family(hi: u64) -> Vec<u64> {
        (0..CLUSTER_ENTRIES)
            .map(|i| key(hi, 0x10 + (i as u16) * 0x10))
            .collect()
    }

    /// Each flag survives the round trip on its own, so none of them is stored
    /// over another.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn every_mark_reads_back_independently() {
        let tt = fresh_tt();
        let side = 0;
        let k = key(64, 0x0102);

        for marks in [
            ValueMarks::NONE,
            PATH_DEP,
            DECL_RULE,
            MOVE_LIMIT,
            ALL,
            ValueMarks {
                path_dep: false,
                decl_rule: true,
                move_limit: true,
            },
        ] {
            store_marked(&tt, k, side, 10, false, Bound::Exact, 8, 0x11, 0, marks);
            assert_eq!(tt.probe(sided(k, side), any).1.marks, marks);
        }
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_stored_mark_reads_back_and_a_rewrite_replaces_it() {
        let tt = fresh_tt();
        let side = 0;
        let k = key(64, 0x0102);

        store_marked(&tt, k, side, 10, false, Bound::Exact, 8, 0x11, 0, ALL);
        assert_eq!(tt.probe(sided(k, side), any).1.marks, ALL);

        // The same slot, rewritten unmarked: the marks follow the payload
        // rather than accumulating.
        store_marked(
            &tt,
            k,
            side,
            20,
            false,
            Bound::Exact,
            8,
            0x11,
            0,
            ValueMarks::NONE,
        );
        let (found, data, _) = tt.probe(sided(k, side), any);
        assert!(found);
        assert_eq!(data.value, 20);
        assert_eq!(data.marks, ValueMarks::NONE);
    }

    /// A miss carries no mark, whatever the entry it would replace holds.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn the_miss_sentinel_is_unmarked() {
        let tt = fresh_tt();
        let side = 0;

        store_marked(
            &tt,
            key(70, 0x0010),
            side,
            10,
            false,
            Bound::Exact,
            8,
            0x11,
            0,
            ALL,
        );
        let (found, data, _) = tt.probe(sided(key(70, 0x0020), side), any);
        assert!(!found);
        assert_eq!(data, miss_sentinel());
    }

    /// Every entry of one cluster carries its own marks. In the default layout
    /// they share a single word, so this is what says the per-slot writes do
    /// not clobber each other.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn entries_sharing_a_cluster_keep_their_own_marks() {
        let tt = fresh_tt();
        let side = 1;
        let family = cluster_family(88);
        // A different flag per slot, so neither an all-set nor an all-clear
        // word would pass, and a field written at the wrong offset lands on a
        // neighbour that expects something else.
        let expected = |i: usize| [PATH_DEP, DECL_RULE, MOVE_LIMIT][i % 3];

        for (i, &k) in family.iter().enumerate() {
            store_marked(
                &tt,
                k,
                side,
                i as i32,
                false,
                Bound::Exact,
                8,
                0x20 + i as u16,
                0,
                expected(i),
            );
        }
        for (i, &k) in family.iter().enumerate() {
            let (found, data, _) = tt.probe(sided(k, side), any);
            assert!(found, "entry {i} must still be there");
            assert_eq!(data.value, i as i32);
            assert_eq!(data.marks, expected(i), "entry {i} carries its own marks");
        }

        // Rewriting one entry's marks leaves its neighbours' alone.
        store_marked(
            &tt,
            family[0],
            side,
            0,
            false,
            Bound::Exact,
            8,
            0x20,
            0,
            ValueMarks::NONE,
        );
        for (i, &k) in family.iter().enumerate() {
            let want = if i == 0 {
                ValueMarks::NONE
            } else {
                expected(i)
            };
            assert_eq!(tt.probe(sided(k, side), any).1.marks, want, "entry {i}");
        }
    }

    /// A write the replacement policy declines leaves the marks as they are,
    /// like every other field of the entry it kept.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_declined_write_leaves_the_mark_alone() {
        let tt = fresh_tt();
        let side = 0;
        let k = key(96, 0x0303);

        store_marked(&tt, k, side, 10, true, Bound::Exact, 40, 0x11, 0, ALL);
        // Shallow, non-exact, same position and generation: declined.
        store_marked(
            &tt,
            k,
            side,
            99,
            false,
            Bound::Lower,
            1,
            0x22,
            0,
            ValueMarks::NONE,
        );

        let (found, data, _) = tt.probe(sided(k, side), any);
        assert!(found);
        assert_eq!(data.value, 10, "the declined write kept the deep entry");
        assert_eq!(data.marks, ALL, "and with it the marks");
    }

    /// A miss reports no marks whatever the slot holds, so the slots are read
    /// through the all-zero key instead: in both layouts it matches the first
    /// empty entry of cluster 0, and the probe returns that entry's contents
    /// marks included. Occupying each slot in turn moves the match to the next.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn clear_drops_the_marks_with_the_entries() {
        let tt = fresh_tt();
        let side = 0;
        let family = cluster_family(0);

        for &k in &family {
            store_marked(&tt, k, side, 1, false, Bound::Exact, 8, 0x11, 0, ALL);
        }
        tt.clear();
        for &k in &family {
            let (found, data, _) = tt.probe(sided(k, side), any);
            assert!(!found, "clear empties every entry");
            assert_eq!(data, miss_sentinel());
        }

        for (i, &k) in family.iter().enumerate() {
            let (found, data, _) = tt.probe(sided(0, side), any);
            assert!(!found);
            assert_eq!(data.marks, ValueMarks::NONE, "entry {i} kept its marks");
            store_marked(
                &tt,
                k,
                side,
                1,
                false,
                Bound::Exact,
                8,
                0x11,
                0,
                ValueMarks::NONE,
            );
        }
    }

    /// Under `tt-entry16` the marks are the stored key's top three bits: the
    /// entry writes them over whatever the position key had there, and reads
    /// them back from the same place. Each bit is exercised with the key's own
    /// bit set, so an entry that kept the key's bit instead of the mark reads
    /// back a mark it was never given.
    #[cfg(feature = "tt-entry16")]
    #[cfg_attr(miri, ignore)]
    #[test]
    fn the_wide_layout_spends_the_keys_top_bits_on_the_marks() {
        let tt = fresh_tt();
        let side = 0;

        for bit in 0..3u32 {
            // `hi` sits at the top of the key, so its bit `CLUSTER_BITS − 1` is
            // key bit 63. The low bit keeps the cluster away from the one the
            // previous iteration used.
            let k = key((1u64 << (CLUSTER_BITS - 1 - bit)) | 1, 0x0500);
            assert_eq!((k >> (63 - bit)) & 1, 1, "key bit {} must be set", 63 - bit);

            for marks in [ValueMarks::NONE, PATH_DEP, ALL] {
                store_marked(&tt, k, side, 11, false, Bound::Exact, 8, 0x11, 0, marks);
                let (found, data, _) = tt.probe(sided(k, side), any);
                assert!(found, "the marks are not part of the identity");
                assert_eq!(data.value, 11);
                assert_eq!(data.marks, marks, "key bit {} is a mark", 63 - bit);
            }
        }
    }

    /// The premise that costs the top bits nothing: the cluster a key reaches
    /// is decided by those same bits, so two keys differing only there are
    /// never candidates for one entry and the stored key never has to tell
    /// them apart.
    #[cfg(feature = "tt-entry16")]
    #[cfg_attr(miri, ignore)]
    #[test]
    fn keys_differing_only_in_their_top_bits_reach_different_clusters() {
        let tt = fresh_tt();
        let side = 0;
        let base = key(1, 0x0500);
        assert_eq!(
            base >> 61,
            0,
            "the base key leaves the top three bits clear"
        );

        for pattern in 1..8u64 {
            let other = base | (pattern << 61);
            store_marked(&tt, base, side, 11, false, Bound::Exact, 8, 0x11, 0, ALL);
            store_marked(
                &tt,
                other,
                side,
                22,
                false,
                Bound::Exact,
                8,
                0x22,
                0,
                ValueMarks::NONE,
            );

            let (found_base, data_base, _) = tt.probe(sided(base, side), any);
            assert!(found_base, "{pattern:#b}: the base key keeps its entry");
            assert_eq!(data_base.value, 11);
            assert_eq!(data_base.marks, ALL);

            let (found_other, data_other, _) = tt.probe(sided(other, side), any);
            assert!(found_other, "{pattern:#b}: the sibling keeps its own");
            assert_eq!(data_other.value, 22);
            assert_eq!(data_other.marks, ValueMarks::NONE);
        }
    }
}
