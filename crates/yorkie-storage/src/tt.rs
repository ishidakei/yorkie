//! Transposition table, ported from the reference and specialised to the
//! engine's default build configuration.
//!
//! The reference is heavily `#define`-parameterised; this mirrors its default
//! build: a plain 64-bit position key, and 32-byte clusters of three 8-byte
//! entries whose three stored key fragments — each the position key's low 21
//! bits — are packed into one 64-bit word at the head of the cluster, the
//! layout the reference takes from Stockfish. Those choices are load-bearing
//! for search-node parity — the cluster size and the
//! `clusterCount = mb·2²⁰ / sizeof(Cluster)` arithmetic decide which positions
//! collide, and the in-cluster replacement policy decides which entry survives,
//! both of which feed into how many nodes qsearch visits.
//!
//! A probe compares the probing key's fragment against all three packed ones
//! at once, with the borrow trick that finds a zero field in a word, and takes
//! the lowest match: the same entry a scan in slot order would find first.
//!
//! # The `tt-entry16` feature
//!
//! The `tt-entry16` cargo feature, off by default, is the one sanctioned
//! departure from that layout: it stores the whole 64-bit key of each entry in
//! place of the 21-bit fragment, which leaves room for two entries a cluster.
//!
//! | | default | `tt-entry16` |
//! |---|---|---|
//! | `TteKey` (the stored key) | the hash's low 21 bits, three to a `u64` | `u64` — the whole hash, one `u64` per entry |
//! | `size_of::<TTEntry>()` (the payload) | 8 | 8 |
//! | `CLUSTER_SIZE` | 3 | 2 |
//! | `size_of::<Cluster>()` | 32 (`8` keys `+ 3 × 8`) | 32 (`2 × 8` keys `+ 2 × 8`) |
//!
//! Position identity is then full 64-bit equality rather than a 21-bit compare,
//! so a hit is exact instead of carrying a ~1/2²¹ per-entry false-hit rate.
//! The payload fields are byte-for-byte the same, the cluster stays 32 bytes,
//! and the same byte budget therefore holds two thirds as many entries.
//!
//! **A `tt-entry16` build's search output is tied to neither the default
//! build's nor the reference's.** Both exact identity and the smaller entry
//! count move which probes hit, and nothing here promises otherwise.
//!
//! # Which layout follows the reference
//!
//! The default layout is the reference's, and it is the one the search is held
//! to node for node. The fixture tests that compare the search against counts
//! captured from the reference — `depth1_parity.rs` through
//! `depth16_parity.rs`, `dupstats.rs`, `spread.rs` and the exact parts of
//! `defer.rs`, all in `yorkie-search/tests/` — compile only without
//! `tt-entry16`. Where the reference's table changes, the default layout
//! changes with it.
//!
//! `tt-entry16` is a second layout outside that comparison. It shares with the
//! default everything except how much of the key an entry keeps, and so how
//! many entries a cluster holds: the payload fields and their encoding, the
//! replacement rule with its `tt_replace_depth_margin`, the aging, and the
//! cluster index, whose bit 0 is the key's bit 0: the side to move. Under
//! `tt-entry16` the stored key carries that bit too, so a hit stays exact. Both layouts run the same
//! code for these, so the search calls the same operations on either, and the
//! two builds differ in which probes hit and in nothing else. A rule kept in
//! one layout only would make `tt-entry16` a different search for reasons
//! other than its exactness.
//!
//! What pins `tt-entry16` is layout tests rather than fixtures: the
//! compile-time assertions and the unit tests of this module, and
//! `yorkie-storage/tests/tt_basic.rs`, whose store, probe, replacement and
//! aging walk-throughs run against each layout's own cluster size. A build with
//! every feature on includes `tt-entry16`, so that build runs every other test
//! of the workspace, the book search's among them, against this layout.
//!
//! # Layering
//!
//! The Storage layer must not depend on the State layer, so this module speaks
//! in primitives: the position key is a `u64` whose bit 0 is the side to move,
//! and the best move its low-16-bit fragment. Widening that fragment back to a full
//! move, and validating it against the actual position, belongs to the caller.
//! The one place a probe needs that answer — whether a key match's stored move
//! rebuilds in the probing position at all, which decides whether the match
//! counts — it asks the caller through a predicate rather than learning what a
//! position is.
//!
//! # One table, sized before the binary exists
//!
//! The table is one array of [`CLUSTER_COUNT`] clusters in the binary's BSS,
//! its length folded from the `usi_hash` setting the binary was built with.
//! Nothing allocates it, nothing resizes it, and its length is a literal at
//! every probe. [`TranspositionTable::shared`] hands out the `&'static` handle
//! every worker holds; measuring with another table size means building with
//! another config.
//!
//! Its storage is a zero-filled symbol declared to the assembler, not a Rust
//! `static` with an array initialiser, because rustc const-evaluates such an
//! initialiser by materialising every one of its bytes: minutes of compile time
//! on every build at a gigabyte, and out of reach of any machine at the sizes a
//! large-memory host is configured for. An assembler's `.zero` states the size
//! without producing the bytes, and a `nobits` section keeps them out of the
//! file as well. A `#[link_section]` attribute on an initialised `static` does
//! not help, since the initialiser is still evaluated. The layout a `static`
//! declaration would guarantee on its own is asserted here against the typed
//! view of the symbol instead, at compile time and in the tests.
//!
//! Only the cluster array needs that treatment; the generation counter is a
//! `static` of its own, so the symbol holds clusters and nothing else.
//!
//! The array is [`TT_ALIGN`]-aligned, so it starts on a huge-page boundary and
//! a `MADV_HUGEPAGE` hint over it can be honoured. BSS is zero at process
//! start and an all-zero cluster is a valid empty one, so the table is ready
//! before anything touches it.
//!
//! Miri interprets Rust and cannot resolve a symbol that only an assembler
//! defines, so a miri build gets the same table as a Rust `static` array. Its
//! initialiser is const-evaluated byte by byte and every access to it is
//! interpreted, both of which scale with the cluster count, so that build fixes
//! [`CLUSTER_COUNT`] at a small count of its own instead of folding it from
//! `usi_hash`.
//!
//! # Threading
//!
//! The read/write path takes `&self`, so every worker hits the one table at
//! once. The key word and each entry field is an atomic accessed with
//! [`Ordering::Relaxed`] — the Rust-sound equivalent of the reference's racy,
//! lock-free cluster. On x86-64 that lowers to a plain `MOV`.
//!
//! **An entry can tear.** Relaxed atomics make each *field* access indivisible,
//! but an entry is its key and five payload fields with no cross-field
//! atomicity, so a concurrent write can land between this thread's reads and
//! leave an old key fragment beside a new value. The reference tolerates
//! exactly this: a mismatched fragment reads back as a miss or a wrong-position
//! hit, and the caller validates every TT move against the actual position
//! anyway. In the default layout the three fragments share one word, which a
//! store rewrites whole from the copy it read: two stores racing into one
//! cluster can undo each other's fragment, which again reads back as a miss.
//!
//! [`TranspositionTable::clear`] writes through the same shared reference, one
//! relaxed store per field, so it is sound whatever else is running. It is
//! still meant for the gap between games, when nothing else is: emptying
//! entries a search is reading costs it nodes, not correctness.
//!
//! # Aging a decisive bound in place
//!
//! A store the replacement rule declines can still change the entry it was
//! aimed at. When that entry holds the same position at depth 5 or more with a
//! bound that is not exact and a decisive value — a mate or a proven loss — its
//! depth is lowered by one, so a mate bound that keeps being reached without
//! being confirmed loses its claim on the slot. This is the reference's
//! secondary aging. The skip of an unchanged store (see the store's own
//! documentation) acts only on a store the rule accepts, so it never stands in
//! the way of this one.
//!
//! # The value marks (`verbose3`)
//!
//! A stored value can depend on more than its position: on the move history by
//! which the position was reached, because a repetition judgement reads that
//! history, and on a rule a later tournament may set differently — the
//! entering-king declaration rule, or the move limit past which a game is a
//! draw. At `verbose3` each entry carries a `ValueMarks`, one bit per such
//! source, recording which of them its value and best move were derived
//! through, so a search that reuses the entry can carry them on to the value
//! it returns. Nothing in
//! the table reads the bits: they are not part of an entry's identity, they do
//! not enter the replacement priority, and a probe hits or misses regardless of
//! them.
//!
//! The two layouts keep them in different places, because only one of them has
//! bits to spare inside an entry. A default entry's stored key is all hash, and
//! the default cluster is kept byte for byte the same with and without
//! `verbose3`, so no arrangement of its bytes has to leave room for the marks:
//!
//! | | default | `tt-entry16` |
//! |---|---|---|
//! | where the bits live | a mark table of their own beside the clusters, one `AtomicU16` per cluster holding three bits per entry | the stored key's top three bits |
//! | what they cost | two bytes per cluster, in a `verbose3` build only | nothing — the cluster index has already checked those bits |
//!
//! The mark table is indexed like the cluster array and declared like it, as
//! zero-filled storage stated to the assembler. Its size follows `usi_hash`
//! too, so it is far storage (see [`large_page_bss!`](crate::large_page_bss)):
//! wherever a link places it, it cannot push the table's start past the 2 GiB
//! a 32-bit address reaches. That costs a 64-bit immediate of its address at
//! each access instead of a displacement folded into it, which only a
//! `verbose3` build pays.
//!
//! A `tt-entry16` hit stays exact: the cluster a key maps to is decided by its
//! top bits and a probe reads that cluster alone, so two keys differing only
//! there are never candidates for the same entry, and the 61 bits the entry
//! keeps are the whole of what a match still has to turn on.
//!
//! In the default layout the marks and the entry are separate words, so a
//! reader can briefly see a new entry beside the old marks under contention —
//! the same tearing the six entry fields already permit, and acceptable for a
//! diagnostic. Under `tt-entry16` they are written with the key, in one store.

use std::mem::{offset_of, size_of};
use std::num::NonZeroU16;
use std::sync::atomic::{AtomicI16, AtomicU8, AtomicU16, AtomicU64, Ordering};

/// The single memory ordering used for every entry field access.
const REL: Ordering = Ordering::Relaxed;

/// Search value, mirroring the reference's `int` `Value`. Truncated to `i16`
/// in an entry, where every real value fits.
pub type Value = i32;

/// Search depth, mirroring the reference's `int` `Depth`. Stored in an entry
/// offset by [`DEPTH_NONE`] and truncated to `u8`.
pub type Depth = i32;

/// `DEPTH_NONE`. Entries store `depth8 = depth − DEPTH_NONE`, so an all-zero
/// entry reads back as `DEPTH_NONE` and counts as unoccupied.
pub const DEPTH_NONE: Depth = -3;

/// `VALUE_NONE`, the sentinel returned for a miss.
///
/// It sits one above the search's infinity, which itself sits above every score
/// the search produces. A build that scores the engine's own mates with one flat
/// value above the whole mate gradient (`flatten_winning_mate`) moves infinity
/// up by one to make room, and this sentinel with it.
pub const VALUE_NONE: Value = if crate::config::FLATTEN_WINNING_MATE {
    32003
} else {
    32002
};

/// How much shallower a non-exact store may be than a same-position entry of
/// the current generation and still overwrite it, before the PV bonus: the
/// `tt_replace_depth_margin` setting. The reference's rule is 4.
pub const REPLACE_DEPTH_MARGIN: Depth = crate::config::TT_REPLACE_DEPTH_MARGIN as Depth;

/// `VALUE_INFINITE`, one below [`VALUE_NONE`] in either build. A stored value
/// at or beyond it is no score.
const VALUE_INFINITE: Value = VALUE_NONE - 1;

/// `VALUE_TB_WIN_IN_MAX_PLY`: the smallest magnitude of a decisive value, a
/// mate within the reference's `MAX_PLY` of 246. The search holds its own copy
/// of this threshold to this one at compile time.
pub const VALUE_DECISIVE: Value = 32000 - 246;

/// Whether a stored value is decisive (`is_decisive`) and a score at all. A
/// flat mate, in a build that scores one, lies between the two bounds.
#[inline]
fn is_decisive_score(v: Value) -> bool {
    v.abs() < VALUE_INFINITE && v.abs() >= VALUE_DECISIVE
}

/// The shallowest stored depth secondary aging lowers: 5, the reference's.
const AGING_MIN_DEPTH: Depth = 5;

// The `genBound8` bit layout: `generation (5) | bound (2) << 5 | pv (1) << 7`.
const GENERATION_BITS: u8 = 5;
const GENERATION_MASK: u8 = (1 << GENERATION_BITS) - 1;
const BOUND_SHIFT: u8 = GENERATION_BITS;
const BOUND_MASK: u8 = 0b11 << BOUND_SHIFT;
const PV_SHIFT: u8 = BOUND_SHIFT + 2;
const PV_MASK: u8 = 1 << PV_SHIFT;

// Everything the two entry layouts differ in is declared here as a
// `cfg`-selected type or constant, so the rest of the module reads `TteKey` and
// `CLUSTER_SIZE` and carries no `cfg` of its own.

/// What position identity is checked on: the hash's low [`KEY_BITS`] bits, so
/// a match is a 21-bit compare with a ~1/2²¹ per-entry false-hit rate.
#[cfg(not(feature = "tt-entry16"))]
type TteKey = u32;
/// Bits of the hash an entry keeps (`KeyBits`).
#[cfg(not(feature = "tt-entry16"))]
const KEY_BITS: u32 = 21;
/// [`KEY_BITS`] as a mask (`KeyMask`).
#[cfg(not(feature = "tt-entry16"))]
const KEY_MASK: u64 = (1 << KEY_BITS) - 1;
/// The lowest bit of each packed fragment (`KeyLsb`).
#[cfg(not(feature = "tt-entry16"))]
const KEY_LSB: u64 = 1 | 1 << KEY_BITS | 1 << (2 * KEY_BITS);
/// The highest bit of each packed fragment (`KeyMsb`).
#[cfg(not(feature = "tt-entry16"))]
const KEY_MSB: u64 = KEY_LSB << (KEY_BITS - 1);
/// Narrow `key` to what an entry stores — the low [`KEY_BITS`] bits.
#[cfg(not(feature = "tt-entry16"))]
#[inline]
fn tte_key(key: u64) -> TteKey {
    (key & KEY_MASK) as TteKey
}
/// Number of entries per cluster (`ClusterSize == 3`).
#[cfg(not(feature = "tt-entry16"))]
const CLUSTER_SIZE: usize = 3;
/// The stored keys of one cluster: three fragments in one word, `entry[i]`'s
/// at bit `KEY_BITS · i`. The word's top bit is never set.
#[cfg(not(feature = "tt-entry16"))]
type ClusterKeys = AtomicU64;

/// What position identity is checked on: under `tt-entry16` the whole 64-bit
/// hash, so a match is exact.
#[cfg(feature = "tt-entry16")]
type TteKey = u64;
/// The stored keys of one cluster: a whole word per entry.
#[cfg(feature = "tt-entry16")]
type ClusterKeys = [AtomicU64; CLUSTER_SIZE];
/// Narrow `key` to what an entry stores. That is the whole key, except at
/// `verbose3`, where the stored key's top [`MARK_BITS`] bits are the value
/// marks and the identity is the bits below them.
#[cfg(feature = "tt-entry16")]
#[inline]
fn tte_key(key: u64) -> TteKey {
    #[cfg(feature = "verbose3")]
    {
        key & !MARK_FIELD
    }
    #[cfg(not(feature = "verbose3"))]
    {
        key
    }
}
/// Entries per cluster: an entry and its whole key take 16 bytes, which fit
/// twice in the 32-byte cluster.
#[cfg(feature = "tt-entry16")]
const CLUSTER_SIZE: usize = 2;

/// Whether a stored key identifies the same position as `k`.
///
/// Plain equality, except where the stored key's top bits are the value marks
/// rather than part of the hash, in which case both sides are compared with
/// them cleared.
#[inline]
fn key_matches(stored: TteKey, k: TteKey) -> bool {
    #[cfg(all(feature = "tt-entry16", feature = "verbose3"))]
    {
        stored & !MARK_FIELD == k & !MARK_FIELD
    }
    #[cfg(not(all(feature = "tt-entry16", feature = "verbose3")))]
    {
        stored == k
    }
}

/// Bound type of a stored value. The discriminants are load-bearing:
/// `Exact == Upper | Lower`, and the value packs into `genBound8`.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bound {
    /// No bound — used when only a move / static eval is stored.
    None = 0,
    /// Upper bound: the true value is `≤` the stored value (fail-low).
    Upper = 1,
    /// Lower bound: the true value is `≥` the stored value (fail-high).
    Lower = 2,
    /// Exact value (PV node, non-mate).
    Exact = 3,
}

impl Bound {
    /// Recover a `Bound` from its 2-bit encoding. Every value `0..=3` is valid.
    #[inline]
    fn from_u8(v: u8) -> Bound {
        match v & 0b11 {
            0 => Bound::None,
            1 => Bound::Upper,
            2 => Bound::Lower,
            _ => Bound::Exact,
        }
    }
}

/// Bits one entry's [`ValueMarks`] occupy.
#[cfg(feature = "verbose3")]
const MARK_BITS: usize = 3;
/// The low bits of a packed [`ValueMarks`], as a mask.
#[cfg(feature = "verbose3")]
const MARK_MASK: u8 = (1 << MARK_BITS) - 1;
/// Where a `tt-entry16` stored key keeps the marks: its top [`MARK_BITS`] bits.
#[cfg(all(feature = "verbose3", feature = "tt-entry16"))]
const MARK_SHIFT: u32 = u64::BITS - MARK_BITS as u32;
/// [`MARK_MASK`] in place at [`MARK_SHIFT`] — the stored-key bits that are the
/// marks rather than the hash.
#[cfg(all(feature = "verbose3", feature = "tt-entry16"))]
const MARK_FIELD: TteKey = (MARK_MASK as TteKey) << MARK_SHIFT;

/// What a stored value was derived through, carried beside the value so a
/// caller reading entries back out of the table can tell which of them a change
/// in the rules would invalidate.
///
/// Each flag is a *sufficient* sign, not an exact one: a value with every flag
/// clear may still have been influenced indirectly — through a move pruned
/// against a bound that itself came from one of these — and a flagged value may
/// not depend on the rule at all.
///
/// **No search decision reads these.** They travel with a value and are written
/// beside it; nothing consults them, so a build carrying them searches the same
/// tree as one without.
#[cfg(feature = "verbose3")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ValueMarks {
    /// The value was derived through at least one repetition judgement on the
    /// path the search took to this position.
    pub path_dep: bool,
    /// The value was derived through the entering-king declaration check. Which
    /// rule was in force is a compile-time constant of the binary, so one flag
    /// covers it.
    pub decl_rule: bool,
    /// The value was derived through the move-limit draw. The `MAX_PLY` search
    /// horizon in the same condition is not a rule of the game and does not set
    /// it.
    pub move_limit: bool,
}

#[cfg(feature = "verbose3")]
impl ValueMarks {
    /// Nothing marked — what a node starts with and what a miss reports.
    pub const NONE: ValueMarks = ValueMarks {
        path_dep: false,
        decl_rule: false,
        move_limit: false,
    };

    /// Fold `other`'s flags in, for a value that was derived through another.
    #[inline]
    pub fn merge(&mut self, other: ValueMarks) {
        self.path_dep |= other.path_dep;
        self.decl_rule |= other.decl_rule;
        self.move_limit |= other.move_limit;
    }

    /// The flags packed into [`MARK_BITS`] bits, for wherever the entry layout
    /// keeps them.
    #[inline]
    fn bits(self) -> u8 {
        self.path_dep as u8 | (self.decl_rule as u8) << 1 | (self.move_limit as u8) << 2
    }

    /// The inverse of [`Self::bits`]. Bits above [`MARK_MASK`] are ignored, so
    /// every input is a valid value.
    #[inline]
    fn from_bits(bits: u8) -> ValueMarks {
        ValueMarks {
            path_dep: bits & 1 != 0,
            decl_rule: bits & 0b10 != 0,
            move_limit: bits & 0b100 != 0,
        }
    }
}

/// A decoded copy of an entry's payload — the reference's `TTData`. By value:
/// nothing here borrows the table.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TTData {
    /// Best move for this position, as a 16-bit fragment. The stored `0` is
    /// the reference's "no move", so the fragment arrives as an [`Option`]
    /// that the niche keeps two bytes wide.
    pub move16: Option<NonZeroU16>,
    /// Search value returned at this node.
    pub value: Value,
    /// Static / qsearch evaluation at this node.
    pub eval: Value,
    /// Depth the value was searched to.
    pub depth: Depth,
    /// Bound type of `value`.
    pub bound: Bound,
    /// Whether this was a PV node.
    pub is_pv: bool,
    /// What [`Self::value`] and [`Self::move16`] were derived through.
    #[cfg(feature = "verbose3")]
    pub marks: ValueMarks,
}

impl TTData {
    /// The miss sentinel a failed [`TranspositionTable::probe`] returns, and
    /// what a search reads an entry it rejects as.
    #[inline]
    pub fn none() -> TTData {
        TTData {
            move16: None,
            value: VALUE_NONE,
            eval: VALUE_NONE,
            depth: DEPTH_NONE,
            bound: Bound::None,
            is_pv: false,
            #[cfg(feature = "verbose3")]
            marks: ValueMarks::NONE,
        }
    }
}

/// This entry's age relative to `curr_generation` (`TTEntry::relative_age`).
///
/// Generations count like clock hours, so `0 − 1 == 31`. Wrapping subtraction
/// then masking to 5 bits gives that borrow regardless of the pv and bound bits
/// packed alongside.
#[inline]
fn relative_age(gen_bound8: u8, curr_generation: u8) -> u8 {
    curr_generation.wrapping_sub(gen_bound8) & GENERATION_MASK
}

/// A single transposition-table entry's payload — 8 bytes in both layouts —
/// laid out field-for-field like the reference's `TTEntry`. Its stored key is
/// not in it but in the cluster's key word. `#[repr(C)]` pins the layout so a
/// [`Cluster`] is exactly 32 bytes and the `clusterCount` arithmetic matches
/// the reference. Every field is an atomic of the same size and alignment as
/// its plain counterpart, so the entry can be shared across threads without
/// changing its bytes.
#[repr(C)]
struct TTEntry {
    /// `depth − DEPTH_NONE`; `0` means unoccupied.
    depth8: AtomicU8,
    /// Packed `generation | bound << 5 | pv << 7`.
    gen_bound8: AtomicU8,
    /// Best move fragment (`Move16`).
    move16: AtomicU16,
    /// Search value.
    value16: AtomicI16,
    /// Static / qsearch eval.
    eval16: AtomicI16,
}

impl TTEntry {
    /// An unoccupied entry. A `const fn` rather than a `Default` impl, because
    /// the miri build's table is a `static` whose initialiser is a constant
    /// expression and `Default::default` is not one. Every other build states
    /// the table's zeros to the assembler and needs no initialiser at all; the
    /// unit tests build clusters of their own from it.
    #[cfg(any(miri, test))]
    const fn empty() -> TTEntry {
        TTEntry {
            depth8: AtomicU8::new(0),
            gen_bound8: AtomicU8::new(0),
            move16: AtomicU16::new(0),
            value16: AtomicI16::new(0),
            eval16: AtomicI16::new(0),
        }
    }

    /// Decode the packed bitfields into external types (`TTEntry::read`). The
    /// six loads are independent, so under contention they can straddle a
    /// concurrent write and yield a torn payload.
    #[inline]
    fn read(&self) -> TTData {
        let gen_bound8 = self.gen_bound8.load(REL);
        TTData {
            move16: NonZeroU16::new(self.move16.load(REL)),
            value: self.value16.load(REL) as Value,
            eval: self.eval16.load(REL) as Value,
            depth: DEPTH_NONE + self.depth8.load(REL) as Depth,
            bound: Bound::from_u8((gen_bound8 & BOUND_MASK) >> BOUND_SHIFT),
            is_pv: (gen_bound8 & PV_MASK) != 0,
            // The marks are not an entry field; [`ClusterRef::read`] fills them in
            // from wherever the layout keeps them.
            #[cfg(feature = "verbose3")]
            marks: ValueMarks::NONE,
        }
    }

    /// `TTEntry::is_occupied`: the external depth is not `DEPTH_NONE`.
    #[inline]
    fn is_occupied(&self) -> bool {
        self.depth8.load(REL) != 0
    }

    /// Replacement priority used by `probe`: `depth8 − 8 · relative_age`, lower
    /// being more replaceable. In `i32` to match the reference's `int`
    /// promotion, since the subtraction can go negative.
    #[inline]
    fn replace_priority(&self, curr_generation: u8) -> i32 {
        let depth8 = self.depth8.load(REL) as i32;
        let gen_bound8 = self.gen_bound8.load(REL);
        depth8 - 8 * relative_age(gen_bound8, curr_generation) as i32
    }

    /// Zero every field, one relaxed store each — the same shared reference
    /// every other write goes through, since the table is a `static` and no
    /// caller can hold it exclusively.
    #[inline]
    fn reset(&self) {
        self.depth8.store(0, REL);
        self.gen_bound8.store(0, REL);
        self.move16.store(0, REL);
        self.value16.store(0, REL);
        self.eval16.store(0, REL);
    }
}

/// A cluster of [`CLUSTER_SIZE`] entries and their stored keys, a round 32
/// bytes with nothing spare. Entries in one cluster share a hash slot; a
/// collision spills into the following entries and is resolved by the
/// replacement policy in `probe`. An all-zero `Cluster` is a valid empty one.
#[repr(C)]
struct Cluster {
    keys: ClusterKeys,
    entry: [TTEntry; CLUSTER_SIZE],
}

impl Cluster {
    /// An empty cluster: the all-zero bit pattern the table starts as. Needed
    /// only where the table is a Rust `static` — see [`TTEntry::empty`] — and
    /// by the unit tests that store into a cluster of their own.
    #[cfg(any(miri, test))]
    const fn empty() -> Cluster {
        Cluster {
            #[cfg(not(feature = "tt-entry16"))]
            keys: AtomicU64::new(0),
            #[cfg(feature = "tt-entry16")]
            keys: [const { AtomicU64::new(0) }; CLUSTER_SIZE],
            entry: [const { TTEntry::empty() }; CLUSTER_SIZE],
        }
    }

    /// `slot`'s stored key.
    #[inline]
    fn key(&self, slot: usize) -> TteKey {
        #[cfg(not(feature = "tt-entry16"))]
        {
            ((self.keys.load(REL) >> (KEY_BITS as usize * slot)) & KEY_MASK) as TteKey
        }
        #[cfg(feature = "tt-entry16")]
        {
            self.keys[slot].load(REL)
        }
    }

    /// Store `k` as `slot`'s key, leaving the other slots' keys as they were
    /// read here.
    #[inline]
    fn set_key(&self, slot: usize, k: TteKey) {
        #[cfg(not(feature = "tt-entry16"))]
        {
            let shift = KEY_BITS as usize * slot;
            let keys = self.keys.load(REL);
            let diff = ((keys >> shift) ^ u64::from(k)) & KEY_MASK;
            self.keys.store(keys ^ (diff << shift), REL);
        }
        #[cfg(feature = "tt-entry16")]
        {
            self.keys[slot].store(k, REL);
        }
    }

    /// Empty every stored key.
    #[inline]
    #[cfg_attr(
        feature = "tt-entry16",
        expect(
            clippy::needless_range_loop,
            reason = "each slot is named where it is read, not held by an iterator over the cluster"
        )
    )]
    fn reset_keys(&self) {
        #[cfg(not(feature = "tt-entry16"))]
        self.keys.store(0, REL);
        #[cfg(feature = "tt-entry16")]
        for slot in 0..CLUSTER_SIZE {
            self.keys[slot].store(0, REL);
        }
    }

    /// The slots whose stored key matches `k`, as a bit set (bit `i` for
    /// `entry[i]`), all read from one load of the keys.
    ///
    /// In the default layout the lowest match is found for all three
    /// fragments at once (the probe's SWAR step): `x − KEY_LSB` borrows
    /// through a fragment of `x` only where that fragment is zero, and a
    /// borrow from below can set a fragment's top bit only above the lowest
    /// zero fragment, so the lowest bit of the result is exact. The slots
    /// above it, which a probe reaches only when the lowest match is rejected,
    /// are compared one by one.
    #[inline]
    #[cfg_attr(
        feature = "tt-entry16",
        expect(
            clippy::needless_range_loop,
            reason = "each slot is named where it is read, not held by an iterator over the cluster"
        )
    )]
    fn matches(&self, k: TteKey) -> u32 {
        #[cfg(not(feature = "tt-entry16"))]
        {
            let keys = self.keys.load(REL);
            let xors = keys ^ KEY_LSB.wrapping_mul(u64::from(k));
            let zero = xors.wrapping_sub(KEY_LSB) & !xors & KEY_MSB;
            if zero == 0 {
                return 0;
            }
            // The flagged bits are 20, 41 and 62, one per slot.
            const _: () = assert!(KEY_BITS == 21);
            let first = (zero.trailing_zeros() >> 4) as usize - 1;
            let mut set = 1 << first;
            for slot in first + 1..CLUSTER_SIZE {
                if (keys >> (KEY_BITS as usize * slot)) & KEY_MASK == u64::from(k) {
                    set |= 1 << slot;
                }
            }
            set
        }
        #[cfg(feature = "tt-entry16")]
        {
            let mut set = 0;
            for slot in 0..CLUSTER_SIZE {
                if key_matches(self.keys[slot].load(REL), k) {
                    set |= 1 << slot;
                }
            }
            set
        }
    }
}

/// One cluster's [`ValueMarks`] in the default layout, [`MARK_BITS`] bits per
/// entry, `entry[i]`'s starting at bit `MARK_BITS · i`. It lives in the
/// [`MarkTable`], at the cluster's own index, not in the cluster.
#[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
#[repr(transparent)]
struct MarkWord(AtomicU16);

#[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
impl MarkWord {
    /// No marks: the all-zero pattern the mark table starts as.
    #[cfg(any(miri, test))]
    const fn empty() -> MarkWord {
        MarkWord(AtomicU16::new(0))
    }

    /// `slot`'s marks.
    #[inline]
    fn get(&self, slot: usize) -> ValueMarks {
        ValueMarks::from_bits((self.0.load(REL) >> (MARK_BITS * slot)) as u8 & MARK_MASK)
    }

    /// Write `slot`'s marks, leaving its neighbours' bits alone: every entry in
    /// the cluster shares this word, and their writers race. The read-modify-
    /// write is one atomic update rather than a clear and a set, so no reader
    /// sees a neighbour's field half-written.
    #[inline]
    fn set(&self, slot: usize, marks: ValueMarks) {
        let shift = MARK_BITS * slot;
        let field = u16::from(marks.bits()) << shift;
        let mask = u16::from(MARK_MASK) << shift;
        let _ = self.0.try_update(REL, REL, |w| Some((w & !mask) | field));
    }
}

/// A cluster together with what of its state lives outside it: in the default
/// layout at `verbose3`, its `MarkWord`; in every other build, nothing. The
/// operations that read or write an entry's marks with its payload go through
/// this rather than through the cluster alone.
#[derive(Clone, Copy)]
struct ClusterRef<'a> {
    cluster: &'a Cluster,
    #[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
    marks: &'a MarkWord,
}

impl<'a> ClusterRef<'a> {
    /// Decode `slot`'s payload (`TTEntry::read`), including the marks, which
    /// are not an entry field.
    #[inline]
    fn read(self, slot: usize) -> TTData {
        #[cfg(not(feature = "verbose3"))]
        {
            self.cluster.entry[slot].read()
        }
        #[cfg(feature = "verbose3")]
        {
            let mut data = self.cluster.entry[slot].read();
            data.marks = self.marks(slot);
            data
        }
    }

    /// Zero every entry, and with it every mark.
    #[inline]
    #[expect(
        clippy::needless_range_loop,
        reason = "each slot is named where it is read, not held by an iterator over the cluster"
    )]
    fn reset(self) {
        self.cluster.reset_keys();
        for slot in 0..CLUSTER_SIZE {
            self.cluster.entry[slot].reset();
        }
        #[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
        self.marks.0.store(0, REL);
    }

    /// Store a new node's data into `slot`, possibly overwriting an older
    /// position (`TTEntry::save`). `curr_generation` is an argument rather than
    /// read from the table, because the reference lets learners pass a
    /// per-thread one.
    ///
    /// The old fields are each read once before any store, so the replacement
    /// decision sees the pre-save entry state. `marks` follow the payload: they
    /// are written exactly when the payload is, and left alone when the
    /// replacement condition declines the store.
    ///
    /// A store that would leave the entry as it is skips its writes: the move
    /// is written only when it differs from the one there, and the payload
    /// only when at least one of its fields does. A write of an equal value
    /// changes nothing a reader can see, but it still takes the cache line for
    /// writing and invalidates every other core's copy of it. The payload is
    /// skipped whole or written whole, never field by field, so a skip cannot
    /// leave the key of one store beside another store's fields: the entry
    /// either keeps what a concurrent writer put there since the loads above,
    /// which is what an unskipped store landing before that writer's would
    /// also have left, or receives this store's fields as before.
    ///
    /// `updates` is the storing thread's own count of stores whose replacement
    /// condition held, raised by one when this one's does, whether or not any
    /// field then differed. A store that only rewrites the move leaves it
    /// alone. The table is shared, so the count lives with the caller rather
    /// than in here.
    ///
    /// A store the replacement condition declines ages the entry instead,
    /// where the entry qualifies: see the module docs' "Aging a decisive bound
    /// in place". That write is a lower depth, so it always changes the entry,
    /// and it leaves the move, the marks and `updates` alone.
    ///
    /// The margin of the third condition is [`REPLACE_DEPTH_MARGIN`].
    #[inline]
    #[expect(clippy::too_many_arguments)]
    fn save(
        self,
        slot: usize,
        k: TteKey,
        v: Value,
        pv: bool,
        b: Bound,
        d: Depth,
        m: Option<NonZeroU16>,
        ev: Value,
        curr_generation: u8,
        #[cfg(feature = "verbose3")] marks: ValueMarks,
        #[cfg(feature = "verbose1")] updates: &mut u64,
    ) {
        #[cfg(feature = "dupstats")]
        if crate::cut::on(crate::cut::Cut::HelperNoStore) && crate::cut::worker() != 0 {
            return;
        }
        self.save_with_margin(
            REPLACE_DEPTH_MARGIN,
            slot,
            k,
            v,
            pv,
            b,
            d,
            m,
            ev,
            curr_generation,
            #[cfg(feature = "verbose3")]
            marks,
            #[cfg(feature = "verbose1")]
            updates,
        );
    }

    /// [`Self::save`] with the depth margin of the third condition as an
    /// argument, so the tests can exercise the rule at margins other than the
    /// build's. Always inlined, so the build's margin folds into the
    /// comparison as a constant.
    #[inline(always)]
    #[expect(clippy::too_many_arguments)]
    fn save_with_margin(
        self,
        margin: Depth,
        slot: usize,
        k: TteKey,
        v: Value,
        pv: bool,
        b: Bound,
        d: Depth,
        m: Option<NonZeroU16>,
        ev: Value,
        curr_generation: u8,
        #[cfg(feature = "verbose3")] marks: ValueMarks,
        #[cfg(feature = "verbose1")] updates: &mut u64,
    ) {
        // The stored key's top bits are the marks here, and `tte_key` has
        // already cleared them out of `k`.
        #[cfg(all(feature = "verbose3", feature = "tt-entry16"))]
        let k = k | (marks.bits() as TteKey) << MARK_SHIFT;

        // The entry is indexed before the key is read: the index's check bounds
        // `slot`, so the key's shift by `KEY_BITS · slot` needs no mask.
        let old_depth8 = self.cluster.entry[slot].depth8.load(REL);
        let old_key = self.cluster.key(slot);
        let old_gen_bound8 = self.cluster.entry[slot].gen_bound8.load(REL);
        let old_move16 = self.cluster.entry[slot].move16.load(REL);
        let old_value16 = self.cluster.entry[slot].value16.load(REL);
        let old_eval16 = self.cluster.entry[slot].eval16.load(REL);
        #[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
        let old_marks = self.marks(slot);

        // Preserve the old move if we don't have a new one for this position.
        let new_move16 = m.map_or(0, NonZeroU16::get);
        if (m.is_some() || !key_matches(old_key, k)) && new_move16 != old_move16 {
            self.cluster.entry[slot].move16.store(new_move16, REL);
        }

        // The depth comparison is in `i32` to match the reference's `int`
        // promotion: `depth8 - margin` may be negative.
        if b == Bound::Exact
            || !key_matches(old_key, k)
            || d - DEPTH_NONE + 2 * pv as Depth > old_depth8 as Depth - margin
            || relative_age(old_gen_bound8, curr_generation) != 0
        {
            debug_assert!(d > DEPTH_NONE);
            debug_assert!(d - DEPTH_NONE < 256);
            debug_assert!(curr_generation <= GENERATION_MASK);

            let depth8 = (d - DEPTH_NONE) as u8;
            let gen_bound8 = curr_generation | (b as u8) << BOUND_SHIFT | (pv as u8) << PV_SHIFT;
            let payload_unchanged = old_key == k
                && old_depth8 == depth8
                && old_gen_bound8 == gen_bound8
                && old_value16 == v as i16
                && old_eval16 == ev as i16;
            #[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
            let payload_unchanged = payload_unchanged && old_marks == marks;
            if !payload_unchanged {
                if old_key != k {
                    self.cluster.set_key(slot, k);
                }
                self.cluster.entry[slot].depth8.store(depth8, REL);
                self.cluster.entry[slot].gen_bound8.store(gen_bound8, REL);
                self.cluster.entry[slot].value16.store(v as i16, REL);
                self.cluster.entry[slot].eval16.store(ev as i16, REL);
                #[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
                self.marks.set(slot, marks);
            }
            #[cfg(feature = "verbose1")]
            {
                *updates += 1;
            }
        } else if old_depth8 as Depth + DEPTH_NONE >= AGING_MIN_DEPTH
            && Bound::from_u8((old_gen_bound8 & BOUND_MASK) >> BOUND_SHIFT) != Bound::Exact
            && is_decisive_score(old_value16 as Value)
        {
            self.cluster.entry[slot].depth8.store(old_depth8 - 1, REL);
        }
    }

    /// Lower `slot`'s stored depth by `penalty`, to no lower than empty
    /// (`TTWriter::penalize`).
    #[inline]
    fn penalize(self, slot: usize, penalty: Depth) {
        let depth8 = (self.cluster.entry[slot].depth8.load(REL) as Depth - penalty).max(0);
        self.cluster.entry[slot].depth8.store(depth8 as u8, REL);
    }
}

impl Cluster {
    /// Whether `slot` holds the position `k` names with a static eval in it.
    /// The key and the eval are each read once.
    #[cfg(feature = "verbose1")]
    #[inline]
    fn holds_eval(&self, slot: usize, k: TteKey) -> bool {
        key_matches(self.key(slot), k) && self.entry[slot].eval16.load(REL) as Value != VALUE_NONE
    }

    /// The depth `slot` holds the position `k` names at, or `None` when it
    /// holds another position or nothing.
    #[inline]
    fn depth_of(&self, slot: usize, k: TteKey) -> Option<Depth> {
        let depth8 = self.entry[slot].depth8.load(REL);
        (depth8 != 0 && key_matches(self.key(slot), k)).then_some(depth8 as Depth + DEPTH_NONE)
    }

    /// [`Self::depth_of`], with whether the entry was written in the
    /// generation `curr_generation`.
    #[cfg(feature = "dupstats")]
    #[inline]
    fn depth_and_age_of(
        &self,
        slot: usize,
        k: TteKey,
        curr_generation: u8,
    ) -> Option<(Depth, bool)> {
        let depth8 = self.entry[slot].depth8.load(REL);
        let current = relative_age(self.entry[slot].gen_bound8.load(REL), curr_generation) == 0;
        (depth8 != 0 && key_matches(self.key(slot), k))
            .then_some((depth8 as Depth + DEPTH_NONE, current))
    }
}

#[cfg(feature = "verbose3")]
impl ClusterRef<'_> {
    /// `slot`'s value marks, from wherever the layout keeps them.
    #[inline]
    fn marks(self, slot: usize) -> ValueMarks {
        #[cfg(not(feature = "tt-entry16"))]
        {
            self.marks.get(slot)
        }
        #[cfg(feature = "tt-entry16")]
        {
            ValueMarks::from_bits((self.cluster.key(slot) >> MARK_SHIFT) as u8)
        }
    }
}

// The `clusterCount` arithmetic assumes a 32-byte cluster with no padding, and
// `tt-entry16`'s contract is precisely that it differs only in how much key
// each entry keeps, with the payload unmoved. Both are statements about
// layout, so they are checked at compile time, in every build.
const _: () = assert!(size_of::<Cluster>() == 32);
const _: () = assert!(size_of::<ClusterKeys>() + size_of::<TTEntry>() * CLUSTER_SIZE == 32);
const _: () =
    assert!(size_of::<ClusterKeys>() == 8 * if cfg!(feature = "tt-entry16") { 2 } else { 1 });
const _: () = assert!(CLUSTER_SIZE == if cfg!(feature = "tt-entry16") { 2 } else { 3 });
const _: () = assert!(offset_of!(Cluster, keys) == 0);
const _: () = assert!(offset_of!(Cluster, entry) == size_of::<ClusterKeys>());

// Three fragments fit in the key word below its top bit, which the probe's
// borrow trick needs free.
#[cfg(not(feature = "tt-entry16"))]
const _: () = assert!(KEY_BITS as usize * CLUSTER_SIZE < u64::BITS as usize);

// The move a probe hands back costs no more than the two bytes the entry
// stores: the niche of `NonZeroU16` carries the "no move" case.
const _: () = assert!(size_of::<Option<NonZeroU16>>() == 2);

const _: () = assert!(size_of::<TTEntry>() == 8);
const _: () = assert!(offset_of!(TTEntry, depth8) == 0);
const _: () = assert!(offset_of!(TTEntry, gen_bound8) == 1);
const _: () = assert!(offset_of!(TTEntry, move16) == 2);
const _: () = assert!(offset_of!(TTEntry, value16) == 4);
const _: () = assert!(offset_of!(TTEntry, eval16) == 6);

// Every entry's marks fit in its cluster's mark word.
#[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
const _: () = assert!(MARK_BITS * CLUSTER_SIZE <= u16::BITS as usize);

// The wide layout's marks take the stored key's top bits, which costs identity
// nothing only while the cluster index decides those bits for it. The keys
// reaching one cluster lie in a single interval of length `2⁶⁵ / CLUSTER_COUNT`
// — `2⁶⁴ / CLUSTER_COUNT` per index, and the key's bit 0 replaces index bit 0,
// so two adjacent indices share a cluster — while two keys differing only in
// their top `MARK_BITS` bits are at least `2⁶¹` apart. Sixteen clusters or more
// keep that interval short enough that no cluster holds both.
#[cfg(all(feature = "verbose3", feature = "tt-entry16"))]
const _: () = assert!(CLUSTER_COUNT >= 16);

/// Base alignment of the table: a 2 MiB huge-page boundary, so the array starts
/// where a `MADV_HUGEPAGE` hint over it can be honoured. The linker places the
/// `static` on it, which is why nothing here rounds an address up.
///
/// Written as a literal because `#[repr(align(N))]` takes no expression; the
/// assertion below holds it against the huge-page policy the rest of the crate
/// allocates under.
pub const TT_ALIGN: usize = 2 * 1024 * 1024;
const _: () = assert!(TT_ALIGN >= crate::large_page::LARGE_PAGE_ALIGN);

/// Clusters in the table — the reference's `clusterCount`, here a constant:
/// `usi_hash · 2²⁰ / sizeof(Cluster)`, the same arithmetic the reference runs
/// when it allocates.
///
/// It is always even, which is what lets the key's side-to-move bit be folded
/// into cluster-index bit 0 and stay in range: with an odd count, the last
/// index with its bit 0 set would be the count itself.
#[cfg(not(miri))]
pub const CLUSTER_COUNT: usize =
    crate::config::USI_HASH as usize * 1024 * 1024 / size_of::<Cluster>();

/// Clusters in the table under miri, which const-evaluates the `static`'s
/// initialiser and interprets every access to it — both linear in this count,
/// and minutes of it at the count `usi_hash` folds to. 8192 clusters, 256 KiB,
/// is the smallest count that leaves every property the storage tests read off
/// the table intact: it is even, it is well past the 1000 clusters `hashfull`
/// samples, it is a power of two like every configured count, and the two
/// 4096-cluster ends the emptiness check walks still meet without overlapping.
#[cfg(miri)]
pub const CLUSTER_COUNT: usize = 8192;

const _: () = assert!(CLUSTER_COUNT.is_multiple_of(2));
// `hashfull` samples the first 1000 clusters, and the smallest `usi_hash` the
// schema accepts is 1 MiB, which is 32768 of them.
const _: () = assert!(CLUSTER_COUNT >= 1000);

/// Bytes of clusters — what `usi_hash` asked for, and what a report of the
/// table's size means. The `static` holding them is a little larger, since its
/// alignment rounds the object up; see [`TranspositionTable::backing_region`],
/// which is the span to hand the kernel.
pub const TABLE_BYTES: usize = CLUSTER_COUNT * size_of::<Cluster>();

/// High 64 bits of the 128-bit product `a · b` (`mul_hi64`), which maps a key
/// onto `0..clusterCount` without a power-of-two table size.
#[inline]
fn mul_hi64(a: u64, b: u64) -> u64 {
    a.carrying_mul(b, 0).1
}

/// Cluster index for `key`, with the key's bit 0 — the side to move — as the
/// index's bit 0 (`TranspositionTable::get_cluster`), so the two sides never
/// share a cluster.
///
/// [`CLUSTER_COUNT`] is a constant, so the multiply is against a literal and
/// nothing is loaded to find the table's size.
#[inline]
fn cluster_index(key: u64) -> usize {
    #[cfg(feature = "dupstats")]
    if crate::cut::on(crate::cut::Cut::TtPrivate) {
        return private_cluster_index(key);
    }
    let index = mul_hi64(key, CLUSTER_COUNT as u64) as usize;
    (index & !1) | (key as usize & 1)
}

/// The cluster index under [`crate::cut::Cut::TtPrivate`]: the same mapping
/// into the calling worker's slice of the table instead of the whole of it.
#[cfg(feature = "dupstats")]
fn private_cluster_index(key: u64) -> usize {
    const SLICE: usize = (CLUSTER_COUNT / crate::cut::REGIONS) & !1;
    const { assert!(SLICE >= 2) };
    let base = (crate::cut::worker() as usize % crate::cut::REGIONS) * SLICE;
    let index = mul_hi64(key, SLICE as u64) as usize;
    base + ((index & !1) | (key as usize & 1))
}

/// The engine's transposition table — [`CLUSTER_COUNT`] contiguous `Cluster`s,
/// on a [`TT_ALIGN`] boundary.
///
/// There is exactly one, and [`Self::shared`] is the only way to reach it. A
/// type this large is never a value: the private field keeps anything but that
/// one table from existing.
#[repr(C, align(2097152))]
pub struct TranspositionTable {
    clusters: [Cluster; CLUSTER_COUNT],
}

/// Bytes the table's storage occupies: the clusters, rounded up to a whole
/// number of [`TT_ALIGN`] units by the type's alignment — up to one spare huge
/// page of BSS, never touched and never resident. The rounding is what lets
/// [`TranspositionTable::backing_region`] hand a whole object to the kernel
/// without naming a neighbour's page.
const TABLE_STORAGE_BYTES: usize = size_of::<TranspositionTable>();

crate::large_page_bss! {
    /// The one transposition table's storage: `TABLE_STORAGE_BYTES` zero bytes
    /// on a `TT_ALIGN` boundary, stated to the assembler rather than built by
    /// the constant evaluator (see the module docs).
    fn table_storage() -> *mut TranspositionTable =
        "yorkie_transposition_table" at crate::fixed::TABLE_ADDRESS;
}

/// The first address after the table in the mapped build (see
/// [`crate::fixed`]).
pub(crate) const TABLE_END: usize = crate::fixed::TABLE_ADDRESS + TABLE_STORAGE_BYTES;

/// The first address after the storage layer's regions in the mapped build:
/// the table, and the mark table after it where the build has one.
#[cfg(not(all(feature = "verbose3", not(feature = "tt-entry16"))))]
pub(crate) const FIXED_END: usize = TABLE_END;
/// See the definition without the mark table.
#[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
pub(crate) const FIXED_END: usize = TABLE_END + size_of::<MarkTable>();

/// The same table for a miri build, which can neither assemble the storage
/// above nor take its address.
///
/// The assembled storage is zero at process start, which is an empty table —
/// the first game finds it ready without anything clearing or faulting it in —
/// so this one starts from empty clusters to match.
#[cfg(miri)]
static TABLE: TranspositionTable = TranspositionTable {
    clusters: [const { Cluster::empty() }; CLUSTER_COUNT],
};

/// Generation counter, bumped once per [`TranspositionTable::new_search`]. Only
/// the low [`GENERATION_BITS`] bits are significant. Atomic so the searcher can
/// bump it through the shared `&self`.
///
/// A `static` beside the table rather than a field in it, so the table's
/// storage is clusters and nothing else.
static GENERATION8: AtomicU8 = AtomicU8::new(0);

/// The default layout's value marks at `verbose3`: one [`MarkWord`] per
/// cluster, `words[i]` holding cluster `i`'s. See the module docs for why they
/// are not in the cluster.
///
/// Aligned like the table, which the storage macro requires of anything it
/// declares; the alignment rounds the object up to a whole huge page.
#[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
#[repr(C, align(2097152))]
struct MarkTable {
    words: [MarkWord; CLUSTER_COUNT],
}

#[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
const _: () = assert!(align_of::<MarkTable>() == TT_ALIGN);

#[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
crate::large_page_bss! {
    /// The mark table's storage: zero bytes, stated to the assembler for the
    /// reason the cluster array's are. Far, because its size follows
    /// `usi_hash` (see the module docs).
    fn mark_table_storage() -> *mut MarkTable = far "yorkie_transposition_marks" at TABLE_END;
}

/// The mark table for a miri build, which can neither assemble the storage
/// above nor take its address. Empty, as the assembled storage starts.
#[cfg(all(miri, feature = "verbose3", not(feature = "tt-entry16")))]
static MARK_TABLE: MarkTable = MarkTable {
    words: [const { MarkWord::empty() }; CLUSTER_COUNT],
};

/// The one mark table.
#[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
#[inline]
fn mark_table() -> &'static MarkTable {
    #[cfg(not(miri))]
    {
        // SAFETY: `mark_table_storage` addresses `size_of::<MarkTable>()` zero
        // bytes defined in this binary, aligned to the type's alignment. Every
        // byte of the type is an atomic, so any bit pattern is a valid value of
        // it, and every access goes through a shared reference. Nothing else in
        // the process names the symbol, so no `&mut` to it can exist.
        unsafe { &*mark_table_storage() }
    }
    #[cfg(miri)]
    {
        &MARK_TABLE
    }
}

// The clusters lead the object and its size is a whole number of alignment
// units, so the table's address and size describe the huge-page-aligned region
// a placement call names, with no arithmetic in between. These hold whatever
// declares the storage, and the byte count the assembler is given is this same
// size.
const _: () = assert!(align_of::<TranspositionTable>() == TT_ALIGN);
const _: () = assert!(offset_of!(TranspositionTable, clusters) == 0);
const _: () = assert!(TABLE_STORAGE_BYTES.is_multiple_of(TT_ALIGN));
const _: () = assert!(TABLE_STORAGE_BYTES >= TABLE_BYTES);

impl TranspositionTable {
    /// The one table. Every worker, and the driver, reach it through here
    /// rather than carrying a reference to it, because its address is a
    /// link-time constant that costs nothing to name.
    ///
    /// The address is the storage's symbol, below 2 GiB in a binary linked at
    /// a fixed address (see [`large_page_bss!`](crate::large_page_bss)), so
    /// the compiler folds it into each access to the table as a 32-bit
    /// displacement.
    #[inline]
    pub fn shared() -> &'static TranspositionTable {
        #[cfg(not(miri))]
        {
            // SAFETY: `table_storage` addresses `size_of::<TranspositionTable>()`
            // zero bytes defined in this binary, aligned to the type's
            // alignment, so it points to that many initialised, correctly
            // aligned bytes. Every byte of the type is an atomic or padding, so
            // any bit pattern — the zeros BSS starts as included — is a valid
            // value of it, and every access to it goes through a shared
            // reference. Nothing else in the process names the symbol, so no
            // `&mut` to it can exist.
            unsafe { &*table_storage() }
        }
        #[cfg(miri)]
        {
            &TABLE
        }
    }

    /// The `(address, byte length)` of the table, for a caller placing it: a
    /// NUMA policy over its pages, a huge-page hint, or a `/proc/self/smaps`
    /// region to read the huge-page uptake back from.
    ///
    /// The length covers the whole `static`, which is a whole number of
    /// [`TT_ALIGN`] units, so the range names no neighbour's page. The address
    /// is a `usize` because the consumer hands it to the kernel as a range
    /// descriptor and never dereferences it.
    #[inline]
    pub fn backing_region(&self) -> (usize, usize) {
        (std::ptr::from_ref(self).addr(), TABLE_STORAGE_BYTES)
    }

    /// Zero every entry and reset the generation (`TranspositionTable::clear`).
    ///
    /// Runs over the whole table, which is what a new game asks for; there is
    /// no smaller region to clear, since the size is fixed for the process.
    pub fn clear(&self) {
        GENERATION8.store(0, REL);
        for ci in 0..CLUSTER_COUNT {
            self.cluster(ci).reset();
        }
    }

    /// Cluster `ci`, with what of its state lives outside it.
    #[inline]
    fn cluster(&self, ci: usize) -> ClusterRef<'_> {
        ClusterRef {
            cluster: &self.clusters[ci],
            #[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
            marks: &mark_table().words[ci],
        }
    }

    /// Bump the generation at the start of a root search
    /// (`TranspositionTable::new_search`). Wraps within `GENERATION_BITS`, so
    /// it never spills into the bound or pv bits of `genBound8`.
    pub fn new_search(&self) {
        let next = GENERATION8.load(REL).wrapping_add(1) & GENERATION_MASK;
        GENERATION8.store(next, REL);
    }

    /// The current generation (`TranspositionTable::generation`).
    #[inline]
    pub fn generation(&self) -> u8 {
        GENERATION8.load(REL)
    }

    /// Approximate table occupancy in permille, counting only entries younger
    /// than `max_age` (`TranspositionTable::hashfull`). Samples the first 1000
    /// clusters; the table must hold at least that many.
    ///
    /// Its only consumer is the search `info` line's `hashfull` field, so it is
    /// compiled only into a build that prints one.
    #[cfg(feature = "verbose2")]
    #[expect(
        clippy::needless_range_loop,
        reason = "each cluster and slot is named where it is read, not held by an iterator"
    )]
    pub fn hashfull(&self, max_age: u8) -> u32 {
        let generation = GENERATION8.load(REL);
        let mut cnt = 0u32;
        for ci in 0..1000 {
            for slot in 0..CLUSTER_SIZE {
                if self.clusters[ci].entry[slot].is_occupied()
                    && relative_age(
                        self.clusters[ci].entry[slot].gen_bound8.load(REL),
                        generation,
                    ) <= max_age
                {
                    cnt += 1;
                }
            }
        }
        cnt / CLUSTER_SIZE as u32
    }

    /// Software-prefetch the cluster [`Self::probe`] would select for
    /// `key`. A no-op off x86-64.
    ///
    /// The reference issues this mid-`do_move`, because its position holds a TT
    /// pointer. The layering rules forbid that here, so the hint comes from the
    /// caller just after `do_move` returns — later, but still well ahead of the
    /// child's probe, and a prefetch has no architectural semantics anyway.
    #[inline]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        {
            let ci = cluster_index(key);
            // SAFETY: `_mm_prefetch` is a pure hardware hint — it neither reads
            // nor writes the pointed-to memory observably and cannot fault, so
            // it carries no preconditions. `ci` is in `0..CLUSTER_COUNT` by
            // `cluster_index`, so the pointer is in bounds regardless.
            unsafe {
                use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                let ptr = self.clusters.as_ptr().add(ci) as *const i8;
                _mm_prefetch::<_MM_HINT_T0>(ptr);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = key;
        }
    }

    /// Look up `key` (`TranspositionTable::probe`).
    ///
    /// Returns `(found, data, writer)`, where `writer` targets the matching
    /// entry on a hit and the least-valuable entry to replace on a miss. By
    /// default `found` may be a 21-bit key collision; under `tt-entry16` the
    /// 64-bit match makes it exact.
    ///
    /// `fits` says whether a stored move rebuilds as a move in the probing
    /// position. A key match whose move does not is another position's entry:
    /// the scan skips it and goes on, as the reference does, and when nothing
    /// else matches the probe is a miss. An entry with no move is not tested.
    #[inline]
    pub fn probe(
        &self,
        key: u64,
        fits: impl Fn(NonZeroU16) -> bool,
    ) -> (bool, TTData, TTWriter<'_>) {
        let (found, data, slot) = self.locate(key, fits);
        (
            found,
            data,
            TTWriter::new(self.cluster(slot.cluster), slot.entry),
        )
    }

    /// Like [`Self::probe`] but returns the chosen entry's location rather than
    /// a borrowing [`TTWriter`], so the caller can hold it across the recursive
    /// search calls that also mutate the table and still write to the **same**
    /// physical entry through [`Self::write_at`]. Re-probing at write time
    /// would re-run the replacement selection against a cluster the children
    /// have since churned, and could land on a different slot.
    ///
    /// `fits` is [`Self::probe`]'s. On a miss the slot is the replacement
    /// victim chosen over the whole cluster, a skipped key match included, so
    /// the store that follows lands where the reference's does.
    #[inline]
    pub fn locate(&self, key: u64, fits: impl Fn(NonZeroU16) -> bool) -> (bool, TTData, TtSlot) {
        let ci = cluster_index(key);
        let k = tte_key(key);
        let generation = GENERATION8.load(REL);
        let view = self.cluster(ci);
        let cluster = view.cluster;

        let mut matches = cluster.matches(k);
        while matches != 0 {
            let i = matches.trailing_zeros() as usize;
            matches &= matches - 1;
            let data = view.read(i);
            if data.move16.is_some_and(|m| !fits(m)) {
                continue;
            }
            let found = cluster.entry[i].is_occupied();
            return (
                found,
                data,
                TtSlot {
                    cluster: ci,
                    entry: i,
                },
            );
        }

        let mut replace = 0;
        for i in 1..CLUSTER_SIZE {
            if cluster.entry[replace].replace_priority(generation)
                > cluster.entry[i].replace_priority(generation)
            {
                replace = i;
            }
        }

        (
            false,
            TTData::none(),
            TtSlot {
                cluster: ci,
                entry: replace,
            },
        )
    }

    /// Store into the exact entry [`Self::locate`] captured, under the same
    /// replacement policy as [`TTWriter::write`]. Addressed by index rather
    /// than re-selected, so it lands on that slot even when a child has since
    /// overwritten the entry.
    ///
    /// `updates`, at `verbose1`, is the storing thread's own count of stores
    /// whose replacement condition held, raised by one when this one's does —
    /// into an entry for another position or an empty one included. A store
    /// that only rewrites the move does not count.
    #[inline]
    #[expect(clippy::too_many_arguments)]
    pub fn write_at(
        &self,
        slot: TtSlot,
        key: u64,
        value: Value,
        pv: bool,
        bound: Bound,
        depth: Depth,
        mv: Option<NonZeroU16>,
        eval: Value,
        generation: u8,
        #[cfg(feature = "verbose3")] marks: ValueMarks,
        #[cfg(feature = "verbose1")] updates: &mut u64,
    ) {
        self.cluster(slot.cluster).save(
            slot.entry,
            tte_key(key),
            value,
            pv,
            bound,
            depth,
            mv,
            eval,
            generation,
            #[cfg(feature = "verbose3")]
            marks,
            #[cfg(feature = "verbose1")]
            updates,
        );
    }

    /// Lower the stored depth of the entry [`Self::locate`] captured by
    /// `penalty`, to no lower than empty (`TTWriter::penalize`).
    #[inline]
    pub fn penalize_at(&self, slot: TtSlot, penalty: Depth) {
        self.cluster(slot.cluster).penalize(slot.entry, penalty);
    }

    /// Whether the entry [`Self::locate`] captured holds the position `key`
    /// names, with a static eval in it — read before a store into that entry,
    /// to tell whether the store repeats an eval the table already had.
    #[cfg(feature = "verbose1")]
    #[inline]
    pub fn holds_eval_at(&self, slot: TtSlot, key: u64) -> bool {
        self.clusters[slot.cluster].holds_eval(slot.entry, tte_key(key))
    }

    /// The depth the entry [`Self::locate`] captured holds the position `key`
    /// names at, or `None` when it holds another position or nothing — read
    /// before a store into that entry, to tell what the store finds there. The
    /// store about to follow touches the same cache line, so the read costs no
    /// table traffic of its own.
    #[inline]
    pub fn depth_at(&self, slot: TtSlot, key: u64) -> Option<Depth> {
        self.clusters[slot.cluster].depth_of(slot.entry, tte_key(key))
    }

    /// [`Self::depth_at`], with whether the entry was written in the current
    /// generation — that is, by the search running now. Read before a store,
    /// to tell whether the store overwrites a deeper result of this search.
    #[cfg(feature = "dupstats")]
    #[inline]
    pub fn depth_and_age_at(&self, slot: TtSlot, key: u64) -> Option<(Depth, bool)> {
        self.clusters[slot.cluster].depth_and_age_of(slot.entry, tte_key(key), self.generation())
    }
}

/// The location of a resolved TT entry. Holds no borrow, so it survives the
/// recursive search calls between a node's probe and its writes.
#[derive(Clone, Copy, Debug)]
pub struct TtSlot {
    cluster: usize,
    entry: usize,
}

/// A single-use handle for writing one entry (`TTWriter`). It addresses the
/// cluster and a slot in it rather than the entry alone, because an entry's
/// value marks can live outside the entry.
pub struct TTWriter<'a> {
    cluster: ClusterRef<'a>,
    slot: usize,
}

impl<'a> TTWriter<'a> {
    #[inline]
    fn new(cluster: ClusterRef<'a>, slot: usize) -> Self {
        TTWriter { cluster, slot }
    }

    /// Store data into the targeted entry, subject to the replacement policy
    /// (`TTWriter::write`). `key` is the full 64-bit position key, of which the
    /// entry keeps whatever its layout stores. `updates` is counted as
    /// [`TranspositionTable::write_at`] counts it.
    #[inline]
    #[expect(clippy::too_many_arguments)]
    pub fn write(
        self,
        key: u64,
        value: Value,
        pv: bool,
        bound: Bound,
        depth: Depth,
        mv: Option<NonZeroU16>,
        eval: Value,
        generation: u8,
        #[cfg(feature = "verbose3")] marks: ValueMarks,
        #[cfg(feature = "verbose1")] updates: &mut u64,
    ) {
        self.cluster.save(
            self.slot,
            tte_key(key),
            value,
            pv,
            bound,
            depth,
            mv,
            eval,
            generation,
            #[cfg(feature = "verbose3")]
            marks,
            #[cfg(feature = "verbose1")]
            updates,
        );
    }

    /// Lower the targeted entry's stored depth by `penalty`, to no lower than
    /// empty (`TTWriter::penalize`).
    #[inline]
    pub fn penalize(self, penalty: Depth) {
        self.cluster.penalize(self.slot, penalty);
    }
}

#[cfg(test)]
mod static_table_tests {
    //! What the table's storage itself has to be, which the public API cannot
    //! show: its placement, its size, and that BSS really did give it an empty
    //! table over the whole span the storage was declared with.
    //!
    //! Nothing here writes to the table, so these run beside any other test of
    //! the process without a lock.

    use super::*;

    /// [`CLUSTER_COUNT`], recomputed from the setting rather than read from the
    /// constant, so a change to either arithmetic fails this.
    #[cfg(not(miri))]
    const EXPECTED_CLUSTERS: usize = crate::config::USI_HASH as usize * 1024 * 1024 / 32;

    /// The count a miri build fixes instead of folding from the setting,
    /// restated rather than read from the constant for the same reason.
    #[cfg(miri)]
    const EXPECTED_CLUSTERS: usize = 8192;

    #[test]
    fn cluster_count_follows_the_configured_hash_size() {
        assert_eq!(CLUSTER_COUNT, EXPECTED_CLUSTERS);
        assert_eq!(CLUSTER_COUNT % 2, 0, "the side fold needs an even count");
    }

    #[test]
    fn the_table_sits_on_a_huge_page_boundary() {
        let (addr, bytes) = TranspositionTable::shared().backing_region();
        assert_eq!(addr % TT_ALIGN, 0, "the table must start on a huge page");
        assert_eq!(bytes % TT_ALIGN, 0, "and cover whole ones");

        // The clusters, rounded up to whole alignment units — nothing else is
        // in there.
        assert_eq!(bytes, TABLE_STORAGE_BYTES);
        assert!(bytes >= TABLE_BYTES);
        assert!(bytes - TABLE_BYTES < TT_ALIGN);
    }

    /// The first and last 4096 clusters: enough to show the storage was zero at
    /// process start, and that it really spans the clusters it was declared
    /// with — the far end of it is the part a byte count stated to the
    /// assembler could get wrong. Under miri, whose table is a plain static of
    /// [`EXPECTED_CLUSTERS`] clusters, the first and last 512: every cluster
    /// is read the same way, and the far end is still the last cluster.
    #[test]
    fn the_table_starts_empty_from_end_to_end() {
        let edge = if cfg!(miri) { 512 } else { 4096 };
        let tt = TranspositionTable::shared();
        let edges = tt
            .clusters
            .iter()
            .take(edge)
            .chain(tt.clusters.iter().skip(CLUSTER_COUNT - edge));
        for cluster in edges {
            for (slot, e) in cluster.entry.iter().enumerate() {
                assert!(!e.is_occupied());
                assert_eq!(cluster.key(slot), 0);
                assert_eq!(e.gen_bound8.load(REL), 0);
                assert_eq!(e.move16.load(REL), 0);
                assert_eq!(e.value16.load(REL), 0);
                assert_eq!(e.eval16.load(REL), 0);
            }
            #[cfg(not(feature = "tt-entry16"))]
            assert_eq!(cluster.keys.load(REL), 0, "the key word's spare bit too");
        }
    }

    /// The mark table's first and last 4096 words, for the reason
    /// [`the_table_starts_empty_from_end_to_end`] reads the clusters'.
    #[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
    #[test]
    fn the_mark_table_starts_empty_from_end_to_end() {
        let words = &mark_table().words;
        assert_eq!(words.len(), CLUSTER_COUNT, "one word per cluster");
        for word in words
            .iter()
            .take(4096)
            .chain(words.iter().skip(CLUSTER_COUNT - 4096))
        {
            assert_eq!(word.0.load(REL), 0);
        }
    }

    /// The mark table and the cluster array are separate objects: storing
    /// marks touches no cluster byte, which is what lets the cluster be laid
    /// out the same with and without `verbose3`.
    #[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
    #[test]
    fn the_mark_table_lies_outside_the_cluster_array() {
        let (tt_addr, tt_bytes) = TranspositionTable::shared().backing_region();
        let marks_addr = std::ptr::from_ref(mark_table()).addr();
        let marks_bytes = size_of::<MarkTable>();
        assert_eq!(marks_addr % TT_ALIGN, 0);
        assert!(
            marks_addr + marks_bytes <= tt_addr || tt_addr + tt_bytes <= marks_addr,
            "the mark table overlaps the clusters"
        );
    }

    #[test]
    fn every_cluster_index_is_in_range_and_carries_the_side() {
        for key in [
            0u64,
            1,
            u64::MAX,
            u64::MAX - 1,
            0x8000_0000_0000_0000,
            0x1234_5678_9abc_def0,
        ] {
            for key in [key & !1, key | 1] {
                let ci = cluster_index(key);
                assert!(ci < CLUSTER_COUNT, "index {ci} out of range for {key:#x}");
                assert_eq!(ci & 1, key as usize & 1, "bit 0 carries the key's bit 0");
            }
        }
    }

    /// The same fold at an odd cluster count: the reason the count must be
    /// even. `index & !1` stays below an even count whatever bit 0 becomes,
    /// while at an odd count the top key with its side bit set lands one past
    /// the end.
    #[test]
    fn the_side_fold_needs_an_even_count() {
        let fold = |key: u64, count: u64| (mul_hi64(key, count) & !1) | (key & 1);
        for count in [2u64, 4, 1000, CLUSTER_COUNT as u64] {
            assert!(fold(u64::MAX, count) < count);
            assert!(fold(u64::MAX - 1, count) < count);
        }
        for count in [3u64, 1001, CLUSTER_COUNT as u64 + 1] {
            assert_eq!(fold(u64::MAX, count), count, "odd count {count}");
        }
    }

    /// Two keys equal but for bit 0 never share a cluster, and keys that do
    /// share one agree in bit 0.
    #[test]
    fn the_two_sides_never_share_a_cluster() {
        for key in [0u64, 0x1234_5678_9abc_def0, !1] {
            assert_ne!(cluster_index(key), cluster_index(key | 1));
            assert_eq!(cluster_index(key) ^ 1, cluster_index(key | 1));
        }
    }
}

/// A cluster of a test's own, with the mark word it would have beside it in the
/// table, so a test can store into it without touching the shared table.
#[cfg(test)]
struct OwnedCluster {
    cluster: Cluster,
    #[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
    marks: MarkWord,
}

#[cfg(test)]
impl OwnedCluster {
    fn empty() -> OwnedCluster {
        OwnedCluster {
            cluster: Cluster::empty(),
            #[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
            marks: MarkWord::empty(),
        }
    }

    fn view(&self) -> ClusterRef<'_> {
        ClusterRef {
            cluster: &self.cluster,
            #[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
            marks: &self.marks,
        }
    }

    fn read(&self, slot: usize) -> TTData {
        self.view().read(slot)
    }
}

#[cfg(test)]
impl std::ops::Deref for OwnedCluster {
    type Target = Cluster;

    fn deref(&self) -> &Cluster {
        &self.cluster
    }
}

#[cfg(test)]
mod save_tests {
    //! What an entry holds after a store. A store skips the writes that would
    //! leave the entry as it is, and the entry must end up exactly as a store
    //! that writes unconditionally leaves it. Each test stores into clusters of
    //! its own, so nothing here touches the shared table.

    use super::*;

    /// One store's arguments, all into slot 0.
    #[derive(Clone, Copy)]
    struct Store {
        k: TteKey,
        v: Value,
        pv: bool,
        b: Bound,
        d: Depth,
        m: u16,
        ev: Value,
        generation: u8,
        #[cfg(feature = "verbose3")]
        marks: ValueMarks,
    }

    /// Two positions' stored keys, both non-zero so neither matches an empty
    /// entry.
    fn this() -> TteKey {
        tte_key(0x0123_4567_89ab_cdef)
    }
    fn other() -> TteKey {
        tte_key(0x0fed_cba9_8765_4321)
    }

    /// `this()` at depth 10 in generation 0, with move 7.
    fn base() -> Store {
        Store {
            k: this(),
            v: 100,
            pv: false,
            b: Bound::Lower,
            d: 10,
            m: 7,
            ev: 50,
            generation: 0,
            #[cfg(feature = "verbose3")]
            marks: ValueMarks::NONE,
        }
    }

    fn save<const MARGIN: Depth>(cluster: &OwnedCluster, s: Store) {
        #[cfg(feature = "verbose1")]
        let mut updates = 0;
        cluster.view().save_with_margin(
            MARGIN,
            0,
            s.k,
            s.v,
            s.pv,
            s.b,
            s.d,
            NonZeroU16::new(s.m),
            s.ev,
            s.generation,
            #[cfg(feature = "verbose3")]
            s.marks,
            #[cfg(feature = "verbose1")]
            &mut updates,
        );
    }

    /// The store with no comparison against the entry's contents: the move is
    /// written whenever the store carries one or the entry holds another
    /// position, every payload field whenever the replacement condition holds,
    /// and the reference's secondary aging whenever it does not.
    fn save_unconditionally<const MARGIN: Depth>(cluster: &OwnedCluster, s: Store) {
        #[cfg(all(feature = "verbose3", feature = "tt-entry16"))]
        let k = s.k | (s.marks.bits() as TteKey) << MARK_SHIFT;
        #[cfg(not(all(feature = "verbose3", feature = "tt-entry16")))]
        let k = s.k;
        let entry = &cluster.entry[0];
        let old_key = cluster.key(0);
        let old_depth8 = entry.depth8.load(REL);
        let old_gen_bound8 = entry.gen_bound8.load(REL);
        if s.m != 0 || !key_matches(old_key, k) {
            entry.move16.store(s.m, REL);
        }
        if s.b == Bound::Exact
            || !key_matches(old_key, k)
            || s.d - DEPTH_NONE + 2 * s.pv as Depth > old_depth8 as Depth - MARGIN
            || relative_age(old_gen_bound8, s.generation) != 0
        {
            cluster.set_key(0, k);
            entry.depth8.store((s.d - DEPTH_NONE) as u8, REL);
            entry.gen_bound8.store(
                s.generation | (s.b as u8) << BOUND_SHIFT | (s.pv as u8) << PV_SHIFT,
                REL,
            );
            entry.value16.store(s.v as i16, REL);
            entry.eval16.store(s.ev as i16, REL);
            #[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
            cluster.marks.set(0, s.marks);
        } else {
            let old_value = entry.value16.load(REL) as Value;
            if old_depth8 as Depth + DEPTH_NONE >= 5
                && Bound::from_u8((old_gen_bound8 & BOUND_MASK) >> BOUND_SHIFT) != Bound::Exact
                && old_value.abs() < VALUE_NONE - 1
                && (old_value >= 31754 || old_value <= -31754)
            {
                entry
                    .depth8
                    .store((old_depth8 as i32 - 1).max(0) as u8, REL);
            }
        }
    }

    /// Every stored bit of a cluster: each entry's key and five payload
    /// fields, then the marks word where the layout has one (0 where it does
    /// not).
    type Contents = (Vec<(TteKey, u8, u8, u16, i16, i16)>, u16);

    fn contents(cluster: &OwnedCluster) -> Contents {
        let entries = cluster
            .entry
            .iter()
            .enumerate()
            .map(|(slot, e)| {
                (
                    cluster.key(slot),
                    e.depth8.load(REL),
                    e.gen_bound8.load(REL),
                    e.move16.load(REL),
                    e.value16.load(REL),
                    e.eval16.load(REL),
                )
            })
            .collect();
        #[cfg(all(feature = "verbose3", not(feature = "tt-entry16")))]
        let marks = cluster.marks.0.load(REL);
        #[cfg(not(all(feature = "verbose3", not(feature = "tt-entry16"))))]
        let marks = 0;
        (entries, marks)
    }

    /// Store `first` and then `second` into two empty clusters, one through
    /// [`Cluster::save`] and one through [`save_unconditionally`], both with
    /// depth margin `MARGIN`, checking after each store that the two hold the
    /// same. Returns the first cluster and its contents from before `second`.
    fn check_at<const MARGIN: Depth>(first: Store, second: Store) -> (OwnedCluster, Contents) {
        let skipping = OwnedCluster::empty();
        let unconditional = OwnedCluster::empty();
        save::<MARGIN>(&skipping, first);
        save_unconditionally::<MARGIN>(&unconditional, first);
        assert_eq!(contents(&skipping), contents(&unconditional));
        let before = contents(&skipping);
        save::<MARGIN>(&skipping, second);
        save_unconditionally::<MARGIN>(&unconditional, second);
        assert_eq!(contents(&skipping), contents(&unconditional));
        (skipping, before)
    }

    /// [`check_at`] with the reference's margin, whatever the config sets.
    fn check(first: Store, second: Store) -> (OwnedCluster, Contents) {
        check_at::<4>(first, second)
    }

    /// Whether `second`, stored over [`base`] with margin `MARGIN`, replaced
    /// the payload. The store carries a value the base does not, so a replaced
    /// payload always differs.
    fn overwrites<const MARGIN: Depth>(second: Store) -> bool {
        let (cluster, _) = check_at::<MARGIN>(base(), Store { v: 200, ..second });
        let data = cluster.read(0);
        assert_eq!(data.move16, NonZeroU16::new(second.m));
        if data.value == 200 {
            assert_eq!(data.depth, second.d);
            assert_eq!(data.is_pv, second.pv);
            true
        } else {
            assert_eq!(data.depth, base().d);
            assert_eq!(data.value, base().v);
            false
        }
    }

    /// The outcome of a same-position, same-generation, non-exact store over
    /// an entry of depth 10, for each margin, at depths 7, 9, 10 and 11
    /// (old depth − 3, − 1, equal, + 1), without and with the PV bonus.
    #[test]
    fn the_depth_margin_decides_a_shallower_same_position_store() {
        fn outcomes<const MARGIN: Depth>(pv: bool) -> [bool; 4] {
            [7, 9, 10, 11].map(|d| overwrites::<MARGIN>(Store { d, pv, ..base() }))
        }
        assert_eq!(outcomes::<0>(false), [false, false, false, true]);
        assert_eq!(outcomes::<0>(true), [false, true, true, true]);
        assert_eq!(outcomes::<2>(false), [false, true, true, true]);
        assert_eq!(outcomes::<2>(true), [true, true, true, true]);
        assert_eq!(outcomes::<4>(false), [true, true, true, true]);
        assert_eq!(outcomes::<4>(true), [true, true, true, true]);
    }

    /// An exact store, a store over an earlier generation's entry and a store
    /// over another position's entry replace it at every margin, however
    /// shallow.
    #[test]
    fn exact_older_generation_and_other_position_stores_overwrite_at_every_margin() {
        fn all<const MARGIN: Depth>() {
            let shallow = Store { d: 1, ..base() };
            assert!(overwrites::<MARGIN>(Store {
                b: Bound::Exact,
                ..shallow
            }));
            assert!(overwrites::<MARGIN>(Store {
                generation: 1,
                ..shallow
            }));
            let (cluster, _) = check_at::<MARGIN>(
                base(),
                Store {
                    k: other(),
                    ..shallow
                },
            );
            assert!(key_matches(cluster.key(0), other()));
            assert_eq!(cluster.read(0).depth, 1);
        }
        all::<0>();
        all::<2>();
        all::<4>();
        all::<8>();
    }

    /// A shallower store without a move keeps the entry's move at margin 0,
    /// whether or not it replaces the payload.
    #[test]
    fn margin_zero_keeps_the_positions_move() {
        for d in [7, 11] {
            let (cluster, _) = check_at::<0>(base(), Store { d, m: 0, ..base() });
            assert_eq!(cluster.read(0).move16, NonZeroU16::new(7), "depth {d}");
        }
    }

    /// Depth 1 is stored as 4, which does not beat 13 − 4 in the same
    /// generation, so these stores rewrite the move at most.
    #[test]
    fn an_unchanged_move_with_a_declined_payload_leaves_the_entry_alone() {
        let (cluster, before) = check(base(), Store { d: 1, ..base() });
        assert_eq!(contents(&cluster), before);
    }

    #[test]
    fn a_changed_move_with_a_declined_payload_writes_the_move_alone() {
        let (cluster, _) = check(
            base(),
            Store {
                d: 1,
                m: 9,
                ..base()
            },
        );
        let data = cluster.read(0);
        assert_eq!(data.move16, NonZeroU16::new(9));
        assert_eq!(data.depth, 10);
    }

    #[test]
    fn a_store_without_a_move_keeps_the_positions_move() {
        let (cluster, _) = check(
            base(),
            Store {
                m: 0,
                d: 11,
                ..base()
            },
        );
        let data = cluster.read(0);
        assert_eq!(data.move16, NonZeroU16::new(7));
        assert_eq!(data.depth, 11);
    }

    #[test]
    fn an_unchanged_payload_leaves_the_entry_alone() {
        let (cluster, before) = check(base(), base());
        assert_eq!(contents(&cluster), before);
    }

    #[test]
    fn a_payload_that_differs_in_one_field_is_written() {
        let variants = [
            Store { v: 101, ..base() },
            Store { pv: true, ..base() },
            Store {
                b: Bound::Upper,
                ..base()
            },
            Store {
                b: Bound::Exact,
                ..base()
            },
            Store { d: 11, ..base() },
            Store { ev: 51, ..base() },
            Store {
                generation: 1,
                ..base()
            },
            #[cfg(feature = "verbose3")]
            Store {
                marks: ValueMarks::from_bits(0b101),
                ..base()
            },
        ];
        for (i, second) in variants.into_iter().enumerate() {
            let (cluster, before) = check(base(), second);
            assert_ne!(contents(&cluster), before, "variant {i}");
            let data = cluster.read(0);
            assert_eq!(data.value, second.v, "variant {i}");
            assert_eq!(data.eval, second.ev, "variant {i}");
            assert_eq!(data.depth, second.d, "variant {i}");
            assert_eq!(data.bound, second.b, "variant {i}");
            assert_eq!(data.is_pv, second.pv, "variant {i}");
            #[cfg(feature = "verbose3")]
            assert_eq!(data.marks, second.marks, "variant {i}");
        }
    }

    #[test]
    fn a_store_into_another_positions_entry_replaces_it() {
        for (first_move, second_move) in [(7, 9), (7, 7), (7, 0), (0, 0)] {
            let (cluster, _) = check(
                Store {
                    m: first_move,
                    ..base()
                },
                Store {
                    k: other(),
                    d: 1,
                    m: second_move,
                    ..base()
                },
            );
            assert!(key_matches(cluster.key(0), other()));
            let data = cluster.read(0);
            assert_eq!(
                data.move16,
                NonZeroU16::new(second_move),
                "moves {first_move}, {second_move}"
            );
            assert_eq!(data.depth, 1, "moves {first_move}, {second_move}");
        }
    }

    /// An entry of value `v`, bound `b` and depth `d`, then a non-exact store
    /// of the same position at depth 1, which margin 0 declines over any entry
    /// of depth 1 or more: what that store leaves of the entry's depth.
    fn aged_depth(v: Value, b: Bound, d: Depth) -> Depth {
        let (cluster, _) = check_at::<0>(
            Store { v, b, d, ..base() },
            Store {
                v,
                b: Bound::Lower,
                d: 1,
                ..base()
            },
        );
        assert_eq!(cluster.read(0).value, v, "the store was declined");
        cluster.read(0).depth
    }

    #[test]
    fn a_declined_store_ages_a_decisive_bound_by_one() {
        for v in [VALUE_DECISIVE, 31999, -VALUE_DECISIVE, -31998] {
            for b in [Bound::Lower, Bound::Upper, Bound::None] {
                assert_eq!(aged_depth(v, b, 10), 9, "value {v}, bound {b:?}");
            }
        }
    }

    #[test]
    fn an_exact_bound_or_a_value_that_is_not_decisive_is_not_aged() {
        assert_eq!(aged_depth(31999, Bound::Exact, 10), 10);
        for v in [0, VALUE_DECISIVE - 1, -(VALUE_DECISIVE - 1)] {
            assert_eq!(aged_depth(v, Bound::Lower, 10), 10, "value {v}");
        }
        // The miss sentinel lies beyond infinity: it is no score.
        assert_eq!(aged_depth(VALUE_NONE, Bound::Lower, 10), 10);
    }

    /// At the reference's margin 4, a store at depth 1 is declined over an
    /// entry of depth 10 and ages it.
    #[test]
    fn the_reference_margin_ages_too() {
        let (cluster, _) = check(
            Store { v: 31999, ..base() },
            Store {
                v: 31999,
                d: 1,
                ..base()
            },
        );
        assert_eq!(cluster.read(0).depth, 9);
    }

    #[test]
    fn aging_starts_at_depth_five() {
        assert_eq!(aged_depth(31999, Bound::Lower, 5), 4);
        assert_eq!(aged_depth(31999, Bound::Lower, 4), 4);
    }

    /// Aging acts on the entry's own position only: a store of another
    /// position replaces the entry instead.
    #[test]
    fn a_store_of_another_position_replaces_rather_than_ages() {
        let (cluster, _) = check(
            Store { v: 31999, ..base() },
            Store {
                k: other(),
                d: 1,
                ..base()
            },
        );
        assert!(key_matches(cluster.key(0), other()));
        assert_eq!(cluster.read(0).depth, 1);
    }

    #[test]
    fn penalize_lowers_the_depth_and_stops_at_empty() {
        let cluster = OwnedCluster::empty();
        save::<4>(&cluster, base());
        cluster.view().penalize(0, 3);
        assert_eq!(cluster.read(0).depth, base().d - 3);
        assert_eq!(cluster.read(0).value, base().v, "the payload stays");
        cluster.view().penalize(0, 100);
        assert!(!cluster.entry[0].is_occupied());
        assert_eq!(cluster.key(0), this(), "the key stays");
    }

    /// Every slot's key is stored and read back on its own, and the match set
    /// names exactly the slots holding a key, whichever of them hold it.
    #[test]
    fn each_slot_keeps_its_own_key_and_matches_exactly() {
        #[cfg(not(feature = "tt-entry16"))]
        let keys: [TteKey; 6] = [0, 1, KEY_MASK as TteKey, 0x10_0000, 0x0f_ffff, 0x0b_cdef];
        #[cfg(feature = "tt-entry16")]
        let keys: [TteKey; 6] = [
            0,
            1,
            tte_key(u64::MAX),
            1 << 40,
            0x0f_ffff,
            tte_key(1 << 60),
        ];
        let cluster = OwnedCluster::empty();
        for pattern in 0..keys.len().pow(CLUSTER_SIZE as u32) {
            let mut stored = [0; CLUSTER_SIZE];
            let mut p = pattern;
            for (slot, s) in stored.iter_mut().enumerate() {
                *s = keys[p % keys.len()];
                p /= keys.len();
                cluster.set_key(slot, *s);
            }
            for (slot, &s) in stored.iter().enumerate() {
                assert_eq!(cluster.key(slot), s, "pattern {pattern}, slot {slot}");
            }
            for &k in &keys {
                let expected = stored
                    .iter()
                    .enumerate()
                    .filter(|&(_, &s)| s == k)
                    .fold(0, |set, (slot, _)| set | 1 << slot);
                assert_eq!(
                    cluster.matches(k),
                    expected,
                    "pattern {pattern}, key {k:#x}"
                );
            }
        }
        #[cfg(not(feature = "tt-entry16"))]
        assert_eq!(cluster.keys.load(REL) >> 63, 0, "the spare bit stays clear");
    }
}

#[cfg(all(test, feature = "verbose1"))]
mod store_count_tests {
    //! The two counts a `verbose1` build takes at a store: whether the store
    //! wrote the payload, and whether the entry it went into already held the
    //! position's static eval. Each test stores into a cluster of its own, so
    //! nothing here touches the shared table.

    use super::*;

    /// The depth the search stores a bare static eval at.
    const DEPTH_UNSEARCHED: Depth = -2;

    /// Two positions' stored keys, both non-zero so neither matches an empty
    /// entry.
    fn this() -> TteKey {
        tte_key(0x0123_4567_89ab_cdef)
    }
    fn other() -> TteKey {
        tte_key(0x0fed_cba9_8765_4321)
    }

    /// Store into slot 0 of `cluster` and return how many payload writes the
    /// store counted: 0 or 1.
    #[expect(clippy::too_many_arguments)]
    fn store(
        cluster: &OwnedCluster,
        k: TteKey,
        pv: bool,
        b: Bound,
        d: Depth,
        m: u16,
        ev: Value,
        generation: u8,
    ) -> u64 {
        let mut updates = 0;
        cluster.view().save_with_margin(
            4,
            0,
            k,
            0,
            pv,
            b,
            d,
            NonZeroU16::new(m),
            ev,
            generation,
            #[cfg(feature = "verbose3")]
            ValueMarks::NONE,
            &mut updates,
        );
        updates
    }

    /// A cluster whose slot 0 holds `this()` at depth 10 in generation 0, with
    /// a static eval of 50.
    fn holding_depth_10() -> OwnedCluster {
        let cluster = OwnedCluster::empty();
        assert_eq!(
            store(&cluster, this(), false, Bound::Lower, 10, 7, 50, 0),
            1
        );
        cluster
    }

    #[test]
    fn a_store_into_an_empty_entry_counts() {
        let cluster = OwnedCluster::empty();
        assert_eq!(store(&cluster, this(), false, Bound::Upper, 1, 0, 0, 0), 1);
    }

    #[test]
    fn a_store_over_another_position_counts() {
        let cluster = holding_depth_10();
        assert_eq!(store(&cluster, other(), false, Bound::Upper, 1, 0, 0, 0), 1);
    }

    #[test]
    fn an_exact_store_counts_at_any_depth() {
        let cluster = holding_depth_10();
        assert_eq!(store(&cluster, this(), false, Bound::Exact, 0, 0, 0, 0), 1);
    }

    /// Depth 10 is stored as 13, so a same-generation store of the same
    /// position replaces it when `d + 3 + 2·pv > 9`.
    #[test]
    fn a_store_counts_only_above_the_depth_threshold() {
        for (d, pv, counted) in [
            (7, false, true),
            (6, false, false),
            (5, true, true),
            (4, true, false),
        ] {
            let cluster = holding_depth_10();
            assert_eq!(
                store(&cluster, this(), pv, Bound::Lower, d, 0, 0, 0),
                u64::from(counted),
                "depth {d}, pv {pv}"
            );
            let expected_depth = if counted { d } else { 10 };
            assert_eq!(cluster.read(0).depth, expected_depth, "depth {d}, pv {pv}");
        }
    }

    #[test]
    fn a_store_over_an_older_generation_counts() {
        let cluster = holding_depth_10();
        assert_eq!(store(&cluster, this(), false, Bound::Lower, 0, 0, 0, 1), 1);
    }

    /// A store whose replacement condition holds counts even when every field
    /// it would write already holds that value and nothing is written.
    #[test]
    fn a_store_of_an_unchanged_payload_counts() {
        let cluster = holding_depth_10();
        assert_eq!(
            store(&cluster, this(), false, Bound::Lower, 10, 7, 50, 0),
            1
        );
    }

    #[test]
    fn a_store_that_only_rewrites_the_move_does_not_count() {
        let cluster = holding_depth_10();
        assert_eq!(store(&cluster, this(), false, Bound::Lower, 1, 9, 0, 0), 0);
        let data = cluster.read(0);
        assert_eq!(data.move16, NonZeroU16::new(9), "the move was rewritten");
        assert_eq!(data.depth, 10, "the payload was not");
        assert_eq!(data.eval, 50);
    }

    /// The check the search makes before a bare static-eval store, then the
    /// store itself: whether the entry already held this position's eval is
    /// decided by the entry as it was, whether or not the store then replaces
    /// the payload.
    fn eval_store(cluster: &OwnedCluster, generation: u8) -> (bool, u64) {
        let duplicate = cluster.holds_eval(0, this());
        let updates = store(
            cluster,
            this(),
            false,
            Bound::None,
            DEPTH_UNSEARCHED,
            0,
            60,
            generation,
        );
        (duplicate, updates)
    }

    #[test]
    fn an_eval_store_over_the_same_positions_eval_is_a_duplicate() {
        // Same generation and a deeper entry: the store declines the payload.
        assert_eq!(eval_store(&holding_depth_10(), 0), (true, 0));
        // A newer generation: the store replaces it.
        assert_eq!(eval_store(&holding_depth_10(), 1), (true, 1));
    }

    #[test]
    fn an_entry_without_an_eval_is_not_a_duplicate() {
        let cluster = OwnedCluster::empty();
        assert_eq!(
            store(&cluster, this(), false, Bound::Lower, 10, 7, VALUE_NONE, 0),
            1
        );
        assert_eq!(eval_store(&cluster, 0), (false, 0));
    }

    #[test]
    fn an_entry_for_another_position_is_not_a_duplicate() {
        let cluster = OwnedCluster::empty();
        assert_eq!(
            store(&cluster, other(), false, Bound::Lower, 10, 7, 50, 0),
            1
        );
        assert_eq!(eval_store(&cluster, 0), (false, 1));
    }
}
