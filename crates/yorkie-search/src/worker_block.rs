//! Each search worker's fixed-size tables, in one block of static storage per
//! worker, and the one way to a block.
//!
//! The worker count is a build setting, and so is the size of every table a
//! worker keeps to itself, so the storage for all of them is laid out when the
//! binary is built: a region of [`WORKER_BLOCKS`] consecutive [`WorkerBlock`]s
//! in the binary's BSS, stated to the assembler through
//! [`yorkie_storage::large_page_bss!`] exactly as the transposition table's is.
//! The region is zero at process start and occupies no bytes of the file.
//! There is no other storage for these tables: not for a larger pool, not for
//! a second engine in one process, not for a test. A build runs as many
//! workers as it has blocks, and whatever needs a worker's tables — a game, a
//! measurement, a test — takes one of those blocks.
//!
//! # What a block holds
//!
//! A block starts with the worker's search itself
//! ([`QSearch`]), built in place there, never as a value. The
//! search holds its tables inline: its first field is the worker's history
//! bundle ([`Histories`]: the capture, low-ply, main, continuation-correction
//! and continuation tables), and the search stack, the accumulator stack and
//! the finny table are fields of it too. So inside the search every table is
//! the search's own address — the `self` it already holds in a register — plus
//! a constant, and no pointer to a table is stored anywhere or loaded on the
//! way to one. The move-picker buffers are in the bundle too, beside the
//! tables the picker scores against.
//!
//! After the search, a block holds the worker's own correction and pawn
//! tables, sized for one worker. A worker of an engine reads and writes its
//! node's shared tables instead; its own are what a search of one worker with
//! no engine around it uses ([`WorkerHistories::claim_own`]), and what a
//! measurement that cuts the sharing keeps to the worker.
//!
//! The history bundle outlives each search: it stays in the block from one
//! search to the next for as long as the block is held, and the next search
//! is built around it. Its alignment is the large-page size, so whatever
//! network type the search is built for, the bundle is the search's first
//! field and sits at the start of the block.
//!
//! # Placement
//!
//! A block is [`LARGE_PAGE_ALIGN`]-aligned and its size is a whole number of
//! large pages, so the region starts on a large-page boundary and no large page
//! holds tables of two workers. Every table starts on its own
//! [`TABLE_SPACING`](crate::history::TABLE_SPACING) boundary inside the block.
//! The region is hinted for huge pages once, when the first block is claimed.
//! Nothing writes a block until its owner does: claiming one writes nothing,
//! the history bundle is written by [`WorkerHistories::fill_if_pending`], which
//! the search runs on the worker's own thread after that thread has been
//! pinned, and the search's own fields are written as the search is built on
//! the same thread. A page therefore faults in on the node of the worker that
//! uses it.
//!
//! # Ownership
//!
//! [`WorkerHistories::claim`] is the one way to a block. Each block has one
//! flag, raised by a claim and lowered when the [`WorkerHistories`] it
//! returned is dropped, so a block has at most one owner at a time and a
//! second claim while the first is held is refused. Nothing else hands out
//! any part of a block: the search built over it is reached through the value
//! that owns the claim ([`WorkerSearch`](crate::WorkerSearch)), and gives the
//! claim back when it is taken apart, so a search sees no stack but its own.
//!
//! Under miri, which can neither assemble the region nor take its address, the
//! region is an ordinary `static` of the same type, zero like BSS.

use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicI16, Ordering};

use yorkie_storage::LARGE_PAGE_ALIGN;

use crate::history::SharedHistories;
use crate::movepick::PickerScratch;
use crate::qsearch::{MAX_PLY, PICKER_BUFFERS, PickerStack, QSearch, STACK_LEN, SearchStack};
use crate::update::{Histories, SearchStackCell};

/// Blocks in the region: one per worker the build is configured for.
pub const WORKER_BLOCKS: usize = crate::config::THREADS as usize;

const _: () = assert!(WORKER_BLOCKS >= 1);

/// The number of values a [`WorkerIndex`] can hold: every `u16`. A build is
/// configured for at most a few thousand workers, past a byte's range.
const WORKER_INDEX_RANGE: usize = 1 << u16::BITS;

const _: () = assert!(WORKER_BLOCKS <= WORKER_INDEX_RANGE);

/// The index of a worker the build has a block for: below [`WORKER_BLOCKS`].
///
/// A value is made by [`WorkerIndex::new`], which refuses an index the build
/// has no block for, or is [`WorkerIndex::MAIN`], or comes from
/// [`WorkerIndex::helpers`], which yields only indices below
/// [`WORKER_BLOCKS`]; nothing else makes one. So a function that takes one
/// checks no range of its own. The value is a `u16`, and the table indexed by
/// it is as long as a `u16`'s range, so the compiler sees each access in range
/// and emits no check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerIndex(u16);

impl WorkerIndex {
    /// Worker 0, the one every build has.
    pub const MAIN: WorkerIndex = WorkerIndex(0);

    /// Worker `index`, or `None` when the build has no block for it.
    pub const fn new(index: usize) -> Option<WorkerIndex> {
        if index < WORKER_BLOCKS {
            // `WORKER_BLOCKS <= WORKER_INDEX_RANGE`, so the index fits.
            Some(WorkerIndex(index as u16))
        } else {
            None
        }
    }

    /// Workers `1..`, every one the build has a block for, in order.
    pub fn helpers() -> impl Iterator<Item = WorkerIndex> {
        // Each value is below `WORKER_BLOCKS`, which fits a `u16`.
        (1..WORKER_BLOCKS).map(|i| WorkerIndex(i as u16))
    }

    /// The index as a number, known to the compiler to be below
    /// [`WORKER_BLOCKS`], so a table of one entry per block needs no check.
    #[inline(always)]
    pub const fn get(self) -> usize {
        let i = self.0 as usize;
        // SAFETY: every constructor bounds the private field below
        // `WORKER_BLOCKS` (see the type's documentation).
        unsafe { core::hint::assert_unchecked(i < WORKER_BLOCKS) };
        i
    }
}

/// Bytes at the start of a block that the worker's search occupies.
///
/// The search's size does not depend on the network type it is built for
/// beyond the network handle itself, a few bytes inside a size that is a whole
/// number of large pages; [`QSearch`]'s placement checks, per network type,
/// that it fits.
pub(crate) const SEARCH_BYTES: usize = size_of::<QSearch<yorkie_eval::PtrNetwork>>();

/// One worker's block: its search, every table inline, and the worker's own
/// single-thread correction and pawn tables.
///
/// The type's alignment is the large-page size, so its size is rounded up to a
/// whole number of large pages: that padding is what keeps two workers' tables
/// off one large page.
#[repr(C, align(2097152))]
pub struct WorkerBlock {
    search: MaybeUninit<[u8; SEARCH_BYTES]>,
    own: OwnTables,
}

/// A value started on a large-page boundary.
#[repr(C, align(2097152))]
struct LargePaged<T>(T);

/// A worker's own correction and pawn tables, sized for one worker: what a
/// search reads and writes in place of a node's shared tables when it searches
/// alone (see [`WorkerHistories::claim_own`]), or when a measurement cuts the
/// sharing. Zero until the set over them is built, which is a valid
/// `AtomicI16`; only ever reached through shared references to its atomics.
#[repr(C)]
struct OwnTables {
    correction: LargePaged<[AtomicI16; SharedHistories::correction_len(1)]>,
    pawn: LargePaged<[AtomicI16; SharedHistories::pawn_len(1)]>,
}

const _: () = assert!(align_of::<WorkerBlock>() == 2 * 1024 * 1024);
const _: () = assert!(align_of::<WorkerBlock>().is_multiple_of(LARGE_PAGE_ALIGN));
const _: () = assert!(align_of::<LargePaged<u8>>().is_multiple_of(LARGE_PAGE_ALIGN));
const _: () = assert!(size_of::<WorkerBlock>().is_multiple_of(LARGE_PAGE_ALIGN));
const _: () = assert!(SEARCH_BYTES.is_multiple_of(LARGE_PAGE_ALIGN));

/// Worker `worker`'s own correction and pawn tables.
///
/// Their entries are atomics in static storage that lives for the whole
/// program, and nothing makes a unique reference to them: the block's holder
/// reaches its search and history bundle, which lie before them in the block,
/// and no other part of it. So any number of shared references to them may
/// coexist on any threads.
pub(crate) fn own_tables(worker: WorkerIndex) -> (&'static [AtomicI16], &'static [AtomicI16]) {
    // SAFETY: a `WorkerIndex` is below `WORKER_BLOCKS`, so the block is inside
    // the region; the region is zero at start, which is a valid `AtomicI16`,
    // and the tables are only reached through shared references (above).
    unsafe {
        let own = &raw const (*region().add(worker.get())).own;
        (&(*own).correction.0, &(*own).pawn.0)
    }
}

/// The region: [`WORKER_BLOCKS`] blocks, back to back.
#[repr(C)]
pub struct WorkerRegion {
    blocks: [WorkerBlock; WORKER_BLOCKS],
}

/// Bytes the region occupies.
pub const REGION_BYTES: usize = size_of::<WorkerRegion>();

const _: () = assert!(REGION_BYTES == WORKER_BLOCKS * size_of::<WorkerBlock>());
const _: () = assert!(align_of::<WorkerRegion>() == align_of::<WorkerBlock>());

yorkie_storage::large_page_bss! {
    /// The region's storage.
    fn region_storage() -> *mut WorkerRegion = far "yorkie_worker_region" at REGION_ADDRESS;
}

/// Where the region starts in a build whose regions are mapped at fixed
/// addresses: right after the storage layer's (see [`yorkie_storage::fixed`]).
pub const REGION_ADDRESS: usize = yorkie_storage::fixed::STORAGE_END;

/// The first address after the region in that build.
pub const REGION_END: usize = REGION_ADDRESS + REGION_BYTES;

/// The region under miri: the same type, as an ordinary `static`.
#[cfg(miri)]
struct MiriRegion(core::cell::UnsafeCell<MaybeUninit<WorkerRegion>>);

// SAFETY: who may touch a block is decided by `OWNED`, exactly as for the
// region in BSS; the static only gives the storage an address.
#[cfg(miri)]
unsafe impl Sync for MiriRegion {}

#[cfg(miri)]
static MIRI_REGION: MiriRegion = MiriRegion(core::cell::UnsafeCell::new(MaybeUninit::zeroed()));

/// The base of the region.
#[inline]
fn region() -> *mut WorkerBlock {
    #[cfg(not(miri))]
    {
        region_storage().cast()
    }
    #[cfg(miri)]
    {
        MIRI_REGION.0.get().cast()
    }
}

/// Whether each block is held. A claim raises its block's flag with
/// `Acquire`, and the owner lowers it with `Release` when it lets go, so the
/// next owner sees every write the last one made.
///
/// One flag per value a [`WorkerIndex`] can hold, so an access by one needs no
/// check. The flags from [`WORKER_BLOCKS`] on are never touched, since no index
/// reaches them: they are zero BSS, 64 KiB in all, whose pages past the first
/// few are never faulted in.
static OWNED: [AtomicBool; WORKER_INDEX_RANGE] =
    [const { AtomicBool::new(false) }; WORKER_INDEX_RANGE];

/// Whether the huge-page hint over the whole region has been given. A hint
/// given twice says the same thing again, so a race on it costs nothing.
static ADVISED: AtomicBool = AtomicBool::new(false);

/// Raise worker `worker`'s flag, or `None` when it is raised already. The
/// first hold in the process gives the huge-page hint over the region.
fn hold(worker: WorkerIndex) -> Option<()> {
    OWNED[worker.get()]
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .ok()?;
    if !ADVISED.swap(true, Ordering::Relaxed) {
        yorkie_storage::advise_huge_pages(region().addr(), REGION_BYTES);
    }
    Some(())
}

/// Write a fresh cell into every slot of `p`: every cell at its default, with
/// its `pv` reserved to the longest line, so a PV update never grows it on the
/// hot path.
///
/// # Safety
///
/// `p` must be valid for writes of one [`SearchStack`] and aligned for it.
pub(crate) unsafe fn write_search_stack(p: *mut SearchStack) {
    for slot in 0..STACK_LEN {
        let mut cell = SearchStackCell::default();
        cell.pv.reserve_exact(MAX_PLY as usize + 1);
        // SAFETY: `slot < STACK_LEN`, so the slot is inside the storage the
        // caller hands over.
        unsafe { (&raw mut (*p)[slot]).write(cell) };
    }
}

/// Write an empty buffer into every slot of `p`.
///
/// # Safety
///
/// `p` must be valid for writes of one [`PickerStack`] and aligned for it.
pub(crate) unsafe fn write_picker_stack(p: *mut PickerStack) {
    for i in 0..PICKER_BUFFERS {
        // SAFETY: `i < PICKER_BUFFERS`, so the buffer is inside the storage the
        // caller hands over.
        unsafe { (&raw mut (*p)[i]).write(PickerScratch::new()) };
    }
}

/// The hold on one worker's block, and through it the worker's history
/// bundle, which persists in the block for as long as the hold does.
///
/// The bundle is written into the block by [`Self::fill_if_pending`] — which
/// the search runs on the worker's own thread — and is read through this value
/// ([`Deref`](core::ops::Deref)) from then on. Until then the node-shared
/// tables the bundle is to be attached to wait here.
///
/// Dropping the value drops the bundle in place and gives the block back.
pub struct WorkerHistories {
    /// The worker whose block this is.
    worker: WorkerIndex,
    /// The node-shared tables, until the bundle is written; `None` once it is.
    pending: Option<SharedHistories>,
}

impl WorkerHistories {
    /// Hold worker `worker`'s block, its bundle to be attached to `shared`.
    ///
    /// `None` when the block is held. A block has one holder at a time, and
    /// that refusal is what the design relies on, so it is checked in every
    /// build. Nothing in the block is written.
    pub fn claim(worker: WorkerIndex, shared: SharedHistories) -> Option<Self> {
        hold(worker)?;
        Some(Self {
            worker,
            pending: Some(shared),
        })
    }

    /// Hold worker `worker`'s block, its bundle to be attached to the worker's
    /// own single-thread correction and pawn tables in the block: what a search
    /// of one worker with no engine around it uses.
    ///
    /// `None` when the block is held, as for [`Self::claim`]. The own tables
    /// are written here, once the block is held, so a holder's search never
    /// sees them start over.
    pub fn claim_own(worker: WorkerIndex) -> Option<Self> {
        hold(worker)?;
        Some(Self {
            worker,
            pending: Some(SharedHistories::own(worker)),
        })
    }

    /// Worker `worker`'s block, which must be free: the engine asks for each
    /// of its workers' blocks once.
    pub fn for_worker(worker: WorkerIndex, shared: SharedHistories) -> Self {
        Self::claim(worker, shared)
            .unwrap_or_else(|| panic!("worker {}'s block is held", worker.get()))
    }

    /// Worker 0's block, its bundle attached to the worker's own single-thread
    /// tables and filled on the calling thread: the bundle a measurement
    /// searches with.
    ///
    /// Panics if the block is held, as [`Self::for_worker`] does.
    pub fn new() -> Self {
        let mut histories = Self::claim_own(WorkerIndex::MAIN)
            .unwrap_or_else(|| panic!("worker 0's block is held"));
        histories.fill_if_pending();
        histories
    }

    /// Write the bundle into the block — every table at the reference
    /// `clear()` init — unless it is there already. The search runs this on
    /// the worker's own thread, so that thread is the block's first writer.
    pub fn fill_if_pending(&mut self) {
        if let Some(shared) = self.pending.take() {
            // SAFETY: this value is the block's one owner, and the bundle's
            // storage is the start of the block, aligned for it; nothing in
            // the block is borrowed while no bundle has been written.
            unsafe { Histories::write_new(self.block().cast(), shared) };
        }
    }

    /// Attach the bundle to a different node's shared tables, leaving the
    /// per-worker tables untouched. The driver calls this on a pool rebuild,
    /// so the coordinator keeps its game-scoped tables.
    pub fn set_shared(&mut self, shared: SharedHistories) {
        match &mut self.pending {
            Some(pending) => *pending = shared,
            None => (**self).set_shared(shared),
        }
    }

    /// The worker whose block this is.
    pub fn worker(&self) -> WorkerIndex {
        self.worker
    }

    /// The block itself.
    pub(crate) fn block(&self) -> *mut WorkerBlock {
        // SAFETY: a `WorkerIndex` is below `WORKER_BLOCKS`, so the block is
        // inside the region.
        unsafe { region().add(self.worker.get()) }
    }

    /// The `(address, byte length)` of the block, for a caller placing it: a
    /// whole number of large pages, naming no other worker's page, holding
    /// every table private to the worker. The node-shared tables are not among
    /// them: they are placed by whoever builds them.
    pub fn backing_region(&self) -> (usize, usize) {
        (self.block().addr(), size_of::<WorkerBlock>())
    }

    /// Whether the bundle has been written into the block.
    pub(crate) fn is_filled(&self) -> bool {
        self.pending.is_none()
    }
}

impl Default for WorkerHistories {
    fn default() -> Self {
        Self::new()
    }
}

impl core::ops::Deref for WorkerHistories {
    type Target = Histories;
    fn deref(&self) -> &Histories {
        debug_assert!(
            self.is_filled(),
            "a worker's histories are read once filled"
        );
        // SAFETY: the bundle has been written at the start of the block this
        // value alone holds, and nothing else borrows it while this value is
        // borrowed.
        unsafe { &*self.block().cast::<Histories>() }
    }
}

impl core::ops::DerefMut for WorkerHistories {
    fn deref_mut(&mut self) -> &mut Histories {
        debug_assert!(
            self.is_filled(),
            "a worker's histories are read once filled"
        );
        // SAFETY: as for `deref`, and the borrow of this value is exclusive.
        unsafe { &mut *self.block().cast::<Histories>() }
    }
}

impl Drop for WorkerHistories {
    fn drop(&mut self) {
        if self.is_filled() {
            // SAFETY: the bundle at the start of the block is valid and this
            // value is its one owner; it is dropped once, here, and the block
            // is free storage again after.
            unsafe { core::ptr::drop_in_place(self.block().cast::<Histories>()) };
        }
        OWNED[self.worker.get()].store(false, Ordering::Release);
    }
}

/// Worker 0's block for the crate's own tests. Under `cargo test` and miri the
/// tests of one process run as its threads, and the engine's constructors
/// ([`WorkerHistories::new`], [`QSearch::new`]) claim the block or panic, so a
/// test that searches takes its turn here: it waits while another test holds
/// the block.
#[cfg(test)]
pub(crate) mod turns {
    use super::*;
    use crate::qsearch::WorkerSearch;
    use yorkie_eval::NetworkParams;

    /// Worker 0's block, its bundle attached to the block's own tables
    /// ([`WorkerHistories::claim_own`]), once no other test holds it.
    ///
    /// Gives up after a minute: a test that holds the block and asks for it
    /// again would wait forever.
    pub(crate) fn take_block_0() -> WorkerHistories {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        loop {
            if let Some(held) = WorkerHistories::claim_own(WorkerIndex::MAIN) {
                return held;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "worker 0's block stayed held for a minute"
            );
            std::thread::yield_now();
        }
    }

    /// What [`WorkerHistories::new`] returns, once no other test holds the
    /// block.
    pub(crate) fn histories() -> WorkerHistories {
        let mut held = take_block_0();
        held.fill_if_pending();
        held
    }

    /// What [`QSearch::new`] returns, once no other test holds the block.
    pub(crate) fn search<N: NetworkParams>(net: N) -> WorkerSearch<N> {
        let mut held = histories();
        held.low_ply.fill(crate::history::LOW_PLY_HISTORY_FILL);
        QSearch::with_histories(net, held)
    }

    /// [`search`] over a network of all-zero parameters, for a test of the
    /// search's tables rather than of what it finds. The network lives for
    /// the rest of the test process.
    pub(crate) fn zero_search() -> WorkerSearch<yorkie_eval::PtrNetwork> {
        static NET: std::sync::OnceLock<yorkie_eval::OwnedNetwork> = std::sync::OnceLock::new();
        search(NET.get_or_init(yorkie_eval::OwnedNetwork::zeroed).network())
    }
}

#[cfg(test)]
mod tests {
    use super::turns::take_block_0;
    use super::*;

    /// Every table of a search starts on its own 64 KiB boundary, and the
    /// tables fit their block without overlap.
    #[test]
    fn every_table_sits_on_its_spacing_without_overlap() {
        use crate::history::TABLE_SPACING;
        let spans = QSearch::<yorkie_eval::PtrNetwork>::table_spans();
        for &(name, offset, _) in &spans {
            assert!(
                offset.is_multiple_of(TABLE_SPACING),
                "{name} at {offset:#x}"
            );
        }
        let mut sorted = spans.to_vec();
        sorted.sort_unstable_by_key(|&(_, offset, _)| offset);
        for pair in sorted.windows(2) {
            assert!(pair[0].1 + pair[0].2 <= pair[1].1, "{pair:?} overlap");
        }
        let (_, last, len) = sorted[sorted.len() - 1];
        assert!(last + len <= SEARCH_BYTES);
        const { assert!(SEARCH_BYTES <= size_of::<WorkerBlock>()) }
    }

    /// The blocks tile the region: each a whole number of large pages, back
    /// to back, `WORKER_BLOCKS` of them.
    #[test]
    fn the_region_is_its_blocks_back_to_back() {
        assert!(size_of::<WorkerBlock>().is_multiple_of(LARGE_PAGE_ALIGN));
        assert_eq!(REGION_BYTES, WORKER_BLOCKS * size_of::<WorkerBlock>());
        assert!(region().addr().is_multiple_of(LARGE_PAGE_ALIGN));
    }

    /// The region is far storage: the linker places it after the
    /// transposition table, which is near, so the region never lies between
    /// the code and the table's start however many blocks it holds.
    #[cfg(not(miri))]
    #[test]
    fn the_region_lies_past_the_end_of_the_transposition_table() {
        let table = std::ptr::from_ref(yorkie_storage::TranspositionTable::shared());
        let table_end = table.addr() + size_of::<yorkie_storage::TranspositionTable>();
        assert!(
            table_end <= region().addr(),
            "the worker region at {:#x} lies before the end of the transposition table at {table_end:#x}",
            region().addr()
        );
    }

    /// A held block is refused to a second claimer, a worker the build has no
    /// block for gets none, and a block given back can be claimed again — at
    /// the same address, disjoint from every other worker's block.
    ///
    /// The block's own tables lie inside it, past its search, each on a
    /// large-page boundary.
    ///
    /// `miri, ignore`: a claim of the block's own tables fills every entry,
    /// which miri walks one at a time.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn a_block_has_one_holder_at_a_time() {
        let mut first = take_block_0();
        first.fill_if_pending();
        assert!(WorkerHistories::claim_own(WorkerIndex::MAIN).is_none());
        assert!(WorkerIndex::new(WORKER_BLOCKS).is_none());
        let (addr, len) = first.backing_region();
        assert!(addr.is_multiple_of(LARGE_PAGE_ALIGN));
        assert_eq!(len, size_of::<WorkerBlock>());
        let (correction, pawn) = own_tables(WorkerIndex::MAIN);
        for table in [correction, pawn] {
            let at = table.as_ptr().addr();
            assert!(at.is_multiple_of(LARGE_PAGE_ALIGN));
            assert!(at >= addr + SEARCH_BYTES && at + size_of_val(table) <= addr + len);
        }
        assert!(
            first
                .shared
                .same_tables(&SharedHistories::build(1, correction, pawn))
        );
        for other in WorkerIndex::helpers() {
            let Some(held) = WorkerHistories::claim_own(other) else {
                continue;
            };
            let (o, olen) = held.backing_region();
            assert!(
                o + olen <= addr || addr + len <= o,
                "blocks 0 and {} overlap",
                other.get()
            );
        }
        drop(first);
        let again = take_block_0();
        assert_eq!(again.backing_region(), (addr, len));
    }
}
