//! The large regions at addresses written in the source: the mapped build.
//!
//! The engine's large regions — the transposition table, the evaluation
//! network's regions, the per-worker region and the per-node region — are in
//! one of two places, chosen when the binary is built by the `YORKIE_REGIONS`
//! environment variable:
//!
//! - **`bss`** (the default, also when the variable is unset or empty): in the
//!   binary's BSS. The linker places them, and code reaches a region through
//!   its symbol, whose address the link fixes: a 32-bit absolute displacement,
//!   or for far storage a 64-bit immediate (see
//!   [`large_page_bss!`](crate::large_page_bss)).
//! - **`mapped`**: each region has an address that is a constant in the
//!   source, and the process maps every region there at start-up, before any
//!   other thread exists and before it writes anything. An access then names
//!   the region by its address as an immediate operand, with no base register
//!   taken from anywhere.
//!
//! One binary is one or the other; nothing chooses between the two while the
//! process runs.
//!
//! # When the addresses are taken
//!
//! A chosen address may already be in use, and then the mapped build cannot
//! run at all. Each region is mapped with `MAP_FIXED_NOREPLACE`, which never
//! replaces a mapping the process already has; if any region is refused, the
//! process writes one line to standard error naming the region and the address
//! and exits with [`REFUSED_STATUS`], having read no input and written no
//! output. The pair of binaries is meant to be started as
//!
//! ```text
//! yorkie-mmap || yorkie-bss
//! ```
//!
//! so that a refused mapping falls through to the BSS build of the same engine.
//!
//! # The addresses
//!
//! An x86-64 instruction can carry a 32-bit absolute displacement with no base
//! register, `[constant + index*scale]`, when the constant is below 2 GiB;
//! above it, the address has to be loaded as a 64-bit immediate first. Only a
//! region's *base* has to be below 2 GiB for the first form: the offset into
//! the region is in a register and may be as large as the region. So the
//! regions whose accesses add a constant or an index to the base are placed
//! with their bases below 2 GiB, and the others above:
//!
//! | region | base | why there |
//! |---|---|---|
//! | evaluation network | [`TABLE_ADDRESS`] minus its size | every parameter is the base plus a constant |
//! | transposition table | [`TABLE_ADDRESS`] | a probe is the base plus the cluster index |
//! | value marks (`verbose3`, default layout) | after the table | indexed like the table, read in diagnostic builds only |
//! | per-worker region | after the storage layer's regions ([`STORAGE_END`]) | a search reaches its block through the block's own address |
//! | per-node region | after the per-worker region | a worker reaches it through the address its tables keep |
//!
//! The network's regions grow down from the table and the others up from it,
//! so the table's size — the `usi_hash` setting, which can be many gibibytes —
//! moves only the regions above it, and the network stays below 2 GiB whatever
//! it is. The lowest address any region may take is [`LOWEST_ADDRESS`]; a
//! build whose network regions would reach below it fails to compile.
//!
//! The addresses are integers in the instructions, not symbols, and the
//! process maps the regions itself. The rest of the binary is linked like the
//! BSS build, as an executable at a fixed address: its image starts at 2 MiB
//! and is small here, the large regions being outside it, and the kernel
//! starts its `brk` heap at a random point within 1 GiB above the image's end.
//! The shared libraries, the stacks and every mapping the kernel places sit
//! near the top of the 47-bit space. So everything from [`LOWEST_ADDRESS`] up
//! to the top of the regions is empty when `main` starts, which is what makes
//! the addresses available at all; a region that finds its range taken anyway
//! is refused as above, and the heap cannot grow into a region once it is
//! mapped, since the kernel never extends `brk` over another mapping.

/// The exit status of a mapped build that could not map one of its regions.
///
/// 75 is `EX_TEMPFAIL` in the BSD `sysexits.h` convention: a failure in which
/// nothing was done, and trying again — here, with the BSS build — may succeed.
/// No other path of the engine exits with it.
pub const REFUSED_STATUS: u8 = 75;

/// Where the transposition table starts in the mapped build: 1.75 GiB, below
/// the 2 GiB a 32-bit displacement reaches, with room under it for the
/// evaluation network's regions.
pub const TABLE_ADDRESS: usize = 0x7000_0000;

/// The lowest address a region may start at in the mapped build: 1.25 GiB.
/// Below it lie the executable's image, from 2 MiB, and the range of 1 GiB
/// above the image's end where the kernel starts the `brk` heap, so it leaves
/// the image up to 254 MiB.
pub const LOWEST_ADDRESS: usize = 0x5000_0000;

/// The first address above the storage layer's regions in the mapped build:
/// the end of the transposition table, and of the value marks where the build
/// has them. The regions of the layers above start here.
pub const STORAGE_END: usize = crate::tt::FIXED_END;

const _: () = assert!(TABLE_ADDRESS < 1 << 31);
const _: () = assert!(TABLE_ADDRESS.is_multiple_of(crate::LARGE_PAGE_ALIGN));
const _: () = assert!(LOWEST_ADDRESS.is_multiple_of(crate::LARGE_PAGE_ALIGN));

/// One region the mapped build maps at start-up.
#[cfg(all(yorkie_regions = "mapped", not(miri)))]
#[derive(Clone, Copy, Debug)]
pub struct FixedRegion {
    /// What the region is, as the refusal names it.
    pub name: &'static [u8],
    /// Where it starts: a large-page boundary.
    pub address: usize,
    /// Its length in bytes: a whole number of large pages.
    pub bytes: usize,
}

/// Map `region` at its address, zero-filled and writable, and hint it for huge
/// pages; or, when the address is taken, write why to standard error and exit
/// with [`REFUSED_STATUS`].
///
/// Called from `main` before anything else, while the process has one thread
/// and has written nothing.
#[cfg(all(yorkie_regions = "mapped", not(miri)))]
pub fn map_or_exit(region: FixedRegion) {
    // SAFETY: `MAP_FIXED_NOREPLACE` never replaces an existing mapping: a
    // range that overlaps one is refused with `EEXIST`, so no memory the
    // process already uses can be changed by this call.
    let mapped = unsafe {
        libc::mmap(
            core::ptr::with_exposed_provenance_mut(region.address),
            region.bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    if mapped == libc::MAP_FAILED {
        let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        refuse(region, errno);
    }
    if mapped.addr() != region.address {
        // A kernel older than `MAP_FIXED_NOREPLACE` takes the address as a
        // hint and maps elsewhere; that mapping is this call's own.
        // SAFETY: the range is the one this call just mapped, and nothing
        // else has seen it.
        unsafe { libc::munmap(mapped, region.bytes) };
        refuse(region, libc::EEXIST);
    }
    // The accessors reach the region through its address alone.
    let _ = mapped.expose_provenance();
    crate::advise_huge_pages(region.address, region.bytes);
}

/// Map the storage layer's regions, as [`map_or_exit`] maps one: the
/// transposition table, and the value marks after it where the build has
/// them.
#[cfg(all(yorkie_regions = "mapped", not(miri)))]
pub fn map_storage_regions_or_exit() {
    map_or_exit(FixedRegion {
        name: b"transposition table",
        address: TABLE_ADDRESS,
        bytes: crate::tt::TABLE_END - TABLE_ADDRESS,
    });
    if STORAGE_END > crate::tt::TABLE_END {
        map_or_exit(FixedRegion {
            name: b"transposition table's value marks",
            address: crate::tt::TABLE_END,
            bytes: STORAGE_END - crate::tt::TABLE_END,
        });
    }
}

/// Write the refusal of `region` to standard error and exit.
#[cfg(all(yorkie_regions = "mapped", not(miri)))]
fn refuse(region: FixedRegion, errno: i32) -> ! {
    use std::io::Write as _;

    let mut line = [0u8; 256];
    let mut at = 0;
    let mut put = |bytes: &[u8]| {
        let n = bytes.len().min(line.len() - at);
        line[at..at + n].copy_from_slice(&bytes[..n]);
        at += n;
    };
    put(b"yorkie: cannot map the ");
    put(region.name);
    put(b" at 0x");
    let mut hex = [0u8; 16];
    for (i, digit) in hex.iter_mut().enumerate() {
        let nibble = (region.address >> ((15 - i) * 4)) & 0xf;
        *digit = b"0123456789abcdef"[nibble];
    }
    put(&hex);
    put(b" (errno ");
    let mut decimal = [0u8; 10];
    let mut value = errno.unsigned_abs();
    let mut start = decimal.len();
    loop {
        start -= 1;
        decimal[start] = b'0' + (value % 10) as u8;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    put(&decimal[start..]);
    put(b")\n");
    let _ = std::io::stderr().write_all(&line[..at]);
    std::process::exit(i32::from(REFUSED_STATUS));
}
