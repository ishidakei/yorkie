//! The start-up step of a build whose large regions are mapped at addresses
//! written in the source (see [`yorkie_storage::fixed`]): every region of
//! every layer, mapped in ascending address order, or the process exits.
//!
//! Compiled only into that build. The binary's `main` runs it first, through
//! [`map_fixed_regions!`](crate::map_fixed_regions), which a BSS build expands
//! to nothing.

use yorkie_storage::fixed::{FixedRegion, map_or_exit, map_storage_regions_or_exit};

/// Map every region at its address, or write which one could not be mapped
/// and exit with [`yorkie_storage::fixed::REFUSED_STATUS`].
///
/// Run while the process has one thread and has read and written nothing.
pub fn map_all_or_exit() {
    map_or_exit(FixedRegion {
        name: b"evaluation network regions",
        address: yorkie_eval::network_file::REGIONS_ADDRESS,
        bytes: yorkie_eval::network_file::REGIONS_BYTES,
    });
    map_storage_regions_or_exit();
    map_or_exit(FixedRegion {
        name: b"per-worker region",
        address: yorkie_search::worker_block::REGION_ADDRESS,
        bytes: yorkie_search::worker_block::REGION_BYTES,
    });
    map_or_exit(FixedRegion {
        name: b"per-node region",
        address: crate::node_block::REGION_ADDRESS,
        bytes: crate::node_block::REGION_BYTES,
    });
}
