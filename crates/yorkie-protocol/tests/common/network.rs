//! The synthetic (all-zero) evaluation file the session tests search with: a
//! header the engine checks, then an all-zero parameter region. Nothing checks
//! the parameters against the header, which is what makes a zero-weight
//! network possible at all: it evaluates every position to the same value.
//!
//! Apart from the rest of the harness so that a test of either protocol can
//! write one.

use std::path::Path;

use yorkie_eval::network_file;

/// The architecture string a clean network file carries — the one the source
/// reader renders into its hash-mismatch warning, and the one this harness's
/// synthetic header claims so no such warning is produced.
const ARCH_STRING: &str = "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm(Friend)[73305->1536x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-15](ClippedReLU[15](AffineTransform[15<-3072](InputSlice[3072(0:3072)]))))){LayerStack=9}";

/// The source network file's version word and hash for a clean file.
const NNUE_VERSION: u32 = 0x7AF3_2F16;
const NNUE_HASH_VALUE: u32 = 0x3C20_3B32;

/// The header of an evaluation file this build accepts: the layout, the source
/// and the target features it was made for, all as compiled in.
fn synthetic_header() -> network_file::Header {
    network_file::Header {
        layout_version: network_file::LAYOUT_VERSION,
        source: network_file::SOURCE,
        target_features: network_file::TARGET_FEATURES.to_string(),
        dims: network_file::NetDims::STANDARD,
        data_bytes: network_file::DATA_BYTES as u64,
        ft_packed: network_file::FT_PACKED,
        net: yorkie_eval::NetHeader {
            version: NNUE_VERSION,
            hash: NNUE_HASH_VALUE,
            arch_id: ARCH_STRING.to_string(),
        },
        warnings: Vec::new(),
    }
}

/// Write an evaluation file with all-zero parameters at `path`.
///
/// The parameter region is a hole rather than a few hundred mebibytes of
/// written zeros: the file system reads a hole back as zeros, which is exactly
/// the network wanted.
pub fn write_synthetic_evaluation_file(path: &Path) {
    use std::io::Write as _;
    let encoded = synthetic_header().encode();
    let mut file = std::fs::File::create(path).expect("create the evaluation file");
    file.write_all(&encoded).expect("write the header");
    file.set_len((network_file::DATA_OFFSET + network_file::DATA_BYTES) as u64)
        .expect("size the parameter region");
}

/// Whether the file at `path` is the synthetic network *this* build accepts:
/// the full parameter region, and a header naming the same layout, source,
/// target features and dimensions [`synthetic_header`] claims.
///
/// A header that cannot be read at all is not a match either, which covers both
/// a file that is not there and one the reader refuses outright.
pub fn staged_file_matches_this_build(path: &Path) -> bool {
    let bytes = (network_file::DATA_OFFSET + network_file::DATA_BYTES) as u64;
    if !std::fs::metadata(path).is_ok_and(|m| m.len() == bytes) {
        return false;
    }
    let want = synthetic_header();
    network_file::read_header(path).is_ok_and(|have| {
        have.layout_version == want.layout_version
            && have.source == want.source
            && have.target_features == want.target_features
            && have.dims == want.dims
    })
}
