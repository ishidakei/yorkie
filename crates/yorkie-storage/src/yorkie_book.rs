//! Yorkie-book reader — the `YKBOOK01` opening book, whose entries may be
//! path-dependent.
//!
//! A `.ybb` keys an entry by the position alone. A yorkie book carries two
//! sections: **shared** entries, keyed by the position alone, and
//! **path-dependent** entries, which apply only when every position in their
//! support list has already occurred in the game. When a position has a
//! shared entry this reader answers with it, and otherwise with the first
//! path-dependent entry whose whole support list has been seen.
//!
//! The file is read whole and validated once, at open: magics, version,
//! checksum, every offset, every entry's extent and the key order. A book that
//! passes is then probed without a bounds or order check of its own — the
//! validation is what makes every slice the probe takes in range.
//!
//! Like the `.ybb` reader, this layer speaks only primitives: a packed position
//! is a raw `[u8; 32]` and a move is its 16-bit fragment. Packing a position and
//! widening a fragment into a legal move both live above.
//!
//! # Layout (version 4)
//!
//! `specs/yorkie-book-format.md` is the full specification;
//! this is its outline. All integers little-endian, offsets from the start of the file: a 40-byte
//! header (magic, version, padding, `n_shared`, `n_pathdep`,
//! `pathdep_index_off`); the shared offset table (`n_shared` × u64), directly
//! after the header, and the shared entries, sorted by key; the path-dependent
//! offset table (`n_pathdep` × u64) at `pathdep_index_off` and its entries,
//! sorted by key with equal keys contiguous; a 40-byte trailer holding the
//! SHA-256 of every byte before it and the ASCII `YKBOOKED`.
//!
//! An entry is its key (a packed position), a `u16` whose low 14 bits are
//! `n_moves` and whose top 2 are the entry's [`YbbStop`], `n_support: u16`,
//! then `n_moves` × `{ move16: u16, weight: u16 }` in descending weight,
//! then `n_support` packed positions — none in the shared section, at least
//! one in the path-dependent one. The weights are parts of 65,536: an entry of
//! two or more moves holds weights from 1 to 65,535 summing to exactly 65,536,
//! and the one move of a single-move entry is written with weight 0, which
//! stands for the whole 65,536.
//!
//! Version 3 is the same layout with the whole `u16` as `n_moves` and no
//! [`YbbStop`]; this reader accepts it as well, each of its entries
//! [`YbbStop::Neither`].
//!
//! # The decided move
//!
//! Which move an entry plays is decided before a game, not while it is
//! played: [`YorkieBook::decide`] draws one move for every entry of two or
//! more moves, and a probe hands back that move as
//! [`YorkieEntry::decided`]. The decisions are kept beside the file's bytes,
//! not in them, so the weights stay as read and the next game decides again
//! from them: each entry's 64-bit index word holds its byte offset in the low
//! 46 bits, its [`YbbStop`] in bits 46 and 47, and its decided move in the top
//! 16. The probe's search reads that word to find the entry, so the move and
//! the stop come with it at no extra memory access. A
//! single-move entry's word holds its one move from open on; a multi-move
//! entry's holds its heaviest move until the first decision.

use std::cmp::Ordering;
#[cfg(not(feature = "verbose2"))]
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering as MemoryOrdering};

/// The header's leading magic.
const MAGIC: &[u8; 8] = b"YKBOOK01";
/// The trailer's closing magic.
const TRAILER_MAGIC: &[u8; 8] = b"YKBOOKED";
/// The format version this reader parses.
const VERSION: u16 = 4;
/// The previous format version, also parsed: an entry's whole `n_moves` field
/// is its count, and no entry stops the `.ybb` book.
const VERSION_3: u16 = 3;
/// Header size in bytes; the shared offset table starts here.
const HEADER_LEN: usize = 40;
/// Trailer size: the SHA-256 digest, then the closing magic.
const TRAILER_LEN: usize = 40;
/// The fixed part of an entry, both sections: the key and the two counts.
const ENTRY_PREFIX_LEN: usize = 36;
/// Where an entry's `n_moves` sits.
const N_MOVES_AT: usize = 32;
/// Where an entry's `n_support` sits.
const N_SUPPORT_AT: usize = 34;
/// One packed position.
const KEY_LEN: usize = 32;
/// One `{ move16, weight }` record.
const MOVE_LEN: usize = 4;
/// The bits of an index word that hold the entry's byte offset; the stop and
/// the decided move sit above them.
const OFFSET_MASK: u64 = (1 << STOP_SHIFT) - 1;
/// Where an index word's [`YbbStop`] starts: two bits, below the decided move.
const STOP_SHIFT: u32 = 46;
/// The bits of an index word that hold its [`YbbStop`].
const STOP_MASK: u64 = 0b11 << STOP_SHIFT;
/// The bits of a version 4 entry's `n_moves` field that hold the count; the
/// two above them are its [`YbbStop`].
const N_MOVES_COUNT_MASK: u16 = (1 << N_MOVES_STOP_SHIFT) - 1;
/// Where a version 4 entry's [`YbbStop`] starts in its `n_moves` field.
const N_MOVES_STOP_SHIFT: u32 = 14;
/// Where an index word's decided move starts.
const DECIDED_SHIFT: u32 = 48;
/// What the weights of one entry sum to: 2^16, so a uniform 16-bit value
/// picks a move with no division and no rejection.
pub const WEIGHT_TOTAL: u32 = 1 << 16;

/// Why a yorkie book was refused at open.
#[derive(Debug)]
pub enum YorkieBookError {
    /// The file could not be read.
    Io(std::io::Error),
    /// The file is shorter than a header and a trailer.
    Truncated,
    /// The leading 8 bytes are not `YKBOOK01`.
    BadMagic,
    /// The closing 8 bytes are not `YKBOOKED`.
    BadTrailerMagic,
    /// A format version this reader does not parse.
    UnsupportedVersion(u16),
    /// The trailer's digest is not the SHA-256 of the bytes before it.
    ChecksumMismatch,
    /// An offset table, or an entry it points at, runs outside the body.
    OffsetOutOfRange,
    /// An entry's own counts or weights break the format: no moves, a
    /// single move whose weight is not 0, a weight of 0 among two or more
    /// moves, weights that do not sum to 65,536, a support list in the shared
    /// section or none in the path-dependent one, a stop value of 3.
    MalformedEntry,
    /// The shared keys are not strictly increasing, or the path-dependent keys
    /// decrease.
    KeysOutOfOrder,
}

impl YorkieBookError {
    /// Append this failure's message to `push`, one fragment at a time — the
    /// same shape as the `.ybb` reader's, for the same reason: the buffer the
    /// notice goes into belongs to the layer above.
    pub fn write_message(&self, mut push: impl FnMut(&[u8])) {
        match self {
            Self::Io(e) => {
                push(b"i/o error: errno ");
                match e.raw_os_error() {
                    Some(errno) => push_decimal(&mut push, errno.unsigned_abs().into()),
                    None => push(b"unknown"),
                }
            }
            Self::Truncated => push(b"file shorter than a header and a trailer"),
            Self::BadMagic => push(b"bad magic (not a YKBOOK01 file)"),
            Self::BadTrailerMagic => push(b"bad trailer magic (not YKBOOKED)"),
            Self::UnsupportedVersion(v) => {
                push(b"unsupported version ");
                push_decimal(&mut push, u64::from(*v));
                push(b" (this reader parses versions 3 and 4)");
            }
            Self::ChecksumMismatch => push(b"SHA-256 mismatch"),
            Self::OffsetOutOfRange => push(b"an offset points outside the file"),
            Self::MalformedEntry => {
                push(b"an entry's move or support counts, its weights or its stop value are malformed");
            }
            Self::KeysOutOfOrder => push(b"keys out of order"),
        }
    }
}

impl From<std::io::Error> for YorkieBookError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Push `value`'s decimal digits.
fn push_decimal(push: &mut impl FnMut(&[u8]), value: u64) {
    let mut bytes = [0u8; 20];
    let mut start = bytes.len();
    let mut v = value;
    loop {
        start -= 1;
        bytes[start] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    push(&bytes[start..]);
}

/// Which side, once the game leaves the yorkie book from an entry, stops
/// consulting the `.ybb` book for the rest of the game: the top 2 bits of a
/// version 4 entry's `n_moves` field, 0 to 2 (3 is refused at open).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YbbStop {
    /// 0: neither side stops.
    Neither,
    /// 1: the side to move in the entry's position stops.
    SideToMove,
    /// 2: the side not to move in the entry's position stops.
    SideNotToMove,
}

impl YbbStop {
    /// The stop a value of 0 to 2 names; 3, which validation refuses, is
    /// never passed.
    fn from_bits(bits: u64) -> Self {
        debug_assert!(bits < 3);
        match bits {
            0 => Self::Neither,
            1 => Self::SideToMove,
            _ => Self::SideNotToMove,
        }
    }
}

/// An entry the probe found applicable.
#[derive(Debug, Clone, Copy)]
pub struct YorkieEntry<'a> {
    /// Whether the entry came from the path-dependent section.
    pub path_dependent: bool,
    /// Which side stops consulting the `.ybb` book for the rest of the game
    /// once the game leaves the yorkie book from this entry.
    pub ybb_stop: YbbStop,
    /// The move fragment this entry plays: the move the last
    /// [`YorkieBook::decide`] drew for it, or its only move.
    pub decided: u16,
    /// The move records, `n_moves` × 4 bytes: what the hit's info lines and
    /// principal variation list, which only a build printing them reads.
    #[cfg(feature = "verbose2")]
    moves: &'a [u8],
    #[cfg(not(feature = "verbose2"))]
    book: PhantomData<&'a YorkieBook>,
}

#[cfg(feature = "verbose2")]
impl YorkieEntry<'_> {
    /// The move set's 16-bit move fragments (YaneuraOu `Move16`), in the
    /// file's order (descending weight).
    pub fn moves(&self) -> impl ExactSizeIterator<Item = u16> + '_ {
        self.moves
            .as_chunks::<MOVE_LEN>()
            .0
            .iter()
            .map(|m| u16_at(m, 0))
    }
}

/// An opened, validated yorkie book.
pub struct YorkieBook {
    data: Vec<u8>,
    n_shared: usize,
    n_pathdep: usize,
    pathdep_index_off: usize,
    /// One word per entry, the shared entries first and the path-dependent
    /// ones after them, each section in its file order: the entry's byte
    /// offset in the low 46 bits, its [`YbbStop`] (0 to 2) in bits 46 and 47,
    /// and the move it plays in the top 16. The probe reads this in place of
    /// the file's offset tables.
    ///
    /// Atomic so that a book shared with a searching thread is decided anew
    /// in place: [`Self::decide`] writes it while no search runs, and the
    /// search reading it is started afterwards, so a relaxed load sees every
    /// store. A relaxed `u64` load and store are a plain move.
    index: Vec<AtomicU64>,
}

impl YorkieBook {
    /// Read the file at `path` whole and validate it.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, YorkieBookError> {
        Self::from_bytes(std::fs::read(path)?)
    }

    /// Validate an already-loaded byte image.
    ///
    /// The image is kept with every version 4 entry's stop bits cleared from
    /// its `n_moves` field once they are in the index, so every later read of
    /// that field is the count alone, whichever version the file is.
    pub fn from_bytes(data: Vec<u8>) -> Result<Self, YorkieBookError> {
        if data.len() < HEADER_LEN + TRAILER_LEN {
            return Err(YorkieBookError::Truncated);
        }
        if &data[..8] != MAGIC {
            return Err(YorkieBookError::BadMagic);
        }
        let body_end = data.len() - TRAILER_LEN;
        if &data[data.len() - 8..] != TRAILER_MAGIC {
            return Err(YorkieBookError::BadTrailerMagic);
        }
        let version = u16_at(&data, 8);
        let stop_bits = match version {
            VERSION => true,
            VERSION_3 => false,
            _ => return Err(YorkieBookError::UnsupportedVersion(version)),
        };
        if sha256(&data[..body_end])[..] != data[body_end..body_end + 32] {
            return Err(YorkieBookError::ChecksumMismatch);
        }

        let n_shared = u64_at(&data, 16);
        let n_pathdep = u64_at(&data, 24);
        let pathdep_index_off = u64_at(&data, 32);
        let n_shared = index_table(n_shared, HEADER_LEN as u64, body_end)?;
        let n_pathdep = index_table(n_pathdep, pathdep_index_off, body_end)?;

        let mut book = YorkieBook {
            data,
            n_shared,
            n_pathdep,
            pathdep_index_off: pathdep_index_off as usize,
            index: Vec::with_capacity(n_shared + n_pathdep),
        };
        book.validate_section(false, body_end, stop_bits)?;
        book.validate_section(true, body_end, stop_bits)?;
        Ok(book)
    }

    /// Decide the move of every entry of two or more moves: for each, in
    /// the shared section's order and then the path-dependent section's, one
    /// value of `draw` (uniform over the 16-bit range) picks the move under
    /// whose running sum of weights it falls. A single-move entry takes no
    /// draw. Called while no search reads the book.
    pub fn decide(&self, mut draw: impl FnMut() -> u16) {
        for slot in 0..self.index.len() {
            let word = self.index[slot].load(MemoryOrdering::Relaxed);
            let off = (word & OFFSET_MASK) as usize;
            let n_moves = usize::from(u16_at(&self.data, off + N_MOVES_AT));
            if n_moves < 2 {
                continue;
            }
            let moves_off = off + ENTRY_PREFIX_LEN;
            let decided = pick(
                self.data[moves_off..moves_off + n_moves * MOVE_LEN]
                    .as_chunks::<MOVE_LEN>()
                    .0,
                draw(),
            );
            self.index[slot].store(
                index_word(off, decided) | word & STOP_MASK,
                MemoryOrdering::Relaxed,
            );
        }
    }

    /// Number of shared entries.
    pub fn shared_count(&self) -> usize {
        self.n_shared
    }

    /// Number of path-dependent entries.
    pub fn path_dependent_count(&self) -> usize {
        self.n_pathdep
    }

    /// The entry that applies to `key`, given which positions the game has
    /// already seen: the shared entry if there is one, otherwise the first
    /// path-dependent entry for `key` whose whole support list `seen` accepts.
    pub fn probe(
        &self,
        key: &[u8; 32],
        seen: impl Fn(&[u8; 32]) -> bool,
    ) -> Option<YorkieEntry<'_>> {
        if let Some(i) = self.lower_bound(false, key)
            && self.key(false, i) == key
        {
            return Some(self.entry(false, i));
        }
        let first = self.lower_bound(true, key)?;
        (first..self.n_pathdep)
            .take_while(|&i| self.key(true, i) == key)
            .find(|&i| self.support(i).all(&seen))
            .map(|i| self.entry(true, i))
    }

    /// The first index in a section whose key is not below `key`, or `None`
    /// when every key is.
    fn lower_bound(&self, pathdep: bool, key: &[u8; 32]) -> Option<usize> {
        let n = self.count(pathdep);
        let (mut lo, mut hi) = (0, n);
        while lo < hi {
            let mid = usize::midpoint(lo, hi);
            if self.key(pathdep, mid) < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        (lo < n).then_some(lo)
    }

    fn count(&self, pathdep: bool) -> usize {
        if pathdep {
            self.n_pathdep
        } else {
            self.n_shared
        }
    }

    /// Byte offset of entry `i` of a section, as the file's offset table
    /// gives it: what validation checks and the index is built from.
    fn file_entry_off(&self, pathdep: bool, i: usize) -> usize {
        let table = if pathdep {
            self.pathdep_index_off
        } else {
            HEADER_LEN
        };
        u64_at(&self.data, table + i * 8) as usize
    }

    /// The index word of entry `i` of a section.
    fn word(&self, pathdep: bool, i: usize) -> u64 {
        let slot = if pathdep { self.n_shared + i } else { i };
        self.index[slot].load(MemoryOrdering::Relaxed)
    }

    /// Byte offset of entry `i` of a section.
    fn entry_off(&self, pathdep: bool, i: usize) -> usize {
        (self.word(pathdep, i) & OFFSET_MASK) as usize
    }

    fn key(&self, pathdep: bool, i: usize) -> &[u8; 32] {
        let off = self.entry_off(pathdep, i);
        self.data[off..off + KEY_LEN]
            .first_chunk()
            .expect("32 bytes")
    }

    fn entry(&self, pathdep: bool, i: usize) -> YorkieEntry<'_> {
        let word = self.word(pathdep, i);
        YorkieEntry {
            path_dependent: pathdep,
            ybb_stop: YbbStop::from_bits((word & STOP_MASK) >> STOP_SHIFT),
            decided: (word >> DECIDED_SHIFT) as u16,
            #[cfg(feature = "verbose2")]
            moves: self.move_records((word & OFFSET_MASK) as usize),
            #[cfg(not(feature = "verbose2"))]
            book: PhantomData,
        }
    }

    /// The move records of the entry at byte offset `off`.
    #[cfg(feature = "verbose2")]
    fn move_records(&self, off: usize) -> &[u8] {
        let n_moves = usize::from(u16_at(&self.data, off + N_MOVES_AT));
        let moves_off = off + ENTRY_PREFIX_LEN;
        &self.data[moves_off..moves_off + n_moves * MOVE_LEN]
    }

    /// The support list of path-dependent entry `i`.
    fn support(&self, i: usize) -> impl Iterator<Item = &[u8; 32]> {
        let off = self.entry_off(true, i);
        let n_moves = usize::from(u16_at(&self.data, off + N_MOVES_AT));
        let n_support = usize::from(u16_at(&self.data, off + N_SUPPORT_AT));
        let start = off + ENTRY_PREFIX_LEN + n_moves * MOVE_LEN;
        self.data[start..start + n_support * KEY_LEN]
            .as_chunks::<KEY_LEN>()
            .0
            .iter()
    }

    /// Check every entry of a section lies inside the body, carries a
    /// well-formed move set, support count and stop value, and follows its
    /// predecessor in key order; then append its index word, holding its
    /// heaviest move, and clear its stop bits from the image. `stop_bits`
    /// says the top 2 bits of `n_moves` are the stop (version 4) rather than
    /// part of the count (version 3).
    fn validate_section(
        &mut self,
        pathdep: bool,
        body_end: usize,
        stop_bits: bool,
    ) -> Result<(), YorkieBookError> {
        // The offset of the previous entry, whose key leads it. An entry lies
        // past the header, so its offset is never zero.
        let mut previous: Option<NonZeroUsize> = None;
        for i in 0..self.count(pathdep) {
            let off = self.file_entry_off(pathdep, i);
            let header_end = off
                .checked_add(ENTRY_PREFIX_LEN)
                .filter(|&end| off >= HEADER_LEN && end <= body_end)
                .ok_or(YorkieBookError::OffsetOutOfRange)?;
            let mut n_moves = u16_at(&self.data, off + N_MOVES_AT);
            let mut stop = 0;
            if stop_bits {
                stop = n_moves >> N_MOVES_STOP_SHIFT;
                n_moves &= N_MOVES_COUNT_MASK;
            }
            if stop == 3 {
                return Err(YorkieBookError::MalformedEntry);
            }
            let n_moves_field = n_moves;
            let n_moves = usize::from(n_moves);
            let n_support = usize::from(u16_at(&self.data, off + N_SUPPORT_AT));
            let end = header_end + n_moves * MOVE_LEN + n_support * KEY_LEN;
            if end > body_end {
                return Err(YorkieBookError::OffsetOutOfRange);
            }
            if n_moves == 0 || (n_support == 0) == pathdep {
                return Err(YorkieBookError::MalformedEntry);
            }
            if !weights_well_formed(
                self.data[header_end..header_end + n_moves * MOVE_LEN]
                    .as_chunks::<MOVE_LEN>()
                    .0,
            ) {
                return Err(YorkieBookError::MalformedEntry);
            }

            if let Some(prev) = previous {
                let prev = prev.get();
                let in_order =
                    match self.data[prev..prev + KEY_LEN].cmp(&self.data[off..off + KEY_LEN]) {
                        Ordering::Less => true,
                        Ordering::Equal => pathdep,
                        Ordering::Greater => false,
                    };
                if !in_order {
                    return Err(YorkieBookError::KeysOutOfOrder);
                }
            }
            previous = NonZeroUsize::new(off);

            // Validated, the offset lies inside the image, far below 2^46, and
            // the entry holds at least one move, the heaviest first.
            let first = u16_at(&self.data, header_end);
            self.index.push(AtomicU64::new(
                index_word(off, first) | u64::from(stop) << STOP_SHIFT,
            ));
            self.data[off + N_MOVES_AT..off + N_MOVES_AT + 2]
                .copy_from_slice(&n_moves_field.to_le_bytes());
        }
        Ok(())
    }
}

/// Check an offset table of `count` u64s at `off` lies inside the body, and
/// return its length as a `usize`.
fn index_table(count: u64, off: u64, body_end: usize) -> Result<usize, YorkieBookError> {
    let end = count
        .checked_mul(8)
        .and_then(|bytes| bytes.checked_add(off))
        .ok_or(YorkieBookError::OffsetOutOfRange)?;
    if off < HEADER_LEN as u64 || end > body_end as u64 {
        return Err(YorkieBookError::OffsetOutOfRange);
    }
    Ok(count as usize)
}

/// An index word with no stop: `off` (below 2^46) in the low bits, `decided`
/// in the top 16.
fn index_word(off: usize, decided: u16) -> u64 {
    debug_assert!(off as u64 <= OFFSET_MASK);
    off as u64 | u64::from(decided) << DECIDED_SHIFT
}

/// The move of `moves` (two or more records whose weights sum to
/// [`WEIGHT_TOTAL`]) that a uniform 16-bit `draw` falls under: the first whose
/// running sum of weights exceeds it. The weights sum to exactly 2^16, so
/// every draw lands under one move with no division and no rejection.
fn pick(moves: &[[u8; MOVE_LEN]], draw: u16) -> u16 {
    let draw = u32::from(draw);
    let mut acc = 0u32;
    let mut chosen = 0;
    for m in moves {
        chosen = u16_at(m, 0);
        acc += u32::from(u16_at(m, 2));
        if draw < acc {
            break;
        }
    }
    chosen
}

/// Whether an entry's move records carry weights the format allows: a single
/// move weighted 0, or two or more moves each weighted at least 1 and summing
/// to [`WEIGHT_TOTAL`].
fn weights_well_formed(moves: &[[u8; MOVE_LEN]]) -> bool {
    match moves {
        [] => false,
        [only] => u16_at(only, 2) == 0,
        _ => {
            let mut total = 0u32;
            for m in moves {
                let w = u16_at(m, 2);
                if w == 0 {
                    return false;
                }
                total += u32::from(w);
            }
            total == WEIGHT_TOTAL
        }
    }
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(*b[at..at + 2].first_chunk().expect("2 bytes"))
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(*b[at..at + 8].first_chunk().expect("8 bytes"))
}

/// SHA-256 (FIPS 180-4) of `bytes`, as the trailer stores it.
pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let compress = |h: &mut [u32; 8], block: &[u8; 64]| {
        let mut w = [0u32; 64];
        for (t, word) in block.as_chunks::<4>().0.iter().enumerate() {
            w[t] = u32::from_be_bytes(*word);
        }
        for t in 16..64 {
            let s0 = w[t - 15].rotate_right(7) ^ w[t - 15].rotate_right(18) ^ (w[t - 15] >> 3);
            let s1 = w[t - 2].rotate_right(17) ^ w[t - 2].rotate_right(19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16]
                .wrapping_add(s0)
                .wrapping_add(w[t - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for t in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[t])
                .wrapping_add(w[t]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(v);
        }
    };

    let (blocks, rest) = bytes.as_chunks::<64>();
    for block in blocks {
        compress(&mut h, block);
    }
    let mut tail = [0u8; 128];
    tail[..rest.len()].copy_from_slice(rest);
    tail[rest.len()] = 0x80;
    let tail_len = if rest.len() < 56 { 64 } else { 128 };
    let bit_len = (bytes.len() as u64).wrapping_mul(8);
    tail[tail_len - 8..tail_len].copy_from_slice(&bit_len.to_be_bytes());
    for block in tail[..tail_len].as_chunks::<64>().0 {
        compress(&mut h, block);
    }

    let mut out = [0u8; 32];
    for (chunk, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(h) {
        *chunk = word.to_be_bytes();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn sha256_matches_the_standard_vectors() {
        assert_eq!(
            hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    /// `(key, moves as (move16, weight), support)`.
    type RawEntry = ([u8; 32], Vec<(u16, u16)>, Vec<[u8; 32]>);

    /// A minimal well-formed image: entries are written in the order given.
    fn build(shared: &[RawEntry], pathdep: &[RawEntry]) -> Vec<u8> {
        let mut out = vec![0u8; HEADER_LEN];
        out[..8].copy_from_slice(MAGIC);
        out[8..10].copy_from_slice(&VERSION.to_le_bytes());
        out[16..24].copy_from_slice(&(shared.len() as u64).to_le_bytes());
        out[24..32].copy_from_slice(&(pathdep.len() as u64).to_le_bytes());
        for (is_pathdep, entries) in [(false, shared), (true, pathdep)] {
            let table = out.len();
            if is_pathdep {
                out[32..40].copy_from_slice(&(table as u64).to_le_bytes());
            }
            out.resize(table + entries.len() * 8, 0);
            for (i, (key, moves, support)) in entries.iter().enumerate() {
                let off = out.len() as u64;
                out[table + i * 8..table + i * 8 + 8].copy_from_slice(&off.to_le_bytes());
                out.extend_from_slice(key);
                out.extend_from_slice(&(moves.len() as u16).to_le_bytes());
                out.extend_from_slice(&(support.len() as u16).to_le_bytes());
                for (m, w) in moves {
                    out.extend_from_slice(&m.to_le_bytes());
                    out.extend_from_slice(&w.to_le_bytes());
                }
                for s in support {
                    out.extend_from_slice(s);
                }
            }
        }
        seal(out)
    }

    fn seal(mut body: Vec<u8>) -> Vec<u8> {
        let digest = sha256(&body);
        body.extend_from_slice(&digest);
        body.extend_from_slice(TRAILER_MAGIC);
        body
    }

    fn key(first: u8) -> [u8; 32] {
        let mut k = [0u8; 32];
        k[0] = first;
        k
    }

    fn sample() -> Vec<u8> {
        build(
            &[
                (key(1), vec![(0x11, 0)], vec![]),
                (key(3), vec![(0x31, 45_875), (0x32, 19_661)], vec![]),
            ],
            &[
                (key(5), vec![(0x51, 0)], vec![key(8), key(9)]),
                (key(5), vec![(0x52, 0)], vec![key(8)]),
            ],
        )
    }

    #[test]
    fn shared_and_path_dependent_entries_probe_as_specified() {
        let book = YorkieBook::from_bytes(sample()).expect("valid");
        assert_eq!(book.shared_count(), 2);
        assert_eq!(book.path_dependent_count(), 2);

        let hit = book.probe(&key(3), |_| false).expect("shared hit");
        assert!(!hit.path_dependent);
        assert_eq!(hit.decided, 0x31, "the heaviest move, undecided");
        assert_eq!(
            records(&book, false, 1),
            vec![(0x31, 45_875), (0x32, 19_661)]
        );
        #[cfg(feature = "verbose2")]
        assert_eq!(hit.moves().collect::<Vec<_>>(), vec![0x31, 0x32]);
        assert!(book.probe(&key(2), |_| true).is_none());
        assert!(book.probe(&key(9), |_| true).is_none());

        // Both supports seen: the first entry in file order wins.
        let both = book.probe(&key(5), |_| true).expect("hit");
        assert!(both.path_dependent);
        assert_eq!(both.decided, 0x51);
        // Only key 8 seen: the first entry fails, the second applies.
        let one = book.probe(&key(5), |k| *k == key(8)).expect("hit");
        assert_eq!(one.decided, 0x52);
        // Nothing seen: no entry applies.
        assert!(book.probe(&key(5), |_| false).is_none());
    }

    fn reject(bytes: Vec<u8>) -> YorkieBookError {
        match YorkieBook::from_bytes(bytes) {
            Ok(_) => panic!("accepted a malformed book"),
            Err(e) => e,
        }
    }

    /// Re-seal `bytes` after editing the body, so only the edit is wrong.
    fn reseal(mut bytes: Vec<u8>) -> Vec<u8> {
        bytes.truncate(bytes.len() - TRAILER_LEN);
        seal(bytes)
    }

    #[test]
    fn every_structural_fault_is_refused() {
        let mut b = sample();
        b[0] = b'X';
        assert!(matches!(reject(b), YorkieBookError::BadMagic));

        let mut b = sample();
        let n = b.len();
        b[n - 1] = b'X';
        assert!(matches!(reject(b), YorkieBookError::BadTrailerMagic));

        for version in [1u8, 2, 5] {
            let mut b = sample();
            b[8] = version;
            assert!(matches!(
                reject(reseal(b)),
                YorkieBookError::UnsupportedVersion(v) if v == u16::from(version)
            ));
        }

        let mut b = sample();
        b[HEADER_LEN + 40] ^= 1;
        assert!(matches!(reject(b), YorkieBookError::ChecksumMismatch));

        // A shared offset table claiming far more entries than the file holds.
        let mut b = sample();
        b[16] = 200;
        assert!(matches!(
            reject(reseal(b)),
            YorkieBookError::OffsetOutOfRange
        ));

        // A path-dependent offset table starting at the trailer.
        let mut b = sample();
        let at_trailer = (b.len() - TRAILER_LEN) as u64;
        b[32..40].copy_from_slice(&at_trailer.to_le_bytes());
        assert!(matches!(
            reject(reseal(b)),
            YorkieBookError::OffsetOutOfRange
        ));

        // An entry offset pointing into the trailer.
        let mut b = sample();
        let table = HEADER_LEN;
        let past = (b.len() - TRAILER_LEN - 10) as u64;
        b[table..table + 8].copy_from_slice(&past.to_le_bytes());
        assert!(matches!(
            reject(reseal(b)),
            YorkieBookError::OffsetOutOfRange
        ));

        assert!(matches!(reject(vec![0u8; 79]), YorkieBookError::Truncated));

        let swapped = build(
            &[
                (key(3), vec![(0x31, 0)], vec![]),
                (key(1), vec![(0x11, 0)], vec![]),
            ],
            &[],
        );
        assert!(matches!(reject(swapped), YorkieBookError::KeysOutOfOrder));
        let duplicate = build(
            &[
                (key(1), vec![(0x11, 0)], vec![]),
                (key(1), vec![(0x12, 0)], vec![]),
            ],
            &[],
        );
        assert!(matches!(reject(duplicate), YorkieBookError::KeysOutOfOrder));
        let pathdep_down = build(
            &[],
            &[
                (key(5), vec![(0x51, 0)], vec![key(1)]),
                (key(4), vec![(0x41, 0)], vec![key(1)]),
            ],
        );
        assert!(matches!(
            reject(pathdep_down),
            YorkieBookError::KeysOutOfOrder
        ));

        let unsupported = build(&[], &[(key(1), vec![(0x11, 0)], vec![])]);
        assert!(matches!(
            reject(unsupported),
            YorkieBookError::MalformedEntry
        ));
    }

    /// Entry `i` of a section's `{ move16, stored weight }` records.
    fn records(book: &YorkieBook, pathdep: bool, i: usize) -> Vec<(u16, u16)> {
        let off = book.entry_off(pathdep, i);
        let n_moves = usize::from(u16_at(&book.data, off + N_MOVES_AT));
        let moves_off = off + ENTRY_PREFIX_LEN;
        book.data[moves_off..moves_off + n_moves * MOVE_LEN]
            .as_chunks::<MOVE_LEN>()
            .0
            .iter()
            .map(|m| (u16_at(m, 0), u16_at(m, 2)))
            .collect()
    }

    /// A single-move entry, its weight stored as 0, plays its one move with
    /// no decision taken.
    #[test]
    fn a_single_move_entry_is_weighted_0_and_plays_its_move() {
        let book = YorkieBook::from_bytes(build(&[(key(1), vec![(0x11, 0)], vec![])], &[]))
            .expect("valid");
        let hit = book.probe(&key(1), |_| false).expect("hit");
        assert_eq!(records(&book, false, 0), vec![(0x11, 0)]);
        assert_eq!(hit.decided, 0x11);
        book.decide(|| panic!("a single-move entry takes no draw"));
        assert_eq!(book.probe(&key(1), |_| false).expect("hit").decided, 0x11);
    }

    /// The move each entry holds, the shared section's first.
    fn decided(book: &YorkieBook) -> Vec<u16> {
        book.index
            .iter()
            .map(|slot| (slot.load(MemoryOrdering::Relaxed) >> DECIDED_SHIFT) as u16)
            .collect()
    }

    /// A book whose position `key(3)` has a shared entry and a path-dependent
    /// one, each of two moves, beside single-move entries in both sections
    /// and a three-move path-dependent entry of another position.
    fn decidable() -> YorkieBook {
        YorkieBook::from_bytes(build(
            &[
                (key(1), vec![(0x11, 0)], vec![]),
                (key(3), vec![(0x31, 49_152), (0x32, 16_384)], vec![]),
            ],
            &[
                (key(3), vec![(0x33, 32_768), (0x34, 32_768)], vec![key(1)]),
                (key(5), vec![(0x51, 0)], vec![key(1)]),
                (
                    key(6),
                    vec![(0x61, 40_000), (0x62, 20_000), (0x63, 5_536)],
                    vec![key(1)],
                ),
            ],
        ))
        .expect("valid")
    }

    #[test]
    fn an_entry_holds_its_heaviest_move_until_decided() {
        assert_eq!(decided(&decidable()), vec![0x11, 0x31, 0x33, 0x51, 0x61]);
    }

    /// The same moves a per-probe draw would pick for the same 16-bit values,
    /// taken one per multi-move entry in section order: a value falls under
    /// the first move whose running sum of weights exceeds it.
    #[test]
    fn deciding_takes_one_draw_per_multi_move_entry_in_entry_order() {
        let book = decidable();
        for (draws, expected) in [
            ([0, 0, 0], [0x31, 0x33, 0x61]),
            ([49_151, 32_767, 39_999], [0x31, 0x33, 0x61]),
            ([49_152, 32_768, 40_000], [0x32, 0x34, 0x62]),
            ([65_535, 65_535, 59_999], [0x32, 0x34, 0x62]),
            ([65_535, 0, 60_000], [0x32, 0x33, 0x63]),
            ([0, 65_535, 65_535], [0x31, 0x34, 0x63]),
        ] {
            let mut next = draws.into_iter();
            book.decide(|| next.next().expect("one draw per multi-move entry"));
            assert!(next.next().is_none(), "every draw taken: {draws:?}");
            let [shared, pathdep, three] = expected;
            assert_eq!(
                decided(&book),
                vec![0x11, shared, pathdep, 0x51, three],
                "draws {draws:?}"
            );
        }
    }

    /// The shared and the path-dependent entry of one position each take a
    /// draw of their own, and a probe hands back the one that applies with
    /// its own decision.
    #[test]
    fn the_entries_of_one_position_are_decided_independently() {
        let book = decidable();
        let mut next = [65_535u16, 0, 0].into_iter();
        book.decide(|| next.next().expect("draw"));
        assert_eq!(decided(&book)[1..3], [0x32, 0x33]);
        let mut next = [0u16, 65_535, 0].into_iter();
        book.decide(|| next.next().expect("draw"));
        assert_eq!(decided(&book)[1..3], [0x31, 0x34]);

        let hit = book.probe(&key(3), |_| true).expect("shared hit");
        assert!(!hit.path_dependent);
        assert_eq!(hit.decided, 0x31);
        let hit = book.probe(&key(6), |_| true).expect("path-dependent hit");
        assert!(hit.path_dependent);
        assert_eq!(hit.decided, 0x61);
        let hit = book.probe(&key(5), |_| true).expect("single-move hit");
        assert_eq!(hit.decided, 0x51);
    }

    #[test]
    fn weights_that_break_the_version_3_rules_are_refused() {
        let malformed: [(&str, Vec<(u16, u16)>); 6] = [
            ("one move weighted 65,535", vec![(0x11, 65_535)]),
            ("one move weighted 1", vec![(0x11, 1)]),
            ("a 0 among two moves", vec![(0x11, 0), (0x12, 0)]),
            (
                "a 0 beside the rest",
                vec![(0x11, 65_535), (0x12, 1), (0x13, 0)],
            ),
            (
                "two moves summing to 65,535",
                vec![(0x11, 40_000), (0x12, 25_535)],
            ),
            (
                "two moves summing to 65,537",
                vec![(0x11, 40_000), (0x12, 25_537)],
            ),
        ];
        for (what, moves) in malformed {
            for pathdep in [false, true] {
                let image = if pathdep {
                    build(&[], &[(key(1), moves.clone(), vec![key(2)])])
                } else {
                    build(&[(key(1), moves.clone(), vec![])], &[])
                };
                assert!(
                    matches!(reject(image), YorkieBookError::MalformedEntry),
                    "{what} (path-dependent: {pathdep})"
                );
            }
        }
        let exact = build(&[(key(1), vec![(0x11, 65_535), (0x12, 1)], vec![])], &[]);
        assert!(YorkieBook::from_bytes(exact).is_ok());
    }

    #[test]
    fn a_version_2_image_is_refused_as_an_unsupported_version() {
        // A well-formed version 2 image: the same layout, weights in parts of
        // 10,000.
        let mut b = build(
            &[(key(1), vec![(0x11, 7_000), (0x12, 3_000)], vec![])],
            &[(key(5), vec![(0x51, 10_000)], vec![key(8)])],
        );
        b[8..10].copy_from_slice(&2u16.to_le_bytes());
        let err = reject(reseal(b));
        assert!(matches!(err, YorkieBookError::UnsupportedVersion(2)));
        let mut message = Vec::new();
        err.write_message(|part| message.extend_from_slice(part));
        assert_eq!(
            message,
            b"unsupported version 2 (this reader parses versions 3 and 4)"
        );
    }

    /// `image` relabelled as `version` and resealed.
    fn with_version(mut image: Vec<u8>, version: u16) -> Vec<u8> {
        image[8..10].copy_from_slice(&version.to_le_bytes());
        reseal(image)
    }

    /// `image` with `stop` written into the top 2 bits of the `n_moves`
    /// field of entry `i` of a section, resealed.
    fn with_stop(mut image: Vec<u8>, pathdep: bool, i: usize, stop: u16) -> Vec<u8> {
        let table = if pathdep {
            u64_at(&image, 32) as usize
        } else {
            HEADER_LEN
        };
        let at = u64_at(&image, table + i * 8) as usize + N_MOVES_AT;
        let field = u16_at(&image, at) | stop << N_MOVES_STOP_SHIFT;
        image[at..at + 2].copy_from_slice(&field.to_le_bytes());
        reseal(image)
    }

    /// What a book answers for `sample()`'s keys under every `seen`, and the
    /// moves it decides for a fixed draw sequence.
    fn behaviour(book: &YorkieBook) -> Vec<Option<(bool, u16, YbbStop)>> {
        let mut out = Vec::new();
        let seens: [fn(&[u8; 32]) -> bool; 3] = [|_| false, |_| true, |k| *k == key(8)];
        for k in 0..10 {
            for seen in seens {
                out.push(
                    book.probe(&key(k), seen)
                        .map(|e| (e.path_dependent, e.decided, e.ybb_stop)),
                );
            }
        }
        let mut draws = [50_000u16, 1, 2].into_iter();
        book.decide(|| draws.next().unwrap_or(0));
        out.push(
            book.probe(&key(3), |_| false)
                .map(|e| (false, e.decided, e.ybb_stop)),
        );
        out
    }

    #[test]
    fn a_version_3_image_reads_as_a_version_4_one_whose_stops_are_all_0() {
        let v4 = sample();
        let v3 = with_version(sample(), VERSION_3);
        let v4 = YorkieBook::from_bytes(v4).expect("valid version 4");
        let v3 = YorkieBook::from_bytes(v3).expect("valid version 3");
        let expected = behaviour(&v4);
        assert_eq!(behaviour(&v3), expected);
        assert!(expected.iter().flatten().all(|e| e.2 == YbbStop::Neither));
        assert!(expected.iter().flatten().count() > 0);
    }

    #[test]
    fn a_stop_value_of_3_is_refused_in_either_section() {
        for (pathdep, i) in [(false, 0), (false, 1), (true, 0), (true, 1)] {
            assert!(
                matches!(
                    reject(with_stop(sample(), pathdep, i, 3)),
                    YorkieBookError::MalformedEntry
                ),
                "path-dependent: {pathdep}, entry {i}"
            );
        }
    }

    #[test]
    fn the_probe_hands_back_each_entrys_stop_with_its_count_from_the_low_14_bits() {
        let mut image = sample();
        for (pathdep, i, stop) in [(false, 0, 1), (false, 1, 2), (true, 0, 2), (true, 1, 1)] {
            image = with_stop(image, pathdep, i, stop);
        }
        let book = YorkieBook::from_bytes(image).expect("valid");

        let hit = book.probe(&key(1), |_| false).expect("shared hit");
        assert_eq!((hit.decided, hit.ybb_stop), (0x11, YbbStop::SideToMove));
        let hit = book.probe(&key(3), |_| false).expect("shared hit");
        assert_eq!((hit.decided, hit.ybb_stop), (0x31, YbbStop::SideNotToMove));
        assert_eq!(
            records(&book, false, 1),
            vec![(0x31, 45_875), (0x32, 19_661)]
        );
        #[cfg(feature = "verbose2")]
        assert_eq!(hit.moves().collect::<Vec<_>>(), vec![0x31, 0x32]);
        let hit = book.probe(&key(5), |_| true).expect("path-dependent hit");
        assert_eq!((hit.decided, hit.ybb_stop), (0x51, YbbStop::SideNotToMove));
        let hit = book.probe(&key(5), |k| *k == key(8)).expect("second entry");
        assert_eq!((hit.decided, hit.ybb_stop), (0x52, YbbStop::SideToMove));

        // Deciding keeps each entry's stop.
        let mut draws = [65_535u16].into_iter();
        book.decide(|| draws.next().expect("one multi-move entry"));
        let hit = book.probe(&key(3), |_| false).expect("shared hit");
        assert_eq!((hit.decided, hit.ybb_stop), (0x32, YbbStop::SideNotToMove));
        let hit = book.probe(&key(1), |_| false).expect("shared hit");
        assert_eq!((hit.decided, hit.ybb_stop), (0x11, YbbStop::SideToMove));
    }

    /// A count of 16,384 moves: the whole field in version 3, while the same
    /// bytes in version 4 are a stop of 1 over a count of 0.
    #[test]
    fn the_top_2_bits_are_part_of_the_count_in_version_3_only() {
        let moves: Vec<(u16, u16)> = (0..16_384).map(|m| (m, 4)).collect();
        let image = build(&[(key(1), moves, vec![])], &[]);
        assert!(matches!(
            reject(image.clone()),
            YorkieBookError::MalformedEntry
        ));
        let book = YorkieBook::from_bytes(with_version(image, VERSION_3)).expect("valid version 3");
        let hit = book.probe(&key(1), |_| false).expect("hit");
        assert_eq!((hit.decided, hit.ybb_stop), (0, YbbStop::Neither));
        assert_eq!(records(&book, false, 0).len(), 16_384);
    }

    #[test]
    fn an_empty_book_is_valid_and_misses_everything() {
        let book = YorkieBook::from_bytes(build(&[], &[])).expect("valid");
        assert!(book.probe(&key(1), |_| true).is_none());
    }

    /// The format specification published beside the source.
    const FORMAT_DOC: &str = include_str!("../../../specs/yorkie-book-format.md");

    /// The bytes of the example file in the specification's section for
    /// `version`: the code block after that section's hex-dump heading, one
    /// line per 16 bytes, each led by its offset.
    fn documented_example(doc: &str, version: u16) -> Vec<u8> {
        let section = format!("## `YKBOOK01` バージョン {version}");
        let mut lines = doc
            .lines()
            .skip_while(|l| *l != section)
            .skip(1)
            .take_while(|l| !l.starts_with("## "))
            .skip_while(|l| *l != "#### 16 進ダンプ")
            .skip(1);
        lines
            .by_ref()
            .find(|l| l.starts_with("```"))
            .expect("a code block after the heading");
        let mut bytes = Vec::new();
        for line in lines.take_while(|l| !l.starts_with("```")) {
            let mut fields = line.split_whitespace();
            let offset = fields.next().expect("an offset");
            assert_eq!(
                usize::from_str_radix(offset, 16).expect("a hex offset"),
                bytes.len(),
                "offset column of {line:?}"
            );
            bytes.extend(fields.map(|b| u8::from_str_radix(b, 16).expect("a hex byte")));
        }
        bytes
    }

    /// `lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1`.
    const EXAMPLE_START: [u8; 32] = [
        0x58, 0xa4, 0x51, 0x22, 0x0c, 0xeb, 0x67, 0x22, 0x7e, 0x96, 0x53, 0x22, 0x1c, 0xaf, 0x44,
        0x78, 0x24, 0xc2, 0x2b, 0x11, 0x9e, 0x53, 0x22, 0x1c, 0xeb, 0x6f, 0x22, 0x3e, 0x96, 0x51,
        0x22, 0x0c,
    ];
    /// The start position after `2g2f`.
    const EXAMPLE_AFTER_2G2F: [u8; 32] = [
        0x59, 0xa4, 0x51, 0x22, 0x0c, 0xeb, 0x67, 0x12, 0x7e, 0x96, 0x53, 0x22, 0x1c, 0xaf, 0x44,
        0x78, 0x24, 0xc2, 0x2b, 0x11, 0x9e, 0x53, 0x22, 0x1c, 0xeb, 0x6f, 0x22, 0x3e, 0x96, 0x51,
        0x22, 0x0c,
    ];
    /// The start position after `7g7f`.
    const EXAMPLE_AFTER_7G7F: [u8; 32] = [
        0x59, 0xa4, 0x51, 0x22, 0x0c, 0xeb, 0x67, 0x22, 0x7e, 0x96, 0x53, 0x22, 0x1c, 0xaf, 0x44,
        0x78, 0x24, 0xc2, 0x2b, 0x11, 0x9e, 0x53, 0x12, 0x1c, 0xeb, 0x6f, 0x22, 0x3e, 0x96, 0x51,
        0x22, 0x0c,
    ];
    /// The start position after `7g7f 3c3d 2g2f`, which `2g2f 3c3d 7g7f` also
    /// reaches.
    const EXAMPLE_P: [u8; 32] = [
        0x59, 0xa4, 0x51, 0x22, 0x0c, 0xeb, 0x67, 0x12, 0x7e, 0x96, 0x93, 0x24, 0x1c, 0xaf, 0x44,
        0x78, 0x24, 0xc2, 0x2b, 0x11, 0x9e, 0x53, 0x12, 0x1c, 0xeb, 0x6f, 0x22, 0x3e, 0x96, 0x51,
        0x22, 0x0c,
    ];

    /// The specification's version 4 example, as the builder writes it: the
    /// version 3 one's entries, the first path-dependent one stopping the
    /// side to move and the second the side not to move.
    fn example() -> Vec<u8> {
        with_stop(with_stop(example_v3_entries(), true, 0, 1), true, 1, 2)
    }

    /// The specification's version 3 example, as the builder writes it.
    fn example_v3() -> Vec<u8> {
        with_version(example_v3_entries(), VERSION_3)
    }

    /// The entries of the specification's examples, in a version 4 image
    /// with no stops: `7g7f` and `2g2f` at the start position; `8c8d` at
    /// `EXAMPLE_P` once the position after `2g2f` has occurred, else `4a3b`
    /// once the one after `7g7f` has.
    fn example_v3_entries() -> Vec<u8> {
        build(
            &[(
                EXAMPLE_START,
                vec![(0x1e3b, 39_322), (0x078e, 26_214)],
                vec![],
            )],
            &[
                (EXAMPLE_P, vec![(0x20c2, 0)], vec![EXAMPLE_AFTER_2G2F]),
                (EXAMPLE_P, vec![(0x0d93, 0)], vec![EXAMPLE_AFTER_7G7F]),
            ],
        )
    }

    #[test]
    fn the_documented_examples_are_byte_for_byte_the_builder_output() {
        for (version, expected) in [(VERSION, example()), (VERSION_3, example_v3())] {
            let documented = documented_example(FORMAT_DOC, version);
            let dump: String = expected
                .chunks(16)
                .enumerate()
                .map(|(i, row)| {
                    let bytes: Vec<String> = row.iter().map(|b| format!("{b:02x}")).collect();
                    format!("{:08x}  {}\n", i * 16, bytes.join(" "))
                })
                .collect();
            assert_eq!(
                documented, expected,
                "version {version}: the dump should read:\n{dump}"
            );
        }
    }

    #[test]
    fn the_documented_examples_answer_as_their_entries_describe() {
        let stops = [
            (VERSION, [YbbStop::SideToMove, YbbStop::SideNotToMove]),
            (VERSION_3, [YbbStop::Neither, YbbStop::Neither]),
        ];
        for (version, [first, second]) in stops {
            let book =
                YorkieBook::from_bytes(documented_example(FORMAT_DOC, version)).expect("valid");
            documented_example_answers(&book, first, second);
        }
    }

    /// The example's entries answer as described, its path-dependent ones
    /// carrying the stops `first` and `second`.
    fn documented_example_answers(book: &YorkieBook, first: YbbStop, second: YbbStop) {
        assert_eq!((book.shared_count(), book.path_dependent_count()), (1, 2));

        let start = book.probe(&EXAMPLE_START, |_| false).expect("shared hit");
        assert!(!start.path_dependent);
        assert_eq!(start.decided, 0x1e3b);
        assert_eq!(start.ybb_stop, YbbStop::Neither);
        assert_eq!(
            records(book, false, 0),
            vec![(0x1e3b, 39_322), (0x078e, 26_214)]
        );

        let via_2g2f = [EXAMPLE_START, EXAMPLE_AFTER_2G2F, EXAMPLE_P];
        let hit = book
            .probe(&EXAMPLE_P, |k| via_2g2f.contains(k))
            .expect("first entry applies");
        assert!(hit.path_dependent);
        assert_eq!((hit.decided, hit.ybb_stop), (0x20c2, first));

        let via_7g7f = [EXAMPLE_START, EXAMPLE_AFTER_7G7F, EXAMPLE_P];
        let hit = book
            .probe(&EXAMPLE_P, |k| via_7g7f.contains(k))
            .expect("second entry applies");
        assert_eq!((hit.decided, hit.ybb_stop), (0x0d93, second));

        assert!(book.probe(&EXAMPLE_P, |k| *k == EXAMPLE_P).is_none());
        assert!(book.probe(&EXAMPLE_AFTER_7G7F, |_| true).is_none());
    }

    #[test]
    fn the_format_document_has_a_section_for_each_version_read() {
        for version in [VERSION, VERSION_3] {
            let heading = format!("## `YKBOOK01` バージョン {version}");
            assert!(
                FORMAT_DOC.lines().any(|l| l == heading),
                "specs/yorkie-book-format.md has no heading {heading:?}"
            );
        }
    }

    #[test]
    fn the_format_document_keeps_the_section_for_version_2() {
        let heading = "## `YKBOOK01` バージョン 2";
        assert!(
            FORMAT_DOC.lines().any(|l| l == heading),
            "specs/yorkie-book-format.md has no heading {heading:?}"
        );

        // Its example is a sealed version 2 file, which this reader refuses
        // by its version.
        let v2 = documented_example(FORMAT_DOC, 2);
        let body_end = v2.len() - TRAILER_LEN;
        assert_eq!(sha256(&v2[..body_end])[..], v2[body_end..body_end + 32]);
        assert!(matches!(reject(v2), YorkieBookError::UnsupportedVersion(2)));
    }
}
