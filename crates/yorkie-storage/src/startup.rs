//! A cell for a value the binary writes once at start-up, before it starts any
//! thread, and every thread only reads after. The module exists only in a
//! `dupstats` build, whose measurement switches and record files are such
//! values.

use std::cell::UnsafeCell;

/// A value written at start-up, before any other thread of the process exists,
/// and only read after. It carries no flag: a read before the write sees the
/// value the static was declared with.
///
/// The writer is an `unsafe fn` whose contract is that no other thread exists;
/// it writes through `.0.get()`, and every reader reads through it at the
/// place of use, keeping no reference to the value.
pub struct StartUp<T>(pub UnsafeCell<T>);

// SAFETY: the one write happens before any other thread exists (the writer's
// contract); every access after it is a read.
unsafe impl<T> Sync for StartUp<T> {}
