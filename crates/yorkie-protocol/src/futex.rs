//! Waiting on a 32-bit atomic word with no lock around it: the Linux futex.
//!
//! A waiter names the value it last saw in the word, and the kernel puts it to
//! sleep only if the word still holds that value — a check the kernel makes
//! together with queueing the waiter, under its own hash-bucket lock. A change
//! that another thread makes, and wakes for, between the waiter's look and its
//! sleep therefore cannot be missed: the wait returns at once. A wait can also
//! return with nothing changed (a signal, a wake meant for the other party on
//! the same word, a timeout), so every caller waits in a loop that looks at the
//! word again.

use std::sync::atomic::AtomicU32;
#[cfg(low_priority_worker)]
use std::time::Duration;

/// Sleep while `word` holds `seen`, until a [`wake_all`] on it or a spurious
/// return.
///
/// `word` is a reference parameter because one wait serves every word the
/// engine waits on (each helper slot's state); the kernel keys the wait on the
/// word's address, so the address is what the call needs.
pub(crate) fn wait(word: &AtomicU32, seen: u32) {
    // SAFETY: `word` is a live, aligned `u32` for the length of the call, and a
    // null timeout asks for none.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG,
            seen,
            std::ptr::null::<libc::timespec>(),
        );
    }
}

/// [`wait`], for at most `timeout`.
#[cfg(low_priority_worker)]
pub(crate) fn wait_for(word: &AtomicU32, seen: u32, timeout: Duration) {
    let ts = libc::timespec {
        tv_sec: timeout.as_secs() as libc::time_t,
        tv_nsec: timeout.subsec_nanos() as libc::c_long,
    };
    // SAFETY: `word` is a live, aligned `u32` for the length of the call, and
    // `ts` a relative timeout on this frame.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG,
            seen,
            &raw const ts,
        );
    }
}

/// Wake every thread sleeping in [`wait`] on `word`.
pub(crate) fn wake_all(word: &AtomicU32) {
    // SAFETY: `word` is a live, aligned `u32`; a wake reads nothing from it.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG,
            i32::MAX,
        );
    }
}
