//! An operator's command, run by the client at a fixed point of the session
//! with no game in progress: `/bin/sh -c <command>`, its standard input empty,
//! its standard output and standard error caught together for the log, and
//! killed when it outlives its limit.
//!
//! The command runs in a process group of its own, so the kill reaches what
//! the shell started as well. A process that has left that group, or one
//! running under another user (what `sudo` starts), is out of the kill's
//! reach: such a command is expected to bound its own run.

use std::ffi::OsStr;
use std::fs::File;
use std::io::{self, Read as _};
use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
use std::os::unix::process::CommandExt as _;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// Room for a command's output. What it writes past this is counted, not kept.
pub(super) const OUTPUT_BYTES: usize = 4096;

/// How the command ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Ended {
    /// It exited, or a signal not sent by the client ended it.
    Exited(ExitStatus),
    /// It outlived its limit and was killed.
    Killed,
}

/// One run of a command.
pub(super) struct Run {
    pub(super) ended: Ended,
    pub(super) elapsed: Duration,
    /// What it wrote, at most [`OUTPUT_BYTES`].
    pub(super) output: Vec<u8>,
    /// How many bytes it wrote past those.
    pub(super) dropped: usize,
}

/// Run `command` and wait for it, for at most `limit`. An error is a command
/// that could not be started.
pub(super) fn run(command: &OsStr, limit: Duration) -> io::Result<Run> {
    let start = Instant::now();
    let deadline = start + limit;
    let (reader, mut child) = spawn(command)?;
    let mut caught = Caught {
        reader,
        open: true,
        output: Vec::with_capacity(OUTPUT_BYTES),
        dropped: 0,
    };
    let ended = loop {
        caught.drain();
        // The output can stay open after the command has exited, held by
        // something it left running in the background: the exit decides.
        if let Some(status) = child.try_wait()? {
            caught.drain();
            break Ended::Exited(status);
        }
        let now = Instant::now();
        if now >= deadline {
            kill_group(&mut child);
            caught.drain();
            break Ended::Killed;
        }
        let pause = (deadline - now).min(Duration::from_millis(10));
        if caught.open {
            caught.wait(pause);
        } else {
            std::thread::sleep(pause);
        }
    };
    Ok(Run {
        ended,
        elapsed: start.elapsed(),
        output: caught.output,
        dropped: caught.dropped,
    })
}

/// Start `/bin/sh -c <command>` in a process group of its own, both of its
/// output streams on one pipe; the pipe's reading end, non-blocking, and the
/// child.
fn spawn(command: &OsStr) -> io::Result<(File, Child)> {
    let mut fds = [0 as libc::c_int; 2];
    // SAFETY: `fds` has room for the two descriptors `pipe2` writes.
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `pipe2` succeeded, so both are open descriptors nothing else owns.
    let (read_end, write_end) =
        unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) };
    // SAFETY: `read_end` is an open descriptor this function owns.
    if unsafe { libc::fcntl(read_end.as_raw_fd(), libc::F_SETFL, libc::O_NONBLOCK) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let child = {
        // The command holds the writing end until it is dropped, at the end
        // of this block: the reader sees the end of the output only once the
        // child and everything it started have closed theirs.
        let mut sh = Command::new("/bin/sh");
        sh.arg("-c")
            .arg(command)
            .stdin(Stdio::null())
            .stdout(Stdio::from(write_end.try_clone()?))
            .stderr(Stdio::from(write_end))
            .process_group(0);
        sh.spawn()?
    };
    Ok((File::from(read_end), child))
}

/// Kill the child's process group and reap the child.
fn kill_group(child: &mut Child) {
    // The child leads its own group, whose id is its pid. It has not been
    // reaped yet, so the id is still its own.
    let group = child.id() as libc::pid_t;
    // SAFETY: a plain system call on a process group this client created.
    unsafe { libc::kill(-group, libc::SIGKILL) };
    let _ = child.kill();
    let _ = child.wait();
}

/// The command's output as it is read.
struct Caught {
    reader: File,
    /// The writing ends are not all closed yet.
    open: bool,
    output: Vec<u8>,
    dropped: usize,
}

impl Caught {
    /// Read what the pipe holds now, without waiting.
    fn drain(&mut self) {
        let mut buf = [0u8; 1024];
        while self.open {
            match self.reader.read(&mut buf) {
                Ok(0) => self.open = false,
                Ok(n) => {
                    let keep = n.min(OUTPUT_BYTES - self.output.len());
                    self.output.extend_from_slice(&buf[..keep]);
                    self.dropped += n - keep;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => return,
                Err(_) => self.open = false,
            }
        }
    }

    /// Wait at most `pause` for output to arrive.
    fn wait(&self, pause: Duration) {
        let mut fd = libc::pollfd {
            fd: self.reader.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let ms = pause.as_millis().clamp(1, 1000) as libc::c_int;
        // SAFETY: `fd` is one valid `pollfd`, and the count says one.
        unsafe { libc::poll(&mut fd, 1, ms) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::process::ExitStatusExt as _;

    fn run_sh(command: &str, limit: Duration) -> Run {
        run(OsStr::new(command), limit).expect("the shell starts")
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn output_and_exit_status_are_caught() {
        let r = run_sh("echo out; echo err >&2; exit 0", Duration::from_secs(10));
        assert_eq!(r.ended, Ended::Exited(ExitStatus::from_raw(0)));
        assert_eq!(r.output, b"out\nerr\n");
        assert_eq!(r.dropped, 0);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_failing_command_reports_its_status() {
        let r = run_sh("echo no; exit 3", Duration::from_secs(10));
        match r.ended {
            Ended::Exited(status) => assert_eq!(status.code(), Some(3)),
            Ended::Killed => panic!("not killed"),
        }
        assert_eq!(r.output, b"no\n");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_command_that_outlives_its_limit_is_killed() {
        let r = run_sh("echo started; sleep 30", Duration::from_millis(300));
        assert_eq!(r.ended, Ended::Killed);
        assert!(r.elapsed < Duration::from_secs(10), "{:?}", r.elapsed);
        assert_eq!(r.output, b"started\n");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn something_left_in_the_background_does_not_hold_the_run() {
        let r = run_sh("sleep 5 & echo done", Duration::from_secs(10));
        assert_eq!(r.ended, Ended::Exited(ExitStatus::from_raw(0)));
        assert!(r.elapsed < Duration::from_secs(5), "{:?}", r.elapsed);
        assert_eq!(r.output, b"done\n");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn output_past_the_room_is_counted() {
        let r = run_sh("head -c 5000 /dev/zero", Duration::from_secs(10));
        assert_eq!(r.output.len(), OUTPUT_BYTES);
        assert_eq!(r.dropped, 5000 - OUTPUT_BYTES);
    }
}
