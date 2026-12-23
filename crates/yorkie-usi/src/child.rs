//! The client process: how it is started, and the signal the bridge is ended
//! by.
//!
//! The client is told where to connect through its own connection variables,
//! and where its log goes: to the bridge's log file when the bridge has one,
//! and otherwise to the standard error it shares with the bridge. Nothing else
//! of the operator's client settings reaches it: no command run at start-up or
//! after a game, since every search the bridge runs is a game. It dies with
//! the bridge: the kernel sends it `SIGKILL` when the bridge goes, however the
//! bridge goes.

use std::ffi::OsStr;
use std::io;
use std::net::{Ipv4Addr, TcpListener};
use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
use std::os::unix::ffi::OsStrExt as _;
use std::os::unix::process::CommandExt as _;
use std::path::Path;
use std::process::{Child, Command, Stdio};

use yorkie_state::TextWriter;

/// The client's connection variables.
const HOST_VAR: &str = "YORKIE_CSA_HOST";
const PORT_VAR: &str = "YORKIE_CSA_PORT";
const ID_VAR: &str = "YORKIE_CSA_ID";
const PASSWORD_VAR: &str = "YORKIE_CSA_PASSWORD";
/// The client's log file.
const LOG_VAR: &str = "YORKIE_CSA_LOG";
/// The client settings that are the operator's, not the bridge's.
const STARTUP_COMMAND_VAR: &str = "YORKIE_CSA_STARTUP_COMMAND";
const AFTER_GAME_COMMAND_VAR: &str = "YORKIE_CSA_AFTER_GAME_COMMAND";

/// The name the client logs in under.
pub const LOGIN_ID: &str = "engine";

/// A port of the loopback interface the operating system chose, listening for
/// the one client.
pub fn listen() -> io::Result<TcpListener> {
    TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
}

/// Start the client at `path`, pointed at `port`, logging to `log` or, with
/// none, to the bridge's standard error.
pub fn spawn(path: &Path, port: u16, log: Option<&Path>) -> io::Result<Child> {
    let mut digits = [0u8; 8];
    let mut port_text = TextWriter::new(&mut digits);
    port_text.u64(u64::from(port));
    let mut cmd = Command::new(path);
    cmd.env(HOST_VAR, "127.0.0.1")
        .env(PORT_VAR, OsStr::from_bytes(port_text.as_bytes()))
        .env(ID_VAR, LOGIN_ID)
        .env(PASSWORD_VAR, "bridge")
        .env_remove(STARTUP_COMMAND_VAR)
        .env_remove(AFTER_GAME_COMMAND_VAR)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());
    match log {
        Some(file) => cmd.env(LOG_VAR, file),
        None => cmd.env_remove(LOG_VAR),
    };
    // SAFETY: getpid is async-signal-safe.
    let parent = unsafe { libc::getpid() };
    // SAFETY: the closure runs in the forked child before `exec` and calls only
    // async-signal-safe functions on memory of its own.
    unsafe {
        cmd.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                return Err(io::Error::last_os_error());
            }
            // The bridge went before the request above was made.
            if libc::getppid() != parent {
                libc::_exit(1);
            }
            // The bridge blocks `SIGTERM` to read it from a descriptor; the
            // client catches its own.
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut set);
            libc::sigprocmask(libc::SIG_SETMASK, &set, std::ptr::null_mut());
            Ok(())
        });
    }
    cmd.spawn()
}

/// A descriptor of `child` that `poll` finds readable once it has exited.
pub fn exit_fd(child: &Child) -> io::Result<OwnedFd> {
    // SAFETY: a plain system call on the child's own id, which has not been
    // reaped while `child` is held.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, child.id() as libc::pid_t, 0) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the call returned a new descriptor, which nothing else owns.
    Ok(unsafe { OwnedFd::from_raw_fd(fd as libc::c_int) })
}

/// Ask the client to end: between games it logs out and exits.
pub fn terminate(child: &Child) {
    // SAFETY: a plain system call on the child's own id, which has not been
    // reaped while `child` is held.
    unsafe {
        libc::kill(child.id() as libc::pid_t, libc::SIGTERM);
    }
}

/// Block `SIGTERM` and read it from the descriptor returned instead, so the
/// bridge waits for it with everything else it waits for.
pub fn sigterm_fd() -> io::Result<OwnedFd> {
    // SAFETY: the set is initialised before use; the calls touch nothing else.
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGTERM);
        if libc::sigprocmask(libc::SIG_BLOCK, &set, std::ptr::null_mut()) != 0 {
            return Err(io::Error::last_os_error());
        }
        let fd = libc::signalfd(-1, &set, libc::SFD_CLOEXEC | libc::SFD_NONBLOCK);
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(OwnedFd::from_raw_fd(fd))
    }
}

/// Take the pending signal off `fd`, after `poll` said it was readable.
pub fn take_signal(fd: &OwnedFd) {
    let mut info = [0u8; std::mem::size_of::<libc::signalfd_siginfo>()];
    // SAFETY: `info` is as large as one record the descriptor returns.
    unsafe {
        libc::read(fd.as_raw_fd(), info.as_mut_ptr().cast(), info.len());
    }
}
