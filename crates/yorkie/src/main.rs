//! The engine's one binary, a client of the CSA server protocol: it reads
//! where to connect and who to log in as from the environment, and plays the
//! games the server offers (`csa_client.rs`). It takes no arguments.

mod csa_client;

use std::io::Write as _;
use std::os::unix::ffi::OsStrExt as _;
use std::process::ExitCode;

fn main() -> ExitCode {
    let Some(arg) = std::env::args_os().nth(1) else {
        return csa_client::main();
    };
    // The argument arrives as the bytes the operating system holds it as, and
    // is quoted back as it is rather than decoded.
    let mut err = std::io::stderr().lock();
    let _ = err.write_all(b"error: unknown subcommand `");
    let _ = err.write_all(arg.as_bytes());
    let _ = err.write_all(b"`\nusage:\n");
    let _ = err.write_all(csa_client::USAGE_LINE);
    ExitCode::from(2)
}
