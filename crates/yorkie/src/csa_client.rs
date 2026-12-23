//! The engine as a client of the CSA server protocol: it reads where to connect
//! and who to log in as from the environment, then plays the games the server
//! offers until the server or a `SIGTERM` ends the session — or, when it was
//! built with `csa_after_game = "exit"`, until one game is over. It reads
//! nothing on standard input; its record of the session goes to standard
//! error, or to the file `YORKIE_CSA_LOG` names.

use std::io::Write as _;
use std::process::ExitCode;

use yorkie_protocol::csa::{AFTER_GAME_USAGE, CsaEngine, CsaSettings};
use yorkie_state::TextWriter;

/// The client's line of the binary's usage.
pub(crate) const USAGE_LINE: &[u8] =
    b"  yorkie                # connect to the CSA server and play\n";

const ENVIRONMENT: &[u8] = b"\
environment:
  YORKIE_CSA_HOST      the server's host name or address
  YORKIE_CSA_PORT      its port
  YORKIE_CSA_ID        the login name
  YORKIE_CSA_PASSWORD  the password
  YORKIE_CSA_LOG       optional: the file the session log is appended to
  YORKIE_CSA_STARTUP_COMMAND
                       optional: a shell command run once, before the
                       first connection
  YORKIE_CSA_AFTER_GAME_COMMAND
                       optional: a shell command run after each game
";

pub(crate) fn main() -> ExitCode {
    yorkie_protocol::map_fixed_regions!();
    // SAFETY: the process's first thread is the only one.
    #[cfg(feature = "dupstats")]
    unsafe {
        yorkie_protocol::read_dupstats_env()
    };
    let mut bytes = [0u8; 2048];
    let mut message = TextWriter::new(&mut bytes);
    let code = run(&mut message);
    if code != ExitCode::SUCCESS {
        let mut err = std::io::stderr().lock();
        let _ = err.write_all(b"error: ");
        let _ = err.write_all(message.as_bytes());
        let _ = err.write_all(b"\n");
    }
    code
}

fn run(message: &mut TextWriter<'_>) -> ExitCode {
    // SAFETY: nothing has started a thread yet; the engine's are started by
    // `CsaEngine::new` below.
    let settings = match unsafe { CsaSettings::from_env() } {
        Ok(settings) => settings,
        Err(e) => {
            e.write_message(message);
            message
                .bytes(b"\nusage:\n")
                .bytes(USAGE_LINE)
                .bytes(ENVIRONMENT)
                .bytes(AFTER_GAME_USAGE);
            return ExitCode::from(2);
        }
    };
    let result = CsaEngine::new(settings).and_then(CsaEngine::run);
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            message.bytes(b"csa session ended: ");
            match e.raw_os_error() {
                Some(errno) => message.bytes(b"errno ").i64(i64::from(errno)),
                None => message.bytes(b"see the session log"),
            };
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tournament build holds a binary to being the CSA client by this
    /// text in the usage it prints for an argument, so the text is the
    /// usage's, word for word.
    #[test]
    fn the_usage_line_names_the_client() {
        let line = std::str::from_utf8(USAGE_LINE).expect("ASCII");
        assert!(
            line.contains("# connect to the CSA server and play"),
            "{line}"
        );
    }
}
