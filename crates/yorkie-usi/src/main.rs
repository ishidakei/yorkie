//! `yorkie-usi`: the USI engine a host starts, which plays every search it is
//! asked for through the engine's CSA client.

use std::io::{self, Write};
use std::os::unix::ffi::OsStrExt as _;
use std::path::PathBuf;
use std::process::ExitCode;

use yorkie_usi::bridge::{Bridge, Fault, Settings};

/// The variable naming the engine binary.
const ENGINE_VAR: &str = "YORKIE_USI_ENGINE";
/// The variable naming the file the engine's log is appended to.
const LOG_VAR: &str = "YORKIE_CSA_LOG";

const USAGE: &str = "\
usage:
  yorkie-usi [--engine PATH]   # speak USI on standard input and output
  yorkie-usi [--engine PATH] --print-engine
                               # print the engine binary's path and exit
The engine is a `yorkie` binary of any build. Every build plays a `go` on
the clock and answers it with `bestmove`. A build with `verbose2`, for example
  cargo build --release -p yorkie -F verbose2
also gives each searched move one `info` line with its score and principal
variation, and runs `go nodes`, `go depth`, `go infinite` and `bench`, which
any other build answers with an error line.
By default the engine is the `yorkie` beside this binary; --engine, or the
environment variable YORKIE_USI_ENGINE, names another.
environment:
  YORKIE_USI_ENGINE  the engine binary
  YORKIE_CSA_LOG     optional: the file the engine's session log, and this
                     bridge's notes, are appended to; standard error when unset
";

fn main() -> ExitCode {
    let mut engine: Option<PathBuf> = std::env::var_os(ENGINE_VAR)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let mut print_engine = false;
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--engine") => match args.next() {
                Some(path) => engine = Some(PathBuf::from(path)),
                None => return usage("--engine needs a path"),
            },
            Some("--print-engine") => print_engine = true,
            Some("--help" | "-h") => {
                print!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            _ => return usage("unknown argument"),
        }
    }
    let engine = match engine {
        Some(path) => path,
        None => match std::env::current_exe() {
            Ok(exe) => exe.with_file_name("yorkie"),
            Err(_) => return usage("the bridge's own path is unknown; name the engine"),
        },
    };
    let engine = std::fs::canonicalize(&engine).unwrap_or(engine);
    if print_engine {
        println!("{}", engine.display());
        return ExitCode::SUCCESS;
    }
    let settings = Settings {
        engine: engine.clone(),
        log: std::env::var_os(LOG_VAR)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from),
    };
    let bridge = match Bridge::new(settings) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: the USI bridge could not start: {e}");
            return ExitCode::from(1);
        }
    };
    match bridge.run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(Fault::NotStarted(why)) => {
            let path = engine.as_os_str().as_bytes();
            let _ = write_not_started(&mut io::stdout().lock(), b"info string ", path, why);
            let _ = write_not_started(&mut io::stderr().lock(), b"error: ", path, why);
            ExitCode::from(1)
        }
        Err(Fault::EngineGone) => {
            println!("info string the engine exited");
            eprintln!("error: the engine exited");
            ExitCode::from(1)
        }
        Err(Fault::Io(e)) => {
            let _ = writeln!(io::stderr(), "error: {e}");
            ExitCode::from(1)
        }
        Err(Fault::Terminated) => ExitCode::SUCCESS,
    }
}

/// The line that says the engine binary did not start, after `lead`.
fn write_not_started(out: &mut impl Write, lead: &[u8], path: &[u8], why: &str) -> io::Result<()> {
    out.write_all(lead)?;
    out.write_all(b"the engine ")?;
    out.write_all(path)?;
    out.write_all(b" ")?;
    out.write_all(why.as_bytes())?;
    out.write_all(b"\n")?;
    out.flush()
}

fn usage(why: &str) -> ExitCode {
    eprint!("error: {why}\n{USAGE}");
    ExitCode::from(2)
}
