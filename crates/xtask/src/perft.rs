//! `xtask perft …`: the leaf count of the legal move tree from a position, on
//! standard output, and a usage message with status 2 for arguments it cannot
//! read.

use std::io::Write as _;
use std::process::ExitCode;

use yorkie_state::perft::perft;
use yorkie_state::text::{TextWriter, atoi_u32};
use yorkie_state::{Position, parse_sfen, parse_usi_move};

const USAGE: &[u8] = b"\
  xtask perft startpos <depth>
  xtask perft sfen <SFEN-LITERAL> <depth>
  xtask perft sfen <SFEN-LITERAL> moves <m1> [<m2> ...] <depth>
";

/// Room one error message is composed in. The widest of them quotes an
/// argument, which the operating system already bounds.
const MESSAGE_BYTES: usize = 8 * 1024;

/// The arguments after `perft`, as clap collected them.
#[derive(clap::Args, Debug)]
pub struct PerftArgs {
    /// `startpos <depth>`, `sfen <SFEN> <depth>`, or `sfen <SFEN> moves <m1> ... <depth>`.
    #[arg(trailing_var_arg = true, allow_hyphen_values = true, num_args = 0..)]
    args: Vec<String>,
}

pub fn run(args: &PerftArgs) -> ExitCode {
    let borrowed: Vec<&[u8]> = args.args.iter().map(|arg| arg.as_bytes()).collect();
    let mut bytes = [0u8; MESSAGE_BYTES];
    let mut message = TextWriter::new(&mut bytes);
    match count(&borrowed, &mut message) {
        Ok(()) => ExitCode::SUCCESS,
        Err(()) => {
            let mut err = std::io::stderr().lock();
            let _ = err.write_all(b"error: ");
            let _ = err.write_all(message.as_bytes());
            let _ = err.write_all(b"\nusage:\n");
            let _ = err.write_all(USAGE);
            ExitCode::from(2)
        }
    }
}

fn count(args: &[&[u8]], message: &mut TextWriter<'_>) -> Result<(), ()> {
    let (mut pos, depth) = match args {
        [b"startpos", depth] => (Position::startpos(), parse_depth(depth, message)?),
        [b"sfen", sfen, depth] => {
            let pos = position_of(sfen, message)?;
            (pos, parse_depth(depth, message)?)
        }
        [b"sfen", sfen, b"moves", rest @ ..] => {
            let Some((depth_str, moves)) = rest.split_last() else {
                message
                    .bytes(b"perft sfen \xE2\x80\xA6 moves expects at least one move and a depth");
                return Err(());
            };
            let depth = parse_depth(depth_str, message)?;
            let mut pos = position_of(sfen, message)?;
            for m in moves {
                let parsed = parse_usi_move(m, &pos).map_err(|e| {
                    message.bytes(b"invalid usi move `").bytes(m).bytes(b"`: ");
                    e.write_message(message);
                })?;
                pos.do_move(parsed);
            }
            (pos, depth)
        }
        _ => {
            message.bytes(
                b"perft expects `startpos <depth>`, `sfen <SFEN> <depth>`, \
                  or `sfen <SFEN> moves <m1> ... <depth>`",
            );
            return Err(());
        }
    };
    let nodes = perft(&mut pos, depth);
    let mut digits = [0u8; 32];
    let mut out = TextWriter::new(&mut digits);
    out.u64(nodes).byte(b'\n');
    let mut stdout = std::io::stdout().lock();
    stdout.write_all(out.as_bytes()).map_err(|_| ())
}

/// The position `sfen` spells.
fn position_of(sfen: &[u8], message: &mut TextWriter<'_>) -> Result<Position, ()> {
    parse_sfen(sfen).map_err(|e| {
        message.bytes(b"invalid sfen: ");
        e.write_message(message);
    })
}

fn parse_depth(text: &[u8], message: &mut TextWriter<'_>) -> Result<u32, ()> {
    atoi_u32(text).ok_or_else(|| {
        message
            .bytes(b"depth must be a non-negative integer, got `")
            .bytes(text)
            .bytes(b"`");
    })
}
