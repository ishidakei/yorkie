//! `cargo xtask eval-file`: read an evaluation file in the source format an
//! external trainer writes (YaneuraOu's SFNN-1536 `nn.bin`), report what its
//! header says, and print the static evaluation it gives a list of positions.
//!
//! The file is read by the evaluation crate's own reader — the conversion the
//! engine's build applies when it lays a network out for the kernels — and the
//! positions are evaluated by the engine's own forward pass, so a file this
//! refuses is a file the engine's build refuses, for the same reason, and a
//! value this prints is the value the engine's search starts from.

use std::fs;
use std::path::{Path, PathBuf};

use yorkie_eval::{
    FV_SCALE, NetDims, NnueError, evaluate, load_network_with_warnings, source_header,
};
use yorkie_state::text::TextWriter;
use yorkie_state::{Position, parse_game_sfen, parse_usi_move};

use crate::STARTPOS_SFEN;

#[derive(clap::Args, Debug)]
pub struct EvalFileArgs {
    /// The evaluation file, in the SFNN-1536 source format.
    #[arg(long)]
    file: PathBuf,
    /// The positions to evaluate: one per line, a label and then the
    /// arguments of a USI `position` command (`startpos` or `sfen <SFEN>`,
    /// optionally followed by `moves <m1> <m2> ...`). Blank lines and lines
    /// starting with `#` are skipped.
    #[arg(long)]
    positions: PathBuf,
}

/// One labelled position of the positions file.
#[derive(Debug)]
pub struct Labelled {
    pub label: String,
    pub pos: Position,
}

pub fn run(args: &EvalFileArgs) -> Result<(), String> {
    // The positions are read first: a mistake in that file is the operator's,
    // and is reported before a few seconds go into reading the network.
    let text = fs::read_to_string(&args.positions)
        .map_err(|e| format!("cannot read {}: {e}", args.positions.display()))?;
    let positions =
        parse_positions(&text).map_err(|e| format!("{}: {e}", args.positions.display()))?;

    let header = read_header(&args.file)?;
    println!("file: {}", args.file.display());
    println!("version: {:#010x}", header.version);
    println!("hash: {:#010x}", header.hash);
    println!("header: {}", header.arch_id);

    let (net, warnings) = load_network_with_warnings(&args.file).map_err(|e| refusal(&e))?;
    for warning in &warnings {
        println!("warning: {warning}");
    }
    println!("loaded: yes");
    println!("fv_scale: {FV_SCALE}");
    for p in &positions {
        println!("eval {} {}", p.label, evaluate(net.network(), &p.pos));
    }
    Ok(())
}

/// The header of the file at `path`, or the reason the reader refuses it.
fn read_header(path: &Path) -> Result<yorkie_eval::NetHeader, String> {
    let bytes =
        fs::read(path).map_err(|e| format!("refused: cannot read {}: {e}", path.display()))?;
    source_header(&bytes, &NetDims::STANDARD).map_err(|e| refusal(&e))
}

/// The line a refused file is reported with.
fn refusal(e: &NnueError) -> String {
    let mut bytes = vec![0u8; 64 * 1024];
    let mut out = TextWriter::new(&mut bytes);
    out.bytes(b"refused: ");
    e.write_message(&mut out);
    String::from_utf8_lossy(out.as_bytes()).into_owned()
}

/// The positions of a positions file, each checked: a known label once, an
/// SFEN a game can be played from, and moves that are legal in turn.
pub fn parse_positions(text: &str) -> Result<Vec<Labelled>, String> {
    let mut out: Vec<Labelled> = Vec::new();
    for (n, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let at = |e: String| format!("line {}: {e}", n + 1);
        let (label, rest) = line
            .split_once(char::is_whitespace)
            .ok_or_else(|| at(format!("{line:?} has a label and no position")))?;
        if out.iter().any(|p| p.label == label) {
            return Err(at(format!("the label {label:?} is used twice")));
        }
        let pos = parse_position(rest.trim()).map_err(at)?;
        out.push(Labelled {
            label: label.to_string(),
            pos,
        });
    }
    if out.is_empty() {
        return Err("no positions".to_string());
    }
    Ok(out)
}

/// The position the arguments of a USI `position` command describe.
fn parse_position(args: &str) -> Result<Position, String> {
    let (start, moves) = match args.split_once(" moves") {
        Some((start, moves)) => (start.trim(), Some(moves)),
        None => (args, None),
    };
    let sfen = if start == "startpos" {
        STARTPOS_SFEN
    } else if let Some(sfen) = start.strip_prefix("sfen ") {
        sfen.trim()
    } else {
        return Err(format!("{start:?} is neither `startpos` nor `sfen <SFEN>`"));
    };
    let mut pos =
        parse_game_sfen(sfen.as_bytes()).map_err(|e| format!("bad SFEN {sfen:?}: {e:?}"))?;
    if let Some(moves) = moves {
        let moves: Vec<&str> = moves.split_whitespace().collect();
        if moves.is_empty() {
            return Err("`moves` with no move after it".to_string());
        }
        for m in moves {
            let mv =
                parse_usi_move(m.as_bytes(), &pos).map_err(|e| format!("bad move {m:?}: {e:?}"))?;
            if !(pos.pseudo_legal::<true>(mv) && pos.is_legal(mv)) {
                return Err(format!("the move {m:?} is not legal where it is played"));
            }
            pos.do_move(mv);
        }
    }
    Ok(pos)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_positions_and_moves_are_read() {
        let text = "# a comment\n\nstart startpos\nopened startpos moves 7g7f 3c3d\n\
                    edge sfen k7l/1s7/9/9/9/9/9/7S1/L7K b 2R2B4G2S4N2L18P 1\n";
        let got = parse_positions(text).expect("the file parses");
        let labels: Vec<&str> = got.iter().map(|p| p.label.as_str()).collect();
        assert_eq!(labels, ["start", "opened", "edge"]);
        assert_eq!(got[1].pos.ply(), 3);
    }

    #[test]
    fn a_bad_line_is_refused_with_its_number() {
        for (text, needle) in [
            (
                "a startpos\na startpos\n",
                "line 2: the label \"a\" is used twice",
            ),
            ("lonely\n", "line 1:"),
            ("x sfen 9/9 b - 1\n", "line 1: bad SFEN"),
            ("x sfen 4k4/9/9/9/9/9/9/9/4K4 b - 1\n", "line 1: bad SFEN"),
            (
                "x startpos moves 7g7e\n",
                "line 1: the move \"7g7e\" is not legal",
            ),
            ("x startpos moves\n", "line 1: `moves` with no move"),
            ("x position startpos\n", "line 1:"),
            ("# only a comment\n", "no positions"),
        ] {
            let e = parse_positions(text).expect_err(text);
            assert!(e.contains(needle), "{text:?}: {e}");
        }
    }
}
