//! Positions at a chosen game ply, reached by moves.
//!
//! A game offered to the CSA client starts from a CSA position, which has no
//! move number: the game ply the engine searches at is one more than the number
//! of moves played since. A position at a late ply is therefore reached by
//! playing up to it, here with moves that change nothing a search looks at:
//! the Black king walks the empty lower six ranks, never to the same square
//! twice, so no position repeats, and a White gold steps between 1a and 1b.

#![allow(dead_code)]

/// The Black king's walk: ranks i to d, each crossed in turn, starting on 1i.
fn walk() -> Vec<String> {
    let mut squares = Vec::new();
    for (row, rank) in ['i', 'h', 'g', 'f', 'e', 'd'].into_iter().enumerate() {
        let files: Vec<u32> = if row % 2 == 0 {
            (1..=9).collect()
        } else {
            (1..=9).rev().collect()
        };
        for file in files {
            squares.push(format!("{file}{rank}"));
        }
    }
    squares
}

/// The arguments of a `position` command reaching, at game ply `ply` with
/// `black_to_move` deciding the side to play, the board with the White king on
/// 9a, a White gold on 1a or 1b, `rank_c` (an SFEN rank) as the third rank,
/// the Black king somewhere on ranks d to i, and `hand` (an SFEN hand) in hand.
pub fn position_at_ply(ply: u32, black_to_move: bool, rank_c: &str, hand: &str) -> String {
    assert!(ply >= 1, "a game ply starts at 1");
    let moves = ply - 1;
    let black_first = black_to_move == moves.is_multiple_of(2);
    let side = if black_first { 'b' } else { 'w' };
    let squares = walk();
    let mut king = 0;
    let mut gold_home = true;
    let mut black = black_first;
    let mut text = format!("sfen k7g/9/{rank_c}/9/9/9/9/9/8K {side} {hand} 1 moves");
    for _ in 0..moves {
        if black {
            assert!(
                king + 1 < squares.len(),
                "ply {ply} is past the walk's length"
            );
            text.push_str(&format!(" {}{}", squares[king], squares[king + 1]));
            king += 1;
        } else {
            text.push_str(if gold_home { " 1a1b" } else { " 1b1a" });
            gold_home = !gold_home;
        }
        black = !black;
    }
    text
}
