//! A USI engine in front of the engine, which is a CSA client.
//!
//! The engine plays over the CSA server protocol only. This bridge is what a
//! USI host — a GUI, a match runner, a script — starts instead: it reads USI
//! commands on standard input and answers on standard output, and it starts
//! the engine (a `yorkie` binary) as a child process, listening on a port of the loopback interface for it and
//! serving it as its CSA server. Every search the host asks for is a game the
//! bridge offers the client, and the move the client sends is the `bestmove`.
//!
//! The client sends this server what it sends any other, decided when it is
//! built, and the bridge works with every build of it. What a host gets
//! depends on that build:
//!
//! - Every build plays a `go` on the clock, and answers it with `bestmove`.
//! - A build with `verbose2` sends each move it searched with a comment that
//!   carries its score and principal variation; the bridge prints that as one
//!   `info` line before the `bestmove`. It also takes a search limit, a key of
//!   its own in the game summary that bounds a search by nodes or depth in
//!   place of the clock, so `go nodes`, `go depth`, `go infinite` and `bench`
//!   run on it. A build without `verbose2` refuses such a game, and the
//!   command is answered with an error line.
//!
//! Nothing else of the search reaches the host: the engine's notices, its
//! search's `info` lines and its statistics go to its log.
//!
//! The bridge's own module says how each USI command is played over the
//! connection.

pub mod bench;
pub mod bridge;
pub mod child;
pub mod clock;
pub mod game;
pub mod lines;
pub mod usi;
