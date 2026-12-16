//! A USI engine in front of the engine's CSA client.
//!
//! The engine plays over the CSA server protocol only. This bridge is what a
//! USI host — a GUI, a match runner, a script — starts instead: it reads USI
//! commands on standard input and answers on standard output, and it starts
//! the engine's CSA client (a `yorkie` binary built with the `csa` feature) as
//! a child process, listening on a port of the loopback interface for it and
//! serving it as its CSA server. Every search the host asks for is a game the
//! bridge offers the client; what the client reports of its search comes back
//! over the connection and is printed as the USI engine prints it.
//!
//! The client is driven through two keys of its own in the game summary: one
//! that bounds a search by nodes or depth in place of the clock, and one that
//! has it send the lines it renders in USI form as the search runs. A client
//! built without `verbose1` has nothing to report and is refused; one built
//! without `verbose2` has no search limits, and a `go` that asks for one is
//! refused as the USI engine of that build refuses it.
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
