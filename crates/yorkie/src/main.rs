//! The engine's one binary. A build speaks one protocol, and the `csa` feature
//! chooses which:
//!
//! - without it, this is the USI engine: it reads the commands of a USI host on
//!   standard input and answers on standard output, and `yorkie perft …` counts
//!   the leaves of a move tree (`usi_engine.rs`);
//! - with it, this is a client of the CSA server protocol: it reads where to
//!   connect and who to log in as from the environment, and plays the games the
//!   server offers (`csa_client.rs`). None of the USI front end is compiled
//!   into it.
//!
//! The USI engine's items are included here at the crate root rather than
//! declared as a module, so that the USI binary is compiled from the same
//! items at the same paths whichever way this file chooses.

#[cfg(feature = "csa")]
mod csa_client;
#[cfg(feature = "csa")]
use csa_client::main;

#[cfg(not(feature = "csa"))]
include!("usi_engine.rs");
