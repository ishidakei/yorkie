//! The clocks of a game the bridge plays with its client, in milliseconds.
//!
//! The client keeps both clocks the way a CSA server charges them: each move
//! adds the mover's increment, takes the time the server charged it off, and
//! holds the clock at zero; byoyomi is never added. The bridge is that server,
//! so it chooses each move's charge: the one that brings the client's clocks to
//! what the next `go` says they are.

use yorkie_state::Color;

use crate::usi::Go;

/// A `go`'s clocks, indexed by [`Color::index`]: each side's time and
/// increment, and the byoyomi the move is played under. A clause the line
/// leaves out is zero, which is what the engine reads it as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GoClock {
    pub time: [u64; 2],
    pub inc: [u64; 2],
    pub byoyomi: u64,
}

impl GoClock {
    pub fn of(go: &Go) -> Self {
        Self {
            time: [go.btime.unwrap_or(0), go.wtime.unwrap_or(0)],
            inc: [go.binc.unwrap_or(0), go.winc.unwrap_or(0)],
            byoyomi: go.byoyomi.unwrap_or(0),
        }
    }
}

/// The clocks as the client holds them during a game.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clocks {
    /// What is left on each side's clock.
    pub remaining: [u64; 2],
    /// The time control: each side's increment and the byoyomi both play
    /// under, fixed when the game is offered.
    pub inc: [u64; 2],
    pub byoyomi: u64,
}

impl Clocks {
    /// The clocks of a game offered at `go`.
    pub fn opening(go: &GoClock) -> Self {
        Self {
            remaining: go.time,
            inc: go.inc,
            byoyomi: go.byoyomi,
        }
    }

    /// What to charge the client's own last move and the opponent's reply so
    /// that the client's clocks then read what `go` says, `[own, opponent]`;
    /// `None` when `go` asks for clocks the game's cannot be brought to — a
    /// clock that grew by more than its increment, or another time control.
    pub fn charges(&self, client: Color, go: &GoClock) -> Option<[u64; 2]> {
        if go.inc != self.inc || go.byoyomi != self.byoyomi {
            return None;
        }
        let charge = |side: Color| {
            let i = side.index();
            (self.remaining[i] + self.inc[i]).checked_sub(go.time[i])
        };
        Some([charge(client)?, charge(client.flip())?])
    }

    /// Charge both moves, as the client does when it reads them.
    pub fn charge(&mut self, client: Color, charges: [u64; 2]) {
        for (side, units) in [(client, charges[0]), (client.flip(), charges[1])] {
            let i = side.index();
            self.remaining[i] = (self.remaining[i] + self.inc[i]).saturating_sub(units);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn go(b: u64, w: u64, inc: u64, byoyomi: u64) -> GoClock {
        GoClock {
            time: [b, w],
            inc: [inc, inc],
            byoyomi,
        }
    }

    #[test]
    fn the_charges_bring_both_clocks_to_the_next_go() {
        let mut c = Clocks::opening(&go(60_000, 60_000, 1000, 0));
        let next = go(58_500, 61_000, 1000, 0);
        let charges = c.charges(Color::Black, &next).unwrap();
        assert_eq!(charges, [2500, 0]);
        c.charge(Color::Black, charges);
        assert_eq!(c.remaining, next.time);
    }

    #[test]
    fn a_clock_spent_into_byoyomi_reads_zero() {
        let mut c = Clocks::opening(&go(300, 0, 0, 5000));
        let next = go(0, 0, 0, 5000);
        let charges = c.charges(Color::White, &next).unwrap();
        assert_eq!(charges, [0, 300]);
        c.charge(Color::White, charges);
        assert_eq!(c.remaining, [0, 0]);
    }

    #[test]
    fn a_clock_that_grew_or_another_control_cannot_be_reached() {
        let c = Clocks::opening(&go(10_000, 10_000, 0, 0));
        assert_eq!(c.charges(Color::Black, &go(10_001, 10_000, 0, 0)), None);
        assert_eq!(c.charges(Color::Black, &go(9_000, 9_000, 0, 1000)), None);
        assert_eq!(c.charges(Color::Black, &go(9_000, 9_000, 100, 0)), None);
    }
}
