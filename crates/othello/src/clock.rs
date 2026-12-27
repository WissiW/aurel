//! How long to think. Proportional shares of what is left, never a fixed tail.
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Budget {
    /// Every move has this limit; unused time is lost.
    PerMove(Duration),
    /// One purse for all our moves of a game.
    PerGame(Duration),
}

#[derive(Clone, Copy, Debug)]
pub struct Plan {
    /// Answer by then.
    pub target: Duration,
    /// Part of `target` that proving the root position may use.
    pub solve: Duration,
}

pub struct Clock {
    budget: Budget,
    spent: Duration,
    /// Recent worst delay between deciding on a move and having sent it.
    lag: Duration,
}

/// From this many empties on, proving the result is the main use of the clock.
const ENDGAME: u32 = 22;
/// Share of the game purse kept for the endgame.
const RESERVE: f64 = 0.35;
/// Share of one move given to proving the root before going back to the tree.
const SOLVE: f64 = 0.6;

impl Clock {
    pub fn new(budget: Budget) -> Self {
        Clock { budget, spent: Duration::ZERO, lag: Duration::ZERO }
    }

    pub fn budget(&self) -> Budget {
        self.budget
    }

    pub fn new_game(&mut self) {
        self.spent = Duration::ZERO;
    }

    /// Books the time one answer really took.
    pub fn charge(&mut self, used: Duration) {
        self.spent += used;
    }

    /// Books the time it took to send the answer. On a busy machine that can be 20 ms, so
    /// the next answers are decided that much earlier; the memory fades over some 50 moves.
    pub fn sent_after(&mut self, delay: Duration) {
        self.spent += delay;
        self.lag = self.lag.mul_f64(0.98).max(delay);
    }

    /// Kept back for waking up, answering and the pipe.
    fn margin(&self, limit: Duration) -> Duration {
        let base = limit.mul_f64(0.04).max(Duration::from_millis(3));
        base.max(self.lag.mul_f64(1.2) + base / 2).min(limit / 2)
    }

    /// Time left in the game purse; `None` with a per-move limit.
    pub fn left(&self) -> Option<Duration> {
        match self.budget {
            Budget::PerMove(_) => None,
            Budget::PerGame(d) => Some(d.saturating_sub(self.spent)),
        }
    }

    /// Budget for the move to make at `empties` empty squares.
    pub fn plan(&self, empties: u32) -> Plan {
        let target = match self.budget {
            Budget::PerMove(d) => d - self.margin(d),
            Budget::PerGame(d) => {
                let left = d.saturating_sub(self.spent);
                let left = left.saturating_sub(self.margin(d)).as_secs_f64();
                let own_moves = |n: u32| n.div_ceil(2).max(1) as f64;
                let share = if empties > ENDGAME {
                    let midgame = (left - RESERVE * d.as_secs_f64()).max(0.05 * left);
                    midgame / own_moves(empties - ENDGAME)
                } else {
                    // A proof found now makes all later moves nearly free: spend early.
                    left * (1.0 / own_moves(empties)).max(0.4)
                };
                Duration::from_secs_f64(share.min(0.5 * left))
            }
        };
        Plan { target, solve: target.mul_f64(SOLVE) }
    }
}
