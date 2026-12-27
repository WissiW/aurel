#![allow(dead_code)]
use othello::board::Board;
use othello::naive::{Cell, NaiveBoard};

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

pub fn to_bits(n: &NaiveBoard) -> Board {
    let (mut own, mut opp) = (0u64, 0u64);
    for r in 0..8 {
        for c in 0..8 {
            let bit = 1u64 << (r * 8 + c);
            match n.cells[r][c] {
                Cell::Empty => {}
                x if x == n.turn => own |= bit,
                _ => opp |= bit,
            }
        }
    }
    Board { own, opp }
}

/// Every position (passes included) of `games` random games.
pub fn random_positions(games: usize, seed: u64) -> Vec<NaiveBoard> {
    let mut rng = Rng(seed);
    let mut out = Vec::new();
    for _ in 0..games {
        let mut b = NaiveBoard::start();
        loop {
            out.push(b.clone());
            let mv = b.moves();
            if mv.is_empty() {
                let p = b.pass();
                if p.moves().is_empty() {
                    break;
                }
                b = p;
            } else {
                let (r, c) = mv[rng.below(mv.len())];
                b = b.play(r, c);
            }
        }
    }
    out
}
