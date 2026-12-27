//! Othello core foundation: bitboards, batch move generation, naive reference rules, clock, and exact endgame solver.
pub mod batch;
pub mod board;
pub mod clock;
pub mod eval;
pub mod naive;
pub mod perft;
pub mod solver;
mod tt;
