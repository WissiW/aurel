//! Perft: number of leaf positions at a fixed depth.
//!
//! Convention: a forced pass is one ply (one single child). A finished game met before
//! the target depth counts as one leaf. The naive reference uses the same rule.
use crate::board::{bits, Board};

/// Visits every leaf.
pub fn perft(b: Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let m = b.moves();
    if m == 0 {
        let p = b.pass();
        return if p.moves() == 0 { 1 } else { perft(p, depth - 1) };
    }
    bits(m).map(|sq| perft(b.play(sq), depth - 1)).sum()
}

/// Same count, but the last ply is counted from the move mask instead of being played.
pub fn perft_bulk(b: Board, depth: u32) -> u64 {
    let m = b.moves();
    match depth {
        0 => 1,
        1 => m.count_ones().max(1) as u64, // no move: either a pass or a finished game, 1 leaf
        _ if m == 0 => {
            let p = b.pass();
            if p.moves() == 0 { 1 } else { perft_bulk(p, depth - 1) }
        }
        _ => bits(m).map(|sq| perft_bulk(b.play(sq), depth - 1)).sum(),
    }
}
