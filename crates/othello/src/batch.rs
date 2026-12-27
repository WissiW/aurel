//! Many positions at once, for a tree search that queues leaves.
//!
//! Boards are independent, so the caller can split a batch over threads.
use crate::board::{bits, legal_moves, Board};

const LANES: usize = 8;

/// `out[i] = legal_moves(own[i], opp[i])`. The fixed-size inner loop compiles to NEON, two
/// boards per register (hand-written intrinsics measured no faster, so there are none).
pub fn legal_moves_batch(own: &[u64], opp: &[u64], out: &mut [u64]) {
    assert!(own.len() == opp.len() && own.len() == out.len());
    let (own_c, own_r) = own.as_chunks::<LANES>();
    let (opp_c, opp_r) = opp.as_chunks::<LANES>();
    let (out_c, out_r) = out.as_chunks_mut::<LANES>();
    for ((a, b), o) in own_c.iter().zip(opp_c).zip(out_c) {
        for i in 0..LANES {
            o[i] = legal_moves(a[i], b[i]);
        }
    }
    for ((a, b), o) in own_r.iter().zip(opp_r).zip(out_r) {
        *o = legal_moves(*a, *b);
    }
}

/// `out[i] = b[i].play(sq[i])`. Every move must be legal.
pub fn play_batch(b: &[Board], sq: &[u8], out: &mut [Board]) {
    assert!(b.len() == sq.len() && b.len() == out.len());
    for ((b, &s), o) in b.iter().zip(sq).zip(out) {
        *o = b.play(s as u32);
    }
}

/// Appends every (move, child) of `b` to `out` and returns how many were added.
/// Zero means no legal move: pass, or game over.
pub fn expand(b: Board, out: &mut Vec<(u8, Board)>) -> usize {
    let m = b.moves();
    out.extend(bits(m).map(|sq| (sq as u8, b.play(sq))));
    m.count_ones() as usize
}
