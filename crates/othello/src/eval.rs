//! What the tree search asks of a model, plus two stand-ins used until the model exists.
use crate::board::{bits, Board};
use crate::solver::stable_discs;

/// Scores a batch of positions, each seen from its side to move.
///
/// `policy`: one logit per square (a1 = 0). Only legal squares are read, softmax is applied
/// by the search over the legal moves. The search never asks about a position without a move.
/// `value`: expected final disc difference for the side to move, -64 to 64.
pub trait Evaluator {
    fn eval_batch(&self, boards: &[Board], policy: &mut [[f32; 64]], value: &mut [f32]);

    /// True when the model exports a dedicated disc-margin head (`d_hat`) alongside `value` (`v_win`).
    fn has_margin(&self) -> bool { false }

    /// Evaluates `(policy, value, margin)`. Defaults to copying `value` into `margin`.
    fn eval_batch_dual(
        &self,
        boards: &[Board],
        policy: &mut [[f32; 64]],
        value: &mut [f32],
        margin: &mut [f32],
    ) {
        self.eval_batch(boards, policy, value);
        margin.copy_from_slice(value);
    }

    /// Optional single-worker queue. CPU and multi-worker searches stay synchronous.
    fn pipeline(&self) -> Option<Box<dyn Pipeline + '_>> { None }
}

/// Submit copies its inputs before returning. Each slot is finished exactly once
/// before reuse, in FIFO order, with output slices matching the submitted length.
pub trait Pipeline {
    fn slots(&self) -> usize;
    /// True when finished slots populate a dedicated disc-margin head (`d_hat`).
    fn has_margin(&self) -> bool { false }
    /// A completed result for this exact side-to-move position, if cached.
    fn lookup(&self, _b: Board) -> Option<(&[f32; 64], f32)> { None }
    fn submit(&mut self, slot: usize, boards: &[Board]);
    fn finish(&mut self, slot: usize, policy: &mut [[f32; 64]], value: &mut [f32]);
    fn finish_dual(
        &mut self,
        slot: usize,
        policy: &mut [[f32; 64]],
        value: &mut [f32],
        margin: &mut [f32],
    ) {
        self.finish(slot, policy, value);
        margin.copy_from_slice(value);
    }
}

/// Knows nothing: every move alike, every position even.
pub struct Uniform;

impl Evaluator for Uniform {
    fn eval_batch(&self, _: &[Board], policy: &mut [[f32; 64]], value: &mut [f32]) {
        policy.fill([0.0; 64]);
        value.fill(0.0);
    }
}

/// PLACEHOLDER with hand-set weights: mobility, frontier, corners, stable discs.
pub struct Heuristic;

const CORNERS: u64 = 0x8100_0000_0000_0081;
/// Diagonal neighbours of a1, h1, a8, h8, in the order of [`CORNER`].
const X_SQUARES: [u64; 4] = [1 << 9, 1 << 14, 1 << 49, 1 << 54];
const CORNER: [u64; 4] = [1, 1 << 7, 1 << 56, 1 << 63];

/// Empty squares next to `discs`: where the other side may move later.
fn frontier(discs: u64, empty: u64) -> u32 {
    let row = discs | (discs << 1 & !0x0101_0101_0101_0101) | (discs >> 1 & !0x8080_8080_8080_8080);
    ((row | row << 8 | row >> 8) & empty).count_ones()
}

/// X-squares held next to a corner that is still empty.
fn loose_x(discs: u64, empty: u64) -> u32 {
    X_SQUARES.iter().zip(CORNER).filter(|(x, c)| *x & discs != 0 && c & empty != 0).count() as u32
}

fn estimate(b: Board) -> f32 {
    let diff = |f: &dyn Fn(Board) -> u32| f(b) as f32 - f(b.pass()) as f32;
    let empty = b.empties();
    let v = 1.0 * diff(&|b| b.moves().count_ones())
        + 0.5 * diff(&|b| frontier(b.opp, empty))
        + 6.0 * diff(&|b| (b.own & CORNERS).count_ones())
        + 1.0 * diff(&|b| stable_discs(b.own, b.opp).count_ones())
        - 3.0 * diff(&|b| loose_x(b.own, empty));
    v.clamp(-64.0, 64.0)
}

impl Evaluator for Heuristic {
    fn eval_batch(&self, boards: &[Board], policy: &mut [[f32; 64]], value: &mut [f32]) {
        for ((b, p), v) in boards.iter().zip(policy).zip(value) {
            *v = estimate(*b);
            p.fill(0.0);
            for sq in bits(b.moves()) {
                p[sq as usize] = -0.15 * estimate(b.play(sq));
            }
        }
    }
}
