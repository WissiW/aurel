//! Endgame: one resident tree worker races the remaining CPU proof workers.
//! PUCT tree search: one shared tree, several workers, leaves scored in batches by an
//! [`Evaluator`], positions near the end settled by the exact solver.
//!
//! The thread that answers never waits for a worker: at the deadline it reads the best move
//! from the tree and returns, and a late worker is only waited for before the next search.
use crate::fast_solver::{FastSolver, Race, SolverHints};
use othello::board::{bits, Board};
use othello::clock::{Budget, Clock};
use othello::eval::{Evaluator, Heuristic};
use othello::solver::{Limits, Solver};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub type Model = Arc<dyn Evaluator + Send + Sync>;
pub mod fixed;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub threads: usize,
    /// Leaves under way in the tree at the same time, shared out over the workers: each
    /// evaluator call gets `batch / threads` positions, fewer while the tree is young.
    /// For an opt-in single-writer pipeline this is the cap *per slot*.
    pub batch: usize,
    /// Per-call cap enforced by `Batcher::new(..., cap)` so race workers never exceed `cap`.
    pub max_eval_batch: usize,
    /// Tree capacity in nodes (24 bytes each, allocated twice).
    pub tree_nodes: usize,
    /// Empties from which leaves are solved; `None` picks it from the clock.
    pub handoff: Option<u32>,
    /// Race the tree with root proofs from this depth (0 disables).
    pub exact_empties: u32,
    pub mpc: bool,
    pub cpuct: f32,
    /// How much worse than its parent an unvisited move is assumed to be.
    pub fpu: f32,
    /// Discs that count as a clear win: value = tanh(discs / scale).
    pub scale: f32,
    /// Weight of a visit still under way, counted as a loss.
    pub vloss: f32,
    /// Root-centered dynamic disc utility + decoupled `inflight` virtual visits + minimax-blended internal backup.
    pub dyn_utility: bool,
    /// Batched GPU 4-ply adversarial shortlist verification (`24ms` PUCT + `8ms` shortlist) on midgame roots.
    pub shortlist_4ply: bool,
    /// Canonical D4-quotient keys + inverse policy permutation in `EvalCache` (8x symmetry sharing).
    pub d4_cache: bool,
    /// Lock-free transposition value & proof table (`StateTT`) sharing move-order refutations and exact proofs with zero PUCT edge bias.
    pub tt_dag: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            threads: 1,
            batch: 128,
            max_eval_batch: usize::MAX,
            tree_nodes: 1 << 24,
            handoff: None,
            exact_empties: 24,
            mpc: true,
            cpuct: 1.25,
            fpu: 0.15,
            scale: 8.5,
            vloss: 1.0,
            dyn_utility: false,
            shortlist_4ply: false,
            d4_cache: false,
            tt_dag: false,
        }
    }
}

/// Monotone bracketed Newton+bisection inverse of `0.75 * tanh(d/8.5) + 0.25 * tanh(d/3.5)` on `[-24, +24]`.
#[inline]
pub(crate) fn invert_win_utility(v: f32) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    let f_hi = 0.75 * (24.0f32 / 8.5).tanh() + 0.25 * (24.0f32 / 3.5).tanh();
    if v >= f_hi {
        return 24.0;
    }
    if v <= -f_hi {
        return -24.0;
    }
    let (mut lo, mut hi) = (-24.0f32, 24.0f32);
    let mut d = (8.5 * 0.5 * ((1.0 + v) / (1.0 - v)).ln()).clamp(lo, hi);
    for _ in 0..6 {
        let t1 = (d / 8.5).tanh();
        let t2 = (d / 3.5).tanh();
        let err = (0.75 * t1 + 0.25 * t2) - v;
        if err.abs() < 1e-6 {
            break;
        }
        if err < 0.0 {
            lo = lo.max(d);
        } else {
            hi = hi.min(d);
        }
        let df = (0.75 / 8.5) * (1.0 - t1 * t1) + (0.25 / 3.5) * (1.0 - t2 * t2);
        let cand = d - err / df.max(1e-6);
        d = if cand <= lo || cand >= hi {
            0.5 * (lo + hi)
        } else {
            cand
        };
    }
    d
}

/// Lock-free, zero-`unsafe` bounded transposition evaluation cache (`aarch64` & `x86_64` safe).
const CACHE_SLOTS: usize = 1 << 16; // 65,536 entries * 320 B = 20 MiB (fits inside 96 MiB 3D V-Cache!)

#[repr(align(64))]
struct CacheSlot {
    seq: AtomicU64,
    words: [AtomicU64; 36],
}

impl Default for CacheSlot {
    fn default() -> Self {
        Self {
            seq: AtomicU64::new(0),
            words: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }
}

#[inline(always)]
const fn bb_flip_h(mut x: u64) -> u64 {
    x = ((x >> 1) & 0x5555_5555_5555_5555) | ((x & 0x5555_5555_5555_5555) << 1);
    x = ((x >> 2) & 0x3333_3333_3333_3333) | ((x & 0x3333_3333_3333_3333) << 2);
    ((x >> 4) & 0x0f0f_0f0f_0f0f_0f0f) | ((x & 0x0f0f_0f0f_0f0f_0f0f) << 4)
}

#[inline(always)]
const fn bb_transpose(mut x: u64) -> u64 {
    let mut t = (x ^ (x >> 7)) & 0x00aa_00aa_00aa_00aa;
    x = x ^ t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000_cccc_0000_cccc;
    x = x ^ t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x0000_0000_f0f0_f0f0;
    x ^ t ^ (t << 28)
}

#[inline(always)]
const fn d4_all8(x: u64) -> [u64; 8] {
    let x_h = bb_flip_h(x);
    let t = bb_transpose(x);
    let t_h = bb_flip_h(t);
    [
        x,
        x.swap_bytes(),
        x_h,
        x_h.swap_bytes(),
        t,
        t.swap_bytes(),
        t_h,
        t_h.swap_bytes(),
    ]
}

const fn build_d4_sq_table() -> [[u8; 64]; 8] {
    let mut tbl = [[0u8; 64]; 8];
    let mut sq = 0usize;
    while sq < 64 {
        let all = d4_all8(1u64 << sq);
        let mut s = 0usize;
        while s < 8 {
            tbl[s][sq] = all[s].trailing_zeros() as u8;
            s += 1;
        }
        sq += 1;
    }
    tbl
}

const D4_SQ: [[u8; 64]; 8] = build_d4_sq_table();

#[inline(always)]
fn d4_canonicalize(b: Board) -> (Board, usize) {
    let owns = d4_all8(b.own);
    let opps = d4_all8(b.opp);
    let mut best_sym = 0usize;
    let mut best_own = owns[0];
    let mut best_opp = opps[0];
    for sym in 1..8 {
        let ow = owns[sym];
        let op = opps[sym];
        if (ow, op) < (best_own, best_opp) {
            best_own = ow;
            best_opp = op;
            best_sym = sym;
        }
    }
    (Board { own: best_own, opp: best_opp }, best_sym)
}

pub(crate) struct EvalCache {
    mask: usize,
    d4_canon: bool,
    epoch: AtomicU32,
    slots: Box<[CacheSlot]>,
}

impl EvalCache {
    #[allow(dead_code)]
    pub(crate) fn new(cap_pow2: usize) -> Self {
        Self::new_with_d4(cap_pow2, false)
    }

    pub(crate) fn new_with_d4(cap_pow2: usize, d4_canon: bool) -> Self {
        let cap = cap_pow2.next_power_of_two().max(64);
        Self {
            mask: cap - 1,
            d4_canon,
            epoch: AtomicU32::new(1),
            slots: std::iter::repeat_with(CacheSlot::default).take(cap).collect(),
        }
    }

    #[inline(always)]
    fn hash(b: Board) -> usize {
        let h = b
            .own
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ b.opp.wrapping_mul(0xbf58_476d_1ce4_e5b9).rotate_left(31);
        let h = (h ^ (h >> 30)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (h ^ (h >> 31)) as usize
    }

    pub(crate) fn clear(&self) {
        let nxt = self.epoch.fetch_add(1, Release).wrapping_add(1);
        if nxt == 0 {
            self.epoch.store(1, Release);
        }
    }

    pub(crate) fn insert(&self, pos: Board, policy: &[f32; 64], value: f32) -> bool {
        self.insert_dual(pos, policy, value, value)
    }

    pub(crate) fn insert_dual(
        &self,
        pos: Board,
        policy: &[f32; 64],
        value: f32,
        margin: f32,
    ) -> bool {
        let (key, sym) = if self.d4_canon {
            d4_canonicalize(pos)
        } else {
            (pos, 0)
        };
        let ep = self.epoch.load(Acquire);
        let slot = &self.slots[Self::hash(key) & self.mask];
        let v = slot.seq.load(Relaxed);
        if v & 1 != 0
            || v >= u64::MAX - 2
            || slot.seq.compare_exchange(v, v + 1, Acquire, Relaxed).is_err()
        {
            return false;
        }
        let mut pol_canon = [0.0f32; 64];
        if sym == 0 {
            pol_canon = *policy;
        } else {
            let map = &D4_SQ[sym];
            for i in 0..64 {
                pol_canon[map[i] as usize] = policy[i];
            }
        }
        std::sync::atomic::fence(Release);
        slot.words[0].store(key.own, Relaxed);
        slot.words[1].store(key.opp, Relaxed);
        slot.words[2].store(u64::from(value.to_bits()) | (u64::from(ep) << 32), Relaxed);
        slot.words[35].store(u64::from(margin.to_bits()), Relaxed);
        for pair in 0..32 {
            let lo = u64::from(pol_canon[2 * pair].to_bits());
            let hi = u64::from(pol_canon[2 * pair + 1].to_bits()) << 32;
            slot.words[3 + pair].store(lo | hi, Relaxed);
        }
        slot.seq.store(v + 2, Release);
        true
    }

    pub(crate) fn get(&self, pos: Board) -> Option<([f32; 64], f32)> {
        self.get_dual(pos).map(|(p, v, _)| (p, v))
    }

    pub(crate) fn get_dual(&self, pos: Board) -> Option<([f32; 64], f32, f32)> {
        let (key, sym) = if self.d4_canon {
            d4_canonicalize(pos)
        } else {
            (pos, 0)
        };
        let ep = self.epoch.load(Acquire);
        let slot = &self.slots[Self::hash(key) & self.mask];
        let v = slot.seq.load(Acquire);
        if v == 0 || v & 1 != 0 {
            return None;
        }
        let own = slot.words[0].load(Relaxed);
        let opp = slot.words[1].load(Relaxed);
        let meta = slot.words[2].load(Relaxed);
        if own != key.own || opp != key.opp || (meta >> 32) as u32 != ep {
            std::sync::atomic::fence(Acquire);
            return None;
        }
        let mar_bits = slot.words[35].load(Relaxed) as u32;
        let packed: [u64; 32] = std::array::from_fn(|i| slot.words[3 + i].load(Relaxed));
        std::sync::atomic::fence(Acquire);
        if slot.seq.load(Relaxed) != v {
            return None;
        }
        let mut pol_canon = [0.0f32; 64];
        for pair in 0..32 {
            let w = packed[pair];
            pol_canon[2 * pair] = f32::from_bits(w as u32);
            pol_canon[2 * pair + 1] = f32::from_bits((w >> 32) as u32);
        }
        let pol = if sym == 0 {
            pol_canon
        } else {
            let map = &D4_SQ[sym];
            std::array::from_fn(|i| pol_canon[map[i] as usize])
        };
        Some((pol, f32::from_bits(meta as u32), f32::from_bits(mar_bits)))
    }
}

/// 32-byte lock-free state slot (`2` slots = `1` 64-byte L3 cache line) storing unbiased completed
/// subtree outcomes (`w_sum / (ONE * n_real)`) and exact proofs (`proven` in top 2 bits of `n_prov`)
/// in `Board`'s own side-to-move perspective.
#[repr(C)]
#[derive(Default)]
struct StateSlot {
    own: AtomicU64,
    opp: AtomicU64,
    w_sum: AtomicI64,
    n_prov: AtomicU32,
    epoch: AtomicU32,
}

pub(crate) struct StateTT {
    mask: usize,
    epoch: AtomicU32,
    slots: Box<[StateSlot]>,
}

impl StateTT {
    pub(crate) fn new(cap_pow2: usize) -> Self {
        let cap = cap_pow2.next_power_of_two().max(64);
        Self {
            mask: cap - 1,
            epoch: AtomicU32::new(1),
            slots: std::iter::repeat_with(StateSlot::default).take(cap).collect(),
        }
    }

    pub(crate) fn bump_epoch(&self) {
        let nxt = self.epoch.fetch_add(1, Release).wrapping_add(1);
        if nxt == 0 || nxt >= (u32::MAX / 2 - 2) {
            for s in self.slots.iter() {
                s.epoch.store(0, Relaxed);
            }
            self.epoch.store(1, Release);
        }
    }

    #[inline(always)]
    fn base_idx(&self, b: Board) -> usize {
        (EvalCache::hash(b) & self.mask) & !1usize
    }

    #[inline(always)]
    pub(crate) fn lookup(&self, b: Board) -> Option<(f32, u32, u8)> {
        let live_ep = self.epoch.load(Acquire).wrapping_mul(2);
        let base = self.base_idx(b);
        for k in 0..2 {
            let s = &self.slots[base + k];
            if s.epoch.load(Acquire) == live_ep
                && s.own.load(Relaxed) == b.own
                && s.opp.load(Relaxed) == b.opp
            {
                let np = s.n_prov.load(Acquire);
                let n = np & 0x3fff_ffff;
                let prov = (np >> 30) as u8;
                let q = if n > 0 {
                    (s.w_sum.load(Relaxed) as f32 / (ONE * n as f32)).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                return Some((q, n, prov));
            }
        }
        None
    }

    #[inline(always)]
    fn claim_or_find(&self, b: Board) -> Option<&StateSlot> {
        let ep = self.epoch.load(Acquire);
        let live_ep = ep.wrapping_mul(2);
        let init_ep = live_ep - 1;
        let base = self.base_idx(b);
        for k in 0..2 {
            let s = &self.slots[base + k];
            if s.epoch.load(Acquire) == live_ep
                && s.own.load(Relaxed) == b.own
                && s.opp.load(Relaxed) == b.opp
            {
                return Some(s);
            }
        }
        for k in 0..2 {
            let s = &self.slots[base + k];
            let old = s.epoch.load(Relaxed);
            if old < init_ep {
                if s.epoch.compare_exchange(old, init_ep, Acquire, Relaxed).is_ok() {
                    s.own.store(b.own, Relaxed);
                    s.opp.store(b.opp, Relaxed);
                    s.w_sum.store(0, Relaxed);
                    s.n_prov.store(0, Relaxed);
                    s.epoch.store(live_ep, Release);
                    return Some(s);
                }
            } else if old == live_ep
                && s.own.load(Relaxed) == b.own
                && s.opp.load(Relaxed) == b.opp
            {
                return Some(s);
            }
        }
        None
    }

    #[inline(always)]
    pub(crate) fn record_backup(&self, b: Board, v_mover: f32) {
        if let Some(s) = self.claim_or_find(b) {
            let add = (v_mover.clamp(-1.0, 1.0) * ONE) as i64;
            s.w_sum.fetch_add(add, Relaxed);
            s.n_prov.fetch_add(1, Release);
        }
    }

    #[inline(always)]
    pub(crate) fn record_proven(&self, b: Board, prov: u8) {
        if prov == 0 {
            return;
        }
        if let Some(s) = self.claim_or_find(b) {
            let bits = (prov as u32 & 3) << 30;
            let _ = s.n_prov.try_update(Release, Relaxed, |np| {
                Some((np & 0x3fff_ffff) | bits)
            });
        }
    }
}

/// How a move was chosen.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum Source {
    /// Only one legal move.
    #[default]
    Forced,
    /// No search was possible in time: known tree, else the best looking move.
    Late,
    Tree,
    /// Result (not the score) proven inside the tree.
    Proven,
    /// Final score proven by the solver.
    Exact(i32),
    /// Selective score or WDL bound, never a proof.
    #[allow(dead_code)]
    MPC(i32),
    /// Won, with at least this score.
    Win(i32),
}

/// What happened during the last move.
#[derive(Clone, Copy, Debug, Default)]
pub struct Report {
    pub empties: u32,
    pub source: Source,
    pub elapsed: Duration,
    /// Time in tree search only.
    pub tree_time: Duration,
    /// Descents of the tree.
    pub playouts: u64,
    /// Positions given to the evaluator, and calls made.
    pub evals: u64,
    pub batches: u64,
    pub gpu_launches: u64,
    /// Successful new parent expansions (including passes), not children allocated.
    pub expanded: u64,
    /// Sum of worker wall times in evaluator calls, not GPU kernel time. For
    /// pipelines this counts submission and retirement, not overlapped tree work.
    pub eval_time: Duration,
    /// Includes root and leaf solver calls, also summed across workers.
    pub solve_time: Duration,
    /// Leaves solved exactly, and the number of empties from which they were.
    pub solves: u64,
    pub cache_hits: u64,
    pub tt_hits: u64,
    pub wave_dups: u64,
    pub dedup_saved: u64,
    pub handoff: u32,
    /// Visits inherited from the previous move.
    pub reused: u32,
    pub nodes: usize,
    /// Top-4 root children `(mv, visits, round(q * 1000))` for Step 0 visit-recall diagnostics.
    pub top4: [(u8, u32, i32); 4],
    pub top4_len: u8,
}

const NEW: u8 = 0;
const BUSY: u8 = 1;
const EXPANDED: u8 = 2;
const SETTLED: u8 = 3; // proven without children

/// Proven results, for the side to move at the node.
const LOSS: u8 = 1;
const DRAW: u8 = 2;
const WIN: u8 = 3;

const PASS: u8 = 64;
const ONE: f32 = (1 << 20) as f32;
const NO_BLEND: u32 = u32::MAX;

/// `n` and `w` belong to the move leading here: `w` is good for the side that made it.
#[repr(C)]
struct Node {
    w: AtomicI64,
    n: AtomicU32,
    inflight: AtomicU32,
    q_blend_bits: AtomicU32,
    prior: AtomicU32,
    first: AtomicU32,
    kids: AtomicU8,
    mv: AtomicU8,
    state: AtomicU8,
    proven: AtomicU8,
}

impl Node {
    fn empty() -> Node {
        Node {
            w: AtomicI64::new(0),
            n: AtomicU32::new(0),
            inflight: AtomicU32::new(0),
            q_blend_bits: AtomicU32::new(NO_BLEND),
            prior: AtomicU32::new(0),
            first: AtomicU32::new(0),
            kids: AtomicU8::new(0),
            mv: AtomicU8::new(0),
            state: AtomicU8::new(NEW),
            proven: AtomicU8::new(0),
        }
    }

    fn reset(&self, mv: u8, prior: f32) {
        self.w.store(0, Relaxed);
        self.n.store(0, Relaxed);
        self.inflight.store(0, Relaxed);
        self.q_blend_bits.store(NO_BLEND, Relaxed);
        self.prior.store(prior.to_bits(), Relaxed);
        self.kids.store(0, Relaxed);
        self.mv.store(mv, Relaxed);
        self.state.store(NEW, Relaxed);
        self.proven.store(0, Relaxed);
    }

    /// Mean result for the side that moved here; visits under way count as losses in legacy mode.
    #[inline(always)]
    fn q(&self, n: u32) -> f32 {
        self.w.load(Relaxed) as f32 / (ONE * n as f32)
    }

    /// Returns minimax-blended `Q` when `use_blend && n >= 24`, else raw `W / N`.
    #[inline(always)]
    fn q_effective(&self, n: u32, use_blend: bool) -> f32 {
        if use_blend && n >= 24 {
            let bits = self.q_blend_bits.load(Relaxed);
            if bits != NO_BLEND {
                let q = f32::from_bits(bits);
                if q.is_finite() {
                    return q;
                }
            }
        }
        self.q(n)
    }
}

struct Tree {
    nodes: Vec<Node>,
    len: AtomicUsize,
}

impl Tree {
    fn new(cap: usize) -> Tree {
        let mut nodes = Vec::with_capacity(cap);
        nodes.resize_with(cap, Node::empty);
        Tree { nodes, len: AtomicUsize::new(0) }
    }

    fn alloc(&self, n: usize) -> Option<usize> {
        if self.len.load(Relaxed) + n > self.nodes.len() {
            return None;
        }
        let i = self.len.fetch_add(n, Relaxed);
        (i + n <= self.nodes.len()).then_some(i)
    }

    fn used(&self) -> usize {
        self.len.load(Relaxed).min(self.nodes.len())
    }

    fn kids(&self, i: usize) -> std::ops::Range<usize> {
        let first = self.nodes[i].first.load(Relaxed) as usize;
        first..first + self.nodes[i].kids.load(Relaxed) as usize
    }

    /// Publishes the children of a node this thread has claimed. False when the tree is full.
    fn expand(&self, i: usize, moves: &[(f32, u8)]) -> bool {
        let Some(first) = self.alloc(moves.len()) else {
            self.nodes[i].state.store(NEW, Release);
            return false;
        };
        for (k, (prior, mv)) in moves.iter().enumerate() {
            self.nodes[first + k].reset(*mv, *prior);
        }
        self.nodes[i].first.store(first as u32, Relaxed);
        self.nodes[i].kids.store(moves.len() as u8, Relaxed);
        self.nodes[i].state.store(EXPANDED, Release);
        true
    }

    /// Copies what is worth keeping below `root` to the empty tree `to`, new root at 0.
    fn copy_to(&self, root: usize, to: &Tree, end: Instant) {
        let put = |from: usize, at: usize| {
            let (a, b) = (&self.nodes[from], &to.nodes[at]);
            b.w.store(a.w.load(Relaxed), Relaxed);
            b.n.store(a.n.load(Relaxed), Relaxed);
            b.inflight.store(0, Relaxed);
            b.q_blend_bits.store(a.q_blend_bits.load(Relaxed), Relaxed);
            b.prior.store(a.prior.load(Relaxed), Relaxed);
            b.first.store(a.first.load(Relaxed), Relaxed);
            b.kids.store(a.kids.load(Relaxed), Relaxed);
            b.mv.store(a.mv.load(Relaxed), Relaxed);
            b.state.store(a.state.load(Relaxed), Relaxed);
            b.proven.store(a.proven.load(Relaxed), Relaxed);
        };
        put(root, 0);
        let (mut i, mut len) = (0, 1);
        while i < len {
            // A large compaction runs on the answering thread. Discard a
            // partial copy rather than publishing stale child pointers.
            if i & 127 == 0 && Instant::now() >= end {
                to.nodes[0].reset(PASS, 1.0);
                to.len.store(1, Relaxed);
                return;
            }
            let n = &to.nodes[i];
            if n.state.load(Relaxed) == EXPANDED {
                let kids = to.kids(i);
                if i > 0 && n.proven.load(Relaxed) != 0 {
                    n.state.store(SETTLED, Relaxed);
                } else if (i > 0 && n.n.load(Relaxed) < KEEP) || len + kids.len() > to.nodes.len() / 2 {
                    n.state.store(NEW, Relaxed); // cheap to rebuild
                } else {
                    n.first.store(len as u32, Relaxed);
                    for k in kids {
                        put(k, len);
                        len += 1;
                    }
                }
            }
            i += 1;
        }
        to.len.store(len, Relaxed);
    }
}

/// Nodes with fewer visits lose their children when the tree is copied.
const KEEP: u32 = 8;

/// Running estimate of what one win/draw/loss proof costs, in microseconds.
struct SolveCost([AtomicU32; 65]);

impl SolveCost {
    /// Starts from the table in results/bench.txt (one thread, idle machine).
    fn new() -> Self {
        const SEEN: [f32; 7] = [1.6, 5.3, 22.8, 99.9, 420.3, 2290.1, 10669.2]; // 6, 8 .. 18
        SolveCost(std::array::from_fn(|e| {
            let c = match e {
                0..=6 => SEEN[0],
                7..=18 if e % 2 == 0 => SEEN[(e - 6) / 2],
                7..=18 => (SEEN[(e - 7) / 2] * SEEN[(e - 5) / 2]).sqrt(),
                _ => SEEN[6] * 2.2f32.powi(e as i32 - 18),
            };
            AtomicU32::new(c.to_bits())
        }))
    }

    fn get(&self, e: u32) -> f32 {
        f32::from_bits(self.0[e as usize].load(Relaxed))
    }

    fn learn(&self, e: u32, took: Duration, finished: bool) {
        let (old, us) = (self.get(e), took.as_secs_f32() * 1e6);
        if finished || us > old {
            self.0[e as usize].store((old + 0.02 * (us.min(20.0 * old) - old)).to_bits(), Relaxed);
        }
    }

    /// Largest number of empties at which this many proofs fit into the CPU time given.
    fn handoff(&self, cpu: Duration) -> u32 {
        let each = cpu.as_secs_f32() * 1e6 / PROOFS;
        (HANDOFF_MIN..=HANDOFF_MAX).rev().find(|e| self.get(*e) <= each).unwrap_or(HANDOFF_MIN)
    }
}

const PROOFS: f32 = 4000.0;
const HANDOFF_MIN: u32 = 6;
const HANDOFF_MAX: u32 = 16;

#[derive(Clone)]
enum Job {
    Idle,
    Quit,
    Search { root: usize, board: Board, end: Instant, handoff: u32, race: Option<Arc<Race>> },
    #[cfg(feature = "cuda")]
    RaceOnly { board: Board, race: Arc<Race> },
}

#[derive(Default)]
struct Counters {
    playouts: AtomicU64,
    evals: AtomicU64,
    batches: AtomicU64,
    solves: AtomicU64,
    cache_hits: AtomicU64,
    tt_hits: AtomicU64,
    expanded: AtomicU64,
    eval_ns: AtomicU64,
    solve_ns: AtomicU64,
}

struct Shared {
    cfg: Config,
    model: Model,
    cache: EvalCache,
    state_tt: StateTT,
    trees: [Tree; 2],
    current: AtomicUsize,
    /// Frozen root disc-margin baseline (`f32::to_bits`) in current `root` mover perspective.
    root_base_bits: AtomicU32,
    /// Solves leaves, called by all workers at once.
    leaf: Solver,
    root: FastSolver,
    cost: SolveCost,
    job: Mutex<(u64, Job)>,
    wake: Condvar,
    done_lock: Mutex<()>,
    done: Condvar,
    active: AtomicUsize,
    stop: AtomicBool,
    count: Counters,
}

/// Per-worker buffers.
struct Batch {
    boards: Vec<Board>,
    paths: Vec<Vec<usize>>,
    path_boards: Vec<Vec<Board>>,
    leaves: usize,
    limit: usize,
    /// Descents that met a leaf already waiting for its score.
    blocked: Vec<usize>,
    policy: Vec<[f32; 64]>,
    value: Vec<f32>,
    margin: Vec<f32>,
}

enum Step {
    Leaf,
    Blocked,
    Known,
}

impl Shared {
    #[inline(always)]
    pub(crate) fn wdl_only_for_empties(empties: u32) -> bool {
        empties >= 18
    }

    #[inline(always)]
    fn estimate_discs(&self, raw_val: f32, raw_mar: f32) -> f32 {
        if self.model.has_margin() {
            if raw_mar.is_finite() {
                raw_mar.clamp(-64.0, 64.0)
            } else {
                0.0
            }
        } else if self.cfg.scale <= 0.0 {
            invert_win_utility(raw_val)
        } else if raw_val.is_finite() {
            raw_val.clamp(-64.0, 64.0)
        } else {
            0.0
        }
    }

    #[inline(always)]
    fn leaf_utility(&self, raw_val: f32, raw_mar: f32, path_len: usize) -> f32 {
        if !self.cfg.dyn_utility {
            return self.cfg.utility(raw_val);
        }
        let d_root = f32::from_bits(self.root_base_bits.load(Relaxed));
        let d_base_leaf = if (path_len.saturating_sub(1)) % 2 == 0 {
            d_root
        } else {
            -d_root
        };
        let v_clean = if self.cfg.scale <= 0.0 {
            if raw_val.is_finite() { raw_val.clamp(-1.0, 1.0) } else { 0.0 }
        } else if raw_val.is_finite() {
            (raw_val / self.cfg.scale).tanh()
        } else {
            0.0
        };
        let d_est = self.estimate_discs(raw_val, raw_mar);
        (0.25 * v_clean + 0.75 * ((d_est - d_base_leaf) / 5.0).tanh()).clamp(-0.99, 0.99)
    }

    #[inline(always)]
    fn terminal_disc_utility_for_root(&self, root_disc_score: i32, d_root: f32) -> f32 {
        if !self.cfg.dyn_utility {
            return root_disc_score.signum() as f32;
        }
        if root_disc_score == 0 {
            return 0.0;
        }
        let s_sgn = root_disc_score.signum() as f32;
        let raw = 0.25 * s_sgn + 0.75 * (((root_disc_score as f32) - d_root) / 5.0).tanh();
        if root_disc_score > 0 {
            raw.clamp(0.10, 0.99)
        } else {
            raw.clamp(-0.99, -0.10)
        }
    }

    fn per_call(&self) -> usize {
        self.cfg.batch.div_ceil(self.cfg.threads)
    }

    fn tree_workers(&self, empties: u32, racing: bool) -> usize {
        if !racing || self.cfg.threads <= 1 {
            self.cfg.threads.max(1)
        } else if empties > 20 {
            (self.cfg.threads / 4).clamp(1, self.cfg.threads - 1)
        } else {
            (self.cfg.threads / 8).clamp(1, self.cfg.threads - 1)
        }
    }

    fn sync_race_proofs(&self, t: &Tree, root: usize, r: &Race) {
        if t.nodes[root].state.load(Acquire) != EXPANDED {
            return;
        }
        let loss_m = r.exact_loss_mask();
        let draw_m = r.exact_draw_mask();
        if (loss_m | draw_m) == 0 {
            return;
        }
        let mut changed = false;
        for k in t.kids(root) {
            let mv = t.nodes[k].mv.load(Relaxed);
            if mv >= PASS {
                continue;
            }
            let bit = 1u64 << mv;
            // Child mover WIN means root mover LOSS; child DRAW means root DRAW.
            let target = if (loss_m & bit) != 0 {
                WIN
            } else if (draw_m & bit) != 0 {
                DRAW
            } else {
                0
            };
            if target != 0
                && t.nodes[k]
                    .proven
                    .compare_exchange(0, target, Relaxed, Relaxed)
                    .is_ok()
            {
                changed = true;
            }
        }
        if changed {
            let (mut best, mut open) = (0, false);
            for k in t.kids(root) {
                match t.nodes[k].proven.load(Relaxed) {
                    0 => open = true,
                    p => best = best.max(4 - p),
                }
            }
            if best == WIN || !open {
                t.nodes[root].proven.store(best, Relaxed);
            }
        }
    }

    fn tree(&self) -> &Tree {
        &self.trees[self.current.load(Relaxed)]
    }

    fn finish_worker(&self) {
        if self.active.fetch_sub(1, AcqRel) == 1 {
            let _g = self.done_lock.lock().unwrap();
            self.done.notify_all();
        }
    }

    /// Pre-evaluates `[root] + [non-terminal mobile ply-1 children]` in a single batch into `EvalCache`
    /// while `active == 0` (zero workers active, zero fabricated node visits or altered PUCT priors).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fn warmstart_cold_root_cache(&self, b: Board) {
        let mobile_of = |x: Board| -> Option<Board> {
            if x.moves() != 0 {
                Some(x)
            } else {
                let p = x.pass();
                (p.moves() != 0).then_some(p)
            }
        };
        let cap = self.cfg.max_eval_batch.max(1);
        let moves = b.moves();
        let mut todo: Vec<Board> = Vec::with_capacity((1 + moves.count_ones() as usize).min(cap));
        let mut push_uncached = |mb: Board| {
            if todo.len() < cap && !todo.contains(&mb) && self.cache.get(mb).is_none() {
                todo.push(mb);
            }
        };
        if let Some(mb_r) = mobile_of(b) {
            push_uncached(mb_r);
        }
        for sq in bits(moves) {
            if let Some(mb_c) = mobile_of(b.play(sq)) {
                push_uncached(mb_c);
            }
        }
        if todo.is_empty() {
            return;
        }
        let n = todo.len();
        let mut pol = vec![[0.0f32; 64]; n];
        let mut val = vec![0.0f32; n];
        let mut mar = vec![0.0f32; n];
        let t0 = Instant::now();
        if self.model.has_margin() {
            self.model.eval_batch_dual(&todo, &mut pol, &mut val, &mut mar);
        } else {
            self.model.eval_batch(&todo, &mut pol, &mut val);
            mar.copy_from_slice(&val);
        }
        self.count.eval_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        self.count.evals.fetch_add(n as u64, Relaxed);
        self.count.batches.fetch_add(1, Relaxed);
        for i in 0..n {
            let _ = self.cache.insert_dual(todo[i], &pol[i], val[i], mar[i]);
        }
    }

    fn worker(&self, id: usize) {
        let mut seen = 0;
        let min_race_tw = (self.cfg.threads / 8).max(1);
        let max_race_tw = (self.cfg.threads / 4).max(1);
        let capacity = if id < max_race_tw {
            self.cfg
                .batch
                .div_ceil(min_race_tw)
                .min(self.cfg.max_eval_batch)
                .max(self.per_call())
        } else {
            self.per_call()
        };
        let new_batch = || Batch {
            boards: Vec::with_capacity(capacity),
            paths: vec![Vec::new(); capacity],
            path_boards: vec![Vec::new(); capacity],
            leaves: 0,
            limit: self.per_call(),
            blocked: Vec::new(),
            policy: vec![[0.0; 64]; capacity],
            value: vec![0.0; capacity],
            margin: vec![0.0; capacity],
        };
        let mut ring = vec![new_batch()];
        loop {
            let job = {
                let g = self.wake.wait_while(self.job.lock().unwrap(), |j| j.0 == seen).unwrap();
                seen = g.0;
                g.1.clone()
            };
            match job {
                Job::Quit => return,
                Job::Search { root, board, end, handoff, race } => {
                    if self.cfg.threads == 1 {
                        let tree_end = if race.is_some() {
                            let now = Instant::now();
                            now + end.saturating_duration_since(now) / 4
                        } else {
                            end
                        };
                        let req_limit = if race.is_some() { capacity } else { self.per_call() };
                        if let Some(mut queue) = self.model.pipeline() {
                            assert!((1..=4).contains(&queue.slots()));
                            ring.resize_with(queue.slots(), new_batch);
                            for slot in &mut ring {
                                slot.limit = req_limit;
                            }
                            self.pipelined(root, board, tree_end, handoff, &mut ring, &mut *queue);
                        } else {
                            ring[0].limit = req_limit;
                            self.search(root, board, tree_end, handoff, &mut ring[0], race.as_deref());
                        }
                        if let Some(r) = race {
                            let start = Instant::now();
                            self.root.worker(&r, board, 0, &self.stop);
                            self.count.solve_ns.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
                            if r.exact().is_some_and(|p| !p.selective)
                                || r.wdl().is_some_and(|w| !w.selective && w.score >= 0 && w.best.is_some())
                            {
                                self.stop.store(true, Relaxed);
                            }
                        }
                    } else {
                        let tw = self.tree_workers(board.empty_count(), race.is_some());
                        if id < tw {
                            let req_limit = if race.is_some() {
                                let race_wave = if cfg!(feature = "cuda") { 336usize } else { 16usize };
                                capacity.min(race_wave.div_ceil(tw)).max(1)
                            } else {
                                self.per_call()
                            };
                            ring[0].limit = req_limit;
                            self.search(root, board, end, handoff, &mut ring[0], race.as_deref());
                    } else if let Some(r) = race {
                        let start = Instant::now();
                        self.root.worker(&r, board, id - tw, &self.stop);
                        self.count.solve_ns.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
                        if r.exact().is_some_and(|p| !p.selective)
                            || r.wdl().is_some_and(|w| !w.selective && w.score >= 0 && w.best.is_some())
                        {
                            self.stop.store(true, Relaxed);
                        }
                    }
                    }
                }
                #[cfg(feature = "cuda")]
                Job::RaceOnly { board, race } => {
                    let start = Instant::now();
                    self.root.worker(&race, board, id, &self.stop);
                    self.count.solve_ns.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
                    if race.exact().is_some_and(|p| !p.selective)
                        || race.wdl().is_some_and(|w| !w.selective && w.score >= 0 && w.best.is_some())
                    {
                        self.stop.store(true, Relaxed);
                    }
                }
                _ => continue,
            }
            self.finish_worker();
        }
    }

    fn search(&self, root: usize, board: Board, end: Instant, handoff: u32, b: &mut Batch, race: Option<&Race>) {
        let t = self.tree();
        let top = &t.nodes[root];
        while !self.stop.load(Relaxed) && Instant::now() < end && top.proven.load(Relaxed) == 0 {
            if let Some(r) = race {
                self.sync_race_proofs(t, root, r);
                if top.proven.load(Relaxed) != 0 {
                    break;
                }
            }
            let known = self.collect::<false>(root, board, end, handoff, b, None);
            let n = b.leaves;
            if n > 0 {
                let start = Instant::now();
                if self.model.has_margin() {
                    self.model.eval_batch_dual(
                        &b.boards,
                        &mut b.policy[..n],
                        &mut b.value[..n],
                        &mut b.margin[..n],
                    );
                } else {
                    self.model.eval_batch(&b.boards, &mut b.policy[..n], &mut b.value[..n]);
                    b.margin[..n].copy_from_slice(&b.value[..n]);
                }
                self.count.eval_ns.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
                self.publish::<false>(b);
            }
            self.count.playouts.fetch_add(known as u64, Relaxed);
            self.unblock::<false>(b);
        }
    }

    // One writer, same tree. Keep BUSY leaves and virtual losses until their
    // scores arrive. Retire on a stall (even a one-branch root must progress),
    // on a full ring, and before acknowledging stop or any new job.
    fn pipelined(&self, root: usize, board: Board, end: Instant, handoff: u32,
                 ring: &mut [Batch], queue: &mut dyn othello::eval::Pipeline) {
        let top = &self.tree().nodes[root];
        let (mut head, mut live) = (0, 0);
        loop {
            let stop = self.stop.load(Relaxed) || Instant::now() >= end || top.proven.load(Relaxed) != 0;
            if !stop && live < ring.len() {
                let slot = (head + live) % ring.len();
                let b = &mut ring[slot];
                let known = self.collect::<true>(root, board, end, handoff, b, Some(queue));
                self.count.playouts.fetch_add(known as u64, Relaxed);
                self.unblock::<true>(b);
                if b.leaves != 0 {
                    let start = Instant::now();
                    queue.submit(slot, &b.boards);
                    self.count.eval_ns.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
                    live += 1;
                    continue;
                }
                if live == 0 { continue; }
            }
            if live == 0 { break; }
            let b = &mut ring[head];
            let n = b.leaves;
            let start = Instant::now();
            if queue.has_margin() {
                queue.finish_dual(head, &mut b.policy[..n], &mut b.value[..n], &mut b.margin[..n]);
            } else {
                queue.finish(head, &mut b.policy[..n], &mut b.value[..n]);
                b.margin[..n].copy_from_slice(&b.value[..n]);
            }
            self.count.eval_ns.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
            self.publish::<true>(b);
            head = (head + 1) % ring.len();
            live -= 1;
        }
    }

    fn collect<const SOLO: bool>(&self, root: usize, board: Board, end: Instant, handoff: u32,
                                 b: &mut Batch, queue: Option<&dyn othello::eval::Pipeline>) -> usize {
        // Keep the original quarter-visit cap for synchronous workers. Ramp up
        // a fresh pipeline faster to avoid serialising tiny GPU calls.
        let visits = self.tree().nodes[root].n.load(Relaxed) as usize;
        let room = if SOLO || b.limit > self.per_call() {
            visits
        } else if visits >= 16 {
            visits / (2 * self.cfg.threads)
        } else {
            visits / (4 * self.cfg.threads)
        };
        let want = room.clamp(1, b.limit);
        b.leaves = 0;
        b.boards.clear();
        let (mut blocked, mut known) = (0, 0);
        let solves = self.count.solves.load(Relaxed);
        while b.leaves < want && blocked <= want / 4 && known < 64 {
            match self.descend::<SOLO>(root, board, end, handoff, b) {
                Step::Leaf => {
                    let pos = b.boards[b.leaves];
                    if let Some((ref policy, value, margin)) = self
                        .cache
                        .get_dual(pos)
                        .or_else(|| queue.and_then(|q| q.lookup(pos).map(|(p, v)| (*p, v, v))))
                    {
                        let path = &b.paths[b.leaves];
                        let path_b = &b.path_boards[b.leaves];
                        let t = self.tree();
                        let leaf = *path.last().unwrap();
                        if self.cfg.tt_dag && path.len() > 1 {
                            if let Some((q_tt, n_tt, p_tt)) = self.state_tt.lookup(pos) {
                                if p_tt != 0 {
                                    t.nodes[leaf].proven.store(p_tt, Relaxed);
                                    t.nodes[leaf].state.store(SETTLED, Release);
                                    self.spread_proof_tt(t, path, path_b);
                                    self.cfg.backup::<SOLO>(t, path, p_tt as f32 - 2.0);
                                    self.count.cache_hits.fetch_add(1, Relaxed);
                                    self.count.tt_hits.fetch_add(1, Relaxed);
                                    known += 1;
                                    b.boards.pop();
                                    continue;
                                }
                                if n_tt >= 2 {
                                    let ok = Config::expand(t, leaf, pos, policy);
                                    let u_net = self.leaf_utility(value, margin, path.len());
                                    let w_tt = (n_tt as f32) / (n_tt as f32 + 4.0);
                                    let u = (1.0 - w_tt) * u_net + w_tt * q_tt;
                                    self.cfg.backup::<SOLO>(t, path, u);
                                    self.count.expanded.fetch_add(ok as u64, Relaxed);
                                    self.count.cache_hits.fetch_add(1, Relaxed);
                                    self.count.tt_hits.fetch_add(1, Relaxed);
                                    known += 1;
                                    b.boards.pop();
                                    continue;
                                }
                            }
                        }
                        let ok = Config::expand(t, leaf, pos, policy);
                        let u = self.leaf_utility(value, margin, path.len());
                        self.cfg.backup::<SOLO>(t, path, u);
                        self.count.expanded.fetch_add(ok as u64, Relaxed);
                        self.count.cache_hits.fetch_add(1, Relaxed);
                        known += 1;
                        b.boards.pop();
                    } else {
                        b.leaves += 1;
                    }
                }
                Step::Blocked => blocked += 1,
                Step::Known => {
                    known += 1;
                    // Do not let waiting leaves hang while slow proofs are running.
                    if self.stop.load(Relaxed) || self.count.solves.load(Relaxed) > solves + 4 * self.cfg.threads as u64 {
                        break;
                    }
                }
            }
        }
        known
    }

    fn publish<const SOLO: bool>(&self, b: &Batch) {
        let t = self.tree();
        let n = b.leaves;
        let mut expanded = 0;
        for i in 0..n {
            let leaf = *b.paths[i].last().unwrap();
            let _ = self.cache.insert_dual(b.boards[i], &b.policy[i], b.value[i], b.margin[i]);
            expanded += Config::expand(t, leaf, b.boards[i], &b.policy[i]) as u64;
            let u = self.leaf_utility(b.value[i], b.margin[i], b.paths[i].len());
            self.backup_fresh::<SOLO>(t, &b.paths[i], &b.path_boards[i], u);
        }
        self.count.expanded.fetch_add(expanded, Relaxed);
        self.count.evals.fetch_add(n as u64, Relaxed);
        self.count.batches.fetch_add(1, Relaxed);
        self.count.playouts.fetch_add(n as u64, Relaxed);
    }

    fn unblock<const SOLO: bool>(&self, b: &mut Batch) {
        let t = self.tree();
        if self.cfg.dyn_utility {
            for i in b.blocked.drain(..) {
                t.nodes[i].inflight.fetch_sub(1, Relaxed);
            }
            return;
        }
        let loss = (self.cfg.vloss * ONE) as i64;
        for i in b.blocked.drain(..) {
            let node = &t.nodes[i];
            if SOLO {
                node.n.store(node.n.load(Relaxed) - 1, Relaxed);
                node.w.store(node.w.load(Relaxed) + loss, Relaxed);
            } else {
                node.n.fetch_sub(1, Relaxed);
                node.w.fetch_add(loss, Relaxed);
            }
        }
    }

    /// Walks from the root to a leaf, marking the path as under way.
    fn descend<const SOLO: bool>(&self, root: usize, mut board: Board, end: Instant, handoff: u32, b: &mut Batch) -> Step {
        let t = self.tree();
        let dyn_u = self.cfg.dyn_utility;
        let loss = (self.cfg.vloss * ONE) as i64;
        let path = &mut b.paths[b.leaves];
        let path_b = &mut b.path_boards[b.leaves];
        path.clear();
        path_b.clear();
        let mut i = root;
        loop {
            let node = &t.nodes[i];
            path.push(i);
            path_b.push(board);
            if dyn_u {
                node.inflight.fetch_add(1, Relaxed);
            } else if SOLO {
                node.n.store(node.n.load(Relaxed) + 1, Relaxed);
                node.w.store(node.w.load(Relaxed) - loss, Relaxed);
            } else {
                node.n.fetch_add(1, Relaxed);
                node.w.fetch_sub(loss, Relaxed);
            }
            let proven = node.proven.load(Relaxed);
            if proven != 0 && i != root {
                self.cfg.backup::<SOLO>(t, path, proven as f32 - 2.0);
                return Step::Known;
            }
            if self.cfg.tt_dag && i != root {
                if let Some((_, _, p_tt)) = self.state_tt.lookup(board) {
                    if p_tt != 0 {
                        node.proven.store(p_tt, Relaxed);
                        self.spread_proof_tt(t, path, path_b);
                        self.cfg.backup::<SOLO>(t, path, p_tt as f32 - 2.0);
                        self.count.tt_hits.fetch_add(1, Relaxed);
                        return Step::Known;
                    }
                }
            }
            if node.state.load(Acquire) == EXPANDED {
                i = self.cfg.select(t, i);
                let mv = t.nodes[i].mv.load(Relaxed);
                board = if mv == PASS { board.pass() } else { board.play(mv as u32) };
                continue;
            }
            if node.state.compare_exchange(NEW, BUSY, Acquire, Relaxed).is_err() {
                let st = node.state.load(Acquire);
                if st == EXPANDED || (i != root && st == SETTLED) {
                    // Finished between the two looks: undo this step and read it again.
                    path.pop();
                    path_b.pop();
                    if dyn_u {
                        node.inflight.fetch_sub(1, Relaxed);
                    } else {
                        node.n.fetch_sub(1, Relaxed);
                        node.w.fetch_add(loss, Relaxed);
                    }
                    continue;
                }
                b.blocked.extend_from_slice(path);
                return Step::Blocked;
            }
            let result = if board.moves() == 0 {
                if board.pass().moves() != 0 {
                    if t.expand(i, &[(1.0, PASS)]) {
                        self.count.expanded.fetch_add(1, Relaxed);
                        i = t.kids(i).start;
                        board = board.pass();
                        continue;
                    }
                    // Tree full: count the visit as even.
                    self.cfg.backup::<SOLO>(t, path, 0.0);
                    return Step::Known;
                }
                Some(board.final_score())
            } else if i != root && board.empty_count() <= handoff {
                let start = Instant::now();
                let r = self.leaf.solve_window(board, -1, 1, Limits { deadline: Some(end), stop: Some(&self.stop) });
                let elapsed = start.elapsed();
                self.count.solve_ns.fetch_add(elapsed.as_nanos() as u64, Relaxed);
                self.cost.learn(board.empty_count(), elapsed, r.is_some());
                self.count.solves.fetch_add(r.is_some() as u64, Relaxed);
                r.map(|r| r.score)
            } else {
                None
            };
            let Some(score) = result else {
                b.boards.push(board);
                return Step::Leaf;
            };
            let proven = (score.signum() + 2) as u8;
            node.proven.store(proven, Relaxed);
            node.state.store(SETTLED, Release);
            if self.cfg.tt_dag {
                self.state_tt.record_proven(board, proven);
            }
            self.spread_proof_tt(t, path, path_b);
            self.backup_fresh::<SOLO>(t, path, path_b, score.signum() as f32);
            return Step::Known;
        }
    }
}

// Identical PUCT, masked priors and virtual-loss backup for both search drivers.
impl Config {
    fn select(&self, t: &Tree, i: usize) -> usize {
        let parent = &t.nodes[i];
        if self.dyn_utility {
            let pn = parent.n.load(Acquire);
            let pvf = parent.inflight.load(Relaxed);
            let n_eff = (pn + pvf).max(1);
            let growth = ((n_eff as f32 + 19652.0) / 19652.0).ln();
            let explore = (self.cpuct + growth) * (n_eff as f32).sqrt();
            let p_q = if pn > 0 { parent.q_effective(pn, true) } else { 0.0 };
            let unseen = (-p_q - self.fpu).clamp(-1.0, 1.0);
            let kids = t.kids(i);
            let has_open = kids.clone().any(|x| t.nodes[x].proven.load(Relaxed) == 0);
            let any_viable = has_open || kids.clone().any(|x| t.nodes[x].proven.load(Relaxed) != WIN);
            let (mut best, mut at) = (f32::NEG_INFINITY, kids.start);
            for k in kids {
                let c = &t.nodes[k];
                let cn = c.n.load(Acquire);
                let vf = c.inflight.load(Relaxed);
                let p = c.proven.load(Relaxed);
                if (any_viable && p == WIN) || (has_open && p == DRAW) {
                    continue;
                }
                let q = match p {
                    0 if cn == 0 => unseen - 0.08 * (vf as f32),
                    0 => c.q_effective(cn, true) - 0.06 * (vf as f32),
                    WIN => -10.0,
                    p => 2.0 - p as f32,
                };
                let s = q + explore * f32::from_bits(c.prior.load(Relaxed)) / (1 + cn + vf) as f32;
                if s > best {
                    (best, at) = (s, k);
                }
            }
            return at;
        }

        let n = parent.n.load(Relaxed).max(1);
        let growth = ((n as f32 + 19652.0) / 19652.0).ln();
        let explore = (self.cpuct + growth) * (n as f32).sqrt();
        let unseen = -parent.q(n) - self.fpu;
        let kids = t.kids(i);
        let has_open = kids.clone().any(|x| t.nodes[x].proven.load(Relaxed) == 0);
        let any_viable = has_open || kids.clone().any(|x| t.nodes[x].proven.load(Relaxed) != WIN);
        let (mut best, mut at) = (f32::NEG_INFINITY, kids.start);
        for k in kids {
            let c = &t.nodes[k];
            let cn = c.n.load(Relaxed);
            let p = c.proven.load(Relaxed);
            if (any_viable && p == WIN) || (has_open && p == DRAW) {
                continue;
            }
            let q = match p {
                0 if cn == 0 => unseen,
                0 => c.q(cn),
                WIN => -10.0,
                p => 2.0 - p as f32,
            };
            let s = q + explore * f32::from_bits(c.prior.load(Relaxed)) / (1 + cn) as f32;
            if s > best {
                (best, at) = (s, k);
            }
            if cn == 0 && p == 0 {
                break; // sorted by prior: the other unseen moves are not better
            }
        }
        at
    }

    fn expand(t: &Tree, leaf: usize, b: Board, logits: &[f32; 64]) -> bool {
        let mut list = [(0f32, 0u8); 64];
        let mut n = 0;
        for sq in bits(b.moves()) {
            list[n] = (logits[sq as usize], sq as u8);
            n += 1;
        }
        let list = &mut list[..n];
        let top = list.iter().fold(f32::NEG_INFINITY, |a, x| a.max(x.0));
        let sum: f32 = list
            .iter_mut()
            .map(|x| {
                x.0 = (x.0 - top).exp();
                x.0
            })
            .sum();
        list.iter_mut().for_each(|x| x.0 /= sum);
        list.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        t.expand(leaf, list)
    }

    #[inline(always)]
    fn utility(&self, raw: f32) -> f32 {
        if self.scale <= 0.0 {
            raw.clamp(-1.0, 1.0) * 0.98
        } else {
            (raw / self.scale).tanh() * 0.98
        }
    }

    /// Updates `node.q_blend_bits` (`alpha * (-max_c Q(c)) + (1 - alpha) * W/N` in parent's mover perspective)
    /// when `node` is `EXPANDED` with `>= 24` completed visits.
    /// Uses unbiased child Q (never subtracting LCB before negating, which would inflate blunders!)
    /// and ramps `alpha` smoothly with the best child's visit support (`cn >= 4`, max `0.60`).
    fn refresh_minimax_blend(&self, t: &Tree, idx: usize) {
        let node = &t.nodes[idx];
        let nu = node.n.load(Acquire);
        if nu < 24 || node.state.load(Acquire) != EXPANDED {
            return;
        }
        let mut best_for_u = f32::NEG_INFINITY;
        let mut best_cn: u32 = 0;
        let mut all_win = true;
        let mut has_any = false;
        for k in t.kids(idx) {
            has_any = true;
            let c = &t.nodes[k];
            let p = c.proven.load(Relaxed);
            if p != WIN {
                all_win = false;
            }
            if p == LOSS {
                best_for_u = best_for_u.max(1.0);
                best_cn = best_cn.max(64);
                continue;
            }
            if p == WIN {
                continue;
            }
            if p == DRAW {
                if 0.0 > best_for_u {
                    best_for_u = 0.0;
                    best_cn = best_cn.max(64);
                }
                continue;
            }
            let cn = c.n.load(Acquire);
            if cn >= 4 {
                let cq = c.q_effective(cn, true);
                if cq > best_for_u {
                    best_for_u = cq;
                    best_cn = cn;
                }
            }
        }
        if has_any && all_win {
            best_for_u = -1.0;
            best_cn = 64;
        }
        if best_for_u.is_finite() {
            let mean_parent = node.q(nu);
            let alpha = 0.60 * (best_cn as f32 / (best_cn as f32 + 4.0));
            let blended = (alpha * (-best_for_u) + (1.0 - alpha) * mean_parent).clamp(-0.99, 0.99);
            node.q_blend_bits.store(blended.to_bits(), Relaxed);
        } else {
            node.q_blend_bits.store(NO_BLEND, Relaxed);
        }
    }

    /// `v`: result for the side to move at the end of the path.
    fn backup<const SOLO: bool>(&self, t: &Tree, path: &[usize], v: f32) {
        let v = if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 };
        if self.dyn_utility {
            let mut cur = -v;
            for &idx in path.iter().rev() {
                let node = &t.nodes[idx];
                let add = (cur * ONE) as i64;
                node.w.fetch_add(add, Relaxed);
                let nu = node.n.fetch_add(1, Release) + 1;
                node.inflight.fetch_sub(1, Release);
                if nu >= 24 && node.state.load(Acquire) == EXPANDED {
                    self.refresh_minimax_blend(t, idx);
                }
                cur = -cur;
            }
            return;
        }
        let mut v = -v;
        for i in path.iter().rev() {
            let w = &t.nodes[*i].w;
            let add = ((v + self.vloss) * ONE) as i64;
            if SOLO { w.store(w.load(Relaxed) + add, Relaxed); } else { w.fetch_add(add, Relaxed); }
            v = -v;
        }
    }
}

impl Shared {
    #[allow(dead_code)]
    pub(crate) fn prepare_new_search(&self) {
        if self.cfg.tt_dag {
            self.state_tt.bump_epoch();
        }
    }

    #[inline(always)]
    fn backup_fresh<const SOLO: bool>(&self, t: &Tree, path: &[usize], path_b: &[Board], v: f32) {
        self.cfg.backup::<SOLO>(t, path, v);
        if self.cfg.tt_dag && path_b.len() == path.len() {
            let mut vm = if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 };
            for &bd in path_b[1..].iter().rev() {
                self.state_tt.record_backup(bd, vm);
                vm = -vm;
            }
        }
    }

    fn spread_proof_tt(&self, t: &Tree, path: &[usize], path_b: &[Board]) {
        for (pos, i) in path[..path.len() - 1].iter().enumerate().rev() {
            let (mut best, mut open) = (0, false);
            for k in t.kids(*i) {
                match t.nodes[k].proven.load(Relaxed) {
                    0 => open = true,
                    p => best = best.max(4 - p),
                }
            }
            if best != WIN && open {
                return;
            }
            t.nodes[*i].proven.store(best, Relaxed);
            if self.cfg.tt_dag && pos > 0 && pos < path_b.len() {
                self.state_tt.record_proven(path_b[pos], best);
            }
        }
    }

    /// The last node of the path was just proven: settle the ancestors that follow from it.
    #[allow(dead_code)]
    fn spread_proof(&self, t: &Tree, path: &[usize]) {
        for i in path[..path.len() - 1].iter().rev() {
            let (mut best, mut open) = (0, false);
            for k in t.kids(*i) {
                match t.nodes[k].proven.load(Relaxed) {
                    0 => open = true,
                    p => best = best.max(4 - p),
                }
            }
            if best != WIN && open {
                return;
            }
            t.nodes[*i].proven.store(best, Relaxed);
        }
    }

    /// Best root move: a proven win, else the most visited move that is not a proven loss.
    fn pick(&self, root: usize) -> Option<u32> {
        Self::pick_with_hints_opt(self.tree(), root, 0, self.cfg.dyn_utility)
    }

    ///When `r.wdl()` proved `w.score == 0` non-selectively (Pass 1 already proved `all moves <= 0`!),
    /// restrict selection strictly to children proven `DRAW` (never gambling on an untested `proven == 0`
    /// move that can only be `0` or a theoretical Loss!), tie-breaking multiple proven draws by MCTS `c.q(n)`.
    fn pick_proven_draw(&self, root: usize, race: Option<&Race>, fallback_dw: u32) -> u32 {
        let t = self.tree();
        if let Some(r) = race {
            self.sync_race_proofs(t, root, r);
        }
        if t.nodes[root].state.load(Acquire) != EXPANDED {
            return fallback_dw;
        }
        let use_blend = self.cfg.dyn_utility;
        let best_draw = t
            .kids(root)
            .filter(|&k| t.nodes[k].proven.load(Relaxed) == DRAW)
            .max_by_key(|&k| {
                let c = &t.nodes[k];
                let n = c.n.load(Relaxed);
                let q_tie = if n > 0 {
                    (c.q_effective(n, use_blend).clamp(-1.0, 1.0) * 100_000.0) as i64
                } else {
                    -100_000
                };
                (q_tie, n as i64, std::cmp::Reverse(k))
            });
        best_draw
            .map(|k| t.nodes[k].mv.load(Relaxed) as u32)
            .unwrap_or(fallback_dw)
    }

    fn pick_with_race(&self, root: usize, race: Option<&Race>) -> Option<u32> {
        let t = self.tree();
        let mpc_loss = if let Some(r) = race {
            self.sync_race_proofs(t, root, r);
            r.mpc_loss_mask()
        } else {
            0
        };
        Self::pick_with_hints_opt(t, root, mpc_loss, self.cfg.dyn_utility)
    }

    #[allow(dead_code)]
    fn pick_with_hints(t: &Tree, root: usize, mpc_loss: u64) -> Option<u32> {
        Self::pick_with_hints_opt(t, root, mpc_loss, false)
    }

    fn pick_with_hints_opt(t: &Tree, root: usize, mpc_loss: u64, use_blend: bool) -> Option<u32> {
        if t.nodes[root].state.load(Acquire) != EXPANDED {
            return None;
        }
        let all_proven_loss = t.kids(root).next().is_some()
            && t.kids(root).all(|k| t.nodes[k].proven.load(Relaxed) == WIN);
        if all_proven_loss {
            let swindle_key = |k: &usize| {
                let c = &t.nodes[*k];
                let n = c.n.load(Relaxed);
                let prior_q = (f32::from_bits(c.prior.load(Relaxed)).clamp(0.0, 1.0) * 10_000.0) as i64;
                if n >= 4 {
                    let q_scaled = (c.q_effective(n, use_blend).clamp(-1.0, 1.0) * 1_000_000.0) as i64;
                    (1i64, q_scaled, prior_q)
                } else if n > 0 {
                    let q_scaled = (c.q_effective(n, use_blend).clamp(-1.0, 1.0) * 1_000_000.0) as i64;
                    (0i64, q_scaled, prior_q)
                } else {
                    (-1i64, prior_q, 0i64)
                }
            };
            let k = t.kids(root).max_by_key(|k| (swindle_key(k), std::cmp::Reverse(*k)))?;
            return Some(t.nodes[k].mv.load(Relaxed) as u32);
        }
        let has_draw = t.kids(root).any(|k| t.nodes[k].proven.load(Relaxed) == DRAW);
        let key = |k: &usize| {
            let c = &t.nodes[*k];
            let n = c.n.load(Relaxed);
            let mv = c.mv.load(Relaxed);
            let cq = if n > 0 { c.q_effective(n, use_blend) } else { -1.0 };
            let q_tie = if n > 0 {
                (cq.clamp(-1.0, 1.0) * 100_000.0) as i64
            } else {
                -100_000
            };
            match c.proven.load(Relaxed) {
                LOSS => (4, n as i64, q_tie), // child loses => root mover WINS
                DRAW => (3, q_tie, n as i64), // proven DRAW: tie-break multiple draws by MCTS swindle Q
                WIN => (0, q_tie, n as i64),  // child wins => root mover LOSES (strictly last!)
                _ if mv < PASS && ((mpc_loss >> mv) & 1) != 0 => (1, n as i64, q_tie),
                _ if has_draw && n > 0 && cq < 0.0 => (2, n as i64, q_tie),
                _ => {
                    if has_draw {
                        if n >= 32 && cq > 0.03 {
                            (3, 200_000 + n as i64, q_tie)
                        } else {
                            (2, n as i64, q_tie)
                        }
                    } else {
                        (3, n as i64, q_tie)
                    }
                }
            }
        };
        let k = t.kids(root).max_by_key(|k| (key(k), std::cmp::Reverse(*k)))?;
        Some(t.nodes[k].mv.load(Relaxed) as u32)
    }

    /// Critic-hardened 4-ply batched adversarial shortlist audit (`a -> b -> c -> d`, all in root mover perspective).
    /// Reserves `fallback_mv` up front, admits every batch only against measured conservative completion budget,
    /// handles explicit `PASS` and early terminals across all 4 plies, and discards incomplete audits atomically.
    fn verify_shortlist_4ply(&self, b: Board, root: usize, fallback_mv: u32, end: Instant) -> u32 {
        let safety = Duration::from_micros(1200);
        if Instant::now() + Duration::from_millis(3) >= end {
            return fallback_mv;
        }
        let t = self.tree();
        if t.nodes[root].state.load(Acquire) != EXPANDED {
            return fallback_mv;
        }
        let use_blend = self.cfg.dyn_utility;
        let d_root = f32::from_bits(self.root_base_bits.load(Relaxed));

        // Gather viable root children `(mv, n, q_root, prior)`
        let mut kids_info: Vec<(u32, u32, f32, f32)> = Vec::new();
        for k in t.kids(root) {
            let c = &t.nodes[k];
            let mv = c.mv.load(Relaxed);
            let p = c.proven.load(Relaxed);
            if mv >= PASS || p == WIN {
                continue;
            }
            if p == LOSS {
                return u32::from(mv);
            }
            let n = c.n.load(Acquire);
            let pr = f32::from_bits(c.prior.load(Relaxed)).clamp(0.0, 1.0);
            let q = if n > 0 { c.q_effective(n, use_blend).clamp(-1.0, 1.0) } else { -0.25 };
            kids_info.push((u32::from(mv), n, q, pr));
        }
        if kids_info.len() < 2 {
            return fallback_mv;
        }
        kids_info.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| b.3.total_cmp(&a.3))
        });
        let mut shortlist: Vec<(u32, u32, f32)> = kids_info
            .iter()
            .take(3)
            .map(|&(mv, n, q, _)| (mv, n, q))
            .collect();
        if kids_info.len() > 3 {
            // Only admit a 4th challenger with meaningful visit support (`n >= 32`) so a 1-visit
            // lucky leaf cannot hijack a 20,000-visit MCTS root move.
            if let Some(&(mv, n, q, _)) = kids_info[3..]
                .iter()
                .filter(|x| x.1 >= 32)
                .max_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.3.total_cmp(&b.3)))
            {
                shortlist.push((mv, n, q));
            }
        }

        let batch_cap = self.cfg.max_eval_batch.min(336).max(1);
        let prev_batches = self.count.batches.load(Relaxed);
        let measured_ns = if prev_batches > 0 {
            self.count.eval_ns.load(Relaxed) / prev_batches
        } else {
            0
        };
        let mut est_batch_dur = Duration::from_nanos(measured_ns).max(Duration::from_micros(900));

        let eval_unique_uncached = |boards: &[Board],
                                    est_dur: &mut Duration|
         -> Option<std::collections::HashMap<(u64, u64), ([f32; 64], f32, f32)>> {
            let mut out_map = std::collections::HashMap::with_capacity(boards.len());
            let mut missing_seen = std::collections::HashSet::with_capacity(boards.len());
            let mut missing = Vec::new();
            for &mb in boards {
                let key = (mb.own, mb.opp);
                if out_map.contains_key(&key) || !missing_seen.insert(key) {
                    continue;
                }
                if let Some((pol, val, mar)) = self.cache.get_dual(mb) {
                    self.count.cache_hits.fetch_add(1, Relaxed);
                    out_map.insert(key, (pol, val, mar));
                } else {
                    missing.push(mb);
                }
            }
            for chunk in missing.chunks(batch_cap) {
                let need = (*est_dur).mul_f32(1.35) + safety;
                if Instant::now() + need >= end {
                    return None; // Atomic discard!
                }
                let nc = chunk.len();
                let mut pols = vec![[0.0f32; 64]; nc];
                let mut vals = vec![0.0f32; nc];
                let mut mars = vec![0.0f32; nc];
                let t0 = Instant::now();
                if self.model.has_margin() {
                    self.model.eval_batch_dual(chunk, &mut pols, &mut vals, &mut mars);
                } else {
                    self.model.eval_batch(chunk, &mut pols, &mut vals);
                    mars.copy_from_slice(&vals);
                }
                let dt = t0.elapsed();
                *est_dur = (*est_dur).max(dt);
                self.count.eval_ns.fetch_add(dt.as_nanos() as u64, Relaxed);
                self.count.evals.fetch_add(nc as u64, Relaxed);
                self.count.batches.fetch_add(1, Relaxed);
                if Instant::now() >= end {
                    return None;
                }
                for i in 0..nc {
                    let _ = self.cache.insert_dual(chunk[i], &pols[i], vals[i], mars[i]);
                    out_map.insert((chunk[i].own, chunk[i].opp), (pols[i], vals[i], mars[i]));
                }
            }
            Some(out_map)
        };

        // Ply 1 (`a`) -> `s1` (Opponent `P1`) -> Ply 2 (`b`) -> `s2` (Root `P0`)
        let mut s2_mobile: Vec<Board> = Vec::new();
        let mut s2_seen = std::collections::HashSet::new();
        for &(mv_a, _, _) in &shortlist {
            let s1 = b.play(mv_a);
            if s1.is_over() {
                continue;
            }
            let m1 = s1.moves();
            if m1 == 0 {
                let s2 = s1.pass();
                if s2.moves() != 0 && s2_seen.insert((s2.own, s2.opp)) {
                    s2_mobile.push(s2);
                }
            } else {
                for mv_b in bits(m1) {
                    let s2 = s1.play(mv_b);
                    if s2.moves() != 0 && s2_seen.insert((s2.own, s2.opp)) {
                        s2_mobile.push(s2);
                    }
                }
            }
        }
        let Some(s2_evals) = eval_unique_uncached(&s2_mobile, &mut est_batch_dur) else {
            return fallback_mv;
        };

        // Build full 4-ply skeleton & collect unique mobile `s4` leaves (`s4` is in Root `P0` perspective!)
        enum Leaf4 {
            TermRoot(i32),
            MobileRoot(Board),
            ForcedPassOpp(Board),
        }
        // Per root candidate `a`: list of `b` branches, each `b` branch has list of `c` branches, each `c` branch has list of `d` Leaf4s
        let mut tree4: Vec<(u32, f32, Vec<Vec<Vec<Leaf4>>>)> = Vec::with_capacity(shortlist.len());
        let mut s4_mobile: Vec<Board> = Vec::new();
        let mut s4_seen = std::collections::HashSet::new();
        let mut push_s4 = |mb: Board| {
            if s4_seen.insert((mb.own, mb.opp)) {
                s4_mobile.push(mb);
            }
        };

        for &(mv_a, _, q_a) in &shortlist {
            let s1 = b.play(mv_a); // P1 to move
            if s1.is_over() {
                tree4.push((mv_a, q_a, vec![vec![vec![Leaf4::TermRoot(-s1.final_score())]]]));
                continue;
            }
            let b_acts: Vec<Option<u32>> = if s1.moves() != 0 {
                let mut sqs: Vec<u32> = bits(s1.moves()).collect();
                if sqs.len() > 6 {
                    sqs.sort_unstable_by_key(|&sq| {
                        let s2 = s1.play(sq);
                        let cor = if matches!(sq, 0 | 7 | 56 | 63) { -100i32 } else { 0 };
                        cor + (s2.moves().count_ones() as i32)
                    });
                    sqs.truncate(6);
                }
                sqs.into_iter().map(Some).collect()
            } else {
                vec![None]
            };
            let mut b_branches = Vec::with_capacity(b_acts.len());
            for act_b in b_acts {
                let s2 = match act_b {
                    Some(sq) => s1.play(sq),
                    None => s1.pass(),
                }; // P0 to move!
                if s2.is_over() {
                    b_branches.push(vec![vec![Leaf4::TermRoot(s2.final_score())]]);
                    continue;
                }
                let c_acts: Vec<Option<u32>> = if s2.moves() == 0 {
                    vec![None]
                } else {
                    let mut cand_c: Vec<(f32, u32)> = if let Some((pol, _, _)) = s2_evals.get(&(s2.own, s2.opp)) {
                        bits(s2.moves()).map(|sq| (pol[sq as usize], sq)).collect()
                    } else {
                        bits(s2.moves()).map(|sq| (0.0, sq)).collect()
                    };
                    cand_c.sort_unstable_by(|x, y| y.0.total_cmp(&x.0));
                    cand_c.truncate(6);
                    cand_c.into_iter().map(|(_, sq)| Some(sq)).collect()
                };
                let mut c_branches = Vec::with_capacity(c_acts.len());
                for act_c in c_acts {
                    let s3 = match act_c {
                        Some(sq) => s2.play(sq),
                        None => s2.pass(),
                    }; // P1 to move!
                    if s3.is_over() {
                        c_branches.push(vec![Leaf4::TermRoot(-s3.final_score())]);
                        continue;
                    }
                    let d_acts: Vec<Option<u32>> = if s3.moves() == 0 {
                        vec![None]
                    } else {
                        let mut sqs: Vec<u32> = bits(s3.moves()).collect();
                        if sqs.len() > 6 {
                            // Symmetric top-6 opponent replies minimizing P0 mobility + corner grabs
                            sqs.sort_unstable_by_key(|&sq| {
                                let s4 = s3.play(sq);
                                let cor = if matches!(sq, 0 | 7 | 56 | 63) { -100i32 } else { 0 };
                                cor + (s4.moves().count_ones() as i32)
                            });
                            sqs.truncate(6);
                        }
                        sqs.into_iter().map(Some).collect()
                    };
                    let mut d_leaves = Vec::with_capacity(d_acts.len());
                    for act_d in d_acts {
                        let s4 = match act_d {
                            Some(sq) => s3.play(sq),
                            None => s3.pass(),
                        }; // P0 to move!
                        if s4.is_over() {
                            d_leaves.push(Leaf4::TermRoot(s4.final_score()));
                        } else if s4.moves() != 0 {
                            push_s4(s4);
                            d_leaves.push(Leaf4::MobileRoot(s4));
                        } else {
                            let s4_opp = s4.pass();
                            push_s4(s4_opp);
                            d_leaves.push(Leaf4::ForcedPassOpp(s4_opp));
                        }
                    }
                    c_branches.push(d_leaves);
                }
                b_branches.push(c_branches);
            }
            tree4.push((mv_a, q_a, b_branches));
        }

        let Some(s4_evals) = eval_unique_uncached(&s4_mobile, &mut est_batch_dur) else {
            return fallback_mv;
        };
        let eval_s4 = |lf: &Leaf4| -> f32 {
            match *lf {
                Leaf4::TermRoot(sc) => self.terminal_disc_utility_for_root(sc, d_root),
                Leaf4::MobileRoot(mb) => s4_evals
                    .get(&(mb.own, mb.opp))
                    .map_or(0.0, |&(_, val, mar)| self.leaf_utility(val, mar, 1)),
                Leaf4::ForcedPassOpp(mb_opp) => s4_evals
                    .get(&(mb_opp.own, mb_opp.opp))
                    .map_or(0.0, |&(_, val, mar)| -self.leaf_utility(val, mar, 2)),
            }
        };

        let mut best_mv = fallback_mv;
        let mut best_score = f32::NEG_INFINITY;
        for (mv_a, q_a, b_branches) in &tree4 {
            let mut min_over_b = f32::INFINITY;
            for c_branches in b_branches {
                let mut max_over_c = f32::NEG_INFINITY;
                for d_leaves in c_branches {
                    let mut min_over_d = f32::INFINITY;
                    for lf in d_leaves {
                        min_over_d = min_over_d.min(eval_s4(lf));
                    }
                    max_over_c = max_over_c.max(min_over_d);
                }
                min_over_b = min_over_b.min(max_over_c);
            }
            let r_a = if min_over_b.is_finite() { min_over_b } else { *q_a };
            // Only give 4-ply 50% veto power when it detects a sharp tactical refutation (`r_a < q_a - 0.35`);
            // otherwise keep 85% weight on the deep MCTS root Q so single-leaf noise does not override 25K visits.
            let blended = if r_a < *q_a - 0.35 {
                0.50 * (*q_a) + 0.50 * r_a
            } else {
                0.85 * (*q_a) + 0.15 * r_a
            };
            if blended > best_score {
                best_score = blended;
                best_mv = *mv_a;
            }
        }
        best_mv
    }

    /// Builds 2-ply neural + MCTS ordering hints (`root` and `reply` tables) for `FastSolver`.
    /// Evaluates missing normalized mobile children and 2-ply replies in at most ONE bounded
    /// `max_eval_batch.min(168)` GPU wave when `16 <= empties` and `>= 6 ms` remain, populating `EvalCache`.
    fn build_2ply_solver_hints(&self, b: Board, root: usize, end: Instant) -> SolverHints {
        let mut out = SolverHints::none();
        let moves = b.moves();
        if moves == 0 {
            return out;
        }
        let t = self.tree();
        let expanded = t.nodes[root].state.load(Acquire) == EXPANDED;

        // Collect existing MCTS root stats `(prior, n, q)` by square
        let mut root_prior = [0.0f32; 64];
        let mut root_n = [0u32; 64];
        let mut root_q = [0.0f32; 64];
        if expanded {
            for k in t.kids(root) {
                let c = &t.nodes[k];
                let mv = c.mv.load(Relaxed);
                if mv < PASS {
                    let n = c.n.load(Relaxed);
                    root_prior[mv as usize] = f32::from_bits(c.prior.load(Relaxed)).clamp(0.0, 1.0);
                    root_n[mv as usize] = n;
                    if n > 0 {
                        root_q[mv as usize] = c.q(n).clamp(-1.0, 1.0);
                    }
                }
            }
        }

        let empties = b.empty_count();
        let can_wave = empties >= 16
            && Instant::now() + Duration::from_millis(6) < end;

        if !can_wave {
            if expanded {
                let best_mv = Self::pick_with_hints(t, root, 0);
                for sq in bits(moves) {
                    let s = sq as usize;
                    let n = root_n[s];
                    let mut bonus = (root_prior[s] * 24.0).round() as i16;
                    if n > 0 {
                        bonus += (root_q[s] * 180.0).round() as i16;
                    }
                    if best_mv == Some(sq) {
                        bonus += 24;
                    }
                    out.root[s] = bonus.clamp(-320, 320);
                }
                out.active = out.root.iter().any(|&v| v != 0);
            }
            return out;
        }

        // Normalize a post-move board `x` to `(mobile_board, sign_for_mover_who_just_played)` or `None` (terminal).
        let norm_mobile = |x: Board| -> Result<(Board, f32), f32> {
            if x.moves() != 0 {
                Ok((x, -1.0))
            } else if x.pass().moves() != 0 {
                Ok((x.pass(), 1.0))
            } else {
                Err(-(x.final_score().signum() as f32))
            }
        };

        let cap = self
            .cfg
            .max_eval_batch
            .min(if cfg!(feature = "cuda") { 168 } else { 16 })
            .max(1);
        let mut wave_boards: Vec<Board> = Vec::with_capacity(cap);
        let mut wave_map: Vec<(Board, [f32; 64], f32)> = Vec::with_capacity(cap + 32);

        let mut ensure_queued = |mb: Board| -> bool {
            if wave_map.iter().any(|x| x.0 == mb) || wave_boards.contains(&mb) {
                return wave_boards.len() < cap;
            }
            if let Some((pol, val)) = self.cache.get(mb) {
                self.count.cache_hits.fetch_add(1, Relaxed);
                wave_map.push((mb, pol, val));
            } else if wave_boards.len() < cap {
                wave_boards.push(mb);
            }
            wave_boards.len() < cap
        };

        // Order root children by MCTS visits then prior so the most relevant grandchildren fit inside `cap`.
        let mut root_sqs: Vec<u32> = bits(moves).collect();
        root_sqs.sort_unstable_by(|&a, &b| {
            root_n[b as usize]
                .cmp(&root_n[a as usize])
                .then_with(|| root_prior[b as usize].total_cmp(&root_prior[a as usize]))
        });

        // 1) Reserve ALL root children first
        for &sq in &root_sqs {
            if let Ok((mb, _)) = norm_mobile(b.play(sq)) {
                let _ = ensure_queued(mb);
            }
        }
        // 2) Reserve 2-ply opponent replies for `empties >= 18` up to `cap`
        if empties >= 18 {
            'outer: for &sq in &root_sqs {
                let c = b.play(sq);
                let cmoves = c.moves();
                if cmoves == 0 {
                    continue;
                }
                for rsq in bits(cmoves) {
                    if let Ok((mb, _)) = norm_mobile(c.play(rsq)) {
                        if !ensure_queued(mb) {
                            break 'outer;
                        }
                    }
                }
            }
        }

        if !wave_boards.is_empty() && Instant::now() + Duration::from_millis(5) < end {
            let nw = wave_boards.len();
            let mut pols = vec![[0.0f32; 64]; nw];
            let mut vals = vec![0.0f32; nw];
            let t0 = Instant::now();
            if self.cfg.dyn_utility {
                let mut mars = vec![0.0f32; nw];
                self.model.eval_batch_dual(&wave_boards, &mut pols, &mut vals, &mut mars);
                self.count.eval_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
                self.count.evals.fetch_add(nw as u64, Relaxed);
                self.count.batches.fetch_add(1, Relaxed);
                for i in 0..nw {
                    let _ = self.cache.insert_dual(wave_boards[i], &pols[i], vals[i], mars[i]);
                    wave_map.push((wave_boards[i], pols[i], vals[i]));
                }
            } else {
                self.model.eval_batch(&wave_boards, &mut pols, &mut vals);
                self.count.eval_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
                self.count.evals.fetch_add(nw as u64, Relaxed);
                self.count.batches.fetch_add(1, Relaxed);
                for i in 0..nw {
                    let _ = self.cache.insert(wave_boards[i], &pols[i], vals[i]);
                    wave_map.push((wave_boards[i], pols[i], vals[i]));
                }
            }
        }

        let lookup = |mb: Board| -> Option<(&[f32; 64], f32)> {
            wave_map.iter().find(|x| x.0 == mb).map(|x| (&x.1, x.2))
        };

        for &sq in &root_sqs {
            let s = sq as usize;
            let c = b.play(sq);
            let mut child_pol: Option<&[f32; 64]> = None;
            let v1_opt = match norm_mobile(c) {
                Err(term_v) => Some(term_v),
                Ok((mb, sgn)) => lookup(mb).map(|(pol, raw)| {
                    if c.moves() != 0 {
                        child_pol = Some(pol);
                    }
                    sgn * self.cfg.utility(raw)
                }),
            };

            // Populate depth-1 opponent reply hints & optional 2-ply minimax backup
            let cmoves = c.moves();
            let mut worst_for_root = 1.0f32;
            let mut evaled_replies = 0u32;
            if cmoves != 0 {
                // Softmax-like relative logit bonus `[0..=20]` on child's legal moves
                let mut max_lg = f32::NEG_INFINITY;
                let mut min_lg = f32::INFINITY;
                if let Some(cp) = child_pol {
                    for rsq in bits(cmoves) {
                        let lg = cp[rsq as usize];
                        max_lg = max_lg.max(lg);
                        min_lg = min_lg.min(lg);
                    }
                }
                let span = (max_lg - min_lg).max(1e-3);
                for rsq in bits(cmoves) {
                    let rs = rsq as usize;
                    let g = c.play(rsq);
                    let v_opp_opt = match norm_mobile(g) {
                        Err(term_v) => Some(term_v),
                        Ok((mb, sgn)) => lookup(mb).map(|(_, raw)| sgn * self.cfg.utility(raw)),
                    };
                    let lg_bonus = child_pol.map_or(0.0, |cp| 20.0 * ((cp[rs] - min_lg) / span).clamp(0.0, 1.0));
                    if let Some(v_opp) = v_opp_opt {
                        out.reply[s][rs] = (v_opp * 200.0 + lg_bonus).round().clamp(-260.0, 260.0) as i16;
                        worst_for_root = worst_for_root.min(-v_opp);
                        evaled_replies += 1;
                    } else if lg_bonus > 0.0 {
                        out.reply[s][rs] = lg_bonus.round().clamp(0.0, 20.0) as i16;
                    }
                }
            }

            let n = root_n[s];
            let v_net_opt = v1_opt.map(|v1| {
                if cmoves != 0 && evaled_replies == cmoves.count_ones() {
                    0.60 * v1 + 0.40 * worst_for_root
                } else {
                    v1
                }
            });
            let blended = match (n > 0, v_net_opt) {
                (true, Some(vn)) => {
                    let w = (n as f32) / (n as f32 + 48.0);
                    Some(w * root_q[s] + (1.0 - w) * vn)
                }
                (true, None) => Some(root_q[s]),
                (false, Some(vn)) => Some(vn),
                (false, None) => None,
            };
            let val_term = blended.map_or(0.0, |v| v * 260.0);
            out.root[s] = (val_term + root_prior[s] * 24.0).round().clamp(-320.0, 320.0) as i16;
        }
        out.active = out.root.iter().any(|&v| v != 0)
            || out.reply.iter().any(|row| row.iter().any(|&v| v != 0));
        out
    }

    /// Vetoes a selective `MPC` root pick `sel_mv` when EITHER `sel_mv` is a proven exact loss
    /// OR an MPC-independent MCTS move `tmv != sel_mv` has high completed visits (`>=128` vs `>=64`)
    /// and beats `sel_mv` by `> 0.25` in root-mover Q (`c.q(n)`).
    #[cfg(test)]
    fn veto_selective_mpc(&self, root: usize, sel_mv: u32, exact_loss_mask: u64) -> Option<u32> {
        let t = self.tree();
        if t.nodes[root].state.load(Acquire) != EXPANDED {
            return None;
        }
        let tmv = Self::pick_with_hints(t, root, 0)?;
        if sel_mv < 64 && ((exact_loss_mask >> sel_mv) & 1) != 0 && tmv != sel_mv {
            return Some(tmv);
        }
        if tmv == sel_mv {
            return None;
        }
        let (mut c_tree, mut c_sel) = (None, None);
        for k in t.kids(root) {
            let mv = u32::from(t.nodes[k].mv.load(Relaxed));
            if mv == tmv {
                c_tree = Some(&t.nodes[k]);
            } else if mv == sel_mv {
                c_sel = Some(&t.nodes[k]);
            }
        }
        let (ct, cs) = (c_tree?, c_sel?);
        if ct.proven.load(Relaxed) == WIN {
            return None;
        }
        let (nt, ns) = (ct.n.load(Relaxed), cs.n.load(Relaxed));
        if nt >= 128 && ns >= 64 && ct.q(nt) - cs.q(ns) > 0.25 {
            return Some(tmv);
        }
        None
    }

/// Visits of the most visited move minus those of the runner-up.
    fn lead(&self, root: usize) -> u32 {
        let t = self.tree();
        if t.nodes[root].state.load(Acquire) != EXPANDED {
            return 0;
        }
        let (mut a, mut b) = (0, 0);
        for k in t.kids(root) {
            let n = t.nodes[k].n.load(Relaxed);
            if n > a {
                (a, b) = (n, a);
            } else {
                b = b.max(n);
            }
        }
        a - b
    }
}

/// The player: owns the workers, the tree and the clock.
pub struct Mcts {
    shared: Arc<Shared>,
    workers: Vec<std::thread::JoinHandle<()>>,
    clock: Clock,
    root: usize,
    board: Option<Board>,
    frozen_base: Option<f32>,
    report: Report,
    /// Kept in memory during a game: writing to disk can take longer than a move.
    log: Option<(std::fs::File, String)>,
    /// Optional binary `(own: u64, opp: u64)` live tree harvest buffer flushed between games (`0 ms` on move clock).
    harvest: Option<(std::fs::File, Vec<u8>)>,
    launch_counter: Option<Arc<AtomicU64>>,
    wave_dups_counter: Option<Arc<AtomicU64>>,
    dedup_saved_counter: Option<Arc<AtomicU64>>,
    #[cfg(feature = "cuda")]
    gpu_mcts: Option<Arc<crate::cuda::RayEval>>,
}

// Windows may round even a 50 us sleep up by more than a millisecond.
// Only the deadline thread spins, and only in the final timer quantum.
fn nap(end: Option<Instant>, micros: u64) {
    if end.is_some_and(|t| t.saturating_duration_since(Instant::now()) < Duration::from_micros(1250)) {
        std::hint::spin_loop();
    } else {
        std::thread::sleep(Duration::from_micros(micros));
    }
}

impl Mcts {
    pub fn new(model: Model, budget: Budget, cfg: Config) -> Self {
        assert!(cfg.threads > 0 && cfg.batch > 0 && cfg.tree_nodes >= 1024);
        let tt_slots = if cfg.tt_dag {
            (cfg.tree_nodes / 8).clamp(1024, 1 << 21)
        } else {
            64
        };
        let shared = Arc::new(Shared {
            cfg,
            model,
            cache: EvalCache::new_with_d4(CACHE_SLOTS, cfg.d4_cache),
            state_tt: StateTT::new(tt_slots),
            trees: [Tree::new(cfg.tree_nodes), Tree::new(cfg.tree_nodes)],
            current: AtomicUsize::new(0),
            root_base_bits: AtomicU32::new(0.0f32.to_bits()),
            leaf: Solver::new(16, 1, 64), // 2 MiB leaf TT (down from 64 MiB so L3 3D V-Cache stays clean!)
            root: FastSolver::new(cfg.mpc),
            cost: SolveCost::new(),
            job: Mutex::new((0, Job::Idle)),
            wake: Condvar::new(),
            done_lock: Mutex::new(()),
            done: Condvar::new(),
            active: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            count: Counters::default(),
        });
        let workers = (0..cfg.threads)
            .map(|id| {
                let s = shared.clone();
                std::thread::spawn(move || s.worker(id))
            })
            .collect();
        Mcts {
            shared,
            workers,
            clock: Clock::new(budget),
            root: 0,
            board: None,
            frozen_base: None,
            report: Report::default(),
            log: None,
            harvest: None,
            launch_counter: None,
            wave_dups_counter: None,
            dedup_saved_counter: None,
            #[cfg(feature = "cuda")]
            gpu_mcts: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn frozen_root_baseline_for_test(&self) -> Option<f32> {
        self.frozen_base
    }

    pub fn set_launch_counter(&mut self, c: Arc<AtomicU64>) {
        self.launch_counter = Some(c);
    }

    pub fn set_dedup_counters(&mut self, wave_dups: Arc<AtomicU64>, dedup_saved: Arc<AtomicU64>) {
        self.wave_dups_counter = Some(wave_dups);
        self.dedup_saved_counter = Some(dedup_saved);
    }

    #[cfg(feature = "cuda")]
    pub fn set_gpu_mcts(&mut self, gpu: Arc<crate::cuda::RayEval>) -> Result<(), String> {
        gpu.init_gpu_mcts()?;
        self.gpu_mcts = Some(gpu);
        Ok(())
    }

    /// Writes one line of figures per move to `path`.
    pub fn log_to(&mut self, path: &str) -> std::io::Result<()> {
        self.log = Some((std::fs::OpenOptions::new().append(true).create(true).open(path)?, String::new()));
        Ok(())
    }

    /// Buffers `(own: u64, opp: u64)` `24..=52e` live root + top siblings + interior MCTS states and writes between games.
    pub fn harvest_to(&mut self, path: &str) -> std::io::Result<()> {
        self.harvest = Some((
            std::fs::OpenOptions::new().append(true).create(true).open(path)?,
            Vec::with_capacity(64 * 1024),
        ));
        Ok(())
    }

    pub fn new_game(&mut self) {
        self.settle(None);
        self.shared.cache.clear();
        self.shared.state_tt.bump_epoch();
        #[cfg(feature = "cuda")]
        if let Some(gpu) = &self.gpu_mcts {
            gpu.mcts_new_game();
        }
        self.board = None;
        self.frozen_base = None;
        self.shared.root_base_bits.store(0.0f32.to_bits(), Relaxed);
        self.clock.new_game();
        self.write_log();
        self.write_harvest();
    }

    fn write_log(&mut self) {
        if let Some((file, text)) = &mut self.log {
            let _ = file.write_all(text.as_bytes());
            text.clear();
        }
    }

    fn write_harvest(&mut self) {
        if let Some((file, buf)) = &mut self.harvest {
            if !buf.is_empty() {
                let _ = file.write_all(buf);
                buf.clear();
            }
        }
    }

    fn record_harvest_move(&mut self, b: Board) {
        let Some((_, ref mut buf)) = self.harvest else {
            return;
        };
        let emp0 = b.empty_count();
        if !(22..=54).contains(&emp0) {
            return;
        }
        let mut push_mobile = |x: Board| {
            let mb = if x.moves() != 0 {
                x
            } else {
                let p = x.pass();
                if p.moves() == 0 {
                    return;
                }
                p
            };
            let e = mb.empty_count();
            if (24..=52).contains(&e) {
                buf.extend_from_slice(&mb.own.to_le_bytes());
                buf.extend_from_slice(&mb.opp.to_le_bytes());
            }
        };
        push_mobile(b);
        let t = self.shared.tree();
        if t.nodes[self.root].state.load(Acquire) != EXPANDED {
            return;
        }
        // Push ALL legal root siblings (especially top visited + runner-up challengers!) + interior nodes with n >= 12
        let mut stack: Vec<(usize, Board, u8)> = Vec::with_capacity(128);
        for k in t.kids(self.root) {
            let c = &t.nodes[k];
            let mv = c.mv.load(Relaxed);
            let nb = if mv == PASS { b.pass() } else { b.play(mv as u32) };
            push_mobile(nb);
            let cn = c.n.load(Relaxed);
            if cn >= 12 && c.state.load(Acquire) == EXPANDED {
                stack.push((k, nb, 1));
            }
        }
        let mut harvested_interior = 0usize;
        while let Some((u, ub, depth)) = stack.pop() {
            if harvested_interior >= 192 || depth >= 8 {
                continue;
            }
            for k in t.kids(u) {
                let c = &t.nodes[k];
                let cn = c.n.load(Relaxed);
                if cn < 12 {
                    continue;
                }
                let mv = c.mv.load(Relaxed);
                let nb = if mv == PASS { ub.pass() } else { ub.play(mv as u32) };
                push_mobile(nb);
                harvested_interior += 1;
                if harvested_interior >= 192 {
                    break;
                }
                if c.state.load(Acquire) == EXPANDED {
                    stack.push((k, nb, depth + 1));
                }
            }
        }
    }

    /// To be called once the move is sent, `reply` after the request came in.
    pub fn sent(&mut self, reply: Duration) {
        self.clock.sent_after(reply.saturating_sub(self.report.elapsed));
        if let Some((_, text)) = &mut self.log {
            let r = &self.report;
            let mut top4_str = String::from("[");
            for idx in 0..(r.top4_len as usize) {
                if idx > 0 {
                    top4_str.push(',');
                }
                let (mv, n, qm) = r.top4[idx];
                top4_str += &format!("[{mv},{n},{qm}]");
            }
            top4_str.push(']');
            *text += &format!(
                "{{\"empties\":{},\"source\":\"{:?}\",\"reply_ms\":{:.3},\"ms\":{:.3},\"tree_ms\":{:.3},\"playouts\":{},\"evals\":{},\"batches\":{},\"gpu_launches\":{},\"solves\":{},\"cache_hits\":{},\"tt_hits\":{},\"wave_dups\":{},\"dedup_saved\":{},\"handoff\":{},\"reused\":{},\"nodes\":{},\"expanded\":{},\"eval_ms\":{:.6},\"solve_ms\":{:.6},\"top4\":{top4_str}}}\n",
                r.empties, r.source, reply.as_secs_f64() * 1e3, r.elapsed.as_secs_f64() * 1e3, r.tree_time.as_secs_f64() * 1e3,
                r.playouts, r.evals, r.batches, r.gpu_launches, r.solves, r.cache_hits, r.tt_hits, r.wave_dups, r.dedup_saved, r.handoff, r.reused, r.nodes,
                r.expanded, r.eval_time.as_secs_f64() * 1e3, r.solve_time.as_secs_f64() * 1e3
            );
        }
        if let Some(b) = self.board {
            self.record_harvest_move(b);
        }
    }

    /// Waits until no worker touches the tree. Uses exact `Condvar` wakeup (`done`) instead of
    /// coarse `std::thread::sleep` so Windows timer quanta (`15.6 ms`) never eat move budgets.
    fn settle(&self, end: Option<Instant>) -> bool {
        self.shared.stop.store(true, Release);
        if self.shared.active.load(Acquire) == 0 {
            return true;
        }
        let mut g = self.shared.done_lock.lock().unwrap();
        while self.shared.active.load(Acquire) > 0 {
            match end {
                None => g = self.shared.done.wait(g).unwrap(),
                Some(e) => {
                    let now = Instant::now();
                    if now >= e {
                        return false;
                    }
                    let (ng, _) = self
                        .shared
                        .done
                        .wait_timeout(g, e.saturating_duration_since(now))
                        .unwrap();
                    g = ng;
                }
            }
        }
        true
    }

    /// Hands out a job. False if that was not possible before `end`.
    fn post(&self, job: Job, workers: usize, end: Option<Instant>) -> bool {
        if !self.settle(end) {
            return false;
        }
        let mut g = loop {
            match self.shared.job.try_lock() {
                Ok(g) => break g,
                Err(_) if end.is_some_and(|e| Instant::now() >= e) => return false,
                Err(_) => nap(end, 50),
            }
        };
        self.shared.stop.store(false, Relaxed);
        self.shared.active.store(workers, Relaxed);
        *g = (g.0 + 1, job);
        drop(g);
        self.shared.wake.notify_all();
        true
    }

    /// Returns when the workers are done or at `end`, whichever comes first.
    fn wait(&self, end: Instant, enough: &dyn Fn() -> bool) -> bool {
        loop {
            if self.shared.active.load(Acquire) == 0 {
                return true;
            }
            let now = Instant::now();
            if now >= end || enough() {
                self.shared.stop.store(true, Relaxed);
                return false;
            }
            nap(Some(end), 500);
        }
    }

    /// Looks for `b` below the current root and returns `(node_idx, edges_walked)`. Only reads the tree.
    fn locate_with_depth(&self, b: Board) -> Option<(usize, usize)> {
        fn find(t: &Tree, i: usize, depth: usize, at: Board, want: Board) -> Option<(usize, usize)> {
            if at == want {
                return Some((i, depth));
            }
            if at.empty_count() < want.empty_count() || depth >= 4 || t.nodes[i].state.load(Acquire) != EXPANDED {
                return None;
            }
            t.kids(i).find_map(|k| {
                let mv = t.nodes[k].mv.load(Relaxed);
                find(t, k, depth + 1, if mv == PASS { at.pass() } else { at.play(mv as u32) }, want)
            })
        }
        // Normal reuse looks through our move and one reply. A string of
        // GTP play commands must not trigger a deep DFS on the clock.
        let current = self.board?;
        if current.empty_count() > b.empty_count() + 2 { return None; }
        find(self.shared.tree(), self.root, 0, current, b)
    }

    fn locate(&self, b: Board) -> Option<usize> {
        self.locate_with_depth(b).map(|(i, _)| i)
    }

    /// Makes `b` the root, keeping what the tree already knows about it, and returns `Some(edges)` if reused.
    fn set_root(&mut self, b: Board, end: Instant) -> Option<usize> {
        let s = &self.shared;
        let t = s.tree();
        let mut reused_edges = None;
        match self.locate_with_depth(b) {
            Some((i, edges)) => {
                self.root = i;
                reused_edges = Some(edges);
                if t.used() > t.nodes.len() / 2 {
                    let next = 1 - s.current.load(Relaxed);
                    t.copy_to(i, &s.trees[next], end);
                    s.current.store(next, Relaxed);
                    self.root = 0;
                    if s.trees[next].len.load(Relaxed) <= 1 {
                        reused_edges = None;
                    }
                }
            }
            None => {
                t.len.store(1, Relaxed);
                t.nodes[0].reset(PASS, 1.0);
                self.root = 0;
            }
        }
        let top = &s.tree().nodes[self.root];
        if top.state.load(Relaxed) != EXPANDED {
            top.reset(PASS, 1.0); // a solved leaf knows its result but not its move
            reused_edges = None;
        }
        self.board = Some(b);
        reused_edges
    }

    /// Updates `frozen_base` & `root_base_bits` while `active == 0`.
    /// Freezes the baseline in fixed color perspective across reused subtrees (`E[tanh((d-b)/5)]` exactness!).
    fn update_frozen_baseline(&mut self, b: Board, reused_edges: Option<usize>, end: Instant) {
        if !self.shared.cfg.dyn_utility {
            return;
        }
        if let (Some(edges), Some(prev_d)) = (reused_edges, self.frozen_base) {
            let d_reused = if edges % 2 == 1 { -prev_d } else { prev_d };
            self.frozen_base = Some(d_reused);
            self.shared.root_base_bits.store(d_reused.to_bits(), Release);
            return;
        }
        // Fresh tree: compute root `d_est` (from cache or single-board eval if time allows)
        let d_fresh = if let Some((_, val, mar)) = self.shared.cache.get_dual(b) {
            self.shared.estimate_discs(val, mar).clamp(-24.0, 24.0)
        } else if b.moves() != 0 && Instant::now() + Duration::from_millis(3) < end {
            let mut pol = [[0.0f32; 64]; 1];
            let mut val = [0.0f32; 1];
            let mut mar = [0.0f32; 1];
            let t0 = Instant::now();
            if self.shared.model.has_margin() {
                self.shared.model.eval_batch_dual(&[b], &mut pol, &mut val, &mut mar);
            } else {
                self.shared.model.eval_batch(&[b], &mut pol, &mut val);
                mar[0] = val[0];
            }
            self.shared.count.eval_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
            self.shared.count.evals.fetch_add(1, Relaxed);
            self.shared.count.batches.fetch_add(1, Relaxed);
            let _ = self.shared.cache.insert_dual(b, &pol[0], val[0], mar[0]);
            self.shared.estimate_discs(val[0], mar[0]).clamp(-24.0, 24.0)
        } else {
            0.0
        };
        self.frozen_base = Some(d_fresh);
        self.shared.root_base_bits.store(d_fresh.to_bits(), Release);
    }

    fn search(&mut self, b: Board, end: Instant, handoff: u32, may_stop: bool, race: Option<Arc<Race>>) {
        let start = Instant::now();
        if start >= end {
            return;
        }
        let s = &self.shared;
        let before = s.count.playouts.load(Relaxed);
        if !self.post(Job::Search { root: self.root, board: b, end, handoff, race: race.clone() }, s.cfg.threads, Some(end)) {
            return;
        }
        self.wait(end, &|| {
            if let Some(r) = race.as_ref() {
                if r.exact().is_some_and(|p| !p.selective) {
                    return true;
                }
                if r.wdl()
                    .is_some_and(|w| !w.selective && w.score >= 0 && w.best.is_some())
                {
                    return true;
                }
            }
            let t = start.elapsed().as_secs_f32();
            // The runner-up can no longer catch up: keep the time for later moves.
            may_stop && race.is_none() && t > 0.002 && {
                let rate = (s.count.playouts.load(Relaxed) - before) as f32 / t;
                s.lead(self.root) as f32 > rate * end.saturating_duration_since(Instant::now()).as_secs_f32()
            }
        });
        self.report.tree_time += start.elapsed();
    }

    #[cfg(feature = "cuda")]
    fn sync_host_root_from_gpu(
        t: &Tree,
        r: crate::cuda::GpuExportNode,
        kids: &[crate::cuda::GpuExportNode],
    ) {
        t.nodes[0].w.store(r.w_fixed, Relaxed);
        t.nodes[0].n.store(r.n, Relaxed);
        t.nodes[0].prior.store(r.prior.to_bits(), Relaxed);
        t.nodes[0].mv.store(r.mv, Relaxed);
        t.nodes[0].proven.store(r.proven, Relaxed);
        t.nodes[0].first.store(1, Relaxed);
        t.nodes[0].kids.store(kids.len() as u8, Relaxed);
        t.nodes[0].state.store(r.state, Release);
        for (idx, c) in kids.iter().enumerate() {
            let dst = &t.nodes[1 + idx];
            dst.w.store(c.w_fixed, Relaxed);
            dst.n.store(c.n, Relaxed);
            dst.prior.store(c.prior.to_bits(), Relaxed);
            dst.mv.store(c.mv, Relaxed);
            dst.proven.store(c.proven, Relaxed);
            dst.first.store(0, Relaxed);
            dst.kids.store(0, Relaxed);
            dst.state.store(c.state, Release);
        }
        t.len.store(1 + kids.len(), Relaxed);
    }

    #[cfg(feature = "cuda")]
    fn search_gpu(
        &mut self,
        gpu: Arc<crate::cuda::RayEval>,
        b: Board,
        end: Instant,
        handoff: u32,
        race: Option<Arc<Race>>,
    ) -> Option<u32> {
        let start = Instant::now();
        if start >= end {
            return None;
        }
        let s = &self.shared;
        gpu.mcts_reset_move_counters();

        if let Some(ref r) = race {
            if !self.post(
                Job::RaceOnly {
                    board: b,
                    race: r.clone(),
                },
                s.cfg.threads,
                Some(end),
            ) {
                return None;
            }
        } else {
            s.stop.store(false, Relaxed);
        }

        let wave_target = (s.cfg.max_eval_batch as u32).clamp(64, 504);
        let mut pending_reqs: Vec<crate::cuda::GpuSolveReq> = Vec::new();
        let mut settled_in: Vec<crate::cuda::GpuSettledLeaf> = Vec::new();
        let mut last_counts = [0u64; 5];
        let mut last_used = 1u32;
        let mut bursts = 0u64;

        loop {
            let now = Instant::now();
            if s.stop.load(Relaxed) || now >= end {
                break;
            }
            if let Some(ref r) = race {
                if r.exact().is_some_and(|p| !p.selective)
                    || r.wdl().is_some_and(|w| !w.selective && w.score >= 0 && w.best.is_some())
                {
                    break;
                }
            }
            let rem = end.saturating_duration_since(now);
            // Keep >= 320 us deadline safety cushion so a single wave never overruns strict `ms_a`!
            if rem < Duration::from_micros(320) {
                break;
            }
            let root_n = s.tree().nodes[0].n.load(Relaxed);
            let n_waves = if root_n < 128 || rem < Duration::from_micros(1600) {
                1
            } else if rem < Duration::from_micros(2600) || race.is_some() {
                2
            } else {
                3
            };

            let (ex_loss, ex_draw) = race
                .as_deref()
                .map_or((0u64, 0u64), |r| (r.exact_loss_mask(), r.exact_draw_mask()));

            let reqs_to_solve = std::mem::take(&mut pending_reqs);
            let mut next_settled = Vec::with_capacity(reqs_to_solve.len());

            let t_eval = Instant::now();
            let (r_snap, k_snap, new_reqs, counts, used, overflow) = gpu.mcts_step_overlapped(
                b,
                ex_loss,
                ex_draw,
                handoff,
                wave_target,
                s.cfg.cpuct,
                s.cfg.fpu,
                s.cfg.vloss,
                s.cfg.scale,
                &settled_in,
                n_waves,
                || {
                    for req in &reqs_to_solve {
                        if s.stop.load(Relaxed) || Instant::now() + Duration::from_micros(250) >= end {
                            break;
                        }
                        let lb = Board {
                            own: req.own,
                            opp: req.opp,
                        };
                        let t_s = Instant::now();
                        let res = s.leaf.solve_window(
                            lb,
                            -1,
                            1,
                            Limits {
                                deadline: Some(end),
                                stop: Some(&s.stop),
                            },
                        );
                        let dt = t_s.elapsed();
                        s.count.solve_ns.fetch_add(dt.as_nanos() as u64, Relaxed);
                        s.cost.learn(lb.empty_count(), dt, res.is_some());
                        if let Some(ans) = res {
                            s.count.solves.fetch_add(1, Relaxed);
                            next_settled.push(crate::cuda::GpuSettledLeaf {
                                score_sign: ans.score.signum() as i32,
                                path_len: req.path_len,
                                path: req.path,
                            });
                        }
                    }
                },
            );
            s.count
                .eval_ns
                .fetch_add(t_eval.elapsed().as_nanos() as u64, Relaxed);
            bursts += 1;

            Self::sync_host_root_from_gpu(s.tree(), r_snap, &k_snap);
            last_counts = counts;
            last_used = used;
            pending_reqs = new_reqs;
            settled_in = next_settled;

            if r_snap.proven != 0 || overflow {
                break;
            }
        }

        s.stop.store(true, Relaxed);
        s.count.playouts.fetch_add(last_counts[0], Relaxed);
        s.count.evals.fetch_add(last_counts[1], Relaxed);
        s.count.cache_hits.fetch_add(last_counts[2], Relaxed);
        s.count.expanded.fetch_add(last_counts[3], Relaxed);
        s.count.batches.fetch_add(bursts, Relaxed);
        self.report.tree_time += start.elapsed();
        self.report.gpu_launches = last_counts[4];
        Some(last_used)
    }

    /// Choose a move for a request that came in at `start`.
    pub fn choose_since(&mut self, b: Board, start: Instant) -> Option<u32> {
        let mv = self.think(b, start);
        self.report.elapsed = start.elapsed();
        self.clock.charge(self.report.elapsed);
        mv
    }

    fn think(&mut self, b: Board, start: Instant) -> Option<u32> {
        let empties = b.empty_count();
        self.report = Report { empties, ..Report::default() };
        let moves = b.moves();
        if moves == 0 {
            return None;
        }
        if moves.count_ones() == 1 {
            return Some(moves.trailing_zeros());
        }
        let plan = self.clock.plan(empties);
        let target = match self.clock.budget() {
            Budget::PerMove(_) => plan.target,
            Budget::PerGame(d) => {
                // Phase-weighted game purse with `may_stop = false`:
                // Concentrate time on 19..=44 empties while accounting for `0.16 ms` exact `<=17e` solves
                // so end-of-game purse is never hoarded unused!
                let left = self.clock.left().unwrap_or(Duration::ZERO);
                let reserve = d.mul_f64(0.03).max(Duration::from_millis(4));
                let avail = left.saturating_sub(reserve).as_secs_f64();
                let phase_w = |e: u32| -> f64 {
                    if e >= 45 {
                        0.55
                    } else if e >= 25 {
                        1.15
                    } else if e >= 19 {
                        1.55
                    } else if e == 18 {
                        0.35
                    } else {
                        0.03
                    }
                };
                let mut rem_w = 0.0f64;
                let mut ke = empties;
                while ke >= 1 {
                    rem_w += phase_w(ke);
                    if ke <= 2 {
                        break;
                    }
                    ke -= 2;
                }
                let share = avail * (phase_w(empties) / rem_w.max(0.25));
                let per_move_cap = (d.as_secs_f64() / 25.0 * 2.4).max(0.015);
                Duration::from_secs_f64(share.min(0.45 * avail).min(per_move_cap))
            }
        };
        // `Clock::plan` already reserves `margin` (`3.0 ms` on `35 ms`) for `PerMove`.
        let end = match self.clock.budget() {
            Budget::PerMove(_) => start + target,
            Budget::PerGame(_) => start + target - (target / 16).min(Duration::from_millis(1)),
        };
        if !self.settle(Some(end)) || Instant::now() >= end {
            // No budget for compaction or worker dispatch. Read only.
            self.report.source = Source::Late;
            return self.locate(b).and_then(|i| self.shared.pick(i)).or_else(|| best_looking(b));
        }
        #[cfg(feature = "cuda")]
        let mut gpu_used_nodes: Option<usize> = None;
        #[cfg(feature = "cuda")]
        let reused_edges = if let Some(gpu) = self.gpu_mcts.clone() {
            let (r_snap, k_snap, used) = gpu.mcts_locate(self.board, b);
            Self::sync_host_root_from_gpu(self.shared.tree(), r_snap, &k_snap);
            self.root = 0;
            self.board = Some(b);
            gpu_used_nodes = Some(used as usize);
            None
        } else {
            self.set_root(b, end)
        };
        #[cfg(not(feature = "cuda"))]
        let reused_edges = self.set_root(b, end);

        let shared = self.shared.clone();
        let s = &*shared;
        self.report.reused = s.tree().nodes[self.root].n.load(Relaxed);
        let c = &s.count;
        let counters = [&c.playouts, &c.evals, &c.batches, &c.solves, &c.cache_hits, &c.tt_hits, &c.expanded, &c.eval_ns, &c.solve_ns];
        let base = counters.map(|c| c.load(Relaxed));
        let launch_base = self.launch_counter.as_ref().map_or(0, |lc| lc.load(Relaxed));
        let wdups_base = self.wave_dups_counter.as_ref().map_or(0, |wc| wc.load(Relaxed));
        let dsave_base = self.dedup_saved_counter.as_ref().map_or(0, |dc| dc.load(Relaxed));
        #[cfg(feature = "cuda")]
        if self.gpu_mcts.is_none()
            && s.tree().nodes[self.root].state.load(Relaxed) == NEW
            && empties > 18
            && end.saturating_duration_since(Instant::now()) > Duration::from_millis(4)
        {
            s.warmstart_cold_root_cache(b);
        }
        self.update_frozen_baseline(b, reused_edges, end);
        let handoff = s.cfg.handoff.unwrap_or_else(|| s.cost.handoff(plan.target * s.cfg.threads as u32));
        self.report.handoff = handoff;

        let proven = |root: usize| s.tree().nodes[root].proven.load(Relaxed);
        // Master Council WDL-Swindle Hybrid: strictly unit WDL null-windows `[0,1]`/`[-1,0]`
        // for `empties >= 18`; full `[-64,+64]` exact disc-margin solving at `empties <= 17`.
        let wdl_only = Shared::wdl_only_for_empties(empties);
        let race = (empties <= s.cfg.exact_empties).then(|| {
            let hints = s.build_2ply_solver_hints(b, self.root, end);
            Arc::new(s.root.begin_with_2ply_hints(Some(end), hints, wdl_only))
        });

        let use_shortlist = s.cfg.shortlist_4ply
            && race.is_none()
            && moves.count_ones() >= 2
            && target >= Duration::from_millis(24);
        let puct_end = if use_shortlist {
            let sl_budget = (target / 4).clamp(Duration::from_millis(4), Duration::from_millis(8));
            end.checked_sub(sl_budget).unwrap_or(end)
        } else {
            end
        };

        // Disable midgame early lead-stopping (`may_stop = false`): exact/WDL proofs still stop immediately!
        #[cfg(feature = "cuda")]
        let gpu_launches_override = if let Some(gpu) = self.gpu_mcts.clone() {
            let pre_launches = if counters[2].load(Relaxed) > base[2] { 1u64 } else { 0u64 };
            if let Some(u) = self.search_gpu(gpu, b, puct_end, handoff, race.clone()) {
                gpu_used_nodes = Some(u as usize);
            }
            Some(self.report.gpu_launches + pre_launches)
        } else {
            self.search(b, puct_end, handoff, false, race.clone());
            None
        };
        #[cfg(not(feature = "cuda"))]
        self.search(b, puct_end, handoff, false, race.clone());
        if use_shortlist {
            let _ = self.settle(Some(end));
        }
        // Sync exact root proofs BEFORE reading `root_p` or running root arbitration!
        if let Some(r) = race.as_deref() {
            s.sync_race_proofs(s.tree(), self.root, r);
        }
        let exact_race_answer = race.as_deref().and_then(|r| {
            if !wdl_only {
                if let Some(p) = r.exact().filter(|p| !p.selective) {
                    return Some((p.best?, Source::Exact(p.score)));
                }
            }
            let w = r.wdl().filter(|w| !w.selective)?;
            match w.score {
                1.. => Some((w.best?, Source::Win(w.score))),
                0 if !wdl_only => Some((w.best?, Source::Exact(0))),
                _ => None,
            }
        });
        let wdl_draw_witness = race
            .as_deref()
            .and_then(|r| r.wdl().filter(|w| !w.selective && w.score == 0))
            .and_then(|w| w.best);
        let (mv, source) = if let Some(ans) = exact_race_answer {
            ans
        } else if let Some(dw) = wdl_draw_witness {
            (s.pick_proven_draw(self.root, race.as_deref(), dw), Source::Exact(0))
        } else {
            let root_p = proven(self.root);
            let tree_pick = s.pick_with_race(self.root, race.as_deref());
            if matches!(root_p, WIN | DRAW) && tree_pick.is_some() {
                (tree_pick.unwrap(), Source::Proven)
            } else {
                match tree_pick {
                    Some(mv) if root_p != 0 => (mv, Source::Proven),
                    Some(mv) => {
                        let final_mv = if use_shortlist {
                            s.verify_shortlist_4ply(b, self.root, mv, end)
                        } else {
                            mv
                        };
                        (final_mv, Source::Tree)
                    }
                    None => (best_looking(b).unwrap(), Source::Late),
                }
            }
        };

        // Snapshot top-4 visited root children for Step 0 diagnostics
        let mut top4 = [(0u8, 0u32, 0i32); 4];
        let mut top4_len = 0u8;
        let tr = s.tree();
        if tr.nodes[self.root].state.load(Acquire) == EXPANDED {
            let mut kids_v: Vec<(u32, i32, u8)> = tr
                .kids(self.root)
                .filter_map(|k| {
                    let cn = tr.nodes[k].n.load(Relaxed);
                    let cmv = tr.nodes[k].mv.load(Relaxed);
                    if cmv >= PASS {
                        return None;
                    }
                    let qm = if cn > 0 {
                        (tr.nodes[k].q_effective(cn, s.cfg.dyn_utility).clamp(-1.0, 1.0) * 1000.0).round() as i32
                    } else {
                        0
                    };
                    Some((cn, qm, cmv))
                })
                .collect();
            kids_v.sort_unstable_by(|a, b| (b.0, b.1).cmp(&(a.0, a.1)));
            for (idx, &(cn, qm, cmv)) in kids_v.iter().take(4).enumerate() {
                top4[idx] = (cmv, cn, qm);
                top4_len = (idx + 1) as u8;
            }
        }
        let r = &mut self.report;
        r.top4 = top4;
        r.top4_len = top4_len;
        r.source = source;
        #[cfg(feature = "cuda")]
        {
            r.nodes = gpu_used_nodes.unwrap_or_else(|| s.tree().used());
        }
        #[cfg(not(feature = "cuda"))]
        {
            r.nodes = s.tree().used();
        }
        let (eval_ns, solve_ns);
        [r.playouts, r.evals, r.batches, r.solves, r.cache_hits, r.tt_hits, r.expanded, eval_ns, solve_ns] =
            std::array::from_fn(|i| counters[i].load(Relaxed) - base[i]);
        #[cfg(feature = "cuda")]
        {
            r.gpu_launches = gpu_launches_override.unwrap_or_else(|| {
                self.launch_counter
                    .as_ref()
                    .map_or(r.batches, |lc| lc.load(Relaxed) - launch_base)
            });
        }
        #[cfg(not(feature = "cuda"))]
        {
            r.gpu_launches = self
                .launch_counter
                .as_ref()
                .map_or(r.batches, |lc| lc.load(Relaxed) - launch_base);
        }
        r.wave_dups = self.wave_dups_counter.as_ref().map_or(0, |wc| wc.load(Relaxed) - wdups_base);
        r.dedup_saved = self.dedup_saved_counter.as_ref().map_or(0, |dc| dc.load(Relaxed) - dsave_base);
        r.eval_time = Duration::from_nanos(eval_ns);
        r.solve_time = Duration::from_nanos(solve_ns);
        Some(mv)
    }
}

impl Drop for Mcts {
    fn drop(&mut self) {
        self.post(Job::Quit, 0, None);
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
        self.write_log();
        self.write_harvest();
    }
}

/// Emergency move without any search.
fn best_looking(b: Board) -> Option<u32> {
    let mut p = [[0.0; 64]];
    Heuristic.eval_batch(&[b], &mut p, &mut [0.0]);
    bits(b.moves()).max_by(|x, y| p[0][*x as usize].total_cmp(&p[0][*y as usize]))
}

/// Call once on the thread that answers, so that a busy machine cannot keep it off the CPU
/// between the deadline and the reply. It sleeps nearly all the time; the workers that do
/// the computing keep their normal priority.
pub fn answer_from_this_thread() {
    #[cfg(windows)]
    {
        extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadPriority(thread: isize, priority: i32) -> i32;
        }
        const TIME_CRITICAL: i32 = 15;
        // SAFETY: plain Win32 calls on the pseudo handle of the calling thread.
        unsafe { SetThreadPriority(GetCurrentThread(), TIME_CRITICAL) };
    }
}
#[cfg(test)]
#[test]
fn expired_request_does_not_rebuild_the_tree() {
    let mut search = Mcts::new(
        Arc::new(othello::eval::Uniform), Budget::PerMove(Duration::from_millis(1)),
        Config { tree_nodes: 1024, batch: 1, ..Config::default() },
    );
    let b = Board::START;
    let mv = search.choose_since(b, Instant::now() - Duration::from_millis(10)).unwrap();
    assert_ne!(b.moves() & (1 << mv), 0);
    assert_eq!(search.shared.tree().used(), 0);
}

#[cfg(test)]
#[test]
fn select_skips_unvisited_proven_loser_and_pick_ranks_loser_last() {
    let cfg = Config::default();
    let t = Tree::new(64);
    t.len.store(1, Relaxed);
    t.nodes[0].reset(PASS, 1.0);
    assert!(t.expand(0, &[(0.8, 10), (0.1, 20), (0.1, 30)]));
    t.nodes[0].n.store(4, Relaxed);

    // Child 1 (sq=10) is an unvisited proven loser (child WIN => root LOSS);
    // Child 2 (sq=20) has 1 visit and is a proven DRAW; Child 3 (sq=30) is unvisited unknown.
    t.nodes[1].proven.store(WIN, Relaxed);
    t.nodes[2].n.store(1, Relaxed);
    t.nodes[2].proven.store(DRAW, Relaxed);

    // select() must NOT break early on unvisited proven loser (node 1) and must explore node 3!
    assert_eq!(cfg.select(&t, 0), 3);

    // Even if node 1 accumulated 500 visits before being proven a root loss and node 3 has negative Q,
    // pick_with_hints must NEVER choose node 1 over DRAW or an unproven move!
    t.nodes[1].n.store(500, Relaxed);
    t.nodes[3].n.store(10, Relaxed);
    t.nodes[3].w.store((-0.4 * ONE * 10.0) as i64, Relaxed);
    assert_eq!(Shared::pick_with_hints(&t, 0, 0), Some(20));

    // And if node 2 is also unknown negative-Q (no proven DRAW), node 3 (10 visits, unproven) MUST beat
    // node 1 (500 visits, proven root loss) AND beat an mpc_loss-flagged move!
    t.nodes[2].proven.store(0, Relaxed);
    t.nodes[2].n.store(20, Relaxed);
    t.nodes[2].w.store((-0.2 * ONE * 20.0) as i64, Relaxed);
    assert_eq!(Shared::pick_with_hints(&t, 0, 1u64 << 20), Some(30));
}

#[cfg(test)]
#[test]
fn sixteen_thread_race_split_runs_cleanly_without_buffer_overflow() {
    let bytes = crate::checks::common::fixture(22, 8);
    let eval = crate::RayEval::decode(&bytes, Some(2)).unwrap();
    let model: Model = Arc::new(crate::batch::Batcher::new(eval, 168));
    let mut engine = Mcts::new(
        model,
        Budget::PerMove(Duration::from_millis(25)),
        Config {
            threads: 16,
            batch: 168 * 2,
            max_eval_batch: 168,
            tree_nodes: 1 << 16,
            exact_empties: 24,
            mpc: true,
            ..Config::default()
        },
    );
    for emp in [22, 19] {
        let b = crate::solve_bench::random(&mut 123456, emp);
        let mv = engine.choose_since(b, Instant::now()).unwrap();
        assert_ne!(b.moves() & (1u64 << mv), 0);
    }
}

#[cfg(test)]
#[test]
fn eval_cache_roundtrips_concurrently_and_o1_epoch_clear_invalidates() {
    let cache = Arc::new(EvalCache::new(1024));
    let b = Board::START;
    let mut pol = [0.0f32; 64];
    for i in 0..64 {
        pol[i] = (i as f32) * 0.125 - 2.0;
    }
    assert!(cache.get(b).is_none());
    assert!(cache.insert(b, &pol, -3.75));
    let (got_p, got_v) = cache.get(b).expect("expected cache hit");
    assert_eq!(got_v, -3.75);
    assert_eq!(got_p, pol);

    // Concurrent readers + writers stress test (zero torn snapshots!)
    std::thread::scope(|s| {
        for tid in 0..4u64 {
            let c = cache.clone();
            s.spawn(move || {
                for step in 1..250u64 {
                    let pos = Board { own: step, opp: !step };
                    let val = (step as f32) * 0.5 + (tid as f32);
                    let mut p = [0.0f32; 64];
                    for k in 0..64 {
                        p[k] = val + (k as f32);
                    }
                    let _ = c.insert(pos, &p, val);
                    if let Some((rp, rv)) = c.get(pos) {
                        for k in 0..64 {
                            assert!((rp[k] - (rv + k as f32)).abs() < 1e-5, "torn snapshot!");
                        }
                    }
                }
            });
        }
    });

    // O(1) epoch clear must invalidate all entries immediately!
    cache.clear();
    assert!(cache.get(b).is_none());
}

#[cfg(test)]
#[test]
fn per_move_17e_win_stops_immediately_without_burning_full_budget() {
    let oracle = Solver::new(16, 1, 64);
    let mut seed = 0x9e3779b97f4a7c15u64;
    let b17 = loop {
        let cand = crate::solve_bench::random(&mut seed, 17);
        if cand.moves().count_ones() >= 2 && oracle.solve(cand).score > 0 {
            break cand;
        }
    };

    let bytes = crate::checks::common::fixture(24, 8);
    let eval = crate::RayEval::decode(&bytes, Some(2)).unwrap();
    let model: Model = Arc::new(crate::batch::Batcher::new(eval, 64));
    let mut engine = Mcts::new(
        model,
        Budget::PerMove(Duration::from_millis(800)),
        Config {
            threads: 4,
            batch: 128,
            max_eval_batch: 64,
            tree_nodes: 1 << 15,
            exact_empties: 24,
            mpc: true,
            ..Config::default()
        },
    );

    let t0 = Instant::now();
    let mv = engine.choose_since(b17, t0).expect("must return legal move");
    let elapsed = t0.elapsed();
    assert!(
        matches!(engine.report.source, Source::Win(_) | Source::Exact(_)),
        "expected Source::Win or Source::Exact at 17e, got {:?}",
        engine.report.source
    );
    assert!(
        elapsed < Duration::from_millis(250),
        "PerMove WDL win must stop immediately without burning 800ms budget (took {elapsed:?})"
    );
    assert!(
        -oracle.solve(b17.play(mv)).score > 0,
        "chosen move {mv} must be an exact win!"
    );
}

#[cfg(test)]
#[test]
fn two_ply_pre_eval_handles_pass_and_172_overflow_cleanly() {
    let bytes = crate::checks::common::fixture(24, 8);
    let eval = crate::RayEval::decode(&bytes, Some(2)).unwrap();
    let model: Model = Arc::new(crate::batch::Batcher::new(eval, 64));
    let engine = Mcts::new(
        model,
        Budget::PerMove(Duration::from_millis(200)),
        Config {
            threads: 2,
            batch: 64,
            max_eval_batch: 64,
            tree_nodes: 1 << 14,
            exact_empties: 26,
            mpc: true,
            ..Config::default()
        },
    );
    let s = &*engine.shared;
    let end = Instant::now() + Duration::from_secs(2);

    // 1) Critic 17e forced-pass fixture: d6 (sq 43) or h8 (sq 63) forces opponent pass (`child.moves() == 0`).
    //    Immobile `child` must NEVER be inserted into `EvalCache`, while `child.pass()` MUST be cached!
    let b_pass17 = Board {
        own: 0x0000_0000_6070_18ff,
        opp: 0x0094_b4ff_9f8f_e700,
    };
    let h17 = s.build_2ply_solver_hints(b_pass17, 0, end);
    assert!(h17.active);
    let mut saw_forced_pass = false;
    for sq in bits(b_pass17.moves()) {
        let c = b_pass17.play(sq);
        if c.moves() == 0 && c.pass().moves() != 0 {
            saw_forced_pass = true;
            assert!(s.cache.get(c).is_none(), "immobile board must NEVER enter EvalCache!");
            assert!(s.cache.get(c.pass()).is_some(), "passed mobile board MUST enter EvalCache!");
        }
    }
    assert!(saw_forced_pass, "fixture must contain a forced-pass child");

    // 2) Critic 26e 172-evaluation overflow fixture: must cap GPU batch cleanly at `max_eval_batch = 64`!
    s.cache.clear();
    let evals_before = s.count.evals.load(Relaxed);
    let b_over26 = Board {
        own: 0x5c22_1d08_0402_0b08,
        opp: 0x0144_2277_3a3d_2000,
    };
    assert_eq!(b_over26.empty_count(), 26);
    let h26 = s.build_2ply_solver_hints(b_over26, 0, end);
    let evals_used = s.count.evals.load(Relaxed) - evals_before;
    assert!(h26.active);
    assert!(evals_used <= 64, "2-ply wave must respect max_eval_batch=64 cap (used {evals_used})");
}

#[cfg(test)]
#[test]
fn selective_mpc_blunder_is_vetoed_by_high_visit_mcts_q() {
    let bytes = crate::checks::common::fixture(24, 8);
    let eval = crate::RayEval::decode(&bytes, Some(2)).unwrap();
    let model: Model = Arc::new(crate::batch::Batcher::new(eval, 64));
    let engine = Mcts::new(model, Budget::PerMove(Duration::from_millis(50)), Config::default());
    let s = &*engine.shared;
    let t = s.tree();
    t.len.store(1, Relaxed);
    t.nodes[0].reset(PASS, 1.0);
    let sqs: Vec<u8> = bits(Board::START.moves()).map(|x| x as u8).collect();
    assert!(t.expand(0, &[(0.5, sqs[0]), (0.5, sqs[1])]));
    let k0 = t.kids(0).start;
    let k1 = k0 + 1;
    // Give sqs[0] n=400, q=+0.40 (`w = +160 * ONE`) and sqs[1] n=200, q=-0.35 (`w = -70 * ONE`)
    t.nodes[k0].n.store(400, Relaxed);
    t.nodes[k0].w.store((160.0 * ONE) as i64, Relaxed);
    t.nodes[k1].n.store(200, Relaxed);
    t.nodes[k1].w.store((-70.0 * ONE) as i64, Relaxed);

    assert_eq!(
        s.veto_selective_mpc(0, u32::from(sqs[1]), 0),
        Some(u32::from(sqs[0])),
        "MPC picking -0.35 Q move against +0.40 Q move with >=128/64 visits must be vetoed!"
    );
    // Low-visit sel move (`n=20 < 64`) must NOT be vetoed (virtual-loss guard!)
    t.nodes[k1].n.store(20, Relaxed);
    t.nodes[k1].w.store((-7.0 * ONE) as i64, Relaxed);
    assert_eq!(s.veto_selective_mpc(0, u32::from(sqs[1]), 0), None);
}

#[cfg(test)]
#[test]
fn per_game_disables_midgame_early_lead_stop_and_concentrates_phase_budget() {
    let model: Model = Arc::new(othello::eval::Uniform);
    let mut engine = Mcts::new(
        model,
        Budget::PerGame(Duration::from_millis(900)),
        Config {
            threads: 2,
            batch: 32,
            max_eval_batch: 32,
            tree_nodes: 1 << 15,
            exact_empties: 24,
            mpc: true,
            ..Config::default()
        },
    );

    // Seed a reused tree at Board::START (60e) -> play one move + one reply (58e) with a massive artificial lead (500,000 visits vs 1)!
    // With `may_stop = true`, `lead > rate * rem` aborts in ~2-5ms. With `may_stop = false`, midgame MUST search its full phase budget!
    let b0 = Board::START;
    let m0 = bits(b0.moves()).next().unwrap();
    let b1 = b0.play(m0);
    let m1 = bits(b1.moves()).next().unwrap();
    let b2 = b1.play(m1); // 58 empties, >= 2 legal moves
    let b2_sqs: Vec<u8> = bits(b2.moves()).map(|x| x as u8).collect();
    assert!(b2_sqs.len() >= 2);

    {
        let s = &*engine.shared;
        let t = s.tree();
        t.len.store(1, Relaxed);
        t.nodes[0].reset(PASS, 1.0);
        assert!(t.expand(0, &[(0.5, b2_sqs[0]), (0.5, b2_sqs[1])]));
        let c0 = t.kids(0).start;
        t.nodes[0].n.store(500_001, Relaxed);
        t.nodes[c0].n.store(500_000, Relaxed);
        t.nodes[c0].w.store((250_000.0 * ONE) as i64, Relaxed);
        t.nodes[c0 + 1].n.store(1, Relaxed);
    }
    engine.board = Some(b2);
    engine.root = 0;

    let t0 = Instant::now();
    let mv = engine.choose_since(b2, t0).expect("must pick legal move");
    let elapsed = t0.elapsed();
    assert_ne!(b2.moves() & (1u64 << mv), 0);
    assert!(
        elapsed >= Duration::from_millis(18),
        "PerGame midgame must NOT abort early on visit lead (`may_stop = false`); aborted in {elapsed:?}!"
    );
}

#[cfg(test)]
#[test]
fn settle_wakes_sub_millisecond_without_windows_timer_oversleep() {
    let model: Model = Arc::new(othello::eval::Uniform);
    let engine = Mcts::new(model, Budget::PerMove(Duration::from_millis(35)), Config::default());
    let s = engine.shared.clone();

    s.active.store(1, Release);
    let s_bg = s.clone();
    let bg = std::thread::spawn(move || {
        let t_spin = Instant::now();
        while t_spin.elapsed() < Duration::from_micros(200) {
            std::hint::spin_loop();
        }
        s_bg.finish_worker();
    });

    let t0 = Instant::now();
    let ok = engine.settle(Some(t0 + Duration::from_millis(32)));
    let dt = t0.elapsed();
    bg.join().unwrap();
    assert!(ok, "settle must succeed");
    assert!(
        dt < Duration::from_millis(4),
        "settle overslept ({dt:?}) due to coarse Windows sleep instead of Condvar wakeup!"
    );
}

#[cfg(test)]
#[test]
fn cold_root_warmstart_populates_root_and_ply1_in_one_batch_without_fake_visits() {
    let bytes = crate::checks::common::fixture(24, 8);
    let eval = crate::RayEval::decode(&bytes, Some(2)).unwrap();
    let model: Model = Arc::new(crate::batch::Batcher::new(eval, 64));
    let engine = Mcts::new(model, Budget::PerMove(Duration::from_millis(35)), Config::default());
    let s = &*engine.shared;
    s.cache.clear();

    let b0 = Board::START;
    let b_before = s.count.batches.load(Relaxed);
    let e_before = s.count.evals.load(Relaxed);
    s.warmstart_cold_root_cache(b0);
    let batches = s.count.batches.load(Relaxed) - b_before;
    let evals = s.count.evals.load(Relaxed) - e_before;

    assert_eq!(batches, 1, "cold root warmstart must issue exactly 1 batch");
    assert_eq!(evals, 5, "Board::START + 4 unique ply-1 replies = 5 evaluations");
    assert!(s.cache.get(b0).is_some(), "root must be cached");
    for sq in bits(b0.moves()) {
        let c = b0.play(sq);
        assert!(s.cache.get(c).is_some(), "ply-1 child {sq} must be cached");
    }
    // Calling warmstart a second time when already cached must issue 0 batches!
    s.warmstart_cold_root_cache(b0);
    assert_eq!(s.count.batches.load(Relaxed) - b_before, 1);
    assert_eq!(s.tree().nodes[0].n.load(Relaxed), 0, "must NOT fabricate synthetic visits");

    // Forced-pass child fixture: immobile child must NEVER enter cache; passed mobile board MUST enter cache!
    s.cache.clear();
    let b_pass17 = Board {
        own: 0x1018_3440_227a_0000,
        opp: 0x6f67_cbbf_5d05_7f17,
    };
    s.warmstart_cold_root_cache(b_pass17);
        for sq in bits(b_pass17.moves()) {
        let c = b_pass17.play(sq);
        if c.moves() == 0 && c.pass().moves() != 0 {
            assert!(s.cache.get(c).is_none());
            assert!(s.cache.get(c.pass()).is_some());
        }
    }
}

#[cfg(test)]
#[test]
fn all_proven_losses_picks_highest_mcts_swindle_q_over_last_refuted_visit_count() {
    let t = Tree::new(64);
    t.len.store(1, Relaxed);
    t.nodes[0].reset(PASS, 1.0);
    // Move 10: sharp swindle (`n = 80`, `Q = -0.10`), refuted FIRST by solver at t=3ms so visits stopped at 80.
    // Move 20: terrible `-28` blunder (`n = 800`, `Q = -0.85`), refuted LAST at t=28ms after soaking up 800 visits!
    assert!(t.expand(0, &[(0.6, 10), (0.4, 20)]));
    t.nodes[0].n.store(880, Relaxed);
    t.nodes[1].n.store(80, Relaxed);
    t.nodes[1].w.store((-0.10 * ONE * 80.0) as i64, Relaxed); // `w` is root-mover score: Q = -0.10
    t.nodes[1].proven.store(WIN, Relaxed);

    t.nodes[2].n.store(800, Relaxed);
    t.nodes[2].w.store((-0.85 * ONE * 800.0) as i64, Relaxed); // `w` is root-mover score: Q = -0.85
    t.nodes[2].proven.store(WIN, Relaxed);

    assert_eq!(
        Shared::pick_with_hints(&t, 0, 0),
        Some(10),
        "All-proven-loss arbitration must pick highest MCTS swindle Q (-0.10), NOT last-refuted visit count (800)!"
    );
}

#[cfg(test)]
#[test]
fn wdl_draw_witness_restricts_to_proven_draws_and_tie_breaks_by_mcts_q() {
    let model: Model = Arc::new(othello::eval::Uniform);
    let engine = Mcts::new(model, Budget::PerMove(Duration::from_millis(35)), Config::default());
    let s = &*engine.shared;
    let t = s.tree();
    t.len.store(1, Relaxed);
    t.nodes[0].reset(PASS, 1.0);
    // Kid 1 (sq=10): proven DRAW, MCTS Q = +0.05; Kid 2 (sq=20): proven DRAW, MCTS Q = +0.35;
    // Kid 3 (sq=30): unproven (`proven == 0`), MCTS optimistic Q = +0.60 (`n = 200`), which cannot be a Win once Pass 1 proved <= 0!
    assert!(t.expand(0, &[(0.4, 10), (0.3, 20), (0.3, 30)]));
    t.nodes[1].n.store(50, Relaxed);
    t.nodes[1].w.store((0.05 * ONE * 50.0) as i64, Relaxed);
    t.nodes[1].proven.store(DRAW, Relaxed);

    t.nodes[2].n.store(40, Relaxed);
    t.nodes[2].w.store((0.35 * ONE * 40.0) as i64, Relaxed);
    t.nodes[2].proven.store(DRAW, Relaxed);

    t.nodes[3].n.store(200, Relaxed);
    t.nodes[3].w.store((0.60 * ONE * 200.0) as i64, Relaxed);
    t.nodes[3].proven.store(0, Relaxed);

    assert_eq!(
        s.pick_proven_draw(0, None, 10),
        20,
        "Must pick proven DRAW with highest MCTS Q (sq=20) and never gamble on unproven sq=30 once Pass 1 proved <= 0!"
    );
}

#[cfg(test)]
#[test]
fn wdl_boundary_is_18e_not_17e() {
    assert!(!Shared::wdl_only_for_empties(16));
    assert!(
        !Shared::wdl_only_for_empties(17),
        "17e must run full exact [-64, +64] disc-margin solving, NOT unit WDL!"
    );
    assert!(Shared::wdl_only_for_empties(18));
}

#[cfg(test)]
#[test]
fn dyn_utility_freezes_reused_baseline_decouples_inflight_and_propagates_minimax_refutation() {
    // 1) Monotone bracketed Newton+bisection inverse roundtrip across [-23.5, +23.5] including saturation
    for d_in in [-23.5f32, -16.0, -8.5, -2.0, 0.0, 3.5, 11.0, 19.5, 23.5] {
        let u = 0.75 * (d_in / 8.5).tanh() + 0.25 * (d_in / 3.5).tanh();
        let d_rec = invert_win_utility(u);
        assert!(
            (d_in - d_rec).abs() < 2e-2,
            "invert_win_utility failed at d={d_in}: got {d_rec}"
        );
    }
    assert_eq!(invert_win_utility(0.99999), 24.0);
    assert_eq!(invert_win_utility(-0.99999), -24.0);
    assert_eq!(invert_win_utility(f32::NAN), 0.0);

    // 2) Decoupled virtual visits (`inflight`): reserving a leaf must NOT touch `w` or `n`,
    //    and `select` must NOT prematurely break on `cn == 0 && vf > 0`!
    let cfg = Config {
        dyn_utility: true,
        scale: 0.0,
        ..Config::default()
    };
    let t = Tree::new(64);
    t.len.store(1, Relaxed);
    t.nodes[0].reset(PASS, 1.0);
    assert!(t.expand(0, &[(0.52, 19), (0.48, 26)]));
    t.nodes[0].n.store(10, Relaxed);
    t.nodes[0].w.store(0, Relaxed);

    // Simulate worker 0 reserving child 1 (`sq=19`, `cn=0, vf=2`): `w` and `n` stay 0, and worker 1 MUST pick child 2 (`sq=26`)!
    t.nodes[1].inflight.store(2, Relaxed);
    assert_eq!(t.nodes[1].w.load(Relaxed), 0);
    assert_eq!(t.nodes[1].n.load(Relaxed), 0);
    assert_eq!(
        cfg.select(&t, 0),
        2,
        "select() under dyn_utility must NOT break on cn==0 && vf>0; unreserved sibling 2 must win!"
    );
    t.nodes[1].inflight.store(0, Relaxed);

    // 3) Minimax-blended internal backup (`N >= 24`): sharp refutation at child of `u` flips `u.q_effective`!
    let t2 = Tree::new(128);
    t2.len.store(1, Relaxed);
    t2.nodes[0].reset(PASS, 1.0);
    assert!(t2.expand(0, &[(0.5, 19), (0.5, 26)]));
    let u = 1usize; // White's turn at node `u` after Black played 19
    assert!(t2.expand(u, &[(0.25, 18), (0.25, 20), (0.25, 21), (0.25, 29)]));
    let uk = t2.kids(u).start;
    // White has 1 killer refutation (`uk`, `n=12`, `q=+0.88` for White) and 3 weak replies (`n=12`, `q=-0.55` for White)
    t2.nodes[uk].n.store(12, Relaxed);
    t2.nodes[uk].w.store((0.88 * ONE * 12.0) as i64, Relaxed);
    for off in 1..4 {
        t2.nodes[uk + off].n.store(12, Relaxed);
        t2.nodes[uk + off].w.store((-0.55 * ONE * 12.0) as i64, Relaxed);
    }
    // Raw mean at `u` for Black is `-(12*0.88 - 36*0.55)/48 = +0.1925` (falsely positive for Black!),
    // but minimax-blended backup (`N=48 >= 24`) must expose White's refutation (`< -0.25` for Black)!
    t2.nodes[u].n.store(48, Relaxed);
    t2.nodes[u].w.store((0.1925 * ONE * 48.0) as i64, Relaxed);
    cfg.refresh_minimax_blend(&t2, u);
    let q_black = t2.nodes[u].q_effective(48, true);
    assert!(
        q_black < -0.25,
        "Minimax-blended backup must expose opponent's sharp refutation (got q_black={q_black}, raw=+0.1925)!"
    );

    // 4) Live tree search + reuse across 2 plies: baseline freezes in fixed color perspective & all inflight == 0 after settle!
    let (_, v10) = crate::checks::common::carbon_v9_and_v10_fixtures(false);
    let eval = crate::RayEval::decode(&v10, Some(2)).unwrap();
    let model: Model = Arc::new(crate::batch::Batcher::new(eval, 32));
    let mut engine = Mcts::new(
        model,
        Budget::PerMove(Duration::from_millis(30)),
        Config {
            threads: 2,
            batch: 16,
            max_eval_batch: 32,
            tree_nodes: 1 << 14,
            exact_empties: 0,
            scale: 0.0,
            dyn_utility: true,
            ..Config::default()
        },
    );
    let b0 = Board::START;
    let mv0 = engine.choose_since(b0, Instant::now()).unwrap();
    let base0 = engine.frozen_root_baseline_for_test().expect("baseline set");
    let b1 = b0.play(mv0);
    let mv1 = bits(b1.moves()).next().unwrap();
    let b2 = b1.play(mv1); // 2 edges down => same mover color => frozen baseline MUST equal base0!
    let _mv2 = engine.choose_since(b2, Instant::now()).unwrap();
    let base2 = engine.frozen_root_baseline_for_test().expect("baseline preserved on reuse");
    assert!(
        (base0 - base2).abs() < 1e-6,
        "Reused 2-ply tree must keep exact frozen color baseline ({base0} vs {base2})!"
    );
    engine.settle(None);
    let tr = engine.shared.tree();
    for idx in 0..tr.used() {
        assert_eq!(
            tr.nodes[idx].inflight.load(Relaxed),
            0,
            "inflight reservation leaked at node {idx}"
        );
    }
}

#[cfg(test)]
#[test]
fn shortlist_4ply_catches_adversarial_refutation_and_aborts_safely_on_tight_clock() {
    struct TrapEval {
        trap_a: u32,
        safe_b: u32,
        slow_us: u64,
    }
    impl Evaluator for TrapEval {
        fn eval_batch(&self, boards: &[Board], policy: &mut [[f32; 64]], value: &mut [f32]) {
            if self.slow_us > 0 {
                let end = Instant::now() + Duration::from_micros(self.slow_us);
                while Instant::now() < end {
                    std::hint::spin_loop();
                }
            }
            let b0 = Board::START;
            let s1_a = b0.play(self.trap_a);
            let s1_b = b0.play(self.safe_b);
            for ((&b, p), v) in boards.iter().zip(policy).zip(value) {
                p.fill(0.0);
                if b == b0 {
                    p[self.trap_a as usize] = 2.5;
                    p[self.safe_b as usize] = 2.2;
                    *v = 0.10;
                } else if b == s1_a {
                    // 1-ply looks slightly better for root (`-(-0.35) = +0.35` vs `+0.25`), baiting shallow search!
                    *v = -0.35;
                } else if b == s1_b {
                    *v = -0.25;
                } else if b.empty_count() == 56 {
                    // Ply-4 (`s4`, root mover perspective!): check whether square `trap_a` was the opening move
                    // If `trap_a` is occupied and `safe_b` is still empty, opponent refuted `trap_a` (`-0.90` for root)!
                    let occ = b.own | b.opp;
                    if (occ & (1u64 << self.trap_a)) != 0 && (occ & (1u64 << self.safe_b)) == 0 {
                        *v = -0.90;
                    } else if (occ & (1u64 << self.safe_b)) != 0 {
                        *v = 0.30;
                    } else {
                        *v = -0.20;
                    }
                } else {
                    *v = 0.0;
                }
            }
        }
    }

    let sqs: Vec<u32> = bits(Board::START.moves()).collect();
    let (trap_a, safe_b) = (sqs[0], sqs[1]);

    // With shortlist_4ply = true on 45ms budget (only a few playouts so MCTS stays shallow, then 4-ply shortlist audits!),
    // 4-ply shortlist verification MUST catch the -0.90 refutation of `trap_a` and pick `safe_b`!
    let mut eng_sl = Mcts::new(
        Arc::new(TrapEval { trap_a, safe_b, slow_us: 800 }),
        Budget::PerMove(Duration::from_millis(45)),
        Config {
            threads: 1,
            batch: 4,
            max_eval_batch: 64,
            tree_nodes: 1 << 12,
            exact_empties: 0,
            scale: 0.0,
            shortlist_4ply: true,
            ..Config::default()
        },
    );
    let t0 = Instant::now();
    let mv_sl = eng_sl.choose_since(Board::START, t0).unwrap();
    let dt_sl = t0.elapsed();
    assert_eq!(mv_sl, safe_b, "4-ply shortlist audit must reject refuted trap_a ({trap_a}) and choose safe_b ({safe_b})!");
    assert!(dt_sl < Duration::from_millis(45), "shortlist_4ply must respect strict clock ({dt_sl:?})");

    // Tight-clock safety test: slow evaluator (`9ms/call`) on `35ms` budget finishes PUCT around ~27ms (`< end=32ms`);
    // `verify_shortlist_4ply` MUST seed `est_batch_dur` from measured PUCT batch latency (`9ms`) rather than `900us`
    // so it refuses to start an unfinishable 9ms shortlist batch and never overruns 35ms!
    let mut eng_slow = Mcts::new(
        Arc::new(TrapEval { trap_a, safe_b, slow_us: 9_000 }),
        Budget::PerMove(Duration::from_millis(35)),
        Config {
            threads: 1,
            batch: 2,
            max_eval_batch: 16,
            tree_nodes: 1 << 12,
            exact_empties: 0,
            scale: 0.0,
            shortlist_4ply: true,
            ..Config::default()
        },
    );
    let t1 = Instant::now();
    let mv_slow = eng_slow.choose_since(Board::START, t1).unwrap();
    let dt_slow = t1.elapsed();
    assert!((Board::START.moves() >> mv_slow) & 1 == 1);
    assert!(dt_slow < Duration::from_millis(35), "tight-clock shortlist fallback must not overrun 35ms ({dt_slow:?})!");
}

#[cfg(test)]
#[test]
fn refresh_minimax_blend_never_inflates_shallow_blunders_and_handles_all_win_children() {
    let cfg = Config {
        dyn_utility: true,
        scale: 0.0,
        ..Config::default()
    };
    let t = Tree::new(64);
    t.len.store(1, Relaxed);
    t.nodes[0].reset(PASS, 1.0);
    assert!(t.expand(0, &[(0.5, 19), (0.5, 26)]));
    let u = 1usize; // Opponent's turn after root blunder `19`
    assert!(t.expand(u, &[(0.5, 18), (0.5, 20)]));
    let uk = t.kids(u).start;

    // 1) Shallow opponent replies (`cn = 2`, `cq = +0.50` for opponent -> `-0.50` for root):
    //    Old LCB code computed `-(0.50 - 0.35/sqrt(2)) = -0.253`, inflating root Q from `-0.50` to `-0.327`!
    t.nodes[uk].n.store(2, Relaxed);
    t.nodes[uk].w.store((0.50 * ONE * 2.0) as i64, Relaxed);
    t.nodes[uk + 1].n.store(2, Relaxed);
    t.nodes[uk + 1].w.store((0.50 * ONE * 2.0) as i64, Relaxed);
    t.nodes[u].n.store(24, Relaxed);
    t.nodes[u].w.store((-0.50 * ONE * 24.0) as i64, Relaxed);
    cfg.refresh_minimax_blend(&t, u);
    let q_shallow = t.nodes[u].q_effective(24, true);
    assert!(
        (q_shallow - (-0.50)).abs() < 1e-4,
        "Shallow opponent replies must NOT inflate blunder Q above mean_parent (-0.50), got {q_shallow}"
    );

    // 2) All children proven WIN (opponent loses every reply -> root wins `+1.0`):
    t.nodes[uk].proven.store(WIN, Relaxed);
    t.nodes[uk + 1].proven.store(WIN, Relaxed);
    cfg.refresh_minimax_blend(&t, u);
    let q_all_win = t.nodes[u].q_effective(24, true);
    assert!(
        q_all_win > 0.30,
        "All-WIN children must propagate positive parent value, got {q_all_win}"
    );
}

#[cfg(test)]
#[test]
fn build_2ply_solver_hints_caches_distinct_margin_when_dyn_utility_enabled() {
    let (_, v10_act) = crate::checks::common::carbon_v9_and_v10_fixtures(false);
    let eval = crate::RayEval::decode_with_margin(&v10_act, Some(4), true).unwrap();
    assert!(eval.has_margin());
    let b_pass17 = Board {
        own: 0x0000_0000_6070_18ff,
        opp: 0x0094_b4ff_9f8f_e700,
    };
    let child = b_pass17.play(bits(b_pass17.moves()).next().unwrap());
    let mb = if child.moves() != 0 { child } else { child.pass() };
    let (_, expected_v, expected_m) = eval.eval_board_dual(mb);
    assert!((expected_v - expected_m).abs() > 1e-3, "fixture v10 margin must differ from v_win");

    let engine = Mcts::new(
        Arc::new(eval),
        Budget::PerMove(Duration::from_millis(200)),
        Config {
            threads: 1,
            batch: 16,
            max_eval_batch: 16,
            tree_nodes: 1 << 12,
            exact_empties: 22,
            dyn_utility: true,
            ..Config::default()
        },
    );
    let s = &*engine.shared;
    let _ = s.build_2ply_solver_hints(b_pass17, 0, Instant::now() + Duration::from_secs(2));
    let (_, cached_v, cached_m) = s.cache.get_dual(mb).expect("child must be cached");
    assert!((cached_v - expected_v).abs() < 1e-6);
    assert!(
        (cached_m - expected_m).abs() < 1e-6,
        "build_2ply_solver_hints stored margin={cached_m} instead of real d_hat={expected_m}!"
    );
}

#[cfg(test)]
#[test]
fn d4_eval_cache_hits_all_eight_symmetries_with_exact_inverse_policy_and_preserves_forced_pass_sign() {
    let (_, v10_act) = crate::checks::common::carbon_v9_and_v10_fixtures(false);
    let eval = crate::RayEval::decode_with_margin(&v10_act, Some(4), true).unwrap();

    // Asymmetric midgame board with trivial D4 stabilizer (8 distinct orientations)
    let mut b = Board::START;
    for k in [0usize, 1, 2, 0, 3, 1, 0, 2, 1] {
        let mvs: Vec<u32> = bits(b.moves()).collect();
        b = b.play(mvs[k % mvs.len()]);
    }

    let sq_sym = |s: usize, sym: usize| -> usize {
        let (mut r, mut c) = (s / 8, s % 8);
        if sym & 4 != 0 {
            c = 7 - c;
        }
        for _ in 0..(sym % 4) {
            (r, c) = (c, 7 - r);
        }
        r * 8 + c
    };
    let map_bb = |mask: u64, sym: usize| -> u64 {
        bits(mask).fold(0u64, |acc, s| acc | (1u64 << sq_sym(s as usize, sym)))
    };

    let cache = EvalCache::new_with_d4(256, true);
    let (p0, v0, m0) = eval.eval_board_dual(b);
    assert!(cache.insert_dual(b, &p0, v0, m0));

    for sym in 0..8 {
        let b_sym = Board {
            own: map_bb(b.own, sym),
            opp: map_bb(b.opp, sym),
        };
        let (p_true, v_true, m_true) = eval.eval_board_dual(b_sym);
        let (p_hit, v_hit, m_hit) = cache
            .get_dual(b_sym)
            .unwrap_or_else(|| panic!("D4 EvalCache missed symmetry {sym}!"));
        assert!((v_hit - v_true).abs() < 1e-4, "sym={sym} v_hit={v_hit} vs v_true={v_true}");
        assert!((m_hit - m_true).abs() < 1e-4, "sym={sym} m_hit={m_hit} vs m_true={m_true}");
        for sq in 0..64 {
            assert!(
                (p_hit[sq] - p_true[sq]).abs() < 1e-4,
                "sym={sym} sq={sq} p_hit={} vs p_true={}",
                p_hit[sq],
                p_true[sq]
            );
        }
    }

    // Forced-pass sign invariance across all 8 symmetries (`pass_b` vs `pass_b.pass()` must NEVER collide or flip sign!)
    let pass_b = Board {
        own: 0x0000_0000_0000_0202,
        opp: 0x0000_0000_0000_0001,
    };
    let (pp1, pv1, pm1) = eval.eval_board_dual(pass_b);
    let (pp2, pv2, pm2) = eval.eval_board_dual(pass_b.pass());
    assert!((pv1 + pv2).abs() < 1e-5 && pv1.abs() > 1e-4);
    assert!(cache.insert_dual(pass_b, &pp1, pv1, pm1));
    assert!(cache.insert_dual(pass_b.pass(), &pp2, pv2, pm2));
    for sym in 0..8 {
        let pb_s = Board {
            own: map_bb(pass_b.own, sym),
            opp: map_bb(pass_b.opp, sym),
        };
        let (_, vh1, mh1) = cache.get_dual(pb_s).expect("forced-pass sym must hit");
        let (_, vh2, mh2) = cache.get_dual(pb_s.pass()).expect("passed sym must hit");
        assert!((vh1 - pv1).abs() < 1e-6 && (mh1 - pm1).abs() < 1e-6);
        assert!((vh2 - pv2).abs() < 1e-6 && (mh2 - pm2).abs() < 1e-6);
    }
}

#[cfg(test)]
#[test]
fn tt_dag_shares_deep_transposition_refutation_and_proven_states_across_move_orders() {
    use othello::eval::Evaluator;

    // Find a concrete real Othello position `b0` with two root moves `a1 != a2` and a shared reply `w`
    // such that `b0.play(a1).play(w).play(a2) == b0.play(a2).play(w).play(a1) == s_trans`.
    let mut cur = Board::START;
    let mut found = None;
    'search_pos: for step in 0..24usize {
        let rm: Vec<u32> = bits(cur.moves()).collect();
        for i in 0..rm.len() {
            for j in (i + 1)..rm.len() {
                let (a1, a2) = (rm[i], rm[j]);
                let c1 = cur.play(a1);
                let c2 = cur.play(a2);
                let wm = c1.moves() & c2.moves();
                for w in bits(wm) {
                    let g1 = c1.play(w);
                    let g2 = c2.play(w);
                    if (g1.moves() & (1u64 << a2)) != 0 && (g2.moves() & (1u64 << a1)) != 0 {
                        let s1 = g1.play(a2);
                        let s2 = g2.play(a1);
                        if s1 == s2 && s1.moves() != 0 {
                            found = Some((cur, a1, a2, w, s1));
                            break 'search_pos;
                        }
                    }
                }
            }
        }
        cur = cur.play(rm[(step * 3 + 1) % rm.len()]);
    }
    let (b0, a1, a2, w_mid, s_trans) = found.expect("must find a real 3-ply Othello transposition");

    struct TransTrapEval {
        b0: Board,
        a1: u32,
        a2: u32,
        w_mid: u32,
        s_trans: Board,
    }
    impl Evaluator for TransTrapEval {
        fn eval_batch(&self, boards: &[Board], policy: &mut [[f32; 64]], value: &mut [f32]) {
            let c1 = self.b0.play(self.a1);
            let c2 = self.b0.play(self.a2);
            let g1 = c1.play(self.w_mid);
            let g2 = c2.play(self.w_mid);
            for (k, &b) in boards.iter().enumerate() {
                policy[k] = [-4.0; 64];
                if b == self.b0 {
                    // Explore `a1` heavily first (`prior ~0.95`), then `a2` later (`prior ~0.05`)
                    policy[k][self.a1 as usize] = 6.0;
                    policy[k][self.a2 as usize] = 3.0;
                    value[k] = 0.0;
                } else if b == c1 || b == c2 {
                    policy[k][self.w_mid as usize] = 8.0;
                    value[k] = 0.0;
                } else if b == g1 {
                    policy[k][self.a2 as usize] = 8.0;
                    value[k] = 0.0;
                } else if b == g2 {
                    policy[k][self.a1 as usize] = 8.0;
                    value[k] = 0.0;
                } else if b == self.s_trans {
                    // Static eval at `s_trans` (White to move) FALSELY says White is losing (-0.90 => +0.90 for Black!)
                    let first_w = bits(b.moves()).next().unwrap() as usize;
                    policy[k][first_w] = 8.0;
                    value[k] = -0.90;
                } else if b.empty_count() < self.s_trans.empty_count() {
                    // 1+ ply deeper below `s_trans`: Black to move at `s_trans - 1` is CRUSHED (-0.95), White at `s_trans - 2` WINS (+0.95)!
                    let d = self.s_trans.empty_count() - b.empty_count();
                    value[k] = if d % 2 == 1 { -0.95 } else { 0.95 };
                } else {
                    // Alternative side-branches above `s_trans` are neutral (`0.0`) so search focuses on `w_mid -> s_trans`!
                    value[k] = 0.0;
                }
            }
        }
    }

    // Deterministic playout-by-playout trace stopping on the VERY FIRST transposition hit via `a2 -> w_mid -> a1`:
    let run_until_second_order_hits_trans = |tt_dag: bool| -> (f32, u64) {
        let eval: Model = Arc::new(TransTrapEval { b0, a1, a2, w_mid, s_trans });
        let m = Mcts::new(
            eval,
            Budget::PerMove(Duration::from_millis(1000)),
            Config {
                threads: 1,
                batch: 1,
                exact_empties: 0,
                handoff: Some(0),
                mpc: false,
                scale: 0.0,
                cpuct: 1.25,
                tt_dag,
                ..Config::default()
            },
        );
        m.shared.prepare_new_search();
        let t = m.shared.tree();
        t.len.store(1, Relaxed);
        t.nodes[0].reset(PASS, 1.0);
        let mut batch = Batch {
            boards: Vec::with_capacity(4),
            paths: (0..4).map(|_| Vec::with_capacity(64)).collect(),
            path_boards: (0..4).map(|_| Vec::with_capacity(64)).collect(),
            leaves: 0,
            limit: 1,
            blocked: Vec::with_capacity(64),
            policy: vec![[0.0; 64]; 4],
            value: vec![0.0; 4],
            margin: vec![0.0; 4],
        };
        let end = Instant::now() + Duration::from_secs(5);
        for _step in 0..64 {
            let _ = m.shared.collect::<true>(0, b0, end, 0, &mut batch, None);
            let n = batch.leaves;
            if n > 0 {
                m.shared.model.eval_batch(&batch.boards[..n], &mut batch.policy[..n], &mut batch.value[..n]);
                batch.margin[..n].copy_from_slice(&batch.value[..n]);
                m.shared.publish::<true>(&batch);
            }
            m.shared.unblock::<true>(&mut batch);

            // Check if `a2 -> w_mid -> a1` (`s_trans`) has just been visited (`n >= 1`)!
            if t.nodes[0].state.load(Relaxed) == EXPANDED {
                if let Some(k_a2) = t.kids(0).find(|&k| t.nodes[k].mv.load(Relaxed) == a2 as u8) {
                    if t.nodes[k_a2].state.load(Relaxed) == EXPANDED {
                        if let Some(k_w) = t.kids(k_a2).find(|&k| t.nodes[k].mv.load(Relaxed) == w_mid as u8) {
                            if t.nodes[k_w].state.load(Relaxed) == EXPANDED {
                                if let Some(k_s) = t.kids(k_w).find(|&k| t.nodes[k].mv.load(Relaxed) == a1 as u8) {
                                    let cn = t.nodes[k_s].n.load(Relaxed);
                                    if cn >= 1 {
                                        return (t.nodes[k_s].q(cn), m.shared.count.tt_hits.load(Relaxed));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        panic!("second move order `a2 -> w_mid -> a1` never reached s_trans within 64 playouts");
    };

    let (q_off, hits_off) = run_until_second_order_hits_trans(false);
    let (q_on, hits_on) = run_until_second_order_hits_trans(true);
    assert_eq!(hits_off, 0);
    assert!(hits_on >= 1, "expected tt_dag to hit StateTT on s_trans via second move order, got 0");
    assert!(
        q_on < q_off - 0.14 && q_on < -0.80,
        "expected tt_dag to propagate deeper refutation on transposition hit: q_off={q_off}, q_on={q_on}"
    );

    // 2. Direct StateTT proof sharing check: proven state stored under one move order is read back identically,
    //    while `s_trans.pass()` never collides with `s_trans`.
    let tt = StateTT::new(1024);
    tt.bump_epoch();
    tt.record_backup(s_trans, 0.75);
    tt.record_backup(s_trans, 0.85);
    let (q_s, n_s, p_s) = tt.lookup(s_trans).expect("s_trans must be in StateTT");
    assert_eq!(n_s, 2);
    assert_eq!(p_s, 0);
    assert!((q_s - 0.80).abs() < 1e-4, "expected mean 0.80, got {q_s}");
    assert!(tt.lookup(s_trans.pass()).is_none(), "forced-pass swap must never collide with s_trans");
    tt.record_proven(s_trans, WIN);
    let (_, _, p_s2) = tt.lookup(s_trans).unwrap();
    assert_eq!(p_s2, WIN);

    // 3. Regression test (root already proven in StateTT from an earlier ply):
    //    `leaf == root` (`path.len() == 1`) must still expand root children rather than setting
    //    `nodes[root].state = SETTLED` (which previously livelocked sibling workers in `descend`!).
    let eval_r: Model = Arc::new(TransTrapEval { b0, a1, a2, w_mid, s_trans });
    let mut m_root = Mcts::new(
        eval_r,
        Budget::PerMove(Duration::from_millis(20)),
        Config {
            threads: 4,
            batch: 8,
            exact_empties: 0,
            handoff: Some(0),
            mpc: false,
            scale: 0.0,
            tt_dag: true,
            ..Config::default()
        },
    );
    let _ = m_root.shared.cache.insert(b0, &[0.0; 64], 0.5);
    m_root.shared.state_tt.record_proven(b0, WIN);
    let mv_r = m_root.choose_since(b0, Instant::now()).expect("must return legal move even when root is in StateTT");
    assert!((b0.moves() >> mv_r) & 1 == 1);
    m_root.new_game();
}
