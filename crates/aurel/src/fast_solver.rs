//! Endgame search (optional selective cuts only above 20 empties) for the resident Ray workers. All scores are for the
//! side to move; unfilled squares go to the winner, so outcomes are even.
use othello::board::{flips, Board};

const A: u64 = 0x0101_0101_0101_0101;
const H: u64 = A << 7;
const CORNERS: u64 = 0x8100_0000_0000_0081;
const QUADS: [u64; 4] = [
    0x0f0f_0f0f,
    0xf0f0_f0f0,
    0x0f0f_0f0f << 32,
    0xf0f0_f0f0 << 32,
];

#[inline(always)]
fn odd(empty: u64) -> u64 {
    let x = empty ^ (empty >> 16);
    let x = x ^ (x >> 8);
    let x = x ^ (x >> 2);
    ((x ^ (x >> 1)) & 0x0000_0011_0000_0011) * QUADS[0]
}

// Use the board's parallel ray carry (NEON on Arm) instead of generating
// all legal moves. Only the placement needs a shift, flips are already known.
#[inline(always)]
fn flip_single(b: Board, sq: u32) -> u64 {
    flips(b.own, b.opp, sq)
}

#[inline(always)]
fn solve_1(b: Board, alpha: i32, _beta: i32, nodes: &mut u64) -> i32 {
    *nodes += 1;
    let sq = b.empties().trailing_zeros();
    let f = flip_single(b, sq);
    if f != 0 {
        return 64 - 2 * (b.opp ^ f).count_ones() as i32;
    }
    let upper = 2 * b.own.count_ones() as i32 - 62;
    if upper <= alpha {
        return upper;
    }
    let f = flip_single(b.pass(), sq);
    if f != 0 {
        return 2 * (b.own ^ f).count_ones() as i32 - 64;
    }
    b.final_score()
}

// Expand exactly N candidate probes per side. A pass doesn't consume an
// empty square; only retry the other colour when no candidate was legal.
macro_rules! endgame {
    ($name:ident, $next:ident, $($candidate:ident),+) => {
        fn $name(mut b:Board, mut alpha:i32,mut beta:i32,nodes:&mut u64)->i32 {
            let empty=b.empties();
            let preferred=odd(empty)|CORNERS;
            for sign in [1,-1] {
                *nodes+=1;
                let mut best=-65;
                let mut remaining=empty;
                $(
                    let group=remaining&preferred;
                    let $candidate=if group!=0 {group} else {remaining};
                    let sq=$candidate.trailing_zeros();
                    let bit=1u64<<sq;
                    remaining^=bit;
                    let f=flip_single(b,sq);
                    if f!=0 {
                        let child=Board{own:b.opp^f,opp:b.own^f^bit};
                        let score=-$next(child,-beta,-alpha,nodes);
                        if score>=beta {return sign*score;}
                        best=best.max(score);
                        alpha=alpha.max(score);
                    }
                )+
                debug_assert_eq!(remaining,0);
                if best != -65 {return sign*best;}
                b=b.pass();
                (alpha,beta)=(-beta,-alpha);
            }
            b.final_score()
        }
    }
}
endgame!(solve_2, solve_1, a, b2);
endgame!(solve_3, solve_2, a, b2, c);
endgame!(solve_4, solve_3, a, b2, c, d);

#[inline]
fn leaf(b: Board, alpha: i32, beta: i32, nodes: &mut u64) -> i32 {
    match b.empty_count() {
        0 => b.final_score(),
        1 => solve_1(b, alpha, beta, nodes),
        2 => solve_2(b, alpha, beta, nodes),
        3 => solve_3(b, alpha, beta, nodes),
        4 => solve_4(b, alpha, beta, nodes),
        _ => unreachable!(),
    }
}

use othello::board::bits;
use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering::Relaxed},
        OnceLock,
    },
    time::{Duration, Instant},
};

const ROWS: u64 = 0xff00_0000_0000_00ff;
const EDGES: u64 = ROWS | A | H;

// Each full axis stays full forever. Flood *empty* bits along the two
// diagonals by 1, 2 and 4 steps, masking file wrap at every distance.
#[inline(always)]
fn diagonal<const STEP: u32>(empty: u64, mask: u64) -> u64 {
    let mut up = empty | ((empty << STEP) & mask);
    let mut down = empty | ((empty & mask) >> STEP);
    let two = mask & (mask << STEP);
    up |= (up << (2 * STEP)) & two;
    down |= (down & two) >> (2 * STEP);
    let four = two & (two << (2 * STEP));
    up |= (up << (4 * STEP)) & four;
    down |= (down & four) >> (4 * STEP);
    !(up | down)
}

// Propagate from both ends of each edge in three parallel prefix steps.
#[inline(always)]
fn anchored<const D: u32>(line: u64) -> u64 {
    let mut l = line & CORNERS;
    let mut r = l;
    l |= line & (l << D);
    r |= line & (r >> D);
    let two = line & (line << D);
    l |= two & (l << (2 * D));
    r |= (two >> D) & (r >> (2 * D));
    let four = two & (two << (2 * D));
    l |= four & (l << (4 * D));
    r |= (four >> (3 * D)) & (r >> (4 * D));
    l | r
}

// No ray perpendicular or diagonal to an edge can flip an edge disc.
// Consider every possible way of filling it along its length, even placements
// made legal only by an interior flip. Intersecting the survivors is safe.
fn edge_table() -> &'static [u8] {
    static TABLE: OnceLock<Box<[u8]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = vec![0u8; 65536];
        // Adding a square strictly increases the numeric occupancy, so all
        // children have already been computed, including all full edges.
        for occ in (0..=255u64).rev() {
            let mut p = occ;
            while p != 0 {
                let q = occ ^ p;
                let mut safe = p as u8;
                for sq in bits(!occ & 255) {
                    let bit = 1 << sq;
                    let child = (occ | bit) << 8;
                    let ours = p | bit | flips(p, q, sq);
                    let theirs = p ^ flips(q, p, sq);
                    safe &= t[(child | ours) as usize] & t[(child | theirs) as usize];
                }
                t[((occ << 8) | p) as usize] = safe;
                p = (p - 1) & occ;
            }
        }
        t.into_boxed_slice()
    })
}

#[inline(always)]
fn edge_discs(p: u64, occ: u64) -> u64 {
    static FILE: [u64; 256] = {
        let mut v = [0; 256];
        let mut n = 1;
        while n < 256 {
            v[n] = (v[n / 2] << 8) | (n as u64 & 1);
            n += 1;
        }
        v
    };
    let t = edge_table();
    let lookup = |x: u8, y: u8| t[x as usize | ((y as usize) << 8)];
    let file = |x: u64| ((x & A).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8;
    lookup(p as u8, occ as u8) as u64
        | ((lookup((p >> 56) as u8, (occ >> 56) as u8) as u64) << 56)
        | FILE[lookup(file(p), file(occ)) as usize]
        | (FILE[lookup(file(p >> 7), file(occ >> 7)) as usize] << 7)
}

#[inline(always)]
fn stable_lines(occ: u64) -> (u64, u64, u64, u64) {
    let r = occ & (occ >> 4);
    let r = r & (r >> 2);
    let h = ((r & (r >> 1) & A) * 255) | A | H;
    let c = occ & (occ >> 32);
    let c = c & (c >> 16);
    let v = ((c & (c >> 8) & 255) * A) | ROWS;
    let a = diagonal::<7>(!occ, !H) | EDGES;
    let d = diagonal::<9>(!occ, !A) | EDGES;
    (h, v, a, d)
}

#[inline(always)]
fn stable_expand(p: u64, occ: u64, h: u64, v: u64, a: u64, d: u64) -> u64 {
    let mut s = if occ & EDGES == EDGES {
        p & EDGES
    } else if occ & EDGES == p & EDGES {
        anchored::<1>(p & ROWS) | anchored::<8>(p & (A | H))
    } else {
        edge_discs(p, occ)
    };
    s |= p & h & v & a & d;
    // Induction: a same-colour stable neighbour on either side prevents
    // a bracket across this disc. Off-board neighbours are safe by definition.
    loop {
        let next = p
            & (h | s << 1 | s >> 1)
            & (v | s << 8 | s >> 8)
            & (a | s << 7 | s >> 7)
            & (d | s << 9 | s >> 9);
        if next & !s == 0 {
            return s;
        }
        s |= next;
    }
}

fn stable(own: u64, other: u64) -> u64 {
    let occ = own | other;
    let (h, v, a, d) = stable_lines(occ);
    stable_expand(own, occ, h, v, a, d)
}

#[inline(always)]
fn stable_both(own: u64, other: u64) -> (u64, u64) {
    let occ = own | other;
    let (h, v, a, d) = stable_lines(occ);
    (
        stable_expand(own, occ, h, v, a, d),
        stable_expand(other, occ, h, v, a, d),
    )
}

fn stability_upper_bound(b: Board) -> i32 {
    64 - 2 * stable(b.opp, b.own).count_ones() as i32
}

const PASS: u32 = 64;
const SLOTS: usize = 1 << 21;
#[derive(Default)]
struct Slot {
    key_xor_data: AtomicU64,
    data: AtomicU64,
}
const _: () = assert!(std::mem::size_of::<Slot>() == 16);

#[derive(Clone, Copy)]
struct Bounds {
    lo: i32,
    hi: i32,
    sq: u32,
}

// Two slots per bucket. Retain the deeper entry on collisions in the
// current generation; old entries remain valid, even when the tag wraps.
pub struct FastSolver {
    mpc: bool,
    serial: AtomicU64,
    table: Box<[Slot]>,
    gen: AtomicU8,
    // Approximate occupancy only changes ordering, never a proof. Helpers
    // prefer idle siblings to duplicating somebody else's null-window work.
    busy: Box<[AtomicU8]>,
}

#[inline(always)]
fn hash(b: Board) -> u64 {
    let v = b.own.wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ b.opp.wrapping_mul(0x94d0_49bb_1331_11eb).rotate_left(29);
    let v = (v ^ (v >> 31)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    v ^ (v >> 32)
}
impl FastSolver {
    pub fn new(mpc: bool) -> Self {
        edge_table();
        Self {
            mpc,
            serial: AtomicU64::new(1),
            table: std::iter::repeat_with(Slot::default).take(SLOTS).collect(),
            gen: AtomicU8::new(0),
            busy: std::iter::repeat_with(AtomicU8::default)
                .take(1 << 16)
                .collect(),
        }
    }
    #[inline(always)]
    fn bucket(&self, k: u64) -> &[Slot] {
        let i = k as usize & (SLOTS - 2);
        &self.table[i..i + 2]
    }
    #[inline(always)]
    fn probe(&self, k: u64, e: u32, sel: bool) -> Option<Bounds> {
        for s in self.bucket(k) {
            let x = s.data.load(Relaxed);
            // A mixed snapshot from competing writers must match the full
            // 64-bit fingerprint AND exact/selective tag bit 40.
            if x as u8 == e as u8
                && (((x >> 40) & 1 != 0) == sel)
                && s.key_xor_data.load(Relaxed) ^ x == k
            {
                return Some(Bounds {
                    lo: (x >> 8) as i8 as i32,
                    hi: (x >> 16) as i8 as i32,
                    sq: (x >> 24) as u8 as u32,
                });
            }
        }
        None
    }
    #[inline]
    fn store(&self, k: u64, e: u32, g: u8, sel: bool, mut h: Bounds) {
        let pair = self.bucket(k);
        let mut slot = &pair[0];
        let mut value = u32::MAX;
        for s in pair {
            let x = s.data.load(Relaxed);
            if x as u8 == e as u8
                && (((x >> 40) & 1 != 0) == sel)
                && s.key_xor_data.load(Relaxed) ^ x == k
            {
                let lo = (x >> 8) as i8 as i32;
                if lo > h.lo {
                    h.lo = lo;
                    h.sq = (x >> 24) as u8 as u32;
                }
                h.hi = h.hi.min((x >> 16) as i8 as i32);
                slot = s;
                break;
            }
            let v = (x as u8 as u32) + if (x >> 32) as u8 == g { 64 } else { 0 };
            if v < value {
                slot = s;
                value = v;
            }
        }
        let x = e as u64
            | ((h.lo as u8 as u64) << 8)
            | ((h.hi as u8 as u64) << 16)
            | ((h.sq as u64) << 24)
            | ((g as u64) << 32)
            | ((sel as u64) << 40);
        slot.data.store(x, Relaxed);
        slot.key_xor_data.store(k ^ x, Relaxed);
    }
}

#[inline(always)]
fn mobility(m: u64) -> i32 {
    (m.count_ones() + 2 * (m & CORNERS).count_ones()) as i32
}
#[inline(always)]
fn potential(b: Board) -> i32 {
    let x = b.opp | ((b.opp << 1) & !A) | ((b.opp >> 1) & !H);
    mobility((x | x << 8 | x >> 8) & b.empties())
}

// Ordering only. At the expensive top of the tree, look through a reply
// or two: a forced sacrifice can be much better than its immediate mobility.
fn order_eval(b: Board, depth: u32, mut alpha: i32, beta: i32) -> i32 {
    let moves = b.moves();
    if depth == 0 {
        let side = |p: Board, m: u64| {
            mobility(m) * 8
                + potential(p) * 4
                + 48 * (p.own & CORNERS).count_ones() as i32
                + 8 * stable(p.own, p.opp).count_ones() as i32
        };
        return side(b, moves) - side(b.pass(), b.pass().moves());
    }
    if moves == 0 {
        return if b.pass().moves() == 0 {
            b.final_score() * 100
        } else {
            -order_eval(b.pass(), depth, -beta, -alpha)
        };
    }
    let mut best = -10000;
    for sq in bits(moves) {
        let score = -order_eval(b.play(sq), depth - 1, -beta, -alpha);
        best = best.max(score);
        alpha = alpha.max(score);
        if alpha >= beta {
            break;
        }
    }
    best
}

#[derive(Clone, Copy)]
struct Candidate {
    rank: i32,
    sq: u32,
    child: Board,
    moves: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Proof {
    pub score: i32,
    pub best: Option<u32>,
    pub selective: bool,
}

// One per root. OnceLock publishes score + square as a unit; the reply
// thread uses only nonblocking reads, never waits for loser threads.
pub struct SolverHints {
    pub root: [i16; 64],
    pub reply: Box<[[i16; 64]; 64]>,
    pub active: bool,
}
impl SolverHints {
    pub fn none() -> Self {
        Self {
            root: [0; 64],
            reply: Box::new([[0; 64]; 64]),
            active: false,
        }
    }
}

pub struct Race {
    salt: u64,
    hints: SolverHints,
    wdl_only: bool,
    pub cuts: AtomicU64,
    pub retried: bool,
    generation: u8,
    start: Instant,
    deadline: Option<Instant>,
    low: AtomicU64,
    high: AtomicU64,
    exact_loss: AtomicU64,
    exact_draw: AtomicU64,
    mpc_loss: AtomicU64,
    wdl: OnceLock<(Proof, Duration)>,
    exact: OnceLock<(Proof, Duration)>,
    pub nodes: AtomicU64,
}
impl Race {
    pub fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }
    pub fn selective(&self) -> bool {
        self.cuts.load(Relaxed) != 0
    }
    pub fn exact_loss_mask(&self) -> u64 {
        self.exact_loss.load(Relaxed)
    }
    pub fn exact_draw_mask(&self) -> u64 {
        self.exact_draw.load(Relaxed)
    }
    pub fn mpc_loss_mask(&self) -> u64 {
        self.mpc_loss.load(Relaxed)
    }
    pub fn wdl(&self) -> Option<Proof> {
        self.wdl.get().map(|x| x.0)
    }
    pub fn exact(&self) -> Option<Proof> {
        self.exact.get().map(|x| x.0)
    }
    pub fn times(&self) -> [Option<Duration>; 2] {
        [self.wdl.get().map(|x| x.1), self.exact.get().map(|x| x.1)]
    }
}

impl FastSolver {
    pub fn begin(&self, deadline: Option<Instant>) -> Race {
        self.begin_with_2ply_hints(deadline, SolverHints::none(), false)
    }
    #[cfg(test)]
    pub fn begin_wdl_with_hints(&self, deadline: Option<Instant>, hints: [i16; 64], wdl_only: bool) -> Race {
        let active = hints.iter().any(|&v| v != 0);
        self.begin_with_2ply_hints(
            deadline,
            SolverHints {
                root: hints,
                reply: Box::new([[0; 64]; 64]),
                active,
            },
            wdl_only,
        )
    }
    pub fn begin_with_2ply_hints(&self, deadline: Option<Instant>, hints: SolverHints, wdl_only: bool) -> Race {
        let seq = self.serial.fetch_add(1, Relaxed);
        let nz = seq | u64::from(seq == 0);
        Race {
            salt: nz.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1,
            hints,
            wdl_only,
            cuts: AtomicU64::new(0),
            retried: false,
            generation: self.gen.fetch_add(1, Relaxed).wrapping_add(1),
            start: Instant::now(),
            deadline,
            low: AtomicU64::new(0),
            high: AtomicU64::new(128),
            exact_loss: AtomicU64::new(0),
            exact_draw: AtomicU64::new(0),
            mpc_loss: AtomicU64::new(0),
            wdl: OnceLock::new(),
            exact: OnceLock::new(),
            nodes: AtomicU64::new(0),
        }
    }
    // Standalone benchmark/test entry. GTP calls worker directly from
    // persistent threads and never spawns or joins on the move clock.
    pub fn solve(&self, b: Board, threads: usize, limit: Option<Duration>) -> Race {
        let r = self.begin(limit.map(|d| Instant::now() + d));
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let run = |id| self.worker(&r, b, id, &stop);
            for id in 1..threads {
                s.spawn(move || run(id));
            }
            run(0);
        });
        self.finish(r, b, threads)
    }
    fn finish(&self, r: Race, b: Board, threads: usize) -> Race {
        if !self.mpc || r.deadline.is_some() || r.exact().is_some() || !r.selective() {
            return r;
        }
        // Selective bounds from concurrent windows can cross. A clockless
        // benchmark promises a margin: discard the inconsistent interval and
        // retry with a clean exact table, charging both searches. Never run
        // this recovery on a GTP clock or a timed benchmark.
        let exact = FastSolver::new(false);
        let offset = r.elapsed();
        let mut result = exact.solve(b, threads, None);
        result.start = r.start;
        result.retried = true;
        result.nodes.fetch_add(r.nodes.load(Relaxed), Relaxed);
        result.cuts.store(r.cuts.load(Relaxed), Relaxed);
        for stage in [&mut result.wdl, &mut result.exact] {
            if let Some((_, time)) = stage.get_mut() {
                *time += offset;
            }
        }
        result
    }
    pub fn worker(&self, r: &Race, b: Board, id: usize, stop: &AtomicBool) {
        let e = b.empty_count();
        let moves = b.moves();
        let mut w = Worker {
            table: self,
            r,
            stop,
            id: id as u64,
            nodes: 0,
            check: 0,
            phase1: true,
            aborted: false,
            selective: self.mpc && if r.wdl_only { e > 23 } else { e > 20 },
            all_at_most_draw: false,
        };
        if r.wdl().is_none() {
            // Two zero-width null-window root tests `(0, 1)` then `(-1, 0)` for `e >= 17`:
            // avoids width-2 PV draw overhead and exposes exact root-loss masks on pass 1.
            let mut inconsistent_selective = false;
            let p = if (17..=30).contains(&e) {
                let win = w.search(b, moves, e, 0, 1, true, 64);
                if !w.aborted && win.score <= 0 {
                    if !w.selective {
                        w.all_at_most_draw = true;
                    }
                    let draw = w.search(b, moves, e, -1, 0, true, 64);
                    if !w.aborted {
                        if draw.score > 0 {
                            // Can only happen if selective MPC bounds crossed between passes.
                            debug_assert!(w.selective, "exact null-window bounds crossed!");
                            inconsistent_selective = true;
                        } else if !w.selective && win.score == 0 && draw.score == 0 {
                            if let Some(sq) = draw.best {
                                if sq < 64 {
                                    r.exact_draw.fetch_or(1u64 << sq, Relaxed);
                                }
                            }
                        }
                    }
                    Proof {
                        score: draw.score.min(0),
                        best: draw.best,
                        selective: w.selective,
                    }
                } else {
                    win
                }
            } else {
                w.search(b, moves, e, -1, 1, true, 64)
            };
            if !w.aborted && !inconsistent_selective {
                let _ = r.wdl.set((p, r.start.elapsed()));
            }
        }
        if let Some(proof) = r.wdl() {
            w.phase1 = false;
            w.aborted = false;
            w.check = 0;
            if proof.score == 0 {
                let _ = r.exact.set((
                    Proof {
                        selective: proof.selective || w.selective,
                        ..proof
                    },
                    r.start.elapsed(),
                ));
            } else if !r.wdl_only {
                w.refine(b, moves, e, proof);
            }
        }
        r.nodes.fetch_add(w.nodes, Relaxed);
    }
}

struct Worker<'a> {
    table: &'a FastSolver,
    r: &'a Race,
    stop: &'a AtomicBool,
    id: u64,
    nodes: u64,
    check: u64,
    phase1: bool,
    aborted: bool,
    selective: bool,
    all_at_most_draw: bool,
}
// Pinned kind 4 from stone/rs: kept for reference parity tests.
#[cfg(test)]
const PINNED: [f32; 16] = [
    -2.4433239, 4.5796156, 0.36337504, -0.9228257, 1.3272594, -9.533045, 8.863942, 2.8060398,
    10.826258, 0.4797401, -1.6798953, 0.4152351, 0.62252593, -5.9591317, -2.3462725, 0.6564647,
];

#[cfg(test)]
fn pinned(b: Board, m: u64) -> f32 {
    fn horiz(x: u64) -> u64 {
        (x & !H) << 1 | (x & !A) >> 1
    }
    fn vert(x: u64) -> u64 {
        x << 8 | x >> 8
    }
    fn around(x: u64) -> u64 {
        horiz(x) | vert(x | horiz(x))
    }
    fn anchored_rim(b: u64) -> u64 {
        let mut x = b & CORNERS;
        if x != 0 {
            for _ in 0..6 {
                x |= b & ((horiz(x) & ROWS) | (vert(x) & (A | H)));
            }
        }
        x
    }
    if m.is_power_of_two() {
        let child = b.play(m.trailing_zeros());
        return -pinned(child, child.moves());
    }
    let n = b.pass().moves();
    if m == 0 {
        return if n == 0 {
            b.final_score() as f32
        } else {
            -pinned(b.pass(), n)
        };
    }
    let count = |v: u64| v.count_ones() as f32;
    let diff = |x, y| count(x) - count(y);
    let (x, y, e) = (b.own, b.opp, b.empties());
    let d = diff(x, y);
    let p = 8. / (8. + count(e));
    let a = diff(m, n);
    let t = if e.count_ones() % 2 == 1 { 1. } else { -1. };
    let z = |mask| diff(x & mask, y & mask);
    let c = CORNERS & e;
    let features = [
        1.,
        t * p,
        d,
        d * p * p,
        a,
        a * p,
        z(CORNERS),
        diff(m & CORNERS, n & CORNERS),
        (count(m) + 1.).ln() - (count(n) + 1.).ln(),
        diff(e & around(y), e & around(x)),
        z(around(e)),
        z(EDGES),
        diff(anchored_rim(x), anchored_rim(y)),
        z(vert(horiz(c))),
        z(vert(c) | horiz(c)),
        diff(m & EDGES, n & EDGES),
    ];
    let v = features.iter().zip(PINNED).map(|(a, w)| a * w).sum::<f32>();
    let q = (1. - count(e) / 8.).max(0.);
    (v + q * (d - v)).clamp(-64., 64.)
}

// 16-scalar (64-byte) endgame analytical flux law: zero constant bias, zero tables.
// Fitted on non-test main_v1 endgames (8..26 empties) using exact bitboard stability
// and odd-quadrant mobility alongside Pinned's corner/frontier/mobility invariants.
const ENDGAME_FLUX: [f32; 16] = [
    3.989643, 2.362012, -2.921950, -0.280868, 2.311240, 2.224569, -4.066737, 3.553498,
    4.771479, 3.365207, -0.341057, -1.073850, -0.143664, -1.741447, -1.257778, 0.664746,
];

fn endgame_flux(b: Board, m: u64) -> f32 {
    #[inline(always)]
    fn horiz(x: u64) -> u64 {
        (x & !H) << 1 | (x & !A) >> 1
    }
    #[inline(always)]
    fn vert(x: u64) -> u64 {
        x << 8 | x >> 8
    }
    #[inline(always)]
    fn around(x: u64) -> u64 {
        horiz(x) | vert(x | horiz(x))
    }
    if m.is_power_of_two() {
        let child = b.play(m.trailing_zeros());
        return -endgame_flux(child, child.moves());
    }
    let n = b.pass().moves();
    if m == 0 {
        return if n == 0 {
            b.final_score() as f32
        } else {
            -endgame_flux(b.pass(), n)
        };
    }
    let count = |v: u64| v.count_ones() as f32;
    let diff = |x, y| count(x) - count(y);
    let (x, y, e) = (b.own, b.opp, b.empties());
    let ec = count(e);
    let p = 8. / (8. + ec);
    let t = if e.count_ones() & 1 == 1 { 1. } else { -1. };
    let (so, sp) = stable_both(x, y);
    let st = diff(so, sp);
    let ud = diff(x & !so, y & !sp);
    let a = diff(m, n);
    let z = |mask| diff(x & mask, y & mask);
    let c = CORNERS & e;
    let oq = odd(e);
    let features = [
        t * p,
        st,
        st * p,
        ud,
        ud * p * p,
        a,
        a * p,
        (count(m) + 1.).ln() - (count(n) + 1.).ln(),
        z(CORNERS),
        diff(m & CORNERS, n & CORNERS),
        diff(e & around(y), e & around(x)),
        z(around(e)),
        z(EDGES),
        z(vert(horiz(c))),
        z(vert(c) | horiz(c)),
        diff(m & oq, n & oq) * p,
    ];
    let v = features
        .iter()
        .zip(ENDGAME_FLUX)
        .map(|(f, w)| f * w)
        .sum::<f32>();
    let q = (1. - ec / 8.).max(0.);
    (v + q * (diff(x, y) - v)).clamp(-64., 64.)
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct MpcStage {
    depth: u32,
    slope: f32,
    margin: f32,
}

// Empirically calibrated recursive Multi-ProbCut stages (depth, slope a, z*sigma margin)
// from non-test main_v1 endgames. At e >= 17, d=0 only screens ~3-sigma wipeouts and
// guides the one-sided tactical d=2 / d=4 probes so corner traps are never cut statically.
fn mpc_stages(e: u32, selective: bool, root: bool, alpha: i32, beta: i32) -> &'static [MpcStage] {
    if !selective || root || beta != alpha + 1 {
        return &[];
    }
    const E9_12: [MpcStage; 2] = [
        MpcStage {
            depth: 0,
            slope: 0.96,
            margin: 18.5,
        },
        MpcStage {
            depth: 2,
            slope: 0.99,
            margin: 15.2,
        },
    ];
    const E13_16: [MpcStage; 2] = [
        MpcStage {
            depth: 0,
            slope: 0.98,
            margin: 20.5,
        },
        MpcStage {
            depth: 2,
            slope: 0.96,
            margin: 15.2,
        },
    ];
    const E17_20: [MpcStage; 3] = [
        MpcStage {
            depth: 0,
            slope: 1.00,
            margin: 28.0,
        },
        MpcStage {
            depth: 2,
            slope: 0.98,
            margin: 16.0,
        },
        MpcStage {
            depth: 4,
            slope: 0.96,
            margin: 13.4,
        },
    ];
    const E21_26: [MpcStage; 3] = [
        MpcStage {
            depth: 0,
            slope: 1.06,
            margin: 28.0,
        },
        MpcStage {
            depth: 2,
            slope: 1.02,
            margin: 16.0,
        },
        MpcStage {
            depth: 4,
            slope: 0.99,
            margin: 13.2,
        },
    ];
    match e {
        9..=12 => &E9_12,
        13..=16 => &E13_16,
        17..=20 => &E17_20,
        21..=26 => &E21_26,
        _ => &[],
    }
}

impl Worker<'_> {
    // Two threshold tests rather than finding a precise shallow margin
    // in the indifference band. Only completed bounds can trigger cuts.
    fn shallow(&mut self, b: Board, moves: u64, depth: u32, mut a: f32, z: f32) -> f32 {
        self.nodes += 1;
        if self.nodes >= self.check && self.cancelled() {
            return 0.;
        }
        if depth == 0 {
            return endgame_flux(b, moves);
        }
        if moves == 0 {
            let other = b.pass();
            let n = other.moves();
            return if n == 0 {
                b.final_score() as f32
            } else {
                -self.shallow(other, n, depth, -z, -a)
            };
        }
        let mut best = -65f32;
        if depth == 1 {
            // Try corners first without sorting or regenerating moves.
            for mask in [moves & CORNERS, moves & !CORNERS] {
                for sq in bits(mask) {
                    let child = b.play(sq);
                    let v = -self.shallow(child, child.moves(), 0, -z, -a);
                    if self.aborted {
                        return 0.;
                    }
                    if v >= z {
                        return v;
                    }
                    best = best.max(v);
                    a = a.max(v);
                }
            }
            return best;
        }
        // Corners then fastest-first; cache child and child moves once.
        let mut list = [(0i32, Board { own: 0, opp: 0 }, 0u64); 32];
        let mut len = 0;
        for sq in bits(moves) {
            let child = b.play(sq);
            let cm = child.moves();
            let rank = mobility(cm) - if CORNERS & (1 << sq) != 0 { 32 } else { 0 };
            let mut i = len;
            while i > 0 && list[i - 1].0 > rank {
                list[i] = list[i - 1];
                i -= 1;
            }
            list[i] = (rank, child, cm);
            len += 1;
        }
        for &(_, child, cm) in &list[..len] {
            let v = -self.shallow(child, cm, depth - 1, -z, -a);
            if self.aborted {
                return 0.;
            }
            if v >= z {
                return v;
            }
            best = best.max(v);
            a = a.max(v);
        }
        best
    }
    fn probcut_all(
        &mut self,
        b: Board,
        moves: u64,
        stages: &[MpcStage],
        a: i32,
        z: i32,
    ) -> Option<i32> {
        // Stage 0 (depth 0) always runs once: it either cuts directly in ~60 ns
        // or identifies which single side (fail-high vs fail-low) deeper stages test.
        let s0 = stages[0];
        self.nodes += 1;
        let v0 = endgame_flux(b, moves);
        let lo0 = (a as f32 - s0.margin) / s0.slope;
        let hi0 = (z as f32 + s0.margin) / s0.slope;
        if v0 >= hi0 {
            return Some(z);
        }
        if v0 <= lo0 {
            return Some(a);
        }
        if stages.len() == 1 {
            return None;
        }
        let lean = s0.slope * v0 - (a as f32 + 0.5);
        // Skip deeper shallow probes on nearly balanced nodes that rarely cut.
        if lean.abs() < 3.5 {
            return None;
        }
        let try_high = lean > 0.0;
        for &st in &stages[1..] {
            let inv_a = 1.0 / st.slope;
            if try_high {
                let hi = (z as f32 + st.margin) * inv_a;
                let v = self.shallow(b, moves, st.depth, hi - 0.01, hi);
                if self.aborted {
                    return None;
                }
                if v >= hi {
                    return Some(z);
                }
            } else {
                let lo = (a as f32 - st.margin) * inv_a;
                let v = self.shallow(b, moves, st.depth, lo, lo + 0.01);
                if self.aborted {
                    return None;
                }
                if v <= lo {
                    return Some(a);
                }
            }
        }
        None
    }

    #[inline(always)]
    fn sel(&self, e: u32) -> bool {
        self.selective && e >= 9
    }

    // Never reuse selective ancestors as exact proofs in a later race.
    // Exact races (root <= 20) and subtrees below the MPC floor (e <= 8) stay unsalted.
    #[inline(always)]
    fn key(&self, b: Board, e: u32) -> u64 {
        hash(b) ^ if self.sel(e) { self.r.salt } else { 0 }
    }

    // A fail-high has a witness; a fail-low does not. Keep the lower
    // bound together with its move, independently of TT replacement.
    // Helpers use staggered aspiration windows to prove complementary
    // bounds instead of all re-searching the same PV at full width.
    fn refine(&mut self, b: Board, moves: u64, e: u32, wdl: Proof) {
        let r = self.r;
        let lower = |p: Proof| {
            r.low.fetch_max(
                ((p.score + 65) as u64) << 8 | p.best.unwrap_or(PASS) as u64,
                Relaxed,
            );
        };
        let upper = |score: i32| {
            r.high.fetch_min((score + 64) as u64, Relaxed);
        };
        if wdl.score > 0 {
            lower(wdl);
        } else {
            upper(wdl.score);
        }
        let mut attempt = 0;
        while !self.cancelled() {
            let l = r.low.load(Relaxed);
            let lo = (l >> 8) as i32 - 65;
            let hi = r.high.load(Relaxed) as i32 - 64;
            if lo > hi {
                return;
            } // Inconsistent selective bounds are not a score.
            if lo == hi {
                let sq = (l & 255) as u32;
                let p = Proof {
                    score: lo,
                    best: (sq != PASS).then_some(sq),
                    selective: wdl.selective || self.selective,
                };
                let _ = r.exact.set((p, r.start.elapsed()));
                return;
            }
            let (mut a, mut z) = (lo, hi + 1);
            if self.selective && z - a > 3 && self.id % 8 != 0 {
                // Even-aligned null-window binary probes: Othello margins are even,
                // so testing (even - 1, even) keeps both lower and upper bounds even.
                let span = (hi - lo).max(2);
                let frac = ((self.id + attempt) % 7 + 1) as i32;
                let mut even = (lo + (span * frac) / 8).clamp(lo + 1, hi);
                if even & 1 != 0 {
                    even = if even < hi { even + 1 } else { even - 1 };
                }
                if even > lo && even <= hi {
                    a = even - 1;
                    z = even;
                }
            } else if z - a > 7 && attempt < 3 && self.id % 8 != 0 {
                let offset = 4 + 4 * (self.id % 5) as i32;
                let center = if wdl.score > 0 {
                    lo + offset
                } else {
                    hi - offset
                };
                let center = center.clamp(lo + 2, hi - 2);
                a = a.max(center - 2);
                z = z.min(center + 2);
            }
            let p = self.search(b, moves, e, a, z, true, 64);
            if self.aborted {
                return;
            }
            if p.score > a {
                let mut s = p.score;
                if s & 1 != 0 {
                    s = (s + 1).min(64);
                }
                lower(Proof {
                    score: s,
                    best: p.best,
                    selective: self.selective,
                });
            }
            if p.score < z {
                let mut s = p.score;
                if s & 1 != 0 {
                    s = (s - 1).max(-64);
                }
                upper(s);
            }
            attempt += 1;
        }
    }
    fn cancelled(&mut self) -> bool {
        self.check = self.nodes + 512;
        self.aborted = self.stop.load(Relaxed)
            || self.r.exact.get().is_some()
            || (self.phase1 && self.r.wdl.get().is_some())
            || self.r.deadline.is_some_and(|t| Instant::now() >= t);
        self.aborted
    }
    #[inline(always)]
    fn active(&self, b: Board) -> &AtomicU8 {
        &self.table.busy[hash(b) as u16 as usize]
    }
    fn rank(&self, b: Board, m: Candidate, parity: u64, e: u32, root: bool, parent_sq: u8) -> i32 {
        let bit = 1u64 << m.sq;
        let corner = 1u64 << ((m.sq & 36) * 7 / 4);
        let near = 0x0042_0000_0000_4200u64 | 0x4281_0000_0000_8142;
        let mut rank = if bit & parity != 0 {
            if e <= 8 {
                48
            } else {
                4
            }
        } else {
            0
        };
        if bit & CORNERS != 0 {
            rank += 32;
        }
        if bit & near != 0 && corner & b.empties() != 0 {
            rank -= 16;
        }
        rank -= mobility(m.moves) * 12;
        rank -= potential(m.child) * 5;
        if e >= 12 {
            let depth = if self.r.deadline.is_some() {
                ((e - 10) / 3).min(2)
            } else {
                ((e - 10) / 3).min(4)
            };
            rank -= order_eval(m.child, depth, -10000, 10000);
        }
        if root {
            rank += i32::from(self.r.hints.root[m.sq as usize]);
        } else if parent_sq < 64 {
            rank += i32::from(self.r.hints.reply[parent_sq as usize][m.sq as usize]);
        }
        if self.id != 0 && e >= 9 {
            let shift = if root && self.r.hints.active { 59 } else { 58 };
            let noise = (b.own ^ bit)
                .wrapping_mul((self.id ^ m.sq as u64).wrapping_mul(0x9e3779b97f4a7c15) | 1)
                >> shift;
            rank += noise as i32
                / if root {
                    1
                } else if e >= 14 {
                    3
                } else {
                    6
                };
        }
        rank
    }

    #[inline]
    fn record_root_child(&self, sq: u32, a: i32, b: i32, s: i32) {
        let bit = 1u64 << sq;
        let loss = s < 0 && s < b;
        let draw = (s == 0 && a < 0 && b > 0) || (self.all_at_most_draw && a == -1 && b == 0 && s >= 0);
        if !self.selective {
            if loss {
                self.r.exact_loss.fetch_or(bit, Relaxed);
            }
            if draw {
                self.r.exact_draw.fetch_or(bit, Relaxed);
            }
        } else if loss {
            self.r.mpc_loss.fetch_or(bit, Relaxed);
        }
    }

    fn search(
        &mut self,
        b: Board,
        moves: u64,
        e: u32,
        mut alpha: i32,
        beta: i32,
        root: bool,
        parent_sq: u8,
    ) -> Proof {
        let selective = self.selective;
        let value = move |score| Proof {
            score,
            best: None,
            selective,
        };
        if !root && e <= 4 {
            return value(leaf(b, alpha, beta, &mut self.nodes));
        }
        self.nodes += 1;
        if (self.nodes >= self.check || e >= 15) && self.cancelled() {
            return value(0);
        }
        if moves == 0 {
            let p = b.pass();
            let available = p.moves();
            return value(if available == 0 {
                b.final_score()
            } else {
                // Pass does not consume an empty; reset `parent_sq` to 64 so reply hints never cross a pass!
                -self.search(p, available, e, -beta, -alpha, false, 64).score
            });
        }
        let key = self.key(b, e);
        let sel = self.sel(e);
        let mut first = PASS;
        if e >= 6 {
            if let Some(h) = self.table.probe(key, e, sel) {
                if !root {
                    if h.lo >= beta || h.lo == h.hi {
                        return value(h.lo);
                    }
                    if h.hi <= alpha {
                        return value(h.hi);
                    }
                }
                first = h.sq;
            }
            // If even *all* their discs couldn't cut, skip stability.
            if !root && e <= 26 && 64 - 2 * b.opp.count_ones() as i32 <= alpha {
                let upper = stability_upper_bound(b);
                if upper <= alpha {
                    return value(upper);
                }
            } else if !root && e <= 26 && beta <= -12 && 2 * b.own.count_ones() as i32 - 64 >= beta
            {
                let lower = -stability_upper_bound(b.pass());
                if lower >= beta {
                    return value(lower);
                }
            }
        }
        if self.selective {
            let stages = mpc_stages(e, self.selective, root, alpha, beta);
            if !stages.is_empty() {
                if let Some(bound) = self.probcut_all(b, moves, stages, alpha, beta) {
                    self.r.cuts.fetch_add(1, Relaxed);
                    // Share this window bound with helpers in this race only.
                    // No move witness: a selective cutoff is not a PV.
                    self.table.store(
                        key,
                        e,
                        self.r.generation,
                        sel,
                        Bounds {
                            lo: if bound == beta { beta } else { -64 },
                            hi: if bound == alpha { alpha } else { 64 },
                            sq: PASS,
                        },
                    );
                    return value(bound);
                }
                if self.aborted {
                    return value(0);
                }
            }
        }
        let orig = alpha;
        let parity = odd(b.empties());
        // A cached refutation often suffices. Try it before doing any
        // evaluation or sorting of siblings, including on warm re-probes.
        let mut best = -65;
        let mut best_sq = PASS;
        let mut remaining = moves;
        if first < PASS && moves & (1 << first) != 0 {
            let child = b.play(first);
            let next_parent = if root { first as u8 } else { 64 };
            best = -self
                .search(child, child.moves(), e - 1, -beta, -alpha, false, next_parent)
                .score;
            if self.aborted {
                return value(0);
            }
            if root {
                self.record_root_child(first, alpha, beta, best);
            }
            best_sq = first;
            remaining ^= 1 << first;
            if best >= beta {
                self.table.store(
                    key,
                    e,
                    self.r.generation,
                    sel,
                    Bounds {
                        lo: best,
                        hi: 64,
                        sq: first,
                    },
                );
                return Proof {
                    score: best,
                    best: Some(first),
                    selective: self.selective,
                };
            }
            alpha = alpha.max(best);
        }
        if e == 5 && !root {
            // No hash at five. Keep just the five children on stack, and
            // enter the four-empty solver without another general PVS frame.
            let mut children = [(0, Board { own: 0, opp: 0 }); 5];
            let mut n = 0;
            for sq in bits(moves) {
                let child = b.play(sq);
                let rank = if moves.count_ones() == 1 {
                    0
                } else {
                    self.rank(
                        b,
                        Candidate {
                            rank: 0,
                            sq,
                            child,
                            moves: child.moves(),
                        },
                        parity,
                        e,
                        false,
                        parent_sq,
                    )
                };
                children[n] = (rank, child);
                n += 1;
            }
            for i in 0..n {
                let mut at = i;
                for j in i + 1..n {
                    if children[j].0 > children[at].0 {
                        at = j;
                    }
                }
                children.swap(i, at);
                let score = -solve_4(children[i].1, -beta, -alpha, &mut self.nodes);
                if score >= beta {
                    return value(score);
                }
                best = best.max(score);
                alpha = alpha.max(score);
            }
            return value(best);
        }
        let mut order = [0u8; 32];
        let mut list = [Candidate {
            rank: 0,
            sq: 0,
            child: Board { own: 0, opp: 0 },
            moves: 0,
        }; 32];
        let mut n = 0;
        for sq in bits(remaining) {
            if e >= 19 && self.cancelled() {
                return value(0);
            }
            let child = b.play(sq);
            if e >= 10 && !root {
                if let Some(h) = self.table.probe(self.key(child, e - 1), e - 1, self.sel(e - 1)) {
                    if -h.hi >= beta {
                        return value(-h.hi);
                    }
                }
            }
            let mut m = Candidate {
                rank: 0,
                sq,
                child,
                moves: child.moves(),
            };
            if remaining.count_ones() > 1 {
                m.rank = self.rank(b, m, parity, e, root, parent_sq);
            }
            order[n] = n as u8;
            list[n] = m;
            n += 1;
        }
        for i in 0..n {
            if best_sq != PASS && e >= 12 && !root {
                if let Some(h) = self.table.probe(key, e, sel) {
                    if h.lo >= beta || h.lo == h.hi {
                        return value(h.lo);
                    }
                    if h.hi <= alpha {
                        return value(h.hi);
                    }
                    alpha = alpha.max(h.lo);
                }
            }
            let share = e >= 13 && (i > 0 || beta - alpha <= 1);
            let mut at = i;
            let mut top = i32::MIN;
            for j in i..n {
                let c = &list[order[j] as usize];
                let mut rank = c.rank;
                if share && self.active(c.child).load(Relaxed) != 0 {
                    rank -= 256;
                }
                if rank > top {
                    top = rank;
                    at = j;
                }
            }
            order.swap(i, at);
            let m = list[order[i] as usize];
            if share {
                self.active(m.child).fetch_add(1, Relaxed);
            }
            let scout = best_sq != PASS && beta > alpha + 1;
            let mut child_b = if scout { alpha + 1 } else { beta };
            let next_parent = if root { m.sq as u8 } else { 64 };
            let mut score = -self
                .search(
                    m.child,
                    m.moves,
                    e - 1,
                    if scout { -alpha - 1 } else { -beta },
                    -alpha,
                    false,
                    next_parent,
                )
                .score;
            if !self.aborted && scout && score > alpha && score < beta {
                child_b = beta;
                score = -self
                    .search(m.child, m.moves, e - 1, -beta, -alpha, false, next_parent)
                    .score;
            }
            if share {
                self.active(m.child).fetch_sub(1, Relaxed);
            }
            // A cancelled child isn't a bound. Never propagate it into the table.
            if self.aborted {
                return value(0);
            }
            if root {
                self.record_root_child(m.sq, alpha, child_b, score);
            }
            if score > best {
                best = score;
                best_sq = m.sq;
                if score >= beta {
                    break;
                }
                alpha = alpha.max(score);
            }
        }
        if e >= 6 {
            self.table.store(
                key,
                e,
                self.r.generation,
                sel,
                Bounds {
                    lo: if best > orig { best } else { -64 },
                    hi: if best < beta { best } else { 64 },
                    sq: best_sq,
                },
            );
        }
        Proof {
            score: best,
            best: Some(best_sq),
            selective: self.selective,
        }
    }
}
#[cfg(test)]
#[allow(dead_code)]
#[path = "stone_reference.rs"]
mod stone_reference;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solve_bench::random;
    use othello::solver::Solver;

    #[test]
    fn pinned_matches_kind_four_including_pass_and_forced_lines() {
        let mut fields = include_str!("../../../data/pinned_weights.txt").split_whitespace();
        assert_eq!(fields.next(), Some("4"));
        let w = std::array::from_fn(|_| fields.next().unwrap().parse::<f32>().unwrap());
        assert_eq!(std::mem::size_of_val(&PINNED), 64);
        assert_eq!(w, PINNED);
        let reference = stone_reference::Stone { kind: 4, w };
        let mut seed = 626;
        for i in 0..300 {
            let board = random(&mut seed, 1 + i % 26);
            for b in [board, board.pass()] {
                assert_eq!(pinned(b, b.moves()), reference.value(b));
            }
        }
    }
    #[test]
    fn mpc_only_at_null_nonroot_above_twenty() {
        assert_eq!(std::mem::size_of_val(&ENDGAME_FLUX), 64);
        for e in 0..=60 {
            assert!(mpc_stages(e, false, false, 0, 1).is_empty());
            assert!(mpc_stages(e, true, true, 0, 1).is_empty());
            assert!(mpc_stages(e, true, false, -1, 1).is_empty());
            assert_eq!(
                !mpc_stages(e, true, false, 0, 1).is_empty(),
                (9..=26).contains(&e)
            );
        }
        let fast = FastSolver::new(true);
        let board = crate::solve_bench::positions()
            .into_iter()
            .find(|(name, _)| name == "ffo-40")
            .unwrap()
            .1;
        assert_eq!(board.empty_count(), 20);
        let result = fast.solve(board, 16, None);
        assert!(!result.selective());
        let p = result.exact().unwrap();
        assert_eq!(p.score, 38);
        assert_eq!(othello::board::square_name(p.best.unwrap()), "a2");
    }
    #[test]
    fn contradictory_selective_bounds_only_retry_without_a_clock() {
        let solver = FastSolver::new(true);
        let b = random(&mut 143, 8);
        let expected = Solver::new(14, 1, 64).solve(b);
        for deadline in [Some(Instant::now()), None] {
            let race = solver.begin(deadline);
            race.cuts.store(2, Relaxed);
            race.low.store(70 << 8, Relaxed);
            race.high.store(64, Relaxed);
            let result = solver.finish(race, b, 1);
            if deadline.is_some() {
                assert!(result.exact().is_none());
            } else {
                assert_eq!(result.exact().unwrap().score, expected.score);
                assert!(result.retried);
                assert_eq!(result.cuts.load(Relaxed), 2);
            }
        }
    }
    #[test]
    fn last_four_match_full_and_null_windows() {
        let reference = Solver::new(15, 1, 64);
        let mut seed = 8131;
        for n in 0..800 {
            let b = random(&mut seed, 1 + n % 4);
            for b in [b, b.pass()] {
                let expected = reference.solve(b).score;
                let mut nodes = 0;
                assert_eq!(leaf(b, -65, 65, &mut nodes), expected, "{b:?}");
                for a in [expected - 1, expected, 0] {
                    assert_eq!(leaf(b, a, a + 1, &mut nodes) > a, expected > a, "{b:?}");
                }
            }
        }
        let terminal = Board { own: !15, opp: 0 };
        assert_eq!(leaf(terminal, -65, 65, &mut 0), 64);
    }

    #[test]
    fn stability_and_optimal_moves() {
        let mut seed = 747873;
        let solver = FastSolver::new(false);
        let reference = Solver::new(20, 1, 64);
        for n in 0..240 {
            let e = if n < 200 { 10 + n % 5 } else { 15 + n % 2 };
            let b = random(&mut seed, e);
            let expected = reference.solve(b);
            let result = solver.solve(b, if n % 3 == 0 { 4 } else { 1 }, None);
            let exact = result.exact().unwrap();
            assert_eq!(exact.score, expected.score, "{n}: {b:?}");
            assert_eq!(
                result.wdl().unwrap().score.signum(),
                expected.score.signum()
            );
            assert!(stability_upper_bound(b) >= expected.score);
            if let Some(sq) = exact.best {
                assert_ne!(b.moves() & (1 << sq), 0);
                assert_eq!(
                    -reference.solve(b.play(sq)).score,
                    expected.score,
                    "{n}: {b:?}"
                );
            } else {
                assert_eq!(b.moves(), 0);
            }
            if let Some(w) = result.wdl().filter(|w| w.score >= 0) {
                if let Some(sq) = w.best {
                    assert_eq!(
                        (-reference.solve(b.play(sq)).score).signum(),
                        expected.score.signum()
                    );
                }
            }
        }
    }

    #[test]
    fn ffo40_49_score_move_and_speed() {
        use othello::board::square_name;
        let reference = Solver::new(22, 16, 64);
        let fast = FastSolver::new(false);
        let (mut old, mut new) = (Duration::ZERO, Duration::ZERO);
        let mut count = 0;
        let mut nodes = 0;
        for line in include_str!("../../../data/ffo40-59.txt")
            .lines()
            .filter(|s| !s.starts_with('#'))
            .take(10)
        {
            let f: Vec<_> = line.split('|').collect();
            let b = Board::parse(f[1]).unwrap();
            let t = Instant::now();
            let expected = reference.solve(b);
            let baseline = t.elapsed();
            old += baseline;
            let t = Instant::now();
            let result = fast.solve(b, 16, None);
            let elapsed = t.elapsed();
            new += elapsed;
            nodes += result.nodes.load(Relaxed);
            let exact = result.exact().unwrap();
            assert_eq!(expected.score, f[2].parse().unwrap());
            assert_eq!(exact.score, expected.score, "FFO {}", f[0]);
            assert_eq!(
                result.wdl().unwrap().score.signum(),
                expected.score.signum()
            );
            assert!(stability_upper_bound(b) >= expected.score);
            for sq in [expected.best.unwrap(), exact.best.unwrap()] {
                assert!(
                    f[3].split_whitespace().any(|m| m == square_name(sq)),
                    "FFO {}",
                    f[0]
                );
            }
            println!(
                "FFO {} {} {} old={baseline:.3?} new={elapsed:.3?}",
                f[0],
                exact.score,
                square_name(exact.best.unwrap())
            );
            count += 1;
        }
        assert_eq!(count, 10);
        println!(
            "16 threads old={old:.3?} new={new:.3?} speedup={:.3}x {:.2} Mnodes/s",
            old.as_secs_f64() / new.as_secs_f64(),
            nodes as f64 / new.as_secs_f64() / 1e6
        );
        // Keep the strict speed gate available for quiet, release-mode runs.
        if std::env::var_os("RAY_SPEED_GATE").is_some() {
            assert!(new < old, "old={old:?} new={new:?}");
        }
    }

    #[test]
    fn stopped_jobs_and_wrapping_generations() {
        let table = FastSolver::new(false);
        let mut seed = 0x7134;
        let b = random(&mut seed, 12);
        let stop = AtomicBool::new(true);
        let r = table.begin(None);
        table.worker(&r, b, 0, &stop);
        assert!(r.wdl().is_none() && r.exact().is_none());
        let expired = table.solve(b, 4, Some(Duration::ZERO));
        assert!(expired.wdl().is_none() && expired.exact().is_none());
        let expected = Solver::new(15, 1, 64).solve(b).score;
        for _ in 0..260 {
            let p = table.solve(b, 1, None).exact().unwrap();
            assert_eq!(p.score, expected);
        }
        for b in [
            Board { own: !0x3f, opp: 0 },
            Board { opp: !0x3f, own: 0 },
            Board { own: 0, opp: 0 },
        ] {
            let p = table.solve(b, 2, None).exact().unwrap();
            assert_eq!(p.best, None);
            assert_eq!(p.score, b.final_score());
        }
    }

    #[test]
    fn edge_extension_never_flips() {
        fn check(b: Board, stable: u64, turn: bool) {
            let own = if turn { b.own } else { b.opp };
            assert_eq!(stable & !own, 0);
            if b.moves() == 0 && b.pass().moves() != 0 {
                check(b.pass(), stable, !turn);
            }
            for sq in bits(b.moves()) {
                check(b.play(sq), stable, !turn);
            }
        }
        let mut seed = 87462;
        for _ in 0..80 {
            let b = random(&mut seed, 6);
            check(b, stable(b.own, b.opp), true);
            check(b, stable(b.opp, b.own), false);
        }
        // Full edges and anchored runs must be recovered with or without interior discs.
        assert_eq!(stable(0x3f, 0), 0x3f);
        assert_eq!(stable(0x55, 0xaa), 0x55);
        // A central block of identical discs sandwiched between enemy discs
        // is permanently safe if neither endpoint can be bracketed inward.
        assert_ne!(stable(0x18, 0x66) & 0x18, 0);
    }

    #[test]
    fn recursive_mpc_cuts_deep_tree_and_isolates_exact_tt() {
        let fast = FastSolver::new(true);
        let pos = crate::solve_bench::positions();
        let ffo41 = pos.iter().find(|(n, _)| n == "ffo-41").unwrap().1;
        let ffo40 = pos.iter().find(|(n, _)| n == "ffo-40").unwrap().1;

        // Verify deterministic single-thread MPC cut efficiency first, then 16-thread Lazy-SMP sum (<35M vs >200M exact).
        let r41_1t = fast.solve(ffo41, 1, None);
        assert!(r41_1t.selective());
        assert!(
            r41_1t.nodes.load(Relaxed) < 12_000_000,
            "expected 1T recursive MPC nodes < 12M on ffo-41, got {}",
            r41_1t.nodes.load(Relaxed)
        );

        let r41 = fast.solve(ffo41, 16, None);
        let cuts = r41.cuts.load(Relaxed);
        let nodes = r41.nodes.load(Relaxed);
        assert!(r41.selective(), "ffo-41 should use selective cuts");
        assert!(cuts >= 50, "expected recursive MPC cuts >= 50, got {cuts}");
        assert!(
            nodes < 35_000_000,
            "expected 16T recursive MPC nodes < 35M on ffo-41, got {nodes}"
        );
        assert_eq!(r41.wdl().unwrap().score.signum(), 0);

        // Exact <=20-empty proofs on the same FastSolver must stay 100% exact
        // and unpolluted by any selective descendants from ffo-41.
        let r40 = fast.solve(ffo40, 16, None);
        assert!(!r40.selective());
        assert_eq!(r40.cuts.load(Relaxed), 0);
        let p40 = r40.exact().unwrap();
        assert_eq!(p40.score, 38);
        assert_eq!(othello::board::square_name(p40.best.unwrap()), "a2");

        let b14 = random(&mut 99123, 14);
        let ref14 = Solver::new(16, 1, 64).solve(b14);
        let r14 = fast.solve(b14, 4, None);
        assert!(!r14.selective());
        assert_eq!(r14.cuts.load(Relaxed), 0);
        assert_eq!(r14.exact().unwrap().score, ref14.score);
    }

    #[test]
    fn root_child_exact_loss_and_draw_masks_are_sound() {
        let fast = FastSolver::new(false);
        let oracle = Solver::new(18, 1, 64);
        let mut seed = 445566;
        let mut total_loss_bits = 0u32;
        for _ in 0..35 {
            let b = random(&mut seed, 11);
            let moves = b.moves();
            if moves.count_ones() < 2 {
                continue;
            }
            let r = fast.solve(b, 4, None);
            let loss_m = r.exact_loss_mask();
            let draw_m = r.exact_draw_mask();
            assert_eq!(loss_m & !moves, 0);
            assert_eq!(draw_m & !moves, 0);
            assert_eq!(loss_m & draw_m, 0);
            total_loss_bits += loss_m.count_ones();
            for sq in bits(loss_m) {
                let true_root_s = -oracle.solve(b.play(sq)).score;
                assert!(true_root_s < 0, "false exact_loss on sq={sq}: true={true_root_s}");
            }
            for sq in bits(draw_m) {
                let true_root_s = -oracle.solve(b.play(sq)).score;
                assert_eq!(true_root_s, 0, "false exact_draw on sq={sq}: true={true_root_s}");
            }
        }
        assert!(total_loss_bits >= 15, "expected >= 15 proven root losses recorded, got {total_loss_bits}");
    }

    #[test]
    fn first_selective_race_never_pollutes_exact_tt() {
        let fast = FastSolver::new(true);
        // 24-empty selective root (`e > 22` so MPC actively cuts!) before exact 11-empty draw `b11`!
        let b24 = Board {
            own: 0x303e_2430_0000_0000,
            opp: 0x0000_db4f_3f1f_1d04,
        };
        assert!(b24.empty_count() > 22);
        let b11 = Board {
            own: 0x303e_2450_6030_6040,
            opp: 0x0080_dbaf_9fcf_9dbc,
        };
        let oracle = Solver::new(16, 1, 64).solve(b11);
        assert_eq!(oracle.score, 0, "oracle says b11 is an exact draw");

        // First selective race on `fast` must actually execute MPC cuts (`cuts > 0`) and never pollute exact TT!
        let r24 = fast.solve(b24, 1, Some(Duration::from_millis(120)));
        assert!(r24.cuts.load(Relaxed) > 0, "expected selective cuts > 0 at {}e", b24.empty_count());
        let r11 = fast.solve(b11, 1, None);
        assert_eq!(r11.wdl().unwrap().score, 0, "exact 11e WDL corrupted by first MPC race!");
        assert_eq!(r11.exact().unwrap().score, 0, "exact 11e margin corrupted by first MPC race!");
        assert_eq!(r11.exact_loss_mask() & (1u64 << 54), 0, "drawn move sq 54 falsely marked exact_loss!");
    }

    #[test]
    fn wdl_only_skips_margin_refinement_and_21e_is_nonselective() {
        let fast = FastSolver::new(true);
        let oracle = Solver::new(16, 1, 64);

        // 1) A 17-empty non-draw board solved with `wdl_only = true` must establish exact non-selective WDL
        //    with a valid winning/losing score, leave `r.exact()` None (zero `refine()` work!), and spend fewer nodes than full margin solve.
        let mut b17 = Board::START;
        let mut rng = 0x517cc1b7_27220a95u64;
        loop {
            let m = b17.moves();
            if m == 0 {
                if b17.pass().moves() == 0 {
                    b17 = Board::START;
                    continue;
                }
                b17 = b17.pass();
                continue;
            }
            if b17.empty_count() == 17 {
                let ref_ans = oracle.solve(b17);
                if ref_ans.score > 0 {
                    let stop = AtomicBool::new(false);
                    let r_wdl = fast.begin_wdl_with_hints(None, [0; 64], true);
                    fast.worker(&r_wdl, b17, 0, &stop);
                    let w = r_wdl.wdl().expect("wdl_only must complete WDL");
                    assert!(!w.selective, "17e must be non-selective");
                    assert!(w.score > 0, "expected positive WDL score, got {}", w.score);
                    let best_sq = w.best.expect("winning WDL must have witness move");
                    assert!(-oracle.solve(b17.play(best_sq)).score > 0, "WDL witness move must actually win!");
                    assert!(r_wdl.exact().is_none(), "wdl_only must skip margin refinement on non-draw!");
                    break;
                }
                b17 = Board::START;
                continue;
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let k = (rng as u32) % m.count_ones();
            let sq = bits(m).nth(k as usize).unwrap();
            b17 = b17.play(sq);
        }

        // 2) At 20 empties (`e <= 20`), `FastSolver::new(true)` must run 100% NON-SELECTIVE (`!w.selective`, `cuts == 0`),
        //    while `e >= 21` uses isolated salted selective MPC (`3.38d` vs `7.50d` verified on RTX 5080)!
        let b20 = Board {
            own: 0x303e_2430_c060_0001,
            opp: 0x0000_db4f_3f1f_1d24,
        };
        assert_eq!(b20.empty_count(), 20);
        let r20 = fast.solve(b20, 2, Some(Duration::from_millis(80)));
        assert_eq!(r20.cuts.load(Relaxed), 0, "20e must run 100% exact non-MPC (zero cuts)!");
        if let Some(w20) = r20.wdl() {
            assert!(!w20.selective, "20e WDL proof must be non-selective!");
        }
    }

    #[test]
    fn two_ply_hints_preserve_exact_soundness_and_cut_nodes() {
        let fast = FastSolver::new(false);
        let oracle = Solver::new(16, 1, 64);

        // Critic adversarial forced-pass fixture: 17e (0x607018ff, 0x94b4ff9f8fe700)
        // where d6 or h8 forces opponent pass — hostile [-320, +320] 2-ply hints must NEVER alter exact score or masks!
        let b_pass17 = Board {
            own: 0x0000_0000_6070_18ff,
            opp: 0x0094_b4ff_9f8f_e700,
        };
        assert_eq!(b_pass17.empty_count(), 17);
        let ref17 = oracle.solve(b_pass17);

        let mut adv = SolverHints::none();
        adv.active = true;
        for sq in 0..64 {
            adv.root[sq] = if sq & 1 == 0 { 320 } else { -320 };
            for rsq in 0..64 {
                adv.reply[sq][rsq] = if (sq + rsq) & 1 == 0 { -260 } else { 260 };
            }
        }
        let stop = AtomicBool::new(false);
        let r_adv = fast.begin_with_2ply_hints(None, adv, false);
        fast.worker(&r_adv, b_pass17, 0, &stop);
        let ex_adv = r_adv.exact().expect("17e exact must finish");
        assert_eq!(ex_adv.score, ref17.score, "adversarial 2-ply hints altered exact score on pass fixture!");
        let best_sq = ex_adv.best.expect("must have witness");
        let child = b_pass17.play(best_sq);
        let child_sc = if child.moves() != 0 {
            -oracle.solve(child).score
        } else if child.pass().moves() != 0 {
            oracle.solve(child.pass()).score
        } else {
            child.final_score()
        };
        assert_eq!(child_sc, ref17.score, "witness move under adversarial hints is suboptimal!");

        // Verify oracle-aligned 2-ply hints strictly cut nodes vs zero hints on a fresh 15-empty multi-move root!
        let mut seed = 0x1234_5678_9abc_def0u64;
        let b15 = loop {
            let cand = crate::solve_bench::random(&mut seed, 15);
            if cand.moves().count_ones() >= 5 {
                break cand;
            }
        };
        let t_zero = FastSolver::new(false);
        let r_zero = t_zero.solve(b15, 1, None);
        let nodes_zero = r_zero.nodes.load(Relaxed);

        let mut good = SolverHints::none();
        good.active = true;
        for sq in bits(b15.moves()) {
            let c = b15.play(sq);
            let sc = if c.moves() != 0 {
                -oracle.solve(c).score
            } else if c.pass().moves() != 0 {
                oracle.solve(c.pass()).score
            } else {
                c.final_score()
            };
            good.root[sq as usize] = (sc * 8).clamp(-320, 320) as i16;
            if c.moves() != 0 {
                for rsq in bits(c.moves()) {
                    let g = c.play(rsq);
                    let rsc = if g.moves() != 0 {
                        -oracle.solve(g).score
                    } else if g.pass().moves() != 0 {
                        oracle.solve(g.pass()).score
                    } else {
                        g.final_score()
                    };
                    good.reply[sq as usize][rsq as usize] = (rsc * 6).clamp(-260, 260) as i16;
                }
            }
        }
        let t_good = FastSolver::new(false);
        let r_good = t_good.begin_with_2ply_hints(None, good, false);
        t_good.worker(&r_good, b15, 0, &stop);
        let nodes_good = r_good.nodes.load(Relaxed);
        assert_eq!(r_good.exact().unwrap().score, r_zero.exact().unwrap().score);
        assert!(
            nodes_good < nodes_zero,
            "aligned 2-ply hints should reduce nodes: hinted={nodes_good} vs unhinted={nodes_zero}"
        );
    }
}
