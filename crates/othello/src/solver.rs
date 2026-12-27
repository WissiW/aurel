//! Exact endgame search: score of a position with perfect play, empties to the winner.
//!
//! Null-window alpha-beta with a shared transposition table, fastest-first move ordering,
//! stability cutoffs, quadrant parity in the last empties and optional helper threads.
use crate::board::{bits, flips, legal_moves, Board};
use crate::tt::Table;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Solved {
    /// Final disc difference for the side to move.
    pub score: i32,
    /// Best move; `None` when the side to move has to pass or the game is over.
    pub best: Option<u32>,
    /// Positions visited, all threads.
    pub nodes: u64,
}

/// When to give up. The default never does.
#[derive(Clone, Copy, Default)]
pub struct Limits<'a> {
    pub deadline: Option<Instant>,
    pub stop: Option<&'a AtomicBool>,
}

/// Keep one solver for the whole game: its table carries over between calls.
/// `&self` methods can be called from several search threads at once.
pub struct Solver {
    tt: Table,
    threads: usize,
    max_empties: u32,
}

/// Above this many empties: table, enhanced cutoffs, full ordering.
const SHALLOW: u32 = 6;
/// Look up the children in the table before searching them.
const ETC: u32 = 10;
/// Helper threads only join at nodes with at least this many empties.
const SPLIT: u32 = 14;
const CORNERS: u64 = 0x8100_0000_0000_0081;
const EDGES: u64 = 0xff81_8181_8181_81ff;
const QUADRANTS: [u64; 4] = [0x0f0f_0f0f, 0xf0f0_f0f0, 0x0f0f_0f0f << 32, 0xf0f0_f0f0 << 32];

static NEIGHBOURS: [u64; 64] = {
    let mut t = [0u64; 64];
    let mut s = 0;
    while s < 64 {
        let b = 1u64 << s;
        let row = b | (b << 1 & !0x0101_0101_0101_0101) | (b >> 1 & !0x8080_8080_8080_8080);
        t[s] = (row | row << 8 | row >> 8) & !b;
        s += 1;
    }
    t
};

impl Solver {
    /// `tt_bits`: log2 of the table size in 32-byte slots (22 = 128 MB).
    /// `max_empties`: from how many empties `try_solve` accepts a position.
    pub fn new(tt_bits: u32, threads: usize, max_empties: u32) -> Self {
        Solver { tt: Table::new(tt_bits), threads: threads.max(1), max_empties }
    }

    pub fn max_empties(&self) -> u32 {
        self.max_empties
    }

    /// Entry point for a tree search: `None` when the position has more empties than
    /// configured, or when a limit was hit before the answer was proven.
    pub fn try_solve(&self, b: Board, l: Limits) -> Option<Solved> {
        if b.empty_count() > self.max_empties {
            return None;
        }
        self.solve_window(b, -64, 64, l)
    }

    pub fn solve(&self, b: Board) -> Solved {
        self.solve_window(b, -64, 64, Limits::default()).expect("no limit was set")
    }

    /// Exact when the score is inside (alpha, beta), otherwise a bound on the failing side.
    /// `(-1, 1)` answers win/draw/loss only, which is cheaper than the full score.
    pub fn solve_window(&self, b: Board, alpha: i32, beta: i32, l: Limits) -> Option<Solved> {
        self.tt.new_search();
        let shared = Shared {
            tt: &self.tt,
            limits: l,
            aborted: AtomicBool::new(false),
            idle: AtomicI32::new(self.threads as i32 - 1),
            nodes: AtomicU64::new(0),
        };
        let mut w = Worker { shared: &shared, split: None, nodes: 0, next_check: 0 };
        let (score, best) = w.pvs(b, alpha, beta, b.empty_count());
        let mine = w.nodes;
        if shared.aborted.load(Relaxed) {
            return None;
        }
        Some(Solved { score, best, nodes: mine + shared.nodes.load(Relaxed) })
    }
}

struct Shared<'a> {
    tt: &'a Table,
    limits: Limits<'a>,
    aborted: AtomicBool,
    idle: AtomicI32,
    nodes: AtomicU64,
}

/// A node whose moves are searched by several threads.
struct Split<'a> {
    cut: AtomicBool,
    parent: Option<&'a Split<'a>>,
}

struct Worker<'a> {
    shared: &'a Shared<'a>,
    split: Option<&'a Split<'a>>,
    nodes: u64,
    next_check: u64,
}

#[derive(Clone, Copy)]
struct Move {
    key: i32,
    sq: u32,
    child: Board,
}

struct MoveList {
    m: [Move; 34],
    n: usize,
}

impl MoveList {
    /// Moves the best remaining entry to position `i`.
    #[inline(always)]
    fn pick(&mut self, i: usize) -> Move {
        let mut k = i;
        for j in i + 1..self.n {
            if self.m[j].key > self.m[k].key {
                k = j;
            }
        }
        self.m.swap(i, k);
        self.m[i]
    }
}

#[inline(always)]
fn odd_quadrants(empties: u64) -> u64 {
    QUADRANTS.iter().fold(0, |a, &q| if (empties & q).count_ones() & 1 == 1 { a | q } else { a })
}

/// Discs of `own` that can never be flipped again (a safe subset of them).
pub fn stable_discs(own: u64, opp: u64) -> u64 {
    let occ = own | opp;
    let mut h = occ & occ >> 4;
    h &= h >> 2;
    h &= h >> 1;
    let full_h = (h & 0x0101_0101_0101_0101).wrapping_mul(0xff);
    let mut v = occ & occ >> 32;
    v &= v >> 16;
    v &= v >> 8;
    let full_v = (v & 0xff).wrapping_mul(0x0101_0101_0101_0101);
    // Diagonals: every square up to the board edge is occupied, both ways.
    let (mut a, mut b) = (occ & (EDGES | occ >> 7), occ & (EDGES | occ << 7));
    a &= 0xffff_0303_0303_0303 | a >> 14;
    b &= 0xc0c0_c0c0_c0c0_ffff | b << 14;
    a &= 0xffff_ffff_0f0f_0f0f | a >> 28;
    b &= 0xf0f0_f0f0_ffff_ffff | b << 28;
    let full_7 = a & b;
    let (mut a, mut b) = (occ & (EDGES | occ >> 9), occ & (EDGES | occ << 9));
    a &= 0xffff_c0c0_c0c0_c0c0 | a >> 18;
    b &= 0x0303_0303_0303_ffff | b << 18;
    a &= 0xffff_ffff_f0f0_f0f0 | a >> 36;
    b &= 0x0f0f_0f0f_ffff_ffff | b << 36;
    let full_9 = a & b;

    let ok_h = full_h | 0x8181_8181_8181_8181;
    let ok_v = full_v | 0xff00_0000_0000_00ff;
    let (ok_7, ok_9) = (full_7 | EDGES, full_9 | EDGES);
    let mut st = own & full_h & full_v & full_7 & full_9;
    loop {
        // An axis is safe when it is full or when one neighbour on it is already stable.
        let next = own
            & (ok_h | st << 1 | st >> 1)
            & (ok_v | st << 8 | st >> 8)
            & (ok_7 | st << 7 | st >> 7)
            & (ok_9 | st << 9 | st >> 9);
        if next | st == st {
            return st;
        }
        st |= next;
    }
}

impl<'a> Worker<'a> {
    fn cancelled(&mut self) -> bool {
        let s = self.shared;
        if self.nodes >= self.next_check {
            self.next_check = self.nodes + 2_000;
            if s.limits.deadline.is_some_and(|d| Instant::now() >= d) || s.limits.stop.is_some_and(|f| f.load(Relaxed)) {
                s.aborted.store(true, Relaxed);
            }
        }
        if s.aborted.load(Relaxed) {
            return true;
        }
        let mut p = self.split;
        while let Some(x) = p {
            if x.cut.load(Relaxed) {
                return true;
            }
            p = x.parent;
        }
        false
    }

    fn list(&self, b: Board, moves: u64, tt_move: u32, e: u32) -> MoveList {
        let mut l = MoveList { m: [Move { key: 0, sq: 0, child: b }; 34], n: 0 };
        let odd = odd_quadrants(b.empties());
        for sq in bits(moves) {
            let child = b.play(sq);
            let key = if sq == tt_move { i32::MAX } else { order_key(sq, child, odd, e) };
            l.m[l.n] = Move { key, sq, child };
            l.n += 1;
        }
        l
    }

    fn pvs(&mut self, b: Board, mut alpha: i32, beta: i32, e: u32) -> (i32, Option<u32>) {
        self.nodes += 1;
        let moves = b.moves();
        if moves == 0 {
            let p = b.pass();
            return if p.moves() == 0 { (b.final_score(), None) } else { (-self.pvs(p, -beta, -alpha, e).0, None) };
        }
        let tt_move = self.shared.tt.probe(b).map_or(64, |h| h.mv);
        let mut l = self.list(b, moves, tt_move, e);
        let (alpha0, mut best, mut best_sq) = (alpha, -65, 64);
        for i in 0..l.n {
            let m = l.pick(i);
            let mut s = -65;
            if i > 0 {
                s = -self.nws(m.child, -alpha - 1, e - 1);
            }
            if i == 0 || (s > alpha && s < beta) {
                s = -self.pvs(m.child, -beta, -alpha, e - 1).0;
            }
            if self.cancelled() {
                return (0, None);
            }
            if s > best {
                (best, best_sq) = (s, m.sq);
                alpha = alpha.max(s);
                if s >= beta {
                    break;
                }
            }
        }
        let lower = if best > alpha0 { best } else { -64 };
        let upper = if best < beta { best } else { 64 };
        self.shared.tt.store(b, lower, upper, best_sq, e);
        (best, Some(best_sq))
    }

    /// Fail-soft test "is the score above alpha?" at any number of empties.
    fn nws(&mut self, b: Board, alpha: i32, e: u32) -> i32 {
        if e <= SHALLOW {
            return self.shallow(b, alpha, e);
        }
        self.nodes += 1;
        // Even if every other disc is ours at the end, their stable discs stay theirs.
        if alpha >= 64 - 2 * (b.opp.count_ones() as i32) {
            let upper = 64 - 2 * stable_discs(b.opp, b.own).count_ones() as i32;
            if upper <= alpha {
                return upper;
            }
        }
        let moves = b.moves();
        if moves == 0 {
            let p = b.pass();
            return if p.moves() == 0 { b.final_score() } else { -self.nws(p, -alpha - 1, e) };
        }
        let mut tt_move = 64;
        if let Some(h) = self.shared.tt.probe(b) {
            if h.lower > alpha {
                return h.lower;
            }
            if h.upper <= alpha {
                return h.upper;
            }
            tt_move = h.mv;
        }
        let mut l = self.list(b, moves, tt_move, e);
        if e >= ETC {
            for m in &l.m[..l.n] {
                if let Some(h) = self.shared.tt.probe(m.child) {
                    if -h.upper > alpha {
                        return -h.upper;
                    }
                }
            }
            if self.cancelled() {
                return 0;
            }
        }
        let (mut best, mut best_sq) = (-65, 64);
        for i in 0..l.n {
            if i > 0 && e >= SPLIT && l.n - i >= 2 && self.shared.idle.load(Relaxed) > 0 {
                for j in i..l.n {
                    l.pick(j);
                }
                let (s, sq) = self.split_moves(&l.m[i..l.n], alpha, e);
                if s > best {
                    (best, best_sq) = (s, sq);
                }
                break;
            }
            let m = l.pick(i);
            let s = -self.nws(m.child, -alpha - 1, e - 1);
            if s > best {
                (best, best_sq) = (s, m.sq);
                if s > alpha {
                    break;
                }
            }
        }
        if e >= ETC && self.cancelled() {
            return 0;
        }
        if best > alpha {
            self.shared.tt.store(b, best, 64, best_sq, e);
        } else {
            self.shared.tt.store(b, -64, best, best_sq, e);
        }
        best
    }

    /// Searches `moves` with as many idle threads as there are; returns the best (score, move).
    fn split_moves(&mut self, moves: &[Move], alpha: i32, e: u32) -> (i32, u32) {
        let shared = self.shared;
        let node = Split { cut: AtomicBool::new(false), parent: self.split };
        let next = AtomicUsize::new(0);
        let run = |w: &mut Worker| {
            let mut best = (-65, 64);
            while let Some(m) = moves.get(next.fetch_add(1, Relaxed)) {
                let s = -w.nws(m.child, -alpha - 1, e - 1);
                if w.cancelled() {
                    break;
                }
                if s > best.0 {
                    best = (s, m.sq);
                }
                if s > alpha {
                    node.cut.store(true, Relaxed);
                    break;
                }
            }
            best
        };
        let run = &run;
        std::thread::scope(|scope| {
            let mut helpers = Vec::new();
            while helpers.len() + 1 < moves.len() {
                if shared.idle.fetch_sub(1, Relaxed) <= 0 {
                    shared.idle.fetch_add(1, Relaxed);
                    break;
                }
                let split = Some(&node);
                helpers.push(scope.spawn(move || {
                    let mut w = Worker { shared, split, nodes: 0, next_check: 0 };
                    let r = run(&mut w);
                    shared.nodes.fetch_add(w.nodes, Relaxed);
                    shared.idle.fetch_add(1, Relaxed);
                    r
                }));
            }
            let mut me = Worker { shared, split: Some(&node), nodes: 0, next_check: 0 };
            let mut best = run(&mut me);
            self.nodes += me.nodes;
            // While this thread waits, its core is free for someone else.
            shared.idle.fetch_add(1, Relaxed);
            for h in helpers {
                let r = h.join().unwrap();
                if r.0 > best.0 {
                    best = r;
                }
            }
            shared.idle.fetch_sub(1, Relaxed);
            best
        })
    }

    /// 0 to 6 empties: no table, odd quadrants first.
    fn shallow(&mut self, b: Board, alpha: i32, e: u32) -> i32 {
        match e {
            0 => {
                self.nodes += 1;
                return b.final_score();
            }
            1 => return self.last1(b, b.empties().trailing_zeros()),
            2 => {
                let x = b.empties();
                return self.last2(b, alpha, x.trailing_zeros(), 63 - x.leading_zeros());
            }
            _ => {}
        }
        self.nodes += 1;
        let empties = b.empties();
        let odd = odd_quadrants(empties);
        let mut best = -65;
        for group in [empties & odd, empties & !odd] {
            for sq in bits(group) {
                if NEIGHBOURS[sq as usize] & b.opp == 0 {
                    continue;
                }
                let f = flips(b.own, b.opp, sq);
                if f == 0 {
                    continue;
                }
                let s = -self.shallow(b.apply(sq, f), -alpha - 1, e - 1);
                if s > alpha {
                    return s;
                }
                best = best.max(s);
            }
        }
        if best > -65 {
            return best;
        }
        let p = b.pass();
        if p.moves() == 0 { b.final_score() } else { -self.shallow(p, -alpha - 1, e) }
    }

    #[inline(always)]
    fn last2(&mut self, b: Board, alpha: i32, x: u32, y: u32) -> i32 {
        self.nodes += 1;
        let mut best = -65;
        for (sq, rest) in [(x, y), (y, x)] {
            if NEIGHBOURS[sq as usize] & b.opp != 0 {
                let f = flips(b.own, b.opp, sq);
                if f != 0 {
                    let s = -self.last1(b.apply(sq, f), rest);
                    if s > alpha {
                        return s;
                    }
                    best = best.max(s);
                }
            }
        }
        if best > -65 {
            return best;
        }
        let p = b.pass();
        if p.moves() == 0 { b.final_score() } else { -self.last2(p, -alpha - 1, x, y) }
    }

    /// One empty left: only the number of flipped discs matters.
    #[inline(always)]
    fn last1(&mut self, b: Board, sq: u32) -> i32 {
        self.nodes += 1;
        let own = b.own.count_ones() as i32;
        let f = flips(b.own, b.opp, sq).count_ones() as i32;
        if f != 0 {
            return 2 * (own + f + 1) - 64;
        }
        let f = flips(b.opp, b.own, sq).count_ones() as i32;
        if f != 0 {
            return 2 * (own - f) - 64;
        }
        // Nobody can play it: 63 discs, the empty square goes to the winner.
        if 2 * own > 63 { 2 * own - 62 } else { 2 * own - 64 }
    }
}

/// Fastest first: leave the opponent few moves, few future moves and no corner.
/// From `LOOKAHEAD` empties on, a small search with a rough static view is added; it
/// halved the solver's nodes on FFO 40-46. Its own positions are not counted as nodes.
#[inline(always)]
fn order_key(sq: u32, child: Board, odd: u64, e: u32) -> i32 {
    let corner = (CORNERS >> sq & 1) as i32;
    let parity = (odd >> sq & 1) as i32;
    let mut key = corner * 8 + parity * 2 - mobility(child.own, child.opp) * 8 - potential(child) * 4;
    if e >= LOOKAHEAD {
        key -= quick(child, -QUICK_MAX, QUICK_MAX, ((e - 10) / 3).min(4));
    }
    key
}

const LOOKAHEAD: u32 = 12;
const QUICK_MAX: i32 = 100_000;

/// Legal moves, corners counted twice.
#[inline(always)]
fn mobility(own: u64, opp: u64) -> i32 {
    let m = legal_moves(own, opp);
    (m.count_ones() + (m & CORNERS).count_ones()) as i32
}

/// Empty squares next to the opponent's discs, corners counted twice: future moves.
#[inline(always)]
fn potential(b: Board) -> i32 {
    let o = b.opp;
    let row = o | (o << 1 & !0x0101_0101_0101_0101) | (o >> 1 & !0x8080_8080_8080_8080);
    let near = (row | row << 8 | row >> 8) & b.empties();
    (near.count_ones() + (near & CORNERS).count_ones()) as i32
}

/// Rough static view for the side to move. Only used to order moves.
fn guess(b: Board) -> i32 {
    let side = |b: Board| {
        mobility(b.own, b.opp) * 8
            + (b.own & CORNERS).count_ones() as i32 * 48
            + stable_discs(b.own, b.opp).count_ones() as i32 * 8
            + potential(b) * 4
    };
    side(b) - side(b.pass())
}

fn quick(b: Board, mut alpha: i32, beta: i32, depth: u32) -> i32 {
    if depth == 0 {
        return guess(b);
    }
    let m = b.moves();
    if m == 0 {
        let p = b.pass();
        return if p.moves() == 0 { b.final_score() * 100 } else { -quick(p, -beta, -alpha, depth) };
    }
    let mut best = -QUICK_MAX;
    for sq in bits(m) {
        best = best.max(-quick(b.play(sq), -beta, -alpha, depth - 1));
        alpha = alpha.max(best);
        if alpha >= beta {
            break;
        }
    }
    best
}
