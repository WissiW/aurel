mod common;
use common::*;
use othello::board::*;
use othello::solver::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

fn ffo(n: u32) -> (Board, i32, Vec<u32>) {
    let line = include_str!("../../../data/ffo40-59.txt").lines().find(|l| l.starts_with(&format!("{n}|"))).unwrap();
    let f: Vec<&str> = line.split('|').collect();
    let best = f[3].split(' ').map(|m| parse_square(m).unwrap()).collect();
    (Board::parse(f[1]).unwrap(), f[2].parse().unwrap(), best)
}

/// Slow alpha-beta-free reference on bitboards, itself checked against the 8x8 one.
fn minimax(b: Board) -> i32 {
    let m = b.moves();
    if m == 0 {
        return if b.pass().moves() == 0 { b.final_score() } else { -minimax(b.pass()) };
    }
    bits(m).map(|s| -minimax(b.play(s))).max().unwrap()
}

fn endings(max: u32, games: usize, seed: u64) -> Vec<Board> {
    random_positions(games, seed).iter().map(to_bits).filter(|b| b.empty_count() <= max).collect()
}

#[test]
fn bitboard_minimax_equals_naive_minimax() {
    for n in random_positions(40, 11) {
        let b = to_bits(&n);
        if b.empty_count() <= 5 {
            assert_eq!(minimax(b), n.minimax(), "{b:?}");
        }
    }
}

#[test]
fn solver_equals_minimax_up_to_8_empties() {
    let s = Solver::new(12, 1, 64);
    for b in endings(8, 60, 21) {
        let r = s.solve(b);
        assert_eq!(r.score, minimax(b), "{b:?}");
        match r.best {
            Some(m) => assert_eq!(-minimax(b.play(m)), r.score, "best move {b:?}"),
            None => assert_eq!(b.moves(), 0),
        }
    }
}

#[test]
fn window_result_is_a_correct_bound() {
    let s = Solver::new(12, 1, 64);
    for b in endings(8, 12, 31) {
        let exact = minimax(b);
        for alpha in (-64..64).step_by(6) {
            let r = s.solve_window(b, alpha, alpha + 1, Limits::default()).unwrap().score;
            assert_eq!(r > alpha, exact > alpha, "{b:?} alpha {alpha}");
            assert!(if r > alpha { r <= exact } else { r >= exact }, "{b:?} alpha {alpha} got {r} exact {exact}");
        }
    }
}

#[test]
fn stable_discs_never_flip_in_random_continuations() {
    let mut rng = Rng(5);
    for b in random_positions(200, 41).iter().map(to_bits) {
        let st = stable_discs(b.own, b.opp);
        assert_eq!(st & !b.own, 0);
        let (mut c, mut mine) = (b, true);
        while !c.is_over() {
            let m = c.moves();
            c = if m == 0 { c.pass() } else { c.play(bits(m).nth(rng.below(m.count_ones() as usize)).unwrap()) };
            mine = !mine;
            assert_eq!(st & if mine { c.opp } else { c.own }, 0, "{b:?}");
        }
    }
}

#[test]
fn stable_discs_sees_corner_runs_and_full_boards() {
    assert_eq!(stable_discs(0b111, 0b1000), 0b111);
    assert_eq!(stable_discs(0b010, 0), 0);
    assert_eq!(stable_discs(0xffff_ffff, !0xffff_ffff), 0xffff_ffff);
}

#[test]
fn threads_do_not_change_the_score() {
    let (one, many) = (Solver::new(16, 1, 64), Solver::new(16, 8, 64));
    for b in endings(15, 6, 51).into_iter().filter(|b| b.empty_count() >= 12) {
        assert_eq!(one.solve(b).score, many.solve(b).score, "{b:?}");
    }
}

#[test]
fn try_solve_respects_the_empties_setting() {
    let (b, score, _) = ffo(40);
    assert_eq!(b.empty_count(), 20);
    assert!(Solver::new(12, 1, 19).try_solve(b, Limits::default()).is_none());
    assert_eq!(Solver::new(18, 4, 20).try_solve(b, Limits::default()).unwrap().score, score);
}

#[test]
fn deadline_and_stop_flag_abort_a_long_solve() {
    let (b, _, _) = ffo(58);
    let s = Solver::new(16, 4, 64);
    let t = Instant::now();
    let l = Limits { deadline: Some(t + Duration::from_millis(30)), stop: None };
    assert!(s.try_solve(b, l).is_none());
    assert!(t.elapsed() < Duration::from_secs(2)); // hang guard, not a timing bar
    let stop = AtomicBool::new(true);
    assert!(s.try_solve(b, Limits { deadline: None, stop: Some(&stop) }).is_none());
    stop.store(false, Ordering::Relaxed);
    // An aborted search must not leave wrong entries in the table.
    let (e, score, _) = ffo(41);
    assert_eq!(s.try_solve(e, Limits { deadline: None, stop: Some(&stop) }).unwrap().score, score);
}

#[test]
fn ffo_easy_positions_have_published_score_and_move() {
    let s = Solver::new(20, 8, 64);
    for n in [40, 41, 42] {
        let (b, score, best) = ffo(n);
        let r = s.solve(b);
        assert_eq!(r.score, score, "ffo {n}");
        assert!(best.contains(&r.best.unwrap()), "ffo {n} played {}", square_name(r.best.unwrap()));
    }
}
