use othello::clock::*;
use std::time::Duration;

const MS: Duration = Duration::from_millis(1);

#[test]
fn per_move_limit_keeps_a_margin_at_every_size() {
    for ms in [1, 5, 10, 100, 5000] {
        let p = Clock::new(Budget::PerMove(MS * ms)).plan(40);
        assert!(p.target < MS * ms && p.target >= MS * ms / 2, "{ms} {p:?}");
        assert!(p.solve < p.target);
    }
}

#[test]
fn per_game_purse_is_never_overdrawn_and_mostly_used() {
    let total = MS * 3000;
    let mut c = Clock::new(Budget::PerGame(total));
    let mut used = Duration::ZERO;
    for e in (2..=60).rev().step_by(2) {
        let t = c.plan(e).target;
        used += t;
        c.charge(t);
        assert!(used < total, "{e}");
    }
    assert!(used > total * 8 / 10, "{used:?}");
    c.new_game();
    assert_eq!(c.left(), Some(total));
}

#[test]
fn per_game_purse_reserves_time_for_the_endgame() {
    let total = MS * 3000;
    let mut c = Clock::new(Budget::PerGame(total));
    for e in (23..=60).rev().step_by(2) {
        c.charge(c.plan(e).target);
    }
    assert!(c.left().unwrap() > total * 3 / 10, "{:?}", c.left());
    assert!(c.plan(22).target > total / 10);
}

#[test]
fn per_game_purse_survives_answers_that_took_too_long() {
    let mut c = Clock::new(Budget::PerGame(MS * 100));
    c.charge(MS * 150);
    assert_eq!(c.plan(20).target, Duration::ZERO);
}

#[test]
fn slow_sending_is_learnt_and_forgotten() {
    let mut c = Clock::new(Budget::PerMove(MS * 100));
    let calm = c.plan(40).target;
    c.sent_after(MS * 20);
    assert!(c.plan(40).target <= MS * 76, "{:?}", c.plan(40));
    for _ in 0..200 {
        c.sent_after(Duration::ZERO);
    }
    assert_eq!(c.plan(40).target, calm);
    c.sent_after(MS * 500);
    assert_eq!(c.plan(40).target, MS * 50); // never gives up more than half
}
