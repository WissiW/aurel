mod common;
use common::*;
use othello::board::*;
use othello::eval::*;

fn one(e: &dyn Evaluator, b: Board) -> ([f32; 64], f32) {
    let (mut p, mut v) = ([[9.0; 64]], [9.0]);
    e.eval_batch(&[b], &mut p, &mut v);
    (p[0], v[0])
}

#[test]
fn uniform_is_flat_and_neutral() {
    assert_eq!(one(&Uniform, Board::START), ([0.0; 64], 0.0));
}

#[test]
fn heuristic_is_antisymmetric_and_in_range() {
    for b in random_positions(20, 5).iter().map(to_bits) {
        let (v, w) = (one(&Heuristic, b).1, one(&Heuristic, b.pass()).1);
        assert!((v + w).abs() < 1e-4 && v.abs() <= 64.0, "{b:?} {v} {w}");
    }
}

#[test]
fn heuristic_batch_equals_one_by_one() {
    let boards: Vec<Board> = random_positions(3, 6).iter().map(to_bits).collect();
    let (mut p, mut v) = (vec![[0.0; 64]; boards.len()], vec![0.0; boards.len()]);
    Heuristic.eval_batch(&boards, &mut p, &mut v);
    for (i, b) in boards.iter().enumerate() {
        assert_eq!((p[i], v[i]), one(&Heuristic, *b));
    }
}

#[test]
fn heuristic_prefers_corners() {
    let mut seen = 0;
    for b in random_positions(200, 7).iter().map(to_bits).filter(|b| b.empty_count() > 20) {
        let (m, corner) = (b.moves(), b.moves() & 0x8100_0000_0000_0081);
        if corner != 0 && m != corner {
            let p = one(&Heuristic, b).0;
            let top = bits(m).max_by(|x, y| p[*x as usize].total_cmp(&p[*y as usize])).unwrap();
            seen += (corner >> top & 1) as i32 * 2 - 1;
        }
    }
    assert!(seen > 50, "{seen}");
}
