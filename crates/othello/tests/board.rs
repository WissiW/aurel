mod common;
use common::*;
use othello::batch::*;
use othello::board::*;
use othello::naive::{self, NaiveBoard};
use othello::perft::*;

#[test]
fn start_position_matches_reference() {
    assert_eq!(to_bits(&NaiveBoard::start()), Board::START);
}

#[test]
fn legal_moves_match_reference_on_random_games() {
    for n in random_positions(300, 0x1234_5678_9abc_def1) {
        let b = to_bits(&n);
        let want = n.moves().iter().fold(0u64, |a, &(r, c)| a | 1 << (r * 8 + c));
        assert_eq!(legal_moves(b.own, b.opp), want, "{b:?}");
    }
}

#[test]
fn flips_match_reference_on_every_empty_square() {
    for n in random_positions(100, 77) {
        let b = to_bits(&n);
        for sq in 0..64 {
            if (b.own | b.opp) >> sq & 1 == 0 {
                let want = n.flips(sq / 8, sq % 8).iter().fold(0u64, |a, &(r, c)| a | 1 << (r * 8 + c));
                assert_eq!(flips(b.own, b.opp, sq as u32), want, "{b:?} sq {sq}");
            }
        }
    }
}

#[test]
fn play_pass_and_final_score_match_reference() {
    for n in random_positions(50, 99) {
        let b = to_bits(&n);
        assert_eq!(b.pass(), to_bits(&n.pass()));
        assert_eq!(b.final_score(), n.final_score());
        for (r, c) in n.moves() {
            assert_eq!(b.play((r * 8 + c) as u32), to_bits(&n.play(r, c)));
        }
    }
}

#[test]
fn perft_matches_reference_depth_1_to_9() {
    let depth = if cfg!(debug_assertions) { 7 } else { 9 };
    for d in 1..=depth {
        let want = naive::perft(&NaiveBoard::start(), d);
        assert_eq!(perft(Board::START, d), want, "depth {d}");
        assert_eq!(perft_bulk(Board::START, d), want, "bulk depth {d}");
    }
}

#[test]
fn perft_matches_reference_near_the_end_where_passes_and_game_ends_happen() {
    for n in random_positions(60, 4242) {
        let b = to_bits(&n);
        if 64 - (b.own | b.opp).count_ones() <= 7 {
            for d in 1..=8 {
                let want = naive::perft(&n, d);
                assert_eq!(perft(b, d), want, "{b:?} depth {d}");
                assert_eq!(perft_bulk(b, d), want, "bulk {b:?} depth {d}");
            }
        }
    }
}

#[test]
fn batch_moves_equal_single_moves_for_any_length() {
    let all: Vec<Board> = random_positions(20, 5).iter().map(to_bits).collect();
    for len in [0, 1, 7, 8, 9, 31, all.len()] {
        let own: Vec<u64> = all[..len].iter().map(|b| b.own).collect();
        let opp: Vec<u64> = all[..len].iter().map(|b| b.opp).collect();
        let mut out = vec![0; len];
        legal_moves_batch(&own, &opp, &mut out);
        for i in 0..len {
            assert_eq!(out[i], legal_moves(own[i], opp[i]));
        }
    }
}

#[test]
fn batch_play_and_expand_equal_single_play() {
    for b in random_positions(20, 6).iter().map(to_bits) {
        let mut kids = Vec::new();
        let n = expand(b, &mut kids);
        let m = legal_moves(b.own, b.opp);
        assert_eq!(n, m.count_ones() as usize);
        assert_eq!(kids.iter().fold(0u64, |a, k| a | 1 << k.0), m);
        let parents = vec![b; n];
        let sq: Vec<u8> = kids.iter().map(|k| k.0).collect();
        let mut out = parents.clone();
        play_batch(&parents, &sq, &mut out);
        for i in 0..n {
            assert_eq!(kids[i].1, b.play(sq[i] as u32));
            assert_eq!(out[i], kids[i].1);
        }
    }
}
