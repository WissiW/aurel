use crate::model::RayEval;
use othello::{
    board::{bits, Board},
    naive::NaiveBoard,
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};
#[path = "../tests/common/mod.rs"]
pub(crate) mod common;
use common::fixture;

struct Count;
thread_local! {static ALLOCS:Cell<usize>=const {Cell::new(0)};}
#[global_allocator]
static ALLOCATOR: Count = Count;
// SAFETY: delegate each allocation to System with the original pointer/layout;
// the thread-local counter has constant initialization and no destructor.
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.with(|n| n.set(n.get() + 1));
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}

#[test]
fn eval_has_no_heap_activity() {
    for (h, r) in [(22, 8), (24, 8), (48, 16), (28, 8), (54, 16)] {
        let m = RayEval::decode(&fixture(h, r), None).unwrap();
        ALLOCS.with(|n| n.set(0));
        std::hint::black_box(m.eval_board(Board::START));
        assert_eq!(ALLOCS.with(Cell::get), 0);
    }
}

#[test]
fn rejects_bad_header_even_with_override() {
    let data = fixture(24, 8);
    for pos in [0, 8, 12, 16, 20, 24, 28] {
        let mut bad = data.clone();
        bad[pos..pos + 4].fill(0);
        assert!(RayEval::decode(&bad, Some(2)).is_err(), "offset {pos}");
    }
    assert!(RayEval::decode(&data, Some(0)).is_err());
    assert!(RayEval::decode(&data[..data.len() - 1], None).is_err());
    let mut bad = data.clone();
    bad.push(0);
    assert!(RayEval::decode(&bad, None).is_err());
    bad = data;
    bad[32..34].copy_from_slice(&0x7c00u16.to_le_bytes());
    assert!(RayEval::decode(&bad, None).is_err());
}

fn sample() -> Board {
    let mut b = Board::START;
    for i in 0..23 {
        if b.moves() == 0 {
            b = b.pass();
        }
        let k = (7 * i + 3) % b.moves().count_ones() as usize;
        b = b.play(bits(b.moves()).nth(k).unwrap());
    }
    b
}
fn index(s: usize, sym: usize) -> usize {
    let (mut r, mut c) = (s / 8, s % 8);
    if sym & 4 != 0 {
        c = 7 - c;
    }
    for _ in 0..sym % 4 {
        (r, c) = (c, 7 - r);
    }
    r * 8 + c
}
#[test]
fn d4_policy_equivariance_and_margin_invariance() {
    let b = sample();
    for (h, r) in [(22, 8), (24, 8), (48, 16), (28, 8), (54, 16)] {
        let m = RayEval::decode(&fixture(h, r), None).unwrap();
        let (p, v) = m.eval_board(b);
        assert!(p.windows(2).any(|x| x[0] != x[1]));
        for sym in 0..8 {
            let map = |mask| bits(mask).fold(0, |z, s| z | 1u64 << index(s as usize, sym));
            let (q, w) = m.eval_board(Board {
                own: map(b.own),
                opp: map(b.opp),
            });
            assert!((v - w).abs() < 1e-4, "h={h} sym={sym} v={v} w={w}");
            for i in 0..64 {
                assert!((p[i] - q[index(i, sym)]).abs() < 1e-4, "h={h} sym={sym} sq={i}");
            }
        }
    }
}
#[test]
fn carbon_forced_pass_negates_margin_exactly() {
    // Forced pass board: own has no legal move, opp has legal moves -> T_hot == 0 -> V(b) == -V(b.pass())
    let pass_b = Board {
        own: 0x0000_0000_0000_0202,
        opp: 0x0000_0000_0000_0001,
    };
    assert_eq!(pass_b.moves(), 0);
    assert_ne!(pass_b.pass().moves(), 0);
    let m = RayEval::decode(&fixture(22, 8), None).unwrap();
    let v1 = m.eval_board(pass_b).1;
    let v2 = m.eval_board(pass_b.pass()).1;
    assert!(v1.abs() > 1e-5);
    assert!((v1 + v2).abs() < 1e-5, "forced pass must negate: {v1} vs {v2}");
}
#[test]
fn color_swap_negates_margin() {
    let b = sample();
    for (h, r) in [(24, 8), (48, 16), (28, 8), (54, 16)] {
        let m = RayEval::decode(&fixture(h, r), None).unwrap();
        let v = m.eval_board(b).1;
        assert!(v.abs() > 1e-5);
        assert_eq!(v, -m.eval_board(b.pass()).1);
    }
}
#[test]
fn legal_moves_agree_with_array() {
    let mut b = Board::START;
    let mut n = NaiveBoard::start();
    while !b.is_over() {
        let mv = n.moves();
        assert_eq!(
            b.moves(),
            mv.iter().fold(0, |m, (r, c)| m | 1u64 << (8 * r + c))
        );
        if let Some(&(r, c)) = mv.first() {
            b = b.play((8 * r + c) as u32);
            n = n.play(r, c);
        } else {
            b = b.pass();
            n = n.pass();
        }
    }
    assert!(n.moves().is_empty() && n.pass().moves().is_empty());
    assert_eq!(b.final_score(), n.final_score());
}

#[test]
fn exact_stability_converges_on_17_step_counterexample() {
    let got = crate::kernel::exact_stability_u64(0xd77f_ffff_beff_bdfb, 0x0000_0000_4100_4200, 0);
    assert_eq!(got, 0xc77f_ffff_beff_bdfb, "17-step stability chain did not converge");
}

#[test]
fn crbn_v3_zero_mix_decodes_and_matches_zero_mix_v2() {
    let (v3, v2) = common::carbon_v3_and_v2_zero_mix_pair();
    assert_eq!(v3.len(), 10682);
    assert_eq!(v2.len(), 11744);
    let m3 = RayEval::decode(&v3, None).unwrap();
    let m2 = RayEval::decode(&v2, None).unwrap();
    ALLOCS.with(|n| n.set(0));
    let (p3, val3) = m3.eval_board(sample());
    assert_eq!(ALLOCS.with(Cell::get), 0);
    let (p2, val2) = m2.eval_board(sample());
    assert_eq!(val3, val2);
    assert_eq!(p3, p2);
    assert!(!m3.win_prob && !m2.win_prob);

    // Mutate header magic to CRBNQ8v4 -> must decode identically in 10,682 B with win_prob=true and bounded (-1, 1) output!
    let mut v4 = v3;
    v4[..8].copy_from_slice(b"CRBNQ8v4");
    let m4 = RayEval::decode(&v4, None).unwrap();
    assert!(m4.win_prob);
    ALLOCS.with(|n| n.set(0));
    let (p4, val4) = m4.eval_board(sample());
    assert_eq!(ALLOCS.with(Cell::get), 0);
    assert_eq!(p4, p3);
    assert!(val4.abs() <= 1.0);
    // Forced-pass board (own=0x2, opp=0x1 -> own has 0 moves, opp has moves) must negate identically!
    let pass_b = Board { own: 2, opp: 1 };
    assert_eq!(pass_b.moves(), 0);
    assert_ne!(pass_b.pass().moves(), 0);
    let (_, vp) = m4.eval_board(pass_b);
    let (_, vp_sw) = m4.eval_board(pass_b.pass());
    assert!((vp + vp_sw).abs() < 1e-6, "CRBNQ8v4 forced-pass antisymmetry violated: {vp} vs {vp_sw}");
}

#[test]
fn crbn_v5_vctx318_decodes_zero_allocs_and_equivariance() {
    let (v5_zero, v4) = common::carbon_v5_fixture(true);
    assert_eq!(v5_zero.len(), 11114);
    let m4 = RayEval::decode(&v4, None).unwrap();
    let m5z = RayEval::decode(&v5_zero, None).unwrap();
    let b = sample();
    ALLOCS.with(|n| n.set(0));
    let (pz, vz) = m5z.eval_board(b);
    assert_eq!(ALLOCS.with(Cell::get), 0);
    let (p4, v4_val) = m4.eval_board(b);
    assert_eq!(vz, v4_val);
    assert_eq!(pz, p4, "zero-ctx CRBNQ8v5 must match CRBNQ8v4 bit-for-bit!");

    let (v5_act, _) = common::carbon_v5_fixture(false);
    assert_eq!(v5_act.len(), 11114);
    let m5 = RayEval::decode(&v5_act, None).unwrap();
    let (p5, val5) = m5.eval_board(b);
    assert_eq!(val5, v4_val, "v_win value must be unaffected by policy-only ctx gate!");
    assert_ne!(p5, p4, "active ctx gate must modulate policy logits!");

    // Verify all 8 D4 symmetries on active CRBNQ8v5!
    for sym in 0..8 {
        let map = |mask| bits(mask).fold(0, |z, s| z | 1u64 << index(s as usize, sym));
        let (q, w) = m5.eval_board(Board {
            own: map(b.own),
            opp: map(b.opp),
        });
        assert!((val5 - w).abs() < 1e-4, "CRBNQ8v5 D4 value error sym={sym}");
        for i in 0..64 {
            assert!((p5[i] - q[index(i, sym)]).abs() < 1e-4, "CRBNQ8v5 D4 policy error sym={sym} sq={i}");
        }
    }
}

#[test]
fn crbn_v8_decodes_zero_allocs_d4_and_forced_pass() {
    let v8 = common::carbon_v8_fixture();
    assert_eq!(v8.len(), 18214);
    let m8 = RayEval::decode(&v8, None).unwrap();
    let b = sample();
    ALLOCS.with(|n| n.set(0));
    let (p8, val8) = m8.eval_board(b);
    assert_eq!(ALLOCS.with(Cell::get), 0);
    assert!(val8.abs() <= 1.0);

    for sym in 0..8 {
        let map = |mask| bits(mask).fold(0, |z, s| z | 1u64 << index(s as usize, sym));
        let (q, w) = m8.eval_board(Board {
            own: map(b.own),
            opp: map(b.opp),
        });
        assert!((val8 - w).abs() < 1e-4, "CRBNQ8v8 D4 value error sym={sym}");
        for i in 0..64 {
            assert!((p8[i] - q[index(i, sym)]).abs() < 1e-4, "CRBNQ8v8 D4 policy error sym={sym} sq={i}");
        }
    }

    let pass_b = Board { own: 2, opp: 1 };
    let (_, vp) = m8.eval_board(pass_b);
    let (_, vp_sw) = m8.eval_board(pass_b.pass());
    assert!((vp + vp_sw).abs() < 1e-5, "CRBNQ8v8 forced-pass antisymmetry violated: {vp} vs {vp_sw}");
}

#[test]
fn crbn_v10_decodes_zero_allocs_d4_forced_pass_and_step0_parity_with_v9() {
    let (v9, v10_zero) = common::carbon_v9_and_v10_fixtures(true);
    assert_eq!(v9.len(), 19452);
    assert_eq!(v10_zero.len(), 20154);
    let m9 = RayEval::decode(&v9, None).unwrap();
    let m10z = RayEval::decode(&v10_zero, None).unwrap();
    assert!(!m9.has_margin);
    assert!(m10z.has_margin);

    let b = sample();
    ALLOCS.with(|n| n.set(0));
    let (p10z, vw10z, dm10z) = m10z.eval_board_dual(b);
    assert_eq!(ALLOCS.with(Cell::get), 0);
    let (p9, vw9) = m9.eval_board(b);
    assert_eq!(vw10z, vw9, "step-0 CRBNQ810 v_win must match CRBNQ8v9 bit-for-bit!");
    assert_eq!(p10z, p9, "step-0 CRBNQ810 policy must match CRBNQ8v9 bit-for-bit!");
    assert!(dm10z.is_finite());

    let (_, v10_act) = common::carbon_v9_and_v10_fixtures(false);
    let m10 = RayEval::decode(&v10_act, None).unwrap();
    let (p10, vw10, dm10) = m10.eval_board_dual(b);
    assert_ne!(vw10, vw9, "active w_win_orb/w_win_oe must modulate v_win!");

    for sym in 0..8 {
        let map = |mask| bits(mask).fold(0, |z, s| z | 1u64 << index(s as usize, sym));
        let (q, w, dm) = m10.eval_board_dual(Board {
            own: map(b.own),
            opp: map(b.opp),
        });
        assert!((vw10 - w).abs() < 1e-4, "CRBNQ810 D4 v_win error sym={sym}: {vw10} vs {w}");
        assert!((dm10 - dm).abs() < 1e-4, "CRBNQ810 D4 d_hat error sym={sym}: {dm10} vs {dm}");
        for i in 0..64 {
            assert!((p10[i] - q[index(i, sym)]).abs() < 1e-4, "CRBNQ810 D4 policy error sym={sym} sq={i}");
        }
    }

    let pass_b = Board { own: 2, opp: 1 };
    let (_, vp, dp) = m10.eval_board_dual(pass_b);
    let (_, vp_sw, dp_sw) = m10.eval_board_dual(pass_b.pass());
    assert!((vp + vp_sw).abs() < 1e-5, "CRBNQ810 forced-pass v_win antisymmetry violated: {vp} vs {vp_sw}");
    assert!((dp + dp_sw).abs() < 1e-4, "CRBNQ810 forced-pass d_hat antisymmetry violated: {dp} vs {dp_sw}");
}

#[test]
fn crbn_v10_decode_with_margin_false_strips_margin_flag_while_preserving_v10_win_and_policy() {
    use othello::eval::Evaluator;
    let (_, v10_act) = common::carbon_v9_and_v10_fixtures(false);
    let m10_on = RayEval::decode_with_margin(&v10_act, Some(4), true).unwrap();
    let m10_off = RayEval::decode_with_margin(&v10_act, Some(4), false).unwrap();
    assert!(m10_on.has_margin());
    assert!(!m10_off.has_margin());
    let b = sample();
    let (p_on, v_on, _) = m10_on.eval_board_dual(b);
    let (p_off, v_off) = m10_off.eval_board(b);
    assert_eq!(v_on, v_off, "margin-off CRBNQ810 must keep identical v_win!");
    assert_eq!(p_on, p_off, "margin-off CRBNQ810 must keep identical policy!");
}
