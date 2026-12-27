//! Single-board forward. All arrays have compile-time extents; no allocator,
//! BLAS pool or thread-local initialization in the evaluation path.
use crate::model::{CarbonInput, CarbonNet, Input, LoopNet, Mat, Net};
use othello::board::Board;

// Rays run towards higher square indices for all four positive directions.
// A sentinel row stays zero at the rim, including diagonal file boundaries.
const NEXT: [[[usize; 64]; 2]; 4] = {
    let mut t = [[[64; 64]; 2]; 4];
    let mut a = 0;
    while a < 4 {
        let (dr, dc) = [(1i32, 0i32), (0, 1), (1, 1), (1, -1)][a];
        let mut i = 0;
        while i < 64 {
            let y = i as i32 / 8 + dr;
            let x = i as i32 % 8 + dc;
            if y < 8 && x >= 0 && x < 8 {
                let j = (y * 8 + x) as usize;
                t[a][0][j] = i;
                t[a][1][i] = j;
            }
            i += 1;
        }
        a += 1;
    }
    t
};

#[inline(always)]
fn step<const R: usize>(x: &Input<R>, g: usize, prev: [[f32; R]; 2]) -> [[f32; R]; 2] {
    let mut s = x.write[g];
    for p in 0..2 {
        for j in 0..R {
            s[p][j] = x.keep[g][p][j].mul_add(prev[p][j], s[p][j]);
        }
    }
    s
}

fn rays<const R: usize, const O: usize, const E: usize>(
    lut: &[Input<R>; 6],
    b: Board,
    odd: &mut Mat<64, O>,
    even: &mut Mat<64, E>,
) {
    let (m, n) = (b.moves(), b.pass().moves());
    let inputs: [_; 64] = std::array::from_fn(|i| {
        let bit = 1u64 << i;
        let idx = if b.own & bit != 0 {
            0
        } else if b.opp & bit != 0 {
            1
        } else {
            2 + ((m >> i) & 1) as usize + 2 * ((n >> i) & 1) as usize
        };
        let x = &lut[idx];
        odd.0[i][..2].copy_from_slice(&x.odd);
        even.0[i][..4].copy_from_slice(&x.even);
        x
    });
    let mut l = [[[0.; R]; 2]; 65];
    let mut r = l;
    for (axis, nb) in NEXT.iter().enumerate() {
        let g = axis / 2;
        for i in 0..64 {
            l[i] = step(inputs[i], g, l[nb[0][i]]);
        }
        for i in (0..64).rev() {
            r[i] = step(inputs[i], g, r[nb[1][i]]);
            let [lo, le] = l[i];
            let [ro, re] = r[i];
            let o = &mut odd.0[i];
            let e = &mut even.0[i];
            // Feature-major, then group, then channel. Add each opposite
            // pair before reducing axes, exactly as RayStone.sources.
            for j in 0..R {
                let a = 2 + g * R + j;
                let c = 4 + g * R + j;
                o[a] += 0.5 * (lo[j] + ro[j]);
                o[a + 2 * R] += 0.5 * (lo[j] * re[j] + ro[j] * le[j]);
                e[c] += 0.5 * (le[j] + re[j]);
                e[c + 2 * R] += 0.5 * (le[j] * re[j]);
                e[c + 4 * R] += 0.5 * (lo[j] * ro[j]);
            }
        }
    }
}

// Four board rows per tile. The 16 independent output lanes amortize each
// scalar broadcast across 4 NEON vectors or one AVX-512 vector.
#[inline(never)]
fn gemm<const I: usize, const D: usize>(x: &Mat<64, I>, w: &Mat<I, D>, out: &mut Mat<64, D>) {
    for (xs, ys) in
        x.0.as_chunks::<4>()
            .0
            .iter()
            .zip(out.0.as_chunks_mut::<4>().0)
    {
        for j in D / 16 * 16..D {
            for i in 0..4 {
                ys[i][j] =
                    w.0.iter()
                        .enumerate()
                        .fold(0., |a, (k, row)| xs[i][k].mul_add(row[j], a));
            }
        }
        for j in (0..D / 16 * 16).step_by(16) {
            let mut acc = [[0f32; 16]; 4];
            for (k, row) in w.0.iter().enumerate() {
                let v = &row[j..j + 16];
                for i in 0..4 {
                    for lane in 0..16 {
                        acc[i][lane] = xs[i][k].mul_add(v[lane], acc[i][lane]);
                    }
                }
            }
            for i in 0..4 {
                ys[i][j..j + 16].copy_from_slice(&acc[i]);
            }
        }
    }
}

#[repr(align(64))]
struct Wide<const I: usize, const O: usize>([[f64; O]; I]);

// Compute W = mix + K^T V / 64 directly; only this board reduction and
// the final margin use f64 (the training implementation widens both).
#[inline(never)]
fn memory<const D: usize>(kt: &Wide<D, 64>, v: &Wide<64, D>, mix: &Mat<D, D>, w: &mut Mat<D, D>) {
    for i in (0..D).step_by(4) {
        let rows = &kt.0[i..i + 4];
        for j in D / 8 * 8..D {
            for a in 0..4 {
                let t =
                    v.0.iter()
                        .enumerate()
                        .fold(0., |acc, (k, row)| rows[a][k].mul_add(row[j], acc));
                w.0[i + a][j] = mix.0[i + a][j] + t as f32 * (1. / 64.);
            }
        }
        for j in (0..D / 8 * 8).step_by(8) {
            let mut acc = [[0f64; 8]; 4];
            for (k, row) in v.0.iter().enumerate() {
                let col = &row[j..j + 8];
                for a in 0..4 {
                    for l in 0..8 {
                        acc[a][l] = rows[a][k].mul_add(col[l], acc[a][l]);
                    }
                }
            }
            for a in 0..4 {
                for l in 0..8 {
                    w.0[i + a][j + l] = mix.0[i + a][j + l] + acc[a][l] as f32 * (1. / 64.);
                }
            }
        }
    }
}

#[inline(never)]
pub fn eval<const H: usize, const R: usize, const D: usize, const O: usize, const E: usize>(
    m: &Net<H, R, D, O, E>,
    b: Board,
    loops: u32,
) -> ([f32; 64], f32) {
    let mut odd = Mat([[0.; O]; 64]);
    let mut even = Mat([[0.; E]; 64]);
    rays(&m.inputs, b, &mut odd, &mut even);
    let mut psi = Mat([[0.; D]; 64]);
    let mut source = Mat([[0.; D]; 64]);
    let mut phi = Mat([[0.; D]; 64]);
    let mut tmp = Mat([[0.; D]; 64]);
    gemm(&even, &m.phi, &mut phi);
    for g in 0..2 {
        if g == 0 {
            gemm(&odd, &m.odd, &mut tmp);
        } else {
            gemm(&even, &m.even, &mut tmp);
        }
        for i in 0..64 {
            psi.0[i][g * H..g * H + H].copy_from_slice(&tmp.0[i][..H]);
            source.0[i][g * H..g * H + H].copy_from_slice(&tmp.0[i][H..]);
        }
    }
    let mut block = Mat([[0.; H]; 64]);
    let mut v = Wide([[0.; D]; 64]);
    let mut kt = Wide([[0.; 64]; D]);
    let mut w = Mat([[0.; D]; D]);
    for _ in 0..loops {
        for g in 0..2 {
            for i in 0..64 {
                block.0[i].copy_from_slice(&psi.0[i][g * H..g * H + H]);
            }
            gemm(&block, &m.vk[g], &mut tmp);
            for i in 0..64 {
                for j in 0..H {
                    v.0[i][g * H + j] = tmp.0[i][j] as f64;
                    kt.0[g * H + j][i] = tmp.0[i][H + j] as f64;
                }
            }
        }
        memory(&kt, &v, &m.mix, &mut w);
        gemm(&psi, &w, &mut tmp);
        for i in 0..64 {
            for j in 0..D {
                let old = psi.0[i][j];
                let z = source.0[i][j] + phi.0[i][j] * old + tmp.0[i][j];
                let target = z * (1. / (1. + z * z).sqrt());
                psi.0[i][j] = (old - target).mul_add(1. - 0.6f32, target);
            }
        }
    }
    let mut policy = [0.; 64];
    let mut margin = 0f64;
    for (logit, row) in policy.iter_mut().zip(&psi.0) {
        *logit = row.iter().zip(m.policy.iter()).map(|(a, b)| a * b).sum();
        margin += row
            .iter()
            .zip(m.value.iter())
            .map(|(a, b)| a * b)
            .sum::<f32>() as f64;
    }
    (policy, margin as f32)
}
// Accumulate consecutive input slices in record order (base planes, then state).
#[inline(always)]
fn project<const I: usize, const O: usize>(x: &[f32], w: &Mat<I, O>, out: &mut [f32; O]) {
    debug_assert_eq!(x.len(), I);
    for (&v, row) in x.iter().zip(&w.0) {
        for j in 0..O {
            out[j] = v.mul_add(row[j], out[j]);
        }
    }
}

#[inline(never)]
fn loop_rays<
    const H: usize,
    const R: usize,
    const D: usize,
    const O: usize,
    const E: usize,
    const U: usize,
    const G: usize,
>(
    m: &LoopNet<H, R, D, O, E, U, G>,
    inputs: &mut [Input<R>; 64],
    psi: &Mat<64, D>,
    ray: &mut Mat<64, D>,
) {
    for (x, row) in inputs.iter_mut().zip(&psi.0) {
        let mut u = [[0.; U]; 2];
        let mut gate = [0.; G];
        project(&x.odd, &m.uo, &mut u[0]);
        project(&row[..H], &m.uo_state, &mut u[0]);
        project(&x.even, &m.ue, &mut u[1]);
        project(&row[H..], &m.ue_state, &mut u[1]);
        project(&x.even, &m.gate, &mut gate);
        project(&row[H..], &m.gate_state, &mut gate);
        for g in 0..2 {
            for p in 0..2 {
                for j in 0..R {
                    let a = 1. / (1. + (-gate[(2 * g + p) * R + j]).exp());
                    x.write[g][p][j] = a * u[p][g * R + j].tanh();
                    x.keep[g][p][j] = 1. - a;
                }
            }
        }
    }
    let mut fo = Mat([[0.; O]; 64]);
    let mut fe = Mat([[0.; E]; 64]);
    let mut l = [[[0.; R]; 2]; 65];
    let mut r = l;
    let mut first = [[[0.; R]; 2]; 64];
    let mut straight = [[0.; R]; 64];
    for (axis, nb) in NEXT.iter().enumerate() {
        let g = axis / 2;
        for i in 0..64 {
            l[i] = step(&inputs[i], g, l[nb[0][i]]);
        }
        for i in (0..64).rev() {
            r[i] = step(&inputs[i], g, r[nb[1][i]]);
            let o = &mut fo.0[i];
            let e = &mut fe.0[i];
            for j in 0..R {
                let (lo, le, ro, re) = (l[i][0][j], l[i][1][j], r[i][0][j], r[i][1][j]);
                let t = g * R + j;
                o[t] += 0.5 * (lo + ro);
                o[t + 2 * R] += 0.5 * (lo * re + ro * le);
                e[t] += 0.5 * (le + re);
                e[t + 2 * R] += 0.5 * le * re;
                e[t + 4 * R] += 0.5 * lo * ro;
                let (a, b) = ((lo + ro).tanh(), (le + re).tanh());
                if axis % 2 == 0 {
                    first[i][0][j] = a;
                    first[i][1][j] = b;
                    continue;
                }
                let (c, d) = (first[i][0][j], first[i][1][j]);
                o[t + 4 * R] = c * b + a * d;
                e[t + 6 * R] = d * b;
                if g == 0 {
                    straight[i][j] = c + a;
                } else {
                    o[6 * R + j] = straight[i][j] * e[7 * R + j] + (c + a) * e[6 * R + j];
                    e[8 * R + j] = e[6 * R + j] * e[7 * R + j];
                }
            }
        }
    }
    for i in 0..64 {
        let mut o = [0.; H];
        let mut e = [0.; H];
        project(&fo.0[i], &m.ray_odd, &mut o);
        project(&fe.0[i], &m.ray_even, &mut e);
        ray.0[i][..H].copy_from_slice(&o);
        ray.0[i][H..].copy_from_slice(&e);
    }
}

#[inline(never)]
pub fn eval_loop<
    const H: usize,
    const R: usize,
    const D: usize,
    const O: usize,
    const E: usize,
    const U: usize,
    const G: usize,
>(
    m: &LoopNet<H, R, D, O, E, U, G>,
    b: Board,
    loops: u32,
) -> ([f32; 64], f32) {
    let (us, them) = (b.moves(), b.pass().moves());
    let mut psi = Mat([[0.; D]; 64]);
    let mut phi = Mat([[0.; D]; 64]);
    let mut source = Mat([[0.; D]; 64]);
    let mut ray = Mat([[0.; D]; 64]);
    let mut tmp = Mat([[0.; D]; 64]);
    let mut inputs = std::array::from_fn(|i| {
        let bit = |v: u64| ((v >> i) & 1) as f32;
        let (a, c, u, v) = (bit(b.own), bit(b.opp), bit(us), bit(them));
        let odd = [a - c, u - v];
        let even = [1. - a - c, u + v, u * v, 1.];
        let mut o = [0.; D];
        let mut e = [0.; D];
        project(&odd, &m.odd, &mut o);
        project(&even, &m.even, &mut e);
        project(&even, &m.phi, &mut phi.0[i]);
        psi.0[i][..H].copy_from_slice(&o[..H]);
        psi.0[i][H..].copy_from_slice(&e[..H]);
        source.0[i][..H].copy_from_slice(&o[H..]);
        source.0[i][H..].copy_from_slice(&e[H..]);
        Input {
            odd,
            even,
            write: [[[0.; R]; 2]; 2],
            keep: [[[0.; R]; 2]; 2],
        }
    });
    let mut block = Mat([[0.; H]; 64]);
    let mut v = Wide([[0.; D]; 64]);
    let mut kt = Wide([[0.; 64]; D]);
    let mut w = Mat([[0.; D]; D]);
    for _ in 0..loops {
        loop_rays(m, &mut inputs, &psi, &mut ray);
        for g in 0..2 {
            for i in 0..64 {
                block.0[i].copy_from_slice(&psi.0[i][g * H..g * H + H]);
            }
            gemm(&block, &m.vk[g], &mut tmp);
            for i in 0..64 {
                for j in 0..H {
                    v.0[i][g * H + j] = tmp.0[i][j] as f64;
                    kt.0[g * H + j][i] = tmp.0[i][H + j] as f64;
                }
            }
        }
        memory(&kt, &v, &m.mix, &mut w);
        gemm(&psi, &w, &mut tmp);
        for i in 0..64 {
            for j in 0..D {
                let old = psi.0[i][j];
                let z = source.0[i][j] + ray.0[i][j] + phi.0[i][j] * old + tmp.0[i][j];
                let target = z * (1. / (1. + z * z).sqrt());
                psi.0[i][j] = (old - target).mul_add(1. - 0.6f32, target);
            }
        }
    }
    let mut policy = [0.; 64];
    let mut margin = 0f64;
    for (logit, row) in policy.iter_mut().zip(&psi.0) {
        *logit = row.iter().zip(m.policy.iter()).map(|(a, b)| a * b).sum();
        margin += row
            .iter()
            .zip(m.value.iter())
            .map(|(a, b)| a * b)
            .sum::<f32>() as f64;
    }
    (policy, margin as f32)
}

const ORBIT: [usize; 64] = {
    let mut t = [0; 64];
    let mut i = 0;
    while i < 64 {
        let r = i / 8;
        let c = i % 8;
        let rr = if r < 7 - r { r } else { 7 - r };
        let cc = if c < 7 - c { c } else { 7 - c };
        let (a, b) = if rr < cc { (rr, cc) } else { (cc, rr) };
        t[i] = a * 4 - (a * a.saturating_sub(1)) / 2 + (b - a);
        i += 1;
    }
    t
};

const MASK_NOT_A: u64 = 0xfefe_fefe_fefe_fefe;
const MASK_NOT_H: u64 = 0x7f7f_7f7f_7f7f_7f7f;
const MASK_CORNERS: u64 = 0x8100_0000_0000_0081;
const MASK_HE_WEDGE: u64 = 0x7e00_0000_0000_007e;
const MASK_VE_WEDGE: u64 = 0x0081_8181_8181_8100;

const Q_IN_SQS: [[usize; 4]; 4] = [
    [0, 1, 8, 9],
    [6, 7, 14, 15],
    [54, 55, 62, 63],
    [48, 49, 56, 57],
];
const Q_OUT_SQS: [[usize; 5]; 4] = [
    [2, 10, 16, 17, 18],
    [5, 13, 21, 22, 23],
    [45, 46, 47, 53, 61],
    [40, 41, 42, 50, 58],
];
const EDGE_SQS: [[usize; 8]; 4] = [
    [0, 1, 2, 3, 4, 5, 6, 7],
    [7, 15, 23, 31, 39, 47, 55, 63],
    [56, 57, 58, 59, 60, 61, 62, 63],
    [0, 8, 16, 24, 32, 40, 48, 56],
];

#[inline(always)]
fn sq_quad(sq: usize) -> usize {
    let (r, c) = (sq >> 3, sq & 7);
    if r < 4 {
        if c < 4 { 0 } else { 1 }
    } else if c >= 4 {
        2
    } else {
        3
    }
}

#[inline(always)]
fn edge_wedge_u64(leg_bb: u64, other_bb: u64) -> u64 {
    let he = ((other_bb << 1) & (other_bb >> 1)) & MASK_HE_WEDGE;
    let ve = ((other_bb << 8) & (other_bb >> 8)) & MASK_VE_WEDGE;
    leg_bb & (he | ve)
}

#[inline(always)]
fn flips_for_move_u64(own: u64, opp: u64, mv: u64) -> u64 {
    let dirs: [(u32, u64, u64); 4] = [
        (1, MASK_NOT_H, MASK_NOT_A),
        (7, MASK_NOT_A, MASK_NOT_H),
        (8, !0u64, !0u64),
        (9, MASK_NOT_H, MASK_NOT_A),
    ];
    let mut flips = 0u64;
    for &(delta, lm, rm) in &dirs {
        let mut ll = ((mv & lm) << delta) & opp;
        for _ in 0..5 {
            ll |= ((ll & lm) << delta) & opp;
        }
        if (((ll & lm) << delta) & own) != 0 {
            flips |= ll;
        }
        let mut lr = ((mv & rm) >> delta) & opp;
        for _ in 0..5 {
            lr |= ((lr & rm) >> delta) & opp;
        }
        if (((lr & rm) >> delta) & own) != 0 {
            flips |= lr;
        }
    }
    flips
}

#[inline(always)]
fn cgive_new_u64(mover: u64, other: u64, emp_mask: u64, leg_mover: u64, leg_other_now: u64) -> u64 {
    let cand_base = emp_mask & MASK_CORNERS & !leg_other_now;
    if cand_base == 0 {
        return 0;
    }
    const COR_RAYS: [(usize, [(i32, i32); 3]); 4] = [
        (0, [(0, 1), (1, 0), (1, 1)]),
        (7, [(0, -1), (1, 0), (1, -1)]),
        (56, [(0, 1), (-1, 0), (-1, 1)]),
        (63, [(0, -1), (-1, 0), (-1, -1)]),
    ];
    let mut out = 0u64;
    let mut m_it = leg_mover;
    while m_it != 0 {
        let sq = m_it.trailing_zeros() as usize;
        m_it &= m_it - 1;
        let mv = 1u64 << sq;
        let cand = cand_base & !mv;
        if cand == 0 {
            continue;
        }
        let fl = flips_for_move_u64(mover, other, mv);
        let n_mover = mover | mv | fl;
        let n_other = other ^ fl;
        let mut gives = false;
        'cor: for &(cor_sq, ref rays) in &COR_RAYS {
            if ((cand >> cor_sq) & 1) == 0 {
                continue;
            }
            let (r0, c0) = ((cor_sq >> 3) as i32, (cor_sq & 7) as i32);
            for &(dr, dc) in rays {
                let mut all_m = true;
                for step in 1..7 {
                    let (rm, cm) = (r0 + step * dr, c0 + step * dc);
                    let (ra, ca) = (r0 + (step + 1) * dr, c0 + (step + 1) * dc);
                    if !(0..8).contains(&ra) || !(0..8).contains(&ca) {
                        break;
                    }
                    let sq_m = (rm * 8 + cm) as usize;
                    let sq_a = (ra * 8 + ca) as usize;
                    all_m &= ((n_mover >> sq_m) & 1) != 0;
                    if !all_m {
                        break;
                    }
                    if ((n_other >> sq_a) & 1) != 0 {
                        gives = true;
                        break 'cor;
                    }
                }
            }
        }
        if gives {
            out |= mv;
        }
    }
    out
}

#[inline(always)]
fn pool_quads_44(
    psi: &Mat<64, 44>,
) -> ([[f32; 44]; 4], [[f32; 44]; 4], [[f32; 44]; 4], [[f32; 44]; 4]) {
    let mut q_in = [[0.0f32; 44]; 4];
    let mut q_out = [[0.0f32; 44]; 4];
    let mut edges = [[0.0f32; 44]; 4];
    for q in 0..4 {
        for &s in &Q_IN_SQS[q] {
            for c in 0..44 {
                q_in[q][c] += psi.0[s][c];
            }
        }
        for c in 0..44 {
            q_in[q][c] *= 0.25;
        }
        for &s in &Q_OUT_SQS[q] {
            for c in 0..44 {
                q_out[q][c] += psi.0[s][c];
            }
        }
        for c in 0..44 {
            q_out[q][c] *= 0.2;
        }
        for &s in &EDGE_SQS[q] {
            for c in 0..44 {
                edges[q][c] += psi.0[s][c];
            }
        }
        for c in 0..44 {
            edges[q][c] *= 0.125;
        }
    }
    let mut q_adj = [[0.0f32; 44]; 4];
    let e_pairs = [(0, 3), (0, 1), (2, 1), (2, 3)];
    let mut e_quad = [[0.0f32; 44]; 4];
    for q in 0..4 {
        let qa = (q + 1) & 3;
        let qb = (q + 3) & 3;
        let (e0, e1) = e_pairs[q];
        for c in 0..44 {
            q_adj[q][c] = 0.5 * (q_in[qa][c] + q_in[qb][c]);
            e_quad[q][c] = 0.5 * (edges[e0][c] + edges[e1][c]);
        }
    }
    (q_in, q_out, q_adj, e_quad)
}

#[inline(always)]
fn near_u64(mask: u64) -> u64 {
    let h = mask | ((mask & MASK_NOT_H) << 1) | ((mask & MASK_NOT_A) >> 1);
    h | (h << 8) | (h >> 8)
}

#[inline(always)]
fn exact_full_lines_u64(occ: u64) -> (u64, u64, u64, u64) {
    let mut h = occ & (occ >> 4);
    h &= h >> 2;
    h &= h >> 1;
    let full_h = (h & 0x0101_0101_0101_0101).wrapping_mul(0xff);

    let mut v = occ & (occ >> 32);
    v &= v >> 16;
    v &= v >> 8;
    let full_v = (v & 0xff).wrapping_mul(0x0101_0101_0101_0101);

    let mut a7 = occ & (0xff01_0101_0101_0101 | (occ >> 7));
    let mut b7 = occ & (0x8080_8080_8080_80ff | (occ << 7));
    a7 &= 0xffff_0303_0303_0303 | (a7 >> 14);
    b7 &= 0xc0c0_c0c0_c0c0_ffff | (b7 << 14);
    a7 &= 0xffff_ffff_0f0f_0f0f | (a7 >> 28);
    b7 &= 0xf0f0_f0f0_ffff_ffff | (b7 << 28);
    let full_7 = a7 & b7;

    let mut a9 = occ & (0xff80_8080_8080_8080 | (occ >> 9));
    let mut b9 = occ & (0x0101_0101_0101_01ff | (occ << 9));
    a9 &= 0xffff_c0c0_c0c0_c0c0 | (a9 >> 18);
    b9 &= 0x0303_0303_0303_ffff | (b9 << 18);
    a9 &= 0xffff_ffff_f0f0_f0f0 | (a9 >> 36);
    b9 &= 0x0f0f_0f0f_ffff_ffff | (b9 << 36);
    let full_9 = a9 & b9;

    (full_h, full_v, full_7, full_9)
}

#[inline(always)]
pub(crate) fn exact_stability_u64(own: u64, opp: u64, init_st: u64) -> u64 {
    let (fh, fv, f7, f9) = exact_full_lines_u64(own | opp);
    let ok_h = fh | 0x8181_8181_8181_8181;
    let ok_v = fv | 0xff00_0000_0000_00ff;
    let ok_7 = f7 | 0xff81_8181_8181_81ff;
    let ok_9 = f9 | 0xff81_8181_8181_81ff;

    let mut st = (own & ok_h & ok_v & ok_7 & ok_9) | (init_st & own);
    for _ in 0..64 {
        let nh = ok_h | ((st & MASK_NOT_H) << 1) | ((st & MASK_NOT_A) >> 1);
        let nv = ok_v | (st << 8) | (st >> 8);
        let n7 = ok_7 | ((st & MASK_NOT_A) << 7) | ((st & MASK_NOT_H) >> 7);
        let n9 = ok_9 | ((st & MASK_NOT_H) << 9) | ((st & MASK_NOT_A) >> 9);
        let nxt = st | (own & nh & nv & n7 & n9);
        if nxt == st {
            break;
        }
        st = nxt;
    }
    st
}

#[inline(always)]
fn exact_pockets_u64(empty: u64) -> (u64, u32, [f32; 64]) {
    let mut rem = empty;
    let mut odd_mask = 0u64;
    let mut odd_pockets = 0u32;
    let mut small = [0.0f32; 64];
    while rem != 0 {
        let mut comp = rem & rem.wrapping_neg();
        loop {
            let nxt = near_u64(comp) & rem;
            if nxt == comp {
                break;
            }
            comp = nxt;
        }
        let sz = comp.count_ones();
        if sz & 1 != 0 {
            odd_mask |= comp;
            odd_pockets += 1;
        }
        let inv = 1.0 / (1.0 + sz as f32);
        let mut m = comp;
        while m != 0 {
            let sq = m.trailing_zeros() as usize;
            small[sq] = inv;
            m &= m - 1;
        }
        rem ^= comp;
    }
    (odd_mask, odd_pockets, small)
}

#[inline(always)]
fn step_carbon(x: &CarbonInput<8>, g: usize, prev: [[f32; 8]; 2]) -> [[f32; 8]; 2] {
    let mut s = x.write[g];
    for p in 0..2 {
        for j in 0..8 {
            s[p][j] = x.keep[g][p][j].mul_add(prev[p][j], s[p][j]);
        }
    }
    s
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn carbon_rays(
    uo_w: &Mat<3, 16>,
    uo_s: &Mat<22, 16>,
    ue_w: &Mat<6, 16>,
    ue_s: &Mat<22, 16>,
    gate_w: &Mat<6, 32>,
    gate_s: &Mat<22, 32>,
    ro_w: &Mat<56, 22>,
    re_w: &Mat<72, 22>,
    inputs: &mut [CarbonInput<8>; 64],
    psi: &Mat<64, 44>,
    ray: &mut Mat<64, 44>,
) {
    for (x, row) in inputs.iter_mut().zip(&psi.0) {
        let mut u = [[0.; 16]; 2];
        let mut gate = [0.; 32];
        project(&x.odd, uo_w, &mut u[0]);
        project(&row[..22], uo_s, &mut u[0]);
        project(&x.even, ue_w, &mut u[1]);
        project(&row[22..], ue_s, &mut u[1]);
        project(&x.even, gate_w, &mut gate);
        project(&row[22..], gate_s, &mut gate);
        for g in 0..2 {
            for p in 0..2 {
                for j in 0..8 {
                    let a = 1. / (1. + (-gate[(2 * g + p) * 8 + j]).exp());
                    x.write[g][p][j] = a * u[p][g * 8 + j].tanh();
                    x.keep[g][p][j] = 1. - a;
                }
            }
        }
    }
    let mut fo = Mat([[0.; 56]; 64]);
    let mut fe = Mat([[0.; 72]; 64]);
    let mut l = [[[0.; 8]; 2]; 65];
    let mut r = l;
    let mut first = [[[0.; 8]; 2]; 64];
    let mut straight = [[0.; 8]; 64];
    for (axis, nb) in NEXT.iter().enumerate() {
        let g = axis / 2;
        for i in 0..64 {
            l[i] = step_carbon(&inputs[i], g, l[nb[0][i]]);
        }
        for i in (0..64).rev() {
            r[i] = step_carbon(&inputs[i], g, r[nb[1][i]]);
            let o = &mut fo.0[i];
            let e = &mut fe.0[i];
            for j in 0..8 {
                let (lo, le, ro, re) = (l[i][0][j], l[i][1][j], r[i][0][j], r[i][1][j]);
                let t = g * 8 + j;
                o[t] += 0.5 * (lo + ro);
                o[t + 16] += 0.5 * (lo * re + ro * le);
                e[t] += 0.5 * (le + re);
                e[t + 16] += 0.5 * le * re;
                e[t + 32] += 0.5 * lo * ro;
                let (a, b) = ((lo + ro).tanh(), (le + re).tanh());
                if axis % 2 == 0 {
                    first[i][0][j] = a;
                    first[i][1][j] = b;
                    continue;
                }
                let (c, d) = (first[i][0][j], first[i][1][j]);
                o[t + 32] = c * b + a * d;
                e[t + 48] = d * b;
                if g == 0 {
                    straight[i][j] = c + a;
                } else {
                    o[48 + j] = straight[i][j] * e[56 + j] + (c + a) * e[48 + j];
                    e[64 + j] = e[48 + j] * e[56 + j];
                }
            }
        }
    }
    for i in 0..64 {
        let mut o = [0.; 22];
        let mut e = [0.; 22];
        project(&fo.0[i], ro_w, &mut o);
        project(&fe.0[i], re_w, &mut e);
        ray.0[i][..22].copy_from_slice(&o);
        ray.0[i][22..].copy_from_slice(&e);
    }
}

#[inline(always)]
pub fn eval_carbon(m: &CarbonNet, b: Board, loops: u32) -> ([f32; 64], f32) {
    let (policy, value, _) = eval_carbon_dual(m, b, loops);
    (policy, value)
}

#[inline(never)]
pub fn eval_carbon_dual(m: &CarbonNet, b: Board, loops: u32) -> ([f32; 64], f32, f32) {
    let (us, them) = (b.moves(), b.pass().moves());
    let occ = b.own | b.opp;
    let emp_mask = !occ;
    let tot_emp_u32 = emp_mask.count_ones();
    let tot_emp = tot_emp_u32 as f32;

    let st_a = exact_stability_u64(b.own, b.opp, 0);
    let st_b = exact_stability_u64(b.opp, b.own, 0);
    let (fh, fv, f7, f9) = exact_full_lines_u64(occ);
    let (odd_p_mask, odd_pockets, pocket_small) = exact_pockets_u64(emp_mask);

    let mut run_odd = [[0.0f32; 2]; 64];
    let mut run_even = [[0.0f32; 2]; 64];
    let mut prod_odd = [[0.0f32; 2]; 64];
    let mut prod_even = [[0.0f32; 2]; 64];
    for (axis, nb) in NEXT.iter().enumerate() {
        let g = axis / 2;
        let mut inc_l = [[0.0f32; 2]; 65];
        let mut exc_l = [[0.0f32; 2]; 64];
        for i in 0..64 {
            let prev = inc_l[nb[0][i]];
            exc_l[i] = prev;
            let a = ((b.own >> i) & 1) as f32;
            let c = ((b.opp >> i) & 1) as f32;
            inc_l[i] = [a + 0.85 * a * prev[0], c + 0.85 * c * prev[1]];
        }
        let mut inc_r = [[0.0f32; 2]; 65];
        for i in (0..64).rev() {
            let prev = inc_r[nb[1][i]];
            let a = ((b.own >> i) & 1) as f32;
            let c = ((b.opp >> i) & 1) as f32;
            inc_r[i] = [a + 0.85 * a * prev[0], c + 0.85 * c * prev[1]];
            let (la, lb) = (exc_l[i][0], exc_l[i][1]);
            let (ra, rb) = (prev[0], prev[1]);
            run_odd[i][g] += 0.125 * ((la + ra) - (lb + rb));
            run_even[i][g] += 0.125 * ((la + ra) + (lb + rb));
            prod_odd[i][g] += 0.125 * ((la * ra) - (lb * rb));
            prod_even[i][g] += 0.125 * ((la * ra) + (lb * rb));
        }
    }

    let mut disc_odd = [0.0f32; 64];
    let mut stab_odd = [0.0f32; 64];
    let mut mob_odd = [0.0f32; 64];
    let mut emp_arr = [0.0f32; 64];
    let mut mob_sum = [0.0f32; 64];
    for i in 0..64 {
        let bit = |v: u64| ((v >> i) & 1) as f32;
        let (a, c, u, v) = (bit(b.own), bit(b.opp), bit(us), bit(them));
        disc_odd[i] = a - c;
        stab_odd[i] = bit(st_a) - bit(st_b);
        mob_odd[i] = u - v;
        emp_arr[i] = 1.0 - a - c;
        mob_sum[i] = u + v;
    }

    let e_frac = tot_emp * (1.0 / 64.0);
    let p_end = 8.0 / (8.0 + tot_emp);
    let parity_sign = if tot_emp_u32 & 1 != 0 { 1.0 } else { -1.0 };

    let mut psi = Mat([[0.; 44]; 64]);
    let mut source = Mat([[0.; 44]; 64]);
    let mut phi = Mat([[0.; 44]; 64]);
    let mut inputs = std::array::from_fn(|i| {
        let bit = |v: u64| ((v >> i) & 1) as f32;
        let (u, v) = (bit(us), bit(them));
        let (sa, sb) = (bit(st_a), bit(st_b));
        let p_odd = bit(odd_p_mask);

        let mut go = [0.0f32; 4];
        let mut ge = [0.0f32; 2];
        for t in 0..64 {
            let w1 = m.g1.0[i][t];
            let w2 = m.g2.0[i][t];
            go[0] = w1.mul_add(disc_odd[t], go[0]);
            go[1] = w2.mul_add(disc_odd[t], go[1]);
            go[2] = w1.mul_add(stab_odd[t], go[2]);
            go[3] = w2.mul_add(mob_odd[t], go[3]);
            ge[0] = w1.mul_add(emp_arr[t], ge[0]);
            ge[1] = w2.mul_add(mob_sum[t], ge[1]);
        }

        let odd_f = [
            disc_odd[i],
            mob_odd[i],
            stab_odd[i],
            run_odd[i][0],
            run_odd[i][1],
            prod_odd[i][0],
            prod_odd[i][1],
            go[0],
            go[1],
            go[2],
            go[3],
        ];
        let even_f = [
            emp_arr[i],
            mob_sum[i],
            u * v,
            sa + sb,
            e_frac,
            parity_sign * p_end,
            run_even[i][0],
            run_even[i][1],
            prod_even[i][0],
            prod_even[i][1],
            0.5 * (bit(fh) + bit(fv)),
            0.5 * (bit(f7) + bit(f9)),
            ge[0],
            ge[1],
            p_odd,
            pocket_small[i],
        ];
        let orb = ORBIT[i];
        let mut o_proj = [0.; 44];
        let mut e_proj = m.bound_even.0[orb];
        phi.0[i] = m.bound_phi.0[orb];
        project(&odd_f, &m.odd_in, &mut o_proj);
        project(&even_f, &m.even_in, &mut e_proj);
        project(&even_f, &m.phi_in, &mut phi.0[i]);

        psi.0[i][..22].copy_from_slice(&o_proj[..22]);
        psi.0[i][22..].copy_from_slice(&e_proj[..22]);
        source.0[i][..22].copy_from_slice(&o_proj[22..]);
        source.0[i][22..].copy_from_slice(&e_proj[22..]);

        CarbonInput {
            odd: [odd_f[0], odd_f[1], odd_f[2]],
            even: [even_f[0], even_f[1], even_f[2], even_f[3], even_f[4], even_f[14]],
            write: [[[0.; 8]; 2]; 2],
            keep: [[[0.; 8]; 2]; 2],
        }
    });

    let mut mem_slow = Mat([[0.; 44]; 64]);
    let mut cg_own_saved = 0u64;
    let mut cg_opp_saved = 0u64;
    if m.use_crbn_v8 {
        let pot_opp = emp_mask & near_u64(b.opp);
        let pot_own = emp_mask & near_u64(b.own);
        let wdg_own = edge_wedge_u64(us, b.opp);
        let wdg_opp = edge_wedge_u64(them, b.own);
        let cg_own = cgive_new_u64(b.own, b.opp, emp_mask, us, them);
        let cg_opp = cgive_new_u64(b.opp, b.own, emp_mask, them, us);
        cg_own_saved = cg_own;
        cg_opp_saved = cg_opp;
        for i in 0..64 {
            let bit = |v: u64| ((v >> i) & 1) as f32;
            let (po, pw, wo, ww, co, cw) = (
                bit(pot_opp),
                bit(pot_own),
                bit(wdg_own),
                bit(wdg_opp),
                bit(cg_own),
                bit(cg_opp),
            );
            let t_odd = [po - pw, wo - ww, cw - co];
            let t_even = [0.5 * (po + pw), wo + ww, cw + co];
            let mut to_proj = [0.; 44];
            let mut te_proj = [0.; 44];
            project(&t_odd, &m.tact_odd, &mut to_proj);
            project(&t_even, &m.tact_even, &mut te_proj);
            project(&t_even, &m.tact_phi, &mut phi.0[i]);
            for j in 0..22 {
                psi.0[i][j] += to_proj[j];
                psi.0[i][22 + j] += te_proj[j];
                source.0[i][j] += to_proj[22 + j];
                source.0[i][22 + j] += te_proj[22 + j];
            }
        }
    }
    mem_slow.0.copy_from_slice(&psi.0);

    let mut ray = Mat([[0.; 44]; 64]);
    let mut tmp = Mat([[0.; 44]; 64]);
    let mut block = Mat([[0.; 22]; 64]);
    let mut v = Wide([[0.; 44]; 64]);
    let mut kt = Wide([[0.; 64]; 44]);
    let mut w = Mat([[0.; 44]; 44]);
    let mut reg_quad = [[0.0f32; 44]; 4];

    for step_i in 0..loops {
        if m.use_crbn_v8 && step_i == 2 {
            let (q_in, q_out, q_adj, e_quad) = pool_quads_44(&psi);
            for q in 0..4 {
                let mut r_ctx = [0.0f32; 44];
                for c in 0..44 {
                    r_ctx[c] = q_in[q][c] * m.g_reg.0[0][c]
                        + q_out[q][c] * m.g_reg.0[1][c]
                        + q_adj[q][c] * m.g_reg.0[2][c]
                        + e_quad[q][c] * m.g_reg.0[3][c];
                }
                let mut ro_out = [0.0f32; 22];
                let mut re_out = [0.0f32; 22];
                project(&r_ctx[..22], &m.w_reg[0], &mut ro_out);
                project(&r_ctx[22..], &m.w_reg[1], &mut re_out);
                reg_quad[q][..22].copy_from_slice(&ro_out);
                reg_quad[q][22..].copy_from_slice(&re_out);
            }
        }
        if m.use_crbn_v8 && step_i >= 2 {
            carbon_rays(
                &m.uo_1,
                &m.uo_state_1,
                &m.ue_1,
                &m.ue_state_1,
                &m.gate_1,
                &m.gate_state_1,
                &m.ray_odd_1,
                &m.ray_even_1,
                &mut inputs,
                &psi,
                &mut ray,
            );
        } else {
            carbon_rays(
                &m.uo,
                &m.uo_state,
                &m.ue,
                &m.ue_state,
                &m.gate,
                &m.gate_state,
                &m.ray_odd,
                &m.ray_even,
                &mut inputs,
                &psi,
                &mut ray,
            );
        }
        for g in 0..2 {
            for i in 0..64 {
                block.0[i].copy_from_slice(&psi.0[i][g * 22..g * 22 + 22]);
            }
            gemm(&block, &m.vk[g], &mut tmp);
            for i in 0..64 {
                for j in 0..22 {
                    v.0[i][g * 22 + j] = tmp.0[i][j] as f64;
                    kt.0[g * 22 + j][i] = tmp.0[i][22 + j] as f64;
                }
            }
        }
        memory(&kt, &v, &m.mix, &mut w);
        gemm(&psi, &w, &mut tmp);
        let jeff = if m.use_crbn_v8 && step_i >= 2 {
            &m.jeffreys_1
        } else {
            &m.jeffreys
        };
        for i in 0..64 {
            let rq = if m.use_crbn_v8 && step_i >= 2 {
                &reg_quad[sq_quad(i)]
            } else {
                &[0.0f32; 44]
            };
            for j in 0..44 {
                let prev = psi.0[i][j];
                let z = source.0[i][j] + ray.0[i][j] + rq[j] + phi.0[i][j] * prev + tmp.0[i][j];
                let target = z * (1.0 / (1.0 + z * z).sqrt());
                let alpha = jeff.0[0][j];
                let beta = jeff.0[1][j];
                let gamma = jeff.0[2][j];
                let p_new = (1.0 - alpha - gamma) * prev + alpha * target + gamma * mem_slow.0[i][j];
                mem_slow.0[i][j] = (1.0 - beta) * mem_slow.0[i][j] + beta * p_new;
                psi.0[i][j] = p_new;
            }
        }
    }

    let mut v_cold = 0.0f64;
    let mut m_cold = 0.0f64;
    for i in 0..64 {
        let row = &psi.0[i];
        let orb = ORBIT[i];
        let v_dot: f32 = row[..22].iter().zip(m.value.iter()).map(|(a, b)| a * b).sum();
        let mut v_sq = v_dot * m.orbit_gain[orb];
        if m.use_crbn_v10 {
            let orb_dot: f32 = row[..22]
                .iter()
                .zip(m.w_win_orb.0[orb].iter())
                .map(|(a, b)| a * b)
                .sum();
            let oe_dot: f32 = (0..22).map(|j| (row[j] * row[22 + j]) * m.w_win_oe[j]).sum();
            v_sq += orb_dot + oe_dot;

            let m_dot: f32 = row[..22]
                .iter()
                .zip(m.w_mar_cold.iter())
                .map(|(a, b)| a * b)
                .sum();
            let m_orb_dot: f32 = row[..22]
                .iter()
                .zip(m.w_mar_orb.0[orb].iter())
                .map(|(a, b)| a * b)
                .sum();
            let m_oe_dot: f32 = (0..22).map(|j| (row[j] * row[22 + j]) * m.w_mar_oe[j]).sum();
            m_cold += (m_dot * m.orbit_gain[orb] + m_orb_dot + m_oe_dot) as f64;
        }
        v_cold += v_sq as f64;
    }
    if m.use_crbn_v9 {
        let open_xc_pre = near_u64(emp_mask & MASK_CORNERS) & !MASK_CORNERS;
        let near_emp_pre = near_u64(emp_mask);
        let pot_opp_m = emp_mask & near_u64(b.opp);
        let pot_own_m = emp_mask & near_u64(b.own);
        let wdg_own_m = edge_wedge_u64(us, b.opp);
        let wdg_opp_m = edge_wedge_u64(them, b.own);
        let m8 = [
            (us.count_ones() as i32 - them.count_ones() as i32) as f32 * (1.0 / 16.0),
            ((us & !open_xc_pre).count_ones() as i32 - (them & !open_xc_pre).count_ones() as i32) as f32 * (1.0 / 16.0),
            (pot_opp_m.count_ones() as i32 - pot_own_m.count_ones() as i32) as f32 * (1.0 / 16.0),
            (st_a.count_ones() as i32 - st_b.count_ones() as i32) as f32 * (1.0 / 16.0),
            ((b.own & near_emp_pre).count_ones() as i32 - (b.opp & near_emp_pre).count_ones() as i32) as f32 * (1.0 / 16.0),
            (wdg_own_m.count_ones() as i32 - wdg_opp_m.count_ones() as i32) as f32 * 0.25,
            (cg_opp_saved.count_ones() as i32 - cg_own_saved.count_ones() as i32) as f32 * 0.25,
            ((b.own & MASK_CORNERS).count_ones() as i32 - (b.opp & MASK_CORNERS).count_ones() as i32) as f32 * 0.25,
        ];
        let mut mom_dot = 0.0f32;
        for k in 0..8 {
            mom_dot += m8[k] * m.w_mom_cold[k] + (m8[k] * p_end) * m.w_mom_cold[8 + k];
        }
        v_cold += mom_dot as f64;
        if m.use_crbn_v10 {
            let mut mom_mar_dot = 0.0f32;
            for k in 0..8 {
                mom_mar_dot += m8[k] * m.w_mom_mar[k] + (m8[k] * p_end) * m.w_mom_mar[8 + k];
            }
            m_cold += mom_mar_dot as f64;
        }
    }

    let both_mobile = us != 0 && them != 0;
    let all_even = if tot_emp_u32 > 0 && odd_pockets == 0 { 1.0 } else { 0.0 };
    let one_odd = if odd_pockets == 1 { 1.0 } else { 0.0 };
    let multi_odd = if odd_pockets >= 2 {
        (odd_pockets.min(4) as f32) * 0.25
    } else {
        0.0
    };
    let cor_hot = (((us | them) & MASK_CORNERS).count_ones() as f32) * 0.25;
    let both_leg_hot = ((us & them).count_ones() as f32) * 0.125;
    let tau = [
        1.0,
        p_end,
        parity_sign * p_end,
        all_even * p_end,
        one_odd * p_end,
        multi_odd * p_end,
        cor_hot,
        both_leg_hot,
    ];
    let hot_dot: f32 = tau.iter().zip(m.w_hot.iter()).map(|(a, b)| a * b).sum();
    let value = if m.win_prob {
        ((v_cold as f32) + if both_mobile { hot_dot } else { 0.0 }).tanh()
    } else {
        (v_cold as f32) + if both_mobile { 6.0 * hot_dot.tanh() } else { 0.0 }
    };
    let d_hat = if m.use_crbn_v10 {
        let hot_mar_dot: f32 = tau.iter().zip(m.w_mar_hot.iter()).map(|(a, b)| a * b).sum();
        (m_cold as f32) + if both_mobile { 6.0 * hot_mar_dot.tanh() } else { 0.0 }
    } else {
        value
    };

    let mut w_pol_eff = m.policy;
    let mut w_brk_eff = m.w_brk;
    let mut kin_ctx_delta = [0.0f32; 9];
    let mut kin12_ctx_delta = [0.0f32; 6];
    let mut cf_fields = [[0.0f32; 64]; 5];
    if m.use_vctx {
        let mob_us = us.count_ones() as f32;
        let mob_them = them.count_ones() as f32;
        let mob_asym = (mob_us - mob_them) / (mob_us + mob_them + 1.0);
        let ctx = [
            2.0 * p_end - 1.0,
            value,
            mob_asym,
            1.0 - 2.0 * (value * value),
            parity_sign * p_end,
            (all_even - one_odd) * p_end,
        ];
        for j in 0..44 {
            w_pol_eff[j] += ctx[0] * m.w_ctx_pol.0[0][j] + ctx[1] * m.w_ctx_pol.0[1][j] + ctx[2] * m.w_ctx_pol.0[2][j];
            w_brk_eff[j] += ctx[0] * m.w_ctx_brk.0[0][j] + ctx[1] * m.w_ctx_brk.0[1][j] + ctx[2] * m.w_ctx_brk.0[2][j];
        }
        for k in 0..9 {
            let mut acc = 0.0f32;
            for c in 0..6 {
                acc += ctx[c] * m.w_ctx_kin.0[c][k];
            }
            kin_ctx_delta[k] = acc;
        }
        if m.use_crbn_v9 {
            for k in 0..6 {
                let mut acc = 0.0f32;
                for c in 0..6 {
                    acc += ctx[c] * m.w_ctx_kin_r12.0[c][k];
                }
                kin12_ctx_delta[k] = acc;
            }
            for j in 0..5 {
                let mut w_cf = m.w_cf_base.0[j];
                for c in 0..44 {
                    w_cf[c] += ctx[0] * m.w_cf_ctx[j].0[0][c]
                        + ctx[1] * m.w_cf_ctx[j].0[1][c]
                        + ctx[2] * m.w_cf_ctx[j].0[2][c];
                }
                for sq_i in 0..64 {
                    let dot: f32 = psi.0[sq_i].iter().zip(w_cf.iter()).map(|(a, b)| a * b).sum();
                    cf_fields[j][sq_i] = dot + m.b_cf_orb.0[j][ORBIT[sq_i]];
                }
            }
        }
    }

    let mut policy = [0.0f32; 64];
    let mut q_scalar = [0.0f32; 64];
    for i in 0..64 {
        let row = &psi.0[i];
        policy[i] = row.iter().zip(w_pol_eff.iter()).map(|(a, b)| a * b).sum();
        q_scalar[i] = row.iter().zip(w_brk_eff.iter()).map(|(a, b)| a * b).sum();
    }

    if us != 0 {
        let near_pre = near_u64(emp_mask);
        let front_pre = (b.own & near_pre).count_ones() as i32 - (b.opp & near_pre).count_ones() as i32;
        let st_pre_cnt = st_a.count_ones() as i32;
        let cor_pre = them & MASK_CORNERS;
        let dirs: [(u32, u64, u64); 4] = [
            (1, MASK_NOT_H, MASK_NOT_A),
            (7, MASK_NOT_A, MASK_NOT_H),
            (8, !0u64, !0u64),
            (9, MASK_NOT_H, MASK_NOT_A),
        ];

        let mut m_iter = us;
        while m_iter != 0 {
            let sq = m_iter.trailing_zeros() as usize;
            m_iter &= m_iter - 1;
            let mv = 1u64 << sq;
            let mut flips = 0u64;
            let mut axes_cnt = 0.0f32;
            for &(delta, l_mask, r_mask) in &dirs {
                let mut line_l = ((mv & l_mask) << delta) & b.opp;
                for _ in 0..5 {
                    line_l |= ((line_l & l_mask) << delta) & b.opp;
                }
                let fl_l = if (((line_l & l_mask) << delta) & b.own) != 0 {
                    line_l
                } else {
                    0
                };

                let mut line_r = ((mv & r_mask) >> delta) & b.opp;
                for _ in 0..5 {
                    line_r |= ((line_r & r_mask) >> delta) & b.opp;
                }
                let fl_r = if (((line_r & r_mask) >> delta) & b.own) != 0 {
                    line_r
                } else {
                    0
                };

                let fl_ax = fl_l | fl_r;
                flips |= fl_ax;
                if fl_ax != 0 {
                    axes_cnt += 1.0;
                }
            }

            let mut q_pulled = 0.0f32;
            let mut fl_iter = flips;
            while fl_iter != 0 {
                let fsq = fl_iter.trailing_zeros() as usize;
                q_pulled += q_scalar[fsq];
                fl_iter &= fl_iter - 1;
            }

            let ca = b.opp ^ flips;
            let cb = b.own | mv | flips;
            let emp_post = !(ca | cb);
            let n_post = (Board { own: ca, opp: cb }).moves();
            let cor_post = n_post & MASK_CORNERS;
            let new_c = if (cor_post & !cor_pre) != 0 { 1.0 } else { 0.0 };
            let pers_c = if (cor_post & cor_pre) != 0 { 1.0 } else { 0.0 };
            let wipe = if n_post == 0 { 1.0 } else { 0.0 };
            let log_mob = -((1.0 + n_post.count_ones() as f32).ln()) * 0.25;

            let near_post = near_u64(emp_post);
            let front_post = (cb & near_post).count_ones() as i32 - (ca & near_post).count_ones() as i32;
            let f_delta = -((front_post - front_pre) as f32) * 0.125;

            let mut recap = false;
            for &(delta, l_mask, r_mask) in &dirs {
                let mut run_l = mv;
                for _ in 0..6 {
                    run_l |= ((run_l & l_mask) << delta) & cb;
                }
                let beyond_l = ((run_l & l_mask) << delta) & !cb;

                let mut run_r = mv;
                for _ in 0..6 {
                    run_r |= ((run_r & r_mask) >> delta) & cb;
                }
                let beyond_r = ((run_r & r_mask) >> delta) & !cb;

                if (((beyond_l & ca) != 0) && ((beyond_r & emp_post) != 0))
                    || (((beyond_l & emp_post) != 0) && ((beyond_r & ca) != 0))
                {
                    recap = true;
                    break;
                }
            }

            let st_post = exact_stability_u64(cb, ca, st_a);
            let s_gain = ((st_post.count_ones() as i32 - st_pre_cnt) as f32) * 0.25;

            let kin = [
                (flips.count_ones() as f32) * 0.125,
                axes_cnt * 0.25,
                new_c,
                pers_c,
                wipe,
                log_mob,
                f_delta,
                if recap { 1.0 } else { 0.0 },
                s_gain,
            ];
            let wk = &m.w_kin_orbit.0[ORBIT[sq]];
            let kin_dot: f32 = kin
                .iter()
                .enumerate()
                .map(|(k, &a)| a * (wk[k] + kin_ctx_delta[k]))
                .sum();
            policy[sq] += q_pulled + kin_dot;
            if m.use_crbn_v9 {
                let m_post = (Board { own: cb, opp: ca }).moves();
                let own_l_mob = ((1.0 + m_post.count_ones() as f32).ln()) * 0.25;
                let open_xc_p = near_u64(emp_post & MASK_CORNERS) & !MASK_CORNERS;
                let n_safe = n_post & !open_xc_p;
                let opp_s_mob = -((1.0 + n_safe.count_ones() as f32).ln()) * 0.25;
                let forced_xc = if n_post != 0 && n_safe == 0 { 1.0 } else { 0.0 };
                let wdg_opp_pre = edge_wedge_u64(them, b.own);
                let wdg_post = edge_wedge_u64(n_post, cb);
                let new_wdg = if (wdg_post & !wdg_opp_pre) != 0 { 1.0 } else { 0.0 };
                let pass_only = if n_post == 0 && m_post != 0 { 1.0 } else { 0.0 };
                let term_sc = if n_post == 0 && m_post == 0 {
                    let oc = cb.count_ones() as i32;
                    let ac = ca.count_ones() as i32;
                    let ec = 64 - oc - ac;
                    let fs = if oc > ac {
                        (oc + ec) - ac
                    } else if ac > oc {
                        oc - (ac + ec)
                    } else {
                        0
                    };
                    ((fs as f32) * 0.25).tanh()
                } else {
                    0.0
                };
                let kin12 = [own_l_mob, opp_s_mob, forced_xc, new_wdg, pass_only, term_sc];
                let wk12 = &m.w_kin_r12.0[ORBIT[sq]];
                let kin12_dot: f32 = kin12
                    .iter()
                    .enumerate()
                    .map(|(k, &a)| a * (wk12[k] + kin12_ctx_delta[k]))
                    .sum();
                let mask_sum = |f_idx: usize, mut mask: u64| -> f32 {
                    let mut s_acc = 0.0f32;
                    while mask != 0 {
                        let x = mask.trailing_zeros() as usize;
                        s_acc += cf_fields[f_idx][x];
                        mask &= mask - 1;
                    }
                    0.25 * s_acc
                };
                let mut cf_acc = mask_sum(0, n_post & !them)
                    + mask_sum(1, them & !n_post)
                    + mask_sum(2, m_post & !us)
                    + mask_sum(3, (us & !mv) & !m_post);
                if n_post != 0 {
                    let mut mx = f32::NEG_INFINITY;
                    let mut it = n_post;
                    while it != 0 {
                        let x = it.trailing_zeros() as usize;
                        mx = mx.max(cf_fields[4][x]);
                        it &= it - 1;
                    }
                    let mut se = 0.0f32;
                    let mut it2 = n_post;
                    while it2 != 0 {
                        let x = it2.trailing_zeros() as usize;
                        se += (cf_fields[4][x] - mx).exp();
                        it2 &= it2 - 1;
                    }
                    let cnt = n_post.count_ones() as f32;
                    cf_acc -= mx + (se / cnt).ln();
                }
                policy[sq] += kin12_dot + cf_acc;
            }
        }
        if m.use_crbn_v8 {
            let (q_in_f, q_out_f, _, e_quad_f) = pool_quads_44(&psi);
            let mut pol_quad = [0.0f32; 4];
            for q in 0..4 {
                let mut acc = 0.0f32;
                for c in 0..44 {
                    acc += q_in_f[q][c] * m.w_pol_reg.0[0][c]
                        + q_out_f[q][c] * m.w_pol_reg.0[1][c]
                        + e_quad_f[q][c] * m.w_pol_reg.0[2][c];
                }
                pol_quad[q] = acc;
            }
            let mut m_it2 = us;
            while m_it2 != 0 {
                let sq = m_it2.trailing_zeros() as usize;
                m_it2 &= m_it2 - 1;
                policy[sq] += pol_quad[sq_quad(sq)];
            }
        }
    }

    (policy, value, d_hat)
}
