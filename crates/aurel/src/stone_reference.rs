use othello::board::{bits, Board};
use othello::eval::Evaluator;
const A: u64 = 0x0101010101010101;
const H: u64 = A << 7;
const ROW: u64 = 0xff000000000000ff;
const RIM: u64 = ROW | A | H;
const COR: u64 = ROW & (A | H);
fn horiz(b: u64) -> u64 {
    (b & !H) << 1 | (b & !A) >> 1
}
fn vert(b: u64) -> u64 {
    b << 8 | b >> 8
}
fn around(b: u64) -> u64 {
    horiz(b) | vert(b | horiz(b))
}
fn anchored(b: u64) -> u64 {
    let mut x = b & COR;
    if x != 0 {
        for _ in 0..6 {
            x |= b & ((horiz(x) & ROW) | (vert(x) & (A | H)));
        }
    }
    x
}
type Matrix = [[f32; 64]; 64];
// Two kernels per experiment. Form the inverse only at startup by elimination.
fn kernels(screen: bool) -> [Matrix; 2] {
    std::array::from_fn(|k| {
        let mut m = [[0f64; 64]; 64];
        let mut g = m;
        for i in 0..64 {
            let x = 1u64 << i;
            let orth = horiz(x) | vert(x);
            for j in bits(if screen || k == 0 {
                orth
            } else {
                vert(horiz(x))
            }) {
                m[i][j as usize] = if screen { -1. } else { 1. };
            }
            if screen {
                m[i][i] = 0.4 + if k == 0 { orth.count_ones() as f64 } else { 4. };
                g[i][i] = 1.;
            }
        }
        if !screen {
            return m.map(|row| row.map(|a| a as f32));
        }
        let g = invert(m, g);
        g.map(|row| row.map(|a| a as f32))
    })
}
fn pair(b: Board, screen: bool) -> [f32; 8] {
    use std::sync::OnceLock;
    static GREEN: OnceLock<[Matrix; 2]> = OnceLock::new();
    static STAR: OnceLock<[Matrix; 2]> = OnceLock::new();
    let kk = if screen { &GREEN } else { &STAR }.get_or_init(|| kernels(screen));
    let mut result = [0.; 8];
    let e = b.empties();
    let m = b.moves();
    let n = b.pass().moves();
    for (k, g) in kk.iter().enumerate() {
        let mut h = [0.; 64];
        for i in bits(!e) {
            let s = if (b.own >> i) & 1 != 0 { 1. } else { -1. };
            for (v, w) in h.iter_mut().zip(&g[i as usize]) {
                *v += s * w;
            }
        }
        for (j, mask) in [!e, e, COR & e, m | n].iter().enumerate() {
            result[4 * k + j] = bits(*mask).map(|i| h[i as usize]).sum();
        }
    }
    result
}
fn count(b: u64) -> f32 {
    b.count_ones() as f32
}
fn diff(a: u64, b: u64) -> f32 {
    count(a) - count(b)
}
pub fn features(b: Board, kind: usize) -> [f32; 16] {
    let (x, y, e) = (b.own, b.opp, b.empties());
    let (m, n) = (b.moves(), b.pass().moves());
    let d = diff(x, y);
    let p = 8. / (8. + count(e));
    let a = diff(m, n);
    let t = if e.count_ones() % 2 == 1 { 1. } else { -1. };
    let z = |mask| diff(x & mask, y & mask);
    let mut f = [0.; 16];
    f[..8].copy_from_slice(&[
        1.,
        t * p,
        d,
        d * p * p,
        a,
        a * p,
        z(COR),
        diff(m & COR, n & COR),
    ]);
    match kind {
        0 => {}
        1 | 2 => f[8..].copy_from_slice(&pair(b, kind == 2)),
        3 => {
            let c = COR & e;
            let s = diff(anchored(x), anchored(y));
            f[8..].copy_from_slice(&[
                (count(m) + 1.).ln() - (count(n) + 1.).ln(),
                diff(e & around(y), e & around(x)),
                z(around(e)),
                z(RIM),
                s,
                z(vert(horiz(c))),
                z(vert(c) | horiz(c)),
                diff(m & RIM, n & RIM),
            ]);
        }
        _ => panic!("unknown model"),
    }
    f
}
pub struct Stone {
    pub kind: usize,
    pub w: [f32; 16],
}
impl Stone {
    pub fn value(&self, b: Board) -> f32 {
        if b.moves() == 0 {
            return if b.pass().moves() == 0 {
                b.final_score() as f32
            } else {
                -self.value(b.pass())
            };
        }
        let pin = self.kind == 4;
        if pin && b.moves().is_power_of_two() {
            return -self.value(b.play(b.moves().trailing_zeros()));
        }
        let x = features(b, self.kind.min(3));
        let v = x.iter().zip(self.w).map(|(a, b)| a * b).sum::<f32>();
        // Fix the terminal boundary: approach material in the last board-width of moves.
        let q = if pin {
            (1. - count(b.empties()) / 8.).max(0.)
        } else {
            0.
        };
        (v + q * (x[2] - v)).clamp(-64., 64.)
    }
}
impl Evaluator for Stone {
    fn eval_batch(&self, bs: &[Board], ps: &mut [[f32; 64]], vs: &mut [f32]) {
        for ((b, p), v) in bs.iter().zip(ps).zip(vs) {
            *v = self.value(*b);
            p.fill(0.);
            for i in bits(b.moves()) {
                p[i as usize] = -self.value(b.play(i)) / 4.;
            }
        }
    }
}
type Wide = [[f64; 64]; 64];
fn invert(mut m: Wide, mut g: Wide) -> Wide {
    for i in 0..64 {
        let p = m[i][i];
        for j in 0..64 {
            m[i][j] /= p;
            g[i][j] /= p;
        }
        for j in 0..64 {
            if i != j {
                let c = m[j][i];
                for t in 0..64 {
                    m[j][t] -= c * m[i][t];
                    g[j][t] -= c * g[i][t];
                }
            }
        }
    }
    g
}

pub fn symmetry(b: Board, g: u32) -> Board {
    let map = |mask| {
        bits(mask).fold(0u64, |v, i| {
            let (mut r, mut c) = (i / 8, i % 8);
            if g >= 4 {
                c = 7 - c;
            }
            for _ in 0..g % 4 {
                (r, c) = (c, 7 - r);
            }
            v | (1 << (8 * r + c))
        })
    };
    Board {
        own: map(b.own),
        opp: map(b.opp),
    }
}

pub struct GptV1;
pub struct LogMob;

trait Analytical {
    fn interior(&self, b: Board) -> f32;
    fn value(&self, b: Board) -> f32 {
        if b.moves() != 0 {
            self.interior(b)
        } else if b.pass().moves() != 0 {
            -self.interior(b.pass())
        } else {
            b.final_score() as f32
        }
    }
}
impl Analytical for GptV1 {
    fn interior(&self, b: Board) -> f32 {
        static GREEN: std::sync::OnceLock<Wide> = std::sync::OnceLock::new();
        let g = GREEN.get_or_init(|| {
            let mut m = [[0.; 64]; 64];
            let mut id = m;
            for i in 0..64 {
                m[i][i] = 8.;
                id[i][i] = 1.;
                for j in bits(around(1 << i)) {
                    m[i][j as usize] = -1.;
                }
            }
            invert(m, id)
        });
        let mut ge = [0.; 64];
        let mut gc = [0.; 64];
        let accumulate = |mask, field: &mut [f64; 64], sign| {
            for i in bits(mask) {
                for (v, w) in field.iter_mut().zip(&g[i as usize]) {
                    *v += sign * w;
                }
            }
        };
        accumulate(b.empties(), &mut ge, 1.0);
        accumulate(b.own, &mut gc, 1.0);
        accumulate(b.opp, &mut gc, -1.0);
        bits(!b.empties())
            .map(|i| {
                let (x, y) = (ge[i as usize], gc[i as usize]);
                let c = if b.own & (1 << i) != 0 { 1. } else { -1. };
                -c * x / (x * x + y * y + 1e-12).sqrt()
            })
            .sum::<f64>() as f32
    }
}
impl Analytical for LogMob {
    fn interior(&self, b: Board) -> f32 {
        (count(b.moves()) + 1.).ln() - (count(b.pass().moves()) + 1.).ln()
    }
}
macro_rules! evaluator {
    ($t:ty) => {
        impl Evaluator for $t {
            fn eval_batch(&self, bs: &[Board], ps: &mut [[f32; 64]], vs: &mut [f32]) {
                for ((&b, p), v) in bs.iter().zip(ps).zip(vs) {
                    *v = self.value(b);
                    p.fill(0.);
                    for i in bits(b.moves()) {
                        p[i as usize] = -self.value(b.play(i)) / 4.;
                    }
                }
            }
        }
    };
}
evaluator!(GptV1);
evaluator!(LogMob);
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zero_parameter_symmetries_and_boundaries() {
        for net in [&GptV1 as &dyn Evaluator, &LogMob] {
            let value = |b| {
                let mut v = [0.];
                net.eval_batch(&[b], &mut [[0.; 64]], &mut v);
                v[0]
            };
            for b in [
                Board::START.play(19).play(18).play(17),
                Board { own: 1, opp: 2 },
            ] {
                assert_eq!(value(b), -value(b.pass()));
                for g in 0..8 {
                    assert!((value(b) - value(symmetry(b, g))).abs() < 1e-5);
                }
            }
            for b in [
                Board { own: 1, opp: 0 },
                Board { own: 0, opp: 3 },
                Board {
                    own: 1,
                    opp: 1 << 63,
                },
            ] {
                assert_eq!(value(b), b.final_score() as f32);
            }
        }
    }
    #[test]
    fn resolves_forced_line() {
        let net = Stone {
            kind: 4,
            w: [0.; 16],
        };
        let b = Board { own: !3, opp: 2 };
        assert_eq!(net.value(b), 64.);
        assert_eq!(net.value(b.pass()), -64.);
    }
    #[test]
    fn reflection_and_terminal() {
        for kind in 0..4 {
            let f = Stone { kind, w: [1.; 16] };
            let b = Board {
                own: 0x118600241,
                opp: 0xaa020010,
            };
            let c = Board {
                own: b.own.swap_bytes(),
                opp: b.opp.swap_bytes(),
            };
            for (x, y) in features(b, kind).iter().zip(features(c, kind)) {
                assert!((x - y).abs() < 1e-4);
            }
            assert_eq!(f.value(Board { own: 1, opp: 0 }), 64.0);
            assert_eq!(
                f.value(Board { own: 2, opp: 1 }),
                -f.value(Board { own: 1, opp: 2 })
            );
        }
    }
    #[test]
    fn anchored_flux_stops_at_a_gap() {
        assert_eq!(anchored(0b10111), 7);
        assert_eq!(anchored(0x10101), 0x10101);
        assert_eq!(anchored(0x0202), 0);
    }
}
