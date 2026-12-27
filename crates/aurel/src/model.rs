//! RAYQ8v01 / RAYLQ8v1 / CRBNQ8v2. Decode once, then dispatch once per board.
use crate::kernel;
use crate::q8::Model;
use othello::{board::Board, eval::Evaluator};

#[repr(align(64))]
pub struct Mat<const I: usize, const O: usize>(pub [[f32; O]; I]);

#[derive(Clone, Copy)]
pub struct Input<const R: usize> {
    pub odd: [f32; 2],
    pub even: [f32; 4],
    pub write: [[[f32; R]; 2]; 2],
    pub keep: [[[f32; R]; 2]; 2],
}

#[derive(Clone, Copy)]
pub struct CarbonInput<const R: usize> {
    pub odd: [f32; 3],
    pub even: [f32; 6],
    pub write: [[[f32; R]; 2]; 2],
    pub keep: [[[f32; R]; 2]; 2],
}

pub struct Net<const H: usize, const R: usize, const D: usize, const O: usize, const E: usize> {
    pub inputs: [Input<R>; 6],
    pub odd: Mat<O, D>,
    pub even: Mat<E, D>,
    pub phi: Mat<E, D>,
    pub vk: [Mat<H, D>; 2],
    pub mix: Mat<D, D>,
    pub value: [f32; H],
    pub policy: [f32; D],
}

pub struct LoopNet<
    const H: usize,
    const R: usize,
    const D: usize,
    const O: usize,
    const E: usize,
    const U: usize,
    const G: usize,
> {
    pub odd: Mat<2, D>,
    pub even: Mat<4, D>,
    pub phi: Mat<4, D>,
    pub uo: Mat<2, U>,
    pub uo_state: Mat<H, U>,
    pub ue: Mat<4, U>,
    pub ue_state: Mat<H, U>,
    pub gate: Mat<4, G>,
    pub gate_state: Mat<H, G>,
    pub ray_odd: Mat<O, H>,
    pub ray_even: Mat<E, H>,
    pub vk: [Mat<H, D>; 2],
    pub mix: Mat<D, D>,
    pub value: [f32; H],
    pub policy: [f32; D],
}

pub struct CarbonNet {
    pub g1: Mat<64, 64>,
    pub g2: Mat<64, 64>,
    pub odd_in: Mat<11, 44>,
    pub even_in: Mat<16, 44>,
    pub phi_in: Mat<16, 44>,
    pub bound_even: Mat<10, 44>,
    pub bound_phi: Mat<10, 44>,
    pub uo: Mat<3, 16>,
    pub uo_state: Mat<22, 16>,
    pub ue: Mat<6, 16>,
    pub ue_state: Mat<22, 16>,
    pub gate: Mat<6, 32>,
    pub gate_state: Mat<22, 32>,
    pub ray_odd: Mat<56, 22>,
    pub ray_even: Mat<72, 22>,
    pub vk: [Mat<22, 44>; 2],
    pub mix: Mat<44, 44>,
    pub jeffreys: Mat<3, 44>,
    pub value: [f32; 22],
    pub orbit_gain: [f32; 10],
    pub policy: [f32; 44],
    pub w_brk: [f32; 44],
    pub w_kin_orbit: Mat<10, 9>,
    pub w_hot: [f32; 8],
    pub w_ctx_pol: Mat<3, 44>,
    pub w_ctx_brk: Mat<3, 44>,
    pub w_ctx_kin: Mat<6, 9>,
    pub tact_odd: Mat<3, 44>,
    pub tact_even: Mat<3, 44>,
    pub tact_phi: Mat<3, 44>,
    pub uo_1: Mat<3, 16>,
    pub uo_state_1: Mat<22, 16>,
    pub ue_1: Mat<6, 16>,
    pub ue_state_1: Mat<22, 16>,
    pub gate_1: Mat<6, 32>,
    pub gate_state_1: Mat<22, 32>,
    pub ray_odd_1: Mat<56, 22>,
    pub ray_even_1: Mat<72, 22>,
    pub jeffreys_1: Mat<3, 44>,
    pub g_reg: Mat<4, 44>,
    pub w_reg: [Mat<22, 22>; 2],
    pub w_pol_reg: Mat<3, 44>,
    pub w_mom_cold: [f32; 16],
    pub w_kin_r12: Mat<10, 6>,
    pub w_ctx_kin_r12: Mat<6, 6>,
    pub w_cf_base: Mat<5, 44>,
    pub w_cf_ctx: [Mat<3, 44>; 5],
    pub b_cf_orb: Mat<5, 10>,
    pub w_win_orb: Mat<10, 22>,
    pub w_win_oe: [f32; 22],
    pub w_mar_cold: [f32; 22],
    pub w_mar_orb: Mat<10, 22>,
    pub w_mar_oe: [f32; 22],
    pub w_mom_mar: [f32; 16],
    pub w_mar_hot: [f32; 8],
    pub win_prob: bool,
    pub use_vctx: bool,
    pub use_crbn_v8: bool,
    pub use_crbn_v9: bool,
    pub use_crbn_v10: bool,
}

fn build_green(len: f32) -> Mat<64, 64> {
    let denom = 2.0 * len * len;
    let mut g = Mat([[0.; 64]; 64]);
    for s in 0..64 {
        let (rs, cs) = ((s / 8) as i32, (s % 8) as i32);
        let mut sum = 0.0f32;
        for t in 0..64 {
            let (rt, ct) = ((t / 8) as i32, (t % 8) as i32);
            let d2 = ((rs - rt) * (rs - rt) + (cs - ct) * (cs - ct)) as f32;
            let w = (-d2 / denom).exp();
            g.0[s][t] = w;
            sum += w;
        }
        let inv = 1.0 / sum;
        for t in 0..64 {
            g.0[s][t] *= inv;
        }
    }
    g
}

enum Weights {
    Carbon(Box<CarbonNet>),
    LoopSmall(Box<LoopNet<28, 8, 56, 56, 72, 16, 32>>),
    LoopLarge(Box<LoopNet<54, 16, 108, 112, 144, 32, 64>>),
    Small(Box<Net<24, 8, 48, 34, 52>>),
    Large(Box<Net<48, 16, 96, 66, 100>>),
}
pub struct RayEval {
    weights: Weights,
    pub loops: u32,
    pub win_prob: bool,
    pub has_margin: bool,
}

struct Decoder<'a>(&'a [f32]);
impl Decoder<'_> {
    fn tensor<const I: usize, const O: usize>(&mut self) -> Mat<I, O> {
        let (src, rest) = self.0.split_at(I * O);
        self.0 = rest;
        let mut out = Mat([[0.; O]; I]);
        out.0.as_flattened_mut().copy_from_slice(src);
        out
    }
    fn carbon(
        &mut self,
        win_prob: bool,
        use_vctx: bool,
        use_crbn_v8: bool,
        use_crbn_v9: bool,
        use_crbn_v10: bool,
    ) -> Result<Box<CarbonNet>, String> {
        let lengths = self.tensor::<1, 2>().0[0];
        if !(lengths[0] > 0.0 && lengths[1] > 0.0) {
            return Err("nonpositive Green length scale".into());
        }
        Ok(Box::new(CarbonNet {
            g1: build_green(lengths[0]),
            g2: build_green(lengths[1]),
            odd_in: self.tensor(),
            even_in: self.tensor(),
            phi_in: self.tensor(),
            bound_even: self.tensor(),
            bound_phi: self.tensor(),
            uo: self.tensor(),
            uo_state: self.tensor(),
            ue: self.tensor(),
            ue_state: self.tensor(),
            gate: self.tensor(),
            gate_state: self.tensor(),
            ray_odd: self.tensor(),
            ray_even: self.tensor(),
            vk: [self.tensor(), self.tensor()],
            mix: self.block_mix::<44, 22>(),
            jeffreys: self.tensor(),
            value: self.tensor::<1, 22>().0[0],
            orbit_gain: self.tensor::<1, 10>().0[0],
            policy: self.tensor::<1, 44>().0[0],
            w_brk: self.tensor::<1, 44>().0[0],
            w_kin_orbit: self.tensor(),
            w_hot: self.tensor::<1, 8>().0[0],
            w_ctx_pol: if use_vctx { self.tensor() } else { Mat([[0.; 44]; 3]) },
            w_ctx_brk: if use_vctx { self.tensor() } else { Mat([[0.; 44]; 3]) },
            w_ctx_kin: if use_vctx { self.tensor() } else { Mat([[0.; 9]; 6]) },
            tact_odd: if use_crbn_v8 { self.tensor() } else { Mat([[0.; 44]; 3]) },
            tact_even: if use_crbn_v8 { self.tensor() } else { Mat([[0.; 44]; 3]) },
            tact_phi: if use_crbn_v8 { self.tensor() } else { Mat([[0.; 44]; 3]) },
            uo_1: if use_crbn_v8 { self.tensor() } else { Mat([[0.; 16]; 3]) },
            uo_state_1: if use_crbn_v8 { self.tensor() } else { Mat([[0.; 16]; 22]) },
            ue_1: if use_crbn_v8 { self.tensor() } else { Mat([[0.; 16]; 6]) },
            ue_state_1: if use_crbn_v8 { self.tensor() } else { Mat([[0.; 16]; 22]) },
            gate_1: if use_crbn_v8 { self.tensor() } else { Mat([[0.; 32]; 6]) },
            gate_state_1: if use_crbn_v8 { self.tensor() } else { Mat([[0.; 32]; 22]) },
            ray_odd_1: if use_crbn_v8 { self.tensor() } else { Mat([[0.; 22]; 56]) },
            ray_even_1: if use_crbn_v8 { self.tensor() } else { Mat([[0.; 22]; 72]) },
            jeffreys_1: if use_crbn_v8 { self.tensor() } else { Mat([[0.; 44]; 3]) },
            g_reg: if use_crbn_v8 { self.tensor() } else { Mat([[0.; 44]; 4]) },
            w_reg: if use_crbn_v8 {
                [self.tensor(), self.tensor()]
            } else {
                [Mat([[0.; 22]; 22]), Mat([[0.; 22]; 22])]
            },
            w_pol_reg: if use_crbn_v8 { self.tensor() } else { Mat([[0.; 44]; 3]) },
            w_mom_cold: if use_crbn_v9 { self.tensor::<1, 16>().0[0] } else { [0.; 16] },
            w_kin_r12: if use_crbn_v9 { self.tensor() } else { Mat([[0.; 6]; 10]) },
            w_ctx_kin_r12: if use_crbn_v9 { self.tensor() } else { Mat([[0.; 6]; 6]) },
            w_cf_base: if use_crbn_v9 { self.tensor() } else { Mat([[0.; 44]; 5]) },
            w_cf_ctx: if use_crbn_v9 {
                [self.tensor(), self.tensor(), self.tensor(), self.tensor(), self.tensor()]
            } else {
                [const { Mat([[0.; 44]; 3]) }; 5]
            },
            b_cf_orb: if use_crbn_v9 { self.tensor() } else { Mat([[0.; 10]; 5]) },
            w_win_orb: if use_crbn_v10 { self.tensor() } else { Mat([[0.; 22]; 10]) },
            w_win_oe: if use_crbn_v10 { self.tensor::<1, 22>().0[0] } else { [0.; 22] },
            w_mar_cold: if use_crbn_v10 { self.tensor::<1, 22>().0[0] } else { [0.; 22] },
            w_mar_orb: if use_crbn_v10 { self.tensor() } else { Mat([[0.; 22]; 10]) },
            w_mar_oe: if use_crbn_v10 { self.tensor::<1, 22>().0[0] } else { [0.; 22] },
            w_mom_mar: if use_crbn_v10 { self.tensor::<1, 16>().0[0] } else { [0.; 16] },
            w_mar_hot: if use_crbn_v10 { self.tensor::<1, 8>().0[0] } else { [0.; 8] },
            win_prob,
            use_vctx,
            use_crbn_v8,
            use_crbn_v9,
            use_crbn_v10,
        }))
    }
    fn looped<
        const H: usize,
        const R: usize,
        const D: usize,
        const O: usize,
        const E: usize,
        const U: usize,
        const G: usize,
    >(
        &mut self,
    ) -> Box<LoopNet<H, R, D, O, E, U, G>> {
        Box::new(LoopNet {
            odd: self.tensor(),
            even: self.tensor(),
            phi: self.tensor(),
            uo: self.tensor(),
            uo_state: self.tensor(),
            ue: self.tensor(),
            ue_state: self.tensor(),
            gate: self.tensor(),
            gate_state: self.tensor(),
            ray_odd: self.tensor(),
            ray_even: self.tensor(),
            vk: [self.tensor(), self.tensor()],
            mix: self.block_mix::<D, H>(),
            value: self.tensor::<1, H>().0[0],
            policy: self.tensor::<1, D>().0[0],
        })
    }
    fn block_mix<const D: usize, const H: usize>(&mut self) -> Mat<D, D> {
        let blocks = self.tensor::<D, H>();
        let mut mix = Mat([[0.; D]; D]);
        for i in 0..D {
            let start = i / H * H;
            mix.0[i][start..start + H].copy_from_slice(&blocks.0[i]);
        }
        mix
    }
    fn load<
        const H: usize,
        const R: usize,
        const D: usize,
        const O: usize,
        const E: usize,
        const U: usize,
        const G: usize,
    >(
        &mut self,
    ) -> Box<Net<H, R, D, O, E>> {
        let uo = self.tensor::<2, U>();
        let ue = self.tensor::<4, U>();
        let gate = self.tensor::<4, G>();
        let inputs = std::array::from_fn(|i| {
            let (odd, even) = match i {
                0 => ([1., 0.], [0., 0., 0., 1.]),
                1 => ([-1., 0.], [0., 0., 0., 1.]),
                2 => ([0., 0.], [1., 0., 0., 1.]),
                3 => ([0., 1.], [1., 1., 0., 1.]),
                4 => ([0., -1.], [1., 1., 0., 1.]),
                _ => ([0., 0.], [1., 2., 1., 1.]),
            };
            let mut x = Input {
                odd,
                even,
                write: [[[0.; R]; 2]; 2],
                keep: [[[0.; R]; 2]; 2],
            };
            for g in 0..2 {
                for p in 0..2 {
                    for j in 0..R {
                        let idx = g * R + j;
                        let u: f32 = if p == 0 {
                            (0..2).map(|k| odd[k] * uo.0[k][idx]).sum()
                        } else {
                            (0..4).map(|k| even[k] * ue.0[k][idx]).sum()
                        };
                        let logit: f32 = (0..4)
                            .map(|k| even[k] * gate.0[k][(2 * g + p) * R + j])
                            .sum();
                        let s = 1. / (1. + (-logit).exp());
                        x.write[g][p][j] = u * s;
                        x.keep[g][p][j] = 1. - s;
                    }
                }
            }
            x
        });
        let odd = self.tensor();
        let even = self.tensor();
        let phi = self.tensor();
        let raw = self.tensor::<D, D>();
        let vk = std::array::from_fn(|g| Mat(std::array::from_fn(|k| raw.0[g * H + k])));
        let mix = self.block_mix::<D, H>();
        let value = self.tensor::<1, H>().0[0];
        let policy = self.tensor::<1, D>().0[0];
        Box::new(Net {
            inputs,
            odd,
            even,
            phi,
            vk,
            mix,
            value,
            policy,
        })
    }
}
impl RayEval {
    #[allow(dead_code)]
    pub fn decode(bytes: &[u8], override_loops: Option<u32>) -> Result<Self, String> {
        Self::decode_with_margin(bytes, override_loops, true)
    }
    pub fn decode_with_margin(
        bytes: &[u8],
        override_loops: Option<u32>,
        want_margin: bool,
    ) -> Result<Self, String> {
        let model = Model::decode(bytes, override_loops)?;
        let mut d = Decoder(&model.data);
        let weights = match model.h {
            22 => Weights::Carbon(d.carbon(
                model.win_prob,
                model.use_vctx,
                model.use_crbn_v8,
                model.use_crbn_v9,
                model.use_crbn_v10,
            )?),
            28 => Weights::LoopSmall(d.looped()),
            54 => Weights::LoopLarge(d.looped()),
            24 => Weights::Small(d.load::<24, 8, 48, 34, 52, 16, 32>()),
            48 => Weights::Large(d.load::<48, 16, 96, 66, 100, 32, 64>()),
            _ => unreachable!(),
        };
        debug_assert!(d.0.is_empty());
        Ok(Self {
            weights,
            loops: model.loops,
            win_prob: model.win_prob,
            has_margin: model.use_crbn_v10 && want_margin,
        })
    }
    pub fn eval_board(&self, b: Board) -> ([f32; 64], f32) {
        match &self.weights {
            Weights::Carbon(m) => kernel::eval_carbon(m, b, self.loops),
            Weights::LoopSmall(m) => kernel::eval_loop(m, b, self.loops),
            Weights::LoopLarge(m) => kernel::eval_loop(m, b, self.loops),
            Weights::Small(m) => kernel::eval(m, b, self.loops),
            Weights::Large(m) => kernel::eval(m, b, self.loops),
        }
    }
    pub fn eval_board_dual(&self, b: Board) -> ([f32; 64], f32, f32) {
        match &self.weights {
            Weights::Carbon(m) => kernel::eval_carbon_dual(m, b, self.loops),
            Weights::LoopSmall(m) => {
                let (p, v) = kernel::eval_loop(m, b, self.loops);
                (p, v, v)
            }
            Weights::LoopLarge(m) => {
                let (p, v) = kernel::eval_loop(m, b, self.loops);
                (p, v, v)
            }
            Weights::Small(m) => {
                let (p, v) = kernel::eval(m, b, self.loops);
                (p, v, v)
            }
            Weights::Large(m) => {
                let (p, v) = kernel::eval(m, b, self.loops);
                (p, v, v)
            }
        }
    }
}
impl Evaluator for RayEval {
    fn has_margin(&self) -> bool {
        self.has_margin
    }
    fn eval_batch(&self, boards: &[Board], pol: &mut [[f32; 64]], val: &mut [f32]) {
        for ((&b, p), v) in boards.iter().zip(pol).zip(val) {
            (*p, *v) = self.eval_board(b);
        }
    }
    fn eval_batch_dual(
        &self,
        boards: &[Board],
        pol: &mut [[f32; 64]],
        val: &mut [f32],
        mar: &mut [f32],
    ) {
        for (((&b, p), v), m) in boards.iter().zip(pol).zip(val).zip(mar) {
            (*p, *v, *m) = self.eval_board_dual(b);
        }
    }
}
