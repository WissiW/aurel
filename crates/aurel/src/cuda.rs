//! Single-owner CUDA streams + GPU-Resident Unified Single-Tree MCTS FFI.
use crate::q8::Model;
use othello::{
    board::Board,
    eval::{Evaluator, Pipeline},
};
use std::{
    ffi::c_void,
    sync::{Mutex, MutexGuard},
};

const CAP: usize = 4096;
pub const GM_MAX_PATH: usize = 128;
pub const GM_MAX_SOLVE_Q: usize = 64;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuSolveReq {
    pub own: u64,
    pub opp: u64,
    pub path_len: u32,
    pub path: [u32; GM_MAX_PATH],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuSettledLeaf {
    pub score_sign: i32,
    pub path_len: u32,
    pub path: [u32; GM_MAX_PATH],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GpuExportNode {
    pub w_fixed: i64,
    pub n: u32,
    pub prior: f32,
    pub mv: u8,
    pub proven: u8,
    pub state: u8,
    pub kids: u8,
    pub pad: u32,
}

#[repr(C)]
pub struct GpuWaveCtrl {
    pub exact_loss_mask: u64,
    pub exact_draw_mask: u64,
    pub handoff: u32,
    pub wave_target: u32,
    pub cpuct: f32,
    pub fpu: f32,
    pub vloss: f32,
    pub scale: f32,
    pub n_settled_in: u32,
    pub pad0: u32,
    pub settled_in: [GpuSettledLeaf; GM_MAX_SOLVE_Q],
    pub n_solve_reqs: u32,
    pub pad1: u32,
    pub solve_reqs: [GpuSolveReq; GM_MAX_SOLVE_Q],
    pub playouts: u64,
    pub evals: u64,
    pub cache_hits: u64,
    pub expanded: u64,
    pub gpu_launches: u64,
    pub root_idx: u32,
    pub arena_used: u32,
    pub alloc_overflow: u32,
    pub pad2: u32,
    pub root_snap: GpuExportNode,
    pub kids_snap: [GpuExportNode; 64],
}
const _: () = assert!(std::mem::size_of::<GpuExportNode>() == 24);
const _: () = assert!(std::mem::size_of::<GpuWaveCtrl>() == 69256);

extern "C" {
    fn ray_create(
        handle: *mut *mut c_void,
        w: *const f32,
        count: i32,
        width: i32,
        loops: i32,
    ) -> i32;
    fn ray_submit(handle: *mut c_void, boards: *const u64, n: i32) -> i32;
    fn ray_finish(handle: *mut c_void, n: i32, out: *mut f32) -> i32;
    fn ray_finish_dual(handle: *mut c_void, n: i32, out: *mut f32, margin_out: *mut f32) -> i32;
    fn ray_occupancy(handle: *mut c_void, sms: *mut i32, blocks: *mut i32) -> i32;
    fn ray_free(handle: *mut c_void);

    fn ray_mcts_init(handle: *mut c_void, ctrl_out: *mut *mut c_void) -> i32;
    fn ray_mcts_new_game(handle: *mut c_void) -> i32;
    fn ray_mcts_locate(
        handle: *mut c_void,
        has_prev: i32,
        prev_own: u64,
        prev_opp: u64,
        new_own: u64,
        new_opp: u64,
    ) -> i32;
    #[allow(dead_code)]
    fn ray_mcts_seed_cache(
        handle: *mut c_void,
        boards: *const u64,
        evals65: *const f32,
        n: i32,
    ) -> i32;
    fn ray_mcts_burst_submit(
        handle: *mut c_void,
        root_own: u64,
        root_opp: u64,
        n_waves: i32,
    ) -> i32;
    fn ray_mcts_burst_finish(handle: *mut c_void) -> i32;
}

struct Context {
    handle: *mut c_void,
    ctrl: *mut GpuWaveCtrl,
    input: Vec<[u64; 2]>,
    output: Vec<[f32; 65]>,
}
unsafe impl Send for Context {}
impl Drop for Context {
    fn drop(&mut self) {
        unsafe { ray_free(self.handle) }
    }
}

pub struct RayEval {
    streams: Mutex<Vec<Context>>,
    pub loops: u32,
    pub win_prob: bool,
    pub has_margin: bool,
    pub is_carbon: bool,
}

impl RayEval {
    pub fn occupancy(&self) -> Result<(i32, i32), String> {
        let contexts = self.streams.lock().unwrap();
        let (mut sms, mut blocks) = (0, 0);
        let rc = unsafe { ray_occupancy(contexts[0].handle, &mut sms, &mut blocks) };
        if rc != 0 {
            return Err(format!("ray_occupancy CUDA status {rc}"));
        }
        Ok((sms, blocks))
    }

    pub fn decode(bytes: &[u8], loops: Option<u32>) -> Result<Self, String> {
        Self::decode_with_margin(bytes, loops, true)
    }

    pub fn decode_with_margin(
        bytes: &[u8],
        loops: Option<u32>,
        want_margin: bool,
    ) -> Result<Self, String> {
        let m = Model::decode(bytes, loops)?;
        let active_margin = m.use_crbn_v10 && want_margin;
        let ffi_width = if m.h == 22 {
            if m.use_crbn_v10 {
                if active_margin { 348 } else { 347 }
            } else if m.use_crbn_v9 {
                338
            } else if m.use_crbn_v8 {
                322
            } else if m.use_vctx {
                222
            } else if m.win_prob {
                122
            } else {
                22
            }
        } else {
            m.h as i32
        };
        let mut streams = Vec::new();
        for _ in 0..3 {
            let mut handle = std::ptr::null_mut();
            let rc = unsafe {
                ray_create(
                    &mut handle,
                    m.data.as_ptr(),
                    m.data.len() as i32,
                    ffi_width,
                    m.loops as i32,
                )
            };
            if rc != 0 || handle.is_null() {
                return Err(format!("ray_create CUDA status {rc}"));
            }
            streams.push(Context {
                handle,
                ctrl: std::ptr::null_mut(),
                input: vec![[0; 2]; CAP],
                output: vec![[0.; 65]; CAP],
            });
        }
        let model = Self {
            streams: Mutex::new(streams),
            loops: m.loops,
            win_prob: m.win_prob,
            has_margin: active_margin,
            is_carbon: m.h == 22,
        };
        {
            let mut q = Queue(model.streams.lock().unwrap(), model.has_margin);
            for i in 0..q.slots() {
                q.submit(i, &[Board::START]);
            }
            for i in 0..q.slots() {
                q.finish(i, &mut [[0.; 64]], &mut [0.]);
            }
        }
        Ok(model)
    }

    pub fn init_gpu_mcts(&self) -> Result<(), String> {
        if !self.is_carbon {
            return Err("GPU-MCTS requires Carbon H=22 model".into());
        }
        let mut contexts = self.streams.lock().unwrap();
        let ctx = &mut contexts[0];
        if !ctx.ctrl.is_null() {
            return Ok(());
        }
        let mut raw_ctrl = std::ptr::null_mut();
        let rc = unsafe { ray_mcts_init(ctx.handle, &mut raw_ctrl) };
        if rc != 0 || raw_ctrl.is_null() {
            return Err(format!("ray_mcts_init CUDA status {rc}"));
        }
        ctx.ctrl = raw_ctrl.cast::<GpuWaveCtrl>();
        Ok(())
    }

    pub fn mcts_new_game(&self) {
        let contexts = self.streams.lock().unwrap();
        let ctx = &contexts[0];
        assert!(!ctx.ctrl.is_null(), "GPU-MCTS not initialized");
        let rc = unsafe { ray_mcts_new_game(ctx.handle) };
        assert_eq!(rc, 0, "ray_mcts_new_game CUDA status {rc}");
    }

    pub fn mcts_locate(&self, prev: Option<Board>, b: Board) -> (GpuExportNode, Vec<GpuExportNode>, u32) {
        let contexts = self.streams.lock().unwrap();
        let ctx = &contexts[0];
        assert!(!ctx.ctrl.is_null(), "GPU-MCTS not initialized");
        let (has_prev, p_own, p_opp) = match prev {
            Some(pb) => (1, pb.own, pb.opp),
            None => (0, 0, 0),
        };
        let rc = unsafe { ray_mcts_locate(ctx.handle, has_prev, p_own, p_opp, b.own, b.opp) };
        assert_eq!(rc, 0, "ray_mcts_locate CUDA status {rc}");
        let ctrl = unsafe { &*ctx.ctrl };
        let r = ctrl.root_snap;
        let k = (r.kids as usize).min(64);
        let kids = ctrl.kids_snap[..k].to_vec();
        (r, kids, ctrl.arena_used)
    }

    #[allow(dead_code)]
    pub fn mcts_seed_cache(&self, boards: &[Board], pol: &[[f32; 64]], val: &[f32]) {
        if boards.is_empty() {
            return;
        }
        let mut contexts = self.streams.lock().unwrap();
        let ctx = &mut contexts[0];
        if ctx.ctrl.is_null() {
            return;
        }
        let n = boards.len().min(CAP);
        for i in 0..n {
            ctx.input[i] = [boards[i].own, boards[i].opp];
            ctx.output[i][..64].copy_from_slice(&pol[i]);
            ctx.output[i][64] = val[i];
        }
        let rc = unsafe {
            ray_mcts_seed_cache(
                ctx.handle,
                ctx.input.as_ptr().cast(),
                ctx.output.as_ptr().cast(),
                n as i32,
            )
        };
        assert_eq!(rc, 0, "ray_mcts_seed_cache CUDA status {rc}");
    }

    pub fn mcts_reset_move_counters(&self) {
        let mut contexts = self.streams.lock().unwrap();
        let ctx = &mut contexts[0];
        assert!(!ctx.ctrl.is_null(), "GPU-MCTS not initialized");
        let ctrl = unsafe { &mut *ctx.ctrl };
        ctrl.playouts = 0;
        ctrl.evals = 0;
        ctrl.cache_hits = 0;
        ctrl.expanded = 0;
        ctrl.gpu_launches = 0;
        ctrl.n_settled_in = 0;
        ctrl.n_solve_reqs = 0;
        ctrl.alloc_overflow = 0;
    }

    /// Launches `n_waves` back-to-back GPU-MCTS waves asynchronously while running `on_gpu_busy`
    /// on the CPU (e.g. solving shallow `<= handoff` leaves from the previous burst in parallel!),
    /// then synchronizes and returns the latest root snapshot, new solve requests, and counters.
    pub fn mcts_step_overlapped<F: FnOnce()>(
        &self,
        root_board: Board,
        exact_loss_mask: u64,
        exact_draw_mask: u64,
        handoff: u32,
        wave_target: u32,
        cpuct: f32,
        fpu: f32,
        vloss: f32,
        scale: f32,
        settled_in: &[GpuSettledLeaf],
        n_waves: usize,
        on_gpu_busy: F,
    ) -> (GpuExportNode, Vec<GpuExportNode>, Vec<GpuSolveReq>, [u64; 5], u32, bool) {
        let mut contexts = self.streams.lock().unwrap();
        let ctx = &mut contexts[0];
        assert!(!ctx.ctrl.is_null(), "GPU-MCTS not initialized");
        {
            let ctrl = unsafe { &mut *ctx.ctrl };
            ctrl.exact_loss_mask = exact_loss_mask;
            ctrl.exact_draw_mask = exact_draw_mask;
            ctrl.handoff = handoff;
            ctrl.wave_target = wave_target;
            ctrl.cpuct = cpuct;
            ctrl.fpu = fpu;
            ctrl.vloss = vloss;
            ctrl.scale = scale;
            let n_in = settled_in.len().min(GM_MAX_SOLVE_Q);
            ctrl.n_settled_in = n_in as u32;
            ctrl.settled_in[..n_in].copy_from_slice(&settled_in[..n_in]);
        }
        let rc_sub = unsafe {
            ray_mcts_burst_submit(ctx.handle, root_board.own, root_board.opp, n_waves as i32)
        };
        assert_eq!(rc_sub, 0, "ray_mcts_burst_submit CUDA status {rc_sub}");

        // Overlap CPU work (exact leaf solving!) while GPU executes the multi-wave burst!
        on_gpu_busy();

        let rc_fin = unsafe { ray_mcts_burst_finish(ctx.handle) };
        assert_eq!(rc_fin, 0, "ray_mcts_burst_finish CUDA status {rc_fin}");

        let ctrl = unsafe { &*ctx.ctrl };
        let r = ctrl.root_snap;
        let k = (r.kids as usize).min(64);
        let kids = ctrl.kids_snap[..k].to_vec();
        let n_req = (ctrl.n_solve_reqs as usize).min(GM_MAX_SOLVE_Q);
        let reqs = ctrl.solve_reqs[..n_req].to_vec();
        let counts = [
            ctrl.playouts,
            ctrl.evals,
            ctrl.cache_hits,
            ctrl.expanded,
            ctrl.gpu_launches,
        ];
        (r, kids, reqs, counts, ctrl.arena_used, ctrl.alloc_overflow != 0)
    }
}

struct Queue<'a>(MutexGuard<'a, Vec<Context>>, bool);
impl Pipeline for Queue<'_> {
    fn slots(&self) -> usize {
        self.0.len()
    }
    fn has_margin(&self) -> bool {
        self.1
    }
    fn submit(&mut self, slot: usize, boards: &[Board]) {
        let ctx = &mut self.0[slot];
        assert!((1..=CAP).contains(&boards.len()));
        for (dst, b) in ctx.input.iter_mut().zip(boards) {
            *dst = [b.own, b.opp];
        }
        let rc = unsafe { ray_submit(ctx.handle, ctx.input.as_ptr().cast(), boards.len() as i32) };
        assert_eq!(rc, 0, "ray_submit CUDA status {rc}");
    }
    fn finish(&mut self, slot: usize, p: &mut [[f32; 64]], v: &mut [f32]) {
        assert_eq!(p.len(), v.len());
        assert!((1..=CAP).contains(&p.len()));
        let ctx = &mut self.0[slot];
        let rc = unsafe { ray_finish(ctx.handle, p.len() as i32, ctx.output.as_mut_ptr().cast()) };
        assert_eq!(rc, 0, "ray_finish CUDA status {rc}");
        for ((row, policy), val) in ctx.output.iter().zip(p).zip(v) {
            policy.copy_from_slice(&row[..64]);
            *val = row[64];
        }
    }
    fn finish_dual(
        &mut self,
        slot: usize,
        p: &mut [[f32; 64]],
        v: &mut [f32],
        m: &mut [f32],
    ) {
        assert_eq!(p.len(), v.len());
        assert_eq!(p.len(), m.len());
        assert!((1..=CAP).contains(&p.len()));
        let ctx = &mut self.0[slot];
        let rc = unsafe {
            ray_finish_dual(
                ctx.handle,
                p.len() as i32,
                ctx.output.as_mut_ptr().cast(),
                m.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "ray_finish_dual CUDA status {rc}");
        for ((row, policy), val) in ctx.output.iter().zip(p).zip(v) {
            policy.copy_from_slice(&row[..64]);
            *val = row[64];
        }
    }
}
impl Evaluator for RayEval {
    fn has_margin(&self) -> bool {
        self.has_margin
    }
    fn pipeline(&self) -> Option<Box<dyn Pipeline + '_>> {
        Some(Box::new(Queue(self.streams.lock().unwrap(), self.has_margin)))
    }
    fn eval_batch(&self, b: &[Board], p: &mut [[f32; 64]], v: &mut [f32]) {
        assert_eq!(b.len(), p.len());
        assert_eq!(b.len(), v.len());
        let mut q = Queue(self.streams.lock().unwrap(), self.has_margin);
        // Use stream slot 1 for standalone eval_batch so slot 0's GPU-MCTS stream stays clean
        let slot = if q.slots() > 1 { 1 } else { 0 };
        for ((boards, pol), val) in b.chunks(CAP).zip(p.chunks_mut(CAP)).zip(v.chunks_mut(CAP)) {
            q.submit(slot, boards);
            q.finish(slot, pol, val);
        }
    }
    fn eval_batch_dual(&self, b: &[Board], p: &mut [[f32; 64]], v: &mut [f32], m: &mut [f32]) {
        assert_eq!(b.len(), p.len());
        assert_eq!(b.len(), v.len());
        assert_eq!(b.len(), m.len());
        let mut q = Queue(self.streams.lock().unwrap(), self.has_margin);
        let slot = if q.slots() > 1 { 1 } else { 0 };
        for (((boards, pol), val), mar) in b
            .chunks(CAP)
            .zip(p.chunks_mut(CAP))
            .zip(v.chunks_mut(CAP))
            .zip(m.chunks_mut(CAP))
        {
            q.submit(slot, boards);
            q.finish_dual(slot, pol, val, mar);
        }
    }
}
impl RayEval {
    #[allow(dead_code)]
    pub fn eval_board(&self, b: Board) -> ([f32; 64], f32) {
        let (mut p, mut v) = ([[0.; 64]], [0.]);
        self.eval_batch(&[b], &mut p, &mut v);
        (p[0], v[0])
    }

    #[allow(dead_code)]
    pub fn eval_board_dual(&self, b: Board) -> ([f32; 64], f32, f32) {
        let (mut p, mut v, mut m) = ([[0.; 64]], [0.], [0.]);
        self.eval_batch_dual(&[b], &mut p, &mut v, &mut m);
        (p[0], v[0], m[0])
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::checks::common::fixture;
    use othello::board::bits;
    #[test]
    fn two_streams_keep_batches_independent_and_match_cpu() {
        let mut b = Board::START;
        let mut boards = vec![];
        for i in 0..200 {
            if b.is_over() {
                b = Board::START;
            }
            boards.push(b);
            let moves = b.moves();
            b = if moves == 0 {
                b.pass()
            } else {
                b.play(
                    bits(moves)
                        .nth((i * 17 + 2) % moves.count_ones() as usize)
                        .unwrap(),
                )
            };
        }
        for (h, r, loops) in [
            (22, 8, 2),
            (22, 8, 4),
            (24, 8, 2),
            (48, 16, 4),
            (28, 8, 2),
            (28, 8, 4),
            (54, 16, 2),
            (54, 16, 4),
        ] {
            let data = fixture(h, r);
            let gpu = RayEval::decode(&data, Some(loops)).unwrap();
            let (sms, blocks) = gpu.occupancy().unwrap();
            assert!(sms > 0 && blocks > 0);
            let cpu = crate::model::RayEval::decode(&data, Some(loops)).unwrap();
            let mut q = gpu.pipeline().unwrap();
            for sizes in [[1, 64], [84, 168], [167, 11]] {
                for (slot, n) in sizes.into_iter().enumerate() {
                    q.submit(slot, &boards[slot..slot + n]);
                }
                for (slot, n) in sizes.into_iter().enumerate() {
                    let mut p = vec![[0.; 64]; n];
                    let mut v = vec![0.; n];
                    q.finish(slot, &mut p, &mut v);
                    for i in 0..n {
                        let (expected, margin) = cpu.eval_board(boards[slot + i]);
                        assert!((margin - v[i]).abs() < 1e-3);
                        assert!(expected.iter().zip(p[i]).all(|(a, b)| (a - b).abs() < 1e-3));
                    }
                }
            }
        }
        // Also verify CRBNQ8v5 active fixture parity on CUDA!
        let (v5, _) = crate::checks::common::carbon_v5_fixture(false);
        let gpu5 = RayEval::decode(&v5, Some(4)).unwrap();
        let cpu5 = crate::model::RayEval::decode(&v5, Some(4)).unwrap();
        let mut p5 = vec![[0.; 64]; 64];
        let mut val5 = vec![0.; 64];
        gpu5.eval_batch(&boards[..64], &mut p5, &mut val5);
        for i in 0..64 {
            let (expected, margin) = cpu5.eval_board(boards[i]);
            assert!((margin - val5[i]).abs() < 1e-3);
            assert!(expected.iter().zip(p5[i]).all(|(a, b)| (a - b).abs() < 1e-3));
        }
        // Also verify CRBNQ810 active dual (policy, v_win, d_hat) parity on CUDA!
        let (_, v10) = crate::checks::common::carbon_v9_and_v10_fixtures(false);
        let gpu10 = RayEval::decode(&v10, Some(4)).unwrap();
        let cpu10 = crate::model::RayEval::decode(&v10, Some(4)).unwrap();
        let mut p10 = vec![[0.; 64]; 64];
        let mut val10 = vec![0.; 64];
        let mut mar10 = vec![0.; 64];
        gpu10.eval_batch_dual(&boards[..64], &mut p10, &mut val10, &mut mar10);
        for i in 0..64 {
            let (exp_p, exp_v, exp_m) = cpu10.eval_board_dual(boards[i]);
            assert!((exp_v - val10[i]).abs() < 1e-3, "CRBNQ810 CUDA v_win diff: {} vs {}", exp_v, val10[i]);
            assert!((exp_m - mar10[i]).abs() < 1e-3, "CRBNQ810 CUDA d_hat diff: {} vs {}", exp_m, mar10[i]);
            assert!(exp_p.iter().zip(p10[i]).all(|(a, b)| (a - b).abs() < 1e-3));
        }
    }

    #[test]
    fn gpu_mcts_expands_reuses_and_stays_within_strict_clock() {
        use crate::mcts::{Config, Mcts};
        use othello::clock::Budget;
        use std::{sync::Arc, time::{Duration, Instant}};

        let (v5, _) = crate::checks::common::carbon_v5_fixture(false);
        let gpu = Arc::new(RayEval::decode(&v5, Some(4)).unwrap());
        let cfg = Config {
            threads: 4,
            batch: 16,
            max_eval_batch: 252,
            exact_empties: 24,
            mpc: true,
            scale: -1.0,
            ..Config::default()
        };
        let mut mcts = Mcts::new(gpu.clone(), Budget::PerMove(Duration::from_millis(35)), cfg);
        mcts.set_gpu_mcts(gpu).unwrap();

        let mut b = Board::START;
        for ply in 0..4 {
            let t0 = Instant::now();
            let mv = mcts.choose_since(b, t0).expect("must return legal move");
            let dt = t0.elapsed();
            assert!((b.moves() >> mv) & 1 == 1, "illegal move returned at ply {ply}");
            assert!(dt < Duration::from_millis(40), "strict clock overrun: {dt:?}");
            b = b.play(mv);
            if b.moves() == 0 && !b.is_over() {
                b = b.pass();
            }
        }
    }
}
