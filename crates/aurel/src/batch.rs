//! Coalesce concurrent tree-worker requests, never waiting to fill a batch.
//! One stream dispatcher owns all pending replies. A stalled frontier (even a
//! single board) is submitted immediately, and retirement is FIFO.
use crate::RayEval;
use othello::{board::Board, eval::Evaluator};
use std::{
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
        mpsc::{self, Receiver, Sender},
        Arc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WaveMode {
    #[default]
    Default,
    /// Snap multi-request coalescing to `<= 168` (legacy 2-block Blackwell wave).
    Snap168,
    /// Snap multi-request coalescing to the runtime-measured `sms * active_blocks` GPU wave width `W`
    /// (`168` at 2 blocks/SM, `252` at 3 blocks/SM, `336` at 4 blocks/SM), dispatching any oversized
    /// initial request (`> W`, `<= cap`) immediately alone without coalescing.
    SnapWave,
    /// Coalesce up to `W` (`35 us`), and if Wave 2 is entered (`> W`), coalesce up to `+35 us` toward `2*W`.
    Piggy336,
}

impl WaveMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "default" => Ok(Self::Default),
            "snap168" => Ok(Self::Snap168),
            "snapwave" | "auto" => Ok(Self::SnapWave),
            "piggy336" => Ok(Self::Piggy336),
            _ => Err(format!("expected --wave-mode default|snap168|snapwave|piggy336, got {s}")),
        }
    }
}

type Rows = Vec<([f32; 64], f32, f32)>;
struct Request {
    boards: Vec<Board>,
    reply: Sender<Rows>,
}
pub struct Batcher {
    tx: Option<Sender<Request>>,
    worker: Option<JoinHandle<(u64, u64)>>,
    launches_live: Arc<AtomicU64>,
    dedup_saved_live: Arc<AtomicU64>,
    wave_dups_observed_live: Arc<AtomicU64>,
    cap: usize,
    has_margin: bool,
}
impl Batcher {
    pub fn new(model: RayEval, cap: usize) -> Self {
        Self::new_full(model, cap, WaveMode::Default, 168, false, None)
    }

    #[allow(dead_code)]
    pub fn new_with_mode(model: RayEval, cap: usize, mode: WaveMode) -> Self {
        Self::new_full(model, cap, mode, 168, false, None)
    }

    #[allow(dead_code)]
    pub fn new_with_wave(model: RayEval, cap: usize, mode: WaveMode, wave_width: usize) -> Self {
        Self::new_full(model, cap, mode, wave_width, false, None)
    }

    #[allow(dead_code)]
    pub fn new_with_wave_and_dedup(
        model: RayEval,
        cap: usize,
        mode: WaveMode,
        wave_width: usize,
        dedup: bool,
    ) -> Self {
        Self::new_full(model, cap, mode, wave_width, dedup, None)
    }

    #[allow(dead_code)]
    pub fn new_with_mode_and_probe(
        model: RayEval,
        cap: usize,
        mode: WaveMode,
        max_batch_probe: Option<Arc<AtomicUsize>>,
    ) -> Self {
        Self::new_full(model, cap, mode, 168, false, max_batch_probe)
    }

    #[allow(dead_code)]
    pub fn new_with_wave_and_probe(
        model: RayEval,
        cap: usize,
        mode: WaveMode,
        wave_width: usize,
        max_batch_probe: Option<Arc<AtomicUsize>>,
    ) -> Self {
        Self::new_full(model, cap, mode, wave_width, false, max_batch_probe)
    }

    pub fn new_full(
        model: RayEval,
        cap: usize,
        mode: WaveMode,
        wave_width: usize,
        dedup: bool,
        max_batch_probe: Option<Arc<AtomicUsize>>,
    ) -> Self {
        let has_margin = model.has_margin();
        let w = wave_width.max(1);
        let (tx, rx) = mpsc::channel();
        let launches_live = Arc::new(AtomicU64::new(0));
        let dedup_saved_live = Arc::new(AtomicU64::new(0));
        let wave_dups_observed_live = Arc::new(AtomicU64::new(0));
        let counter = launches_live.clone();
        let saved_c = dedup_saved_live.clone();
        let obs_c = wave_dups_observed_live.clone();
        let worker = thread::spawn(move || {
            dispatch(model, rx, cap, mode, w, dedup, counter, saved_c, obs_c, max_batch_probe)
        });
        Self {
            tx: Some(tx),
            worker: Some(worker),
            launches_live,
            dedup_saved_live,
            wave_dups_observed_live,
            cap,
            has_margin,
        }
    }

    pub fn launch_counter(&self) -> Arc<AtomicU64> {
        self.launches_live.clone()
    }

    #[allow(dead_code)]
    pub fn dedup_saved_counter(&self) -> Arc<AtomicU64> {
        self.dedup_saved_live.clone()
    }

    #[allow(dead_code)]
    pub fn wave_dups_counter(&self) -> Arc<AtomicU64> {
        self.wave_dups_observed_live.clone()
    }

    #[allow(dead_code)]
    pub fn dedup_saved(&self) -> u64 {
        self.dedup_saved_live.load(Relaxed)
    }

    // One writer counts actual launches, not individual tree requests.
    #[allow(dead_code)]
    pub fn finish(mut self) -> (u64, u64) {
        self.close().unwrap()
    }

    fn close(&mut self) -> Option<(u64, u64)> {
        drop(self.tx.take());
        self.worker
            .take()
            .map(|w| w.join().expect("evaluation thread failed"))
    }
}
impl Drop for Batcher {
    fn drop(&mut self) {
        self.close();
    }
}
impl Evaluator for Batcher {
    fn has_margin(&self) -> bool {
        self.has_margin
    }
    fn eval_batch(&self, b: &[Board], p: &mut [[f32; 64]], v: &mut [f32]) {
        assert_eq!(b.len(), p.len());
        assert_eq!(b.len(), v.len());
        if b.is_empty() {
            return;
        }
        assert!(b.len() <= self.cap);
        let (reply, rx) = mpsc::channel();
        self.tx
            .as_ref()
            .unwrap()
            .send(Request {
                boards: b.to_vec(),
                reply,
            })
            .unwrap();
        let rows = rx.recv().expect("evaluation dispatcher stopped");
        assert_eq!(rows.len(), b.len());
        for ((policy, value), (rp, rv, _)) in p.iter_mut().zip(v).zip(rows) {
            (*policy, *value) = (rp, rv);
        }
    }
    fn eval_batch_dual(&self, b: &[Board], p: &mut [[f32; 64]], v: &mut [f32], m: &mut [f32]) {
        assert_eq!(b.len(), p.len());
        assert_eq!(b.len(), v.len());
        assert_eq!(b.len(), m.len());
        if b.is_empty() {
            return;
        }
        assert!(b.len() <= self.cap);
        let (reply, rx) = mpsc::channel();
        self.tx
            .as_ref()
            .unwrap()
            .send(Request {
                boards: b.to_vec(),
                reply,
            })
            .unwrap();
        let rows = rx.recv().expect("evaluation dispatcher stopped");
        assert_eq!(rows.len(), b.len());
        for (((policy, value), margin), (rp, rv, rm)) in p.iter_mut().zip(v).zip(m).zip(rows) {
            (*policy, *value, *margin) = (rp, rv, rm);
        }
    }
}

#[derive(Clone, Copy, Default)]
struct DedupSlot {
    own: u64,
    opp: u64,
    idx: u32,
    epoch: u32,
}

struct WaveDedup {
    mask: usize,
    epoch: u32,
    slots: Box<[DedupSlot]>,
}

impl WaveDedup {
    fn new(cap: usize) -> Self {
        let len = (cap.next_power_of_two() * 4).max(256);
        Self {
            mask: len - 1,
            epoch: 0,
            slots: vec![DedupSlot::default(); len].into_boxed_slice(),
        }
    }

    fn begin_wave(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.slots.fill(DedupSlot::default());
            self.epoch = 1;
        }
    }

    #[inline(always)]
    fn hash_board(b: Board) -> usize {
        let h = b
            .own
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ b.opp.wrapping_mul(0xbf58_476d_1ce4_e5b9).rotate_left(31);
        let h = (h ^ (h >> 30)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (h ^ (h >> 31)) as usize
    }

    /// Looks up `b`; if absent, inserts `next_idx` and returns `(next_idx, true, slot_pos)`.
    /// If present in the current wave, returns `(existing_idx, false, slot_pos)`.
    #[inline(always)]
    fn insert_or_get(&mut self, b: Board, next_idx: usize) -> (usize, bool, usize) {
        let ep = self.epoch;
        let mut pos = Self::hash_board(b) & self.mask;
        loop {
            let s = &mut self.slots[pos];
            if s.epoch != ep {
                *s = DedupSlot {
                    own: b.own,
                    opp: b.opp,
                    idx: next_idx as u32,
                    epoch: ep,
                };
                return (next_idx, true, pos);
            }
            if s.own == b.own && s.opp == b.opp {
                return (s.idx as usize, false, pos);
            }
            pos = (pos + 1) & self.mask;
        }
    }
}

fn dispatch(
    model: RayEval,
    rx: Receiver<Request>,
    cap: usize,
    mode: WaveMode,
    wave_width: usize,
    dedup: bool,
    launches_live: Arc<AtomicU64>,
    dedup_saved_live: Arc<AtomicU64>,
    wave_dups_observed_live: Arc<AtomicU64>,
    max_batch_probe: Option<Arc<AtomicUsize>>,
) -> (u64, u64) {
    let has_margin = model.has_margin();
    let (mut evals, mut launches) = (0, 0);
    let mut pipeline = model.pipeline();
    let slots = pipeline.as_ref().map_or(1, |q| q.slots());
    let mut ring: Vec<Vec<Request>> = (0..slots).map(|_| Vec::new()).collect();
    let mut slot_unique_len: Vec<usize> = vec![0; slots];
    let mut slot_scatter: Vec<Vec<usize>> = (0..slots).map(|_| Vec::with_capacity(cap * 2)).collect();
    let mut dedup_tbl = WaveDedup::new(cap);
    let mut rollback_pos: Vec<usize> = Vec::with_capacity(cap);
    let (mut head, mut live) = (0, 0);
    let mut carry: Option<Request> = None;
    let mut input = Vec::with_capacity(cap);
    let (mut p, mut v, mut m) = (vec![[0.; 64]; cap], vec![0.; cap], vec![0.; cap]);
    loop {
        if live < slots {
            let first = carry.take().or_else(|| {
                if live == 0 {
                    rx.recv().ok()
                } else {
                    rx.try_recv().ok()
                }
            });
            if let Some(req) = first {
                let slot = (head + live) % slots;
                input.clear();
                slot_scatter[slot].clear();
                dedup_tbl.begin_wave();
                let mut wave_saved = 0u64;
                let mut wave_obs_dups = 0u64;
                if dedup {
                    for &b in &req.boards {
                        let (idx, is_new, _) = dedup_tbl.insert_or_get(b, input.len());
                        if is_new {
                            input.push(b);
                        } else {
                            wave_saved += 1;
                            wave_obs_dups += 1;
                        }
                        slot_scatter[slot].push(idx);
                    }
                } else {
                    for (k, &b) in req.boards.iter().enumerate() {
                        let (_, is_new, _) = dedup_tbl.insert_or_get(b, k);
                        if !is_new {
                            wave_obs_dups += 1;
                        }
                    }
                    input.extend_from_slice(&req.boards);
                }
                ring[slot].push(req);

                let snap_w = match mode {
                    WaveMode::Snap168 => Some(168usize),
                    WaveMode::SnapWave => Some(wave_width),
                    _ => None,
                };
                let eff_wave = snap_w.unwrap_or(wave_width);
                let target_cap = match snap_w {
                    Some(w) if cap >= w => {
                        if input.len() <= w {
                            w
                        } else {
                            // Oversized initial request (> W, <= cap): dispatch immediately alone!
                            input.len()
                        }
                    }
                    _ => cap,
                };
                let wave_min = target_cap.min(eff_wave);
                let mut coalesce_end =
                    (cap >= eff_wave && input.len() < target_cap).then(|| Instant::now() + Duration::from_micros(35));
                let mut extended_wave2 = false;

                while input.len() < target_cap {
                    match rx.try_recv() {
                        Ok(req) => {
                            if dedup {
                                let prev_in = input.len();
                                let prev_sc = slot_scatter[slot].len();
                                rollback_pos.clear();
                                let mut overflow = false;
                                let mut req_saved = 0u64;
                                for &b in &req.boards {
                                    let (idx, is_new, spos) = dedup_tbl.insert_or_get(b, input.len());
                                    if is_new {
                                        if input.len() >= target_cap {
                                            dedup_tbl.slots[spos].epoch = 0;
                                            overflow = true;
                                            break;
                                        }
                                        rollback_pos.push(spos);
                                        input.push(b);
                                    } else {
                                        req_saved += 1;
                                    }
                                    slot_scatter[slot].push(idx);
                                }
                                if overflow {
                                    for &spos in &rollback_pos {
                                        dedup_tbl.slots[spos].epoch = 0;
                                    }
                                    input.truncate(prev_in);
                                    slot_scatter[slot].truncate(prev_sc);
                                    carry = Some(req);
                                    break;
                                }
                                wave_saved += req_saved;
                                wave_obs_dups += req_saved;
                            } else {
                                if input.len() + req.boards.len() > target_cap {
                                    carry = Some(req);
                                    break;
                                }
                                let base_k = input.len();
                                for (k, &b) in req.boards.iter().enumerate() {
                                    let (_, is_new, _) = dedup_tbl.insert_or_get(b, base_k + k);
                                    if !is_new {
                                        wave_obs_dups += 1;
                                    }
                                }
                                input.extend_from_slice(&req.boards);
                            }
                            ring[slot].push(req);
                            if mode == WaveMode::Piggy336
                                && cap >= 2 * eff_wave
                                && input.len() > eff_wave
                                && !extended_wave2
                            {
                                extended_wave2 = true;
                                coalesce_end = Some(Instant::now() + Duration::from_micros(35));
                            }
                        }
                        Err(_) => {
                            let want_min = if mode == WaveMode::Piggy336 && extended_wave2 {
                                target_cap.min(2 * eff_wave)
                            } else {
                                wave_min
                            };
                            if input.len() < want_min
                                && coalesce_end.is_some_and(|dl| Instant::now() < dl)
                            {
                                std::hint::spin_loop();
                                continue;
                            }
                            break;
                        }
                    }
                }
                if wave_saved > 0 {
                    dedup_saved_live.fetch_add(wave_saved, Relaxed);
                }
                if wave_obs_dups > 0 {
                    wave_dups_observed_live.fetch_add(wave_obs_dups, Relaxed);
                }
                slot_unique_len[slot] = input.len();
                if let Some(pr) = &max_batch_probe {
                    pr.fetch_max(input.len(), Relaxed);
                }
                if let Some(q) = pipeline.as_mut() {
                    q.submit(slot, &input);
                } else {
                    let n = input.len();
                    if has_margin {
                        model.eval_batch_dual(&input, &mut p[..n], &mut v[..n], &mut m[..n]);
                    } else {
                        model.eval_batch(&input, &mut p[..n], &mut v[..n]);
                        m[..n].copy_from_slice(&v[..n]);
                    }
                }
                evals += input.len() as u64;
                launches += 1;
                launches_live.fetch_add(1, Relaxed);
                live += 1;
                continue;
            }
        }
        if live == 0 {
            break;
        }
        let jobs = &mut ring[head];
        let n = slot_unique_len[head];
        if let Some(q) = pipeline.as_mut() {
            if has_margin {
                q.finish_dual(head, &mut p[..n], &mut v[..n], &mut m[..n]);
            } else {
                q.finish(head, &mut p[..n], &mut v[..n]);
                m[..n].copy_from_slice(&v[..n]);
            }
        }
        let mut offset = 0;
        if dedup {
            let sc = &slot_scatter[head];
            for job in jobs.drain(..) {
                let end = offset + job.boards.len();
                let rows = sc[offset..end]
                    .iter()
                    .map(|&u| (p[u], v[u], m[u]))
                    .collect();
                let _ = job.reply.send(rows);
                offset = end;
            }
        } else {
            for job in jobs.drain(..) {
                let end = offset + job.boards.len();
                let rows = (offset..end).map(|i| (p[i], v[i], m[i])).collect();
                let _ = job.reply.send(rows);
                offset = end;
            }
        }
        live -= 1;
        head = (head + 1) % slots;
    }
    (evals, launches)
}
#[cfg(all(test, not(feature = "cuda")))]
mod tests {
    use super::*;
    use crate::model::RayEval;
    use othello::board::bits;
    #[test]
    fn concurrent_calls_keep_order_and_partial_batches() {
        let bytes = crate::checks::common::fixture(24, 8);
        let cpu = RayEval::decode(&bytes, Some(2)).unwrap();
        let eval = Batcher::new(RayEval::decode(&bytes, Some(2)).unwrap(), 7);
        std::thread::scope(|scope| {
            for i in 0..16 {
                let model = &cpu;
                let q = &eval;
                scope.spawn(move || {
                    let mut b = Board::START;
                    let mut boards = vec![];
                    for j in 0..(1 + i % 7) {
                        b = b.play(
                            bits(b.moves())
                                .nth((i + j) % b.moves().count_ones() as usize)
                                .unwrap(),
                        );
                        boards.push(b);
                    }
                    let mut p = vec![[0.; 64]; boards.len()];
                    let mut v = vec![0.; boards.len()];
                    q.eval_batch(&boards, &mut p, &mut v);
                    for j in 0..boards.len() {
                        assert_eq!(model.eval_board(boards[j]), (p[j], v[j]));
                    }
                });
            }
        });
    }

    #[test]
    fn snap168_defers_125_plus_72_counterexample_without_starving_oversized_200() {
        let (_, v10) = crate::checks::common::carbon_v9_and_v10_fixtures(false);
        let cpu = RayEval::decode(&v10, Some(2)).unwrap();
        let max_seen = Arc::new(AtomicUsize::new(0));
        let eval = Batcher::new_with_mode_and_probe(
            RayEval::decode(&v10, Some(2)).unwrap(),
            336,
            WaveMode::Snap168,
            Some(max_seen.clone()),
        );
        assert!(eval.has_margin());

        let mut b = Board::START;
        let mut all_boards = Vec::with_capacity(210);
        for i in 0..210 {
            if b.is_over() {
                b = Board::START;
            }
            all_boards.push(b);
            let mv = b.moves();
            b = if mv == 0 {
                b.pass()
            } else {
                b.play(bits(mv).nth(i % mv.count_ones() as usize).unwrap())
            };
        }

        // Submit 125 and 72 concurrently: Snap168 MUST NOT merge them into a 197-board 2-wave spill!
        std::thread::scope(|s| {
            let q = &eval;
            let b125 = &all_boards[..125];
            let b72 = &all_boards[125..197];
            let h1 = s.spawn(move || {
                let (mut p, mut v, mut m) = (vec![[0.; 64]; 125], vec![0.; 125], vec![0.; 125]);
                q.eval_batch_dual(b125, &mut p, &mut v, &mut m);
                (p, v, m)
            });
            let h2 = s.spawn(move || {
                let (mut p, mut v, mut m) = (vec![[0.; 64]; 72], vec![0.; 72], vec![0.; 72]);
                q.eval_batch_dual(b72, &mut p, &mut v, &mut m);
                (p, v, m)
            });
            let (p1, v1, m1) = h1.join().unwrap();
            let (p2, v2, m2) = h2.join().unwrap();
            for i in 0..125 {
                let (ep, ev, em) = cpu.eval_board_dual(b125[i]);
                assert_eq!((p1[i], v1[i], m1[i]), (ep, ev, em));
            }
            for i in 0..72 {
                let (ep, ev, em) = cpu.eval_board_dual(b72[i]);
                assert_eq!((p2[i], v2[i], m2[i]), (ep, ev, em));
            }
        });
        assert!(
            max_seen.load(Relaxed) <= 168,
            "Astra 125+72 counterexample violated snap168: launched {} boards > 168!",
            max_seen.load(Relaxed)
        );

        // Oversized single request (200 boards <= 336) must still dispatch alone cleanly without hanging!
        let (mut p200, mut v200) = (vec![[0.; 64]; 200], vec![0.; 200]);
        eval.eval_batch(&all_boards[..200], &mut p200, &mut v200);
        assert_eq!(max_seen.load(Relaxed), 200);
    }

    #[test]
    fn snap_wave_252_snaps_to_measured_wave_and_never_appends_to_oversized_first_request() {
        let bytes = crate::checks::common::fixture(24, 8);
        let max_seen = Arc::new(AtomicUsize::new(0));
        let eval = Batcher::new_with_wave_and_probe(
            RayEval::decode(&bytes, Some(2)).unwrap(),
            504,
            WaveMode::parse("snapwave").unwrap(),
            252,
            Some(max_seen.clone()),
        );
        let boards = vec![Board::START; 300];
        // 190 + 80 = 270 > 252 -> SnapWave(252) must cap multi-request coalescing at <= 252!
        std::thread::scope(|s| {
            let q = &eval;
            let b190 = &boards[..190];
            let b80 = &boards[..80];
            let h1 = s.spawn(move || {
                let (mut p, mut v) = (vec![[0.; 64]; 190], vec![0.; 190]);
                q.eval_batch(b190, &mut p, &mut v);
            });
            let h2 = s.spawn(move || {
                let (mut p, mut v) = (vec![[0.; 64]; 80], vec![0.; 80]);
                q.eval_batch(b80, &mut p, &mut v);
            });
            h1.join().unwrap();
            h2.join().unwrap();
        });
        assert!(max_seen.load(Relaxed) <= 252, "SnapWave(252) merged past 252: {}", max_seen.load(Relaxed));

        // Now send oversized 280 (> 252, <= 504) + 50 concurrently: oversized first request must dispatch ALONE (max <= 280, never 330)!
        max_seen.store(0, Relaxed);
        let (tx_ready, rx_ready) = mpsc::channel();
        std::thread::scope(|s| {
            let q = &eval;
            let b280 = &boards[..280];
            let b50 = &boards[..50];
            let h1 = s.spawn(move || {
                tx_ready.send(()).unwrap();
                let (mut p, mut v) = (vec![[0.; 64]; 280], vec![0.; 280]);
                q.eval_batch(b280, &mut p, &mut v);
            });
            rx_ready.recv().unwrap();
            let h2 = s.spawn(move || {
                let (mut p, mut v) = (vec![[0.; 64]; 50], vec![0.; 50]);
                q.eval_batch(b50, &mut p, &mut v);
            });
            h1.join().unwrap();
            h2.join().unwrap();
        });
        assert_eq!(max_seen.load(Relaxed), 280, "Oversized first request must dispatch alone, got {}", max_seen.load(Relaxed));
    }

    #[test]
    fn batch_dedup_coalesces_by_unique_boards_and_scatters_exact_results() {
        let bytes = crate::checks::common::fixture(24, 8);
        let cpu = RayEval::decode(&bytes, Some(2)).unwrap();
        let max_seen = Arc::new(AtomicUsize::new(0));
        let eval = Batcher::new_full(
            RayEval::decode(&bytes, Some(2)).unwrap(),
            16,
            WaveMode::Default,
            16,
            true,
            Some(max_seen.clone()),
        );
        // Generate 5 distinct boards
        let mut distinct = Vec::new();
        let mut cur = Board::START;
        for k in 0..5 {
            distinct.push(cur);
            cur = cur.play(bits(cur.moves()).nth(k % 2).unwrap());
        }
        // Single request with 12 boards made from ONLY those 5 distinct boards:
        let req_boards = vec![
            distinct[0], distinct[1], distinct[2], distinct[0],
            distinct[3], distinct[1], distinct[4], distinct[2],
            distinct[4], distinct[3], distinct[0], distinct[1],
        ];
        let (mut p_got, mut v_got) = (vec![[0.; 64]; 12], vec![0.; 12]);
        eval.eval_batch(&req_boards, &mut p_got, &mut v_got);
        assert_eq!(max_seen.load(Relaxed), 5, "BatchBoardDedup must evaluate only 5 unique boards, got {}", max_seen.load(Relaxed));
        assert_eq!(eval.dedup_saved(), 7, "Expected 7 duplicate evals saved");
        for (idx, &b) in req_boards.iter().enumerate() {
            let (p_exp, v_exp) = cpu.eval_board(b);
            assert_eq!(v_got[idx], v_exp, "value mismatch at {idx}");
            assert_eq!(p_got[idx], p_exp, "policy mismatch at {idx}");
        }
    }
}
