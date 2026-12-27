//! Single-writer PUCT. The dispatcher merges leaf batches across games; neither
//! the clock nor another game's scheduling can affect a tree's visit counts.
use super::{Board, Config, Evaluator, Node, Tree, BUSY, EXPANDED, ONE, PASS};
use std::sync::atomic::Ordering::Relaxed;

pub struct Fixed {
    cfg: Config,
    tree: Tree,
    paths: Vec<Vec<usize>>,
    boards: Vec<Board>,
    policy: Vec<[f32; 64]>,
    value: Vec<f32>,
}

impl Fixed {
    pub fn new(batch: usize) -> Self {
        Self {
            cfg: Config::default(),
            tree: Tree::new(1024),
            paths: vec![Vec::new(); batch],
            boards: Vec::with_capacity(batch),
            policy: vec![[0.; 64]; batch],
            value: vec![0.; batch],
        }
    }

    // Unlike a live GTP tree, all indices are private. Grow on demand rather
    // than allocating two full-size arenas for every game thread.
    fn reserve(&mut self, extra: usize) {
        let len = self.tree.nodes.len();
        let want = self.tree.used() + extra;
        if want > len {
            self.tree.nodes.resize_with(want.max(len * 2), Node::empty);
        }
    }

    /// Search one legal root. Each visit after the initial expansion gets a
    /// neural or terminal disc evaluation. Pass edges also reverse perspective.
    pub fn run(
        &mut self,
        model: &dyn Evaluator,
        root: Board,
        playouts: usize,
        noise: bool,
    ) -> Result<([u32; 64], f32), String> {
        self.tree.len.store(1, Relaxed);
        self.tree.nodes[0].reset(PASS, 1.0);
        let mut done = 0;
        let mut discs = 0.0f64;
        let loss = (self.cfg.vloss * ONE) as i64;
        while done <= playouts {
            self.boards.clear();
            let want = (playouts + 1 - done).min(self.paths.len()).min(done.max(1));
            // At most one forced pass and a child list per queued evaluation.
            self.reserve(65 * want);
            let t = &self.tree;
            'batch: for path in &mut self.paths[..want] {
                path.clear();
                let (mut board, mut i) = (root, 0);
                loop {
                    let node = &t.nodes[i];
                    if node.state.load(Relaxed) == BUSY {
                        // Collision: cancel only this speculative descent, then
                        // publish the pending leaves before trying again.
                        for &j in path.iter() {
                            let n = &t.nodes[j];
                            n.n.store(n.n.load(Relaxed) - 1, Relaxed);
                            n.w.store(n.w.load(Relaxed) + loss, Relaxed);
                        }
                        break 'batch;
                    }
                    path.push(i);
                    node.n.store(node.n.load(Relaxed) + 1, Relaxed);
                    node.w.store(node.w.load(Relaxed) - loss, Relaxed);
                    if node.state.load(Relaxed) == EXPANDED {
                        i = self.cfg.select(t, i);
                        let mv = t.nodes[i].mv.load(Relaxed);
                        board = if mv == PASS {
                            board.pass()
                        } else {
                            board.play(mv as u32)
                        };
                    } else if board.moves() != 0 {
                        node.state.store(BUSY, Relaxed);
                        self.boards.push(board);
                        break;
                    } else if board.pass().moves() != 0 {
                        assert!(t.expand(i, &[(1., PASS)]));
                        i = t.kids(i).start;
                        board = board.pass();
                    } else {
                        let score = board.final_score() as f32;
                        self.cfg.backup::<true>(t, path, score.signum());
                        discs += root_discs(path, score);
                        done += 1;
                        // Keep batch paths contiguous for eval_batch.
                        break 'batch;
                    }
                }
            }
            let n = self.boards.len();
            if n == 0 {
                continue;
            }
            model.eval_batch(&self.boards, &mut self.policy[..n], &mut self.value[..n]);
            for k in 0..n {
                let path = &self.paths[k];
                let leaf = *path.last().unwrap();
                let score = self.value[k];
                let logits = &self.policy[k];
                if !score.is_finite() || !logits.iter().all(|x| x.is_finite()) {
                    return Err("nonfinite selfplay prediction".into());
                }
                assert!(Config::expand(t, leaf, self.boards[k], logits));
                if leaf != 0 {
                    discs += root_discs(path, score.clamp(-64., 64.));
                } else if noise {
                    // Uniform mixture preserves descending prior order.
                    let uniform = 0.15 / t.kids(0).len() as f32;
                    for j in t.kids(0) {
                        let prior = &t.nodes[j].prior;
                        let p = 0.85 * f32::from_bits(prior.load(Relaxed)) + uniform;
                        prior.store(p.to_bits(), Relaxed);
                    }
                }
                self.cfg
                    .backup::<true>(t, path, (score / self.cfg.scale).tanh() * 0.98);
            }
            done += n;
        }
        let mut visits = [0; 64];
        for i in self.tree.kids(0) {
            let c = &self.tree.nodes[i];
            visits[c.mv.load(Relaxed) as usize] = c.n.load(Relaxed);
        }
        debug_assert_eq!(visits.iter().sum::<u32>() as usize, playouts);
        Ok((visits, (discs / playouts as f64) as f32))
    }
}

fn root_discs(path: &[usize], score: f32) -> f64 {
    if path.len() % 2 == 1 {
        score as f64
    } else {
        -f64::from(score)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    struct Material(Cell<usize>);
    impl Evaluator for Material {
        fn eval_batch(&self, b: &[Board], p: &mut [[f32; 64]], v: &mut [f32]) {
            self.0.set(self.0.get() + b.len());
            p.fill([0.; 64]);
            for (board, value) in b.iter().zip(v) {
                assert_ne!(board.moves(), 0);
                *value = board.own.count_ones() as f32 - board.opp.count_ones() as f32;
            }
        }
    }

    #[test]
    fn root_q_is_in_mover_discs_and_visits_exclude_root_expansion() {
        let model = Material(Cell::new(0));
        let mut search = Fixed::new(7);
        let (visits, q) = search.run(&model, Board::START, 1, true).unwrap();
        assert_eq!(model.0.get(), 2);
        assert_eq!(visits.iter().sum::<u32>(), 1);
        assert_eq!(q, 3.0);
        model.0.set(0);
        let (visits, _) = search.run(&model, Board::START, 37, false).unwrap();
        assert_eq!(model.0.get(), 38);
        assert_eq!(visits.iter().sum::<u32>(), 37);
        assert!(visits.iter().filter(|&&n| n != 0).count() > 1);
    }
}
