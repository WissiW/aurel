//! Native training shards: one tree per game, one shared inference queue.
use crate::{batch::Batcher, mcts::fixed::Fixed, RayEval};
use othello::{
    board::{bits, Board},
    eval::Evaluator,
    solver::Solver,
};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, BufWriter, Seek, SeekFrom, Write},
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        mpsc,
    },
    thread,
    time::Instant,
};

#[derive(Clone, Copy)]
pub struct Options {
    pub games: usize,
    pub playouts: usize,
    pub seed: u64,
    pub temp_plies: usize,
    pub exact: u32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            games: 0,
            playouts: 0,
            seed: 0,
            temp_plies: 10,
            exact: 20,
        }
    }
}

// SplitMix64: independent initial state per game; no scheduler-dependent RNG.
struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((x ^ (x >> 31)) as u128 * n as u128) >> 64) as u32
    }
}

struct Record {
    board: Board,
    q: f32,
    z: f32,
    pi: [f32; 64],
}
impl Record {
    fn write(&self, out: &mut impl Write) -> io::Result<()> {
        out.write_all(&self.board.own.to_le_bytes())?;
        out.write_all(&self.board.opp.to_le_bytes())?;
        out.write_all(&self.q.to_le_bytes())?;
        out.write_all(&self.z.to_le_bytes())?;
        for p in self.pi {
            out.write_all(&p.to_le_bytes())?;
        }
        Ok(())
    }
}

fn play(
    model: &dyn Evaluator,
    search: &mut Fixed,
    cfg: Options,
    index: usize,
) -> Result<Vec<Record>, String> {
    // Separate neighboring shards even if their seeds differ by just one.
    let mut rng = Rng(cfg
        .seed
        .wrapping_add((index as u64).wrapping_mul(0xd1342543de82ef95)));
    // A fresh, single-threaded TT makes tied exact moves reproducible, while
    // retaining all principal variation work through the rest of this game.
    let solver = Solver::new(cfg.exact.clamp(4, 19), 1, cfg.exact);
    let mut rows = Vec::with_capacity(60);
    let mut board = Board::START;
    let mut side = 1.;
    loop {
        let legal = board.moves();
        if legal == 0 {
            if board.pass().moves() == 0 {
                break;
            }
            board = board.pass();
            side = -side;
            continue;
        }
        let ply = rows.len();
        let warm = ply < cfg.temp_plies;
        let mut pi = [0.; 64];
        let (mv, q) = if board.empty_count() <= cfg.exact {
            let result = solver.solve(board);
            let mv = result.best.expect("non-pass root");
            pi[mv as usize] = 1.;
            (mv, result.score as f32)
        } else {
            let (visits, q) = search.run(model, board, cfg.playouts, warm)?;
            let total = visits.iter().sum::<u32>();
            for sq in bits(legal) {
                pi[sq as usize] = visits[sq as usize] as f32 / total as f32;
            }
            let mv = if ply < 4 {
                bits(legal)
                    .nth(rng.below(legal.count_ones()) as usize)
                    .unwrap()
            } else if warm {
                let mut ticket = rng.below(total);
                bits(legal)
                    .find(|&sq| {
                        let n = visits[sq as usize];
                        if ticket < n {
                            return true;
                        }
                        ticket -= n;
                        false
                    })
                    .unwrap()
            } else {
                bits(legal).max_by_key(|&sq| visits[sq as usize]).unwrap()
            };
            (mv, q)
        };
        rows.push(Record {
            board,
            q,
            z: side,
            pi,
        });
        board = board.play(mv);
        side = -side;
    }
    let black = side * board.final_score() as f32;
    for row in &mut rows {
        row.z *= black;
    }
    Ok(rows)
}

fn generate(
    out: &mut BufWriter<File>,
    model: &Batcher,
    cfg: Options,
    threads: usize,
    batch: usize,
) -> io::Result<()> {
    out.write_all(b"RAYSPv01")?;
    out.write_all(&1u32.to_le_bytes())?;
    out.write_all(&0u32.to_le_bytes())?;
    let start = Instant::now();
    let workers = threads.min(cfg.games);
    let next = AtomicUsize::new(0);
    let mut positions = 0u32;
    thread::scope(|scope| -> io::Result<()> {
        let (tx, rx) = mpsc::sync_channel(workers);
        for _ in 0..workers {
            let (tx, next) = (tx.clone(), &next);
            scope.spawn(move || {
                // Local batch size never depends on workers or queue pressure.
                let mut search = Fixed::new(batch.min(cfg.playouts));
                loop {
                    let index = next.fetch_add(1, Relaxed);
                    if index >= cfg.games {
                        break;
                    }
                    let game = play(model, &mut search, cfg, index);
                    if tx.send((index, game)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        // Flush the longest contiguous prefix so arrival order never affects bytes.
        let mut pending = BTreeMap::new();
        let mut written = 0;
        for done in 1..=cfg.games {
            let (index, game) = rx.recv().map_err(io::Error::other)?;
            let rows = game.map_err(io::Error::other)?;
            positions += rows.len() as u32;
            pending.insert(index, rows);
            while let Some(rows) = pending.remove(&written) {
                for row in rows {
                    row.write(out)?;
                }
                written += 1;
            }
            if done % 25 == 0 || done == cfg.games {
                let elapsed = start.elapsed().as_secs_f64();
                eprintln!(
                    "{done}/{} positions={positions} rate={:.1}pos/s elapsed={elapsed:.2}s",
                    cfg.games,
                    positions as f64 / elapsed
                );
            }
        }
        Ok(())
    })?;
    out.seek(SeekFrom::Start(12))?;
    out.write_all(&positions.to_le_bytes())?;
    out.flush()
}

pub fn run(
    model: RayEval,
    cfg: Options,
    threads: usize,
    batch: usize,
    path: &str,
) -> Result<(), String> {
    if cfg.games == 0 || cfg.playouts == 0 {
        return Err("--games and --playouts required".into());
    }
    let target = Path::new(path);
    let mut temp = target.as_os_str().to_owned();
    temp.push(format!(".{}.part", std::process::id()));
    let file = File::create_new(&temp).map_err(|e| format!("{path}: {e}"))?;
    let mut out = BufWriter::with_capacity(1 << 20, file);
    let model = Batcher::new(model, batch);
    let start = Instant::now();
    let result = generate(&mut out, &model, cfg, threads, batch);
    let (evals, launches) = model.finish();
    if result.is_ok() {
        eprintln!(
            "evals={evals} launches={launches} evals/launch={:.2} evals/s={:.0}",
            evals as f64 / launches.max(1) as f64,
            evals as f64 / start.elapsed().as_secs_f64()
        );
    }
    drop(out);
    result.and_then(|_| fs::rename(&temp, target)).map_err(|e| {
        let _ = fs::remove_file(&temp);
        format!("{path}: {e}")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use othello::eval::Uniform;

    #[test]
    fn adjacent_shard_seeds_do_not_replay_the_previous_shard_shifted_by_one() {
        let cfg = Options {
            playouts: 1,
            exact: 0,
            temp_plies: 0,
            ..Options::default()
        };
        let mut search = Fixed::new(1);
        let a = play(&Uniform, &mut search, cfg, 1).unwrap();
        let b = play(&Uniform, &mut search, Options { seed: 1, ..cfg }, 0).unwrap();
        assert!(a.iter().zip(b).take(5).any(|(a, b)| a.board != b.board));
    }

    #[test]
    fn all_positions_have_legal_targets_and_pass_aware_final_margins() {
        let mut search = Fixed::new(5);
        let cfg = Options {
            playouts: 13,
            exact: 6,
            ..Options::default()
        };
        let mut saw_pass = false;
        for game in 0..12 {
            let rows = play(&Uniform, &mut search, cfg, game).unwrap();
            let mut board = Board::START;
            let mut side = 1.;
            let black = rows[0].z;
            for (ply, row) in rows.iter().enumerate() {
                if board.moves() == 0 {
                    board = board.pass();
                    side = -side;
                    saw_pass = true;
                }
                assert_eq!(row.board, board);
                let legal = board.moves();
                assert_ne!(legal, 0);
                assert!(row.q.is_finite() && row.q.abs() <= 64.);
                assert!(row.z.is_finite() && row.z.abs() <= 64.);
                assert_eq!(row.z, side * black);
                assert!((row.pi.iter().sum::<f32>() - 1.).abs() < 1e-5);
                for (sq, &p) in row.pi.iter().enumerate() {
                    assert!((0.0..=1.).contains(&p));
                    if legal & (1 << sq) == 0 {
                        assert_eq!(p, 0.);
                    }
                }
                if board.empty_count() <= cfg.exact {
                    assert_eq!(row.q, row.z);
                    assert!(row.pi.contains(&1.));
                    assert_eq!(row.q, Solver::new(8, 1, 6).solve(board).score as f32);
                }
                let sq = if let Some(next) = rows.get(ply + 1) {
                    ((next.board.own | next.board.opp) & board.empties()).trailing_zeros()
                } else {
                    bits(legal).find(|&s| row.pi[s as usize] == 1.).unwrap()
                };
                assert_ne!(legal & (1 << sq), 0);
                if ply >= cfg.temp_plies {
                    assert_eq!(
                        row.pi[sq as usize],
                        row.pi.iter().copied().fold(0., f32::max)
                    );
                }
                board = board.play(sq);
                side = -side;
            }
            assert!(board.is_over());
            assert_eq!(black, side * board.final_score() as f32);
        }
        assert!(saw_pass);
    }
}
