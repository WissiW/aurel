//! Edax-compatible GTP, with optional numeric IDs and explicit/implicit passes.
use crate::{
    mcts::{self, Config, Mcts},
    RayEval,
};
use othello::{
    board::{parse_square, square_name, Board},
    clock::Budget,
    eval::Evaluator,
};
use std::{
    io::{self, BufRead, Write},
    sync::Arc,
    time::Instant,
};

const COMMANDS: &[&str] = &[
    "name",
    "protocol_version",
    "version",
    "known_command",
    "list_commands",
    "boardsize",
    "clear_board",
    "play",
    "genmove",
    "quit",
    "komi",
    "undo",
    "showboard",
    "final_score",
];
#[derive(Clone, Copy)]
struct Game {
    board: Board,
    black: bool,
}
const START: Game = Game {
    board: Board::START,
    black: true,
};
impl Game {
    fn play(&mut self, sq: Option<u32>) {
        self.board = match sq {
            Some(x) => self.board.play(x),
            None => self.board.pass(),
        };
        self.black = !self.black;
    }
    fn command(
        &mut self,
        engine: &mut Mcts,
        history: &mut Vec<Game>,
        cmd: &str,
        args: &[&str],
        start: Instant,
    ) -> Result<String, &'static str> {
        match (cmd, args) {
            ("name", []) => return Ok("ray-cuda".into()),
            ("list_commands", []) => return Ok(COMMANDS.join("\n")),
            ("known_command", [name]) => return Ok(COMMANDS.contains(name).to_string()),
            ("komi", [k]) if k.parse::<f32>() == Ok(0.) => {}
            ("undo", []) => *self = history.pop().ok_or("cannot undo")?,
            ("showboard", []) => {
                let mut text = String::from("\n  a b c d e f g h");
                let b = if self.black {
                    self.board
                } else {
                    self.board.pass()
                };
                for y in 0..8 {
                    text.push_str(&format!("\n{}", y + 1));
                    for x in 0..8 {
                        let bit = 1u64 << (8 * y + x);
                        text.push_str(if b.own & bit != 0 {
                            " X"
                        } else if b.opp & bit != 0 {
                            " O"
                        } else {
                            " ."
                        });
                    }
                }
                return Ok(text);
            }
            ("final_score", []) if self.board.is_over() => {
                let score = if self.black {
                    self.board
                } else {
                    self.board.pass()
                }
                .final_score();
                return Ok(if score == 0 {
                    "0".into()
                } else {
                    format!("{}+{}", if score > 0 { "B" } else { "W" }, score.abs())
                });
            }
            ("protocol_version", []) => return Ok("2".into()),
            ("version", []) => return Ok(env!("CARGO_PKG_VERSION").into()),
            ("boardsize", ["8"]) | ("quit", []) => {}
            ("clear_board", []) => {
                history.clear();
                *self = START;
                engine.new_game();
            }
            ("genmove", [_]) | ("play", [_, _]) => {
                let black = match args[0].to_ascii_lowercase().as_str() {
                    "b" | "black" => true,
                    "w" | "white" => false,
                    _ => return Err("bad color"),
                };
                if cmd == "genmove" && self.board.is_over() {
                    return Ok("pass".into());
                }
                let mut pos = Game {
                    board: self.board,
                    black: self.black,
                };
                if black != pos.black {
                    if pos.board.moves() != 0 {
                        return Err("wrong color");
                    }
                    pos.play(None);
                }
                if cmd == "genmove" {
                    let mv = engine.choose_since(pos.board, start);
                    pos.play(mv);
                    history.push(*self);
                    *self = pos;
                    return Ok(mv.map_or_else(|| "pass".into(), square_name));
                }
                if args[1].eq_ignore_ascii_case("pass") {
                    if pos.board.moves() != 0 {
                        return Err("illegal pass");
                    }
                    pos.play(None);
                } else {
                    let sq = parse_square(args[1]).ok_or("bad square")?;
                    if pos.board.moves() & (1u64 << sq) == 0 {
                        return Err("illegal move");
                    }
                    pos.play(Some(sq));
                }
                history.push(*self);
                *self = pos;
            }
            _ => return Err("unknown command or invalid arguments"),
        }
        Ok(String::new())
    }
}

#[allow(clippy::too_many_arguments)]
pub fn serve(
    model: RayEval,
    threads: usize,
    batch: usize,
    budget: Budget,
    log: Option<String>,
    harvest_bin: Option<String>,
    exact_empties: u32,
    mpc: bool,
    gpu_mcts: bool,
    wave_mode: crate::batch::WaveMode,
    dyn_utility: bool,
    shortlist_4ply: bool,
    batch_dedup: bool,
    d4_cache: bool,
    tt_dag: bool,
) -> io::Result<()> {
    model.eval_batch(&[Board::START], &mut [[0.; 64]], &mut [0.]);
    let win_prob = model.win_prob;
    #[cfg(feature = "cuda")]
    let is_carbon_flag = model.is_carbon;
    #[cfg(feature = "cuda")]
    let use_gpu_mcts = gpu_mcts && is_carbon_flag;
    #[cfg(not(feature = "cuda"))]
    let use_gpu_mcts = {
        let _ = gpu_mcts;
        false
    };

    // Up to four waves of reservations across all workers. The dispatcher
    // enforces the actual GPU batch cap even when it isn't divisible by T.
    #[cfg(feature = "cuda")]
    let measured_wave: usize = model
        .occupancy()
        .map(|(sms, blks)| (sms.max(1) * blks.max(1)) as usize)
        .unwrap_or(168);
    #[cfg(feature = "cuda")]
    let (model, gpu_handle, launch_counter, dedup_ctrs): (
        mcts::Model,
        Option<Arc<crate::cuda::RayEval>>,
        _,
        _,
    ) = if use_gpu_mcts {
        let g = Arc::new(model);
        (g.clone(), Some(g), None, None)
    } else if threads == 1 {
        (Arc::new(model), None, None, None)
    } else {
        let cap = if cfg!(feature = "cuda") && model.is_carbon {
            if matches!(wave_mode, crate::batch::WaveMode::SnapWave | crate::batch::WaveMode::Piggy336) {
                batch.max((2 * measured_wave).min(4096))
            } else {
                batch.max(336)
            }
        } else {
            batch
        };
        let b = crate::batch::Batcher::new_with_wave_and_dedup(model, cap, wave_mode, measured_wave, batch_dedup);
        let lc = b.launch_counter();
        let dc = (b.wave_dups_counter(), b.dedup_saved_counter());
        (Arc::new(b), None, Some(lc), Some(dc))
    };

    #[cfg(not(feature = "cuda"))]
    let (model, launch_counter, dedup_ctrs): (mcts::Model, _, _) = if threads == 1 {
        (Arc::new(model), None, None)
    } else {
        let cpu_cap = batch.min(16).max(1);
        let b = crate::batch::Batcher::new_with_wave_and_dedup(model, cpu_cap, wave_mode, cpu_cap, batch_dedup);
        let lc = b.launch_counter();
        let dc = (b.wave_dups_counter(), b.dedup_saved_counter());
        (Arc::new(b), Some(lc), Some(dc))
    };

    #[cfg(feature = "cuda")]
    let eff_max_batch = if is_carbon_flag {
        if matches!(wave_mode, crate::batch::WaveMode::SnapWave | crate::batch::WaveMode::Piggy336) {
            batch.max((2 * measured_wave).min(4096))
        } else {
            batch.max(336)
        }
    } else {
        batch
    };
    #[cfg(not(feature = "cuda"))]
    let eff_max_batch = if threads == 1 { batch } else { batch.min(16).max(1) };
    // Preserve 672 total worker reservations on Carbon (`336 * 2`) so 16 threads keep clean 42-board chunks!
    let worker_res_base = if cfg!(feature = "cuda") {
        batch.max(336)
    } else {
        eff_max_batch
    };
    let cfg = Config {
        threads,
        batch: worker_res_base * threads.min(2),
        max_eval_batch: eff_max_batch,
        // GPU-MCTS keeps its 2M-node arenas in VRAM and only mirrors root + <=64 kids on host!
        tree_nodes: if use_gpu_mcts { 1024 } else { 1 << 21 },
        exact_empties,
        mpc,
        scale: if win_prob { 0.0 } else { 8.5 },
        dyn_utility,
        shortlist_4ply,
        d4_cache,
        tt_dag,
        ..Config::default()
    };
    let mut engine = Mcts::new(model, budget, cfg);
    if let Some(lc) = launch_counter {
        engine.set_launch_counter(lc);
    }
    if let Some((wd, ds)) = dedup_ctrs {
        engine.set_dedup_counters(wd, ds);
    }
    #[cfg(feature = "cuda")]
    if let Some(g) = gpu_handle {
        engine
            .set_gpu_mcts(g)
            .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
    }
    if let Some(path) = log {
        engine.log_to(&path)?;
    }
    if let Some(hpath) = harvest_bin {
        engine.harvest_to(&hpath)?;
    }
    mcts::answer_from_this_thread();
    let mut game = START;
    let mut history = Vec::new();
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let start = Instant::now();
        let line = line?;
        let mut words = line
            .split('#')
            .next()
            .unwrap()
            .split_whitespace()
            .peekable();
        let id = if words
            .peek()
            .is_some_and(|s| s.bytes().all(|b| b.is_ascii_digit()))
        {
            words.next().unwrap()
        } else {
            ""
        };
        let Some(cmd) = words.next() else { continue };
        let args = words.collect::<Vec<_>>();
        let result = game.command(&mut engine, &mut history, cmd, &args, start);
        let logged = cmd == "genmove" && result.as_ref().is_ok_and(|s| s != "pass");
        match result {
            Ok(s) => writeln!(out, "={id} {s}\n")?,
            Err(e) => writeln!(out, "?{id} {e}\n")?,
        }
        out.flush()?;
        if logged {
            engine.sent(start.elapsed());
        }
        if cmd == "quit" {
            break;
        }
    }
    Ok(())
}
