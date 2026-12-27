mod batch;
mod bench;
mod fast_solver;
mod gtp;
mod solve_bench;
#[rustfmt::skip]
mod mcts;
#[cfg(test)]
mod checks;
#[cfg(feature = "cuda")]
mod cuda;
#[cfg(any(test, not(feature = "cuda")))]
mod kernel;
#[cfg(any(test, not(feature = "cuda")))]
mod model;
mod q8;
mod selfplay;
#[cfg(feature = "cuda")]
use cuda::RayEval;
#[cfg(not(feature = "cuda"))]
use model::RayEval;
use othello::{board::Board, eval::Evaluator};
use std::{env, fs};

const BACKEND: &str = if cfg!(feature = "cuda") {
    "cuda"
} else {
    "cpu"
};
fn positive(s: &str, max: usize) -> Result<usize, String> {
    s.parse()
        .ok()
        .filter(|n| (1..=max).contains(n))
        .ok_or_else(|| format!("expected integer 1..={max}, got {s}"))
}
fn parity(model: &RayEval, bytes: &[u8], batch: usize) -> Result<(), String> {
    let (pairs, tail) = bytes.as_chunks::<16>();
    if pairs.is_empty() || !tail.is_empty() {
        return Err("expected little-endian own,opp u64 pairs".into());
    }
    let mut boards = Vec::with_capacity(pairs.len());
    for pair in pairs {
        let own = u64::from_le_bytes(pair[..8].try_into().unwrap());
        let opp = u64::from_le_bytes(pair[8..].try_into().unwrap());
        if own & opp != 0 {
            return Err("overlapping boards".into());
        }
        boards.push(Board { own, opp });
    }
    let (mut policy, mut value, mut margin) = (vec![[0.; 64]; batch], vec![0.; batch], vec![0.; batch]);
    for chunk in boards.chunks(batch) {
        let n = chunk.len();
        if model.has_margin() {
            model.eval_batch_dual(chunk, &mut policy[..n], &mut value[..n], &mut margin[..n]);
        } else {
            model.eval_batch(chunk, &mut policy[..n], &mut value[..n]);
        }
        for ((p, v), dm) in policy[..n].iter().zip(&value[..n]).zip(&margin[..n]) {
            if !v.is_finite() || !dm.is_finite() || !p.iter().all(|x| x.is_finite()) {
                return Err("nonfinite prediction".into());
            }
            if model.has_margin() {
                println!("{{\"value\":{v:?},\"margin\":{dm:?},\"policy\":{p:?}}}");
            } else {
                println!("{{\"value\":{v:?},\"policy\":{p:?}}}");
            }
        }
    }
    Ok(())
}
fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let cmd = args
        .next()
        .ok_or("expected parity, bench, solve-bench, gtp or selfplay")?;
    let (mut model, mut boards, mut loops, mut batch) = (None, None, None, 84);
    let (mut batches, mut threads, mut ms, mut game_ms, mut log) = (1000, 16, None, None, None);
    let mut exact_empties = 24;
    let mut mpc = true;
    let mut gpu_mcts = false;
    let mut wave_mode = batch::WaveMode::Default;
    let mut dyn_utility = false;
    let mut shortlist_4ply = false;
    let mut batch_dedup = false;
    let mut d4_cache = false;
    let mut tt_dag = false;
    let mut margin_override: Option<bool> = None;
    let mut harvest_bin = None;
    let mut samples = 0;
    let mut sp = selfplay::Options::default();
    let mut out = None;
    while let Some(opt) = args.next() {
        if matches!(cmd.as_str(), "gtp" | "solve-bench")
            && matches!(opt.as_str(), "--mpc" | "--no-mpc")
        {
            mpc = opt == "--mpc";
            continue;
        }
        if cmd == "gtp" && matches!(opt.as_str(), "--gpu-mcts" | "--host-mcts") {
            gpu_mcts = opt == "--gpu-mcts";
            continue;
        }
        if cmd == "gtp" && matches!(opt.as_str(), "--dyn-utility" | "--no-dyn-utility") {
            dyn_utility = opt == "--dyn-utility";
            continue;
        }
        if cmd == "gtp" && matches!(opt.as_str(), "--shortlist-4ply" | "--no-shortlist-4ply") {
            shortlist_4ply = opt == "--shortlist-4ply";
            continue;
        }
        if cmd == "gtp" && matches!(opt.as_str(), "--batch-dedup" | "--no-batch-dedup") {
            batch_dedup = opt == "--batch-dedup";
            continue;
        }
        if cmd == "gtp" && matches!(opt.as_str(), "--d4-cache" | "--no-d4-cache") {
            d4_cache = opt == "--d4-cache";
            continue;
        }
        if cmd == "gtp" && matches!(opt.as_str(), "--tt-dag" | "--no-tt-dag") {
            tt_dag = opt == "--tt-dag";
            continue;
        }
        if matches!(cmd.as_str(), "parity" | "bench") && matches!(opt.as_str(), "--want-margin" | "--no-margin") {
            margin_override = Some(opt == "--want-margin");
            continue;
        }
        let val = args
            .next()
            .ok_or_else(|| format!("missing value for {opt}"))?;
        match opt.as_str() {
            "--samples" if cmd == "solve-bench" => samples = positive(&val, 10000)?,
            "--games" if cmd == "selfplay" => sp.games = positive(&val, u32::MAX as usize / 60)?,
            "--playouts" if cmd == "selfplay" => sp.playouts = positive(&val, 1_000_000)?,
            "--seed" if cmd == "selfplay" => sp.seed = val.parse().map_err(|_| "invalid --seed")?,
            "--temp-plies" if cmd == "selfplay" => {
                sp.temp_plies = val.parse().map_err(|_| "invalid --temp-plies")?
            }
            "--exact-empties" if cmd == "gtp" => {
                exact_empties = val
                    .parse::<u32>()
                    .ok()
                    .filter(|&n| n <= 32)
                    .ok_or("--exact-empties must be 0..=32")?;
            }
            "--exact-empties" if cmd == "selfplay" => {
                sp.exact = val
                    .parse::<u32>()
                    .ok()
                    .filter(|&n| n <= 24)
                    .ok_or("--exact-empties must be 0..=24")?
            }
            "--out" if cmd == "selfplay" => out = Some(val),
            "--threads" if matches!(cmd.as_str(), "gtp" | "selfplay" | "solve-bench") => {
                threads = positive(&val, 256)?
            }
            "--time-ms" if cmd == "gtp" || cmd == "solve-bench" => {
                ms = Some(positive(&val, 3_600_000)? as u64)
            }
            "--game-ms" if cmd == "gtp" => {
                game_ms = Some(positive(&val, 3_600_000)? as u64)
            }
            "--log" if cmd == "gtp" => log = Some(val),
            "--harvest-bin" if cmd == "gtp" => harvest_bin = Some(val),
            "--wave-mode" if cmd == "gtp" => wave_mode = batch::WaveMode::parse(&val)?,
            "--batches" if cmd == "bench" => batches = positive(&val, 10_000_000)?,
            "--model" => model = Some(val),
            "--loops" => loops = Some(positive(&val, 64)? as u32),
            "--batch" => batch = positive(&val, 4096)?,
            "--boards" if cmd == "parity" => boards = Some(val),
            _ => return Err(format!("unknown {cmd} option {opt}")),
        }
    }
    if cmd == "solve-bench" {
        return solve_bench::run(threads, ms, mpc, samples);
    }
    let load = |p: String| fs::read(&p).map_err(|e| format!("{p}: {e}"));
    let model = model.ok_or("--model required")?;
    if out.as_ref().is_some_and(|p| {
        fs::canonicalize(p).is_ok_and(|path| Some(path) == fs::canonicalize(&model).ok())
    }) {
        return Err("--out must differ from --model".into());
    }
    let want_margin = margin_override.unwrap_or((cmd == "parity") || dyn_utility);
    let model = RayEval::decode_with_margin(&load(model)?, loops, want_margin)?;
    eprintln!(
        "ray-cuda backend={BACKEND} loops={} batch={batch}",
        model.loops
    );
    match cmd.as_str() {
        "selfplay" => selfplay::run(model, sp, threads, batch, &out.ok_or("--out required")?),
        "bench" => bench::run(&model, batch, batches),
        "gtp" => {
            let budget = match (ms, game_ms) {
                (Some(_), Some(_)) => return Err("--time-ms and --game-ms are mutually exclusive".into()),
                (Some(m), None) => othello::clock::Budget::PerMove( std::time::Duration::from_millis(m) ),
                (None, Some(g)) => othello::clock::Budget::PerGame( std::time::Duration::from_millis(g) ),
                (None, None) => return Err("--time-ms or --game-ms required".into()),
            };
            gtp::serve(
                model,
                threads,
                batch,
                budget,
                log,
                harvest_bin,
                exact_empties,
                mpc,
                gpu_mcts,
                wave_mode,
                dyn_utility,
                shortlist_4ply,
                batch_dedup,
                d4_cache,
                tt_dag,
            )
            .map_err(|e| e.to_string())
        }
        "parity" => parity(&model, &load(boards.ok_or("--boards required")?)?, batch),
        _ => Err(format!("unknown command {cmd}")),
    }
}
fn main() {
    if let Err(e) = run() {
        eprintln!("ray-cuda: {e}");
        std::process::exit(2);
    }
}
