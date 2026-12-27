//! Timing includes both proof phases. No model initialization or file I/O on the clock.
use othello::board::{bits, square_name, Board};
use std::time::Duration;

pub fn positions() -> Vec<(String, Board)> {
    let mut boards = Vec::new();
    let mut seed = 0x56a2_b01e_38d2_e645u64;
    for e in [16, 18, 20, 22, 24] {
        boards.push((format!("random-{e}"), random(&mut seed, e)));
    }
    for line in include_str!("../../../data/ffo40-59.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .take(10)
    {
        let mut fields = line.split('|');
        boards.push((
            format!("ffo-{}", fields.next().unwrap()),
            Board::parse(fields.next().unwrap()).unwrap(),
        ));
    }
    boards
}

pub(crate) fn random(seed: &mut u64, e: u32) -> Board {
    loop {
        let mut b = Board::START;
        while b.empty_count() > e && !b.is_over() {
            if b.moves() == 0 {
                b = b.pass();
                continue;
            }
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            b = b.play(
                bits(b.moves())
                    .nth((*seed % b.moves().count_ones() as u64) as usize)
                    .unwrap(),
            );
        }
        if !b.is_over() {
            return b;
        }
    }
}

pub fn run(threads: usize, ms: Option<u64>, mpc: bool, samples: usize) -> Result<(), String> {
    println!("board,empties,threads,wdl_ms,exact_ms,wdl,score,best,nodes,mnps,source,mpc_cuts");
    let table = crate::fast_solver::FastSolver::new(mpc);
    let mut boards = positions();
    // Paired, deterministic extra sample. Keep the original CSV rows unchanged.
    let mut seed = 0x8e3d_7463_963b_e089;
    for i in 0..samples {
        for e in 22..=24 {
            boards.push((format!("extra-{e}-{i}"), random(&mut seed, e)));
        }
    }
    for (name, b) in boards {
        let r = table.solve(b, threads, ms.map(Duration::from_millis));
        let [wt, et] = r.times();
        let wdl = r.wdl();
        let exact = r.exact();
        let nodes = r.nodes.load(std::sync::atomic::Ordering::Relaxed);
        let elapsed = et
            .or_else(|| ms.map(Duration::from_millis))
            .unwrap_or_else(|| r.elapsed());
        let time = |t: Option<Duration>| {
            t.map_or("-".into(), |v| format!("{:.3}", v.as_secs_f64() * 1000.))
        };
        println!(
            "{name},{},{threads},{},{},{},{},{},{nodes},{:.2},{},{}",
            b.empty_count(),
            time(wt),
            time(et),
            wdl.map_or("-".into(), |w| w.score.signum().to_string()),
            exact.map_or("-".into(), |v| v.score.to_string()),
            exact
                .or(wdl)
                .and_then(|s| s.best)
                .map_or("-".into(), square_name),
            nodes as f64 / elapsed.as_secs_f64() / 1e6,
            if wdl.is_none() {
                "Timeout"
            } else if r.retried {
                "ExactRetry"
            } else if r.selective() {
                "MPC"
            } else if exact.is_some() {
                "Exact"
            } else {
                "WDL"
            },
            r.cuts.load(std::sync::atomic::Ordering::Relaxed)
        );
    }
    Ok(())
}
