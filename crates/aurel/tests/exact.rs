//! Single position by default. RAY_FFO=1 repeats #40..49 with one and all cores.
use othello::{
    board::{square_name, Board},
    solver::Solver,
};
use std::time::Instant;

#[test]
fn exact_solver_ffo() {
    let full = std::env::var_os("RAY_FFO").is_some();
    let cores = std::thread::available_parallelism().unwrap().get();
    let counts = if full { vec![1, cores] } else { vec![16] };
    let suite = include_str!("../../../data/ffo40-59.txt");
    for threads in counts {
        let mut nodes = 0;
        let mut seconds = 0.;
        let mut count = 0;
        for line in suite
            .lines()
            .filter(|s| !s.starts_with('#'))
            .take(if full { 10 } else { 1 })
        {
            let fields: Vec<_> = line.split('|').collect();
            let b = Board::parse(fields[1]).unwrap();
            let solver = Solver::new(22, threads, 64);
            let t = Instant::now();
            let result = solver.solve(b);
            seconds += t.elapsed().as_secs_f64();
            nodes += result.nodes;
            assert_eq!(
                result.score,
                fields[2].parse::<i32>().unwrap(),
                "FFO {}",
                fields[0]
            );
            let mv = square_name(result.best.unwrap());
            assert!(
                fields[3].split_whitespace().any(|s| s == mv),
                "FFO {}: {mv}",
                fields[0]
            );
            count += 1;
        }
        assert_eq!(count, if full { 10 } else { 1 });
        println!(
            "FFO: {count} positions {threads} threads {seconds:.3}s {nodes} nodes {:.2} Mnodes/s",
            nodes as f64 / seconds / 1e6
        );
    }
}
