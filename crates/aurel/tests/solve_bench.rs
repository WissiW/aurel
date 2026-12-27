use std::{process::Command, sync::Mutex};

// Do not run two 16-worker races on top of each other during cargo test.
static BENCH: Mutex<()> = Mutex::new(());

#[test]
fn timed_bench_needs_no_model() {
    let out = Command::new(env!("CARGO_BIN_EXE_aurel"))
        .args(["solve-bench", "--threads", "2", "--time-ms", "1"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    for e in [16, 18, 20, 22, 24] {
        assert!(text.contains(&format!("random-{e},")));
    }
    for n in 40..=49 {
        assert!(text.contains(&format!("ffo-{n},")));
    }
    assert!(text.contains("wdl_ms,exact_ms"));
}
#[test]
fn mpc_35ms_coverage_and_accuracy() {
    let _guard = BENCH.lock().unwrap();
    let strict = std::env::var_os("RAY_MPC_SPEED_GATE").is_some();
    let mut baseline = 0;
    let suite = include_str!("../../../data/ffo40-59.txt");
    for mode in ["--no-mpc", "--mpc"] {
        let out = Command::new(env!("CARGO_BIN_EXE_aurel"))
            .args([
                "solve-bench",
                mode,
                "--threads",
                "16",
                "--time-ms",
                "35",
                "--samples",
                if strict { "32" } else { "2" },
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8(out.stdout).unwrap();
        let (mut covered, mut optimal, mut wdl, mut count, mut cuts, mut total) =
            (0, 0, 0, 0, 0, 0);
        for row in text.lines().skip(1) {
            let f: Vec<_> = row.split(',').collect();
            let e = f[1].parse::<usize>().unwrap();
            let c = f[11].parse::<u64>().unwrap();
            if e <= 20 || mode == "--no-mpc" {
                assert_eq!(c, 0);
                assert_ne!(f[10], "MPC");
            }
            if (22..=24).contains(&e) {
                total += 1;
                covered += usize::from(f[3] != "-");
            }
            cuts += c;
            if let Some(id) = f[0].strip_prefix("ffo-").filter(|s| *s != "40") {
                count += 1;
                let line = suite.lines().find(|l| l.starts_with(id)).unwrap();
                let p: Vec<_> = line.split('|').collect();
                if f[5] != "-" {
                    wdl += usize::from(
                        f[5].parse::<i32>().unwrap() == p[2].parse::<i32>().unwrap().signum(),
                    );
                }
                optimal += usize::from(p[3].split_whitespace().any(|m| m == f[7]));
            }
        }
        assert_eq!(count, 9);
        if mode == "--no-mpc" {
            baseline = covered;
        } else if strict {
            assert!(
                covered > baseline,
                "WDL completions: MPC {covered} vs exact {baseline}"
            );
        }
        println!("{mode} 35ms WDL completions 22..24={covered}/{total}; FFO41..49 optimal={optimal}/9 WDL scores={wdl}/9 cuts={cuts}");
    }
}
#[test]
fn mpc_ffo41_to_49_moves_and_wdl() {
    let _guard = BENCH.lock().unwrap();
    use othello::{
        board::{parse_square, Board},
        solver::Solver,
    };
    // Default mode, without a clock. The timed test above reports coverage
    // separately: a timed-out row cannot count as a correct choice.
    let out = Command::new(env!("CARGO_BIN_EXE_aurel"))
        .args(["solve-bench", "--threads", "16"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    let (mut count, mut optimal, mut margins, mut correct) = (0, 0, 0, 0);
    let mut selective = 0;
    for line in include_str!("../../../data/ffo40-59.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .skip(1)
        .take(9)
    {
        let p: Vec<_> = line.split('|').collect();
        let row = text
            .lines()
            .find(|s| s.starts_with(&format!("ffo-{},", p[0])))
            .unwrap();
        println!("{row}");
        let f: Vec<_> = row.split(',').collect();
        let expected = p[2].parse::<i32>().unwrap();
        // Enabling selective search need not cause a cut (e.g. FFO #42).
        if f[11] == "0" {
            assert_eq!(f[10], "Exact");
            assert_eq!(f[6].parse::<i32>().unwrap(), expected);
        } else if f[10] == "ExactRetry" {
            assert_eq!(f[6].parse::<i32>().unwrap(), expected);
        } else {
            assert_eq!(f[10], "MPC");
            selective += 1;
        }
        let best = p[3].split_whitespace().any(|sq| sq == f[7]);
        let b = Board::parse(p[1]).unwrap();
        let sq = parse_square(f[7]).unwrap();
        assert_ne!(b.moves() & (1 << sq), 0);
        let actual = if best {
            expected
        } else {
            -Solver::new(22, 16, 64).solve(b.play(sq)).score
        };
        optimal += usize::from(best);
        margins += usize::from(f[6].parse::<i32>().unwrap() == expected);
        correct += usize::from(expected.signum() == actual.signum());
        assert_eq!(f[5].parse::<i32>().unwrap(), expected.signum());
        count += 1;
    }
    println!("FFO 41-49 MPC optimal={optimal}/{count} WDL moves={correct}/{count} margins={margins}/{count}");
    assert!(selective > 0);
    assert_eq!((count, correct), (9, 9));
}
