mod common;
use othello::{
    board::{parse_square, square_name, Board},
    naive::NaiveBoard,
};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    process::{Command, Stdio},
};

#[test]
fn gtp_full_game() {
    play(20, false);
}

#[test]
fn strict_35ms_game() {
    play(35, true);
}

fn play(ms: u64, strict: bool) {
    static CLOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = CLOCK.lock().unwrap();
    let path = std::env::temp_dir().join(format!("aurel-game-{ms}-{}", std::process::id()));
    let model = path.with_extension("q8");
    let log = path.with_extension("search");
    fs::write(&model, common::fixture(24, 8)).unwrap();
    let _ = fs::remove_file(&log);
    let mut command = Command::new(env!("CARGO_BIN_EXE_aurel"));
    if strict {
        command.args(["gtp", "--exact-empties", "24"]);
    } else {
        command.arg("gtp");
    }
    let mut child = command
        .args([
            "--threads",
            "16",
            "--batch",
            "84",
            "--time-ms",
            &ms.to_string(),
            "--model",
        ])
        .arg(&model)
        .arg("--log")
        .arg(&log)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut send = child.stdin.take().unwrap();
    let mut replies = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut timing = Vec::new();
    let mut ask = |command: &str| {
        let t = std::time::Instant::now();
        writeln!(send, "{command}").unwrap();
        let line = replies.next().expect("GTP reply").unwrap();
        assert!(replies.next().unwrap().unwrap().is_empty());
        if command.starts_with("genmove") {
            timing.push(t.elapsed().as_secs_f64() * 1000.);
        }
        assert!(line.starts_with('='), "{command}: {line}");
        line[1..].trim().to_string()
    };
    assert_eq!(ask("name"), "ray-cuda");
    assert!(!ask("version").is_empty());
    ask("boardsize 8");
    ask("clear_board");
    let mut b = Board::START;
    let mut naive = NaiveBoard::start();
    let mut side = 0;
    let mut count = 0;
    while !b.is_over() {
        let c = ["b", "w"][side];
        side ^= 1;
        let moves = naive.moves();
        let mask = moves.iter().fold(0u64, |m, (y, x)| m | 1 << (y * 8 + x));
        assert_eq!(mask, b.moves());
        if moves.is_empty() {
            assert_eq!(ask(&format!("genmove {c}")), "pass");
            b = b.pass();
            naive = naive.pass();
            continue;
        }
        let sq = if b.empty_count() > 56 {
            let sq = b.moves().trailing_zeros();
            ask(&format!("play {c} {}", square_name(sq)));
            sq
        } else {
            count += 1;
            parse_square(&ask(&format!("genmove {c}"))).unwrap()
        };
        assert_ne!(mask & (1u64 << sq), 0);
        b = b.play(sq);
        naive = naive.play(sq as usize / 8, sq as usize % 8);
    }
    assert_eq!(b.final_score(), naive.final_score());
    assert_eq!(ask("genmove b"), "pass");
    ask("quit");
    assert!(child.wait().unwrap().success());
    let records = fs::read_to_string(&log).unwrap();
    assert_eq!(records.lines().count(), count);
    assert!(records.contains("\"source\":\"Tree\""));
    assert!(records.contains("\"source\":\"Exact("));
    assert!(records.lines().all(|line| line.contains("\"solve_ms\":")));
    if strict {
        let late = timing.iter().filter(|&&t| t > ms as f64).count();
        let max = timing.iter().cloned().fold(0., f64::max);
        println!(
            "GTP {} replies, max {max:.3} ms, {late} strict overruns",
            timing.len()
        );
        for row in records
            .lines()
            .filter(|r| (18..=24).any(|e| r.contains(&format!(r#""empties":{e},"#))))
        {
            println!("{row}");
        }
        assert_eq!(late, 0, "max {max} ms");
    }
    fs::remove_file(model).unwrap();
    fs::remove_file(log).unwrap();
}
