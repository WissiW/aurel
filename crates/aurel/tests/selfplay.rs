mod common;
use std::{fs, process::Command};

fn generate(threads: &str, seed: &str) -> Vec<u8> {
    let base = std::env::temp_dir().join(format!("aurel-sp-{}-{threads}-{seed}", std::process::id()));
    let model = base.with_extension("q8");
    let output = base.with_extension("bin");
    fs::write(&model, common::fixture(24, 8)).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_aurel"))
        .args(["selfplay", "--model"])
        .arg(&model)
        .args([
            "--loops",
            "1",
            "--games",
            "4",
            "--playouts",
            "8",
            "--batch",
            "7",
            "--threads",
            threads,
            "--seed",
            seed,
            "--temp-plies",
            "10",
            "--exact-empties",
            "6",
            "--out",
        ])
        .arg(&output)
        .output()
        .unwrap();
    fs::remove_file(model).unwrap();
    let log = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "{log}");
    assert!(
        log.contains("4/4 positions=") && log.contains("rate=") && log.contains("elapsed="),
        "{log}"
    );
    assert!(
        log.contains("evals/launch=") && log.contains("evals/s="),
        "{log}"
    );
    assert!(result.stdout.is_empty());
    let data = fs::read(&output).unwrap();
    fs::remove_file(output).unwrap();
    data
}

#[test]
fn four_game_cli_writes_counted_records_in_seed_order() {
    let bytes = generate("4", "321");
    assert_eq!(&bytes[..12], b"RAYSPv01\x01\0\0\0");
    let n = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    assert!((4..=240).contains(&n));
    assert_eq!(bytes.len(), 16 + n * 280);
    let mut starts = 0;
    let mut soft = 0;
    for row in bytes[16..].as_chunks::<280>().0 {
        let board = othello::board::Board {
            own: u64::from_le_bytes(row[..8].try_into().unwrap()),
            opp: u64::from_le_bytes(row[8..16].try_into().unwrap()),
        };
        starts += usize::from(board == othello::board::Board::START);
        assert_eq!(board.own & board.opp, 0);
        let legal = board.moves();
        assert_ne!(legal, 0);
        let floats = row[16..].as_chunks::<4>().0;
        let q = f32::from_le_bytes(floats[0]);
        let z = f32::from_le_bytes(floats[1]);
        assert!(q.is_finite() && q.abs() <= 64. && z.is_finite() && z.abs() <= 64.);
        let mut sum = 0.;
        let mut best = 0.0f32;
        for (sq, &x) in floats[2..].iter().enumerate() {
            let p = f32::from_le_bytes(x);
            assert!((0.0..=1.).contains(&p));
            if legal & (1 << sq) == 0 {
                assert_eq!(p, 0.);
            }
            sum += p;
            best = best.max(p);
        }
        assert!((sum - 1.).abs() < 1e-5);
        if board.empty_count() <= 6 {
            assert_eq!(best, 1.);
            assert_eq!(q, z);
        }
        soft += usize::from(best < 1.);
    }
    assert_eq!(starts, 4);
    assert!(soft > 0);
    assert!(bytes == generate("1", "321"));
    assert!(bytes != generate("4", "322"));
}
