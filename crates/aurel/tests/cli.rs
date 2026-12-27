mod common;
use std::{
    fs,
    io::Write,
    process::{Command, Stdio},
};
fn cli(name: &str) -> Command {
    let path = std::env::temp_dir().join(format!("aurel-{name}-{}.q8", std::process::id()));
    fs::write(&path, common::fixture(24, 8)).unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_aurel"));
    cmd.arg(name)
        .arg("--model")
        .arg(path)
        .args(["--loops", "2", "--batch", "64"]);
    cmd
}
#[test]
fn warmed_benchmark_has_all_rates() {
    let out = cli("bench").args(["--batches", "2"]).output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    for key in ["evals/s", "us/eval", "us/batch", "batch=64", "batches=2"] {
        assert!(text.contains(key), "{text}");
    }
}
#[test]
fn gtp_search_with_ids_rejects_illegal_pass_and_logs() {
    let log = std::env::temp_dir().join(format!("aurel-search-{}.jsonl", std::process::id()));
    let _ = fs::remove_file(&log);
    let mut child = cli("gtp")
        .args(["--threads", "16", "--time-ms", "80", "--log"])
        .arg(&log)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"1 protocol_version\n2 boardsize 8\n3 clear_board\n4 play B pass\n5 genmove B\n6 known_command genmove\n7 quit\n").unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap().to_ascii_lowercase();
    for expected in ["=1 2", "?4 illegal pass", "=6 true", "=7"] {
        assert!(text.contains(expected), "{text}");
    }
    assert!(
        ["d3", "c4", "e6", "f5"]
            .iter()
            .any(|sq| text.contains(&format!("=5 {sq}"))),
        "{text}"
    );
    let log = fs::read_to_string(log).unwrap();
    assert_eq!(log.lines().count(), 1);
    assert!(log.contains("\"empties\":60"));
}
