//! Opt in automatically on a training checkout, but allow a Rust-only checkout.
#[test]
fn pytorch_rayloop_and_gate_100_boards() {
    use std::{path::Path, process::Command};
    let root = Path::new("../..");
    let python = root.join(if cfg!(windows) {
        ".venv/Scripts/python.exe"
    } else {
        ".venv/bin/python"
    });
    let labels = root.join("data/labels/test_v1.npz");
    if !labels.exists() || (!python.exists() && std::env::var_os("RAY_PYTHON").is_none()) {
        eprintln!("PyTorch parity requires test_v1.npz and .venv or RAY_PYTHON");
        return;
    }
    let mut cmd = Command::new(std::env::var_os("RAY_PYTHON").unwrap_or_else(|| python.into()));
    cmd.args([
        "-B",
        "test_parity.py",
        "--exe",
        env!("CARGO_BIN_EXE_aurel"),
    ]);
    if !cfg!(feature = "cuda") {
        cmd.arg("--cpu");
    }
    assert!(cmd.status().unwrap().success());
}
