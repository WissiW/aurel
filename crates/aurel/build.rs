fn main() {
    #[cfg(feature = "cuda")]
    compile_cuda();
}

#[cfg(feature = "cuda")]
fn compile_cuda() {
    use std::{env, path::PathBuf, process::Command};
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let cuda = PathBuf::from(
        env::var_os("CUDA_PATH")
            .or_else(|| env::var_os("CUDA_HOME"))
            .unwrap_or_else(|| "/usr/local/cuda".into()),
    );
    for f in ["ray.cu", "ray.h", "ray_loop.cuh", "carbon_r2.cuh", "carbon_tc.cuh", "gpu_mcts.cuh"] {
        println!("cargo:rerun-if-changed={f}");
    }
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CARBON_TC_MIN_BLOCKS");

    let arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_120".to_string());
    let min_blocks = env::var("CARBON_TC_MIN_BLOCKS").unwrap_or_else(|_| "4".to_string());
    let arch_flag = format!("-arch={arch}");
    let min_blocks_def = format!("-DCARBON_TC_MIN_BLOCKS={min_blocks}");

    if cfg!(windows) {
        let ok = Command::new(cuda.join("bin/nvcc.exe"))
            .args(["-lib", "-O3", "-std=c++17", &arch_flag, "-Xcompiler=/MD", "-Xptxas=-v", &min_blocks_def, "ray.cu", "-o"])
            .arg(dir.join("ray.lib"))
            .status()
            .expect("nvcc.exe");
        assert!(ok.success(), "nvcc failed");
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-search=native={}", cuda.join("lib/x64").display());
        println!("cargo:rustc-link-lib=static=ray");
        println!("cargo:rustc-link-lib=dylib=cudart");
    } else {
        let obj = dir.join("ray.o");
        let lib = dir.join("libray.a");
        let ok = Command::new(cuda.join("bin/nvcc"))
            .args(["-c", "-O3", "-std=c++17", &arch_flag, "-Xcompiler=-fPIC", "-Xptxas=-v", &min_blocks_def, "ray.cu", "-o"])
            .arg(&obj)
            .status()
            .expect("nvcc");
        assert!(ok.success(), "nvcc failed");
        let ar = Command::new("ar").args(["crus"]).arg(&lib).arg(&obj).status().expect("ar");
        assert!(ar.success(), "ar failed");
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-search=native={}", cuda.join("lib64").display());
        println!("cargo:rustc-link-lib=static=ray");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
