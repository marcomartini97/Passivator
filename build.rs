//! Builds the cuda backend if this machine can, unless the feature `cpu` is on. The code asks for it with `cfg(backend = "cuda")`.
use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

/// The commit of cuda-rust whose Oxide compiler the kernels are developed with, as in README.md.
const OXIDE: &str = "92b68869333f8dc16146657942d95db292932b78";

/// The driver library to link with.
fn driver() -> Option<PathBuf> {
    let set = ["LIBRARY_PATH", "LD_LIBRARY_PATH"].into_iter().filter_map(env::var_os);
    let mut dirs: Vec<PathBuf> = set.flat_map(|v| env::split_paths(&v).collect::<Vec<_>>()).collect();
    dirs.extend(["/usr/lib", "/usr/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/local/lib", "/usr/lib/wsl/lib"].map(PathBuf::from));
    dirs.into_iter().map(|d| d.join("libcuda.so")).find(|p| p.exists())
}
/// The compiler of the kernels.
fn oxide() -> Option<PathBuf> {
    let path = Path::new(&env::var_os("HOME")?).join(".cargo/cuda-oxide/librustc_codegen_cuda.so");
    path.exists().then_some(path)
}
fn main() {
    println!("cargo:rustc-check-cfg=cfg(backend, values(\"cuda\"))");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=kernels");
    let found = [("libcuda.so", driver()), ("the Oxide compiler", oxide())];
    for path in found.iter().filter_map(|(_, p)| p.as_ref()) {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    let missing: Vec<_> = found.iter().filter(|(_, p)| p.is_none()).map(|(name, _)| *name).collect();
    if !cfg!(feature = "cpu") && !missing.is_empty() {
        println!("cargo:warning=built without the cuda backend, as {} was not found", missing.join(" and "));
    }
    if !cfg!(feature = "cpu") && missing.is_empty() {
        // Oxide writes its commit beside the compiler, but not after every kind of setup.
        let commit = oxide().map(|p| p.with_file_name("source-rev.txt"));
        if let Some(commit) = commit.as_ref().filter(|p| p.exists()) {
            println!("cargo:rerun-if-changed={}", commit.display());
        }
        match commit.and_then(|p| std::fs::read_to_string(p).ok()) {
            Some(c) if c.trim() == OXIDE => {}
            Some(c) => println!("cargo:warning=the Oxide compiler is of commit {}, but the kernels are developed with {OXIDE}", c.trim()),
            None => println!("cargo:warning=the commit of the Oxide compiler is unknown. The kernels are developed with {OXIDE}"),
        }
        let built = Command::new("sh").arg("kernels/build.sh").status().expect("start Oxide").success();
        assert!(built, "the kernels did not compile. --features cpu builds without the cuda backend");
        println!("cargo:rustc-cfg=backend=\"cuda\"");
    }
}
