//! Builds the cuda and vulkan backends, each if this machine can. The CPU is always there. The code asks for them with
//! `cfg(backend = "cuda")` and `cfg(backend = "vulkan")`. Which one runs is chosen when the program starts.
use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

/// The commit of cuda-rust whose Oxide compiler the kernels are developed with, as in README.md.
const OXIDE: &str = "92b68869333f8dc16146657942d95db292932b78";

/// A driver library of this machine, by its names on Windows and elsewhere. A program for Windows that is built elsewhere gets the
/// backends for which that machine has a driver.
fn driver([windows, other]: [&'static str; 2]) -> (&'static str, Option<PathBuf>) {
    if cfg!(windows) {
        let path = env::var_os("SystemRoot").map(|r| Path::new(&r).join("System32").join(windows));
        return (windows, path.filter(|p| p.exists()));
    }
    (other, library(other))
}
fn library(name: &str) -> Option<PathBuf> {
    let set = ["LIBRARY_PATH", "LD_LIBRARY_PATH"].into_iter().filter_map(env::var_os);
    let mut dirs: Vec<PathBuf> = set.flat_map(|v| env::split_paths(&v).collect::<Vec<_>>()).collect();
    dirs.extend(["/usr/lib", "/usr/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/local/lib", "/usr/lib/wsl/lib"].map(PathBuf::from));
    dirs.into_iter().map(|d| d.join(name)).find(|p| p.exists())
}
/// Whether all kernels are there already, compiled on another machine. Oxide needs Linux.
fn compiled() -> bool {
    let script = std::fs::read_to_string("kernels/build.sh").unwrap_or_default();
    let mut names = script.lines().filter_map(|l| l.strip_prefix("start ")?.split(' ').next()).peekable();
    names.peek().is_some() && names.all(|n| Path::new("target/oxide").join(n).join(format!("{n}.ptx")).exists())
}
/// The compiler of the kernels.
fn oxide() -> Option<PathBuf> {
    let path = Path::new(&env::var_os("HOME")?).join(".cargo/cuda-oxide/librustc_codegen_cuda.so");
    path.exists().then_some(path)
}
/// Whether all that a backend needs is there. If not, a warning says what is missing.
fn complete(backend: &str, needs: &[(&str, Option<PathBuf>)]) -> bool {
    for path in needs.iter().filter_map(|(_, p)| p.as_ref()) {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    let missing: Vec<_> = needs.iter().filter(|(_, p)| p.is_none()).map(|(name, _)| *name).collect();
    if !missing.is_empty() {
        println!("cargo:warning=built without the {backend} backend, as {} was not found", missing.join(" and "));
    }
    missing.is_empty()
}
fn main() {
    println!("cargo:rustc-check-cfg=cfg(backend, values(\"cuda\", \"vulkan\"))");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=kernels");
    if complete("vulkan", &[driver(["vulkan-1.dll", "libvulkan.so"])]) {
        println!("cargo:rustc-cfg=backend=\"vulkan\"");
    }
    let cuda = driver(["nvcuda.dll", "libcuda.so"]);
    if cfg!(windows) {
        // It must be there for Cargo to see when the kernels arrive.
        let _ = std::fs::create_dir_all("target/oxide");
        println!("cargo:rerun-if-changed=target/oxide");
        let kernels = compiled().then(|| PathBuf::from("target/oxide"));
        if complete("cuda", &[cuda, ("target/oxide with the kernels from a build on Linux", kernels)]) {
            println!("cargo:rustc-cfg=backend=\"cuda\"");
        }
    } else if complete("cuda", &[cuda, ("the Oxide compiler", oxide())]) {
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
        assert!(built, "the kernels did not compile");
        println!("cargo:rustc-cfg=backend=\"cuda\"");
    }
}
