//! The machine under the kernels: CPU features (`cpu`), vector loads and stores (`simd`), loops over the threads
//! (`parallel`) and memory that threads fill for others (`pool`).
//!
//! The crate denies `unsafe`. Of the modules in use here, two allow it, once each: `cpu`, to enter a kernel after
//! checking the CPU, and `parallel`, to lend a loop's body to threads that outlive it. The modules marked below have no
//! user in the build.
#[cfg(target_arch = "x86_64")]
pub mod cpu;
#[allow(unsafe_code)] // Unused.
pub mod floats;
#[allow(unsafe_code)] // Unused.
pub mod os;
#[allow(unsafe_code)] // Unused.
pub mod own;
pub mod parallel;
pub mod pool;
#[cfg(target_arch = "x86_64")]
pub mod simd;

#[cfg(feature = "portable-simd")]
#[allow(unsafe_code)] // `vectors::kernel`, unused.
pub mod vectors;
