//! Independent `std`-only CPU fast path.
pub mod compute;
pub mod device;
pub mod attention;
pub mod memory;
pub mod ops;
pub mod packed;
mod plain;
pub mod quant;
pub mod low_bits;
#[cfg(target_arch = "x86_64")]
mod rows;
pub mod image;
pub mod kv;
pub mod latent;
pub mod matrix;
pub mod recurrent;
pub mod sparse;
mod decode;
mod tables;
