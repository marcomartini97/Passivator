#![cfg_attr(feature = "portable-simd", feature(portable_simd, f16))]
#![deny(unsafe_code)]
//! Model indexing, placement, CPU fast path and optional CUDA execution.
pub mod cpu;
#[path = "files/basalt.rs"]
pub mod basalt;
#[path = "files/gguf.rs"]
pub mod gguf;
#[path = "files/json_pull.rs"]
mod json_pull;
#[path = "files/shared.rs"]
pub mod shared;
#[path = "files/folder.rs"]
mod folder;
#[path = "files/shards.rs"]
pub mod shards;
#[path = "files/safetensors.rs"]
pub mod safetensors;
#[path = "files/rows.rs"]
pub mod rows;
#[path = "files/dirs.rs"]
pub mod dirs;
#[path = "files/zstd.rs"]
pub mod zstd;
#[path = "files/sha256.rs"]
pub mod sha256;
#[path = "files/strata_fmt/mod.rs"]
pub mod strata;
pub mod engine;
pub mod experts;
pub mod models;
pub mod quant;
pub mod sys;
pub mod tensor;
pub mod vision;
#[cfg(backend = "cuda")]
pub mod gpu;

#[derive(Debug, PartialEq, Eq)]
pub struct Placement {
    pub device_bytes: u64,
    pub host_bytes: u64,
}

/// Estimate a split assuming weights can be divided at any byte boundary.
/// Returns None if the requested reserve exceeds available device memory.
pub fn plan_weights(weights: u64, free_device: u64, reserve: u64) -> Option<Placement> {
    let budget = free_device.checked_sub(reserve)?;
    let device_bytes = weights.min(budget);
    Some(Placement {
        device_bytes,
        host_bytes: weights - device_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_after_reserving_memory() {
        assert_eq!(
            plan_weights(24, 16, 2),
            Some(Placement {
                device_bytes: 14,
                host_bytes: 10
            })
        );
    }

    #[test]
    fn rejects_impossible_reserve() {
        assert_eq!(plan_weights(20, 2, 3), None);
    }

    #[test]
    fn accounts_for_every_byte() {
        for weights in [0, 1, 10, u64::MAX] {
            for (free, reserve) in [(0, 0), (10, 10), (10, 1), (u64::MAX, 0)] {
                let plan = plan_weights(weights, free, reserve).unwrap();
                assert_eq!(plan.device_bytes + plan.host_bytes, weights);
                assert!(plan.device_bytes <= free - reserve);
                assert!(plan.host_bytes == 0 || plan.device_bytes == free - reserve);
            }
        }
    }
}

pub mod flame;
#[cfg(backend = "cuda")]
pub mod generation;
#[cfg(backend = "cuda")]
#[path = "models/qwen3.rs"]
pub mod qwen3;

pub mod tokenizer;

#[cfg(backend = "cuda")]
pub mod api;
