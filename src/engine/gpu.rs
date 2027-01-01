//! What commands and the server need of a GPU, or of the CPU in its place, beside the operations of a model.
use super::compute::bad;
use crate::{
    gpu::DeviceSpec,
    gpu_options::{Filters, Sampling},
    profile::Spent,
    vision::encoder::Eyes,
};
use std::io::Result;

/// What several GPUs share of a model: the option `--split`, such as `all`, `experts` or `matrices:3,1`.
#[derive(Clone, Debug, PartialEq)]
pub struct Split {
    /// Each has some rows of the large matrices. That saves memory on the first one, but all wait for each product.
    pub matrices: bool,
    /// Each GPU has the experts of some layers, whatever its backend. Otherwise they are on the first or in RAM.
    pub experts: bool,
    /// How much of the matrices each of them gets, in any unit. Without them all get the same.
    pub shares: Vec<f64>,
}
impl Default for Split {
    fn default() -> Self {
        Self { matrices: true, experts: true, shares: vec![] }
    }
}
impl Split {
    /// Optional capacity heuristic for callers that prefer sharing only the experts, if the `dense` bytes beside them leave a third of the `free` ones of the first GPU to
    /// keys, values and passes. Each product of a shared matrix has to go to the other GPUs and back, which is worth it only for
    /// the room. `None`: a model without experts.
    pub fn fitting(dense: Option<u64>, free: u64) -> Self {
        Self { matrices: dense.is_none_or(|n| n > free / 3 * 2), ..Self::default() }
    }
}
impl std::str::FromStr for Split {
    type Err = std::io::Error;
    fn from_str(s: &str) -> Result<Self> {
        let (what, shares) = s.split_once(':').map_or((s, None), |(what, shares)| (what, Some(shares)));
        let (matrices, experts) = match what.trim() {
            "all" => (true, true),
            "matrices" => (true, false),
            "experts" => (false, true),
            _ => return Err(bad("--split takes all, matrices or experts, and shares after a colon, such as matrices:3,1")),
        };
        if shares.is_some() && !matrices {
            return Err(bad("--split experts takes no shares: each GPU gets as many experts as fit in its free memory"));
        }
        let of = |s: &str| s.trim().parse().map_err(|_| bad("the shares in --split are numbers, such as matrices:3,1"));
        Ok(Self { matrices, experts, shares: shares.map_or(Ok(vec![]), |s| s.split(',').map(of).collect())? })
    }
}

pub trait Gpu: Eyes + 'static {
    /// Its name in options and reports.
    const NAME: &'static str;
    /// Whether it can say what its time goes to.
    const TIMED: bool;
    /// Whether it works in the RAM of the computer, beside the experts and chats there.
    const HOST: bool = false;
    /// Opened GPUs that work as one. Clones share them.
    type Team: Clone;
    /// The filters of one reply, with what they have to remember.
    type Processor;

    /// `shares`: how much of the large matrices each of them gets. Without them all get the same.
    fn open(gpus: &[i32], shares: &[f64]) -> Result<Self::Team>;
    /// Opens a team that may span multiple backends (e.g. `0:cuda,0:vulkan`).
    fn open_specs(specs: &[DeviceSpec], split: &Split) -> Result<Self::Team>;
    /// Calibrate unweighted matrix shares. When `dense` exceeds the lead GPU's comfortable budget,
    /// keep enough peer share to offload the excess while skipping small matrices.
    fn tune_matrices(_team: &mut Self::Team, _dense: Option<u64>) -> Result<()> { Ok(()) }
    /// Free bytes of each of them.
    fn free(team: &Self::Team) -> Result<Vec<u64>>;
    /// `limit`: the most bytes of experts on each of them.
    fn on(team: Self::Team, limit: usize) -> Self;

    /// The name of the first GPU, if the driver interface says it.
    fn device(&self) -> Option<String> {
        None
    }
    /// All bytes of the first GPU, and those that are free.
    fn space(&self) -> Result<[u64; 2]>;
    /// Bytes in use on each GPU, and those of slots for experts.
    fn used(&self) -> Vec<[usize; 2]>;
    /// Experts on the GPUs, and the slots for them.
    fn resident(&self) -> (usize, usize);
    /// The part of the other experts that the CPU ran, if somebody counts them.
    fn cpu_frac(&self) -> Option<f64> {
        None
    }
    /// Warm-up and multi-GPU splitting calibration lines for server startup output.
    fn calibration(&self) -> Vec<String> {
        Vec::new()
    }
    /// Waits for all work so far.
    fn finish(&self) -> Result<()>;
    /// Starts to time all work, or ends that. What each GPU did since the last call.
    fn timelines(&self, on: bool) -> Result<Vec<Vec<Spent>>> {
        if on { Err(bad("this backend cannot time its work")) } else { Ok(vec![]) }
    }
    fn is_timed(&self) -> bool {
        false
    }

    /// What `sample` needs for these filters. Nothing if they change nothing.
    fn processor(&self, vocab: usize, options: &Filters) -> Result<Option<Self::Processor>>;
    /// The next token of each reply, from its scores.
    fn sample(&self, on: &mut [(&mut Option<Self::Processor>, Self::Row, Sampling)]) -> Result<Vec<u32>>;
}

/// What a chunk of a prompt of any length needs, for the parts of it that take turns.
pub(crate) const ONCE: usize = 40 << 20;
/// Bytes that a chunk of `n` rows needs, of `row` bytes each. More than measured, as the memory pools have gaps.
pub(crate) fn chunk_bytes(n: usize, row: usize) -> usize {
    ONCE + n * (row / 2 * 3)
}
/// The longest chunk that leaves the experts a third of the `shared` bytes. With fewer in VRAM, the units of a pass run in
/// many small groups, which costs more than a longer chunk saves.
pub(crate) fn chunk_beside_experts(shared: usize, row: usize) -> usize {
    const STEP: usize = 512;
    let rows = (shared / 3 * 2).saturating_sub(ONCE) / (row / 2 * 3).max(1);
    (rows / STEP * STEP).max(STEP)
}

pub(crate) const LEAST: usize = 4 << 20;
const ROWS: usize = 64;
/// The rows of each GPU. All but the last end at a multiple of `ROWS`, and the first one has some.
pub(crate) fn cut(rows: usize, shares: &[f64]) -> Vec<usize> {
    let all: f64 = shares.iter().sum();
    let (mut sum, mut at) = (0.0, 0);
    let mut parts: Vec<usize> = shares.iter().enumerate().map(|(i, share)| {
        sum += share;
        let end = ((rows as f64 * sum / all / ROWS as f64).round() as usize * ROWS).clamp(if i == 0 { ROWS } else { at }, rows.max(ROWS)).min(rows);
        let n = end - at;
        at = end;
        n
    }).collect();
    // The rest, after rounding, goes to the last one that has a share.
    let last = shares.iter().rposition(|&s| s > 0.0).unwrap_or(0);
    parts[last] += rows - at;
    parts
}

/// The GPU of each layer, whose experts take `layers` bytes, with `room` bytes on each GPU: the first one if it has room for
/// all, as the others need copies of the inputs. Else each GPU serves as large a part of its layers as the others. `able`: whether
/// a GPU has kernels for the experts of a layer.
pub(crate) fn homes(layers: &[usize], room: &[usize], able: impl Fn(usize, usize) -> bool) -> Vec<usize> {
    let mut taken = vec![0usize; room.len()];
    if layers.iter().sum::<usize>() <= room[0] && (0..layers.len()).all(|l| layers[l] == 0 || able(0, l)) {
        return vec![0; layers.len()];
    }
    layers.iter().enumerate().map(|(l, &n)| {
        let full = |i: &usize| (taken[*i] + n) as f64 / room[*i] as f64;
        let best = (0..room.len()).filter(|&i| room[i] > 0 && able(i, l)).min_by(|a, b| full(a).total_cmp(&full(b))).unwrap_or(0);
        taken[best] += n;
        best
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::Split;

    #[test]
    fn matrices_are_shared_only_for_their_room() {
        let shares = |dense, free| Split::fitting(dense, free).matrices;
        assert!(!shares(Some(4), 6) && shares(Some(5), 6) && shares(None, 6) && shares(Some(1), 0));
        assert!(Split::fitting(Some(4), 6).experts);
    }
}
