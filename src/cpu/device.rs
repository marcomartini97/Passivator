//! The CPU as the device of commands and the server, where `engine::gpu::Gpu` otherwise is a card.
use super::{compute::Cpu, memory};
use crate::{
    engine::{compute::{bad, highest}, gpu::{Gpu, Split}},
    gpu::DeviceSpec,
    gpu_options::{Filters, Sampling},
};
use std::io::Result;

/// The formulas of the kernels, so that a seed gives the same tokens as on a GPU.
#[allow(dead_code)]
#[path = "../../kernels/src/math.rs"]
mod math;

impl math::Real for f32 {
    fn number(self, value: f32) -> f32 {
        value
    }
    fn exp2(self) -> f32 {
        f32::exp2(self)
    }
    fn log2(self) -> f32 {
        f32::log2(self)
    }
    fn rsqrt(self) -> f32 {
        1.0 / self.sqrt()
    }
    fn cos_sin(self) -> (f32, f32) {
        (self.cos(), self.sin())
    }
    fn greater(self, other: f32, yes: f32, no: f32) -> f32 {
        if self > other { yes } else { no }
    }
}

/// The filters of a reply, and how often it has had each token.
pub struct Processor {
    settings: Filters,
    counts: Vec<u32>,
}
impl Processor {
    fn apply(&self, scores: &mut [f32], temperature: f32) -> Result<()> {
        let Filters { top_p, presence, frequency, ref bias } = self.settings;
        if scores.len() != self.counts.len() {
            return Err(bad("vocabulary size changed"));
        }
        for &(id, b) in bias {
            scores[id as usize] += b;
        }
        for (x, &n) in scores.iter_mut().zip(&self.counts).filter(|(_, n)| **n > 0) {
            *x -= frequency * n as f32 + presence;
        }
        if temperature > 0.0 && top_p < 1.0 {
            nucleus(scores, temperature, f64::from(top_p));
        }
        Ok(())
    }
}
/// Leaves the likeliest tokens that together have at least the part `p` of the probability. Of equal ones the first come first.
fn nucleus(scores: &mut [f32], temperature: f32, p: f64) {
    let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weight = |x: f32| if x == peak { 1.0 } else { f64::from((x - peak) / temperature).exp() };
    let all: f64 = scores.iter().map(|&x| weight(x)).sum();
    // All tokens below this together have less than the part that goes, so they need no sorting.
    let least = (1.0 - p) * all / scores.len() as f64;
    let mut order: Vec<(f32, usize)> = scores.iter().enumerate().filter(|(_, x)| weight(**x) >= least).map(|(i, &x)| (x, i)).collect();
    order.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
    scores.fill(f32::NEG_INFINITY);
    let mut mass = 0.0;
    for (x, i) in order {
        scores[i] = x;
        mass += weight(x);
        if mass >= p * all {
            break;
        }
    }
}
/// The likeliest token, or with a temperature one by its probability.
fn choose(scores: &mut [f32], Sampling { temperature, seed }: Sampling) -> Result<u32> {
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(bad("invalid temperature"));
    }
    if temperature > 0.0 {
        for (i, x) in scores.iter_mut().enumerate().filter(|(_, x)| **x > f32::NEG_INFINITY) {
            let bits = math::noise_bits(Wrap(seed), Wrap(i as u32), Wrap).0;
            *x += temperature * math::gumbel(bits as f32);
        }
    }
    let best = highest(scores);
    if scores.get(best as usize).is_some_and(|&x| x > f32::NEG_INFINITY) { Ok(best) } else { Err(bad("no usable logits")) }
}
/// Arithmetic of 32 bits that wraps, as that of a GPU.
#[derive(Clone, Copy)]
struct Wrap(u32);
impl std::ops::Mul for Wrap {
    type Output = Self;
    fn mul(self, by: Self) -> Self {
        Self(self.0.wrapping_mul(by.0))
    }
}
impl std::ops::BitXor for Wrap {
    type Output = Self;
    fn bitxor(self, by: Self) -> Self {
        Self(self.0 ^ by.0)
    }
}
impl std::ops::Shr<usize> for Wrap {
    type Output = Self;
    fn shr(self, by: usize) -> Self {
        Self(self.0 >> by)
    }
}

impl Gpu for Cpu {
    const NAME: &'static str = "cpu";
    const TIMED: bool = false;
    const HOST: bool = true;
    type Team = ();
    type Processor = Processor;

    fn open(_: &[i32], _: &[f64]) -> Result<()> {
        Ok(())
    }
    fn open_specs(_: &[DeviceSpec], _: &Split) -> Result<()> {
        Ok(())
    }
    fn free((): &()) -> Result<Vec<u64>> {
        Ok(vec![memory::available_ram().unwrap_or(0)])
    }
    fn on((): (), _: usize) -> Self {
        Self
    }
    fn space(&self) -> Result<[u64; 2]> {
        Ok([memory::total_ram().unwrap_or(0), memory::available_ram().unwrap_or(0)])
    }
    fn used(&self) -> Vec<[usize; 2]> {
        vec![[0; 2]]
    }
    fn resident(&self) -> (usize, usize) {
        (0, 0)
    }
    fn finish(&self) -> Result<()> {
        Ok(())
    }
    fn processor(&self, vocab: usize, options: &Filters) -> Result<Option<Processor>> {
        options.validate(vocab)?;
        Ok((options != &Filters::default()).then(|| Processor { settings: options.clone(), counts: vec![0; vocab] }))
    }
    fn sample(&self, on: &mut [(&mut Option<Processor>, Vec<f32>, Sampling)]) -> Result<Vec<u32>> {
        on.iter_mut().map(|(filters, scores, sampling)| {
            if let Some(p) = filters {
                p.apply(scores, sampling.temperature)?;
            }
            let token = choose(scores, *sampling)?;
            if let Some(p) = filters {
                p.counts[token as usize] += 1;
            }
            Ok(token)
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(p: &mut Option<Processor>, scores: &[f32], temperature: f32, seed: u32) -> u32 {
        Cpu.sample(&mut [(p, scores.to_vec(), Sampling { temperature, seed })]).unwrap()[0]
    }
    #[test]
    fn filters_change_the_choice() {
        let f = Filters { frequency: 1., presence: 0.5, bias: vec![(2, 3.)], ..Filters::default() };
        let mut p = Cpu.processor(4, &f).unwrap();
        let got: Vec<u32> = (0..3).map(|_| sample(&mut p, &[2., 0., 0., 0.], 0., 0)).collect();
        assert_eq!(got, [2, 0, 2]);
        assert!(Cpu.processor(4, &Filters::default()).unwrap().is_none());
        assert!(Cpu.processor(4, &Filters { bias: vec![(4, 1.)], ..Filters::default() }).is_err());
        assert!(Cpu.sample(&mut [(&mut None, vec![f32::NEG_INFINITY; 3], Sampling::default())]).is_err());
    }
    #[test]
    fn a_nucleus_has_the_likeliest_tokens() {
        let mut all = [1.0f32, 0.0, 1.0, 3.0, 1.0].map(|x| x * 2f32.ln());
        // Weights 2, 1, 2, 8 and 2: the first of the equal ones completes 10 of 15.
        nucleus(&mut all, 1.0, 9.5 / 15.0);
        assert_eq!(all.map(|x| x > f32::NEG_INFINITY), [true, false, false, true, false]);
    }
    #[test]
    fn tokens_come_as_often_as_their_probability() {
        let scores = [0.0f32, 1.0, 2.0].map(|x| x * 2f32.ln());
        let mut seen = [0f64; 3];
        (0..70_000).for_each(|seed| seen[sample(&mut None, &scores, 1.0, seed) as usize] += 1.0);
        for (n, want) in seen.iter().zip([1e4, 2e4, 4e4]) {
            assert!((n - want).abs() < 600.0, "{seen:?}");
        }
    }
    /// Scores that are close together, so that the noise decides, with all filters.
    #[cfg(any(backend = "cuda", backend = "vulkan"))]
    fn like<C: Gpu>(gpu: &C) {
        let scores: Vec<f32> = (0..3000).map(|i| ((i * 37 + 11) % 997) as f32 / 300.0).collect();
        let f = Filters { top_p: 0.7, presence: 0.3, frequency: 0.2, bias: vec![(5, 2.), (900, -3.)] };
        for filters in [Filters::default(), f] {
            let (mut a, mut b) = (Cpu.processor(3000, &filters).unwrap(), gpu.processor(3000, &filters).unwrap());
            let mut same = 0;
            for seed in 0..100 {
                let sampling = Sampling { temperature: if seed % 10 == 0 { 0.0 } else { 0.8 }, seed };
                let want = gpu.sample(&mut [(&mut b, gpu.row(&scores).unwrap(), sampling)]).unwrap()[0];
                same += u32::from(sample(&mut a, &scores, sampling.temperature, seed) == want);
            }
            // The logarithms of the GPU are not exact, so a close race may end differently.
            assert!(same >= 99, "{same} of 100 tokens are the same");
        }
    }
    #[cfg(backend = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn seeds_mean_the_same_on_cuda() {
        like(&crate::gpu::cuda::compute::Cuda::open_specs(&["0".parse().unwrap()], &Split::default()).map(|t| crate::gpu::cuda::compute::Cuda::on(t, 0)).unwrap());
    }
    #[cfg(backend = "vulkan")]
    #[test]
    #[ignore = "requires Vulkan"]
    fn seeds_mean_the_same_on_vulkan() {
        like(&crate::gpu::vulkan::compute::Vulkan::open_specs(&["0".parse().unwrap()], &Split::default()).map(|t| crate::gpu::vulkan::compute::Vulkan::on(t, 0)).unwrap());
    }
}
