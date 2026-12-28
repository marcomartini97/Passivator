//! Experts of a prompt that are not in VRAM, split between copies to the GPU and the CPU, which work at the same time.
use super::routed::{Experts, Job, Stock};
use crate::engine::{compute::bad, worker::Worker};
use std::{io::Result, sync::Arc};

/// Experts and the rows that use them with their weights.
pub(crate) type Batch = Vec<(usize, Vec<(u32, f32)>)>;

/// Splits experts that are not in VRAM, most used first: how many of them to copy to the GPU. Both sides run at the
/// same time, so the best split is where they take equally long.
pub(crate) fn split(rows: &[usize], copy: f64, (expert, row): (f64, f64)) -> usize {
    let cost = |&n: &usize| expert + n as f64 * row;
    let mut cpu = rows.iter().map(cost).sum::<f64>();
    let mut gpu = 0.0;
    for (i, n) in rows.iter().enumerate() {
        let less = cost(n);
        if gpu + copy >= cpu || (gpu + copy).max(cpu - less) >= gpu.max(cpu) {
            return i;
        }
        gpu += copy;
        cpu -= less;
    }
    rows.len()
}

/// Seconds on the CPU for an expert and for each of its rows, as most of the work is to unpack it: in passes of a few rows,
/// and in prompts.
#[derive(Clone, Copy)]
pub(crate) struct HostPace(pub [(f64, f64); 2]);
impl Default for HostPace {
    fn default() -> Self {
        Self([(2e-4, 0.0), (1e-4, 1e-5)])
    }
}
impl HostPace {
    /// The kind of a pass of `rows`.
    pub fn kind(rows: usize) -> usize {
        usize::from(rows >= 32)
    }
    /// `took` seconds for `experts` that have `rows` in all.
    pub fn learn(&mut self, kind: usize, experts: usize, rows: usize, took: f64) {
        let (expert, row) = &mut self.0[kind];
        let expected = experts as f64 * *expert + rows as f64 * *row;
        if expected > 0.0 {
            let by = 0.9 + 0.1 * took / expected;
            (*expert, *row) = (*expert * by, *row * by);
        }
    }
    /// How fast the CPU is, from as many experts as a layer of one token misses, and from a prompt's.
    pub fn measure(all: &Experts) -> Result<Self> {
        let mut cpu = [(0.0, 0.0); 2];
        for (kind, n, rows) in [(0, 4, 8), (1, 32, 32)] {
            let latent = vec![0.5; rows * all.routing.latent];
            let time = |each: usize| {
                let uses: Vec<(u32, f32)> = (0..each as u32).map(|r| (r, 1.0)).collect();
                let jobs: Vec<Job> = (0..all.routing.per_layer.min(n)).map(|e| (e, uses.as_slice())).collect();
                // The best of some, as the first ones find nothing in the caches.
                (0..4).try_fold(f64::MAX, |best, _| Ok::<_, std::io::Error>(best.min(all.run(0, &jobs, &latent)?.1 / jobs.len() as f64)))
            };
            let (one, many) = (time(1)?, time(rows)?);
            let row = ((many - one) / (rows - 1) as f64).max(0.0);
            cpu[kind] = ((one - row).max(0.0), row);
        }
        Ok(Self(cpu))
    }
}

/// A host-routed batch owns its inputs so a coordinator can serve successive layers.
/// The inner products still use the shared CPU thread pool.
pub(crate) struct HostBatch {
    pub stock: Arc<Stock>,
    pub layer: usize,
    pub jobs: Batch,
    pub latent: Vec<f32>,
}
impl HostBatch {
    pub fn run(self) -> Result<(Vec<f32>, f64)> {
        let jobs: Vec<_> = self.jobs.iter().map(|(id, rows)| (*id, rows.as_slice())).collect();
        self.stock.run(self.layer, &jobs, &self.latent)
    }
}

/// Runs batches on a thread of its own, which starts with the first one.
#[derive(Default)]
pub(crate) struct Coordinator(Option<Worker<HostBatch, Result<(Vec<f32>, f64)>>>);
impl Coordinator {
    /// Runs `batch` there and `here` on this thread, and returns when both are done.
    pub fn both<B>(&mut self, batch: HostBatch, here: impl FnOnce() -> B) -> Result<(Result<(Vec<f32>, f64)>, B)> {
        if self.0.is_none() {
            self.0 = Some(Worker::new("prompt experts", |batch: HostBatch| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| batch.run()))
                    .unwrap_or_else(|_| Err(bad("expert thread panicked")))
            })?);
        }
        Ok(self.0.as_mut().ok_or_else(|| bad("missing expert worker"))?.both(batch, here))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn misses_split_where_both_sides_take_equally_long() {
        assert_eq!(split(&[1, 1, 1], 1.0, (0.0, 0.1)), 0);
        assert_eq!(split(&[100, 50, 1], 1.0, (0.0, 1.0)), 2);
        assert_eq!(split(&[4, 4, 4, 4], 4.0, (0.0, 1.0)), 2);
        assert_eq!(split(&[4, 4, 4, 4], 4.0, (4.0, 0.0)), 2);
        assert_eq!(split(&[], 1.0, (0.0, 1.0)), 0);
    }
}
