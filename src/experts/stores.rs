//! Experts on GPUs of several backends. The first GPU's backend has a store for all of its GPUs, and each GPU of another backend
//! has one of its own. A store holds the experts of whole layers and decides which of them are in VRAM. Rows for another backend's
//! store travel through host memory, once there and once back for each of its layers.
use super::{Id, routed::Experts};
use crate::engine::gpu::homes;
use std::{cell::{Cell, RefCell}, io::Result, rc::Rc};

/// In place of a GPU: the layer belongs to another store.
pub(crate) const AWAY: usize = usize::MAX;

/// Submitted device work. The caller can queue the other half before waiting.
pub type Answer = Box<dyn FnOnce() -> Result<Vec<f32>>>;

// A prompt large enough to expose reuse of a matrix across tokens.
const PROMPT: usize = 512;

/// Time a resident layer including host transfers. The trial has its own slots, counters
/// and routing tables. Discard the first pass of each size to exclude kernel setup.
fn time_layer(store: &dyn ExpertStore, all: &mut Experts, layer: usize, limit: usize) -> Result<Option<[f64; 2]>> {
    let r = all.routing;
    let mut at = vec![AWAY; all.layers()];
    at[layer] = 0;
    store.open(all, limit, at)?;
    store.fill(all)?;
    if !(0..r.per_layer).all(|e| store.has((layer, e))) {
        return Ok(None);
    }
    let mut times = [0.; 2];
    // Run the prompt batch first so GPUs boost out of idle clocks before timing one token.
    for (slot, rows) in [(1, PROMPT), (0, 1)] {
        let input = vec![0.5; rows * r.latent];
        let scores: Vec<_> = (0..rows * r.per_layer).map(|i| {
            let rank = (i % r.per_layer + (i / r.per_layer) * r.used) % r.per_layer;
            rank as f32 / r.per_layer as f32
        }).collect();
        let mut samples = [0.; 3];
        for i in 0..=samples.len() {
            let start = std::time::Instant::now();
            store.run(all, layer, &[], &scores, &input)?;
            let seconds = start.elapsed().as_secs_f64();
            store.observe(all, rows)?;
            if i > 0 { samples[i - 1] = seconds; }
        }
        samples.sort_by(f64::total_cmp);
        times[slot] = samples[1];
    }
    Ok(Some(times))
}

/// Time one token's selected experts from RAM. Use different experts every
/// pass so an unusually hot CPU cache cannot decide placement.
fn host_token(all: &Experts, layer: usize) -> Result<f64> {
    let r = all.routing;
    let input = vec![0.5; r.latent];
    let mut samples = [0.; 5];
    for (i, time) in samples.iter_mut().enumerate() {
        let jobs: Vec<super::routed::Job> = (0..r.used)
            .map(|j| ((i * r.used + j) % r.per_layer, &[(0, 1.)][..])).collect();
        *time = all.run(layer, &jobs, &input)?.1;
    }
    samples.sort_by(f64::total_cmp);
    Ok(samples[2])
}

/// Cap peer `card > 0` to complete layers that fit within `limit` bytes (keeping at least one
/// full layer if it fits in `room[card]`), moving excess layers back to the lead GPU (`0`).
fn cap_peer(at: &mut [usize], layers: &[usize], card: usize, room: usize, mut left: usize) {
    let mut first = true;
    for (home, &bytes) in at.iter_mut().zip(layers) {
        if *home != card || bytes == 0 { continue; }
        if bytes <= left || first && bytes <= room {
            left = left.saturating_sub(bytes);
            first = false;
        } else {
            *home = 0;
        }
    }
}

/// The lead can serve misses without a round trip to a second device. On slower peers
/// fit only complete layers within the peer's VRAM budget so peer layers stay 100% resident.
/// When the model already spills to host RAM or disk and `lead_miss` is measured, use up to
/// 100% of the peer's VRAM unless it is >4x slower than the lead's miss path; otherwise scale
/// its budget by relative throughput.
fn balance(at: &mut [usize], layers: &[usize], room: &[usize], times: &[[f64; 2]], lead_miss: Option<f64>) {
    for card in 1..room.len() {
        let faster = times[card][0] <= times[0][0] && times[card][1] <= times[0][1];
        if faster { continue; }
        let relative = match lead_miss {
            Some(miss) if times[card][1] <= miss * 4.0 => 1.0,
            Some(miss) => (times[0][0] / times[card][0] * miss / times[card][1]).sqrt().min(1.0),
            None => (times[0][0] / times[card][0] * times[0][1] / times[card][1]).sqrt().min(1.0),
        };
        cap_peer(at, layers, card, room[card], (room[card] as f64 * relative) as usize);
    }
}

/// The experts that GPUs of one backend have.
pub trait ExpertStore {
    /// A separate cache on the same engine, dropped after timing one layer.
    fn trial(&self, card: usize, limit: usize) -> Box<dyn ExpertStore>;
    /// Time a resident layer on `card`, including transfers from and to the lead GPU.
    /// Defaults to host-staged transfers via `trial`; same-backend peers may override to time direct peer copies.
    fn time_layer(&self, card: usize, all: &mut Experts, layer: usize, limit: usize) -> Result<Option<[f64; 2]>> {
        let trial = self.trial(card, limit);
        time_layer(&*trial, all, layer, limit)
    }
    /// Time a prompt batch (`PROMPT` rows) on the lead GPU with no resident experts for `layer`
    /// (the actual miss path used when splitting a peer's resident layer).
    fn time_miss(&self, _all: &mut Experts, _layer: usize) -> Result<Option<f64>> {
        Ok(None)
    }
    /// Measures what copies and the CPU take, and allocates what passes need. The bytes for experts on each GPU.
    fn measure(&self, all: &mut Experts, limit: usize, streamed: bool) -> Result<Vec<usize>>;
    /// Bytes of the experts of each layer that its kernels can run.
    fn reads(&self, all: &Experts) -> Vec<usize>;
    /// Plans slots for the layers that have a GPU of this store in `homes`. The others are `AWAY`.
    fn open(&self, all: &Experts, limit: usize, homes: Vec<usize>) -> Result<()>;
    /// Opens as many slots as fit, and fills them with the most used experts.
    fn fill(&self, all: &Experts) -> Result<()>;
    fn has(&self, id: Id) -> bool;
    /// Before a pass of `n` rows.
    fn make_room(&self, all: &Experts, n: usize) -> Result<()>;
    /// After a pass of `n` rows: counts the experts that it used.
    fn observe(&self, all: &mut Experts, n: usize) -> Result<()>;
    /// Follows these counts.
    fn follow(&self, all: &Experts, n: usize) -> Result<()>;
    /// `Compute::room`: moves experts out until `bytes` fit beside what passes need.
    fn room(&self, all: &Experts, bytes: usize) -> Result<()>;
    /// `Compute::short`
    fn short(&self) -> bool;
    /// `Compute::most`
    fn most(&self) -> usize;
    /// Experts in VRAM, and the bytes of all slots.
    fn usage(&self) -> (usize, usize);
    /// Experts outside VRAM that the CPU ran, and all of them.
    fn jobs(&self) -> (u64, u64);
    /// `Compute::experts` of a layer that it has, for rows in host memory.
    fn submit(&self, all: &mut Experts, layer: usize, bias: &[f32], scores: &[f32], latent: &[f32]) -> Result<Answer>;
    fn run(&self, all: &mut Experts, layer: usize, bias: &[f32], scores: &[f32], latent: &[f32]) -> Result<Vec<f32>> {
        self.submit(all, layer, bias, scores, latent)?()
    }
}

/// The stores of other backends beside the first GPU's own.
#[derive(Default)]
pub(crate) struct Beside {
    stores: Vec<Rc<dyn ExpertStore>>,
    /// Number of same-backend GPUs (including the lead).
    gpus: Cell<usize>,
    /// The store of each layer: 0 for the own one, then those above.
    homes: RefCell<Vec<usize>>,
    /// Prompt split shares for every non-lead GPU: same-backend peers first, then other backends.
    shares: RefCell<Vec<f64>>,
    /// Samples taken per same-backend peer for adaptive prompt splitting.
    peer_samples: RefCell<Vec<u32>>,
    /// Up to this many rows can finish locally before one peer token, indexed like `shares`.
    local: RefCell<Vec<usize>>,
    /// Warm-up and expert splitting calibration lines recorded during `open`.
    calibration: RefCell<Vec<String>>,
}
impl Beside {
    pub fn new(stores: Vec<Rc<dyn ExpertStore>>) -> Self {
        Self { stores, gpus: Cell::new(1), ..Self::default() }
    }
    /// Those that have layers.
    fn busy(&self) -> Vec<&dyn ExpertStore> {
        let homes = self.homes.borrow();
        self.stores.iter().enumerate().filter(|(i, _)| homes.contains(&(i + 1))).map(|(_, s)| &**s).collect()
    }
    fn remote_index(&self, store: usize) -> usize {
        self.gpus.get().saturating_sub(1) + store
    }
    fn prefix_at(&self, idx: usize, rows: usize) -> Option<usize> {
        let share = *self.shares.borrow().get(idx)?;
        // When the resident peer handles nearly all rows, sending a tiny remainder through the lead's
        // miss path still triggers almost all experts and costs more than running 100% on the peer.
        if rows < 32 || share >= 0.90 { return None; }
        Some(((rows as f64 * share).round() as usize).clamp(1, rows - 1))
    }
    fn learn_at(&self, idx: usize, remote: usize, local: usize, local_secs: f64, total_secs: f64) {
        if remote == 0 || local == 0 || local_secs <= 0. || total_secs <= 0. { return; }
        let mut shares = self.shares.borrow_mut();
        let Some(share) = shares.get_mut(idx) else { return };
        if total_secs > local_secs * 1.05 {
            let r_local = local_secs / local as f64;
            let r_remote = total_secs / remote as f64;
            let target = (r_local / (r_local + r_remote)).clamp(0.005, 0.995);
            *share = 0.3 * *share + 0.7 * target;
        } else if total_secs <= local_secs * 1.02 {
            *share = (*share * 1.15).min(1.0);
        }
    }
    /// The store of another backend that has a layer.
    pub fn of(&self, layer: usize, rows: usize) -> Option<&dyn ExpertStore> {
        let home = self.homes.borrow().get(layer).copied().unwrap_or(0);
        let i = home.checked_sub(1)?;
        let idx = self.remote_index(i);
        (rows > self.local.borrow().get(idx).copied().unwrap_or(0)).then(|| &*self.stores[i])
    }
    /// Whether a same-backend peer `home > 0` should be bypassed on short passes.
    pub(crate) fn peer_local(&self, home: usize, rows: usize) -> bool {
        let Some(idx) = home.checked_sub(1) else { return true };
        rows <= self.local.borrow().get(idx).copied().unwrap_or(0)
    }
    /// Equal finish time for a same-backend peer `home > 0` on a prompt pass.
    pub(crate) fn peer_prefix(&self, home: usize, rows: usize) -> Option<usize> {
        self.prefix_at(home.checked_sub(1)?, rows)
    }
    /// Whether this prompt split on same-backend peer `home > 0` should measure total time to refine its share.
    pub(crate) fn wants_peer_sample(&self, home: usize) -> bool {
        let Some(idx) = home.checked_sub(1) else { return false };
        let mut counts = self.peer_samples.borrow_mut();
        if counts.len() <= idx {
            counts.resize(idx + 1, 0);
        }
        let n = counts[idx];
        counts[idx] = n.wrapping_add(1);
        n < 8 || n.is_multiple_of(16)
    }
    /// Update the same-backend peer prompt share from observed local and total times.
    pub(crate) fn learn_peer(&self, home: usize, remote: usize, local: usize, local_secs: f64, total_secs: f64) {
        if let Some(idx) = home.checked_sub(1) {
            self.learn_at(idx, remote, local, local_secs, total_secs);
        }
    }
    /// Equal finish time when each device takes its measured time per row.
    /// Keep short passes intact to avoid another launch and host transfer.
    pub(crate) fn prefix(&self, layer: usize, rows: usize) -> Option<usize> {
        let i = self.homes.borrow().get(layer).copied()?.checked_sub(1)?;
        self.prefix_at(self.remote_index(i), rows)
    }
    /// Update the remote prompt share from observed local and total times so both
    /// devices converge to finishing together on real prompts.
    pub(crate) fn learn(&self, layer: usize, remote: usize, local: usize, local_secs: f64, total_secs: f64) {
        let Some(i) = self.homes.borrow().get(layer).copied().and_then(|h| h.checked_sub(1)) else { return };
        self.learn_at(self.remote_index(i), remote, local, local_secs, total_secs);
    }
    pub fn open(&self, own: &dyn ExpertStore, all: &mut Experts, limit: usize, streamed: bool) -> Result<()> {
        self.homes.borrow_mut().clear();
        self.shares.borrow_mut().clear();
        self.peer_samples.borrow_mut().clear();
        self.local.borrow_mut().clear();
        self.calibration.borrow_mut().clear();
        let mut room = own.measure(all, limit, streamed)?;
        let gpus = room.len();
        self.gpus.set(gpus);
        let mut reads = vec![own.reads(all)];
        // Without a need for them the others only cost time.
        let fits = all.bytes(|_| true) == reads[0] && reads[0].iter().sum::<usize>() <= room[0];
        if limit > 0 && !fits {
            for s in &self.stores {
                room.push(s.measure(all, limit, streamed)?.into_iter().sum());
                reads.push(s.reads(all));
            }
        }
        // When every matrix fits, the ranked reads can work ahead of the first copies. Smaller caches wait for the placement, to
        // know which experts to skip.
        let early = !streamed && all.fits_in_ram();
        if early {
            all.warm(|_| false);
        }
        let layers: Vec<usize> = (0..all.layers()).map(|l| reads.iter().map(|r| r[l]).max().unwrap_or(0)).collect();
        let mut at = homes(&layers, &room, |gpu, l| reads[(gpu + 1).saturating_sub(gpus)][l] > 0);
        // Keep the capacity split if it avoids spilling, or the backends support different formats.
        let total = layers.iter().sum::<usize>();
        if !streamed && room.len() > 1 && total > room.iter().sum::<usize>()
            && reads.iter().all(|r| r == &layers) && layers == all.bytes(|_| true)
            && let Some(layer) = layers.iter().position(|&n| n > 0 && room[1..].iter().any(|&free| free >= n))
        {
            let mut times: Vec<Option<[f64; 2]>> = Vec::with_capacity(room.len());
            all.usage.set_quiet(true);
            for (i, &free) in room.iter().enumerate() {
                if free < layers[layer] {
                    times.push(None);
                    continue;
                }
                let got = if i < gpus {
                    own.time_layer(i, all, layer, free)
                } else {
                    self.stores[i - gpus].time_layer(0, all, layer, free)
                };
                match got {
                    Ok(t) => times.push(t),
                    Err(e) => {
                        eprintln!("GPU {i} expert warm-up failed, using memory placement: {e}");
                        times.push(None);
                    }
                }
            }
            all.usage.set_quiet(false);
            let lead_miss = own.time_miss(all, layer).ok().flatten();
            if let Some(full) = times.iter().copied().collect::<Option<Vec<_>>>() {
                balance(&mut at, &layers, &room, &full, lead_miss);
                *self.shares.borrow_mut() = full[1..].iter().map(|t| {
                    // Always split proportionally against the lead's miss path so both GPUs run
                    // in parallel instead of idling the lead while the peer runs 100% alone.
                    match lead_miss {
                        Some(miss) => miss / (miss + t[1]),
                        None => full[0][1] / (full[0][1] + t[1]),
                    }
                }).collect();
                // Only bypass a slower peer when its weights are also in RAM.
                // Relayed short passes (1..=ROWS) scale linearly on a slower peer (ProductOne per token),
                // whereas CPU batches shared experts; bypass the full relayed range when CPU beats the peer.
                if early && full.len() > 1 {
                    let host = host_token(all, layer)?;
                    *self.local.borrow_mut() = full[1..].iter().map(|t| {
                        if t[0] > host { super::ROWS } else { 0 }
                    }).collect();
                    let shares: Vec<String> = self.shares.borrow().iter().map(|s| format!("{:.1}%", s * 100.)).collect();
                    let line = format!(
                        "Expert warm-up: {:.0} us/token in RAM, local row limits {:?}, prompt peer shares [{}]",
                        host * 1e6, self.local.borrow(), shares.join(", ")
                    );
                    eprintln!("{line}");
                    self.calibration.borrow_mut().push(line);
                }
                for (i, [one, many]) in full.iter().enumerate() {
                    let count = at.iter().filter(|&&h| h == i).count();
                    let unit = if count == 1 { "layer" } else { "layers" };
                    let line = format!("GPU {i} expert warm-up: {:.0} us/token, {:.2} ms/{PROMPT} rows, {count} {unit}", one * 1e6, many * 1e3);
                    eprintln!("{line}");
                    self.calibration.borrow_mut().push(line);
                }
            } else {
                // Lead GPU had less than one full layer free for experts (e.g. heavy dense models):
                // still cap every peer to complete layers that fit in its VRAM so peers stay 100%
                // resident instead of spilling dozens of layers over PCIe, and calibrate prompt shares.
                for card in 1..room.len() {
                    let keep = match (times[card], lead_miss) {
                        (Some(t), Some(miss)) if t[1] > miss * 4.0 => (room[card] as f64 * (miss / t[1])).min(room[card] as f64) as usize,
                        _ => room[card],
                    };
                    cap_peer(&mut at, &layers, card, room[card], keep);
                }
                if let Some(miss) = lead_miss {
                    *self.shares.borrow_mut() = times[1..].iter().map(|t| {
                        t.map_or(0.5, |t| miss / (miss + t[1]))
                    }).collect();
                }
                if early && times.len() > 1 {
                    let host = host_token(all, layer)?;
                    *self.local.borrow_mut() = times[1..].iter().map(|t| {
                        t.map_or(0, |t| if t[0] > host { super::ROWS } else { 0 })
                    }).collect();
                }
                for (i, t) in times.iter().enumerate() {
                    let count = at.iter().filter(|&&h| h == i).count();
                    let unit = if count == 1 { "layer" } else { "layers" };
                    if let Some([one, many]) = t {
                        let line = format!("GPU {i} expert warm-up: {:.0} us/token, {:.2} ms/{PROMPT} rows, {count} {unit}", one * 1e6, many * 1e3);
                        eprintln!("{line}");
                        self.calibration.borrow_mut().push(line);
                    }
                }
            }
        }
        *self.homes.borrow_mut() = at.iter().map(|&h| (h + 1).saturating_sub(gpus)).collect();
        own.open(all, limit, at.iter().map(|&h| if h < gpus { h } else { AWAY }).collect())?;
        for (i, s) in self.stores.iter().enumerate().take(room.len() - gpus) {
            s.open(all, limit, at.iter().map(|&h| if h == gpus + i { 0 } else { AWAY }).collect())?;
        }
        let others = self.busy();
        own.fill(all)?;
        others.iter().try_for_each(|s| s.fill(all))?;
        if !streamed && !early {
            all.warm(|id| own.has(id) || others.iter().any(|s| s.has(id)));
        }
        Ok(())
    }
    pub fn make_room(&self, own: &dyn ExpertStore, all: &Experts, n: usize) -> Result<()> {
        own.make_room(all, n)?;
        self.busy().iter().try_for_each(|s| s.make_room(all, n))
    }
    /// After a pass of `n` rows.
    pub fn follow(&self, own: &dyn ExpertStore, all: &mut Experts, n: usize) -> Result<()> {
        let others = self.busy();
        own.observe(all, n)?;
        others.iter().try_for_each(|s| s.observe(all, n))?;
        // Once for all of them, as they share the counts.
        if all.usage.advance(n) {
            own.follow(all, n)?;
            others.iter().try_for_each(|s| s.follow(all, n))?;
            all.usage.age();
        }
        Ok(())
    }
    pub fn short(&self, own: &dyn ExpertStore) -> bool {
        self.busy().iter().fold(own.short(), |give, s| s.short() | give)
    }
    pub fn most(&self, own: &dyn ExpertStore) -> usize {
        self.busy().iter().map(|s| s.most()).fold(own.most(), usize::min)
    }
    pub fn usage(&self, own: &dyn ExpertStore) -> (usize, usize) {
        self.stores.iter().map(|s| s.usage()).fold(own.usage(), |a, b| (a.0 + b.0, a.1 + b.1))
    }
    /// Bytes of slots of each store of another backend.
    pub fn bytes(&self) -> Vec<usize> {
        self.stores.iter().map(|s| s.usage().1).collect()
    }
    pub fn cpu_frac(&self, own: &dyn ExpertStore) -> Option<f64> {
        let (cpu, all) = self.stores.iter().map(|s| s.jobs()).fold(own.jobs(), |a, b| (a.0 + b.0, a.1 + b.1));
        (all != 0).then(|| cpu as f64 / all as f64)
    }
    /// Warm-up and expert splitting calibration lines recorded during `open`.
    pub fn calibration(&self) -> Vec<String> {
        self.calibration.borrow().clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slower_peers_keep_whole_layers_within_budget() {
        let mut at = [1, 1, 2, 1, 0, 1, 2, 1];
        balance(&mut at, &[10; 8], &[10, 40, 20], &[[1., 1.], [2., 2.], [0.5, 0.5]], None);
        assert_eq!(at, [1, 1, 2, 0, 0, 0, 2, 0]);
        balance(&mut at, &[10; 8], &[10, 40, 20], &[[1., 1.], [10., 10.], [1., 1.]], None);
        assert_eq!(at, [1, 0, 2, 0, 0, 0, 2, 0]);
        // When spilling with prompt splitting, a slower peer keeps all layers that fit in its VRAM,
        // and demotes excess layers past its VRAM capacity back to the lead.
        let mut at = [1, 1, 1, 1, 1, 1, 0, 0];
        balance(&mut at, &[10; 8], &[10, 40], &[[1., 1.], [5., 3.]], Some(2.0));
        assert_eq!(at, [1, 1, 1, 1, 0, 0, 0, 0]);
    }

    #[test]
    fn prompt_split_keeps_short_passes_together() {
        let plan = Beside::default();
        plan.homes.replace(vec![0, 1]);
        assert_eq!(plan.prefix(1, 512), None);
        plan.shares.replace(vec![0.25]);
        assert_eq!(plan.prefix(0, 512), None);
        assert_eq!(plan.prefix(1, 31), None);
        assert_eq!(plan.prefix(1, 32), Some(8));
        assert_eq!(plan.prefix(1, 1024), Some(256));
        plan.shares.replace(vec![0.10]);
        assert_eq!(plan.prefix(1, 1000), Some(100));
        // If remote took 4x longer than local on 10% of the rows, share shrinks toward ~0.027.
        plan.learn(1, 100, 900, 0.02, 0.08);
        let shrunk = plan.shares.borrow()[0];
        assert!(shrunk < 0.06 && shrunk > 0.02);
        // If remote finished before local, share grows gently.
        plan.learn(1, 20, 980, 0.02, 0.02);
        assert!(plan.shares.borrow()[0] > shrunk);
        // Same-backend peers index from 0, cross-backend stores follow after gpus - 1.
        plan.gpus.set(2);
        plan.shares.replace(vec![0.4, 0.2]);
        plan.local.replace(vec![0, 2]);
        assert!(!plan.peer_local(1, 1));
        assert_eq!(plan.peer_prefix(1, 100), Some(40));
        assert_eq!(plan.prefix(1, 100), Some(20));
        // Adaptive same-backend peer learning and sampling cadence.
        assert!(!plan.wants_peer_sample(0));
        for i in 0..17 {
            assert_eq!(plan.wants_peer_sample(1), i < 8 || i == 16);
        }
        plan.learn_peer(1, 40, 60, 0.02, 0.08);
        assert!(plan.shares.borrow()[0] < 0.30);
    }
}
