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
    for _ in 0..32 {
        if (0..r.per_layer).all(|e| store.has((layer, e))) {
            break;
        }
        let before = (0..r.per_layer).filter(|&e| store.has((layer, e))).count();
        store.fill(all)?;
        let after = (0..r.per_layer).filter(|&e| store.has((layer, e))).count();
        if after == before {
            break;
        }
    }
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

/// Maximum ratio of a peer's prompt time to the lead miss path for the peer to be considered
/// net-positive on prompts (at 3x, the peer still contributes >= 25% of parallel prompt throughput).
const PEER_PROMPT_MAX_RATIO: f64 = 3.0;
/// Below this prompt share (< 5% of rows), host/peer staging overhead outweighs the tiny offload,
/// so prompt passes bypass the peer and run 100% on the lead GPU.
const MIN_PROMPT_SHARE: f64 = 0.05;

/// Whether a non-lead GPU `card > 0` is net-positive relative to the lead GPU's miss / CPU RAM baseline.
/// A peer must either beat CPU RAM on single-token decode OR meaningfully accelerate prompts in parallel
/// with the lead miss path.
fn peer_beneficial(
    peer: [f64; 2],
    lead: Option<[f64; 2]>,
    host_1: Option<f64>,
    lead_miss: Option<f64>,
) -> bool {
    let beats_decode = host_1.map_or(true, |h| peer[0] < h);
    let helps_prompt = match (lead_miss, lead) {
        (Some(miss), _) => peer[1] <= miss * PEER_PROMPT_MAX_RATIO,
        (None, Some([_, lead_512])) => peer[1] <= lead_512 * 8.0,
        (None, None) => true,
    };
    beats_decode || helps_prompt
}

/// Assign layers to GPUs in fastest-first order so every extra GPU is net >= 0:
/// 1. Fill lead GPU 0 first with complete layers that fit in `room[0]`.
/// 2. Rank beneficial peer GPUs `1..room.len()` by measured speed (fastest prompt first, then decode).
///    Peers that are slower than CPU RAM on decode AND too slow to help prompts get 0 layers.
/// 3. Assign overflow layers to each beneficial peer in fastest-first order, strictly capped to
///    complete layers that fit 100% resident in `room[card]` (no peer spilling over PCIe).
/// 4. Any remaining overflow layers stay on lead GPU 0 (which serves them via its dynamic hot-expert
///    cache + RAM/CPU miss path).
fn place_by_speed(
    layers: &[usize],
    room: &[usize],
    times: &[Option<[f64; 2]>],
    host_1: Option<f64>,
    lead_miss: Option<f64>,
) -> Vec<usize> {
    let mut at = vec![0usize; layers.len()];
    if room.len() <= 1 || layers.iter().sum::<usize>() <= room[0] {
        return at;
    }
    // 1. Pin complete layers that fit in lead GPU 0's VRAM first.
    let mut pinned = vec![false; layers.len()];
    let mut lead_left = room[0];
    for (l, &bytes) in layers.iter().enumerate() {
        if bytes == 0 {
            pinned[l] = true;
        } else if bytes <= lead_left {
            lead_left -= bytes;
            pinned[l] = true;
        }
    }
    // 2. Collect beneficial peers and sort fastest-first.
    let lead_time = times.first().copied().flatten();
    let mut peers: Vec<(usize, [f64; 2])> = (1..room.len())
        .filter_map(|card| {
            let t = times.get(card).copied().flatten()?;
            (room[card] > 0 && peer_beneficial(t, lead_time, host_1, lead_miss)).then_some((card, t))
        })
        .collect();
    peers.sort_by(|a, b| a.1[1].total_cmp(&b.1[1]).then_with(|| a.1[0].total_cmp(&b.1[0])));
    // 3. Fill each beneficial peer with complete overflow layers within its VRAM budget.
    for (card, _) in peers {
        let mut left = room[card];
        for (l, &bytes) in layers.iter().enumerate() {
            if pinned[l] || bytes == 0 { continue; }
            if bytes <= left {
                left -= bytes;
                at[l] = card;
                pinned[l] = true;
            }
        }
    }
    // 4. Unpinned overflow layers remain at `0` (lead GPU's hot-expert cache + miss path).
    at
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
    /// Current lead-GPU `(shared_vram_bytes, scratch_bytes_per_row)` for prompt batch sizing.
    fn prompt_room(&self) -> Option<(usize, usize)> {
        None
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

/// Calibrated cost model for choosing the optimal prompt batch size from live VRAM and row scratch.
#[derive(Clone, Debug)]
struct PromptPlan {
    per_layer: usize,
    used: usize,
    lead_layers: usize,
    total_lead_bytes: usize,
    /// Per-peer `(layer_count, peer_headroom_bytes, peer_share, peer_512_secs)`.
    peers: Vec<(usize, usize, f64, f64)>,
    /// Resident lead-GPU layer time for 1 token and `PROMPT` (512) tokens.
    lead_1: f64,
    lead_512: f64,
    /// Miss-path lead-GPU layer time for `PROMPT` (512) tokens (PCIe + CPU + compute), if measured.
    miss_512: Option<f64>,
    /// Estimated host-to-GPU copy rate (bytes/sec) for post-prompt expert refill cost.
    copy_bps: f64,
}

impl PromptPlan {
    const CANDIDATES: &'static [usize] = &[128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096];

    /// Pick the prompt batch size minimizing total per-token cost across expert residency,
    /// PCIe/CPU miss amortization, GPU tile efficiency, peer headroom, and post-prompt refill.
    fn choose(&self, shared: usize, row_bytes: usize) -> usize {
        use crate::engine::gpu::{ONCE, chunk_bytes};
        const RESERVE: usize = 192 << 20;
        const PEER_ROW: usize = 128 << 10;

        let row = row_bytes.max(1);
        // Keep at least 1/3 of shared VRAM free for resident experts, KV growth, and draft hidden rows.
        let usable = if self.total_lead_bytes > 0 && shared >= 3 * RESERVE {
            shared / 3 * 2
        } else {
            shared.saturating_sub(shared / 4)
        };
        let hard_max = usable.saturating_sub(ONCE) / (row / 2 * 3).max(1);
        let feasible: Vec<usize> = Self::CANDIDATES.iter().copied()
            .filter(|&b| chunk_bytes(b, row) <= usable)
            .collect();
        if feasible.is_empty() {
            return (hard_max / 64 * 64).clamp(64, 4096);
        }

        let e_f = self.per_layer.max(1) as f64;
        let k_f = self.used.min(self.per_layer).max(1) as f64;
        let active = |n: usize| 1.0 - (1.0 - k_f / e_f).powf(n as f64);
        let active_512 = active(PROMPT).max(1e-9);

        let marginal = (self.lead_512 / PROMPT as f64).max(1e-9);
        let fixed = (self.lead_1 - marginal).max(0.0);
        let miss_512 = self.miss_512.unwrap_or(self.lead_512 * 8.0).max(self.lead_512);
        let miss_transfer_512 = (miss_512 - self.lead_512).max(0.0);
        let baseline_kept = shared.saturating_sub(chunk_bytes(feasible[0], row)).min(self.total_lead_bytes);

        let cost = |b: usize| -> f64 {
            let b_f = b as f64;
            let avg = b_f * k_f / e_f;
            let eff = 1.0 + 0.15 * (8.0 / avg.max(1.0) - 1.0).max(0.0);
            let res_per_tok = fixed / b_f + marginal * eff;
            let active_ratio = active(b) / active_512;
            let miss_per_tok = res_per_tok + miss_transfer_512 * active_ratio / b_f;

            let vram_left = shared.saturating_sub(chunk_bytes(b, row));
            let res_frac = if self.total_lead_bytes == 0 {
                1.0
            } else {
                (vram_left as f64 / self.total_lead_bytes as f64).min(1.0)
            };
            let lead_layer = res_frac * res_per_tok + (1.0 - res_frac) * miss_per_tok;

            let mut total = self.lead_layers as f64 * lead_layer;
            for &(count, peer_headroom, share, peer_512) in &self.peers {
                if count == 0 { continue; }
                let peer_need = RESERVE.max(b * PEER_ROW);
                let peer_res = (peer_512 / PROMPT as f64).max(1e-9) * eff;
                let base_peer = (share * peer_res).max((1.0 - share) * miss_per_tok);
                let evict_penalty = if peer_need > peer_headroom {
                    let over = (peer_need - peer_headroom) as f64 / peer_headroom.max(RESERVE) as f64;
                    over.min(1.0) * miss_per_tok
                } else {
                    0.0
                };
                total += count as f64 * (base_peer + evict_penalty);
            }
            if self.total_lead_bytes > 0 {
                let kept = vram_left.min(self.total_lead_bytes);
                let evicted = baseline_kept.saturating_sub(kept);
                total += (evicted as f64 / self.copy_bps.max(1e9)) / 4096.0;
            }
            total
        };

        let scored: Vec<(usize, f64)> = feasible.iter().map(|&b| (b, cost(b))).collect();
        let best_cost = scored.iter().map(|&(_, c)| c).fold(f64::INFINITY, f64::min);
        // Prefer the smallest batch size within 2% of the optimum to preserve VRAM headroom.
        scored.iter().find(|&&(_, c)| c <= best_cost * 1.02).map_or(feasible[0], |&(b, _)| b)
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
    /// Calibrated prompt batch size model built during `open`.
    plan: RefCell<Option<PromptPlan>>,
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
    fn prompt_bypassed(&self, idx: usize, rows: usize) -> bool {
        rows >= 32 && self.shares.borrow().get(idx).is_some_and(|&s| s < MIN_PROMPT_SHARE)
    }
    /// The store of another backend that has a layer.
    pub fn of(&self, layer: usize, rows: usize) -> Option<&dyn ExpertStore> {
        let home = self.homes.borrow().get(layer).copied().unwrap_or(0);
        let i = home.checked_sub(1)?;
        let idx = self.remote_index(i);
        if self.prompt_bypassed(idx, rows) {
            return None;
        }
        (rows > self.local.borrow().get(idx).copied().unwrap_or(0)).then(|| &*self.stores[i])
    }
    /// Whether a same-backend peer `home > 0` should be bypassed on short passes or ineffective prompts.
    pub(crate) fn peer_local(&self, home: usize, rows: usize) -> bool {
        let Some(idx) = home.checked_sub(1) else { return true };
        rows <= self.local.borrow().get(idx).copied().unwrap_or(0) || self.prompt_bypassed(idx, rows)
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
        *self.plan.borrow_mut() = None;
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
        // Warm up GPUs (single-GPU and multi-GPU), calibrate multi-GPU expert splits,
        // and build the prompt batch size cost model.
        let total = layers.iter().sum::<usize>();
        let lead_spilling = total > room[0];
        if !streamed && total > 0
            && reads.iter().all(|r| r == &layers) && layers == all.bytes(|_| true)
            && let Some(layer) = layers.iter().position(|&n| n > 0)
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
            let lead_miss = if lead_spilling { own.time_miss(all, layer).ok().flatten() } else { None };
            let mut skipped = vec![false; room.len()];
            if room.len() > 1 && lead_spilling {
                let host = host_token(all, layer).ok();
                at = place_by_speed(&layers, &room, &times, host, lead_miss);
                for card in 1..room.len() {
                    if let Some(t) = times[card] && !peer_beneficial(t, times[0], host, lead_miss) {
                        skipped[card] = true;
                    }
                }
                *self.shares.borrow_mut() = (1..room.len()).map(|card| {
                    let Some([_, many]) = times[card] else { return 0.5 };
                    match lead_miss {
                        Some(miss) => miss / (miss + many),
                        None => times[0].map_or(0.5, |[_, lead]| lead / (lead + many)),
                    }
                }).collect();
                // Only bypass a slower peer on short passes when its weights are also in RAM.
                // Relayed short passes (1..=ROWS) scale linearly on a slower peer (ProductOne per token),
                // whereas CPU batches shared experts; bypass the full relayed range when CPU beats the peer.
                if early && let Some(host) = host {
                    *self.local.borrow_mut() = times[1..].iter().map(|t| {
                        t.map_or(0, |[one, _]| if one > host { super::ROWS } else { 0 })
                    }).collect();
                    let shares: Vec<String> = self.shares.borrow().iter().map(|s| format!("{:.1}%", s * 100.)).collect();
                    let line = format!(
                        "Expert warm-up: {:.0} us/token in RAM, local row limits {:?}, prompt peer shares [{}]",
                        host * 1e6, self.local.borrow(), shares.join(", ")
                    );
                    eprintln!("{line}");
                    self.calibration.borrow_mut().push(line);
                }
            }
            for (i, t) in times.iter().enumerate() {
                let count = at.iter().filter(|&&h| h == i).count();
                let unit = if count == 1 { "layer" } else { "layers" };
                if let Some([one, many]) = t {
                    let note = if skipped[i] { " (skipped: slower than lead/CPU baseline)" } else { "" };
                    let line = format!("GPU {i} expert warm-up: {:.0} us/token, {:.2} ms/{PROMPT} rows, {count} {unit}{note}", one * 1e6, many * 1e3);
                    eprintln!("{line}");
                    self.calibration.borrow_mut().push(line);
                }
            }
            // Build calibrated prompt batch size model from measured rates and placement.
            let lead_layers = at.iter().filter(|&&h| h == 0).count();
            let total_lead_bytes: usize = at.iter().zip(&layers).filter(|&(&h, _)| h == 0).map(|(_, &b)| b).sum();
            let (lead_1, lead_512) = match times.first().copied().flatten() {
                Some([one, many]) => (one, many),
                None => {
                    let miss = lead_miss.unwrap_or(0.05);
                    (miss / PROMPT as f64, miss * 0.15)
                }
            };
            let shares_ref = self.shares.borrow();
            let peers: Vec<(usize, usize, f64, f64)> = (1..room.len()).map(|card| {
                let count = at.iter().filter(|&&h| h == card).count();
                let used_bytes: usize = at.iter().zip(&layers).filter(|&(&h, _)| h == card).map(|(_, &b)| b).sum();
                let headroom = room[card].saturating_sub(used_bytes);
                let share = shares_ref.get(card - 1).copied().unwrap_or(0.5);
                let peer_512 = times.get(card).copied().flatten().map_or(lead_512, |t| t[1]);
                (count, headroom, share, peer_512)
            }).collect();
            drop(shares_ref);
            let copy_bps = match lead_miss {
                Some(miss) if miss > lead_512 && layers[layer] > 0 => {
                    (layers[layer] as f64 / (miss - lead_512)).clamp(1e9, 64e9)
                }
                _ => 6e9,
            };
            let plan = PromptPlan {
                per_layer: all.routing.per_layer,
                used: all.routing.used,
                lead_layers,
                total_lead_bytes,
                peers,
                lead_1,
                lead_512,
                miss_512: lead_miss,
                copy_bps,
            };
            if let Some((shared, row)) = own.prompt_room() {
                let optimal = plan.choose(shared, row);
                let line = format!(
                    "Prompt batch warm-up: optimal {optimal} tokens (lead room {} MiB, {} KiB/row{})",
                    shared >> 20, row >> 10,
                    lead_miss.map_or(String::new(), |m| format!(", miss {:.1} ms/{PROMPT} rows", m * 1e3))
                );
                eprintln!("{line}");
                self.calibration.borrow_mut().push(line);
            }
            *self.plan.borrow_mut() = Some(plan);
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
        let base = self.busy().iter().map(|s| s.most()).fold(own.most(), usize::min);
        if let (Some(plan), Some((shared, row))) = (&*self.plan.borrow(), own.prompt_room()) {
            return plan.choose(shared, row).min(base);
        }
        base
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
    fn speed_ranked_placement_never_uses_net_negative_peers() {
        // 3 GPUs: fast lead (2080S, 16 layers), medium peer (P106, 17 layers), huge slow iGPU (610M, 68 layers).
        // iGPU is slower than CPU on decode (1463 us > 270 us) AND 16x slower than lead miss on prompt (719 ms > 45 ms * 3).
        let layers = vec![300; 41];
        let room = [5000, 5200, 21000];
        let times = [
            Some([94e-6, 4.2e-3]),
            Some([377e-6, 20.4e-3]),
            Some([1463e-6, 719.5e-3]),
        ];
        let at = place_by_speed(&layers, &room, &times, Some(270e-6), Some(45e-3));
        assert_eq!(at.iter().filter(|&&h| h == 0).count(), 24);
        assert_eq!(at.iter().filter(|&&h| h == 1).count(), 17);
        assert_eq!(at.iter().filter(|&&h| h == 2).count(), 0);

        // If GPU 2 is fast (beats GPU 1), GPU 0 fills first, then GPU 2, then GPU 1.
        let fast3 = [
            Some([94e-6, 4.2e-3]),
            Some([377e-6, 20.4e-3]),
            Some([150e-6, 8.0e-3]),
        ];
        let at = place_by_speed(&layers, &[5000, 5200, 5200], &fast3, Some(270e-6), Some(45e-3));
        assert_eq!(at.iter().filter(|&&h| h == 0).count(), 16);
        assert_eq!(at.iter().filter(|&&h| h == 2).count(), 17);
        assert_eq!(at.iter().filter(|&&h| h == 1).count(), 8);

        // When lead GPU has room for all layers, peers get 0 layers.
        let at = place_by_speed(&[300; 10], &[5000, 5200], &times[..2], Some(270e-6), Some(45e-3));
        assert!(at.iter().all(|&h| h == 0));

        // When lead GPU has < 1 layer free (`times[0] == None`), beneficial peer still gets complete layers
        // while a net-negative iGPU gets 0.
        let no_lead = [None, Some([377e-6, 20.4e-3]), Some([1463e-6, 719.5e-3])];
        let at = place_by_speed(&[300; 10], &[100, 1200, 21000], &no_lead, Some(270e-6), Some(45e-3));
        assert_eq!(at.iter().filter(|&&h| h == 1).count(), 4);
        assert_eq!(at.iter().filter(|&&h| h == 2).count(), 0);
        assert_eq!(at.iter().filter(|&&h| h == 0).count(), 6);
    }

    #[test]
    fn prompt_plan_balances_residency_and_amortization() {
        let mib = 1usize << 20;
        let kib = 1usize << 10;
        // Heavily spilling MoE (NemoChonk-like, 1 GPU): large batch amortizes PCIe misses.
        let spilling = PromptPlan {
            per_layer: 512,
            used: 6,
            lead_layers: 28,
            total_lead_bytes: 28 * 1000 * mib,
            peers: vec![],
            lead_1: 0.0002,
            lead_512: 0.019,
            miss_512: Some(0.160),
            copy_bps: 6e9,
        };
        assert_eq!(spilling.choose(2500 * mib, 256 * kib), 4096);
        // With tight VRAM (e.g. large KV cache active), batch shrinks safely below ceiling.
        let tight = spilling.choose(800 * mib, 256 * kib);
        assert!((1024..=1536).contains(&tight), "tight={tight}");

        // Nearly-resident MoE: fits 100% if batch <= 512, spills heavily at 2048/4096.
        let nearly_fit = PromptPlan {
            per_layer: 128,
            used: 4,
            lead_layers: 8,
            total_lead_bytes: 2100 * mib,
            peers: vec![],
            lead_1: 0.0002,
            lead_512: 0.015,
            miss_512: Some(0.200),
            copy_bps: 6e9,
        };
        assert!(nearly_fit.choose(2400 * mib, 256 * kib) <= 512);

        // Multi-GPU with tight peer headroom: caps batch so peer does not evict resident layers.
        let peer_tight = PromptPlan {
            per_layer: 512,
            used: 6,
            lead_layers: 2,
            total_lead_bytes: 2000 * mib,
            peers: vec![(20, 260 * mib, 0.5, 0.080)],
            lead_1: 0.0002,
            lead_512: 0.019,
            miss_512: Some(0.300),
            copy_bps: 6e9,
        };
        let multi = peer_tight.choose(2500 * mib, 256 * kib);
        assert!(multi <= 2048, "multi={multi}");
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
