//! Several GPUs for one model, shared by CUDA and Vulkan over [`Device`].
//! Supports both same-backend multi-GPU peers and cross-backend heterogeneous shards
//! (e.g. CUDA + Vulkan) via [`ShardDevice`](super::registry::ShardDevice).
use super::{
    DefaultDevice,
    device::Device,
    layers::{Linear, product},
    peer::PeerLink,
    profile::Spent,
    registry::{BackendKind, DeviceSpec, ShardDevice, ShardWeight, open_shard},
    standard::{Engine, Vector, Weight, rows},
};
use crate::experts::stores::Beside;
use crate::engine::{
    compute::Raw,
    gpu::{LEAST, Split, cut},
};
use std::{io, ops::Deref, rc::Rc};

fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, why)
}

/// A same-backend GPU beside the first one.
pub(crate) struct Member<D: Device> {
    engine: Engine<D>,
    ordinal: i32,
    limited: bool,
    /// Common intra-GPU communication link (CUDA peer-copy or Vulkan `VK_KHR_device_group`).
    link: PeerLink<D>,
}
/// The rows of a matrix that another same-backend GPU has.
pub(crate) struct Share<D: Device> {
    member: Rc<Member<D>>,
    pub(crate) weight: Weight<D>,
}
/// The rows of a matrix resident on a different-backend GPU shard (e.g. Vulkan beside CUDA).
pub(crate) struct RemoteShare {
    pub(crate) weight: Box<dyn ShardWeight>,
}

/// Acts as the first GPU wherever an [`Engine`] is asked for.
pub struct Team<D: Device = DefaultDevice> {
    first: Engine<D>,
    ordinal: i32,
    /// Whether there is a limit to its bytes.
    limited: bool,
    others: Vec<Rc<Member<D>>>,
    remotes: Vec<Rc<dyn ShardDevice>>,
    /// With a share for each.
    split: Split,
    least: usize,
    calibration: Option<String>,
}
impl<D: Device> Clone for Team<D> {
    fn clone(&self) -> Self {
        Self {
            first: self.first.clone(),
            ordinal: self.ordinal,
            limited: self.limited,
            others: self.others.clone(),
            remotes: self.remotes.clone(),
            split: self.split.clone(),
            least: self.least,
            calibration: self.calibration.clone(),
        }
    }
}
impl<D: Device> From<Engine<D>> for Team<D> {
    fn from(first: Engine<D>) -> Self {
        Self { first, ordinal: 0, limited: false, others: vec![], remotes: vec![], split: Split { shares: vec![1.0], ..Split::default() }, least: LEAST, calibration: None }
    }
}
impl<D: Device> Deref for Team<D> {
    type Target = Engine<D>;
    fn deref(&self) -> &Engine<D> {
        &self.first
    }
}
impl<D: Device> Team<D> {
    /// `shares`: how much of a matrix each GPU gets, in any unit. Without them all get the same.
    pub fn open(gpus: &[i32], shares: &[f64]) -> io::Result<Self> {
        let specs: Vec<DeviceSpec> = gpus
            .iter()
            .map(|&ordinal| DeviceSpec { backend: None, ordinal, limit: None })
            .collect();
        let primary = D::NAME.parse::<BackendKind>().unwrap_or(BackendKind::Cuda);
        Self::open_specs(primary, &specs, &Split { shares: shares.to_vec(), ..Split::default() })
    }
    /// Opens a team that may span multiple backends (e.g. `0:cuda,0:vulkan`).
    /// The first entry runs on the primary backend `primary`; subsequent entries on the same
    /// backend use native peer transfers, while entries on other backends attach as heterogeneous shards.
    pub fn open_specs(primary: BackendKind, specs: &[DeviceSpec], split: &Split) -> io::Result<Self> {
        let (&first_spec, rest) = specs.split_first().ok_or_else(|| bad("no GPU"))?;
        if let Some(b) = first_spec.backend && b != primary {
            return Err(bad(&format!("first GPU must use the primary backend {primary}, got {b}")));
        }
        let shares = &split.shares;
        let shares = if shares.is_empty() { vec![1.0; specs.len()] } else { shares.to_vec() };
        if shares.len() != specs.len() {
            return Err(bad("a split needs a share for each GPU"));
        }
        if !shares.iter().all(|s| s.is_finite() && *s >= 0.0) || shares[0] == 0.0 {
            return Err(bad("shares cannot be negative, and the first GPU needs one"));
        }
        let mut same_specs = vec![(first_spec, shares[0])];
        let mut remote_specs = Vec::new();
        for (&spec, &share) in rest.iter().zip(&shares[1..]) {
            if let Some(other) = spec.backend.filter(|&b| b != primary) {
                remote_specs.push((other, spec, share));
            } else {
                same_specs.push((spec, share));
            }
        }
        let ordinals: Vec<i32> = same_specs.iter().map(|(s, _)| s.ordinal).collect();
        let opened = D::open_group(&ordinals)?;
        let mut engines = opened.into_iter().zip(&same_specs).map(|(dev, (spec, _))| {
            let e = Engine::<D>(dev);
            spec.limit.into_iter().for_each(|n| e.0.limit(n));
            e
        });
        let first = engines.next().ok_or_else(|| bad("no GPU"))?;
        let mut others = Vec::new();
        let mut ordered_shares = vec![shares[0]];
        for (engine, &(spec, share)) in engines.zip(&same_specs[1..]) {
            let link = PeerLink::open(&first, &engine, spec.ordinal)?;
            others.push(Rc::new(Member { engine, ordinal: spec.ordinal, limited: spec.limit.is_some(), link }));
            ordered_shares.push(share);
        }
        let mut remotes = Vec::new();
        for (other, spec, share) in remote_specs {
            let shard = open_shard(other, spec.ordinal)?;
            spec.limit.into_iter().for_each(|n| shard.limit(n));
            remotes.push(shard);
            ordered_shares.push(share);
        }
        Ok(Self {
            first,
            ordinal: first_spec.ordinal,
            limited: first_spec.limit.is_some(),
            others,
            remotes,
            split: Split { shares: ordered_shares, ..split.clone() },
            least: LEAST,
            calibration: None,
        })
    }
    /// Choose which same-backend GPU is best suited as the lead (holding KV cache, activations,
    /// dense weights, and the hot-expert cache) from `(gbps, free_vram_bytes)` pairs.
    /// Prefers cards that fit `dense + 512 MiB` headroom; among cards that fit, the fastest wins.
    fn choose_lead(candidates: &[(f64, usize)], dense: Option<u64>) -> usize {
        if candidates.len() <= 1 {
            return 0;
        }
        let need = dense.unwrap_or(0) as usize + (512 << 20);
        let max_vram = candidates.iter().map(|&(_, v)| v).max().unwrap_or(1);
        let score = |(gbps, vram): (f64, usize)| {
            let fit = if dense.is_some() {
                (vram as f64 / need.max(1) as f64).min(1.0)
            } else {
                (vram as f64 / max_vram.max(1) as f64).sqrt()
            };
            gbps * fit * fit
        };
        let base = score(candidates[0]);
        let (best_i, best_s) = candidates.iter().enumerate()
            .map(|(i, &c)| (i, score(c)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((0, base));
        // Keep the user's first GPU unless another card is >10% better.
        if best_i > 0 && best_s > base * 1.10 { best_i } else { 0 }
    }
    /// Promote `self.others[peer_idx]` to become `self.first` (lead GPU), demoting the previous
    /// lead into `self.others[peer_idx]` and re-probing peer links/events against the new lead.
    fn promote_lead(&mut self, peer_idx: usize) -> io::Result<()> {
        let old_first = self.first.clone();
        let old_ord = self.ordinal;
        let old_lim = self.limited;
        let new_first = self.others[peer_idx].engine.clone();
        let new_ord = self.others[peer_idx].ordinal;
        let new_lim = self.others[peer_idx].limited;
        let mut peer_specs: Vec<(Engine<D>, i32, bool)> = self.others.iter().enumerate().map(|(i, m)| {
            if i == peer_idx {
                (old_first.clone(), old_ord, old_lim)
            } else {
                (m.engine.clone(), m.ordinal, m.limited)
            }
        }).collect();
        self.first = new_first;
        self.ordinal = new_ord;
        self.limited = new_lim;
        self.others.clear();
        for (engine, ordinal, limited) in peer_specs.drain(..) {
            let link = PeerLink::open(&self.first, &engine, ordinal)?;
            self.others.push(Rc::new(Member { engine, ordinal, limited, link }));
        }
        if self.split.shares.len() > peer_idx + 1 {
            self.split.shares.swap(0, peer_idx + 1);
        }
        Ok(())
    }
    /// Measure each GPU's sustained matrix rate (both single-row decode and batched
    /// prefill) and peer round-trip floor across same-backend peers and cross-backend
    /// remotes. Evaluates all same-backend GPUs first to promote the best card to lead
    /// (for KV cache, dense weights, and hot experts). When `dense` exceeds the lead GPU's
    /// comfortable budget (`78%` of free VRAM), offload only the minimum excess share onto
    /// peers while keeping small matrices on the lead.
    pub(crate) fn tune_matrices(&mut self, dense: Option<u64>) -> io::Result<()> {
        if self.others.is_empty() && self.remotes.is_empty() { return Ok(()); }
        const COLS: usize = 4096;
        const ROWS: usize = 8192;
        const BATCH: usize = 128;
        const STRIDE: usize = COLS / 32 * 34;
        let matrix = |rows| Raw {
            kind: 8, dims: vec![COLS as u64, rows as u64], data: vec![1; rows * STRIDE],
        };
        let input = vec![0.5; COLS];
        let batch_input = vec![0.5; COLS * BATCH];
        let time = |run: &mut dyn FnMut() -> io::Result<()>| -> io::Result<f64> {
            // Wake the GPU out of idle power states before taking samples.
            let wake = std::time::Instant::now();
            run()?;
            while wake.elapsed() < std::time::Duration::from_millis(40) {
                run()?;
            }
            let mut samples = [0.; 7];
            for t in &mut samples {
                let start = std::time::Instant::now();
                run()?;
                *t = start.elapsed().as_secs_f64().max(1e-9);
            }
            samples.sort_by(f64::total_cmp);
            Ok(samples[3])
        };
        // Evaluate every same-backend GPU standalone so the fastest capable card becomes lead
        // (holding KV cache, activations, dense weights, and hot experts) even if not listed first.
        let mut lead_note = None;
        if !self.others.is_empty() {
            let mut standalone = Vec::with_capacity(self.count());
            for i in 0..self.count() {
                let eng = self.engine(i);
                let free = self.free(i, false)?;
                let x = eng.upload(&input)?;
                let raw = matrix(ROWS);
                let w = D::matrix(eng, raw.kind, raw.dims, raw.data)?;
                let s1 = time(&mut || {
                    let _y = product(eng, &w, &x, 1)?;
                    eng.synchronize()
                })?;
                let gbps = (ROWS * STRIDE) as f64 / s1 / 1e9;
                standalone.push((gbps, free));
            }
            let best = Self::choose_lead(&standalone, dense);
            if best > 0 {
                let (gbps, free) = standalone[best];
                self.promote_lead(best - 1)?;
                let note = format!("Lead GPU selected: device {} ({gbps:.1} GB/s, {} MiB free)", self.ordinal, free >> 20);
                eprintln!("{note}");
                lead_note = Some(note);
            }
        }
        let mut shares = Vec::with_capacity(self.count() + self.remotes.len());
        let first_x = self.first.upload(&input)?;
        let first_bx = self.first.upload(&batch_input)?;
        let (first_1, first_batch) = {
            let raw = matrix(ROWS);
            let w = D::matrix(&self.first, raw.kind, raw.dims, raw.data)?;
            let s1 = time(&mut || {
                let _y = product(&self.first, &w, &first_x, 1)?;
                self.first.synchronize()
            })?;
            let sb = time(&mut || {
                let _y = product(&self.first, &w, &first_bx, BATCH as u32)?;
                self.first.synchronize()
            })?;
            (s1, sb)
        };
        let lead_rate = 1. / first_1;
        shares.push(lead_rate);
        let mut floor = 0f64;
        for m in &self.others {
            let probe = |rows, x: &Vector<D>, batch: u32| {
                let raw = matrix(rows);
                let w = D::matrix(&m.engine, raw.kind, raw.dims, raw.data)?;
                let out = self.first.output(rows * batch as usize)?;
                time(&mut || {
                    m.link.signal_ready(&self.first)?;
                    m.run("", x, batch, &[&w], std::slice::from_ref(&out))?;
                    m.link.wait_done(&self.first)?;
                    self.first.synchronize()
                })
            };
            let large = probe(ROWS, &first_x, 1)?;
            let small = probe(64, &first_x, 1)?;
            let batch_large = probe(ROWS, &first_bx, BATCH as u32)?;
            let rate_1 = 1. / (large - small).max(large * 0.25);
            let rate_b = lead_rate * (first_batch / batch_large);
            let eff = rate_1.min(rate_b);
            let asym = (rate_1 / eff).max(1.);
            floor = floor.max(small * asym);
            shares.push(eff);
        }
        for peer in &self.remotes {
            let probe = |rows, x: &[f32]| {
                let w = peer.load_matrix(matrix(rows))?;
                time(&mut || w.forward_host(x).map(drop))
            };
            let large = probe(ROWS, &input)?;
            let small = probe(64, &input)?;
            let batch_large = probe(ROWS, &batch_input)?;
            let rate_1 = 1. / (large - small).max(large * 0.25);
            let rate_b = lead_rate * (first_batch / batch_large);
            let eff = rate_1.min(rate_b);
            let asym = (rate_1 / eff).max(1.);
            floor = floor.max(small * asym);
            shares.push(eff);
        }
        // Compute whether dense weights exceed the lead GPU's comfortable budget (78% of free VRAM,
        // leaving ~22% for KV cache, scratch, and staging — keeping dense matmuls off slower peers
        // whenever possible so peers can dedicate their VRAM to 100%-resident sparse experts).
        let free0 = self.free(0, false)? as f64;
        let budget0 = free0 * 0.78;
        let need_share = dense.map_or(0.0, |d| {
            let d = d as f64;
            if d > budget0 && d > 0.0 {
                // Account for ~20% of dense weights in small unsplit matrices.
                ((d - budget0) / (d * 0.80)).clamp(0.0, 0.50)
            } else {
                0.0
            }
        });
        let raw_sum: f64 = shares.iter().sum();
        let mut kept = shares.clone();
        if need_share == 0.0 {
            // Drop peers whose share is too small to amortize cross-GPU sync and copy overhead
            // (especially under PCIe contention from expert refills).
            const MIN_SHARE: f64 = 0.15;
            for s in &mut kept[1..] {
                if raw_sum > 0. && *s / raw_sum < MIN_SHARE {
                    *s = 0.0;
                }
            }
        } else {
            // Dense weights exceed GPU 0's budget: ensure peers take at least `need_share`
            // (distributed proportionally to peer speed) instead of an uncalibrated 50/50 split.
            let raw_peer: f64 = kept[1..].iter().sum();
            let cur_share = if raw_sum > 0. { raw_peer / raw_sum } else { 0.0 };
            if cur_share < need_share && raw_peer > 0.0 {
                let target_peer = lead_rate * need_share / (1.0 - need_share);
                let scale = target_peer / raw_peer;
                for s in &mut kept[1..] {
                    *s *= scale;
                }
            }
        }
        let peer_sum: f64 = kept[1..].iter().sum();
        let moved = (peer_sum / (lead_rate + peer_sum)).max(0.01);
        // Splitting breaks even only when the work moved off the lead GPU covers the peer round-trip floor.
        let least = ((ROWS * STRIDE) as f64 * floor * lead_rate / moved) as usize;
        // When offloading for capacity, cap the split threshold at 32 MiB so tiny router/stream
        // matrices stay on GPU 0 while large attention/FFN/output matrices still offload enough VRAM.
        self.least = if need_share > 0.0 { least.clamp(LEAST, 32 << 20) } else { least.max(LEAST) };
        for rate in &mut shares {
            *rate *= (ROWS * STRIDE) as f64 / 1e9;
        }
        let sum: f64 = kept.iter().sum();
        let pcts: Vec<String> = kept.iter().map(|r| format!("{:.1}%", if sum > 0. { r / sum * 100. } else { 0. })).collect();
        let line = if peer_sum == 0.0 {
            self.split.matrices = false;
            format!("Matrix warm-up: {shares:.1?} GB/s, dense matrices on lead GPU")
        } else {
            format!("Matrix warm-up: {shares:.1?} GB/s, shares [{}], splitting from {} MiB", pcts.join(", "), self.least >> 20)
        };
        eprintln!("{line}");
        self.calibration = Some(match lead_note {
            Some(note) => format!("{note}\n{line}"),
            None => line,
        });
        for rate in &mut kept {
            *rate *= (ROWS * STRIDE) as f64 / 1e9;
        }
        self.split.shares = kept;
        Ok(())
    }
    /// Calibration summary for server startup output.
    pub(crate) fn calibration(&self) -> Option<String> {
        if self.others.is_empty() && self.remotes.is_empty() {
            return None;
        }
        if let Some(line) = &self.calibration {
            return Some(line.clone());
        }
        let mode = match (self.split.matrices, self.split.experts) {
            (true, true) => "all",
            (true, false) => "matrices",
            (false, true) => "experts",
            (false, false) => "none",
        };
        if !self.split.matrices {
            return Some(format!("Matrix split: {mode} (dense matrices on lead GPU)"));
        }
        let sum: f64 = self.split.shares.iter().sum();
        let pcts: Vec<String> = self.split.shares.iter().map(|r| format!("{:.1}%", if sum > 0. { r / sum * 100. } else { 0. })).collect();
        Some(format!("Matrix split: {mode}, shares [{}], splitting from {} MiB", pcts.join(", "), self.least >> 20))
    }
    /// Splits matrices of `bytes` and more.
    pub fn least(self, bytes: usize) -> Self {
        Self { least: bytes, ..self }
    }
    /// `Engine::timeline` of each GPU, those of other backends last.
    pub fn timelines(&self, on: bool) -> io::Result<Vec<Vec<Spent>>> {
        let own = (0..self.count()).map(|i| self.engine(i).0.timeline(on));
        own.chain(self.remotes.iter().map(|r| r.timeline(on))).collect()
    }
    /// Waits for all work on all GPUs.
    pub(crate) fn finish(&self) -> io::Result<()> {
        (0..self.count()).try_for_each(|i| self.engine(i).synchronize())?;
        self.remotes.iter().try_for_each(|r| r.synchronize())
    }
    /// The experts of GPUs of other backends, at most `limit` bytes on each.
    pub(crate) fn beside(&self, limit: usize) -> Beside {
        let some = self.split.experts && limit > 0;
        Beside::new(self.remotes.iter().filter(|_| some).filter_map(|r| r.experts(limit)).collect())
    }
    /// Bytes in use on each GPU, those of other backends last, and what of that is for experts.
    pub(crate) fn used_with(&self, own: impl Iterator<Item = usize>, beside: &Beside) -> Vec<[usize; 2]> {
        let live = self.used().into_iter().zip(own);
        let others = beside.bytes().into_iter().chain(std::iter::repeat(0));
        live.chain(self.remotes.iter().map(|r| r.live_bytes()).zip(others)).map(|(all, experts)| [all, experts]).collect()
    }
    /// How many same-backend GPUs the list has.
    pub fn count(&self) -> usize {
        1 + self.others.len()
    }
    /// Cross-backend remote shards attached to this team.
    pub fn remotes(&self) -> &[Rc<dyn ShardDevice>] {
        &self.remotes
    }
    /// GPU `i` of the same-backend list.
    pub(crate) fn engine(&self, i: usize) -> &Engine<D> {
        if i == 0 { &self.first } else { &self.others[i - 1].engine }
    }
    /// Whether GPU `i` may have experts.
    pub(crate) fn takes_experts(&self, i: usize) -> bool {
        i == 0 || self.split.experts
    }
    /// GPU `i` and all others of the list on the same card.
    fn neighbours(&self, i: usize) -> impl Iterator<Item = &Engine<D>> {
        let ordinal = |i: usize| if i == 0 { self.ordinal } else { self.others[i - 1].ordinal };
        (0..self.count()).filter(move |&j| ordinal(j) == ordinal(i)).map(|j| self.engine(j))
    }
    /// Bytes free on GPU `i`. `exact`: only memory in large pieces, for which the pools of its card give back what they keep.
    pub(crate) fn free(&self, i: usize, exact: bool) -> io::Result<usize> {
        if exact {
            self.trim(i)?;
        }
        let kept = |e: &Engine<D>| Ok::<_, io::Error>(if exact { 0 } else { e.0.spare()? as usize });
        let e = self.engine(i);
        let free = e.0.free_bytes()? as usize;
        // Those with a limit know their part of the card.
        if if i == 0 { self.limited } else { self.others[i - 1].limited } {
            return Ok(free + kept(e)?);
        }
        let (mut all, mut n) = (free, 0);
        for e in self.neighbours(i) {
            all += e.stats().live_bytes + kept(e)?;
            n += 1;
        }
        Ok((free + kept(e)?).min((all / n).saturating_sub(e.stats().live_bytes)))
    }
    /// `Engine::trim` for GPU `i` and its neighbours.
    pub(crate) fn trim(&self, i: usize) -> io::Result<()> {
        self.neighbours(i).try_for_each(|e| e.trim().map(drop))
    }
    /// Does `work` on GPU `i`, which is not the first one.
    pub(crate) fn visit<const N: usize>(
        &self,
        i: usize,
        inputs: [&Vector<D>; N],
        n: usize,
        work: impl FnOnce([Vector<D>; N]) -> io::Result<Vector<D>>,
    ) -> io::Result<Vector<D>> {
        let m = &self.others[i - 1];
        let out = self.first.output(n)?;
        m.link.signal_ready(&self.first)?;
        let go = || {
            m.engine.0.component(self.first.0.part());
            m.link.wait_ready(&m.engine)?;
            let mut near = Vec::with_capacity(N);
            for x in inputs {
                near.push(m.link.send(&m.engine, x)?);
            }
            let y = work(near.try_into().map_err(|_| bad("an input is missing"))?)?;
            m.link.recv(&m.engine, &out, &y)?;
            m.link.signal_done(&m.engine)?;
            m.link.wait_done(&self.first)
        };
        go().inspect_err(|_| drop(m.engine.synchronize()))?;
        Ok(out)
    }
    /// Splits a prompt across same-backend peer `i` (prefix `n` rows via `PeerLink`)
    /// and the lead GPU (remaining suffix rows) so both execute in parallel.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn visit_split(
        &self,
        i: usize,
        beside: &Beside,
        all: &mut crate::experts::routed::Experts,
        scores: &Vector<D>,
        latent: &Vector<D>,
        n: usize,
        peer: impl FnOnce(&mut crate::experts::routed::Experts, Vector<D>, Vector<D>) -> io::Result<Vector<D>>,
        local: impl FnOnce(&mut crate::experts::routed::Experts, Vector<D>, Vector<D>) -> io::Result<Vector<D>>,
    ) -> io::Result<Vector<D>> {
        let m = &self.others[i - 1];
        let rows = latent.elements() / all.routing.latent;
        let (a, b) = (n * all.routing.per_layer, n * all.routing.latent);
        let (s_head, x_head) = (self.first.part(scores, 0, a)?, self.first.part(latent, 0, b)?);
        let (s_tail, x_tail) = (
            self.first.part(scores, a, scores.elements() - a)?,
            self.first.part(latent, b, latent.elements() - b)?,
        );
        let out = self.first.output(b)?;
        let sample = beside.wants_peer_sample(i);
        m.link.signal_ready(&self.first)?;
        let start = std::time::Instant::now();
        let go = || {
            m.engine.0.component(self.first.0.part());
            m.link.wait_ready(&m.engine)?;
            let (s, x) = (m.link.send(&m.engine, &s_head)?, m.link.send(&m.engine, &x_head)?);
            let y = peer(all, s, x)?;
            m.link.recv(&m.engine, &out, &y)?;
            m.link.signal_done(&m.engine)
        };
        go().inspect_err(|_| drop(m.engine.synchronize()))?;
        let suffix = local(all, s_tail, x_tail);
        if sample && suffix.is_ok() {
            // Measure true GPU 0 completion before waiting on the peer so async GPU 0 launches
            // do not under-report `local_secs` and starve the peer's share.
            self.first.synchronize()?;
            let local_secs = start.elapsed().as_secs_f64();
            m.link.wait_done(&self.first)?;
            m.engine.synchronize()?;
            let total_secs = start.elapsed().as_secs_f64();
            beside.learn_peer(i, n, rows - n, local_secs, total_secs);
        } else {
            m.link.wait_done(&self.first)?;
        }
        let suffix = suffix?;
        self.first.join(&[out, suffix])
    }
    /// Splits a pre-routed prompt across same-backend peer `i` (prefix `n` rows of `latent` via
    /// `PeerLink`) and the lead GPU (remaining suffix rows). Because routing already ran once on
    /// the lead GPU, `scores` never crosses the peer link and the peer launches asynchronously
    /// without blocking the host before the lead starts its half.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn visit_split_latent(
        &self,
        i: usize,
        beside: &Beside,
        all: &mut crate::experts::routed::Experts,
        latent: &Vector<D>,
        n: usize,
        peer: impl FnOnce(&mut crate::experts::routed::Experts, Vector<D>) -> io::Result<Vector<D>>,
        local: impl FnOnce(&mut crate::experts::routed::Experts, Vector<D>) -> io::Result<Vector<D>>,
    ) -> io::Result<Vector<D>> {
        let m = &self.others[i - 1];
        let rows = latent.elements() / all.routing.latent;
        let b = n * all.routing.latent;
        let x_head = self.first.part(latent, 0, b)?;
        let x_tail = self.first.part(latent, b, latent.elements() - b)?;
        let out = self.first.output(b)?;
        let sample = beside.wants_peer_sample(i);
        m.link.signal_ready(&self.first)?;
        let start = std::time::Instant::now();
        let go = || {
            m.engine.0.component(self.first.0.part());
            m.link.wait_ready(&m.engine)?;
            let x = m.link.send(&m.engine, &x_head)?;
            let y = peer(all, x)?;
            m.link.recv(&m.engine, &out, &y)?;
            m.link.signal_done(&m.engine)
        };
        go().inspect_err(|_| drop(m.engine.synchronize()))?;
        let suffix = local(all, x_tail);
        if sample && suffix.is_ok() {
            self.first.synchronize()?;
            let local_secs = start.elapsed().as_secs_f64();
            m.link.wait_done(&self.first)?;
            m.engine.synchronize()?;
            let total_secs = start.elapsed().as_secs_f64();
            beside.learn_peer(i, n, rows - n, local_secs, total_secs);
        } else {
            m.link.wait_done(&self.first)?;
        }
        let suffix = suffix?;
        self.first.join(&[out, suffix])
    }
    /// Free bytes of each GPU (same-backend first, then remote shards).
    pub fn unused(&self) -> io::Result<Vec<u64>> {
        let mut out: Vec<u64> = (0..self.count())
            .map(|i| self.engine(i).available_bytes())
            .collect::<io::Result<_>>()?;
        for r in &self.remotes {
            out.push(r.available_bytes()?);
        }
        Ok(out)
    }
    /// Bytes in use on each same-backend GPU.
    pub fn used(&self) -> Vec<usize> {
        (0..self.count()).map(|i| self.engine(i).stats().live_bytes).collect()
    }

    /// Loads a matrix, split across same-backend peers and/or cross-backend remote shards
    /// when its size and format allow it.
    pub(crate) fn matrix(&self, raw: Raw) -> io::Result<Linear<D>> {
        let total_others = self.others.len() + self.remotes.len();
        let rows = match raw.dims[..] {
            [_, rows]
                if crate::quant::blocks::divides(raw.kind)
                    && self.split.matrices
                    && raw.data.len() >= self.least
                    && total_others > 0 =>
            {
                rows as usize
            }
            _ => return Linear::new(D::matrix(&self.first, raw.kind, raw.dims, raw.data)?),
        };
        let parts = cut(rows, &self.split.shares);
        let load = |e: &Engine<D>, from: usize, n: usize| {
            let part = raw.rows(from, n)?;
            D::matrix(e, part.kind, part.dims, part.data)
        };
        let (mut at, mut rest, mut remotes) = (parts[0], vec![], vec![]);
        for (member, &n) in self.others.iter().zip(&parts[1..1 + self.others.len()]) {
            if n > 0 {
                rest.push(Share { member: member.clone(), weight: load(&member.engine, at, n)? });
                at += n;
            }
        }
        for (shard, &n) in self.remotes.iter().zip(&parts[1 + self.others.len()..]) {
            if n > 0 {
                let part = raw.rows(at, n)?;
                remotes.push(RemoteShare { weight: shard.load_matrix(part)? });
                at += n;
            }
        }
        Ok(Linear::new(load(&self.first, 0, parts[0])?)?.with(rest, remotes))
    }
}

/// The products that one same-backend GPU computes for the first one.
struct Task<'a, D: Device> {
    member: &'a Member<D>,
    weights: Vec<&'a Weight<D>>,
    /// On the first GPU.
    results: Vec<Vector<D>>,
}
impl<D: Device> Member<D> {
    fn run(
        &self,
        part: &'static str,
        x: &Vector<D>,
        rows: u32,
        weights: &[&Weight<D>],
        results: &[Vector<D>],
    ) -> io::Result<()> {
        self.engine.0.component(part);
        self.link.wait_ready(&self.engine)?;
        let x = self.link.send(&self.engine, x)?;
        for (y, to) in several(&self.engine, weights, &x, rows)?.iter().zip(results) {
            self.link.recv(&self.engine, to, y)?;
        }
        self.link.signal_done(&self.engine)
    }
}
fn several<D: Device>(e: &Engine<D>, ws: &[&Weight<D>], x: &Vector<D>, rows: u32) -> io::Result<Vec<Vector<D>>> {
    match ws {
        [w] => Ok(vec![product(e, w, x, rows)?]),
        _ => D::matmul_each(e, ws, x, rows),
    }
}
/// The products of matrices, some of them split across same-backend peers and/or cross-backend shards,
/// with the same input on the first GPU `e`.
pub(crate) fn products<D: Device>(all: &[&Linear<D>], e: &Engine<D>, x: &Vector<D>) -> io::Result<Vec<Vector<D>>> {
    let cols = all.first().ok_or_else(|| bad("no matrix"))?.input_width();
    let n = rows(x.elements(), cols)?;
    let mut tasks: Vec<Task<D>> = vec![];
    for s in all.iter().flat_map(|m| m.others()) {
        let i = tasks.iter().position(|t| std::ptr::eq(t.member, &*s.member)).unwrap_or_else(|| {
            tasks.push(Task { member: &s.member, weights: vec![], results: vec![] });
            tasks.len() - 1
        });
        tasks[i].results.push(e.output(n as usize * s.weight.dims[1] as usize)?);
        tasks[i].weights.push(&s.weight);
    }
    let has_remote = all.iter().any(|m| !m.remotes().is_empty());
    let host_x = if has_remote { Some(e.download(x)?) } else { None };
    let work = || {
        for t in &tasks {
            t.member.link.signal_ready(e)?;
            t.member.run(e.0.part(), x, n, &t.weights, &t.results)?;
        }
        let own = several(e, &all.iter().map(|m| m.own()).collect::<Vec<_>>(), x, n)?;
        tasks.iter().try_for_each(|t| t.member.link.wait_done(e))?;
        Ok(own)
    };
    let own = work().inspect_err(|_: &io::Error| {
        tasks.iter().for_each(|t| drop(t.member.engine.synchronize()));
    })?;
    let mut results: Vec<_> = tasks.iter().map(|t| t.results.iter()).collect();
    let mut join = |(m, own): (&&Linear<D>, Vector<D>)| {
        if !m.is_split() {
            return Ok(own);
        }
        let wide = m.output_width();
        let (out, mut at) = (e.output(n as usize * wide)?, 0);
        let mut put = |part: &Vector<D>| {
            let k = part.elements() / n as usize;
            let done = e.0.copy_columns(&out.0, 4 * wide, 4 * at, &part.0, 4 * k, n as usize);
            at += k;
            done
        };
        put(&own)?;
        for s in m.others() {
            let i = tasks.iter().position(|t| std::ptr::eq(t.member, &*s.member));
            put(i.and_then(|i| results[i].next()).ok_or_else(|| bad("a part is missing"))?)?;
        }
        if let Some(hx) = host_x.as_deref() {
            for r in m.remotes() {
                let y = r.weight.forward_host(hx)?;
                let uploaded = e.upload(&y)?;
                put(&uploaded)?;
            }
        }
        Ok(out)
    };
    all.iter().zip(own).map(&mut join).collect()
}
/// Whether a launch takes all of these together.
pub(crate) fn alike<D: Device>(all: &[&Linear<D>]) -> bool {
    all.iter().all(|m| m.plain_kind() && m.input_width() == all[0].input_width())
}

/// Send the prefix to the layer's resident GPU and run the suffix through the
/// lead's normal miss path while the remote commands are in flight.
#[allow(clippy::too_many_arguments)]
pub(crate) fn split_prompt<D: Device>(
    e: &Engine<D>, beside: &crate::experts::stores::Beside, other: &dyn crate::experts::stores::ExpertStore,
    all: &mut crate::experts::routed::Experts, layer: usize, bias: &[f32],
    scores: &Vector<D>, latent: &Vector<D>, n: usize,
    local: impl FnOnce(&mut crate::experts::routed::Experts, &Vector<D>, &Vector<D>) -> io::Result<Vector<D>>,
) -> io::Result<Vector<D>> {
    let rows = latent.elements() / all.routing.latent;
    let (a, b) = (n * all.routing.per_layer, n * all.routing.latent);
    let inputs = e.download(&e.join(&[e.part(scores, 0, a)?, e.part(latent, 0, b)?])?)?;
    let (s, x) = inputs.split_at(a);
    let tail = |v: &Vector<D>, at| e.part(v, at, v.elements() - at);
    let (scores, latent) = (tail(scores, a)?, tail(latent, b)?);
    let start = std::time::Instant::now();
    let pending = other.submit(all, layer, bias, s, x)?;
    let suffix = local(all, &scores, &latent);
    let local_secs = start.elapsed().as_secs_f64();
    // Retire the transfer even if the lead needs a smaller chunk and will retry.
    let prefix = pending();
    let total_secs = start.elapsed().as_secs_f64();
    let suffix = suffix?;
    let prefix = prefix?;
    beside.learn(layer, n, rows - n, local_secs, total_secs);
    e.join(&[e.upload(&prefix)?, suffix])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(any(backend = "cuda", backend = "vulkan"))]
    use crate::gpu::Layer;

    #[test]
    fn parts_cover_all_rows() {
        assert_eq!(cut(1000, &[1.0, 1.0]), [512, 488]);
        assert_eq!(cut(1024, &[3.0, 1.0]), [768, 256]);
        assert_eq!(cut(1000, &[1.0, 0.0, 1.0]), [512, 0, 488]);
        assert_eq!(cut(1000, &[1.0, 1.0, 0.0]), [512, 488, 0]);
        assert_eq!(cut(40, &[1.0, 1.0]), [40, 0]);
        for rows in [1, 63, 64, 65, 129, 777, 4096] {
            for shares in [&[1.0, 9.0][..], &[0.01, 1.0, 1.0], &[1.0], &[5.0, 0.0, 0.1, 2.0]] {
                let parts = cut(rows, shares);
                assert_eq!(parts.len(), shares.len());
                assert_eq!(parts.iter().sum::<usize>(), rows);
                assert!(parts[0] > 0);
            }
        }
    }

    #[cfg(backend = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn split_products_match_one_gpu() {
        let team = Team::<crate::gpu::cuda::Device>::open(&[0, 0], &[3.0, 1.0]).unwrap().least(0);
        let one = Engine::<crate::gpu::cuda::Device>::new(0).unwrap();
        let raw = |cols: usize, rows: usize, by: usize| {
            let x: Vec<f32> = (0..cols * rows).map(|i| ((i * by + 7) % 997) as f32 / 498.5 - 1.).collect();
            Raw::of_floats(&x, vec![cols as u64, rows as u64])
        };
        let a = team.matrix(raw(256, 300, 13)).unwrap();
        let b = team.matrix(raw(256, 180, 29)).unwrap();
        let a1 = Linear::new(one.load(&mut io::Cursor::new(raw(256, 300, 13).data), &crate::gguf::Tensor { name: String::new(), dims: vec![256, 300], kind: 0, offset: 0, bytes: 256 * 300 * 4 }).unwrap()).unwrap();
        let b1 = Linear::new(one.load(&mut io::Cursor::new(raw(256, 180, 29).data), &crate::gguf::Tensor { name: String::new(), dims: vec![256, 180], kind: 0, offset: 0, bytes: 256 * 180 * 4 }).unwrap()).unwrap();
        let x: Vec<f32> = (0..256 * 3).map(|i| ((i * 19 + 3) % 251) as f32 / 125.5 - 1.).collect();
        let all = Linear::forward_each(&[&a, &b], &team, &team.upload(&x).unwrap()).unwrap();
        let want = [a1.forward(&one, &one.upload(&x).unwrap()).unwrap(), b1.forward(&one, &one.upload(&x).unwrap()).unwrap()];
        for (got, want) in all.iter().zip(&want) {
            let (g, w) = (team.download(got).unwrap(), one.download(want).unwrap());
            assert_eq!(g.len(), w.len());
            assert!(g.iter().zip(&w).all(|(a, b)| (a - b).abs() < 1e-4));
        }
    }

    #[test]
    fn the_option_says_what_is_split() {
        let split = |s: &str| s.parse::<Split>();
        assert_eq!(split("all").unwrap(), Split::default());
        assert_eq!(split("all: 3, 1").unwrap(), Split { shares: vec![3., 1.], ..Split::default() });
        assert_eq!(split("matrices:1,0.5").unwrap(), Split { matrices: true, experts: false, shares: vec![1., 0.5] });
        assert_eq!(split("experts").unwrap(), Split { matrices: false, experts: true, shares: vec![] });
        for wrong in ["", "3,1", "layers", "all:", "all:a", "experts:1,1"] {
            assert!(split(wrong).is_err(), "{wrong}");
        }
    }

    /// One card twice, with each pair of kernels: the rows of both halves, joined, are those of the whole matrix.
    #[cfg(any(backend = "cuda", backend = "vulkan"))]
    /// No buffers go beyond the limit of a GPU, and what they give back is free again.
    #[allow(dead_code)]
    fn limits_hold<D: Device>(primary: BackendKind) {
        const MIB: usize = 1 << 20;
        let team = Team::<D>::open_specs(primary, &["0=400".parse().unwrap()], &Split::default()).unwrap();
        let free = team.free(0, true).unwrap();
        assert!(free <= 400 * MIB && free > 300 * MIB, "{free}");
        for recycle in [true, false] {
            for _ in 0..3 {
                let get = |mib: usize| team.0.allocate(mib * MIB, recycle);
                let held = [get(150).unwrap(), get(150).unwrap()];
                assert!(team.free(0, false).unwrap() <= 101 * MIB);
                assert_eq!(get(150).map(drop).unwrap_err().kind(), io::ErrorKind::OutOfMemory);
                drop(held);
                assert!(team.free(0, true).unwrap() > 300 * MIB);
            }
        }
    }
    #[cfg(backend = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn limits_hold_with_cuda() {
        limits_hold::<crate::gpu::cuda::Device>(BackendKind::Cuda);
    }
    #[cfg(backend = "vulkan")]
    #[test]
    #[ignore = "requires Vulkan"]
    fn limits_hold_with_vulkan() {
        limits_hold::<crate::gpu::vulkan::Device>(BackendKind::Vulkan);
    }
    fn halves_join<D: Device>(primary: BackendKind, gpus: &str, shares: &[f64]) {
        let specs: Vec<DeviceSpec> = gpus.split(',').map(|s| s.parse().unwrap()).collect();
        let team = Team::<D>::open_specs(primary, &specs, &Split { shares: shares.to_vec(), ..Split::default() }).unwrap().least(0);
        assert_eq!(1 + team.others.len() + team.remotes.len(), specs.len());
        let one = Engine::<D>::new(0).unwrap();
        let (cols, rows) = (512, 777);
        let made = |n: usize, by: usize| (0..n).map(|i| ((i * by + 7) % 997) as f32 / 498.5 - 1.).collect::<Vec<_>>();
        let plain = Raw::of_floats(&made(cols * rows, 13), vec![cols as u64, rows as u64]);
        let (weights, small) = (plain.floats().unwrap(), plain.rows(0, rows).unwrap().smaller().unwrap());
        assert_eq!(small.kind, 8);
        for raw in [plain, small] {
            let kind = raw.kind;
            let split = team.matrix(raw.rows(0, rows).unwrap()).unwrap();
            assert_eq!(split.others().len() + split.remotes().len(), shares[1..].iter().filter(|&&s| s > 0.).count());
            assert_eq!((split.input_width(), split.output_width()), (cols, rows));
            let whole = Linear::new(D::matrix(&one, raw.kind, raw.dims, raw.data).unwrap()).unwrap();
            // Each number of rows may have kernels of its own. The second time finds the pipelines and buffers of the first.
            // Q8_0 rounds weights and inputs.
            let most = if kind == 0 { 0.02 } else { 0.4 };
            for n in [1, 3, 8, 17, 64, 1] {
                let x = made(cols * n, 19 + n);
                let got = team.download(&split.forward(&team, &team.upload(&x).unwrap()).unwrap()).unwrap();
                let same = one.download(&whole.forward(&one, &one.upload(&x).unwrap()).unwrap()).unwrap();
                assert_eq!((got.len(), same.len()), (n * rows, n * rows));
                for (i, (g, w)) in got.iter().zip(&same).enumerate() {
                    let (x, m) = (&x[i / rows * cols..][..cols], &weights[i % rows * cols..][..cols]);
                    let want: f32 = x.iter().zip(m).map(|(a, b)| a * b).sum();
                    assert!((g - w).abs() < most && (g - want).abs() < most, "{gpus} {shares:?}, kind {kind}, {n} rows, {i}: {g}, whole {w}, exact {want}");
                }
            }
        }
    }
    #[cfg(backend = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn halves_with_the_same_kernels_join_on_cuda() {
        halves_join::<crate::gpu::cuda::Device>(BackendKind::Cuda, "cuda:0,cuda:0", &[1., 1.]);
        halves_join::<crate::gpu::cuda::Device>(BackendKind::Cuda, "0,0,0", &[1., 0., 3.]);
    }
    #[cfg(backend = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn tune_matrices_sets_positive_shares_on_cuda() {
        let specs: Vec<DeviceSpec> = "cuda:0,cuda:0".split(',').map(|s| s.parse().unwrap()).collect();
        let mut team = Team::<crate::gpu::cuda::Device>::open_specs(BackendKind::Cuda, &specs, &Split::default()).unwrap();
        team.tune_matrices(None).unwrap();
        assert_eq!(team.split.shares.len(), 2);
        assert!(team.split.shares.iter().all(|&r| r > 0. && r.is_finite()));
    }
    #[cfg(backend = "vulkan")]
    #[test]
    #[ignore = "requires Vulkan"]
    fn halves_with_the_same_kernels_join_on_vulkan() {
        halves_join::<crate::gpu::vulkan::Device>(BackendKind::Vulkan, "vulkan:0,vulkan:0", &[1., 1.]);
        halves_join::<crate::gpu::vulkan::Device>(BackendKind::Vulkan, "0,0,0", &[1., 0., 3.]);
    }
    #[cfg(all(backend = "cuda", backend = "vulkan"))]
    #[test]
    #[ignore = "requires NVIDIA GPU and Vulkan"]
    fn halves_with_mixed_kernels_join() {
        use crate::gpu::{cuda, vulkan};
        halves_join::<cuda::Device>(BackendKind::Cuda, "cuda:0,vulkan:0", &[1., 1.]);
        halves_join::<cuda::Device>(BackendKind::Cuda, "cuda:0,vulkan:0,cuda:0", &[1., 2., 1.]);
        halves_join::<vulkan::Device>(BackendKind::Vulkan, "vulkan:0,cuda:0", &[1., 3.]);
        halves_join::<vulkan::Device>(BackendKind::Vulkan, "vulkan:0,cuda:0,vulkan:0", &[1., 2., 1.]);
    }

    #[test]
    fn choose_lead_picks_fastest_capable_card() {
        let gib = 1usize << 30;
        // 3 GPUs: GPU 0 is slow (120 GB/s), GPU 1 is medium (250 GB/s), GPU 2 is fastest (450 GB/s).
        let pick = Team::<DefaultDevice>::choose_lead(
            &[(120.0, 6 * gib), (250.0, 8 * gib), (450.0, 8 * gib)],
            Some(5 * gib as u64),
        );
        assert_eq!(pick, 2);
        // Fast tiny card (2 GiB) cannot fit 5 GiB dense + headroom; capable 8 GiB card wins.
        let pick = Team::<DefaultDevice>::choose_lead(
            &[(600.0, 2 * gib), (400.0, 8 * gib), (150.0, 12 * gib)],
            Some(5 * gib as u64),
        );
        assert_eq!(pick, 1);
        // Equal cards preserve user order (10% hysteresis).
        let pick = Team::<DefaultDevice>::choose_lead(
            &[(400.0, 8 * gib), (420.0, 8 * gib)],
            Some(4 * gib as u64),
        );
        assert_eq!(pick, 0);
    }
}
