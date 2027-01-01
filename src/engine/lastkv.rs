//! LastKV ("Last Layer KV Cache is All You Need", Zefan Cai et al.): chunk-wise cross-depth KV sharing.
//!
//! Instead of keeping full-length K/V histories for every attention layer (`O(L * T)`), LastKV retains
//! only the donor (typically final) attention layer's K/V cache across completed chunks and keeps a small
//! `chunk_size`-bounded local cache per non-donor layer (`O(T + L * chunk_size)`). Boundary blending uses
//! an optional learned per-head `ChunkBlendGate` (`sigmoid(g) * local + (1 - sigmoid(g)) * shared`).
use crate::{
    engine::{
        compute::{Attention, AttentionShape, Compute, State, bad},
        rows::{Places, Span},
    },
    shards::Shards,
};
use std::io::Result;

/// Configuration for LastKV chunk-wise shared KV caching.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LastKvConfig {
    /// Token boundary after which a completed chunk is retained only in the donor layer's cache.
    pub chunk_size: u32,
    /// Index (among attention layers) of the donor layer whose K/V cache is shared globally.
    pub donor_layer: usize,
    /// Number of attention layers participating in LastKV sharing.
    pub attention_layers: usize,
}

impl LastKvConfig {
    pub fn new(chunk_size: u32, donor_layer: usize, attention_layers: usize) -> Result<Self> {
        if chunk_size == 0 || attention_layers == 0 || donor_layer >= attention_layers {
            return Err(bad("invalid LastKV configuration"));
        }
        Ok(Self { chunk_size, donor_layer, attention_layers })
    }

    /// Read LastKV configuration from GGUF metadata (`last_kv.chunk_size`, optional `last_kv.donor_layer`).
    pub fn read(s: &Shards, attention_layers: usize) -> Result<Option<Self>> {
        let Ok(chunk) = s.int("last_kv.chunk_size") else {
            return Ok(None);
        };
        if chunk == 0 || attention_layers == 0 {
            return Ok(None);
        }
        let donor = s.int("last_kv.donor_layer").unwrap_or(attention_layers - 1);
        Self::new(chunk as u32, donor, attention_layers).map(Some)
    }

    /// Persistent KV cache bytes for `tokens`: one full donor cache plus `L - 1` chunk-sized local caches.
    pub fn bytes(&self, shape: &AttentionShape, tokens: u32) -> usize {
        let donor = shape.bytes(tokens);
        let local_tokens = tokens.min(self.chunk_size);
        let local = shape.bytes(local_tokens);
        donor + self.attention_layers.saturating_sub(1) * local
    }
}

/// Learned per-head (or per-channel) sigmoid gate blending local active-chunk attention with
/// shared donor-layer history: `sigmoid(g) * local + sigmoid(-g) * shared`.
pub struct ChunkBlendGate<C: Compute> {
    pos: C::Row,
    neg: C::Row,
    /// Gate values per row (either `heads` or `heads * head_dim`).
    width: usize,
}

impl<C: Compute> ChunkBlendGate<C> {
    /// Upload raw gate logits `g` to the device, precomputing `-g` for `1 - sigmoid(g) == sigmoid(-g)`.
    pub fn new(o: &C, logits: &[f32]) -> Result<Self> {
        if logits.is_empty() {
            return Err(bad("empty LastKV blend gate"));
        }
        let neg: Vec<f32> = logits.iter().map(|&v| -v).collect();
        Ok(Self { pos: o.row(logits)?, neg: o.row(&neg)?, width: logits.len() })
    }

    /// Uniform 50/50 gate (`logits = 0.0`) when a layer has no explicit learned gate tensor.
    pub fn uniform(o: &C, heads: usize) -> Result<Self> {
        Self::new(o, &vec![0.0; heads])
    }

    /// Blend `local` and `shared` attention outputs (`[rows, heads * head_dim]`) on the device.
    pub fn blend(&self, o: &C, local: &C::Row, shared: &C::Row, rows: usize) -> Result<C::Row> {
        let (pos, neg) = if rows == 1 {
            (self.pos.clone(), self.neg.clone())
        } else {
            let repeated = |r: &C::Row| -> Result<C::Row> {
                let copies = vec![r.clone(); rows];
                o.join(&copies)
            };
            (repeated(&self.pos)?, repeated(&self.neg)?)
        };
        let hist = o.gated(shared, &neg, rows)?;
        o.add_gated(&hist, local, &pos, rows)
    }

    pub fn width(&self) -> usize {
        self.width
    }
}

/// Shared LastKV cache state for one sequence: one full donor-layer cache plus tiny active-chunk
/// caches for every non-donor attention layer.
pub struct LastKvState<C: Compute> {
    config: LastKvConfig,
    shape: AttentionShape,
    local_shape: AttentionShape,
    donor: C::Cache,
    locals: Vec<Option<C::Cache>>,
    /// Tokens committed to `donor` across completed chunks (always a multiple of `chunk_size`).
    completed: u32,
    /// Tokens currently accumulated in the active chunk (`0..chunk_size`).
    active: u32,
}

impl<C: Compute> LastKvState<C> {
    pub fn new(o: &C, config: LastKvConfig, shape: AttentionShape, capacity: u32) -> Result<Self> {
        let donor = o.cache(&shape, capacity.max(1))?;
        let local_cap = config.chunk_size.saturating_add(1);
        let local_shape = AttentionShape { window: local_cap, sink: 0, ..shape };
        let mut locals = Vec::with_capacity(config.attention_layers);
        for i in 0..config.attention_layers {
            if i == config.donor_layer {
                locals.push(None);
            } else {
                locals.push(Some(o.cache(&local_shape, local_cap)?));
            }
        }
        Ok(Self { config, shape, local_shape, donor, locals, completed: 0, active: 0 })
    }

    pub fn config(&self) -> &LastKvConfig {
        &self.config
    }

    pub fn completed(&self) -> u32 {
        self.completed
    }

    pub fn active(&self) -> u32 {
        self.active
    }

    pub fn tokens(&self) -> u32 {
        self.completed + self.active
    }

    /// Grow only the shared donor cache; non-donor local caches remain bounded to `chunk_size`.
    pub fn grow(&mut self, o: &C, capacity: u32) -> Result<()> {
        o.grow(&mut self.donor, capacity)
    }

    /// Rewind the sequence back to `tokens` (clears active local caches if crossing a chunk boundary).
    pub fn truncate(&mut self, o: &C, tokens: u32) -> Result<()> {
        let total = self.tokens();
        if tokens > total {
            return Err(bad("cannot rewind LastKV past current length"));
        }
        o.undo(State::Attention(&mut self.donor), total as usize, tokens as usize)?;
        let new_completed = tokens / self.config.chunk_size * self.config.chunk_size;
        let new_active = tokens - new_completed;
        let local_cap = self.config.chunk_size.saturating_add(1);
        for slot in &mut self.locals {
            if let Some(cache) = slot {
                if new_completed == self.completed && new_active <= self.active {
                    o.undo(State::Attention(cache), self.active as usize, new_active as usize)?;
                } else {
                    *cache = o.cache(&self.local_shape, local_cap)?;
                }
            }
        }
        self.completed = new_completed;
        self.active = new_active;
        Ok(())
    }

    /// Run one attention layer in a LastKV forward pass for a single sequence.
    ///
    /// Non-donor layers attend over their active-chunk local cache and (once at least one chunk has
    /// completed) blend with attention over the shared donor cache. The donor layer appends to the
    /// shared cache and retires completed chunks when crossing `chunk_size`.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &mut self,
        o: &C,
        layer: usize,
        q: C::Row,
        k: C::Row,
        v: C::Row,
        span: Span,
        places: &Places,
        gate: Option<&ChunkBlendGate<C>>,
    ) -> Result<C::Row> {
        let rows = span.rows;
        if layer == self.config.donor_layer {
            let start = self.completed + self.active;
            o.begin(State::Attention(&mut self.donor), false)?;
            let out = o.attend(
                &self.shape,
                Attention { q, k, v, index: None },
                &mut [(span, start, places.clone(), &mut self.donor)],
            )?;
            let total_active = self.active + rows;
            if total_active >= self.config.chunk_size {
                let retired = total_active / self.config.chunk_size * self.config.chunk_size;
                self.completed += retired;
                self.active = total_active - retired;
                let local_cap = self.config.chunk_size.saturating_add(1);
                for slot in &mut self.locals {
                    if let Some(cache) = slot {
                        *cache = o.cache(&self.local_shape, local_cap)?;
                    }
                }
            } else {
                self.active = total_active;
            }
            return Ok(out);
        }

        let local = self.locals.get_mut(layer)
            .and_then(Option::as_mut)
            .ok_or_else(|| bad("invalid LastKV layer index"))?;
        o.begin(State::Attention(local), false)?;
        let out_local = o.attend(
            &self.local_shape,
            Attention { q: q.clone(), k: k.clone(), v: v.clone(), index: None },
            &mut [(span, self.active, places.clone(), local)],
        )?;
        if self.completed == 0 {
            return Ok(out_local);
        }
        // Attend over the read-only completed donor history, then undo the temporary append.
        o.begin(State::Attention(&mut self.donor), true)?;
        let out_shared = o.attend(
            &self.shape,
            Attention { q, k, v, index: None },
            &mut [(span, self.completed, places.clone(), &mut self.donor)],
        )?;
        o.undo(State::Attention(&mut self.donor), (self.completed + rows) as usize, self.completed as usize)?;
        match gate {
            Some(g) => g.blend(o, &out_local, &out_shared, rows as usize),
            None => {
                let uniform = ChunkBlendGate::uniform(o, self.shape.heads as usize)?;
                uniform.blend(o, &out_local, &out_shared, rows as usize)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::{compute::Cpu, kv::Format};

    #[test]
    fn lastkv_reduces_kv_memory_by_layer_count() {
        let shape = AttentionShape::dense(16, 4, 128, u32::MAX, (Format::F16, Format::F16));
        let cfg = LastKvConfig::new(1024, 9, 10).unwrap();
        let standard = 10 * shape.bytes(131_072);
        let shared = cfg.bytes(&shape, 131_072);
        // 10L -> 1L + 9*1K local chunks should cut KV memory by >9x at 128K context.
        assert!(shared * 9 < standard, "shared={shared}, standard={standard}");
    }

    #[test]
    fn chunk_blend_gate_matches_exact_sigmoid_formula() {
        let o = Cpu;
        let gate = ChunkBlendGate::new(&o, &[0.0, 2.0]).unwrap();
        let local = o.row(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        let shared = o.row(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]).unwrap();
        let out = gate.blend(&o, &local, &shared, 2).unwrap();
        let s0 = 1.0f32 / (1.0 + 0.0f32.exp());
        let s1 = 1.0f32 / (1.0 + (-2.0f32).exp());
        let want = [
            s0 * 1.0 + (1.0 - s0) * 10.0,
            s0 * 2.0 + (1.0 - s0) * 20.0,
            s1 * 3.0 + (1.0 - s1) * 30.0,
            s1 * 4.0 + (1.0 - s1) * 40.0,
            s0 * 5.0 + (1.0 - s0) * 50.0,
            s0 * 6.0 + (1.0 - s0) * 60.0,
            s1 * 7.0 + (1.0 - s1) * 70.0,
            s1 * 8.0 + (1.0 - s1) * 80.0,
        ];
        for (a, b) in out.iter().zip(want) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
    }

    #[test]
    fn lastkv_state_retires_chunks_blends_and_rewinds() {
        let o = Cpu;
        let shape = AttentionShape::dense(2, 2, 4, u32::MAX, (Format::F32, Format::F32));
        let cfg = LastKvConfig::new(4, 2, 3).unwrap();
        let mut state = LastKvState::new(&o, cfg, shape, 32).unwrap();
        let gate = ChunkBlendGate::new(&o, &[1.0, -1.0]).unwrap();
        let places = Places::default();

        // Feed 10 tokens one by one across 3 layers (2 complete chunks of 4 + 2 active tokens).
        for t in 0..10u32 {
            let v = (t + 1) as f32 * 0.1;
            let q = vec![v; 8];
            let k = vec![v; 8];
            let val = vec![v; 8];
            let span = Span { at: 0, rows: 1 };
            let out0 = state.attend(&o, 0, q.clone(), k.clone(), val.clone(), span, &places, Some(&gate)).unwrap();
            let out1 = state.attend(&o, 1, q.clone(), k.clone(), val.clone(), span, &places, None).unwrap();
            let out2 = state.attend(&o, 2, q, k, val, span, &places, None).unwrap();
            assert_eq!(out0.len(), 8);
            assert_eq!(out1.len(), 8);
            assert_eq!(out2.len(), 8);
            assert!(out0.iter().all(|x| x.is_finite()));
            assert!(out1.iter().all(|x| x.is_finite()));
            assert!(out2.iter().all(|x| x.is_finite()));
        }
        assert_eq!(state.completed(), 8);
        assert_eq!(state.active(), 2);
        assert_eq!(state.tokens(), 10);

        // Rewind within active chunk and across chunk boundary.
        state.truncate(&o, 9).unwrap();
        assert_eq!((state.completed(), state.active()), (8, 1));
        state.truncate(&o, 5).unwrap();
        assert_eq!((state.completed(), state.active()), (4, 1));
    }

    fn matches_cpu_on<C: Compute>(gpu: &C) {
        let shape = AttentionShape::dense(4, 2, 32, u32::MAX, (Format::F16, Format::F16));
        let cfg = LastKvConfig::new(4, 2, 3).unwrap();
        let mut cpu_state = LastKvState::new(&Cpu, cfg.clone(), shape, 32).unwrap();
        let mut gpu_state = LastKvState::new(gpu, cfg, shape, 32).unwrap();
        let logits = [0.5f32, -0.5, 1.0, -1.0];
        let cpu_gate = ChunkBlendGate::new(&Cpu, &logits).unwrap();
        let gpu_gate = ChunkBlendGate::new(gpu, &logits).unwrap();
        let places = Places::default();

        for t in 0..10u32 {
            let q: Vec<f32> = (0..128).map(|i| ((t as usize * 17 + i) % 19) as f32 * 0.05 - 0.4).collect();
            let k: Vec<f32> = (0..64).map(|i| ((t as usize * 13 + i) % 23) as f32 * 0.04 - 0.4).collect();
            let v: Vec<f32> = (0..64).map(|i| ((t as usize * 11 + i) % 17) as f32 * 0.06 - 0.5).collect();
            let span = Span { at: 0, rows: 1 };
            for layer in 0..3 {
                let want = cpu_state.attend(
                    &Cpu, layer, q.clone(), k.clone(), v.clone(), span, &places,
                    (layer == 0).then_some(&cpu_gate),
                ).unwrap();
                let got_row = gpu_state.attend(
                    gpu, layer, gpu.row(&q).unwrap(), gpu.row(&k).unwrap(), gpu.row(&v).unwrap(),
                    span, &places, (layer == 0).then_some(&gpu_gate),
                ).unwrap();
                let got = gpu.host(&got_row).unwrap();
                let max_err = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_err < 2e-2, "t={t} layer={layer} max_err={max_err}");
            }
        }
        assert_eq!((gpu_state.completed(), gpu_state.active()), (8, 2));
    }

    #[cfg(backend = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn lastkv_matches_cpu_on_cuda() {
        let gpu = crate::gpu::cuda::compute::Cuda::new(&crate::gpu::cuda::Engine::new(0).unwrap(), 0);
        matches_cpu_on(&gpu);
    }

    #[cfg(backend = "vulkan")]
    #[test]
    #[ignore = "requires Vulkan"]
    fn lastkv_matches_cpu_on_vulkan() {
        let gpu = crate::gpu::vulkan::compute::Vulkan::new(&crate::gpu::vulkan::Engine::new(0).unwrap(), 0);
        matches_cpu_on(&gpu);
    }
}
