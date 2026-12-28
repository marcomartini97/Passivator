use super::{
    DefaultDevice,
    device::{Buffer, Device},
    layers::Linear,
    standard::{Engine, FeedForward, Layer, Map, RmsNorm, Vector},
};
use std::io;

/// One layer of one sequence. Storage is [token, kv_head, channel].
pub struct KvCache<D: Device = DefaultDevice> {
    engine: Engine<D>,
    keys: D::Buffer,
    values: D::Buffer,
    width: usize,
    heads: u32,
    tokens: u32,
    capacity: u32,
    stride: usize,
}
impl<D: Device> Engine<D> {
    pub fn kv_cache(&self, heads: u32, width: usize, capacity: u32) -> io::Result<KvCache<D>> {
        if heads == 0 || !(1..=256).contains(&width) || capacity == 0 {
            return Err(io::Error::other("invalid KV cache dimensions"));
        }
        let stride = (heads as usize)
            .checked_mul(width * 4)
            .ok_or_else(|| io::Error::other("KV stride overflow"))?;
        let size = stride
            .checked_mul(capacity as usize)
            .ok_or_else(|| io::Error::other("KV capacity overflow"))?;
        Ok(KvCache {
            engine: self.clone(),
            keys: self.0.allocate(size, false)?,
            values: self.0.allocate(size, false)?,
            width,
            heads,
            tokens: 0,
            capacity,
            stride,
        })
    }
}
impl<D: Device> KvCache<D> {
    pub fn rewind(&mut self, position: u32) {
        self.tokens = self.tokens.min(position);
    }
    pub fn tokens(&self) -> u32 {
        self.tokens
    }
    pub fn capacity(&self) -> u32 {
        self.capacity
    }
    pub fn reset(&mut self) {
        self.tokens = 0;
    }
    /// Append a projected key and value without copying them through host memory.
    pub fn append(&mut self, key: &Vector<D>, value: &Vector<D>) -> io::Result<()> {
        self.engine.check(&key.0)?;
        self.engine.check(&value.0)?;
        if self.tokens == self.capacity {
            return Err(io::Error::other("KV cache full"));
        }
        if key.0.size() != self.stride || value.0.size() != self.stride {
            return Err(io::Error::other("invalid KV vector length"));
        }
        let offset = self.tokens as usize * self.stride;
        self.engine.0.copy(&self.keys, offset, &key.0)?;
        self.engine.0.copy(&self.values, offset, &value.0)?;
        self.tokens += 1;
        Ok(())
    }
    /// Contiguous groups of query heads may share a KV head.
    pub fn attend(&self, query: &Vector<D>) -> io::Result<Vector<D>> {
        self.engine.attend(
            query,
            &self.keys,
            &self.values,
            self.width,
            self.tokens,
            self.heads,
        )
    }
}

/// Shared projections for causal multi-head, grouped-query or multi-query decode.
/// Each sequence supplies its own cache. Optional adjacent-pair RoPE frequencies
/// are multiplied by the current token position on the GPU.
pub struct SelfAttention<D: Device = DefaultDevice> {
    pub query: Linear<D>,
    pub key: Linear<D>,
    pub value: Linear<D>,
    pub output: Linear<D>,
    pub frequencies: Option<Vector<D>>,
}
/// Independent query/key normalization and rotary layout choices.
#[derive(Clone, Copy, Default)]
pub enum RotaryLayout {
    #[default]
    Adjacent,
    SplitHalf,
}
pub struct AttentionOptions<'a, D: Device = DefaultDevice> {
    pub norm: Option<&'a QueryKeyNorm<D>>,
    pub rotary: RotaryLayout,
}
impl<D: Device> Clone for AttentionOptions<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<D: Device> Copy for AttentionOptions<'_, D> {}
impl<D: Device> Default for AttentionOptions<'_, D> {
    fn default() -> Self {
        Self { norm: None, rotary: RotaryLayout::default() }
    }
}

pub struct QueryKeyNorm<D: Device = DefaultDevice> {
    pub query: RmsNorm<D>,
    pub key: RmsNorm<D>,
}
impl<D: Device> SelfAttention<D> {
    pub fn step(&self, cache: &mut KvCache<D>, x: &Vector<D>) -> io::Result<Vector<D>> {
        self.step_with(cache, x, AttentionOptions::default())
    }
    fn step_with(
        &self,
        cache: &mut KvCache<D>,
        x: &Vector<D>,
        options: AttentionOptions<'_, D>,
    ) -> io::Result<Vector<D>> {
        let e = &cache.engine.clone();
        let width = cache.width;
        let q_width = self.query.output_width();
        if cache.tokens == cache.capacity
            || !q_width.is_multiple_of(cache.stride / 4)
            || self.key.output_width() != cache.stride / 4
            || self.value.output_width() != cache.stride / 4
            || self.output.input_width() != q_width
        {
            return Err(io::Error::other(
                "attention projections incompatible with cache or cache full",
            ));
        }
        let mut q = self.query.forward(e, x)?;
        let mut k = self.key.forward(e, x)?;
        let v = self.value.forward(e, x)?;
        if let Some(n) = options.norm {
            if n.query.gain.elements() != width || n.key.gain.elements() != width {
                return Err(io::Error::other("QK norm width mismatch"));
            }
            q = n.query.forward(e, &q)?;
            k = n.key.forward(e, &k)?;
        }
        if let Some(freq) = &self.frequencies {
            let op = Map::Rope {
                split: matches!(options.rotary, RotaryLayout::SplitHalf),
                position: cache.tokens as f32,
            };
            q = e.transform(&q, freq, width, op)?;
            k = e.transform(&k, freq, width, op)?;
        }
        cache.append(&k, &v)?;
        let result = cache.attend(&q).and_then(|a| self.output.forward(e, &a));
        if result.is_err() {
            cache.tokens -= 1;
        }
        result
    }
}

/// Pre-normalized decoder block. The feed-forward implementation can be
/// replaced without changing attention, residuals or per-sequence state.
pub struct DecoderBlock<F = FeedForward<DefaultDevice>, D: Device = DefaultDevice> {
    pub before_attention: RmsNorm<D>,
    pub attention: SelfAttention<D>,
    pub before_ffn: RmsNorm<D>,
    pub ffn: F,
}
impl<D: Device, F: Layer<D>> DecoderBlock<F, D> {
    pub fn step(&self, cache: &mut KvCache<D>, x: &Vector<D>) -> io::Result<Vector<D>> {
        self.step_with(cache, x, AttentionOptions::default())
    }
    pub fn step_with(
        &self,
        cache: &mut KvCache<D>,
        x: &Vector<D>,
        options: AttentionOptions<'_, D>,
    ) -> io::Result<Vector<D>> {
        let e = cache.engine.clone();
        if self.before_attention.gain.elements() != x.elements()
            || self.before_ffn.gain.elements() != x.elements()
        {
            return Err(io::Error::other("decoder normalization width mismatch"));
        }
        let pos = cache.tokens;
        let result = (|| {
            let normalized = self.before_attention.forward(&e, x)?;
            let attention = self.attention.step_with(cache, &normalized, options)?;
            let residual = e.add(x, &attention)?;
            let normalized = self.before_ffn.forward(&e, &residual)?;
            let update = self.ffn.forward(&e, &normalized)?;
            e.add(&residual, &update)
        })();
        if result.is_err() {
            cache.tokens = pos;
        }
        result
    }
}
