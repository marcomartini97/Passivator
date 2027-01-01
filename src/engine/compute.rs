//! The operations of a forward pass, and the state of a text. A model writes its pass once, over [`Compute`]; the CPU
//! and the GPU provide the arithmetic.
use super::{
    latent::{LatentShape, Latents, Mixing},
    rows::{DeltaShape, Span, Area, Places},
    shelf::{self, Layers, Kept},
    slide,
};
use crate::{
    cpu::kv::Format,
    experts::routed::Experts,
    quant::{blocks, kquant},
    sys::parallel,
};
use std::io::{self, Result};

/// The error for model files, and for requests that a model cannot do.
pub(crate) fn bad(why: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why.into())
}
/// The most residual streams.
pub const STREAMS: usize = 16;
/// Taps of the short convolution.
pub const TAPS: usize = 4;

/// A tensor's bytes, read from the pack.
pub struct Raw {
    pub kind: u32,
    pub dims: Vec<u64>,
    pub data: Vec<u8>,
}
impl Raw {
    pub fn floats(&self) -> Result<Vec<f32>> {
        crate::quant::blocks::floats(self.kind, &self.data)
    }
    /// The same weights as a type that has kernels.
    pub fn native(self) -> Result<Self> {
        let (kind, data) = crate::quant::blocks::native(self.kind, self.dims[0] as usize, self.data)?;
        Ok(Self { kind, dims: self.dims, data })
    }
    /// Some rows of a matrix whose rows are stored one after the other.
    pub fn rows(&self, from: usize, n: usize) -> Result<Self> {
        self.pick(std::iter::once(from..from + n))
    }
    /// Several runs of rows, joined. Every GGUF type stores its rows one after the other.
    pub fn pick(&self, runs: impl IntoIterator<Item = std::ops::Range<usize>>) -> Result<Self> {
        let all = *self.dims.get(1).unwrap_or(&1) as usize;
        if !blocks::divides(self.kind) || self.dims.len() > 2 || !self.data.len().is_multiple_of(all) {
            return Err(bad("cannot split matrix"));
        }
        let (row, mut data, mut n) = (self.data.len() / all, vec![], 0);
        for r in runs {
            data.extend(self.data.get(r.start * row..r.end * row).ok_or_else(|| bad("cannot split matrix"))?);
            n += r.len() as u64;
        }
        Ok(Self { kind: self.kind, dims: vec![self.dims[0], n], data })
    }
    /// Some columns. Those of a quantized matrix go from and to a multiple of 256, where the blocks of every type end.
    pub fn columns(&self, r: std::ops::Range<usize>) -> Result<Self> {
        let (cols, rows) = (self.dims[0] as usize, *self.dims.get(1).unwrap_or(&1) as usize);
        let unit = if matches!(self.kind, 0 | 1 | 30) { 1 } else { 256 };
        let whole = [r.start, r.end, cols].iter().all(|n| n.is_multiple_of(unit)) && r.start < r.end && r.end <= cols;
        if !blocks::divides(self.kind) || !whole || !self.data.len().is_multiple_of(rows * cols / unit) {
            return Err(bad("cannot split matrix"));
        }
        let block = self.data.len() / (rows * cols / unit);
        let data = self.data.chunks_exact(cols / unit * block).flat_map(|row| &row[r.start / unit * block..r.end / unit * block]);
        Ok(Self { kind: self.kind, dims: vec![r.len() as u64, rows as u64], data: data.copied().collect() })
    }
    /// The same matrix in Q8_0 when it is stored as plain numbers, in a half or a quarter of the memory.
    pub fn smaller(self) -> Result<Self> {
        let cols = self.dims[0] as usize;
        if !matches!(self.kind, 0 | 1 | 30) || !cols.is_multiple_of(256) {
            return Ok(self);
        }
        let x = self.floats()?;
        let mut data = vec![0; x.len() / 32 * 34];
        parallel::chunks(&mut data, cols / 32 * 34, |i, out| kquant::q8_0(&x[i * cols..][..cols], out));
        Ok(Self { kind: 8, dims: self.dims, data })
    }
    /// Converts any readable quantized/float matrix to Q8_0 (e.g. for `head_mat`).
    pub fn as_q8(self) -> Result<Self> {
        if self.kind == 8 {
            return Ok(self);
        }
        let cols = self.dims[0] as usize;
        if !cols.is_multiple_of(32) {
            return Err(bad("Q8_0 requires column count multiple of 32"));
        }
        let x = self.floats()?;
        let mut data = vec![0; x.len() / 32 * 34];
        parallel::chunks(&mut data, cols / 32 * 34, |i, out| kquant::q8_0(&x[i * cols..][..cols], out));
        Ok(Self { kind: 8, dims: self.dims, data })
    }
    pub fn of_floats(x: &[f32], dims: Vec<u64>) -> Self {
        Self { kind: 0, dims, data: x.iter().flat_map(|v| v.to_le_bytes()).collect() }
    }
}
pub fn bf16(data: &[u8]) -> Vec<f32> {
    let of = |b: &[u8; 2]| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16);
    data.as_chunks::<2>().0.iter().map(of).collect()
}

/// A pass of so many tokens needs much memory for itself. It is tried again when there is too little.
#[allow(dead_code)]
pub(crate) const LONG: usize = 32;

/// The arithmetic of a pass. A `Row` holds the rows of all its tokens, one after the other.
pub trait Compute: Sized {
    type Row: Clone;
    type Mat;
    type Gate;
    type Streams;
    type Delta;
    /// Recurrent state of a mixer in one sequence.
    type Memory;
    /// Keys and values of an attention layer in one sequence.
    type Cache;
    /// Latents of an attention layer in one sequence (`engine::latent`).
    type Latents;
    /// A short convolution, and its past inputs in one sequence.
    type Taps;
    type History;

    /// Names the component of the model whose work comes next, for a profile. The one before.
    fn component(&self, _name: &'static str) -> &'static str {
        ""
    }
    /// Does the work of a component.
    fn within<T>(&self, name: &'static str, work: impl FnOnce() -> T) -> T {
        let before = self.component(name);
        let out = work();
        self.component(before);
        out
    }

    fn mat(&self, raw: Raw) -> Result<Self::Mat>;
    /// A stack of matrices of Q8_0, one for each head, for `mul_heads`. `raw` has the rows of all of them.
    fn head_mat(&self, raw: Raw, heads: usize) -> Result<Self::Mat>;
    /// The product of each head's matrix with a vector of its own, `[row][head][apart]`, of which the first values count.
    fn mul_heads(&self, m: &Self::Mat, x: &Self::Row, heads: usize, apart: usize) -> Result<Self::Row>;
    /// Upload a temporary matrix while its packed bytes remain in the host cache.
    fn streamed_mat(&self, raw: &Raw) -> Result<Self::Mat> {
        self.mat(Raw { kind: raw.kind, dims: raw.dims.clone(), data: raw.data.clone() })
    }
    fn resident_bytes(&self, raw: &Raw) -> usize {
        raw.data.len().saturating_mul(if raw.kind == 0 { 1 } else { 2 })
    }
    fn row(&self, x: &[f32]) -> Result<Self::Row>;
    /// Decode one contiguous packed row, including a batch of concatenated lookup results.
    fn packed_row(&self, raw: Raw) -> Result<Self::Row> {
        self.row(&raw.floats()?)
    }
    fn host(&self, x: &Self::Row) -> Result<Vec<f32>>;
    /// The place of the highest value, the first of equal ones.
    fn best(&self, x: &Self::Row) -> Result<u32> {
        Ok(highest(&self.host(x)?))
    }
    /// The argmax of each of `n` consecutive rows of `x`.
    fn best_rows(&self, x: &Self::Row, n: usize) -> Result<Vec<u32>> {
        if n == 0 {
            return Ok(vec![]);
        }
        let width = self.size(x) / n;
        (0..n).map(|i| self.best(&self.part(x, i * width, width)?)).collect()
    }
    /// How many values it has.
    fn size(&self, x: &Self::Row) -> usize;
    fn part(&self, x: &Self::Row, from: usize, n: usize) -> Result<Self::Row>;
    /// One after the other.
    fn join(&self, parts: &[Self::Row]) -> Result<Self::Row>;
    /// Writes `x` over the values of `to` from value `at` on. Nobody else may have `to`.
    fn put(&self, to: &mut Self::Row, at: usize, x: &Self::Row) -> Result<()>;
    /// `work` on `n` rows of `x`, `most` at a time, for what needs much more memory than it leaves.
    fn sliced(&self, x: &Self::Row, n: usize, most: usize, mut work: impl FnMut(&Self::Row) -> Result<Self::Row>) -> Result<Self::Row> {
        if n <= most {
            return work(x);
        }
        let width = self.size(x) / n;
        let parts = (0..n).step_by(most).map(|from| work(&self.part(x, from * width, most.min(n - from) * width)?));
        self.join(&parts.collect::<Result<Vec<_>>>()?)
    }
    fn mul(&self, m: &Self::Mat, x: &Self::Row) -> Result<Self::Row>;
    /// A matrix of Q8_0 blocks grouped by 32 output features.
    fn mul_transposed_q8(&self, _m: &Self::Mat, _x: &Self::Row) -> Result<Self::Row> {
        Err(bad("no transposed Q8_0 product"))
    }
    /// The products of several matrices with the same rows.
    fn mul_each<const N: usize>(&self, m: [&Self::Mat; N], x: &Self::Row) -> Result<[Self::Row; N]> {
        let all = m.into_iter().map(|m| self.mul(m, x)).collect::<Result<Vec<_>>>()?;
        all.try_into().map_err(|_| bad("a product is missing"))
    }
    /// The product, then `max(0, cap * tanh(y / cap))^2`.
    fn mul_capped(&self, m: &Self::Mat, x: &Self::Row, cap: f32) -> Result<Self::Row>;
    fn rms_norm(&self, x: &Self::Row, gain: &Self::Row, eps: f32) -> Result<Self::Row>;
    fn layer_norm(&self, x: &Self::Row, gain: &Self::Row, bias: &Self::Row, eps: f32) -> Result<Self::Row>;
    fn add(&self, a: &Self::Row, b: &Self::Row) -> Result<Self::Row>;
    /// The product value by value.
    fn times(&self, a: &Self::Row, b: &Self::Row) -> Result<Self::Row>;
    /// `silu(gate) * up`
    fn swiglu(&self, gate: &Self::Row, up: &Self::Row) -> Result<Self::Row>;

    fn gate(&self, factors: &[f32]) -> Result<Self::Gate>;
    fn streams(&self, x: &Self::Row, n: usize) -> Result<Self::Streams>;
    fn read(&self, s: &Self::Streams, g: &Self::Gate) -> Result<Self::Row>;
    fn write(&self, s: &mut Self::Streams, g: &Self::Gate, update: &Self::Row) -> Result<()>;

    /// Every stream of every row with its own norm, `[row][stream][value]`. `gain` holds the gains of all streams.
    fn norm_streams(&self, s: &Self::Streams, gain: &Self::Row, eps: f32) -> Result<Self::Row>;
    /// The streams as `[row][stream][value]`, and back.
    fn stream_rows(&self, s: &Self::Streams, width: usize) -> Result<Self::Row>;
    fn from_rows(&self, x: &Self::Row, n: usize, width: usize) -> Result<Self::Streams>;
    /// The mean over the streams of `sigmoid(gates) * x`, both `[row][stream][value]`.
    fn gated_mean(&self, x: &Self::Row, gates: &Self::Row, n: usize, width: usize) -> Result<Self::Row>;
    /// `gated_mean` with the gates `up * how(low)`.
    fn gated_read(&self, x: &Self::Row, low: &Self::Row, how: Activation, up: &Self::Mat, n: usize, width: usize) -> Result<Self::Row> {
        self.gated_mean(x, &self.mul(up, &self.activate(low, how)?)?, n, width)
    }
    /// Adds `how(strengths[row][stream]) * update[row]` to each stream.
    fn write_each(&self, s: &mut Self::Streams, strengths: &Self::Row, how: Activation, update: &Self::Row) -> Result<()>;
    /// The normed input of the next block, and the strengths of its write: `[row][stream]`, if `m` has them.
    fn mixed_read(&self, s: &mut Self::Streams, m: &Mixing<Self::Row>) -> Result<(Self::Row, Option<Self::Row>)>;
    /// Adds `strengths[row][stream] * update[row]` to each stream.
    fn write_plain(&self, s: &mut Self::Streams, strengths: &Self::Row, update: &Self::Row) -> Result<()>;
    /// Adds `[row][stream][value]`.
    fn write_all(&self, s: &mut Self::Streams, update: &Self::Row, width: usize) -> Result<()>;
    /// Computes per-row 4-stream Sinkhorn mHC factors (`[rows][24]`) from `raw = x_norm @ fn_mat`
    /// and returns `(rms_norm(sum_s H_pre[s] * x[s], gain, eps), factors)`.
    #[allow(clippy::too_many_arguments)]
    fn sinkhorn_prepare(
        &self,
        s: &Self::Streams,
        raw: &Self::Row,
        base: &Self::Row,
        scale: &Self::Row,
        gain: &Self::Row,
        iters: usize,
        eps: f32,
        sinkhorn_eps: f32,
    ) -> Result<(Self::Row, Self::Row)>;
    /// Updates 4 streams in place: `s[i] = sum_j H_res[i, j] * s[j] + H_post[i] * y`.
    fn sinkhorn_apply(&self, s: &mut Self::Streams, factors: &Self::Row, y: &Self::Row) -> Result<()>;
    /// `value[row]` for each stream, times the sigmoid of how well its query meets its key: their dot product over the
    /// root of the width, then a square root that keeps the sign. `q`, `k` and the result are `[row][stream][value]`.
    fn matched(&self, q: &Self::Row, k: &Self::Row, value: &Self::Row, n: usize, width: usize) -> Result<Self::Row>;

    fn activate(&self, x: &Self::Row, a: Activation) -> Result<Self::Row>;
    /// `x * sigmoid(gate)`. A gate with fewer values counts for as many of `x` as there are more of them.
    fn gated(&self, x: &Self::Row, gate: &Self::Row, rows: usize) -> Result<Self::Row>;
    /// `base + gated(x, gate)`
    fn add_gated(&self, base: &Self::Row, x: &Self::Row, gate: &Self::Row, rows: usize) -> Result<Self::Row> {
        self.add(base, &self.gated(x, gate, rows)?)
    }
    /// Rotary positions for vectors of `width` values, the same number in each row. `at` has the place of each row.
    fn rotate(&self, x: &Self::Row, width: usize, rope: Rope, at: &[[u32; 3]]) -> Result<Self::Row>;

    /// Vectors of `width` values: the first `still` normed, if there is a gain, and the others turned to the place of their row,
    /// where value `2 i` pairs with the one after it. `rope` is for the turned values alone.
    fn norm_turn(&self, x: &Self::Row, gain: Option<(&Self::Row, f32)>, width: usize, still: usize, rope: Rope, at: &[[u32; 3]]) -> Result<Self::Row>;

    fn latents(&self, s: &LatentShape, capacity: u32) -> Result<Self::Latents>;
    /// For a text of `capacity` tokens.
    fn grow_latents(&self, c: &mut Self::Latents, capacity: u32) -> Result<()>;
    /// What a mark needs of a cache that forgets old rows. None for one that keeps them.
    fn copy_latents(&self, c: &Self::Latents) -> Result<Option<Self::Latents>>;
    fn copy_cache(&self, c: &Self::Cache) -> Result<Option<Self::Cache>>;
    /// Stores the rows of `x`, whose places are `at`, and finds a latent for each head of each row: `[row][head][latent]`.
    fn attend_latents(&self, s: &LatentShape, x: Latents<Self::Row>, at: &[[u32; 3]], on: &mut [(Span, Places, &mut Self::Latents)]) -> Result<Self::Row>;

    /// `w`: [channel][tap], the newest token last. `apart`: tokens between two taps. `silu`: whether the sums go through it.
    fn taps(&self, w: &[f32], count: usize, apart: usize, silu: bool) -> Result<Self::Taps>;
    fn history(&self, w: &Self::Taps) -> Result<Self::History>;
    /// A causal convolution, then SiLU if the taps say so.
    fn convolve(&self, w: &Self::Taps, x: &Self::Row, on: &mut [(Span, &mut Self::History)]) -> Result<Self::Row>;

    fn delta(&self, w: DeltaWeights) -> Result<Self::Delta>;
    fn memory(&self, w: &Self::Delta) -> Result<Self::Memory>;
    /// `x`: the projections q, k, v, gate, and decays with betas. The result is normed and gated.
    fn delta_product(
        &self,
        w: &Self::Delta,
        x: [Self::Row; 5],
        n: u32,
        on: &mut [(Span, &mut Self::Memory)],
    ) -> Result<Self::Row>;

    /// A pass begins. `undoable`: the state keeps what `undo` needs, which costs time and memory.
    fn begin(&self, m: State<Self>, undoable: bool) -> Result<()>;
    /// Goes back to the first `keep` tokens of the last pass, `tokens` in all.
    fn undo(&self, m: State<Self>, tokens: usize, keep: usize) -> Result<()>;
    fn copy_memory(&self, m: &Self::Memory) -> Result<Self::Memory>;
    fn copy_history(&self, m: &Self::History) -> Result<Self::History>;
    /// The state of a layer, to keep it elsewhere.
    fn save(&self, m: State<Self>) -> Result<Kept>;
    /// Brings it back, up to `tokens` of the text, to a layer that is empty.
    fn load(&self, m: State<Self>, p: &Kept, tokens: u32) -> Result<()>;
    /// While on, a cache uses the first choice of its index again for the tokens after it.
    fn hold(&self, _: &mut Self::Cache, _on: bool) {}

    fn cache(&self, s: &AttentionShape, capacity: u32) -> Result<Self::Cache>;
    /// Makes room for a text of `capacity` tokens and keeps what is there.
    fn grow(&self, c: &mut Self::Cache, capacity: u32) -> Result<()>;
    /// `on` has the tokens each cache holds already, and where the tokens of its text are.
    fn attend(&self, s: &AttentionShape, x: Attention<Self::Row>, on: &mut [(Span, u32, Places, &mut Self::Cache)]) -> Result<Self::Row>;

    /// The weighted sum of the experts that `scores` choose for each row of `latent`. `during` queues the work that
    /// does not depend on it, so that it runs while the experts are chosen.
    fn experts(
        &self,
        all: &mut Experts,
        layer: usize,
        bias: &[f32],
        scores: &Self::Row,
        latent: &Self::Row,
        during: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Self::Row>;
    /// Makes `bytes` free for the state of a sequence, by moving experts out.
    fn room(&self, _all: &Experts, _bytes: usize) -> Result<()> {
        Ok(())
    }
    /// A long pass found too little memory. Whether the same one may find enough now, as something gives way to it. If not,
    /// later chunks are shorter.
    fn short(&self) -> bool {
        false
    }
    /// The most tokens of a prompt that surely find memory in one pass now.
    fn most(&self) -> usize {
        usize::MAX
    }
    /// Bytes that everything takes now. 0 where nobody counts them.
    fn taken(&self) -> usize {
        0
    }
    /// Before and after a pass of `n` tokens.
    fn make_room(&self, _all: &mut Experts, _n: usize) -> Result<()> {
        Ok(())
    }
    /// Set up routed jobs beside demand-loaded dense weights. Return the remaining dense budget.
    fn place_streamed(&self, _all: &mut Experts, budget: usize) -> Result<usize> {
        Ok(budget)
    }
    fn place(&self, _all: &mut Experts, _n: usize) -> Result<()> {
        Ok(())
    }
}

/// The state of one layer, for what every kind of it can do.
pub enum State<'a, C: Compute> {
    Delta(&'a mut C::Memory),
    Attention(&'a mut C::Cache),
    Latent(&'a mut C::Latents),
    History(&'a mut C::History),
}

/// `scale * f(x * share)`
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Activation {
    pub sigmoid: bool,
    pub share: f32,
    pub scale: f32,
}
impl Activation {
    pub fn silu(share: f32) -> Self {
        Self { sigmoid: false, share, scale: 1.0 }
    }
    pub fn sigmoid(share: f32, scale: f32) -> Self {
        Self { sigmoid: true, share, scale }
    }
}

/// Rotary positions on the first `dims` values of a vector. Value `i` pairs with value `i + dims / 2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rope {
    pub dims: u32,
    /// The first pairs, which turn. The others stay as they are, but the angles are those of `dims` values all the same.
    pub pairs: u32,
    pub base: f32,
    /// How many pairs turn with the row and with the column of an image, one after the other in turn with those that turn with
    /// the time.
    pub sides: (u32, u32),
}
impl Rope {
    /// Which of the three parts of a place pair `i` turns with.
    pub fn part(&self, i: u32) -> usize {
        match i % 3 {
            1 if i / 3 < self.sides.0 => 1,
            2 if i / 3 < self.sides.1 => 2,
            _ => 0,
        }
    }
}

/// Attention over all rows before a token, over the last ones, or over those that a sparse index picks. Query heads share key
/// and value heads evenly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionShape {
    pub heads: u32,
    pub kv_heads: u32,
    pub head: u32,
    pub index_heads: u32,
    /// 0 without an index.
    pub index_width: u32,
    /// Index keys that a token reads, each for `index_ratio` tokens. It also reads the tokens after the last full key.
    pub index_top: u32,
    pub index_ratio: u32,
    /// The most tokens that a token reads, itself included. Only for attention without an index.
    pub window: u32,
    /// Attention-sink tokens pinned at `[0..sink]` when `window < u32::MAX` (0 = plain sliding window).
    pub sink: u32,
    /// How keys and values are kept.
    pub formats: (Format, Format),
}
impl AttentionShape {
    /// Attention without an index.
    pub fn dense(heads: u32, kv_heads: u32, head: u32, window: u32, formats: (Format, Format)) -> Self {
        Self { heads, kv_heads, head, index_heads: 0, index_width: 0, index_top: u32::MAX, index_ratio: 1, window, sink: 0, formats }
    }
    /// Apply an optional attention-sink sliding window (training-free KV cap).
    pub fn with_window(mut self, window: u32, sink: u32) -> Self {
        if window < self.window && self.index_width == 0 {
            self.window = window;
            self.sink = sink.min(window.saturating_sub(1));
        }
        self
    }
    /// The first token that the last of `tokens` reads.
    /// With attention sinks (`sink > 0`), the cache itself holds `[0..sink]` + the sliding window, so attention reads from `0`.
    pub fn first(&self, tokens: u32) -> u32 {
        if self.sink > 0 { 0 } else { tokens.saturating_sub(self.window) }
    }
    /// Kernel attention window: `u32::MAX` when `sink > 0` so `[0..sink]` sinks are never masked out.
    pub fn effective_window(&self) -> u32 {
        if self.sink > 0 { u32::MAX } else { self.window }
    }
    /// Whether the kernels can do it.
    pub fn fits(&self) -> bool {
        let index = self.index_width == 0 || self.window == u32::MAX;
        index && self.window > 0 && self.index_ratio > 0 && self.head <= 256 && self.kv_heads > 0 && self.heads.is_multiple_of(self.kv_heads)
    }
    /// Bytes of the keys, the values and the index of so many tokens.
    pub fn bytes(&self, tokens: u32) -> usize {
        let index = 4 * self.index_width as usize * tokens.div_ceil(self.index_ratio) as usize;
        let tokens = slide::held(self.window, tokens);
        let row = |f: Format| f.bytes(self.head as usize) * self.kv_heads as usize * tokens as usize;
        row(self.formats.0) + row(self.formats.1) + index
    }
}
pub struct DeltaWeights {
    pub shape: DeltaShape,
    /// Heads of the queries and keys. Value head `h` uses `h % key_heads`.
    pub key_heads: u32,
    /// [channel][tap], the newest token last.
    pub taps: Vec<f32>,
    /// exp(a_log), then dt_bias.
    pub decay: Vec<f32>,
    pub norm: Vec<f32>,
    pub eps: f32,
    pub gate: OutputGate,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputGate {
    /// SiLU of the gate, before the norm.
    Silu,
    /// Sigmoid of the gate, after the norm.
    Sigmoid,
}
pub struct Attention<'a, R> {
    pub q: R,
    pub k: R,
    pub v: R,
    pub index: Option<Index<'a, R>>,
}
/// What the sparse index of an attention layer reads.
pub struct Index<'a, R> {
    pub q: R,
    pub k: R,
    /// The weight of each index head. All count the same without.
    pub w: Option<R>,
    /// What happens to the mean of `index_ratio` keys. Needed when that is more than one.
    pub pool: Option<&'a Pool<R>>,
}
/// Norm, then the position of the first token.
pub struct Pool<R> {
    pub gain: R,
    pub eps: f32,
    pub rope: Rope,
}

/// The gated read in front of a block on several streams, and the strength of its write (the Gated Residual of arXiv
/// 2608.30320, section 2.2).
pub struct GatedResidual<C: Compute> {
    pub streams: usize,
    pub width: usize,
    pub norm: C::Row,
    pub down: C::Mat,
    pub up: C::Mat,
    /// To one value a stream. None for a read at the end.
    pub inject: Option<C::Mat>,
    pub eps: f32,
}
impl<C: Compute> GatedResidual<C> {
    /// The input of the block, and what `write` needs for its output.
    pub fn read(&self, o: &C, s: &C::Streams) -> Result<(C::Row, Option<C::Row>)> {
        let share = (self.streams as f32).recip();
        let x = o.norm_streams(s, &self.norm, self.eps)?;
        let (low, strengths) = match &self.inject {
            Some(m) => {
                let [low, s] = o.mul_each([&self.down, m], &x)?;
                (low, Some(s))
            }
            None => (o.mul(&self.down, &x)?, None),
        };
        Ok((o.gated_read(&x, &low, Activation::silu(share), &self.up, self.streams, self.width)?, strengths))
    }
    /// Adds the output of the block to the streams.
    pub fn write(&self, o: &C, s: &mut C::Streams, strengths: Option<C::Row>, update: &C::Row) -> Result<()> {
        let strengths = strengths.ok_or_else(|| bad("this block only reads"))?;
        o.write_each(s, &strengths, Activation::sigmoid((self.streams as f32).recip(), 2.0), update)
    }
}

/// `down (silu(gate x) * (up x))`
pub struct GatedUnit<C: Compute> {
    pub gate: C::Mat,
    pub up: C::Mat,
    pub down: C::Mat,
}
impl<C: Compute> GatedUnit<C> {
    pub fn forward(&self, o: &C, x: &C::Row) -> Result<C::Row> {
        let [gate, up] = o.mul_each([&self.gate, &self.up], x)?;
        self.join(o, &gate, &up)
    }
    /// The rest, for who has the products of `gate` and `up` already.
    pub fn join(&self, o: &C, gate: &C::Row, up: &C::Row) -> Result<C::Row> {
        o.mul(&self.down, &o.swiglu(gate, up)?)
    }
}

/// A recurrent mixer.
pub struct Recurrent<C: Compute> {
    /// To queries, keys, values, the gate, and decays with write strengths.
    pub parts: [C::Mat; 5],
    pub w: C::Delta,
    pub out: C::Mat,
}
impl<C: Compute> Recurrent<C> {
    /// `n` rows of layer `i`.
    pub fn forward(&self, o: &C, x: &C::Row, n: u32, i: usize, on: &mut Batch<C>, spans: &[Span]) -> Result<C::Row> {
        let x = o.mul_each(self.parts.each_ref(), x)?;
        o.mul(&self.out, &o.delta_product(&self.w, x, n, &mut Sequence::deltas(on, i, spans))?)
    }
}

/// What a layer has to remember, as its model describes it.
pub enum Keeps<'a, C: Compute> {
    Delta(&'a C::Delta),
    Attention(&'a AttentionShape),
    Latent(&'a LatentShape),
    History(&'a C::Taps),
}
impl<C: Compute> Keeps<'_, C> {
    /// What grows with the text.
    pub fn bytes(layers: &[Self], tokens: u32) -> usize {
        layers.iter().map(|k| match k {
            Self::Attention(a) => a.bytes(tokens),
            Self::Latent(a) => a.bytes(tokens),
            _ => 0,
        }).sum()
    }
    /// What a mark copies of the caches.
    pub fn marked(layers: &[Self]) -> usize {
        layers.iter().map(|k| match k {
            Self::Attention(a) => a.bytes(slide::marked(a.window)),
            Self::Latent(a) => a.bytes(slide::marked(a.window)),
            _ => 0,
        }).sum()
    }
}

/// What one layer remembers of a text.
pub enum Memory<C: Compute> {
    Delta(C::Memory),
    Attention(C::Cache),
    Latent(C::Latents),
    History(C::History),
}
impl<C: Compute> Memory<C> {
    pub fn state(&mut self) -> State<'_, C> {
        match self {
            Self::Delta(m) => State::Delta(m),
            Self::Attention(m) => State::Attention(m),
            Self::Latent(m) => State::Latent(m),
            Self::History(m) => State::History(m),
        }
    }
    /// A copy, except of a cache with all rows: a shorter one is part of it.
    fn copy(&self, o: &C) -> Result<Option<Self>> {
        Ok(match self {
            Self::Attention(m) => o.copy_cache(m)?.map(Self::Attention),
            Self::Latent(m) => o.copy_latents(m)?.map(Self::Latent),
            _ => self.recurrent(o)?,
        })
    }
    /// A copy, except of any cache: what `undo` needs is still there.
    fn recurrent(&self, o: &C) -> Result<Option<Self>> {
        Ok(match self {
            Self::Delta(m) => Some(Self::Delta(o.copy_memory(m)?)),
            Self::History(m) => Some(Self::History(o.copy_history(m)?)),
            Self::Attention(_) | Self::Latent(_) => None,
        })
    }
}
/// What a model keeps of one text.
pub struct Sequence<C: Compute> {
    streamed: Vec<super::streamed::History>,
    layers: Vec<Memory<C>>,
    text: Vec<u32>,
    places: Places,
    /// The rows of images that are still to be read, and the token each begins at.
    shown: Vec<(usize, std::rc::Rc<Vec<f32>>)>,
    capacity: u32,
    /// Tokens that the caches have memory for. See [`Sequence::grows_to`].
    held: u32,
    /// Tokens before the last pass, when it can be undone.
    undo: Option<usize>,
    /// Whether the next pass can be undone.
    pub tentative: bool,
    /// Whether passes from now on belong to the last one, so that `undo` goes back over all of them.
    pub joined: bool,
    /// Every how many tokens a mark can be. See [`Sequence::mark`].
    pub stride: usize,
    /// Can every layer recover a prefix by truncation? Known when built from layer descriptions.
    prefix: Option<bool>,
    /// A failed pass may have moved some layers and not others.
    broken: bool,
}
/// The state of a sequence after its first `tokens`.
pub struct Mark<C: Compute> {
    pub tokens: usize,
    layers: Vec<Option<Memory<C>>>,
}
impl<C: Compute> Mark<C> {
    pub fn save(&mut self, o: &C) -> Result<Layers> {
        self.layers.iter_mut().map(|l| l.as_mut().map(|l| o.save(l.state())).transpose()).collect()
    }
}
impl<C: Compute> Sequence<C> {
    pub(crate) fn streamed(capacity: u32, caches: Vec<super::streamed::History>) -> Self {
        let mut s = Self::new(vec![], capacity);
        s.streamed = caches;
        s
    }
    pub(crate) fn streamed_parts(&mut self) -> (&[u32], &Places, &mut [super::streamed::History]) {
        (&self.text, &self.places, &mut self.streamed)
    }
    pub fn new(layers: Vec<Memory<C>>, capacity: u32) -> Self {
        Self { streamed: vec![], layers, text: vec![], places: Places::default(), shown: vec![], capacity, held: capacity, undo: None, tentative: false, joined: false, stride: 1, prefix: None, broken: false }
    }
    /// An empty one for these layers. `context`: the most tokens that the model can read.
    pub fn of(o: &C, layers: &[Keeps<C>], capacity: u32, context: u32) -> Result<Self> {
        if capacity == 0 || capacity > context {
            return Err(bad("context length out of range"));
        }
        let of = |k: &Keeps<C>| {
            Ok(match k {
                Keeps::Delta(w) => Memory::Delta(o.memory(w)?),
                Keeps::Attention(a) => Memory::Attention(o.cache(a, capacity)?),
                Keeps::Latent(a) => Memory::Latent(o.latents(a, capacity)?),
                Keeps::History(t) => Memory::History(o.history(t)?),
            })
        };
        let mut s = Self::new(layers.iter().map(of).collect::<Result<_>>()?, capacity);
        s.prefix = Some(layers.iter().all(|k| match k {
            Keeps::Attention(a) => a.window == u32::MAX,
            Keeps::Latent(a) => a.window == u32::MAX,
            Keeps::Delta(_) | Keeps::History(_) => false,
        }));
        s.stride = layers.iter().map(|k| match k {
            Keeps::Attention(a) => a.index_ratio as usize,
            Keeps::Latent(a) => a.index.map_or(1, |i| i.ratio as usize),
            _ => 1,
        }).max().unwrap_or(1);
        Ok(s)
    }
    pub fn tokens(&self) -> u32 {
        self.text.len() as u32
    }
    pub(super) fn where_tokens_are(&self) -> &Places {
        &self.places
    }
    pub(super) fn layer(&mut self, i: usize) -> Option<&mut Memory<C>> {
        self.layers.get_mut(i)
    }
    pub fn text(&self) -> &[u32] {
        &self.text
    }
    pub fn capacity(&self) -> u32 {
        self.capacity
    }
    fn cut(&mut self, tokens: usize) {
        for cache in &mut self.streamed { cache.truncate(tokens); }
        self.text.truncate(tokens);
        self.places.cut(tokens as u32);
        self.shown.clear();
    }
    /// Forgets the images that are still to come.
    pub fn look_away(&mut self) {
        self.places.cut(self.text.len() as u32);
        self.shown.clear();
    }
    /// The next tokens, from `a.at` on, are an image. `rows` has the embeddings for its first tokens or all of them.
    pub fn show(&mut self, a: Area, rows: std::rc::Rc<Vec<f32>>) -> Result<()> {
        if self.places.areas().contains(&a) {
            // Its start was read already.
            self.shown.push((a.at as usize, rows));
            return Ok(());
        }
        let end = self.places.areas().last().map_or(0, |a| a.at + a.tokens);
        let whole = a.grid.is_none_or(|(down, across)| down > 0 && across > 0 && down.checked_mul(across) == Some(a.tokens));
        if (a.at as usize) < self.text.len() || a.at < end || a.tokens == 0 || a.at.checked_add(a.tokens).is_none() || !whole {
            return Err(bad("an image at the wrong place"));
        }
        self.shown.push((a.at as usize, rows));
        self.places.add(a);
        Ok(())
    }
    /// How many tokens this text shares with another one that has these images.
    pub fn same<'a>(&self, ids: &[u32], areas: impl IntoIterator<Item = &'a Area>) -> usize {
        shelf::same(&self.text, self.places.areas(), ids, areas)
    }
    /// Everything, to keep it elsewhere. None: some of it is where this cannot reach, or lost.
    pub fn save(&mut self, o: &C) -> Result<Option<shelf::State>> {
        if self.broken || !self.streamed.is_empty() {
            return Ok(None);
        }
        let layers = self.layers.iter_mut().map(|l| o.save(l.state()).map(Some)).collect::<Result<_>>()?;
        Ok(Some(shelf::State { text: self.text.clone(), areas: self.places.areas().to_vec(), layers }))
    }
    /// Takes the first `tokens` of a saved text. `at`: what a mark there had. Needs an empty sequence with memory for them.
    /// After an error it has to be made anew.
    pub fn load(&mut self, o: &C, s: &shelf::State, tokens: usize, at: Option<&Layers>) -> Result<()> {
        let fits = s.layers.len() == self.layers.len() && at.is_none_or(|at| at.len() == s.layers.len());
        if self.broken || !self.text.is_empty() || !fits || tokens > s.text.len() || tokens > self.held as usize {
            return Err(bad("a saved text does not fit here"));
        }
        self.broken = true;
        for (i, l) in self.layers.iter_mut().enumerate() {
            let piece = at.and_then(|at| at[i].as_ref()).or(s.layers[i].as_ref()).ok_or_else(|| bad("a layer was not saved"))?;
            o.load(l.state(), piece, tokens as u32)?;
        }
        self.text = s.text[..tokens].to_vec();
        self.look_away();
        s.areas.iter().filter(|a| (a.at as usize) < tokens).for_each(|a| self.places.add(a.clone()));
        (self.undo, self.broken) = (None, false);
        Ok(())
    }
    /// Puts the rows of images over the embeddings of the next `n` tokens.
    fn cover(&mut self, n: usize, embedded: &mut [f32]) -> Result<()> {
        let (start, width) = (self.text.len(), embedded.len() / n);
        for (at, rows) in &self.shown {
            let end = at + rows.len() / width;
            if !rows.len().is_multiple_of(width) {
                return Err(bad("image rows of another width"));
            }
            let (from, to) = (start.max(*at), end.min(start + n));
            if from < to {
                embedded[(from - start) * width..(to - start) * width].copy_from_slice(&rows[(from - at) * width..(to - at) * width]);
            }
        }
        self.shown.retain(|(at, rows)| at + rows.len() / width > start + n);
        Ok(())
    }
    /// Lets the text become longer than its caches, which grow with `reserve`.
    pub fn grows_to(&mut self, capacity: u32) {
        self.capacity = self.capacity.max(capacity);
    }
    pub fn held(&self) -> u32 {
        self.held
    }
    /// Memory for `tokens` in all. After an error the sequence is as before.
    pub fn reserve(&mut self, o: &C, tokens: u32) -> Result<()> {
        if tokens > self.capacity {
            return Err(bad("more tokens than the sequence can have"));
        }
        if tokens > self.held {
            for l in &mut self.layers {
                match l {
                    Memory::Attention(c) => o.grow(c, tokens)?,
                    Memory::Latent(c) => o.grow_latents(c, tokens)?,
                    _ => {}
                }
            }
            self.held = tokens;
        }
        Ok(())
    }
    /// Remembers this place. Its length must be a multiple of `stride`, because a cache does not keep the parts of an
    /// index key that is complete.
    pub fn mark(&self, o: &C) -> Result<Mark<C>> {
        if self.broken || !self.text.len().is_multiple_of(self.stride) {
            return Err(bad("no mark can be made here"));
        }
        let layers = self.layers.iter().map(|m| m.copy(o)).collect::<Result<_>>()?;
        Ok(Mark { tokens: self.text.len(), layers })
    }
    /// Goes back to a mark of the same text.
    pub fn restore(&mut self, o: &C, m: &Mark<C>) -> Result<()> {
        self.broken = true;
        for (l, old) in self.layers.iter_mut().zip(&m.layers) {
            match old {
                Some(old) => *l = old.copy(o)?.expect("marks hold only what can be copied"),
                None => o.undo(l.state(), m.tokens, 0)?,
            }
        }
        self.cut(m.tokens);
        (self.undo, self.broken) = (None, false);
        Ok(())
    }
    /// The kind of each layer's state.
    pub fn kinds(&self) -> Vec<&'static str> {
        self.layers.iter().map(|l| match l {
            Memory::Delta(_) => "recurrent",
            Memory::Attention(_) => "attention",
            Memory::Latent(_) => "latent",
            Memory::History(_) => "convolution",
        }).collect()
    }
    /// A probe must not snapshot all recurrent state just to discard it.
    pub(super) fn cuts(&self, o: &C) -> Result<bool> {
        if let Some(prefix) = self.prefix {
            return Ok(prefix);
        }
        // A caller of `new` can supply caches without the original descriptions.
        for layer in &self.layers {
            if matches!(layer, Memory::Delta(_) | Memory::History(_)) || layer.copy(o)?.is_some() {
                return Ok(false);
            }
        }
        Ok(true)
    }
    /// A place that can be reached by cutting the text there, if all layers allow that.
    pub fn cut_at(&self, o: &C, tokens: usize) -> Result<Option<Mark<C>>> {
        if tokens > self.text.len() || !tokens.is_multiple_of(self.stride) || !self.cuts(o)? {
            return Ok(None);
        }
        Ok(Some(Mark { tokens, layers: self.layers.iter().map(|_| None).collect() }))
    }
    /// How far back `undo` can go.
    pub fn undoable(&self) -> Option<usize> {
        self.undo.filter(|_| !self.broken)
    }
    /// Goes back to `tokens`, inside the last pass.
    pub fn undo(&mut self, o: &C, tokens: usize) -> Result<()> {
        if tokens == self.text.len() && !self.broken {
            return Ok(());
        }
        let start = self.undoable().filter(|&s| s <= tokens && tokens < self.text.len());
        let start = start.ok_or_else(|| bad("cannot go back that far"))?;
        self.broken = true;
        for l in &mut self.layers {
            o.undo(l.state(), tokens, tokens - start)?;
        }
        self.cut(tokens);
        self.broken = false;
        Ok(())
    }
    /// Takes in the tokens of a pass, which must succeed before anything else happens to the sequence.
    fn begin(&mut self, o: &C, ids: &[u32]) -> Result<()> {
        if self.broken || ids.is_empty() || ids.len() > (self.held as usize).saturating_sub(self.text.len()) {
            return Err(bad("sequence failed earlier, is full, or has nothing to read"));
        }
        self.broken = true;
        if self.joined && self.undo.is_some() {
            return Ok(());
        }
        for l in &mut self.layers {
            o.begin(l.state(), self.tentative)?;
        }
        self.undo = self.tentative.then_some(self.text.len());
        Ok(())
    }
    /// Copies of the layers that a pass changes for good. A cache keeps what was there.
    fn recurrent(&self, o: &C) -> Result<Vec<Option<Memory<C>>>> {
        self.layers.iter().map(|m| m.recurrent(o)).collect()
    }
    /// After a failed pass: as it was before, with these copies from then.
    fn retry(&mut self, o: &C, before: Vec<Option<Memory<C>>>) -> Result<()> {
        let tokens = self.text.len();
        for (l, old) in self.layers.iter_mut().zip(before) {
            match old {
                Some(old) => *l = old,
                None => o.undo(l.state(), tokens, 0)?,
            }
        }
        for cache in &mut self.streamed { cache.truncate(tokens); }
        (self.undo, self.broken) = (None, false);
        Ok(())
    }
    fn end(&mut self, ids: &[u32]) {
        self.text.extend_from_slice(ids);
        self.broken = false;
    }
    /// Runs `pass` on this sequence alone.
    pub fn advance<R>(&mut self, o: &C, ids: &[u32], pass: impl FnOnce(&mut Batch<C>, &[Span]) -> Result<R>) -> Result<R> {
        self.begin(o, ids)?;
        let out = pass(&mut [(&mut *self, ids)], &[Span { at: 0, rows: ids.len() as u32 }])?;
        self.end(ids);
        Ok(out)
    }
    /// The same for several, whose rows follow each other.
    #[cfg(test)]
    pub(crate) fn together<R>(o: &C, on: &mut Batch<C>, pass: impl FnOnce(&mut Batch<C>) -> Result<R>) -> Result<R> {
        on.iter_mut().try_for_each(|(s, new)| s.begin(o, new))?;
        let out = pass(on)?;
        on.iter_mut().for_each(|(s, new)| s.end(new));
        Ok(out)
    }
    /// While on, the caches use the choices of their next pass for later ones too.
    pub fn hold(&mut self, o: &C, on: bool) {
        for l in &mut self.layers {
            if let Memory::Attention(c) = l {
                o.hold(c, on);
            }
        }
    }
    /// The recurrent state of these spans at layer `i`.
    pub fn deltas<'a>(on: &'a mut Batch<C>, i: usize, spans: &[Span]) -> Vec<(Span, &'a mut C::Memory)> {
        let of = |((s, _), &span): (&'a mut (&mut Self, &[u32]), &Span)| match &mut s.layers[i] {
            Memory::Delta(m) => Some((span, m)),
            _ => None,
        };
        on.iter_mut().zip(spans).filter_map(of).collect()
    }
    /// The caches of these spans at layer `i`, with the tokens that each holds.
    pub fn caches<'a>(on: &'a mut Batch<C>, i: usize, spans: &[Span]) -> Vec<(Span, u32, Places, &'a mut C::Cache)> {
        let of = |((s, _), &span): (&'a mut (&mut Self, &[u32]), &Span)| match &mut s.layers[i] {
            Memory::Attention(m) => Some((span, s.text.len() as u32, s.places.clone(), m)),
            _ => None,
        };
        on.iter_mut().zip(spans).filter_map(of).collect()
    }
    pub fn histories<'a>(on: &'a mut Batch<C>, i: usize, spans: &[Span]) -> Vec<(Span, &'a mut C::History)> {
        let of = |((s, _), &span): (&'a mut (&mut Self, &[u32]), &Span)| match &mut s.layers[i] {
            Memory::History(m) => Some((span, m)),
            _ => None,
        };
        on.iter_mut().zip(spans).filter_map(of).collect()
    }
    /// The place of each row of the pass.
    pub fn places(on: &Batch<C>, spans: &[Span]) -> Vec<[u32; 3]> {
        let mut all = vec![[0; 3]; spans.iter().map(|s| (s.at + s.rows) as usize).max().unwrap_or(0)];
        for ((s, _), span) in on.iter().zip(spans) {
            (0..span.rows).for_each(|t| all[(span.at + t) as usize] = s.places.of(s.tokens() + t));
        }
        all
    }
}

/// The place of the highest value, the first of equal ones.
pub fn highest(row: &[f32]) -> u32 {
    row.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0 as u32
}

/// Sequences of one pass, each with the tokens it reads.
pub type Batch<'a, 'b, C> = [(&'a mut Sequence<C>, &'b [u32])];

/// A model over [`Compute`]. `pass` is its own part; the rest is the same for every model.
pub trait Decoder<C: Compute> {
    fn compute(&self) -> &C;
    fn vocab(&self) -> usize;
    fn is_stop(&self, token: u32) -> bool;
    /// Bytes that `sequence` will take, so that experts can make room.
    fn sequence_bytes(&self, capacity: u32) -> usize;
    /// Bytes of caches that a mark copies: `Keeps::marked`. None if the caches keep all their rows.
    fn marked_bytes(&self) -> usize { 0 }
    fn sequence(&self, capacity: u32) -> Result<Sequence<C>>;
    /// The embedding rows of these tokens.
    fn embed(&self, ids: &[u32]) -> Result<Vec<f32>>;
    fn experts(&self) -> Option<&std::cell::RefCell<Experts>> { None }
    fn expert_traffic(&self) -> Option<(u64, u64, u64, bool)> {
        self.experts().map(|all| all.borrow().traffic())
    }
    fn room(&self, bytes: usize) -> Result<()> {
        if let Some(all) = self.experts() { self.compute().room(&all.borrow(), bytes)?; }
        Ok(())
    }
    fn image_cutter(&self) -> Option<crate::vision::view::Cut> { None }
    fn encode_image(&self, _: &crate::vision::encoder::Patches) -> Result<Vec<f32>> { Err(bad("no embedded image encoder")) }
    /// The normed hidden rows of all sequences, in order.
    fn pass(&self, on: &mut Batch<C>, spans: &[Span], embedded: &[f32], experts: Option<&mut Experts>) -> Result<C::Row>;
    /// The rows that the output matrix gets for these hidden rows, all normed.
    fn features(&self, hidden: &C::Row) -> Result<C::Row> {
        Ok(hidden.clone())
    }
    /// Scores of the vocabulary for `n` hidden rows from `row` on.
    fn scores(&self, hidden: &C::Row, row: usize, n: usize) -> Result<C::Row>;
    /// Scores of the vocabulary for hidden row `row`.
    fn logits(&self, hidden: &C::Row, row: usize) -> Result<C::Row> {
        self.scores(hidden, row, 1)
    }
    /// The logits after each of the `n` hidden rows.
    fn each_logits(&self, hidden: &C::Row, n: usize) -> Result<Vec<Vec<f32>>> {
        let all = self.compute().host(&self.scores(hidden, 0, n)?)?;
        Ok(all.chunks(all.len() / n.max(1)).map(<[f32]>::to_vec).collect())
    }
    /// How its chats look.
    fn chat(&self) -> crate::tokenizer::Chat {
        Default::default()
    }
    /// A small model that guesses the tokens after the next one.
    fn drafting(&self) -> Option<&dyn Drafting<C>> {
        None
    }
    /// Whether the model file has a built-in draft layer, even if it was not loaded.
    fn has_draft_layer(&self) -> bool {
        self.drafting().is_some()
    }

    /// Where a pass leaves the rows that a draft network from elsewhere reads instead of hidden rows, if there is one.
    fn notes(&self) -> Option<&std::cell::RefCell<Vec<C::Row>>> {
        None
    }
    /// What the draft network reads of the last `read`, whose hidden rows these are.
    fn noted(&self, hidden: &C::Row) -> Result<C::Row> {
        let Some(notes) = self.notes() else { return Ok(hidden.clone()) };
        let mut all = notes.take();
        if all.len() == 1 { Ok(all.remove(0)) } else { self.compute().join(&all) }
    }

    /// Reads tokens into one or more sequences in one pass.
    fn read(&self, on: &mut Batch<C>) -> Result<C::Row> {
        if let Some(n) = self.notes() {
            n.take();
        }
        let mut spans = Vec::new();
        let mut ids = Vec::new();
        for (_, new) in on.iter() {
            spans.push(Span { at: ids.len() as u32, rows: new.len() as u32 });
            ids.extend_from_slice(new);
        }
        if ids.is_empty() {
            return Err(bad("nothing to read"));
        }
        let mut emb = self.embed(&ids)?;
        let width = emb.len() / ids.len();
        for ((s, new), span) in on.iter_mut().zip(&spans) {
            if !s.shown.is_empty() && !new.is_empty() {
                s.cover(new.len(), &mut emb[span.at as usize * width..][..new.len() * width])?;
            }
        }
        let mut experts = self.experts().map(|all| all.borrow_mut());
        read_embedded(self, on, &emb, experts.as_deref_mut())
    }
}
/// The passes of `Decoder::read`: one, or several when the memory is not enough for one.
fn read_embedded<C: Compute, M: Decoder<C> + ?Sized>(model: &M, on: &mut Batch<C>, embedded: &[f32], mut experts: Option<&mut Experts>) -> Result<C::Row> {
    let (o, mut spans, mut rows) = (model.compute(), vec![], 0);
    for (_, new) in on.iter() {
        spans.push(Span { at: rows, rows: new.len() as u32 });
        rows += new.len() as u32;
    }
    let (rows, width) = (rows as usize, embedded.len() / rows as usize);
    // A pass that can be undone must stay one; otherwise we can split down to 1 row on OOM.
    let splittable = rows >= 2 && on.iter().all(|(s, _)| !s.tentative && !s.joined);
    let mut retried_short = false;
    loop {
        if let Some(all) = experts.as_deref_mut() { o.make_room(all, rows)?; }
        let before = if splittable || !retried_short { on.iter().map(|(s, _)| s.recurrent(o)).collect::<Result<Vec<_>>>() } else { Ok(vec![]) };
        let pass = |on: &mut Batch<C>, experts| {
            on.iter_mut().try_for_each(|(s, new)| s.begin(o, new))?;
            o.within("streams and norms", || model.pass(on, &spans, embedded, experts))
        };
        // Without memory for the copies nothing has begun, so there is nothing to bring back.
        let (e, before) = match before.map(|b| (pass(on, experts.as_deref_mut()), b)).unwrap_or_else(|e| (Err(e), vec![])) {
            (Ok(out), _) => {
                on.iter_mut().for_each(|(s, new)| s.end(new));
                // A pass of single tokens moves experts like one token.
                if let Some(all) = experts { o.place(all, spans.iter().map(|s| s.rows as usize).max().unwrap_or(1))?; }
                return Ok(out);
            }
            (Err(e), before) => (e, before),
        };
        if e.kind() != io::ErrorKind::OutOfMemory {
            return Err(e);
        }
        for ((s, _), before) in on.iter_mut().zip(before) {
            s.retry(o, before)?;
        }
        if o.short() && (splittable || !retried_short) {
            retried_short = true;
            continue;
        }
        if !splittable {
            return Err(e);
        }
        // In two parts: some of the sequences each, or some tokens of the only one.
        let (a, b) = if let [(s, new)] = on {
            let (first, rest) = new.split_at(new.len() / 2);
            let (x, y) = embedded.split_at(first.len() * width);
            let a = read_embedded(model, &mut [(&mut **s, first)], x, experts.as_deref_mut())?;
            (a, read_embedded(model, &mut [(&mut **s, rest)], y, experts)?)
        } else {
            let half = on.len() / 2;
            let (x, y) = embedded.split_at(spans[half].at as usize * width);
            let (first, rest) = on.split_at_mut(half);
            (read_embedded(model, first, x, experts.as_deref_mut())?, read_embedded(model, rest, y, experts)?)
        };
        return o.join(&[a, b]);
    }
}

/// Multi-token prediction: from the hidden row of a token and the token after it, the hidden row of that one.
pub trait Drafting<C: Compute> {
    /// Values of a hidden row.
    fn width(&self) -> usize;
    fn sequence(&self, o: &C, capacity: u32) -> Result<Sequence<C>>;
    /// What a sequence of this capacity takes.
    fn sequence_bytes(&self, capacity: u32) -> usize;
    /// What a mark copies of it.
    fn marked_bytes(&self) -> usize {
        0
    }
    /// The most tokens that `guesses` makes. None for a network that guesses one at a time, with `read` and `logits`.
    fn block(&self) -> Option<usize> {
        None
    }
    /// Reads rows like `read` and then guesses up to `most` tokens in one pass, each with how likely it is after those before
    /// it, as long as `Target::more` wants more after those so far. The sequence also has rows of the guesses then, `1 + most` of them.
    fn guesses(&self, _: &C, _: &mut Sequence<C>, _hidden: &C::Row, _next: &[u32], _most: usize, _: Target<C>) -> Result<Vec<(u32, f32)>> {
        Err(bad("this network guesses one token at a time"))
    }
    /// Hidden rows of the model or of an earlier draft, each with the token that follows it.
    fn read(&self, o: &C, s: &mut Sequence<C>, hidden: &C::Row, next: &[u32]) -> Result<C::Row>;
    fn logits(&self, hidden: &C::Row, row: usize) -> Result<C::Row>;
}
/// What a draft network borrows of its model.
#[derive(Clone, Copy)]
pub struct Target<'a, C: Compute> {
    pub embed: &'a dyn Fn(&[u32]) -> Result<Vec<f32>>,
    /// Scores of the vocabulary for some of these rows: the first, and how many.
    pub scores: &'a dyn Fn(&C::Row, usize, usize) -> Result<C::Row>,
    pub more: &'a dyn Fn(&[(u32, f32)]) -> bool,
}
