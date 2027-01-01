//! Attention over latents (the multi-head latent attention of DeepSeek-V2): a token keeps one short row that all heads share.
//! The matrices that make keys and values of it go to the queries and to the results, so that old tokens need no product again,
//! and the cache takes a few percent of what keys and values would.
use super::{
    compute::{Batch, Compute, Memory, Rope, Sequence, bad},
    rows::{Places, Span},
    slide,
};
use crate::cpu::kv::Format;
use std::io::Result;

/// The most rows whose queries are there at a time. Matches `MANY` (128) so tiled matmuls
/// fill a full block without inflating prompt scratch memory.
const PART: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatentShape {
    pub heads: u32,
    /// Values of a query: those that meet the latent through a matrix, then the `turned` ones.
    pub head: u32,
    pub latent: u32,
    /// Values after the latent that have the position of the token.
    pub turned: u32,
    /// Values of a result.
    pub value: u32,
    /// The most tokens that a token reads, itself included.
    pub window: u32,
    pub index: Option<LatentIndex>,
    pub format: Format,
}
/// Which tokens a long text reads: all in the group of the token itself, and the `top` best groups before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatentIndex {
    pub heads: u32,
    pub width: u32,
    /// The first values of queries and keys, which do not turn.
    pub still: u32,
    pub top: u32,
    /// Tokens of a group.
    pub ratio: u32,
}
impl LatentIndex {
    /// The first token that does not read everything before it.
    pub fn first(&self) -> u32 {
        (self.top + 1) * self.ratio
    }
}
impl LatentShape {
    /// What a stored row consists of.
    pub fn width(&self) -> u32 {
        self.latent + self.turned
    }
    pub fn fits(&self) -> bool {
        let index = self.index.is_none_or(|i| {
            self.window == u32::MAX && i.ratio > 0 && i.top > 0 && i.heads > 0 && i.still < i.width && (i.width - i.still).is_multiple_of(2)
        });
        let sizes = self.heads > 0 && self.latent > 0 && self.turned > 0 && self.turned.is_multiple_of(2) && self.head > self.turned;
        index && sizes && self.value > 0 && self.window > 0
    }
    pub fn bytes(&self, tokens: u32) -> usize {
        // Stored in pieces as long as the turned part.
        let row = self.format.bytes(self.turned as usize) * self.width().div_ceil(self.turned) as usize;
        row * slide::held(self.window, tokens) as usize + self.index.map_or(0, |i| 4 * i.width as usize * tokens.div_ceil(i.ratio) as usize)
    }
    /// The rows from `start` on up to `end`, in runs that read either everything or by the index.
    #[cfg(backend = "cuda")]
    pub(crate) fn runs(&self, start: u32, end: u32) -> impl Iterator<Item = (u32, u32, bool)> {
        let turn = self.index.map_or(u32::MAX, |i| i.first()).clamp(start, end);
        [(start, turn, false), (turn, end, true)].into_iter().filter(|r| r.0 < r.1)
    }
}

/// Rows of a pass on their way into the caches, and what they look for.
pub struct Latents<'a, R> {
    /// `[row][latent, turned]`, normed and turned.
    pub rows: R,
    /// `[row][head][latent]`
    pub q: R,
    /// `[row][head][head size]`, whose last values are to be turned.
    pub near: R,
    /// A score for each head that finding nothing has.
    pub sinks: &'a R,
    pub rope: Rope,
    pub index: Option<LatentKeys<'a, R>>,
}
pub struct LatentKeys<'a, R> {
    /// `[row][head][width]`, turned.
    pub q: R,
    /// `[row][head]`
    pub weights: R,
    /// What a row gives to the key of its group, and with which gates.
    pub values: R,
    pub gates: R,
    pub pool: &'a GatedPool<R>,
}
/// A key is the mean of the rows of its group for each value, weighed by the softmax of their gates plus `bias`
/// (`[place in the group][value]`). Then the norm, and the position of the first row.
pub struct GatedPool<R> {
    pub bias: R,
    pub gain: R,
    pub eps: f32,
    pub rope: Rope,
}

/// The matrices of an attention layer over latents.
pub struct LatentAttention<C: Compute> {
    pub shape: LatentShape,
    pub rope: Rope,
    pub eps: f32,
    /// To the short query, and to the latent with its turned values.
    pub short: C::Mat,
    pub latent: C::Mat,
    pub norms: [C::Row; 2],
    pub query: C::Mat,
    /// Stacks of a matrix a head: from a query to the latent, which is the transpose of the one that makes keys, and from the latent
    /// to values.
    pub keys: C::Mat,
    pub values: C::Mat,
    pub sinks: C::Row,
    /// The gate of each value of the result.
    pub gate: C::Mat,
    pub out: C::Mat,
    pub index: Option<LatentIndexer<C>>,
}
pub struct LatentIndexer<C: Compute> {
    /// The key of a token from its row, and from that what it gives to its group.
    pub key: C::Mat,
    pub norm: C::Row,
    pub value: C::Mat,
    pub gate: C::Mat,
    pub pool: GatedPool<C::Row>,
    /// From the short query.
    pub query: C::Mat,
    pub weights: C::Mat,
}
impl<C: Compute> LatentAttention<C> {
    /// `n` rows of layer `i`.
    pub fn forward(&self, o: &C, x: &C::Row, n: usize, i: usize, on: &mut Batch<C>, spans: &[Span]) -> Result<C::Row> {
        let at = Sequence::places(on, spans);
        let mut on: Vec<_> = on.iter_mut().zip(spans).filter_map(|((s, _), span)| s.latent(i).map(|(places, m)| (*span, places, m))).collect();
        if on.len() != spans.len() || at.len() != n {
            return Err(bad("no latents of this layer"));
        }
        if n <= PART {
            return self.part(o, x, &at, &mut on);
        }
        let (mut parts, mut width) = (vec![], None);
        for from in (0..n).step_by(PART) {
            let rows = PART.min(n - from);
            let (first, end) = (from as u32, (from + rows) as u32);
            let mut some: Vec<_> = on.iter_mut().filter_map(|(s, places, m)| {
                let (a, b) = (s.at.max(first), (s.at + s.rows).min(end));
                (a < b).then(|| (Span { at: a - first, rows: b - a }, places.clone(), &mut **m))
            }).collect();
            let w = *width.get_or_insert(o.size(x) / n);
            parts.push(self.part(o, &o.part(x, from * w, rows * w)?, &at[from..from + rows], &mut some)?);
        }
        o.join(&parts)
    }
    fn part(&self, o: &C, x: &C::Row, at: &[[u32; 3]], on: &mut [(Span, Places, &mut C::Latents)]) -> Result<C::Row> {
        let (s, n) = (&self.shape, at.len());
        let (low, latent, gate, index) = match &self.index {
            None => {
                let [low, latent, gate] = o.mul_each([&self.short, &self.latent, &self.gate], x)?;
                (low, latent, gate, None)
            }
            Some(i) => {
                let [low, latent, gate, key, weights] = o.mul_each([&self.short, &self.latent, &self.gate, &i.key, &i.weights], x)?;
                (low, latent, gate, Some((i, s.index.ok_or_else(|| bad("an index without a shape"))?, key, weights)))
            }
        };
        let low = o.rms_norm(&low, &self.norms[0], self.eps)?;
        let rows = o.norm_turn(&latent, Some((&self.norms[1], self.eps)), s.width() as usize, s.latent as usize, self.rope, at)?;
        let (near, index) = match index {
            None => (o.mul(&self.query, &low)?, None),
            Some((i, shape, key, weights)) => {
                let [near, q] = o.mul_each([&self.query, &i.query], &low)?;
                let [values, gates] = o.mul_each([&i.value, &i.gate], &o.rms_norm(&key, &i.norm, self.eps)?)?;
                let q = o.norm_turn(&q, None, shape.width as usize, shape.still as usize, i.pool.rope, at)?;
                (near, Some(LatentKeys { q, weights, values, gates, pool: &i.pool }))
            }
        };
        let q = o.mul_heads(&self.keys, &near, s.heads as usize, s.head as usize)?;
        let found = o.attend_latents(s, Latents { rows, q, near, sinks: &self.sinks, rope: self.rope, index }, at, on)?;
        let y = o.mul_heads(&self.values, &found, s.heads as usize, s.latent as usize)?;
        o.mul(&self.out, &o.gated(&y, &gate, n)?)
    }
}
impl<C: Compute> Sequence<C> {
    pub(crate) fn latent(&mut self, i: usize) -> Option<(Places, &mut C::Latents)> {
        let places = self.where_tokens_are().clone();
        match self.layer(i) {
            Some(Memory::Latent(m)) => Some((places, m)),
            _ => None,
        }
    }
}

/// Four residual streams whose factors depend on all of them (the hyper-connections of arXiv 2409.19606): the sigmoid of each row of
/// `matrix` times all streams, which are normed together, times the scale of its kind, plus a value of `base`. The factors of the
/// first kind sum the streams up for the block that comes next, whose input norm has `gain`. Those of the second, times
/// `magnitude`, say how much of its output each stream gets. `floor` is added to all.
pub struct Mixing<R> {
    pub matrix: R,
    pub scales: R,
    pub base: R,
    pub gain: R,
    pub eps: f32,
    pub floor: f32,
    pub magnitude: f32,
}

/// Sinkhorn-Knopp projection of a 4×4 log-space matrix onto the doubly-stochastic manifold.
pub fn sinkhorn_4x4(logits: &[f32; 16], iters: usize, eps: f32) -> [f32; 16] {
    let mut m = [0.0f32; 16];
    // Subtract per-row max before exp so a large entry in another row never underflows a row below `eps`.
    for r in 0..4 {
        let row_max = logits[r * 4..r * 4 + 4].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for c in 0..4 {
            m[r * 4 + c] = (logits[r * 4 + c] - row_max).exp();
        }
    }
    for _ in 0..iters {
        for r in 0..4 {
            let sum: f32 = m[r * 4..r * 4 + 4].iter().sum::<f32>() + eps;
            for c in 0..4 {
                m[r * 4 + c] /= sum;
            }
        }
        for c in 0..4 {
            let sum: f32 = (0..4).map(|r| m[r * 4 + c]).sum::<f32>() + eps;
            for r in 0..4 {
                m[r * 4 + c] /= sum;
            }
        }
    }
    m
}

/// Four-stream Manifold-Constrained Hyper-Connection (mHC) with Sinkhorn-Knopp stream mixing:
/// `H_pre = sigmoid(x_norm @ fn[0..4] * scale[0] + base[0..4])`
/// `H_post = 2 * sigmoid(x_norm @ fn[4..8] * scale[1] + base[4..8])`
/// `H_res = sinkhorn(x_norm @ fn[8..24] * scale[2] + base[8..24], iters, sinkhorn_eps)`
/// Runs fully on-device via [`Compute::sinkhorn_prepare`] and [`Compute::sinkhorn_apply`] with zero host syncs.
pub struct SinkhornMixing<C: Compute> {
    pub fn_mat: C::Mat,
    pub base: C::Row,
    pub scale: C::Row,
    pub gain: C::Row,
    pub eps: f32,
    pub sinkhorn_iters: usize,
    pub sinkhorn_eps: f32,
}

impl<C: Compute> SinkhornMixing<C> {
    /// Computes `(rms_norm(sum_s H_pre[s] * x[s], gain, eps), factors)` on device.
    pub fn prepare(
        &self,
        o: &C,
        x: &C::Streams,
        width: usize,
        ones_4d: &C::Row,
    ) -> Result<(C::Row, C::Row)> {
        let flat = o.stream_rows(x, width)?;
        let normed = o.rms_norm(&flat, ones_4d, self.sinkhorn_eps)?;
        let raw = o.mul(&self.fn_mat, &normed)?;
        o.sinkhorn_prepare(x, &raw, &self.base, &self.scale, &self.gain, self.sinkhorn_iters, self.eps, self.sinkhorn_eps)
    }

    /// Updates `x` in place to `H_res @ x + H_post * y`.
    pub fn apply(o: &C, x: &mut C::Streams, factors: &C::Row, y: &C::Row) -> Result<()> {
        o.sinkhorn_apply(x, factors, y)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{
        cpu::compute::Cpu,
        engine::{
            compute::{Keeps, Raw},
            streamed::{History, pool, rotate},
            testing::Random,
        },
    };

    pub const WIDTH: usize = 256;
    const HEADS: usize = 8;
    /// Host copies of all weights, so that the reference can use them.
    pub struct Weights {
        pub mats: Vec<Vec<f32>>,
        rows: Vec<Vec<f32>>,
        shape: LatentShape,
    }
    fn q8(x: &[f32], cols: usize) -> Raw {
        let rows = x.len() / cols;
        let mut data = vec![0; x.len() / 32 * 34];
        crate::quant::kquant::q8_0(x, &mut data);
        Raw { kind: 8, dims: vec![cols as u64, rows as u64], data }
    }
    impl Weights {
        pub fn new(indexed: bool, format: Format) -> Self {
            let mut r = Random(7);
            let mut some = |n: usize, size: f32| (0..n).map(|_| r.unit() * size).collect::<Vec<f32>>();
            let index = indexed.then_some(LatentIndex { heads: 4, width: 128, still: 64, top: 3, ratio: 4 });
            let shape = LatentShape { heads: HEADS as u32, head: 256, latent: 512, turned: 64, value: 256, window: if indexed { u32::MAX } else { 9 }, index, format };
            let of = |cols: usize, rows: usize| (cols, rows);
            let sizes = [
                of(WIDTH, 1024), of(WIDTH, 576), of(1024, HEADS * 256), of(192, 512 * HEADS), of(512, 256 * HEADS), of(WIDTH, HEADS * 256),
                of(HEADS * 256, WIDTH), of(WIDTH, 128), of(128, 128), of(128, 128), of(1024, 4 * 128), of(WIDTH, 4),
            ];
            let mats = sizes.iter().enumerate().map(|(i, &(c, h))| {
                let x = some(c * h, 2.0 / (c as f32).sqrt());
                // The reference has the values that the blocks of Q8_0 hold.
                if i == 3 || i == 4 { q8(&x, c).floats().unwrap() } else { x }
            }).collect();
            Self { mats, rows: vec![some(1024, 1.0), some(512, 1.0), some(HEADS, 2.0), some(128, 1.0), some(512, 1.0), some(128, 1.0)], shape }
        }
        pub fn load<C: Compute>(&self, o: &C) -> LatentAttention<C> {
            let cols = [WIDTH, WIDTH, 1024, 192, 512, WIDTH, HEADS * 256, WIDTH, 128, 128, 1024, WIDTH];
            let mat = |i: usize| o.mat(Raw::of_floats(&self.mats[i], vec![cols[i] as u64, (self.mats[i].len() / cols[i]) as u64])).unwrap();
            let heads = |i: usize| o.head_mat(q8(&self.mats[i], cols[i]), HEADS).unwrap();
            let row = |i: usize| o.row(&self.rows[i]).unwrap();
            let rope = |base| Rope { dims: 64, pairs: 32, base, sides: (10, 10) };
            LatentAttention {
                shape: self.shape, rope: rope(1e4), eps: 1e-5,
                short: mat(0), latent: mat(1), norms: [row(0), row(1)], query: mat(2), keys: heads(3), values: heads(4), sinks: row(2), gate: mat(5), out: mat(6),
                index: self.shape.index.map(|_| LatentIndexer {
                    key: mat(7), norm: row(3), value: mat(8), gate: mat(9), query: mat(10), weights: mat(11),
                    pool: GatedPool { bias: row(4), gain: row(5), eps: 1e-5, rope: rope(1e7) },
                }),
            }
        }
        /// The same with the keys and values of every token, by the host path.
        pub fn plain(&self, x: &[f32]) -> Vec<f32> {
            let mul = |i: usize, x: &[f32]| self.mats[i].chunks_exact(x.len()).map(|w| crate::cpu::ops::dot_f32(w, x)).collect::<Vec<f32>>();
            let norm = |x: &[f32], gain: &[f32]| {
                let mut y = vec![0.0; x.len()];
                crate::cpu::ops::rms_norm(x, gain, 1e-5, &mut y);
                y
            };
            let mut h = History::new((self.shape.format, self.shape.format), HEADS, 256, 4).unwrap();
            let (mut out, mut values, mut gates) = (vec![], vec![], vec![]);
            for (t, x) in x.chunks_exact(WIDTH).enumerate() {
                let low = norm(&mul(0, x), &self.rows[0]);
                let latent = mul(1, x);
                let (c, mut turned) = (norm(&latent[..512], &self.rows[1]), latent[512..].to_vec());
                rotate(&mut turned, [t; 3], 1e4, 10);
                let mut kv = vec![];
                for head in 0..HEADS {
                    let k = &self.mats[3][head * 512 * 192..][..512 * 192];
                    kv.extend((0..192).map(|j| (0..512).map(|i| k[i * 192 + j] * c[i]).sum::<f32>()));
                    let v = &self.mats[4][head * 256 * 512..][..256 * 512];
                    kv.extend(v.chunks_exact(512).map(|w| crate::cpu::ops::dot_f32(w, &c)));
                }
                h.append(&kv, &turned);
                let mut q = mul(2, &low);
                q.chunks_exact_mut(256).for_each(|q| rotate(&mut q[192..], [t; 3], 1e4, 10));
                let seen: Vec<usize> = match self.shape.index {
                    None => (t.saturating_sub(8)..=t).collect(),
                    Some(i) => {
                        let key = norm(&mul(7, x), &self.rows[3]);
                        values.push(mul(8, &key));
                        gates.push(mul(9, &key));
                        if t % 4 == 3 {
                            let mut k = norm(&pool(&values[t - 3..], &gates[t - 3..], &self.rows[4]), &self.rows[5]);
                            rotate(&mut k[64..], [t - 3; 3], 1e7, 10);
                            h.pooled.push(k);
                        }
                        let mut iq = mul(10, &low);
                        iq.chunks_exact_mut(128).for_each(|q| rotate(&mut q[64..], [t; 3], 1e7, 10));
                        if t < i.first() as usize { (0..=t).collect() } else { h.recall(&iq, &mul(11, x), 4, 16) }
                    }
                };
                let y = h.attention(&mut q, &self.rows[2], &seen, &mul(5, x));
                out.extend(mul(6, &y));
            }
            out
        }
    }
    pub fn close(a: &[f32], b: &[f32], limit: f32, what: &str) {
        assert_eq!(a.len(), b.len(), "{what}");
        if b.is_empty() {
            return;
        }
        let off = a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt() / b.iter().map(|b| b * b).sum::<f32>().sqrt();
        assert!(off < limit, "{what}: off by {off}");
    }
    pub fn inputs(rows: usize) -> Vec<f32> {
        let mut r = Random(99);
        (0..rows * WIDTH).map(|_| r.unit()).collect()
    }
    /// Two texts in passes of these lengths, the second one a pass behind, with a wrong turn on the way.
    pub fn read<C: Compute>(o: &C, a: &LatentAttention<C>, x: &[f32], steps: &[usize]) -> Vec<f32> {
        let new = || Sequence::of(o, &[Keeps::Latent(&a.shape)], 128, 4096).unwrap();
        let (mut one, mut two) = (new(), new());
        let (mut out, mut other, mut at, mut behind) = (vec![], vec![], 0, 0);
        let part = |from: usize, n: usize| &x[from * WIDTH..][..n * WIDTH];
        for (i, &n) in steps.iter().enumerate() {
            if at % 4 == 0 {
                let mark = one.mark(o).unwrap();
                let wrong = o.row(&inputs(3)).unwrap();
                one.advance(o, &[1; 3], |on, spans| a.forward(o, &wrong, 3, 0, on, spans)).unwrap();
                one.restore(o, &mark).unwrap();
            }
            let ids = vec![0; n];
            if i == 0 {
                let y = one.advance(o, &ids, |on, spans| a.forward(o, &o.row(part(0, n)).unwrap(), n, 0, on, spans)).unwrap();
                out.extend(o.host(&y).unwrap());
            } else {
                let late = steps[i - 1];
                let both = [part(at, n), part(behind, late)].concat();
                let spans = [Span { at: 0, rows: n as u32 }, Span { at: n as u32, rows: late as u32 }];
                // As `Decoder::read` does for several texts.
                let old = vec![0; late];
                let y = Sequence::together(o, &mut [(&mut one, &ids[..]), (&mut two, &old[..])], |on| a.forward(o, &o.row(&both).unwrap(), n + late, 0, on, &spans)).unwrap();
                let y = o.host(&y).unwrap();
                out.extend(&y[..n * WIDTH]);
                other.extend(&y[n * WIDTH..]);
                behind += late;
            }
            at += n;
        }
        close(&other, &out[..other.len()], 1e-2, "the second text");
        // Back to a mark whose rows the cache itself has long forgotten, and more than once.
        let (mut again, half) = (new(), at / 8 * 4);
        // Passes of other lengths round differently, and coarse formats make more of it.
        let limit = if matches!(a.shape.format, Format::Uniform(b) if b < 8) { 0.04 } else { 1e-2 };
        let go = |again: &mut Sequence<C>, from: usize, to: usize, by: usize| {
            for t in (from..to).step_by(by) {
                let n = by.min(to - t);
                let y = again.advance(o, &vec![0; n], |on, spans| a.forward(o, &o.row(part(t, n)).unwrap(), n, 0, on, spans)).unwrap();
                close(&o.host(&y).unwrap(), &out[t * WIDTH..][..n * WIDTH], limit, &format!("{n} rows from {t} on"));
            }
        };
        go(&mut again, 0, half, 7);
        let mark = again.mark(o).unwrap();
        for by in [1, 5] {
            go(&mut again, half, at, by);
            again.restore(o, &mark).unwrap();
        }
        // Saved elsewhere, and brought back at its end and at the mark.
        let mut mark = mark;
        go(&mut again, half, at - 1, 3);
        let (state, there) = (again.save(o).unwrap().unwrap(), mark.save(o).unwrap());
        for (tokens, mark) in [(at - 1, None), (half, Some(&there))] {
            let mut back = new();
            back.load(o, &state, tokens, mark).unwrap();
            go(&mut back, tokens, at, 2);
        }
        out
    }
    pub const STEPS: [&[usize]; 4] = [&[40], &[30, 1, 1, 13, 14, 2, 20, 9], &[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], &[5, 3, 11, 1, 1, 4, 7]];

    #[test]
    fn latents_say_what_keys_and_values_do() {
        for indexed in [false, true] {
            let w = Weights::new(indexed, Format::F32);
            let a = w.load(&Cpu);
            for steps in STEPS {
                let x = inputs(steps.iter().sum());
                // Products of Q8_0 round their input to 8 bits here.
                close(&read(&Cpu, &a, &x, steps), &w.plain(&x), 1.5e-2, &format!("indexed {indexed}, {steps:?}"));
            }
        }
    }

    #[test]
    fn sinkhorn_4x4_doubly_stochastic_with_outliers() {
        // Includes a +13.44 outlier in row 3 like DeepSeek-V4.1 layer 0.
        let logits = [
            0.21, -25.4, -5.1, 0.10,
            0.51, -0.44, -25.2, -21.6,
            -25.5, 0.19, -0.11, -22.0,
            -19.5, -21.7, -22.5, 13.44,
        ];
        let m = sinkhorn_4x4(&logits, 20, 1e-6);
        // No row collapses to zero despite the +13.44 outlier in row 3.
        for r in 0..4 {
            let row_sum: f32 = m[r * 4..r * 4 + 4].iter().sum();
            assert!((row_sum - 1.0).abs() < 0.1, "row {r} sum = {row_sum}");
        }
        for c in 0..4 {
            let col_sum: f32 = (0..4).map(|r| m[r * 4 + c]).sum();
            assert!((col_sum - 1.0).abs() < 1e-4, "col {c} sum = {col_sum}");
        }
        // Well-conditioned logits converge tightly in 20 iterations.
        let mild = [
            2.0, -1.0, -1.5, -0.5,
            -1.0, 2.0, -1.0, -1.5,
            -1.5, -1.0, 2.0, -1.0,
            -0.5, -1.5, -1.0, 2.0,
        ];
        let mm = sinkhorn_4x4(&mild, 20, 1e-6);
        for r in 0..4 {
            let row_sum: f32 = mm[r * 4..r * 4 + 4].iter().sum();
            assert!((row_sum - 1.0).abs() < 1e-4, "mild row {r} sum = {row_sum}");
        }
    }

    #[test]
    fn sinkhorn_mixing_one_matches_many() {
        let mut rng = Random(42);
        let w = 32;
        let fn_data: Vec<f32> = (0..4 * w * 24).map(|_| rng.unit() * 0.1).collect();
        let gain_data: Vec<f32> = (0..w).map(|_| 0.5 + rng.unit() * 0.2).collect();
        let base_v = [1.0, -1.0, -1.0, -1.0, -0.5, -0.5, -0.5, -0.5, 2.0, -2.0, -2.0, -2.0, -2.0, 2.0, -2.0, -2.0, -2.0, -2.0, 2.0, -2.0, -2.0, -2.0, -2.0, 2.0];
        let scale_v = [0.05, 0.02, 0.05];
        let mix = SinkhornMixing {
            fn_mat: Cpu.mat(Raw::of_floats(&fn_data, vec![(4 * w) as u64, 24])).unwrap(),
            base: Cpu.row(&base_v).unwrap(),
            scale: Cpu.row(&scale_v).unwrap(),
            gain: Cpu.row(&gain_data).unwrap(),
            eps: 1e-6,
            sinkhorn_iters: 20,
            sinkhorn_eps: 1e-6,
        };
        let ones_4d = Cpu.row(&vec![1.0; 4 * w]).unwrap();
        let x0: Vec<f32> = (0..w).map(|_| rng.unit()).collect();
        let x1: Vec<f32> = (0..w).map(|_| rng.unit()).collect();
        let y0: Vec<f32> = (0..w).map(|_| rng.unit()).collect();
        let y1: Vec<f32> = (0..w).map(|_| rng.unit()).collect();

        // Batched n=2
        let mut xb = Cpu.streams(&Cpu.row(&[x0.clone(), x1.clone()].concat()).unwrap(), 4).unwrap();
        let (hb, sb) = mix.prepare(&Cpu, &xb, w, &ones_4d).unwrap();
        SinkhornMixing::apply(&Cpu, &mut xb, &sb, &Cpu.row(&[y0.clone(), y1.clone()].concat()).unwrap()).unwrap();

        // Single-token n=1 for each row
        for (idx, (xi, yi)) in [(x0, y0), (x1, y1)].into_iter().enumerate() {
            let mut xs = Cpu.streams(&Cpu.row(&xi).unwrap(), 4).unwrap();
            let (hs, ss) = mix.prepare(&Cpu, &xs, w, &ones_4d).unwrap();
            SinkhornMixing::apply(&Cpu, &mut xs, &ss, &Cpu.row(&yi).unwrap()).unwrap();
            close(&hs, &hb[idx * w..(idx + 1) * w], 1e-5, &format!("h_in row {idx}"));
            let sb_rows = Cpu.stream_rows(&xb, w).unwrap();
            let ss_rows = Cpu.stream_rows(&xs, w).unwrap();
            close(&ss_rows, &sb_rows[idx * 4 * w..(idx + 1) * 4 * w], 1e-5, &format!("out row {idx}"));
        }
    }
}
