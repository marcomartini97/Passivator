//! The operations of a pass on the CPU: the portable path, and the reference for the GPU.
use super::{
    latent,
    matrix::Matrix,
    ops::{dot_f32, rms_norm, sigmoid, silu},
    recurrent::{Delta, DeltaMemory, History, Taps, softplus},
    sparse::{self, Cache},
};
use crate::{
    basalt::MXFP8,
    engine::{
        compute::{Activation, Attention, AttentionShape, Compute, DeltaWeights, OutputGate, Raw, Rope, State, TAPS},
        latent::{LatentShape, Latents, Mixing},
        shelf::{self, Kept},
        rows::{Places, Span},
    },
    experts::routed::{Experts, activate},
    quant::exl3::{self, Exl3Slice, k2_from_type_id},
    sys::parallel,
};
use std::{
    io::{self, Result},
    ops::Range,
};

fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}

pub struct Cpu;

pub enum Mat {
    Exl3 { cols: usize, rows: usize, slice: Exl3Slice, data: Vec<u8> },
    Plain(Matrix),
    /// One for each head.
    Heads(Vec<Matrix>),
}
pub struct DeltaLayer {
    w: DeltaWeights,
    taps: Taps,
}
/// `n` streams, `[stream][row][value]`.
pub struct Streams {
    x: Vec<f32>,
    n: usize,
}
#[derive(Clone)]
pub struct Memory {
    history: History,
    state: DeltaMemory,
}

/// Each output row from its input row, in parallel.
fn each(x: &[f32], width: usize, out: usize, f: impl Fn(usize, &[f32], &mut [f32]) + Sync) -> Vec<f32> {
    let mut y = vec![0.0; x.len() / width * out];
    parallel::chunks(&mut y, out, |i, y| f(i, &x[i * width..][..width], y));
    y
}

impl Compute for Cpu {
    type Row = Vec<f32>;
    type Mat = Mat;
    type Gate = Vec<f32>;
    type Streams = Streams;
    type Delta = DeltaLayer;
    type Memory = Memory;
    type Cache = Cache;
    type Latents = latent::Cache;
    type Taps = Taps;
    type History = History;

    fn mat(&self, raw: Raw) -> Result<Mat> {
        let (cols, rows) = (raw.dims[0] as usize, raw.dims[1] as usize);
        if k2_from_type_id(raw.kind).is_some() {
            let slice = Exl3Slice::dense(cols, rows, raw.data.len(), [1, 1])?;
            return Ok(Mat::Exl3 { cols, rows, slice, data: raw.data });
        }
        let raw = if raw.kind == MXFP8 { Raw::of_floats(&raw.floats()?, raw.dims) } else { raw.native()? };
        Matrix::new(raw.kind, cols, rows, raw.data).map(Mat::Plain)
    }
    fn head_mat(&self, raw: Raw, heads: usize) -> Result<Mat> {
        let (cols, all) = (raw.dims[0] as usize, raw.dims[1] as usize);
        if raw.kind != 8 || heads == 0 || !all.is_multiple_of(heads) {
            return Err(bad("expected Q8_0 matrices of heads"));
        }
        let one = |h: usize| Matrix::new(raw.kind, cols, all / heads, raw.rows(h * all / heads, all / heads)?.data);
        (0..heads).map(one).collect::<Result<_>>().map(Mat::Heads)
    }
    fn mul_heads(&self, m: &Mat, x: &Vec<f32>, heads: usize, apart: usize) -> Result<Vec<f32>> {
        let Mat::Heads(all) = m else { return Err(bad("expected matrices of heads")) };
        if all.len() != heads || !x.len().is_multiple_of(heads * apart) || all[0].cols() > apart {
            return Err(bad("vectors do not fit their heads"));
        }
        let (rows, high) = (x.len() / heads / apart, all[0].rows());
        let mut out = vec![0.0; rows * heads * high];
        for (h, m) in all.iter().enumerate() {
            let own: Vec<f32> = (0..rows).flat_map(|r| &x[(r * heads + h) * apart..][..m.cols()]).copied().collect();
            for (r, y) in m.mul(&own).chunks_exact(high).enumerate() {
                out[(r * heads + h) * high..][..high].copy_from_slice(y);
            }
        }
        Ok(out)
    }
    fn size(&self, x: &Vec<f32>) -> usize {
        x.len()
    }
    fn row(&self, x: &[f32]) -> Result<Vec<f32>> {
        Ok(x.to_vec())
    }
    fn host(&self, x: &Vec<f32>) -> Result<Vec<f32>> {
        Ok(x.clone())
    }
    fn part(&self, x: &Vec<f32>, from: usize, n: usize) -> Result<Vec<f32>> {
        x.get(from..from + n).map(<[f32]>::to_vec).ok_or_else(|| bad("row out of range"))
    }
    fn put(&self, to: &mut Vec<f32>, at: usize, x: &Vec<f32>) -> Result<()> {
        to.get_mut(at..at + x.len()).ok_or_else(|| bad("values outside their row"))?.copy_from_slice(x);
        Ok(())
    }
    fn join(&self, parts: &[Vec<f32>]) -> Result<Vec<f32>> {
        Ok(parts.concat())
    }
    fn mul_transposed_q8(&self, m: &Mat, x: &Vec<f32>) -> Result<Vec<f32>> {
        let Mat::Plain(m) = m else { return Err(bad("expected a plain matrix")) };
        m.mul_transposed_blocks(x)
    }
    fn mul(&self, m: &Mat, x: &Vec<f32>) -> Result<Vec<f32>> {
        let (cols, rows) = match m {
            Mat::Exl3 { cols, rows, .. } => (*cols, *rows),
            Mat::Plain(m) => (m.cols(), m.rows()),
            Mat::Heads(_) => return Err(bad("matrices of heads need `mul_heads`")),
        };
        if !x.len().is_multiple_of(cols) {
            return Err(bad("matrix input has the wrong width"));
        }
        Ok(match m {
            Mat::Heads(_) => unreachable!("refused above"),
            Mat::Plain(m) => m.mul(x),
            Mat::Exl3 { slice, data, .. } => {
                let n = x.len() / cols;
                let mut y = vec![0.0; n * rows];
                exl3::matmul(*slice, data, cols, rows, x, n, &mut y, 1.0);
                y
            }
        })
    }
    fn mul_capped(&self, m: &Mat, x: &Vec<f32>, cap: f32) -> Result<Vec<f32>> {
        let mut y = self.mul(m, x)?;
        parallel::chunks(&mut y, 4096, |_, y| activate(y, cap));
        Ok(y)
    }
    fn rms_norm(&self, x: &Vec<f32>, gain: &Vec<f32>, eps: f32) -> Result<Vec<f32>> {
        Ok(each(x, gain.len(), gain.len(), |_, x, y| rms_norm(x, gain, eps, y)))
    }
    fn layer_norm(&self, x: &Vec<f32>, gain: &Vec<f32>, bias: &Vec<f32>, eps: f32) -> Result<Vec<f32>> {
        let width = gain.len();
        Ok(each(x, width, width, |_, row, y| {
            let mean = row.iter().sum::<f32>() / width as f32;
            for (y, x) in y.iter_mut().zip(row) {
                *y = x - mean;
            }
            let variance = dot_f32(y, y) / width as f32;
            let shrink = (variance + eps).sqrt().recip();
            for ((y, gain), bias) in y.iter_mut().zip(gain).zip(bias) {
                *y = *y * shrink * gain + bias;
            }
        }))
    }
    fn add(&self, a: &Vec<f32>, b: &Vec<f32>) -> Result<Vec<f32>> {
        Ok(pairs(a, b, |a, b| a + b))
    }

    fn swiglu(&self, gate: &Vec<f32>, up: &Vec<f32>) -> Result<Vec<f32>> {
        Ok(pairs(gate, up, |gate, up| silu(gate) * up))
    }

    fn gate(&self, factors: &[f32]) -> Result<Vec<f32>> {
        Ok(factors.to_vec())
    }
    fn streams(&self, x: &Vec<f32>, n: usize) -> Result<Streams> {
        Ok(Streams { x: x.repeat(n), n })
    }
    fn read(&self, s: &Streams, g: &Vec<f32>) -> Result<Vec<f32>> {
        let mut out = vec![0.0; s.x.len() / s.n];
        for (s, g) in s.x.chunks_exact(out.len()).zip(g) {
            for (o, s) in out.iter_mut().zip(s) {
                *o += g * s;
            }
        }
        Ok(out)
    }
    fn write(&self, s: &mut Streams, g: &Vec<f32>, update: &Vec<f32>) -> Result<()> {
        let (gain, keep) = g.split_at(g.len() / 2);
        for ((s, gain), keep) in s.x.chunks_exact_mut(update.len()).zip(gain).zip(keep) {
            for (s, u) in s.iter_mut().zip(update) {
                *s = keep * *s + gain * u;
            }
        }
        Ok(())
    }
    fn norm_streams(&self, s: &Streams, gain: &Vec<f32>, eps: f32) -> Result<Vec<f32>> {
        let width = gain.len() / s.n;
        let mut out = vec![0.0; s.x.len()];
        parallel::chunks(&mut out, width, |i, o| {
            let (row, stream) = (i / s.n, i % s.n);
            rms_norm(s.row(stream, row, width), &gain[stream * width..][..width], eps, o);
        });
        Ok(out)
    }
    fn stream_rows(&self, s: &Streams, width: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0; s.x.len()];
        parallel::chunks(&mut out, width, |i, o| o.copy_from_slice(s.row(i % s.n, i / s.n, width)));
        Ok(out)
    }
    fn from_rows(&self, x: &Vec<f32>, n: usize, width: usize) -> Result<Streams> {
        let mut out = Streams { x: vec![0.0; x.len()], n };
        self.write_all(&mut out, x, width)?;
        Ok(out)
    }
    fn gated_mean(&self, x: &Vec<f32>, gates: &Vec<f32>, n: usize, width: usize) -> Result<Vec<f32>> {
        if gates.len() != x.len() {
            return Err(bad("gates do not fit the streams"));
        }
        let mut out = vec![0.0; x.len() / n];
        parallel::chunks(&mut out, width, |row, o| {
            let at = row * n * width..(row + 1) * n * width;
            for (x, g) in x[at.clone()].chunks_exact(width).zip(gates[at].chunks_exact(width)) {
                o.iter_mut().zip(x.iter().zip(g)).for_each(|(o, (x, g))| *o += sigmoid(*g) * x);
            }
            o.iter_mut().for_each(|o| *o /= n as f32);
        });
        Ok(out)
    }
    fn write_each(&self, s: &mut Streams, strengths: &Vec<f32>, how: Activation, update: &Vec<f32>) -> Result<()> {
        let (n, rows, strengths) = (s.n, strengths.len() / s.n, self.activate(strengths, how)?);
        if s.x.len() != n * update.len() {
            return Err(bad("update does not fit the streams"));
        }
        let width = update.len() / rows;
        parallel::chunks(&mut s.x, width, |i, x| {
            let (stream, row) = (i / rows, i % rows);
            let g = strengths[row * n + stream];
            x.iter_mut().zip(&update[row * width..]).for_each(|(x, u)| *x += g * u);
        });
        Ok(())
    }
    fn mixed_read(&self, s: &mut Streams, m: &Mixing<Vec<f32>>) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let (w, kinds) = (m.gain.len(), m.scales.len());
        if s.n != 4 || kinds == 0 || w == 0 || !s.x.len().is_multiple_of(4 * w) || m.base.len() != 4 * kinds || m.matrix.len() != 16 * kinds * w {
            return Err(bad("streams do not fit their mixing"));
        }
        Ok(latent::mixed_read(&s.x, m))
    }
    fn write_plain(&self, s: &mut Streams, strengths: &Vec<f32>, update: &Vec<f32>) -> Result<()> {
        let (n, rows) = (s.n, strengths.len() / s.n);
        if rows == 0 || s.x.len() != n * update.len() {
            return Err(bad("update does not fit the streams"));
        }
        let width = update.len() / rows;
        parallel::chunks(&mut s.x, width, |i, x| {
            let (stream, row) = (i / rows, i % rows);
            let g = strengths[row * n + stream];
            x.iter_mut().zip(&update[row * width..]).for_each(|(x, u)| *x += g * u);
        });
        Ok(())
    }
    fn write_all(&self, s: &mut Streams, update: &Vec<f32>, width: usize) -> Result<()> {
        let (n, rows) = (s.n, update.len() / s.n / width);
        if s.x.len() != update.len() {
            return Err(bad("update does not fit the streams"));
        }
        parallel::chunks(&mut s.x, width, |i, x| {
            let (stream, row) = (i / rows, i % rows);
            x.iter_mut().zip(&update[(row * n + stream) * width..]).for_each(|(x, u)| *x += u);
        });
        Ok(())
    }
    fn sinkhorn_prepare(
        &self,
        s: &Streams,
        raw: &Vec<f32>,
        base: &Vec<f32>,
        scale: &Vec<f32>,
        gain: &Vec<f32>,
        iters: usize,
        eps: f32,
        sinkhorn_eps: f32,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let w = gain.len();
        if s.n != 4 || w == 0 || !s.x.len().is_multiple_of(4 * w) || base.len() != 24 || scale.len() != 3 {
            return Err(bad("streams do not fit Sinkhorn mixing"));
        }
        let rows = s.x.len() / (4 * w);
        if raw.len() != rows * 24 {
            return Err(bad("Sinkhorn logits do not fit rows"));
        }
        let mut h_in = vec![0.0f32; rows * w];
        let mut factors = vec![0.0f32; rows * 24];
        let done: Vec<(Vec<f32>, [f32; 24])> = parallel::map(rows, |row| {
            let r = &raw[row * 24..][..24];
            let mut f = [0.0f32; 24];
            for k in 0..4 {
                f[k] = sigmoid(r[k] * scale[0] + base[k]);
                f[4 + k] = 2.0 * sigmoid(r[4 + k] * scale[1] + base[4 + k]);
            }
            let mut logits = [0.0f32; 16];
            for k in 0..16 {
                logits[k] = r[8 + k] * scale[2] + base[8 + k];
            }
            let h_res = crate::engine::latent::sinkhorn_4x4(&logits, iters, sinkhorn_eps);
            f[8..24].copy_from_slice(&h_res);
            let mut sum = vec![0.0f32; w];
            for st in 0..4 {
                let g = f[st];
                for (o, &v) in sum.iter_mut().zip(s.row(st, row, w)) {
                    *o += g * v;
                }
            }
            let mut y = vec![0.0f32; w];
            super::ops::rms_norm(&sum, gain, eps, &mut y);
            (y, f)
        });
        for (row, (y, f)) in done.into_iter().enumerate() {
            h_in[row * w..][..w].copy_from_slice(&y);
            factors[row * 24..][..24].copy_from_slice(&f);
        }
        Ok((h_in, factors))
    }
    fn sinkhorn_apply(&self, s: &mut Streams, factors: &Vec<f32>, y: &Vec<f32>) -> Result<()> {
        if s.n != 4 || s.x.len() != 4 * y.len() || !factors.len().is_multiple_of(24) {
            return Err(bad("update does not fit Sinkhorn streams"));
        }
        let rows = factors.len() / 24;
        if rows == 0 || !y.len().is_multiple_of(rows) {
            return Err(bad("update does not fit Sinkhorn rows"));
        }
        let w = y.len() / rows;
        let old = s.x.clone();
        parallel::chunks(&mut s.x, w, |idx, out| {
            let (out_s, row) = (idx / rows, idx % rows);
            let f = &factors[row * 24..][..24];
            let post = f[4 + out_s];
            let h_row = &f[8 + out_s * 4..][..4];
            let y_row = &y[row * w..][..w];
            let s0 = &old[row * w..][..w];
            let s1 = &old[(rows + row) * w..][..w];
            let s2 = &old[(2 * rows + row) * w..][..w];
            let s3 = &old[(3 * rows + row) * w..][..w];
            for i in 0..w {
                out[i] = h_row[0] * s0[i] + h_row[1] * s1[i] + h_row[2] * s2[i] + h_row[3] * s3[i] + post * y_row[i];
            }
        });
        Ok(())
    }
    fn matched(&self, q: &Vec<f32>, k: &Vec<f32>, value: &Vec<f32>, n: usize, width: usize) -> Result<Vec<f32>> {
        if q.len() != k.len() || q.len() != n * value.len() {
            return Err(bad("queries, keys and values do not fit each other"));
        }
        Ok(each(q, width, width, |i, q, y| {
            let d = dot_f32(q, &k[i * width..][..width]) / (width as f32).sqrt();
            let g = sigmoid(d.abs().max(1e-6).sqrt().copysign(d));
            y.iter_mut().zip(&value[i / n * width..]).for_each(|(y, v)| *y = g * v);
        }))
    }

    fn times(&self, a: &Vec<f32>, b: &Vec<f32>) -> Result<Vec<f32>> {
        if a.len() != b.len() {
            return Err(bad("factors of different sizes"));
        }
        Ok(pairs(a, b, |a, b| a * b))
    }
    fn activate(&self, x: &Vec<f32>, a: Activation) -> Result<Vec<f32>> {
        let f = |x: f32| a.scale * if a.sigmoid { sigmoid(x * a.share) } else { silu(x * a.share) };
        Ok(values(x.len(), |i| f(x[i])))
    }
    fn gated(&self, x: &Vec<f32>, gate: &Vec<f32>, rows: usize) -> Result<Vec<f32>> {
        let each = x.len() / gate.len().max(1);
        if !gate.len().is_multiple_of(rows) || gate.len() * each != x.len() {
            return Err(bad("gate does not fit"));
        }
        let factors = values(gate.len(), |i| sigmoid(gate[i]));
        Ok(values(x.len(), |i| x[i] * factors[i / each]))
    }
    fn rotate(&self, x: &Vec<f32>, width: usize, rope: Rope, at: &[[u32; 3]]) -> Result<Vec<f32>> {
        let (per, mut y) = (x.len() / at.len(), x.clone());
        parallel::chunks(&mut y, per, |i, row| row.chunks_exact_mut(width).for_each(|v| sparse::rotate(v, rope, at[i])));
        Ok(y)
    }

    fn norm_turn(&self, x: &Vec<f32>, gain: Option<(&Vec<f32>, f32)>, width: usize, still: usize, rope: Rope, at: &[[u32; 3]]) -> Result<Vec<f32>> {
        let mut y = x.clone();
        let each = x.len() / at.len() / width;
        for (i, (y, x)) in y.chunks_exact_mut(width).zip(x.chunks_exact(width)).enumerate() {
            if let Some((gain, eps)) = gain {
                rms_norm(&x[..still], gain, eps, &mut y[..still]);
            }
            latent::turn_near(&mut y[still..], rope, at[i / each]);
        }
        Ok(y)
    }
    fn latents(&self, s: &LatentShape, tokens: u32) -> Result<latent::Cache> {
        latent::Cache::new(s, tokens)
    }
    fn grow_latents(&self, c: &mut latent::Cache, tokens: u32) -> Result<()> {
        c.grow(tokens);
        Ok(())
    }
    fn copy_latents(&self, c: &latent::Cache) -> Result<Option<latent::Cache>> {
        Ok(c.copy())
    }
    fn copy_cache(&self, c: &Cache) -> Result<Option<Cache>> {
        Ok(c.copy())
    }
    fn grow(&self, c: &mut Cache, tokens: u32) -> Result<()> {
        c.grow(tokens);
        Ok(())
    }
    fn attend_latents(&self, s: &LatentShape, x: Latents<Vec<f32>>, at: &[[u32; 3]], on: &mut [(Span, Places, &mut latent::Cache)]) -> Result<Vec<f32>> {
        let mut out = vec![0.0; at.len() * (s.heads * s.latent) as usize];
        for (span, places, c) in on.iter_mut() {
            c.attend(&x, at, *span, places, &mut out)?;
        }
        Ok(out)
    }

    fn taps(&self, w: &[f32], count: usize, apart: usize, silu: bool) -> Result<Taps> {
        Ok(Taps::new(w, count, apart, silu))
    }
    fn history(&self, w: &Taps) -> Result<History> {
        Ok(w.history())
    }
    fn convolve(&self, w: &Taps, x: &Vec<f32>, on: &mut [(Span, &mut History)]) -> Result<Vec<f32>> {
        let rows: usize = on.iter().map(|(s, _)| s.rows as usize).sum();
        let (per, mut y) = (x.len() / rows, vec![0.0; x.len()]);
        for (span, h) in on {
            let at = span.at as usize * per..(span.at + span.rows) as usize * per;
            y[at.clone()].copy_from_slice(&h.convolve(w, &x[at]));
        }
        Ok(y)
    }

    fn delta(&self, w: DeltaWeights) -> Result<DeltaLayer> {
        Ok(DeltaLayer { taps: Taps::new(&w.taps, TAPS, 1, true), w })
    }
    fn memory(&self, l: &DeltaLayer) -> Result<Memory> {
        Ok(Memory { history: l.taps.history(), state: DeltaMemory::new(l.w.shape) })
    }
    fn delta_product(&self, l: &DeltaLayer, x: [Vec<f32>; 5], n: u32, on: &mut [(Span, &mut Memory)]) -> Result<Vec<f32>> {
        let ([q, k, v, gate, ab], w, n) = (&x, &l.w, n as usize);
        let (heads, dk, dv, steps) = (w.shape.heads as usize, w.shape.keys as usize, w.shape.values as usize, w.shape.steps as usize);
        // The part of these rows, and a run of columns of each.
        let rows = |x: &[f32], r: &Range<usize>| x[r.start * x.len() / n..r.end * x.len() / n].to_vec();
        let mut out = vec![0.0; gate.len()];
        for (span, m) in on.iter_mut() {
            let r = span.at as usize..(span.at + span.rows) as usize;
            let widths = [q.len() / n, k.len() / n, v.len() / n];
            let total: usize = widths.iter().sum();
            let mut joined = Vec::with_capacity(r.len() * total);
            for t in r.clone() {
                [q, k, v].iter().zip(widths).for_each(|(x, w)| joined.extend_from_slice(&x[t * w..][..w]));
            }
            let mixed = m.history.convolve(&l.taps, &joined);
            let pick = |from: usize, w: usize| -> Vec<f32> { mixed.chunks_exact(total).flat_map(|r| &r[from..from + w]).copied().collect() };
            let (mut q, mut k, v) = (pick(0, widths[0]), pick(widths[0], widths[1]), pick(widths[0] + widths[1], widths[2]));
            q.chunks_exact_mut(dk).for_each(|q| unit(q, (dk as f32).sqrt().recip()));
            k.chunks_exact_mut(dk).for_each(|k| unit(k, 1.0));
            let ab = rows(ab, &r);
            let (mut keep, mut beta) = (vec![], vec![]);
            for ab in ab.chunks_exact(heads * (1 + steps)) {
                keep.extend((0..heads).map(|h| (-w.decay[h] * softplus(ab[h] + w.decay[heads + h])).exp()));
                beta.extend(ab[heads..].iter().map(|&b| sigmoid(b)));
            }
            let y = m.state.pass(&Delta { q: &q, k: &k, v: &v, keep: &keep, beta: &beta });
            let z = rows(gate, &r);
            parallel::chunks(&mut out[r.start * heads * dv..r.end * heads * dv], dv, |i, o| {
                let (mut y, z, norm) = (y[i * dv..][..dv].to_vec(), &z[i * dv..][..dv], &w.norm[i % heads * dv..][..dv]);
                if w.gate == OutputGate::Silu {
                    y.iter_mut().zip(z).for_each(|(y, z)| *y *= silu(*z));
                }
                rms_norm(&y, norm, w.eps, o);
                if w.gate == OutputGate::Sigmoid {
                    o.iter_mut().zip(z).for_each(|(o, z)| *o *= sigmoid(*z));
                }
            });
        }
        Ok(out)
    }

    fn begin(&self, m: State<Self>, undoable: bool) -> Result<()> {
        match m {
            State::Delta(m) => {
                m.history.begin();
                m.state.begin(undoable);
            }
            State::Attention(c) => c.begin(),
            State::Latent(c) => c.begin(),
            State::History(h) => h.begin(),
        }
        Ok(())
    }
    fn undo(&self, m: State<Self>, tokens: usize, keep: usize) -> Result<()> {
        match m {
            State::Delta(m) => {
                m.history.undo(keep);
                m.state.undo(keep);
            }
            State::Attention(c) => c.truncate(tokens)?,
            State::Latent(c) => c.truncate(tokens)?,
            State::History(h) => h.undo(keep),
        }
        Ok(())
    }
    fn copy_memory(&self, m: &Memory) -> Result<Memory> {
        Ok(m.clone())
    }
    fn copy_history(&self, m: &History) -> Result<History> {
        Ok(m.clone())
    }
    fn save(&self, m: State<Self>) -> Result<Kept> {
        let floats = |x: &[&[f32]]| Kept { numbers: vec![], parts: x.iter().map(|x| shelf::bytes(x)).collect() };
        Ok(match m {
            State::Delta(m) => floats(&[m.history.state(), m.state.state()]),
            State::Attention(c) => c.save(),
            State::Latent(c) => c.save(),
            State::History(h) => floats(&[h.state()]),
        })
    }
    fn load(&self, m: State<Self>, p: &Kept, tokens: u32) -> Result<()> {
        let get = |i: usize, n: usize| match p.parts.get(i) {
            Some(b) if b.len() == 4 * n => Ok(shelf::floats(&b.first(4 * n)?)),
            _ => Err(bad("a saved state of another layer")),
        };
        match m {
            State::Delta(m) => {
                m.history.set(get(0, m.history.state().len())?);
                m.state.set(get(1, m.state.state().len())?);
            }
            State::Attention(c) => c.load(p, tokens)?,
            State::Latent(c) => c.load(p, tokens)?,
            State::History(h) => h.set(get(0, h.state().len())?),
        }
        Ok(())
    }
    fn hold(&self, c: &mut Cache, on: bool) {
        c.hold(on);
    }

    fn cache(&self, s: &AttentionShape, tokens: u32) -> Result<Cache> {
        Cache::new(s, tokens)
    }
    fn attend(&self, s: &AttentionShape, x: Attention<Vec<f32>>, on: &mut [(Span, u32, Places, &mut Cache)]) -> Result<Vec<f32>> {
        let (per, mut out) = ((s.heads * s.head) as usize, vec![0.0; x.q.len()]);
        for (span, _, places, c) in on.iter_mut() {
            let at = span.at as usize * per..(span.at + span.rows) as usize * per;
            c.attend(s, &x, *span, places, &mut out[at])?;
        }
        Ok(out)
    }

    fn experts(&self, all: &mut Experts, layer: usize, bias: &[f32], scores: &Vec<f32>, latent: &Vec<f32>, during: &mut dyn FnMut() -> Result<()>) -> Result<Vec<f32>> {
        during()?;
        let picks = all.route(layer, bias, scores);
        let jobs: Vec<_> = picks.iter().map(|(&e, rows)| (e, rows.as_slice())).collect();
        Ok(all.run(layer, &jobs, latent)?.0)
    }
}

impl Streams {
    fn row(&self, stream: usize, row: usize, width: usize) -> &[f32] {
        &self.x[stream * (self.x.len() / self.n) + row * width..][..width]
    }
}

/// The values `f(i)`, on all threads where there are many.
fn values(n: usize, f: impl Fn(usize) -> f32 + Sync) -> Vec<f32> {
    const PART: usize = 4096;
    let mut out = vec![0.0; n];
    parallel::chunks(&mut out, PART, |i, out| out.iter_mut().enumerate().for_each(|(j, o)| *o = f(i * PART + j)));
    out
}
fn pairs(a: &[f32], b: &[f32], f: impl Fn(f32, f32) -> f32 + Sync) -> Vec<f32> {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    values(n, |i| f(a[i], b[i]))
}

/// Gives `x` the length `to`.
fn unit(x: &mut [f32], to: f32) {
    let s = (dot_f32(x, x) + 1e-24).sqrt().recip() * to;
    x.iter_mut().for_each(|v| *v *= s);
}
