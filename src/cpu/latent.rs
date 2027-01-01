//! Attention over latents and mixed streams on the CPU, the reference for the GPU.
use super::{
    kv::{Format, Rows},
    ops::{dot_f32, rms_norm, sigmoid},
    sparse::{select_keys, turns},
};
use crate::{
    engine::{
        compute::Rope,
        latent::{LatentShape, Latents, Mixing},
        rows::{Places, Span},
        shelf::{self, Bytes, Kept},
        slide::{Room, Slide},
    },
    sys::parallel,
};
use std::io::{Error, Result};

/// Rows of latents that one job decodes.
const PART: usize = 256;

/// The latents of a text, and the keys of its index.
#[derive(Clone)]
pub struct Cache {
    shape: LatentShape,
    rows: Rows,
    /// `[group][value]`
    keys: Vec<f32>,
    /// Values and gates of the rows from token `base` on.
    parts: [Vec<f32>; 2],
    base: usize,
    /// From the oldest row on.
    tokens: usize,
    slide: Slide,
}
/// Turns pairs of neighbours by a position.
pub fn turn_near(x: &mut [f32], rope: Rope, place: [u32; 3]) {
    for (p, [c, s]) in x.chunks_exact_mut(2).zip(turns(rope, place)) {
        (p[0], p[1]) = (p[0] * c - p[1] * s, p[0] * s + p[1] * c);
    }
}
fn softmax(x: &mut [f32]) {
    let top = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    x.iter_mut().for_each(|v| *v = (*v - top).exp());
    let all: f32 = x.iter().sum();
    x.iter_mut().for_each(|v| *v /= all);
}

impl Cache {
    /// For a text of `tokens`.
    pub fn new(s: &LatentShape, tokens: u32) -> Result<Self> {
        if !s.fits() || !s.latent.is_multiple_of(s.turned) || matches!(s.format, Format::Turbo(_)) {
            return Err(Error::other("latents of an unsuitable shape or K/V format"));
        }
        Ok(Self { shape: *s, rows: Rows::new(s.format, s.turned as usize)?, keys: vec![], parts: [vec![], vec![]], base: 0, tokens: 0, slide: Slide::new(s.window, tokens) })
    }
    /// The text may have `tokens`.
    pub fn grow(&mut self, tokens: u32) {
        self.slide.grow(tokens);
    }
    /// What a mark needs of a cache that forgets.
    pub fn copy(&self) -> Option<Self> {
        let (rows, slide) = self.slide.copy(self.tokens as u32)?;
        let mut new = Self { slide, tokens: rows as usize, ..self.clone() };
        new.rows.skip((self.tokens - rows as usize) * (self.shape.width() / self.shape.turned) as usize);
        Some(new)
    }
    pub fn save(&self) -> Kept {
        let at = shelf::Rows { rows: self.tokens as u32, base: self.base as u32, gone: self.slide.gone() };
        let [a, b] = &self.parts;
        Kept { numbers: at.numbers(), parts: vec![self.rows.save(), shelf::bytes(&self.keys), shelf::bytes(a), shelf::bytes(b)] }
    }
    pub fn load(&mut self, p: &Kept, tokens: u32) -> Result<()> {
        let (at, [rows, keys, a, b]) = (shelf::Rows::until(p, tokens)?, &p.parts[..]) else { return Err(Error::other("not a saved cache of latents")) };
        self.rows.load(rows, (at.rows * (self.shape.width() / self.shape.turned)) as usize)?;
        (self.tokens, self.base) = (at.rows as usize, at.base as usize);
        self.slide.found(at.gone, at.rows);
        let Some(i) = self.shape.index else { return Ok(()) };
        let get = |b: &Bytes, rows: u32| Ok::<_, Error>(shelf::floats(&b.first((4 * rows * i.width) as usize)?));
        self.keys = get(keys, at.rows / i.ratio)?;
        self.parts = [get(a, at.rows - at.base)?, get(b, at.rows - at.base)?];
        Ok(())
    }
    /// Forgets the parts of keys that are complete.
    pub fn begin(&mut self) {
        self.slide.begin(self.tokens as u32);
        let Some(i) = self.shape.index else { return };
        let (r, w) = (i.ratio as usize, i.width as usize);
        let full = (self.tokens - self.base) / r * r;
        self.parts.iter_mut().for_each(|p| drop(p.drain(..full * w)));
        self.base += full;
    }
    pub fn truncate(&mut self, tokens: usize) -> Result<()> {
        let tokens = self.slide.cut(tokens as u32)? as usize;
        self.tokens = self.tokens.min(tokens);
        self.rows.truncate(tokens * (self.shape.width() / self.shape.turned) as usize);
        let Some(i) = self.shape.index else { return Ok(()) };
        let (r, w) = (i.ratio as usize, i.width as usize);
        self.keys.truncate(tokens / r * w);
        if tokens < self.base {
            assert!(tokens.is_multiple_of(r), "cannot cut inside an old index key");
            self.base = tokens;
        }
        self.parts.iter_mut().for_each(|p| p.truncate((tokens - self.base) * w));
        Ok(())
    }
    fn append(&mut self, x: &Latents<Vec<f32>>, span: Span, places: &Places) -> Result<()> {
        // Memory grows by itself here, so all that counts is what can go.
        match self.slide.room(self.tokens as u32, span.rows as u32, self.slide.limit)? {
            Room::Enough => {}
            Room::Shift { sink, drop } | Room::Move { sink, drop, .. } => {
                let per = (self.shape.width() / self.shape.turned) as usize;
                self.rows.skip_after(sink as usize * per, drop as usize * per);
                self.tokens -= drop as usize;
                self.slide.dropped(drop);
            }
        }
        let of = |x: &[f32], w: usize| x[span.at as usize * w..(span.at + span.rows) as usize * w].to_vec();
        self.rows.push(&of(&x.rows, self.shape.width() as usize));
        self.tokens += span.rows as usize;
        let Some(i) = self.shape.index else { return Ok(()) };
        let (r, w) = (i.ratio as usize, i.width as usize);
        let k = x.index.as_ref().ok_or_else(|| Error::other("an index without keys"))?;
        self.parts[0].extend(of(&k.values, w));
        self.parts[1].extend(of(&k.gates, w));
        for g in self.keys.len() / w..self.tokens / r {
            let from = (g * r - self.base) * w;
            let mut mean = vec![0.0; w];
            for (j, m) in mean.iter_mut().enumerate() {
                let mut share: Vec<f32> = (0..r).map(|t| self.parts[1][from + t * w + j] + k.pool.bias[t * w + j]).collect();
                softmax(&mut share);
                *m = share.iter().enumerate().map(|(t, s)| s * self.parts[0][from + t * w + j]).sum();
            }
            let mut key = vec![0.0; w];
            rms_norm(&mean, &k.pool.gain, k.pool.eps, &mut key);
            turn_near(&mut key[i.still as usize..], k.pool.rope, places.of((g * r) as u32));
            self.keys.extend(key);
        }
        Ok(())
    }
    /// The tokens that `token` reads.
    fn seen(&self, x: &Latents<Vec<f32>>, row: usize, token: usize) -> Vec<usize> {
        let all = || ((token + 1).saturating_sub(self.shape.window as usize)..=token).collect();
        let Some((i, k)) = self.shape.index.zip(x.index.as_ref()).filter(|(i, _)| token >= i.first() as usize) else { return all() };
        let (r, w, h) = (i.ratio as usize, i.width as usize, i.heads as usize);
        let (own, q) = (token / r, &k.q[row * h * w..][..h * w]);
        let best = select_keys(own, |i| &self.keys[i * w..][..w], q, Some(&k.weights[row * h..][..h]), i.top as usize);
        best.iter().flat_map(|&g| g as usize * r..(g as usize + 1) * r).chain(own * r..=token).collect()
    }
    /// `[row][head][latent]` of the rows `span`, which it stores.
    pub fn attend(&mut self, x: &Latents<Vec<f32>>, at: &[[u32; 3]], span: Span, places: &Places, out: &mut [f32]) -> Result<()> {
        self.append(x, span, places)?;
        let start = self.tokens - span.rows as usize;
        let s = self.shape;
        let (heads, head, latent, turned) = (s.heads as usize, s.head as usize, s.latent as usize, s.turned as usize);
        let (pieces, scale) = (s.width() as usize / turned, (s.head as f32).sqrt().recip());
        let this = &*self;
        parallel::chunks(&mut out[span.at as usize * heads * latent..][..span.rows as usize * heads * latent], heads * latent, |t, out| {
            let (row, seen) = (span.at as usize + t, this.seen(x, span.at as usize + t, start + t));
            let mut held = vec![0.0; seen.len() * s.width() as usize];
            // Tokens and heads each go to all threads, which a single row would not keep busy otherwise.
            parallel::chunks(&mut held, PART * s.width() as usize, |i, held| {
                let mut buffer = vec![0.0; turned];
                for (to, &token) in held.chunks_exact_mut(s.width() as usize).zip(&seen[i * PART..]) {
                    for (p, to) in to.chunks_exact_mut(turned).enumerate() {
                        to.copy_from_slice(this.rows.row(token * pieces + p, &mut buffer));
                    }
                }
            });
            parallel::chunks(out, latent, |h, out| {
                let mut q = x.q[(row * heads + h) * latent..][..latent].to_vec();
                let mut near = x.near[(row * heads + h) * head + head - turned..][..turned].to_vec();
                turn_near(&mut near, x.rope, at[row]);
                q.extend(near);
                let rows = held.chunks_exact(q.len());
                let mut scores: Vec<f32> = rows.clone().map(|r| dot_f32(&q, r) * scale).chain([x.sinks[h]]).collect();
                softmax(&mut scores);
                for (r, w) in rows.zip(scores) {
                    out.iter_mut().zip(r).for_each(|(o, v)| *o += w * v);
                }
            });
        });
        Ok(())
    }
}

/// `Compute::mixed_read` for streams `[stream][row][value]`.
pub fn mixed_read(x: &[f32], m: &Mixing<Vec<f32>>) -> (Vec<f32>, Option<Vec<f32>>) {
    const N: usize = 4;
    let (w, kinds) = (m.gain.len(), m.scales.len());
    let rows = x.len() / N / w;
    let done = parallel::map(rows, |row| {
        let all: Vec<f32> = (0..N).flat_map(|s| &x[(s * rows + row) * w..][..w]).copied().collect();
        let shrink = (dot_f32(&all, &all) / all.len() as f32 + m.eps).sqrt().recip();
        let factor = |f: usize| {
            let strength = sigmoid(dot_f32(&m.matrix[f * N * w..][..N * w], &all) * shrink * m.scales[f / N] + m.base[f]);
            strength * if f < N { 1.0 } else { m.magnitude } + m.floor
        };
        let factors: Vec<f32> = (0..N * kinds).map(factor).collect();
        let (mut sum, mut y) = (vec![0.0; w], vec![0.0; w]);
        for (x, f) in all.chunks_exact(w).zip(&factors) {
            sum.iter_mut().zip(x).for_each(|(s, x)| *s += f * x);
        }
        rms_norm(&sum, &m.gain, m.eps, &mut y);
        (y, factors[N..].to_vec())
    });
    let (y, factors): (Vec<_>, Vec<_>) = done.into_iter().unzip();
    (y.concat(), (kinds > 1).then(|| factors.concat()))
}
