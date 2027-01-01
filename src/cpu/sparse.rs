//! The K/V cache of an attention layer on the CPU, with the pooled keys of its sparse index, and attention over it.
use super::{
    kv::Rows,
    ops::{dot_f32, rms_norm, softmax_in_place},
};
use crate::{
    engine::{
        compute::{Attention, AttentionShape, Index, Rope},
        rows::{Places, Span},
        shelf::{self, Kept},
        slide::{Room, Slide},
    },
    sys::parallel,
};
use std::{borrow::Cow, io::Result};

/// Rows of keys that one job scores or sums.
const PART: usize = 256;
/// Index keys that one job scores.
const KEYS: usize = 4096;

#[derive(Clone)]
pub struct Cache {
    keys: Rows,
    values: Rows,
    /// One key for `ratio` tokens, and the parts of keys since token `base`.
    index: Vec<f32>,
    parts: Vec<f32>,
    base: usize,
    ratio: usize,
    width: usize,
    kv_heads: usize,
    /// The choice to use again, once there is one.
    held: Option<Option<Choice>>,
    slide: Slide,
}

/// Rows that tokens read: some chosen ones, and all from `rest` up to the token itself. Without a choice by the index
/// that is every row, and nothing is listed.
#[derive(Clone, Default, PartialEq)]
struct Choice {
    listed: Vec<u32>,
    rest: u32,
}
impl Choice {
    /// The rows of the keys `keys` that stand for `ratio` tokens each, and those after the last complete key.
    fn of_keys(keys: &[u32], ratio: u32, end: u32) -> Self {
        Self {
            listed: keys.iter().flat_map(|k| k * ratio..(k + 1) * ratio).collect(),
            rest: end - end % ratio,
        }
    }
    /// Rows that the token before `end` reads.
    fn len(&self, end: u32) -> usize {
        self.listed.len() + (end - self.rest) as usize
    }
    fn row(&self, i: usize) -> usize {
        match self.listed.get(i) {
            Some(&row) => row as usize,
            None => self.rest as usize + i - self.listed.len(),
        }
    }
}

/// Cosine and sine of each pair's angle.
pub fn turns(rope: Rope, place: [u32; 3]) -> impl Iterator<Item = [f32; 2]> {
    (0..rope.dims / 2).map(move |i| {
        if i >= rope.pairs {
            return [1.0, 0.0];
        }
        let angle = f64::from(place[rope.part(i)]) * f64::from(rope.base).powf(-2.0 * f64::from(i) / f64::from(rope.dims));
        [angle.cos() as f32, angle.sin() as f32]
    })
}
/// Turns the pairs `(i, i + dims / 2)` of a vector by its position.
pub fn rotate(x: &mut [f32], rope: Rope, place: [u32; 3]) {
    let (a, b) = x[..rope.dims as usize].split_at_mut(rope.dims as usize / 2);
    for ((a, b), [c, s]) in a.iter_mut().zip(b).zip(turns(rope, place)) {
        (*a, *b) = (*a * c - *b * s, *a * s + *b * c);
    }
}

impl Cache {
    /// For a text of `tokens`.
    pub fn new(s: &AttentionShape, tokens: u32) -> Result<Self> {
        if !s.fits() {
            return Err(std::io::Error::other("invalid attention shape"));
        }
        let width = s.head as usize;
        Ok(Self {
            keys: Rows::new(s.formats.0, width)?,
            values: Rows::new(s.formats.1, width)?,
            index: vec![],
            parts: vec![],
            base: 0,
            ratio: s.index_ratio as usize,
            width: s.index_width as usize,
            kv_heads: s.kv_heads as usize,
            held: None,
            slide: Slide::with_sink(s.window, s.sink, tokens),
        })
    }
    /// The text may have `tokens`.
    pub fn grow(&mut self, tokens: u32) {
        self.slide.grow(tokens);
    }
    /// Tokens from the oldest row on.
    fn tokens(&self) -> usize {
        self.keys.len() / self.kv_heads
    }
    fn skip(&mut self, sink: usize, tokens: usize) {
        self.keys.skip_after(sink * self.kv_heads, tokens * self.kv_heads);
        self.values.skip_after(sink * self.kv_heads, tokens * self.kv_heads);
    }
    /// What a mark needs of a cache that forgets.
    pub fn copy(&self) -> Option<Self> {
        let (rows, slide) = self.slide.copy(self.tokens() as u32)?;
        let mut new = Self { slide, ..self.clone() };
        new.skip(self.slide.sink() as usize, self.tokens() - rows as usize);
        Some(new)
    }
    pub fn save(&self) -> Kept {
        let at = shelf::Rows { rows: self.tokens() as u32, base: self.base as u32, gone: self.slide.gone() };
        Kept { numbers: at.numbers(), parts: vec![self.keys.save(), self.values.save(), shelf::bytes(&self.index), shelf::bytes(&self.parts)] }
    }
    pub fn load(&mut self, p: &Kept, tokens: u32) -> Result<()> {
        let (at, [keys, values, index, parts]) = (shelf::Rows::until(p, tokens)?, &p.parts[..]) else { return Err(std::io::Error::other("not a saved K/V cache")) };
        let rows = at.rows as usize;
        self.keys.load(keys, rows * self.kv_heads)?;
        self.values.load(values, rows * self.kv_heads)?;
        self.index = shelf::floats(&index.first(4 * (rows / self.ratio * self.width))?);
        self.base = at.base as usize;
        self.parts = shelf::floats(&parts.first(if self.width == 0 { 0 } else { 4 * (rows - self.base) * self.width })?);
        self.slide.found(at.gone, at.rows);
        Ok(())
    }
    /// Forgets the parts of keys that are complete.
    pub fn begin(&mut self) {
        self.slide.begin(self.tokens() as u32);
        if self.width == 0 {
            return;
        }
        let full = self.parts.len() / self.width / self.ratio * self.ratio;
        self.parts.drain(..full * self.width);
        self.base += full;
    }
    /// Keeps the first `tokens`.
    pub fn truncate(&mut self, tokens: usize) -> std::io::Result<()> {
        let tokens = self.slide.cut(tokens as u32)? as usize;
        self.keys.truncate(tokens * self.kv_heads);
        self.values.truncate(tokens * self.kv_heads);
        self.index.truncate(tokens / self.ratio * self.width);
        if tokens < self.base {
            // The parts are gone, so a key has to end here.
            assert!(tokens.is_multiple_of(self.ratio), "cannot cut inside an old index key");
            self.base = tokens;
        }
        self.parts.truncate((tokens - self.base) * self.width);
        if self.held.is_some() {
            self.held = Some(None);
        }
        Ok(())
    }
    pub fn hold(&mut self, on: bool) {
        self.held = (on && self.width > 0).then_some(None);
    }
    /// Bytes of keys and values.
    pub fn size(&self) -> usize {
        self.keys.size() + self.values.size()
    }

    fn append(&mut self, x: &Attention<Vec<f32>>, at: usize, rows: usize, kv: usize, places: &Places) -> std::io::Result<()> {
        // Memory grows by itself here, so all that counts is what can go.
        match self.slide.room(self.tokens() as u32, rows as u32, self.slide.limit)? {
            Room::Enough => {}
            Room::Shift { sink, drop } | Room::Move { sink, drop, .. } => {
                self.skip(sink as usize, drop as usize);
                self.slide.dropped(drop);
            }
        }
        self.keys.push(&x.k[at * kv..(at + rows) * kv]);
        self.values.push(&x.v[at * kv..(at + rows) * kv]);
        let Some(Index { k, pool, .. }) = &x.index else {
            assert_eq!(self.width, 0, "an index without keys");
            return Ok(());
        };
        self.parts.extend_from_slice(&k[at * self.width..(at + rows) * self.width]);
        let Some(pool) = pool else {
            assert_eq!(self.ratio, 1, "pooled index keys need a norm");
            self.index.extend_from_slice(&k[at * self.width..(at + rows) * self.width]);
            return Ok(());
        };
        let group = self.ratio * self.width;
        let have = self.index.len() / self.width - self.base / self.ratio;
        for (i, g) in self.parts.chunks_exact(group).enumerate().skip(have) {
            let mut mean = vec![0.0; self.width];
            for row in g.chunks_exact(self.width) {
                mean.iter_mut().zip(row).for_each(|(m, r)| *m += r);
            }
            mean.iter_mut().for_each(|m| *m /= self.ratio as f32);
            let mut key = vec![0.0; self.width];
            rms_norm(&mean, &pool.gain, pool.eps, &mut key);
            rotate(&mut key, pool.rope, places.of((self.base + i * self.ratio) as u32));
            self.index.extend(key);
        }
        Ok(())
    }

    /// Attention of the rows `span`, which it adds to the cache. `out` gets a row a token.
    pub fn attend(&mut self, s: &AttentionShape, x: &Attention<Vec<f32>>, span: Span, places: &Places, out: &mut [f32]) -> std::io::Result<()> {
        let (at, rows, w) = (span.at as usize, span.rows as usize, s.head as usize);
        let (heads, kv_heads) = (s.heads as usize, s.kv_heads as usize);
        self.append(x, at, rows, kv_heads * w, places)?;
        let start = self.tokens() - rows;
        let held = self.held.as_ref().and_then(|h| h.as_ref());
        let choose = |t: usize| {
            let end = start + t + 1;
            let count = end / self.ratio;
            let Some(index) = x.index.as_ref().filter(|_| count > s.index_top as usize) else {
                return Choice { listed: vec![], rest: s.first(end as u32) };
            };
            let heads = s.index_heads as usize;
            let row = (at + t) * heads;
            let q = &index.q[row * self.width..(row + heads) * self.width];
            let weights = index.w.as_ref().map(|v| &v[row..row + heads]);
            let selected = select_keys(count, |i| &self.index[i * self.width..][..self.width], q, weights, s.index_top as usize);
            Choice::of_keys(&selected, self.ratio as u32, end as u32)
        };
        parallel::chunks(out, heads * w, |t, out| {
            let choice = held.map_or_else(|| Cow::Owned(choose(t)), Cow::Borrowed);
            self.one(&choice, start + t + 1, &x.q[(at + t) * heads * w..][..heads * w], w, kv_heads, out);
        });
        if self.held == Some(None) {
            // The later tokens go on from the last one.
            self.held = Some(Some(choose(rows - 1)));
        }
        Ok(())
    }

    /// All heads of the token before `end` over the rows of its choice.
    fn one(&self, choice: &Choice, end: usize, q: &[f32], w: usize, kv_heads: usize, out: &mut [f32]) {
        let (heads, scale) = (q.len() / w, (w as f32).sqrt().recip());
        let group = heads / kv_heads;
        let mut q = q.to_vec();
        q.chunks_exact_mut(w).for_each(|q| self.keys.rotate(q));
        let len = choice.len(end as u32);
        let count = len.div_ceil(PART);
        let part = |i: usize| i * PART..((i + 1) * PART).min(len);
        // [part][head][row]
        let mut scores = parallel::map(count, |i| {
            let (part, mut buffer) = (part(i), vec![0.0; w]);
            let mut s = vec![0.0; heads * part.len()];
            for (j, row) in part.clone().map(|i| choice.row(i)).enumerate() {
                for h in 0..kv_heads {
                    let key = self.keys.row(row * kv_heads + h, &mut buffer);
                    for g in h * group..(h + 1) * group {
                        s[g * part.len() + j] = dot_f32(&q[g * w..][..w], key) * scale;
                    }
                }
            }
            s
        });
        for h in 0..heads {
            let mut all: Vec<f32> = scores.iter().flat_map(|s| &s[h * s.len() / heads..(h + 1) * s.len() / heads]).copied().collect();
            softmax_in_place(&mut all);
            let mut from = all.iter();
            for s in &mut scores {
                let n = s.len() / heads;
                s[h * n..(h + 1) * n].iter_mut().zip(&mut from).for_each(|(s, p)| *s = *p);
            }
        }
        let sums = parallel::map(count, |i| {
            let (part, s, mut buffer) = (part(i), &scores[i], vec![0.0; w]);
            let mut sum = vec![0.0; heads * w];
            for (j, row) in part.clone().map(|i| choice.row(i)).enumerate() {
                for h in 0..kv_heads {
                    let value = self.values.row(row * kv_heads + h, &mut buffer);
                    for g in h * group..(h + 1) * group {
                        let p = s[g * part.len() + j];
                        sum[g * w..][..w].iter_mut().zip(value).for_each(|(o, v)| *o += p * v);
                    }
                }
            }
            sum
        });
        for sum in sums {
            out.iter_mut().zip(sum).for_each(|(o, s)| *o += s);
        }
        out.chunks_exact_mut(w).for_each(|o| self.values.unrotate(o));
    }
}

/// Rank complete groups by the weighted sum of positive query-key products.
/// The common attention scale does not affect the ordering.
pub(crate) fn select_keys<'a>(count: usize, key: impl Fn(usize) -> &'a [f32] + Sync, q: &[f32], weights: Option<&[f32]>, top: usize) -> Vec<u32> {
    let mut scores = vec![0.0; count];
    // A single row, as in a reply, would leave the other threads idle for the whole text.
    parallel::chunks(&mut scores, KEYS, |i, part| {
        for (j, s) in part.iter_mut().enumerate() {
            let k = key(i * KEYS + j);
            *s = q.chunks_exact(k.len()).enumerate().map(|(h, head)| {
                dot_f32(head, k).max(0.) * weights.map_or(1., |w| w[h])
            }).sum();
        }
    });
    super::ops::top_k(&scores, top).into_iter().map(|(i, _)| i as u32).collect()
}

#[test]
fn pooled_keys_use_positive_scores_and_stable_ties() {
    let keys = [1., 0., -3., 1., 1., 0.];
    let q = [1., 0., 0., 1.];
    assert_eq!(select_keys(3, |i| &keys[2 * i..][..2], &q, None, 2), [0, 1]);
    assert_eq!(select_keys(3, |i| &keys[2 * i..][..2], &q, Some(&[1., 2.]), 1), [1]);
}
