//! Layers with a state of fixed size: the history of a short convolution and the memory of a gated delta rule.
//!
//! Such a state cannot be cut like a list of rows. It keeps what the last pass added, so that a draft that was partly
//! wrong is undone without reading the right part again.
use super::ops::silu;
use crate::{engine::rows::DeltaShape, sys::parallel};

/// The inputs a causal convolution still needs, then those of the last pass.
#[derive(Clone)]
pub struct History {
    channels: usize,
    reach: usize,
    rows: Vec<f32>,
}
/// A depthwise convolution: a factor by tap and channel, the oldest tap first, and tokens between two taps.
pub struct Taps {
    factors: Vec<f32>,
    count: usize,
    apart: usize,
    silu: bool,
}
impl Taps {
    /// `w` has the taps of a channel next to each other.
    pub fn new(w: &[f32], count: usize, apart: usize, silu: bool) -> Self {
        let channels = w.len() / count;
        let factors = (0..w.len()).map(|i| w[i % channels * count + i / channels]).collect();
        Self { factors, count, apart, silu }
    }
    pub fn history(&self) -> History {
        let (channels, reach) = (self.factors.len() / self.count, (self.count - 1) * self.apart);
        History { channels, reach, rows: vec![0.0; channels * reach] }
    }
}
impl History {
    /// What the next token needs.
    pub fn state(&self) -> &[f32] {
        &self.rows[self.rows.len() - self.reach * self.channels..]
    }
    pub fn set(&mut self, state: Vec<f32>) {
        self.rows = state;
    }
    /// A new pass begins: what the last one added can no longer be undone.
    pub fn begin(&mut self) {
        let old = self.rows.len() - self.reach * self.channels;
        self.rows.drain(..old);
    }
    /// Keeps the first `n` rows of the pass.
    pub fn undo(&mut self, n: usize) {
        self.rows.truncate((self.reach + n) * self.channels);
    }
    /// The convolved rows of `x`, through SiLU if the taps say so.
    pub fn convolve(&mut self, taps: &Taps, x: &[f32]) -> Vec<f32> {
        assert!(x.len().is_multiple_of(self.channels) && taps.factors.len() == taps.count * self.channels);
        let first = self.rows.len() / self.channels;
        self.rows.extend_from_slice(x);
        let mut out = vec![0.0; x.len()];
        parallel::chunks(&mut out, self.channels, |t, y| {
            for (j, w) in taps.factors.chunks_exact(self.channels).enumerate() {
                let at = first + t - (taps.count - 1 - j) * taps.apart;
                for ((y, x), w) in y.iter_mut().zip(&self.rows[at * self.channels..]).zip(w) {
                    *y += x * w;
                }
            }
            if taps.silu {
                y.iter_mut().for_each(|y| *y = silu(*y));
            }
        });
        out
    }
}

/// A memory of keys and values for each head, `[head][key][value]`.
#[derive(Clone)]
pub struct DeltaMemory {
    shape: DeltaShape,
    state: Vec<f32>,
    /// The state before the last pass, and by head what each of its tokens did, when that may be undone.
    before: Vec<f32>,
    log: Vec<Vec<Write>>,
}
/// `state = state * keep + key * change`
#[derive(Clone)]
struct Write {
    keep: f32,
    key: Vec<f32>,
    change: Vec<f32>,
}
/// What the tokens of a pass do to the memory: `q` by key head, `k` by key head and step, `v` and `beta` by head and
/// step, and the decays by head.
pub struct Delta<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub keep: &'a [f32],
    pub beta: &'a [f32],
}

/// One row of the state for the last token's write and read, and for the next one's decay and recall. Both in one go,
/// so that a prompt goes through the state once a token.
#[inline(always)]
fn row_step(row: &mut [f32], write: Option<(f32, &[f32], f32, &mut [f32])>, recall: Option<(f32, f32, &mut [f32])>) {
    match (write, recall) {
        (Some((key, change, query, y)), Some((keep, next, seen))) => {
            for (((r, c), y), s) in row.iter_mut().zip(change).zip(y).zip(seen) {
                let v = *r + key * c;
                *y += v * query;
                *r = v * keep;
                *s += *r * next;
            }
        }
        (Some((key, change, query, y)), None) => {
            for ((r, c), y) in row.iter_mut().zip(change).zip(y) {
                *r += key * c;
                *y += *r * query;
            }
        }
        (None, Some((keep, next, seen))) => {
            for (r, s) in row.iter_mut().zip(seen) {
                *r *= keep;
                *s += *r * next;
            }
        }
        (None, None) => {}
    }
}
/// The tokens of a pass on the state of one head. `y` gets what each of them reads.
#[inline(always)]
fn head_pass(state: &mut [f32], q: &[&[f32]], k: &[&[f32]], v: &[&[f32]], keep: &[f32], beta: &[f32], y: &mut [f32], changes: &mut [f32]) {
    let (dk, dv) = (k[0].len(), v[0].len());
    let mut seen = vec![0.0f32; dv];
    for t in 0..=k.len() {
        seen.fill(0.0);
        for (i, row) in state.chunks_exact_mut(dv).enumerate().take(dk) {
            let write = t.checked_sub(1).map(|p| (k[p][i], &changes[p * dv..][..dv], q[p][i], &mut y[p * dv..][..dv]));
            let recall = (t < k.len()).then(|| (keep[t], k[t][i], &mut seen[..]));
            row_step(row, write, recall);
        }
        if t < k.len() {
            for ((c, v), s) in changes[t * dv..].iter_mut().zip(v[t]).zip(&seen) {
                *c = beta[t] * (v - s);
            }
        }
    }
}
#[cfg(target_arch = "x86_64")]
mod wide {
    crate::sys::cpu::on_cpu! { fma =>
        pub fn head_pass(state: &mut [f32], q: &[&[f32]], k: &[&[f32]], v: &[&[f32]], keep: &[f32], beta: &[f32], y: &mut [f32], changes: &mut [f32]) {
            super::head_pass(state, q, k, v, keep, beta, y, changes)
        }
    }
}

impl DeltaMemory {
    pub fn new(shape: DeltaShape) -> Self {
        let n = (shape.heads * shape.keys * shape.values) as usize;
        Self { shape, state: vec![0.0; n], before: vec![], log: vec![vec![]; shape.heads as usize] }
    }
    pub fn state(&self) -> &[f32] {
        &self.state
    }
    pub fn set(&mut self, state: Vec<f32>) {
        self.state = state;
    }
    fn size(&self) -> usize {
        (self.shape.keys * self.shape.values) as usize
    }
    /// `undoable`: whether the next pass keeps what `undo` needs.
    pub fn begin(&mut self, undoable: bool) {
        self.log.iter_mut().for_each(Vec::clear);
        self.before.resize(if undoable { self.state.len() } else { 0 }, 0.0);
    }
    /// Keeps the first `n` tokens of the pass.
    pub fn undo(&mut self, n: usize) {
        assert_eq!(self.before.len(), self.state.len(), "the pass cannot be undone");
        let (size, dv) = (self.size(), self.shape.values as usize);
        let (before, log, steps) = (&self.before, &self.log, self.shape.steps as usize);
        parallel::chunks(&mut self.state, size, |h, state| {
            state.copy_from_slice(&before[h * size..][..size]);
            for w in &log[h][..n * steps] {
                for (row, key) in state.chunks_exact_mut(dv).zip(&w.key) {
                    row.iter_mut().zip(&w.change).for_each(|(r, c)| *r = *r * w.keep + key * c);
                }
            }
        });
        self.log.iter_mut().for_each(|l| l.truncate(n * steps));
    }
    /// What the tokens read, `[token][head][value]`, each after its own write.
    pub fn pass(&mut self, x: &Delta) -> Vec<f32> {
        let (heads, dk, dv, size) = (self.shape.heads as usize, self.shape.keys as usize, self.shape.values as usize, self.size());
        let (tokens, steps) = (x.keep.len() / heads, self.shape.steps as usize);
        let key_heads = x.q.len() / (tokens * dk);
        // Each step is like a token that nobody reads, except the last.
        let n = tokens * steps;
        assert!(
            heads.is_multiple_of(key_heads)
                && x.k.len() == n * key_heads * dk
                && x.v.len() == n * heads * dv
                && x.beta.len() == n * heads
        );
        let undoable = !self.before.is_empty();
        struct Head<'a> {
            state: &'a mut [f32],
            before: Option<&'a mut [f32]>,
            log: &'a mut Vec<Write>,
            y: Vec<f32>,
        }
        let first = self.log[0].is_empty();
        let mut before = self.before.chunks_exact_mut(size);
        let mut all: Vec<Head> = self
            .state
            .chunks_exact_mut(size)
            .zip(&mut self.log)
            .map(|(state, log)| Head { state, before: before.next(), log, y: vec![] })
            .collect();
        parallel::chunks(&mut all, 1, |h, one| {
            let one = &mut one[0];
            if let Some(b) = one.before.as_mut().filter(|_| first) {
                b.copy_from_slice(one.state);
            }
            // The key heads repeat over the value heads.
            let g = h % key_heads;
            let of = |x: &'_ [f32], per: usize, i: usize, w: usize| -> Vec<Vec<f32>> {
                (0..n).map(|s| x[((s / steps * per + i) * steps + s % steps) * w..][..w].to_vec()).collect()
            };
            let (k, v) = (of(x.k, key_heads, g, dk), of(x.v, heads, h, dv));
            let q: Vec<Vec<f32>> = (0..n).map(|s| x.q[(s / steps * key_heads + g) * dk..][..dk].to_vec()).collect();
            let (qs, ks, vs): (Vec<&[f32]>, Vec<&[f32]>, Vec<&[f32]>) =
                (q.iter().map(|r| &r[..]).collect(), k.iter().map(|r| &r[..]).collect(), v.iter().map(|r| &r[..]).collect());
            let keep: Vec<f32> = (0..n).map(|s| if s % steps == 0 { x.keep[s / steps * heads + h] } else { 1.0 }).collect();
            let beta: Vec<f32> = (0..n).map(|s| x.beta[(s / steps * heads + h) * steps + s % steps]).collect();
            one.y = vec![0.0; n * dv];
            let mut changes = vec![0.0; n * dv];
            #[cfg(target_arch = "x86_64")]
            let wide = crate::sys::cpu::fma();
            #[cfg(not(target_arch = "x86_64"))]
            let wide = false;
            if wide {
                #[cfg(target_arch = "x86_64")]
                wide::head_pass(one.state, &qs, &ks, &vs, &keep, &beta, &mut one.y, &mut changes);
            } else {
                head_pass(one.state, &qs, &ks, &vs, &keep, &beta, &mut one.y, &mut changes);
            }
            if undoable {
                let writes = k.into_iter().zip(changes.chunks_exact(dv)).zip(keep);
                one.log.extend(writes.map(|((key, c), keep)| Write { keep, key, change: c.to_vec() }));
            }
        });
        let mut out = vec![0.0; tokens * heads * dv];
        for (h, head) in all.iter().enumerate() {
            for (t, y) in head.y.chunks_exact(dv).skip(steps - 1).step_by(steps).enumerate() {
                out[(t * heads + h) * dv..][..dv].copy_from_slice(y);
            }
        }
        out
    }
}

/// `ln(1 + exp(x))`
pub fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: &mut u32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1);
                (*seed >> 8) as f32 / 8_388_608.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn spread_taps_reach_back_and_can_be_undone() {
        let (channels, count, apart) = (3, 4, 3);
        let mut seed = 5;
        let w = noise(channels * count, &mut seed);
        let x = noise(channels * 20, &mut seed);
        let taps = Taps::new(&w, count, apart, true);
        let want: Vec<f32> = (0..20 * channels)
            .map(|i| {
                let (t, c) = (i / channels, i % channels);
                let of = |j: usize| (t + j * apart).checked_sub((count - 1) * apart).map_or(0.0, |p| x[p * channels + c]);
                silu((0..count).map(|j| w[c * count + j] * of(j)).sum())
            })
            .collect();
        let (mut h, mut got) = (taps.history(), vec![]);
        for part in [0..7, 7..8, 8..13] {
            h.begin();
            got.extend(h.convolve(&taps, &x[part.start * channels..part.end * channels]));
        }
        h.undo(2);
        got.truncate(10 * channels);
        let mark = h.clone();
        for _ in 0..2 {
            got.truncate(10 * channels);
            h.begin();
            got.extend(h.convolve(&taps, &x[10 * channels..]));
            assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-5));
            h = mark.clone();
        }
    }

    #[test]
    fn memory_follows_the_closed_form_and_undoes_a_part_of_a_pass() {
        // S = a (I - b k k') S + b k v', read as S' q (equation 5 of arXiv 2608.30320).
        let shape = DeltaShape { heads: 4, keys: 6, values: 5, steps: 1 };
        let (n, mut seed) = (11, 3);
        let (q, k, v) = (noise(n * 12, &mut seed), noise(n * 12, &mut seed), noise(n * 20, &mut seed));
        let part = |x: Vec<f32>| -> Vec<f32> { x.iter().map(|v| 0.5 + 0.45 * v).collect() };
        let (keep, beta) = (part(noise(n * 4, &mut seed)), part(noise(n * 4, &mut seed)));
        let mut want = vec![0.0f64; n * 20];
        for h in 0..4 {
            let mut s = [[0.0f64; 5]; 6];
            for t in 0..n {
                let at = |x: &[f32], i: usize| f64::from(x[t * 12 + h % 2 * 6 + i]);
                let (a, b) = (f64::from(keep[t * 4 + h]), f64::from(beta[t * 4 + h]));
                let old = s;
                for i in 0..6 {
                    for j in 0..5 {
                        let seen: f64 = (0..6).map(|m| at(&k, m) * old[m][j]).sum();
                        s[i][j] = a * (old[i][j] - b * at(&k, i) * seen) + b * at(&k, i) * f64::from(v[(t * 4 + h) * 5 + j]);
                    }
                }
                for j in 0..5 {
                    want[(t * 4 + h) * 5 + j] = (0..6).map(|i| s[i][j] * at(&q, i)).sum();
                }
            }
        }
        let run = |m: &mut DeltaMemory, r: std::ops::Range<usize>| {
            let of = |x: &'_ [f32], w: usize| x[r.start * w..r.end * w].to_vec();
            m.pass(&Delta { q: &of(&q, 12), k: &of(&k, 12), v: &of(&v, 20), keep: &of(&keep, 4), beta: &of(&beta, 4) })
        };
        let mut m = DeltaMemory::new(shape);
        let got = run(&mut m, 0..4);
        m.begin(true);
        run(&mut m, 4..6);
        run(&mut m, 6..9);
        m.undo(3);
        let mut once = DeltaMemory::new(shape);
        let all = run(&mut once, 0..n);
        assert!(all.iter().zip(&want).all(|(a, b)| (f64::from(*a) - b).abs() < 1e-5));
        assert_eq!(got, all[..80]);
        m.begin(false);
        assert!(run(&mut m, 7..n).iter().zip(&all[140..]).all(|(a, b)| (a - b).abs() < 1e-5));
    }
}
