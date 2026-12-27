//! Dense products over demand-loaded matrices, with a bounded resident set.
use super::compute::{Compute, Raw};
use crate::cpu::kv::{Format, Rows};
use crate::{
    cpu::ops::{dot_f32, rms_norm_in_place, sigmoid},
    engine::source::Source,
};
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    io::Result,
    rc::Rc,
};

type Key = (String, Option<usize>);

pub(crate) struct Weights<C: Compute> {
    pub files: Box<dyn Source>,
    pub device: C,
    remaining: Cell<usize>,
    matrices: RefCell<HashMap<Key, Rc<C::Mat>>>,
    host: RefCell<HashMap<Key, Raw>>,
    ram: Cell<usize>,
}
impl<C: Compute> Weights<C> {
    pub fn new(files: impl Source + 'static, device: C, ram: usize, budget: usize) -> Self {
        Self {
            files: Box::new(files),
            device,
            remaining: Cell::new(budget),
            host: RefCell::default(),
            ram: Cell::new(ram),
            matrices: RefCell::default(),
        }
    }
    pub fn values(&self, name: &str, shape: &[u64]) -> Result<Vec<f32>> {
        self.files.load(name, shape, None)?.floats()
    }
    pub fn vector(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        self.values(name, &[n as u64])
    }
    pub fn matrix(&self, name: &str, shape: &[u64], index: Option<usize>) -> Result<Rc<C::Mat>> {
        let key = (name.to_owned(), index);
        if let Some(m) = self.matrices.borrow().get(&key) {
            return Ok(m.clone());
        }
        if let Some(raw) = self.host.borrow().get(&key) {
            return self.device.streamed_mat(raw).map(Rc::new);
        }
        let mut raw = self.files.load(name, shape, index)?;
        if raw.dims.len() > 2 {
            let rows = raw.dims.pop().unwrap();
            raw.dims = vec![raw.dims.iter().product(), rows];
        }
        let bytes = self.device.resident_bytes(&raw);
        if bytes > self.remaining.get() {
            let m = Rc::new(self.device.streamed_mat(&raw)?);
            if let Some(left) = self.ram.get().checked_sub(raw.data.len()) {
                self.ram.set(left);
                self.host.borrow_mut().insert(key, raw);
            }
            return Ok(m);
        }
        let m = Rc::new(self.device.mat(raw)?);
        if let Some(left) = self.remaining.get().checked_sub(bytes) {
            self.remaining.set(left);
            self.matrices.borrow_mut().insert(key, m.clone());
        }
        Ok(m)
    }
    pub fn project(&self, name: &str, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        let m = self.matrix(name, &[rows as u64, x.len() as u64], None)?;
        let d = &self.device;
        d.host(&d.mul(&m, &d.row(x)?)?)
    }

    /// Project the same input through transposed Q8_0 keys and row-major
    /// values. Only the projected rows leave the device.
    pub fn project_kv(
        &self,
        names: [&str; 2],
        x: &[f32],
        heads: usize,
        k: usize,
        v: usize,
    ) -> Result<Vec<f32>> {
        let d = &self.device;
        let keys = self.matrix(names[0], &[(heads * k) as u64, x.len() as u64], None)?;
        let values = self.matrix(names[1], &[(heads * v) as u64, x.len() as u64], None)?;
        let input = d.row(x)?;
        let keys = d.mul_transposed_q8(&keys, &input)?;
        let values = d.mul(&values, &input)?;
        let keys = d.host(&keys)?;
        let values = d.host(&values)?;
        let mut out = Vec::with_capacity(heads * (k + v));
        for (key, value) in keys.chunks_exact(k).zip(values.chunks_exact(v)) {
            out.extend_from_slice(key);
            out.extend_from_slice(value);
        }
        Ok(out)
    }

    /// Gather only the selected host rows. Decode, normalize each head and
    /// apply the combined projection on the device with one input transfer.
    pub fn lookup_project(
        &self,
        [table, gain, projection, bias]: [&str; 4],
        shape: [u64; 2],
        rows: &[usize],
        outputs: usize,
        eps: f32,
    ) -> Result<Vec<f32>> {
        let d = &self.device;
        let width = shape[1] as usize;
        let n = width * rows.len();
        let mut packed = Raw {
            kind: 0,
            dims: vec![n as u64, 1],
            data: Vec::new(),
        };
        for &i in rows {
            let row = self.files.load(table, &shape, Some(i))?;
            if row.dims != [shape[1]] || !packed.data.is_empty() && packed.kind != row.kind {
                return Err(super::compute::bad("inconsistent lookup rows"));
            }
            packed.kind = row.kind;
            packed.data.extend_from_slice(&row.data);
        }
        let x = d.packed_row(packed)?;
        let x = d.rms_norm(&x, &d.row(&vec![1.; width])?, eps)?;
        let gains = self.values(gain, &[rows.len() as u64, shape[1]])?;
        let x = d.times(&x, &d.row(&gains)?)?;
        let m = self.matrix(projection, &[outputs as u64, n as u64], None)?;
        let y = d.mul(&m, &x)?;
        let b = self.values(bias, &[outputs as u64])?;
        d.host(&d.add(&y, &d.row(&b)?)?)
    }
    pub fn norm(&self, name: &str, mut x: Vec<f32>, eps: f32) -> Result<Vec<f32>> {
        let gain = self.vector(name, x.len())?;
        rms_norm_in_place(&mut x, &gain, eps);
        Ok(x)
    }
    pub fn glu(&self, names: [&str; 3], x: &[f32], mid: u64) -> Result<Vec<f32>> {
        let d = &self.device;
        let n = x.len() as u64;
        let a = self.matrix(names[0], &[mid, n], None)?;
        let b = self.matrix(names[1], &[mid, n], None)?;
        let down = self.matrix(names[2], &[n, mid], None)?;
        let [g, u] = d.mul_each([&a, &b], &d.row(x)?)?;
        d.host(&d.mul(&down, &d.swiglu(&g, &u)?)?)
    }

    /// Route a low-rank projection and combine it with a shared feed-forward
    /// branch. Only the combined row is needed by the host residual stream.
    pub fn routed_glu(
        &self,
        all: &mut crate::experts::routed::Experts,
        layer: usize,
        x: &[f32],
        [router, bias, reduce, expand]: [&str; 4],
        [gate, up, down]: [&str; 3],
        shared_width: u64,
    ) -> Result<Vec<f32>> {
        let d = &self.device;
        let n = x.len() as u64;
        let latent = all.routing.latent as u64;
        let count = all.routing.per_layer;
        let input = d.row(x)?;
        let project = |name, rows| self.matrix(name, &[rows, n], None);
        let scores = d.mul(&*project(router, count as u64)?, &input)?;
        let low = d.mul(&*project(reduce, latent)?, &input)?;
        let bias = self.vector(bias, count)?;
        let mut shared = None;
        let mut beside = || {
            let g = project(gate, shared_width)?;
            let u = project(up, shared_width)?;
            let [g, u] = d.mul_each([&g, &u], &input)?;
            let m = self.matrix(down, &[n, shared_width], None)?;
            shared = Some(d.mul(&m, &d.swiglu(&g, &u)?)?);
            Ok(())
        };
        let y = d.within("routed experts", || {
            d.experts(all, layer, &bias, &scores, &low, &mut beside)
        })?;
        let m = self.matrix(expand, &[n, latent], None)?;
        let shared = shared.ok_or_else(|| super::compute::bad("missing shared expert"))?;
        d.host(&d.add(&d.mul(&m, &y)?, &shared)?)
    }
}
pub(crate) fn axpy(dst: &mut [f32], src: &[f32], scale: f32) {
    for (a, b) in dst.iter_mut().zip(src) {
        *a += scale * b;
    }
}
pub(crate) fn mix(
    x: &[f32],
    base: &[f32],
    scale: &[f32],
    matrix: &[f32],
    eps: f32,
    floor: f32,
    magnitude: f32,
) -> (Vec<f32>, Vec<f32>) {
    let count = base.len() / scale.len();
    let width = x.len() / count;
    let inv = (dot_f32(x, x) / x.len() as f32 + eps).sqrt().recip();
    let mut factors: Vec<_> = matrix
        .chunks_exact(x.len())
        .zip(base)
        .enumerate()
        .map(|(i, (w, b))| {
            let j = i / count;
            let s = if j == 0 { 1. } else { magnitude };
            s * sigmoid(dot_f32(w, x) * inv * scale[j] + b) + floor
        })
        .collect();
    let mut out = vec![0.; width];
    for (row, &a) in x.chunks_exact(width).zip(&factors) {
        axpy(&mut out, row, a)
    }
    (out, factors.split_off(count))
}

pub(crate) fn route(logits: &[f32], bias: &[f32], k: usize, scale: f32) -> Vec<(usize, f32)> {
    let mut scores: Vec<_> = logits
        .iter()
        .enumerate()
        .map(|(i, &s)| (i, sigmoid(s)))
        .collect();
    scores.sort_by(|&(i, a), &(j, b)| (b + bias[j]).total_cmp(&(a + bias[i])));
    scores.truncate(k);
    let total = scores.iter().map(|e| e.1).sum::<f32>() + 1e-20;
    for (_, s) in &mut scores {
        *s *= scale / total
    }
    scores
}
pub(crate) fn rotate(x: &mut [f32], axes: [usize; 3], theta: f32, spatial_pairs: usize) {
    let n = x.len() as f32;
    for (i, pair) in x.chunks_exact_mut(2).enumerate() {
        let pos = axes[if i < spatial_pairs * 3 { i % 3 } else { 0 }];
        let (s, c) = (pos as f32 * theta.powf(-2. * i as f32 / n)).sin_cos();
        let (a, b) = (pair[0], pair[1]);
        pair[0] = a * c - b * s;
        pair[1] = b * c + a * s;
    }
}
pub(crate) fn softmax(x: &mut [f32], sink: f32) {
    let max = x.iter().copied().fold(sink, f32::max);
    let mut sum = (sink - max).exp();
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v
    }
    for v in x {
        *v /= sum
    }
}

/// Attention over selected rows, including a learned sink and a gate on the output.
pub(crate) struct History {
    keys: Rows,
    values: Rows,
    heads: usize,
    width: usize,
    group: usize,
    pub(crate) index: Vec<Vec<f32>>,
    pub(crate) pooled: Vec<Vec<f32>>,
}
impl History {
    pub(crate) fn new(
        formats: (Format, Format),
        heads: usize,
        width: usize,
        group: usize,
    ) -> Result<Self> {
        Ok(Self {
            keys: Rows::new(formats.0, width)?,
            values: Rows::new(formats.1, width)?,
            heads,
            width,
            group,
            index: vec![],
            pooled: vec![],
        })
    }
    pub(crate) fn truncate(&mut self, n: usize) {
        self.keys.truncate(n * self.heads);
        self.values.truncate(n * self.heads);
        self.index.truncate(n);
        self.pooled.truncate(n / self.group);
    }
    pub(crate) fn append(&mut self, kv: &[f32], rot: &[f32]) {
        let split = self.width - rot.len();
        for pair in kv.chunks_exact(split + self.width) {
            self.keys.push(&[&pair[..split], rot].concat());
            self.values.push(&pair[split..]);
        }
    }
    pub(crate) fn attention(
        &self,
        query: &mut [f32],
        sink: &[f32],
        selected: &[usize],
        gate: &[f32],
    ) -> Vec<f32> {
        let mut out = vec![0.; query.len()];
        let mut buf = vec![0.; self.width];
        let mut scores = Vec::with_capacity(selected.len());
        for (h, q) in query.chunks_exact_mut(self.width).enumerate() {
            self.keys.rotate(q);
            scores.clear();
            for &r in selected {
                let k = self.keys.row(r * self.heads + h, &mut buf);
                scores.push(dot_f32(q, k) / (self.width as f32).sqrt())
            }
            softmax(&mut scores, sink[h]);
            let row = &mut out[h * self.width..][..self.width];
            for (&r, &w) in selected.iter().zip(&scores) {
                axpy(row, self.values.row(r * self.heads + h, &mut buf), w);
            }
            self.values.unrotate(row)
        }
        for (v, &g) in out.iter_mut().zip(gate) {
            *v *= sigmoid(g)
        }
        out
    }
    pub(crate) fn recall(
        &self,
        query: &[f32],
        weights: &[f32],
        group: usize,
        budget: usize,
    ) -> Vec<usize> {
        let pos = self.keys.len() / self.heads - 1;
        let own = pos / group;
        crate::cpu::sparse::select_keys(
            own,
            |i| &self.pooled[i],
            query,
            Some(weights),
            budget / group - 1,
        )
        .into_iter()
        .map(|i| i as usize)
        .flat_map(|i| i * group..(i + 1) * group)
        .chain(own * group..=pos)
        .collect()
    }
}

#[test]
fn sink_and_gate() {
    let mut h = History::new(Default::default(), 1, 2, 4).unwrap();
    h.append(&[0., 8., 8.], &[0.]);
    assert_eq!(h.attention(&mut [1., 2.], &[0.], &[0], &[0., 0.]), [2., 2.]);
}
#[test]
fn bias_only_selects() {
    let r = route(&[0., 0., 1.], &[4., 2., 0.], 2, 4.);
    assert_eq!(r, [(0, 2.), (1, 2.)]);
}

pub(crate) fn round_e4m3(x: &mut [f32]) {
    let scale = x.iter().map(|v| v.abs()).fold(1e-12, f32::max) / 448.;
    for v in x {
        let u = (*v / scale).clamp(-448., 448.);
        let step = 2f32.powi((u.abs().log2().floor() as i32).max(-6) - 3);
        *v = (u / step).round_ties_even() * step * scale;
    }
}
impl<C: Compute> Weights<C> {
    pub fn experts(
        &self,
        names: [&str; 2],
        x: &[f32],
        routes: &[(usize, f32)],
        count: u64,
        mid: u64,
        limit: f32,
    ) -> Result<Vec<f32>> {
        let n = x.len() as u64;
        let d = &self.device;
        let input = d.row(x)?;
        let mut sum = vec![0.; x.len()];
        for &(i, weight) in routes {
            let gu = self.matrix(names[0], &[count, mid * 2, n], Some(i))?;
            let down = self.matrix(names[1], &[count, n, mid], Some(i))?;
            let y = d.host(&d.mul(&gu, &input)?)?;
            let (gate, up) = y.split_at(mid as usize);
            let hidden: Vec<_> = gate
                .iter()
                .zip(up)
                .map(|(&g, &u)| crate::cpu::ops::silu(g.min(limit)) * u.clamp(-limit, limit))
                .collect();
            axpy(&mut sum, &d.host(&d.mul(&down, &d.row(&hidden)?)?)?, weight);
        }
        Ok(sum)
    }
}

pub(crate) fn pool(values: &[Vec<f32>], gates: &[Vec<f32>], bias: &[f32]) -> Vec<f32> {
    let n = values[0].len();
    let mut scores = vec![0.; values.len()];
    (0..n)
        .map(|j| {
            for (i, s) in scores.iter_mut().enumerate() {
                *s = gates[i][j] + bias[i * n + j]
            }
            softmax(&mut scores, f32::NEG_INFINITY);
            values.iter().zip(&scores).map(|(v, s)| v[j] * s).sum()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streamed_matrices_obey_budgets_and_isolate_sources() {
        struct Synthetic(f32, Rc<Cell<usize>>);
        impl Source for Synthetic {
            fn integers(&self, _: &str, _: u64) -> Result<Vec<i32>> {
                unreachable!()
            }
            fn load(&self, _: &str, _: &[u64], index: Option<usize>) -> Result<Raw> {
                self.1.set(self.1.get() + 1);
                Ok(Raw::of_floats(&[self.0, index.unwrap() as f32], vec![2, 1]))
            }
        }
        for value in [3., 7.] {
            let reads = Rc::new(Cell::new(0));
            let w = Weights::new(
                Synthetic(value, reads.clone()),
                crate::cpu::compute::Cpu,
                8,
                8,
            );
            for _ in 0..2 {
                for i in 0..3 {
                    let m = w.matrix("x", &[3, 1, 2], Some(i)).unwrap();
                    assert_eq!(
                        w.device.mul(&m, &vec![1., 2.]).unwrap(),
                        [value + 2. * i as f32]
                    );
                }
            }
            assert_eq!(reads.get(), 4);
            assert_eq!((w.matrices.borrow().len(), w.host.borrow().len()), (1, 1));
        }
    }

    #[test]
    fn recall_excludes_future_and_keeps_partial_group() {
        let mut h = History::new(Default::default(), 1, 2, 4).unwrap();
        h.keys.push(&[0.; 26]);
        h.pooled = vec![vec![2.], vec![8.], vec![-10.]];
        assert_eq!(h.recall(&[1.], &[1.], 4, 8), [4, 5, 6, 7, 12]);
        h.truncate(8);
        assert_eq!(h.pooled.len(), 2);
        assert_eq!(h.recall(&[1.], &[1.], 4, 8), (0..8).collect::<Vec<_>>());
    }
    #[test]
    fn pooling_normalizes_each_channel() {
        let p = pool(
            &[vec![1., 0.], vec![5., 4.]],
            &[vec![0., 0.], vec![0., 0.]],
            &[0., 3f32.ln(), 3f32.ln(), 0.],
        );
        assert!((p[0] - 4.).abs() < 1e-6 && (p[1] - 1.).abs() < 1e-6);
    }
    #[test]
    fn independent_streams() {
        let (read, write) = mix(
            &[1., 2., 3., 4.],
            &[0.; 4],
            &[1., 1.],
            &[0.; 16],
            1e-5,
            0.,
            2.,
        );
        assert_eq!(read, [2., 3.]);
        assert_eq!(write, [1., 1.]);
    }
}

/// Process a batch in sequence order. Each step sees the current token followed
/// by its predecessors, including tokens from earlier prompt chunks.
pub(crate) fn rows<C: Compute, const N: usize>(
    on: &mut super::compute::Batch<C>,
    spans: &[super::rows::Span],
    embedded: &[f32],
    width: usize,
    pad: u32,
    mut step: impl FnMut(
        &[f32],
        [u32; N],
        usize,
        &super::rows::Places,
        &mut [History],
    ) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(embedded.len());
    for ((seq, ids), span) in on.iter_mut().zip(spans) {
        let (past, places, state) = seq.streamed_parts();
        let mut window = [pad; N];
        for (slot, &id) in window.iter_mut().zip(past.iter().rev()) {
            *slot = id;
        }
        for (t, &id) in ids.iter().enumerate() {
            window.rotate_right(1);
            window[0] = id;
            let at = (span.at as usize + t) * width;
            out.extend(step(
                &embedded[at..at + width],
                window,
                past.len() + t,
                places,
                state,
            )?);
        }
    }
    Ok(out)
}
