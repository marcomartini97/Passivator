use super::{*, team::{self, Share}};

/// A composable single-input layer. State such as KV history belongs to the sequence.
pub trait Layer {
    fn forward(&self, engine: &Engine, x: &Vector) -> io::Result<Vector>;
}

/// A packed matrix. The input may hold several rows; the output has as many. Other GPUs may have the last rows of the matrix
/// (`super::Team`).
pub struct Linear(Weight, Option<super::exl3::Dense>, Vec<Share>);
impl Linear {
    pub fn new(weight: Weight) -> io::Result<Self> {
        if let Some(k2) = crate::quant::exl3::k2_from_type_id(weight.kind) {
            let dense = super::exl3::Dense::new(&weight, k2)?;
            return Ok(Self(weight, Some(dense), vec![]));
        }
        let [cols, rows] = weight.dims.as_slice() else {
            return Err(io::Error::other("linear weight must have rank two"));
        };
        if !crate::gpu::readable(weight.kind)
            || *cols > u32::MAX as u64
            || *rows > i32::MAX as u64
        {
            return Err(io::Error::other("unsupported projection"));
        }
        Ok(Self(weight, None, vec![]))
    }
    pub fn input_width(&self) -> usize {
        self.0.dims[0] as usize
    }
    pub fn output_width(&self) -> usize {
        self.0.dims[1] as usize + self.2.iter().map(|s| s.weight.dims[1] as usize).sum::<usize>()
    }
    /// The same matrix with more rows, which other GPUs have.
    pub(super) fn with(self, rest: Vec<Share>) -> Self {
        Self(self.0, self.1, rest)
    }
    pub(super) fn own(&self) -> &Weight {
        &self.0
    }
    pub(super) fn others(&self) -> &[Share] {
        &self.2
    }
    /// Whether the usual kernels take its format.
    pub(super) fn plain_kind(&self) -> bool {
        self.1.is_none()
    }
}
impl Linear {
    /// The product, then the capped squared ReLU: for EXL3 in the same launch.
    pub fn forward_capped(&self, e: &Engine, x: &Vector, cap: f32) -> io::Result<Vector> {
        match &self.1 {
            Some(dense) => dense.forward(e, x, super::rows(x.elements(), self.input_width())?, cap),
            None => e.capped(self.forward(e, x)?, cap),
        }
    }
}
impl Linear {
    /// The matrix, unless its format needs kernels of its own or other GPUs have some of it.
    pub(crate) fn plain(&self) -> Option<&Weight> {
        (self.1.is_none() && self.2.is_empty()).then_some(&self.0)
    }
    /// The products of several matrices with the same input.
    pub(crate) fn forward_each(all: &[&Self], e: &Engine, x: &Vector) -> io::Result<Vec<Vector>> {
        if all.is_empty() || !team::alike(all) {
            return all.iter().map(|m| m.forward(e, x)).collect();
        }
        if all.iter().any(|m| !m.2.is_empty()) {
            return team::products(all, e, x);
        }
        let rows = super::rows(x.elements(), all[0].input_width())?;
        e.matmul_each(&all.iter().map(|m| &m.0).collect::<Vec<_>>(), x, rows)
    }
}
impl Layer for Linear {
    fn forward(&self, e: &Engine, x: &Vector) -> io::Result<Vector> {
        e.check(&self.0.buffer)?;
        e.check(&x.0)?;
        let rows = super::rows(x.elements(), self.input_width())
            .map_err(|_| io::Error::other("projection input length mismatch"))?;
        if let Some(dense) = &self.1 {
            return dense.forward(e, x, rows, 0.);
        }
        if !self.2.is_empty() {
            return team::products(&[self], e, x)?.pop().ok_or_else(|| io::Error::other("a product is missing"));
        }
        product(e, &self.0, x, rows)
    }
}
/// The product of a matrix that `e` has.
pub(super) fn product(e: &Engine, w: &Weight, x: &Vector, rows: u32) -> io::Result<Vector> {
    if rows > 1 || super::ops::tensor_cores(w.kind, w.dims[0] as u32) {
        return e.matmul(w, x, rows);
    }
    let result = e.output(w.dims[1] as usize)?;
    e.0.run(Op::Matvec { w, x: &x.0, y: &result.0, transposed_width: None })?;
    Ok(result)
}

pub struct FeedForward {
    gate: Linear,
    up: Linear,
    down: Linear,
}
impl FeedForward {
    pub fn new(gate: Linear, up: Linear, down: Linear) -> io::Result<Self> {
        if gate.input_width() != up.input_width()
            || gate.output_width() != up.output_width()
            || down.input_width() != gate.output_width()
        {
            return Err(io::Error::other("incompatible projections"));
        }
        Ok(Self { gate, up, down })
    }
}
impl Layer for FeedForward {
    fn forward(&self, e: &Engine, x: &Vector) -> io::Result<Vector> {
        let g = self.gate.forward(e, x)?;
        let u = self.up.forward(e, x)?;
        let h = e.swiglu(&g, &u)?;
        self.down.forward(e, &h)
    }
}
pub struct RmsNorm {
    pub gain: Vector,
    pub epsilon: f32,
}
impl Layer for RmsNorm {
    fn forward(&self, e: &Engine, x: &Vector) -> io::Result<Vector> {
        e.rms_norm(x, &self.gain, self.epsilon)
    }
}
pub struct Residual<L>(pub L);
impl<L: Layer> Layer for Residual<L> {
    fn forward(&self, e: &Engine, x: &Vector) -> io::Result<Vector> {
        e.add(x, &self.0.forward(e, x)?)
    }
}

impl Linear {
    /// Use a projection's packed storage as a tied embedding table.
    pub fn embedding(&self, e: &Engine, token: u32) -> io::Result<Vector> {
        e.check(&self.0.buffer)?;
        if !self.2.is_empty() {
            return Err(io::Error::other("a split matrix cannot be an embedding table"));
        }
        if token as usize >= self.output_width() {
            return Err(io::Error::other("token outside vocabulary"));
        }
        let result = e.output(self.input_width())?;
        e.0.run(Op::Embedding { w: &self.0, out: &result.0, token })?;
        Ok(result)
    }
}

/// Zero temperature selects the lowest ID among tied maxima.
/// Positive temperatures draw from the full categorical distribution.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sampling {
    pub temperature: f32,
    pub seed: u32,
}
impl Engine {
    pub fn sample(&self, scores: &Vector, options: Sampling) -> io::Result<u32> {
        Ok(self.sample_each(&[(scores, options)])?[0])
    }
    /// These vectors one after the other, in a new one.
    pub(super) fn join(&self, parts: &[Vector]) -> io::Result<Vector> {
        let (joined, mut at) = (self.output(parts.iter().map(Vector::elements).sum())?, 0);
        for x in parts {
            self.0.copy_part(&joined.0, 4 * at, &x.0, 0, 4 * x.elements())?;
            at += x.elements();
        }
        Ok(joined)
    }
    /// A token from each of these scores. All of them come back to the host together.
    pub fn sample_each(&self, all: &[(&Vector, Sampling)]) -> io::Result<Vec<u32>> {
        let mut results = Vec::with_capacity(all.len());
        for (scores, Sampling { temperature, seed }) in all {
            self.check(&scores.0)?;
            let (temperature, seed) = (*temperature, *seed);
            if scores.elements() > 1 << 24 || !temperature.is_finite() || temperature < 0. {
                return Err(io::Error::other("invalid vocabulary size or temperature"));
            }
            let n = scores.elements() as u32;
            let groups = n.div_ceil(128).min(1024);
            let scratch = self.output(groups as usize * 2)?;
            let result = self.output(1)?;
            let (x, scratch, out) = (&*scores.0, &*scratch.0, &*result.0);
            self.0.run(Op::Select { x, scratch, out, n, groups, temperature, seed })?;
            results.push(result);
        }
        let tokens = match results.len() {
            0 => return Ok(vec![]),
            1 => self.download(&results[0])?,
            _ => self.download(&self.join(&results)?)?,
        };
        if tokens.iter().zip(all).any(|(t, (scores, _))| !(0.0..scores.elements() as f32).contains(t)) {
            return Err(io::Error::other("no usable logits"));
        }
        Ok(tokens.into_iter().map(|t| t as u32).collect())
    }
}
