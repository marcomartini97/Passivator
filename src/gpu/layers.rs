//! Shared packed linear projection over [`Device`], supporting EXL3, multi-GPU
//! same-backend and cross-backend row splits ([`Team`](super::team::Team)), and batched `forward_each`.
use super::{
    DefaultDevice,
    device::Device,
    standard::{Engine, Layer, Vector, Weight, rows},
    team::{self, RemoteShare, Share},
};
use std::io;

/// A packed matrix. The input may hold several rows; the output has as many. Other GPUs (same or
/// different backend) may hold the remaining rows (`super::Team`).
pub struct Linear<D: Device = DefaultDevice>(
    Weight<D>,
    Option<D::Dense>,
    Vec<Share<D>>,
    Vec<RemoteShare>,
);

impl<D: Device> Linear<D> {
    pub fn new(weight: Weight<D>) -> io::Result<Self> {
        if let Some(k2) = crate::quant::exl3::k2_from_type_id(weight.kind) {
            let dense = D::new_dense(&weight, k2)?;
            return Ok(Self(weight, Some(dense), vec![], vec![]));
        }
        let [cols, rows] = weight.dims.as_slice() else {
            return Err(io::Error::other("linear weight must have rank two"));
        };
        if !D::readable(weight.kind) || *cols > u32::MAX as u64 || *rows > i32::MAX as u64 {
            return Err(io::Error::new(io::ErrorKind::Unsupported, "unsupported projection"));
        }
        Ok(Self(weight, None, vec![], vec![]))
    }
    pub fn input_width(&self) -> usize {
        self.0.dims[0] as usize
    }
    pub fn output_width(&self) -> usize {
        self.0.dims[1] as usize
            + self.2.iter().map(|s| s.weight.dims[1] as usize).sum::<usize>()
            + self.3.iter().map(|r| r.weight.output_width()).sum::<usize>()
    }
    /// The same matrix with more rows on same-backend and/or cross-backend GPUs.
    pub(crate) fn with(self, rest: Vec<Share<D>>, remotes: Vec<RemoteShare>) -> Self {
        Self(self.0, self.1, rest, remotes)
    }
    pub(crate) fn own(&self) -> &Weight<D> {
        &self.0
    }
    pub(crate) fn others(&self) -> &[Share<D>] {
        &self.2
    }
    pub(crate) fn remotes(&self) -> &[RemoteShare] {
        &self.3
    }
    pub(crate) fn is_split(&self) -> bool {
        !self.2.is_empty() || !self.3.is_empty()
    }
    /// Whether the usual kernels take its format.
    pub(crate) fn plain_kind(&self) -> bool {
        self.1.is_none()
    }
    /// The product, then the capped squared ReLU: for EXL3 in the same launch.
    pub fn forward_capped(&self, e: &Engine<D>, x: &Vector<D>, cap: f32) -> io::Result<Vector<D>> {
        match &self.1 {
            Some(dense) => D::dense_forward(dense, e, &self.0, x, rows(x.elements(), self.input_width())?, cap),
            None => D::capped(e, self.forward(e, x)?, cap),
        }
    }
    /// The matrix, unless its format needs kernels of its own or other GPUs have some of it.
    pub(crate) fn plain(&self) -> Option<&Weight<D>> {
        (self.1.is_none() && !self.is_split()).then_some(&self.0)
    }
    /// The products of several matrices with the same input.
    pub(crate) fn forward_each(all: &[&Self], e: &Engine<D>, x: &Vector<D>) -> io::Result<Vec<Vector<D>>> {
        if all.is_empty() || !team::alike(all) {
            return all.iter().map(|m| m.forward(e, x)).collect();
        }
        if all.iter().any(|m| m.is_split()) {
            return team::products(all, e, x);
        }
        let n = rows(x.elements(), all[0].input_width())?;
        D::matmul_each(e, &all.iter().map(|m| &m.0).collect::<Vec<_>>(), x, n)
    }
    /// Use a projection's packed storage as a tied embedding table.
    pub fn embedding(&self, e: &Engine<D>, token: u32) -> io::Result<Vector<D>> {
        e.check(&self.0.buffer)?;
        if self.is_split() {
            return Err(io::Error::other("a split matrix cannot be an embedding table"));
        }
        e.embedding(&self.0, token)
    }
}

impl<D: Device> Layer<D> for Linear<D> {
    fn forward(&self, e: &Engine<D>, x: &Vector<D>) -> io::Result<Vector<D>> {
        e.check(&self.0.buffer)?;
        e.check(&x.0)?;
        let n = rows(x.elements(), self.input_width())
            .map_err(|_| io::Error::other("projection input length mismatch"))?;
        if let Some(dense) = &self.1 {
            return D::dense_forward(dense, e, &self.0, x, n, 0.);
        }
        if self.is_split() {
            return team::products(&[self], e, x)?
                .pop()
                .ok_or_else(|| io::Error::other("a product is missing"));
        }
        product(e, &self.0, x, n)
    }
}

/// The product of a matrix that `e` has.
pub(crate) fn product<D: Device>(e: &Engine<D>, w: &Weight<D>, x: &Vector<D>, n: u32) -> io::Result<Vector<D>> {
    D::matmul(e, w, x, n)
}
