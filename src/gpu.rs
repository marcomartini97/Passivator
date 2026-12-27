//! Reusable, single-threaded CUDA inference. Only explicit downloads return activations to the host.
pub(crate) use moe::{ExpertCache, PagedExperts};
mod arena;
mod filter;
pub use filter::Filters;
pub(crate) use filter::Processor;
mod moe;
pub use moe::Experts;
mod cache;
#[allow(unsafe_code)] // Calls of the CUDA driver.
mod driver;
mod exl3;
pub(crate) mod relay;
#[allow(unsafe_code)] // Kernel launches, each checked.
mod ops;
pub mod compute;
pub mod rows;
mod latent;
mod layers;
mod team;
mod image;
use crate::gguf::{Model, Tensor};
pub use cache::{
    AttentionOptions, DecoderBlock, KvCache, QueryKeyNorm, RotaryLayout, SelfAttention,
};
pub use driver::{Spent, Stats, Work};
pub mod profile;
use driver::{Buffer, Device};
use ops::Op;
pub(crate) use exl3::{Bank, Block, Piece, Staging};
pub use team::Team;
pub use layers::{FeedForward, Layer, Linear, Residual, RmsNorm, Sampling};
use std::{
    collections::HashMap,
    io::{self, Read, Seek, SeekFrom},
    rc::Rc,
};

/// Whether the kernels can read weights of this GGUF type (`weight` in `kernels/src/device.rs`).
fn readable(kind: u32) -> bool {
    matches!(kind, 0..=3 | 6..=8 | 10..=14 | 19 | 20 | 30 | 34 | 35 | 40..=43 | 46 | 143 | 130..=134 | EIGHT | SIX) || crate::quant::iq::Kind::from_gguf(kind).is_some()
}

/// Type 14 (Q6_K) as the GPU has it in dense matrices. Its blocks of 210 bytes take 216, so that a lane reads its weights in
/// two loads.
const SIX: u32 = 114;
/// Type 8 (Q8_0) there: for 256 weights, first the eight scales and then the codes.
const EIGHT: u32 = 108;
/// Bytes on the GPU of a tensor. `readable` says for which types there are kernels.
fn bytes(kind: u32, dims: &[u64]) -> io::Result<u64> {
    match kind {
        SIX => Ok(crate::quant::blocks::bytes(14, dims)? / 210 * 216),
        EIGHT => crate::quant::blocks::bytes(8, dims),
        _ => crate::quant::blocks::bytes(kind, dims),
    }
}

/// Clones share a context, stream, staging buffers and allocation pool.
#[derive(Clone)]
pub struct Engine(Rc<Device>);
/// An immutable F32 activation. Cloning shares its allocation.
#[derive(Clone)]
pub struct Vector(Rc<Buffer>);
impl Vector {
    pub fn elements(&self) -> usize {
        self.0.size() / 4
    }
}
#[derive(Clone)]
pub struct Weight {
    buffer: Rc<Buffer>,
    dims: Vec<u64>,
    kind: u32,
}
impl Weight {
    pub fn shape(&self) -> &[u64] {
        &self.dims
    }
    pub fn kind(&self) -> u32 {
        self.kind
    }
    pub fn as_f32(&self) -> io::Result<Vector> {
        if self.kind != 0 {
            return Err(io::Error::other("expected F32 weights"));
        }
        Ok(Vector(self.buffer.clone()))
    }
}
/// Lookup by GGUF name. Models decide which keys correspond to which layers.
pub struct Weights {
    by_name: HashMap<String, Weight>,
    bytes: u64,
}
impl Weights {
    pub fn get(&self, key: &str) -> io::Result<&Weight> {
        self.by_name
            .get(key)
            .ok_or_else(|| io::Error::other(format!("missing resident weight {key}")))
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn count(&self) -> usize {
        self.by_name.len()
    }
}
impl Engine {
    pub fn new(ordinal: i32) -> io::Result<Self> {
        Device::open(ordinal).map(Self)
    }
    pub fn stats(&self) -> Stats {
        self.0.stats()
    }
    /// Starts to time all work on the GPU, or ends that. What it did so far, by component of the model (`Compute::within`).
    pub fn timeline(&self, on: bool) -> io::Result<Vec<Spent>> {
        self.0.timeline(on)
    }
    /// Whether `timeline` is on.
    pub fn is_timed(&self) -> bool {
        self.0.is_timed()
    }
    pub(crate) fn component(&self, name: &'static str) -> &'static str {
        self.0.component(name)
    }
    pub fn synchronize(&self) -> io::Result<()> {
        self.0.sync()
    }
    /// `synchronize`, and freed memory goes back to the system. The bytes that are free then, in large pieces.
    pub fn trim(&self) -> io::Result<u64> {
        self.0.trim()
    }
    pub fn available_bytes(&self) -> io::Result<u64> {
        self.0.unused().map(|(free, kept, _)| free + kept)
    }
    /// All bytes of the card.
    pub fn total_bytes(&self) -> io::Result<u64> {
        self.0.unused().map(|u| u.2)
    }
    fn check(&self, b: &Buffer) -> io::Result<()> {
        if !b.belongs(&self.0) {
            return Err(io::Error::other("buffer belongs to another CUDA engine"));
        }
        Ok(())
    }
    fn output(&self, len: usize) -> io::Result<Vector> {
        let bytes = len
            .checked_mul(4)
            .ok_or_else(|| io::Error::other("vector size overflow"))?;
        Ok(Vector(Rc::new(self.0.allocate(bytes, true)?)))
    }
    pub fn upload(&self, x: &[f32]) -> io::Result<Vector> {
        Ok(Vector(Rc::new(self.0.upload(&mut driver::Values(x, |v: &f32| v.to_ne_bytes()), size_of_val(x), true)?)))
    }
    /// The same for values that stay for many passes.
    pub(crate) fn keep(&self, x: &[f32]) -> io::Result<Vector> {
        Ok(Vector(Rc::new(self.0.upload(&mut driver::Values(x, |v: &f32| v.to_ne_bytes()), size_of_val(x), false)?)))
    }
    pub fn download(&self, x: &Vector) -> io::Result<Vec<f32>> {
        self.check(&x.0)?;
        self.0.read(&x.0)
    }
    pub fn load(&self, input: &mut (impl Read + Seek), t: &Tensor) -> io::Result<Weight> {
        // `Linear` checks the size of an EXL3 matrix.
        if crate::quant::exl3::k2_from_type_id(t.kind).is_none()
            && crate::quant::blocks::bytes(t.kind, &t.dims)? != t.bytes
        {
            return Err(io::Error::other("invalid payload size"));
        }
        input.seek(SeekFrom::Start(t.offset))?;
        let buffer = Rc::new(self.0.upload(
            input,
            usize::try_from(t.bytes).map_err(io::Error::other)?,
            false,
        )?);
        Ok(Weight {
            buffer,
            dims: t.dims.clone(),
            kind: t.kind,
        })
    }
    /// A dense matrix, in the layout that its kernels read fastest.
    pub(crate) fn matrix(&self, kind: u32, dims: Vec<u64>, data: Vec<u8>) -> io::Result<Weight> {
        let cols = dims.first().and_then(|&n| u32::try_from(n).ok()).unwrap_or(0);
        let own = match kind {
            8 => EIGHT,
            14 => SIX,
            _ => 0,
        };
        if own == 0 || !ops::tensor_cores(own, cols) || crate::quant::blocks::bytes(kind, &dims)? != data.len() as u64 {
            let t = Tensor { name: String::new(), dims, kind, offset: 0, bytes: data.len() as u64 };
            return self.load(&mut io::Cursor::new(data), &t);
        }
        let mut wide = vec![0; bytes(own, &dims)? as usize];
        if own == SIX {
            for (to, from) in wide.chunks_exact_mut(216).zip(data.chunks_exact(210)) {
                to[..210].copy_from_slice(from);
            }
        } else {
            for (to, from) in wide.chunks_exact_mut(272).zip(data.chunks_exact(272)) {
                let (scales, codes) = to.split_at_mut(16);
                for (i, b) in from.chunks_exact(34).enumerate() {
                    scales[2 * i..][..2].copy_from_slice(&b[..2]);
                    codes[32 * i..][..32].copy_from_slice(&b[2..]);
                }
            }
        }
        let buffer = Rc::new(self.0.upload(&mut &wide[..], wide.len(), false)?);
        Ok(Weight { buffer, dims, kind: own })
    }
    pub fn stage(
        &self,
        input: &mut (impl Read + Seek),
        model: &Model,
        reserve: u64,
    ) -> io::Result<Weights> {
        let budget = self
            .available_bytes()?
            .checked_sub(reserve)
            .ok_or_else(|| io::Error::other("reserve exceeds free VRAM"))?;
        let mut store = Weights {
            by_name: HashMap::new(),
            bytes: 0,
        };
        for i in model.resident(budget) {
            let t = &model.tensors[i];
            if store
                .by_name
                .insert(t.name.clone(), self.load(input, t)?)
                .is_some()
            {
                return Err(io::Error::other("duplicate tensor name"));
            }
            store.bytes += t.bytes;
        }
        Ok(store)
    }
    fn transform(
        &self,
        x: &Vector,
        b: &Vector,
        width: usize,
        op: u32,
        eps: f32,
    ) -> io::Result<Vector> {
        self.check(&x.0)?;
        self.check(&b.0)?;
        let (blocks, n) = transform_shape(x.elements(), b.elements(), width, op, eps)?;
        let y = self.output(x.elements())?;
        let (len, others) = (x.elements() as u32, b.elements() as u32);
        self.0.run(Op::Transform { x: &x.0, other: &b.0, out: &y.0, len, others, blocks, n, op, eps })?;
        Ok(y)
    }
    pub fn rms_norm(&self, x: &Vector, gain: &Vector, eps: f32) -> io::Result<Vector> {
        self.transform(x, gain, gain.elements(), 0, eps)
    }
    pub fn rope(&self, x: &Vector, angles: &Vector) -> io::Result<Vector> {
        self.transform(x, angles, angles.elements() * 2, 1, 1.)
    }
    pub fn swiglu(&self, x: &Vector, up: &Vector) -> io::Result<Vector> {
        self.transform(x, up, x.elements(), 2, 0.)
    }
    pub fn add(&self, x: &Vector, residual: &Vector) -> io::Result<Vector> {
        self.transform(x, residual, x.elements(), 3, 0.)
    }
}
fn transform_shape(
    len: usize,
    other: usize,
    width: usize,
    op: u32,
    eps: f32,
) -> io::Result<(u32, u32)> {
    let blocks = rows(len, width)?;
    match op {
        0 if other == width && eps.is_finite() && eps > 0. => Ok((blocks, width as u32)),
        1 | 4 if width.is_multiple_of(2) && other == width / 2 => Ok((blocks, width as u32)),
        2 | 3 if len == other => {
            let n = u32::try_from(len).map_err(io::Error::other)?;
            Ok((n.div_ceil(32), n))
        }
        _ => Err(io::Error::other("invalid transform parameters")),
    }
}

// Host-slice compatibility entry points. Model implementations should keep one Engine.
pub fn stage(input: &mut (impl Read + Seek), model: &Model, reserve: u64) -> io::Result<()> {
    let gpu = Engine::new(0)?;
    let weights = gpu.stage(input, model, reserve)?;
    gpu.synchronize()?;
    println!(
        "Uploaded {}/{} tensors ({} bytes). Remaining tensors stayed on disk.",
        weights.count(),
        model.tensors.len(),
        weights.bytes()
    );
    Ok(())
}
pub fn multiply(input: &mut (impl Read + Seek), t: &Tensor, x: &[f32]) -> io::Result<Vec<f32>> {
    matrix_rows(t, x.len())?;
    let gpu = Engine::new(0)?;
    let layer = Linear::new(gpu.load(input, t)?)?;
    gpu.download(&layer.forward(&gpu, &gpu.upload(x)?)?)
}
pub fn feed_forward(
    input: &mut (impl Read + Seek),
    gate: &Tensor,
    up: &Tensor,
    down: &Tensor,
    x: &[f32],
) -> io::Result<Vec<f32>> {
    let hidden = matrix_rows(gate, x.len())?;
    if matrix_rows(up, x.len())? != hidden {
        return Err(io::Error::other("gate and up widths differ"));
    }
    matrix_rows(down, hidden)?;
    let gpu = Engine::new(0)?;
    let mut load = |t| Linear::new(gpu.load(input, t)?);
    let layer = FeedForward::new(load(gate)?, load(up)?, load(down)?)?;
    gpu.download(&layer.forward(&gpu, &gpu.upload(x)?)?)
}
fn matrix_rows(t: &Tensor, len: usize) -> io::Result<usize> {
    let &[cols, rows] = t.dims.as_slice() else {
        return Err(io::Error::other("expected a matrix"));
    };
    if !crate::gpu::readable(t.kind)
        || cols > u32::MAX as u64
        || rows > i32::MAX as u64
        || len as u64 != cols
        || crate::quant::blocks::bytes(t.kind, &t.dims)? != t.bytes
    {
        return Err(io::Error::other(
            "expected a matching F32, F16, BF16, Q8_0, Q4_K, Q5_K or Q6_K matrix",
        ));
    }
    Ok(rows as usize)
}
/// Each operation acts on contiguous rows of the given width.
pub enum Transform<'a> {
    /// One gain per column.
    RmsNorm { gain: &'a [f32], epsilon: f32 },
    /// Adjacent pairs, with one rotation angle in radians per pair, shared across rows.
    Rope { angles: &'a [f32] },
    /// Input is the gate. The up projection has the same shape.
    SwiGlu { up: &'a [f32] },
}
fn rows(len: usize, width: usize) -> io::Result<u32> {
    if len == 0
        || width == 0
        || width > u32::MAX as usize
        || !len.is_multiple_of(width)
        || len / width > i32::MAX as usize
    {
        return Err(io::Error::other("invalid row shape"));
    }
    Ok((len / width) as u32)
}
pub fn transform(x: &[f32], width: usize, operation: Transform<'_>) -> io::Result<Vec<f32>> {
    let (op, other, eps) = match operation {
        Transform::RmsNorm { gain, epsilon } => (0, gain, epsilon),
        Transform::Rope { angles } => (1, angles, 1.),
        Transform::SwiGlu { up } => (2, up, 0.),
    };
    transform_shape(x.len(), other.len(), width, op, eps)?;
    let gpu = Engine::new(0)?;
    gpu.download(&gpu.transform(&gpu.upload(x)?, &gpu.upload(other)?, width, op, eps)?)
}
/// Query [heads,width], keys and values [heads,tokens,width].
pub fn attention(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    width: usize,
) -> io::Result<Vec<f32>> {
    rows(query.len(), width)?;
    if width > 256
        || keys.len() != values.len()
        || keys.is_empty()
        || !keys.len().is_multiple_of(query.len())
    {
        return Err(io::Error::other("invalid attention cache"));
    }
    let tokens = u32::try_from(keys.len() / query.len()).map_err(io::Error::other)?;
    let gpu = Engine::new(0)?;
    let q = gpu.upload(query)?;
    let k = gpu.upload(keys)?;
    let v = gpu.upload(values)?;
    gpu.download(&gpu.attend(&q, &k.0, &v.0, width, tokens, 0)?)
}

#[cfg(test)]
#[path = "gpu_checks.rs"]
mod checks;
