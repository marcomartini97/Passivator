//! Backend-independent, single-queue operations over [`Device`].
//! Both CUDA and Vulkan share this single implementation. Only this module can construct a checked dispatch.
use super::{
    DefaultDevice,
    device::{Buffer, Device},
    layers::Linear,
    options::Sampling,
};
use crate::{
    engine::compute::Activation,
    gguf::{Model, Tensor},
};
use std::{
    collections::HashMap,
    io::{self, Read, Seek, SeekFrom},
    rc::Rc,
};

/// Counters are cumulative except for live and cached storage.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub allocations: u64,
    pub reuses: u64,
    pub live_bytes: usize,
    /// Maximum live storage since creation or the last reset of the peak.
    pub peak_bytes: usize,
    pub cached_bytes: usize,
    pub uploaded: u64,
    pub downloaded: u64,
    pub launches: u64,
}

/// Values that are written as bytes where the GPU copies them from, without a copy in between. Many are shared among threads.
pub(crate) struct Values<'a, T, F>(pub(crate) &'a [T], pub(crate) F);
impl<T: Sync, const N: usize, F: Fn(&T) -> [u8; N] + Sync> Read for Values<'_, T, F> {
    fn read(&mut self, to: &mut [u8]) -> io::Result<usize> {
        const PIECE: usize = 16384;
        let (now, rest) = self.0.split_at(self.0.len().min(to.len() / N));
        let bytes = now.len() * N;
        let put = |to: &mut [u8], from: &[T]| to.as_chunks_mut::<N>().0.iter_mut().zip(from).for_each(|(to, v)| *to = (self.1)(v));
        if now.len() <= 4 * PIECE {
            put(&mut to[..bytes], now);
        } else {
            crate::sys::parallel::chunks(&mut to[..bytes], PIECE * N, |i, to| put(to, &now[i * PIECE..]));
        }
        self.0 = rest;
        Ok(bytes)
    }
}

/// Clones share a device, queue and allocation pool.
pub struct Engine<D: Device = DefaultDevice>(pub(crate) Rc<D>);
impl<D: Device> Clone for Engine<D> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

/// An immutable F32 activation. Cloning shares its allocation.
pub struct Vector<D: Device = DefaultDevice>(pub(crate) Rc<D::Buffer>);
impl<D: Device> Clone for Vector<D> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}
impl<D: Device> Vector<D> {
    pub fn elements(&self) -> usize {
        self.0.size() / 4
    }
}

pub struct Weight<D: Device = DefaultDevice> {
    pub(crate) buffer: Rc<D::Buffer>,
    pub(crate) dims: Vec<u64>,
    pub(crate) kind: u32,
}
impl<D: Device> Clone for Weight<D> {
    fn clone(&self) -> Self {
        Self {
            buffer: self.buffer.clone(),
            dims: self.dims.clone(),
            kind: self.kind,
        }
    }
}
impl<D: Device> Weight<D> {
    pub fn shape(&self) -> &[u64] {
        &self.dims
    }
    pub fn kind(&self) -> u32 {
        self.kind
    }
    pub fn as_f32(&self) -> io::Result<Vector<D>> {
        if self.kind != 0 {
            return Err(io::Error::other("expected F32 weights"));
        }
        Ok(Vector(self.buffer.clone()))
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Map {
    RmsNorm { epsilon: f32 },
    Rope { split: bool, position: f32 },
    SwiGlu { cap: f32 },
    Add,
}

impl Map {
    fn check(self, len: usize, other: usize, width: usize) -> io::Result<u32> {
        let n = rows(len, width)?;
        let valid = match self {
            Self::RmsNorm { epsilon } => other == width && epsilon.is_finite() && epsilon > 0.,
            Self::Rope { position, .. } => width.is_multiple_of(2) && other == width / 2 && position.is_finite(),
            Self::SwiGlu { .. } | Self::Add => len == other,
        };
        if !valid || len > u32::MAX as usize {
            return Err(io::Error::other("invalid transform parameters"));
        }
        Ok(n)
    }
}

pub(crate) enum Pointwise<'a, D: Device> {
    Activate(Activation),
    Multiply(&'a D::Buffer),
    Gated { gate: &'a D::Buffer, each: u32, base: Option<&'a D::Buffer> },
}

/// Typed operations with no driver addresses or argument ABI. Only filtering updates
/// an existing output, after the processor has established exclusive ownership.
pub(crate) enum Command<'a, D: Device> {
    Pointwise { x: &'a D::Buffer, n: u32, op: Pointwise<'a, D> },
    LayerNorm { x: &'a D::Buffer, gain: &'a D::Buffer, bias: &'a D::Buffer, width: u32, rows: u32, eps: f32 },
    Select { x: &'a D::Buffer, count: u32, stripes: u32, options: Sampling },
    Route { scores: &'a D::Buffer, count: u32, used: u32 },
    Expert { bank: &'a Weight<D>, x: &'a D::Buffer, plan: &'a D::Buffer, used: u32, down: bool },
    Combine { x: &'a D::Buffer, plan: &'a D::Buffer, width: u32, used: u32 },
    Adjust { state: &'a D::Buffer, n: u32, last: u32, frequency: f32, presence: f32 },
    Nucleus { work: &'a D::Buffer, n: u32, groups: u32, shift: u32, reduce: bool, temperature: f32, p: f32 },
    Map { x: &'a D::Buffer, other: &'a D::Buffer, width: u32, rows: u32, op: Map },
    Product { w: &'a Weight<D>, x: &'a D::Buffer, cols: u32, rows: u32, batch: u32 },
    Embedding { w: &'a Weight<D>, token: u32, width: u32 },
    Attention { q: &'a D::Buffer, k: &'a D::Buffer, v: &'a D::Buffer, heads: u32, width: u32, tokens: u32, kv_heads: u32 },
}

pub struct Dispatch<'a, D: Device>(pub(super) Command<'a, D>, pub(super) &'a D::Buffer);
impl<'a, D: Device> Dispatch<'a, D> {
    pub(crate) fn parts(self) -> (Command<'a, D>, &'a D::Buffer) {
        (self.0, self.1)
    }
}

impl<D: Device> Engine<D> {
    pub fn new(ordinal: i32) -> io::Result<Self> {
        D::open(ordinal).map(Self)
    }
    pub fn stats(&self) -> Stats {
        self.0.stats()
    }
    pub fn synchronize(&self) -> io::Result<()> {
        self.0.sync()
    }
    pub fn available_bytes(&self) -> io::Result<u64> {
        self.0.available_bytes()
    }
    pub fn total_bytes(&self) -> io::Result<u64> {
        self.0.total_bytes()
    }
    pub fn trim(&self) -> io::Result<u64> {
        self.0.trim()
    }
    pub(crate) fn check(&self, b: &D::Buffer) -> io::Result<()> {
        if !b.belongs(&self.0) {
            return Err(io::Error::other("buffer belongs to another GPU engine"));
        }
        Ok(())
    }
    pub(crate) fn output(&self, len: usize) -> io::Result<Vector<D>> {
        let bytes = len
            .checked_mul(4)
            .ok_or_else(|| io::Error::other("vector size overflow"))?;
        Ok(Vector(Rc::new(self.0.allocate(bytes, true)?)))
    }
    pub fn upload(&self, x: &[f32]) -> io::Result<Vector<D>> {
        let mut reader = Values(x, |v: &f32| v.to_ne_bytes());
        Ok(Vector(Rc::new(self.0.upload(&mut reader, size_of_val(x), true)?)))
    }
    /// Upload values that stay for many passes (non-recycled pool).
    pub(crate) fn keep(&self, x: &[f32]) -> io::Result<Vector<D>> {
        let mut reader = Values(x, |v: &f32| v.to_ne_bytes());
        Ok(Vector(Rc::new(self.0.upload(&mut reader, size_of_val(x), false)?)))
    }
    /// Room for `n` values, which hold anything until a kernel writes them.
    pub(crate) fn vector(&self, n: usize) -> io::Result<Vector<D>> {
        self.output(n)
    }
    /// Values `from..from + n`.
    pub fn part(&self, x: &Vector<D>, from: usize, n: usize) -> io::Result<Vector<D>> {
        self.check(&x.0)?;
        if from == 0 && n == x.elements() {
            return Ok(x.clone());
        }
        let out = self.output(n)?;
        self.0.copy_part(&out.0, 0, &x.0, from * 4, n * 4)?;
        Ok(out)
    }
    /// The first `n` bytes of a buffer.
    pub(crate) fn save_part(&self, b: &D::Buffer, n: usize) -> io::Result<crate::engine::shelf::Bytes> {
        Ok(crate::engine::shelf::Bytes::Ram(self.0.read_bytes(b, 0, n)?))
    }
    pub(crate) fn load_part(&self, b: &D::Buffer, x: &crate::engine::shelf::Bytes, n: usize) -> io::Result<()> {
        if n == 0 {
            Ok(())
        } else {
            let mut reader = x.reader(n)?;
            self.0.write(b, 0, &mut reader, n)
        }
    }
    pub fn download(&self, x: &Vector<D>) -> io::Result<Vec<f32>> {
        self.check(&x.0)?;
        self.0.read(&x.0)
    }
    pub fn load(&self, input: &mut (impl Read + Seek), t: &Tensor) -> io::Result<Weight<D>> {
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

    pub(super) fn dispatch(&self, len: usize, command: Command<'_, D>) -> io::Result<Vector<D>> {
        let y = self.output(len)?;
        self.0.dispatch(Dispatch(command, &y.0))?;
        Ok(y)
    }

    pub(crate) fn transform(&self, x: &Vector<D>, b: &Vector<D>, width: usize, op: Map) -> io::Result<Vector<D>> {
        self.check(&x.0)?;
        self.check(&b.0)?;
        let rows = op.check(x.elements(), b.elements(), width)?;
        self.dispatch(x.elements(), Command::Map { x: &x.0, other: &b.0, width: width as u32, rows, op })
    }

    /// Normalize contiguous rows by their mean and variance, then apply gain and bias.
    pub fn layer_norm(&self, x: &Vector<D>, gain: &Vector<D>, bias: &Vector<D>, eps: f32) -> io::Result<Vector<D>> {
        for v in [x, gain, bias] {
            self.check(&v.0)?;
        }
        let width = gain.elements();
        let rows = rows(x.elements(), width)?;
        if bias.elements() != width || !eps.is_finite() || eps < 0. {
            return Err(io::Error::other("invalid layer normalization parameters"));
        }
        self.dispatch(x.elements(), Command::LayerNorm {
            x: &x.0, gain: &gain.0, bias: &bias.0, width: width as u32, rows, eps,
        })
    }

    fn pointwise(&self, x: &Vector<D>, op: Pointwise<'_, D>) -> io::Result<Vector<D>> {
        self.check(&x.0)?;
        let n = u32::try_from(x.elements()).map_err(io::Error::other)?;
        self.dispatch(x.elements(), Command::Pointwise { x: &x.0, n, op })
    }

    /// Apply a scaled sigmoid or SiLU to each value.
    pub fn activate(&self, x: &Vector<D>, how: Activation) -> io::Result<Vector<D>> {
        self.pointwise(x, Pointwise::Activate(how))
    }

    /// The product value by value.
    pub fn hadamard(&self, x: &Vector<D>, y: &Vector<D>) -> io::Result<Vector<D>> {
        self.check(&y.0)?;
        if x.elements() != y.elements() {
            return Err(io::Error::other("factors of different sizes"));
        }
        self.pointwise(x, Pointwise::Multiply(&*y.0))
    }

    /// Multiply each contiguous group of values by a sigmoid gate, then add an optional residual.
    pub fn gated(&self, base: Option<&Vector<D>>, x: &Vector<D>, gate: &Vector<D>) -> io::Result<Vector<D>> {
        self.check(&gate.0)?;
        let each = rows(x.elements(), gate.elements())?;
        if let Some(base) = base {
            self.check(&base.0)?;
            if base.elements() != x.elements() {
                return Err(io::Error::other("residual size mismatch"));
            }
        }
        self.pointwise(x, Pointwise::Gated { gate: &gate.0, each, base: base.map(|b| &*b.0) })
    }

    pub fn rms_norm(&self, x: &Vector<D>, gain: &Vector<D>, epsilon: f32) -> io::Result<Vector<D>> {
        self.transform(x, gain, gain.elements(), Map::RmsNorm { epsilon })
    }
    pub fn rope(&self, x: &Vector<D>, angles: &Vector<D>) -> io::Result<Vector<D>> {
        self.transform(x, angles, angles.elements() * 2, Map::Rope { split: false, position: 1. })
    }
    pub fn swiglu(&self, x: &Vector<D>, up: &Vector<D>) -> io::Result<Vector<D>> {
        self.transform(x, up, x.elements(), Map::SwiGlu { cap: 0. })
    }
    pub fn add(&self, x: &Vector<D>, residual: &Vector<D>) -> io::Result<Vector<D>> {
        self.transform(x, residual, x.elements(), Map::Add)
    }

    fn matrix_shape(&self, w: &Weight<D>) -> io::Result<(u32, u32)> {
        self.check(&w.buffer)?;
        let &[cols, rows] = w.shape() else {
            return Err(io::Error::other("expected a matrix"));
        };
        if !D::readable(w.kind) || cols > u32::MAX as u64 || rows > i32::MAX as u64
            || D::bytes(w.kind, &w.dims)? > w.buffer.size() as u64
        {
            return Err(io::Error::other("unsupported or short matrix"));
        }
        Ok((cols as u32, rows as u32))
    }

    pub(crate) fn product(&self, w: &Weight<D>, x: &Vector<D>) -> io::Result<Vector<D>> {
        let (cols, height) = self.matrix_shape(w)?;
        self.check(&x.0)?;
        let batch = rows(x.elements(), cols as usize)?;
        let count = (batch as usize).checked_mul(height as usize).ok_or_else(|| io::Error::other("too many outputs"))?;
        self.dispatch(count, Command::Product { w, x: &x.0, cols, rows: height, batch })
    }

    pub(crate) fn embedding(&self, w: &Weight<D>, token: u32) -> io::Result<Vector<D>> {
        let (width, height) = self.matrix_shape(w)?;
        if token >= height {
            return Err(io::Error::other("token outside vocabulary"));
        }
        self.dispatch(width as usize, Command::Embedding { w, token, width })
    }

    // kv_heads == 0 denotes the head-major host compatibility layout.
    pub(super) fn attend(
        &self,
        query: &Vector<D>,
        keys: &D::Buffer,
        values: &D::Buffer,
        width: usize,
        tokens: u32,
        kv_heads: u32,
    ) -> io::Result<Vector<D>> {
        let heads = rows(query.elements(), width)?;
        self.check(&query.0)?;
        self.check(keys)?;
        self.check(values)?;
        let count = if kv_heads == 0 { heads } else { kv_heads };
        let need = (tokens as usize).checked_mul(count as usize).and_then(|n| n.checked_mul(width * 4));
        if width > 256 || !heads.is_multiple_of(count) || tokens == 0
            || need.is_none_or(|n| n > keys.size() || n > values.size())
        {
            return Err(io::Error::other("incompatible attention dimensions"));
        }
        self.dispatch(query.elements(), Command::Attention {
            q: &query.0, k: keys, v: values, heads, width: width as u32, tokens, kv_heads,
        })
    }
}

/// A composable single-input layer. State such as KV history belongs to the sequence.
pub trait Layer<D: Device = DefaultDevice> {
    fn forward(&self, engine: &Engine<D>, x: &Vector<D>) -> io::Result<Vector<D>>;
}

pub struct FeedForward<D: Device = DefaultDevice> {
    gate: Linear<D>,
    up: Linear<D>,
    down: Linear<D>,
}
impl<D: Device> FeedForward<D> {
    pub fn new(gate: Linear<D>, up: Linear<D>, down: Linear<D>) -> io::Result<Self> {
        if gate.input_width() != up.input_width()
            || gate.output_width() != up.output_width()
            || down.input_width() != gate.output_width()
        {
            return Err(io::Error::other("incompatible projections"));
        }
        Ok(Self { gate, up, down })
    }
}
impl<D: Device> Layer<D> for FeedForward<D> {
    fn forward(&self, e: &Engine<D>, x: &Vector<D>) -> io::Result<Vector<D>> {
        let g = self.gate.forward(e, x)?;
        let u = self.up.forward(e, x)?;
        let h = e.swiglu(&g, &u)?;
        self.down.forward(e, &h)
    }
}
pub struct RmsNorm<D: Device = DefaultDevice> {
    pub gain: Vector<D>,
    pub epsilon: f32,
}
impl<D: Device> Layer<D> for RmsNorm<D> {
    fn forward(&self, e: &Engine<D>, x: &Vector<D>) -> io::Result<Vector<D>> {
        e.rms_norm(x, &self.gain, self.epsilon)
    }
}
pub struct Residual<L>(pub L);
impl<D: Device, L: Layer<D>> Layer<D> for Residual<L> {
    fn forward(&self, e: &Engine<D>, x: &Vector<D>) -> io::Result<Vector<D>> {
        e.add(x, &self.0.forward(e, x)?)
    }
}

pub fn multiply(input: &mut (impl Read + Seek), t: &Tensor, x: &[f32]) -> io::Result<Vec<f32>> {
    multiply_on::<DefaultDevice>(0, input, t, x)
}

/// Run a single matrix on a selected device.
pub fn multiply_on<D: Device>(ordinal: i32, input: &mut (impl Read + Seek), t: &Tensor, x: &[f32]) -> io::Result<Vec<f32>> {
    matrix_rows::<D>(t, x.len())?;
    let gpu = Engine::<D>::new(ordinal)?;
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
    feed_forward_on::<DefaultDevice>(0, input, gate, up, down, x)
}

/// Run a single feed-forward layer on a selected device.
pub fn feed_forward_on<D: Device>(
    ordinal: i32,
    input: &mut (impl Read + Seek),
    gate: &Tensor,
    up: &Tensor,
    down: &Tensor,
    x: &[f32],
) -> io::Result<Vec<f32>> {
    let hidden = matrix_rows::<D>(gate, x.len())?;
    if matrix_rows::<D>(up, x.len())? != hidden {
        return Err(io::Error::other("gate and up widths differ"));
    }
    matrix_rows::<D>(down, hidden)?;
    let gpu = Engine::<D>::new(ordinal)?;
    let mut load = |t| Linear::new(gpu.load(input, t)?);
    let layer = FeedForward::new(load(gate)?, load(up)?, load(down)?)?;
    gpu.download(&layer.forward(&gpu, &gpu.upload(x)?)?)
}
fn matrix_rows<D: Device>(t: &Tensor, len: usize) -> io::Result<usize> {
    let &[cols, rows] = t.dims.as_slice() else {
        return Err(io::Error::other("expected a matrix"));
    };
    if !D::readable(t.kind) {
        return Err(io::Error::new(io::ErrorKind::Unsupported, format!("unsupported matrix type {}", t.kind)));
    }
    if cols > u32::MAX as u64
        || rows > i32::MAX as u64
        || len as u64 != cols
        || crate::quant::blocks::bytes(t.kind, &t.dims)? != t.bytes
    {
        return Err(io::Error::other(
            "matrix dimensions, input width or payload size do not match",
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
pub(crate) fn rows(len: usize, width: usize) -> io::Result<u32> {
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
    transform_on::<DefaultDevice>(x, width, operation)
}
pub fn transform_on<D: Device>(x: &[f32], width: usize, operation: Transform<'_>) -> io::Result<Vec<f32>> {
    let (op, other) = match operation {
        Transform::RmsNorm { gain, epsilon } => (Map::RmsNorm { epsilon }, gain),
        Transform::Rope { angles } => (Map::Rope { split: false, position: 1. }, angles),
        Transform::SwiGlu { up } => (Map::SwiGlu { cap: 0. }, up),
    };
    op.check(x.len(), other.len(), width)?;
    let gpu = Engine::<D>::new(0)?;
    gpu.download(&gpu.transform(&gpu.upload(x)?, &gpu.upload(other)?, width, op)?)
}
/// Query [heads,width], keys and values [heads,tokens,width].
pub fn attention(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    width: usize,
) -> io::Result<Vec<f32>> {
    attention_on::<DefaultDevice>(query, keys, values, width)
}
pub fn attention_on<D: Device>(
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
    let gpu = Engine::<D>::new(0)?;
    let q = gpu.upload(query)?;
    let k = gpu.upload(keys)?;
    let v = gpu.upload(values)?;
    gpu.download(&gpu.attend(&q, &k.0, &v.0, width, tokens, 0)?)
}

/// Lookup by GGUF name. Models decide which keys correspond to which layers.
pub struct Weights<D: Device = DefaultDevice> {
    by_name: HashMap<String, Weight<D>>,
    bytes: u64,
}
impl<D: Device> Weights<D> {
    pub fn get(&self, key: &str) -> io::Result<&Weight<D>> {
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
impl<D: Device> Engine<D> {
    pub fn stage(
        &self,
        input: &mut (impl Read + Seek),
        model: &Model,
        reserve: u64,
    ) -> io::Result<Weights<D>> {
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
}

// Host-slice compatibility entry points. Model implementations should keep one Engine.
pub fn stage(input: &mut (impl Read + Seek), model: &Model, reserve: u64) -> io::Result<()> {
    stage_on::<DefaultDevice>(0, input, model, reserve)
}

pub fn stage_on<D: Device>(ordinal: i32, input: &mut (impl Read + Seek), model: &Model, reserve: u64) -> io::Result<()> {
    let gpu = Engine::<D>::new(ordinal)?;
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

impl<D: Device> Engine<D> {
    pub fn sample(&self, scores: &Vector<D>, options: Sampling) -> io::Result<u32> {
        Ok(self.sample_each(&[(scores, options)])?[0])
    }
    /// These vectors one after the other, in a new one.
    pub(crate) fn join(&self, parts: &[Vector<D>]) -> io::Result<Vector<D>> {
        let len = parts.iter().try_fold(0usize, |n, x| n.checked_add(x.elements()))
            .ok_or_else(|| io::Error::other("vector size overflow"))?;
        let (joined, mut at) = (self.output(len)?, 0);
        for x in parts {
            self.check(&x.0)?;
            self.0.copy(&joined.0, 4 * at, &x.0)?;
            at += x.elements();
        }
        Ok(joined)
    }
    /// A token from each of these scores. All of them come back to the host together.
    pub fn sample_each(&self, all: &[(&Vector<D>, Sampling)]) -> io::Result<Vec<u32>> {
        let mut results = Vec::with_capacity(all.len());
        for (scores, Sampling { temperature, seed }) in all {
            self.check(&scores.0)?;
            let (temperature, seed) = (*temperature, *seed);
            if scores.elements() > 1 << 24 || !temperature.is_finite() || temperature < 0. {
                return Err(io::Error::other("invalid vocabulary size or temperature"));
            }
            let n = scores.elements() as u32;
            let groups = n.div_ceil(128).min(1024);
            let options = Sampling { temperature, seed };
            let scratch = self.dispatch(groups as usize * 2, Command::Select {
                x: &scores.0, count: n, stripes: groups, options,
            })?;
            results.push(self.dispatch(1, Command::Select {
                x: &scratch.0, count: groups, stripes: 0, options,
            })?);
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
