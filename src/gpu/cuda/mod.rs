//! CUDA backend over the shared [`crate::gpu::Device`] abstraction.
#[allow(unsafe_code)] // Calls of the CUDA driver.
mod driver;
mod exl3;
pub(crate) mod relay;
#[allow(unsafe_code)] // Kernel launches, each checked.
mod ops;
pub mod compute;
pub mod rows;
mod image;

use crate::gguf::Tensor;
pub use driver::{Buffer, Device};
pub(crate) use exl3::{Bank, Block, Piece, Staging};

pub type Engine = super::standard::Engine<Device>;
pub type Vector = super::standard::Vector<Device>;
pub type Weight = super::standard::Weight<Device>;
pub type Linear = super::layers::Linear<Device>;
pub type Team = super::team::Team<Device>;
pub type LatentCache = super::latent::LatentCache<Device>;
pub type Processor = super::filter::Processor<Device>;
pub(super) type Dispatch<'a> = super::standard::Dispatch<'a, Device>;
pub(super) use super::standard::{self, rows, rows as shape_rows};
pub(super) use super::{Filters, Layer, Sampling, Spent, Stats, Work};

use std::{
    io::{self, Read},
    rc::Rc,
};

/// The name of this backend in options and reports.
pub const NAME: &str = "cuda";

/// Enumerates visible CUDA devices and their capabilities without creating contexts.
pub(crate) fn probe() -> Vec<super::registry::DeviceInfo> {
    driver::enumerate()
        .into_iter()
        .map(|p| super::registry::DeviceInfo {
            id: 0,
            backend: super::registry::BackendKind::Cuda,
            ordinal: p.ordinal,
            name: p.name,
            caps: super::registry::Capabilities {
                total_bytes: p.total_bytes,
                tensor_cores: p.tensor_cores,
                fp8: p.fp8,
                timed: true,
                exl3: true,
                peer_copy: true,
            },
        })
        .collect()
}

/// Whether the kernels can read weights of this GGUF type (`weight` in `kernels/src/device.rs`).
pub(super) fn readable(kind: u32) -> bool {
    matches!(
        kind,
        0..=3 | 6..=8 | 10..=14 | 19 | 20 | 30 | 34 | 35 | 40..=43 | 46 | 143 | 130..=134 | EIGHT | SIX
    ) || crate::quant::iq::Kind::from_gguf(kind).is_some()
}

/// Type 14 (Q6_K) as the GPU has it in dense matrices. Its blocks of 210 bytes take 216, so that a lane reads its weights in
/// two loads.
pub(super) const SIX: u32 = 114;
/// Type 8 (Q8_0) there: for 256 weights, first the eight scales and then the codes.
pub(super) const EIGHT: u32 = 108;
/// Bytes on the GPU of a tensor. `readable` says for which types there are kernels.
pub(super) fn bytes(kind: u32, dims: &[u64]) -> io::Result<u64> {
    match kind {
        SIX => Ok(crate::quant::blocks::bytes(14, dims)? / 210 * 216),
        EIGHT => crate::quant::blocks::bytes(8, dims),
        _ => crate::quant::blocks::bytes(kind, dims),
    }
}

impl super::Buffer<Device> for Buffer {
    fn size(&self) -> usize {
        Buffer::size(self)
    }
    fn belongs(&self, device: &Rc<Device>) -> bool {
        Buffer::belongs(self, device)
    }
    fn mirror(
        &self,
        d: &Rc<Device>,
        make: impl FnOnce() -> io::Result<Rc<Buffer>>,
    ) -> io::Result<Rc<Buffer>> {
        Buffer::mirror(self, d, make)
    }
}

impl super::Device for Device {
    type Buffer = Buffer;
    type Event = driver::Event;
    type Dense = exl3::Dense;
    const NAME: &'static str = NAME;

    fn open(ordinal: i32) -> io::Result<Rc<Self>> {
        Device::open(ordinal)
    }
    fn peer_mode(_a: &Rc<Self>, _b: &Rc<Self>) -> super::peer::PeerMode {
        super::peer::PeerMode::Direct
    }
    fn readable(kind: u32) -> bool {
        readable(kind)
    }
    fn bytes(kind: u32, dims: &[u64]) -> io::Result<u64> {
        bytes(kind, dims)
    }
    fn stats(&self) -> Stats {
        Device::stats(self)
    }
    fn sync(&self) -> io::Result<()> {
        Device::sync(self)
    }
    fn available_bytes(&self) -> io::Result<u64> {
        self.unused().map(|(free, kept, _)| free + kept)
    }
    fn total_bytes(&self) -> io::Result<u64> {
        self.unused().map(|u| u.2)
    }
    fn limit(&self, bytes: u64) {
        self.limit.set(bytes);
    }
    fn free_bytes(&self) -> io::Result<u64> {
        self.unused().map(|u| u.0)
    }
    fn spare(&self) -> io::Result<u64> {
        Device::spare(self)
    }
    fn trim(&self) -> io::Result<u64> {
        Device::trim(self)
    }
    fn allocate(self: &Rc<Self>, size: usize, recycle: bool) -> io::Result<Buffer> {
        Device::allocate(self, size, recycle)
    }
    fn upload(self: &Rc<Self>, mut input: &mut dyn Read, size: usize, recycle: bool) -> io::Result<Buffer> {
        Device::upload(self, &mut input, size, recycle)
    }
    fn copy(&self, dst: &Buffer, offset: usize, src: &Buffer) -> io::Result<()> {
        Device::copy(self, dst, offset, src)
    }
    fn copy_part(&self, dst: &Buffer, to: usize, src: &Buffer, from: usize, size: usize) -> io::Result<()> {
        Device::copy_part(self, dst, to, src, from, size)
    }
    fn write(&self, dst: &Buffer, at: usize, mut input: &mut dyn Read, size: usize) -> io::Result<()> {
        Device::write(self, dst, at, &mut input, size)
    }
    fn read(&self, b: &Buffer) -> io::Result<Vec<f32>> {
        Device::read(self, b)
    }
    fn read_bytes(&self, b: &Buffer, from: usize, size: usize) -> io::Result<Vec<u8>> {
        let mut out = Vec::with_capacity(size);
        Device::read_part(self, b, from, size, |x| out.extend_from_slice(x))?;
        Ok(out)
    }
    fn dispatch(self: &Rc<Self>, call: Dispatch<'_>) -> io::Result<()> {
        Device::dispatch(self, call)
    }
    fn experts(e: &Engine, limit: usize) -> Rc<dyn crate::experts::stores::ExpertStore> {
        Rc::new(compute::Cuda::new(e, limit))
    }
    fn kv_stride(format: crate::cpu::kv::Format, width: usize) -> io::Result<usize> {
        use crate::cpu::kv::Format;
        let fits = match format {
            Format::F32 => width > 0,
            Format::Turbo(bits) => (1..=4).contains(&bits) && width.is_power_of_two() && width >= 32,
            Format::Uniform(bits) => (2..=8).contains(&bits) && width.is_multiple_of(32),
            Format::F16 => width.is_multiple_of(32),
        };
        if !fits || width == 0 || width > 256 {
            return Err(io::Error::other(format!("no kernel for K/V format {format:?} and heads of {width}")));
        }
        Ok(format.bytes(width))
    }
    fn check_latent(s: &crate::engine::latent::LatentShape) -> io::Result<()> {
        if (s.latent, s.turned) != (ops::LATENT, 64) || !s.heads.is_multiple_of(4) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "no kernel for latents of this shape"));
        }
        Ok(())
    }
    fn kv_store(
        e: &Engine,
        x: &Vector,
        from: u32,
        out: &super::state::Stored<Device>,
        to: u32,
        rows: u32,
    ) -> io::Result<()> {
        e.0.run(ops::Op::KvStore { x: &x.0, from, out, to, rows })
    }
    fn gated_pool(
        e: &Engine,
        x: &Buffer,
        gates: &Buffer,
        from: u32,
        bias: &Vector,
        gain: &Vector,
        angles: &Vector,
        out: &Buffer,
        to: u32,
        count: u32,
        width: u32,
        still: u32,
        ratio: u32,
        eps: f32,
    ) -> io::Result<()> {
        e.0.run(ops::Op::GatedPool {
            x, gates, from, bias: &bias.0, gain: &gain.0, angles: &angles.0, out, to, count, width, still, ratio, eps,
        })
    }
    fn latent_attend(
        e: &Engine,
        s: &crate::engine::latent::LatentShape,
        x: &crate::engine::latent::Latents<Vector>,
        turns: &Vector,
        cache: &super::state::Stored<Device>,
        keys: Option<&super::state::State<Device>>,
        span: crate::engine::rows::Span,
        start: u32,
        out: &Vector,
    ) -> io::Result<()> {
        use rows::{Choice, Search};
        for (from, end, indexed) in s.runs(start, start + span.rows) {
            let (at, rows) = (span.at + from - start, end - from);
            let choice = match (s.index, &x.index, keys) {
                (Some(i), Some(k), Some(keys)) if indexed => {
                    let search = Search {
                        q: &k.q, weights: Some(&k.weights), keys, heads: i.heads, width: i.width, top: i.top, ratio: i.ratio, apart: true,
                    };
                    if search.listed(from, end) {
                        let (indices, top) = search.list(e, crate::engine::rows::Span { at, rows }, from)?;
                        Some(Choice::List { indices, top })
                    } else {
                        let count = (end - 1) / i.ratio;
                        let (scores, cuts) = (e.output(rows as usize * count as usize)?, e.output(2 * rows as usize)?);
                        search.scores(e, None, &scores, (at, from, rows, count))?;
                        e.0.run(ops::Op::IndexCut { scores: &scores.0, out: &cuts.0, tokens: count, top: i.top, rows })?;
                        Some(Choice::Scores { scores, cuts, count })
                    }
                }
                _ => None,
            };
            let sparse = choice.as_ref().map(|c| c.keys(s.index.map_or(1, |i| i.ratio), false));
            e.0.run(ops::Op::LatentAttend {
                q: &x.q.0, near: &x.near.0, angles: &turns.0, cache, sinks: &x.sinks.0, sparse, out: &out.0,
                heads: s.heads, apart: s.head, at, start: from, rows, window: s.window,
            })?;
        }
        Ok(())
    }
    fn image_unit(
        e: &Engine,
        x: &Vector,
        size: usize,
        wide: usize,
        how: crate::vision::encoder::Bend,
        scale: f32,
        bias: Option<&Vector>,
        base: Option<&Vector>,
    ) -> io::Result<Vector> {
        let per = if how == crate::vision::encoder::Bend::Gated { 2 * size } else { size };
        let n = shape_rows(x.elements(), per)?;
        let out = if size == wide && how != crate::vision::encoder::Bend::Gated && Rc::strong_count(&x.0) == 1 {
            x.clone()
        } else {
            e.output(n as usize * wide)?
        };
        let bias = bias.map(|b| &*b.0);
        let base = base.map(|b| &*b.0);
        e.0.run(ops::Op::ImageUnit {
            x: &x.0, bias, base, out: &out.0, size: size as u32, wide: wide as u32, rows: n, how, scale,
        })?;
        Ok(out)
    }
    fn image_look(
        e: &Engine,
        h: crate::vision::encoder::Heads,
        qkv: &Vector,
        turns: &Vector,
    ) -> io::Result<Vector> {
        let width = h.count * h.size;
        let patches = shape_rows(qkv.elements(), 3 * width)?;
        let (heads, size, panels) = (h.count as u32, h.size as u32, patches.div_ceil(64) * 8);
        let groups = ops::image_groups(size, patches, panels)?;
        let out = e.output(patches as usize * width)?;
        let sheet = || e.output((heads * panels * groups * 32) as usize);
        let of = [sheet()?, sheet()?, sheet()?];
        let to = of.each_ref().map(|v| &*v.0);
        e.0.run(ops::Op::ImageHeads { qkv: &qkv.0, turns: &turns.0, to, heads, size, patches, panels, near: h.near })?;
        e.0.run(ops::Op::ImageAttend { of: to, out: &out.0, heads, size, patches, panels })?;
        Ok(out)
    }
    fn event(self: &Rc<Self>) -> io::Result<driver::Event> {
        Device::event(self)
    }
    fn mark(&self, e: &driver::Event) -> io::Result<()> {
        Device::mark(self, e)
    }
    fn after(&self, e: &driver::Event) -> io::Result<()> {
        Device::after(self, e)
    }
    fn copy_between(&self, dst: &Buffer, src: &Buffer) -> io::Result<()> {
        Device::copy_between(self, dst, src)
    }
    fn copy_columns(
        self: &Rc<Self>,
        dst: &Buffer,
        pitch: usize,
        at: usize,
        src: &Buffer,
        width: usize,
        rows: usize,
    ) -> io::Result<()> {
        Device::copy_columns(self, dst, pitch, at, src, width, rows)
    }
    fn timeline(&self, on: bool) -> io::Result<Vec<Spent>> {
        Device::timeline(self, on)
    }
    fn is_timed(&self) -> bool {
        Device::is_timed(self)
    }
    fn part(&self) -> &'static str {
        Device::part(self)
    }
    fn component(&self, name: &'static str) -> &'static str {
        Device::component(self, name)
    }
    fn matrix(engine: &Engine, kind: u32, dims: Vec<u64>, data: Vec<u8>) -> io::Result<Weight> {
        engine.matrix(kind, dims, data)
    }
    fn matmul(engine: &Engine, w: &Weight, x: &Vector, rows: u32) -> io::Result<Vector> {
        if rows > 1 || ops::tensor_cores(w.kind, w.dims[0] as u32) {
            return engine.matmul(w, x, rows);
        }
        engine.product(w, x)
    }
    fn matmul_each(engine: &Engine, ws: &[&Weight], x: &Vector, rows: u32) -> io::Result<Vec<Vector>> {
        engine.matmul_each(ws, x, rows)
    }
    fn capped(engine: &Engine, x: Vector, cap: f32) -> io::Result<Vector> {
        engine.capped(x, cap)
    }
    fn new_dense(w: &Weight, k2: u8) -> io::Result<exl3::Dense> {
        exl3::Dense::new(w, k2)
    }
    fn dense_forward(
        dense: &exl3::Dense,
        engine: &Engine,
        _w: &Weight,
        x: &Vector,
        rows: u32,
        cap: f32,
    ) -> io::Result<Vector> {
        dense.forward(engine, x, rows, cap)
    }
}

impl Engine {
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
}

#[cfg(test)]
mod checks;
