//! Vulkan compute backend over the shared [`crate::gpu::Device`] abstraction.
#[path = "../../../kernels/src/math.rs"]
mod math;
#[path = "../../../kernels/src/portable.rs"]
mod portable;
#[path = "../../../kernels/src/nucleus.rs"]
mod nucleus;
#[path = "../../../kernels/src/selection.rs"]
mod selection;
#[path = "../../../kernels/src/blocks.rs"]
mod blocks;
mod spirv;
mod units;
mod shader;
mod kernels;
pub mod compute;
mod attention;
mod experts;
mod image;
mod recurrent;
#[allow(unsafe_code)] // Vulkan driver calls and mapped staging memory.
mod driver;
#[cfg(windows)]
#[allow(unsafe_code)]
mod paging;

pub use driver::{Buffer, Device};

pub type Engine = super::standard::Engine<Device>;
pub type Vector = super::standard::Vector<Device>;
pub type Weight = super::standard::Weight<Device>;
pub type Linear = super::layers::Linear<Device>;
pub type Team = super::team::Team<Device>;
pub type LatentCache = super::latent::LatentCache<Device>;
pub type Processor = super::filter::Processor<Device>;
pub(super) type Dispatch<'a> = super::standard::Dispatch<'a, Device>;
pub(super) use crate::quant::blocks::bytes;
pub(super) use super::standard;
pub(super) use super::{Filters, Layer, Sampling, Spent, Stats};

use crate::quant::exl3::Exl3Slice;
use std::{
    io::{self, Read},
    rc::Rc,
};

/// The name of this backend in options and reports.
pub const NAME: &str = "vulkan";

/// Enumerates visible Vulkan compute devices and their capabilities without creating logical devices.
pub(crate) fn probe() -> Vec<super::registry::DeviceInfo> {
    driver::enumerate()
        .into_iter()
        .map(|p| super::registry::DeviceInfo {
            id: 0,
            backend: super::registry::BackendKind::Vulkan,
            ordinal: p.ordinal,
            name: p.name,
            caps: super::registry::Capabilities {
                total_bytes: p.total_bytes,
                tensor_cores: false,
                fp8: false,
                timed: p.timed,
                exl3: true,
                peer_copy: p.peer_copy,
            },
        })
        .collect()
}

pub(super) fn readable(kind: u32) -> bool {
    matches!(kind, 0..=3 | 6..=8 | 10..=14 | 23 | 30 | 41)
}

impl super::Buffer<Device> for Buffer {
    fn size(&self) -> usize {
        Buffer::size(self)
    }
    fn belongs(&self, device: &Rc<Device>) -> bool {
        Buffer::belongs(self, device)
    }
}

impl super::Device for Device {
    type Buffer = Buffer;
    type Event = ();
    type Dense = Exl3Slice;
    const NAME: &'static str = NAME;

    fn open(ordinal: i32) -> io::Result<Rc<Self>> {
        Device::open(ordinal)
    }
    fn open_group(ordinals: &[i32]) -> io::Result<Vec<Rc<Self>>> {
        Device::open_group(ordinals)
    }
    fn peer_mode(a: &Rc<Self>, b: &Rc<Self>) -> super::peer::PeerMode {
        if a.same_group(b) {
            super::peer::PeerMode::Direct
        } else {
            super::peer::PeerMode::Staged
        }
    }
    fn readable(kind: u32) -> bool {
        readable(kind)
    }
    fn stats(&self) -> Stats {
        Device::stats(self)
    }
    fn sync(&self) -> io::Result<()> {
        Device::sync(self)
    }
    fn available_bytes(&self) -> io::Result<u64> {
        Device::available_bytes(self)
    }
    fn total_bytes(&self) -> io::Result<u64> {
        Device::total_bytes(self)
    }
    fn limit(&self, bytes: u64) {
        Device::limit(self, bytes);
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
        let values = Device::read_part(self, b, from, size)?;
        Ok(values.into_iter().flat_map(f32::to_le_bytes).collect())
    }
    fn dispatch(self: &Rc<Self>, call: Dispatch<'_>) -> io::Result<()> {
        Device::dispatch(self, call)
    }
    fn experts(e: &Engine, limit: usize) -> Rc<dyn crate::experts::stores::ExpertStore> {
        Rc::new(experts::Resident::new(limit, Team::from(e.clone())))
    }
    fn kv_stride(format: crate::cpu::kv::Format, width: usize) -> io::Result<usize> {
        use crate::cpu::kv::Format;
        let fits = match format {
            Format::Turbo(_) => width.is_power_of_two() && width >= 8,
            Format::Uniform(_) => width.is_multiple_of(32),
            _ => width > 0,
        };
        if !fits {
            return Err(io::Error::other(format!("K/V format {format:?} does not fit rows of {width}")));
        }
        Ok(4 * kernels::words(format, width))
    }
    fn check_latent(s: &crate::engine::latent::LatentShape) -> io::Result<()> {
        if !s.latent.is_multiple_of(s.turned) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "latents of an unsuitable shape or K/V format"));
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
        use crate::cpu::kv::Format;
        let (width, per) = (out.width as usize, kernels::words(out.format, out.width as usize));
        let lanes = match out.format {
            Format::F32 | Format::F16 => rows as usize * per,
            Format::Uniform(_) => rows as usize * width / 32,
            Format::Turbo(_) => rows as usize,
        };
        let codes = if matches!(out.format, Format::Turbo(_)) { width.min(32) as u32 } else { 0 };
        e.each_into(
            kernels::Shader::Encode(out.format, codes),
            &out.data,
            lanes,
            [&x.0; 3],
            &[out.width, per as u32, to, from * out.width],
        )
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
        let w = width as usize;
        if bias.elements() != ratio as usize * w {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "the bias of the gates does not fit"));
        }
        let n = count as usize * w;
        let mean = e.output(n)?;
        e.each_into(
            kernels::Shader::Pool { gated: true },
            &mean.0,
            n,
            [x, gates, &bias.0],
            &[width, ratio, from],
        )?;
        let keys = e.turn(&e.rms_norm(&mean, gain, eps)?, angles, count as usize, true, w, still as usize, width - still)?;
        e.0.copy(out, 4 * to as usize * w, &keys.0)
    }
    fn latent_attend(
        e: &Engine,
        s: &crate::engine::latent::LatentShape,
        x: &crate::engine::latent::Latents<Vector>,
        q: &Vector,
        cache: &super::state::Stored<Device>,
        keys: Option<&super::state::State<Device>>,
        span: crate::engine::rows::Span,
        start: u32,
        out: &Vector,
    ) -> io::Result<()> {
        attention::latent_attend(e, s, x, q, cache, keys.map(|k| k.buffer()), span, start, out)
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
        let n = standard::rows(x.elements(), per)? as usize * wide;
        if size > wide || bias.is_some_and(|b| b.elements() < size) || base.is_some_and(|b| b.elements() != n) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "rows do not fit an image unit"));
        }
        let params = [compute::small(wide)?, compute::small(size)?, 0, scale.to_bits(), bias.is_some().into(), base.is_some().into()];
        e.each(kernels::Shader::Bend(how as u32), n, [x, bias.unwrap_or(x), base.unwrap_or(x)], &params)
    }
    fn image_look(
        e: &Engine,
        h: crate::vision::encoder::Heads,
        qkv: &Vector,
        turns: &Vector,
    ) -> io::Result<Vector> {
        let width = h.count * h.size;
        let patches = standard::rows(qkv.elements(), 3 * width)? as usize;
        let part = |i: usize| e.columns(qkv, 3 * width, i * width, width);
        let turned = |x: Vector| e.turn(&x, turns, patches, h.near, h.size, 0, compute::small(h.size)?);
        attention::everywhere(e, h, [&turned(part(0)?)?, &turned(part(1)?)?, &part(2)?], patches)
    }
    fn event(self: &Rc<Self>) -> io::Result<()> {
        Ok(())
    }
    fn mark(&self, _e: &()) -> io::Result<()> {
        Ok(())
    }
    fn after(&self, _e: &()) -> io::Result<()> {
        Ok(())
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
        let e = super::standard::Engine(self.clone());
        let (per, from, w) = (pitch / 4, at / 4, width / 4);
        e.each_into(
            kernels::Shader::Columns,
            dst,
            rows * w,
            [src; 3],
            &[w, w, 0, per, from].map(|v| v as u32),
        )
    }
    fn timeline(&self, on: bool) -> io::Result<Vec<Spent>> {
        self.sync()?;
        self.timed.set(on);
        Ok(self.results())
    }
    fn is_timed(&self) -> bool {
        self.timed.get()
    }
    fn part(&self) -> &'static str {
        self.part.get()
    }
    fn component(&self, name: &'static str) -> &'static str {
        self.part.replace(name)
    }
    fn capped(engine: &Engine, x: Vector, cap: f32) -> io::Result<Vector> {
        engine.capped(&x, cap)
    }
    fn new_dense(w: &Weight, _k2: u8) -> io::Result<Exl3Slice> {
        let &[cols, rows] = w.dims.as_slice() else {
            return Err(io::Error::other("EXL3 weight must have rank two"));
        };
        Exl3Slice::dense(cols as usize, rows as usize, w.buffer.size(), [1, 1])
    }
    fn dense_forward(
        dense: &Exl3Slice,
        engine: &Engine,
        w: &Weight,
        x: &Vector,
        _rows: u32,
        cap: f32,
    ) -> io::Result<Vector> {
        let y = engine.exl3(&w.buffer, 0, dense, w.dims[0] as usize, w.dims[1] as usize, x)?;
        if cap > 0. {
            engine.capped(&y, cap)
        } else {
            Ok(y)
        }
    }
}

#[cfg(test)]
mod compute_checks;
