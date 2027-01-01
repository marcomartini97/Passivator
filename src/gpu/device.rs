//! Backend device abstraction shared by CUDA and Vulkan.
use super::{
    profile::Spent,
    standard::{Dispatch, Engine, Stats, Vector, Weight},
    state::{State, Stored},
};
use crate::{
    cpu::kv::Format,
    engine::{
        latent::{LatentShape, Latents},
        rows::Span,
    },
    gguf::Tensor,
    vision::encoder::{Bend, Heads},
};
use std::{
    io::{self, Read},
    rc::Rc,
};

/// A device buffer owned by a [`Device`].
pub trait Buffer<D: Device> {
    fn size(&self) -> usize;
    fn belongs(&self, device: &Rc<D>) -> bool;
    /// A cached copy of this buffer on another device `d`, created by `make` if absent.
    fn mirror(
        &self,
        _d: &Rc<D>,
        make: impl FnOnce() -> io::Result<Rc<D::Buffer>>,
    ) -> io::Result<Rc<D::Buffer>> {
        make()
    }
}

/// A single-queue GPU backend that executes typed [`Dispatch`] commands and
/// supports multi-GPU teams and packed linear layers.
pub trait Device: Sized {
    type Buffer: Buffer<Self>;
    type Event;
    type Dense;

    /// The name of this backend in options and reports.
    const NAME: &'static str;

    fn open(ordinal: i32) -> io::Result<Rc<Self>>;
    /// Opens several same-backend GPUs together so backends that require a shared logical
    /// device for direct peer transfers (e.g. Vulkan `VK_KHR_device_group`) can group them.
    fn open_group(ordinals: &[i32]) -> io::Result<Vec<Rc<Self>>> {
        ordinals.iter().map(|&o| Self::open(o)).collect()
    }
    /// Whether transfers between `a` and `b` use direct peer copies or host staging.
    fn peer_mode(_a: &Rc<Self>, _b: &Rc<Self>) -> super::peer::PeerMode {
        super::peer::PeerMode::Staged
    }
    fn readable(kind: u32) -> bool;
    fn bytes(kind: u32, dims: &[u64]) -> io::Result<u64> {
        crate::quant::blocks::bytes(kind, dims)
    }

    fn stats(&self) -> Stats;
    fn sync(&self) -> io::Result<()>;
    fn available_bytes(&self) -> io::Result<u64>;
    fn total_bytes(&self) -> io::Result<u64>;
    fn trim(&self) -> io::Result<u64>;

    /// The most bytes that all buffers here may take from now on, beside the few that the driver needs itself. All that count free
    /// bytes respect it.
    fn limit(&self, bytes: u64);

    /// Free bytes outside the allocator pool. Defaults to `available_bytes`.
    fn free_bytes(&self) -> io::Result<u64> {
        self.available_bytes()
    }
    /// Pooled bytes that can be reused for large allocations.
    fn spare(&self) -> io::Result<u64> {
        Ok(0)
    }

    fn allocate(self: &Rc<Self>, size: usize, recycle: bool) -> io::Result<Self::Buffer>;
    fn upload(
        self: &Rc<Self>,
        input: &mut dyn Read,
        size: usize,
        recycle: bool,
    ) -> io::Result<Self::Buffer>;
    fn copy(&self, dst: &Self::Buffer, offset: usize, src: &Self::Buffer) -> io::Result<()>;
    fn copy_part(
        &self,
        dst: &Self::Buffer,
        to: usize,
        src: &Self::Buffer,
        from: usize,
        size: usize,
    ) -> io::Result<()>;
    fn write(
        &self,
        dst: &Self::Buffer,
        at: usize,
        input: &mut dyn Read,
        size: usize,
    ) -> io::Result<()>;
    fn read(&self, b: &Self::Buffer) -> io::Result<Vec<f32>>;
    fn read_bytes(&self, b: &Self::Buffer, from: usize, size: usize) -> io::Result<Vec<u8>>;
    fn dispatch(self: &Rc<Self>, call: Dispatch<'_, Self>) -> io::Result<()>;

    /// A store for experts on this GPU, of at most `limit` bytes, for a first GPU with another backend.
    fn experts(e: &Engine<Self>, limit: usize) -> Rc<dyn crate::experts::stores::ExpertStore>;

    /// Stride in bytes of one row of `width` values in K/V `format`, or an error if unsupported.
    fn kv_stride(format: Format, width: usize) -> io::Result<usize>;

    /// Latent attention backend hooks used by shared [`LatentCache`](super::latent::LatentCache).
    fn check_latent(s: &LatentShape) -> io::Result<()>;
    fn kv_store(
        e: &Engine<Self>,
        x: &Vector<Self>,
        from: u32,
        out: &Stored<Self>,
        to: u32,
        rows: u32,
    ) -> io::Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn gated_pool(
        e: &Engine<Self>,
        x: &Self::Buffer,
        gates: &Self::Buffer,
        from: u32,
        bias: &Vector<Self>,
        gain: &Vector<Self>,
        angles: &Vector<Self>,
        out: &Self::Buffer,
        to: u32,
        count: u32,
        width: u32,
        still: u32,
        ratio: u32,
        eps: f32,
    ) -> io::Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn latent_attend(
        e: &Engine<Self>,
        s: &LatentShape,
        x: &Latents<Vector<Self>>,
        turns: &Vector<Self>,
        cache: &Stored<Self>,
        keys: Option<&State<Self>>,
        span: Span,
        start: u32,
        out: &Vector<Self>,
    ) -> io::Result<()>;

    /// Vision encoder hooks used by shared [`image`](super::image).
    #[allow(clippy::too_many_arguments)]
    fn image_unit(
        e: &Engine<Self>,
        x: &Vector<Self>,
        size: usize,
        wide: usize,
        how: Bend,
        scale: f32,
        bias: Option<&Vector<Self>>,
        base: Option<&Vector<Self>>,
    ) -> io::Result<Vector<Self>>;
    fn image_look(
        e: &Engine<Self>,
        h: Heads,
        qkv: &Vector<Self>,
        turns: &Vector<Self>,
    ) -> io::Result<Vector<Self>>;

    /// Synchronization and cross-device transfers for multi-GPU [`Team`](super::team::Team).
    fn event(self: &Rc<Self>) -> io::Result<Self::Event>;
    fn mark(&self, e: &Self::Event) -> io::Result<()>;
    fn after(&self, e: &Self::Event) -> io::Result<()>;
    fn copy_between(&self, dst: &Self::Buffer, src: &Self::Buffer) -> io::Result<()>;
    fn copy_columns(
        self: &Rc<Self>,
        dst: &Self::Buffer,
        pitch: usize,
        at: usize,
        src: &Self::Buffer,
        width: usize,
        rows: usize,
    ) -> io::Result<()>;

    /// Optional profiling hooks.
    fn timeline(&self, on: bool) -> io::Result<Vec<Spent>> {
        if on {
            Err(io::Error::other("this backend cannot time its work"))
        } else {
            Ok(vec![])
        }
    }
    fn is_timed(&self) -> bool {
        false
    }
    fn part(&self) -> &'static str {
        ""
    }
    fn component(&self, _name: &'static str) -> &'static str {
        ""
    }

    /// Upload a dense matrix in the layout fastest for this backend's kernels.
    fn matrix(engine: &Engine<Self>, kind: u32, dims: Vec<u64>, data: Vec<u8>) -> io::Result<Weight<Self>> {
        let t = Tensor { name: String::new(), dims, kind, offset: 0, bytes: data.len() as u64 };
        engine.load(&mut io::Cursor::new(data), &t)
    }
    /// Single-matrix product for `rows` input rows.
    fn matmul(engine: &Engine<Self>, w: &Weight<Self>, x: &Vector<Self>, _rows: u32) -> io::Result<Vector<Self>> {
        engine.product(w, x)
    }
    /// Several matrices with the same input.
    fn matmul_each(
        engine: &Engine<Self>,
        ws: &[&Weight<Self>],
        x: &Vector<Self>,
        rows: u32,
    ) -> io::Result<Vec<Vector<Self>>> {
        ws.iter().map(|w| Self::matmul(engine, w, x, rows)).collect()
    }
    /// Capped squared ReLU in place or into a new vector.
    fn capped(engine: &Engine<Self>, x: Vector<Self>, cap: f32) -> io::Result<Vector<Self>>;
    /// EXL3 dense matrix construction and forward pass.
    fn new_dense(w: &Weight<Self>, k2: u8) -> io::Result<Self::Dense>;
    fn dense_forward(
        dense: &Self::Dense,
        engine: &Engine<Self>,
        w: &Weight<Self>,
        x: &Vector<Self>,
        rows: u32,
        cap: f32,
    ) -> io::Result<Vector<Self>>;
}
