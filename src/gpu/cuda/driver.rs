use crate::gpu::arena::{self, Arena};
use crate::sys::pool::{Held, Memory, Source, Supply};
use std::{
    ffi::c_void,
    io::{self, Read},
    ptr::null_mut,
};
type Ptr = *mut c_void;
// Windows needs no library to link with: the names go into the program.
#[cfg_attr(windows, link(name = "nvcuda", kind = "raw-dylib"))]
#[cfg_attr(not(windows), link(name = "cuda"))]
unsafe extern "C" {
    fn cuCtxPushCurrent_v2(ctx: Ptr) -> i32;
    fn cuCtxPopCurrent_v2(ctx: *mut Ptr) -> i32;
    fn cuStreamCreate(stream: *mut Ptr, flags: u32) -> i32;
    fn cuStreamSynchronize(stream: Ptr) -> i32;
    fn cuStreamQuery(stream: Ptr) -> i32;
    fn cuStreamWaitEvent(stream: Ptr, e: Ptr, flags: u32) -> i32;
    fn cuMemFreeAsync(p: u64, stream: Ptr) -> i32;
    fn cuMemAlloc_v2(p: *mut u64, size: usize) -> i32;
    fn cuMemFree_v2(p: u64) -> i32;
    fn cuMemAllocHost_v2(p: *mut Ptr, size: usize) -> i32;
    fn cuMemFreeHost(p: Ptr) -> i32;
    fn cuEventCreate(e: *mut Ptr, flags: u32) -> i32;
    fn cuEventSynchronize(e: Ptr) -> i32;
    fn cuEventRecord(e: Ptr, stream: Ptr) -> i32;
    fn cuEventQuery(e: Ptr) -> i32;
    fn cuEventElapsedTime(ms: *mut f32, from: Ptr, to: Ptr) -> i32;
    fn cuEventDestroy_v2(e: Ptr) -> i32;
    fn cuMemcpyPeerAsync(dest: u64, dest_ctx: Ptr, src: u64, src_ctx: Ptr, size: usize, stream: Ptr) -> i32;
    fn cuMemcpy2DAsync_v2(what: *const Copy2D, stream: Ptr) -> i32;
    fn cuMemcpyDtoDAsync_v2(dest: u64, src: u64, size: usize, stream: Ptr) -> i32;
    fn cuInit(flags: u32) -> i32;
    fn cuDeviceGetCount(count: *mut i32) -> i32;
    fn cuDeviceGetName(name: *mut i8, len: i32, device: i32) -> i32;
    fn cuDeviceTotalMem_v2(bytes: *mut usize, device: i32) -> i32;
    fn cuDeviceGetAttribute(value: *mut i32, what: i32, device: i32) -> i32;
    fn cuFuncGetAttribute(value: *mut i32, what: i32, function: Ptr) -> i32;
    fn cuCtxCreate_v2(ctx: *mut Ptr, flags: u32, device: i32) -> i32;
    fn cuCtxDestroy_v2(ctx: Ptr) -> i32;
    fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> i32;
    fn cuMemPoolCreate(pool: *mut Ptr, props: *const PoolProps) -> i32;
    fn cuMemPoolDestroy(pool: Ptr) -> i32;
    fn cuMemAllocFromPoolAsync(dst: *mut u64, size: usize, pool: Ptr, stream: Ptr) -> i32;
    fn cuMemPoolSetAttribute(pool: Ptr, what: i32, value: *mut c_void) -> i32;
    fn cuMemPoolGetAttribute(pool: Ptr, what: i32, value: *mut c_void) -> i32;
    fn cuMemPoolTrimTo(pool: Ptr, keep: usize) -> i32;
    fn cuMemcpyHtoDAsync_v2(dst: u64, src: *const c_void, size: usize, stream: Ptr) -> i32;
    fn cuMemcpyDtoHAsync_v2(dst: Ptr, src: u64, size: usize, stream: Ptr) -> i32;
    fn cuMemHostRegister_v2(p: *mut c_void, size: usize, flags: u32) -> i32;
    fn cuMemHostUnregister(p: *mut c_void) -> i32;
    fn cuMemHostGetDevicePointer_v2(to: *mut u64, p: *mut c_void, flags: u32) -> i32;
    fn cuStreamWaitValue32_v2(stream: Ptr, at: u64, value: u32, flags: u32) -> i32;
    fn cuModuleLoadData(module: *mut Ptr, image: *const c_void) -> i32;
    fn cuModuleGetFunction(function: *mut Ptr, module: Ptr, name: *const i8) -> i32;
    fn cuLaunchKernel(
        function: Ptr,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shared: u32,
        stream: Ptr,
        args: *mut Ptr,
        extra: *mut Ptr,
    ) -> i32;
}
fn check(status: i32) -> io::Result<()> {
    if status == 0 {
        Ok(())
    } else {
        // CUDA_ERROR_OUT_OF_MEMORY
        let kind = if status == 2 { io::ErrorKind::OutOfMemory } else { io::ErrorKind::Other };
        Err(io::Error::new(kind, format!("CUDA driver error {status}{}", if status == 2 { ": out of memory" } else { "" })))
    }
}
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, VecDeque},
    rc::Rc,
    sync::{Arc, atomic::{AtomicU32, Ordering}},
};
const CHUNK: usize = 4 << 20;
/// Chunks on their way at the same time. Copies wait behind the kernels queued before them, and the host fills the next
/// chunks meanwhile.
const RING: usize = 32;
const POOL_LIMIT: usize = 64 << 20;
/// Uploads up to this size take turns on slots of their own, so that small tables do not wait for each other.
const SMALL: usize = 64 << 10;

struct Current;
impl Drop for Current {
    fn drop(&mut self) {
        unsafe {
            cuCtxPopCurrent_v2(&mut null_mut());
        }
    }
}

#[derive(Default)]
struct Slot {
    host: Ptr,
    event: Ptr,
}
/// Until a transfer finishes its source cannot go back to the RAM cache.
/// Keep every completed event for reuse, including when a whole burst finishes at once.
#[derive(Default)]
struct Uploads {
    pending: VecDeque<(Ptr, Held)>,
    idle: Vec<Ptr>,
}
impl Uploads {
    fn reclaim(&mut self, mut ready: impl FnMut(Ptr) -> bool) {
        while self.pending.front().is_some_and(|&(event, _)| ready(event)) {
            if let Some((event, _)) = self.pending.pop_front() {
                self.idle.push(event);
            }
        }
    }
}
#[derive(Default)]
struct Transfers {
    slots: [Slot; RING],
    next: usize,
}
struct SmallRing {
    slots: [Slot; 64],
    next: usize,
}
impl Default for SmallRing {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_| Slot::default()),
            next: 0,
        }
    }
}

use super::{Spent, Stats, Work};
/// Something that the GPU did, between two of its events.
struct Mark {
    part: &'static str,
    name: &'static str,
    kind: Work,
    bytes: usize,
    events: [Ptr; 2],
}
/// The context that all of a device's memory belongs to. It goes when the last of that has gone.
struct Context(Ptr);
// SAFETY: any thread can make a context current, also several at once. Nothing else is done with the pointer.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}
impl Context {
    fn enter(&self) -> io::Result<Current> {
        // SAFETY: the context lives as long as `self`. `Current` takes it off this thread again.
        unsafe { check(cuCtxPushCurrent_v2(self.0))? };
        Ok(Current)
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: nobody else has the context any more.
        unsafe { cuCtxDestroy_v2(self.0) };
    }
}

/// Page-locked memory for several slots. The driver takes much more than it is asked for when each slot is an allocation of its own.
struct Slab {
    at: std::ptr::NonNull<u8>,
    size: usize,
    context: Arc<Context>,
}
// SAFETY: this owns the memory. Only `Locked` reaches the bytes, each its own.
unsafe impl Send for Slab {}
// SAFETY: as above.
unsafe impl Sync for Slab {}
impl Drop for Slab {
    fn drop(&mut self) {
        if let Ok(_active) = self.context.enter() {
            // SAFETY: the memory is from this context, and copies hold what owns it until they are over.
            unsafe { cuMemFreeHost(self.at.as_ptr().cast()) };
        }
    }
}
/// A slot of a slab.
struct Locked {
    slab: Arc<Slab>,
    /// Inside the slab. No two slots have a byte in common, as only `Locked::several` makes them.
    at: std::ops::Range<usize>,
}
impl Locked {
    /// `n` slots of `size` bytes.
    fn several(context: &Arc<Context>, size: usize, n: usize) -> Option<Vec<Self>> {
        let _active = context.enter().ok()?;
        let all = size.checked_mul(n).filter(|&all| all > 0 && all <= isize::MAX as usize)?;
        let mut at = null_mut();
        // SAFETY: the context is active. The bytes are written once here, so that they can be read.
        let at = unsafe {
            if cuMemAllocHost_v2(&mut at, all) != 0 {
                return None;
            }
            let at = std::ptr::NonNull::new(at.cast::<u8>())?;
            at.write_bytes(0, all);
            at
        };
        let slab = Arc::new(Slab { at, size: all, context: context.clone() });
        Some((0..n).map(|i| Self { slab: slab.clone(), at: i * size..(i + 1) * size }).collect())
    }
}
impl Memory for Locked {
    fn bytes(&self) -> &[u8] {
        debug_assert!(self.at.end <= self.slab.size);
        // SAFETY: `several` made and wrote these bytes, which live as long as the slab, and only `self` has them.
        unsafe { std::slice::from_raw_parts(self.slab.at.as_ptr().add(self.at.start), self.at.len()) }
    }
    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as in `bytes`, and nobody else can reach them now.
        unsafe { std::slice::from_raw_parts_mut(self.slab.at.as_ptr().add(self.at.start), self.at.len()) }
    }
    fn locked(&self) -> bool {
        true
    }
}

pub struct Device {
    /// Where `allocate` gets its memory.
    /// Those of buffers up to `LITTLE` bytes, of the others, and of what stays, such as weights. Among the buffers of a pass
    /// that would leave gaps.
    pools: [Ptr; 3],
    /// Bytes between the pieces that the pools could not give back at the last `trim`.
    gaps: Cell<u64>,
    /// The most bytes that all buffers may take.
    pub(super) limit: Cell<u64>,
    /// Bytes of `allocate_lasting`.
    lasting: Cell<u64>,
    /// Whether some product has read rounded values. Until then no kernel needs to leave them.
    pub(super) rounds: Cell<bool>,
    context: Arc<Context>,
    /// Host bytes that copies still read, and the events after those.
    held: RefCell<Uploads>,
    stream: Ptr,
    /// Copies that run beside the kernels of `stream`.
    copies: Ptr,
    /// Whether some of them are not known to `stream` yet, and the event that tells it.
    apart: Cell<bool>,
    joint: Cell<Ptr>,
    functions: [Ptr; KERNELS],
    /// The most warps that a block of each kernel can have here. The driver compiles for the card, and one generation needs
    /// more registers than another.
    most: Cell<[u32; KERNELS]>,
    cores: Cell<u32>,
    /// Whether the tensor cores take E4M3.
    fp8: Cell<bool>,
    pre_turing: Cell<bool>,
    /// Whether work on the GPU may wait for the CPU. With the usual driver of Windows, which holds work back and gives up on what
    /// takes long, that could last forever.
    waits: Cell<bool>,
    staging: RefCell<Transfers>,
    small: RefCell<SmallRing>,
    /// Page-locked buffers of finished readbacks, by size.
    reads: RefCell<Vec<(usize, Slot)>>,
    /// Oldest first. Large prompt buffers go straight back to their CUDA pool.
    free: RefCell<VecDeque<(usize, u64)>>,
    /// See `reserve`.
    arena: RefCell<Option<Arena>>,
    stats: Cell<Stats>,
    /// What the GPU does, in order, while somebody wants to know.
    timeline: RefCell<Option<Vec<Mark>>>,
    /// The component of the model that is being queued.
    part: Cell<&'static str>,
}
pub(super) enum Kernel {
    Matvec,
    Transform,
    Attention,
    Embedding,
    Select,
    Route,
    Expert,
    Combine,
    Adjust,
    Nucleus,
    Exl3In,
    Exl3Mul,
    Exl3Many,
    Exl3Out,
    Matmul,
    Gather,
    LayerNorm,
    Capped,
    StreamsRead,
    StreamsWrite,
    Convolve,
    DeltaProduct,
    IndexScores,
    IndexCut,
    IndexList,
    IndexFilter,
    IndexTokens,
    AttendRows,
    AttendJoin,
    KvSheets,
    AttendWeights,
    KvTurn,
    KvStore,
    IndexPool,
    Rotate,
    StreamsNorm,
    StreamsRows,
    GatedMean,
    WriteEach,
    Matched,
    Pointwise,
    UnitsIn,
    UnitsOut,
    ProductOne,
    ProductFew,
    ProductMany,
    HalfRows,
    DeltaGate,
    Choose,
    Collect,
    RoundRows,
    WriteNorm,
    GatedRead,
    DeltaFew,
    DeltaBlocks,
    IndexTiles,
    AttendFew,
    ConvolveFew,
    ProductSmall,
    InputPanels,
    WeightPanels,
    PanelProduct,
    PanelSplit,
    SmallRows,
    SmallWeights,
    SmallProduct,
    IndexQueries,
    IndexPanels,
    AttendLists,
    LatentLists,
    RowNorm,
    Fetch,
    AttendShared,
    ProductFour,
    ProductEight,
    PlainRows,
    FloatRows,
    AttendFewSpans,
    AttendSharedSpans,
    ImageHeads,
    ImageAttend,
    ImageAttendWide,
    ImageUnit,
    MixedRead,
    HeadProducts,
    LatentRows,
    GatedPool,
    LatentAttend,
    SinkhornPrepare,
    SinkhornApply,
}
const KERNELS: usize = Kernel::SinkhornApply as usize + 1;
const NAMES: [&std::ffi::CStr; KERNELS] = [
    c"matvec",
    c"transform",
    c"attention",
    c"embedding",
    c"select",
    c"route",
    c"expert",
    c"combine",
    c"adjust",
    c"nucleus",
    c"exl3_in",
    c"exl3_mul",
    c"exl3_many",
    c"exl3_out",
    c"matmul",
    c"gather",
    c"layer_norm",
    c"capped",
    c"streams_read",
    c"streams_write",
    c"convolve",
    c"delta_product",
    c"index_scores",
    c"index_cut",
    c"index_list",
    c"index_filter",
    c"index_tokens",
    c"attend_rows",
    c"attend_join",
    c"kv_sheets",
    c"attend_weights",
    c"kv_turn",
    c"kv_store",
    c"index_pool",
    c"rotate",
    c"streams_norm",
    c"streams_rows",
    c"gated_mean",
    c"write_each",
    c"matched",
    c"pointwise",
    c"units_in",
    c"units_out",
    c"product_one",
    c"product_few",
    c"product_many",
    c"half_rows",
    c"delta_gate",
    c"choose",
    c"collect",
    c"round_rows",
    c"write_norm",
    c"gated_read",
    c"delta_few",
    c"delta_blocks",
    c"index_tiles",
    c"attend_few",
    c"convolve_few",
    c"product_small",
    c"input_panels",
    c"weight_panels",
    c"panel_product",
    c"panel_split",
    c"small_rows",
    c"small_weights",
    c"small_product",
    c"index_queries",
    c"index_panels",
    c"attend_lists",
    c"latent_lists",
    c"row_norm",
    c"fetch",
    c"attend_shared",
    c"product_four",
    c"product_eight",
    c"plain_rows",
    c"float_rows",
    c"attend_few_spans",
    c"attend_shared_spans",
    c"image_heads",
    c"image_attend",
    c"image_attend_wide",
    c"image_unit",
    c"mixed_read",
    c"head_products",
    c"latent_rows",
    c"gated_pool",
    c"latent_attend",
    c"sinkhorn_prepare",
    c"sinkhorn_apply",
];
/// One side of a `CUDA_MEMCPY2D`.
#[repr(C)]
struct Side {
    x: usize,
    y: usize,
    kind: u32,
    host: Ptr,
    device: u64,
    array: Ptr,
    pitch: usize,
}
/// `CUDA_MEMCPY2D`.
#[repr(C)]
struct Copy2D {
    from: Side,
    to: Side,
    width: usize,
    height: usize,
}
/// `CUmemPoolProps`.
#[repr(C)]
struct PoolProps {
    kind: i32,
    handles: i32,
    place: i32,
    device: i32,
    security: *mut c_void,
    most: usize,
    usage: u16,
    reserved: [u8; 54],
}
/// Buffers up to this size have a pool of their own. Some of them outlive a pass, such as the states of its layers. Among the large
/// ones they would leave gaps that nothing large fits into.
const LITTLE: usize = 8 << 20;
/// Sizes of temporary buffers in the small pool. A score vector grows by
/// one value per token, so exact byte sizes would never hit on the next step.
fn scratch_size(size: usize) -> usize {
    if size > LITTLE { return size; }
    let quantum = (size.next_power_of_two() / 32).max(256);
    size.next_multiple_of(quantum)
}
pub struct Buffer {
    owner: Rc<Device>,
    pub(super) ptr: u64,
    size: usize,
    /// Allocated bytes, including any padding invisible to callers and kernels.
    capacity: usize,
    recycle: bool,
    /// From `allocate_lasting`.
    lasting: bool,
    /// The same values in bytes (`round` in `kernels/src/common.rs`).
    rounded: RefCell<Option<Rc<Buffer>>>,
    halves: RefCell<Vec<(u32, Rc<Buffer>)>>,
    /// The same values on other devices.
    mirrors: RefCell<Vec<Rc<Buffer>>>,
}
impl Buffer {
    /// The values in bytes, if some kernel has rounded them.
    pub(super) fn known(&self) -> Option<Rc<Buffer>> {
        self.rounded.borrow().clone()
    }
    pub(super) fn know(&self, rounded: &Rc<Buffer>) {
        *self.rounded.borrow_mut() = Some(rounded.clone());
    }
    /// The values as half floats in some layout, made by `make` when nobody asked before.
    pub(super) fn halves(&self, layout: u32, make: impl FnOnce() -> io::Result<Rc<Buffer>>) -> io::Result<Rc<Buffer>> {
        if let Some((_, b)) = self.halves.borrow().iter().find(|h| h.0 == layout) {
            return Ok(b.clone());
        }
        let b = make()?;
        self.halves.borrow_mut().push((layout, b.clone()));
        Ok(b)
    }
    /// The same values on `d`, copied by `make` when nobody asked before.
    pub(super) fn mirror(&self, d: &Rc<Device>, make: impl FnOnce() -> io::Result<Rc<Buffer>>) -> io::Result<Rc<Buffer>> {
        if let Some(b) = self.mirrors.borrow().iter().find(|b| b.belongs(d)) {
            return Ok(b.clone());
        }
        let b = make()?;
        self.mirrors.borrow_mut().push(b.clone());
        Ok(b)
    }
    /// The values change.
    pub(super) fn forget(&self) {
        self.rounded.take();
        self.halves.take();
        self.mirrors.take();
    }
    pub(super) fn belongs(&self, d: &Rc<Device>) -> bool {
        Rc::ptr_eq(&self.owner, d)
    }
    pub(super) fn size(&self) -> usize {
        self.size
    }
}
/// Data that several threads copy, as one alone is slower than the bus.
struct Shares<'a>(&'a [u8]);
impl Read for Shares<'_> {
    fn read(&mut self, to: &mut [u8]) -> io::Result<usize> {
        const PIECE: usize = 256 << 10;
        let (now, rest) = self.0.split_at(to.len().min(self.0.len()));
        crate::sys::parallel::chunks(&mut to[..now.len()], PIECE, |i, to| to.copy_from_slice(&now[i * PIECE..][..to.len()]));
        self.0 = rest;
        Ok(now.len())
    }
}
pub(super) use super::standard::Values;
/// A point in the work of the GPU.
pub struct Event {
    owner: Rc<Device>,
    raw: Ptr,
}
/// Copies that run beside all kernels, which must not read the bytes before `over`. It keeps the buffers until then.
pub(super) struct Later {
    over: Event,
    dests: Vec<Rc<Buffer>>,
}
impl Event {
    pub(super) fn over(&self) -> io::Result<bool> {
        let _active = self.owner.enter()?;
        // SAFETY: the event lives as long as `self`.
        match unsafe { cuEventQuery(self.raw) } {
            0 => Ok(true),
            600 => Ok(false),
            status => check(status).map(|()| false),
        }
    }
    pub(super) fn seconds_to(&self, end: &Event) -> io::Result<f64> {
        if !Rc::ptr_eq(&self.owner, &end.owner) {
            return Err(io::Error::other("timers on different devices"));
        }
        let _active = self.owner.enter()?;
        let mut ms = 0f32;
        // SAFETY: both handles are live events in this context. CUDA reports unfinished intervals.
        unsafe { check(cuEventElapsedTime(&mut ms, self.raw, end.raw))? };
        Ok(f64::from(ms) / 1e3)
    }
}
impl Later {
    pub(super) fn over(&self) -> io::Result<bool> {
        self.over.over()
    }
}
impl Drop for Later {
    fn drop(&mut self) {
        let d = &self.over.owner;
        if let Ok(_active) = d.enter() {
            // SAFETY: the stream lives as long as the device. After this no copy writes to `dests`.
            unsafe { cuStreamSynchronize(d.copies) };
        }
        self.dests.clear();
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        if let Ok(_active) = self.owner.enter() {
            // SAFETY: nobody else has it. The driver keeps it until the work that waits for it is done.
            unsafe { cuEventDestroy_v2(self.raw) };
        }
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        let d = &self.owner;
        // A copy may still be on its way here. If the streams cannot be joined, only a wait makes the memory free.
        if d.apart.get() && d.join().is_err() {
            let _ = d.sync();
        }
        let mut stats = d.stats.get();
        stats.live_bytes -= self.capacity;
        // A single ordered stream makes immediate reuse safe even with pending kernels.
        if self.lasting {
            // Nothing may use it any more. If the wait fails, the GPU does too, and the memory is lost with it.
            if let (Ok(()), Ok(_active)) = (d.sync(), d.enter()) {
                // SAFETY: the memory is from `cuMemAlloc`, no other buffer has it, and no work that uses it is left.
                unsafe { cuMemFree_v2(self.ptr) };
                d.lasting.set(d.lasting.get() - self.size as u64);
            }
        } else if let Some(a) = d.arena.borrow_mut().as_mut().filter(|a| a.has(self.ptr)) {
            a.give(self.ptr, self.size);
        } else {
            let mut free = d.free.borrow_mut();
            let mut release = Some(self.ptr);
            if self.recycle && self.capacity <= LITTLE {
                free.push_back((self.capacity, self.ptr));
                stats.cached_bytes += self.capacity;
                release = None;
            }
            // Prompt shapes must not permanently displace the decode working set.
            while release.is_some() || free.len() > 128 || stats.cached_bytes > POOL_LIMIT {
                let ptr = release.take().unwrap_or_else(|| {
                    let (size, ptr) = free.pop_front().unwrap();
                    stats.cached_bytes -= size;
                    ptr
                });
                if let Ok(_active) = d.enter() {
                    // SAFETY: this pool allocation has no owner and preceding
                    // uses are ordered before the free on the same stream.
                    unsafe { cuMemFreeAsync(ptr, d.stream) };
                }
            }
        }
        d.stats.set(stats);
    }
}
/// Words of host memory that kernels read and write too.
pub(super) struct Shared {
    owner: Rc<Device>,
    pub(super) ptr: u64,
    words: Arc<[AtomicU32]>,
}
impl Shared {
    pub(super) fn len(&self) -> usize {
        self.words.len()
    }
    pub(super) fn belongs(&self, d: &Rc<Device>) -> bool {
        Rc::ptr_eq(&self.owner, d)
    }
}
impl Drop for Shared {
    fn drop(&mut self) {
        if let Ok(_active) = self.owner.enter() {
            // SAFETY: nothing on the stream uses the words after it is done, and `words` still owns them.
            unsafe {
                cuStreamSynchronize(self.owner.stream);
                cuMemHostUnregister(self.words.as_ptr().cast_mut().cast());
            }
        }
    }
}
/// A queued copy to page-locked memory.
pub(super) struct Readback {
    owner: Rc<Device>,
    slot: Slot,
    capacity: usize,
    size: usize,
}
impl Readback {
    pub(super) fn wait(mut self) -> io::Result<Vec<f32>> {
        let _active = self.owner.enter()?;
        let mut out = vec![0f32; self.size / 4];
        // SAFETY: the event follows the copy, which filled `size` bytes; `out` has no more than that.
        unsafe {
            check(cuEventSynchronize(self.slot.event))?;
            std::ptr::copy_nonoverlapping(
                self.slot.host.cast::<u8>(),
                out.as_mut_ptr().cast::<u8>(),
                self.size / 4 * 4,
            );
        }
        // The copy has already finished. Return the slot without waiting again in Drop.
        self.owner.reads.borrow_mut().push((self.capacity, std::mem::take(&mut self.slot)));
        Ok(out)
    }
}
impl Drop for Readback {
    fn drop(&mut self) {
        let slot = std::mem::take(&mut self.slot);
        if slot.host.is_null() || slot.event.is_null() {
            return;
        }
        // The copy may still run when nobody waited for it. Only then can the memory be used again.
        if let Ok(_active) = self.owner.enter() {
            unsafe { cuEventSynchronize(slot.event) };
        }
        self.owner.reads.borrow_mut().push((self.capacity, slot));
    }
}
impl Drop for Device {
    fn drop(&mut self) {
        if let Ok(_active) = self.enter() {
            unsafe {
                for &(_, ptr) in self.free.borrow().iter() {
                    cuMemFreeAsync(ptr, self.stream);
                }
                cuStreamSynchronize(self.copies);
                cuStreamSynchronize(self.stream);
                if let Some(a) = &*self.arena.borrow() {
                    cuMemFree_v2(a.start());
                }
                let (staging, small, reads) =
                    (self.staging.borrow(), self.small.borrow(), self.reads.borrow());
                self.pools.iter().filter(|p| !p.is_null()).for_each(|&p| { cuMemPoolDestroy(p); });
                let kept = reads.iter().map(|r| &r.1);
                for slot in staging.slots.iter().chain(&small.slots).chain(kept) {
                    if !slot.host.is_null() {
                        cuMemFreeHost(slot.host);
                    }
                }
            }
        }
        // A pool goes with its last buffer. The context owns the modules, streams and events, and goes with the last memory of it.
    }
}
/// Whether products of 16 columns are for cards of this compute capability: those for data centres, such as the A100 (8.0), H100
/// (9.0) and B200 (10.0). An A100 does up to an eighth more with them, but an RTX 3070 Ti (8.6) no more than with two of
/// eight, for a longer wait (arXiv 2206.02874, tables 3 and 4). For later cards nothing is known, so they keep those too.
fn deep_products(major: i32, minor: i32) -> bool {
    matches!((major, minor), (8, 0) | (9 | 10, _))
}
/// Enumerated CUDA device metadata without creating a context.
pub(super) struct Probe {
    pub ordinal: i32,
    pub name: String,
    pub total_bytes: u64,
    pub tensor_cores: bool,
    pub fp8: bool,
}

/// Lists all CUDA devices visible to the driver. Returns empty if no driver or GPU is present.
pub(super) fn enumerate() -> Vec<Probe> {
    let mut count = 0i32;
    // SAFETY: `cuInit` initializes the driver API; `cuDeviceGetCount` writes into `count`.
    let ok = unsafe { cuInit(0) == 0 && cuDeviceGetCount(&mut count) == 0 };
    if !ok || count <= 0 {
        return vec![];
    }
    let mut out = Vec::with_capacity(count as usize);
    for ordinal in 0..count {
        let mut buf = [0u8; 256];
        let mut total = 0usize;
        let (mut major, mut minor) = (0i32, 0i32);
        // SAFETY: `ordinal` is in `0..count`; `buf` has 256 writable bytes; `total`, `major`, `minor` are valid out-pointers.
        unsafe {
            let _ = cuDeviceGetName(buf.as_mut_ptr().cast(), buf.len() as i32, ordinal);
            let _ = cuDeviceTotalMem_v2(&mut total, ordinal);
            let _ = cuDeviceGetAttribute(&mut major, 75, ordinal);
            let _ = cuDeviceGetAttribute(&mut minor, 76, ordinal);
        }
        let name = buf.split(|&b| b == 0).next().unwrap_or_default();
        let name = String::from_utf8_lossy(name).trim().to_owned();
        out.push(Probe {
            ordinal,
            name: if name.is_empty() { format!("CUDA device {ordinal}") } else { name },
            total_bytes: total as u64,
            tensor_cores: major >= 8,
            fp8: major > 8 || (major == 8 && minor >= 9),
        });
    }
    out
}

impl Device {
    fn enter(&self) -> io::Result<Current> {
        self.context.enter()
    }
    pub(super) fn open(ordinal: i32) -> io::Result<Rc<Self>> {
        let mut context = null_mut();
        unsafe {
            check(cuInit(0))?;
            check(cuCtxCreate_v2(&mut context, 0, ordinal))?;
        }
        let mut d = Self {
            context: Arc::new(Context(context)),
            pools: [null_mut(); 3],
            gaps: Cell::new(0),
            limit: Cell::new(u64::MAX),
            lasting: Cell::new(0),
            rounds: Cell::new(false),
            held: RefCell::default(),
            stream: null_mut(),
            copies: null_mut(),
            apart: Cell::new(false),
            joint: Cell::new(null_mut()),
            functions: [null_mut(); KERNELS],
            most: Cell::new([0; KERNELS]),
            cores: Cell::new(0),
            fp8: Cell::new(false),
            pre_turing: Cell::new(false),
            waits: Cell::new(false),
            staging: RefCell::default(),
            small: RefCell::default(),
            reads: RefCell::default(),
            free: RefCell::default(),
            arena: RefCell::default(),
            stats: Cell::default(),
            timeline: RefCell::default(),
            part: Cell::new(""),
        };
        // Creation pushes this context. Restore the caller's context on all exits.
        let _active = Current;
        macro_rules! code { ($($name:literal)*) => { [$(concat!(include_str!(concat!("../../../target/oxide/", $name, "/", $name, ".ptx")), "\0")),*] }; }
        let files = code!("device" "relay" "residual" "latent");
        let pascal = code!("vector_pascal" "tiles_few_pascal" "tiles_many_pascal" "trellis_few_pascal" "trellis_many_pascal" "panels_pascal" "image_pascal" "small_pascal");
        let plain = code!("vector" "tiles_few" "tiles_many" "trellis_few" "trellis_many" "panels" "image" "small");
        let deep = code!("vector_deep" "tiles_few_deep" "tiles_many_deep" "trellis_few_deep" "trellis_many_deep" "panels_deep" "image_deep" "small_deep");
        let small = code!("small_fp8");
        unsafe {
            for pool in &mut d.pools {
                // Ordinary memory of this device.
                let props = PoolProps { kind: 1, handles: 0, place: 1, device: ordinal, security: null_mut(), most: 0, usage: 0, reserved: [0; 54] };
                check(cuMemPoolCreate(pool, &props))?;
                // The pool keeps what was freed. Otherwise each wait gives it back to the system, which takes long.
                let mut threshold = u64::MAX;
                check(cuMemPoolSetAttribute(*pool, 4, (&raw mut threshold).cast()))?;
            }
            check(cuStreamCreate(&mut d.stream, 1))?;
            check(cuStreamCreate(&mut d.copies, 1))?;
            check(cuEventCreate(d.joint.as_ptr(), 2))?;
            let (mut major, mut minor) = (0, 0);
            check(cuDeviceGetAttribute(&mut major, 75, ordinal))?;
            check(cuDeviceGetAttribute(&mut minor, 76, ordinal))?;
            let fp8 = (major, minor) >= (8, 9);
            d.fp8.set(fp8);
            let mut tcc = 0;
            check(cuDeviceGetAttribute(&mut tcc, 35, ordinal))?;
            d.waits.set(!cfg!(windows) || tcc == 1);
            // Products of 16 rows of bytes are for all cards from 8.0 on, unlike those of 16 columns of half floats.
            let pre_turing = (major, minor) < (7, 5);
            d.pre_turing.set(pre_turing);
            let (mut own, [.., bytes]) = (
                if pre_turing { pascal } else if deep_products(major, minor) { deep } else { plain },
                deep,
            );
            if major >= 8 {
                own[7] = if fp8 { small[0] } else { bytes };
            }
            let mut modules = [null_mut(); 12];
            for (i, (module, code)) in modules.iter_mut().zip(files.into_iter().chain(own)).enumerate() {
                if pre_turing && i < files.len() {
                    let lowered = code.replacen(".version 7.0", ".version 6.5", 1).replacen(".target sm_75", ".target sm_61", 1);
                    check(cuModuleLoadData(module, lowered.as_ptr().cast()))?;
                } else {
                    check(cuModuleLoadData(module, code.as_ptr().cast()))?;
                }
            }
            for (f, name) in d.functions.iter_mut().zip(NAMES) {
                // Every kernel is in one of the files.
                if !modules.iter().any(|&m| cuModuleGetFunction(f, m, name.as_ptr()) == 0) {
                    return Err(io::Error::other(format!("no kernel {name:?}")));
                }
            }
            let (mut cores, mut most) = (0, [0; KERNELS]);
            check(cuDeviceGetAttribute(&mut cores, 16, ordinal))?;
            for (most, &f) in most.iter_mut().zip(&d.functions) {
                let mut threads = 0;
                check(cuFuncGetAttribute(&mut threads, 0, f))?;
                *most = threads.unsigned_abs() / 32;
            }
            d.cores.set(cores.unsigned_abs().max(1));
            d.most.set(most);
            // The usual driver of Windows never refuses memory. What does not fit goes to RAM, where kernels are many times
            // slower, so buffers end at what is free now. `--gpus` can set another limit.
            if !d.waits.get() {
                let (mut free, mut total) = (0, 0);
                check(cuMemGetInfo_v2(&mut free, &mut total))?;
                d.limit.set(free as u64);
            }
        }
        Ok(Rc::new(d))
    }
    /// Starts to time all work on the GPU, or ends that. What it did so far, by component.
    pub(super) fn timeline(&self, on: bool) -> io::Result<Vec<Spent>> {
        let marks = self.timeline.replace(on.then(Vec::new)).unwrap_or_default();
        self.sync()?;
        let _active = self.enter()?;
        let between = |from: Ptr, to: Ptr| {
            let mut ms = 0f32;
            // SAFETY: both events were recorded, and the stream has passed them.
            unsafe { check(cuEventElapsedTime(&mut ms, from, to)) }.map(|()| f64::from(ms) / 1e3)
        };
        let mut all = BTreeMap::<_, (u64, f64, usize)>::new();
        let mut add = |part, kind, name, seconds, bytes| {
            let s = all.entry((part, kind, name)).or_default();
            *s = (s.0 + 1, s.1 + seconds, s.2 + bytes);
        };
        let mut last = None;
        for m in &marks {
            if m.kind != Work::Beside {
                if let Some(last) = last.replace(m.events[1]) {
                    add(m.part, Work::Idle, "nothing queued", between(last, m.events[0])?, 0);
                }
            }
            add(m.part, m.kind, m.name, between(m.events[0], m.events[1])?, m.bytes);
        }
        for e in marks.iter().flat_map(|m| m.events) {
            // SAFETY: nobody else has these events.
            unsafe { check(cuEventDestroy_v2(e))? };
        }
        Ok(all.into_iter().map(|((part, kind, name), (count, seconds, bytes))| Spent { part, name, kind, count, seconds, bytes }).collect())
    }
    pub(super) fn is_timed(&self) -> bool {
        self.timeline.borrow().is_some()
    }
    /// The component that is queued now.
    pub(super) fn part(&self) -> &'static str {
        self.part.get()
    }
    /// Names the component that is queued from now on. The one before.
    pub(super) fn component(&self, name: &'static str) -> &'static str {
        self.part.replace(name)
    }
    /// Queues some work, between two events when somebody wants to know. The context is active.
    fn timed(&self, kind: Work, name: &'static str, bytes: usize, queue: impl FnOnce() -> io::Result<()>) -> io::Result<()> {
        let mut timeline = self.timeline.borrow_mut();
        let Some(marks) = &mut *timeline else { return queue() };
        let event = || {
            let mut e = null_mut();
            let stream = if kind == Work::Beside { self.copies } else { self.stream };
            // SAFETY: the stream's context is active. `timeline` destroys the event, or the context does.
            unsafe {
                check(cuEventCreate(&mut e, 0))?;
                check(cuEventRecord(e, stream))?;
            }
            io::Result::Ok(e)
        };
        let before = event()?;
        queue()?;
        marks.push(Mark { part: self.part.get(), name, kind, bytes, events: [before, event()?] });
        Ok(())
    }
    /// Cores (streaming multiprocessors) of the card, for choices of how far to divide work.
    pub(super) fn cores(&self) -> u32 {
        self.cores.get()
    }
    /// Warps that keep the card busy: about 43 a core.
    pub(super) fn busy(&self) -> u32 {
        self.cores.get() * 128 / 3
    }
    pub(super) fn has_fp8(&self) -> bool {
        self.fp8.get()
    }
    pub(super) fn pre_turing(&self) -> bool {
        self.pre_turing.get()
    }
    /// The most warps of a block of `k`, up to `most`: that many, or the next power of two that fits.
    pub(super) fn fitting(&self, k: Kernel, most: u32) -> u32 {
        let fits = self.most.get()[k as usize];
        if fits >= most { most } else { (fits + 1).next_power_of_two() / 2 }
    }
    /// Divides work as on a card with so many cores, whose blocks have up to `most` warps.
    #[cfg(test)]
    pub(super) fn pretend_fp8(&self) {
        self.fp8.set(true);
    }
    #[cfg(test)]
    pub(super) fn pretend(&self, cores: u32, most: u32) {
        self.cores.set(cores);
        self.most.set(self.most.get().map(|m| m.min(most)));
    }
    pub(super) fn stats(&self) -> Stats {
        self.stats.get()
    }
    /// Starts to watch for the most memory in use. What is in use now.
    pub(super) fn watch(&self) -> usize {
        let mut stats = self.stats.get();
        stats.peak_bytes = stats.live_bytes;
        self.stats.set(stats);
        stats.live_bytes
    }
    pub(super) fn sync(&self) -> io::Result<()> {
        let _active = self.enter()?;
        // SAFETY: both streams belong to the active context and outlive this call.
        unsafe {
            check(cuStreamSynchronize(self.copies))?;
            check(cuStreamSynchronize(self.stream))?;
        }
        self.held.borrow_mut().reclaim(|_| true);
        Ok(())
    }
    /// What is queued from now on waits for the copies of `write_beside`.
    pub(super) fn join(&self) -> io::Result<()> {
        if !self.apart.replace(false) {
            return Ok(());
        }
        let _active = self.enter()?;
        self.timed(Work::Wait, "wait for copies", 0, || {
            // SAFETY: the event and both streams live as long as the device.
            unsafe {
                check(cuEventRecord(self.joint.get(), self.copies))?;
                check(cuStreamWaitEvent(self.stream, self.joint.get(), 0))
            }
        })
    }
    pub(super) fn event(self: &Rc<Self>) -> io::Result<Event> {
        self.make_event(2)
    }
    pub(super) fn timer(self: &Rc<Self>) -> io::Result<Event> {
        self.make_event(0)
    }
    fn make_event(self: &Rc<Self>, flags: u32) -> io::Result<Event> {
        let (mut raw, _active) = (null_mut(), self.enter()?);
        // SAFETY: the context is active. Event destroys what this makes.
        unsafe { check(cuEventCreate(&mut raw, flags))? };
        Ok(Event { owner: self.clone(), raw })
    }
    /// `e` is where the work queued so far ends.
    pub(super) fn mark(&self, e: &Event) -> io::Result<()> {
        self.record(e, false)
    }
    pub(super) fn record(&self, e: &Event, copies: bool) -> io::Result<()> {
        let stream = if copies { self.copies } else { self.stream };
        // SAFETY: with checks ownership and activates the context of both handles.
        self.with(e, |e| unsafe { cuEventRecord(e, stream) })
    }
    /// The next copies of `write_beside` wait for `e`, if it was marked.
    pub(super) fn copies_after(&self, e: &Event) -> io::Result<()> {
        self.with(e, |e| unsafe { cuStreamWaitEvent(self.copies, e, 0) })
    }
    /// What is queued from now on waits for `e` of another device, if it was marked.
    pub(super) fn after(&self, e: &Event) -> io::Result<()> {
        let _active = self.enter()?;
        self.timed(Work::Wait, "wait for a GPU", 0, || {
            // SAFETY: both handles are live. A stream may wait for an event of any context.
            unsafe { check(cuStreamWaitEvent(self.stream, e.raw, 0)) }
        })
    }
    fn with(&self, e: &Event, call: impl FnOnce(Ptr) -> i32) -> io::Result<()> {
        if !std::ptr::eq(&*e.owner, self) {
            return Err(io::Error::other("event belongs to another CUDA engine"));
        }
        let _active = self.enter()?;
        check(call(e.raw))
    }
    /// Whether `size` more bytes stay below the limit. `pooled`: the pools may have gaps for them.
    fn allowed(&self, size: usize, pooled: bool) -> io::Result<()> {
        // To ask the pools takes long.
        if self.limit.get() == u64::MAX {
            return Ok(());
        }
        let (held, kept) = self.held()?;
        let more = (size as u64).saturating_sub(if pooled { kept } else { 0 });
        if held.saturating_add(more) <= self.limit.get() { Ok(()) } else {
            Err(io::Error::new(io::ErrorKind::OutOfMemory, "CUDA: out of the memory that the GPU has or --gpus allows"))
        }
    }
    /// Bytes that this device has from the driver, and those of them that its pools hold without use.
    fn held(&self) -> io::Result<(u64, u64)> {
        let _active = self.enter()?;
        let (mut held, mut kept) = (self.lasting.get() + self.arena.borrow().as_ref().map_or(0, Arena::size), 0);
        for pool in self.pools {
            let (mut reserved, mut used) = (0u64, 0u64);
            // SAFETY: the pools belong to the device, and both values have the type that the driver writes.
            unsafe {
                check(cuMemPoolGetAttribute(pool, 5, (&raw mut reserved).cast()))?;
                check(cuMemPoolGetAttribute(pool, 7, (&raw mut used).cast()))?;
            }
            held += reserved;
            kept += reserved.saturating_sub(used);
        }
        Ok((held, kept))
    }
    /// Bytes free for this device, those that only its pools can use, and all that it could have.
    pub(super) fn unused(&self) -> io::Result<(u64, u64, u64)> {
        let _active = self.enter()?;
        let (mut free, mut total) = (0, 0);
        // SAFETY: each value has the type that the driver writes.
        check(unsafe { cuMemGetInfo_v2(&mut free, &mut total) })?;
        let (held, kept) = self.held()?;
        let (free, limit) = ((free as u64).min(self.limit.get().saturating_sub(held)), self.limit.get());
        Ok((free, kept + self.arena.borrow().as_ref().map_or(0, Arena::left), limit.min(total as u64)))
    }
    /// Takes all free memory but `left` bytes for the buffers of passes, unless it did so already. For when so little is free that
    /// the gaps of the pools matter. `trim` gives it back while nothing is in it.
    pub(super) fn reserve(&self, left: usize) -> io::Result<()> {
        if self.arena.borrow().is_some() {
            return Ok(());
        }
        let _active = self.enter()?;
        for (size, kept) in self.free.borrow_mut().drain(..) {
            let mut stats = self.stats.get();
            stats.cached_bytes -= size;
            self.stats.set(stats);
            // SAFETY: the context is active, and the addresses in the list belong to nobody else.
            unsafe { check(cuMemFreeAsync(kept, self.stream))? };
        }
        let size = (self.trim()? as usize).saturating_sub(left) >> 21 << 21;
        let mut p = 0;
        // SAFETY: the context is active. The driver refuses what does not fit, and then passes use the pools.
        if size > 0 && unsafe { cuMemAlloc_v2(&mut p, size) } == 0 {
            *self.arena.borrow_mut() = Some(Arena::new(p, size as u64));
        }
        Ok(())
    }
    /// Whether passes have the memory that `reserve` took.
    pub(super) fn reserved(&self) -> bool {
        self.arena.borrow().is_some()
    }
    /// Waits for the GPU and gives the memory that the pools only keep back to the system. How much is free then,
    /// without the gaps between the pool's pieces, where a large buffer may not fit.
    pub(super) fn trim(&self) -> io::Result<u64> {
        self.sync()?;
        let _active = self.enter()?;
        if let Some(a) = self.arena.borrow_mut().take_if(|a| a.idle()) {
            // SAFETY: `reserve` got the memory from `cuMemAlloc`. No buffer is in it, and no work that used one is left.
            unsafe { check(cuMemFree_v2(a.start()))? };
        }
        for pool in self.pools {
            // SAFETY: the pool belongs to the device.
            check(unsafe { cuMemPoolTrimTo(pool, 0) })?;
        }
        let (free, kept, _) = self.unused()?;
        self.gaps.set(kept);
        Ok(free)
    }
    /// What the pools can give to large buffers without more memory from the system: all that they keep but the gaps that
    /// were left after the last `trim`.
    pub(super) fn spare(&self) -> io::Result<u64> {
        Ok(self.unused()?.1.saturating_sub(self.gaps.get()))
    }
    pub(super) fn allocate(self: &Rc<Self>, size: usize, recycle: bool) -> io::Result<Buffer> {
        if size == 0 {
            return Err(io::Error::other("empty allocation"));
        }
        if !recycle && size > LITTLE {
            return self.allocate_lasting(size);
        }
        let mut stats = self.stats.get();
        let mut free = self.free.borrow_mut();
        let own = self.arena.borrow_mut().as_mut().filter(|_| recycle && size as u64 > arena::LITTLE).and_then(|a| a.take(size));
        let capacity = if recycle && own.is_none() { scratch_size(size) } else { size };
        let ptr = if let Some(p) = own {
            stats.reuses += 1;
            p
        } else if let Some(i) = free.iter().rposition(|&(n, _)| n == capacity) {
            stats.cached_bytes -= capacity;
            stats.reuses += 1;
            free.remove(i).unwrap().1
        } else {
            let _active = self.enter()?;
            let mut p = 0;
            let pool = self.pools[if recycle { usize::from(size > LITTLE) } else { 2 }];
            // SAFETY: the context is active, and the addresses in the list belong to nobody else.
            unsafe {
                if self.allowed(capacity, true).is_err() || cuMemAllocFromPoolAsync(&mut p, capacity, pool, self.stream) != 0 {
                    // Without the kept buffers and the gaps that the driver holds until the stream is idle, it may fit.
                    for (_, kept) in free.drain(..) {
                        check(cuMemFreeAsync(kept, self.stream))?;
                    }
                    drop(free);
                    stats.cached_bytes = 0;
                    self.stats.set(stats);
                    self.trim()?;
                    if let Err(e) = self.allowed(capacity, true).and_then(|()| check(cuMemAllocFromPoolAsync(&mut p, capacity, pool, self.stream))) {
                        p = self.arena.borrow_mut().as_mut().filter(|_| recycle).and_then(|a| a.take(size)).ok_or(e)?;
                    }
                }
            }
            stats.allocations += 1;
            p
        };
        stats.live_bytes += capacity;
        stats.peak_bytes = stats.peak_bytes.max(stats.live_bytes);
        self.stats.set(stats);
        Ok(Buffer {
            owner: self.clone(),
            ptr,
            size,
            capacity,
            recycle,
            lasting: false,
            rounded: RefCell::default(),
            halves: RefCell::default(),
            mirrors: RefCell::default(),
        })
    }
    /// Memory that stays for many passes. It does not come from a pool, where it would end up between the buffers of a pass and
    /// leave gaps that are too small for the next one.
    pub(super) fn allocate_lasting(self: &Rc<Self>, size: usize) -> io::Result<Buffer> {
        let get = || {
            self.allowed(size, false)?;
            let (mut p, _active) = (0, self.enter()?);
            // SAFETY: the context is active. The driver refuses what does not fit.
            check(unsafe { cuMemAlloc_v2(&mut p, size) }).map(|()| p)
        };
        let ptr = get().or_else(|_| self.trim().and_then(|_| get()))?;
        self.lasting.set(self.lasting.get() + size as u64);
        let mut stats = self.stats.get();
        stats.allocations += 1;
        stats.live_bytes += size;
        stats.peak_bytes = stats.peak_bytes.max(stats.live_bytes);
        self.stats.set(stats);
        Ok(Buffer { owner: self.clone(), ptr, size, capacity: size, recycle: false, lasting: true, rounded: RefCell::default(), halves: RefCell::default(), mirrors: RefCell::default() })
    }
    pub(super) fn upload(
        self: &Rc<Self>,
        reader: &mut impl Read,
        size: usize,
        recycle: bool,
    ) -> io::Result<Buffer> {
        let dest = self.allocate(size, recycle)?;
        self.write(&dest, 0, reader, size)?;
        Ok(dest)
    }
    /// Copies `size` bytes from `reader` into `dest` at `at`. The data has left `reader` when this returns.
    pub(super) fn write(&self, dest: &Buffer, at: usize, reader: &mut impl Read, size: usize) -> io::Result<()> {
        self.join()?;
        self.write_on(self.stream, dest, at, reader, size)
    }
    /// The same beside the kernels that are queued. Nothing may read these bytes of `dest` before `join`, and what still
    /// reads the old ones has to be over: see `copies_after`.
    pub(super) fn write_beside(&self, dest: &Buffer, at: usize, reader: &mut impl Read, size: usize) -> io::Result<()> {
        self.apart.set(true);
        self.write_on(self.copies, dest, at, reader, size)
    }
    /// Starts copies that wait for the kernels queued so far, but for which no later kernel waits.
    pub(super) fn later(self: &Rc<Self>) -> io::Result<Later> {
        let over = self.event()?;
        self.mark(&over)?;
        self.copies_after(&over)?;
        Ok(Later { over, dests: vec![] })
    }
    pub(super) fn write_later(&self, copies: &mut Later, dest: &Rc<Buffer>, at: usize, held: &Held) -> io::Result<()> {
        if !std::ptr::eq(&*copies.over.owner, self) {
            return Err(io::Error::other("copies of another CUDA engine"));
        }
        // `copies` keeps the buffer until the end, so nothing has to join the streams for it.
        copies.dests.push(dest.clone());
        let apart = self.apart.get();
        let done = self.write_held(true, dest, at, held);
        self.apart.set(apart);
        done
    }
    /// There are no more of these copies.
    pub(super) fn end(&self, copies: &Later) -> io::Result<()> {
        // SAFETY: the stream lives as long as the device.
        self.with(&copies.over, |e| unsafe { cuEventRecord(e, self.copies) })
    }
    /// `write` or `write_beside` of all that `held` has. Straight from there when it is page-locked.
    pub(super) fn write_held(&self, beside: bool, dest: &Buffer, at: usize, held: &Held) -> io::Result<()> {
        let data = held.get().ok_or_else(|| io::Error::other("reading an expert failed"))?;
        if !held.locked() || data.is_empty() {
            let mut data = Shares(data);
            let n = data.0.len();
            return if beside { self.write_beside(dest, at, &mut data, n) } else { self.write(dest, at, &mut data, n) };
        }
        if !std::ptr::eq(&*dest.owner, self) || at > dest.size || data.len() > dest.size - at {
            return Err(io::Error::other("upload outside its buffer"));
        }
        dest.forget();
        let (stream, kind) = if beside { (self.copies, Work::Beside) } else { (self.stream, Work::Copy) };
        if beside {
            self.apart.set(true);
        } else {
            self.join()?;
        }
        let (mut waiting, _active) = (self.held.borrow_mut(), self.enter()?);
        // SAFETY: each pending event belongs to this context and follows its transfer.
        waiting.reclaim(|event| unsafe { cuEventQuery(event) } == 0);
        let mut event = waiting.idle.pop().unwrap_or(null_mut());
        // SAFETY: the range of `dest` was checked. `held` keeps the bytes as they are, and a copy of it stays in
        // `waiting` until the event says that the GPU has read them. If there is no event, the stream is waited for.
        unsafe {
            if event.is_null() {
                check(cuEventCreate(&mut event, 2))?;
            }
            let copy = self.timed(kind, "to the GPU", data.len(), || check(cuMemcpyHtoDAsync_v2(dest.ptr + at as u64, data.as_ptr().cast(), data.len(), stream)));
            if copy.is_err() || cuEventRecord(event, stream) != 0 {
                cuStreamSynchronize(stream);
                waiting.idle.push(event);
                return Err(io::Error::other("the copy of an expert failed"));
            }
        }
        waiting.pending.push_back((event, held.clone()));
        let mut stats = self.stats.get();
        stats.uploaded += data.len() as u64;
        self.stats.set(stats);
        Ok(())
    }
    /// Page-locked memory for up to `most` bytes of slots. It never waits for the driver: a call
    /// that waits for the GPU keeps others out of the driver, and the GPU may wait for the thread that asks here. So threads of
    /// their own, one for each size, make slots in advance.
    pub(super) fn locked_memory(&self, most: usize) -> Arc<Source> {
        const AHEAD: usize = 512 << 20;
        const SLAB: usize = 128 << 20;
        let (context, left) = (self.context.clone(), Arc::new(std::sync::atomic::AtomicUsize::new(most)));
        let ready = std::sync::Mutex::new(std::collections::HashMap::new());
        Arc::new(move |size| {
            let mut ready = ready.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let slots = ready.entry(size).or_insert_with(|| {
                let (give, slots) = std::sync::mpsc::sync_channel(AHEAD / size.max(1));
                let (context, left) = (context.clone(), left.clone());
                let make = move || {
                    use std::sync::atomic::Ordering::Relaxed;
                    let n = (SLAB / size.max(1)).max(1);
                    while left.try_update(Relaxed, Relaxed, |left| left.checked_sub(n * size)).is_ok() {
                        // It ends with the one who asks.
                        let Some(slots) = Locked::several(&context, size, n) else { break };
                        if slots.into_iter().any(|m| give.send(m).is_err()) {
                            break;
                        }
                    }
                };
                // Without the thread there is never any.
                let _ = std::thread::Builder::new().name("locked memory".into()).spawn(make);
                slots
            });
            match slots.try_recv() {
                Ok(m) => Supply::Now(Box::new(m)),
                Err(std::sync::mpsc::TryRecvError::Empty) => Supply::Later,
                Err(_) => Supply::Never,
            }
        })
    }
    fn write_on(&self, stream: Ptr, dest: &Buffer, at: usize, reader: &mut impl Read, size: usize) -> io::Result<()> {
        if !std::ptr::eq(&*dest.owner, self) || at > dest.size || size > dest.size - at {
            return Err(io::Error::other("upload outside its buffer"));
        }
        dest.forget();
        let nested = |_| io::Error::other("nested upload");
        if size <= SMALL {
            let mut ring = self.small.try_borrow_mut().map_err(nested)?;
            let i = ring.next;
            ring.next = (i + 1) % ring.slots.len();
            return self.send(&mut ring.slots[i], SMALL, stream, dest.ptr + at as u64, reader, size);
        }
        let mut ring = self.staging.try_borrow_mut().map_err(nested)?;
        for offset in (0..size).step_by(CHUNK) {
            let n = (size - offset).min(CHUNK);
            let i = ring.next;
            ring.next = (i + 1) % RING;
            self.send(&mut ring.slots[i], CHUNK, stream, dest.ptr + (at + offset) as u64, reader, n)?;
        }
        Ok(())
    }
    /// One staged copy of `n` bytes, at most the slot's `room`, to device memory that `write` checked.
    fn send(&self, slot: &mut Slot, room: usize, stream: Ptr, to: u64, reader: &mut impl Read, n: usize) -> io::Result<()> {
        let _active = self.enter()?;
        unsafe {
            if slot.event.is_null() {
                check(cuEventCreate(&mut slot.event, 2))?;
            }
            if slot.host.is_null() {
                check(cuMemAllocHost_v2(&mut slot.host, room))?;
                slot.host.cast::<u8>().write_bytes(0, room);
            }
            // An event that has not been recorded is already complete.
            check(cuEventSynchronize(slot.event))?;
            let scratch = std::slice::from_raw_parts_mut(slot.host.cast::<u8>(), n);
            reader.read_exact(scratch)?;
            // The copy engine takes its work in order, so a table or a few rows would wait for all copies beside the kernels. A
            // kernel reads it from the page-locked memory instead.
            if n <= CHUNK / 2 && stream == self.stream && n.is_multiple_of(4) && to.is_multiple_of(4) {
                let (mut from, mut to, mut words) = (slot.host, to, n as u32 / 4);
                let mut args = [(&raw mut from).cast(), (&raw mut to).cast(), (&raw mut words).cast()];
                self.launch(Kernel::Fetch, words.div_ceil(256), &mut args)?;
                return self.sent(slot, stream, n);
            }
            let kind = if stream == self.stream { Work::Copy } else { Work::Beside };
            self.timed(kind, "to the GPU", n, || check(cuMemcpyHtoDAsync_v2(to, slot.host, n, stream)))?;
        }
        self.sent(slot, stream, n)
    }
    /// Notes where the use of the slot ends.
    fn sent(&self, slot: &Slot, stream: Ptr, n: usize) -> io::Result<()> {
        // SAFETY: the event and the stream are this device's, whose context is active.
        unsafe {
            if let Err(e) = check(cuEventRecord(slot.event, stream)) {
                cuStreamSynchronize(stream);
                return Err(e);
            }
        }
        let mut stats = self.stats.get();
        stats.uploaded += n as u64;
        self.stats.set(stats);
        Ok(())
    }
    /// Lets kernels use `words`. Every access of the host is atomic, like those of another thread.
    pub(super) fn share(self: &Rc<Self>, words: &Arc<[AtomicU32]>) -> io::Result<Shared> {
        let (p, mut ptr, _active) = (words.as_ptr().cast_mut().cast(), 0, self.enter()?);
        // SAFETY: `Shared` keeps the words until the driver has let go of them. Their type allows writes through `&`.
        unsafe {
            check(cuMemHostRegister_v2(p, size_of_val(&**words), 2))?;
            if let Err(e) = check(cuMemHostGetDevicePointer_v2(&mut ptr, p, 0)) {
                cuMemHostUnregister(p);
                return Err(e);
            }
        }
        Ok(Shared { owner: self.clone(), ptr, words: words.clone() })
    }
    /// Has the driver of Windows start what is queued, which it otherwise holds back for more.
    pub(super) fn start(&self) -> io::Result<()> {
        if self.waits.get() {
            return Ok(());
        }
        let _active = self.enter()?;
        // SAFETY: the stream belongs to the device. 600 only says that it is not done yet.
        match unsafe { cuStreamQuery(self.stream) } { 600 => Ok(()), status => check(status) }
    }
    /// What is queued after this waits until word `at` is `value` or a little more. Where the GPU cannot wait, the host does.
    pub(super) fn wait_for(self: &Rc<Self>, s: &Shared, at: usize, value: u32) -> io::Result<()> {
        if !s.belongs(self) || at >= s.len() {
            return Err(io::Error::other("no such shared word"));
        }
        if !self.waits.get() {
            self.start()?;
            // The other half of the numbers is older. The thread of the relay answers in any case, also after an error.
            while s.words[at].load(Ordering::Acquire).wrapping_sub(value) > u32::MAX / 2 {
                std::hint::spin_loop();
            }
            return Ok(());
        }
        let _active = self.enter()?;
        // SAFETY: the word is there, and `Shared` waits for the stream before it goes.
        self.timed(Work::Wait, "wait for the CPU", 0, || unsafe { check(cuStreamWaitValue32_v2(self.stream, s.ptr + 4 * at as u64, value, 0)) })
    }
    /// Queues a copy of `b` to the host and returns at once.
    pub(super) fn read_later(self: &Rc<Self>, b: &Buffer) -> io::Result<Readback> {
        if !b.belongs(self) {
            return Err(io::Error::other("buffer belongs to another CUDA engine"));
        }
        // Prompts and partial batches vary by a few rows. An exact-size cache retains
        // page-locked memory for every length ever seen by a server.
        let (capacity, slot) = {
            let mut kept = self.reads.borrow_mut();
            let best = kept.iter().enumerate().filter(|(_, s)| s.0 >= b.size).min_by_key(|(_, s)| s.0);
            match best {
                Some((i, _)) => kept.swap_remove(i),
                None => (b.size.checked_next_power_of_two().unwrap_or(b.size), Slot::default()),
            }
        };
        let mut r = Readback { owner: self.clone(), slot, capacity, size: b.size };
        let _active = self.enter()?;
        // SAFETY: the page-locked buffer has `size` bytes and lives until `Readback` returned it, after the copy.
        unsafe {
            if r.slot.event.is_null() {
                check(cuEventCreate(&mut r.slot.event, 2))?;
            }
            if r.slot.host.is_null() {
                check(cuMemAllocHost_v2(&mut r.slot.host, capacity))?;
            }
            self.timed(Work::Copy, "to the CPU", b.size, || check(cuMemcpyDtoHAsync_v2(r.slot.host, b.ptr, b.size, self.stream)))?;
            if let Err(e) = check(cuEventRecord(r.slot.event, self.stream)) {
                cuStreamSynchronize(self.stream);
                return Err(e);
            }
        }
        let mut stats = self.stats.get();
        stats.downloaded += b.size as u64;
        self.stats.set(stats);
        Ok(r)
    }
    pub(super) fn copy(&self, dst: &Buffer, offset: usize, src: &Buffer) -> io::Result<()> {
        if offset > dst.size || src.size > dst.size - offset {
            return Err(io::Error::other("cache write exceeds capacity"));
        }
        dst.forget();
        let _active = self.enter()?;
        unsafe {
            check(cuMemcpyDtoDAsync_v2(
                dst.ptr + offset as u64,
                src.ptr,
                src.size,
                self.stream,
            ))
        }
    }
    /// Copies bytes `from..from + n` of `src` to `dst` at `at`.
    pub(super) fn copy_part(&self, dst: &Buffer, at: usize, src: &Buffer, from: usize, n: usize) -> io::Result<()> {
        let inside = |b: &Buffer, at: usize| at.checked_add(n).is_some_and(|end| end <= b.size);
        if !inside(dst, at) || !inside(src, from) {
            return Err(io::Error::other("copy outside its buffers"));
        }
        dst.forget();
        let _active = self.enter()?;
        // SAFETY: both ranges were checked, and the stream keeps the copy before any later free.
        unsafe { check(cuMemcpyDtoDAsync_v2(dst.ptr + at as u64, src.ptr + from as u64, n, self.stream)) }
    }
    /// Copies all of `src` to `dst`, one of which is on another device. This one's stream does it, so the caller orders the other
    /// device's work by events (`after`) and keeps both buffers until then.
    pub(super) fn copy_between(&self, dst: &Buffer, src: &Buffer) -> io::Result<()> {
        if dst.size != src.size {
            return Err(io::Error::other("copy between buffers of different sizes"));
        }
        dst.forget();
        let _active = self.enter()?;
        // SAFETY: each address comes with the context that owns it, both have `size` bytes, and the driver frees memory in the
        // order of the owner's stream, which the caller lets wait for this copy.
        self.timed(Work::Copy, "between GPUs", src.size, || unsafe {
            check(cuMemcpyPeerAsync(dst.ptr, dst.owner.context.0, src.ptr, src.owner.context.0, src.size, self.stream))
        })
    }
    /// Puts `rows` rows of `width` bytes, which `src` has one after the other, at byte `at` of the rows of `dst`, which have
    /// `pitch` bytes.
    pub(super) fn copy_columns(self: &Rc<Self>, dst: &Buffer, pitch: usize, at: usize, src: &Buffer, width: usize, rows: usize) -> io::Result<()> {
        let holds = |b: &Buffer, row: usize| b.belongs(self) && row.checked_mul(rows).is_some_and(|n| n <= b.size);
        if width == 0 || at.checked_add(width).is_none_or(|end| end > pitch) || !holds(dst, pitch) || !holds(src, width) {
            return Err(io::Error::other("copy outside its buffers"));
        }
        dst.forget();
        let _active = self.enter()?;
        // Kind 2 is device memory.
        let side = |device, x, pitch| Side { x, y: 0, kind: 2, host: null_mut(), device, array: null_mut(), pitch };
        let what = Copy2D { from: side(src.ptr, 0, width), to: side(dst.ptr, at, pitch), width, height: rows };
        // SAFETY: both ranges were checked, the driver reads `what` before it returns, and the stream keeps the copy before any
        // later free.
        self.timed(Work::Copy, "join rows", width * rows, || unsafe { check(cuMemcpy2DAsync_v2(&what, self.stream)) })
    }
    pub(super) fn read(&self, b: &Buffer) -> io::Result<Vec<f32>> {
        let mut out = Vec::with_capacity(b.size / 4);
        self.read_part(b, 0, b.size / 4 * 4, |x| out.extend(x.chunks_exact(4).map(|v| f32::from_ne_bytes([v[0], v[1], v[2], v[3]]))))?;
        Ok(out)
    }
    /// Gives `n` bytes from byte `at` on to `each`, in order. All parts but the last have `CHUNK` bytes.
    pub(super) fn read_part(&self, b: &Buffer, at: usize, n: usize, mut each: impl FnMut(&[u8])) -> io::Result<()> {
        if at.checked_add(n).is_none_or(|end| end > b.size) {
            return Err(io::Error::other("read outside its buffer"));
        }
        let _active = self.enter()?;
        let mut ring = self
            .staging
            .try_borrow_mut()
            .map_err(|_| io::Error::other("nested transfer"))?;
        let slot = &mut ring.slots[0];
        if !slot.event.is_null() {
            // A copy of the other stream may still read it.
            // SAFETY: the event is this device's.
            unsafe { check(cuEventSynchronize(slot.event))? };
        }
        // Keep downloads on the allocation stream too. Earlier DMA into or
        // out of this slot completes before the next queued copy touches it.
        unsafe {
            if slot.host.is_null() {
                check(cuMemAllocHost_v2(&mut slot.host, CHUNK))?;
                slot.host.cast::<u8>().write_bytes(0, CHUNK);
            }
            for offset in (0..n).step_by(CHUNK) {
                let n = (n - offset).min(CHUNK);
                self.timed(Work::Copy, "to the CPU", n, || {
                    check(cuMemcpyDtoHAsync_v2(slot.host, b.ptr + (at + offset) as u64, n, self.stream))
                })?;
                check(cuStreamSynchronize(self.stream))?;
                // The copy is over, and the slot has `CHUNK` bytes, all of them written at some time.
                each(std::slice::from_raw_parts(slot.host.cast::<u8>(), n));
            }
        }
        let mut stats = self.stats.get();
        stats.downloaded += n as u64;
        self.stats.set(stats);
        Ok(())
    }
    /// Caller validates kernel ABI, context identity and buffer extents.
    pub(super) unsafe fn launch(&self, k: Kernel, blocks: u32, args: &mut [Ptr]) -> io::Result<()> {
        // Eight warps share what they read.
        let warps = match k {
            Kernel::ProductFew | Kernel::ProductMany | Kernel::Choose | Kernel::WriteNorm | Kernel::GatedRead | Kernel::DeltaFew | Kernel::DeltaBlocks | Kernel::RowNorm => 8,
            Kernel::Fetch | Kernel::IndexCut | Kernel::IndexList | Kernel::IndexFilter | Kernel::AttendShared | Kernel::AttendSharedSpans => 8,
            Kernel::MixedRead | Kernel::HeadProducts | Kernel::LatentAttend | Kernel::SinkhornPrepare => 8,
            _ => 1,
        };
        unsafe { self.launch_warps(k, blocks, warps, args) }
    }
    /// The same with so many warps in a block, for kernels that take any number.
    pub(super) unsafe fn launch_warps(&self, k: Kernel, blocks: u32, warps: u32, args: &mut [Ptr]) -> io::Result<()> {
        let at = k as usize;
        let _active = self.enter()?;
        let name = NAMES[at].to_str().unwrap_or("");
        if warps > self.most.get()[at] {
            return Err(io::Error::other(format!("{name}: a block of {warps} warps does not fit into a core of this card")));
        }
        self.timed(Work::Kernel, name, 0, || unsafe {
            check(cuLaunchKernel(
                self.functions[at],
                blocks,
                1,
                1,
                32 * warps,
                1,
                1,
                0,
                self.stream,
                args.as_mut_ptr(),
                null_mut(),
            )).map_err(|e| io::Error::new(e.kind(), format!("{name} ({blocks} blocks of {warps} warps): {e}")))
        })?;
        let mut stats = self.stats.get();
        stats.launches += 1;
        self.stats.set(stats);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Also where the driver would go on in RAM.
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn buffers_end_where_the_card_does() {
        let d = Device::open(0).unwrap();
        let all = d.unused().unwrap().2;
        for recycle in [true, false] {
            let mut held = vec![];
            let e = loop {
                match d.allocate(256 << 20, recycle) {
                    Ok(b) => held.push(b),
                    Err(e) => break e,
                }
                assert!((held.len() as u64) << 28 <= all, "{} blocks", held.len());
            };
            assert!(!held.is_empty() && e.kind() == io::ErrorKind::OutOfMemory, "{e}");
        }
    }
    #[test]
    #[ignore = "needs a GPU"]
    fn growing_scratch_replaces_cold_buffers_without_exposing_padding() {
        let d = Device::open(0).unwrap();
        let cold: Vec<_> = (0..128).map(|i| d.allocate(1024 + i * 256, true).unwrap()).collect();
        drop(cold);
        let before = d.stats();
        for n in 199_001..=199_512 {
            let a = d.allocate(n * 4, true).unwrap();
            let b = d.allocate((n + 1) * 4, true).unwrap();
            assert_ne!(a.ptr, b.ptr);
            assert_eq!(a.size(), n * 4);
            assert_eq!(b.size(), (n + 1) * 4);
            assert!(d.write(&a, n * 4, &mut &[0u8; 4][..], 4).is_err());
        }
        let after = d.stats();
        assert_eq!(after.allocations - before.allocations, 2);
        assert_eq!(after.live_bytes, before.live_bytes);
        assert_eq!(after.uploaded, before.uploaded);
        assert_eq!(after.downloaded, before.downloaded);
        assert!(after.cached_bytes <= POOL_LIMIT);
        assert!(d.free.borrow().len() <= 128);
        assert_eq!(after.cached_bytes, d.free.borrow().iter().map(|p| p.0).sum::<usize>());
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn readbacks_share_capacity_without_sharing_contents() {
        let d = Device::open(0).unwrap();
        let read = |n: usize, value: f32| {
            let bytes = value.to_ne_bytes().repeat(n);
            let b = d.upload(&mut &bytes[..], bytes.len(), true).unwrap();
            d.read_later(&b).unwrap()
        };
        let mut bytes = 0;
        for n in 129..=256 {
            let first = read(n, n as f32);
            let second = read(385 - n, -1.);
            assert_eq!(second.wait().unwrap(), vec![-1.; 385 - n]);
            assert_eq!(first.wait().unwrap(), vec![n as f32; n]);
            bytes += 4 * 385;
        }
        assert_eq!(d.stats().downloaded, bytes);
        assert_eq!(d.stats().uploaded, bytes);
        drop(read(56, 3.));
        assert_eq!(read(30, 2.).wait().unwrap(), vec![2.; 30]);
        let kept = d.reads.borrow();
        assert_eq!(kept.len(), 2);
        assert!(kept.iter().all(|s| s.0 == 1024));
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn bursts_recycle_every_upload_event_and_release_their_sources() {
        use crate::sys::pool::Pool;
        let d = Device::open(0).unwrap();
        let p = Pool::new(4096, 1).unwrap();
        let memory = std::sync::Mutex::new(Locked::several(&d.context, 4096, 1).unwrap());
        p.memory_from(Arc::new(move |_| memory.lock().unwrap().pop()
            .map_or(Supply::Never, |slot| Supply::Now(Box::new(slot)))));
        let b = d.allocate(4096 * 8, true).unwrap();
        for value in 1..=16 {
            let bytes = (value as f32).to_ne_bytes().repeat(1024);
            p.fill(0, 4096, 4096).unwrap().pop().unwrap().finish(&bytes);
            let h = p.hold(0, 0..4096);
            assert!(h.locked());
            for i in 0..8 {
                d.write_held(true, &b, i * 4096, &h).unwrap();
            }
            drop(h);
            let events = {
                let uploads = d.held.borrow();
                uploads.pending.len() + uploads.idle.len()
            };
            d.join().unwrap();
            d.sync().unwrap();
            assert!(p.idle(0));
            let uploads = d.held.borrow();
            assert!(uploads.pending.is_empty());
            assert_eq!(uploads.idle.len(), events);
            assert!((1..=8).contains(&events));
            drop(uploads);
            assert_eq!(d.read_later(&b).unwrap().wait().unwrap(), vec![value as f32; 8192]);
        }
    }

    #[test]
    fn values_become_bytes_in_order() {
        // Few, and enough for the threads, in pieces that do not end with a value.
        for n in [0usize, 1, 5000, 700_000] {
            let x: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(2_654_435_761)).collect();
            let want: Vec<u8> = x.iter().flat_map(|v| v.to_ne_bytes()).collect();
            let mut got = vec![0; want.len()];
            let mut from = Values(&x, |v: &u32| v.to_ne_bytes());
            let (a, b) = got.split_at_mut(want.len() / 8 * 4);
            from.read_exact(a).unwrap();
            from.read_exact(b).unwrap();
            assert!(got == want);
            assert_eq!(from.read(&mut [0; 8]).unwrap(), 0);
        }
    }
}
