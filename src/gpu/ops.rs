//! Checked kernel launches. Each `Op` names its buffers and shapes; `Device::run` proves that the kernel stays inside
//! them, so that callers need no `unsafe`.
use crate::vision::encoder::Bend;
use super::{
    driver::{Buffer, Device, Kernel},
    exl3::Table,
    rows::{Parts, Stored, Units},
};
use crate::engine::{compute::Activation, rows::DeltaShape};
use std::{ffi::c_void, io, rc::Rc};

macro_rules! args { ($($a:expr),*) => { &mut [$((&raw const $a).cast::<c_void>().cast_mut()),*] }; }

/// The rows of one sequence in a pass, and the state that they read and move on.
pub(crate) type Run<'a> = (crate::engine::rows::Span, &'a Buffer);
/// The rows of one sequence after `start` tokens, and its cache.
pub(crate) struct Seen<'a> {
    pub k: &'a Stored,
    pub v: &'a Stored,
    pub sparse: Option<Keys<'a>>,
    /// The first token that the rows read.
    pub from: u32,
    pub start: u32,
    pub rows: u32,
}
/// The states of `runs` and their rows, as the kernels take them: the first row, and how many in the high half.
fn listed(runs: &[Run]) -> ([u64; ONES as usize], [u64; ONES as usize]) {
    let (mut states, mut rows) = ([0; ONES as usize], [0; ONES as usize]);
    for (i, (s, state)) in runs.iter().enumerate().take(ONES as usize) {
        (states[i], rows[i]) = (state.ptr, u64::from(s.at) | u64::from(s.rows) << 32);
    }
    (states, rows)
}

/// `rows` input rows unless said otherwise. All values are F32 and row-major.
pub(crate) enum Op<'a> {
    /// The three steps of an EXL3 product, for every job of the table.
    Exl3In { table: &'a Table, x: &'a Buffer, x_rows: u32, z: &'a Buffer },
    Exl3Mul { table: &'a Table, z: &'a Buffer, y: &'a Buffer },
    Exl3Out { table: &'a Table, y: &'a Buffer, out: &'a Buffer, count: u32, cap: f32 },
    /// Matrices with rows of `cols` weights times up to `ONES` rows of `x`, or a table's parts of one row.
    Products { jobs: &'a [Job<'a>], parts: Option<&'a Parts>, x: &'a Buffer, cols: u32, rows: u32 },
    /// The matrix starts at byte `from` of `w`.
    Matmul { w: &'a Buffer, from: usize, kind: u32, cols: u32, height: u32, x: &'a Buffer, y: &'a Buffer, rows: u32 },
    /// `pairs` holds `used` (row of `x`, weight) pairs for each output row, checked by `Engine::pairs`.
    Gather { x: &'a Buffer, pairs: &'a super::rows::Pairs, base: &'a Buffer, out: &'a Buffer, width: u32 },
    LayerNorm { x: &'a Buffer, gain: &'a Buffer, bias: &'a Buffer, out: &'a Buffer, width: u32, rows: u32, eps: f32 },
    Capped { x: &'a Buffer, n: u32, cap: f32 },
    /// The queries, keys and values of all heads of `qkv`, `[patch][q, k, v][head][value]`, as `kernels/src/image.rs` lays them
    /// out for so many `panels` of eight patches. `turns` has a cosine and a sine for each pair of a head's values, for each
    /// patch. `near`: the pairs are neighbours, or else half a head apart.
    ImageHeads { qkv: &'a Buffer, turns: &'a Buffer, to: [&'a Buffer; 3], heads: u32, size: u32, patches: u32, panels: u32, near: bool },
    /// Attention of every patch to every other, from what `ImageHeads` made: `[patch][head][value]`.
    ImageAttend { of: [&'a Buffer; 3], out: &'a Buffer, heads: u32, size: u32, patches: u32, panels: u32 },
    /// `how(x + bias) + base` for rows of `size` values, filled up with zeros to `wide`. Gated ones take two inputs a value.
    ImageUnit { x: &'a Buffer, bias: Option<&'a Buffer>, base: Option<&'a Buffer>, out: &'a Buffer, size: u32, wide: u32, rows: u32, how: Bend, scale: f32 },
    StreamsRead { x: &'a Buffer, weights: &'a Buffer, out: &'a Buffer, n: u32, streams: u32 },
    StreamsWrite { x: &'a Buffer, weights: &'a Buffer, update: &'a Buffer, n: u32, streams: u32 },
    /// Rows `at..at + rows` of `x` and `out`, whose channels start at `offset` of `total`. `count` taps, `apart` rows from
    /// each other.
    Convolve { x: &'a Buffer, taps: &'a Buffer, history: &'a Buffer, out: &'a Buffer, width: u32, at: u32, rows: u32, total: u32, offset: u32, count: u32, apart: u32, silu: bool },
    /// The same for all channels: up to three `(x, out, width)`, of up to `ONES` rows. `runs` have the histories.
    ConvolveFew { parts: &'a [(&'a Buffer, &'a Buffer, u32)], taps: &'a Buffer, runs: &'a [Run<'a>], count: u32, apart: u32, silu: bool },
    DeltaProduct { q: &'a Buffer, k: &'a Buffer, v: &'a Buffer, gate: &'a Buffer, ab: &'a Buffer, decay: &'a Buffer, norm: &'a Buffer, runs: &'a [Run<'a>], out: &'a Buffer, shape: DeltaShape, key_heads: u32, late: bool, eps: f32 },
    /// `AttendRows` for up to `ONES` rows of several sequences, one after the other from row 0 on. Their caches have the same formats.
    AttendSpans { q: &'a Buffer, on: &'a [Seen<'a>], out: &'a Buffer, heads: u32, kv_heads: u32, parts: u32 },
    /// Rows from `at` on of `q` and `weights`. `count` keys, each for `ratio` tokens.
    IndexScores { q: &'a Buffer, weights: Option<&'a Buffer>, keys: &'a Buffer, panels: Option<&'a Buffer>, count: u32, ratio: u32, out: &'a Buffer, heads: u32, width: u32, at: u32, start: u32, rows: u32 },
    /// The first `count` index keys as half floats, for the scores of many rows on the tensor cores.
    IndexKeys { keys: &'a Buffer, count: u32, out: &'a Buffer },
    IndexCut { scores: &'a Buffer, out: &'a Buffer, tokens: u32, top: u32, rows: u32 },
    /// The top keys in token order, one list shared by all query heads.
    IndexList { scores: &'a Buffer, out: &'a Buffer, at: u32, tokens: u32, top: u32, rows: u32 },
    /// `k` and `v` hold `kv_heads` rows a token. With several `parts`, `out` gets what `AttendJoin` reads, from row 0 on.
    AttendRows { q: &'a Buffer, k: &'a Stored, v: &'a Stored, sparse: Option<Keys<'a>>, out: &'a Buffer, heads: u32, kv_heads: u32, at: u32, from: u32, start: u32, rows: u32, parts: u32 },
    /// `width + 2` values for each part of a row. `at` counts rows of `out`.
    AttendJoin { x: &'a Buffer, out: &'a Buffer, width: u32, at: u32, rows: u32, parts: u32 },
    /// The same of `x`, `[part][row][width]`, and `ends`, `[part][row][2]`, as `AttendWeights` and a product make them.
    SegmentJoin { x: &'a Buffer, ends: &'a Buffer, out: &'a Buffer, width: u32, rows: u32, parts: u32 },
    /// The tokens of the `top` groups of `ratio` in each row of `groups`, and those after the last complete one: `(top + 1) * ratio`
    /// places a row. A row counts for its group unless it is `apart`.
    IndexTokens { groups: &'a Buffer, out: &'a Buffer, top: u32, ratio: u32, start: u32, rows: u32, apart: bool },
    /// The keys `[token][value]` and the values `[value][token]` of the first `tokens` rows, with zeros up to `cols` tokens.
    KvSheets { k: &'a Stored, v: &'a Stored, keys: &'a Buffer, values: &'a Buffer, from: u32, tokens: u32, cols: u32, kv_heads: u32, own: u32 },
    /// Rows `first..first + rows` of an attention after `start` tokens: the softmax of `s`, `[row][head][cols]`, in place.
    AttendWeights { s: &'a Buffer, sparse: Option<Sparse<'a>>, heads: u32, cols: u32, start: u32, first: u32, rows: u32, window: u32, part: Option<(u32, &'a Buffer, u32)> },
    /// Rows `at..at + rows` of `x` into the basis of turbo rows, or `back`. `out` may be `x`.
    KvTurn { x: &'a Buffer, out: &'a Buffer, width: u32, at: u32, rows: u32, back: bool },
    /// Rows from `from` on of `x`, to rows from `to` on.
    KvStore { x: &'a Buffer, from: u32, out: &'a Stored, to: u32, rows: u32 },
    /// `count` keys from the rows from `from` on of `x`, to keys from `to` on. `angles` has a row a key.
    IndexPool { x: &'a Buffer, from: u32, gain: &'a Buffer, angles: &'a Buffer, out: &'a Buffer, to: u32, count: u32, width: u32, ratio: u32, dims: u32, eps: f32 },
    /// `each` vectors a row.
    Rotate { x: &'a Buffer, angles: &'a Buffer, out: &'a Buffer, width: u32, each: u32, rows: u32, dims: u32 },
    StreamsNorm { x: &'a Buffer, gain: &'a Buffer, out: &'a Buffer, width: u32, rows: u32, streams: u32, eps: f32 },
    /// `mode` as in the kernel.
    StreamsRows { x: &'a Buffer, y: &'a Buffer, width: u32, rows: u32, streams: u32, mode: u32 },
    GatedMean { x: &'a Buffer, gates: &'a Buffer, out: &'a Buffer, width: u32, rows: u32, streams: u32 },
    /// `WriteEach`, if there is a write, then `StreamsNorm`, for up to `ONES` rows of up to 4096 values.
    WriteNorm { x: &'a Buffer, write: Option<&'a super::rows::Write>, gain: &'a Buffer, out: &'a Buffer, width: u32, rows: u32, streams: u32, eps: f32 },
    /// `GatedMean` with `gates = up * how(low)`.
    GatedRead { x: &'a Buffer, low: &'a Buffer, how: Activation, up: &'a super::Weight, out: &'a Buffer, width: u32, rows: u32, streams: u32 },
    /// `WriteEach`, if there is a write, and what `Mixing` in `engine::compute` says: the normed sum of the four streams, and the
    /// factors of every kind but the first. Rows of up to 4096 values.
    MixedRead { x: &'a Buffer, write: Option<(&'a Buffer, &'a Buffer)>, matrix: &'a Buffer, scales: &'a Buffer, base: &'a Buffer, gain: &'a Buffer, out: &'a Buffer, factors: Option<&'a Buffer>, width: u32, rows: u32, kinds: u32, eps: f32, floor: f32, magnitude: f32 },
    /// Matrix `h` of the stack `w`, of Q8_0, times vector `h` of each row. The vectors are `apart` values from each other.
    HeadProducts { w: &'a super::Weight, x: &'a Buffer, out: &'a Buffer, heads: u32, apart: u32, rows: u32 },
    /// `each` vectors a row: the first `still` values normed if there is a gain, the others turned, each with its neighbour.
    LatentRows { x: &'a Buffer, gain: Option<&'a Buffer>, angles: &'a Buffer, out: &'a Buffer, width: u32, still: u32, each: u32, rows: u32, eps: f32 },
    /// `count` keys from the rows from `from` on of `x` and `gates`, to keys from `to` on.
    GatedPool { x: &'a Buffer, gates: &'a Buffer, from: u32, bias: &'a Buffer, gain: &'a Buffer, angles: &'a Buffer, out: &'a Buffer, to: u32, count: u32, width: u32, still: u32, ratio: u32, eps: f32 },
    /// What the heads of rows `at..at + rows` find in `cache` after `start` tokens, `LATENT` values each.
    LatentAttend { q: &'a Buffer, near: &'a Buffer, angles: &'a Buffer, cache: &'a Stored, sinks: &'a Buffer, sparse: Option<Keys<'a>>, out: &'a Buffer, heads: u32, apart: u32, at: u32, start: u32, rows: u32, window: u32 },
    WriteEach { x: &'a Buffer, strengths: &'a Buffer, update: &'a Buffer, width: u32, rows: u32, streams: u32 },
    Matched { q: &'a Buffer, k: &'a Buffer, value: &'a Buffer, out: &'a Buffer, width: u32, rows: u32, streams: u32 },
    Activate { x: &'a Buffer, out: &'a Buffer, n: u32, sigmoid: bool, share: f32, scale: f32 },
    /// A value of `gate` for `each` values of `x`. Added to `base`, if any.
    /// `x * y`, value by value.
    Times { x: &'a Buffer, y: &'a Buffer, out: &'a Buffer, n: u32 },
    Gated { base: Option<&'a Buffer>, x: &'a Buffer, gate: &'a Buffer, out: &'a Buffer, n: u32, each: u32 },
    /// The two steps of the gated units of a table. `x` has `x_rows` rows.
    UnitsIn { table: &'a Units, x: &'a Buffer, x_rows: u32, out: &'a Buffer },
    UnitsOut { table: &'a Units, x: &'a Buffer, out: &'a Buffer },
    /// Chooses the experts of each row, fills `parts` and `pairs` with them, and writes a letter for each row at `at`.
    Choose { c: &'a super::relay::Choice<'a>, scores: &'a Buffer, input: &'a Buffer, parts: &'a Buffer, back: Option<&'a Buffer>, pairs: &'a Buffer },
    /// Only the choice, for any number of rows: `out` gets the experts of each row, best first, and their weights.
    Best { scores: &'a Buffer, bias: Option<&'a Buffer>, out: &'a Buffer, rows: u32, experts: u32, used: u32, softmax: bool, scale: f32 },
    /// The sums of what they gave, `x`, and of the answers.
    Collect { c: &'a super::relay::Choice<'a>, x: &'a Buffer, pairs: &'a Buffer, out: &'a Buffer },
    /// Matrix `which` (gate, up, down) of the parts of a table, times their rows of `x`, on the tensor cores.
    UnitProducts { table: &'a Parts, which: usize, x: &'a Buffer, x_rows: u32, out: &'a Buffer },
    /// `op` as in the kernel, with the shape that `transform_shape` checked.
    Transform { x: &'a Buffer, other: &'a Buffer, out: &'a Buffer, len: u32, others: u32, blocks: u32, n: u32, op: u32, eps: f32 },
    /// `kv_heads` zero: [head][token][value], or else [token][head][value].
    Attention { q: &'a Buffer, k: &'a Buffer, v: &'a Buffer, out: &'a Buffer, heads: u32, width: u32, tokens: u32, kv_heads: u32 },
    Matvec { w: &'a super::Weight, x: &'a Buffer, y: &'a Buffer, transposed_width: Option<u32> },
    Embedding { w: &'a super::Weight, out: &'a Buffer, token: u32 },
    /// The best of `n` scores by group, then the best of the groups.
    Select { x: &'a Buffer, scratch: &'a Buffer, out: &'a Buffer, n: u32, groups: u32, temperature: f32, seed: u32 },
    Route { scores: &'a Buffer, plan: &'a Buffer, count: u32, used: u32 },
    /// The matrices of a bank that the plan names, times `x`, or each its own row of `x` with `down`.
    Expert { bank: &'a super::Weight, x: &'a Buffer, plan: &'a Buffer, out: &'a Buffer, used: u32, down: bool },
    Combine { x: &'a Buffer, plan: &'a Buffer, out: &'a Buffer, width: u32, used: u32 },
    /// `state`: a bias, then a count for each score.
    Adjust { scores: &'a Buffer, state: &'a Buffer, n: u32, last: u32, frequency: f32, presence: f32 },
    Nucleus { scores: &'a Buffer, n: u32, temperature: f32, p: f32 },
}

/// Which keys the rows read.
#[derive(Clone, Copy)]
pub(crate) enum Keys<'a> {
    Scores(Sparse<'a>),
    List { indices: &'a Buffer, top: u32 },
}

/// One threshold and a tie breaker per row.
#[derive(Clone, Copy)]
pub(crate) struct Sparse<'a> {
    pub scores: &'a Buffer,
    pub cuts: &'a Buffer,
    /// Keys in a row of scores, each for `ratio` tokens.
    pub count: u32,
    pub ratio: u32,
    /// Whether an earlier row made the scores for this one.
    pub held: bool,
}

fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, why)
}
/// Product of sizes, or None when it does not fit.
fn count(dims: &[u32]) -> Option<usize> {
    dims.iter().try_fold(1usize, |a, &b| a.checked_mul(b as usize))
}

/// The groups of eight values that the image kernels take a head as.
pub(super) fn image_groups(size: u32, patches: u32, panels: u32) -> io::Result<u32> {
    if size == 0 || !size.is_multiple_of(4) || size > 128 || patches == 0 || !panels.is_multiple_of(8) || patches > panels.saturating_mul(8) {
        return Err(bad("unsupported image heads"));
    }
    Ok(if size <= 72 { 9 } else { 16 })
}
/// An address that a kernel does not use.
static NONE: u64 = 0;
static ZERO: u32 = 0;
/// Whether `kernels/src/packed.rs` can read rows of this type and length.
pub(super) fn tensor_cores(kind: u32, cols: u32) -> bool {
    let step = if matches!(kind, 0..=8 | 30 | 42 | 130..=134) { 64 } else { 256 };
    cols <= 1 << 15 && cols.is_multiple_of(step) && (matches!(kind, 0..=3 | 6..=8 | 10..=14 | 16..=18 | 21..=23 | 29 | 30 | 39 | 42 | 130..=134 | crate::gpu::EIGHT | crate::gpu::SIX))
}
/// Values of a latent, as in `kernels/src/latent.rs`.
pub(crate) const LATENT: u32 = 512;
/// Up to this many input rows go one by one.
pub(super) const ONES: u32 = 8;
/// The input rows of a block, as in the kernels.
pub(super) const FEW: u32 = 32;
pub(super) const MANY: u32 = 128;
/// The kernel for that many rows, and the rows of one of its blocks.
fn product(rows: u32) -> (Kernel, u32) {
    if rows <= FEW { (Kernel::ProductFew, FEW) } else { (Kernel::ProductMany, MANY) }
}
/// Types whose codes stand for entries of a table, which the warps of a block share.
fn has_table(kind: u32) -> bool {
    matches!(kind, 16..=18 | 21..=23 | 29)
}
/// The types that `gated_read` takes.
pub(super) fn gated_read(kind: u32) -> bool {
    matches!(kind, 12 | 13 | 23 | crate::gpu::EIGHT | crate::gpu::SIX)
}
/// Bytes of a row.
fn stride(kind: u32, cols: u32) -> io::Result<u32> {
    crate::gpu::bytes(kind, &[cols.into()]).and_then(|n| u32::try_from(n).map_err(io::Error::other))
}

/// The most half floats of a matrix in panels at a time. Few in tests, so that they make several parts.
const PANELS: u32 = if cfg!(test) { 1 << 17 } else { 16 << 20 };
/// Whether attention goes to the kernel for heads that share keys, which takes any number of parts.
pub(crate) fn shares_keys(rows: u32, heads: u32, kv_heads: u32, width: u32, formats: (u32, u32)) -> bool {
    formats == (0, 0) && rows <= ONES && (heads / kv_heads).is_multiple_of(8) && matches!(width, 32 | 64 | 128 | 256)
}
/// Whether rows with key lists of their own go to the tensor cores, a warp for all heads that share keys. Few rows keep the
/// kernels that sum up in single precision.
pub(crate) fn gathers(rows: u32, heads: u32, kv_heads: u32, width: u32) -> bool {
    rows > ONES && heads / kv_heads <= 16 && matches!(width, 64 | 128 | 256)
}
/// Whether the scores of index keys can come from the tensor cores, which take four heads at a time.
pub(crate) fn index_panels(heads: u32, width: u32) -> bool {
    (1..=16).contains(&heads) && width == 128
}
/// From this many rows on, the choice of keys looks for candidates first.
const FILTERED: u32 = 16;
/// Rows and columns of a tile in `kernels/src/panels.rs`.
const TILE: u32 = 64;
/// Matrices of one launch.
pub(super) const JOBS: usize = 6;
/// The most values that kernels round beside their results: a few rows of the widest input.
const ROUNDED: u32 = 1 << 16;
/// A matrix of `height` rows and where its results go. Without `w`: matrix `which` of every part of a table.
#[derive(Clone, Copy)]
pub(crate) struct Job<'a> {
    pub w: Option<&'a Buffer>,
    pub which: usize,
    pub kind: u32,
    pub height: u32,
    pub y: &'a Buffer,
}

impl Device {
    /// `b` belongs to this device and holds the product of `dims` 4-byte values.
    /// The values of `x` in bytes, as `product_one` wants them for packed weights. Made once for all matrices.
    fn rounded(self: &Rc<Self>, x: &Buffer) -> io::Result<Rc<Buffer>> {
        self.rounds.set(true);
        if let Some(r) = x.known() {
            return Ok(r);
        }
        let n = u32::try_from(x.size() / 4).map_err(io::Error::other)?;
        if !x.belongs(self) || !n.is_multiple_of(32) {
            return Err(bad("rows that cannot be rounded"));
        }
        let out = self.bytes(n)?;
        let (from, to) = (x.ptr, out.ptr);
        unsafe { self.launch(Kernel::RoundRows, n / 32, args![from, to, n]) }?;
        x.know(&out);
        Ok(out)
    }
    /// The values of `x` as half floats, for products of many rows. Made once for all matrices.
    fn halves(self: &Rc<Self>, x: &Buffer) -> io::Result<Rc<Buffer>> {
        let n = u32::try_from(x.size() / 4).map_err(io::Error::other)?;
        if !x.belongs(self) || !n.is_multiple_of(4) || !x.ptr.is_multiple_of(16) {
            return Err(bad("rows that cannot become half floats"));
        }
        x.halves(0, || {
            let out = self.allocate(n as usize * 2, true)?;
            let (from, to) = (x.ptr, out.ptr);
            unsafe { self.launch_warps(Kernel::HalfRows, n.div_ceil(1024), 8, args![from, to, n]) }?;
            Ok(Rc::new(out))
        })
    }
    /// A tall matrix times many rows of `x`, by way of panels as in `kernels/src/panels.rs`. Those of `x` serve all matrices,
    /// those of the matrix are made for this product.
    fn panels(self: &Rc<Self>, w: u64, kind: u32, [cols, height, rows]: [u32; 3], x: &Buffer, y: &Buffer) -> io::Result<()> {
        let blocks = |dims: &[u32]| count(dims).and_then(|n| u32::try_from(n).ok()).ok_or_else(|| bad("too many blocks"));
        let all = u32::try_from(x.size() / 4).map_err(io::Error::other)? / cols;
        let x = x.halves(cols, || {
            let tall = all.next_multiple_of(TILE);
            let out = self.allocate(count(&[tall, cols]).ok_or_else(|| bad("too many rows"))? * 2, true)?;
            let (from, to) = (x.ptr, out.ptr);
            unsafe { self.launch_warps(Kernel::InputPanels, blocks(&[tall, cols / 4])?.div_ceil(256), 8, args![from, to, cols, all, tall]) }?;
            Ok(Rc::new(out))
        })?;
        let stride = stride(kind, cols)?;
        let most = (PANELS / cols / TILE * TILE).max(TILE);
        let mut first = 0;
        while first < height {
            let n = most.min(height - first);
            let high = n.next_multiple_of(TILE);
            let made = self.allocate(count(&[high, cols]).ok_or_else(|| bad("too many rows"))? * 2, true)?;
            let (from, to) = (w + first as u64 * stride as u64, made.ptr);
            unsafe { self.launch_warps(Kernel::WeightPanels, blocks(&[high, cols.div_ceil(256)])?.div_ceil(8), 8, args![from, to, cols, n, high, stride, kind]) }?;
            let (w, x, y) = (made.ptr, x.ptr, y.ptr + 4 * first as u64);
            let tiles = blocks(&[rows.div_ceil(TILE), high / TILE])?;
            let warps = self.warps_of_a_tile(tiles);
            let kernel = if warps == 4 { Kernel::PanelSplit } else { Kernel::PanelProduct };
            unsafe { self.launch_warps(kernel, tiles, warps, args![w, x, y, cols, n, rows, height]) }?;
            first += n;
        }
        Ok(())
    }
    /// The same for FP4 and FP8, by way of bytes as in `kernels/src/small.rs`.
    fn small(self: &Rc<Self>, w: u64, kind: u32, [cols, height, rows]: [u32; 3], x: &Buffer, y: &Buffer) -> io::Result<()> {
        let blocks = |dims: &[u32]| count(dims).and_then(|n| u32::try_from(n).ok()).ok_or_else(|| bad("too many blocks"));
        // The bytes and the scales: E4M3 and a float, whole numbers and a float, or whole numbers and two half floats.
        let form = match kind { crate::quant::blocks::FP8 => 0u32, 39 => 1, _ => 2 };
        let room = |rows: u32| count(&[rows, cols / 32, 36]).ok_or_else(|| bad("too many rows"));
        let all = u32::try_from(x.size() / 4).map_err(io::Error::other)? / cols;
        let tall = all.next_multiple_of(TILE);
        // Beside the layouts of `panels` and `halves`, which are numbers of columns.
        let x = x.halves(cols | if form == 0 { 1 << 30 } else { 1 << 31 }, || {
            let out = self.allocate(room(tall)?, true)?;
            let (from, to) = (x.ptr, out.ptr);
            // SAFETY: `x` has `all` rows, and `room` is a byte for each value and a float for 32 of them.
            unsafe { self.launch_warps(Kernel::SmallRows, blocks(&[tall, cols / 32])?.div_ceil(8), 8, args![from, to, cols, all, tall, form]) }?;
            Ok(Rc::new(out))
        })?;
        let stride = stride(kind, cols)?;
        let most = (2 * PANELS / cols / TILE * TILE).max(TILE);
        let mut first = 0;
        while first < height {
            let n = most.min(height - first);
            let high = n.next_multiple_of(TILE);
            let made = self.allocate(room(high)?, true)?;
            let (from, to) = (w + first as u64 * stride as u64, made.ptr);
            // SAFETY: the caller checked the matrix, of which these are rows, and `room` is as above.
            unsafe { self.launch_warps(Kernel::SmallWeights, blocks(&[high, (cols / 32).div_ceil(4)])?.div_ceil(8), 8, args![from, to, cols, n, high, stride, kind]) }?;
            let (w, x, y) = (made.ptr, x.ptr, y.ptr + 4 * first as u64);
            let tiles = blocks(&[rows.div_ceil(TILE), high / TILE])?;
            let warps = self.warps_of_a_tile(tiles);
            // SAFETY: both sides were made above for whole tiles, and the caller checked `rows` rows of `height` in `y`.
            let (split, blocks, warps) = if warps == 4 { (1u32, tiles, 4) } else { (0, blocks(&[rows.div_ceil(4 * TILE), high.div_ceil(2 * TILE)])?, 8) };
            unsafe { self.launch_warps(Kernel::SmallProduct, blocks, warps, args![w, x, y, cols, n, rows, height, tall, form, split]) }?;
            first += n;
        }
        Ok(())
    }
    /// A core runs four warps at once. If one for each tile leaves many idle at the end, four for each are faster, although they
    /// have to add up their sums.
    fn warps_of_a_tile(&self, tiles: u32) -> u32 {
        let cores = self.cores();
        if 8 * tiles.div_ceil(cores) < 7 * 4 * tiles.div_ceil(4 * cores) { 4 } else { 1 }
    }
    /// Room for `n` rounded values, with a scale and a sum for each 32.
    fn bytes(self: &Rc<Self>, n: u32) -> io::Result<Rc<Buffer>> {
        self.allocate(n as usize / 32 * 40, true).map(Rc::new)
    }
    /// Where a kernel that writes all of `out` leaves the rounded values too. Null for long inputs, whose products take half
    /// floats, and before any product has read some: models without packed weights never do.
    fn beside(self: &Rc<Self>, out: &Buffer, n: u32) -> io::Result<u64> {
        out.forget();
        if !self.rounds.get() || n > ROUNDED || !n.is_multiple_of(32) || out.size() != n as usize * 4 {
            return Ok(0);
        }
        let r = self.bytes(n)?;
        out.know(&r);
        Ok(r.ptr)
    }
    /// Matrices times the same few rows, in one launch.
    fn products(self: &Rc<Self>, jobs: &[Job], parts: Option<&Parts>, x: &Buffer, cols: u32, rows: u32) -> io::Result<()> {
        // Several rows of input are read at once by one kernel for floats and another for packed weights.
        if parts.is_none() && (2..=ONES).contains(&rows) && jobs.iter().any(|j| j.kind == 0) && jobs.iter().any(|j| j.kind != 0) {
            let (floats, packed): (Vec<Job>, Vec<Job>) = jobs.iter().copied().partition(|j| j.kind == 0);
            self.products(&floats, parts, x, cols, rows)?;
            return self.products(&packed, parts, x, cols, rows);
        }
        // A launch has room for one table of codes, that of its first matrix.
        let mut tables: Vec<u32> = jobs.iter().map(|j| j.kind).filter(|&k| has_table(k)).collect();
        tables.sort_unstable();
        tables.dedup();
        let Some(&first) = tables.first() else {
            return self.products_of(jobs, parts, x, cols, rows);
        };
        for kind in tables {
            let mut some: Vec<Job> = jobs.iter().copied().filter(|j| j.kind == kind || kind == first && !has_table(j.kind)).collect();
            some.sort_by_key(|j| j.kind != kind);
            self.products_of(&some, parts, x, cols, rows)?;
        }
        Ok(())
    }
    fn products_of(self: &Rc<Self>, jobs: &[Job], parts: Option<&Parts>, x: &Buffer, cols: u32, rows: u32) -> io::Result<()> {
        let (table, index, count) = match parts {
            None => (0, 0, rows),
            Some(t) => {
                let Some((p, n)) = &t.parts[0] else { return Ok(()) };
                self.holds(p, &[*n, 8])?;
                self.holds(&t.index, &[t.count])?;
                // The way back reads the rows that the way in made.
                let back = jobs.iter().any(|j| j.which == 2);
                if back && jobs.len() > 1 || if back { t.count } else { t.reach } > rows {
                    return Err(bad("a gated unit reads a row that is not there"));
                }
                (p.ptr, if back { 0 } else { t.index.ptr }, *n)
            }
        };
        self.holds(x, &[rows, cols])?;
        if jobs.is_empty() || jobs.len() > JOBS || !x.ptr.is_multiple_of(16) {
            return Err(bad("unsuitable products"));
        }
        let (mut list, mut total) = ([[0u64; 4]; JOBS], 0u64);
        for (to, j) in list.iter_mut().zip(jobs) {
            if !tensor_cores(j.kind, cols) {
                return Err(bad("unsupported matrix"));
            }
            self.holds(j.y, &[parts.map_or(rows, |t| t.count), j.height])?;
            j.y.forget();
            let w = match j.w {
                Some(w) if parts.is_none() => {
                    let need = crate::gpu::bytes(j.kind, &[cols as u64, j.height as u64])?;
                    if !w.belongs(self) || need > w.size() as u64 {
                        return Err(bad("short matrix"));
                    }
                    w.ptr
                }
                None if parts.is_some() => 0,
                _ => return Err(bad("a matrix without a place")),
            };
            *to = [w, j.y.ptr, u64::from(j.height) | u64::from(stride(j.kind, cols)?) << 32, u64::from(j.kind) | (j.which as u64) << 32];
            total += u64::from(j.height);
        }
        // The others are read as floats.
        let packed = |j: &Job| !matches!(j.kind, 0 | 1 | 30 | 131..=134);
        if parts.is_none() && (2..=ONES).contains(&rows) && jobs.iter().all(packed) {
            let each = (total / u64::from(64 * self.cores())).clamp(1, 4) as u32;
            let n = jobs.iter().map(|j| j.height.div_ceil(each)).sum::<u32>();
            let (r, all) = (self.rounded(x)?, x.size() as u32 / 4);
            // More would not fit beside each other in a core, with all the registers that they need.
            let (r, warps) = (r.ptr, 4u32);
            let head: &mut [*mut c_void] = args![r, all, cols, rows, each, warps];
            let mut args: Vec<*mut c_void> = head.to_vec();
            args.extend(list.iter().flatten().map(|v| (&raw const *v).cast::<c_void>().cast_mut()));
            // SAFETY: every buffer was checked above, and the kernel stops at `rows` times the rows of each matrix.
            return unsafe { self.launch_warps(if rows <= 4 { Kernel::ProductFour } else { Kernel::ProductEight }, n.div_ceil(warps), warps, &mut args) };
        }
        if parts.is_none() && (2..=ONES).contains(&rows) && jobs.iter().all(|j| matches!(j.kind, 1 | 30 | 131..=134)) {
            let n = jobs.iter().map(|j| j.height.div_ceil(16)).sum::<u32>();
            // Short matrices leave cores without a block, and more warps would make these finish no sooner.
            let warps = if 3 * u64::from(n) >= 16 * u64::from(self.cores()) { 8u32 } else { 4 };
            let head: &mut [*mut c_void] = args![x.ptr, cols, rows, warps];
            let mut args: Vec<*mut c_void> = head.to_vec();
            args.extend(list.iter().flatten().map(|v| (&raw const *v).cast::<c_void>().cast_mut()));
            // SAFETY: every buffer was checked above, and the kernel stops at `rows` times the rows of each matrix.
            return unsafe { self.launch_warps(Kernel::PlainRows, n, warps, &mut args) };
        }
        if parts.is_none() && (2..=ONES).contains(&rows) && jobs.iter().all(|j| j.kind == 0) {
            let each = (total / u64::from(64 * self.cores())).clamp(1, 4) as u32;
            let n = jobs.iter().map(|j| j.height.div_ceil(each)).sum::<u32>();
            let warps = 4u32;
            let head: &mut [*mut c_void] = args![x.ptr, cols, rows, each, warps];
            let mut args: Vec<*mut c_void> = head.to_vec();
            args.extend(list.iter().flatten().map(|v| (&raw const *v).cast::<c_void>().cast_mut()));
            // SAFETY: every buffer was checked above, and the kernel stops at `rows` times the rows of each matrix.
            return unsafe { self.launch_warps(Kernel::FloatRows, n.div_ceil(warps), warps, &mut args) };
        }
        let small = jobs.iter().all(|j| matches!(j.kind, 0 | crate::gpu::EIGHT));
        // About as many warps as the GPU can hold. Packed weights of most types take four rows at once.
        let four = !small && jobs.iter().any(packed);
        let each = if four { 4 } else { (total * u64::from(count) / u64::from(64 * self.cores())).clamp(1, 4) as u32 };
        let n = jobs.iter().map(|j| u64::from(j.height.div_ceil(each)) * u64::from(count)).sum::<u64>();
        let n = u32::try_from(n).map_err(io::Error::other)?;
        // Neighbouring rows are read together, once every core has some.
        let warps = if four { 4 } else if 3 * u64::from(n) >= 64 * u64::from(self.cores()) { 8 } else { 1 };
        let packed = jobs.iter().any(packed);
        let (rounded, all) = (if packed { Some(self.rounded(x)?) } else { None }, x.size() as u32 / 4);
        let (x, r) = (x.ptr, rounded.as_ref().map_or(0, |r| r.ptr));
        let head: &mut [*mut c_void] = args![table, index, x, r, all, cols, count, each, warps];
        let mut args: Vec<*mut c_void> = head.to_vec();
        args.extend(list.iter().flatten().map(|v| (&raw const *v).cast::<c_void>().cast_mut()));
        // SAFETY: every buffer was checked above, and the kernel stops at `count` times the rows of each matrix.
        unsafe { self.launch_warps(if small { Kernel::ProductSmall } else { Kernel::ProductOne }, n.div_ceil(warps), warps, &mut args) }
    }
    /// The first row of `runs`, which follow each other, and one past the last.
    fn run_rows(&self, runs: &[Run]) -> io::Result<(u32, u32)> {
        let first = runs.first().map_or(0, |r| r.0.at);
        let next = |end: u32, (s, _): &Run| (s.at == end && s.rows > 0).then(|| end.checked_add(s.rows)).flatten();
        let end = runs.iter().try_fold(first, next).filter(|&n| n > first);
        end.map(|n| (first, n)).ok_or_else(|| bad("sequences that do not follow each other"))
    }
    fn holds(self: &Rc<Self>, b: &Buffer, dims: &[u32]) -> io::Result<()> {
        let bytes = count(dims).and_then(|n| n.checked_mul(4));
        if b.belongs(self) && bytes.is_some_and(|n| n > 0 && n <= b.size()) {
            Ok(())
        } else {
            Err(bad("kernel buffer too small or of another engine"))
        }
    }

    /// Columns and rows of `count` matrices of a type with a kernel, which their buffer holds.
    fn packed(self: &Rc<Self>, w: &super::Weight, count: u64) -> io::Result<(u32, u32)> {
        let need = crate::gpu::bytes(w.kind, &[w.dims[0], w.dims[1], count])?;
        if !crate::gpu::readable(w.kind) || !w.buffer.belongs(self) || need > w.buffer.size() as u64 {
            return Err(bad("unsupported or short matrix"));
        }
        let size = |n: u64| u32::try_from(n).map_err(io::Error::other);
        Ok((size(w.dims[0])?, size(w.dims[1])?))
    }

    pub(super) fn run(self: &Rc<Self>, op: Op<'_>) -> io::Result<()> {
        let blocks = |dims: &[u32]| {
            count(dims)
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0 && n <= i32::MAX as u32)
                .ok_or_else(|| bad("invalid kernel size"))
        };
        let skip = |b: &Buffer, dims: &[u32]| b.ptr + 4 * count(dims).unwrap_or(0) as u64;
        // SAFETY (each launch): the arguments have the order and types of the kernel of that name in
        // kernels/src/device.rs, and the checks before it cover every address the kernel forms from them.
        match op {
            Op::Exl3In { table: t, x, x_rows, z } => {
                self.holds(&t.jobs, &[t.count, 8])?;
                self.holds(&t.index, &[t.count, t.lanes])?;
                self.holds(x, &[x_rows, t.cols])?;
                self.holds(z, &[t.count, t.lanes, t.cols])?;
                if t.reach > x_rows {
                    return Err(bad("EXL3 job reads a row that is not there"));
                }
                let n = blocks(&[t.count, t.lanes, t.cols / 128])?;
                let (j, i, x, z) = (t.jobs.ptr, t.index.ptr, x.ptr, z.ptr);
                unsafe { self.launch(Kernel::Exl3In, n, args![j, i, x, z, t.cols, t.lanes]) }
            }
            Op::Exl3Mul { table: t, z, y } => {
                self.holds(&t.jobs, &[t.count, 8])?;
                self.holds(z, &[t.count, t.lanes, t.cols])?;
                self.holds(y, &[t.count, t.parts, t.lanes, t.rows])?;
                let n = blocks(&t.warps())?;
                let (j, z, y) = (t.jobs.ptr, z.ptr, y.ptr);
                let k = if t.lanes >= 64 { Kernel::Exl3Many } else { Kernel::Exl3Mul };
                unsafe { self.launch(k, n, args![j, z, y, t.cols, t.rows, t.lanes, t.parts]) }
            }
            Op::Exl3Out { table: t, y, out, count: rows, cap } => {
                out.forget();
                self.holds(&t.jobs, &[t.count, 8])?;
                self.holds(y, &[t.count, t.parts, t.lanes, t.rows])?;
                self.holds(out, &[rows, t.rows])?;
                let n = blocks(&[t.count, t.lanes, t.rows / 128])?;
                let (j, y, o) = (t.jobs.ptr, y.ptr, out.ptr);
                unsafe { self.launch(Kernel::Exl3Out, n, args![j, y, o, t.rows, t.lanes, t.parts, rows, cap]) }
            }
            Op::Products { jobs, parts, x, cols, rows } => self.products(jobs, parts, x, cols, rows),
            Op::Matmul { w, from, kind, cols, height, x, y, rows } => {
                y.forget();
                let need = crate::gpu::bytes(kind, &[cols as u64, height as u64])?;
                if !crate::gpu::readable(kind) || !w.belongs(self) || !from.is_multiple_of(16) || (from as u64).checked_add(need).is_none_or(|end| end > w.size() as u64) {
                    return Err(bad("unsupported or short matrix"));
                }
                self.holds(x, &[rows, cols])?;
                self.holds(y, &[rows, height])?;
                let at = w.ptr + from as u64;
                if rows <= ONES && from == 0 && tensor_cores(kind, cols) && x.ptr.is_multiple_of(16) {
                    return self.products(&[Job { w: Some(w), which: 0, kind, height, y }], None, x, cols, rows);
                }
                if tensor_cores(kind, cols) && x.ptr.is_multiple_of(16) && rows > FEW && height >= 1024 {
                    if matches!(kind, 39 | crate::quant::blocks::FP4) || kind == crate::quant::blocks::FP8 && self.has_fp8() {
                        return self.small(at, kind, [cols, height, rows], x, y);
                    }
                    return self.panels(at, kind, [cols, height, rows], x, y);
                }
                if tensor_cores(kind, cols) && x.ptr.is_multiple_of(16) {
                    // Blocks for many rows are better only if there are enough of them for all cores.
                    let few = rows.div_ceil(MANY) * height.div_ceil(64) < self.cores();
                    let (kernel, tokens) = product(if few { FEW } else { rows });
                    let n = blocks(&[rows.div_ceil(tokens), height.div_ceil(64)])?;
                    let stride = stride(kind, cols)?;
                    let h = self.halves(x)?;
                    let (w, x, y) = (at, h.ptr, y.ptr);
                    return unsafe { self.launch(kernel, n, args![w, NONE, NONE, x, y, cols, height, stride, rows, kind, ZERO]) };
                }
                if matches!(kind, crate::gpu::EIGHT | crate::gpu::SIX) {
                    return Err(bad("the input is not aligned"));
                }
                let n = blocks(&[rows, height])?;
                let (w, x, y) = (at, x.ptr, y.ptr);
                unsafe { self.launch(Kernel::Matmul, n, args![w, x, y, cols, height, kind]) }
            }
            Op::Gather { x, pairs, base, out, width } => {
                out.forget();
                if pairs.reach > 0 {
                    self.holds(x, &[pairs.reach, width])?;
                } else if !x.belongs(self) {
                    return Err(bad("kernel buffer of another engine"));
                }
                self.holds(&pairs.buffer, &[pairs.rows, pairs.used, 2])?;
                self.holds(base, &[pairs.rows, width])?;
                self.holds(out, &[pairs.rows, width])?;
                let n = blocks(&[pairs.rows, width.div_ceil(32)])?;
                let (x, p, b, o) = (x.ptr, pairs.buffer.ptr, base.ptr, out.ptr);
                unsafe { self.launch(Kernel::Gather, n, args![x, p, b, o, width, pairs.used]) }
            }
            Op::LayerNorm { x, gain, bias, out, width, rows, eps } => {
                out.forget();
                self.holds(x, &[rows, width])?;
                self.holds(out, &[rows, width])?;
                self.holds(gain, &[width])?;
                self.holds(bias, &[width])?;
                let (x, g, b, o) = (x.ptr, gain.ptr, bias.ptr, out.ptr);
                unsafe { self.launch(Kernel::LayerNorm, blocks(&[rows])?, args![x, g, b, o, width, eps]) }
            }
            Op::Capped { x, n, cap } => {
                self.holds(x, &[n])?;
                let (x, r) = (x.ptr, self.beside(x, n)?);
                unsafe { self.launch(Kernel::Capped, n.div_ceil(32), args![x, n, cap, r]) }
            }
            Op::StreamsRead { x, weights, out, n, streams } => {
                out.forget();
                self.holds(x, &[streams, n])?;
                self.holds(weights, &[streams])?;
                self.holds(out, &[n])?;
                blocks(&[streams, n])?;
                let (x, w, o) = (x.ptr, weights.ptr, out.ptr);
                unsafe { self.launch(Kernel::StreamsRead, n.div_ceil(32), args![x, w, o, n, streams]) }
            }
            Op::StreamsWrite { x, weights, update, n, streams } => {
                x.forget();
                self.holds(x, &[streams, n])?;
                self.holds(weights, &[streams, 2])?;
                self.holds(update, &[n])?;
                blocks(&[streams, n])?;
                let (x, w, u) = (x.ptr, weights.ptr, update.ptr);
                unsafe { self.launch(Kernel::StreamsWrite, n.div_ceil(32), args![x, w, u, n, streams]) }
            }
            Op::Convolve { x, taps, history, out, width, at, rows, total, offset, count, apart, silu } => {
                out.forget();
                let end = at.checked_add(rows).ok_or_else(|| bad("too many rows"))?;
                if offset.checked_add(width).is_none_or(|n| n > total) {
                    return Err(bad("channels outside the convolution"));
                }
                self.holds(x, &[end, width])?;
                self.holds(out, &[end, width])?;
                if count < 2 || apart == 0 {
                    return Err(bad("convolution without a history"));
                }
                self.holds(taps, &[total, count])?;
                self.holds(history, &[count - 1, apart, total])?;
                blocks(&[end, width])?;
                blocks(&[count, apart, total])?;
                let (x, o) = (skip(x, &[at, width]), skip(out, &[at, width]));
                let (w, h, silu) = (taps.ptr, history.ptr, u32::from(silu));
                unsafe { self.launch(Kernel::Convolve, blocks(&[rows.div_ceil(((count - 1) * apart).max(64)), width.div_ceil(32)])?, args![x, w, h, o, width, rows, total, offset, count, apart, silu]) }
            }
            Op::ConvolveFew { parts, taps, runs, count, apart, silu } => {
                let (first, end) = self.run_rows(runs)?;
                let total = parts.iter().try_fold(0u32, |n, p| n.checked_add(p.2)).ok_or_else(|| bad("too many channels"))?;
                if parts.is_empty() || parts.len() > 3 || end - first > ONES || count < 2 || apart == 0 || parts.iter().any(|p| !p.2.is_multiple_of(32)) {
                    return Err(bad("unsuitable convolution"));
                }
                self.holds(taps, &[total, count])?;
                for (_, history) in runs {
                    self.holds(history, &[count - 1, apart, total])?;
                }
                blocks(&[count, apart, total])?;
                let mut list = [(0u64, 0u64, 0u32); 3];
                for (to, &(x, out, width)) in list.iter_mut().zip(parts) {
                    self.holds(x, &[end, width])?;
                    out.forget();
                    self.holds(out, &[end, width])?;
                    *to = (x.ptr, out.ptr, width);
                }
                let ([(x0, y0, a), (x1, y1, b), (x2, y2, c)], w, silu) = (list, taps.ptr, u32::from(silu));
                let (s, r) = listed(runs);
                let mut args = args![x0, y0, x1, y1, x2, y2, a, b, c, w, total, count, apart, silu].to_vec();
                args.extend(s.iter().chain(&r).map(|v| (&raw const *v).cast::<c_void>().cast_mut()));
                unsafe { self.launch(Kernel::ConvolveFew, blocks(&[total / 32, runs.len() as u32])?, &mut args) }
            }
            Op::DeltaProduct { q, k, v, gate, ab, decay, norm, runs, out, shape, key_heads, late, eps } => {
                let DeltaShape { heads, keys, values, steps } = shape;
                let (first, end) = self.run_rows(runs)?;
                if values > 256 {
                    return Err(bad("DeltaProduct values wider than 256"));
                }
                if key_heads == 0 || !heads.is_multiple_of(key_heads) {
                    return Err(bad("heads cannot share the keys evenly"));
                }
                self.holds(q, &[end, key_heads, keys])?;
                self.holds(k, &[end, key_heads, steps, keys])?;
                self.holds(v, &[end, heads, steps, values])?;
                self.holds(gate, &[end, heads, values])?;
                self.holds(ab, &[end, heads, 1 + steps])?;
                self.holds(decay, &[2, heads])?;
                self.holds(norm, &[heads, values])?;
                for (_, state) in runs {
                    self.holds(state, &[heads, keys, values])?;
                }
                self.holds(out, &[end, heads, values])?;
                let (d, n, late) = (decay.ptr, norm.ptr, u32::from(late));
                let fast = keys == 128 && values.is_multiple_of(32) && steps < 16 && [q, k].iter().all(|b| b.ptr.is_multiple_of(16));
                // Few rows go through one launch for all sequences, others through one for each.
                let few = fast && end - first <= ONES;
                if few {
                    let (q, k, v, ab, o) = (q.ptr, k.ptr, v.ptr, ab.ptr, out.ptr);
                    let (s, r) = listed(runs);
                    let mut args = args![q, k, v, ab, d, o, heads, values, steps, key_heads].to_vec();
                    args.extend(s.iter().chain(&r).map(|v| (&raw const *v).cast::<c_void>().cast_mut()));
                    unsafe { self.launch(Kernel::DeltaFew, blocks(&[heads, values / 32, runs.len() as u32])?, &mut args) }?;
                } else {
                    out.forget();
                }
                for (span, state) in runs.iter().filter(|_| !few) {
                    let (at, rows, s) = (span.at, span.rows, state.ptr);
                    let (q, k) = (skip(q, &[at, key_heads, keys]), skip(k, &[at, key_heads, steps, keys]));
                    let (v, g) = (skip(v, &[at, heads, steps, values]), skip(gate, &[at, heads, values]));
                    let (ab, o) = (skip(ab, &[at, heads, 1 + steps]), skip(out, &[at, heads, values]));
                    if fast {
                        unsafe { self.launch(Kernel::DeltaBlocks, blocks(&[heads, values / 32])?, args![q, k, v, ab, d, s, o, heads, values, steps, rows, key_heads]) }?;
                    } else {
                        unsafe {
                            self.launch(Kernel::DeltaProduct, blocks(&[heads])?, args![q, k, v, g, ab, d, n, s, o, heads, keys, values, steps, rows, eps, key_heads, late])
                        }?;
                    }
                }
                if !fast {
                    return Ok(());
                }
                // The norm and the gate know no sequences.
                let (g, o, all) = (skip(gate, &[first, heads, values]), skip(out, &[first, heads, values]), out.size() as u32 / 4);
                let r = if first == 0 && all == end * heads * values { self.beside(out, all)? } else { out.forget(); 0u64 };
                unsafe { self.launch(Kernel::DeltaGate, blocks(&[end - first, heads])?, args![g, n, o, heads, values, eps, late, all, r]) }
            }
            Op::IndexScores { q, weights, keys, panels, count, ratio, out, heads, width, at, start, rows } => {
                let (Some(end), Some(tokens)) = (at.checked_add(rows), start.checked_add(rows)) else {
                    return Err(bad("too many rows"));
                };
                if ratio == 0 || tokens == u32::MAX || count > tokens / ratio {
                    return Err(bad("more index keys than tokens fill"));
                }
                self.holds(q, &[end, heads, width])?;
                self.holds(keys, &[count, width])?;
                self.holds(out, &[rows, count])?;
                let (mut w, mut stride) = (0u64, 0u32);
                if let Some(weights) = weights {
                    self.holds(weights, &[end, heads])?;
                    (w, stride) = (skip(weights, &[at, heads]), heads);
                }
                let (q, k, o) = (skip(q, &[at, heads, width]), keys.ptr, out.ptr);
                if let Some(panels) = panels {
                    if !index_panels(heads, width) || !q.is_multiple_of(16) {
                        return Err(bad("index keys that have no panels"));
                    }
                    let (high, all) = (count.next_multiple_of(TILE), rows.next_multiple_of(16));
                    if !panels.belongs(self) || self::count(&[high, width]).is_none_or(|n| n * 2 > panels.size()) {
                        return Err(bad("index panels of fewer keys"));
                    }
                    let size = self::count(&[all, 4, width]).ok_or_else(|| bad("too many rows"))? * 2;
                    for first in (0..heads).step_by(4) {
                        let made = self.allocate(size, true)?;
                        let (p, x, mine, more) = (panels.ptr, made.ptr, (heads - first).min(4), first);
                        let q = q + 4 * u64::from(first * width);
                        let w = if stride == 0 { 0 } else { w + 4 * u64::from(first) };
                        // SAFETY: the checks above cover all heads, of which each launch takes up to four. Later ones add to the
                        // scores of the first.
                        unsafe {
                            self.launch_warps(Kernel::IndexQueries, blocks(&[all, 4, width / 4])?.div_ceil(256), 8, args![q, x, mine, heads, rows, all])?;
                            self.launch(Kernel::IndexPanels, blocks(&[all / 16, high / TILE])?, args![x, w, p, o, mine, stride, start, count, ratio, rows, heads, more])?;
                        }
                    }
                    return Ok(());
                }
                if width == 128 && [q, k].iter().all(|p| p.is_multiple_of(16)) {
                    let warps = blocks(&[rows.div_ceil(64), count.div_ceil(32)])?;
                    return unsafe { self.launch(Kernel::IndexTiles, warps, args![q, w, k, o, heads, stride, start, count, ratio, rows]) };
                }
                unsafe { self.launch(Kernel::IndexScores, blocks(&[rows, count])?, args![q, w, k, o, heads, width, stride, start, count, ratio]) }
            }
            Op::IndexKeys { keys, count, out } => {
                const WIDTH: u32 = 128;
                self.holds(keys, &[count, WIDTH])?;
                let high = count.next_multiple_of(TILE);
                if !out.belongs(self) || self::count(&[high, WIDTH]).is_none_or(|n| n * 2 > out.size()) {
                    return Err(bad("no room for index panels"));
                }
                let (k, o, kind, width, stride) = (keys.ptr, out.ptr, 0u32, WIDTH, 4 * WIDTH);
                unsafe { self.launch_warps(Kernel::WeightPanels, high.div_ceil(8), 8, args![k, o, width, count, high, stride, kind]) }
            }
            Op::IndexCut { scores, out, tokens, top, rows } => {
                self.holds(scores, &[rows, tokens])?;
                self.holds(out, &[rows, 2])?;
                if tokens >= 1 << 24 {
                    return Err(bad("context too long to index"));
                }
                let (s, o) = (scores.ptr, out.ptr);
                unsafe { self.launch(Kernel::IndexCut, blocks(&[rows])?, args![s, o, tokens, top]) }
            }
            Op::IndexList { scores, out, at, tokens, top, rows } => {
                let end = at.checked_add(rows).ok_or_else(|| bad("too many rows"))?;
                self.holds(scores, &[rows, tokens])?;
                self.holds(out, &[end, top])?;
                blocks(&[end, top])?;
                if top == 0 || top > tokens || tokens >= 1 << 24 || scores.ptr == out.ptr {
                    return Err(bad("invalid index selection"));
                }
                let room = top.saturating_mul(4);
                if rows >= FILTERED && tokens >= 32768 && top >= 64 && room <= tokens / 4 {
                    // The exact choice below, but among the few keys that can be in it.
                    let groups = tokens.div_ceil(7 * 256);
                    let many = blocks(&[rows, groups])?;
                    let words = |dims: &[u32]| self.allocate(blocks(dims)? as usize * 4, true);
                    let (work, found, keys, chosen) = (words(&[rows, 2 + 57 * groups])?, words(&[rows, room])?, words(&[rows, room])?, words(&[rows, top])?);
                    let (s, o, w, f, k, c) = (scores.ptr, skip(out, &[at, top]), work.ptr, found.ptr, keys.ptr, chosen.ptr);
                    let pass = |phase: u32, n: u32| {
                        // SAFETY: eight warps per block. The buffers have the sizes that the kernel names, and stream order
                        // keeps them alive across the phases.
                        unsafe { self.launch(Kernel::IndexFilter, n, args![s, w, f, k, c, o, tokens, top, room, groups, phase]) }
                    };
                    pass(0, rows)?;
                    pass(1, many)?;
                    pass(2, many)?;
                    self.run(Op::IndexList { scores: &found, out: &chosen, at: 0, tokens: room, top, rows })?;
                    return pass(3, rows);
                }
                // Seven keys per lane allow four byte-sized warp totals in one word.
                let groups = tokens.div_ceil(7 * 256);
                let many = blocks(&[rows, groups])?;
                let scratch = self.allocate(blocks(&[rows, 2 + 16 * groups])? as usize * 4, true)?;
                let (s, o, work) = (scores.ptr, skip(out, &[at, top]), scratch.ptr);
                let pass = |phase: u32, shift: u32| {
                    let n = if phase == 1 { rows } else { many };
                    // SAFETY: IndexList has eight warps per block. The sizes above
                    // cover the scores, top key numbers per row, and scratch counts.
                    // Stream order keeps the buffers alive across all passes.
                    unsafe { self.launch(Kernel::IndexList, n, args![s, o, work, tokens, top, groups, phase, shift]) }
                };
                for shift in (0..32).step_by(4).rev() {
                    pass(0, shift)?;
                    pass(1, shift)?;
                }
                pass(2, 0)?;
                pass(3, 0)
            }
            Op::IndexTokens { groups, out, top, ratio, start, rows, apart } => {
                let room = top.checked_add(1).ok_or_else(|| bad("too many keys"))?;
                blocks(&[rows, room, ratio])?;
                self.holds(groups, &[rows, top])?;
                self.holds(out, &[rows, room, ratio])?;
                if top == 0 || ratio == 0 || start.checked_add(rows).is_none_or(|n| n == u32::MAX) {
                    return Err(bad("invalid groups of tokens"));
                }
                let (g, o, apart) = (groups.ptr, out.ptr, u32::from(apart));
                // SAFETY: the groups and the tokens of all rows are inside their buffers.
                unsafe { self.launch(Kernel::IndexTokens, blocks(&[rows])?, args![g, o, top, ratio, start, apart]) }
            }
            Op::AttendRows { q, k, v, sparse, out, heads, kv_heads, at, from, start, rows, parts } => {
                out.forget();
                let (Some(end), Some(tokens)) = (at.checked_add(rows), start.checked_add(rows)) else {
                    return Err(bad("too many rows"));
                };
                let width = k.width;
                if width > 256 || width != v.width || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
                    return Err(bad("attention heads do not fit each other"));
                }
                self.holds(q, &[end, heads, width])?;
                if parts == 1 {
                    self.holds(out, &[end, heads, width])?;
                } else {
                    self.holds(out, &[rows, heads, parts, width + 2])?;
                }
                let stored = blocks(&[tokens, kv_heads])?;
                k.check(self, stored)?;
                v.check(self, stored)?;
                if from > start || from > 0 && sparse.is_some() {
                    return Err(bad("rows that begin after their token"));
                }
                let start = start - from;
                let (mut s, mut c, mut count, mut ratio, mut held) = (0u64, 0u64, 0u32, 1u32, u32::MAX);
                let mut on = u32::from(sparse.is_some());
                if let Some(Keys::List { indices, top }) = sparse {
                    self.holds(indices, &[rows, top])?;
                    blocks(&[rows, top])?;
                    if top > tokens {
                        return Err(bad("invalid attention key list"));
                    }
                    (c, count, on) = (indices.ptr, top, 2);
                } else if let Some(Keys::Scores(x)) = &sparse {
                    // A row on its own uses all keys of its scores. Otherwise a row looks at no key that it does not see.
                    if x.ratio == 0 || (x.held && rows != 1) || (!x.held && x.count != tokens / x.ratio) {
                        return Err(bad("index scores of other rows"));
                    }
                    self.holds(x.scores, &[rows, x.count])?;
                    self.holds(x.cuts, &[rows, 2])?;
                    blocks(&[x.count, x.ratio])?;
                    (s, c, count, ratio) = (x.scores.ptr, x.cuts.ptr, x.count, x.ratio);
                    if x.held {
                        held = count;
                    }
                }
                let (q, o) = (skip(q, &[at, heads, width]), if parts == 1 { skip(out, &[at, heads, width]) } else { out.ptr });
                let (kb, vb, kl, vl, kf, vf) = (k.at(from * kv_heads), v.at(from * kv_heads), k.levels(), v.levels(), k.code(), v.code());
                if on == 2 && gathers(rows, heads, kv_heads, width) {
                    return unsafe { self.launch(Kernel::AttendLists, blocks(&[rows, kv_heads, parts])?, args![q, kb, vb, kl, vl, c, o, width, heads, kv_heads, kf, vf, start, count, parts]) };
                }
                if shares_keys(rows, heads, kv_heads, width, (k.code(), v.code())) {
                    let n = blocks(&[rows, heads / if width == 256 { 4 } else { 8 }, parts])?;
                    return unsafe { self.launch(Kernel::AttendShared, n, args![q, kb, vb, kl, vl, s, c, o, width, heads, kv_heads, kf, vf, start, count, ratio, held, on, parts]) };
                }
                if rows <= ONES && matches!(width, 32 | 64 | 128 | 256) {
                    // Their sums share 4096 places, and more warps would leave a lane too few registers.
                    let (n, warps) = (blocks(&[rows, heads, parts])?, self.fitting(Kernel::AttendFew, (4096 / width).min(16)));
                    return unsafe {
                        self.launch_warps(Kernel::AttendFew, n, warps, args![q, kb, vb, kl, vl, s, c, o, width, heads, kv_heads, kf, vf, start, count, ratio, held, on, warps, parts])
                    };
                }
                let n = blocks(&[rows, heads, parts])?;
                unsafe {
                    self.launch(Kernel::AttendRows, n, args![q, kb, vb, kl, vl, s, c, o, width, heads, kv_heads, kf, vf, start, count, ratio, held, on, parts])
                }
            }
            Op::AttendSpans { q, on, out, heads, kv_heads, parts } => {
                out.forget();
                let first = on.first().ok_or_else(|| bad("no rows"))?;
                let (width, formats) = (first.k.width, (first.k.code(), first.v.code()));
                let rows = on.iter().try_fold(0u32, |n, s| n.checked_add(s.rows)).filter(|&n| (1..=ONES).contains(&n)).ok_or_else(|| bad("too many rows"))?;
                if !matches!(width, 32 | 64 | 128 | 256) || kv_heads == 0 || !heads.is_multiple_of(kv_heads) || parts == 0 {
                    return Err(bad("attention heads do not fit each other"));
                }
                self.holds(q, &[rows, heads, width])?;
                self.holds(out, &if parts == 1 { [rows, heads, width, 1] } else { [rows, heads, parts, width + 2] })?;
                let (mut bytes, mut at, mut ratio) = (vec![], 0u32, 1u32);
                for s in on {
                    if s.rows == 0 || (s.k.width, s.v.width) != (width, width) || (s.k.code(), s.v.code()) != formats {
                        return Err(bad("caches of different formats"));
                    }
                    let tokens = s.start.checked_add(s.rows).ok_or_else(|| bad("too many tokens"))?;
                    let stored = blocks(&[tokens, kv_heads])?;
                    s.k.check(self, stored)?;
                    s.v.check(self, stored)?;
                    if s.from > s.start || s.from > 0 && s.sparse.is_some() {
                        return Err(bad("rows that begin after their token"));
                    }
                    let [mut scores, mut cuts, mut count] = [0u64, 0, 0];
                    let mut mode = u32::from(s.sparse.is_some());
                    if let Some(Keys::List { indices, top }) = s.sparse {
                        self.holds(indices, &[s.rows, top])?;
                        blocks(&[s.rows, top])?;
                        if top > tokens {
                            return Err(bad("invalid attention key list"));
                        }
                        (cuts, count, mode) = (indices.ptr, top.into(), 2);
                    } else if let Some(Keys::Scores(x)) = &s.sparse {
                        if x.ratio == 0 || x.held || x.count != tokens / x.ratio || ratio != 1 && ratio != x.ratio {
                            return Err(bad("index scores of other rows"));
                        }
                        self.holds(x.scores, &[s.rows, x.count])?;
                        self.holds(x.cuts, &[s.rows, 2])?;
                        (scores, cuts, count, ratio) = (x.scores.ptr, x.cuts.ptr, x.count.into(), x.ratio);
                    }
                    [s.k.at(s.from * kv_heads), s.v.at(s.from * kv_heads), scores, cuts].iter().for_each(|p| bytes.extend(p.to_ne_bytes()));
                    [s.start - s.from, count as u32, u32::MAX, mode, at, s.rows].iter().for_each(|v| bytes.extend(v.to_ne_bytes()));
                    at += s.rows;
                }
                let table = self.upload(&mut &bytes[..], bytes.len(), true)?;
                let (t, n, q, o) = (table.ptr, on.len() as u32, q.ptr, out.ptr);
                let (kl, vl, (kf, vf)) = (first.k.levels(), first.v.levels(), formats);
                if shares_keys(rows, heads, kv_heads, width, formats) {
                    let all = blocks(&[rows, heads / if width == 256 { 4 } else { 8 }, parts])?;
                    return unsafe { self.launch(Kernel::AttendSharedSpans, all, args![t, n, q, kl, vl, o, width, heads, kv_heads, kf, vf, ratio, parts, parts]) };
                }
                let warps = self.fitting(Kernel::AttendFewSpans, (4096 / width).min(16));
                unsafe {
                    self.launch_warps(Kernel::AttendFewSpans, blocks(&[rows, heads, parts])?, warps, args![t, n, q, kl, vl, o, width, heads, kv_heads, kf, vf, ratio, warps, parts])
                }
            }
            Op::AttendJoin { x, out, width, at, rows, parts } => {
                out.forget();
                let end = at.checked_add(rows).ok_or_else(|| bad("too many rows"))?;
                if width > 256 {
                    return Err(bad("attention heads do not fit each other"));
                }
                self.holds(x, &[rows, parts, width + 2])?;
                self.holds(out, &[end, width])?;
                let (ends, x, o) = (x.ptr, x.ptr + 8, skip(out, &[at, width]));
                let part = width + 2;
                let row = blocks(&[parts, part])?;
                unsafe { self.launch(Kernel::AttendJoin, blocks(&[rows])?, args![x, ends, o, width, parts, row, part, row, part]) }
            }
            Op::SegmentJoin { x, ends, out, width, rows, parts } => {
                out.forget();
                if width > 256 || parts == 0 {
                    return Err(bad("attention heads do not fit each other"));
                }
                self.holds(x, &[parts, rows, width])?;
                self.holds(ends, &[parts, rows, 2])?;
                self.holds(out, &[rows, width])?;
                let (x, ends, o, part, two, part_ends) = (x.ptr, ends.ptr, out.ptr, blocks(&[rows, width])?, 2u32, blocks(&[rows, 2])?);
                // SAFETY: all parts of all rows are inside their buffers.
                unsafe { self.launch(Kernel::AttendJoin, blocks(&[rows])?, args![x, ends, o, width, parts, width, part, two, part_ends]) }
            }
            Op::KvSheets { k, v, keys, values, from, tokens, cols, kv_heads, own } => {
                [keys, values].into_iter().for_each(Buffer::forget);
                let width = k.width;
                if width != v.width || tokens > cols || own >= kv_heads {
                    return Err(bad("keys and values do not fit each other"));
                }
                let end = blocks(&[from.checked_add(tokens).ok_or_else(|| bad("too many tokens"))?, kv_heads])?;
                k.check(self, end)?;
                v.check(self, end)?;
                self.holds(keys, &[cols, width])?;
                self.holds(values, &[cols, width])?;
                let (kp, vp, kl, vl, kc, vc) = (k.at(from * kv_heads), v.at(from * kv_heads), k.levels(), v.levels(), k.code(), v.code());
                let (a, b) = (keys.ptr, values.ptr);
                unsafe { self.launch(Kernel::KvSheets, blocks(&[cols])?, args![kp, vp, kl, vl, a, b, width, tokens, cols, kc, vc, kv_heads, own]) }
            }
            Op::AttendWeights { s, sparse, heads, cols, start, first, rows, window, part } => {
                s.forget();
                let end = first.checked_add(rows).and_then(|n| n.checked_add(start)).ok_or_else(|| bad("too many rows"))?;
                if part.is_none() && end > cols {
                    return Err(bad("rows see more tokens than there are"));
                }
                if window == 0 {
                    return Err(bad("rows see no tokens"));
                }
                self.holds(s, &[rows, heads, cols])?;
                let (mut p, mut c, mut count, mut ratio) = (0u64, 0u64, 0u32, 1u32);
                if let Some(x) = &sparse {
                    // Every key that a row sees has a score.
                    if x.ratio == 0 || x.held || x.count < end / x.ratio {
                        return Err(bad("index scores of other rows"));
                    }
                    self.holds(x.scores, &[first + rows, x.count])?;
                    self.holds(x.cuts, &[first + rows, 2])?;
                    (p, c, count, ratio) = (x.scores.ptr, x.cuts.ptr, x.count, x.ratio);
                }
                let (mut before, mut ends) = (0u32, 0u64);
                if let Some((skipped, to, at)) = part {
                    // The columns after the first `skipped` tokens. The ends of the rows go to rows from `at` on.
                    self.holds(to, &[at.checked_add(blocks(&[rows, heads])?).ok_or_else(|| bad("too many rows"))?, 2])?;
                    if skipped.checked_add(cols).is_none() {
                        return Err(bad("too many tokens"));
                    }
                    (before, ends) = (skipped, skip(to, &[at, 2]));
                }
                let (s, on) = (s.ptr, u32::from(sparse.is_some()));
                let n = blocks(&[rows, heads])?;
                unsafe { self.launch(Kernel::AttendWeights, n, args![s, p, c, heads, cols, start, first, count, ratio, on, window, before, ends]) }
            }
            Op::ImageHeads { qkv, turns, to: [q, k, v], heads, size, patches, panels, near } => {
                let groups = image_groups(size, patches, panels)?;
                [q, k, v].iter().for_each(|b| b.forget());
                self.holds(qkv, &[patches, 3, heads, size])?;
                self.holds(turns, &[patches, size])?;
                [q, k, v].iter().try_for_each(|b| self.holds(b, &[heads, panels, groups, 32]))?;
                let (x, t, q, k, v, near) = (qkv.ptr, turns.ptr, q.ptr, k.ptr, v.ptr, u32::from(near));
                unsafe { self.launch(Kernel::ImageHeads, blocks(&[heads, panels])?, args![x, t, q, k, v, heads, size, patches, panels, groups, near]) }
            }
            Op::ImageAttend { of: [q, k, v], out, heads, size, patches, panels } => {
                out.forget();
                let groups = image_groups(size, patches, panels)?;
                [q, k, v].iter().try_for_each(|b| self.holds(b, &[heads, panels, groups, 32]))?;
                self.holds(out, &[patches, heads, size])?;
                let kernel = if groups == 9 { Kernel::ImageAttend } else { Kernel::ImageAttendWide };
                let (q, k, v, o) = (q.ptr, k.ptr, v.ptr, out.ptr);
                // A warp takes 16 patches.
                unsafe { self.launch_warps(kernel, blocks(&[heads, panels.div_ceil(16)])?, 8, args![q, k, v, o, heads, size, patches, panels]) }
            }
            Op::ImageUnit { x, bias, base, out, size, wide, rows, how, scale } => {
                out.forget();
                if size > wide {
                    return Err(bad("rows are too long"));
                }
                self.holds(x, &[rows, size, if how == Bend::Gated { 2 } else { 1 }])?;
                self.holds(out, &[rows, wide])?;
                bias.map_or(Ok(()), |b| self.holds(b, &[size]))?;
                base.map_or(Ok(()), |b| self.holds(b, &[rows, wide]))?;
                let (x, b, more, o, how) = (x.ptr, bias.map_or(0, |b| b.ptr), base.map_or(0, |b| b.ptr), out.ptr, how as u32);
                unsafe { self.launch(Kernel::ImageUnit, blocks(&[rows])?, args![x, b, more, o, size, wide, how, scale]) }
            }
            Op::KvTurn { x, out, width, at, rows, back } => {
                out.forget();
                let end = at.checked_add(rows).ok_or_else(|| bad("too many rows"))?;
                if !width.is_power_of_two() || !(32..=256).contains(&width) {
                    return Err(bad("no transform for rows of this width"));
                }
                self.holds(x, &[end, width])?;
                self.holds(out, &[end, width])?;
                let (x, o, back) = (skip(x, &[at, width]), skip(out, &[at, width]), u32::from(back));
                unsafe { self.launch(Kernel::KvTurn, blocks(&[rows])?, args![x, o, width, back]) }
            }
            Op::KvStore { x, from, out, to, rows } => {
                let (Some(end), Some(last)) = (from.checked_add(rows), to.checked_add(rows)) else {
                    return Err(bad("too many rows"));
                };
                self.holds(x, &[end, out.width])?;
                out.check(self, last)?;
                let (x, o) = (skip(x, &[from, out.width]), out.data.ptr + to as u64 * out.stride() as u64);
                let (l, width, code) = (out.levels(), out.width, out.code());
                unsafe { self.launch(Kernel::KvStore, blocks(&[rows])?, args![x, o, l, width, code]) }
            }
            Op::IndexPool { x, from, gain, angles, out, to, count, width, ratio, dims, eps } => {
                out.forget();
                let end = count.checked_mul(ratio).and_then(|n| n.checked_add(from)).ok_or_else(|| bad("too many rows"))?;
                let last = to.checked_add(count).ok_or_else(|| bad("too many keys"))?;
                if ratio == 0 || dims > width || !dims.is_multiple_of(2) {
                    return Err(bad("invalid index keys"));
                }
                self.holds(x, &[end, width])?;
                self.holds(gain, &[width])?;
                self.holds(angles, &[count, dims])?;
                self.holds(out, &[last, width])?;
                let (x, o, g, a) = (skip(x, &[from, width]), skip(out, &[to, width]), gain.ptr, angles.ptr);
                unsafe { self.launch(Kernel::IndexPool, blocks(&[count])?, args![x, g, a, o, width, ratio, dims, eps]) }
            }
            Op::Rotate { x, angles, out, width, each, rows, dims } => {
                out.forget();
                if dims > width || !dims.is_multiple_of(2) {
                    return Err(bad("more rotary values than the vectors have"));
                }
                self.holds(x, &[rows, each, width])?;
                self.holds(out, &[rows, each, width])?;
                self.holds(angles, &[rows, dims])?;
                let (x, a, o) = (x.ptr, angles.ptr, out.ptr);
                unsafe { self.launch(Kernel::Rotate, blocks(&[rows, each])?, args![x, a, o, width, each, dims]) }
            }
            Op::StreamsNorm { x, gain, out, width, rows, streams, eps } => {
                self.holds(x, &[streams, rows, width])?;
                self.holds(out, &[streams, rows, width])?;
                self.holds(gain, &[streams, width])?;
                let (x, g, o) = (x.ptr, gain.ptr, out.ptr);
                let r = if width.is_multiple_of(32) { self.beside(out, streams * rows * width)? } else { 0 };
                unsafe { self.launch_warps(Kernel::StreamsNorm, blocks(&[streams, rows])?, 8, args![x, g, o, width, rows, streams, eps, r]) }
            }
            Op::StreamsRows { x, y, width, rows, streams, mode } => {
                [x, y].into_iter().for_each(Buffer::forget);
                self.holds(x, &[streams, rows, width])?;
                self.holds(y, &[streams, rows, width])?;
                let n = blocks(&[streams, rows, width.div_ceil(32)])?;
                let (x, y) = (x.ptr, y.ptr);
                unsafe { self.launch(Kernel::StreamsRows, n, args![x, y, width, rows, streams, mode]) }
            }
            Op::GatedMean { x, gates, out, width, rows, streams } => {
                self.holds(x, &[rows, streams, width])?;
                self.holds(gates, &[rows, streams, width])?;
                self.holds(out, &[rows, width])?;
                let n = blocks(&[rows, width.div_ceil(32)])?;
                let (x, g, o) = (x.ptr, gates.ptr, out.ptr);
                let (all, r) = (rows * width, if width.is_multiple_of(32) { self.beside(out, rows * width)? } else { 0 });
                unsafe { self.launch(Kernel::GatedMean, n, args![x, g, o, width, streams, all, r]) }
            }
            Op::WriteNorm { x, write, gain, out, width, rows, streams, eps } => {
                x.forget();
                self.holds(x, &[streams, rows, width])?;
                self.holds(out, &[streams, rows, width])?;
                self.holds(gain, &[streams, width])?;
                if !width.is_multiple_of(256) || width > 4096 {
                    return Err(bad("streams of an unsuitable width"));
                }
                let how = write.map_or(Activation::silu(1.0), |w| w.how);
                if let Some(w) = write {
                    self.holds(&w.strengths.0, &[rows, streams])?;
                    self.holds(&w.update.0, &[rows, width])?;
                }
                let n = blocks(&[streams, rows])?;
                let r = self.beside(out, streams * rows * width)?;
                let (s, u) = write.map_or((0, 0), |w| (w.strengths.0.ptr, w.update.0.ptr));
                let (x, g, o, only) = (x.ptr, gain.ptr, out.ptr, u32::from(how.sigmoid));
                unsafe { self.launch(Kernel::WriteNorm, n, args![x, s, u, g, o, r, width, rows, streams, only, how.share, how.scale, eps]) }
            }
            Op::GatedRead { x, low, how, up, out, width, rows, streams } => {
                let values = streams.checked_mul(width).ok_or_else(|| bad("too many streams"))?;
                if up.dims != [256, u64::from(values)] || !gated_read(up.kind) || !width.is_multiple_of(32) || !x.ptr.is_multiple_of(16) || !low.ptr.is_multiple_of(16) {
                    return Err(bad("unsuitable gates"));
                }
                self.packed(up, 1)?;
                self.holds(x, &[rows, streams, width])?;
                self.holds(low, &[rows, 256])?;
                self.holds(out, &[rows, width])?;
                let (n, r) = (blocks(&[rows, width / 32])?, self.beside(out, rows * width)?);
                let (stride, only) = (stride(up.kind, 256)?, u32::from(how.sigmoid));
                let (x, l, u, o, kind) = (x.ptr, low.ptr, up.buffer.ptr, out.ptr, up.kind);
                unsafe { self.launch(Kernel::GatedRead, n, args![x, l, u, o, r, kind, stride, width, rows, streams, only, how.share, how.scale]) }
            }
            Op::MixedRead { x, write, matrix, scales, base, gain, out, factors, width, rows, kinds, eps, floor, magnitude } => {
                x.forget();
                let wide = width.checked_mul(4).ok_or_else(|| bad("too many values"))?;
                if width == 0 || !width.is_multiple_of(256) || width > 4096 || !(1..=4).contains(&kinds) || factors.is_some() != (kinds > 1) {
                    return Err(bad("streams of an unsuitable width"));
                }
                self.holds(x, &[4, rows, width])?;
                self.holds(matrix, &[kinds, 4, wide])?;
                self.holds(scales, &[kinds])?;
                self.holds(base, &[kinds, 4])?;
                self.holds(gain, &[width])?;
                self.holds(out, &[rows, width])?;
                let (mut s, mut u, mut f) = (0u64, 0u64, 0u64);
                if let Some((strengths, update)) = write {
                    self.holds(strengths, &[rows, 4])?;
                    self.holds(update, &[rows, width])?;
                    (s, u) = (strengths.ptr, update.ptr);
                }
                if let Some(factors) = factors {
                    factors.forget();
                    self.holds(factors, &[rows, kinds - 1, 4])?;
                    f = factors.ptr;
                }
                let (n, r) = (blocks(&[rows])?, self.beside(out, rows * width)?);
                let (x, m, c, b, g, o) = (x.ptr, matrix.ptr, scales.ptr, base.ptr, gain.ptr, out.ptr);
                // SAFETY: all buffers hold what the kernel reads and writes for these rows.
                unsafe { self.launch(Kernel::MixedRead, n, args![x, s, u, m, c, b, g, o, f, r, width, rows, kinds, eps, floor, magnitude]) }
            }
            Op::HeadProducts { w, x, out, heads, apart, rows } => {
                out.forget();
                let (cols, all) = self.packed(w, 1)?;
                let height = all / heads.max(1);
                if !matches!(w.kind, 8 | crate::gpu::EIGHT) || heads == 0 || !all.is_multiple_of(heads) || height == 0 || !height.is_multiple_of(32) || !cols.is_multiple_of(32) || cols > apart {
                    return Err(bad("unsuitable matrices of heads"));
                }
                self.holds(x, &[rows, heads, apart])?;
                self.holds(out, &[rows, heads, height])?;
                let (n, stride) = (blocks(&[rows, heads, height / 32])?, stride(w.kind, cols)?);
                let (a, x, o, kind) = (w.buffer.ptr, x.ptr, out.ptr, w.kind);
                // SAFETY: `packed` checked the matrices, and the vectors are inside their buffers.
                unsafe { self.launch(Kernel::HeadProducts, n, args![a, x, o, kind, stride, cols, apart, height, heads]) }
            }
            Op::LatentRows { x, gain, angles, out, width, still, each, rows, eps } => {
                out.forget();
                if still >= width || !(width - still).is_multiple_of(2) || each == 0 {
                    return Err(bad("invalid rotary values"));
                }
                self.holds(x, &[rows, each, width])?;
                self.holds(out, &[rows, each, width])?;
                self.holds(angles, &[rows, width - still])?;
                gain.map_or(Ok(()), |g| self.holds(g, &[still]))?;
                let (x, g, a, o) = (x.ptr, gain.map_or(0, |g| g.ptr), angles.ptr, out.ptr);
                // SAFETY: as checked above.
                unsafe { self.launch(Kernel::LatentRows, blocks(&[rows, each])?, args![x, g, a, o, width, still, each, eps]) }
            }
            Op::GatedPool { x, gates, from, bias, gain, angles, out, to, count, width, still, ratio, eps } => {
                out.forget();
                let end = count.checked_mul(ratio).and_then(|n| n.checked_add(from)).ok_or_else(|| bad("too many rows"))?;
                let last = to.checked_add(count).ok_or_else(|| bad("too many keys"))?;
                // A lane has pairs, up to eight values of them.
                if ratio == 0 || !width.is_multiple_of(64) || width > 256 || still >= width || !still.is_multiple_of(2) {
                    return Err(bad("invalid index keys"));
                }
                self.holds(x, &[end, width])?;
                self.holds(gates, &[end, width])?;
                self.holds(bias, &[ratio, width])?;
                self.holds(gain, &[width])?;
                self.holds(angles, &[count, width - still])?;
                self.holds(out, &[last, width])?;
                let (x, g, o) = (skip(x, &[from, width]), skip(gates, &[from, width]), skip(out, &[to, width]));
                let (b, n, a) = (bias.ptr, gain.ptr, angles.ptr);
                // SAFETY: as checked above.
                unsafe { self.launch(Kernel::GatedPool, blocks(&[count])?, args![x, g, b, n, a, o, width, still, ratio, eps]) }
            }
            Op::LatentAttend { q, near, angles, cache, sinks, sparse, out, heads, apart, at, start, rows, window } => {
                out.forget();
                let (Some(end), Some(tokens)) = (at.checked_add(rows), start.checked_add(rows)) else {
                    return Err(bad("too many rows"));
                };
                let turned = cache.width;
                if turned != 64 || !matches!(cache.code() & 255, 0..=2) || heads == 0 || !heads.is_multiple_of(4) || apart < turned || window == 0 {
                    return Err(bad("unsuitable latents"));
                }
                self.holds(q, &[end, heads, LATENT])?;
                self.holds(near, &[end, heads, apart])?;
                self.holds(angles, &[end, turned])?;
                self.holds(sinks, &[heads])?;
                self.holds(out, &[end, heads, LATENT])?;
                cache.check(self, blocks(&[tokens, LATENT / turned + 1])?)?;
                let (mut s, mut c, mut count, mut ratio, mut on) = (0u64, 0u64, 0u32, 1u32, u32::from(sparse.is_some()));
                if let Some(Keys::List { indices, top }) = sparse {
                    self.holds(indices, &[rows, top])?;
                    blocks(&[rows, top])?;
                    if top == 0 || top > tokens {
                        return Err(bad("invalid attention key list"));
                    }
                    (c, count, on) = (indices.ptr, top, 2);
                } else if let Some(Keys::Scores(p)) = sparse {
                    // Every key that a row asks for has a score.
                    if p.ratio == 0 || p.held || (tokens - 1) / p.ratio > p.count {
                        return Err(bad("index keys without scores"));
                    }
                    self.holds(p.scores, &[rows, p.count])?;
                    self.holds(p.cuts, &[rows, 2])?;
                    (s, c, count, ratio) = (p.scores.ptr, p.cuts.ptr, p.count, p.ratio);
                }
                let (q, n, a) = (skip(q, &[at, heads, LATENT]), skip(near, &[at, heads, apart]), skip(angles, &[at, turned]));
                let (k, i, o) = (cache.data.ptr, sinks.ptr, skip(out, &[at, heads, LATENT]));
                let (chunk, format) = (cache.stride() as u32, cache.code());
                if rows > ONES && on != 1 && [q, n].iter().all(|p| p.is_multiple_of(16)) {
                    let blocks = blocks(&[rows, heads.div_ceil(16)])?;
                    // SAFETY: as below. The lists have `count` entries a row, and the kernel reads those past the row as none.
                    return unsafe { self.launch_warps(Kernel::LatentLists, blocks, 4, args![q, n, a, k, i, c, o, heads, apart, chunk, format, start, window, count]) };
                }
                // SAFETY: the rows are inside their buffers, and the cache has the tokens that they read.
                unsafe { self.launch(Kernel::LatentAttend, blocks(&[rows, heads / 4])?, args![q, n, a, k, i, s, c, o, heads, apart, chunk, format, start, window, count, ratio, on]) }
            }
            Op::WriteEach { x, strengths, update, width, rows, streams } => {
                x.forget();
                self.holds(x, &[streams, rows, width])?;
                self.holds(strengths, &[rows, streams])?;
                self.holds(update, &[rows, width])?;
                let n = blocks(&[rows, width.div_ceil(32)])?;
                blocks(&[streams, rows])?;
                let (x, s, u) = (x.ptr, strengths.ptr, update.ptr);
                unsafe { self.launch(Kernel::WriteEach, n, args![x, s, u, width, rows, streams]) }
            }
            Op::Matched { q, k, value, out, width, rows, streams } => {
                out.forget();
                self.holds(q, &[rows, streams, width])?;
                self.holds(k, &[rows, streams, width])?;
                self.holds(out, &[rows, streams, width])?;
                self.holds(value, &[rows, width])?;
                let (q, k, v, o) = (q.ptr, k.ptr, value.ptr, out.ptr);
                unsafe { self.launch(Kernel::Matched, blocks(&[rows, streams])?, args![q, k, v, o, width, streams]) }
            }
            Op::Activate { x, out, n, sigmoid, share, scale } => {
                self.holds(x, &[n])?;
                self.holds(out, &[n])?;
                let (x, b, o, op, each) = (x.ptr, 0u64, out.ptr, u32::from(sigmoid), 1u32);
                let r = self.beside(out, n)?;
                unsafe { self.launch(Kernel::Pointwise, n.div_ceil(32), args![x, b, o, n, op, each, share, scale, NONE, r]) }
            }
            Op::Times { x, y, out, n } => {
                [x, y, out].iter().try_for_each(|b| self.holds(b, &[n]))?;
                let (x, y, o, none, op, one, unit) = (x.ptr, y.ptr, out.ptr, 0u64, 3u32, 1u32, 1f32);
                let r = self.beside(out, n)?;
                unsafe { self.launch(Kernel::Pointwise, n.div_ceil(32), args![x, y, o, n, op, one, unit, unit, none, r]) }
            }
            Op::Gated { base, x, gate, out, n, each } => {
                if let Some(b) = base {
                    self.holds(b, &[n])?;
                }
                let base = base.map_or(0, |b| b.ptr);
                if each == 0 {
                    return Err(bad("a gate for no value"));
                }
                self.holds(x, &[n])?;
                self.holds(out, &[n])?;
                self.holds(gate, &[n.div_ceil(each)])?;
                let (x, g, o, op, one) = (x.ptr, gate.ptr, out.ptr, 2u32, 1f32);
                let r = self.beside(out, n)?;
                unsafe { self.launch(Kernel::Pointwise, n.div_ceil(32), args![x, g, o, n, op, each, one, one, base, r]) }
            }
            Op::UnitsIn { table: t, x, x_rows, out } => {
                out.forget();
                self.holds(&t.jobs, &[t.count, 8])?;
                self.holds(x, &[x_rows, t.cols])?;
                self.holds(out, &[t.count, t.rows])?;
                if t.reach > x_rows {
                    return Err(bad("a gated unit reads a row that is not there"));
                }
                let (j, x, o, [gate, up, _]) = (t.jobs.ptr, x.ptr, out.ptr, t.kinds);
                // Bigger than any type: no gate.
                let gate = if t.gated { gate } else { u32::MAX };
                unsafe { self.launch(Kernel::UnitsIn, blocks(&[t.count, t.rows])?, args![j, x, o, t.cols, t.rows, gate, up, t.cap]) }
            }
            Op::UnitsOut { table: t, x, out } => {
                out.forget();
                self.holds(&t.jobs, &[t.count, 8])?;
                self.holds(x, &[t.count, t.rows])?;
                self.holds(out, &[t.count, t.cols])?;
                let (j, x, o, [_, _, down]) = (t.jobs.ptr, x.ptr, out.ptr, t.kinds);
                unsafe { self.launch(Kernel::UnitsOut, blocks(&[t.count, t.cols])?, args![j, x, o, t.rows, t.cols, down]) }
            }
            Op::Choose { c, scores, input, parts, back, pairs } => {
                let (t, r) = (c.table, c.rows);
                c.check(self)?;
                self.holds(scores, &[r, t.experts])?;
                self.holds(input, &[r, t.cols])?;
                self.holds(parts, &[r, t.used, 8])?;
                self.holds(pairs, &[r, t.used, 2])?;
                self.holds(&t.table, &[t.experts, 8])?;
                let (from, to) = match (&t.back, back) {
                    (Some(from), Some(to)) => {
                        self.holds(from, &[t.experts, 8])?;
                        self.holds(to, &[r, t.used, 8])?;
                        (from.ptr, to.ptr)
                    }
                    (None, None) => (0, 0),
                    _ => return Err(bad("a choice with half of its tables")),
                };
                if let Some(b) = c.bias {
                    self.holds(b, &[t.experts])?;
                }
                let (s, b, i, a, p, q) = (scores.ptr, c.bias.map_or(0, |b| b.ptr), input.ptr, t.table.ptr, parts.ptr, pairs.ptr);
                let (l, soft, spacing) = (c.letters(), u32::from(c.softmax), c.spacing());
                let args = args![s, b, i, a, p, q, l, t.experts, t.used, t.cols, soft, c.scale, c.number, spacing, from, to];
                unsafe { self.launch(Kernel::Choose, blocks(&[r])?, args) }
            }
            Op::Best { scores, bias, out, rows, experts, used, softmax, scale } => {
                out.forget();
                if !super::relay::fits(experts as usize, used) {
                    return Err(bad("too many experts to choose from"));
                }
                self.holds(scores, &[rows, experts])?;
                self.holds(out, &[rows, used, 2])?;
                if let Some(b) = bias {
                    self.holds(b, &[experts])?;
                }
                let (s, b, o, soft, no, zero) = (scores.ptr, bias.map_or(0, |b| b.ptr), out.ptr, u32::from(softmax), 0u64, 0u32);
                unsafe { self.launch(Kernel::Choose, blocks(&[rows])?, args![s, b, no, no, no, o, no, experts, used, zero, soft, scale, zero, zero, no, no]) }
            }
            Op::Collect { c, x, pairs, out } => {
                out.forget();
                let (t, r) = (c.table, c.rows);
                c.check(self)?;
                self.holds(x, &[r, t.used, t.cols])?;
                self.holds(pairs, &[r, t.used, 2])?;
                self.holds(out, &[r, t.cols])?;
                let (x, p, o, l, spacing) = (x.ptr, pairs.ptr, out.ptr, c.letters(), c.spacing());
                unsafe { self.launch(Kernel::Collect, blocks(&[r, t.cols.div_ceil(32)])?, args![x, p, l, o, t.cols, t.used, spacing]) }
            }
            Op::UnitProducts { table: t, which, x, x_rows, out } => {
                let (kind, [cols, height]) = (t.kinds[which], if which == 2 { [t.rows, t.cols] } else { [t.cols, t.rows] });
                let supported = tensor_cores(kind, cols);
                if !supported || !x.ptr.is_multiple_of(16) || which < 2 && t.reach > x_rows || which == 2 && t.count > x_rows {
                    return Err(bad("a gated unit reads a row that is not there"));
                }
                self.holds(x, &[x_rows, cols])?;
                self.holds(out, &[t.count, height])?;
                self.holds(&t.index, &[t.count])?;
                let (i, o, stride) = (if which == 2 { NONE } else { t.index.ptr }, out.ptr, stride(kind, cols)?);
                self.products(&[Job { w: None, which, kind, height, y: out }], Some(t), x, cols, x_rows)?;
                for (parts, most) in t.parts[1..].iter().zip([FEW, MANY]) {
                    let Some((parts, n)) = parts else { continue };
                    self.holds(parts, &[*n, 8])?;
                    let blocks = blocks(&[*n, height.div_ceil(64)])?;
                    let h = self.halves(x)?;
                    let (p, x, last, which) = (parts.ptr, h.ptr, 0u32, which as u32);
                    unsafe { self.launch(product(most).0, blocks, args![NONE, p, i, x, o, cols, height, stride, last, kind, which]) }?;
                }
                Ok(())
            }
            Op::Transform { x, other, out, len, others, blocks, n, op, eps } => {
                out.forget();
                self.holds(x, &[len])?;
                self.holds(out, &[len])?;
                self.holds(other, &[others])?;
                let (x, b, o) = (x.ptr, other.ptr, out.ptr);
                let r = if op == 2 || op == 0 && n.is_multiple_of(32) { self.beside(out, len)? } else { 0 };
                if op == 0 {
                    return unsafe { self.launch(Kernel::RowNorm, blocks, args![x, b, o, r, n, blocks, eps]) };
                }
                unsafe { self.launch(Kernel::Transform, blocks, args![x, b, o, n, op, eps, r]) }
            }
            Op::Attention { q, k, v, out, heads, width, tokens, kv_heads } => {
                out.forget();
                let count = if kv_heads == 0 { heads } else { kv_heads };
                if width > 256 || !heads.is_multiple_of(count) {
                    return Err(bad("incompatible attention dimensions"));
                }
                self.holds(q, &[heads, width])?;
                self.holds(out, &[heads, width])?;
                self.holds(k, &[tokens, count, width])?;
                self.holds(v, &[tokens, count, width])?;
                let (q, k, v, o, group) = (q.ptr, k.ptr, v.ptr, out.ptr, heads / count);
                unsafe { self.launch(Kernel::Attention, blocks(&[heads])?, args![q, k, v, o, width, tokens, kv_heads, group]) }
            }
            Op::Matvec { w, x, y, transposed_width } => {
                y.forget();
                let (cols, height) = self.packed(w, 1)?;
                let (cols, grid, outputs, kind) = if let Some(width) = transposed_width {
                    if w.kind != 8 || cols != 32 || width == 0 || !width.is_multiple_of(4) || !height.is_multiple_of(width) {
                        return Err(bad("invalid Q8_0 transpose"));
                    }
                    let groups = height / width;
                    (width, groups, groups.checked_mul(32).ok_or_else(|| bad("too many outputs"))?, 0xffff_ff08)
                } else {
                    (cols, height, height, w.kind)
                };
                self.holds(x, &[cols])?;
                self.holds(y, &[outputs])?;
                let (a, x, y) = (w.buffer.ptr, x.ptr, y.ptr);
                // SAFETY: packed checks the input weight range. A transposed
                // warp consumes width blocks and writes exactly 32 floats.
                unsafe { self.launch(Kernel::Matvec, blocks(&[grid])?, args![a, x, y, cols, kind]) }
            }
            Op::Embedding { w, out, token } => {
                let (cols, height) = self.packed(w, 1)?;
                if token >= height {
                    return Err(bad("token outside vocabulary"));
                }
                self.holds(out, &[cols])?;
                let (a, o, kind) = (w.buffer.ptr, out.ptr, w.kind);
                unsafe { self.launch(Kernel::Embedding, cols.div_ceil(32), args![a, o, token, cols, kind]) }
            }
            Op::Select { x, scratch, out, n, groups, temperature, seed } => {
                self.holds(x, &[n])?;
                self.holds(scratch, &[groups, 2])?;
                self.holds(out, &[1])?;
                let (x, s, o, zero) = (x.ptr, scratch.ptr, out.ptr, 0u32);
                unsafe {
                    self.launch(Kernel::Select, blocks(&[groups])?, args![x, s, n, groups, temperature, seed])?;
                    self.launch(Kernel::Select, 1, args![s, o, groups, zero, temperature, seed])
                }
            }
            Op::Route { scores, plan, count, used } => {
                self.holds(scores, &[count])?;
                self.holds(plan, &[used, 2])?;
                let (s, p) = (scores.ptr, plan.ptr);
                unsafe { self.launch(Kernel::Route, 1, args![s, p, count, used]) }
            }
            Op::Expert { bank, x, plan, out, used, down } => {
                // `Route` names no expert that the bank does not have, as long as it chose among no more.
                let (cols, rows) = self.packed(bank, bank.dims.get(2).copied().unwrap_or(1))?;
                self.holds(x, &[if down { used } else { 1 }, cols])?;
                self.holds(plan, &[used, 2])?;
                self.holds(out, &[used, rows])?;
                let (w, x, p, o, kind, down) = (bank.buffer.ptr, x.ptr, plan.ptr, out.ptr, bank.kind, u32::from(down));
                unsafe { self.launch(Kernel::Expert, blocks(&[used, rows])?, args![w, x, p, o, cols, rows, kind, down]) }
            }
            Op::Combine { x, plan, out, width, used } => {
                self.holds(x, &[used, width])?;
                self.holds(plan, &[used, 2])?;
                self.holds(out, &[width])?;
                let (x, p, o) = (x.ptr, plan.ptr, out.ptr);
                unsafe { self.launch(Kernel::Combine, width.div_ceil(32), args![x, p, o, width, used]) }
            }
            Op::Adjust { scores, state, n, last, frequency, presence } => {
                self.holds(scores, &[n])?;
                self.holds(state, &[2, n])?;
                let (s, t) = (scores.ptr, state.ptr);
                unsafe { self.launch(Kernel::Adjust, n.div_ceil(32), args![s, t, n, last, frequency, presence]) }
            }
            Op::Nucleus { scores, n, temperature, p } => {
                self.holds(scores, &[n])?;
                // Counts up to 2^24 are exact in the warp scans, as for Select.
                if n > 1 << 24 {
                    return Err(bad("invalid vocabulary size"));
                }
                let groups = n.div_ceil(256).min(2048);
                let scratch = self.allocate(4 * (4 + 4 * groups as usize), true)?;
                let (s, work) = (scores.ptr, scratch.ptr);
                let pass = |shift: u32, reduce: u32| {
                    let blocks = if reduce == 0 { groups } else { 1 };
                    // SAFETY: Nucleus takes one warp per group or a single reduction warp.
                    // The checked scores and four header words plus four planes of partials
                    // stay on this stream through the last pass.
                    unsafe { self.launch(Kernel::Nucleus, blocks, args![s, n, temperature, p, work, groups, shift, reduce]) }
                };
                // Peak, two score bits per round, boundary ties, then mask.
                for shift in (0..=32).rev().step_by(2).chain([33]) {
                    pass(shift, 0)?;
                    pass(shift, 1)?;
                }
                pass(34, 0)
            }
        }
    }
}

/// A copy to the host that the GPU has yet to make. Kernels queued after it run on meanwhile.
pub(crate) struct Pending(pub(super) super::driver::Readback);
impl Pending {
    pub(crate) fn wait(self) -> io::Result<Vec<f32>> {
        self.0.wait()
    }
}
