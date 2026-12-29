//! Cache-friendly 8-row packed weight layout and parallel
//! matrix-vector / matrix-matrix multiplication for the CPU fast path.
//!
//! Packing reorganizes quantized dense projections (`Q8_0`, `Q4_K`, `Q5_K`,
//! `Q6_K`) into 32-byte aligned 8-row super-block tiles with pre-decoded
//! scales. Each activation super-block (`BlockQ8K`) is read once and reused
//! across all 8 rows of a tile (and across all tokens in a `matmul` batch).

use crate::cpu::{plain, tables};
use crate::cpu::quant::{
    self, BlockQ8K, Q4_K_BYTES, Q5_K_BYTES, Q6_K_BYTES, Q8_0_BYTES, QK_K, WeightKind,
    decode_q4k_q5k_scales, part, read_f16,
};
use crate::cpu::rows::best;
#[cfg(target_arch = "x86_64")]
use crate::sys::simd::{load_f32x8, store_f32x8};
use crate::sys::{floats::Floats, parallel};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::collections::HashMap;

/// Borrowed view of a row-major weight matrix in GGML encoding.
#[derive(Debug, Clone, Copy)]
pub struct MatrixView<'a> {
    pub kind: WeightKind,
    pub rows: usize,
    pub cols: usize,
    pub data: &'a [u8],
}

impl<'a> MatrixView<'a> {
    /// Creates a validated `MatrixView`, returning `None` if dimensions are
    /// zero, incompatible with `kind`, or `data` is too short.
    pub fn new(kind: WeightKind, rows: usize, cols: usize, data: &'a [u8]) -> Option<Self> {
        if rows == 0 || cols == 0 {
            return None;
        }
        let rb = kind.row_bytes(cols)?;
        let need = rb.checked_mul(rows)?;
        if data.len() < need {
            return None;
        }
        Some(Self {
            kind,
            rows,
            cols,
            data: &data[..need],
        })
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.kind
            .row_bytes(self.cols)
            .expect("MatrixView validated on construction")
    }
}

/// Eight rows of one super-block. `d` and `dmin` lie across the rows, and the codes of a row stay together.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct TileQ8_0 {
    d: [[f32; 8]; 8],
    qs: [[[i8; 32]; 8]; 8],
}

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct TileQ4K {
    d: [f32; 8],
    dmin: [f32; 8],
    sc: [[u8; 8]; 8],
    mn: [[u8; 8]; 8],
    qs: [[u8; 128]; 8],
}

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct TileQ5K {
    d: [f32; 8],
    dmin: [f32; 8],
    sc: [[u8; 8]; 8],
    mn: [[u8; 8]; 8],
    qh: [[u8; 32]; 8],
    qs: [[u8; 128]; 8],
}

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct TileQ6K {
    d: [f32; 8],
    scales: [[i8; 16]; 8],
    ql: [[u8; 128]; 8],
    qh: [[u8; 64]; 8],
}

enum PackedTiles {
    Q8_0(Vec<TileQ8_0>),
    Q4K(Vec<TileQ4K>),
    Q5K(Vec<TileQ5K>),
    Q6K(Vec<TileQ6K>),
}

/// Resident 8-row tiled copy of a quantized weight matrix.
pub struct PackedMatrix {
    kind: WeightKind,
    rows: usize,
    cols: usize,
    n_super: usize,
    tiles: PackedTiles,
}

impl PackedMatrix {
    /// Packs `view` into 8-row super-block tiles if `rows % 8 == 0`,
    /// `cols % 256 == 0`, `kind` is quantized, and the packed size fits within
    /// `budget_bytes`.
    pub fn pack(view: MatrixView<'_>, budget_bytes: usize) -> Option<Self> {
        if !view.rows.is_multiple_of(8) || !view.cols.is_multiple_of(QK_K) {
            return None;
        }
        let n_bands = view.rows / 8;
        let n_super = view.cols / QK_K;
        let total_tiles = n_bands.checked_mul(n_super)?;
        let tile_size = match view.kind {
            WeightKind::Q8_0 => size_of::<TileQ8_0>(),
            WeightKind::Q4K => size_of::<TileQ4K>(),
            WeightKind::Q5K => size_of::<TileQ5K>(),
            WeightKind::Q6K => size_of::<TileQ6K>(),
            WeightKind::F32 | WeightKind::F16 | WeightKind::BF16 | WeightKind::Grid(_) | WeightKind::Low(_) => return None,
        };
        let total_bytes = total_tiles.checked_mul(tile_size)?;
        if total_bytes > budget_bytes {
            return None;
        }

        let rb = view.row_bytes();
        let tiles = match view.kind {
            WeightKind::Q8_0 => PackedTiles::Q8_0(pack_q8_0(view.data, rb, n_bands, n_super)),
            WeightKind::Q4K => PackedTiles::Q4K(pack_q4_k(view.data, rb, n_bands, n_super)),
            WeightKind::Q5K => PackedTiles::Q5K(pack_q5_k(view.data, rb, n_bands, n_super)),
            WeightKind::Q6K => PackedTiles::Q6K(pack_q6_k(view.data, rb, n_bands, n_super)),
            WeightKind::F32 | WeightKind::F16 | WeightKind::BF16 | WeightKind::Grid(_) | WeightKind::Low(_) => return None,
        };

        Some(Self {
            kind: view.kind,
            rows: view.rows,
            cols: view.cols,
            n_super,
            tiles,
        })
    }

    #[inline]
    pub fn kind(&self) -> WeightKind {
        self.kind
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Total heap bytes occupied by the packed tiles.
    pub fn byte_len(&self) -> usize {
        match &self.tiles {
            PackedTiles::Q8_0(v) => v.len() * size_of::<TileQ8_0>(),
            PackedTiles::Q4K(v) => v.len() * size_of::<TileQ4K>(),
            PackedTiles::Q5K(v) => v.len() * size_of::<TileQ5K>(),
            PackedTiles::Q6K(v) => v.len() * size_of::<TileQ6K>(),
        }
    }

    /// Computes `out = self * x_q8k` in parallel on the threads of `sys::parallel`.
    ///
    /// # Panics
    /// Panics if `x_q8k.len() != self.cols / 256` or `out.len() != self.rows`.
    pub fn matvec_q8k(&self, x_q8k: &[BlockQ8K], out: &mut [f32]) {
        assert_eq!(x_q8k.len(), self.n_super, "packed matvec_q8k width mismatch");
        assert_eq!(out.len(), self.rows, "packed matvec_q8k output length mismatch");

        let xs = [x_q8k];
        let mut outs = [out];
        self.matmul_q8k(&xs, &mut outs);
    }

    /// Computes `outs[t] = self * xs_q8k[t]` for every token `t`, reusing each
    /// weight tile across all tokens in the batch.
    ///
    /// # Panics
    /// Panics if `xs_q8k.len() != outs.len()` or any slice length mismatches.
    pub fn matmul_q8k(&self, xs_q8k: &[&[BlockQ8K]], outs: &mut [&mut [f32]]) {
        assert_eq!(xs_q8k.len(), outs.len(), "packed matmul_q8k batch mismatch");
        if xs_q8k.is_empty() {
            return;
        }
        for (&x, o) in xs_q8k.iter().zip(outs.iter()) {
            assert_eq!(x.len(), self.n_super, "packed matmul_q8k width mismatch");
            assert_eq!(o.len(), self.rows, "packed matmul_q8k output length mismatch");
        }

        for_row_ranges(self.rows / 8, 8, 4, outs, |bands, outs| self.eval_bands(bands, xs_q8k, outs));
    }

    fn eval_bands(
        &self,
        bands: std::ops::Range<usize>,
        xs_q8k: &[&[BlockQ8K]],
        outs: &mut [&mut [f32]],
    ) {
        match &self.tiles {
            PackedTiles::Q8_0(t) => eval(t, self.n_super, bands, xs_q8k, outs),
            PackedTiles::Q4K(t) => eval(t, self.n_super, bands, xs_q8k, outs),
            PackedTiles::Q5K(t) => eval(t, self.n_super, bands, xs_q8k, outs),
            PackedTiles::Q6K(t) => eval(t, self.n_super, bands, xs_q8k, outs),
        }
    }
}

/// A tile format: how to add its products with one activation block to the sums of its eight rows.
trait Tile: Sized {
    fn accumulate(&self, x: &BlockQ8K, acc: &mut [f32; 8]);

    /// The products of one band of tiles for every token. An override checks the CPU once for the whole band.
    fn band(tiles: &[Self], xs: &[&[BlockQ8K]], accs: &mut [[f32; 8]]) {
        band_plain(tiles, xs, accs);
    }
}

fn band_plain<T: Tile>(tiles: &[T], xs: &[&[BlockQ8K]], accs: &mut [[f32; 8]]) {
    for (i, tile) in tiles.iter().enumerate() {
        for (x, acc) in xs.iter().zip(accs.iter_mut()) {
            tile.accumulate(&x[i], acc);
        }
    }
}

fn eval<T: Tile>(
    tiles: &[T],
    n_super: usize,
    bands: std::ops::Range<usize>,
    xs: &[&[BlockQ8K]],
    outs: &mut [&mut [f32]],
) {
    let mut accs = vec![[0.0f32; 8]; xs.len()];
    let tiles = &tiles[bands.start * n_super..bands.end * n_super];
    for (i, band) in tiles.chunks_exact(n_super).enumerate() {
        accs.fill([0.0; 8]);
        T::band(band, xs, &mut accs);
        for (out, acc) in outs.iter_mut().zip(&accs) {
            out[i * 8..][..8].copy_from_slice(acc);
        }
    }
}

/// Budget-bounded cache of packed matrices keyed by source slice identity.
#[derive(Default)]
pub struct PackedCache {
    matrices: HashMap<(usize, usize, usize), PackedMatrix>,
    bytes: usize,
    budget: usize,
}

impl PackedCache {
    /// Creates an empty cache with a maximum byte budget.
    pub fn with_budget(budget: usize) -> Self {
        Self {
            matrices: HashMap::new(),
            bytes: 0,
            budget,
        }
    }

    /// Total bytes currently held by packed matrices in this cache.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Attempts to pack and insert `view` if not already cached and within budget.
    pub fn insert(&mut self, view: MatrixView<'_>) -> bool {
        let key = (view.data.as_ptr() as usize, view.rows, view.cols);
        if self.matrices.contains_key(&key) {
            return true;
        }
        let remaining = self.budget.saturating_sub(self.bytes);
        if let Some(matrix) = PackedMatrix::pack(view, remaining) {
            self.bytes += matrix.byte_len();
            self.matrices.insert(key, matrix);
            return true;
        }
        false
    }

    /// Looks up a previously packed matrix for `view`.
    pub fn get(&self, view: MatrixView<'_>) -> Option<&PackedMatrix> {
        let key = (view.data.as_ptr() as usize, view.rows, view.cols);
        self.matrices.get(&key).filter(|m| m.kind == view.kind)
    }
}

/// A product whose inputs are ready, for ranges of its rows on any threads. Matrices of layers and experts from RAM both
/// use it, for every type but EXL3.
pub(crate) struct Product<'a> {
    view: MatrixView<'a>,
    codes: Vec<&'a [BlockQ8K]>,
    xs: Vec<&'a [f32]>,
    /// The rows of a grid type with inputs of full precision too.
    floats: bool,
    arranged: Option<tables::Arranged>,
}
impl<'a> Product<'a> {
    /// `floats` keeps the inputs of grid types as they are, for jobs that can move between this and a device kernel that
    /// reads floats directly. Those then need no `codes`.
    pub fn new(view: MatrixView<'a>, codes: &[&'a [BlockQ8K]], xs: &[&'a [f32]], floats: bool) -> Self {
        assert!(xs.iter().all(|x| x.len() == view.cols), "matmul input width mismatch");
        let floats = matches!(view.kind, WeightKind::Grid(_)) && (floats || !view.kind.coded());
        assert!(floats || codes.len() == xs.len(), "matmul batch mismatch");
        let arranged = match view.kind {
            WeightKind::Grid(kind) if !floats => tables::arrange(kind, codes),
            _ => None,
        };
        Self { view, codes: codes.to_vec(), xs: xs.to_vec(), floats, arranged }
    }
    pub fn size(&self) -> Size {
        (self.xs.len(), self.view.rows, self.view.cols)
    }
    /// `outs[x]` becomes `rows` of the product with input `x`. On the caller's thread only.
    pub fn rows(&self, rows: std::ops::Range<usize>, outs: &mut [&mut [f32]]) {
        assert!(outs.len() == self.xs.len() && outs.iter().all(|o| o.len() == rows.len()), "matmul output mismatch");
        let (rb, kind) = (self.view.row_bytes(), self.view.kind);
        let data = &self.view.data[rows.start * rb..rows.end * rb];
        if plain::rows(kind, data, &self.xs, outs) {
            return;
        }
        if self.floats || matches!(kind, WeightKind::Low(_)) {
            if outs.len() >= ONCE || !super::decode::rows(kind, data, &self.xs, outs) {
                decoded_rows(kind, data, rb, &self.xs, outs);
            }
            return;
        }
        if let Some(xs) = &self.arranged {
            return tables::rows(xs, data, outs);
        }
        match kind {
            WeightKind::Grid(kind) => {
                for (i, row) in data.chunks_exact(rb).enumerate() {
                    quant::dots_grid(kind, row, &self.codes, |x, v| outs[x][i] = v);
                }
            }
            _ => {
                // Eight rows in tiles are faster than one at a time where there are enough inputs to pay for the packing.
                let tiled = if outs.len() >= TILED && self.view.cols.is_multiple_of(QK_K) { rows.len() / 8 * 8 } else { 0 };
                for (i, data) in data[..tiled * rb].chunks_exact(8 * rb).enumerate() {
                    let view = MatrixView::new(kind, 8, self.view.cols, data).expect("rows of a matrix");
                    let tiles = PackedMatrix::pack(view, usize::MAX).expect("a type with tiles");
                    let mut outs: Vec<&mut [f32]> = outs.iter_mut().map(|o| &mut o[8 * i..][..8]).collect();
                    tiles.eval_bands(0..1, &self.codes, &mut outs);
                }
                for (i, row) in data.chunks_exact(rb).enumerate().skip(tiled) {
                    for ((out, codes), x) in outs.iter_mut().zip(&self.codes).zip(&self.xs) {
                        out[i] = quant::dot_row_q8_k(kind, row, codes, x);
                    }
                }
            }
        }
    }
}

/// Inputs that pay for packing rows of 256 weights a block, or Q8_0, into tiles.
const TILED: usize = 4;
/// From this many inputs on, weights are decoded once for all of them.
const ONCE: usize = 8;
/// Rows that are decoded together, some columns at a time. They stay in the nearest cache while the inputs pass.
const TOGETHER: usize = 8;

/// How many inputs a product has, and the rows and columns of its matrix.
pub(crate) type Size = (usize, usize, usize);

/// Up to so many weights take the `FEW` threads. Windows takes long to wake more: an expert of a million weights took half as
/// long again on 32 threads.
const SMALL: usize = if cfg!(windows) { 1 << 23 } else { 0 };

/// Outputs of these sizes, the inputs of each one after the other. `f(i, rows, outs)` fills rows of output `i` for all its inputs.
/// The threads share the ranges of all of them.
pub(crate) fn in_ranges(sizes: &[Size], f: impl Fn(usize, std::ops::Range<usize>, &mut [&mut [f32]]) + Sync) -> Vec<Vec<f32>> {
    let mut all: Vec<Vec<f32>> = sizes.iter().map(|&(n, rows, _)| vec![0.0; n * rows]).collect();
    let outs: Vec<_> = all.iter_mut().map(|o| Floats::new(o)).collect();
    let mut parts = Vec::new();
    for (i, &(n, rows, cols)) in sizes.iter().enumerate().filter(|(_, s)| s.0 > 0) {
        // Some microseconds of work each, or more where there are many inputs.
        let step = ((1 << 17) / (n * cols)).clamp(32, 128).next_multiple_of(8);
        parts.extend((0..rows).step_by(step).map(|from| (i, from..rows.min(from + step))));
    }
    let work: usize = sizes.iter().map(|&(n, rows, cols)| n * rows * cols).sum();
    let most = if work <= SMALL { parallel::FEW } else { parallel::threads() };
    parallel::run_on(most, parts.len(), Vec::new, |own: &mut Vec<f32>, part| {
        let (i, range) = parts[part].clone();
        let (n, rows, _) = sizes[i];
        own.clear();
        own.resize(n * range.len(), 0.0);
        f(i, range.clone(), &mut own.chunks_exact_mut(range.len()).collect::<Vec<_>>());
        for (t, own) in own.chunks_exact(range.len()).enumerate() {
            outs[i].put(t * rows + range.start, own);
        }
    });
    all
}
/// All rows of some products.
pub(crate) fn products(all: &[Product]) -> Vec<Vec<f32>> {
    in_ranges(&all.iter().map(Product::size).collect::<Vec<_>>(), |i, rows, outs| all[i].rows(rows, outs))
}

/// Rows of a type that is decoded to floats, which one kernel multiplies for all of them.
fn decoded_rows(kind: WeightKind, data: &[u8], rb: usize, xs: &[&[f32]], outs: &mut [&mut [f32]]) {
    let Some(cols) = xs.first().map(|x| x.len()) else { return };
    let (weights, bytes) = (kind.block_elems(), kind.block_bytes());
    /// Registers that lie across two cache lines take twice as long.
    #[repr(align(64))]
    struct Decoded([f32; TOGETHER * plain::COLS]);
    let mut decoded = Decoded([0.0; TOGETHER * plain::COLS]);
    for (i, data) in data.chunks(TOGETHER * rb).enumerate() {
        let rows = data.len() / rb;
        let mut outs: Vec<&mut [f32]> = outs.iter_mut().map(|o| &mut o[i * TOGETHER..][..rows]).collect();
        outs.iter_mut().for_each(|o| o.fill(0.0));
        for from in (0..cols).step_by(plain::COLS) {
            let wide = plain::COLS.min(cols - from);
            let w = &mut decoded.0[..rows * wide];
            for (row, w) in data.chunks_exact(rb).zip(w.chunks_exact_mut(wide)) {
                super::decode::floats(kind, &row[from / weights * bytes..][..wide / weights * bytes], w);
            }
            plain::add(w, xs, from, wide, &mut outs);
        }
    }
}

/// Splits `units` groups of `rows` output rows into ranges for the CPU's threads, at least `least` units each. `f`
/// gets a range and its part of every output.
fn for_row_ranges(
    units: usize,
    rows: usize,
    least: usize,
    outs: &mut [&mut [f32]],
    f: impl Fn(std::ops::Range<usize>, &mut [&mut [f32]]) + Sync,
) {
    // Several ranges a thread, so that one that is held up does not hold up the rest.
    let step = units.div_ceil(4 * parallel::threads()).max(least);
    if step >= units {
        return f(0..units, outs);
    }
    let mut parts: Vec<Vec<&mut [f32]>> = (0..units.div_ceil(step))
        .map(|_| Vec::with_capacity(outs.len()))
        .collect();
    for out in outs.iter_mut() {
        for (part, out) in parts.iter_mut().zip(out.chunks_mut(step * rows)) {
            part.push(out);
        }
    }
    parallel::chunks(&mut parts, 1, |i, part| {
        f(i * step..((i + 1) * step).min(units), &mut part[0]);
    });
}

fn pack_q8_0(data: &[u8], rb: usize, n_bands: usize, n_super: usize) -> Vec<TileQ8_0> {
    let mut tiles = Vec::with_capacity(n_bands * n_super);
    for band in 0..n_bands {
        for sb in 0..n_super {
            let mut tile = TileQ8_0 {
                d: [[0.0; 8]; 8],
                qs: [[[0; 32]; 8]; 8],
            };
            for r in 0..8 {
                let row_off = (band * 8 + r) * rb + sb * 8 * Q8_0_BYTES;
                for sub in 0..8 {
                    let blk = &data[row_off + sub * Q8_0_BYTES..row_off + (sub + 1) * Q8_0_BYTES];
                    tile.d[sub][r] = read_f16(blk, 0);
                    for i in 0..32 {
                        tile.qs[sub][r][i] = blk[2 + i] as i8;
                    }
                }
            }
            tiles.push(tile);
        }
    }
    tiles
}

fn pack_q4_k(data: &[u8], rb: usize, n_bands: usize, n_super: usize) -> Vec<TileQ4K> {
    let mut tiles = Vec::with_capacity(n_bands * n_super);
    for band in 0..n_bands {
        for sb in 0..n_super {
            let mut tile = TileQ4K {
                d: [0.0; 8],
                dmin: [0.0; 8],
                sc: [[0; 8]; 8],
                mn: [[0; 8]; 8],
                qs: [[0; 128]; 8],
            };
            for r in 0..8 {
                let off = (band * 8 + r) * rb + sb * Q4_K_BYTES;
                let blk = &data[off..off + Q4_K_BYTES];
                tile.d[r] = read_f16(blk, 0);
                tile.dmin[r] = read_f16(blk, 2);
                let (sc, mn) = decode_q4k_q5k_scales(&blk[4..16]);
                tile.sc[r] = sc;
                tile.mn[r] = mn;
                tile.qs[r] = *part(blk, 16);
            }
            tiles.push(tile);
        }
    }
    tiles
}

fn pack_q5_k(data: &[u8], rb: usize, n_bands: usize, n_super: usize) -> Vec<TileQ5K> {
    let mut tiles = Vec::with_capacity(n_bands * n_super);
    for band in 0..n_bands {
        for sb in 0..n_super {
            let mut tile = TileQ5K {
                d: [0.0; 8],
                dmin: [0.0; 8],
                sc: [[0; 8]; 8],
                mn: [[0; 8]; 8],
                qh: [[0; 32]; 8],
                qs: [[0; 128]; 8],
            };
            for r in 0..8 {
                let off = (band * 8 + r) * rb + sb * Q5_K_BYTES;
                let blk = &data[off..off + Q5_K_BYTES];
                tile.d[r] = read_f16(blk, 0);
                tile.dmin[r] = read_f16(blk, 2);
                let (sc, mn) = decode_q4k_q5k_scales(&blk[4..16]);
                tile.sc[r] = sc;
                tile.mn[r] = mn;
                tile.qh[r] = *part(blk, 16);
                tile.qs[r] = *part(blk, 48);
            }
            tiles.push(tile);
        }
    }
    tiles
}

fn pack_q6_k(data: &[u8], rb: usize, n_bands: usize, n_super: usize) -> Vec<TileQ6K> {
    let mut tiles = Vec::with_capacity(n_bands * n_super);
    for band in 0..n_bands {
        for sb in 0..n_super {
            let mut tile = TileQ6K {
                d: [0.0; 8],
                scales: [[0; 16]; 8],
                ql: [[0; 128]; 8],
                qh: [[0; 64]; 8],
            };
            for r in 0..8 {
                let off = (band * 8 + r) * rb + sb * Q6_K_BYTES;
                let blk = &data[off..off + Q6_K_BYTES];
                tile.ql[r] = *part(blk, 0);
                tile.qh[r] = *part(blk, 128);
                tile.scales[r] = part::<16>(blk, 192).map(u8::cast_signed);
                tile.d[r] = read_f16(blk, 208);
            }
            tiles.push(tile);
        }
    }
    tiles
}

impl Tile for TileQ8_0 {
    fn accumulate(&self, xb: &BlockQ8K, acc: &mut [f32; 8]) {
        let dx = xb.d;
        for sub in 0..8 {
            let xs = &xb.qs[sub * 32..(sub + 1) * 32];
            for r in 0..8 {
                let mut s = 0i32;
                for i in 0..32 {
                    s += (self.qs[sub][r][i] as i32) * (xs[i] as i32);
                }
                acc[r] += self.d[sub][r] * dx * (s as f32);
            }
        }
    }

    fn band(tiles: &[Self], xs: &[&[BlockQ8K]], accs: &mut [[f32; 8]]) {
        best!(q8_0(tiles, xs, accs));
        band_plain(tiles, xs, accs);
    }
}

impl Tile for TileQ4K {
    fn accumulate(&self, xb: &BlockQ8K, acc: &mut [f32; 8]) {
        let dx = xb.d;
        let mut bsum32 = [0i32; 8];
        for j in 0..8 {
            bsum32[j] = xb.bsums[2 * j] as i32 + xb.bsums[2 * j + 1] as i32;
        }
        let mut dot = [0i32; 8];
        for g in 0..4 {
            let x1 = &xb.qs[g * 64..g * 64 + 32];
            let x2 = &xb.qs[g * 64 + 32..(g + 1) * 64];
            for r in 0..8 {
                let qg = &self.qs[r].as_chunks::<32>().0[g];
                let mut s1 = 0i32;
                let mut s2 = 0i32;
                for l in 0..32 {
                    s1 += ((qg[l] & 0x0f) as i32) * (x1[l] as i32);
                    s2 += ((qg[l] >> 4) as i32) * (x2[l] as i32);
                }
                dot[r] += (self.sc[r][2 * g] as i32) * s1 + (self.sc[r][2 * g + 1] as i32) * s2;
            }
        }
        for r in 0..8 {
            let mut min_sum = 0i32;
            for j in 0..8 {
                min_sum += (self.mn[r][j] as i32) * bsum32[j];
            }
            acc[r] += (self.d[r] * dx) * (dot[r] as f32) - (self.dmin[r] * dx) * (min_sum as f32);
        }
    }

    fn band(tiles: &[Self], xs: &[&[BlockQ8K]], accs: &mut [[f32; 8]]) {
        best!(q4_k(tiles, xs, accs));
        band_plain(tiles, xs, accs);
    }
}

impl Tile for TileQ5K {
    fn accumulate(&self, xb: &BlockQ8K, acc: &mut [f32; 8]) {
        let dx = xb.d;
        let mut bsum32 = [0i32; 8];
        for j in 0..8 {
            bsum32[j] = xb.bsums[2 * j] as i32 + xb.bsums[2 * j + 1] as i32;
        }
        let mut dot = [0i32; 8];
        for g in 0..4 {
            let x1 = &xb.qs[g * 64..g * 64 + 32];
            let x2 = &xb.qs[g * 64 + 32..(g + 1) * 64];
            let shift1 = 2 * g;
            let shift2 = 2 * g + 1;
            for r in 0..8 {
                let qg = &self.qs[r].as_chunks::<32>().0[g];
                let qh = &self.qh[r];
                let mut s1 = 0i32;
                let mut s2 = 0i32;
                for l in 0..32 {
                    let q1 = (qg[l] & 0x0f) | (((qh[l] >> shift1) & 1) << 4);
                    let q2 = (qg[l] >> 4) | (((qh[l] >> shift2) & 1) << 4);
                    s1 += (q1 as i32) * (x1[l] as i32);
                    s2 += (q2 as i32) * (x2[l] as i32);
                }
                dot[r] += (self.sc[r][2 * g] as i32) * s1 + (self.sc[r][2 * g + 1] as i32) * s2;
            }
        }
        for r in 0..8 {
            let mut min_sum = 0i32;
            for j in 0..8 {
                min_sum += (self.mn[r][j] as i32) * bsum32[j];
            }
            acc[r] += (self.d[r] * dx) * (dot[r] as f32) - (self.dmin[r] * dx) * (min_sum as f32);
        }
    }

    fn band(tiles: &[Self], xs: &[&[BlockQ8K]], accs: &mut [[f32; 8]]) {
        best!(q5_k(tiles, xs, accs));
        band_plain(tiles, xs, accs);
    }
}

impl Tile for TileQ6K {
    fn accumulate(&self, xb: &BlockQ8K, acc: &mut [f32; 8]) {
        let dx = xb.d;
        let mut block_sum = [0i32; 8];
        for h in 0..2 {
            let x_h = &xb.qs[h * 128..(h + 1) * 128];
            for r in 0..8 {
                let ql_h = &self.ql[r].as_chunks::<64>().0[h];
                let qh_h = &self.qh[r].as_chunks::<32>().0[h];
                let sc_h = &self.scales[r][h * 8..(h + 1) * 8];
                for is in 0..2 {
                    // Four weights share a byte of high bits: lane `j` takes bits 2j and 2j+1. Its low
                    // nibble is in byte `l` or `l + 32`, the lower half for lanes 0 and 1.
                    let mut sums = [0i32; 4];
                    for l in (is * 16)..(is * 16 + 16) {
                        for (lane, sum) in sums.iter_mut().enumerate() {
                            let low = (ql_h[l + 32 * (lane % 2)] >> (4 * (lane / 2))) & 0x0f;
                            let high = (qh_h[l] >> (2 * lane)) & 0x03;
                            *sum += (i32::from(low | high << 4) - 32) * (x_h[l + 32 * lane] as i32);
                        }
                    }
                    for (lane, sum) in sums.into_iter().enumerate() {
                        block_sum[r] += (sc_h[is + 2 * lane] as i32) * sum;
                    }
                }
            }
        }
        for r in 0..8 {
            acc[r] += (self.d[r] * dx) * (block_sum[r] as f32);
        }
    }

    fn band(tiles: &[Self], xs: &[&[BlockQ8K]], accs: &mut [[f32; 8]]) {
        best!(q6_k(tiles, xs, accs));
        band_plain(tiles, xs, accs);
    }
}

/// The bands for each level of `rows`: eight rows end together in one register of sums.
#[cfg(target_arch = "x86_64")]
macro_rules! bands { ($($level:ident)*) => { $( mod $level {
    use super::*;
    use crate::cpu::rows::{self, $level as kernels};

    crate::sys::cpu::on_cpu! { $level =>
        pub(super) fn q8_0(tiles: &[TileQ8_0], xs: &[&[BlockQ8K]], accs: &mut [[f32; 8]]) {
            for (i, tile) in tiles.iter().enumerate() {
                for (x, acc) in xs.iter().zip(accs.iter_mut()) {
                    let x = &x[i];
                    let mut sum = load_f32x8(acc);
                    for ((d, rows8), x8) in tile.d.iter().zip(&tile.qs).zip(x.qs.as_chunks::<32>().0) {
                        let dots = rows::sums(rows8.each_ref().map(|w| kernels::q8(w, x8)));
                        let d = _mm256_mul_ps(load_f32x8(d), _mm256_set1_ps(x.d));
                        sum = _mm256_add_ps(sum, _mm256_mul_ps(d, dots));
                    }
                    store_f32x8(acc, sum);
                }
            }
        }

        pub(super) fn q4_k(tiles: &[TileQ4K], xs: &[&[BlockQ8K]], accs: &mut [[f32; 8]]) {
            for (i, tile) in tiles.iter().enumerate() {
                for (x, acc) in xs.iter().zip(accs.iter_mut()) {
                    let x = &x[i];
                    let dots = rows::sums(std::array::from_fn(|r| kernels::q4(&tile.qs[r], None, &tile.sc[r], x)));
                    let minima = rows::sums(std::array::from_fn(|r| rows::minima(&tile.mn[r], x)));
                    affine(&tile.d, dots, &tile.dmin, minima, x.d, acc);
                }
            }
        }

        pub(super) fn q5_k(tiles: &[TileQ5K], xs: &[&[BlockQ8K]], accs: &mut [[f32; 8]]) {
            for (i, tile) in tiles.iter().enumerate() {
                for (x, acc) in xs.iter().zip(accs.iter_mut()) {
                    let x = &x[i];
                    let dots = rows::sums(std::array::from_fn(|r| {
                        kernels::q4(&tile.qs[r], Some(&tile.qh[r]), &tile.sc[r], x)
                    }));
                    let minima = rows::sums(std::array::from_fn(|r| rows::minima(&tile.mn[r], x)));
                    affine(&tile.d, dots, &tile.dmin, minima, x.d, acc);
                }
            }
        }

        pub(super) fn q6_k(tiles: &[TileQ6K], xs: &[&[BlockQ8K]], accs: &mut [[f32; 8]]) {
            for (i, tile) in tiles.iter().enumerate() {
                for (x, acc) in xs.iter().zip(accs.iter_mut()) {
                    let x = &x[i];
                    let dots = rows::sums(std::array::from_fn(|r| {
                        kernels::q6(&tile.ql[r], &tile.qh[r], &tile.scales[r], x)
                    }));
                    let d = _mm256_mul_ps(load_f32x8(&tile.d), _mm256_set1_ps(x.d));
                    let sum = _mm256_add_ps(load_f32x8(acc), _mm256_mul_ps(d, dots));
                    store_f32x8(acc, sum);
                }
            }
        }
    }
} )* } }
#[cfg(target_arch = "x86_64")]
bands!(fma avx_vnni vnni);

/// `acc += d * dx * dots - dmin * dx * minima`, with the rounding of the portable code.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn affine(d: &[f32; 8], dots: __m256, dmin: &[f32; 8], minima: __m256, dx: f32, acc: &mut [f32; 8]) {
    let dx = _mm256_set1_ps(dx);
    let a = _mm256_mul_ps(_mm256_mul_ps(load_f32x8(d), dx), dots);
    let b = _mm256_mul_ps(_mm256_mul_ps(load_f32x8(dmin), dx), minima);
    store_f32x8(acc, _mm256_add_ps(load_f32x8(acc), _mm256_sub_ps(a, b)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floating_grid_inputs_match_unpacked_products() {
        let mut data: Vec<u8> = (0..136 * 2 * 37).map(|i| (47 * i + 21) as u8).collect();
        for block in data.chunks_exact_mut(136) {
            block[..2].copy_from_slice(&0x1800u16.to_le_bytes());
        }
        let w = crate::quant::blocks::floats(23, &data).unwrap();
        let view = MatrixView::new(WeightKind::from_gguf(23).unwrap(), 37, 512, &data).unwrap();
        let x: Vec<_> = (0..512).map(|i| (i % 23) as f32 / 31.).collect();
        let y = products(&[Product::new(view, &[], &[&x], true)]).remove(0);
        for (row, value) in w.chunks_exact(512).zip(y) {
            assert!((super::super::ops::dot_f32(row, &x) - value).abs() < 0.0001);
        }
    }

    fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let frac = bits & 0x007f_ffff;
        if exp <= 0 {
            return sign;
        }
        if exp >= 31 {
            return sign | 0x7c00;
        }
        sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
    }

    fn synth_matrix(kind: WeightKind, rows: usize, cols: usize) -> Vec<u8> {
        let rb = kind.row_bytes(cols).unwrap();
        let mut data = vec![0u8; rows * rb];
        for r in 0..rows {
            let row = &mut data[r * rb..(r + 1) * rb];
            match kind {
                WeightKind::F16 | WeightKind::BF16 => unreachable!("tested with the plain kernels"),
                WeightKind::Grid(_) | WeightKind::Low(_) => unreachable!("quant::iq tests these"),
                WeightKind::F32 => {
                    for c in 0..cols {
                        let v = ((r * 13 + c * 7) as f32 * 0.05).sin();
                        row[c * 4..(c + 1) * 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
                WeightKind::Q8_0 => {
                    for b in 0..(cols / 32) {
                        let blk = &mut row[b * Q8_0_BYTES..(b + 1) * Q8_0_BYTES];
                        blk[0..2].copy_from_slice(
                            &f32_to_f16(0.02 + ((r + b) % 7) as f32 * 0.01).to_le_bytes(),
                        );
                        for i in 0..32 {
                            blk[2 + i] = (((r * 17 + b * 11 + i * 5) % 251) as i32 - 125) as i8 as u8;
                        }
                    }
                }
                WeightKind::Q4K => {
                    for b in 0..(cols / QK_K) {
                        let blk = &mut row[b * Q4_K_BYTES..(b + 1) * Q4_K_BYTES];
                        blk[0..2].copy_from_slice(
                            &f32_to_f16(0.04 + ((r + b) % 5) as f32 * 0.01).to_le_bytes(),
                        );
                        blk[2..4].copy_from_slice(
                            &f32_to_f16(0.01 + ((r + b) % 3) as f32 * 0.005).to_le_bytes(),
                        );
                        for j in 4..Q4_K_BYTES {
                            blk[j] = ((r * 31 + b * 19 + j * 13 + 7) & 0xff) as u8;
                        }
                    }
                }
                WeightKind::Q5K => {
                    for b in 0..(cols / QK_K) {
                        let blk = &mut row[b * Q5_K_BYTES..(b + 1) * Q5_K_BYTES];
                        blk[0..2].copy_from_slice(
                            &f32_to_f16(0.03 + ((r + b) % 5) as f32 * 0.01).to_le_bytes(),
                        );
                        blk[2..4].copy_from_slice(
                            &f32_to_f16(0.01 + ((r + b) % 4) as f32 * 0.004).to_le_bytes(),
                        );
                        for j in 4..Q5_K_BYTES {
                            blk[j] = ((r * 29 + b * 23 + j * 11 + 5) & 0xff) as u8;
                        }
                    }
                }
                WeightKind::Q6K => {
                    for b in 0..(cols / QK_K) {
                        let blk = &mut row[b * Q6_K_BYTES..(b + 1) * Q6_K_BYTES];
                        for j in 0..208 {
                            blk[j] = ((r * 37 + b * 17 + j * 7 + 3) & 0xff) as u8;
                        }
                        blk[208..210].copy_from_slice(
                            &f32_to_f16(0.02 + ((r + b) % 6) as f32 * 0.007).to_le_bytes(),
                        );
                    }
                }
            }
        }
        data
    }

    fn synth_vec(seed: usize, len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (((i + seed * 19) as f32) * 0.11).sin() * 1.7)
            .collect()
    }

    #[test]
    fn packed_matvec_and_matmul_match_unpacked_for_all_quant_kinds() {
        let rows = 64;
        let cols = 512;
        let x0 = synth_vec(0, cols);
        let x1 = synth_vec(1, cols);
        let x2 = synth_vec(2, cols);
        let q0 = quant::quantize_q8_k_vec(&x0);
        let q1 = quant::quantize_q8_k_vec(&x1);
        let q2 = quant::quantize_q8_k_vec(&x2);

        for kind in [
            WeightKind::Q8_0,
            WeightKind::Q4K,
            WeightKind::Q5K,
            WeightKind::Q6K,
        ] {
            let raw = synth_matrix(kind, rows, cols);
            let view = MatrixView::new(kind, rows, cols, &raw).unwrap();
            let packed = PackedMatrix::pack(view, usize::MAX).unwrap();

            let mut out_packed = vec![0.0f32; rows];
            let out_unpacked = products(&[Product::new(view, &[&q0], &[&x0], false)]).remove(0);
            packed.matvec_q8k(&q0, &mut out_packed);
            for r in 0..rows {
                assert!(
                    (out_unpacked[r] - out_packed[r]).abs() < 1e-3,
                    "kind={kind:?} row={r}: unpacked={} packed={}",
                    out_unpacked[r],
                    out_packed[r]
                );
            }

            let all = products(&[Product::new(view, &[&q0, &q1, &q2], &[&x0, &x1, &x2], false)]).remove(0);
            let u: Vec<&[f32]> = all.chunks(rows).collect();

            let mut p0 = vec![0.0f32; rows];
            let mut p1 = vec![0.0f32; rows];
            let mut p2 = vec![0.0f32; rows];
            packed.matmul_q8k(&[&q0, &q1, &q2], &mut [&mut p0, &mut p1, &mut p2]);

            for (u, p) in [(u[0], &p0), (u[1], &p1), (u[2], &p2)] {
                for r in 0..rows {
                    assert!(
                        (u[r] - p[r]).abs() < 1e-3,
                        "matmul kind={kind:?} row={r}: u={} p={}",
                        u[r],
                        p[r]
                    );
                }
            }
        }
    }

    #[test]
    fn every_level_gives_the_same_products() {
        use crate::sys::cpu::limit;
        let (rows, cols) = (16, 768);
        let xs: Vec<Vec<BlockQ8K>> = (0..3).map(|i| quant::quantize_q8_k_vec(&synth_vec(i, cols))).collect();
        let xs: Vec<&[BlockQ8K]> = xs.iter().map(Vec::as_slice).collect();
        for kind in [WeightKind::Q8_0, WeightKind::Q4K, WeightKind::Q5K, WeightKind::Q6K] {
            let raw = synth_matrix(kind, rows, cols);
            let view = MatrixView::new(kind, rows, cols, &raw).unwrap();
            let packed = PackedMatrix::pack(view, usize::MAX).unwrap();
            let run = |level| limit::with(level, || {
                let (mut tiles, mut each) = (vec![0.0f32; 3 * rows], vec![]);
                packed.eval_bands(0..rows / 8, &xs, &mut tiles.chunks_mut(rows).collect::<Vec<_>>());
                for x in &xs {
                    each.extend(raw.chunks(raw.len() / rows).map(|row| quant::dot_row_q8_k(kind, row, x, &[])));
                }
                [tiles, each]
            });
            let want = run(limit::Limit::Portable);
            let size = want.iter().flatten().fold(0.0f32, |a, v| a.max(v.abs()));
            for level in limit::ALL {
                for (got, want) in run(level).iter().flatten().zip(want.iter().flatten()) {
                    assert!((got - want).abs() <= 1e-5 * size, "{level:?} {kind:?}: {got}, not {want}");
                }
            }
        }
    }

    #[test]
    fn unpacked_f32_matvec_matches_scalar_reference() {
        let rows = 40;
        let cols = 64;
        let raw = synth_matrix(WeightKind::F32, rows, cols);
        let view = MatrixView::new(WeightKind::F32, rows, cols, &raw).unwrap();
        let x = synth_vec(3, cols);
        let out = products(&[Product::new(view, &[&[]], &[&x], false)]).remove(0);
        for r in 0..rows {
            let expected = quant::dot_f32_bytes(&raw[r * cols * 4..(r + 1) * cols * 4], &x);
            assert!((out[r] - expected).abs() < 1e-4);
        }
    }

    #[test]
    fn packed_cache_respects_budget_and_deduplicates() {
        let raw = synth_matrix(WeightKind::Q4K, 16, 256);
        let view = MatrixView::new(WeightKind::Q4K, 16, 256, &raw).unwrap();

        let mut tiny = PackedCache::with_budget(100);
        assert!(!tiny.insert(view));
        assert_eq!(tiny.bytes(), 0);
        assert!(tiny.get(view).is_none());

        let mut cache = PackedCache::with_budget(1 << 20);
        assert!(cache.insert(view));
        let first_bytes = cache.bytes();
        assert!(first_bytes > 0);
        assert!(cache.insert(view));
        assert_eq!(cache.bytes(), first_bytes);
        assert!(cache.get(view).is_some());
    }
}
