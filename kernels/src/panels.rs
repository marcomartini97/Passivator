//! Long matrices times many rows, on the tensor cores.
//!
//! Both sides are first written out as half floats, in panels: groups of 16 rows, and of these 16 columns after the
//! other. That is what the 32 lanes of a warp read at once for two products, so the product itself needs no shared memory
//! and no barrier. Each load has the operands of the products as these take them: in the input, two rows that are eight
//! apart follow each other for every two columns, and in the matrix for every four.
#![no_std]
#![feature(f16)]
#![allow(unsafe_op_in_unsafe_fn, clippy::too_many_arguments)]
use common::*;
use cuda_device::{float::*, shared::SharedArray, thread, warp, wmma::mma_m16n8k8_f32_f16};
use packed::*;
use tile::*;
mod common;
#[path = "../../src/quant/grids.rs"]
mod grids;
mod packed;
mod tile;

/// Columns of a panel that lie together.
const WIDE: usize = 16;

/// Four half floats.
#[inline(always)]
fn four(v: [f32; 4]) -> u64 {
    let bits = |v: f32| (v as f16).to_bits() as u64;
    bits(v[0]) | bits(v[1]) << 16 | bits(v[2]) << 32 | bits(v[3]) << 48
}
/// The part of a panel, of 16 bytes, that has column `col` of row `row`.
#[inline(always)]
fn place(row: usize, col: usize, cols: usize) -> usize {
    (row / HIGH * (cols / WIDE) + col / WIDE) * 32 + row % 8 * 4 + col % WIDE / 4
}
/// Row `n` when those that share 16 bytes follow each other, so that memory gets them whole.
#[inline(always)]
fn paired(n: usize) -> usize {
    n / HIGH * HIGH + n % HIGH / 2 + n % 2 * 8
}
/// The `rows` rows of `x` in panels, with zeros up to `all` rows.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_input_panels(x: *const f32, out: *mut u64, cols: u32, rows: u32, all: u32) {
    let (at, cols) = ((thread::blockIdx_x() * 256 + thread::threadIdx_x()) as usize, cols as usize);
    let (row, col) = (paired(at / 2 / (cols / 4) * 2 + at % 2), at / 2 % (cols / 4) * 4);
    if row < all as usize {
        let v = if row < rows as usize { four((*(x.add(row * cols + col) as *const Four)).0) } else { 0 };
        let out = (out as *mut u32).add(4 * place(row, col, cols) + row % HIGH / 8);
        (*out, *out.add(2)) = (v as u32, (v >> 32) as u32);
    }
}

/// `rows` rows of a matrix in panels, with zeros up to `all` rows. A warp has 256 columns of a row.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_weight_panels(
    w: *const u8, out: *mut u64, cols: u32, rows: u32, all: u32, stride: u32, kind: u32,
) {
    let (id, cols) = (thread::threadIdx_x() as usize, cols as usize);
    let (warp, lane, parts) = (thread::blockIdx_x() as usize * 8 + id / 32, id % 32, cols.div_ceil(256));
    let (row, part) = (paired(warp / 2 / parts * 2 + warp % 2), warp / 2 % parts);
    if row >= all as usize {
        return;
    }
    let from = w.add(row.min(rows as usize - 1) * stride as usize);
    macro_rules! run {
        ($($k:literal)*) => { match kind { $($k => {
            let [a, b] = <Type<$k> as Packed>::places(lane);
            // Types with small blocks may end within these 256.
            if part * 256 + a.max(b) < cols {
                let v = <Type<$k> as Packed>::eight(from, part, lane);
                let there = row < rows as usize;
                *out.add(2 * place(row, part * 256 + a, cols) + row % HIGH / 8) = if there { four([v[0], v[1], v[2], v[3]]) } else { 0 };
                *out.add(2 * place(row, part * 256 + b, cols) + row % HIGH / 8) = if there { four([v[4], v[5], v[6], v[7]]) } else { 0 };
            }
        })* _ => {} } };
    }
    run!(0 1 2 3 6 7 8 10 11 12 13 14 16 17 18 21 22 23 29 30 39 42 108 114 130 131 132 133 134)
}

/// The products of tile `top`, `left` over some steps of 16 columns.
#[inline(always)]
unsafe fn sums_of(w: *const u64, x: *const u64, steps: usize, [mut step, end]: [usize; 2], [top, left]: [usize; 2], lane: usize) -> Sums {
    let mut x = (x as *const Words).add((top / HIGH * steps + step) * 32 + lane);
    let mut w = (w as *const Words).add((left / HIGH * steps + step) * 32 + lane);
    let mut acc = [[[0f32; 4]; B]; A];
    let read = |x: *const Words, w: *const Words| {
        let (mut p, mut q) = ([Words([0; 4]); A], [Words([0; 4]); B / 2]);
        unrolled!(i < A, { p[i] = *x.add(i * steps * 32); });
        unrolled!(j < B / 2, { q[j] = *w.add(j * steps * 32); });
        (p, q)
    };
    let mut next = read(x, w);
    while step < end {
        let (p, q) = next;
        step += 1;
        // The next step is on its way while this one multiplies. After the last it is read again, which is faster than a branch.
        let on = if step < end { 32 } else { 0 };
        (x, w) = (x.add(on), w.add(on));
        next = read(x, w);
        unrolled!(i < A, {
            unrolled!(j < B, {
                let (p, q) = (p[i].0, q[j / 2].0);
                acc[i][j] = mma_two(acc[i][j], [[p[0], p[1]], [p[2], p[3]]], [q[2 * (j % 2)], q[2 * (j % 2) + 1]]);
            });
        });
    }
    acc
}

/// `y[t][r]` for the `rows` rows of `x` and the `height` rows of `w`, both in panels. `y` has `pitch` values a row. Every warp
/// makes a tile.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_panel_product(
    w: *const u64, x: *const u64, y: *mut f32, cols: u32, height: u32, rows: u32, pitch: u32,
) {
    let (lane, steps, at) = (thread::threadIdx_x() as usize, cols as usize / WIDE, corner(thread::blockIdx_x(), rows));
    let sums = sums_of(w, x, steps, [0, steps], at, lane);
    unrolled!(i < A, { put(&sums[i], i, y, at, [height, rows, pitch], lane); });
}
/// The same with four warps for every tile, for when there are too few tiles to keep the GPU busy.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_panel_split(
    w: *const u64, x: *const u64, y: *mut f32, cols: u32, height: u32, rows: u32, pitch: u32,
) {
    let (id, steps, at) = (thread::threadIdx_x() as usize, cols as usize / WIDE, corner(thread::blockIdx_x(), rows));
    let (warp, lane) = (id / 32, id % 32);
    let sums = sums_of(w, x, steps, [steps * warp / SPLIT, steps * (warp + 1) / SPLIT], at, lane);
    together(sums, y, at, [height, rows, pitch], warp, lane);
}

// ---- Attention over a long history ----------------------------------------

/// Values of an index key, and query heads of a tile.
const KEYS: usize = 128;
const HEADS: usize = A;

/// Index queries in panels. A tile has 16 rows of the pass for each of four heads, so that a lane has all heads of a score.
/// Heads and rows that are not there are zero. A row has `stride` heads, of which this takes `heads`.
// SAFETY: ops::index_panels checks `rows * heads * 128` values of `q` and room for `all * 4` rows in `out`.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_index_queries(q: *const f32, out: *mut u64, heads: u32, stride: u32, rows: u32, all: u32) {
    let at = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) as usize;
    let (row, col) = (paired(at / 2 / (KEYS / 4) * 2 + at % 2), at / 2 % (KEYS / 4) * 4);
    if row < all as usize * HEADS {
        let (token, head) = (row / 64 * 16 + row % 16, row % 64 / 16);
        let there = token < rows as usize && head < heads as usize;
        let v = if there { four((*(q.add((token * stride as usize + head) * KEYS + col) as *const Four)).0) } else { 0 };
        let out = (out as *mut u32).add(4 * place(row, col, KEYS) + row % HIGH / 8);
        (*out, *out.add(2)) = (v as u32, (v >> 32) as u32);
    }
}

/// `index_scores` from both sides in panels. A warp makes the scores of 16 rows and 64 keys, for `heads` of `all` heads. With
/// `more` it adds them to those of the others.
// SAFETY: ops::index_panels checks both panels, the weights and `rows * count` scores. Rows and keys past these are not written.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_index_panels(
    q: *const u64, weights: *const f32, keys: *const u64, out: *mut f32, heads: u32, stride: u32, start: u32, count: u32, ratio: u32, rows: u32, all: u32, more: u32,
) {
    let (lane, steps) = (thread::threadIdx_x() as usize, KEYS / WIDE);
    let [top, left] = corner(thread::blockIdx_x(), rows.div_ceil(16) * 64);
    let sums = sums_of(keys, q, steps, [0, steps], [top, left], lane);
    let (g, l, scale) = (lane / 4, lane % 4, rsqrt_approx_f32((all as usize * KEYS) as f32));
    unrolled!(u < 2, {
        let row = top / 4 + 8 * u + g;
        if row < rows as usize {
            let mut w = [1f32; HEADS];
            if stride != 0 {
                unrolled!(i < HEADS, { w[i] = if i < heads as usize { *weights.add(row * stride as usize + i) } else { 0. }; });
            }
            let out = out.add(row * count as usize);
            unrolled!(j < B, {
                unrolled!(k < 2, {
                    let key = left + 8 * j + 2 * l + k;
                    let mut score = 0.;
                    unrolled!(i < HEADS, {
                        let dot = sums[i][j][2 * u + k];
                        score += if dot > 0. { dot * w[i] } else { 0. };
                    });
                    if key < count as usize {
                        let before = if more != 0 { *out.add(key) } else { 0. };
                        *out.add(key) = if (key as u32 + 1) * ratio > start + row as u32 + 1 { f32::NEG_INFINITY } else { before + score * scale };
                    }
                });
            });
        }
    });
}

const TURBO4: u32 = 3 | 4 << 8;
const Q8: u32 = 2 | 8 << 8;

/// Values `8 * c` to `8 * c + 7` of a stored row. `level`: entry `lane % 16` of the table of its format.
#[inline(always)]
unsafe fn eight(p: *const u8, c: usize, format: u32, level: f32) -> [f32; 8] {
    let (kind, bits) = (format & 255, (format >> 8) as usize);
    let mut v = [0f32; 8];
    if kind == 0 {
        let (a, b) = ((*(p.add(32 * c) as *const Four)).0, (*(p.add(32 * c + 16) as *const Four)).0);
        unrolled!(i < 4, { (v[i], v[i + 4]) = (a[i], b[i]); });
        return v;
    }
    if kind == 1 {
        let w = (*(p.add(16 * c) as *const Words)).0;
        unrolled!(i < 8, { v[i] = f16::from_bits((w[i / 2] >> (16 * (i % 2))) as u16) as f32; });
        return v;
    }
    let (scale, codes) = if kind == 2 {
        let group = p.add(c / 4 * (4 + 4 * bits));
        (*(group as *const f32), group.add(4 + c % 4 * bits))
    } else {
        (*(p as *const f32), p.add(4 + c * bits))
    };
    let mut w = 0u64;
    if bits == 4 {
        w = *(codes as *const u32) as u64;
    } else if bits == 8 {
        w = *(codes as *const u32) as u64 | (*(codes as *const u32).add(1) as u64) << 32;
    } else {
        unrolled!(i < 8, { if i < bits { w |= (*codes.add(i) as u64) << (8 * i); } });
    }
    let (mask, top) = ((1u32 << bits) - 1, (1i32 << (bits - 1)) - 1);
    unrolled!(i < 8, {
        let code = (w >> (i * bits)) as u32 & mask;
        v[i] = scale * if kind == 2 { (code as i32 - top) as f32 } else { warp::shuffle_f32_sync(u32::MAX, level, code) };
    });
    v
}
#[inline(always)]
fn row_bytes(width: usize, format: u32) -> usize {
    let bits = (format >> 8) as usize;
    match format & 255 {
        0 => 4 * width,
        1 => 2 * width,
        2 => width / 32 * (4 + 4 * bits),
        _ => 4 + width / 8 * bits,
    }
}
#[inline(always)]
fn two(a: f32, b: f32) -> u32 {
    (a as f16).to_bits() as u32 | ((b as f16).to_bits() as u32) << 16
}

#[derive(Clone, Copy)]
struct Lists {
    q: *const f32,
    k: *const u8,
    v: *const u8,
    k_levels: *const f32,
    v_levels: *const f32,
    list: *const u32,
    out: *mut f32,
    heads: u32,
    kv_heads: u32,
    formats: [u32; 2],
    start: u32,
    top: u32,
    parts: u32,
}
/// Attention of many rows, each over its own list of `top` keys. A warp reads each key once for all of the up to 16 query heads
/// that share it. `out` is that of `attend_rows`.
// SAFETY: ops::attend_lists checks every extent, the formats and the width. An entry past the row is clamped to the row.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_attend_lists(
    q: *const f32, k: *const u8, v: *const u8, k_levels: *const f32, v_levels: *const f32, list: *const u32, out: *mut f32,
    width: u32, heads: u32, kv_heads: u32, k_format: u32, v_format: u32, start: u32, top: u32, parts: u32,
) {
    let x = Lists { q, k, v, k_levels, v_levels, list, out, heads, kv_heads, formats: [k_format, v_format], start, top, parts };
    macro_rules! width {
        ($c:literal) => {
            if k_format == TURBO4 && v_format == TURBO4 {
                lists::<$c>(Lists { formats: [TURBO4; 2], ..x })
            } else if k_format == Q8 && v_format == Q8 {
                lists::<$c>(Lists { formats: [Q8; 2], ..x })
            } else {
                lists::<$c>(x)
            }
        };
    }
    match width {
        64 => width!(2),
        128 => width!(4),
        256 => width!(8),
        _ => {}
    }
}
/// Heads of `32 * C` values. The first product, of queries and keys, takes the values of a row in this order: step `4 * c + p` has
/// pair `p` of each of the four groups of eight from `32 * c` on, one a lane. Its sums are spread as the second product, of
/// weights and values, wants its first operand. That one has value `p` of eight groups at a time.
#[inline(always)]
unsafe fn lists<const C: usize>(x: Lists) {
    let (block, lane, n) = (thread::blockIdx_x(), thread::threadIdx_x() as usize, 32 * C);
    let (block, part) = (block / x.parts, block % x.parts);
    let (row, own, sharing) = (block / x.kv_heads, block % x.kv_heads, (x.heads / x.kv_heads) as usize);
    let (g, t) = (lane / 4, lane % 4);
    let first = ((row * x.heads) as usize + own as usize * sharing) * n;
    let there = [g < sharing, g + 8 < sharing];
    let mut query = [[[0u32; 2]; 4]; C];
    unrolled!(u < 2, {
        if there[u] {
            let q = x.q.add(first + (g + 8 * u) * n);
            unrolled!(c < C, {
                let at = q.add(32 * c + 8 * t);
                let (a, b) = ((*(at as *const Four)).0, (*(at.add(4) as *const Four)).0);
                (query[c][0][u], query[c][1][u]) = (two(a[0], a[1]), two(a[2], a[3]));
                (query[c][2][u], query[c][3][u]) = (two(b[0], b[1]), two(b[2], b[3]));
            });
        }
    });
    let level = |p: *const f32, format: u32| if format & 255 == 3 { *p.add(lane % (1 << (format >> 8))) } else { 0. };
    let (k_level, v_level) = (level(x.k_levels, x.formats[0]), level(x.v_levels, x.formats[1]));
    let (k_size, v_size) = (row_bytes(n, x.formats[0]), row_bytes(n, x.formats[1]));
    let (visible, scale) = (x.start + row + 1, rsqrt_approx_f32(n as f32));
    let list = x.list.add((row * x.top) as usize);
    let share = x.top.div_ceil(x.parts).next_multiple_of(8);
    // Entries at the end that are no tokens of the row.
    let mut there_are = x.top;
    while there_are > 0 && *list.add(there_are as usize - 1) >= visible {
        there_are -= 1;
    }
    let (mut at, end) = ((part * share).min(there_are), ((part + 1) * share).min(there_are));

    // Only the first half of `C` groups is used.
    let mut acc = [[[0f32; 4]; 8]; C];
    let (mut peak, mut total) = ([f32::NEG_INFINITY; 2], [0f32; 2]);
    while at < end {
        // The key of this lane. Those past the end get no weight.
        let token = (*list.add((at + g as u32).min(end - 1) as usize)).min(visible - 1);
        let place = |token: u32| token as usize * x.kv_heads as usize + own as usize;
        let key = x.k.add(place(token) * k_size);
        let mut dots = [0f32; 4];
        unrolled!(c < C, {
            let v = eight(key, 4 * c + t, x.formats[0], k_level);
            unrolled!(p < 2, { dots = mma_two(dots, [query[c][2 * p], query[c][2 * p + 1]], [two(v[4 * p], v[4 * p + 1]), two(v[4 * p + 2], v[4 * p + 3])]); });
        });
        let mut w = [0f32; 4];
        let mut old = [1f32; 2];
        unrolled!(u < 2, {
            unrolled!(k < 2, {
                let on = at + ((2 * t + k) as u32) < end;
                dots[2 * u + k] = if on { dots[2 * u + k] * scale } else { f32::NEG_INFINITY };
            });
            let mut most = if dots[2 * u] > dots[2 * u + 1] { dots[2 * u] } else { dots[2 * u + 1] };
            unrolled!(i < 2, {
                let other = warp::shuffle_f32_sync(u32::MAX, most, lane as u32 ^ (1 << i));
                most = if other > most { other } else { most };
            });
            if most > peak[u] {
                old[u] = exp(peak[u] - most);
                peak[u] = most;
            }
            unrolled!(k < 2, { w[2 * u + k] = exp(dots[2 * u + k] - peak[u]); });
            total[u] = total[u] * old[u] + w[2 * u] + w[2 * u + 1];
        });
        if old[0] != 1. || old[1] != 1. {
            unrolled!(c < C / 2, { unrolled!(p < 8, { unrolled!(i < 4, { acc[c][p][i] *= old[i / 2]; }); }); });
        }
        let weights = [two(w[0], w[1]), two(w[2], w[3])];
        let of = |j: usize| x.v.add(place(warp::shuffle_f32_sync(u32::MAX, f32::from_bits(token), 4 * j as u32).to_bits()) * v_size);
        let (a, b) = (of(2 * t), of(2 * t + 1));
        unrolled!(c < C / 2, {
            let (a, b) = (eight(a, 8 * c + g, x.formats[1], v_level), eight(b, 8 * c + g, x.formats[1], v_level));
            unrolled!(p < 8, { acc[c][p] = mma_m16n8k8_f32_f16(acc[c][p], weights, two(a[p], b[p])); });
        });
        at += 8;
    }
    unrolled!(u < 2, {
        let mut all = total[u];
        unrolled!(i < 2, { all += warp::shuffle_f32_sync(u32::MAX, all, lane as u32 ^ (1 << i)); });
        if there[u] {
            let head = first + (g + 8 * u) * n;
            let (out, by) = if x.parts == 1 { (x.out.add(head), 1. / all) } else { (x.out.add((head / n * x.parts as usize + part as usize) * (n + 2)), 1.) };
            let values = if x.parts == 1 { out } else { out.add(2) };
            unrolled!(c < C / 2, {
                unrolled!(p < 8, {
                    unrolled!(k < 2, { *values.add((8 * c + 2 * t + k) * 8 + p) = acc[c][p][2 * u + k] * by; });
                });
            });
            if x.parts != 1 && t == 0 {
                *out = peak[u];
                *out.add(1) = all;
            }
        }
    });
}

// ---- Latents ---------------------------------------------------------------

/// Warps of a block, each of which makes `VALUES` of the values, and the keys that they weigh at a time.
const PARTNERS: usize = 4;
const VALUES: usize = 128;
const STEP: usize = 8 * PARTNERS;
/// Chunks of a latent row, as in latent.rs: eight of the latent, and the turned values.
const CHUNKS: usize = 9;
static mut DOTS: SharedArray<f32, { STEP * 16 }> = SharedArray::UNINIT;

/// `latent_attend` for many rows, in half floats: a block has up to 16 heads of a row. A row reads the `count` tokens of its
/// `list`, or without one the last `window`. Each warp makes the scores of eight tokens, which all of them then use.
// SAFETY: ops::LatentAttend checks every extent and the format. An entry past the row is not read as a token.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_latent_lists(
    q: *const f32, near: *const f32, angles: *const f32, cache: *const u8, sinks: *const f32, list: *const u32, out: *mut f32,
    heads: u32, apart: u32, chunk: u32, format: u32, start: u32, window: u32, count: u32,
) {
    match format {
        1 => latents::<1>(q, near, angles, cache, sinks, list, out, heads, apart, chunk, format, start, window, count),
        Q8 => latents::<Q8>(q, near, angles, cache, sinks, list, out, heads, apart, chunk, format, start, window, count),
        _ => latents::<{ u32::MAX }>(q, near, angles, cache, sinks, list, out, heads, apart, chunk, format, start, window, count),
    }
}
#[inline(always)]
unsafe fn latents<const FORMAT: u32>(
    q: *const f32, near: *const f32, angles: *const f32, cache: *const u8, sinks: *const f32, list: *const u32, out: *mut f32,
    heads: u32, apart: u32, chunk: u32, format: u32, start: u32, window: u32, count: u32,
) {
    let format = if FORMAT == u32::MAX { format } else { FORMAT };
    let (block, id) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
    let (warp, lane, groups) = (id / 32, id % 32, (heads as usize).div_ceil(16));
    let (row, first) = (block / groups, block % groups * 16);
    let (g, t) = (lane / 4, lane % 4);
    let there = [first + g < heads as usize, first + g + 8 < heads as usize];
    let at = |u: usize| row * heads as usize + first + g + 8 * u;
    let (seen, list) = (start + row as u32 + 1, list.add(row * count as usize));
    let (low, mut tokens) = if count != 0 { (0, count) } else if seen > window { (seen - window, window) } else { (0, seen) };
    while count != 0 && tokens > 0 && *list.add(tokens as usize - 1) >= seen {
        tokens -= 1;
    }
    let token = |j: u32| {
        let j = if j < tokens { j } else { tokens - 1 };
        if count != 0 { *list.add(j as usize) } else { low + j }
    };
    let place = |token: u32, c: usize| cache.add((token as usize * CHUNKS + c) * chunk as usize);
    // Two values of each of four steps through 32, for two heads.
    let mut query = [[[0u32; 2]; 4]; 2 * CHUNKS];
    unrolled!(u < 2, {
        if there[u] {
            let from = q.add(at(u) * 512);
            unrolled!(c < 16, {
                let from = from.add(32 * c + 8 * t);
                let (a, b) = ((*(from as *const Four)).0, (*(from.add(4) as *const Four)).0);
                (query[c][0][u], query[c][1][u]) = (two(a[0], a[1]), two(a[2], a[3]));
                (query[c][2][u], query[c][3][u]) = (two(b[0], b[1]), two(b[2], b[3]));
            });
            let from = near.add(at(u) * apart as usize + apart as usize - 64);
            unrolled!(c < 2, {
                unrolled!(p < 4, {
                    let i = 32 * c + 8 * t + 2 * p;
                    let (x, y) = (*from.add(i), *from.add(i + 1));
                    let (cos, sin) = (*angles.add(row * 64 + i), *angles.add(row * 64 + i + 1));
                    query[16 + c][p][u] = two(x * cos - y * sin, x * sin + y * cos);
                });
            });
        }
    });
    let scale = rsqrt_approx_f32(apart as f32);
    let dots = (*(&raw mut DOTS)).as_mut_ptr();
    let mut acc = [[[0f32; 4]; 8]; VALUES / 64];
    let (mut peak, mut total) = ([0f32; 2], [if t == 0 { 1f32 } else { 0. }; 2]);
    unrolled!(u < 2, { if there[u] { peak[u] = *sinks.add(first + g + 8 * u); } });
    let mut from = 0;
    while from < tokens {
        let mine = from + 8 * warp as u32;
        let key = token(mine + g as u32);
        let mut found = [0f32; 4];
        unrolled!(c < 2 * CHUNKS, {
            let v = eight(place(key, c / 2), c % 2 * 4 + t, format, 0.);
            unrolled!(p < 2, { found = mma_two(found, [query[c][2 * p], query[c][2 * p + 1]], [two(v[4 * p], v[4 * p + 1]), two(v[4 * p + 2], v[4 * p + 3])]); });
        });
        unrolled!(u < 2, { unrolled!(k < 2, {
            let j = 2 * t + k;
            *dots.add((8 * warp + j) * 16 + g + 8 * u) = if mine + (j as u32) < tokens { found[2 * u + k] * scale } else { f32::NEG_INFINITY };
        }); });
        thread::sync_threads();
        let mut old = [1f32; 2];
        unrolled!(u < 2, {
            let mut most = f32::NEG_INFINITY;
            unrolled!(b < PARTNERS, { unrolled!(k < 2, {
                let v = *dots.add((8 * b + 2 * t + k) * 16 + g + 8 * u);
                most = if v > most { v } else { most };
            }); });
            unrolled!(i < 2, {
                let other = warp::shuffle_f32_sync(u32::MAX, most, lane as u32 ^ (1 << i));
                most = if other > most { other } else { most };
            });
            if most > peak[u] {
                old[u] = exp(peak[u] - most);
                peak[u] = most;
            }
            total[u] *= old[u];
        });
        if old[0] != 1. || old[1] != 1. {
            unrolled!(c < VALUES / 64, { unrolled!(p < 8, { unrolled!(i < 4, { acc[c][p][i] *= old[i / 2]; }); }); });
        }
        unrolled!(b < PARTNERS, {
            let mut w = [0f32; 4];
            unrolled!(u < 2, { unrolled!(k < 2, {
                w[2 * u + k] = exp(*dots.add((8 * b + 2 * t + k) * 16 + g + 8 * u) - peak[u]);
                total[u] += w[2 * u + k];
            }); });
            let weights = [two(w[0], w[1]), two(w[2], w[3])];
            let of = |k: usize| token(from + (8 * b + 2 * t + k) as u32);
            let (x, y) = (of(0), of(1));
            unrolled!(c < VALUES / 64, {
                let c0 = warp * (VALUES / 64) + c;
                let (x, y) = (eight(place(x, c0), g, format, 0.), eight(place(y, c0), g, format, 0.));
                unrolled!(p < 8, { acc[c][p] = mma_m16n8k8_f32_f16(acc[c][p], weights, two(x[p], y[p])); });
            });
        });
        thread::sync_threads();
        from += STEP as u32;
    }
    unrolled!(u < 2, {
        // The four lanes of a head have weights of different tokens, and the first that of finding nothing.
        let mut all = total[u];
        unrolled!(i < 2, { all += warp::shuffle_f32_sync(u32::MAX, all, lane as u32 ^ (1 << i)); });
        if there[u] {
            let to = out.add(at(u) * 512 + warp * VALUES);
            unrolled!(c < VALUES / 64, { unrolled!(p < 8, { unrolled!(k < 2, {
                *to.add(64 * c + 8 * (2 * t + k) + p) = acc[c][p][2 * u + k] / all;
            }); }); });
        }
    });
}
