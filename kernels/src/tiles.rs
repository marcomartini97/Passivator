//! Packed matrices times many rows, on the tensor cores.
//!
//! A block of eight warps makes `ROWS` output values for `M` input rows, 32 columns at a time. Its lanes read the weights and
//! the inputs of a step together, all as half floats, into memory that they share. Each is so unpacked once for all products of
//! the block. Then every warp multiplies its part of the outputs, whose sums stay in registers.
//!
//! This file is compiled twice: for up to 32 input rows, with `few`, and for up to 128.
#![no_std]
#![feature(f16)]
#![allow(unsafe_op_in_unsafe_fn, clippy::too_many_arguments)]
use common::*;
use crate::common::device::{shared::SharedArray, local_id, group_id, barrier};
use packed::*;
mod common;
#[path = "../../src/quant/grids.rs"]
mod grids;
mod packed;

const ROWS: usize = 64;
/// Columns of a step.
const STEP: usize = 32;
/// Half floats from one row to the next in shared memory. With 16 more than are used, the lanes of a product read
/// different banks.
#[cfg(not(pascal))]
const PITCH: usize = STEP + 16;
#[cfg(not(pascal))]
static mut WEIGHTS: SharedArray<u16, { ROWS * PITCH }, 16> = SharedArray::UNINIT;
const MOST: usize = if cfg!(few) { 32 } else { 128 };
#[cfg(not(pascal))]
static mut INPUTS: SharedArray<u16, { MOST * PITCH }, 16> = SharedArray::UNINIT;

/// On Pascal (sm_61, no tensor cores), store unpacked f32 tiles transposed as [k][row/token]
/// with odd pitches so inner-loop loads have zero bank conflicts and use native FP32 FMAs.
#[cfg(pascal)]
const W_PITCH: usize = ROWS + 1;
#[cfg(pascal)]
const X_PITCH: usize = MOST + 1;
#[cfg(pascal)]
static mut WEIGHTS_F32: SharedArray<f32, { STEP * W_PITCH }, 16> = SharedArray::UNINIT;
#[cfg(pascal)]
static mut INPUTS_F32: SharedArray<f32, { STEP * X_PITCH }, 16> = SharedArray::UNINIT;

/// Four half floats.
#[cfg(not(pascal))]
#[inline(always)]
fn four(v: [f32; 4]) -> u64 {
    let bits = |v: f32| (v as f16).to_bits() as u64;
    bits(v[0]) | bits(v[1]) << 16 | bits(v[2]) << 32 | bits(v[3]) << 48
}

/// `M` input rows. A warp makes `16 * A` of them with `8 * B` output values, and a lane reads `X` times four inputs.
/// Input row `t` is `on(t)`, for `t < count`. The results go to rows of `height` values at `y`, from value `first` on.
///
/// A product takes all lanes of the warp at once, so no lane may branch off before it. Rows past the last are read as the
/// last one instead, and their results are not stored.
#[cfg(not(pascal))]
#[inline(always)]
unsafe fn tile<T: Packed, const M: usize, const A: usize, const B: usize, const X: usize>(
    w: *const u8, x: *const u16, on: impl Fn(usize) -> usize, y: *mut f32, [cols, height, stride, count, first]: [usize; 5],
) {
    let id = local_id() as usize;
    let (warp, lane) = (id / 32, id % 32);
    let (g, l) = (lane / 4, lane % 4);
    // The first input row and output value of this warp.
    let (across, down) = (ROWS / (8 * B), M / (16 * A));
    let (top, left) = (warp / across % down * 16 * A, warp % across * 8 * B);
    let inputs = (*(&raw mut INPUTS)).as_mut_ptr();
    let weights = (*(&raw mut WEIGHTS)).as_mut_ptr();

    // As offsets, which take half the registers of addresses. With few enough of those, two blocks share a core.
    let mut from = [0u32; X];
    unrolled!(q < X, { from[q] = (on(((id + 256 * q) / 8).min(count - 1)) * cols) as u32; });
    let row = w.add((first + id / 4).min(height - 1) * stride);
    // The parts of a step in shared memory follow each other, wherever their columns are.
    let read_x = |step: usize| {
        let mut v = [0u64; X];
        let [even, odd] = T::places(step % 8 * 4 + id % 8 / 2);
        let at = step / 8 * 256 + if id % 2 == 0 { even } else { odd };
        unrolled!(q < X, { v[q] = *(x.add(from[q] as usize + at) as *const u64); });
        v
    };
    let read_w = |step: usize| {
        let w = T::eight(row, step / 8, step % 8 * 4 + id % 4);
        [four([w[0], w[1], w[2], w[3]]), four([w[4], w[5], w[6], w[7]])]
    };
    let mut acc = [[[0f32; 4]; B]; A];
    let steps = cols / STEP;
    let (mut a, mut b) = (read_x(0), read_w(0));
    let mut step = 0;
    while step < steps {
        unrolled!(q < X, {
            let i = id + 256 * q;
            *(inputs.add(i / 8 * PITCH + i % 8 * 4) as *mut u64) = a[q];
        });
        let p = weights.add(id / 4 * PITCH + id % 4 * 8) as *mut u64;
        (*p, *p.add(1)) = (b[0], b[1]);
        barrier();
        // The next step is on its way while this one multiplies.
        step += 1;
        if step < steps {
            (a, b) = (read_x(step), read_w(step));
        }
        // Which columns meet in a product is free as well, so a lane's part of two products lies together.
        unrolled!(d < STEP / 16, {
            let at = 16 * d + 4 * l;
            let (mut p, mut q) = ([[0u64; 2]; A], [0u64; B]);
            unrolled!(i < A, {
                unrolled!(h < 2, { p[i][h] = *(inputs.add((top + 16 * i + 8 * h + g) * PITCH + at) as *const u64); });
            });
            unrolled!(j < B, { q[j] = *(weights.add((left + 8 * j + g) * PITCH + at) as *const u64); });
            unrolled!(i < A, {
                unrolled!(j < B, {
                    let (upper, lower) = ((p[i][0] >> 32) as u32, (p[i][1] >> 32) as u32);
                    acc[i][j] = mma_two(acc[i][j], [[p[i][0] as u32, p[i][1] as u32], [upper, lower]], [q[j] as u32, (q[j] >> 32) as u32]);
                });
            });
        });
        barrier();
    }
    unrolled!(i < A, {
        unrolled!(j < B, {
            unrolled!(k < 4, {
                let (t, r) = (top + 16 * i + 8 * (k / 2) + g, first + left + 8 * j + 2 * l + k % 2);
                if t < count && r < height {
                    *y.add(t * height + r) = acc[i][j][k];
                }
            });
        });
    });
}

#[cfg(pascal)]
#[inline(always)]
unsafe fn tile_pascal<T: Packed, const M: usize, const X: usize, const TE: usize>(
    w: *const u8, x: *const f32, on: impl Fn(usize) -> usize, y: *mut f32, [cols, height, stride, count, first]: [usize; 5],
) {
    let id = local_id() as usize;
    let (t0, r0) = (id / 16, id % 16);
    let inputs = (*(&raw mut INPUTS_F32)).as_mut_ptr();
    let weights = (*(&raw mut WEIGHTS_F32)).as_mut_ptr();

    let mut from = [0u32; X];
    unrolled!(q < X, { from[q] = (on(((id + 256 * q) / 8).min(count - 1)) * cols) as u32; });
    let row = w.add((first + id / 4).min(height - 1) * stride);
    let read_x = |step: usize| {
        let mut v = [[0f32; 4]; X];
        let [even, odd] = T::places(step % 8 * 4 + id % 8 / 2);
        let at = step / 8 * 256 + if id % 2 == 0 { even } else { odd };
        unrolled!(q < X, { v[q] = (*(x.add(from[q] as usize + at) as *const Four)).0; });
        v
    };
    let read_w = |step: usize| T::eight(row, step / 8, step % 8 * 4 + id % 4);
    let mut acc = [[0f32; 4]; TE];
    let steps = cols / STEP;
    let (mut a, mut b) = (read_x(0), read_w(0));
    let mut step = 0;
    while step < steps {
        unrolled!(q < X, {
            let tok = id / 8 + 32 * q;
            let k0 = id % 8 * 4;
            unrolled!(j < 4, { *inputs.add((k0 + j) * X_PITCH + tok) = a[q][j]; });
        });
        let w_row = id / 4;
        let k0 = id % 4 * 8;
        unrolled!(j < 8, { *weights.add((k0 + j) * W_PITCH + w_row) = b[j]; });
        barrier();
        step += 1;
        if step < steps {
            (a, b) = (read_x(step), read_w(step));
        }
        let mut k = 0;
        while k < STEP {
            let mut wv = [0f32; 4];
            unrolled!(ri < 4, { wv[ri] = *weights.add(k * W_PITCH + r0 + 16 * ri); });
            unrolled!(ti < TE, {
                let xv = *inputs.add(k * X_PITCH + t0 + 16 * ti);
                unrolled!(ri < 4, { acc[ti][ri] += xv * wv[ri]; });
            });
            k += 1;
        }
        barrier();
    }
    unrolled!(ti < TE, {
        let t = t0 + 16 * ti;
        if t < count {
            unrolled!(ri < 4, {
                let r = first + r0 + 16 * ri;
                if r < height {
                    *y.add(t * height + r) = acc[ti][ri];
                }
            });
        }
    });
}

/// Without `parts`: matrix `w` times `rows` rows of `x`, which are half floats (or f32 on Pascal). With them: matrix `which` of each, times its rows of `x`, which are
/// in `index` for the first two matrices. `stride`: bytes of a row of the matrix.
#[inline(always)]
unsafe fn product<const M: usize, const A: usize, const B: usize, const X: usize, const TE: usize>(
    w: *const u8, parts: *const Part, index: *const u32, x: *const u16, y: *mut f32,
    [cols, height, stride, rows, kind, which]: [u32; 6],
) {
    let (block, tiles) = (group_id() as usize, height.div_ceil(ROWS as u32) as usize);
    let (part, column) = (block / tiles, block % tiles * ROWS);
    let (w, first, count) = if parts.is_null() {
        (w, part * M, (rows as usize - part * M).min(M))
    } else {
        let p = &*parts.add(part);
        (p.matrix(which), p.first as usize, p.count as usize)
    };
    // The way back reads the rows that the way in made, in order.
    let on = |t: usize| if index.is_null() { first + t } else { *index.add(first + t) as usize };
    let shape = [cols as usize, height as usize, stride as usize, count, column];
    let y = y.add(first * height as usize);
    #[cfg(not(pascal))]
    macro_rules! run { ($($k:literal)*) => { match kind { $($k => tile::<Type<$k>, M, A, B, X>(w, x, on, y, shape),)* _ => {} } }; }
    #[cfg(pascal)]
    macro_rules! run { ($($k:literal)*) => { match kind { $($k => tile_pascal::<Type<$k>, M, X, TE>(w, x as *const f32, on, y, shape),)* _ => {} } }; }
    run!(0 1 2 3 6 7 8 10 11 12 13 14 16 17 18 21 22 23 29 30 39 42 108 114 130 131 132 133 134)
}
#[cfg(few)]
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_product_few(
    w: *const u8, parts: *const Part, index: *const u32, x: *const u16, y: *mut f32,
    cols: u32, height: u32, stride: u32, rows: u32, kind: u32, which: u32,
) {
    product::<32, 1, 2, 1, 2>(w, parts, index, x, y, [cols, height, stride, rows, kind, which]);
}
#[cfg(not(few))]
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_product_many(
    w: *const u8, parts: *const Part, index: *const u32, x: *const u16, y: *mut f32,
    cols: u32, height: u32, stride: u32, rows: u32, kind: u32, which: u32,
) {
    product::<128, 2, 4, 4, 8>(w, parts, index, x, y, [cols, height, stride, rows, kind, which]);
}
