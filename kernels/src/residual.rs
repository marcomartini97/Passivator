//! Residual streams for a few rows. What a layer does between two matrix products is one launch here. Blocks have 256 lanes.
#![no_std]
#![feature(f16)]
#![allow(unsafe_op_in_unsafe_fn, clippy::too_many_arguments)]
use common::*;
use cuda_device::{dotprod::dp4a_s32, float::rsqrt_approx_f32, shared::SharedArray, thread, warp};
use packed::*;
mod common;
#[path = "../../src/quant/grids.rs"]
mod grids;
mod packed;

/// `scale * f(share * x)`, with SiLU or the sigmoid.
#[inline(always)]
fn activation(x: f32, only_sigmoid: u32, share: f32, scale: f32) -> f32 {
    let v = share * x;
    scale * sigmoid(v) * if only_sigmoid == 0 { v } else { 1. }
}

static mut SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;

/// Adds `activation(strengths[row][stream]) * update[row]` to the streams `[stream][row][value]`, unless `update` is null.
/// Then the norm of each into `out`, `[row][stream][value]`. One block for each stream of a row, of up to 4096 values.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_write_norm(
    x: *mut f32, strengths: *const f32, update: *const f32, gain: *const f32, out: *mut f32, rounded: *mut u8,
    width: u32, rows: u32, streams: u32, only_sigmoid: u32, share: f32, scale: f32, eps: f32,
) {
    let (block, lane, n) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize, width as usize);
    let (row, s) = (block / streams as usize, block % streams as usize);
    let (x, gain, update) = (x.add((s * rows as usize + row) * n), gain.add(s * n), update.add(row * n));
    let sums = (*(&raw mut SUMS)).as_mut_ptr();
    let writes = !update.is_null() && !strengths.is_null();
    let strength = if writes { activation(*strengths.add(block), only_sigmoid, share, scale) } else { 0. };
    let mut held = [0f32; 16];
    // Eight values at a time, so that a lane waits for memory once or twice.
    let (mut squares, mut j) = (0., 0);
    while 256 * j < n {
        let (mut v, mut u) = ([0f32; 8], [0f32; 8]);
        unrolled!(k < 8, { if 256 * (j + k) < n { v[k] = *x.add(256 * (j + k) + lane); } });
        if writes {
            unrolled!(k < 8, { if 256 * (j + k) < n { u[k] = *update.add(256 * (j + k) + lane); } });
            unrolled!(k < 8, {
                v[k] += strength * u[k];
                if 256 * (j + k) < n {
                    *x.add(256 * (j + k) + lane) = v[k];
                }
            });
        }
        unrolled!(k < 8, {
            squares += v[k] * v[k];
            *held.get_unchecked_mut(j + k) = v[k];
        });
        j += 8;
    }
    // All lanes of a warp write the same.
    *sums.add(lane / 32) = sum(squares);
    thread::sync_threads();
    let mut total = 0.;
    unrolled!(w < 8, { total += *sums.add(w); });
    let r = rsqrt_approx_f32(total / width as f32 + eps);
    let mut gains = [0f32; 16];
    unrolled!(j < 16, { if 256 * j < n { gains[j] = *gain.add(256 * j + lane); } });
    j = 0;
    while 256 * j < n {
        let i = 256 * j + lane;
        let y = *held.get_unchecked(j) * r * *gains.get_unchecked(j);
        *out.add(block * n + i) = y;
        round(y, block * n + i, (rows * streams) as usize * n, rounded);
        j += 1;
    }
}

static mut BAND: SharedArray<f32, 32> = SharedArray::UNINIT;

/// `gates = up * activation(low)`, then the mean over the streams of `sigmoid(gates) * x`, both `[row][stream][value]`. `up`
/// has rows of 256 packed weights, `stride` bytes each, and a row for every value of every stream. A block makes 32 values,
/// each warp four of them. The input of the product is in registers, eight values a lane.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_gated_read(
    x: *const f32, low: *const f32, up: *const u8, out: *mut f32, rounded: *mut u8,
    kind: u32, stride: u32, width: u32, rows: u32, streams: u32, only_sigmoid: u32, share: f32, scale: f32,
) {
    let (block, id, n, stride) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize, width as usize, stride as usize);
    let (lane, first, row) = (id % 32, block % (n / 32) * 32, block / (n / 32));
    let band = (*(&raw mut BAND)).as_mut_ptr();
    // As `round` does it, with a scale for four lanes.
    let mut v = [0f32; 8];
    let low = low.add(row * 256 + 8 * lane);
    unrolled!(h < 2, {
        let four = (*(low.add(4 * h) as *const Four)).0;
        unrolled!(i < 4, { v[4 * h + i] = activation(four[i], only_sigmoid, share, scale); });
    });
    let mut most = 0f32;
    unrolled!(i < 8, {
        let a = if v[i] < 0. { -v[i] } else { v[i] };
        most = if a > most { a } else { most };
    });
    unrolled!(h < 2, {
        let other = warp::shuffle_f32_sync(u32::MAX, most, lane as u32 ^ (1 << h));
        most = if other > most { other } else { most };
    });
    let (to, unit) = (if most > 0. { 127. / most } else { 0. }, most * (1. / 127.));
    let mut c = [0u32; 2];
    unrolled!(i < 8, { c[i / 4] |= (((v[i] * to + 128.5) as u32 - 128) & 255) << (8 * (i % 4)); });
    let ones = dp4a_s32(0x01010101, c[1], dp4a_s32(0x01010101, c[0], 0)) as f32;

    let first_of_warp = first + 4 * (id / 32);
    let mut total = [0f32; 4];
    macro_rules! kinds {
        ($($k:literal)*) => {
            match kind {
                $($k => {
                    let mut s = 0;
                    while s < streams as usize {
                        let mut w = [Bytes { codes: [0; 2], scale: 0., min: 0. }; 4];
                        let (weights, x) = (up.add((s * n + first_of_warp) * stride), x.add((row * streams as usize + s) * n + first_of_warp));
                        let x = (*(x as *const Four)).0;
                        unrolled!(d < 4, { w[d] = <Type<$k> as Coded>::bytes(weights.add(d * stride), 0, lane, <Type<$k> as Coded>::table()); });
                        unrolled!(d < 4, {
                            let mut part = w[d].scale * dp4a_s32(w[d].codes[1], c[1], dp4a_s32(w[d].codes[0], c[0], 0)) as f32;
                            if <Type<$k> as Coded>::MIN {
                                part -= w[d].min * ones;
                            }
                            total[d] += sigmoid(sum(unit * part)) * x[d];
                        });
                        s += 1;
                    }
                })*
                _ => {}
            }
        };
    }
    kinds!(12 13 23 108 114);
    let mean = 1. / streams as f32;
    // All lanes of a warp write the same.
    unrolled!(d < 4, { *band.add(4 * (id / 32) + d) = total[d] * mean; });
    thread::sync_threads();
    if id < 32 {
        let (y, at) = (*band.add(lane), row * n + first + lane);
        *out.add(at) = y;
        round(y, at, rows as usize * n, rounded);
    }
}

static mut TOTALS: SharedArray<f32, { 8 * 18 }> = SharedArray::UNINIT;

/// Streams that choose how they are read and written. Adds `strengths[row][stream] * update[row]` to the streams
/// `[stream][row][value]`, unless `update` is null. Then the factors: the sigmoid of each row of `matrix` times all streams, which
/// are normed together, times a scale, plus a value of `base`, for every stream and `kinds` times. Those of the first kind sum
/// the streams up, and the norm of that with `gain` goes to `out`. The others, times `magnitude`, go to `factors`. All get
/// `floor` added. One block a row, for four streams of up to 4096 values.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_mixed_read(
    x: *mut f32, strengths: *const f32, update: *const f32, matrix: *const f32, scales: *const f32, base: *const f32,
    gain: *const f32, out: *mut f32, factors: *mut f32, rounded: *mut u8, width: u32, rows: u32, kinds: u32, eps: f32, floor: f32,
    magnitude: f32,
) {
    let (row, id, n) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize, width as usize);
    let (rows, kinds, steps) = (rows as usize, kinds as usize, n / 256);
    let writes = !update.is_null() && !strengths.is_null();
    let totals = (*(&raw mut TOTALS)).as_mut_ptr();
    let mut held = [0f32; 64];
    let mut squares = 0.;
    let mut u = [0f32; 16];
    if writes {
        unrolled!(j < 16, { if j < steps { u[j] = *update.add(row * n + 256 * j + id); } });
    }
    unrolled!(s < 4, {
        let from = x.add((s * rows + row) * n + id);
        unrolled!(j < 16, { if j < steps { held[16 * s + j] = *from.add(256 * j); } });
        if writes {
            let g = *strengths.add(4 * row + s);
            unrolled!(j < 16, {
                if j < steps {
                    held[16 * s + j] += g * u[j];
                    *from.add(256 * j) = held[16 * s + j];
                }
            });
        }
    });
    unrolled!(i < 64, { squares += held[i] * held[i]; });
    // All lanes of a warp write the same.
    *totals.add(8 * 16 + id / 32) = sum(squares);
    let mut f = 0;
    while f < 4 * kinds {
        let from = matrix.add(f * 4 * n + id);
        let mut dot = 0.;
        unrolled!(s < 4, {
            let mut w = [0f32; 16];
            unrolled!(j < 16, { if j < steps { w[j] = *from.add(s * n + 256 * j); } });
            unrolled!(j < 16, { dot += w[j] * held[16 * s + j]; });
        });
        *totals.add(8 * f + id / 32) = sum(dot);
        f += 1;
    }
    thread::sync_threads();
    let mut all = 0.;
    unrolled!(w < 8, { all += *totals.add(8 * 16 + w); });
    let shrink = rsqrt_approx_f32(all / (4 * width) as f32 + eps);
    let factor = |f: usize| {
        let mut dot = 0.;
        unrolled!(w < 8, { dot += *totals.add(8 * f + w); });
        sigmoid(dot * shrink * *scales.add(f / 4) + *base.add(f))
    };
    let mut y = [0f32; 16];
    unrolled!(s < 4, {
        let g = factor(s) + floor;
        unrolled!(j < 16, { y[j] += g * held[16 * s + j]; });
    });
    if id >= 4 && id < 4 * kinds {
        *factors.add(row * 4 * (kinds - 1) + id - 4) = magnitude * factor(id) + floor;
    }
    squares = 0.;
    unrolled!(j < 16, { squares += y[j] * y[j]; });
    let squares = sum(squares);
    thread::sync_threads();
    *totals.add(8 * 17 + id / 32) = squares;
    thread::sync_threads();
    let mut all = 0.;
    unrolled!(w < 8, { all += *totals.add(8 * 17 + w); });
    let shrink = rsqrt_approx_f32(all / width as f32 + eps);
    let mut j = 0;
    while j < steps {
        let (i, at) = (256 * j + id, row * n + 256 * j + id);
        let v = *y.get_unchecked(j) * shrink * *gain.add(i);
        *out.add(at) = v;
        round(v, at, rows * n, rounded);
        j += 1;
    }
}
