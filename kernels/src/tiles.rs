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
#[cfg(pascal)]
use crate::common::device::{dotprod::dp4a_s32, subgroup};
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
static mut TABLE: SharedArray<Four, 256, 16> = SharedArray::UNINIT;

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

/// Same as `tile`, for tabled IQ `Coded` formats: loads the lookup table into shared memory
/// once per block and decodes 8 contiguous `i8` codes per thread via `Coded::bytes`, avoiding
/// repeated global-memory table lookups on every k-step.
#[cfg(not(pascal))]
#[inline(always)]
unsafe fn tile_coded<T: Coded, const M: usize, const A: usize, const B: usize, const X: usize>(
    w: *const u8, x: *const u16, on: impl Fn(usize) -> usize, y: *mut f32, [cols, height, stride, count, first]: [usize; 5],
) {
    let id = local_id() as usize;
    let (warp, lane) = (id / 32, id % 32);
    let (g, l) = (lane / 4, lane % 4);
    let (across, down) = (ROWS / (8 * B), M / (16 * A));
    let (top, left) = (warp / across % down * 16 * A, warp % across * 8 * B);
    let inputs = (*(&raw mut INPUTS)).as_mut_ptr();
    let weights = (*(&raw mut WEIGHTS)).as_mut_ptr();

    let table_ptr = (*(&raw mut TABLE)).as_mut_ptr();
    if T::TABLE > 0 {
        let from = T::table() as *const Four;
        let mut own = id;
        while 16 * own < T::TABLE {
            *table_ptr.add(own) = *from.add(own);
            own += 256;
        }
        barrier();
    }
    let table = table_ptr as *const u8;

    let mut from = [0u32; X];
    unrolled!(q < X, { from[q] = (on(((id + 256 * q) / 8).min(count - 1)) * cols) as u32; });
    let row = w.add((first + id / 4).min(height - 1) * stride);
    let read_x = |step: usize| {
        let mut v = [0u64; X];
        let at = step * STEP + id % 8 * 4;
        unrolled!(q < X, { v[q] = *(x.add(from[q] as usize + at) as *const u64); });
        v
    };
    let read_w = |step: usize| {
        let b = T::bytes(row, step / 8, step % 8 * 4 + id % 4, table);
        let mut v = [0f32; 8];
        each!(I < 8, {
            let c = (b.codes[I / 4] >> (8 * (I % 4))) as u8 as i8 as f32;
            v[I] = if T::MIN { b.scale * c - b.min } else { b.scale * c };
        });
        [four([v[0], v[1], v[2], v[3]]), four([v[4], v[5], v[6], v[7]])]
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
        step += 1;
        if step < steps {
            (a, b) = (read_x(step), read_w(step));
        }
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

/// Quantize `X` groups of 4 input floats (8 consecutive lanes per token) into shared `x_codes`/`x_scales`/`x_sums`.
#[cfg(pascal)]
#[inline(never)]
unsafe fn quantize_x<const X: usize>(
    a: [[f32; 4]; X], x_codes: *mut u32, x_scales: *mut f32, x_sums: *mut f32, id: usize, with_min: bool,
) {
    let lane = (id % 32) as u32;
    let k4 = id % 8;
    unrolled!(q < X, {
        let tok = id / 8 + 32 * q;
        let v = a[q];
        let abs = |f: f32| if f < 0. { -f } else { f };
        let max = |p: f32, r: f32| if p > r { p } else { r };
        let mut most = max(max(abs(v[0]), abs(v[1])), max(abs(v[2]), abs(v[3])));
        most = max(most, subgroup::shuffle(most, lane ^ 4));
        most = max(most, subgroup::shuffle(most, lane ^ 2));
        most = max(most, subgroup::shuffle(most, lane ^ 1));
        let up = if most > 0. { 127. / most } else { 0. };
        let mut packed = 0u32;
        unrolled!(j < 4, {
            let byte = ((v[j] * up + 128.5) as u32 as u8).wrapping_sub(128);
            packed |= (byte as u32) << (8 * j);
        });
        *x_codes.add(k4 * X_PITCH + tok) = packed;
        if k4 == 0 {
            *x_scales.add(tok) = most * (1. / 127.);
        }
        if with_min {
            let mut s = dp4a_s32(0x0101_0101, packed, 0) as f32;
            s += subgroup::shuffle(s, lane ^ 2);
            s += subgroup::shuffle(s, lane ^ 1);
            if k4 % 4 == 0 {
                *x_sums.add((k4 / 4) * X_PITCH + tok) = s * (most * (1. / 127.));
            }
        }
    });
}

/// On Pascal (sm_61), quantized `Coded` formats use native INT8 `dp4a_s32` (4x FP32 throughput)
/// with on-the-fly per-32-column input quantization and shared-memory lookup tables for IQ grids.
#[cfg(pascal)]
#[inline(always)]
unsafe fn tile_pascal_coded<T: Coded, const M: usize, const X: usize, const TE: usize>(
    w: *const u8, x: *const f32, on: impl Fn(usize) -> usize, y: *mut f32, [cols, height, stride, count, first]: [usize; 5],
) {
    let id = local_id() as usize;
    let (t0, r0) = (id / 16, id % 16);

    // Load IQ lookup table into shared memory once per block when the format uses one.
    let table_ptr = (*(&raw mut TABLE)).as_mut_ptr();
    if T::TABLE > 0 {
        let from = T::table() as *const Four;
        let mut own = id;
        while 16 * own < T::TABLE {
            *table_ptr.add(own) = *from.add(own);
            own += 256;
        }
        barrier();
    }
    let table = table_ptr as *const u8;

    // Reuse the FP32 shared tile buffers: 8 k-groups of 4 i8 bytes + 2 half-step scales/mins/sums.
    let w_base = (*(&raw mut WEIGHTS_F32)).as_mut_ptr();
    let w_codes = w_base as *mut u32;
    let w_scales = w_base.add(8 * W_PITCH);
    let w_mins = w_base.add(10 * W_PITCH);

    let x_base = (*(&raw mut INPUTS_F32)).as_mut_ptr();
    let x_codes = x_base as *mut u32;
    let x_scales = x_base.add(8 * X_PITCH);
    let x_sums = x_base.add(9 * X_PITCH);

    let mut from = [0u32; X];
    unrolled!(q < X, { from[q] = (on(((id + 256 * q) / 8).min(count - 1)) * cols) as u32; });
    let row = w.add((first + id / 4).min(height - 1) * stride);
    let (w_row, g, k4) = (id / 4, id % 4, id % 8);

    let read_x = |step: usize| {
        let mut v = [[0f32; 4]; X];
        let at = step * STEP + k4 * 4;
        unrolled!(q < X, { v[q] = (*(x.add(from[q] as usize + at) as *const Four)).0; });
        v
    };
    let read_w = |step: usize| T::bytes(row, step / 8, step % 8 * 4 + g, table);

    let mut acc = [[0f32; 4]; TE];
    let steps = cols / STEP;
    let (mut a, mut b) = (read_x(0), read_w(0));
    let mut step = 0;
    while step < steps {
        quantize_x::<X>(a, x_codes, x_scales, x_sums, id, T::MIN);
        *w_codes.add((2 * g) * W_PITCH + w_row) = b.codes[0];
        *w_codes.add((2 * g + 1) * W_PITCH + w_row) = b.codes[1];
        if g % 2 == 0 {
            *w_scales.add((g / 2) * W_PITCH + w_row) = b.scale;
            if T::MIN {
                *w_mins.add((g / 2) * W_PITCH + w_row) = b.min;
            }
        }
        barrier();
        step += 1;
        if step < steps {
            (a, b) = (read_x(step), read_w(step));
        }
        let mut half = 0;
        while half < 2 {
            let mut isum = [[0i32; 4]; TE];
            let mut k = 0;
            while k < 4 {
                let kk = half * 4 + k;
                let mut wv = [0u32; 4];
                unrolled!(ri < 4, { wv[ri] = *w_codes.add(kk * W_PITCH + r0 + 16 * ri); });
                unrolled!(ti < TE, {
                    let xv = *x_codes.add(kk * X_PITCH + t0 + 16 * ti);
                    unrolled!(ri < 4, { isum[ti][ri] = dp4a_s32(wv[ri], xv, isum[ti][ri]); });
                });
                k += 1;
            }
            let mut ws = [0f32; 4];
            unrolled!(ri < 4, { ws[ri] = *w_scales.add(half * W_PITCH + r0 + 16 * ri); });
            let mut wm = [0f32; 4];
            if T::MIN {
                unrolled!(ri < 4, { wm[ri] = *w_mins.add(half * W_PITCH + r0 + 16 * ri); });
            }
            unrolled!(ti < TE, {
                let xs = *x_scales.add(t0 + 16 * ti);
                let xsum = if T::MIN { *x_sums.add(half * X_PITCH + t0 + 16 * ti) } else { 0. };
                unrolled!(ri < 4, {
                    acc[ti][ri] += (isum[ti][ri] as f32 * ws[ri]) * xs;
                    if T::MIN {
                        acc[ti][ri] -= wm[ri] * xsum;
                    }
                });
            });
            half += 1;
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
    {
        macro_rules! run {
            ($($plain:literal)*; $($tabled:literal)*) => {
                match kind {
                    $($plain => tile::<Type<$plain>, M, A, B, X>(w, x, on, y, shape),)*
                    $($tabled => tile_coded::<Type<$tabled>, M, A, B, X>(w, x, on, y, shape),)*
                    _ => {}
                }
            };
        }
        run!(0 1 2 3 6 7 8 10 11 12 13 14 30 39 41 42 108 114 130 131 132 133 134; 16 17 18 19 21 22 23 29)
    }
    #[cfg(pascal)]
    {
        macro_rules! run {
            ($($plain:literal)*; $($coded:literal)*) => {
                match kind {
                    $($plain => tile_pascal::<Type<$plain>, M, X, TE>(w, x as *const f32, on, y, shape),)*
                    $($coded => tile_pascal_coded::<Type<$coded>, M, X, TE>(w, x as *const f32, on, y, shape),)*
                    _ => {}
                }
            };
        }
        run!(0 1 29 30 131 132 133 134; 2 3 6 7 8 10 11 12 13 14 16 17 18 19 21 22 23 39 41 42 108 114 130)
    }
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
