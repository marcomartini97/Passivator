//! Matrices of FP4 and FP8 times many rows, with bytes on both sides of the tensor cores.
//!
//! As in `panels.rs`, both sides are first written out in panels of 16 rows, here 32 columns at a time with a byte for each
//! value. Every row has a scale for each 32 columns, or two in types that have one for 16.
//!
//! FP4 weights are whole numbers up to 12 once doubled, so they go through the products of signed bytes, and the input is
//! rounded to signed bytes, as for a few rows. FP8 weights take the input as E4M3 too.
//!
//! The file is compiled three times: without options for every card; with `deep` for products of 16 rows, from compute
//! capability 8.0 on; and with `fp8` too for those of E4M3, from 8.9 on. Without `fp8` half floats stand in for these, with the
//! same results, so that tests can run them on any card.
#![no_std]
#![feature(f16, core_float_math)]
#![allow(unsafe_op_in_unsafe_fn, clippy::too_many_arguments)]
use common::*;
use core::f32::math::mul_add;
use crate::common::device::{local_id, group_id, subgroup, wmma};
use tile::*;
mod common;
mod tile;

/// Columns of a step.
const WIDE: usize = 32;
/// What the bytes are, and the scales of 32 weights: E4M3 and a float, whole numbers and a float, or whole numbers and two
/// half floats. As in `src/gpu/ops.rs`.
const FP8: u32 = 0;
const WHOLE: u32 = 1;
const HALVES: u32 = 2;
/// As in `src/gpu/ops.rs`.
const DOWN: usize = 4;
const ACROSS: usize = 2;

/// Where column `col` of row `row` is among the bytes of a step. `between`: whether the two rows that a lane has of a panel
/// alternate, as the products take the input, or follow each other, as they take the matrix.
#[inline(always)]
fn byte(row: usize, col: usize, between: bool) -> usize {
    let (lower, late) = (row % HIGH / 8, col / 16);
    let word = if between { 2 * late + lower } else { 2 * lower + late };
    (row % 8 * 4 + col % 16 / 4) * 16 + word * 4 + col % 4
}
/// The nearest E4M3 code of a number up to 448.
#[inline(always)]
fn e4m3(v: f32) -> u8 {
    let (bits, size) = (v.to_bits(), if v < 0. { -v } else { v });
    let code = if size < 1. / 64. {
        // Below the smallest exponent the steps stay the same.
        (size * 512. + 0.5) as u32
    } else {
        // Three bits stay, and those that are halfway go to the even one.
        let b = size.to_bits();
        ((b + (1 << 19) - 1 + (b >> 20 & 1)) >> 20) - (120 << 3)
    };
    ((bits >> 31 << 7) | code) as u8
}

/// The `rows` rows of `x` in panels, with zeros up to `all` rows, then a scale for each 32 columns. A warp has those.
// SAFETY: ops::small checks `rows * cols` floats of `x` and room for `all * cols` bytes and `all * cols / 32` floats in `out`.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_small_rows(x: *const f32, out: *mut u8, cols: u32, rows: u32, all: u32, kind: u32) {
    let (id, steps, all) = (local_id() as usize, cols as usize / WIDE, all as usize);
    let (at, lane) = (group_id() as usize * 8 + id / 32, id % 32);
    let (row, step) = (at / steps, at % steps);
    if row >= all {
        return;
    }
    let v = if row < rows as usize { *x.add(row * cols as usize + step * WIDE + lane) } else { 0. };
    let mut most = if v < 0. { -v } else { v };
    unrolled!(i < 5, {
        let other = subgroup::shuffle(most, lane as u32 ^ (1 << i));
        most = if other > most { other } else { most };
    });
    let top = if kind == FP8 { 448. } else { 127. };
    let v = if most > 0. { v * (top / most) } else { 0. };
    // To the nearest, by an offset that keeps the number positive.
    let code = if kind == FP8 { e4m3(v) } else { ((v + 128.5) as u32 as u8).wrapping_sub(128) };
    let panel = row / HIGH * steps + step;
    *out.add(panel * 512 + byte(row, lane, true)) = code;
    if lane == 0 {
        *(out.add(all * steps * WIDE) as *mut f32).add((panel * 8 + row % 8) * 2 + row % HIGH / 8) = most * (1. / top);
    }
}

/// `rows` rows of a matrix of type 39, 131 or 133 in panels, with zeros up to `all` rows, then the scales.
// SAFETY: ops::small checks `rows * stride` bytes of `w` and room for `all * cols` bytes and `all * cols / 32` words in `out`.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_small_weights(w: *const u8, out: *mut u8, cols: u32, rows: u32, all: u32, stride: u32, kind: u32) {
    let (id, steps, all) = (local_id() as usize, cols as usize / WIDE, all as usize);
    // A warp has 128 columns of a row, and a lane four of them.
    let (at, lane, parts) = (group_id() as usize * 8 + id / 32, id % 32, steps.div_ceil(4));
    let (row, step, word) = (at / parts, at % parts * 4 + lane / 8, lane % 8);
    if row >= all || step >= steps {
        return;
    }
    let from = w.add(row.min(rows as usize - 1) * stride as usize);
    let (codes, scale) = match kind {
        131 => {
            let p = from.add(step * 36);
            (*(p.add(4 + 4 * word) as *const u32), *(p as *const u32))
        }
        133 => {
            let p = from.add(step * 20);
            (levels(*(p.add(4 + 2 * word) as *const u16) as u32), *(p as *const u32))
        }
        _ => {
            // The first half of a byte is for the first sixteen columns. The byte before them is the exponent of a float, and the
            // codes stand for half of their numbers.
            let (p, shift) = (from.add(step * 17), word / 4 * 4);
            let mut c = 0;
            unrolled!(i < 4, { c |= ((*p.add(1 + word % 4 * 4 + i) >> shift & 15) as u32) << (4 * i); });
            (levels(c), (f32::from_bits((*p as u32) << 23) * 0.5).to_bits())
        }
    };
    let there = row < rows as usize;
    *(out.add((row / HIGH * steps + step) * 512 + byte(row, 4 * word, false)) as *mut u32) = if there { codes } else { 0 };
    if word == 0 {
        *(out.add(all * steps * WIDE) as *mut u32).add((row / 8 * steps + step) * 8 + row % 8) = if there { scale } else { 0 };
    }
}
/// Twice the values of four E2M1 codes, in bytes.
#[inline(always)]
fn levels(c: u32) -> u32 {
    let mut v = 0;
    unrolled!(i < 4, { v |= (level((c >> (4 * i)) as u8) as u32) << (8 * i); });
    v
}
/// Twice the value of an E2M1 code: 0, 1, 2, 3, 4, 6, 8 or 12, and the sign.
#[inline(always)]
fn level(c: u8) -> u8 {
    let v = ((0xc8643210u32 >> (4 * (c & 7))) & 15) as u8;
    if c & 8 == 0 { v } else { v.wrapping_neg() }
}

/// `c + a * b` for 16 rows, 16 columns and 8 outputs of signed bytes.
#[inline(always)]
unsafe fn whole(c: [i32; 4], a: [u32; 2], b: u32) -> [i32; 4] {
    #[cfg(deep)]
    return wmma::mma_m16n8k16_s32_s8(c, a, b);
    #[cfg(not(deep))]
    {
        let (upper, lower) = (crate::common::device::mma_s8([c[0], c[1]], a[0], b), crate::common::device::mma_s8([c[2], c[3]], a[1], b));
        [upper[0], upper[1], lower[0], lower[1]]
    }
}
/// `a * b` for 16 rows, 32 columns and 8 outputs of E4M3.
#[inline(always)]
unsafe fn small(a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    #[cfg(fp8)]
    return wmma::mma_m16n8k32_fp8_f32_e4m3_e4m3([0.; 4], a, b);
    #[cfg(not(fp8))]
    {
        // Two codes as half floats, whose exponents count from another point: a 256th of the values.
        let two = |c: u32, i: usize| {
            let c = c >> (16 * i);
            (c & 0x80) << 8 | (c & 0x7f) << 7 | (c & 0x8000) << 16 | (c & 0x7f00) << 15
        };
        let mut sums = [0f32; 4];
        unrolled!(k < 2, {
            unrolled!(i < 2, { sums = crate::common::device::mma_f16(sums, [two(a[2 * k], i), two(a[2 * k + 1], i)], two(b[k], i)); });
        });
        unrolled!(i < 4, { sums[i] *= 65536.; });
        sums
    }
}
/// Two floats, or four half floats, read at once.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct Both([u32; 2]);

/// The products of tile `top`, `left` over some steps. `x` has `tall` rows and `w` has `high`.
#[inline(always)]
unsafe fn tile<const KIND: u32>(w: *const u8, x: *const u8, [steps, tall, high]: [usize; 3], [mut step, end]: [usize; 2], [top, left]: [usize; 2], lane: usize) -> Sums {
    // Sums of whole numbers start at 1.5 * 2^23, whose bits as a float count up by one as they do.
    const START: [i32; 4] = [0x4b400000; 4];
    const LESS: f32 = -12582912.;
    let (g, t) = (lane / 4, lane % 4);
    let (x_scales, w_scales) = (x.add(tall * steps * WIDE) as *const Both, w.add(high * steps * WIDE) as *const Both);
    let mut acc = [[[0f32; 4]; B]; A];
    let rows = |step: usize| {
        let mut p = [(Words([0; 4]), Both([0; 2])); A];
        unrolled!(i < A, {
            let at = (top / HIGH + i) * steps + step;
            p[i] = (*(x as *const Words).add(at * 32 + lane), *x_scales.add(at * 8 + g));
        });
        p
    };
    let codes = |j: usize, step: usize| *(w as *const Words).add(((left / HIGH + j) * steps + step) * 32 + lane);
    let scales = |j: usize, step: usize| *w_scales.add(((left / 8 + j) * steps + step) * 4 + t);
    let (mut q, mut across) = ([Words([0; 4]); B / 2], [Both([0; 2]); B]);
    unrolled!(j < B / 2, { q[j] = codes(j, step); });
    unrolled!(j < B, { across[j] = scales(j, step); });
    let mut next = rows(step);
    while step < end {
        let p = next;
        step += 1;
        // The next step is on its way while this one multiplies. After the last it is read again, which is faster than a branch.
        let on = if step < end { step } else { step - 1 };
        next = rows(on);
        unrolled!(j < B, {
            let (b, by) = ([q[j / 2].0[2 * (j % 2)], q[j / 2].0[2 * (j % 2) + 1]], across[j].0);
            // One or two scales for each of the two outputs of a lane.
            let mut size = [[0f32; 2]; 2];
            unrolled!(k < 2, {
                #[cfg(pascal)]
                {
                    size[k] = if KIND == HALVES {
                        [crate::common::device::f16_to_f32(by[k] & 0xffff), crate::common::device::f16_to_f32(by[k] >> 16)]
                    } else {
                        [f32::from_bits(by[k]), 0.]
                    };
                }
                #[cfg(not(pascal))]
                {
                    size[k] = if KIND == HALVES { [crate::common::device::f16_to_f32(by[k] & 0xffff), crate::common::device::f16_to_f32(by[k] >> 16)] } else { [f32::from_bits(by[k]), 0.] };
                }
            });
            across[j] = scales(j, on);
            if j % 2 == 1 {
                q[j / 2] = codes(j / 2, on);
            }
            unrolled!(i < A, {
                let (a, down) = (p[i].0.0, p[i].1.0);
                let mut sums = [0f32; 4];
                if KIND == FP8 {
                    let v = small(a, b);
                    unrolled!(k < 4, { sums[k] = v[k] * size[k % 2][0]; });
                } else if KIND == WHOLE {
                    let v = whole(whole(START, [a[0], a[1]], b[0]), [a[2], a[3]], b[1]);
                    // What the start adds goes with the scale, a power of two, in one step without rounding.
                    unrolled!(k < 4, { sums[k] = mul_add(f32::from_bits(v[k] as u32), size[k % 2][0], LESS * size[k % 2][0]); });
                } else {
                    let (u, v) = (whole(START, [a[0], a[1]], b[0]), whole(START, [a[2], a[3]], b[1]));
                    // Here it rounds by up to half of the larger scale, a twentieth of what rounding the input does.
                    unrolled!(k < 4, {
                        let one = mul_add(f32::from_bits(u[k] as u32), size[k % 2][0], LESS * (size[k % 2][0] + size[k % 2][1]));
                        sums[k] = mul_add(f32::from_bits(v[k] as u32), size[k % 2][1], one);
                    });
                }
                unrolled!(k < 4, { acc[i][j][k] = mul_add(sums[k], f32::from_bits(down[k / 2]), acc[i][j][k]); });
            });
        });
    }
    acc
}
/// `y[t][r]` for the `rows` rows of `x` and the `height` rows of `w`, both in panels with zeros up to whole tiles. `y` has
/// `pitch` values a row. With `split`, the four warps of a block share a tile. Otherwise each of its eight has its own: `ACROSS`
/// tiles of the matrix by `DOWN` of the input, so that most of what a warp reads is in the core already.
// SAFETY: ops::small makes `x` and `w` with the kernels above and checks `rows * pitch` floats of `y` from the first row of `w` on.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_small_product(
    w: *const u8, x: *const u8, y: *mut f32, cols: u32, height: u32, rows: u32, pitch: u32, tall: u32, kind: u32, split: u32,
) {
    let (id, block, steps) = (local_id() as usize, group_id() as usize, cols as usize / WIDE);
    let (warp, lane) = (id / 32, id % 32);
    let (at, warps) = if split != 0 {
        (corner(block as u32, rows), SPLIT)
    } else {
        let long = (rows as usize).div_ceil(64 * DOWN);
        ([(block % long * DOWN + warp % DOWN) * 64, (block / long * ACROSS + warp / DOWN) * 64], 1)
    };
    if at[0] >= rows as usize || at[1] >= height as usize {
        return;
    }
    let sizes = [steps, tall as usize, (height as usize).next_multiple_of(64)];
    let range = if split != 0 { [steps * warp / warps, steps * (warp + 1) / warps] } else { [0, steps] };
    let sums = match kind {
        FP8 => tile::<FP8>(w, x, sizes, range, at, lane),
        WHOLE => tile::<WHOLE>(w, x, sizes, range, at, lane),
        _ => tile::<HALVES>(w, x, sizes, range, at, lane),
    };
    if split == 0 {
        unrolled!(i < A, { put(&sums[i], i, y, at, [height, rows, pitch], lane); });
    } else {
        together(sums, y, at, [height, rows, pitch], warp, lane);
    }
}
