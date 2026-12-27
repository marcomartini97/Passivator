//! What an image encoder needs beside matrix products: attention where every patch sees every other one, and activations.
//!
//! The attention keeps no scores in memory. A product of 16 queries with eight keys leaves the scores with the lanes in just
//! the order that the next product, with the eight values, reads them in.
#![no_std]
#![feature(f16)]
#![allow(unsafe_op_in_unsafe_fn, clippy::too_many_arguments)]
use common::*;
use cuda_device::{float::*, thread, warp, wmma::mma_m16n8k8_f32_f16};
mod common;

/// Two half floats.
#[inline(always)]
fn two(a: f32, b: f32) -> u32 {
    let bits = |v: f32| (v as f16).to_bits() as u32;
    bits(a) | bits(b) << 16
}

/// The heads of `qkv`, `[patch][q, k, v][head][value]`, as half floats in the order that `attend` reads them: `[head][eight
/// patches][eight values][lane]`. Queries and keys are turned by the place of their patch. Zeros fill what is longer than a
/// head (`groups` times eight) or than the patches (`panels` times eight). A block does eight patches of a head.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_image_heads(
    qkv: *const f32,
    turns: *const f32,
    q: *mut u32,
    k: *mut u32,
    v: *mut u32,
    heads: u32,
    size: u32,
    patches: u32,
    panels: u32,
    groups: u32,
    near: u32,
) {
    let (block, lane) = (thread::blockIdx_x(), thread::threadIdx_x() as usize);
    let (head, panel) = ((block / panels) as usize, (block % panels) as usize);
    let (size, width, half) = (size as usize, (heads * size) as usize, size as usize / 2);
    let (g, l) = (lane / 4, lane % 4);
    let scale = rsqrt_approx_f32(size as f32);
    let of = |t: usize, part: usize, i: usize| *qkv.add((t * 3 + part) * width + head * size + i);
    // Values `i` and `i + 1` of a query (`part` 0) or key.
    let turned = |t: usize, part: usize, i: usize| {
        if t >= patches as usize || i >= size {
            return (0., 0.);
        }
        let turn = |pair: usize| (*turns.add(t * size + 2 * pair), *turns.add(t * size + 2 * pair + 1));
        if near != 0 {
            let (a, b, (cos, sin)) = (of(t, part, i), of(t, part, i + 1), turn(i / 2));
            (cos * a - sin * b, sin * a + cos * b)
        } else {
            let one = |i: usize| {
                if i < half {
                    let (cos, sin) = turn(i);
                    cos * of(t, part, i) - sin * of(t, part, i + half)
                } else {
                    let (cos, sin) = turn(i - half);
                    sin * of(t, part, i - half) + cos * of(t, part, i)
                }
            };
            (one(i), one(i + 1))
        }
    };
    let value = |t: usize, i: usize| if t < patches as usize && i < size { of(t, 2, i) } else { 0. };
    let mut s = 0;
    while s < groups as usize {
        let at = (block as usize * groups as usize + s) * 32 + lane;
        let (t, i) = (panel * 8 + g, s * 8 + 2 * l);
        let (a, b) = turned(t, 0, i);
        *q.add(at) = two(a * scale, b * scale);
        let (a, b) = turned(t, 1, i);
        *k.add(at) = two(a, b);
        *v.add(at) = two(value(panel * 8 + 2 * l, s * 8 + g), value(panel * 8 + 2 * l + 1, s * 8 + g));
        s += 1;
    }
}

/// `x[lane]` of the other lanes that hold the same two rows, put together by `join`.
#[inline(always)]
fn along(x: f32, lane: u32, join: impl Fn(f32, f32) -> f32) -> f32 {
    let x = join(x, warp::shuffle_f32_sync(u32::MAX, x, lane ^ 1));
    join(x, warp::shuffle_f32_sync(u32::MAX, x, lane ^ 2))
}
/// Each warp takes 16 queries past all keys, 64 at a time. The softmax goes along: when a higher score comes, all sums so far
/// shrink by as much.
#[inline(always)]
unsafe fn attend<const G: usize>(q: *const u32, k: *const u32, v: *const u32, out: *mut f32, heads: u32, size: u32, patches: u32, panels: u32) {
    let (id, block) = (thread::threadIdx_x(), thread::blockIdx_x());
    let (lane, per) = (id % 32, panels.div_ceil(16));
    let (head, first) = ((block / per) as usize, ((block % per) * 128 + id / 32 * 16) as usize);
    let (n, size) = (patches as usize, size as usize);
    if first >= n {
        return;
    }
    let (g, l) = (lane as usize / 4, lane as usize % 4);
    let start = head * panels as usize * G * 32 + lane as usize;
    let (k, v) = (k.add(start), v.add(start));
    let mut query = [[0u32; 2]; G];
    unrolled!(s < G, { unrolled!(h < 2, { query[s][h] = *q.add(start + ((first / 8 + h) * G + s) * 32); }); });
    let mut acc = [[0f32; 4]; G];
    let (mut peak, mut total) = ([f32::NEG_INFINITY; 2], [0f32; 2]);
    let mut t = 0;
    while t < panels as usize {
        let mut s = [[0f32; 4]; 8];
        unrolled!(i < G, {
            let mut key = [0u32; 8];
            unrolled!(j < 8, { key[j] = *k.add(((t + j) * G + i) * 32); });
            unrolled!(j < 8, { s[j] = mma_m16n8k8_f32_f16(s[j], query[i], key[j]); });
        });
        if (t + 8) * 8 > n {
            unrolled!(j < 8, { unrolled!(c < 4, { if (t + j) * 8 + 2 * l + c % 2 >= n { s[j][c] = f32::NEG_INFINITY; } }); });
        }
        unrolled!(r < 2, {
            let mut most = peak[r];
            unrolled!(j < 8, { unrolled!(c < 2, { let x = s[j][2 * r + c]; most = if x > most { x } else { most }; }); });
            most = along(most, lane, |a, b| if a > b { a } else { b });
            let less = exp(peak[r] - most);
            peak[r] = most;
            total[r] *= less;
            unrolled!(i < G, { unrolled!(c < 2, { acc[i][2 * r + c] *= less; }); });
            unrolled!(j < 8, { unrolled!(c < 2, { let x = exp(s[j][2 * r + c] - most); s[j][2 * r + c] = x; total[r] += x; }); });
        });
        let mut part = [[0u32; 2]; 8];
        unrolled!(j < 8, { unrolled!(r < 2, { part[j][r] = two(s[j][2 * r], s[j][2 * r + 1]); }); });
        unrolled!(i < G, {
            let mut value = [0u32; 8];
            unrolled!(j < 8, { value[j] = *v.add(((t + j) * G + i) * 32); });
            unrolled!(j < 4, { acc[i] = mma_two(acc[i], [part[2 * j], part[2 * j + 1]], [value[2 * j], value[2 * j + 1]]); });
        });
        t += 8;
    }
    unrolled!(r < 2, {
        let share = 1. / along(total[r], lane, |a, b| a + b);
        let row = first + 8 * r + g;
        unrolled!(i < G, { unrolled!(c < 2, {
            let at = 8 * i + 2 * l + c;
            if row < n && at < size {
                *out.add((row * heads as usize + head) * size + at) = acc[i][2 * r + c] * share;
            }
        }); });
    });
}
/// Heads of up to 72 values.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_image_attend(
    q: *const u32, k: *const u32, v: *const u32, out: *mut f32, heads: u32, size: u32, patches: u32, panels: u32,
) {
    attend::<9>(q, k, v, out, heads, size, patches, panels)
}
/// Heads of up to 128 values.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_image_attend_wide(
    q: *const u32, k: *const u32, v: *const u32, out: *mut f32, heads: u32, size: u32, patches: u32, panels: u32,
) {
    attend::<16>(q, k, v, out, heads, size, patches, panels)
}

/// The error function (Abramowitz and Stegun, 7.1.26), to 1.5e-7.
#[inline(always)]
fn erf(x: f32) -> f32 {
    let z = if x < 0. { -x } else { x };
    let t = 1. / (1. + 0.327_591_1 * z);
    let p = t * (0.254_829_6 + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    let y = 1. - p * exp(-z * z);
    if x < 0. { -y } else { y }
}

/// `how(x + bias) + base`, `wide` values a row, of which only the first `size` are not zero. `how`: 0 nothing, 1 GELU by way
/// of tanh, 2 GELU, 3 SiLU of the first half of `x` times the second one, times `scale`. A block does a row.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_image_unit(
    x: *const f32,
    bias: *const f32,
    base: *const f32,
    out: *mut f32,
    size: u32,
    wide: u32,
    how: u32,
    scale: f32,
) {
    let row = thread::blockIdx_x() as usize;
    let x = x.add(row * size as usize * if how == 3 { 2 } else { 1 });
    let mut i = thread::threadIdx_x() as usize;
    while i < wide as usize {
        let at = row * wide as usize + i;
        let mut y = 0.;
        if i < size as usize {
            y = *x.add(i);
            if !bias.is_null() {
                y += *bias.add(i);
            }
            if how == 1 {
                let z = 0.797_884_6 * (y + 0.044_715 * y * y * y);
                // 1 + tanh z, over two.
                y /= 1. + exp(-2. * z);
            } else if how == 2 {
                y *= 0.5 * (1. + erf(y * core::f32::consts::FRAC_1_SQRT_2));
            } else if how == 3 {
                y *= sigmoid(y) * *x.add(size as usize + i) * scale;
            }
        }
        if !base.is_null() {
            y += *base.add(at);
        }
        *out.add(at) = y;
        i += 32;
    }
}
