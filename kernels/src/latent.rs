//! Attention over latents: a token keeps one short row, which every head turns into its key and its value. The heads' matrices
//! go to the queries and to the results instead, so that nobody makes keys and values of old tokens again.
//! Also the keys of an index whose tokens are weighed by gates.
#![no_std]
#![feature(f16)]
#![allow(unsafe_op_in_unsafe_fn, clippy::too_many_arguments)]
use common::*;
use crate::common::device::{float::rsqrt_approx_f32, shared::SharedArray, local_id, group_id, barrier};
mod common;

/// The place of the scale and of the codes of block `b` in a row of Q8_0: 8 as in files, or else 108 (`EIGHT` in `src/gpu.rs`).
#[inline(always)]
unsafe fn eights(row: *const u8, b: usize, kind: u32) -> (*const u8, *const u8) {
    if kind == 8 {
        let p = row.add(34 * b);
        (p, p.add(2))
    } else {
        let p = row.add(b / 8 * 272);
        (p.add(2 * (b % 8)), p.add(16 + 32 * (b % 8)))
    }
}
/// Matrix `h` of a stack times vector `h` of each row: `x` is `[row][head][apart]`, of which `cols` values count, and `out`
/// `[row][head][height]`. A warp makes four values for up to eight tokens of the same head, reading each weight block once.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_head_products(
    w: *const u8, x: *const f32, out: *mut f32, kind: u32, stride: u32, cols: u32, apart: u32, height: u32, heads: u32, rows: u32,
) {
    let (id, each) = (local_id() as usize, height as usize / 4);
    let (lane, unit) = (id % 32, group_id() as usize * 8 + id / 32);
    let (tile, first) = (unit / each, unit % each * 4);
    let (heads_u, height_u, apart_u) = (heads as usize, height as usize, apart as usize);
    let (row0, head) = (tile / heads_u * 8, tile % heads_u);
    let count = (rows as usize - row0).min(8);
    let x_base = x.add((row0 * heads_u + head) * apart_u);
    let t_stride = heads_u * apart_u;
    let w = w.add((head * height_u + first) * stride as usize);
    let (group, quad, blocks) = (lane / 8, lane % 8, cols as usize / 32);
    let mut total = [[0f32; 4]; 8];
    let mut b = group;
    while b < blocks {
        let (mut w0, mut w1, mut w2, mut w3) = ([0f32; 4], [0f32; 4], [0f32; 4], [0f32; 4]);
        unrolled!(r < 4, {
            let (s, c) = eights(w.add(r * stride as usize), b, kind);
            let code = if kind == 8 {
                common::word(c.add(4 * quad))
            } else {
                *(c as *const u32).add(quad)
            };
            let scale = common::half(s);
            w0[r] = scale * (code as u8 as i8) as f32;
            w1[r] = scale * ((code >> 8) as u8 as i8) as f32;
            w2[r] = scale * ((code >> 16) as u8 as i8) as f32;
            w3[r] = scale * ((code >> 24) as u8 as i8) as f32;
        });
        let col = 32 * b + 4 * quad;
        unrolled!(t < 8, {
            if t < count {
                let v = x_base.add(t * t_stride + col);
                let [v0, v1, v2, v3] = if apart_u.is_multiple_of(4) {
                    (*(v as *const Four)).0
                } else {
                    [*v, *v.add(1), *v.add(2), *v.add(3)]
                };
                unrolled!(r < 4, {
                    total[t][r] += (v0 * w0[r] + v1 * w1[r]) + (v2 * w2[r] + v3 * w3[r]);
                });
            }
        });
        b += 4;
    }
    unrolled!(t < 8, {
        if t < count {
            let to = out.add(((row0 + t) * heads_u + head) * height_u + first);
            unrolled!(r < 4, {
                let s = sum(total[t][r]);
                if lane == r { *to.add(r) = s; }
            });
        }
    });
}
/// Value `i` of neighbouring pairs after their turn. `angles` has a cosine and a sine for each pair.
#[inline(always)]
unsafe fn turned(x: *const f32, i: usize, angles: *const f32) -> f32 {
    let p = i / 2 * 2;
    let (a, b, c, s) = (*x.add(p), *x.add(p + 1), *angles.add(p), *angles.add(p + 1));
    if i == p { a * c - b * s } else { a * s + b * c }
}
/// Vectors of `width` values, `each` a row of angles: the norm of the first `still` with `gain`, if there is one, and the turn of
/// the others.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_latent_rows(
    x: *const f32, gain: *const f32, angles: *const f32, out: *mut f32, width: u32, still: u32, each: u32, eps: f32,
) {
    let (block, lane) = (group_id() as usize, local_id() as usize);
    let (n, still) = (width as usize, still as usize);
    let (x, out) = (x.add(block * n), out.add(block * n));
    let angles = angles.add(block / each as usize * (n - still));
    let mut r = 1.;
    if !gain.is_null() {
        let (mut s, mut i) = (0., lane);
        while i < still {
            let v = *x.add(i);
            s += v * v;
            i += 32;
        }
        r = rsqrt_approx_f32(sum(s) / still as f32 + eps);
    }
    let mut i = lane;
    while i < n {
        *out.add(i) = if i >= still {
            turned(x.add(still), i - still, angles)
        } else if gain.is_null() {
            *x.add(i)
        } else {
            *x.add(i) * r * *gain.add(i)
        };
        i += 32;
    }
}

/// Keys that stand for `ratio` rows each: for every value the mean of those rows of `x`, weighed by the softmax of `gates` plus
/// `bias`. Then the norm, and the turn of the values from `still` on.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_gated_pool(
    x: *const f32, gates: *const f32, bias: *const f32, gain: *const f32, angles: *const f32, out: *mut f32,
    width: u32, still: u32, ratio: u32, eps: f32,
) {
    let (key, lane, n) = (group_id() as usize, local_id() as usize, width as usize);
    let (still, ratio) = (still as usize, ratio as usize);
    let (x, gates) = (x.add(key * ratio * n), gates.add(key * ratio * n));
    let (out, angles) = (out.add(key * n), angles.add(key * (n - still)));
    let mut v = [0f32; 8];
    // Neighbours stay in one lane, as they turn together.
    let place = |i: usize| (i / 2 * 64) + 2 * lane + i % 2;
    let mut squares = 0.;
    let mut i = 0;
    while i < n / 32 {
        let c = place(i);
        use crate::common::device::{Warp, Offset};
        let y = portable::pool(
            Warp, Offset(ratio), true, |Offset(r)| *x.add(r * n + c),
            |Offset(r)| *gates.add(r * n + c) + *bias.add(r * n + c),
        );
        squares += y * y;
        *v.get_unchecked_mut(i) = y;
        i += 1;
    }
    let s = rsqrt_approx_f32(sum(squares) / width as f32 + eps);
    i = 0;
    while i < n / 32 {
        let c = place(i);
        let (a, b) = (*v.get_unchecked(i) * s * *gain.add(c), *v.get_unchecked(i + 1) * s * *gain.add(c + 1));
        let (mut p, mut q) = (a, b);
        if c >= still {
            let (cos, sin) = (*angles.add(c - still), *angles.add(c - still + 1));
            (p, q) = (a * cos - b * sin, a * sin + b * cos);
        }
        *out.add(c) = p;
        *out.add(c + 1) = q;
        i += 2;
    }
}

/// Chunks of a latent row: eight of the latent, and the turned values.
const CHUNKS: usize = 9;
const HEADS: usize = 4;
static mut SHARES: SharedArray<f32, { 16 + 8 * 512 }> = SharedArray::UNINIT;

#[inline(always)]
fn ordered(x: f32) -> u32 {
    let b = x.to_bits();
    if b >> 31 != 0 { !b } else { b | 1 << 31 }
}
/// Value `i` of a chunk of floats or of codes with a scale for each 32.
#[inline(always)]
unsafe fn loose(chunk: *const u8, i: usize, format: u32) -> f32 {
    if format == 0 {
        return *(chunk as *const f32).add(i);
    }
    let bits = (format >> 8) as usize;
    let p = chunk.add(i / 32 * (4 + 4 * bits));
    let words = (p as *const u32).add(1);
    let code = device::kv_code(i % 32, bits as u32, |j| *words.add(j));
    let top = (1i32 << (bits - 1)) - 1;
    *(p as *const f32) * (code as i32 - top) as f32
}

/// The latents that each head finds for each row: `[row][head][512]`, the softmax of `q` times the rows of the cache, which also
/// has a score of its own (`sinks`) for finding nothing. `q`: `[row][head][512]`. `near`: `[row][head][apart]`, whose last 64
/// values are to be turned and meet the turned ones of the cache. A row sees the last `window` tokens, itself included, or with
/// `sparse` 1 the keys that `index_cut` kept of those before its own, and the tokens from there on. With 2, `cuts` has a list of
/// `count` tokens for each row. Eight warps make four heads.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_latent_attend(
    q: *const f32, near: *const f32, angles: *const f32, cache: *const u8, sinks: *const f32, scores: *const f32, cuts: *const u32,
    out: *mut f32, heads: u32, apart: u32, chunk: u32, format: u32, start: u32, window: u32, count: u32, ratio: u32, sparse: u32,
) {
    let (block, id) = (group_id() as usize, local_id() as usize);
    let (lane, own, groups) = (id % 32, id / 32, heads as usize / HEADS);
    let (row, first) = (block / groups, block % groups * HEADS);
    let (mut peak, mut total, mut acc) = ([f32::NEG_INFINITY; HEADS], [0f32; HEADS], [[0f32; 16]; HEADS]);
    if own == 0 {
        unrolled!(h < HEADS, {
            peak[h] = *sinks.add(first + h);
            total[h] = 1.;
        });
    }
    // Only this part comes twice, as it has no barrier.
    if format == 1 {
        search::<true>(q, near, angles, cache, scores, cuts, heads, apart, chunk, format, start, window, count, ratio, sparse, &mut peak, &mut total, &mut acc)
    } else {
        search::<false>(q, near, angles, cache, scores, cuts, heads, apart, chunk, format, start, window, count, ratio, sparse, &mut peak, &mut total, &mut acc)
    }
    let place = |i: usize| if format == 1 { 2 * lane + i } else { lane + 32 * i };
    let shares = (*(&raw mut SHARES)).as_mut_ptr();
    let sums = shares.add(16);
    let mut h = 0;
    while h < HEADS {
        let (mut p, mut a, mut mine) = (0., 0., [0f32; 16]);
        unrolled!(k < HEADS, {
            if h == k {
                (p, a, mine) = (peak[k], total[k], acc[k]);
            }
        });
        unrolled!(i < 16, { *sums.add(own * 512 + i / 2 * 64 + place(i % 2)) = mine[i]; });
        // All lanes of a warp write the same.
        *shares.add(own) = p;
        *shares.add(8 + own) = a;
        barrier();
        let mut top = f32::NEG_INFINITY;
        unrolled!(w < 8, { let p = *shares.add(w); top = if p > top { p } else { top }; });
        let (mut all, mut y, mut z) = (0., 0., 0.);
        unrolled!(w < 8, {
            // A warp without tokens has no weights.
            let part = *shares.add(8 + w);
            if part > 0. {
                let share = exp(*shares.add(w) - top);
                all += share * part;
                y += share * *sums.add(w * 512 + id);
                z += share * *sums.add(w * 512 + 256 + id);
            }
        });
        let to = out.add((row * heads as usize + first + h) * 512 + id);
        *to = y / all;
        *to.add(256) = z / all;
        barrier();
        h += 1;
    }
}
/// What a warp finds in its share of the tokens: for each head the largest score, the weights beside it, and their sums.
#[inline(always)]
unsafe fn search<const HALVES: bool>(
    q: *const f32, near: *const f32, angles: *const f32, cache: *const u8, scores: *const f32, cuts: *const u32,
    heads: u32, apart: u32, chunk: u32, format: u32, start: u32, window: u32, count: u32, ratio: u32, sparse: u32,
    peak: &mut [f32; HEADS], total: &mut [f32; HEADS], acc: &mut [[f32; 16]; HEADS],
) {
    let (block, id) = (group_id() as usize, local_id() as usize);
    let (lane, own, groups) = (id % 32, id / 32, heads as usize / HEADS);
    let (row, first) = (block / groups, block % groups * HEADS);
    // Value 0 or 1 of this lane in a chunk of 64.
    let place = |i: usize| if HALVES { 2 * lane + i } else { lane + 32 * i };
    let mut query = [[0f32; 2 * CHUNKS]; HEADS];
    unrolled!(h < HEADS, {
        let at = row * heads as usize + first + h;
        let from = q.add(at * 512);
        unrolled!(i < 16, { query[h][i] = *from.add(i / 2 * 64 + place(i % 2)); });
        let from = near.add(at * apart as usize + apart as usize - 64);
        unrolled!(i < 2, { query[h][16 + i] = turned(from, place(i), angles.add(row * 64)); });
    });
    let scale = rsqrt_approx_f32(apart as f32);
    let seen = start + row as u32 + 1;
    let (cut, last) = if sparse == 1 { (*cuts.add(2 * row), *cuts.add(2 * row + 1)) } else { (0, 0) };
    let done = if sparse == 1 { (seen - 1) / ratio } else { 0 };
    let list = cuts.add(row * count as usize);
    let mut end = if sparse == 2 { count } else { seen };
    while sparse == 2 && end > 0 && *list.add(end as usize - 1) >= seen {
        end -= 1;
    }
    let mut next = if sparse == 2 { 0 } else if seen > window { seen - window } else { 0 } + own as u32;
    while next < end {
        let t = if sparse == 2 { *list.add(next as usize) } else { next };
        let mut wanted = true;
        if t < done * ratio {
            let key = t / ratio;
            let s = ordered(*scores.add(row * count as usize + key as usize));
            wanted = s > cut || s == cut && key <= last;
        }
        if wanted {
            let from = cache.add(t as usize * CHUNKS * chunk as usize);
            let mut v = [0f32; 2 * CHUNKS];
            if HALVES {
                let mut words = [0u32; CHUNKS];
                unrolled!(c < CHUNKS, { words[c] = *(from.add(c * chunk as usize) as *const u32).add(lane); });
                unrolled!(i < 2 * CHUNKS, { v[i] = f16::from_bits((words[i / 2] >> (16 * (i % 2))) as u16) as f32; });
            } else {
                unrolled!(i < 2 * CHUNKS, { v[i] = loose(from.add(i / 2 * chunk as usize), place(i % 2), format); });
            }
            let mut dots = [0f32; HEADS];
            unrolled!(h < HEADS, { unrolled!(i < 2 * CHUNKS, { dots[h] += query[h][i] * v[i]; }); });
            unrolled!(h < HEADS, { dots[h] = sum(dots[h]) * scale; });
            unrolled!(h < HEADS, {
                // The same in all lanes. A new peak is rare.
                if dots[h] > peak[h] {
                    let old = exp(peak[h] - dots[h]);
                    total[h] *= old;
                    unrolled!(i < 16, { acc[h][i] *= old; });
                    peak[h] = dots[h];
                }
                let new = exp(dots[h] - peak[h]);
                total[h] += new;
                unrolled!(i < 16, { acc[h][i] += new * v[i]; });
            });
        }
        next += 8;
    }
}
