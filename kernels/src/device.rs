#![no_std]
#![feature(f16)]
#![allow(unsafe_op_in_unsafe_fn)]
use crate::common::device::{float::*, shared::SharedArray, local_id, group_id, barrier, subgroup, Warp, Offset};

mod common;
#[path = "../../src/quant/grids.rs"]
mod grids;
mod recurrence;
use common::*;




/// Weight `i` of a type whose blocks have fewer than 256 weights. `src/quant/blocks.rs` has the layouts.
#[inline(always)]
unsafe fn small_weight(w: *const u8, i: usize, kind: u32) -> f32 {
    let j = i % 32;
    if kind == 42 {
        let (p, j) = (w.add(i / 64 * 18), i % 64);
        return half(p) * (((*p.add(2 + j / 4) >> (2 * (j % 4))) & 3) as f32 - 1.);
    }
    if kind == 130 {
        let p = w.add(i / 32 * 40);
        return *(p as *const f32) * (*p.add(8 + j) as i8 as f32) + *(p.add(4) as *const f32);
    }
    if kind == 131 {
        let p = w.add(i / 32 * 36);
        return *(p as *const f32) * e4m3(*p.add(4 + j));
    }
    {
        let p = w.add(i / 32 * 20);
        let c = (*p.add(4 + j / 2) >> (4 * (j % 2))) & 15;
        let v = match kind {
            132 => grids::NORMAL[c as usize],
            133 => {
                let v = ((0xc8643210u32 >> (4 * (c & 7))) & 15) as f32;
                if c & 8 == 0 { v } else { -v }
            }
            _ => grids::FOUR[c as usize] as f32,
        };
        return half(p.add(j / 16 * 2)) * v;
    }
}
/// An E4M3 code. As a half float it has the same bits, and an exponent that is eight less.
#[inline(always)]
fn e4m3(c: u8) -> f32 {
    let c = c as u16;
    256. * f16::from_bits((c & 0x80) << 8 | (c & 0x7f) << 7) as f32
}
/// Weight `i` of a type that matrices are converted from. Only experts are read as their file has them.
#[inline(always)]
unsafe fn rare_weight(w: *const u8, i: usize, kind: u32) -> f32 {
    let j = i % 256;
    // Digit `n` of the five in a byte, with a scale.
    let digit = |p: *const u8, byte: usize, n: usize, scale: usize| {
        let power = match n { 0 => 1, 1 => 3, 2 => 9, 3 => 27, _ => 81 };
        half(p.add(scale)) * ((((*p.add(byte) as u32 * power) & 255) * 3 >> 8) as f32 - 1.)
    };
    match kind {
        19 => {
            let p = w.add(i / 256 * 50);
            let (g, k) = (j / 32, j % 32 / 8);
            let bits = *(p.add(34 + 2 * g) as *const u16) as usize;
            let entry = grids::ONE_2048[*p.add(2 + 4 * g + k) as usize | (bits >> (3 * k) & 7) << 8];
            let shift = if bits >> 15 == 0 { -0.875 } else { -1.125 };
            half(p) * (2 * (bits >> 12 & 7) + 1) as f32 * (((entry >> (2 * (j % 8))) & 3) as f32 + shift)
        }
        34 => {
            let p = w.add(i / 256 * 54);
            if j < 160 { digit(p, j % 32, j / 32, 52) } else if j < 240 { digit(p, 32 + j % 16, (j - 160) / 16, 52) } else { digit(p, 48 + j % 4, (j - 240) / 4, 52) }
        }
        35 => {
            let p = w.add(i / 256 * 66);
            half(p.add(64)) * (((*p.add(j / 128 * 32 + j % 32) >> (2 * (j / 32 % 4))) & 3) as f32 - 1.)
        }
        40 => {
            let (p, j) = (w.add(i / 64 * 36), i % 64);
            let c = (*p.add(4 + j / 16 * 8 + j % 8) >> (4 * (j / 8 % 2))) & 15;
            let v = ((0xc8643210u32 >> (4 * (c & 7))) & 15) as f32;
            let s = *p.add(j / 16) & 127;
            let d = if s == 127 { 0. } else { e4m3(s) * 0.5 };
            if c & 8 == 0 { d * v } else { -d * v }
        }
        41 => {
            let (p, j) = (w.add(i / 128 * 18), i % 128);
            if (*p.add(2 + j / 8) >> (j % 8)) & 1 == 1 { half(p) } else { -half(p) }
        }
        43 => e4m3(*w.add(i)),
        46 => {
            let (p, j) = (w.add(i / 128 * 132), i % 128);
            // A power of two is the exponent of a float.
            f32::from_bits((*p.add(j / 32) as u32) << 23) * e4m3(*p.add(4 + j))
        }
        _ => {
            let (p, j) = (w.add(i / 128 * 28), i % 128);
            if j < 80 { digit(p, j % 16, j / 16, 26) } else if j < 120 { digit(p, 16 + j % 8, (j - 80) / 8, 26) } else { digit(p, 24 + j % 2, (j - 120) / 2, 26) }
        }
    }
}
/// Weight `j` of a block of an IQ type. `src/quant/iq.rs` has the layouts.
#[inline(always)]
unsafe fn grid_weight(w: *const u8, block: usize, j: usize, kind: u32) -> f32 {
    // Groups of 8 weights; `at` is the place in the group.
    let (group, at) = (j / 8, j % 8);
    let pick = |entry: u16| (entry >> (2 * at)) & 3;
    // 8, 25 or 43.
    let two = |entry: u16| match pick(entry) {
        0 => 8.,
        1 => 25.,
        _ => 43.,
    };
    // Seven signs are stored. The eighth makes the number of negative weights even.
    let seven = |s: u32| if at < 7 { (s >> at) & 1 } else { (s & 127).count_ones() & 1 };
    let nibble = |p: *const u8, i: usize| ((*p.add(i / 2) >> (4 * (i % 2))) & 15) as f32;
    let (value, negative) = match kind {
        16 => {
            let p = w.add(block * 66);
            let quad = p.add(2 + j / 32 * 8);
            let (q, bits) = (group % 4, *(quad.add(4) as *const [u16; 2]));
            let bits = bits[0] as u32 | (bits[1] as u32) << 16;
            let entry = grids::TWO_256[*quad.add(q) as usize];
            (half(p) * 0.125 * (2 * (bits >> 28) + 1) as f32 * two(entry), seven(bits >> (7 * q)))
        }
        17 => {
            let p = w.add(block * 74);
            let v = *(p.add(2 + 2 * group) as *const u16);
            let scale = 2. * nibble(p.add(66), j / 16) + 1.;
            (half(p) * 0.125 * scale * two(grids::TWO_512[(v & 511) as usize]), seven((v >> 9) as u32))
        }
        22 => {
            let p = w.add(block * 82);
            let high = (*p.add(66 + group / 4) >> (2 * (group % 4))) & 3;
            let entry = grids::TWO_1024[*p.add(2 + group) as usize | (high as usize) << 8];
            let scale = 2. * nibble(p.add(74), j / 16) + 1.;
            (half(p) * 0.125 * scale * two(entry), ((*p.add(34 + group) >> at) & 1) as u32)
        }
        18 => {
            let p = w.add(block * 98);
            let bits = *(p.add(66 + j / 32 * 4) as *const [u16; 2]);
            let bits = bits[0] as u32 | (bits[1] as u32) << 16;
            let code = (grids::THREE_256[*p.add(2 + j / 4) as usize] >> (3 * (j % 4))) & 7;
            // 4 to 52 in steps of 8, then 62.
            let v = if code == 7 { 62. } else { (4 + 8 * code) as f32 };
            (half(p) * 0.25 * (2 * (bits >> 28) + 1) as f32 * v, seven(bits >> (7 * (group % 4))))
        }
        21 => {
            let p = w.add(block * 110);
            let high = (*p.add(66 + j / 32) >> (j / 4 % 8)) & 1;
            let entry = grids::THREE_512[*p.add(2 + j / 4) as usize | (high as usize) << 8];
            let v = (2 * ((entry >> (3 * (j % 4))) & 7) + 1) as f32;
            (half(p) * (2. * nibble(p.add(106), j / 32) + 1.) * v, ((*p.add(74 + group) >> at) & 1) as u32)
        }
        23 => {
            let p = w.add(block * 136);
            let part = j / 32;
            let high = (*(p.add(2) as *const u16) >> (2 * part)) & 3;
            let code = (*p.add(8 + part * 16 + j % 16) >> (j % 32 / 16 * 4)) & 15;
            let scale = nibble(p.add(4), part) + high as f32 * 16. - 32.;
            (half(p) * scale * grids::FOUR[code as usize] as f32, 0)
        }
        39 => {
            let p = w.add(block * 136 + j / 32 * 17);
            let code = (*p.add(1 + j % 16) >> (j % 32 / 16 * 4)) & 15;
            // 0 to 3 in halves, then 2, 3, 4 and 6: a float of two bits of exponent and two of fraction.
            let v = if code & 4 == 0 { (code & 3) as f32 * 0.5 } else { (2 + (code & 1)) as f32 * (1 + (code >> 1 & 1)) as f32 };
            (f32::from_bits((*p as u32) << 23) * v, (code >> 3) as u32)
        }
        _ => {
            let p = w.add(block * 56);
            let s = p.add(48) as *const u16;
            let bits = *s.add(0) >> 12 | *s.add(1) >> 12 << 4 | *s.add(2) >> 12 << 8 | *s.add(3) >> 12 << 12;
            let high = *p.add(32 + group / 2) >> (4 * (group % 2));
            let entry = grids::ONE_2048[*p.add(group) as usize | ((high & 7) as usize) << 8];
            let scale = (2 * ((*s.add(j / 64) >> (3 * (j / 16 % 4))) & 7) + 1) as f32;
            let shift = if high & 8 == 0 { 0.125 } else { -0.125 };
            (f16::from_bits(bits) as f32 * scale * (pick(entry) as f32 - 1. + shift), 0)
        }
    };
    if negative == 0 { value } else { -value }
}

#[inline(always)]
unsafe fn weight(w: *const u8, i: usize, kind: u32) -> f32 {
    if kind == 0 {
        return *(w as *const f32).add(i);
    }
    if kind == 1 {
        return half(w.add(2 * i));
    }
    if kind == 30 {
        return f32::from_bits((*(w as *const u16).add(i) as u32) << 16);
    }
    // SAFETY: for each validated type the scalar decoder addresses only bytes
    // in the block containing i, and all its half offsets are even.
    let byte = |Offset(at)| Offset(*w.add(at) as usize);
    let scale = |Offset(at)| half(w.add(at));
    if matches!(kind, 2 | 3 | 6..=8) {
        return blocks::small(kind, Offset(i), byte, scale);
    }
    if matches!(kind, 10..=14) {
        return blocks::k_quant(kind, Offset(i), byte, scale);
    }
    if kind == 20 {
        // SAFETY: each validated IQ4_NL block holds a half and 16 code pairs.
        let p = w.add(i / 32 * 18);
        let pair = *p.add(2 + i % 16);
        let code = (pair >> (4 * (i / 16 % 2))) & 15;
        return half(p) * grids::FOUR[code as usize] as f32;
    }
    if matches!(kind, 42 | 130..=134) {
        return small_weight(w, i, kind);
    }
    if matches!(kind, 19 | 34 | 35 | 40 | 41 | 43 | 46 | 143) {
        return rare_weight(w, i, kind);
    }
    grid_weight(w, i / 256, i % 256, kind)
}

#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_matvec(
    w: *const u8,
    x: *const f32,
    y: *mut f32,
    width: u32,
    kind: u32,
) {
    let row = group_id() as usize;
    let i = local_id() as usize;
    if kind == 0xffff_ff08 {
        // SAFETY: the host checks width Q8_0 blocks per warp and 32 output
        // values per block. Each lane follows one output across the columns.
        let mut acc = [0.; 4];
        let mut col = 0;
        while col < width as usize {
            unrolled!(j < 4, {
                let p = w.add((row * width as usize + col + j) * 34);
                let code = *p.add(2 + i) as i8;
                acc[j] += (half(p) * code as f32) * *x.add(col + j);
            });
            col += 4;
        }
        *y.add(32 * row + i) = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        return;
    }
    // SAFETY: the dispatch checks a complete row of the encoded matrix, width
    // input values and one output per workgroup. Only lane zero writes.
    let n = width as usize;
    portable::product(Warp, Offset(n), |Offset(i)| weight(w, row * n + i, kind), |Offset(i)| *x.add(i), |v| *y.add(row) = v);
}


/// A lane's share of the sum of `f` over `n` values. Eight loads are on their way at a time, since a warp that waits for
/// each one spends nearly all its time on that.
#[inline(always)]
unsafe fn share(x: *const f32, n: usize, f: impl Fn(f32) -> f32) -> f32 {
    let mut i = local_id() as usize;
    let mut total = 0.;
    while i + 224 < n {
        let p = x.add(i);
        let v = [*p, *p.add(32), *p.add(64), *p.add(96), *p.add(128), *p.add(160), *p.add(192), *p.add(224)];
        total += f(v[0]) + f(v[1]) + f(v[2]) + f(v[3]) + f(v[4]) + f(v[5]) + f(v[6]) + f(v[7]);
        i += 256;
    }
    while i < n {
        total += f(*x.add(i));
        i += 32;
    }
    total
}
/// A lane's share of `y[i] = f(x[i], a[i], b[i])`, four at a time.
#[inline(always)]
unsafe fn each_value(x: *const f32, a: *const f32, b: *const f32, y: *mut f32, n: usize, f: impl Fn(f32, f32, f32) -> f32) {
    let mut i = local_id() as usize;
    while i + 96 < n {
        let at = [i, i + 32, i + 64, i + 96];
        let v = [*x.add(at[0]), *x.add(at[1]), *x.add(at[2]), *x.add(at[3])];
        let p = [*a.add(at[0]), *a.add(at[1]), *a.add(at[2]), *a.add(at[3])];
        let q = [*b.add(at[0]), *b.add(at[1]), *b.add(at[2]), *b.add(at[3])];
        *y.add(at[0]) = f(v[0], p[0], q[0]);
        *y.add(at[1]) = f(v[1], p[1], q[1]);
        *y.add(at[2]) = f(v[2], p[2], q[2]);
        *y.add(at[3]) = f(v[3], p[3], q[3]);
        i += 128;
    }
    while i < n {
        *y.add(i) = f(*x.add(i), *a.add(i), *b.add(i));
        i += 32;
    }
}

// One warp per row for rotation, per 32 values for SwiGLU or addition. The parameter is epsilon or an angle multiplier.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_transform(
    x: *const f32,
    b: *const f32,
    y: *mut f32,
    n: u32,
    op: u32,
    parameter: f32,
    rounded: *mut u8,
) {
    let width = n as usize;
    // SAFETY: the host checks both input lengths, complete pairs for rotations,
    // a distinct output and (when requested) full groups of 32 rounded values.
    if op == 2 || op == 3 {
        portable::pointwise(Warp, Offset(width), |Offset(at)| {
            let (value, u) = (*x.add(at), *b.add(at));
            let v = if op == 3 {
                value + u
            } else {
                math::swiglu(value, u, parameter)
            };
            *y.add(at) = v;
            round(v, at, width, rounded);
        });
    } else if op == 1 || op == 4 {
        portable::rotate(Warp, Offset(width), op == 4, parameter, |Offset(i)| *x.add(i), |Offset(i)| *b.add(i), |Offset(i), v| *y.add(i) = v);
    }
}

// One query per head. Accumulate online softmax with no score buffer.
// Each lane holds up to eight output channels for head sizes up to 256.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_attention(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    n: u32,
    tokens: u32,
    kv_heads: u32,
    group: u32,
) {
    // SAFETY: Engine checks the query and output heads, width in 1..=256,
    // the number of tokens and both backing arrays in the selected layout.
    let cache = if kv_heads == 0 { None } else { Some((Offset(kv_heads as usize), Offset(group as usize))) };
    portable::attention(
        Warp, Offset(n as usize), Offset(tokens as usize), cache, (n as usize + 31) / 32,
        |Offset(i)| *q.add(i), |Offset(i)| *k.add(i), |Offset(i)| *v.add(i), |Offset(i), x| *out.add(i) = x,
    );
}

// Gather one packed embedding. Each warp covers 32 consecutive channels.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_embedding(
    table: *const u8,
    out: *mut f32,
    token: u32,
    width: u32,
    kind: u32,
) {
    // SAFETY: the chosen token names a complete row of width values.
    let n = width as usize;
    portable::pointwise(Warp, Offset(n), |Offset(i)| *out.add(i) = weight(table, token as usize * n + i, kind));
}

// One deterministic pseudo-random variate per candidate for Gumbel-max.
#[inline(always)]
fn noise(seed: u32, i: u32) -> f32 {
    let bits = math::noise_bits(Offset(seed), Offset(i), |n| Offset(n));
    math::gumbel(bits.0 as f32)
}

// Reduce stripes of vocabulary scores, then reduce the (score,id) pairs.
// Token indices up to 2^24 are exactly representable in f32.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_select(
    input: *const f32,
    out: *mut f32,
    count: u32,
    stripes: u32,
    temperature: f32,
    seed: u32,
) {
    // SAFETY: the first pass has count scores and one pair per stripe. The
    // last pass has count pairs and one output ID, all on the same queue.
    let groups = if stripes == 0 { None } else { Some(Offset(stripes as usize)) };
    let random = if temperature > 0. { Some(temperature) } else { None };
    selection::select(
        Warp, Offset(count as usize), groups, random,
        |Offset(i)| *input.add(i), |Offset(i)| noise(seed, i as u32), |Offset(i), v| *out.add(i) = v,
    );
}

// One warp ranks router logits, breaking equal scores by ascending expert ID.
// Broadcast each winner so the next round starts strictly after it.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_route(
    scores: *const f32,
    plan: *mut f32,
    count: u32,
    used: u32,
) {
    // SAFETY: one warp reads count scores and writes used pairs. Only lane
    // zero reads back the weights that it wrote in earlier rounds.
    selection::route(
        Warp, Offset(count as usize), Offset(used as usize),
        |Offset(i)| *scores.add(i), |Offset(i)| *plan.add(i), |Offset(i), v| *plan.add(i) = v,
    );
}

// Gate/up consume the same input. Down consumes one hidden row per chosen expert.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_expert(
    bank: *const u8,
    x: *const f32,
    plan: *const f32,
    y: *mut f32,
    cols: u32,
    rows: u32,
    kind: u32,
    down: u32,
) {
    let block = group_id() as usize;
    let slot = block / rows as usize;
    let expert = *plan.add(2 * slot) as usize;
    let start = (expert * rows as usize + block % rows as usize) * cols as usize;
    let src = if down == 1 { slot * cols as usize } else { 0 };
    // SAFETY: the plan selects an existing bank row and the host checked both
    // input layouts and a separate output per workgroup.
    portable::product(
        Warp, Offset(cols as usize), |Offset(i)| weight(bank, start + i, kind),
        |Offset(i)| *x.add(src + i), |v| *y.add(block) = v,
    );
}
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_combine(
    x: *const f32,
    plan: *const f32,
    y: *mut f32,
    width: u32,
    used: u32,
) {
    // SAFETY: the dispatch checked used rows of width values and used pairs.
    selection::combine(
        Warp, Offset(width as usize), Offset(used as usize),
        |Offset(i)| *x.add(i), |Offset(i)| *plan.add(i), |Offset(i), v| *y.add(i) = v,
    );
}

// A sequence owns the adjustment table exclusively. The first half contains
// additive biases and the second half counts previously generated tokens.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_adjust(
    scores: *mut f32,
    state: *mut f32,
    n: u32,
    last: u32,
    freq: f32,
    presence: f32,
) {
    let i = group_id() * 32 + local_id();
    if i < n {
        let count = state.add((n + i) as usize);
        if i == last {
            *count += 1.;
        }
        *scores.add(i as usize) +=
            *state.add(i as usize) - freq * *count - if *count > 0. { presence } else { 0. };
    }
}

#[inline(always)]
fn ordered(x: f32) -> u32 {
    let bits = x.to_bits();
    if x == 0. {
        0x80000000
    } else if bits >> 31 == 0 {
        bits ^ 0x80000000
    } else {
        !bits
    }
}

/// Inclusive count in lane order. All 32 lanes participate, including padding.
#[inline(always)]
fn prefix(mut count: f32, lane: u32) -> f32 {
    let mut d = 1;
    while d < 32 {
        let v = subgroup::shuffle(count, lane.wrapping_sub(d) & 31);
        if lane >= d {
            count += v;
        }
        d *= 2;
    }
    count
}

mod nucleus;

impl nucleus::Search for Warp {
    #[inline(always)]
    fn lt(self, a: Self::I, b: Self::I) -> bool { a.0 < b.0 }
    #[inline(always)]
    fn choose(self, test: bool, yes: Self::I, no: Self::I) -> Self::I { if test { yes } else { no } }
    #[inline(always)]
    fn ordered(self, score: f32) -> Self::I { Offset(ordered(score) as usize) }
    #[inline(always)]
    fn digit(self, cut: Self::I, value: Self::I, shift: Self::I) -> Self::I {
        Offset(cut.0 | value.0 << shift.0)
    }
    #[inline(always)]
    fn bits(self, value: f32) -> Self::I { Offset(value.to_bits() as usize) }
    #[inline(always)]
    fn from_bits(self, value: Self::I) -> f32 { f32::from_bits(value.0 as u32) }
    #[inline(always)]
    fn peak(self, mut value: f32) -> f32 {
        let mut delta = subgroup::WIDTH / 2;
        while delta > 0 {
            let other = subgroup::shuffle_down(value, delta);
            if other > value { value = other; }
            delta /= 2;
        }
        value
    }
    #[inline(always)]
    fn prefix(self, value: f32) -> (f32, f32) {
        let through = prefix(value, local_id());
        (through - value, subgroup::shuffle(through, 31))
    }
    #[inline(always)]
    fn read_or_zero(self, i: Self::I, end: Self::I, read: impl FnOnce() -> f32) -> f32 {
        if i.0 < end.0 { read() } else { 0. }
    }
}

// Find the highest threshold which covers at least p of the mass. A warp scans
// a contiguous range of IDs, then one warp combines the partial results.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_nucleus(
    scores: *mut f32,
    n: u32,
    temperature: f32,
    p: f32,
    work: *mut f32,
    groups: u32,
    shift: u32,
    reduce: u32,
) {
    // SAFETY: the dispatch checks n <= 2^24, launches one warp per group or
    // one reduction warp, and supplies four header words and four planes of
    // groups words. Each pass reads earlier results on the same stream.
    let pass = nucleus::Pass {
        phase: nucleus::Phase::at(shift), reduce: reduce != 0, count: Offset(n as usize),
        groups: Offset(groups as usize), shift: Offset(shift as usize), temperature, p,
    };
    nucleus::run(
        Warp, pass, |Offset(i)| *scores.add(i), |Offset(i), v| *scores.add(i) = v,
        |Offset(i)| *work.add(i), |Offset(i), v| *work.add(i) = v,
    );
}

// ---- Rows ----------------------------------------------------------------

/// Packed matrix times several rows. One warp per output value.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_matmul(
    w: *const u8,
    x: *const f32,
    y: *mut f32,
    cols: u32,
    rows: u32,
    kind: u32,
) {
    let block = group_id() as usize;
    let (t, row) = (block / rows as usize, block % rows as usize);
    // SAFETY: each workgroup has one complete row in both inputs and its own output.
    let n = cols as usize;
    portable::product(
        Warp, Offset(n), |Offset(i)| weight(w, row * n + i, kind),
        |Offset(i)| *x.add(t * n + i), |v| *y.add(block) = v,
    );
}

/// out[row] = the weighted sum of `used` input rows, by (index, weight) pairs. Index u32::MAX is no row.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_gather(
    x: *const f32,
    pairs: *const u32,
    base: *const f32,
    out: *mut f32,
    width: u32,
    used: u32,
) {
    let bands = width.div_ceil(32);
    let block = group_id();
    let (row, i) = (block / bands, block % bands * 32 + local_id());
    if i >= width {
        return;
    }
    let at = (row * width + i) as usize;
    let mut total = *base.add(at);
    let mut s = 0;
    while s < used {
        let p = pairs.add(2 * (row * used + s) as usize);
        let src = *p;
        if src != u32::MAX {
            total += f32::from_bits(*p.add(1)) * *x.add(src as usize * width as usize + i as usize);
        }
        s += 1;
    }
    *out.add(at) = total;
}

/// Layer normalization with gain and bias, over rows of `width`.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_layer_norm(
    x: *const f32,
    gain: *const f32,
    bias: *const f32,
    out: *mut f32,
    width: u32,
    eps: f32,
) {
    let n = width as usize;
    let start = group_id() as usize * n;
    let (x, out) = (x.add(start), out.add(start));
    let mean = sum(share(x, n, |v| v)) / width as f32;
    let squares = sum(share(x, n, |v| (v - mean) * (v - mean)));
    let scale = math::rms_scale(squares, width as f32, eps);
    each_value(x, gain, bias, out, n, |v, gain, bias| math::layer_norm(v, mean, scale, gain, bias));
}

static mut WARPS: SharedArray<f32, 8> = SharedArray::UNINIT;

/// A row over its root mean square, times `gain`. The eight warps of a block take turns with 32 values each.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_row_norm(
    x: *const f32, gain: *const f32, out: *mut f32, rounded: *mut u8, width: u32, rows: u32, eps: f32,
) {
    let (n, row, id) = (width as usize, group_id() as usize, local_id() as usize);
    let (x, sums) = (x.add(row * n), (*(&raw mut WARPS)).as_mut_ptr());
    let mut total = 0.;
    let mut i = id;
    while i < n {
        // Four loads on their way together: waiting for one after the other took most of the time.
        let mut v = [0f32; 4];
        unrolled!(j < 4, { if i + 256 * j < n { v[j] = *x.add(i + 256 * j); } });
        unrolled!(j < 4, { total += v[j] * v[j]; });
        i += 1024;
    }
    total = sum(total);
    if id % 32 == 0 {
        *sums.add(id / 32) = total;
    }
    barrier();
    total = 0.;
    unrolled!(w < 8, { total += *sums.add(w); });
    let factor = math::rms_scale(total, width as f32, eps);
    i = id;
    while i < n {
        let (mut v, mut g) = ([0f32; 4], [0f32; 4]);
        unrolled!(j < 4, { if i + 256 * j < n { (v[j], g[j]) = (*x.add(i + 256 * j), *gain.add(i + 256 * j)); } });
        unrolled!(j < 4, {
            let at = i + 256 * j;
            if at < n {
                v[j] = math::normalize(v[j], factor, g[j]);
                *out.add(row * n + at) = v[j];
                round(v[j], row * n + at, rows as usize * n, rounded);
            }
        });
        i += 1024;
    }
}

/// Capped squared ReLU in place.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_capped(x: *mut f32, n: u32, cap: f32, rounded: *mut u8) {
    let i = group_id() * 32 + local_id();
    if i < n {
        let p = x.add(i as usize);
        let v = capped_square(*p, cap);
        *p = v;
        round(v, i as usize, n as usize, rounded);
    }
}

// ---- Several residual streams -------------------------------------------

/// Streams are [stream][value]. The weighted sum of all of them.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_streams_read(
    x: *const f32,
    weights: *const f32,
    out: *mut f32,
    n: u32,
    streams: u32,
) {
    let i = group_id() * 32 + local_id();
    if i < n {
        let mut total = 0.;
        let mut s = 0;
        while s < streams {
            total += *weights.add(s as usize) * *x.add((s * n + i) as usize);
            s += 1;
        }
        *out.add(i as usize) = total;
    }
}

/// x[s] = keep[s] * x[s] + gain[s] * update, with `weights` = [gain | keep].
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_streams_write(
    x: *mut f32,
    weights: *const f32,
    update: *const f32,
    n: u32,
    streams: u32,
) {
    let i = group_id() * 32 + local_id();
    if i < n {
        let u = *update.add(i as usize);
        let mut s = 0;
        while s < streams {
            let p = x.add((s * n + i) as usize);
            *p = *weights.add((streams + s) as usize) * *p + *weights.add(s as usize) * u;
            s += 1;
        }
    }
}

// ---- Gated DeltaProduct -------------------------------------------------

/// Causal depthwise convolution, then SiLU with `silu`. `history` has the `(count - 1) * apart` rows before `x`, oldest first, and
/// moves on by `rows`.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_convolve(
    x: *const f32,
    taps: *const f32,
    history: *mut f32,
    out: *mut f32,
    width: u32,
    rows: u32,
    total: u32,
    offset: u32,
    count: u32,
    apart: u32,
    silu: u32,
) {
    // The first blocks alone read and write the history. More rows than that are cut into parts of `each`.
    let (tiles, each) = (width.div_ceil(32), ((count - 1) * apart).max(64));
    let (part, c) = (group_id() / tiles, group_id() % tiles * 32 + local_id());
    if c >= width {
        return;
    }
    let w = taps.add((count * (offset + c)) as usize);
    let h = history.add((offset + c) as usize);
    let reach = (count - 1) * apart;
    // Row `i` counted from the start of the history.
    let input = |i: u32| {
        if i < reach { *h.add((i * total) as usize) } else { *x.add(((i - reach) * width + c) as usize) }
    };
    let mut t = part * each;
    while t < rows.min((part + 1) * each) {
        let mut y = 0.;
        let mut j = 0;
        while j < count {
            y += *w.add(j as usize) * input(t + j * apart);
            j += 1;
        }
        *out.add((t * width + c) as usize) = if silu != 0 { y / (1. + exp(-y)) } else { y };
        t += 1;
    }
    if part > 0 {
        return;
    }
    let mut i = 0;
    while i < reach {
        *h.add((i * total) as usize) = input(i + rows);
        i += 1;
    }
}

/// `convolve` for a few rows of up to three projections, whose widths are multiples of 32.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_convolve_few(
    x0: *const f32, out0: *mut f32, x1: *const f32, out1: *mut f32, x2: *const f32, out2: *mut f32, first: u32, second: u32, third: u32,
    taps: *const f32, total: u32, count: u32, apart: u32, silu: u32,
    s0: u64, s1: u64, s2: u64, s3: u64, s4: u64, s5: u64, s6: u64, s7: u64,
    r0: u64, r1: u64, r2: u64, r3: u64, r4: u64, r5: u64, r6: u64, r7: u64,
) {
    let i = (group_id() / (total / 32)) as usize;
    let (history, at, rows) = run(i, [s0, s1, s2, s3, s4, s5, s6, s7], [r0, r1, r2, r3, r4, r5, r6, r7]);
    let (at, rows) = (at as u32, rows as u32);
    let channel = group_id() % (total / 32) * 32 + local_id();
    let (x, out, width, c) = if channel < first {
        (x0, out0, first, channel)
    } else if channel < first + second {
        (x1, out1, second, channel - first)
    } else {
        (x2, out2, third, channel - first - second)
    };
    let (x, out) = (x.add((at * width) as usize), out.add((at * width) as usize));
    let (w, h, reach) = (taps.add((count * channel) as usize), history.add(channel as usize), (count - 1) * apart);
    let input = |i: u32| {
        if i < reach { *h.add((i * total) as usize) } else { *x.add(((i - reach) * width + c) as usize) }
    };
    let mut t = 0;
    while t < rows {
        let (mut y, mut j) = (0., 0);
        while j < count {
            y += *w.add(j as usize) * input(t + j * apart);
            j += 1;
        }
        *out.add((t * width + c) as usize) = if silu != 0 { y / (1. + exp(-y)) } else { y };
        t += 1;
    }
    let mut i = 0;
    while i < reach {
        *h.add((i * total) as usize) = input(i + rows);
        i += 1;
    }
}

/// One warp per head runs the tokens in order. The state is [head][key][value], and a lane keeps its own value columns,
/// so that only the vector norms need the other lanes. `decay` is [rate | bias]. Several heads may share queries and keys.
/// The gate is a SiLU before the norm, or with `late` a sigmoid after it.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_delta_product(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    gate: *const f32,
    ab: *const f32,
    decay: *const f32,
    norm: *const f32,
    state: *mut f32,
    out: *mut f32,
    heads: u32,
    keys: u32,
    values: u32,
    steps: u32,
    rows: u32,
    eps: f32,
    key_heads: u32,
    late: u32,
) {
    let (h, lane) = (group_id() as usize, local_id() as usize);
    let (nh, dk, dv, ns) = (heads as usize, keys as usize, values as usize, steps as usize);
    let state = state.add(h * dk * dv);
    let nk = key_heads as usize;
    let g = h % nk;
    let scale = rsqrt_approx_f32(keys as f32);
    let mut t = 0;
    while t < rows as usize {
        let gates = ab.add(t * nh * (1 + ns));
        let a = *gates.add(h) + *decay.add(nh + h);
        // log(1 + e^a) without overflow.
        let soft = if a > 20. {
            a
        } else {
            lg2_approx_f32(1. + exp(a)) * core::f32::consts::LN_2
        };
        let mut keep = exp(-*decay.add(h) * soft);
        let mut j = 0;
        while j < ns {
            let key = k.add((t * nk * ns + g * ns + j) * dk);
            let value = v.add((t * nh * ns + h * ns + j) * dv);
            let unit = unit(key, dk, lane);
            let beta = 1. / (1. + exp(-*gates.add(nh + h * ns + j)));
            let mut c = lane;
            while c < dv {
                let mut dot = 0.;
                let mut i = 0;
                while i < dk {
                    dot += *state.add(i * dv + c) * *key.add(i);
                    i += 1;
                }
                let step = beta * (*value.add(c) - dot * keep * unit) * unit;
                i = 0;
                while i < dk {
                    let s = state.add(i * dv + c);
                    *s = *s * keep + step * *key.add(i);
                    i += 1;
                }
                c += 32;
            }
            keep = 1.;
            j += 1;
        }
        let query = q.add((t * nk + g) * dk);
        let factor = unit(query, dk, lane) * scale;
        let at = (t * nh + h) * dv;
        let mut squares = 0.;
        let mut held = [0f32; 8];
        let mut c = lane;
        while c < dv {
            let mut dot = 0.;
            let mut i = 0;
            while i < dk {
                dot += *state.add(i * dv + c) * *query.add(i);
                i += 1;
            }
            let z = *gate.add(at + c);
            let y = dot * factor * if late != 0 { 1. } else { z / (1. + exp(-z)) };
            *held.get_unchecked_mut(c / 32) = y;
            squares += y * y;
            c += 32;
        }
        let r = rsqrt_approx_f32(sum(squares) / values as f32 + eps);
        c = lane;
        while c < dv {
            let last = if late != 0 { sigmoid(*gate.add(at + c)) } else { 1. };
            *out.add(at + c) = *held.get_unchecked(c / 32) * r * *norm.add(h * dv + c) * last;
            c += 32;
        }
        t += 1;
    }
}

/// One over the length of a vector.
#[inline(always)]
unsafe fn unit(x: *const f32, n: usize, lane: usize) -> f32 {
    let mut s = 0.;
    let mut i = lane;
    while i < n {
        let v = *x.add(i);
        s += v * v;
        i += 32;
    }
    rsqrt_approx_f32(sum(s) + 1e-24)
}

// ---- Sparse attention ---------------------------------------------------

/// Scores every visible key for each query row: the weighted sum over heads of ReLU(q . k). Later keys score below zero
/// weight sums, at negative infinity. A key stands for `ratio` tokens and is visible once all of them are. No `stride`: no
/// weights.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_index_scores(
    q: *const f32,
    weights: *const f32,
    keys: *const f32,
    out: *mut f32,
    heads: u32,
    width: u32,
    stride: u32,
    start: u32,
    count: u32,
    ratio: u32,
) {
    let block = group_id();
    let (row, key) = (block / count, block % count);
    let lane = local_id();
    let mut score = 0.;
    if (key + 1) * ratio > start + row + 1 {
        score = f32::NEG_INFINITY;
    } else {
        let k = keys.add((key * width) as usize);
        let mut h = 0;
        while h < heads {
            let q = q.add(((row * heads + h) * width) as usize);
            let mut dot = 0.;
            let mut i = lane;
            while i < width {
                dot += *q.add(i as usize) * *k.add(i as usize);
                i += 32;
            }
            let dot = sum(dot);
            if dot > 0. {
                score += dot * if stride == 0 { 1. } else { *weights.add((row * stride + h) as usize) };
            }
            h += 1;
        }
        score *= rsqrt_approx_f32((heads * width) as f32);
    }
    if lane == 0 {
        *out.add(block as usize) = score;
    }
}

/// The sum over the eight warps of a block, for all of its lanes.
#[inline(always)]
unsafe fn block_sum(x: f32, id: usize) -> f32 {
    let sums = (*(&raw mut WARPS)).as_mut_ptr();
    let x = sum(x);
    barrier();
    if id % 32 == 0 {
        *sums.add(id / 32) = x;
    }
    barrier();
    let mut total = 0.;
    unrolled!(w < 8, { total += *sums.add(w); });
    total
}
/// The least score among the best `top` of each row, and the last key that is taken at that score. Lower keys win ties.
/// Eight warps share a row.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_index_cut(scores: *const f32, out: *mut u32, tokens: u32, top: u32) {
    let (row, id, tokens) = (group_id() as usize, local_id() as usize, tokens as usize);
    let (scores, sums) = (scores.add(row * tokens), (*(&raw mut WARPS)).as_mut_ptr());
    // How many scores are in a range, four loads at a time.
    macro_rules! count {
        (|$v:ident| $is:expr) => {{
            let (mut n, mut i) = (0u32, id);
            while i < tokens {
                let mut v = [f32::NAN; 4];
                unrolled!(j < 4, { if i + 256 * j < tokens { v[j] = *scores.add(i + 256 * j); } });
                unrolled!(j < 4, { let $v = ordered(v[j]); n += (i + 256 * j < tokens && $is) as u32; });
                i += 1024;
            }
            block_sum(n as f32, id)
        }};
    }
    // The first bits are the same in all scores.
    let (mut low, mut high, mut i) = (f32::INFINITY, f32::NEG_INFINITY, id);
    while i < tokens {
        let x = *scores.add(i);
        low = if x < low { x } else { low };
        high = if x > high { x } else { high };
        i += 256;
    }
    let lane = id as u32 % 32;
    let mut apart = 1;
    while apart < 32 {
        let (l, h) = (subgroup::shuffle(low, lane ^ apart), subgroup::shuffle(high, lane ^ apart));
        low = if l < low { l } else { low };
        high = if h > high { h } else { high };
        apart *= 2;
    }
    if lane == 0 {
        *sums.add(id / 32) = low;
    }
    barrier();
    unrolled!(w < 8, { let x = *sums.add(w); low = if x < low { x } else { low }; });
    barrier();
    if lane == 0 {
        *sums.add(id / 32) = high;
    }
    barrier();
    unrolled!(w < 8, { let x = *sums.add(w); high = if x > high { x } else { high }; });
    let (low, differ) = (ordered(low), ordered(low) ^ ordered(high));
    let (mut cut, mut bits) = (0u32, 32);
    if tokens > top as usize && low <= ordered(high) {
        bits = 32 - differ.leading_zeros();
        cut = if bits == 32 { 0 } else { low >> bits << bits };
    }
    while bits > 0 {
        bits -= 1;
        let trial = cut | 1 << bits;
        if count!(|v| v >= trial) >= top as f32 {
            cut = trial;
        }
    }
    let left = top as f32 - count!(|v| v > cut);
    // Nearly always all scores at the cut are taken. Then the last of them is the highest.
    let mut last = 0u32;
    if count!(|v| v == cut) <= left {
        last = u32::MAX;
    } else if id < 32 {
        let (mut left, mut base) = (left, 0);
        while base < tokens && left > 0. {
            let same = base + id < tokens && ordered(*scores.add(base + id)) == cut;
            let n = sum(if same { 1. } else { 0. });
            if n >= left {
                // The place of the last one taken in these 32: count those before each lane.
                let (mut before, mut s) = (if same { 1. } else { 0. }, 1);
                while s < 32 {
                    let o = subgroup::shuffle(before, lane.wrapping_sub(s) & 31);
                    if lane >= s {
                        before += o;
                    }
                    s <<= 1;
                }
                last = base as u32 + sum(if same && before == left { lane as f32 } else { 0. }) as u32;
            }
            left -= n;
            base += 32;
        }
    }
    if id == 0 {
        *out.add(2 * row) = cut;
        *out.add(2 * row + 1) = last;
    }
}

// Four independent counts, each no greater than 7 * 32, fit in one word.
#[inline(always)]
fn sum_bytes(mut v: u32) -> u32 {
    let mut d = 16;
    while d != 0 {
        v = v.wrapping_add(subgroup::shuffle_down(f32::from_bits(v), d).to_bits());
        d >>= 1;
    }
    subgroup::shuffle(f32::from_bits(v), 0).to_bits()
}

static mut BINS: SharedArray<u32, { 8 * 16 }> = SharedArray::UNINIT;

/// Writes for each row the tokens of its `top` groups of `ratio`, and then those after its last complete group. The row itself
/// counts for that unless it is `apart`. Places at the end that no token takes get `u32::MAX`.
// SAFETY: ops::IndexTokens checks `rows * top` groups and room for `rows * (top + 1) * ratio` tokens.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_index_tokens(
    groups: *const u32, out: *mut u32, top: u32, ratio: u32, start: u32, apart: u32,
) {
    let row = group_id();
    let (size, seen) = ((top + 1) * ratio, start + row + 1);
    let (groups, out) = (groups.add((row * top) as usize), out.add((row * size) as usize));
    let rest = (seen - apart) / ratio * ratio;
    let mut i = local_id();
    while i < size {
        let token = if i < top * ratio {
            *groups.add((i / ratio) as usize) * ratio + i % ratio
        } else {
            rest + i - top * ratio
        };
        *out.add(i as usize) = if token < seen { token } else { u32::MAX };
        i += 32;
    }
}

/// Exact top-k for long histories. Eight radix digits find the boundary score
/// and how many ties to take. Two final passes emit keys in chronological order.
/// Each block handles 8 warps of 224 scores, except for the reduction per row.
// SAFETY: IndexList checks dimensions, launches 256 threads per block and supplies
// two state words and 16 counts per group per row. All passes share one stream.
// The prefix counts assign a distinct, bounded output slot to each chosen key.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_index_list(
    scores: *const f32, out: *mut u32, work: *mut u32, tokens: u32, top: u32, groups: u32, phase: u32, shift: u32,
) {
    let (block, id) = (group_id() as usize, local_id() as usize);
    let (tokens, groups) = (tokens as usize, groups as usize);
    let (row, group) = if phase == 1 { (block, 0) } else { (block / groups, block % groups) };
    let (lane, warp) = (id % 32, id / 32);
    let state = work.add(row * (2 + 16 * groups));
    let counts = state.add(2);
    let bins = (*(&raw mut BINS)).as_mut_ptr();
    if phase == 1 {
        // Sixteen lanes per digit, then one thread chooses the next prefix.
        let (digit, mut g) = (id / 16, id % 16);
        let mut n = 0.;
        while g < groups {
            n += *counts.add(g * 16 + digit) as f32;
            g += 16;
        }
        let mut d = 8;
        while d > 0 {
            n += subgroup::shuffle_down(n, d);
            d >>= 1;
        }
        if id % 16 == 0 {
            *bins.add(digit) = n as u32;
        }
        barrier();
        if id == 0 {
            let (mut cut, mut rank) = if shift == 28 { (0, top) } else { (*state, *state.add(1)) };
            let mut j = 16;
            while j > 0 {
                j -= 1;
                let count = *bins.add(j);
                if rank <= count {
                    cut |= (j as u32) << shift;
                    break;
                }
                rank -= count;
            }
            *state = cut;
            *state.add(1) = rank;
        }
        return;
    }
    let first = (group * 8 + warp) * 224 + lane;
    let scores = scores.add(row * tokens);
    let cut = if phase == 0 && shift == 28 { 0 } else { *state };
    if phase == 0 {
        // A lane counts at most seven scores. Sixteen nibbles fit in two words.
        let (mut a, mut b) = (0u32, 0u32);
        let mask = (u32::MAX << shift) << 4;
        unrolled!(i < 7, {
            let at = first + 32 * i;
            if at < tokens {
                let key = ordered(*scores.add(at));
                let digit = key >> shift & 15;
                let one = if key & mask == cut { 1u32 << (4 * (digit % 8)) } else { 0 };
                a += if digit < 8 { one } else { 0 };
                b += if digit < 8 { 0 } else { one };
            }
        });
        let (a0, a1) = (sum_bytes(a & 0x0f0f0f0f), sum_bytes(a >> 4 & 0x0f0f0f0f));
        let (b0, b1) = (sum_bytes(b & 0x0f0f0f0f), sum_bytes(b >> 4 & 0x0f0f0f0f));
        if lane < 16 {
            let word = if lane < 8 { if lane % 2 == 0 { a0 } else { a1 } }
                       else if lane % 2 == 0 { b0 } else { b1 };
            *bins.add(warp * 16 + lane) = word >> (lane % 8 / 2 * 8) & 255;
        }
        barrier();
        if id < 16 {
            let mut n = 0;
            unrolled!(w < 8, { n += *bins.add(w * 16 + id); });
            *counts.add(group * 16 + id) = n;
        }
        return;
    }
    if phase == 2 {
        // Reuse the histogram for one pair of counts per warp.
        let (mut higher, mut equal) = (0., 0.);
        unrolled!(i < 7, {
            let at = first + 32 * i;
            if at < tokens {
                let key = ordered(*scores.add(at));
                higher += if key > cut { 1. } else { 0. };
                equal += if key == cut { 1. } else { 0. };
            }
        });
        let (higher, equal) = (sum(higher), sum(equal));
        if lane == 0 {
            *counts.add(group * 16 + warp * 2) = higher as u32;
            *counts.add(group * 16 + warp * 2 + 1) = equal as u32;
        }
        return;
    }
    // Number of higher scores and ties before this warp. Ties are taken
    // from the lowest key numbers, exactly as with index_cut.
    let (mut higher, mut equal, mut i) = (0., 0., id);
    while i < group * 8 {
        higher += *counts.add(2 * i) as f32;
        equal += *counts.add(2 * i + 1) as f32;
        i += 256;
    }
    let mut higher = block_sum(higher, id) as u32;
    let mut equal = block_sum(equal, id) as u32;
    let mut w = 0;
    while w < warp {
        higher += *counts.add(group * 16 + 2 * w);
        equal += *counts.add(group * 16 + 2 * w + 1);
        w += 1;
    }
    let rank = *state.add(1);
    let mut before = higher + equal.min(rank);
    let mut i = first;
    while i < first + 224 {
        let key = if i < tokens { ordered(*scores.add(i)) } else { 0 };
        let tied = i < tokens && key == cut;
        let ties = prefix(if tied { 1. } else { 0. }, lane as u32);
        let take = i < tokens && (key > cut || (tied && equal + ties as u32 <= rank));
        let used = prefix(if take { 1. } else { 0. }, lane as u32);
        if take {
            let at = before + used as u32 - 1;
            if at < top { *out.add(row * top as usize + at as usize) = i as u32; }
        }
        before += subgroup::shuffle(used, 31) as u32;
        equal += subgroup::shuffle(ties, 31) as u32;
        i += 32;
    }
}

/// The highest cut, down to bit `least`, that at least `rank` scores reach. With `apart` 8 only the first eight of every 64
/// count. A block of 256 lanes shares the scores.
#[inline(always)]
unsafe fn reached(scores: *const f32, tokens: usize, apart: usize, rank: f32, least: u32, id: usize) -> u32 {
    let n = tokens / (8 * apart) * 8 + if apart == 1 { tokens % 8 } else { 0 };
    let (mut cut, mut shift) = (0u32, 30u32);
    loop {
        // Bits 30 and 31, then three at a time.
        let choices = if shift == 30 { 4 } else { 8 };
        let mut counts = [0f32; 8];
        let mut i = id;
        while i < n {
            let mut v = [0u32; 4];
            unrolled!(j < 4, {
                let s = i + 256 * j;
                if s < n { v[j] = ordered(*scores.add(s / 8 * 8 * apart + s % 8)); }
            });
            unrolled!(j < 4, {
                let there = i + 256 * j < n;
                unrolled!(c < 8, { if c > 0 && c < choices { counts[c] += if there && v[j] >= cut | (c as u32) << shift { 1. } else { 0. }; } });
            });
            i += 1024;
        }
        let mut best = 0;
        unrolled!(c < 8, { if c > 0 && c < choices && block_sum(counts[c], id) >= rank { best = c as u32; } });
        cut |= best << shift;
        if shift <= least { return cut; }
        shift -= 3;
    }
}

/// Candidates for `index_list` among many scores, so that it reads these few instead of all of them eight times. Phase 0, a block
/// per row: a cut from a sample that somewhat more than `top` scores should reach. Phases 1 and 2, a block per 1792 scores: which
/// do, as bits, and then these scores with their keys, in order, up to `room`. Phase 3, a block per row: the keys of the choice
/// among them. A row whose sample was misleading is searched as a whole instead, so that the choice never depends on it.
// SAFETY: Op::IndexList checks the scores, supplies `2 + groups + 56 * groups` words of `work` a row and `room` candidates a row,
// and runs the phases in order on one stream with 256 lanes a block. Writes are bounded by `room` and `top`.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_index_filter(
    scores: *const f32, work: *mut u32, found: *mut f32, keys: *mut u32, chosen: *const u32, out: *mut u32,
    tokens: u32, top: u32, room: u32, groups: u32, phase: u32,
) {
    let (block, id) = (group_id() as usize, local_id() as usize);
    let (tokens, top, room, groups) = (tokens as usize, top as usize, room as usize, groups as usize);
    let (lane, warp) = (id % 32, id / 32);
    let (row, group) = if phase == 0 || phase == 3 { (block, 0) } else { (block / groups, block % groups) };
    let scores = scores.add(row * tokens);
    let head = work.add(row * (2 + 57 * groups));
    let (counts, bits) = (head.add(2), head.add(2 + groups));
    if phase == 0 {
        let cut = reached(scores, tokens, 8, (top / 8 * 7 / 4) as f32, 15, id);
        if id == 0 { *head = cut; }
        return;
    }
    if phase == 1 {
        let (cut, first) = (*head, (group * 8 + warp) * 7);
        let mut n = 0;
        unrolled!(i < 7, {
            let at = (first + i) * 32 + lane;
            let word = sum_bytes(if at < tokens && ordered(*scores.add(at)) >= cut { 1 << lane } else { 0 });
            if lane == i { *bits.add(first + i) = word; }
            n += word.count_ones();
        });
        let n = block_sum(if lane == 0 { n as f32 } else { 0. }, id);
        if id == 0 { *counts.add(group) = n as u32; }
        return;
    }
    let (found, keys) = (found.add(row * room), keys.add(row * room));
    if phase == 2 {
        let (mut n, mut i) = (0u32, id);
        while i < group {
            n += *counts.add(i);
            i += 256;
        }
        let start = block_sum(n as f32, id) as usize;
        // Those of the warps before this one.
        let (mut n, mut i) = (0u32, lane);
        while i < warp * 7 {
            n += (*bits.add(group * 56 + i)).count_ones();
            i += 32;
        }
        let mut before = start + sum(n as f32) as usize;
        let first = (group * 8 + warp) * 7;
        unrolled!(i < 7, {
            let word = *bits.add(first + i);
            if word != 0 {
                let at = before + (word & ((1 << lane) - 1)).count_ones() as usize;
                if word >> lane & 1 == 1 && at < room {
                    let key = (first + i) * 32 + lane;
                    *found.add(at) = *scores.add(key);
                    *keys.add(at) = key as u32;
                }
                before += word.count_ones() as usize;
            }
        });
        if group + 1 == groups {
            let all = start + *counts.add(group) as usize;
            if id == 0 { *head.add(1) = all as u32; }
            let mut i = id;
            while i < room {
                if i >= all { *found.add(i) = f32::NEG_INFINITY; }
                i += 256;
            }
        }
        return;
    }
    let (all, out) = (*head.add(1) as usize, out.add(row * top));
    if all >= top && all <= room {
        let mut i = id;
        while i < top {
            *out.add(i) = *keys.add((*chosen.add(row * top + i) as usize).min(room - 1));
            i += 256;
        }
        return;
    }
    let cut = reached(scores, tokens, 1, top as f32, 0, id);
    let (mut n, mut i) = (0u32, id);
    while i < tokens {
        n += (ordered(*scores.add(i)) > cut) as u32;
        i += 256;
    }
    let mut left = top as f32 - block_sum(n as f32, id);
    if warp != 0 { return; }
    let (mut base, mut before) = (0, 0f32);
    while base < tokens && before < top as f32 {
        let at = base + lane;
        let v = if at < tokens { ordered(*scores.add(at)) } else { 0 };
        let tied = at < tokens && v == cut;
        let ties = prefix(if tied { 1. } else { 0. }, lane as u32);
        let take = at < tokens && (v > cut || tied && ties <= left);
        let used = prefix(if take { 1. } else { 0. }, lane as u32);
        let place = (before + used) as usize;
        if take && place <= top { *out.add(place - 1) = at as u32; }
        before += subgroup::shuffle(used, 31);
        left -= subgroup::shuffle(ties, 31);
        base += 32;
    }
}

// Keys and values are stored as `cpu::kv` describes. A format is its kind (0 F32, 1 F16, 2 uniform, 3 turbo) and eight
// times higher its bits. All widths are multiples of 32, so that a lane finds its value of each group on its own.

/// A code of `bits` bits, of 32 that fill `bits` words.
#[inline(always)]
unsafe fn code(p: *const u32, lane: u32, bits: u32) -> u32 {
    let at = lane * bits;
    let (word, shift) = ((at / 32) as usize, at % 32);
    let mut v = *p.add(word) >> shift;
    if shift + bits > 32 {
        v |= *p.add(word + 1) << (32 - shift);
    }
    v & ((1 << bits) - 1)
}
#[inline(always)]
unsafe fn put_codes(p: *mut u32, own: u32, lane: u32, bits: u32) {
    if bits == 8 {
        *(p as *mut u8).add(lane as usize) = own as u8;
        return;
    }
    if bits == 4 {
        let mut v = (own & 15) << (lane % 8 * 4);
        unrolled!(i < 3, {
            v |= subgroup::shuffle_down(f32::from_bits(v), 4 >> i).to_bits();
        });
        if lane % 8 == 0 { *p.add(lane as usize / 8) = v; }
        return;
    }
    let at = lane * bits;
    let mut word = 0;
    while word < bits {
        let from = word * 32;
        let mut v = 0;
        if at + bits > from && at < from + 32 {
            v = if at >= from { own << (at - from) } else { own >> (from - at) };
        }
        let mut d = 16;
        while d != 0 {
            v |= subgroup::shuffle_down(f32::from_bits(v), d).to_bits();
            d >>= 1;
        }
        if lane == 0 {
            *p.add(word as usize) = v;
        }
        word += 1;
    }
}
/// Bytes of a row.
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
/// Value `i` of a row, where `i % 32` is the lane.
#[inline(always)]
unsafe fn stored(row: *const u8, i: usize, format: u32, levels: *const f32) -> f32 {
    let (kind, bits) = (format & 255, format >> 8);
    if kind == 0 {
        return *(row as *const f32).add(i);
    }
    if kind == 1 {
        return half(row.add(2 * i));
    }
    let lane = (i % 32) as u32;
    if kind == 2 {
        let p = row.add(i / 32 * (4 + 4 * bits as usize)) as *const f32;
        let top = (1i32 << (bits - 1)) - 1;
        return *p * (code(p.add(1) as *const u32, lane, bits) as i32 - top) as f32;
    }
    let p = (row as *const u32).add(1 + i / 32 * bits as usize);
    *(row as *const f32) * *levels.add(code(p, lane, bits) as usize)
}
const TURBO4: u32 = 3 | (4 << 8);
const Q8: u32 = 2 | (8 << 8);

/// One lane's columns in a head of 32 * M values. The location of its code
/// within a group of 32 is the same in all M groups, including a split code.
#[inline(always)]
fn columns<const M: usize>(lane: usize, format: u32, word: impl Fn(usize) -> u32, level: impl Fn(usize) -> f32) -> [f32; M] {
    let mut values = [0.; M];
    if format == 0 {
        unrolled!(i < M, { values[i] = f32::from_bits(word(32 * i + lane)); });
    } else if format == 1 {
        unrolled!(i < M, {
            let pair = word(16 * i + lane / 2);
            values[i] = f16::from_bits((pair >> (16 * (lane % 2))) as u16) as f32;
        });
    } else {
        let bits = (format >> 8) as usize;
        let (at, shift) = (lane * bits / 32, lane * bits % 32);
        let uniform = format & 255 == 2;
        let stride = bits + uniform as usize;
        let scale = f32::from_bits(word(0));
        unrolled!(i < M, {
            let offset = 1 + i * stride + at;
            let mut code = word(offset) >> shift;
            if shift + bits > 32 { code |= word(offset + 1) << (32 - shift); }
            code &= (1 << bits) - 1;
            values[i] = if uniform {
                let top = (1 << (bits - 1)) - 1;
                f32::from_bits(word(i * stride)) * (code as i32 - top) as f32
            } else {
                scale * level(code as usize)
            };
        });
    }
    values
}

/// One word per lane covers a whole 256-value row. Exchange the words and
/// levels in registers so that lane i still sees values i, i+32, i+64, ...
#[inline(always)]
fn turbo4(word: u32, scale: f32, level: f32, lane: u32) -> [f32; 8] {
    let mut values = [0.; 8];
    unrolled!(i < 8, {
        let packed = subgroup::shuffle(f32::from_bits(word), 4 * i as u32 + lane / 8);
        let code = packed.to_bits() >> (lane % 8 * 4) & 15;
        values[i] = scale * subgroup::shuffle(level, code);
    });
    values
}
#[inline(always)]
fn sign(i: u32) -> f32 {
    let x = (i + 1).wrapping_mul(0x9E3779B9);
    let mut x = x ^ (x >> 15);
    x ^= x >> 16;
    x ^= x >> 8;
    x ^= x >> 4;
    x ^= x >> 2;
    x ^= x >> 1;
    if x & 1 == 0 { 1. } else { -1. }
}
/// The normalized Hadamard transform of `n` groups of 32 values.
#[inline(always)]
unsafe fn spread(v: &mut [f32; 8], n: usize, lane: u32) {
    let mut s = 1;
    while s < 32 {
        let mut i = 0;
        while i < n {
            let a = *v.get_unchecked(i);
            let o = subgroup::shuffle(a, lane ^ s);
            *v.get_unchecked_mut(i) = if lane & s == 0 { a + o } else { o - a };
            i += 1;
        }
        s <<= 1;
    }
    let mut s = 1;
    while s < n {
        let mut i = 0;
        while i < n {
            if i & s == 0 {
                let (a, b) = (*v.get_unchecked(i), *v.get_unchecked(i + s));
                *v.get_unchecked_mut(i) = a + b;
                *v.get_unchecked_mut(i + s) = a - b;
            }
            i += 1;
        }
        s <<= 1;
    }
    let scale = rsqrt_approx_f32(32. * n as f32);
    let mut i = 0;
    while i < n {
        *v.get_unchecked_mut(i) *= scale;
        i += 1;
    }
}
/// Rows into the basis of turbo rows, or `back`.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_kv_turn(x: *const f32, out: *mut f32, width: u32, back: u32) {
    let (lane, n) = (local_id(), width as usize / 32);
    let at = group_id() as usize * width as usize + lane as usize;
    let mut v = [0f32; 8];
    let mut i = 0;
    while i < n {
        let s = if back == 0 { sign(lane + 32 * i as u32) } else { 1. };
        *v.get_unchecked_mut(i) = *x.add(at + 32 * i) * s;
        i += 1;
    }
    spread(&mut v, n, lane);
    i = 0;
    while i < n {
        let s = if back != 0 { sign(lane + 32 * i as u32) } else { 1. };
        *out.add(at + 32 * i) = *v.get_unchecked(i) * s;
        i += 1;
    }
}
/// Stores rows in a format. One warp per row.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_kv_store(
    x: *const f32,
    out: *mut u8,
    levels: *const f32,
    width: u32,
    format: u32,
) {
    let (lane, block) = (local_id(), group_id() as usize);
    let (n, own, bits) = (width as usize / 32, lane as usize, format >> 8);
    let x = x.add(block * width as usize);
    let out = out.add(block * row_bytes(width as usize, format));
    let kind = format & 255;
    let mut i = 0;
    if kind < 2 {
        while i < n {
            let c = own + 32 * i;
            if kind == 0 {
                *(out as *mut f32).add(c) = *x.add(c);
            } else {
                *(out as *mut f16).add(c) = *x.add(c) as f16;
            }
            i += 1;
        }
        return;
    }
    if kind == 2 {
        let top = ((1i32 << (bits - 1)) - 1) as f32;
        while i < n {
            let v = *x.add(own + 32 * i);
            let mut peak = if v < 0. { -v } else { v };
            let mut d = 16;
            while d != 0 {
                let o = subgroup::shuffle_down(peak, d);
                if o > peak {
                    peak = o;
                }
                d >>= 1;
            }
            let step = subgroup::shuffle(peak, 0) / top;
            let p = out.add(i * (4 + 4 * bits as usize));
            // Rounds halves away from zero, as the CPU does.
            let r = if step > 0. { v * (1. / step) } else { 0. };
            let r = if r < 0. { -((0.5 - r) as i32) } else { (r + 0.5) as i32 };
            if lane == 0 {
                *(p as *mut f32) = step;
            }
            put_codes((p as *mut u32).add(1), (r + top as i32) as u32, lane, bits);
            i += 1;
        }
        return;
    }
    let mut v = [0f32; 8];
    let mut square = 0.;
    while i < n {
        let c = own + 32 * i;
        *v.get_unchecked_mut(i) = *x.add(c) * sign(c as u32);
        i += 1;
    }
    spread(&mut v, n, lane);
    i = 0;
    while i < n {
        let a = *v.get_unchecked(i);
        square += a * a;
        i += 1;
    }
    let square = sum(square);
    let inv = if square > 0. { rsqrt_approx_f32(square / width as f32) } else { 0. };
    let mut product = 0.;
    i = 0;
    let level = *levels.add((lane % (1 << bits)) as usize);
    let prev = subgroup::shuffle(level, lane.wrapping_sub(1) & 31);
    let mid = (prev + level) * 0.5;
    while i < n {
        let a = *v.get_unchecked(i);
        let mut c = 0;
        // The levels are sorted and all fit in a warp. A tie goes to the lower code.
        let mut step = 1u32 << (bits - 1);
        while step > 0 {
            if a * inv > subgroup::shuffle(mid, c + step) { c += step; }
            step >>= 1;
        }
        product += a * subgroup::shuffle(level, c);
        put_codes((out as *mut u32).add(1 + i * bits as usize), c, lane, bits);
        i += 1;
    }
    let product = sum(product);
    if lane == 0 {
        *(out as *mut f32) = if product > 0. { square / product } else { 0. };
    }
}

/// Index keys: the mean of `ratio` rows each, normed and turned to its position.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_index_pool(
    x: *const f32,
    gain: *const f32,
    angles: *const f32,
    out: *mut f32,
    width: u32,
    ratio: u32,
    dims: u32,
    eps: f32,
) {
    let (key, lane, n) = (group_id() as usize, local_id() as usize, width as usize);
    let x = x.add(key * ratio as usize * n);
    let mean = |i: usize| {
        let mut m = 0.;
        let mut r = 0;
        while r < ratio as usize {
            m += *x.add(r * n + i);
            r += 1;
        }
        m / ratio as f32
    };
    let mut squares = 0.;
    let mut i = lane;
    while i < n {
        let m = mean(i);
        squares += m * m;
        i += 32;
    }
    let scale = rsqrt_approx_f32(sum(squares) / width as f32 + eps);
    let angles = angles.add(key * dims as usize);
    i = lane;
    while i < n {
        *out.add(key * n + i) = turned(|i| mean(i) * scale * *gain.add(i), i, dims as usize, angles);
        i += 32;
    }
}
/// Value `i` after its pair, `dims / 2` apart, turned. `angles` has a cosine and a sine a pair.
#[inline(always)]
unsafe fn turned(x: impl Fn(usize) -> f32, i: usize, dims: usize, angles: *const f32) -> f32 {
    let h = dims / 2;
    if i < h {
        x(i) * *angles.add(2 * i) - x(i + h) * *angles.add(2 * i + 1)
    } else if i < dims {
        x(i) * *angles.add(2 * (i - h)) + x(i - h) * *angles.add(2 * (i - h) + 1)
    } else {
        x(i)
    }
}
/// Rotary positions of `each` vectors a row.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_rotate(
    x: *const f32,
    angles: *const f32,
    out: *mut f32,
    width: u32,
    each: u32,
    dims: u32,
) {
    let (block, n) = (group_id(), width as usize);
    let angles = angles.add((block / each * dims) as usize);
    let x = x.add(block as usize * n);
    let mut i = local_id() as usize;
    while i < n {
        *out.add(block as usize * n + i) = turned(|i| *x.add(i), i, dims as usize, angles);
        i += 32;
    }
}

/// Causal attention of several rows, many query heads over fewer key and value heads. With `sparse`, a row reads the
/// tokens of the keys that `index_cut` kept, and those that no complete key stands for. `held`: how many keys there were
/// when an earlier row chose for this one, or `u32::MAX`. With several `parts`, each warp reads its share of the tokens
/// and leaves its sums to `attend_join`: the largest score, the sum of the weights beside it, and the values.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_attend_rows(
    q: *const f32,
    k: *const u8,
    v: *const u8,
    k_levels: *const f32,
    v_levels: *const f32,
    scores: *const f32,
    cuts: *const u32,
    out: *mut f32,
    width: u32,
    heads: u32,
    kv_heads: u32,
    k_format: u32,
    v_format: u32,
    start: u32,
    count: u32,
    ratio: u32,
    held: u32,
    sparse: u32,
    parts: u32,
) {
    let (block, part) = (group_id() / parts, group_id() % parts);
    let row = block / heads;
    let own = (block % heads / (heads / kv_heads)) as usize;
    let n = width as usize;
    let lane = local_id() as usize;
    let q = q.add(block as usize * n);
    let scale = rsqrt_approx_f32(width as f32);
    let (k_size, v_size) = (row_bytes(n, k_format), row_bytes(n, v_format));
    let visible = start + row + 1;
    // Mode 2 has count selected key numbers per row instead of a score cutoff.
    let seen = if sparse == 2 { count.min(visible) } else { visible };
    let (cut, last) = if sparse == 1 {
        (*cuts.add(2 * row as usize), *cuts.add(2 * row as usize + 1))
    } else {
        (0, 0)
    };
    let done = if sparse != 1 {
        0
    } else if held != u32::MAX {
        held
    } else {
        seen / ratio
    };
    let mut acc = [0f32; 8];
    let mut peak = f32::NEG_INFINITY;
    let mut total = 0.;
    // Shares start with a key.
    let share = visible.div_ceil(parts).div_ceil(ratio) * ratio;
    // Keep each partial sum on precisely the same tokens as the scored path.
    let boundary = |token: u32| {
        if token >= visible { return seen; }
        if sparse != 2 || token == 0 { return token; }
        let (mut lo, mut hi) = (0, seen);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if *cuts.add((row * count + mid) as usize) < token { lo = mid + 1; }
            else { hi = mid; }
        }
        lo
    };
    let mut t = boundary(part * share);
    let end = boundary((part + 1) * share);
    if sparse == 2 && n == 256 {
        // A whole head stays in registers across the selected rows.
        let turbo = k_format == TURBO4 && v_format == TURBO4;
        let (kl, vl) = if turbo { (*k_levels.add(lane % 16), *v_levels.add(lane % 16)) } else { (0., 0.) };
        let read = |p: *const u8, format: u32, levels: *const f32, level: f32| {
            if turbo {
                return turbo4(*(p as *const u32).add(1 + lane), *(p as *const f32), level, lane as u32);
            }
            if format != Q8 {
                return columns(lane, format, |i| *(p as *const u32).add(i), |i| *levels.add(i));
            }
            // Eight groups of one scale followed by 32 bytes. Keep the same
            // lane for each column as the generic, strided attention loop.
            let mut row = [0.; 8];
            unrolled!(i < 8, {
                let group = p.add(i * 36);
                row[i] = *(group as *const f32) * (*group.add(4 + lane) as i32 - 127) as f32;
            });
            row
        };
        let (mut query, mut values) = ([0.; 8], [0.; 8]);
        unrolled!(i < 8, { query[i] = *q.add(lane + 32 * i); });
        while t < end {
            let token = (*cuts.add((row * count + t) as usize)).min(visible - 1);
            let at = token as usize * kv_heads as usize + own;
            let keys = read(k.add(at * k_size), k_format, k_levels, kl);
            let vals = read(v.add(at * v_size), v_format, v_levels, vl);
            let mut dot = 0.;
            unrolled!(i < 8, { dot += query[i] * keys[i]; });
            let score = sum(dot) * scale;
            let next = if score > peak { score } else { peak };
            let (old, new) = (exp(peak - next), exp(score - next));
            total = total * old + new;
            peak = next;
            unrolled!(i < 8, { values[i] = values[i] * old + new * vals[i]; });
            t += 1;
        }
        acc = values;
    }
    while t < end {
        if t < done * ratio && t % ratio == 0 {
            let key = t / ratio;
            let s = ordered(*scores.add((row * count + key) as usize));
            if s < cut || (s == cut && key > last) {
                t += ratio;
                continue;
            }
        }
        // SAFETY: lists have count entries per row. Even a bad entry cannot
        // make the attention read beyond the visible portion of the cache.
        let token = if sparse == 2 { (*cuts.add((row * count + t) as usize)).min(visible - 1) } else { t };
        let at = token as usize * kv_heads as usize + own;
        let (key, value) = (k.add(at * k_size), v.add(at * v_size));
        let mut dot = 0.;
        let mut i = lane;
        while i < n {
            dot += *q.add(i) * stored(key, i, k_format, k_levels);
            i += 32;
        }
        let score = sum(dot) * scale;
        let next = if score > peak { score } else { peak };
        let old = exp(peak - next);
        let new = exp(score - next);
        total = total * old + new;
        peak = next;
        i = lane;
        while i < n {
            let a = acc.get_unchecked_mut(i / 32);
            *a = *a * old + new * stored(value, i, v_format, v_levels);
            i += 32;
        }
        t += 1;
    }
    let mut i = lane;
    if parts == 1 {
        let out = out.add(block as usize * n);
        while i < n {
            *out.add(i) = *acc.get_unchecked(i / 32) / total;
            i += 32;
        }
        return;
    }
    let out = out.add(group_id() as usize * (n + 2));
    while i < n {
        *out.add(2 + i) = *acc.get_unchecked(i / 32);
        i += 32;
    }
    if lane == 0 {
        *out = peak;
        *out.add(1) = total;
    }
}
static mut SHARES: SharedArray<f32, { 4096 + 64 }> = SharedArray::UNINIT;

/// The entries of a list of `count` tokens without those at its end that stand for none, which lists of groups may have: they
/// are not among the `visible` ones.
#[inline(always)]
unsafe fn listed(list: *const u32, mut count: u32, visible: u32) -> u32 {
    while count > 0 && *list.add(count as usize - 1) >= visible {
        count -= 1;
    }
    count
}
/// `attend_rows` for a few rows. A block makes a head of a row. Its warps take turns with the tokens, four at a time, and add
/// up what they found, as `attend_rows` does with several `parts`. For heads of 32, 64, 128 or 256 values, with `warps * width` up to 4096 and no less than `width` lanes.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_attend_few(
    q: *const f32, k: *const u8, v: *const u8, k_levels: *const f32, v_levels: *const f32, scores: *const f32, cuts: *const u32,
    out: *mut f32, width: u32, heads: u32, kv_heads: u32, k_format: u32, v_format: u32, start: u32, count: u32, ratio: u32,
    held: u32, sparse: u32, warps: u32, parts: u32,
) {
    few_of::<2>(width, &Few { q, k, v, levels: [k_levels, v_levels], formats: [k_format, v_format], scores, cuts, out, heads, kv_heads, start, count, ratio, held, sparse, warps, parts, first: 0 })
}
#[inline(always)]
unsafe fn few_of<const BATCH: usize>(width: u32, x: &Few) {
    // Apart, so that neither way of finding keys holds registers for the other.
    if x.sparse == 2 { few_as::<BATCH, true>(width, x) } else { few_as::<BATCH, false>(width, x) }
}
#[inline(always)]
unsafe fn few_as<const BATCH: usize, const LIST: bool>(width: u32, x: &Few) {
    let both = |format: u32| x.formats[0] == format && x.formats[1] == format;
    if width == 256 && both(TURBO4) { return few::<8, 3, BATCH, LIST>(x); }
    match (width, both(Q8), both(1)) {
        (128, true, _) => few::<4, 2, BATCH, LIST>(x),
        (256, true, _) => few::<8, 2, BATCH, LIST>(x),
        (64, _, true) => few::<2, 1, BATCH, LIST>(x),
        (128, _, true) => few::<4, 1, BATCH, LIST>(x),
        (256, _, true) => few::<8, 1, BATCH, LIST>(x),
        (32, ..) => few::<1, 0, BATCH, LIST>(x),
        (64, ..) => few::<2, 0, BATCH, LIST>(x),
        (128, ..) => few::<4, 0, BATCH, LIST>(x),
        (256, ..) => few::<8, 0, BATCH, LIST>(x),
        _ => {}
    }
}
struct Few {
    q: *const f32,
    k: *const u8,
    v: *const u8,
    levels: [*const f32; 2],
    formats: [u32; 2],
    scores: *const f32,
    cuts: *const u32,
    out: *mut f32,
    heads: u32,
    kv_heads: u32,
    start: u32,
    count: u32,
    ratio: u32,
    held: u32,
    sparse: u32,
    warps: u32,
    parts: u32,
    /// The first row of its sequence.
    first: u32,
}
/// What `Few` has of its own in each sequence of a pass. As `Part` in `src/gpu/ops.rs`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Own {
    k: *const u8,
    v: *const u8,
    scores: *const f32,
    cuts: *const u32,
    start: u32,
    count: u32,
    held: u32,
    sparse: u32,
    first: u32,
    rows: u32,
}
/// The sequence of row `row`.
#[inline(always)]
unsafe fn own(all: *const Own, n: u32, row: u32) -> Own {
    let mut i = 0;
    while i + 1 < n && row >= (*all.add(i as usize)).first + (*all.add(i as usize)).rows {
        i += 1;
    }
    *all.add(i as usize)
}
/// `attend_few` for rows of `n` sequences.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_attend_few_spans(
    all: *const Own, n: u32, q: *const f32, k_levels: *const f32, v_levels: *const f32, out: *mut f32, width: u32, heads: u32,
    kv_heads: u32, k_format: u32, v_format: u32, ratio: u32, warps: u32, parts: u32,
) {
    let row = group_id() / parts / heads;
    let Own { k, v, scores, cuts, start, count, held, sparse, first, .. } = own(all, n, row);
    // Two keys at a time, as a block of 16 warps has 128 registers a lane.
    few_of::<2>(width, &Few { q, k, v, levels: [k_levels, v_levels], formats: [k_format, v_format], scores, cuts, out, heads, kv_heads, start, count, ratio, held, sparse, warps, parts, first })
}
/// `attend_shared` for rows of `n` sequences.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_attend_shared_spans(
    all: *const Own, n: u32, q: *const f32, k_levels: *const f32, v_levels: *const f32, out: *mut f32, width: u32, heads: u32,
    kv_heads: u32, k_format: u32, v_format: u32, ratio: u32, warps: u32, parts: u32,
) {
    let row = group_id() / parts / (heads / if width == 256 { 4 } else { 8 });
    let Own { k, v, scores, cuts, start, count, held, sparse, first, .. } = own(all, n, row);
    shared_of(width, &Few { q, k, v, levels: [k_levels, v_levels], formats: [k_format, v_format], scores, cuts, out, heads, kv_heads, start, count, ratio, held, sparse, warps, parts, first })
}
/// A warp reads the list in groups of 32. Match the original turn by token
/// number, preserving both the order and grouping of the partial sums.
#[inline(always)]
fn selected(limit: u32, lane: u32, turn: u32, turns: u32, load: impl Fn(u32) -> u32) -> impl FnMut() -> u32 {
    let (mut from, mut mask, mut key) = (0, 0u32, 0u32);
    move || {
        while mask == 0 && from < limit {
            let j = from + lane;
            key = if j < limit { load(j) } else { 0 };
            mask = sum_bytes(if j < limit && key % turns == turn { 1 << lane } else { 0 });
            from += 32;
        }
        if mask == 0 { return u32::MAX; }
        let value = subgroup::shuffle(f32::from_bits(key), mask.trailing_zeros()).to_bits();
        mask &= mask - 1;
        value
    }
}

/// `M` values a lane. For half floats (1) and Q8 (2) a lane has neighbours.
/// For Turbo4 (3) and the general reader (0) its values are 32 apart.
#[inline(always)]
unsafe fn few<const M: usize, const PACKED: u32, const BATCH: usize, const LIST: bool>(x: &Few) {
    let (block, id) = (group_id() / x.parts, local_id());
    let (lane, warp, warps, n) = (id as usize % 32, id / 32, x.warps, 32 * M);
    let (row, own) = (block / x.heads - x.first, block % x.heads / (x.heads / x.kv_heads));
    let place = |i: usize| if PACKED == 1 || PACKED == 2 { M * lane + i } else { lane + 32 * i };
    let part = |p: *const u8, which: usize| {
        let mut v = [0f32; M];
        if PACKED == 1 {
            let at = (p as *const u32).add(M * lane / 2);
            let mut words = [0u32; 4];
            unrolled!(w < M / 2, { words[w] = *at.add(w); });
            unrolled!(i < M, { v[i] = f16::from_bits((words[i / 2] >> (16 * (i % 2))) as u16) as f32; });
        } else if PACKED == 2 {
            let group = p.add(M * lane / 32 * 36);
            let (step, codes) = (*(group as *const f32), (group as *const u32).add(1 + M * lane % 32 / 4));
            let mut words = [0u32; 2];
            unrolled!(w < M / 4, { words[w] = *codes.add(w); });
            unrolled!(i < M, { v[i] = step * ((words[i / 4] >> (8 * (i % 4)) & 255) as i32 - 127) as f32; });
        } else {
            let format = if PACKED == 3 { TURBO4 } else { x.formats[which] };
            v = columns(lane, format, |i| *(p as *const u32).add(i), |i| *x.levels[which].add(i));
        }
        v
    };
    let mut query = [0f32; M];
    unrolled!(i < M, { query[i] = *x.q.add(block as usize * n + place(i)); });
    let scale = rsqrt_approx_f32(n as f32);
    let (k_size, v_size) = (row_bytes(n, x.formats[0]), row_bytes(n, x.formats[1]));
    let visible = x.start + row + 1;
    let seen = if LIST { listed(x.cuts.add((row * x.count) as usize), x.count.min(visible), visible) } else { visible };
    let (cut, last) = if !LIST && x.sparse == 1 { (*x.cuts.add(2 * row as usize), *x.cuts.add(2 * row as usize + 1)) } else { (0, 0) };
    let done = if LIST || x.sparse != 1 { 0 } else if x.held != u32::MAX { x.held } else { seen / x.ratio };

    let (mut acc, mut peak, mut total) = ([0f32; M], f32::NEG_INFINITY, 0.);
    // The warps of all parts take turns.
    let turns = warps * x.parts;
    let turn = group_id() % x.parts * warps + warp;
    let mut next = selected(seen, lane as u32, turn, turns, |j| {
        (*x.cuts.add((row * x.count + j) as usize)).min(visible - 1)
    });
    let mut from = if LIST { 0 } else { turn };
    while from < seen {
        let (mut positions, mut wanted, mut any) = ([0; BATCH], [false; BATCH], false);
        if LIST {
            unrolled!(i < BATCH, {
                let t = next();
                if t != u32::MAX {
                    positions[i] = t;
                    wanted[i] = true;
                    any = true;
                } else { from = seen; }
            });
        } else {
            unrolled!(i < BATCH, {
                let t = from + i as u32 * turns;
                wanted[i] = t < seen;
                if wanted[i] && t < done * x.ratio {
                    let key = t / x.ratio;
                    let s = ordered(*x.scores.add((row * x.count + key) as usize));
                    wanted[i] = s > cut || s == cut && key <= last;
                }
                positions[i] = if wanted[i] { t } else { from };
                any |= wanted[i];
            });
            from += BATCH as u32 * turns;
        }
        if any {
            let (mut keys, mut values) = ([[0f32; M]; BATCH], [[0f32; M]; BATCH]);
            unrolled!(i < BATCH, {
                let at = (positions[i] * x.kv_heads + own) as usize;
                keys[i] = part(x.k.add(at * k_size), 0);
                values[i] = part(x.v.add(at * v_size), 1);
            });
            unrolled!(i < BATCH, {
                let mut dot = 0.;
                unrolled!(c < M, { dot += query[c] * keys[i][c]; });
                let score = if wanted[i] { sum(dot) * scale } else { f32::NEG_INFINITY };
                if wanted[i] {
                    let next = if score > peak { score } else { peak };
                    let (old, new) = (exp(peak - next), exp(score - next));
                    total = total * old + new;
                    peak = next;
                    unrolled!(c < M, { acc[c] = acc[c] * old + new * values[i][c]; });
                }
            });
        }
    }
    let shares = (*(&raw mut SHARES)).as_mut_ptr();
    let (sums, ends) = (shares.add(64), warp as usize * n);
    unrolled!(c < M, { *sums.add(ends + place(c)) = acc[c]; });
    // All lanes of a warp write the same.
    *shares.add(2 * warp as usize) = peak;
    *shares.add(2 * warp as usize + 1) = total;
    barrier();
    if (id as usize) < n {
        let (mut peak, mut w) = (f32::NEG_INFINITY, 0);
        while w < warps as usize {
            let p = *shares.add(2 * w);
            peak = if p > peak { p } else { peak };
            w += 1;
        }
        let (mut value, mut total) = (0., 0.);
        w = 0;
        while w < warps as usize {
            // A warp without tokens has no weights.
            let all = *shares.add(2 * w + 1);
            if all > 0. {
                let share = exp(*shares.add(2 * w) - peak);
                total += share * all;
                value += share * *sums.add(w * n + id as usize);
            }
            w += 1;
        }
        if x.parts == 1 {
            *x.out.add(block as usize * n + id as usize) = value / total;
        } else {
            let out = x.out.add(group_id() as usize * (n + 2));
            *out.add(2 + id as usize) = value;
            if id == 0 {
                *out = peak;
                *out.add(1) = total;
            }
        }
    }
}
static mut HEADS: SharedArray<f32, { 8 * 8 * (128 + 2) }, 16> = SharedArray::UNINIT;

/// `attend_rows` for a few rows of heads that share keys and values, eight heads a block, or four of 256 values, so that these
/// are read once for all of them. The warps of all `parts` take turns with the tokens. For heads of 32, 64, 128 or 256 values.
/// Keys and values are floats: `attend_few` is faster for the other formats.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_attend_shared(
    q: *const f32, k: *const u8, v: *const u8, k_levels: *const f32, v_levels: *const f32, scores: *const f32, cuts: *const u32,
    out: *mut f32, width: u32, heads: u32, kv_heads: u32, k_format: u32, v_format: u32, start: u32, count: u32, ratio: u32,
    held: u32, sparse: u32, parts: u32,
) {
    shared_of(width, &Few { q, k, v, levels: [k_levels, v_levels], formats: [k_format, v_format], scores, cuts, out, heads, kv_heads, start, count, ratio, held, sparse, warps: parts, parts, first: 0 })
}
#[inline(always)]
unsafe fn shared_of(width: u32, x: &Few) {
    match width {
        32 => shared::<8, 8>(x),
        64 => shared::<8, 16>(x),
        128 => shared::<8, 32>(x),
        256 => shared::<4, 32>(x),
        _ => {}
    }
}
/// `H` heads a block and `D` values a lane.
#[inline(always)]
unsafe fn shared<const H: usize, const D: usize>(x: &Few) {
    let (id, n, parts) = (local_id() as usize, 32 / H * D, x.parts);
    let (block, part) = (group_id() / parts, group_id() % parts);
    let groups = x.heads / H as u32;
    // `on` counts the rows of the pass, `row` those of the sequence.
    let (on, first) = (block / groups, block % groups * H as u32);
    let row = on - x.first;
    let own = first / (x.heads / x.kv_heads);
    let lanes = 32 / H;
    let (lane, warp, head) = (id % 32, id / 32, id % 32 / lanes);
    // The lanes of a head read neighbours, four values each, so that a load takes whole cache lines.
    let spot = |c: usize| c / 4 * 4 * lanes + lane % lanes * 4 + c % 4;
    let read = |p: *const u8| {
        let mut v = [0f32; D];
        each!(I < 8, { if 4 * I < D {
            let four = (*((p as *const f32).add(spot(4 * I)) as *const Four)).0;
            unrolled!(j < 4, { v[4 * I % D + j] = four[j]; });
        } });
        v
    };
    let mut query = [0f32; D];
    let q = x.q.add((on * x.heads + first) as usize * n + head * n);
    each!(I < 32, { if I < D { query[I % D] = *q.add(spot(I)); } });
    let scale = rsqrt_approx_f32(n as f32);
    let size = 4 * n;
    let seen = x.start + row + 1;
    let (cut, last) = if x.sparse == 1 { (*x.cuts.add(2 * row as usize), *x.cuts.add(2 * row as usize + 1)) } else { (0, 0) };
    let done = if x.sparse != 1 { 0 } else if x.held != u32::MAX { x.held } else { seen / x.ratio };

    let (mut acc, mut peak, mut total) = ([0f32; D], f32::NEG_INFINITY, 0.);
    let (stride, turn) = (8 * parts, 8 * part + warp as u32);
    let limit = if x.sparse == 2 { listed(x.cuts.add((row * x.count) as usize), x.count.min(seen), seen) } else { 0 };
    let mut next = selected(limit, lane as u32, turn, stride, |j| {
        (*x.cuts.add((row * x.count + j) as usize)).min(seen - 1)
    });
    let mut token = if x.sparse == 2 { next() } else { 0 };
    let mut from = turn;
    while from < seen && token != u32::MAX {
        let mut left = if x.sparse == 2 {
            // Recreate each nonempty group so that a pair never spans two
            // groups and rounds differently from the score-based kernel.
            let group = token / stride / 32;
            from = group * 32 * stride + turn;
            let mut bits = 0;
            while token != u32::MAX && token / stride / 32 == group {
                bits |= 1 << (token / stride % 32);
                token = next();
            }
            bits
        } else {
            let own_token = from + lane as u32 * stride;
            let mut wanted = own_token < seen;
            if wanted && own_token < done * x.ratio {
                let key = own_token / x.ratio;
                let s = ordered(*x.scores.add((row * x.count + key) as usize));
                wanted = s > cut || s == cut && key <= last;
            }
            sum_bytes(if wanted { 1 << lane } else { 0 })
        };
        while left != 0 {
            // Two at a time, so that their loads are on their way together. The second may be missing.
            let a = left.trailing_zeros();
            left &= left - 1;
            let two = left != 0;
            let b = if two { left.trailing_zeros() } else { a };
            left &= left.wrapping_sub(1);
            let at = |t: u32| ((from + t * stride) * x.kv_heads + own) as usize;
            let keys = [read(x.k.add(at(a) * size)), read(x.k.add(at(b) * size))];
            let mut dots = [0f32; 2];
            each!(I < 32, { if I < D {
                dots[0] += query[I % D] * keys[0][I % D];
                dots[1] += query[I % D] * keys[1][I % D];
            } });
            unrolled!(i < 2, {
                let mut dot = dots[i];
                dot += subgroup::shuffle(dot, lane as u32 ^ 1);
                dot += subgroup::shuffle(dot, lane as u32 ^ 2);
                if H == 4 {
                    dot += subgroup::shuffle(dot, lane as u32 ^ 4);
                }
                dots[i] = dot * scale;
            });
            let second = if two { dots[1] } else { f32::NEG_INFINITY };
            let mut next = if dots[0] > peak { dots[0] } else { peak };
            next = if second > next { second } else { next };
            let (old, new, more) = (exp(peak - next), exp(dots[0] - next), exp(second - next));
            total = total * old + new + more;
            peak = next;
            // Only now, as a lane has no registers for these beside the keys.
            let values = [read(x.v.add(at(a) * size)), read(x.v.add(at(b) * size))];
            each!(I < 32, { if I < D { acc[I % D] = acc[I % D] * old + new * values[0][I % D] + more * values[1][I % D]; } });
        }
        from += 32 * stride;
    }
    // For each warp and head: the largest score, the sum of the weights beside it, and the values.
    let shares = (*(&raw mut HEADS)).as_mut_ptr();
    let place = |warp: usize, head: usize| shares.add((H * warp + head) * (n + 2));
    let mine = place(warp, head);
    if lane % lanes == 0 {
        *mine = peak;
        *mine.add(1) = total;
    }
    each!(I < 32, { if I < D { *mine.add(2 + spot(I)) = acc[I % D]; } });
    barrier();
    let mut i = id;
    while i < H * n {
        let (head, i_in) = (i / n, i % n);
        let mut peak = f32::NEG_INFINITY;
        unrolled!(w < 8, { let p = *place(w, head); peak = if p > peak { p } else { peak }; });
        let (mut value, mut total) = (0., 0.);
        unrolled!(w < 8, {
            // A warp without tokens has no weights.
            let p = place(w, head);
            if *p.add(1) > 0. {
                let share = exp(*p - peak);
                total += share * *p.add(1);
                value += share * *p.add(2 + i_in);
            }
        });
        let result = (on * x.heads + first) as usize + head;
        if parts == 1 {
            *x.out.add(result * n + i_in) = value / total;
        } else {
            let out = x.out.add((result * parts as usize + part as usize) * (n + 2));
            *out.add(2 + i_in) = value;
            if i_in == 0 {
                *out = peak;
                *out.add(1) = total;
            }
        }
        i += 256;
    }
}
/// The rows of `attend_rows` from their parts.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_attend_join(
    x: *const f32, ends: *const f32, out: *mut f32, width: u32, parts: u32, row: u32, part: u32, row_ends: u32, part_ends: u32,
) {
    let (block, n, parts) = (group_id() as usize, width as usize, parts as usize);
    let lane = local_id() as usize;
    let (part, part_ends) = (part as usize, part_ends as usize);
    let (x, ends) = (x.add(block * row as usize), ends.add(block * row_ends as usize));
    let mut peak = f32::NEG_INFINITY;
    let mut p = lane;
    while p < parts {
        let v = *ends.add(p * part_ends);
        peak = if v > peak { v } else { peak };
        p += 32;
    }
    let mut apart = 1;
    while apart < 32 {
        let v = subgroup::shuffle(peak, lane as u32 ^ apart);
        peak = if v > peak { v } else { peak };
        apart *= 2;
    }
    let mut acc = [0f32; 8];
    let mut total = 0.;
    p = 0;
    while p < parts {
        let (x, ends) = (x.add(p * part), ends.add(p * part_ends));
        // A part without tokens has no weights.
        if *ends.add(1) > 0. {
            let share = exp(*ends - peak);
            total += *ends.add(1) * share;
            let mut i = lane;
            while i < n {
                *acc.get_unchecked_mut(i / 32) += *x.add(i) * share;
                i += 32;
            }
        }
        p += 1;
    }
    let mut i = lane;
    while i < n {
        *out.add(block * n + i) = *acc.get_unchecked(i / 32) / total;
        i += 32;
    }
}

/// Keys and values of head `own` of `tokens` tokens as the matrices of two products: `[token][value]` for the keys, over the root of the
/// width, and `[value][token]` for the values. Tokens up to `cols` are zero.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_kv_sheets(
    k: *const u8,
    v: *const u8,
    k_levels: *const f32,
    v_levels: *const f32,
    keys: *mut f32,
    values: *mut f32,
    width: u32,
    tokens: u32,
    cols: u32,
    k_format: u32,
    v_format: u32,
    kv_heads: u32,
    own: u32,
) {
    let (t, n, cols) = (group_id() as usize, width as usize, cols as usize);
    let scale = rsqrt_approx_f32(width as f32);
    let at = t * kv_heads as usize + own as usize;
    let (k, v) = (k.add(at * row_bytes(n, k_format)), v.add(at * row_bytes(n, v_format)));
    let mut i = local_id() as usize;
    while i < n {
        let (mut key, mut value) = (0., 0.);
        if t < tokens as usize {
            key = stored(k, i, k_format, k_levels) * scale;
            value = stored(v, i, v_format, v_levels);
        }
        *keys.add(t * n + i) = key;
        *values.add(i * cols + t) = value;
        i += 32;
    }
}
/// The softmax of each row of `s`, `[row][head][token]`, over the tokens that `attend_rows` would read. The others get
/// zero. The first row is row `first` of `scores` and `cuts`. The columns are the tokens after the first `skip`. With `ends`, which
/// gets the largest score and the sum of the weights beside it for each row, they are only some of what the rows see, and the
/// weights stay as they are for `attend_join`.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_attend_weights(
    s: *mut f32,
    scores: *const f32,
    cuts: *const u32,
    heads: u32,
    cols: u32,
    start: u32,
    first: u32,
    count: u32,
    ratio: u32,
    sparse: u32,
    window: u32,
    skip: u32,
    ends: *mut f32,
) {
    let block = group_id();
    let row = first + block / heads;
    let (s, lane) = (s.add(block as usize * cols as usize), local_id());
    let whole = start + row + 1;
    // Columns that the row sees. None if all of them come after its token.
    let seen = if whole > skip { whole - skip } else { 0 };
    let seen = if seen > cols { cols } else { seen };
    // Tokens before this one are out of sight.
    let low = if whole > skip.saturating_add(window) { whole - skip - window } else { 0 };
    let (cut, last, done) = if sparse != 0 {
        (*cuts.add(2 * row as usize), *cuts.add(2 * row as usize + 1), whole / ratio)
    } else {
        (0, 0, 0)
    };
    let scores = scores.add(row as usize * count as usize);
    let reads = |t: u32| {
        let key = (skip + t) / ratio;
        if key >= done {
            return true;
        }
        let x = ordered(*scores.add(key as usize));
        x > cut || (x == cut && key <= last)
    };
    let mut peak = f32::NEG_INFINITY;
    let mut t = lane;
    while t < seen {
        let x = *s.add(t as usize);
        if x > peak && t >= low && reads(t) {
            peak = x;
        }
        t += 32;
    }
    let mut stride = 1;
    while stride < 32 {
        let other = subgroup::shuffle(peak, lane ^ stride);
        peak = if other > peak { other } else { peak };
        stride *= 2;
    }
    let mut total = 0.;
    t = lane;
    while t < cols {
        let p = s.add(t as usize);
        let x = if t < seen && t >= low && reads(t) { exp(*p - peak) } else { 0. };
        total += x;
        *p = x;
        t += 32;
    }
    let total = sum(total);
    if !ends.is_null() {
        if lane < 2 { *ends.add(2 * block as usize + lane as usize) = if lane == 0 { peak } else { total }; }
        return;
    }
    let part = 1. / total;
    t = lane;
    while t < seen {
        *s.add(t as usize) *= part;
        t += 32;
    }
}

// ---- Gated residual streams ---------------------------------------------
// Streams are [stream][row][value], rows of them [row][stream][value].


/// Every stream of every row with its own norm, as rows. Eight warps share a stream of a row.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_streams_norm(
    x: *const f32,
    gain: *const f32,
    out: *mut f32,
    width: u32,
    rows: u32,
    streams: u32,
    eps: f32,
    rounded: *mut u8,
) {
    let (block, n) = (group_id(), width as usize);
    let (row, s) = (block / streams, block % streams);
    let x = x.add((s * rows + row) as usize * n);
    let (gain, out, first, all) = (gain.add(s as usize * n), out.add(block as usize * n), block as usize * n, (streams * rows) as usize * n);
    let id = local_id() as usize;
    // Up to 2048 values stay in registers, eight a lane.
    let mut v = [0.; 8];
    let (mut squares, mut i) = (0., id);
    while i < n {
        each!(J < 8, { v[J] = if i + 256 * J < n { *x.add(i + 256 * J) } else { 0. }; });
        each!(J < 8, { squares += v[J] * v[J]; });
        i += 2048;
    }
    let scale = rsqrt_approx_f32(block_sum(squares, id) / width as f32 + eps);
    i = id;
    while i < n {
        if n > 2048 {
            each!(J < 8, { v[J] = if i + 256 * J < n { *x.add(i + 256 * J) } else { 0. }; });
        }
        each!(J < 8, {
            if i + 256 * J < n {
                let y = v[J] * scale * *gain.add(i + 256 * J);
                *out.add(i + 256 * J) = y;
                round(y, first + i + 256 * J, all, rounded);
            }
        });
        i += 2048;
    }
}
/// 0: `rows` = `streams`. 1: `streams` = `rows`. 2: `streams` += `rows`.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_streams_rows(
    x: *mut f32,
    y: *mut f32,
    width: u32,
    rows: u32,
    streams: u32,
    mode: u32,
) {
    let bands = width.div_ceil(32);
    let block = group_id();
    let i = block % bands * 32 + local_id();
    if i >= width {
        return;
    }
    let (row, s) = (block / bands / streams, block / bands % streams);
    let x = x.add((s * rows + row) as usize * width as usize + i as usize);
    let y = y.add((row * streams + s) as usize * width as usize + i as usize);
    if mode == 0 {
        *y = *x;
    } else if mode == 1 {
        *x = *y;
    } else {
        *x += *y;
    }
}
/// The mean over the streams of `sigmoid(gates) * x`, both as rows.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_gated_mean(
    x: *const f32,
    gates: *const f32,
    out: *mut f32,
    width: u32,
    streams: u32,
    n: u32,
    rounded: *mut u8,
) {
    let bands = width.div_ceil(32);
    let block = group_id();
    let i = block % bands * 32 + local_id();
    if i >= width {
        return;
    }
    let row = (block / bands) as usize;
    let mut total = 0.;
    let mut s = 0;
    let at = |s: usize| (row * streams as usize + s) * width as usize + i as usize;
    // Loads that are on their way together.
    while s + 4 <= streams as usize {
        let (mut v, mut g) = ([0.; 4], [0.; 4]);
        each!(J < 4, { v[J] = *x.add(at(s + J)); g[J] = *gates.add(at(s + J)); });
        each!(J < 4, { total += sigmoid(g[J]) * v[J]; });
        s += 4;
    }
    while s < streams as usize {
        total += sigmoid(*gates.add(at(s))) * *x.add(at(s));
        s += 1;
    }
    let (y, at) = (total / streams as f32, row * width as usize + i as usize);
    *out.add(at) = y;
    round(y, at, n as usize, rounded);
}
/// Adds `strengths[row][stream] * update[row]` to each stream.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_write_each(
    x: *mut f32,
    strengths: *const f32,
    update: *const f32,
    width: u32,
    rows: u32,
    streams: u32,
) {
    let bands = width.div_ceil(32);
    let block = group_id();
    let i = block % bands * 32 + local_id();
    if i >= width {
        return;
    }
    let row = block / bands;
    let u = *update.add(row as usize * width as usize + i as usize);
    let mut s = 0;
    while s < streams {
        *x.add((s * rows + row) as usize * width as usize + i as usize) += *strengths.add((row * streams + s) as usize) * u;
        s += 1;
    }
}
/// `value[row] * sigmoid(root(q . k / root(width)))` for each stream, where the root keeps the sign.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_matched(
    q: *const f32,
    k: *const f32,
    value: *const f32,
    out: *mut f32,
    width: u32,
    streams: u32,
) {
    let (block, n) = (group_id(), width as usize);
    let at = block as usize * n;
    let lane = local_id() as usize;
    let mut dot = 0.;
    let mut i = lane;
    while i < n {
        dot += *q.add(at + i) * *k.add(at + i);
        i += 32;
    }
    let d = sum(dot) * rsqrt_approx_f32(width as f32);
    let size = if d < 0. { -d } else { d };
    let root = 1. / rsqrt_approx_f32(if size > 1e-6 { size } else { 1e-6 });
    let g = sigmoid(if d < 0. { -root } else { root });
    let value = value.add((block / streams) as usize * n);
    i = lane;
    while i < n {
        *out.add(at + i) = g * *value.add(i);
        i += 32;
    }
}
/// 0: `scale * silu(share * a)`. 1: `scale * sigmoid(share * a)`. 2: `a * sigmoid(b)`, a value of `b` for `each` of `a`.
/// 3: `a * b`.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_pointwise(
    a: *const f32,
    b: *const f32,
    out: *mut f32,
    n: u32,
    op: u32,
    each: u32,
    share: f32,
    scale: f32,
    base: *const f32,
    rounded: *mut u8,
) {
    // SAFETY: the host checks n and the individual factors, including the
    // broadcast divisor and any base vector. Only complete groups are rounded.
    portable::pointwise(Warp, Offset(n as usize), |Offset(i)| {
        let x = *a.add(i);
        let y = if op == 2 {
            let prior = if base.is_null() { None } else { Some(*base.add(i)) };
            math::gated(x, *b.add(i / each as usize), prior)
        } else if op == 3 {
            x * *b.add(i)
        } else {
            math::activate(x, op == 1, share, scale)
        };
        *out.add(i) = y;
        round(y, i, n as usize, rounded);
    });
}

// ---- Many small gated units ---------------------------------------------

/// The host writes this table (`gpu::rows`): three matrices and the input row for them.
#[repr(C)]
pub struct Unit {
    gate: *const u8,
    up: *const u8,
    down: *const u8,
    row: u64,
}
/// `silu(gate x) * (up x)` for every job, or the capped squared ReLU of `up x` if `gate` is no type.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_units_in(
    jobs: *const Unit,
    x: *const f32,
    out: *mut f32,
    cols: u32,
    rows: u32,
    gate: u32,
    up: u32,
    cap: f32,
) {
    let block = group_id();
    let j = &*jobs.add((block / rows) as usize);
    let (from, n) = ((block % rows) as usize * cols as usize, cols as usize);
    let x = x.add(j.row as usize * n);
    let (mut a, mut b) = (0., 0.);
    let mut i = local_id() as usize;
    while i < n {
        let v = *x.add(i);
        if gate != u32::MAX {
            a += weight(j.gate, from + i, gate) * v;
        }
        b += weight(j.up, from + i, up) * v;
        i += 32;
    }
    let (a, b) = (sum(a), sum(b));
    if local_id() == 0 {
        *out.add(block as usize) = if gate == u32::MAX {
            capped_square(b, cap)
        } else if cap > 0. {
            let g = if a > cap { cap } else { a };
            let u = if b > cap { cap } else if b < -cap { -cap } else { b };
            g * sigmoid(g) * u
        } else {
            a * sigmoid(a) * b
        };
    }
}
/// `down x` for every job, whose input is a row of its own.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_units_out(
    jobs: *const Unit,
    x: *const f32,
    out: *mut f32,
    cols: u32,
    rows: u32,
    down: u32,
) {
    let block = group_id();
    let j = &*jobs.add((block / rows) as usize);
    let (from, n) = ((block % rows) as usize * cols as usize, cols as usize);
    let x = x.add((block / rows) as usize * n);
    let mut dot = 0.;
    let mut i = local_id() as usize;
    while i < n {
        dot += weight(j.down, from + i, down) * *x.add(i);
        i += 32;
    }
    let dot = sum(dot);
    if local_id() == 0 {
        *out.add(block as usize) = dot;
    }
}
