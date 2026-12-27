//! The delta recurrence for keys of 128 values, the common size. Its state stays in registers for a whole pass.
use crate::{common::*, unit};
use cuda_device::{float::*, shared::SharedArray, thread, warp};

const KEYS: usize = 128;
type State = [[f32; 32]; 4];

#[inline(always)]
unsafe fn key(p: *const f32) -> State {
    let mut k = [[0.; 32]; 4];
    each!(Q < 4, {
        each!(I < 32, {
            if I % 4 == 0 {
                let four = (*(p.add(32 * Q + I) as *const Four)).0;
                each!(J < 4, { k[Q][(I + J) % 32] = four[J]; });
            }
        });
    });
    k
}

/// `index_scores` for keys of `KEYS` values: a warp makes the scores of 32 keys, one a lane, for up to 64 rows.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_index_tiles(
    q: *const f32, weights: *const f32, keys: *const f32, out: *mut f32,
    heads: u32, stride: u32, start: u32, count: u32, ratio: u32, rows: u32,
) {
    let (block, lane, tiles) = (thread::blockIdx_x(), thread::threadIdx_x(), count.div_ceil(32));
    let (mut row, mine) = (block / tiles * 64, block % tiles * 32 + lane);
    let (end, scale) = ((row + 64).min(rows), rsqrt_approx_f32((heads as usize * KEYS) as f32));
    // Lanes past the last key go along with it.
    let k = key(keys.add(mine.min(count - 1) as usize * KEYS));
    while row < end {
        let mut score = f32::NEG_INFINITY;
        // The first key of the tile is visible first.
        if (mine - lane + 1) * ratio <= start + row + 1 {
            score = 0.;
            let mut h = 0;
            while h < heads {
                let q = q.add((row * heads + h) as usize * KEYS);
                let mut d = [0.; 4];
                each!(I < 32, {
                    let four = (*(q.add(4 * I) as *const Four)).0;
                    each!(J < 4, { d[J] += four[J] * k[I / 8][4 * (I % 8) + J]; });
                });
                let dot = (d[0] + d[1]) + (d[2] + d[3]);
                if dot > 0. {
                    score += dot * if stride == 0 { 1. } else { *weights.add((row * stride + h) as usize) };
                }
                h += 1;
            }
            score *= scale;
        }
        if mine < count {
            *out.add(row as usize * count as usize + mine as usize) = if (mine + 1) * ratio > start + row + 1 { f32::NEG_INFINITY } else { score };
        }
        row += 1;
    }
}

static mut PARTS: SharedArray<f32, 256> = SharedArray::UNINIT;

/// `delta_product` without its norm and gate, for a few rows of up to eight sequences, whose time goes into reading and writing the state. Eight warps share 32 columns of the values
/// of a head, each with 16 of the keys.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_delta_few(
    q: *const f32, k: *const f32, v: *const f32, ab: *const f32, decay: *const f32, out: *mut f32,
    heads: u32, values: u32, steps: u32, key_heads: u32,
    s0: u64, s1: u64, s2: u64, s3: u64, s4: u64, s5: u64, s6: u64, s7: u64,
    r0: u64, r1: u64, r2: u64, r3: u64, r4: u64, r5: u64, r6: u64, r7: u64,
) {
    const MINE: usize = KEYS / 8;
    let (block, id) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
    let each = (heads * (values / 32)) as usize;
    let (i, block) = (block / each, block % each);
    let (state, at, rows) = run(i, [s0, s1, s2, s3, s4, s5, s6, s7], [r0, r1, r2, r3, r4, r5, r6, r7]);
    let (nh, dv, ns, nk, lane, first) = (heads as usize, values as usize, steps as usize, key_heads as usize, id % 32, id / 32 * MINE);
    let (h, c) = (block / (dv / 32), block % (dv / 32) * 32 + lane);
    let g = h % nk;
    let state = state.add((h * KEYS + first) * dv + c);
    let parts = (*(&raw mut PARTS)).as_mut_ptr();
    let mut s = [0f32; MINE];
    unrolled!(i < MINE, { s[i] = *state.add(i * dv); });
    // The part of a key that this warp has, and the product of the whole state with it.
    let mine = |p: *const f32| {
        let mut x = [0f32; MINE];
        unrolled!(q < 4, {
            let four = (*(p.add(first + 4 * q) as *const Four)).0;
            unrolled!(i < 4, { x[4 * q + i] = four[i]; });
        });
        x
    };
    let whole = |s: &[f32; MINE], x: &[f32; MINE]| {
        let mut d = 0.;
        unrolled!(i < MINE, { d += s[i] * x[i]; });
        thread::sync_threads();
        *parts.add(id) = d;
        thread::sync_threads();
        let mut total = 0.;
        unrolled!(w < 8, { total += *parts.add(32 * w + lane); });
        total
    };
    let (rate, bias) = (*decay.add(h), *decay.add(nh + h));
    let mut t = at;
    while t < at + rows {
        let gates = ab.add(t * nh * (1 + ns));
        let a = *gates.add(h) + bias;
        // log(1 + e^a) without overflow.
        let soft = if a > 20. { a } else { lg2_approx_f32(1. + exp(a)) * core::f32::consts::LN_2 };
        let mut keep = exp(-rate * soft);
        let mut j = 0;
        while j < ns {
            let p = k.add((t * nk * ns + g * ns + j) * KEYS);
            let value = *v.add((t * nh * ns + h * ns + j) * dv + c);
            let beta = sigmoid(*gates.add(nh + h * ns + j));
            let (x, unit) = (mine(p), unit(p, KEYS, lane));
            let step = beta * (value - whole(&s, &x) * keep * unit) * unit;
            unrolled!(i < MINE, { s[i] = s[i] * keep + step * x[i]; });
            keep = 1.;
            j += 1;
        }
        let p = q.add((t * nk + g) * KEYS);
        let y = whole(&s, &mine(p)) * unit(p, KEYS, lane) * rsqrt_approx_f32(KEYS as f32);
        if id < 32 {
            *out.add((t * nh + h) * dv + c) = y;
        }
        t += 1;
    }
    unrolled!(i < MINE, { *state.add(i * dv) = s[i]; });
}

/// The keys and queries that a block holds at a time.
const ITEMS: usize = 16;
static mut KEPT: SharedArray<f32, { ITEMS * KEYS }, 16> = SharedArray::UNINIT;
/// The values that belong to each key, for the 32 columns of the block.
static mut VALUES: SharedArray<f32, { ITEMS * 32 }> = SharedArray::UNINIT;
/// How far each key moves the state, and in the place of a query how much of the state its row keeps.
static mut RATES: SharedArray<f32, ITEMS> = SharedArray::UNINIT;
/// One over the length of each key and query.
static mut UNITS: SharedArray<f32, ITEMS> = SharedArray::UNINIT;

/// The same for many rows, up to `ITEMS - 1` steps. A block has 32 columns of the values of a head and a warp four of them.
/// Each lane has the state of four of the 128 keys for these four columns, in registers for the whole pass.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_delta_blocks(
    q: *const f32, k: *const f32, v: *const f32, ab: *const f32, decay: *const f32, state: *mut f32, out: *mut f32,
    heads: u32, values: u32, steps: u32, rows: u32, key_heads: u32,
) {
    let (block, id) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
    let (nh, dv, ns, nk, rows) = (heads as usize, values as usize, steps as usize, key_heads as usize, rows as usize);
    let (h, left, lane) = (block / (dv / 32), block % (dv / 32) * 32, id % 32);
    // Of the four columns, sums end up in the lanes with the number of the column in their low two bits.
    let (g, first, own) = (h % nk, id / 32 * 4, lane % 4);
    let kept = (*(&raw mut KEPT)).as_mut_ptr();
    let moved = (*(&raw mut VALUES)).as_mut_ptr();
    let rates = (*(&raw mut RATES)).as_mut_ptr();
    let units = (*(&raw mut UNITS)).as_mut_ptr();
    let swap = |x: f32, apart: u32| warp::shuffle_f32_sync(u32::MAX, x, lane as u32 ^ apart);
    // The products of the four columns of the state with a key. Lanes trade halves, so each value goes through few shuffles.
    let dot = |s: &[[f32; 4]; 4], x: &[f32; 4]| {
        let mut d = [0f32; 4];
        unrolled!(i < 4, { unrolled!(c < 4, { d[i] += s[i][c] * x[c]; }); });
        let (keep, give) = if own / 2 == 0 { ([d[0], d[1]], [d[2], d[3]]) } else { ([d[2], d[3]], [d[0], d[1]]) };
        let two = [keep[0] + swap(give[0], 2), keep[1] + swap(give[1], 2)];
        let (keep, give) = if own % 2 == 0 { (two[0], two[1]) } else { (two[1], two[0]) };
        let mut whole = keep + swap(give, 1);
        whole += swap(whole, 4);
        whole += swap(whole, 8);
        whole + swap(whole, 16)
    };
    // The way back: a value of each column for all lanes.
    let spread = |v: f32| {
        let other = swap(v, 1);
        let two = if own % 2 == 0 { [v, other] } else { [other, v] };
        let far = [swap(two[0], 2), swap(two[1], 2)];
        if own / 2 == 0 { [two[0], two[1], far[0], far[1]] } else { [far[0], far[1], two[0], two[1]] }
    };
    let mine = |item: usize| (*(kept.add(item * KEYS + 4 * lane) as *const Four)).0;
    let state = state.add((h * KEYS + 4 * lane) * dv + left + first);
    let mut s = [[0f32; 4]; 4];
    unrolled!(i < 4, { unrolled!(c < 4, { s[i][c] = *state.add(c * dv + i); }); });
    let (rate, bias, root) = (*decay.add(h), *decay.add(nh + h), rsqrt_approx_f32(KEYS as f32));
    // A row has its keys and then its query.
    let per = ns + 1;
    let most = ITEMS / per;
    // What this lane fetches for the rows from `t` on: fours of keys, values, and a rate.
    let read = |t: usize| {
        let there = most.min(rows - t) * per;
        let (mut x, mut value, mut pace) = ([[0f32; 4]; 2], [0f32; 2], 0.);
        unrolled!(i < 2, {
            // A warp has all fours of a key, and the values that belong to one.
            let (item, f) = (id / 32 + 8 * i, 4 * lane);
            if item < there {
                let (row, j) = (t + item / per, item % per);
                let at = row * nk + g;
                x[i] = (*(if j < ns { k.add((at * ns + j) * KEYS + f) } else { q.add(at * KEYS + f) } as *const Four)).0;
                if j < ns {
                    value[i] = *v.add(((row * nh + h) * ns + j) * dv + left + lane);
                }
            }
        });
        if id < there {
            let gates = ab.add((t + id / per) * nh * per);
            pace = *gates.add(if id % per < ns { nh + h * ns + id % per } else { h });
        }
        (x, value, pace)
    };
    let mut t = 0;
    while t < rows {
        let n = most.min(rows - t);
        // Not a step ahead: the registers for that would leave room for two blocks on a core instead of three.
        let (x, value, pace) = read(t);
        unrolled!(i < 2, {
            let item = id / 32 + 8 * i;
            if item < n * per {
                let x = x[i];
                *(kept.add(item * KEYS + 4 * lane) as *mut Four) = Four(x);
                *moved.add(item * 32 + lane) = value[i];
                let length = sum((x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3]));
                if lane == 0 {
                    *units.add(item) = rsqrt_approx_f32(length + 1e-24);
                }
            }
        });
        if id < n * per {
            *rates.add(id) = if id % per < ns {
                sigmoid(pace)
            } else {
                let a = pace + bias;
                // log(1 + e^a) without overflow.
                exp(-rate * if a > 20. { a } else { lg2_approx_f32(1. + exp(a)) * core::f32::consts::LN_2 })
            };
        }
        thread::sync_threads();
        let mut r = 0;
        while r < n {
            let mut keep = *rates.add(r * per + ns);
            let mut j = 0;
            while j < ns {
                let item = r * per + j;
                let x = mine(item);
                let (d, unit) = (dot(&s, &x), *units.add(item));
                let step = *rates.add(item) * (*moved.add(item * 32 + first + own) - d * keep * unit) * unit;
                let step = spread(step);
                unrolled!(i < 4, { unrolled!(c < 4, { s[i][c] = s[i][c] * keep + step[i] * x[c]; }); });
                keep = 1.;
                j += 1;
            }
            let d = dot(&s, &mine(r * per + ns));
            if lane < 4 {
                let unit = *units.add(r * per + ns);
                *out.add(((t + r) * nh + h) * dv + left + first + own) = d * unit * root;
            }
            r += 1;
        }
        thread::sync_threads();
        t += n;
    }
    unrolled!(i < 4, { unrolled!(c < 4, { *state.add(c * dv + i) = s[i][c]; }); });
}

/// The norm and the gate of each head of each row, in place. A warp makes one head.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_delta_gate(
    gate: *const f32, norm: *const f32, out: *mut f32, heads: u32, values: u32, eps: f32, late: u32, n: u32, rounded: *mut u8,
) {
    let (block, lane) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
    let (h, dv) = (block % heads as usize, values as usize);
    let (gate, out, norm) = (gate.add(block * dv), out.add(block * dv), norm.add(h * dv));
    let mut held = [0f32; 8];
    let (mut squares, mut c) = (0., lane);
    while c < dv {
        let z = *gate.add(c);
        let y = *out.add(c) * if late != 0 { 1. } else { z * sigmoid(z) };
        *held.get_unchecked_mut(c / 32) = y;
        squares += y * y;
        c += 32;
    }
    let r = rsqrt_approx_f32(sum(squares) / values as f32 + eps);
    c = lane;
    while c < dv {
        let last = if late != 0 { sigmoid(*gate.add(c)) } else { 1. };
        let y = *held.get_unchecked(c / 32) * r * *norm.add(c) * last;
        *out.add(c) = y;
        round(y, block * dv + c, n as usize, rounded);
        c += 32;
    }
}
