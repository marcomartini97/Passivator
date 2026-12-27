//! EXL3 products: `y = svh * H(W * H(suh * x))`. Compiled twice, with `few` for up to 16 input rows and without for more,
//! since a kernel takes the registers of its largest variant for all of them.
#![no_std]
#![feature(f16)]
#![allow(unsafe_op_in_unsafe_fn, dead_code)]
use cuda_device::{dotprod::dp4a_u32, f16x2::fma_f16x2, thread, warp};

mod common;
use common::*;

// y = svh * H(W * H(suh * x)), in three launches that share a table of jobs. A job is one matrix and up to `lanes`
// input rows, so that every weight is decoded once for all of them. The middle buffers are [job][lane][value] before the
// product, and [job][lane][value] after it.

/// The host writes this table (`gpu::exl3`).
#[repr(C)]
pub struct Job {
    trellis: *const u8,
    suh: *const f16,
    svh: *const f16,
    k2: u32,
    rows: u32,
}

/// Normalized Hadamard transform of 128 values, lane + 32 * i in v[i].
#[inline(always)]
fn hadamard(v: &mut [f32; 4], lane: u32) {
    let mut s = 1;
    while s < 32 {
        let mut i = 0;
        while i < 4 {
            let a = v[i];
            let o = warp::shuffle_f32_sync(u32::MAX, a, lane ^ s);
            v[i] = if lane & s == 0 { a + o } else { o - a };
            i += 1;
        }
        s <<= 1;
    }
    let [a, b, c, d] = *v;
    let (p, q, r, t) = (a + b, a - b, c + d, c - d);
    const N: f32 = 0.088388347648318447;
    *v = [(p + r) * N, (q + t) * N, (p - r) * N, (q - t) * N];
}

/// `index[job * lanes + lane]` names the input row; u32::MAX leaves the lane out.
#[cfg(few)]
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_exl3_in(
    jobs: *const Job,
    index: *const u32,
    x: *const f32,
    z: *mut f32,
    cols: u32,
    lanes: u32,
) {
    let block = thread::blockIdx_x();
    let bands = cols / 128;
    let slot = block / bands;
    let start = (block % bands * 128) as usize;
    let src = *index.add(slot as usize);
    let (job, t) = ((slot / lanes) as usize, (slot % lanes) as usize);
    let lane = thread::threadIdx_x();
    // An expert that is not here has a job without rows.
    if (*jobs.add(job)).rows == 0 {
        return;
    }
    let suh = (*jobs.add(job)).suh;
    let mut v = [0f32; 4];
    let mut i = 0;
    if src != u32::MAX {
        while i < 4 {
            let c = start + lane as usize + 32 * i;
            v[i] = *x.add(src as usize * cols as usize + c) * *suh.add(c) as f32;
            i += 1;
        }
        hadamard(&mut v, lane);
    }
    i = 0;
    while i < 4 {
        let c = start + lane as usize + 32 * i;
        let at = (job * lanes as usize + t) * cols as usize + c;
        if lanes == 1 {
            *z.add(at) = v[i];
        } else {
            // Of every 16 values, a thread of `core_band` reads 2t, 2t + 1, 2t + 8 and 2t + 9 in one go.
            let near = c % 2 + c / 8 % 2 * 2 + c / 2 % 4 * 4;
            *(z as *mut f16).add(at - c % 16 + near) = v[i] as f16;
        }
        i += 1;
    }
}

/// The byte sum of the hash of the trellis state that ends `end` bits into `w`. The codebook value is
/// `6.9296875 * (1 + sum / 1024) - 10.3828125`.
#[inline(always)]
fn hashed(w: &[u32; 18], end: usize) -> u32 {
    let at = (end - 1) / 32;
    let shift = (at + 1) * 32 - end;
    let mut state = w[at] >> shift;
    if shift > 16 {
        state |= w[at - 1] << (32 - shift);
    }
    dp4a_u32((state & 0xffff).wrapping_mul(0x83dcd12d), 0x01010101, 0)
}

/// The words of a run after the word before it. The 32 weights of a tile that share the low three bits of their output
/// are such a run, so that threads which take whole runs read no bit twice. The stream of a tile is a ring.
#[inline(always)]
unsafe fn run_words<const K: usize>(words: *const u32, run: u32) -> [u32; 18] {
    let k2 = K as u32;
    let start = run * k2 / 2;
    let mut w = [0u32; 18];
    w[0] = *words.add(if start == 0 { 4 * k2 - 1 } else { start - 1 } as usize);
    let n = k2.div_ceil(2) as usize;
    each!(I < 8, {
        if I < n {
            w[I + 1] = *words.add(start as usize + I);
        }
    });
    if k2 & run & 1 == 1 {
        // This run starts in the middle of a word.
        each!(I < 5, {
            w[I] = w[I] << 16 | w[I + 1] >> 16;
        });
    }
    w
}
/// Weights `8 * Q` to `8 * Q + 7` of two runs. Pairs of weights take `K` bits, the first of them the smaller half.
#[inline(always)]
fn eight<const K: usize, const Q: usize>(w: [&[u32; 18]; 2]) -> [u32; 16] {
    let mut out = [0; 16];
    each!(I < 4, {
        let end = 32 + (4 * Q + I) * K;
        out[2 * I] = hashed(w[0], end + K / 2);
        out[2 * I + 1] = hashed(w[0], end + K);
        out[8 + 2 * I] = hashed(w[1], end + K / 2);
        out[8 + 2 * I + 1] = hashed(w[1], end + K);
    });
    out
}

/// Eight threads hold parts of the same sum.
#[inline(always)]
fn eight_parts(mut v: f32) -> f32 {
    let lane = thread::threadIdx_x();
    v += warp::shuffle_f32_sync(u32::MAX, v, lane ^ 4);
    v += warp::shuffle_f32_sync(u32::MAX, v, lane ^ 8);
    v + warp::shuffle_f32_sync(u32::MAX, v, lane ^ 16)
}

/// The products of one band of 16 outputs with a range of tile columns. Each thread takes two runs of every eighth
/// tile: outputs `run`, `run + 8`, `run + 4` and `run + 12`.
#[inline(always)]
unsafe fn band<const K: usize>(line: *const u32, z: *const f32, y: *mut f32, from: u32, to: u32) {
    let lane = thread::threadIdx_x();
    let run = lane & 3;
    let mut sums = [0f32; 4];
    let mut plain = 0f32;
    let mut tile = from + (lane >> 2);
    let last = to - 1;
    let runs = |tile: u32| {
        let words = line.add(tile as usize * 4 * K);
        (run_words::<K>(words, run), run_words::<K>(words, run + 4))
    };
    // The bits of the next tile are on their way while this one is worked on.
    let mut next = runs(if tile < to { tile } else { last });
    while tile < to {
        let z = z.add(tile as usize * 16);
        let (a, b) = next;
        next = runs(if tile + 8 < to { tile + 8 } else { last });
        each!(Q < 4, {
            // Four weights in a row share an output. Their inputs are 0, 1, 8 and 9 from here on.
            let z = z.add(2 * Q);
            let x = [*z, *z.add(1), *z.add(8), *z.add(9)];
            // Straight into the fraction of a float: conversions run at a quarter of the speed.
            let w = eight::<K, Q>([&a, &b]);
            macro_rules! add {
                ($($o:literal)*) => {
                    $(sums[$o] += f32::from_bits(w[4 * $o] * 8192 + 0x3f800000) * x[0]
                        + f32::from_bits(w[4 * $o + 1] * 8192 + 0x3f800000) * x[1]
                        + f32::from_bits(w[4 * $o + 2] * 8192 + 0x3f800000) * x[2]
                        + f32::from_bits(w[4 * $o + 3] * 8192 + 0x3f800000) * x[3];)*
                };
            }
            add!(0 1 2 3);
            plain += x[0] + x[1] + x[2] + x[3];
        });
        tile += 8;
    }
    let shift = plain * 10.3828125;
    macro_rules! store {
        ($($o:literal)*) => {
            $(let v = eight_parts(sums[$o] * 6.9296875 - shift);
            if lane < 4 {
                *y.add(run as usize + [0, 8, 4, 12][$o]) = v;
            })*
        };
    }
    store!(0 1 2 3);
}

/// Read by one instruction.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct Pair(u32, u32);

/// `band` for `8 * N` inputs on tensor cores, and for `B` bands, so that the inputs are read once for all of them. `z`
/// holds half floats, [input][value], in the order of `exl3_in`. A tile is a matrix of 16 outputs by 16 values, and what a
/// thread needs of it for the cores is eight weights that lie side by side in the bits. `y` is [input][output].
#[inline(always)]
unsafe fn core_band<const K: usize, const N: usize, const B: usize>(
    line: *const u32,
    z: *const u32,
    cols: u32,
    y: *mut f32,
    rows: usize,
    from: u32,
    to: u32,
) {
    let lane = thread::threadIdx_x();
    let (g, t) = (lane >> 2, lane & 3);
    // Bits of the first weight's state, 16 before its end. The stream of a tile is a ring.
    let k2 = K as u32;
    let words = 4 * k2;
    let bit = 32 * words + 16 * g * k2 + 4 * t * k2 + k2 / 2 - 16;
    let at = [0, 1, 2, 3].map(|i| ((bit / 32 + i) % words) as usize);
    let shift = 32 - bit % 32;
    let mut sums = [[[0f32; 4]; N]; B];
    let bits = |b: usize, tile: u32| {
        let p = line.add(((b as u32 * (cols / 16) + tile) * words) as usize);
        [*p.add(at[0]), *p.add(at[1]), *p.add(at[2]), *p.add(at[3])]
    };
    let mut tile = from;
    // The bits of the next two tiles are on their way while this one is worked on.
    let last = to - 1;
    let second = if from < last { from + 1 } else { last };
    let mut ahead = [[[0; 4]; 2]; B];
    each!(H < 2, {
        if H < B {
            ahead[H] = [bits(H, from), bits(H, second)];
        }
    });
    while tile < to {
        let third = if tile + 2 < last { tile + 2 } else { last };
        let mut weights = [[0; 4]; B];
        each!(H < 2, {
            if H < B {
                let w = ahead[H][0];
                ahead[H] = [ahead[H][1], bits(H, third)];
                let joined = |a: u32, b: u32| (((a as u64) << 32 | b as u64) >> shift) as u32;
                let x = [joined(w[0], w[1]), joined(w[1], w[2]), joined(w[2], w[3])];
                let state = |o: u32| {
                    let (i, r) = ((o / 32) as usize, o % 32);
                    if r <= 16 { x[i] >> (16 - r) } else { x[i] << (r - 16) | x[i + 1] >> (48 - r) }
                };
                let hash = |o: u32| dp4a_u32((state(o) & 0xffff).wrapping_mul(0x83dcd12d), 0x01010101, 0);
                // 1 + sum / 1024 is exact in a half float, and so are both factors.
                let two = |o: u32, k: u32| fma_f16x2(0x3c003c00 + hash(o) + (hash(o + k.div_ceil(2)) << 16), 0x46ee46ee, 0xc931c931);
                weights[H] = [two(0, k2), two(k2, k2), two(2 * k2, k2), two(3 * k2, k2)];
            }
        });
        let z = (z as *const [u32; 2]).add((g * cols / 4 + tile * 4 + t) as usize);
        each!(I < 16, {
            if I < N {
                let z = *(z.add(I * 2 * cols as usize) as *const Pair);
                each!(H < 2, {
                    if H < B {
                        let w = weights[H];
                        sums[H][I] = mma_two(sums[H][I], [[w[0], w[2]], [w[1], w[3]]], [z.0, z.1]);
                    }
                });
            }
        });
        tile += 1;
    }
    each!(H < 2, {
        each!(I < 16, {
            if H < B && I < N {
                let y = y.add((8 * I + 2 * t as usize) * rows + 16 * H + g as usize);
                *y = sums[H][I][0];
                *y.add(rows) = sums[H][I][1];
                *y.add(8) = sums[H][I][2];
                *y.add(rows + 8) = sums[H][I][3];
            }
        });
    });
}

/// Sums are [job][part][lane][row], each part over its share of the columns. `lanes` is 1, 8, 16, 64 or 128, the last two
/// with two bands to a warp.
#[inline(always)]
unsafe fn product(
    jobs: *const Job,
    z: *const f32,
    y: *mut f32,
    cols: u32,
    rows: u32,
    lanes: u32,
    parts: u32,
) {
    let block = thread::blockIdx_x();
    let own = if lanes >= 64 { 2 } else { 1 };
    let bands = rows / 16 / own;
    let (rest, row) = (block / bands, block % bands * own);
    let (job, part) = (rest / parts, rest % parts);
    let j = &*jobs.add(job as usize);
    if j.rows == 0 {
        return;
    }
    let tiles = cols / 16;
    let line = (j.trellis as *const u32).add(row as usize * (tiles * 4 * j.k2) as usize);
    // For more than one lane, z holds half floats.
    let z = z.add(job as usize * (cols * if lanes == 1 { 1 } else { lanes / 2 }) as usize);
    let y = y.add((rest * lanes * rows + row * 16) as usize);
    let height = rows as usize;
    let step = tiles.div_ceil(parts);
    let (from, to) = (part * step, if part + 1 == parts { tiles } else { (part + 1) * step });
    macro_rules! rates {
        ($($k:literal)*) => {
            match (j.k2, lanes) {
                $(#[cfg(few)]
                ($k, 1) => band::<$k>(line, z, y, from, to),
                #[cfg(few)]
                ($k, 8) => core_band::<$k, 1, 1>(line, z as *const u32, cols, y, height, from, to),
                #[cfg(few)]
                ($k, 16) => core_band::<$k, 2, 1>(line, z as *const u32, cols, y, height, from, to),)*
                $(#[cfg(not(few))]
                ($k, 64) => core_band::<$k, 8, 2>(line, z as *const u32, cols, y, height, from, to),
                #[cfg(not(few))]
                ($k, 128) => core_band::<$k, 16, 2>(line, z as *const u32, cols, y, height, from, to),)*
                _ => {}
            }
        };
    }
    rates!(2 3 4 5 6 7 8 10 12 14 16)
}
#[cfg(few)]
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_exl3_mul(
    jobs: *const Job,
    z: *const f32,
    y: *mut f32,
    cols: u32,
    rows: u32,
    lanes: u32,
    parts: u32,
) {
    product(jobs, z, y, cols, rows, lanes, parts)
}
#[cfg(not(few))]
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_exl3_many(
    jobs: *const Job,
    z: *const f32,
    y: *mut f32,
    cols: u32,
    rows: u32,
    lanes: u32,
    parts: u32,
) {
    product(jobs, z, y, cols, rows, lanes, parts)
}

/// Output rows are [job * lanes + lane][rows]. `cap` above zero applies the capped squared ReLU.
#[cfg(few)]
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_exl3_out(
    jobs: *const Job,
    y: *const f32,
    out: *mut f32,
    rows: u32,
    lanes: u32,
    parts: u32,
    count: u32,
    cap: f32,
) {
    let block = thread::blockIdx_x();
    let bands = rows / 128;
    let slot = block / bands;
    let start = (block % bands * 128) as usize;
    let (job, t) = ((slot / lanes) as usize, slot % lanes);
    let j = &*jobs.add(job);
    if t >= j.rows || slot >= count {
        return;
    }
    let lane = thread::threadIdx_x();
    let mut v = [0f32; 4];
    let mut i = 0;
    while i < 4 {
        let r = start + lane as usize + 32 * i;
        let mut part = 0;
        while part < parts as usize {
            v[i] += *y.add(((job * parts as usize + part) * lanes as usize + t as usize) * rows as usize + r);
            part += 1;
        }
        i += 1;
    }
    hadamard(&mut v, lane);
    i = 0;
    while i < 4 {
        let r = start + lane as usize + 32 * i;
        let x = v[i] * *j.svh.add(r) as f32;
        *out.add(slot as usize * rows as usize + r) = if cap > 0. { capped_square(x, cap) } else { x };
        i += 1;
    }
}

