//! Experts of a few rows without a stop at the host: the GPU chooses them and runs those it has. For the others it leaves
//! a letter in memory that it shares with the host, which answers with their sum.
//!
//! Words of a letter: 0, its number once it asks for something; 1, the number of the last answer; from `PICKS`, the experts
//! (part of the number << 12 | missing << 11 | expert); from `WEIGHTS`, their weights; from `INPUT`, the row; then the sum.
#![no_std]
#![feature(f16)]
#![allow(unsafe_op_in_unsafe_fn, clippy::too_many_arguments)]
use common::*;
use crate::common::device::{fence, shared::SharedArray, local_id, group_id, barrier};
mod common;

const PICKS: usize = 16;
const WEIGHTS: usize = 48;
const INPUT: usize = 80;
/// The host checks these.
const EXPERTS: usize = 1024;
const USED: usize = 32;
static mut KEYS: SharedArray<f32, EXPERTS, 16> = SharedArray::UNINIT;
/// Key and number of the best experts of each group.
static mut GOOD: SharedArray<[u32; 2], EXPERTS, 16> = SharedArray::UNINIT;
static mut BEST: SharedArray<u32, USED> = SharedArray::UNINIT;
static mut MISSING: SharedArray<u32, 1> = SharedArray::UNINIT;

/// One block of 256 lanes a row. An expert's rank is the number of better ones, and of equal ones before it. `table`: the
/// three matrices of every expert, null when it is not here. `parts` and `pairs`: what `product_one` and `collect` read.
/// With `back`, both tables have EXL3 jobs instead, `back` those of the second matrix, which go to `back_parts`.
/// Without a `table`, `pairs` gets the chosen experts and their weights, and nothing else is written.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_choose(
    scores: *const f32, bias: *const f32, input: *const f32, table: *const [u64; 4], parts: *mut [u64; 4], pairs: *mut u32,
    letters: *mut u32, experts: u32, used: u32, width: u32, softmax: u32, scale: f32, number: u32, spacing: u32,
    back: *const [u64; 4], back_parts: *mut [u64; 4],
) {
    let (row, lane) = (group_id() as usize, local_id() as usize);
    let (experts, used, width) = (experts as usize, used as usize, width as usize);
    let (keys, best, missing) = ((*(&raw mut KEYS)).as_mut_ptr(), (*(&raw mut BEST)).as_mut_ptr(), (*(&raw mut MISSING)).as_mut_ptr());
    let good = (*(&raw mut GOOD)).as_mut_ptr();
    let groups = (experts + 31) / 32;
    let mut c = lane;
    while c < groups * used {
        // Not a number, so that nothing is below it.
        *good.add(c) = [u32::MAX, 0];
        c += 256;
    }
    // Vector loads span the last group. Padding compares neither greater nor equal,
    // and only real experts enter the ranking loop.
    // SAFETY: rounding up to 32 stays within KEYS because EXPERTS is a multiple of 32 and bounds experts.
    if lane < groups * 32 - experts {
        *keys.add(experts + lane) = f32::NAN;
    }
    let (scores, letter) = (scores.add(row * experts), letters.add(row * spacing as usize));
    if lane < used {
        // Scores that are not numbers may leave a rank without an expert.
        *best.add(lane) = 0;
    }
    if lane == 0 {
        *missing = 0;
    }
    let mut e = lane;
    while e < experts {
        let x = *scores.add(e);
        *keys.add(e) = if bias.is_null() {
            x
        } else if softmax == 2 {
            sqrt_softplus(x) + *bias.add(e)
        } else {
            sigmoid(x) + *bias.add(e)
        };
        e += 256;
    }
    barrier();
    // The best of each 32 experts, then the best of those.
    let mut e = lane;
    while e < experts {
        let (mine, mut rank, group) = (*keys.add(e), 0, e / 32);
        unrolled!(q < 8, {
            let four = (*(keys.add(32 * group + 4 * q) as *const Four)).0;
            unrolled!(i < 4, { rank += (four[i] > mine || four[i] == mine && 4 * q + i < e % 32) as usize; });
        });
        if rank < used {
            *good.add(group * used + rank) = [mine.to_bits(), e as u32];
        }
        e += 256;
    }
    barrier();
    let (all, mut c) = (groups * used, lane);
    while c < all {
        let ([mine, e], mut rank, mut from) = (*good.add(c), 0, 0);
        let mine = f32::from_bits(mine);
        // Those of its own group are in order. Among equal ones, the groups are.
        while from < all {
            let other = f32::from_bits((*good.add(from))[0]);
            rank += (other > mine || other == mine && from < c) as usize;
            from += 1;
        }
        // Empty positions in a short group compare false against every key and would overwrite rank zero.
        if rank < used && !mine.is_nan() {
            *best.add(rank) = e;
        }
        c += 256;
    }
    barrier();
    // Without a bias the keys are the scores, and close by.
    let score = |e: usize| if bias.is_null() { *keys.add(e) } else { *scores.add(e) };
    // One step without a barrier within: with two, the compiler would give the other lanes a barrier of their own, and all
    // lanes of a warp have to meet at the same one.
    if lane < used {
        let (mut total, mut mine, mut i) = (0., 0., 0);
        let most = score(*best as usize);
        while i < used {
            let x = score(*best.add(i) as usize);
            let share = if softmax == 1 {
                exp(x - most)
            } else if softmax == 2 {
                sqrt_softplus(x)
            } else {
                sigmoid(x)
            };
            total += share;
            if i == lane {
                mine = share;
            }
            i += 1;
        }
        let (e, weight, at) = (*best.add(lane), scale * mine / total, row * used + lane);
        *pairs.add(2 * at + 1) = weight.to_bits();
        if table.is_null() {
            *pairs.add(2 * at) = e;
        } else {
            let mut part = *table.add(e as usize);
            let here = part[2] != 0;
            if back.is_null() {
                part[3] = at as u64 | (here as u64) << 32;
            } else {
                // The table has the rate, and a row for each expert that is here.
                *back_parts.add(at) = *back.add(e as usize);
            }
            *parts.add(at) = part;
            *pairs.add(2 * at) = if here { at as u32 } else { u32::MAX };
            letter.add(WEIGHTS + lane).write_volatile(weight.to_bits());
            letter.add(PICKS + lane).write_volatile(number << 12 | (!here as u32) << 11 | e);
            if !here {
                *missing = 1;
            }
        }
    }
    barrier();
    if *missing == 0 {
        // Nobody has to answer.
        if lane == 0 && !table.is_null() {
            letter.add(1).write_volatile(number);
        }
        return;
    }
    let mut i = lane;
    while i < width {
        letter.add(INPUT + i).write_volatile((*input.add(row * width + i)).to_bits());
        i += 256;
    }
    fence::threadfence_system();
    barrier();
    if lane == 0 {
        letter.write_volatile(number);
    }
}

/// The weighted sum of the results `x`, plus the host's when an expert was missing. The answer is there.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_collect(x: *const f32, pairs: *const u32, letters: *const u32, out: *mut f32, width: u32, used: u32, spacing: u32) {
    let bands = width.div_ceil(32) as usize;
    let (block, width, used) = (group_id() as usize, width as usize, used as usize);
    let (row, i) = (block / bands, block % bands * 32 + local_id() as usize);
    if i >= width {
        return;
    }
    let (mut total, mut missing, mut s) = (0., false, 0);
    while s < used {
        let p = pairs.add(2 * (row * used + s));
        if *p == u32::MAX {
            missing = true;
        } else {
            total += f32::from_bits(*p.add(1)) * *x.add(*p as usize * width + i);
        }
        s += 1;
    }
    if missing {
        total += f32::from_bits(letters.add(row * spacing as usize + INPUT + width + i).read_volatile());
    }
    *out.add(row * width + i) = total;
}
