//! What several files of kernels use.
#![allow(dead_code, unused_macros, unused_imports)]
#[path = "blocks.rs"]
pub(crate) mod blocks;
#[path = "portable.rs"]
pub(crate) mod portable;
#[path = "selection.rs"]
pub(crate) mod selection;
#[path = "math.rs"]
pub(crate) mod math;
#[path = "cuda.rs"]
pub(crate) mod device;
pub(crate) use device::mma_two;

use crate::common::device::{float::*, subgroup};

/// The body once for every value of `$i`, which is a constant in it. Arrays with such indexes can stay in registers.
macro_rules! each {
    ($i:ident < 2, $body:block) => { each!(@ $i, $body, 0 1) };
    ($i:ident < 4, $body:block) => { each!(@ $i, $body, 0 1 2 3) };
    ($i:ident < 5, $body:block) => { each!(@ $i, $body, 0 1 2 3 4) };
    ($i:ident < 8, $body:block) => { each!(@ $i, $body, 0 1 2 3 4 5 6 7) };
    ($i:ident < 16, $body:block) => { each!(@ $i, $body, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15) };
    ($i:ident < 32, $body:block) => {
        each!(@ $i, $body, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31)
    };
    (@ $i:ident, $body:block, $($k:literal)*) => { $({ const $i: usize = $k; $body })* };
}
pub(crate) use each;
/// A loop that the compiler writes out, so that arrays with its index can stay in registers.
macro_rules! unrolled {
    ($i:ident < $n:expr, $body:block) => {{
        let mut $i = 0;
        while $i < $n {
            $crate::common::device::unroll(0);
            $body
            $i += 1;
        }
    }};
}
pub(crate) use unrolled;


/// Run `i` of up to eight: the state of a sequence, its first row and how many it has.
#[inline(always)]
pub(crate) fn run(i: usize, states: [u64; 8], rows: [u64; 8]) -> (*mut f32, usize, usize) {
    let (mut state, mut on) = (states[0], rows[0]);
    unrolled!(j < 8, {
        if i == j {
            (state, on) = (states[j], rows[j]);
        }
    });
    (state as *mut f32, on as u32 as usize, (on >> 32) as usize)
}

// Each block consists of one full warp. Every lane receives the reduction.
#[inline(always)]
pub(crate) fn sum(mut x: f32) -> f32 {
    let mut stride = subgroup::WIDTH / 2;
    while stride != 0 {
        x += subgroup::shuffle_down(x, stride);
        stride >>= 1;
    }
    subgroup::shuffle(x, 0)
}

/// Rounds 32 neighbouring values, one of each lane, to signed bytes with a scale of their own. `at`: which of the `n` values
/// this lane has. `out`: the bytes of all of them, then the scales, then the sums of each 32 bytes. Null: nobody wants them.
#[inline(always)]
pub(crate) unsafe fn round(v: f32, at: usize, n: usize, out: *mut u8) {
    if out.is_null() {
        return;
    }
    let lane = at as u32 % 32;
    let mut most = if v < 0. { -v } else { v };
    let mut apart = 16;
    while apart > 0 {
        let other = subgroup::shuffle(most, lane ^ apart);
        most = if other > most { other } else { most };
        apart /= 2;
    }
    let up = if most > 0. { 127. / most } else { 0. };
    // To the nearest, by an offset that keeps the number positive.
    let byte = ((v * up + 128.5) as u32 as u8).wrapping_sub(128);
    *out.add(at) = byte;
    let mut sum = byte as i8 as i32 as f32;
    let mut apart = 16;
    while apart > 0 {
        sum += subgroup::shuffle(sum, lane ^ apart);
        apart /= 2;
    }
    if lane == 0 {
        *(out.add(n) as *mut f32).add(n / 32 + at / 32) = sum;
        *(out.add(n) as *mut f32).add(at / 32) = most * (1. / 127.);
    }
}

#[inline(always)]
pub(crate) unsafe fn half(p: *const u8) -> f32 {
    device::f16_to_f32(*(p as *const u16) as u32)
}


#[inline(always)]
pub(crate) fn exp(x: f32) -> f32 {
    math::exp(x)
}

#[inline(always)]
pub(crate) fn sigmoid(x: f32) -> f32 {
    math::sigmoid(x)
}

#[inline(always)]
pub(crate) fn sqrt_softplus(x: f32) -> f32 {
    let sp = if x > 20.0 {
        x
    } else if x < -20.0 {
        exp(x)
    } else {
        device::float::lg2_approx_f32(1.0 + exp(x)) * core::f32::consts::LN_2
    };
    if sp > 0.0 { sp * device::float::rsqrt_approx_f32(sp) } else { 0.0 }
}

/// max(0, c * tanh(x / c)) squared.
#[inline(always)]
pub(crate) fn capped_square(x: f32, c: f32) -> f32 {
    math::capped_square(x, c, |v| {
        if v < 0.1 {
            let s = v * v;
            v * (1. - s * (1. / 3. - s * (2. / 15.)))
        } else if v > 10. {
            1.
        } else {
            1. - 2. / (exp(2. * v) + 1.)
        }
    })
}

/// 32 bits at an address that is a multiple of two.
#[inline(always)]
pub(crate) unsafe fn word(p: *const u8) -> u32 {
    let p = p as *const u16;
    *p as u32 | (*p.add(1) as u32) << 16
}

/// Four neighbours, read at once.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub(crate) struct Four(pub [f32; 4]);

/// The host writes this table (`gpu::rows`): matrices of a unit, and a run of rows of its input.
#[repr(C)]
pub struct Part {
    /// Gate, up and down.
    pub w: [*const u8; 3],
    pub first: u32,
    pub count: u32,
}
impl Part {
    #[inline(always)]
    pub fn matrix(&self, which: u32) -> *const u8 {
        if which == 0 { self.w[0] } else if which == 1 { self.w[1] } else { self.w[2] }
    }
}
