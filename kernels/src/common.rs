//! What several files of kernels use.
#![allow(dead_code, unused_macros, unused_imports)]
use cuda_device::{float::*, warp};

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
            cuda_device::thread::__unroll_config(0);
            $body
            $i += 1;
        }
    }};
}
pub(crate) use unrolled;

/// `c + a[0] * b[0] + a[1] * b[1]` on the tensor cores, each product as `wmma::mma_m16n8k8_f32_f16` has it. The files that use
/// this are compiled again with `deep`, for the cards that `src/gpu/driver.rs` names, where one instruction does both.
///
/// # Safety
/// All lanes of the warp call it together.
#[inline(always)]
pub(crate) unsafe fn mma_two(c: [f32; 4], a: [[u32; 2]; 2], b: [u32; 2]) -> [f32; 4] {
    // SAFETY: the caller brings all lanes, and `deep` is only compiled for cards with the instruction.
    unsafe {
        #[cfg(deep)]
        return cuda_device::wmma::mma_m16n8k16_f32_f16(c, [a[0][0], a[0][1], a[1][0], a[1][1]], b);
        #[cfg(not(deep))]
        cuda_device::wmma::mma_m16n8k8_f32_f16(cuda_device::wmma::mma_m16n8k8_f32_f16(c, a[0], b[0]), a[1], b[1])
    }
}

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
    let mut stride = 16;
    while stride != 0 {
        x += warp::shuffle_down_f32_sync(u32::MAX, x, stride);
        stride >>= 1;
    }
    warp::shuffle_f32_sync(u32::MAX, x, 0)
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
        let other = warp::shuffle_f32_sync(u32::MAX, most, lane ^ apart);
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
        sum += warp::shuffle_f32_sync(u32::MAX, sum, lane ^ apart);
        apart /= 2;
    }
    if lane == 0 {
        *(out.add(n) as *mut f32).add(n / 32 + at / 32) = sum;
        *(out.add(n) as *mut f32).add(at / 32) = most * (1. / 127.);
    }
}

#[inline(always)]
pub(crate) unsafe fn half(p: *const u8) -> f32 {
    *(p as *const f16) as f32
}

// The low six bits of the first eight bytes encode the first four
// scales and minima. Their top two bits extend the last four pairs.
#[inline(always)]
pub(crate) unsafe fn coefficient(p: *const u8, g: usize, minimum: usize) -> f32 {
    let b = *p.add((g & 3) + 4 * minimum);
    if g < 4 {
        (b & 63) as f32
    } else {
        let nibble = (*p.add(g + 4) >> (minimum * 4)) & 15;
        (nibble | ((b >> 6) << 4)) as f32
    }
}

#[inline(always)]
pub(crate) fn exp(x: f32) -> f32 {
    ex2_approx_f32(x * core::f32::consts::LOG2_E)
}

#[inline(always)]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1. / (1. + exp(-x))
}

/// max(0, c * tanh(x / c)) squared.
#[inline(always)]
pub(crate) fn capped_square(x: f32, c: f32) -> f32 {
    if x <= 0. {
        return 0.;
    }
    let v = x / c;
    let t = if v < 0.1 {
        let s = v * v;
        v * (1. - s * (1. / 3. - s * (2. / 15.)))
    } else if v > 10. {
        1.
    } else {
        1. - 2. / (exp(2. * v) + 1.)
    };
    (c * t) * (c * t)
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
