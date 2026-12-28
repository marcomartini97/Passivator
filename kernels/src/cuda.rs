//! Oxide implementation of the device operations selected in common.rs.
//! Keep compiler-recognized names in intrinsics.rs. Re-export direct matches
//! so even shared storage and barriers reach the compiler unchanged.
pub(crate) use cuda_device::{
    dotprod, f16x2, fence, float, shared, wmma,
    thread::{__unroll_config as unroll, blockIdx_x as group_id, sync_threads as barrier, threadIdx_x as local_id},
};

/// Packed layouts and matrix fragments require consecutive groups of 32
/// local IDs. All lanes participate, even when only lane zero uses the result.
pub(crate) mod subgroup {
    use cuda_device::warp;

    pub(crate) const WIDTH: u32 = 32;

    #[inline(always)]
    pub(crate) fn shuffle(value: f32, source: u32) -> f32 {
        warp::shuffle_f32_sync(u32::MAX, value, source)
    }

    /// Lanes beyond the last valid source retain their own value.
    #[inline(always)]
    pub(crate) fn shuffle_down(value: f32, delta: u32) -> f32 {
        warp::shuffle_down_f32_sync(u32::MAX, value, delta)
    }
}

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

impl super::math::Real for f32 {
    #[inline(always)]
    fn number(self, value: f32) -> Self {
        value
    }
    #[inline(always)]
    fn exp2(self) -> Self {
        float::ex2_approx_f32(self)
    }
    #[inline(always)]
    fn log2(self) -> Self {
        float::lg2_approx_f32(self)
    }
    #[inline(always)]
    fn rsqrt(self) -> Self {
        float::rsqrt_approx_f32(self)
    }
    #[inline(always)]
    fn cos_sin(self) -> (Self, Self) {
        (float::cos_approx_f32(self), float::sin_approx_f32(self))
    }
    #[inline(always)]
    fn greater(self, other: Self, yes: Self, no: Self) -> Self {
        if self > other { yes } else { no }
    }
}

// Host validation bounds each address. Wrapping makes that contract explicit
// for generic Rust operators, which Oxide otherwise compiles with overflow traps.
pub(crate) use core::num::Wrapping as Offset;

/// A workgroup consisting of one warp. Wider blocks keep their specialized reductions.
#[derive(Clone, Copy)]
pub(crate) struct Warp;

impl super::portable::Device for Warp {
    type I = Offset<usize>;
    type F = f32;

    #[inline(always)]
    fn index(self, n: usize) -> Self::I { Offset(n) }
    #[inline(always)]
    fn float(self, i: Self::I) -> f32 { i.0 as f32 }
    #[inline(always)]
    fn number(self, x: f32) -> f32 { x }
    #[inline(always)]
    fn lane(self) -> Self::I { Offset(local_id() as usize) }
    #[inline(always)]
    fn group(self) -> Self::I { Offset(group_id() as usize) }
    #[inline(always)]
    fn sum(self, x: f32) -> f32 { super::sum(x) }
    #[inline(always)]
    fn stripes(self, width: Self::I, _: usize, _: bool, mut f: impl FnMut(usize, Self::I)) {
        // Constant channel indices keep all eight accumulators in registers.
        use super::each;
        each!(J < 8, {
            let i = self.lane().0 + 32 * J;
            if i < width.0 { f(J, Offset(i)); }
        });
    }
    #[inline(always)]
    fn when_less(self, i: Self::I, n: Self::I, f: impl FnOnce()) {
        if i.0 < n.0 { f() }
    }
    #[inline(always)]
    fn fold_by<const N: usize>(
        self, first: Self::I, end: Self::I, step: Self::I, mut acc: [f32; N],
        mut f: impl FnMut(Self::I, [f32; N]) -> [f32; N],
    ) -> [f32; N] {
        let mut i = first.0;
        while i < end.0 {
            acc = f(Offset(i), acc);
            i += step.0;
        }
        acc
    }
}

impl super::blocks::Bits for Offset<usize> {
    type F = f32;
    #[inline(always)]
    fn constant(self, n: usize) -> Self { Offset(n) }
    #[inline(always)]
    fn right(self, shift: Self) -> Self { Offset(self.0 >> shift.0) }
    #[inline(always)]
    fn left(self, shift: Self) -> Self { Offset(self.0 << shift.0) }
    #[inline(always)]
    fn unsigned(self) -> f32 { self.0 as u8 as f32 }
    #[inline(always)]
    fn signed_byte(self) -> f32 { self.0 as i8 as f32 }
    #[inline(always)]
    fn less(self, end: Self, yes: Self, no: Self) -> Self {
        if self.0 < end.0 { yes } else { no }
    }
}

impl super::selection::Rank for Warp {
    type Test = bool;
    #[inline(always)]
    fn eq(self, a: Self::I, b: Self::I) -> bool { a.0 == b.0 }
    #[inline(always)]
    fn same(self, a: f32, b: f32) -> bool { a == b }
    #[inline(always)]
    fn gt(self, a: f32, b: f32) -> bool { a > b }
    #[inline(always)]
    fn pick(self, test: bool, yes: f32, no: f32) -> f32 { if test { yes } else { no } }
    #[inline(always)]
    fn winner(self, mut pair: [f32; 2], broadcast: bool) -> [f32; 2] {
        let mut delta = subgroup::WIDTH / 2;
        while delta > 0 {
            let other = [subgroup::shuffle_down(pair[0], delta), subgroup::shuffle_down(pair[1], delta)];
            pair = super::selection::best(self, pair, other);
            delta /= 2;
        }
        if broadcast { [subgroup::shuffle(pair[0], 0), subgroup::shuffle(pair[1], 0)] } else { pair }
    }
}
