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

#[cfg(pascal)]
#[inline(always)]
pub(crate) fn f16_to_f32(h: u32) -> f32 {
    // Branchless IEEE-754 f16 -> f32, exact for zero, subnormals, and normals.
    let sign = (h & 0x8000) << 16;
    let exp = h & 0x7c00;
    let mant = h & 0x03ff;
    let mask = ((exp == 0) as u32).wrapping_neg();
    let sub = sign | ((mant as f32) * f32::from_bits(0x3380_0000)).to_bits();
    let norm = sign | (((exp + 0x1c000) | mant) << 13);
    f32::from_bits((sub & mask) | (norm & !mask))
}

/// `c + a * b` for 16x8 and 8x8 half-float fragments, spread over a warp as in
/// `wmma::mma_m16n8k8_f32_f16`. On Pascal (`cfg(pascal)`), emulated via warp shuffles.
///
/// # Safety
/// All lanes of the warp call it together.
#[inline(always)]
pub(crate) unsafe fn mma_f16(c: [f32; 4], a: [u32; 2], b: u32) -> [f32; 4] {
    #[cfg(not(pascal))]
    // SAFETY: the caller brings all lanes of the warp.
    return unsafe { cuda_device::wmma::mma_m16n8k8_f32_f16(c, a, b) };
    #[cfg(pascal)]
    {
        let (g, l) = ((local_id() & 31) & !3, (local_id() & 3) * 8);
        let shfl = |v: u32, src: u32| subgroup::shuffle(f32::from_bits(v), src).to_bits();
        let unpack = |w: u32| (f16_to_f32(w & 0xffff), f16_to_f32(w >> 16));
        let mut d = c;
        let mut step = |p: u32| {
            let (a00, a01) = unpack(shfl(a[0], g + p));
            let (a10, a11) = unpack(shfl(a[1], g + p));
            let (b00, b01) = unpack(shfl(b, l + p));
            let (b10, b11) = unpack(shfl(b, l + 4 + p));
            d[0] += a00 * b00 + a01 * b01;
            d[1] += a00 * b10 + a01 * b11;
            d[2] += a10 * b00 + a11 * b01;
            d[3] += a10 * b10 + a11 * b11;
        };
        step(0);
        step(1);
        step(2);
        step(3);
        d
    }
}

/// `c + a * b` for 8x16 and 16x8 signed-byte fragments, spread over a warp as in
/// `wmma::mma_m8n8k16_s32_s8`. On Pascal (`cfg(pascal)`), emulated with `dp4a_s32`.
///
/// # Safety
/// All lanes of the warp call it together.
#[inline(always)]
pub(crate) unsafe fn mma_s8(c: [i32; 2], a: u32, b: u32) -> [i32; 2] {
    #[cfg(not(pascal))]
    // SAFETY: the caller brings all lanes of the warp.
    return unsafe { cuda_device::wmma::mma_m8n8k16_s32_s8(c, a, b) };
    #[cfg(pascal)]
    {
        let (g, l) = ((local_id() & 31) & !3, (local_id() & 3) * 8);
        let shfl = |v: u32, src: u32| subgroup::shuffle(f32::from_bits(v), src).to_bits();
        let mut d = c;
        let mut step = |p: u32| {
            let ap = shfl(a, g + p);
            let b0 = shfl(b, l + p);
            let b1 = shfl(b, l + 4 + p);
            d[0] = dotprod::dp4a_s32(ap, b0, d[0]);
            d[1] = dotprod::dp4a_s32(ap, b1, d[1]);
        };
        step(0);
        step(1);
        step(2);
        step(3);
        d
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
        mma_f16(mma_f16(c, a[0], b[0]), a[1], b[1])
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
    fn read_or_zero(self, i: Self::I, end: Self::I, read: impl FnOnce() -> f32) -> f32 {
        if i.0 < end.0 { read() } else { 0. }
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

/// Only even offsets reach the short loader, including the block scale.
#[inline(always)]
pub(crate) fn iq_group(
    kind: u32, b: usize, group: usize, byte: impl Fn(usize) -> u8, short: impl Fn(usize) -> u16,
) -> (usize, f32, u32) {
    let block = Offset(b * super::blocks::iq_bytes(kind));
    let (code, scale, signs) = super::blocks::iq_group(
        kind, block, Offset(group), |Offset(i)| Offset(byte(i) as usize),
        |Offset(i)| Offset(short(i) as usize), |Offset(i)| f16::from_bits(short(i)) as f32,
        |Offset(s)| Offset((s.count_ones() & 1) as usize),
    );
    (code.0, scale, signs.0 as u32)
}

#[inline(always)]
pub(crate) fn kv_code(index: usize, bits: u32, word: impl Fn(usize) -> u32) -> u32 {
    super::blocks::kv_code(Offset(index), bits, |Offset(i)| Offset(word(i) as usize)).0 as u32
}
