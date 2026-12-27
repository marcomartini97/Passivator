//! `std::simd` for the CPU kernels: loads, stores and reductions of slices, and under `ops` the few instructions that
//! `std::simd` cannot name and that the compiler does not find by itself (byte dot products, byte permutes and a few
//! more). Everything else in a kernel is plain `std::simd`.
//!
//! Functions here are `#[inline(always)]`, so in a kernel entered through `crate::sys::cpu` they are compiled for the features
//! of that kernel.
use super::bits::Bits;
use std::simd::{SimdElement, Swizzle};
pub use std::simd::{Mask, Select, Simd, StdFloat, prelude::*, simd_swizzle as swizzle};

/// The first bytes of `s` as a vector.
#[inline(always)]
pub fn load<V: Bits>(s: &[impl Bits]) -> V {
    assert!(size_of_val(s) >= size_of::<V>(), "a load past the end");
    let mut bytes = V::ZEROS;
    copy_bytes(s, bytes.as_mut());
    V::from_bytes(bytes)
}
/// Fills `to` with the first bytes of `s`.
#[inline(always)]
fn copy_bytes<T: Bits>(s: &[T], to: &mut [u8]) {
    for (to, item) in to.chunks_mut(size_of::<T>()).zip(s) {
        to.copy_from_slice(&item.to_bytes().as_ref()[..to.len()]);
    }
}
/// Writes `v` over the first bytes of `d`.
#[inline(always)]
pub fn store<T: Bits, V: Bits>(d: &mut [T], v: V) {
    assert!(size_of_val(d) >= size_of::<V>(), "a store past the end");
    for (item, from) in d.iter_mut().zip(v.to_bytes().as_ref().chunks(size_of::<T>())) {
        // The last item keeps the bytes that `v` does not reach.
        let mut bytes = item.to_bytes();
        bytes.as_mut()[..from.len()].copy_from_slice(from);
        *item = T::from_bytes(bytes);
    }
}
/// The bits of a vector as lanes of another type.
#[inline(always)]
pub fn recast<A: Bits, B: Bits>(a: A) -> B {
    const {
        assert!(size_of::<A>() == size_of::<B>());
    }
    let mut bytes = B::ZEROS;
    bytes.as_mut().copy_from_slice(a.to_bytes().as_ref());
    B::from_bytes(bytes)
}

/// `b` where the lanes do not compare, such as for NaN: one instruction, unlike `simd_max`.
#[inline(always)]
pub fn max<const N: usize>(a: Simd<f32, N>, b: Simd<f32, N>) -> Simd<f32, N> {
    a.simd_gt(b).select(a, b)
}
#[inline(always)]
pub fn min<const N: usize>(a: Simd<f32, N>, b: Simd<f32, N>) -> Simd<f32, N> {
    a.simd_lt(b).select(a, b)
}

struct Part<const AT: usize>;
impl<const AT: usize, const M: usize> Swizzle<M> for Part<AT> {
    const INDEX: [usize; M] = {
        let mut a = [0; M];
        let mut i = 0;
        while i < M {
            a[i] = AT + i;
            i += 1;
        }
        a
    };
}
/// Lanes `AT..AT + M`.
#[inline(always)]
pub fn part<const AT: usize, const M: usize, T: SimdElement, const N: usize>(
    v: Simd<T, N>,
) -> Simd<T, M> {
    <Part<AT> as Swizzle<M>>::swizzle(v)
}

/// The sum of the lanes, added in halves: 16 lanes to 8, to 4, to 2, to 1 (`reduce_sum` adds one after another).
#[inline(always)]
pub fn sum16(v: f32x16) -> f32 {
    sum8(part::<0, 8, _, 16>(v) + part::<8, 8, _, 16>(v))
}
#[inline(always)]
pub fn sum8(v: f32x8) -> f32 {
    sum4(part::<0, 4, _, 8>(v) + part::<4, 4, _, 8>(v))
}
#[inline(always)]
pub fn sum4(v: f32x4) -> f32 {
    let s = v + swizzle!(v, [2, 3, 2, 3]);
    s[0] + s[1]
}
/// The same, but the last four lanes are added as neighbours.
#[inline(always)]
pub fn sum8_pairs(v: f32x8) -> f32 {
    let s = part::<0, 4, _, 8>(v) + part::<4, 4, _, 8>(v);
    (s[0] + s[1]) + (s[2] + s[3])
}

/// `v`, negated where the bit of a lane is set.
#[inline(always)]
pub fn negate(v: i8x64, bits: u64) -> i8x64 {
    Mask::<i8, 64>::from_bitmask(bits).select(-v, v)
}

/// Half floats, widened.
#[inline(always)]
pub fn halves<const N: usize>(s: &[impl Bits]) -> Simd<f32, N>
where
    Simd<u16, N>: Bits,
{
    widen(load(s))
}

#[inline(always)]
pub fn widen<const N: usize>(half: Simd<u16, N>) -> Simd<f32, N> {
    Simd::<f16, N>::from_bits(half).cast()
}

#[inline(always)]
pub fn zero<V: Bits>() -> V {
    V::from_bytes(V::ZEROS)
}

/// The first 8 bytes of `s`, and zeros after them.
#[inline(always)]
pub fn load_low<V: Bits>(s: &[impl Bits]) -> V {
    recast(u64x2::from_array([load::<u64>(s), 0]))
}

/// Vectors with two halves.
pub trait Halves: Sized {
    type Half;
    fn halves(self) -> [Self::Half; 2];
}
/// Vectors that are the half of another.
pub trait Double: Sized + Copy {
    type Double;
    fn join(self, high: Self) -> Self::Double;
}
macro_rules! halves { ($($t:ident $n:literal $m:literal),*) => { $(
    impl Halves for Simd<$t, $n> {
        type Half = Simd<$t, $m>;
        #[inline(always)]
        fn halves(self) -> [Self::Half; 2] { [part::<0, $m, _, $n>(self), part::<$m, $m, _, $n>(self)] }
    }
    impl Double for Simd<$t, $m> {
        type Double = Simd<$t, $n>;
        #[inline(always)]
        fn join(self, high: Self) -> Self::Double { swizzle!(self, high, const { let mut at = [0; $n]; let mut i = 0; while i < $n { at[i] = i; i += 1; } at }) }
    }
)* } }
halves!(u8 64 32, u8 32 16, u8 16 8, u8 8 4, i8 64 32, i8 32 16, i8 16 8, u16 32 16, u16 16 8, u16 8 4, i16 32 16, i16 16 8, i16 8 4,
    u32 16 8, u32 8 4, i32 32 16, i32 16 8, i32 8 4, u64 8 4, u64 4 2, i64 8 4, i64 4 2, f32 16 8, f32 8 4);
#[inline(always)]
pub fn low<V: Halves>(v: V) -> V::Half {
    let [low, _] = v.halves();
    low
}
#[inline(always)]
pub fn high<V: Halves>(v: V) -> V::Half {
    let [_, high] = v.halves();
    high
}
#[inline(always)]
pub fn join<V: Double>(low: V, high: V) -> V::Double {
    low.join(high)
}
/// `v` in both halves.
#[inline(always)]
pub fn twice<V: Double>(v: V) -> V::Double {
    v.join(v)
}

/// Lanes for the sums of neighbours: the even (`AT` 0) or odd (1) lanes of two vectors, by their 128-bit parts of `P` lanes.
struct Pairs<const AT: usize, const P: usize>;
impl<const AT: usize, const P: usize, const M: usize> Swizzle<M> for Pairs<AT, P> {
    const INDEX: [usize; M] = {
        let (mut at, mut i) = ([0; M], 0);
        while i < M {
            // Half a part from the first vector, half from the second.
            let (part, k) = (i / P, i % P);
            at[i] = part * P
                + AT
                + if k < P / 2 {
                    2 * k
                } else {
                    M + 2 * (k - P / 2)
                };
            i += 1;
        }
        at
    };
}
macro_rules! hadds { ($($name:ident $n:literal),*) => { $(
    /// The sums of neighbours, of `a` and `b` in turn for every two lanes.
    #[inline(always)]
    pub fn $name(a: Simd<i32, $n>, b: Simd<i32, $n>) -> Simd<i32, $n> { Pairs::<0, 4>::concat_swizzle(a, b) + Pairs::<1, 4>::concat_swizzle(a, b) }
)* } }
hadds!(hadd128 4, hadd256 8);

/// The sums of neighbours.
#[inline(always)]
pub fn pair_sums(v: i32x16) -> i32x8 {
    let (even, odd) = low(v).deinterleave(high(v));
    even + odd
}

/// `a` and `b` in turn, a 128-bit part of `P` lanes each.
struct Parts<const P: usize>;
impl<const P: usize, const N: usize> Swizzle<N> for Parts<P> {
    // Lanes of `a` are 0..N / 2.
    const INDEX: [usize; N] = {
        let (mut at, mut i) = ([0; N], 0);
        while i < N {
            at[i] = i / (2 * P) * P + i % P + i / P % 2 * (N / 2);
            i += 1;
        }
        at
    };
}
macro_rules! packs { ($($name:ident $t:ident $n:literal $p:literal -> $to:ident $m:literal;)*) => { $(
    /// The lanes of `a` and `b`, saturated, in turn for each 128 bits.
    #[inline(always)]
    pub fn $name(a: Simd<$t, $n>, b: Simd<$t, $n>) -> Simd<$to, $m> {
        <Parts<$p> as Swizzle<$m>>::swizzle(join(a, b)).simd_clamp(Simd::splat($to::MIN as $t), Simd::splat($to::MAX as $t)).cast()
    }
)* } }
packs! {
    packs32_128 i32 4 4 -> i16 8; packs32_256 i32 8 4 -> i16 16; packs16_256 i16 16 8 -> i8 32;
    packus32_256 i32 8 4 -> u16 16; packus16_128 i16 8 8 -> u8 16; packus16_256 i16 16 8 -> u8 32;
}

/// Shifts of byte lanes. CPUs shift 16 bits at the least, and a shift of `u8` lanes takes a second mask to hide that.
pub trait Bytes {
    /// The bits of each byte from bit `at` on, under `mask`, which has no more bits than are left there.
    fn field(self, at: usize, mask: u8) -> Self;
    /// `self << by` for bytes that lose no set bit by it.
    fn up(self, by: usize) -> Self;
}
macro_rules! bytes { ($($n:literal),*) => { $(impl Bytes for Simd<u8, $n> {
    #[inline(always)]
    fn field(self, at: usize, mask: u8) -> Self {
        debug_assert!(mask as u32 <= 255 >> at);
        recast::<_, Self>(recast::<_, Simd<u16, { $n / 2 }>>(self) >> Simd::splat(at as u16)) & Self::splat(mask)
    }
    #[inline(always)]
    fn up(self, by: usize) -> Self { recast(recast::<_, Simd<u16, { $n / 2 }>>(self) << Simd::splat(by as u16)) }
})* } }
bytes!(16, 32, 64);

/// `*entry`, read on its own: the compiler may not merge several of these into a gather.
#[inline(always)]
pub fn load_once<T: Copy>(entry: &T) -> T {
    // SAFETY: a reference points to a valid value.
    unsafe { std::ptr::read_volatile(entry) }
}

/// Asks for the cache line of `p`, which may be any address.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn prefetch<T: ?Sized>(p: *const T) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
    // SAFETY: a prefetch never faults, and SSE is part of x86-64.
    unsafe { _mm_prefetch::<_MM_HINT_T0>(p.cast()) }
}

/// Defines the instructions that have no counterpart in `std::simd` twice: in `ops` for kernels compiled for the features of the
/// build, and in `rt` for kernels entered through `crate::sys::cpu`, as functions that need their features from the caller.
macro_rules! instructions { ($($(#[$m:meta])* [$cfg:meta, $features:literal] fn $n:ident($($a:ident: $t:ty),*) -> $r:ty { $body:expr })*) => {
    /// Instructions without a counterpart in `std::simd`, where the build has them.
    #[cfg(target_arch = "x86_64")]
    pub mod ops {
        use super::*;
        #[allow(unused_imports)]
        use std::arch::x86_64::*;
        $(
            $(#[$m])* #[cfg($cfg)] #[inline(always)]
            pub fn $n($($a: $t),*) -> $r {
                // SAFETY: the instruction only computes, and the build has its features.
                unsafe { $body }
            }
        )*
    }
    /// The same for kernels whose features are found at run time.
    #[cfg(target_arch = "x86_64")]
    pub mod rt {
        use super::*;
        use std::arch::x86_64::*;
        $( $(#[$m])* #[target_feature(enable = $features)] #[inline] pub fn $n($($a: $t),*) -> $r { $body } )*
        pub use super::memory::*;
    }
} }
instructions! {
    /// Products of unsigned and signed bytes, neighbours added with saturation.
    [target_feature = "ssse3", "ssse3"] fn maddubs128(a: u8x16, b: i8x16) -> i16x8 { _mm_maddubs_epi16(a.into(), b.into()).into() }
    [target_feature = "avx2", "avx2"] fn maddubs256(a: u8x32, b: i8x32) -> i16x16 { _mm256_maddubs_epi16(a.into(), b.into()).into() }
    [target_feature = "avx512bw", "avx512bw"] fn maddubs512(a: u8x64, b: i8x64) -> i16x32 { _mm512_maddubs_epi16(a.into(), b.into()).into() }
    /// The products of neighbouring pairs, added. The compiler finds this instruction for the portable form too, but not
    /// where it knows that an input is small: it then multiplies 32-bit lanes, which is slower.
    [target_feature = "sse2", "sse2"] fn madd128(a: i16x8, b: i16x8) -> i32x4 { _mm_madd_epi16(a.into(), b.into()).into() }
    [target_feature = "avx2", "avx2"] fn madd256(a: i16x16, b: i16x16) -> i32x8 { _mm256_madd_epi16(a.into(), b.into()).into() }
    [target_feature = "avx512bw", "avx512bw"] fn madd512(a: i16x32, b: i16x32) -> i32x16 { _mm512_madd_epi16(a.into(), b.into()).into() }
    /// `a` times the sign (-1, 0, 1) of `b`.
    [target_feature = "ssse3", "ssse3"] fn sign128(a: i8x16, b: i8x16) -> i8x16 { _mm_sign_epi8(a.into(), b.into()).into() }
    [target_feature = "avx2", "avx2"] fn sign256(a: i8x32, b: i8x32) -> i8x32 { _mm256_sign_epi8(a.into(), b.into()).into() }
    /// Byte i is byte `at[i] % 16` of `table`, or 0 where `at[i]` is 128 or more; each 128 bits have their own table.
    [target_feature = "ssse3", "ssse3"] fn shuffle128(table: u8x16, at: u8x16) -> u8x16 { _mm_shuffle_epi8(table.into(), at.into()).into() }
    [target_feature = "avx2", "avx2"] fn shuffle256(table: u8x32, at: u8x32) -> u8x32 { _mm256_shuffle_epi8(table.into(), at.into()).into() }
    [target_feature = "avx512bw", "avx512bw"] fn shuffle512(table: u8x64, at: u8x64) -> u8x64 { _mm512_shuffle_epi8(table.into(), at.into()).into() }
    /// `sum` plus the products of unsigned and signed bytes, four a lane.
    [target_feature = "avx512vnni", "avx512f,avx512vnni"] fn dpbusd512(sum: i32x16, a: u8x64, b: i8x64) -> i32x16 { _mm512_dpbusd_epi32(sum.into(), a.into(), b.into()).into() }
    [all(target_feature = "avx512vnni", target_feature = "avx512vl"), "avx512vnni,avx512vl"]
    fn dpbusd256(sum: i32x8, a: u8x32, b: i8x32) -> i32x8 { _mm256_dpbusd_epi32(sum.into(), a.into(), b.into()).into() }
    /// The same instruction in its AVX encoding, for CPUs without AVX-512.
    [target_feature = "avxvnni", "avxvnni"] fn dpbusd_avx(sum: i32x8, a: u8x32, b: i8x32) -> i32x8 { _mm256_dpbusd_avx_epi32(sum.into(), a.into(), b.into()).into() }
    /// Lane i is lane `at[i]` of `table`, by the low bits of `at[i]`.
    [target_feature = "avx512f", "avx512f"] fn pick16(table: f32x16, at: i32x16) -> f32x16 { _mm512_permutexvar_ps(at.into(), table.into()).into() }
    [target_feature = "avx512bw", "avx512bw"] fn pick32(table: u16x32, at: u16x32) -> u16x32 { _mm512_permutexvar_epi16(at.into(), table.into()).into() }
    [target_feature = "avx512bw", "avx512bw"] fn pick32_of2(a: u16x32, b: u16x32, at: u16x32) -> u16x32 { _mm512_permutex2var_epi16(a.into(), at.into(), b.into()).into() }
    [target_feature = "avx512vbmi", "avx512vbmi"] fn pick64(table: u8x64, at: u8x64) -> u8x64 { _mm512_permutexvar_epi8(at.into(), table.into()).into() }
    [target_feature = "avx512vbmi", "avx512vbmi"] fn pick64_of2(a: u8x64, b: u8x64, at: u8x64) -> u8x64 { _mm512_permutex2var_epi8(a.into(), at.into(), b.into()).into() }
    /// Byte i is the 8 bits of its 64-bit lane of `v` from bit `at[i]` on.
    [all(target_feature = "avx512vbmi", target_feature = "avx512vl"), "avx512vbmi,avx512vl"]
    fn multishift(v: u64x4, at: u8x32) -> u8x32 { _mm256_multishift_epi64_epi8(at.into(), v.into()).into() }
    /// The low 16 bits of the 32 bits `high:low`, shifted right.
    [target_feature = "avx512vbmi2", "avx512vbmi2"] fn funnel_shr(low: u16x32, high: u16x32, by: u16x32) -> u16x32 { _mm512_shrdv_epi16(low.into(), high.into(), by.into()).into() }
    /// The sums of eight bytes each.
    [target_feature = "avx512bw", "avx512bw"] fn sum_bytes(v: u8x64) -> u64x8 { _mm512_sad_epu8(v.into(), _mm512_setzero_si512()).into() }
    /// The nearest integers (`i32::MIN` for those that do not fit), in one instruction.
    [target_feature = "sse2", "sse2"] fn round128(v: f32x4) -> i32x4 { _mm_cvtps_epi32(v.into()).into() }
    [target_feature = "avx", "avx"] fn round256(v: f32x8) -> i32x8 { _mm256_cvtps_epi32(v.into()).into() }
    [target_feature = "avx512f", "avx512f"] fn round512(v: f32x16) -> i32x16 { _mm512_cvtps_epi32(v.into()).into() }
    /// About 1 / v, to 14 bits.
    [target_feature = "avx512f", "avx512f"] fn recip14(v: f32x16) -> f32x16 { _mm512_rcp14_ps(v.into()).into() }
    /// The low bits of `v`, moved to the bits set in `mask`.
    [target_feature = "bmi2", "bmi2"] fn deposit32(v: u32, mask: u32) -> u32 { _pdep_u32(v, mask) }
    [target_feature = "bmi2", "bmi2"] fn deposit64(v: u64, mask: u64) -> u64 { _pdep_u64(v, mask) }
    /// The bits of `v` that are set in `mask`, moved together.
    [target_feature = "bmi2", "bmi2"] fn extract64(v: u64, mask: u64) -> u64 { _pext_u64(v, mask) }
}

/// Reads of memory through an instruction, for `rt`.
#[cfg(target_arch = "x86_64")]
mod memory {
    use super::*;
    use std::arch::x86_64::*;
    /// The bytes of `s`, up to 64, and zeros after them.
    #[target_feature(enable = "avx512bw")]
    #[inline]
    pub fn load_start(s: &[u8]) -> u8x64 {
        let keep = if s.len() < 64 { (1 << s.len()) - 1 } else { !0 };
        // SAFETY: the mask leaves out every byte past the end, and masked bytes are not read.
        unsafe { _mm512_maskz_loadu_epi8(keep, s.as_ptr().cast()) }.into()
    }
    macro_rules! gather { ($($name:ident $f:literal: $n:literal, $at:ty => $to:ty, $int:ty;)*) => { $(
        /// The entries of `table` at the indices `at`, whose bits past the table are ignored.
        #[target_feature(enable = $f)]
        #[inline]
        pub fn $name<T: SimdElement + Default, const N: usize>(table: &[T; N], at: $at) -> $to
        where
            Simd<T, $n>: Bits,
        {
            const { assert!(N.is_power_of_two() && N <= 1 << 30) };
            let at = at & Simd::splat(N as $int - 1);
            recast(Simd::<T, $n>::gather_or_default(table, at.cast()))
        }
    )* } }
    gather! {
        gather8x32 "avx2": 8, i32x8 => i32x8, i32;
        gather16x32 "avx512f": 16, i32x16 => i32x16, i32;
        gather8x64 "avx512f": 8, i64x8 => i64x8, i64;
    }
}
/// `rt`'s gathers for a build that has them.
#[cfg(target_arch = "x86_64")]
pub mod gathers {
    #[allow(unused_imports)]
    use super::*;
    macro_rules! gathers { ($($name:ident $f:literal $of:ty, $at:ty => $to:ty;)*) => { $(
        #[cfg(target_feature = $f)]
        #[inline(always)]
        pub fn $name<T: SimdElement + Default, const N: usize>(table: &[T; N], at: $at) -> $to
        where
            $of: Bits,
        {
            // SAFETY: the build has the feature.
            unsafe { memory::$name(table, at) }
        }
    )* } }
    gathers! { gather8x32 "avx2" Simd<T, 8>, i32x8 => i32x8; gather16x32 "avx512f" Simd<T, 16>, i32x16 => i32x16; gather8x64 "avx512f" Simd<T, 8>, i64x8 => i64x8; }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unaligned_byte_views() {
        let src = std::array::from_fn::<_, 34, _>(|i| i as u8);
        let v: u32x8 = load(&src[1..]);
        let mut dst = [99u8; 34];
        store(&mut dst[1..], v);
        assert_eq!(&dst[1..33], &src[1..33]);
        assert_eq!((dst[0], dst[33]), (99, 99));
        assert_eq!(recast::<_, u8x32>(v).as_array(), &src[1..33]);
        let mut wide = [u32::MAX; 2];
        store(&mut wide, u8x4::splat(1).resize::<2>(0));
        assert_eq!(wide[0].to_ne_bytes(), [1, 1, 255, 255]);
        assert_eq!(wide[1], u32::MAX);
        assert_eq!(load::<u8x2>(&[u32::from_ne_bytes([3, 4, 5, 6])]).to_array(), [3, 4]);
        assert_eq!(load_low::<u64x2>(&[5u64]).to_array(), [5, 0]);
        assert_eq!(zero::<f32x8>(), f32x8::splat(0.0));
        assert!(std::panic::catch_unwind(|| load::<u32x8>(&src[..31])).is_err());
        assert!(std::panic::catch_unwind(|| store(&mut [0u8; 31], v)).is_err());
    }

    #[test]
    fn lanes_and_conversions() {
        let v = f32x16::from_array(std::array::from_fn(|i| i as f32));
        assert_eq!(sum16(v), 120.0);
        assert_eq!(join(low(v), high(v)), v);
        assert_eq!(
            halves::<4>(&[0x3c00u16, 0xc000, 0, 0x4000]).to_array(),
            [1., -2., 0., 2.]
        );
        let bytes = u8x32::from_array(std::array::from_fn(|i| (i * 7) as u8));
        assert_eq!(bytes.field(4, 15), bytes >> 4);
        assert_eq!(bytes.field(0, 15).up(4), bytes << 4);
        let p = packs32_256(i32x8::splat(i32::MIN), i32x8::splat(i32::MAX));
        for i in 0..16 {
            assert_eq!(p[i], if i % 8 < 4 { i16::MIN } else { i16::MAX });
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn runtime_features() {
        if is_x86_feature_detected!("avx2") {
            let at = i32x8::from_array([-1, 0, 1, 2, 3, 4, 5, 6]);
            // SAFETY: checked AVX2 above.
            let got = unsafe { rt::gather8x32(&[10i32, 20, 30, 40], at) };
            assert_eq!(got.to_array(), [40, 10, 20, 30, 40, 10, 20, 30]);
            // SAFETY: checked AVX2 above.
            let sat = unsafe { rt::maddubs256(u8x32::splat(255), i8x32::splat(127)) };
            assert_eq!(sat, i16x16::splat(i16::MAX));
        }
        if is_x86_feature_detected!("avx512bw") {
            for n in 0..=65 {
                let src = [42; 65];
                // SAFETY: checked AVX-512BW above.
                let got = unsafe { rt::load_start(&src[..n]) };
                assert_eq!(got, crate::sys::vectors::read(&src[..n]));
            }
        }
    }
}
