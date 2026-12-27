//! Safe, allocation-free SIMD building blocks for CPU inference.
//! Slice operations use element counts. Byte-encoded weights use little endian.
pub mod bits;
pub mod kernel;
use std::simd::{Simd, SimdElement, prelude::*};

/// Read a full vector or zero-pad the last partial group.
#[inline]
pub fn read<T: SimdElement + Default, const N: usize>(src: &[T]) -> Simd<T, N> {
    Simd::load_or_default(src)
}

/// Store as many lanes as fit, leaving the rest of the destination intact.
#[inline]
pub fn write<T: SimdElement, const N: usize>(dst: &mut [T], value: Simd<T, N>) -> usize {
    let count = N.min(dst.len());
    dst[..count].copy_from_slice(&value.as_array()[..count]);
    count
}

/// Missing table entries contribute zero.
#[inline]
pub fn lookup<T: SimdElement + Default, const N: usize>(
    table: &[T],
    indices: Simd<usize, N>,
) -> Simd<T, N> {
    Simd::gather_or_default(table, indices)
}

/// Expand binary16 values stored as native u16 bit patterns.
#[inline]
pub fn expand_half<const N: usize>(bits: Simd<u16, N>) -> Simd<f32, N> {
    Simd::<f16, N>::from_bits(bits).cast()
}

/// Pairwise tree with a fixed reduction order across CPU targets.
#[inline]
pub fn sum<const N: usize>(v: Simd<f32, N>) -> f32 {
    const { assert!(N.is_power_of_two()) }
    let mut a = v.to_array();
    let mut width = N;
    while width > 1 {
        width /= 2;
        for i in 0..width {
            a[i] += a[i + width];
        }
    }
    a[0]
}

/// Extract an unsigned field independently from each packed byte.
#[inline]
pub fn unpack<const OFFSET: u8, const WIDTH: u8, const N: usize>(
    bytes: Simd<u8, N>,
) -> Simd<u8, N> {
    const { assert!(OFFSET < 8 && WIDTH > 0 && WIDTH <= 8 - OFFSET) }
    (bytes >> OFFSET) & Simd::splat(u8::MAX >> (8 - WIDTH))
}

/// Saturating conversion for quantized activations.
#[inline]
pub fn narrow<const N: usize>(x: Simd<i32, N>) -> Simd<i8, N> {
    x.simd_clamp(Simd::splat(-128), Simd::splat(127)).cast()
}

/// Eight independent four-product accumulators. Widen before multiplying
/// so even four (-128)*(-128) terms remain exact.
#[derive(Clone, Copy, Debug, Default)]
pub struct Dot4(i32x8);

impl Dot4 {
    #[inline]
    pub fn lanes(self) -> i32x8 {
        self.0
    }

    #[inline]
    pub fn total(self) -> i32 {
        self.0.reduce_sum()
    }

    /// Accumulation wraps at 32 bits, like SIMD integer addition.
    #[inline]
    pub fn signed(&mut self, weights: i8x32, activations: i8x32) {
        self.accumulate(weights.cast(), activations.cast());
    }

    #[inline]
    pub fn unsigned(&mut self, weights: u8x32, activations: i8x32) {
        self.accumulate(weights.cast(), activations.cast());
    }

    #[inline]
    fn accumulate(&mut self, w: i16x32, x: i16x32) {
        let products = w * x;
        // Splitting even and odd lanes preserves adjacent groups of four.
        let (even, odd) = products
            .resize::<16>(0)
            .deinterleave(products.extract::<16, 16>());
        let pairs: i32x16 = even.cast::<i32>() + odd.cast::<i32>();
        let (left, right) = pairs.resize::<8>(0).deinterleave(pairs.extract::<8, 8>());
        self.0 += left + right;
    }
}

/// Concatenate two vectors in logical lane order.
#[inline]
pub fn concat<T: SimdElement + Default, const N: usize, const M: usize>(
    a: Simd<T, N>,
    b: Simd<T, N>,
) -> Simd<T, M> {
    const { assert!(M == 2 * N) }
    let mut result = a.resize::<M>(T::default());
    result.as_mut_array()[N..].copy_from_slice(b.as_array());
    result
}

#[inline]
pub fn split<T: SimdElement, const N: usize, const M: usize>(
    v: Simd<T, N>,
) -> (Simd<T, M>, Simd<T, M>) {
    const { assert!(N == 2 * M) }
    (v.extract::<0, M>(), Simd::from_slice(&v.as_array()[M..]))
}

/// Apply one sign bit per lane, with bit zero controlling lane zero.
#[inline]
pub fn apply_sign<const N: usize>(x: Simd<i8, N>, negative: u64) -> Simd<i8, N> {
    const { assert!(N <= 64) }
    Mask::<i8, N>::from_bitmask(negative).select(-x, x)
}

/// Sum adjacent pairs of signed 16-bit products with wrapping i32 output.
#[inline]
pub fn dot_pairs(a: i16x16, b: i16x16) -> i32x8 {
    let p = a.cast::<i32>() * b.cast::<i32>();
    let (a, b) = split::<_, 16, 8>(p);
    let (even, odd) = a.deinterleave(b);
    even + odd
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_memory() {
        let src = std::array::from_fn::<_, 40, _>(|i| i as u16 + 1);
        for n in 0..=39 {
            let v: u16x16 = read(&src[1..][..n]);
            let mut out = [999; 41];
            assert_eq!(write(&mut out[1..][..n], v), n.min(16));
            for i in 0..16 {
                assert_eq!(v[i], if i < n { src[i + 1] } else { 0 });
            }
            assert_eq!(&out[1..][..n.min(16)], &src[1..][..n.min(16)]);
            assert_eq!(out[0], 999);
            assert!(out[1 + n.min(16)..].iter().all(|&x| x == 999));
        }
        let idx = Simd::from_array([1, 0, 2, usize::MAX]);
        assert_eq!(lookup(&[5, 7], idx).to_array(), [7, 5, 0, 0]);
        assert_eq!(lookup::<i32, 4>(&[], idx), i32x4::splat(0));
    }
    #[test]
    fn floats() {
        let y = expand_half(u16x8::from_array([
            0, 0x8000, 0x3c00, 0xc000, 1, 0x7c00, 0xfc00, 0x7e00,
        ]));
        assert_eq!(y[1].to_bits(), (-0f32).to_bits());
        assert_eq!(
            &y.as_array()[2..7],
            &[1., -2., 2f32.powi(-24), f32::INFINITY, f32::NEG_INFINITY]
        );
        assert!(y[7].is_nan());
        assert_eq!(
            sum(f32x16::from_array(std::array::from_fn(|i| i as f32))),
            120.
        );
        assert_eq!(sum(f32x4::from_array([1e20, 1., -1e20, 2.])), 3.);
    }
    #[test]
    fn fields_and_layout() {
        for base in (0..256).step_by(32) {
            let v = u8x32::from_array(std::array::from_fn(|i| (base + i) as u8));
            let (a, b) = split::<_, 32, 16>(v);
            assert_eq!(concat(a, b), v);
            assert_eq!(unpack::<0, 4, 32>(v) + (unpack::<4, 4, 32>(v) << 4), v);
            assert_eq!(unpack::<0, 8, 32>(v), v);
        }
        assert_eq!(
            narrow(i32x4::from_array([i32::MIN, -3, 2, i32::MAX])).to_array(),
            [-128, -3, 2, 127]
        );
        assert_eq!(
            apply_sign(i8x4::from_array([1, -2, 3, -128]), 0b1011).to_array(),
            [-1, 2, 3, -128]
        );
    }
    #[test]
    fn dot_products_match_wide_reference() {
        let mut signed = Dot4::default();
        let mut unsigned = Dot4::default();
        let mut expected = [[0i32; 8]; 2];
        for k in 0..256 {
            let a = u8x32::from_array(std::array::from_fn(|i| (k + 17 * i) as u8));
            let x = i8x32::from_array(std::array::from_fn(|i| (3 * k + 11 * i) as i8));
            signed.signed(a.cast(), x);
            unsigned.unsigned(a, x);
            for j in 0..32 {
                expected[0][j / 4] += i32::from(a[j] as i8) * i32::from(x[j]);
                expected[1][j / 4] += i32::from(a[j]) * i32::from(x[j]);
            }
            assert_eq!(signed.lanes().to_array(), expected[0]);
            assert_eq!(unsigned.lanes().to_array(), expected[1]);
        }
        assert_eq!(unsigned.total(), expected[1].iter().sum::<i32>());
        let mut extreme = Dot4::default();
        extreme.unsigned(u8x32::splat(255), i8x32::splat(-128));
        assert_eq!(extreme.lanes(), i32x8::splat(-130560));
        let min = i16x16::splat(i16::MIN);
        assert_eq!(dot_pairs(min, min), i32x8::splat(i32::MIN));
    }
}
