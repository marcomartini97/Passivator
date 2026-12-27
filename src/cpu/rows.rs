//! AVX2 and VNNI kernels of one quantized row block against one activation block, shared by the row products (`quant`) and the
//! packed tiles (`packed`).
//!
//! `fma`, `avx_vnni` and `vnni` have the same kernels, one module for each level of `sys::cpu`. VNNI joins a product and
//! its addition. All give the same sums, and `best` picks the module.
//!
//! Every function here is safe: it needs its CPU features from its caller, and `sys::cpu::on_cpu` is the only way in from ordinary
//! code. A scale multiplies the 16-bit sums of pairs, so each block ends in one register of 32-bit sums.
//! The largest sum is below 2^26, for Q6_K.
use super::quant::BlockQ8K;
use crate::sys::simd::{load_i8x16, load_i8x32, load_i16x16, load_u8x32};
use std::arch::x86_64::*;

/// The total of the eight lanes.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) fn sum(v: __m256i) -> i32 {
    let four = _mm_add_epi32(_mm256_extracti128_si256::<1>(v), _mm256_castsi256_si128(v));
    // The rest in general registers, two lanes a word.
    let (a, b) = (_mm_cvtsi128_si64(four), _mm_extract_epi64::<1>(four));
    [a, a >> 32, b, b >> 32].into_iter().fold(0, |total, lane| total.wrapping_add(lane as i32))
}

/// Lane `i` is the total of the lanes of `v[i]`. Each step interleaves two registers and adds the halves, which leaves
/// half as many registers with twice as many totals in each.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) fn sums(v: [__m256i; 8]) -> __m256 {
    let by_lane = |a, b| _mm256_add_epi32(_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
    let by_pair = |a, b| _mm256_add_epi32(_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));
    let [a, b, c, d, e, f, g, h] = v;
    let first = by_pair(by_lane(a, b), by_lane(c, d));
    let last = by_pair(by_lane(e, f), by_lane(g, h));
    // Both have their totals split between the 128-bit parts.
    let lower = _mm256_permute2x128_si256::<0x20>(first, last);
    let upper = _mm256_permute2x128_si256::<0x31>(first, last);
    _mm256_cvtepi32_ps(_mm256_add_epi32(lower, upper))
}

/// 256 signed products, those of each 16 times a scale.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) fn scaled(w: &[i8; 256], scales: &[i16; 16], x: &[i8; 256]) -> __m256i {
    let mut acc = _mm256_setzero_si256();
    let groups = w.as_chunks::<32>().0.iter().zip(x.as_chunks::<32>().0);
    for ((w, x), [a, b]) in groups.zip(scales.as_chunks::<2>().0) {
        let (w, x) = (load_i8x32(w), load_i8x32(x));
        let pairs = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w));
        let scale = _mm256_set_m128i(_mm_set1_epi16(*b), _mm_set1_epi16(*a));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, scale));
    }
    acc
}

/// The minima of Q4_K and Q5_K times the activation sums of their groups.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) fn minima(minima: &[u8; 8], x: &BlockQ8K) -> __m256i {
    let m = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(*minima)));
    // Each minimum goes with the two sums of its group.
    let m = _mm256_or_si256(m, _mm256_slli_epi32::<16>(m));
    _mm256_madd_epi16(m, load_i16x16(&x.bsums))
}

/// The kernels for each level, from what adds four products of bytes, or two of words, to every lane of a sum.
macro_rules! kernels { ($($(#[$m:meta])* $level:ident: $features:literal, $bytes:expr, $words:expr;)*) => { $(
        $(#[$m])*
        pub(super) mod $level {
            use super::*;

            /// 32 signed products. `x` never holds -128, so moving the sign of `w` over to it is exact.
            #[target_feature(enable = $features)]
            #[inline]
            pub(in crate::cpu) fn q8(w: &[i8; 32], x: &[i8; 32]) -> __m256i {
                let (w, x) = (load_i8x32(w), load_i8x32(x));
                ($bytes)(_mm256_setzero_si256(), _mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w))
            }

            /// The eight groups of Q4_K, or of Q5_K with its fifth bits in `high`, each times its scale.
            #[target_feature(enable = $features)]
            #[inline]
            pub(in crate::cpu) fn q4(
                codes: &[u8; 128],
                high: Option<&[u8; 32]>,
                scales: &[u8; 8],
                x: &BlockQ8K,
            ) -> __m256i {
                let (nibble, fifth) = (_mm256_set1_epi8(15), _mm256_set1_epi8(16));
                let mut bits = high.map(|h| load_u8x32(h));
                let mut acc = _mm256_setzero_si256();
                let groups = codes
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .zip(x.qs.as_chunks::<32>().0.as_chunks::<2>().0);
                for ((codes, [x0, x1]), [s0, s1]) in groups.zip(scales.as_chunks::<2>().0) {
                    let codes = load_u8x32(codes);
                    let mut a = _mm256_and_si256(codes, nibble);
                    let mut b = _mm256_and_si256(_mm256_srli_epi16::<4>(codes), nibble);
                    if let Some(h) = &mut bits {
                        // The next two groups' bits are the lowest two of each byte.
                        a = _mm256_or_si256(a, _mm256_and_si256(_mm256_slli_epi16::<4>(*h), fifth));
                        b = _mm256_or_si256(b, _mm256_and_si256(_mm256_slli_epi16::<3>(*h), fifth));
                        *h = _mm256_srli_epi16::<2>(*h);
                    }
                    let a = _mm256_maddubs_epi16(a, load_i8x32(x0));
                    let b = _mm256_maddubs_epi16(b, load_i8x32(x1));
                    acc = ($words)(acc, a, _mm256_set1_epi16(i16::from(*s0)));
                    acc = ($words)(acc, b, _mm256_set1_epi16(i16::from(*s1)));
                }
                acc
            }

            /// The sixteen groups of Q6_K, each times its scale. The codes are stored with 32 added, which the activation sums
            /// take out again.
            #[target_feature(enable = $features)]
            #[inline]
            pub(in crate::cpu) fn q6(low: &[u8; 128], high: &[u8; 64], scales: &[i8; 16], x: &BlockQ8K) -> __m256i {
                let (nibble, top) = (_mm256_set1_epi8(15), _mm256_set1_epi8(48));
                let scales = load_i8x16(scales);
                // Bytes 0 and 1 of the scales, eight times each; two more for every register of codes.
                let mut pick = _mm_set_epi64x(0x0101_0101_0101_0101, 0);
                let mut acc = _mm256_setzero_si256();
                let halves = low
                    .as_chunks::<32>()
                    .0
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(high.as_chunks::<32>().0);
                let x_parts = x.qs.as_chunks::<32>().0.as_chunks::<4>().0;
                for ((low, high), x) in halves.zip(x_parts) {
                    let (l0, l1, h) = (load_u8x32(&low[0]), load_u8x32(&low[1]), load_u8x32(high));
                    let upper = |v| _mm256_and_si256(_mm256_srli_epi16::<4>(v), nibble);
                    let join = |l, h| _mm256_or_si256(l, _mm256_and_si256(h, top));
                    let codes = [
                        join(_mm256_and_si256(l0, nibble), _mm256_slli_epi16::<4>(h)),
                        join(_mm256_and_si256(l1, nibble), _mm256_slli_epi16::<2>(h)),
                        join(upper(l0), h),
                        join(upper(l1), _mm256_srli_epi16::<2>(h)),
                    ];
                    for (codes, x) in codes.into_iter().zip(x) {
                        let pairs = _mm256_maddubs_epi16(codes, load_i8x32(x));
                        let scale = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, pick));
                        pick = _mm_add_epi8(pick, _mm_set1_epi8(2));
                        acc = ($words)(acc, pairs, scale);
                    }
                }
                let offset = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scales), load_i16x16(&x.bsums));
                _mm256_sub_epi32(acc, _mm256_slli_epi32::<5>(offset))
            }
        }
)* } }
kernels! {
    /// AVX2 alone. Two products of bytes fit 16 bits, as inputs are at most 127.
    fma: "avx2",
        |acc, a, b| _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1))),
        |acc, a, b| _mm256_add_epi32(acc, _mm256_madd_epi16(a, b));
    /// VNNI as CPUs without AVX-512 have it.
    avx_vnni: "avx2,avxvnni",
        |acc, a, b| _mm256_dpbusd_avx_epi32(acc, a, b),
        |acc, a, b| _mm256_dpwssd_avx_epi32(acc, a, b);
    /// The same instructions as AVX-512 has them.
    vnni: "avx512f,avx512bw,avx512vl,avx512vnni",
        |acc, a, b| _mm256_dpbusd_epi32(acc, a, b),
        |acc, a, b| _mm256_dpwssd_epi32(acc, a, b);
}

/// Returns what the function gives in the caller's module for the best level the CPU has, if it has any.
macro_rules! best { ($f:ident($($a:expr),*)) => {
    #[cfg(target_arch = "x86_64")]
    {
        if $crate::sys::cpu::vnni() {
            return vnni::$f($($a),*);
        }
        if $crate::sys::cpu::avx_vnni() {
            return avx_vnni::$f($($a),*);
        }
        if $crate::sys::cpu::fma() {
            return fma::$f($($a),*);
        }
    }
} }
pub(super) use best;
