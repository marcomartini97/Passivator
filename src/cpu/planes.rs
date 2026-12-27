//! Products of rows of Q2_K, Q3_K and IQ4_XS with inputs of full precision, 256 weights at a time.
//!
//! A core gets the weights of large experts from RAM more slowly than this multiplies them, so inputs of 8 bits would gain
//! nothing. With these, an expert gives the same on the CPU as on a GPU, and it does not matter which of them has time for it.
use super::{low_bits::Encoding, quant::WeightKind};
use crate::quant::iq::Kind;

const Q2: u8 = 2;
const Q3: u8 = 3;
const Q4: u8 = 4;

/// `outs[x][i]` becomes row `i` of `data` times `xs[x]`. False when there is no kernel for the type or the CPU.
pub(super) fn rows(kind: WeightKind, data: &[u8], xs: &[&[f32]], outs: &mut [&mut [f32]]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if crate::sys::cpu::vnni_f16c() || crate::sys::cpu::fma_f16c() {
        match kind {
            WeightKind::Low(Encoding::Q2K) => all::<Q2>(data, xs, outs),
            WeightKind::Low(Encoding::Q3K) => all::<Q3>(data, xs, outs),
            WeightKind::Grid(Kind::FourXs) => all::<Q4>(data, xs, outs),
            _ => return false,
        }
        return true;
    }
    let _ = (kind, data, xs, outs);
    false
}
/// Bytes of a block.
#[cfg(target_arch = "x86_64")]
const fn bytes(kind: u8) -> usize {
    match kind {
        Q2 => 84,
        Q3 => 110,
        _ => 136,
    }
}
/// For each 16 weights of a block, what a code counts and what to take off.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn steps<const T: u8>(b: &[u8]) -> ([f32; 16], [f32; 16]) {
    use super::quant::{part, read_f16};
    match T {
        Q2 => {
            let (unit, lower) = (read_f16(b, 80), read_f16(b, 82));
            let s: &[u8; 16] = part(b, 0);
            (s.map(|s| unit * f32::from(s & 15)), s.map(|s| lower * f32::from(s >> 4)))
        }
        Q3 => {
            let (low, top, unit) = (u64::from_le_bytes(*part(b, 96)), u32::from_le_bytes(*part(b, 104)), read_f16(b, 108));
            let scale = |g: usize| {
                let (low, top) = (low >> (8 * (g % 8) + g / 8 * 4) & 15, top >> (8 * (g % 4) + g / 4 * 2) & 3);
                unit * ((low as u32 | top << 4) as i32 - 32) as f32
            };
            (std::array::from_fn(scale), [0.; 16])
        }
        _ => {
            let (unit, tops) = (read_f16(b, 0), u16::from_le_bytes(*part(b, 2)));
            let scale = |i: usize| i32::from(b[4 + i / 2] >> (4 * (i % 2)) & 15) + i32::from(tops >> (2 * i) & 3) * 16 - 32;
            (std::array::from_fn(|g| unit * scale(g / 2) as f32), [0.; 16])
        }
    }
}
#[cfg(target_arch = "x86_64")]
fn all<const T: u8>(data: &[u8], xs: &[&[f32]], outs: &mut [&mut [f32]]) {
    let mut at = 0;
    while at < xs.len() {
        let (xs, outs) = (&xs[at..], &mut outs[at..]);
        at += match (crate::sys::cpu::vnni_f16c(), xs.len()) {
            (true, 4..) => wide::rows::<4, T>(data, xs, outs),
            (true, _) => wide::rows::<1, T>(data, xs, outs),
            (_, 4..) => narrow::rows::<4, T>(data, xs, outs),
            _ => narrow::rows::<1, T>(data, xs, outs),
        };
    }
}

#[cfg(target_arch = "x86_64")]
mod wide {
    use super::*;
    use crate::{
        cpu::quant::part,
        quant::grids::FOUR,
        sys::{
            cpu,
            simd::{load_f32x16, load_u8x32, load_u8x64},
        },
    };
    use std::arch::x86_64::*;

    /// The group in lane `l` of vector `v`.
    const fn group(kind: u8, v: usize, l: usize) -> usize {
        // Halves of bytes for groups next to each other, or pairs of bits for runs of two groups.
        if kind == Q4 { v / 2 * 8 + 2 * l + v % 2 } else { 2 * v + l % 2 + l / 2 * 8 }
    }
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,f16c")]
    #[inline]
    fn planes(v: __m512i) -> [__m512i; 4] {
        let three = _mm512_set1_epi8(3);
        [v, _mm512_srli_epi16::<2>(v), _mm512_srli_epi16::<4>(v), _mm512_srli_epi16::<6>(v)].map(|v| _mm512_and_si512(v, three))
    }
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,f16c")]
    #[inline]
    // Codes in vectors whose 128-bit lanes are groups of 16.
    fn read<const T: u8>(b: &[u8]) -> [__m512i; 4] {
        match T {
            Q2 => planes(load_u8x64(part(b, 16))),
            Q3 => {
                // The third bit of runs 0 to 3 and of 4 to 7. A code without it is negative.
                let high = load_u8x32(part(b, 0));
                let high = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(high), _mm256_srli_epi16::<4>(high));
                let bits = [_mm512_slli_epi16::<2>(high), _mm512_slli_epi16::<1>(high), high, _mm512_srli_epi16::<1>(high)];
                let (four, mut codes) = (_mm512_set1_epi8(4), planes(load_u8x64(part(b, 32))));
                for (c, bit) in codes.iter_mut().zip(bits) {
                    *c = _mm512_sub_epi8(_mm512_or_si512(*c, _mm512_and_si512(bit, four)), four);
                }
                codes
            }
            _ => {
                let nibble = _mm512_set1_epi8(15);
                let table = _mm512_broadcast_i32x4(crate::sys::simd::load_i8x16(&FOUR));
                let of = |v| _mm512_shuffle_epi8(table, _mm512_and_si512(v, nibble));
                let (v, w) = (load_u8x64(part(b, 8)), load_u8x64(part(b, 72)));
                [of(v), of(_mm512_srli_epi16::<4>(v)), of(w), of(_mm512_srli_epi16::<4>(w))]
            }
        }
    }
    cpu::on_cpu! { vnni_f16c =>
        /// `N` inputs, so that their sums stay in registers. Gives back `N`.
        pub(super) fn rows<const N: usize, const T: u8>(data: &[u8], xs: &[&[f32]], outs: &mut [&mut [f32]]) -> usize {
            let (xs, outs) = (xs.first_chunk::<N>().unwrap(), outs.first_chunk_mut::<N>().unwrap());
            let xs = xs.map(|x| x.as_chunks::<16>().0.as_chunks::<16>().0);
            let bytes = bytes(T);
            for (i, row) in data.chunks_exact(xs[0].len() * bytes).enumerate() {
                let mut sums = [[_mm512_setzero_ps(); 4]; N];
                for (j, b) in row.chunks_exact(bytes).enumerate() {
                    let (codes, (scales, lower)) = (read::<T>(b), steps::<T>(b));
                    for v in 0..4 {
                        let c = codes[v];
                        let lanes = [_mm512_castsi512_si128(c), _mm512_extracti32x4_epi32::<1>(c), _mm512_extracti32x4_epi32::<2>(c), _mm512_extracti32x4_epi32::<3>(c)];
                        for (l, c) in lanes.into_iter().enumerate() {
                            let g = group(T, v, l);
                            let c = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c));
                            let w = _mm512_fmsub_ps(c, _mm512_set1_ps(scales[g]), _mm512_set1_ps(lower[g]));
                            for (sums, x) in sums.iter_mut().zip(&xs) {
                                sums[l] = _mm512_fmadd_ps(w, load_f32x16(&x[j][g]), sums[l]);
                            }
                        }
                    }
                }
                for (out, [a, b, c, d]) in outs.iter_mut().zip(sums) {
                    out[i] = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a, b), _mm512_add_ps(c, d)));
                }
            }
            N
        }
    }
}

/// The same with AVX2, 32 codes at a time.
#[cfg(target_arch = "x86_64")]
mod narrow {
    use super::*;
    use crate::{
        cpu::quant::part,
        quant::grids::FOUR,
        sys::{
            cpu,
            simd::{load_f32x8, load_i8x16, load_u8x32, total},
        },
    };
    use std::arch::x86_64::*;

    /// The codes of groups `2 * r` and `2 * r + 1`.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    fn read<const T: u8>(b: &[u8], r: usize) -> __m256i {
        // Pair `r % 4` of the bits of every byte.
        let pair = |at: usize| {
            let v = _mm256_srl_epi16(load_u8x32(part(b, at + r / 4 * 32)), _mm_cvtsi32_si128(2 * (r % 4) as i32));
            _mm256_and_si256(v, _mm256_set1_epi8(3))
        };
        match T {
            Q2 => pair(16),
            Q3 => {
                // A code without the third bit is negative.
                let bit = _mm256_set1_epi8((1u8 << r).cast_signed());
                let without = _mm256_cmpeq_epi8(_mm256_and_si256(load_u8x32(part(b, 0)), bit), _mm256_setzero_si256());
                _mm256_sub_epi8(pair(32), _mm256_and_si256(without, _mm256_set1_epi8(4)))
            }
            _ => {
                let v = load_i8x16(&part::<16>(b, 8 + 16 * r).map(u8::cast_signed));
                let v = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16::<4>(v), v), _mm256_set1_epi8(15));
                _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(load_i8x16(&FOUR)), v)
            }
        }
    }
    cpu::on_cpu! { fma_f16c =>
        /// `N` inputs, whose sums stay in registers: four for one input, or two each. Gives back `N`.
        pub(super) fn rows<const N: usize, const T: u8>(data: &[u8], xs: &[&[f32]], outs: &mut [&mut [f32]]) -> usize {
            let (xs, outs) = (xs.first_chunk::<N>().unwrap(), outs.first_chunk_mut::<N>().unwrap());
            let xs = xs.map(|x| x.as_chunks::<8>().0.as_chunks::<4>().0.as_chunks::<8>().0);
            let (bytes, turn) = (bytes(T), if N == 1 { 4 } else { 2 });
            for (i, row) in data.chunks_exact(xs[0].len() * bytes).enumerate() {
                let mut sums = [[_mm256_setzero_ps(); 4]; N];
                for (j, b) in row.chunks_exact(bytes).enumerate() {
                    let (scales, lower) = steps::<T>(b);
                    for r in 0..8 {
                        let c = read::<T>(b, r);
                        let (c, d) = (_mm256_castsi256_si128(c), _mm256_extracti128_si256::<1>(c));
                        let eights = [c, _mm_unpackhi_epi64(c, c), d, _mm_unpackhi_epi64(d, d)];
                        for (l, c) in eights.into_iter().enumerate() {
                            let g = 2 * r + l / 2;
                            let c = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c));
                            let w = _mm256_fmsub_ps(c, _mm256_set1_ps(scales[g]), _mm256_set1_ps(lower[g]));
                            for (sums, x) in sums.iter_mut().zip(&xs) {
                                sums[l % turn] = _mm256_fmadd_ps(w, load_f32x8(&x[j][r][l]), sums[l % turn]);
                            }
                        }
                    }
                }
                for (out, [a, b, c, d]) in outs.iter_mut().zip(sums) {
                    out[i] = total(_mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d)));
                }
            }
            N
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sys::cpu::limit;

    #[test]
    fn products_match_the_decoded_weights() {
        let mut seed = 77u32;
        let mut byte = || {
            seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1);
            (seed >> 24) as u8
        };
        // With the places of the half floats.
        let kinds = [(10u32, 84usize, &[80usize, 82][..]), (11, 110, &[108]), (23, 136, &[0])];
        for (level, (kind, bytes, units)) in limit::ALL.into_iter().flat_map(|l| kinds.map(|k| (l, k))) {
            let (cols, count) = (768, 50);
            let mut data: Vec<u8> = (0..count * cols / 256 * bytes).map(|_| byte()).collect();
            for b in data.chunks_exact_mut(bytes) {
                units.iter().for_each(|&u| b[u + 1] = 0x38 | b[u + 1] & 0x83);
            }
            let floats = crate::quant::blocks::floats(kind, &data).unwrap();
            let xs: Vec<Vec<f32>> = (0..6).map(|_| (0..cols).map(|_| f32::from(byte()) / 64. - 2.).collect()).collect();
            let mut y = vec![0f32; 6 * count];
            let (xs, mut outs) = (xs.iter().map(Vec::as_slice).collect::<Vec<_>>(), y.chunks_mut(count).collect::<Vec<_>>());
            if !limit::with(level, || rows(WeightKind::from_gguf(kind).unwrap(), &data, &xs, &mut outs)) {
                continue;
            }
            for (x, y) in xs.iter().zip(y.chunks(count)) {
                for (w, y) in floats.chunks(cols).zip(y) {
                    let want: f64 = w.iter().zip(*x).map(|(w, x)| f64::from(*w) * f64::from(*x)).sum();
                    let size: f64 = w.iter().zip(*x).map(|(w, x)| f64::from(w * x).abs()).sum();
                    assert!((f64::from(*y) - want).abs() < 1e-6 * size, "{level:?}, type {kind}: {y}, not {want}");
                }
            }
        }
    }
}
