//! Products of rows of the types whose blocks have 32 or 64 weights with inputs of full precision. Each 16 weights become
//! floats on their way, so one loop serves codes with a step and an offset, tables and small floats.
use super::{low_bits::Encoding, quant::WeightKind};

/// `outs[x][i]` becomes row `i` of `data` times `xs[x]`. False when there is no kernel for the type or the CPU.
pub(super) fn rows(kind: WeightKind, data: &[u8], xs: &[&[f32]], outs: &mut [&mut [f32]]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if let (WeightKind::Low(Encoding::Other(kind)), true) = (kind, crate::sys::cpu::vnni_f16c() || crate::sys::cpu::fma_f16c()) {
        match kind {
            2 => all::<2>(data, xs, outs),
            3 => all::<3>(data, xs, outs),
            6 => all::<6>(data, xs, outs),
            7 => all::<7>(data, xs, outs),
            42 => all::<42>(data, xs, outs),
            130 => all::<130>(data, xs, outs),
            131 => all::<131>(data, xs, outs),
            132 => all::<132>(data, xs, outs),
            133 => all::<133>(data, xs, outs),
            134 => all::<134>(data, xs, outs),
            _ => return false,
        }
        return true;
    }
    let _ = (kind, data, xs, outs);
    false
}
#[cfg(target_arch = "x86_64")]
fn all<const T: u32>(data: &[u8], xs: &[&[f32]], outs: &mut [&mut [f32]]) {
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
    use crate::{
        cpu::quant::{part, read_f16},
        quant::{blocks, grids},
        sys::{
            cpu,
            simd::{load_f32x16, load_i8x16, load_u8x32},
        },
    };
    use std::arch::x86_64::*;

    fn float(b: &[u8], at: usize) -> f32 {
        f32::from_le_bytes(*part(b, at))
    }
    /// Sixteen signed bytes, a step and an offset.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,f16c")]
    #[inline]
    fn steps(c: __m128i, d: f32, m: f32) -> __m512 {
        _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c)), _mm512_set1_ps(d), _mm512_set1_ps(m))
    }
    /// The 32 weights in half `h` of the block `b`. Only blocks of 64 have two.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,f16c")]
    #[inline]
    fn read<const T: u32>(b: &[u8], h: usize) -> [__m512; 2] {
        let low = _mm_set1_epi8(15);
        // Bytes with two codes, whose low halves come first, all of them or each.
        let halves = |at: usize| {
            let v = load_i8x16(&part::<16>(b, at).map(u8::cast_signed));
            [_mm_and_si128(v, low), _mm_and_si128(_mm_srli_epi16::<4>(v), low)]
        };
        match T {
            2 => halves(2).map(|c| steps(c, read_f16(b, 0), -8. * read_f16(b, 0))),
            3 => halves(4).map(|c| steps(c, read_f16(b, 0), read_f16(b, 2))),
            6 | 7 => {
                let at = if T == 6 { 2 } else { 4 };
                let (d, high) = (read_f16(b, 0), u32::from_le_bytes(*part(b, at)));
                let m = if T == 6 { -16. * d } else { read_f16(b, 2) };
                let [a, c] = halves(at + 4).map(|c| steps(c, d, m));
                let more = |v, mask: u32| _mm512_mask_add_ps(v, mask as u16, v, _mm512_set1_ps(16. * d));
                [more(a, high), more(c, high >> 16)]
            }
            42 => {
                // Four codes in a byte.
                let v = _mm_cvtsi64_si128(i64::from_le_bytes(*part(b, 2 + 8 * h)));
                let v = _mm_unpacklo_epi8(v, v);
                let turn = [v, _mm_unpackhi_epi64(v, v)].map(|v| {
                    let v = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(v, v));
                    let by = _mm512_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6);
                    _mm512_and_si512(_mm512_srlv_epi32(v, by), _mm512_set1_epi32(3))
                });
                let d = _mm512_set1_ps(read_f16(b, 0));
                turn.map(|c| _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c, _mm512_set1_epi32(1))), d))
            }
            130 => {
                let (d, m) = (float(b, 0), float(b, 4));
                [8, 24].map(|at| steps(load_i8x16(&part::<16>(b, at).map(u8::cast_signed)), d, m))
            }
            131 => {
                // As half floats the codes have the same bits, and exponents that are eight less.
                let v = _mm512_cvtepu8_epi16(load_u8x32(part(b, 4)));
                let sign = _mm512_slli_epi16::<8>(_mm512_and_si512(v, _mm512_set1_epi16(0x80)));
                let v = _mm512_or_si512(sign, _mm512_slli_epi16::<7>(_mm512_and_si512(v, _mm512_set1_epi16(0x7f))));
                let d = _mm512_set1_ps(256. * float(b, 0));
                [_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v)].map(|v| _mm512_mul_ps(_mm512_cvtph_ps(v), d))
            }
            _ => {
                let [a, c] = halves(4);
                let order = [_mm_unpacklo_epi8(a, c), _mm_unpackhi_epi8(a, c)];
                let table = match T {
                    132 => load_f32x16(&grids::NORMAL),
                    133 => load_f32x16(&blocks::FP4_VALUES),
                    _ => load_f32x16(&grids::FOUR.map(f32::from)),
                };
                let of = |i: usize| _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(order[i]), table), _mm512_set1_ps(read_f16(b, 2 * i)));
                [of(0), of(1)]
            }
        }
    }
    cpu::on_cpu! { vnni_f16c =>
        /// `N` inputs, so that their sums stay in registers. Gives back `N`.
        pub(super) fn rows<const N: usize, const T: u32>(data: &[u8], xs: &[&[f32]], outs: &mut [&mut [f32]]) -> usize {
            let (xs, outs) = (xs.first_chunk::<N>().unwrap(), outs.first_chunk_mut::<N>().unwrap());
            let (weights, bytes) = blocks::layout(T).unwrap();
            let halves = weights / 32;
            let xs = xs.map(|x| x.as_chunks::<16>().0.as_chunks::<2>().0);
            for (i, row) in data.chunks_exact(xs[0].len() / halves * bytes).enumerate() {
                let mut sums = [[_mm512_setzero_ps(); 4]; N];
                for (j, b) in row.chunks_exact(bytes).enumerate() {
                    for h in 0..halves {
                        let (w, at) = (read::<T>(b, h), j * halves + h);
                        for (sums, x) in sums.iter_mut().zip(&xs) {
                            for (l, w) in w.iter().enumerate() {
                                let sum = &mut sums[at % 2 * 2 + l];
                                *sum = _mm512_fmadd_ps(*w, load_f32x16(&x[at][l]), *sum);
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

/// The same with AVX2, eight weights at a time.
#[cfg(target_arch = "x86_64")]
mod narrow {
    use crate::{
        cpu::quant::{part, read_f16},
        quant::{blocks, grids},
        sys::{
            cpu,
            simd::{load_f32x8, load_i8x16, total},
        },
    };
    use std::arch::x86_64::*;

    /// Sixteen signed bytes, a step and an offset.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    fn steps(c: __m128i, d: f32, m: f32) -> [__m256; 2] {
        let of = |c| _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c)), _mm256_set1_ps(d), _mm256_set1_ps(m));
        [of(c), of(_mm_unpackhi_epi64(c, c))]
    }
    /// Halves `i` of the 32 weights in half `h` of the block `b`. Only blocks of 64 have two.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    fn read<const T: u32>(b: &[u8], h: usize) -> [[__m256; 2]; 2] {
        let low = _mm_set1_epi8(15);
        let bytes = |at: usize| load_i8x16(&part::<16>(b, at).map(u8::cast_signed));
        // Bytes with two codes, whose low halves come first, all of them or each.
        let halves = |at: usize| {
            let v = bytes(at);
            [_mm_and_si128(v, low), _mm_and_si128(_mm_srli_epi16::<4>(v), low)]
        };
        match T {
            2 => halves(2).map(|c| steps(c, read_f16(b, 0), -8. * read_f16(b, 0))),
            3 => halves(4).map(|c| steps(c, read_f16(b, 0), read_f16(b, 2))),
            6 | 7 => {
                let at = if T == 6 { 2 } else { 4 };
                let (d, high) = (read_f16(b, 0), u32::from_le_bytes(*part(b, at)));
                let m = if T == 6 { -16. * d } else { read_f16(b, 2) };
                let [a, c] = halves(at + 4);
                // A byte of 16 for every bit that is set.
                let fifth = |bits: u32| {
                    let each = _mm_set1_epi64x(0x8040_2010_0804_0201_u64.cast_signed());
                    let v = _mm_shuffle_epi8(_mm_cvtsi32_si128(bits.cast_signed()), _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1));
                    _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(v, each), each), _mm_set1_epi8(16))
                };
                [steps(_mm_or_si128(a, fifth(high)), d, m), steps(_mm_or_si128(c, fifth(high >> 16)), d, m)]
            }
            42 => {
                // Four codes in a byte.
                let v = _mm_cvtsi64_si128(i64::from_le_bytes(*part(b, 2 + 8 * h)));
                let three = _mm_set1_epi8(3);
                let [p, q, r, s] = [v, _mm_srli_epi16::<2>(v), _mm_srli_epi16::<4>(v), _mm_srli_epi16::<6>(v)].map(|v| _mm_and_si128(v, three));
                let (even, odd) = (_mm_unpacklo_epi8(p, q), _mm_unpacklo_epi8(r, s));
                let d = read_f16(b, 0);
                [_mm_unpacklo_epi16(even, odd), _mm_unpackhi_epi16(even, odd)].map(|c| steps(c, d, -d))
            }
            130 => {
                let (d, m) = (f32::from_le_bytes(*part(b, 0)), f32::from_le_bytes(*part(b, 4)));
                [8, 24].map(|at| steps(bytes(at), d, m))
            }
            131 => {
                // As half floats the codes have the same bits, and exponents that are eight less.
                let d = _mm256_set1_ps(256. * f32::from_le_bytes(*part(b, 0)));
                [4, 20].map(|at| {
                    let v = _mm256_cvtepu8_epi16(bytes(at));
                    let sign = _mm256_slli_epi16::<8>(_mm256_and_si256(v, _mm256_set1_epi16(0x80)));
                    let v = _mm256_or_si256(sign, _mm256_slli_epi16::<7>(_mm256_and_si256(v, _mm256_set1_epi16(0x7f))));
                    [_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v)].map(|v| _mm256_mul_ps(_mm256_cvtph_ps(v), d))
                })
            }
            _ => {
                let [a, c] = halves(4);
                let order = [_mm_unpacklo_epi8(a, c), _mm_unpackhi_epi8(a, c)];
                // The two halves of a table, and the fourth bit of a code to choose one.
                let table: [f32; 16] = match T {
                    132 => grids::NORMAL,
                    133 => blocks::FP4_VALUES,
                    _ => grids::FOUR.map(f32::from),
                };
                let [first, last] = [0, 1].map(|i| load_f32x8(&table.as_chunks::<8>().0[i]));
                let of = |i: usize| {
                    let d = _mm256_set1_ps(read_f16(b, 2 * i));
                    [order[i], _mm_unpackhi_epi64(order[i], order[i])].map(|c| {
                        let c = _mm256_cvtepu8_epi32(c);
                        let upper = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(c));
                        _mm256_mul_ps(_mm256_blendv_ps(_mm256_permutevar8x32_ps(first, c), _mm256_permutevar8x32_ps(last, c), upper), d)
                    })
                };
                [of(0), of(1)]
            }
        }
    }
    cpu::on_cpu! { fma_f16c =>
        /// `N` inputs, whose sums stay in registers: four for one input, or two each. Gives back `N`.
        pub(super) fn rows<const N: usize, const T: u32>(data: &[u8], xs: &[&[f32]], outs: &mut [&mut [f32]]) -> usize {
            let (xs, outs) = (xs.first_chunk::<N>().unwrap(), outs.first_chunk_mut::<N>().unwrap());
            let (weights, bytes) = blocks::layout(T).unwrap();
            let (halves, turn) = (weights / 32, if N == 1 { 4 } else { 2 });
            let xs = xs.map(|x| x.as_chunks::<8>().0.as_chunks::<4>().0);
            for (i, row) in data.chunks_exact(xs[0].len() / halves * bytes).enumerate() {
                let mut sums = [[_mm256_setzero_ps(); 4]; N];
                for (j, b) in row.chunks_exact(bytes).enumerate() {
                    for h in 0..halves {
                        let (w, at) = (read::<T>(b, h), j * halves + h);
                        for (sums, x) in sums.iter_mut().zip(&xs) {
                            for (l, w) in w.as_flattened().iter().enumerate() {
                                sums[l % turn] = _mm256_fmadd_ps(*w, load_f32x8(&x[at][l]), sums[l % turn]);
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
    use crate::{quant::blocks, sys::cpu::limit};

    #[test]
    fn products_match_the_decoded_weights() {
        let mut seed = 77u32;
        let mut byte = || {
            seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1);
            (seed >> 24) as u8
        };
        let (cols, count) = (320, 9);
        for kind in [2u32, 3, 6, 7, 42, 130, 131, 132, 133, 134] {
            let data = blocks::tests::sample(kind, count * cols, &mut byte);
            let floats = blocks::floats(kind, &data).unwrap();
            let xs: Vec<Vec<f32>> = (0..6).map(|_| (0..cols).map(|_| f32::from(byte()) / 64. - 2.).collect()).collect();
            let xs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
            for level in limit::ALL {
                let mut y = vec![0f32; 6 * count];
                let mut outs: Vec<_> = y.chunks_mut(count).collect();
                let view = super::super::packed::MatrixView::new(WeightKind::from_gguf(kind).unwrap(), count, cols, &data).unwrap();
                // Without a kernel, the same call decodes the weights first.
                limit::with(level, || super::super::packed::Product::new(view, &[&[][..]; 6], &xs, false).rows(0..count, &mut outs));
                for (x, y) in xs.iter().zip(y.chunks(count)) {
                    for (w, y) in floats.chunks(cols).zip(y) {
                        let want: f64 = w.iter().zip(*x).map(|(w, x)| f64::from(*w) * f64::from(*x)).sum();
                        let size: f64 = w.iter().zip(*x).map(|(w, x)| f64::from(w * x).abs()).sum();
                        assert!((f64::from(*y) - want).abs() <= 2e-6 * size, "{level:?}, type {kind}: {y}, not {want}");
                    }
                }
            }
        }
    }
}
