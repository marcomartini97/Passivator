//! Products of rows of the types with a table (`quant::iq`).
//!
//! With AVX-512 there are 64 lookups at a time: a block of 256 weights becomes four parts of 64 magnitudes, each with a bit for its sign. The inputs are put in the
//! same order once for all rows. Then a 32-bit lane of a part always has weights that share a scale.
use super::quant::BlockQ8K;
use crate::quant::iq::Kind;

/// A block of inputs in the order of the parts.
#[repr(align(64))]
#[derive(Clone)]
pub(super) struct Parts {
    x: [[u8; 64]; 4],
    d: f32,
}

/// What the kernels are compiled for, best first.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Level {
    Wide,
    Vnni,
    Plain,
}
/// The inputs for `rows`.
pub(super) struct Arranged {
    level: Level,
    kind: Kind,
    xs: Vec<Vec<Parts>>,
}

/// None when this file has no kernel for the type or the CPU.
pub(super) fn arrange(kind: Kind, xs: &[&[BlockQ8K]]) -> Option<Arranged> {
    #[cfg(target_arch = "x86_64")]
    {
        use crate::sys::cpu;
        let level = if cpu::vbmi() && kind != Kind::OneM {
            Level::Wide
        } else if cpu::avx_vnni() {
            Level::Vnni
        } else if cpu::fma() {
            Level::Plain
        } else {
            return None;
        };
        return Some(arrange_for(level, kind, xs));
    }
    #[cfg(not(target_arch = "x86_64"))]
    None
}
fn arrange_for(level: Level, kind: Kind, xs: &[&[BlockQ8K]]) -> Arranged {
    let block = |b: &BlockQ8K| {
        let mut to = Parts { x: [[0; 64]; 4], d: b.d };
        if level != Level::Wide {
            to.x.as_flattened_mut().copy_from_slice(&b.qs.map(i8::cast_unsigned));
        } else if matches!(kind, Kind::MxFour | Kind::FourXs) {
            // The low halves of the bytes hold the first 16 weights of 32, the high ones the others.
            for (i, from) in b.qs.as_chunks::<16>().0.iter().enumerate() {
                to.x[i / 8 * 2 + i % 2].as_chunks_mut::<16>().0[i % 8 / 2] = from.map(i8::cast_unsigned);
            }
        } else {
            let [p, q, r, s] = &mut to.x;
            let fours = b.qs.as_chunks::<4>().0.iter().zip(p).zip(q).zip(r).zip(s);
            fours.for_each(|((((x, p), q), r), s)| [*p, *q, *r, *s] = x.map(i8::cast_unsigned));
        }
        to
    };
    Arranged { level, kind, xs: xs.iter().map(|x| x.iter().map(block).collect()).collect() }
}

/// `outs[x][i]` is row `i` of `data` times vector `x`.
pub(super) fn rows(a: &Arranged, data: &[u8], outs: &mut [&mut [f32]]) {
    let blocks = a.xs.first().map_or(0, Vec::len);
    assert!(blocks > 0 && a.xs.len() == outs.len() && a.xs.iter().all(|x| x.len() == blocks));
    let mut at = 0;
    while at < outs.len() {
        let (xs, outs) = (&a.xs[at..], &mut outs[at..]);
        at += match xs.len() {
            // Eight independent accumulators still leave room for the wide lookup tables.
            8.. if a.level == Level::Wide => some::<8>(a, data, xs, outs),
            16.. => some::<16>(a, data, xs, outs),
            4.. => some::<4>(a, data, xs, outs),
            2.. if a.level == Level::Wide => some::<2>(a, data, xs, outs),
            _ => some::<1>(a, data, xs, outs),
        };
    }
}
fn some<const N: usize>(a: &Arranged, data: &[u8], xs: &[Vec<Parts>], outs: &mut [&mut [f32]]) -> usize {
    #[cfg(target_arch = "x86_64")]
    match a.level {
        Level::Wide => wide::rows::<N>(a.kind, data, xs, outs),
        Level::Vnni => narrow::rows_vnni::<N>(a.kind, data, xs, outs),
        Level::Plain => narrow::rows::<N>(a.kind, data, xs, outs),
    }
    N
}
/// Two to the power of a scale byte of MXFP4 less 128: its codes are twice the values. The first two are below the
/// normal numbers.
#[cfg(target_arch = "x86_64")]
fn power(e: u8) -> f32 {
    f32::from_bits(if e < 2 { 0x20_0000 << e } else { (u32::from(e) - 1) << 23 })
}

#[cfg(target_arch = "x86_64")]
mod wide {
    use super::*;
    use crate::{cpu::quant::{part, read_f16}, quant::grids, sys::{cpu, simd::{load_u8x64, load_u16x32}}};
    use std::arch::x86_64::*;

    const fn wide<const N: usize>(from: &[u16]) -> [[u16; 32]; N] {
        let (mut out, mut i) = ([[0; 32]; N], 0);
        while i < 32 * N {
            out[i / 32][i % 32] = from[i];
            i += 1;
        }
        out
    }
    /// Value `j` of every entry, for each `j`.
    const fn split<const N: usize>(from: &[u16], values: &[u8; 8]) -> [[[u8; 64]; N]; 4] {
        let (mut out, mut i) = ([[[0; 64]; N]; 4], 0);
        while i < 4 * 64 * N {
            let (j, e) = (i % 4, i / 4);
            out[j][e / 64][e % 64] = values[(from[e] >> (3 * j) & 7) as usize];
            i += 1;
        }
        out
    }
    static TWO_256: [[u16; 32]; 8] = wide(&grids::TWO_256);
    static TWO_512: [[u16; 32]; 16] = wide(&grids::TWO_512);
    static TWO_1024: [[u16; 32]; 32] = wide(&grids::TWO_1024);
    static THREE_256: [[[u8; 64]; 4]; 4] = split(&grids::THREE_256, &[4, 12, 20, 28, 36, 44, 52, 62]);
    static THREE_512: [[[u8; 64]; 8]; 4] = split(&grids::THREE_512, &[1, 3, 5, 7, 9, 11, 13, 15]);
    /// Seven signs with an eighth that makes the number of negative ones even.
    static EVEN: [[u8; 64]; 2] = {
        let (mut out, mut i) = ([[0; 64]; 2], 0);
        while i < 128 {
            out[i / 64][i % 64] = i as u8 | ((i as u8).count_ones() as u8 & 1) << 7;
            i += 1;
        }
        out
    };
    /// Entry `i` is `i / N`.
    const fn each<const N: usize>() -> [u8; 64] {
        let (mut out, mut i) = ([0; 64], 0);
        while i < 64 {
            out[i] = (i / N) as u8;
            i += 1;
        }
        out
    }
    static TWICE: [u8; 64] = each::<2>();
    /// Four runs of 16 bytes with a byte between them. What is past the first 64 comes from a second load 3 further.
    static RUNS: [u8; 64] = {
        let (mut out, mut i) = ([0; 64], 0);
        while i < 64 {
            let at = i + i / 16;
            out[i] = if at < 64 { at } else { 64 + at - 3 } as u8;
            i += 1;
        }
        out
    };

    struct Block {
        sizes: [__m512i; 4],
        negative: [__mmask64; 4],
        /// Of the first two parts and of the others.
        scales: [__m512; 2],
    }

    /// Entries `at` of a table of `64 * N / 2` words.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn pick<const N: usize>(table: &[[u16; 32]; N], at: __m512i) -> __m512i {
        let mut v = [_mm512_setzero_si512(); 16];
        for (v, [a, b]) in v.iter_mut().zip(table.as_chunks::<2>().0) {
            *v = _mm512_permutex2var_epi16(load_u16x32(a), at, load_u16x32(b));
        }
        let (mut n, mut bit) = (N / 2, 64);
        while n > 1 {
            let upper = _mm512_test_epi16_mask(at, _mm512_set1_epi16(bit));
            for i in 0..n / 2 {
                v[i] = _mm512_mask_blend_epi16(upper, v[2 * i], v[2 * i + 1]);
            }
            (n, bit) = (n / 2, 2 * bit);
        }
        v[0]
    }
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn pick_bytes(table: &[[u8; 64]], at: __m512i) -> __m512i {
        let two = |i: usize| _mm512_permutex2var_epi8(load_u8x64(&table[i]), at, load_u8x64(&table[i + 1]));
        _mm512_mask_blend_epi8(_mm512_movepi8_mask(at), two(0), two(2))
    }
    /// The sizes of codes of two bits, four to a byte.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn twos(v: __m512i) -> [__m512i; 4] {
        let (table, three) = (_mm512_set1_epi32(0x002b_1908), _mm512_set1_epi8(3));
        let of = |v| _mm512_shuffle_epi8(table, _mm512_and_si512(v, three));
        [of(v), of(_mm512_srli_epi16::<2>(v)), of(_mm512_srli_epi16::<4>(v)), of(_mm512_srli_epi16::<6>(v))]
    }
    /// A byte of signs for each eight weights, as bits of the four parts.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn signs(b: __m256i) -> [__mmask64; 4] {
        let b = _mm512_permutexvar_epi8(load_u8x64(&TWICE), _mm512_castsi256_si512(b));
        [0x1001, 0x2002, 0x4004, 0x8008u16].map(|bit| _mm512_test_epi8_mask(b, _mm512_set1_epi16(bit.cast_signed())))
    }
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn even(seven: __m256i) -> __m256i {
        let all = _mm512_permutex2var_epi8(load_u8x64(&EVEN[0]), _mm512_castsi256_si512(seven), load_u8x64(&EVEN[1]));
        _mm512_castsi512_si256(all)
    }
    /// `unit * (2 s + 1)`
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn odd(unit: f32, s: __m512i) -> [__m512; 2] {
        let s = _mm512_add_epi32(_mm512_add_epi32(s, s), _mm512_set1_epi32(1));
        [_mm512_mul_ps(_mm512_cvtepi32_ps(s), _mm512_set1_ps(unit)); 2]
    }
    /// Each lane twice.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn twice(v: __m256i) -> __m512i {
        let at = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
        _mm512_permutexvar_epi32(at, _mm512_castsi256_si512(v))
    }
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn nibbles(b: [u8; 8]) -> __m512i {
        let at = _mm_setr_epi8(0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60);
        let v = _mm_multishift_epi64_epi8(at, _mm_set1_epi64x(i64::from_le_bytes(b)));
        _mm512_cvtepu8_epi32(_mm_and_si128(v, _mm_set1_epi8(15)))
    }
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn half(b: &[u8; 32]) -> __m256i {
        crate::sys::simd::load_u8x32(b)
    }
    /// Scales of the eight groups of 32, for parts of four groups each.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn fours(s: [f32; 8]) -> [__m512; 2] {
        let at = |i: i32| _mm512_setr_epi32(i, i, i, i, i + 1, i + 1, i + 1, i + 1, i + 2, i + 2, i + 2, i + 2, i + 3, i + 3, i + 3, i + 3);
        let s = _mm512_castps256_ps512(crate::sys::simd::load_f32x8(&s));
        [_mm512_permutexvar_ps(at(0), s), _mm512_permutexvar_ps(at(4), s)]
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn read<const K: u32>(b: &[u8]) -> Block {
        let kind = const { Kind::from_gguf(K).unwrap() };
        let nibble = _mm512_set1_epi8(15);
        match kind {
            Kind::TwoXxs => {
                // In each 64 bits: four entries, four times seven signs and a scale.
                let v = load_u8x64(part(b, 2));
                let at = _mm512_cvtepu8_epi16(_mm512_cvtepi64_epi32(v));
                let seven = _mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x352e_2720), v);
                Block {
                    sizes: twos(pick(&TWO_256, at)),
                    negative: signs(even(_mm512_cvtepi64_epi32(seven))),
                    scales: odd(read_f16(b, 0) / 8.0, twice(_mm512_cvtepi64_epi32(_mm512_srli_epi64::<60>(v)))),
                }
            }
            Kind::TwoXs => {
                let v = load_u8x64(part(b, 2));
                Block {
                    sizes: twos(pick(&TWO_512, v)),
                    negative: signs(even(_mm512_cvtepi16_epi8(_mm512_srli_epi16::<9>(v)))),
                    scales: odd(read_f16(b, 0) / 8.0, nibbles(*part(b, 66))),
                }
            }
            Kind::TwoS => {
                let shifts = _mm256_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62);
                let high = _mm256_multishift_epi64_epi8(shifts, _mm256_set1_epi64x(i64::from_le_bytes(*part(b, 66))));
                let high = _mm512_slli_epi16::<8>(_mm512_cvtepu8_epi16(_mm256_and_si256(high, _mm256_set1_epi8(3))));
                let at = _mm512_or_si512(_mm512_cvtepu8_epi16(half(part(b, 2))), high);
                Block {
                    sizes: twos(pick(&TWO_1024, at)),
                    negative: signs(half(part(b, 34))),
                    scales: odd(read_f16(b, 0) / 8.0, nibbles(*part(b, 74))),
                }
            }
            Kind::ThreeXxs => {
                let (at, words) = (load_u8x64(part(b, 2)), half(part(b, 66)));
                let seven = _mm256_multishift_epi64_epi8(_mm256_set1_epi64x(0x352e_2720_150e_0700), words);
                Block {
                    sizes: [0, 1, 2, 3].map(|j| pick_bytes(&THREE_256[j], at)),
                    negative: signs(even(seven)),
                    scales: odd(read_f16(b, 0) / 4.0, twice(_mm256_srli_epi32::<28>(words))),
                }
            }
            Kind::ThreeS => {
                let (at, upper) = (load_u8x64(part(b, 2)), u64::from_le_bytes(*part(b, 66)));
                let of = |t: &[[u8; 64]; 8]| _mm512_mask_blend_epi8(upper, pick_bytes(&t[..4], at), pick_bytes(&t[4..], at));
                let [a, c, d, e] = *part::<4>(b, 106);
                let s = _mm512_castsi512_si256(nibbles([a, c, d, e, 0, 0, 0, 0]));
                Block {
                    sizes: [0, 1, 2, 3].map(|j| of(&THREE_512[j])),
                    negative: signs(half(part(b, 74))),
                    scales: odd(read_f16(b, 0), twice(s)),
                }
            }
            Kind::MxFour => {
                let runs = |at: usize| _mm512_permutex2var_epi8(load_u8x64(part(b, at)), load_u8x64(&RUNS), load_u8x64(part(b, at + 3)));
                let (v, w) = (runs(1), runs(69));
                let table = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
                let of = |v| _mm512_shuffle_epi8(table, _mm512_and_si512(v, nibble));
                let (low, high) = (_mm512_set1_epi8(8), _mm512_set1_epi8(-128));
                Block {
                    sizes: [of(v), of(_mm512_srli_epi16::<4>(v)), of(w), of(_mm512_srli_epi16::<4>(w))],
                    negative: [_mm512_test_epi8_mask(v, low), _mm512_test_epi8_mask(v, high), _mm512_test_epi8_mask(w, low), _mm512_test_epi8_mask(w, high)],
                    scales: fours(std::array::from_fn(|i| power(b[17 * i]))),
                }
            }
            Kind::FourXs => {
                let (v, w) = (load_u8x64(part(b, 8)), load_u8x64(part(b, 72)));
                let f = |i: usize| grids::FOUR[i].unsigned_abs().cast_signed();
                let table = _mm512_broadcast_i32x4(_mm_setr_epi8(f(0), f(1), f(2), f(3), f(4), f(5), f(6), f(7), f(8), f(9), f(10), f(11), f(12), f(13), f(14), f(15)));
                let of = |v| _mm512_shuffle_epi8(table, _mm512_and_si512(v, nibble));
                let (low, high) = (_mm512_set1_epi8(8), _mm512_set1_epi8(-128));
                let (unit, tops) = (read_f16(b, 0), u16::from_le_bytes([b[2], b[3]]));
                let scale = |i: usize| i32::from(b[4 + i / 2] >> (4 * (i % 2)) & 15) + i32::from(tops >> (2 * i) & 3) * 16 - 32;
                Block {
                    sizes: [of(v), of(_mm512_srli_epi16::<4>(v)), of(w), of(_mm512_srli_epi16::<4>(w))],
                    // The first eight values are the negative ones.
                    negative: [_mm512_testn_epi8_mask(v, low), _mm512_testn_epi8_mask(v, high), _mm512_testn_epi8_mask(w, low), _mm512_testn_epi8_mask(w, high)],
                    scales: fours(std::array::from_fn(|i| unit * scale(i) as f32)),
                }
            }
            Kind::OneM => unreachable!("`arrange` leaves this type out"),
        }
    }

    /// Dispatch once per matrix range. A run-time switch per block forced the
    /// compiler to spill the four magnitudes, signs and scales to the stack.
    pub(super) fn rows<const N: usize>(kind: Kind, data: &[u8], xs: &[Vec<Parts>], outs: &mut [&mut [f32]]) {
        match kind {
            Kind::TwoXxs => product::<N, 16>(data, xs, outs),
            Kind::TwoXs => product::<N, 17>(data, xs, outs),
            Kind::ThreeXxs => product::<N, 18>(data, xs, outs),
            Kind::ThreeS => product::<N, 21>(data, xs, outs),
            Kind::TwoS => product::<N, 22>(data, xs, outs),
            Kind::FourXs => product::<N, 23>(data, xs, outs),
            Kind::MxFour => product::<N, 39>(data, xs, outs),
            Kind::OneM => unreachable!("arrange leaves this type out"),
        }
    }

    cpu::on_cpu! { vbmi =>
        /// `N` vectors, so that their sums stay in registers.
        fn product<const N: usize, const K: u32>(data: &[u8], xs: &[Vec<Parts>], outs: &mut [&mut [f32]]) {
            let kind = const { Kind::from_gguf(K).unwrap() };
            let (xs, outs) = (xs.first_chunk::<N>().unwrap(), outs.first_chunk_mut::<N>().unwrap());
            for (i, row) in data.chunks_exact(xs[0].len() * kind.bytes()).enumerate() {
                let mut sums = [_mm512_setzero_ps(); N];
                for (j, b) in row.chunks_exact(kind.bytes()).enumerate() {
                    let b = read::<K>(b);
                    for (sum, x) in sums.iter_mut().zip(xs) {
                        let x = &x[j];
                        let part = |sum, p: usize| {
                            let v = load_u8x64(&x.x[p]);
                            // Inputs are never -128, so this is exact.
                            let v = _mm512_mask_sub_epi8(v, b.negative[p], _mm512_setzero_si512(), v);
                            _mm512_dpbusd_epi32(sum, b.sizes[p], v)
                        };
                        let zero = _mm512_setzero_si512();
                        let all = [part(part(zero, 0), 1), part(part(zero, 2), 3)].map(|v| _mm512_cvtepi32_ps(v));
                        let both = _mm512_fmadd_ps(all[0], b.scales[0], _mm512_mul_ps(all[1], b.scales[1]));
                        *sum = _mm512_fmadd_ps(both, _mm512_set1_ps(x.d), *sum);
                    }
                }
                for (out, sum) in outs.iter_mut().zip(sums) {
                    out[i] = _mm512_reduce_add_ps(sum);
                }
            }
        }
    }
}

/// 256-bit registers: AVX2, with the dot products of AVX-VNNI where the CPU has them, such as Intel's from Alder Lake.
#[cfg(target_arch = "x86_64")]
mod narrow {
    use super::*;
    use crate::{cpu::quant::part, quant::iq, sys::{cpu, simd::{load_i8x16, load_i8x32, load_u8x32, total}}};
    use std::arch::x86_64::*;

    /// A block, its weights in groups of 32.
    struct Block {
        sizes: [__m256i; 8],
        /// Something with the signs of the weights, never zero.
        signs: [__m256i; 8],
        /// Words in both lanes of each 128 bits, or floats.
        scales: [__m256i; 8],
        unit: f32,
    }

    /// `scale` makes a register of the scales of the two halves of a group.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn read(kind: Kind, b: &[u8], codes: &mut iq::Codes, scale: impl Fn([i16; 2]) -> __m256i) -> Block {
        let zero = _mm256_setzero_si256();
        let (mut sizes, mut signs, mut scales) = ([zero; 8], [zero; 8], [zero; 8]);
        let one = _mm256_set1_epi8(1);
        if let Some(unit) = iq::unit(kind, b) {
            let bytes = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
            let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64.cast_signed());
            for i in 0..8 {
                let g = iq::group(kind, b, i);
                let [p, q, r, s] = g.sizes.map(u64::cast_signed);
                sizes[i] = _mm256_setr_epi64x(p, q, r, s);
                let on = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(g.signs.cast_signed()), bytes), bits);
                signs[i] = _mm256_or_si256(_mm256_cmpeq_epi8(on, bits), one);
                scales[i] = scale(g.scales);
            }
            return Block { sizes, signs, scales, unit };
        }
        if kind == Kind::MxFour {
            let sizes_of = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
            let nibble = _mm256_set1_epi8(15);
            let groups = part::<136>(b, 0).as_chunks::<17>().0;
            // Scales beside the largest, as `iq::read` has them.
            let top = groups.iter().map(|g| g[0]).max().unwrap_or(0);
            for (i, g) in groups.iter().enumerate() {
                let v = load_i8x16(&part::<16>(g, 1).map(u8::cast_signed));
                let v = _mm256_set_m128i(_mm_srli_epi16::<4>(v), v);
                sizes[i] = _mm256_shuffle_epi8(sizes_of, _mm256_and_si256(v, nibble));
                // The fourth bit is the sign.
                signs[i] = _mm256_or_si256(_mm256_slli_epi16::<4>(v), one);
                scales[i] = scale([4096i16.checked_shr(u32::from(top - g[0])).unwrap_or(0); 2]);
            }
            return Block { sizes, signs, scales, unit: power(top) / 4096.0 };
        }
        iq::read(kind, b, codes);
        for (i, (w, s)) in codes.codes.as_chunks::<32>().0.iter().zip(codes.scales.as_chunks::<2>().0).enumerate() {
            let w = load_i8x32(w);
            (sizes[i], signs[i], scales[i]) = (_mm256_abs_epi8(w), w, scale(*s));
        }
        Block { sizes, signs, scales, unit: codes.unit }
    }

    macro_rules! rows { ($level:ident, $name:ident, $scale:expr, $zero:expr, $add:expr, $sum:expr) => { cpu::on_cpu! { $level =>
        pub(super) fn $name<const N: usize>(kind: Kind, data: &[u8], xs: &[Vec<Parts>], outs: &mut [&mut [f32]]) {
            let (xs, outs) = (xs.first_chunk::<N>().unwrap(), outs.first_chunk_mut::<N>().unwrap());
            let mut codes = iq::Codes::default();
            for (i, row) in data.chunks_exact(xs[0].len() * kind.bytes()).enumerate() {
                let mut sums = [_mm256_setzero_ps(); N];
                for (j, b) in row.chunks_exact(kind.bytes()).enumerate() {
                    let b = read(kind, b, &mut codes, $scale);
                    for (sum, x) in sums.iter_mut().zip(xs) {
                        let x = &x[j];
                        let mut all = $zero;
                        for (p, v) in x.x.as_flattened().as_chunks::<32>().0.iter().enumerate() {
                            // Inputs are never -128, so moving the sign over is exact.
                            let v = _mm256_sign_epi8(load_u8x32(v), b.signs[p]);
                            all = $add(all, b.sizes[p], v, b.scales[p]);
                        }
                        *sum = _mm256_fmadd_ps($sum(all), _mm256_set1_ps(x.d * b.unit), *sum);
                    }
                }
                for (out, sum) in outs.iter_mut().zip(sums) {
                    out[i] = total(sum);
                }
            }
        }
    } } }
    // Two products of at most 127 * 127 fit 16 bits, and a block of any type 32 bits.
    rows!(
        fma, rows,
        |[a, b]| _mm256_set_m128i(_mm_set1_epi16(b), _mm_set1_epi16(a)),
        _mm256_setzero_si256(),
        |all, size, v, scale| _mm256_add_epi32(all, _mm256_madd_epi16(_mm256_maddubs_epi16(size, v), scale)),
        |all| _mm256_cvtepi32_ps(all)
    );
    rows!(
        avx_vnni, rows_vnni,
        |[a, b]| _mm256_castps_si256(_mm256_cvtepi32_ps(_mm256_set_m128i(_mm_set1_epi32(b.into()), _mm_set1_epi32(a.into())))),
        _mm256_setzero_ps(),
        |all, size, v, scale| _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), size, v)), _mm256_castsi256_ps(scale), all),
        |all| all
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cpu::quant::{dots_grid, quantize_q8_k_vec}, quant::iq};

    #[test]
    fn rows_are_those_of_the_plain_kernel() {
        let mut seed = 9u32;
        let mut next = || {
            seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1);
            (seed >> 24) as u8
        };
        for kind in [16, 17, 18, 21, 22, 23, 29, 39].map(|k| Kind::from_gguf(k).unwrap()) {
            let (blocks, count) = (3, 5);
            let mut data: Vec<u8> = (0..count * blocks * kind.bytes()).map(|_| next()).collect();
            for b in data.chunks_exact_mut(kind.bytes()) {
                iq::ordinary(kind, b);
                if kind == Kind::MxFour {
                    // Scales near each other, as those of a real block are.
                    b.chunks_exact_mut(17).for_each(|b| b[0] = 120 + b[0] % 8);
                }
            }
            // More vectors than one group has.
            let xs: Vec<Vec<BlockQ8K>> = (0..35).map(|_| quantize_q8_k_vec(&(0..768).map(|_| f32::from(next()) - 128.0).collect::<Vec<_>>())).collect();
            let xs: Vec<&[BlockQ8K]> = xs.iter().map(Vec::as_slice).collect();
            let mut levels = vec![];
            #[cfg(target_arch = "x86_64")]
            {
                use crate::sys::cpu;
                levels.extend((cpu::vbmi() && kind != Kind::OneM).then_some(Level::Wide));
                levels.extend(cpu::avx_vnni().then_some(Level::Vnni));
                levels.extend(cpu::fma().then_some(Level::Plain));
            }
            for level in levels {
            let mut got = vec![0.0; count * xs.len()];
            rows(&arrange_for(level, kind, &xs), &data, &mut got.chunks_exact_mut(count).collect::<Vec<_>>());
            for (i, row) in data.chunks_exact(blocks * kind.bytes()).enumerate() {
                // A bound on the rounding: the sum of the sizes of the products.
                let sizes: f32 = iq::floats(kind, row).iter().map(|v| v.abs() * 128.0).sum();
                dots_grid(kind, row, &xs, |x, want| {
                    let got = got[x * count + i];
                    assert!((got - want).abs() <= 1e-6 * sizes, "{level:?} {kind:?} {i} {x}: {got} {want}");
                });
            }
            }
        }
    }
}
