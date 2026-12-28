//! Weights of block types as floats, for the one kernel that multiplies them all.
//!
//! Every type is written once, as plain loops over 16 weights that are compiled for each level of the CPU. A level only
//! says how 16 codes become floats, by steps or with a table.
use super::quant::{WeightKind, f16_to_f32, part, read_f16};
use crate::quant::{blocks::{self, FP4_VALUES, layout}, grids, iq::{self, Kind}, mxfp8::{self, e4m3}};

/// What a level of the CPU does for 16 codes. Values and not methods, as only closures share the instructions of the function
/// they are in. The codes are the bytes of one number, which the compiler keeps in registers.
trait Steps: Fn(&mut [f32; 16], f32, f32, u128) + Copy {}
impl<F: Fn(&mut [f32; 16], f32, f32, u128) + Copy> Steps for F {}
/// The bytes of two numbers in turns.
trait Turns: Fn([u128; 2]) -> [u128; 2] + Copy {}
impl<F: Fn([u128; 2]) -> [u128; 2] + Copy> Turns for F {}
/// The entries of a table by the low four bits of the codes, times a scale.
trait Look: Fn(&mut [f32; 16], f32, &[f32; 16], u128) + Copy {}
impl<F: Fn(&mut [f32; 16], f32, &[f32; 16], u128) + Copy> Look for F {}

/// Calls `$f::<T>` with the number of a type.
macro_rules! typed { ($id:expr, $f:ident($($a:expr),*)) => {
    typed!(@ $id, $f, ($($a),*), 2 3 6 7 10 11 19 20 23 29 34 35 40 41 42 43 46 143 130 131 132 133 134)
};
    (@ $id:expr, $f:ident, $a:tt, $($t:literal)*) => { match $id {
        $($t => $f::<$t> $a,)*
        _ => unreachable!("a type without a decoder"),
    } };
}
/// `out` becomes the weights of the whole blocks in `data`, which are of a `Low` or a `Grid` type.
pub(crate) fn floats(kind: WeightKind, data: &[u8], out: &mut [f32]) {
    match kind {
        WeightKind::Low(k) => typed!(k.id(), all(data, out)),
        WeightKind::Grid(Kind::FourXs) => all::<23>(data, out),
        WeightKind::Grid(Kind::OneM) => all::<29>(data, out),
        WeightKind::Grid(k) => grid(k, data, out),
        _ => unreachable!("other types have kernels of their own"),
    }
}
/// `outs[x][i]` becomes row `i` of `data` times `xs[x]`. Each block is multiplied as soon as it is decoded, which is the
/// fastest for a few inputs. False when there is no kernel for that.
pub(super) fn rows(kind: WeightKind, data: &[u8], xs: &[&[f32]], outs: &mut [&mut [f32]]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let id = match kind {
            WeightKind::Low(k) => k.id(),
            WeightKind::Grid(Kind::FourXs) => 23,
            WeightKind::Grid(Kind::OneM) => 29,
            _ => return false,
        };
        let known = crate::sys::cpu::avx512_f16c() || crate::sys::cpu::fma();
        if known && xs.iter().all(|x| x.len().is_multiple_of(16)) {
            typed!(id, few(data, xs, outs));
            return true;
        }
    }
    let _ = (kind, data, xs, outs);
    false
}
#[cfg(target_arch = "x86_64")]
fn few<const T: u32>(data: &[u8], xs: &[&[f32]], outs: &mut [&mut [f32]]) {
    let mut at = 0;
    while at < xs.len() {
        let (xs, outs) = (&xs[at..], &mut outs[at..]);
        at += match (crate::sys::cpu::avx512_f16c(), xs.len()) {
            (true, 4..) => wide::rows::<T, 4>(data, xs, outs),
            (true, _) => wide::rows::<T, 1>(data, xs, outs),
            (_, 4..) => narrow::rows::<T, 4>(data, xs, outs),
            _ => narrow::rows::<T, 1>(data, xs, outs),
        };
    }
}
/// Weights and bytes that are decoded together.
const fn shape(kind: u32) -> (usize, usize) {
    // Here a block is a single weight.
    if kind == 43 { (16, 16) } else { layout(kind).unwrap() }
}
const fn weights_of(kind: u32) -> usize {
    shape(kind).0
}
/// Registers that lie across two cache lines take twice as long.
#[repr(align(64))]
struct Block([[f32; 16]; 16]);

fn all<const T: u32>(data: &[u8], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::sys::cpu::avx512_f16c() {
            return wide::all::<T>(data, out);
        }
        if crate::sys::cpu::fma() {
            return narrow::all::<T>(data, out);
        }
    }
    run::<T>(data, out, each_step, each_look, each_turn);
}
fn grid(kind: Kind, data: &[u8], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::sys::cpu::avx512_f16c() {
            return wide::grid(kind, data, out);
        }
        if crate::sys::cpu::fma() {
            return narrow::grid(kind, data, out);
        }
    }
    run_grid(kind, data, out, each_step);
}
fn each_step(out: &mut [f32; 16], d: f32, m: f32, codes: u128) {
    out.iter_mut().zip(codes.to_le_bytes()).for_each(|(o, c)| *o = d * f32::from(c.cast_signed()) + m);
}
fn each_turn([a, b]: [u128; 2]) -> [u128; 2] {
    let (a, b) = (a.to_le_bytes(), b.to_le_bytes());
    [0, 8].map(|from| u128::from_le_bytes(std::array::from_fn(|i| if i % 2 == 0 { a[from + i / 2] } else { b[from + i / 2] })))
}
fn each_look(out: &mut [f32; 16], d: f32, table: &[f32; 16], codes: u128) {
    out.iter_mut().zip(codes.to_le_bytes()).for_each(|(o, c)| *o = d * table[usize::from(c & 15)]);
}

#[cfg(target_arch = "x86_64")]
mod wide {
    use super::*;
    use crate::sys::{cpu::on_cpu, simd::{load_f32x16, store_f32x16}};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f,avx512bw,f16c")]
    #[inline]
    fn bytes(codes: u128) -> __m128i {
        _mm_set_epi64x((codes >> 64) as i64, codes as i64)
    }
    #[target_feature(enable = "avx512f,avx512bw,f16c")]
    #[inline]
    fn number(v: __m128i) -> u128 {
        u128::from(_mm_cvtsi128_si64(v).cast_unsigned()) | u128::from(_mm_extract_epi64::<1>(v).cast_unsigned()) << 64
    }
    #[target_feature(enable = "avx512f,avx512bw,f16c")]
    #[inline]
    fn turns(v: [u128; 2]) -> [u128; 2] {
        let [a, b] = v.map(|v| bytes(v));
        [number(_mm_unpacklo_epi8(a, b)), number(_mm_unpackhi_epi8(a, b))]
    }
    #[target_feature(enable = "avx512f,avx512bw,f16c")]
    #[inline]
    fn step(out: &mut [f32; 16], d: f32, m: f32, codes: u128) {
        let c = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes(codes)));
        store_f32x16(out, _mm512_fmadd_ps(c, _mm512_set1_ps(d), _mm512_set1_ps(m)));
    }
    #[target_feature(enable = "avx512f,avx512bw,f16c")]
    #[inline]
    fn look(out: &mut [f32; 16], d: f32, table: &[f32; 16], codes: u128) {
        let v = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(bytes(codes)), load_f32x16(table));
        store_f32x16(out, _mm512_mul_ps(v, _mm512_set1_ps(d)));
    }
    on_cpu! { avx512_f16c =>
        pub(super) fn all<const T: u32>(data: &[u8], out: &mut [f32]) {
            run::<T>(data, out, |o, d, m, c| step(o, d, m, c), |o, d, t, c| look(o, d, t, c), |v| turns(v));
        }
        pub(super) fn grid(kind: Kind, data: &[u8], out: &mut [f32]) {
            run_grid(kind, data, out, |o, d, m, c| step(o, d, m, c));
        }
        /// `N` inputs, so that their sums stay in registers. Gives back `N`.
        pub(super) fn rows<const T: u32, const N: usize>(data: &[u8], xs: &[&[f32]], outs: &mut [&mut [f32]]) -> usize {
            let (weights, bytes) = const { shape(T) };
            let (xs, outs) = (xs.first_chunk::<N>().unwrap(), outs.first_chunk_mut::<N>().unwrap());
            let (blocks, mut w) = (xs[0].len() / weights, Block([[0.; 16]; 16]));
            let xs = xs.map(|x| &x.as_chunks::<16>().0[..blocks * (weights / 16)]);
            for (i, row) in data.chunks_exact(blocks * bytes).enumerate() {
                let mut sums = [[_mm512_setzero_ps(); 4]; N];
                for (j, b) in row.chunks_exact(bytes).enumerate() {
                    block::<T>(b, &mut w.0[..weights / 16], |o, d, m, c| step(o, d, m, c), |o, d, t, c| look(o, d, t, c), |v| turns(v));
                    let w = &w.0.as_flattened().as_chunks::<16>().0[..weights / 16];
                    let x = xs.map(|x| &x[j * (weights / 16)..][..weights / 16]);
                    // Short loops over the registers of sums, which the compiler writes out.
                    let turn = const { if weights_of(T) / 16 < 4 { weights_of(T) / 16 } else { 4 } };
                    for g in (0..weights / 16).step_by(turn) {
                        for k in 0..turn {
                            let w = load_f32x16(&w[g + k]);
                            for (sums, x) in sums.iter_mut().zip(&x) {
                                let sum = &mut sums[k];
                                *sum = _mm512_fmadd_ps(w, load_f32x16(&x[g + k]), *sum);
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
#[cfg(target_arch = "x86_64")]
mod narrow {
    use super::*;
    use crate::sys::{cpu::on_cpu, simd::{load_f32x8, store_f32x8, total}};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn bytes(codes: u128) -> __m128i {
        _mm_set_epi64x((codes >> 64) as i64, codes as i64)
    }
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn number(v: __m128i) -> u128 {
        u128::from(_mm_cvtsi128_si64(v).cast_unsigned()) | u128::from(_mm_extract_epi64::<1>(v).cast_unsigned()) << 64
    }
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn turns(v: [u128; 2]) -> [u128; 2] {
        let [a, b] = v.map(|v| bytes(v));
        [number(_mm_unpacklo_epi8(a, b)), number(_mm_unpackhi_epi8(a, b))]
    }
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn step(out: &mut [f32; 16], d: f32, m: f32, codes: u128) {
        let c = bytes(codes);
        for (out, c) in out.as_chunks_mut::<8>().0.iter_mut().zip([c, _mm_unpackhi_epi64(c, c)]) {
            let c = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c));
            store_f32x8(out, _mm256_fmadd_ps(c, _mm256_set1_ps(d), _mm256_set1_ps(m)));
        }
    }
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn look(out: &mut [f32; 16], d: f32, table: &[f32; 16], codes: u128) {
        let c = bytes(codes);
        let [low, high] = [0, 1].map(|i| load_f32x8(&table.as_chunks::<8>().0[i]));
        for (out, c) in out.as_chunks_mut::<8>().0.iter_mut().zip([c, _mm_unpackhi_epi64(c, c)]) {
            // The fourth bit of a code chooses the half of the table.
            let c = _mm256_cvtepu8_epi32(c);
            let upper = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(c));
            let v = _mm256_blendv_ps(_mm256_permutevar8x32_ps(low, c), _mm256_permutevar8x32_ps(high, c), upper);
            store_f32x8(out, _mm256_mul_ps(v, _mm256_set1_ps(d)));
        }
    }
    on_cpu! { fma =>
        pub(super) fn all<const T: u32>(data: &[u8], out: &mut [f32]) {
            run::<T>(data, out, |o, d, m, c| step(o, d, m, c), |o, d, t, c| look(o, d, t, c), |v| turns(v));
        }
        pub(super) fn grid(kind: Kind, data: &[u8], out: &mut [f32]) {
            run_grid(kind, data, out, |o, d, m, c| step(o, d, m, c));
        }
        /// `N` inputs, so that their sums stay in registers. Gives back `N`.
        pub(super) fn rows<const T: u32, const N: usize>(data: &[u8], xs: &[&[f32]], outs: &mut [&mut [f32]]) -> usize {
            let (weights, bytes) = const { shape(T) };
            let (xs, outs) = (xs.first_chunk::<N>().unwrap(), outs.first_chunk_mut::<N>().unwrap());
            let (blocks, mut w) = (xs[0].len() / weights, Block([[0.; 16]; 16]));
            let xs = xs.map(|x| &x.as_chunks::<8>().0[..blocks * (weights / 8)]);
            for (i, row) in data.chunks_exact(blocks * bytes).enumerate() {
                let mut sums = [[_mm256_setzero_ps(); 4]; N];
                for (j, b) in row.chunks_exact(bytes).enumerate() {
                    block::<T>(b, &mut w.0[..weights / 16], |o, d, m, c| step(o, d, m, c), |o, d, t, c| look(o, d, t, c), |v| turns(v));
                    let w = &w.0.as_flattened().as_chunks::<8>().0[..weights / 8];
                    let x = xs.map(|x| &x[j * (weights / 8)..][..weights / 8]);
                    // Short loops over the registers of sums, which the compiler writes out.
                    let turn = const { if weights_of(T) / 8 < if N == 1 { 4 } else { 2 } { weights_of(T) / 8 } else if N == 1 { 4 } else { 2 } };
                    for g in (0..weights / 8).step_by(turn) {
                        for k in 0..turn {
                            let w = load_f32x8(&w[g + k]);
                            for (sums, x) in sums.iter_mut().zip(&x) {
                                let sum = &mut sums[k];
                                *sum = _mm256_fmadd_ps(w, load_f32x8(&x[g + k]), *sum);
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

#[inline(always)]
fn run<const T: u32>(data: &[u8], out: &mut [f32], steps: impl Steps, look: impl Look, turns: impl Turns) {
    if T == 43 {
        return out.iter_mut().zip(data).for_each(|(o, &c)| *o = e4m3(c));
    }
    let (weights, bytes) = const { shape(T) };
    assert!(data.len() / bytes * weights == out.len(), "weights of the wrong size");
    for (b, out) in data.chunks_exact(bytes).zip(out.chunks_exact_mut(weights)) {
        block::<T>(b, out.as_chunks_mut().0, steps, look, turns);
    }
}

/// The low four bits of each byte.
const LOW: u128 = u128::from_ne_bytes([15; 16]);
#[inline(always)]
fn sixteen(b: &[u8], at: usize) -> u128 {
    u128::from_le_bytes(*part(b, at))
}
/// Bytes with two codes each: all the low halves, then the high ones.
#[inline(always)]
fn halves(b: &[u8], at: usize) -> [u128; 2] {
    let v = sixteen(b, at);
    [v & LOW, v >> 4 & LOW]
}
#[inline(always)]
fn float(b: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(*part(b, at))
}
/// The codes of types that have four runs of 32 two-bit codes in 32 bytes.
#[inline(always)]
fn planes(b: &[u8; 64]) -> [u8; 256] {
    let mut out = [0; 256];
    for (r, out) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        // Loops of 32 become instructions for 32 bytes; shorter ones do not.
        for (o, b) in out.iter_mut().zip(&b.as_chunks::<32>().0[r / 4]) {
            *o = b >> (2 * (r % 4)) & 3;
        }
    }
    out
}
/// For each byte, its codes of `BITS` bits as bytes.
const fn spread<const BITS: usize>() -> [[u8; 8]; 256] {
    let (mut out, mut i) = ([[0; 8]; 256], 0);
    while i < 256 {
        let mut j = 0;
        while j < 8 / BITS {
            out[i][j] = (i >> (BITS * j)) as u8 & ((1 << BITS) - 1);
            j += 1;
        }
        i += 1;
    }
    out
}
static SINGLE: [[u8; 8]; 256] = spread::<1>();
static DOUBLE: [[u8; 8]; 256] = spread::<2>();
/// Sixteen bits as bytes.
#[inline(always)]
fn singles(b: &[u8; 2]) -> u128 {
    let of = |i: usize| u64::from_le_bytes(SINGLE[usize::from(b[i])]);
    u128::from(of(0)) | u128::from(of(1)) << 64
}
/// Sixteen codes of two bits as bytes.
#[inline(always)]
fn doubles(b: &[u8; 4]) -> u128 {
    let of = |i: usize| u64::from_le_bytes(DOUBLE[usize::from(b[i])]);
    u128::from(of(0) | of(1) << 32) | u128::from(of(2) | of(3) << 32) << 64
}
/// Digits in base three: the leading one of each byte times a power of three.
#[inline(always)]
fn digits<const N: usize>(b: &[u8; N], power: u8) -> [u8; N] {
    let mut out = [0; N];
    for (o, b) in out.iter_mut().zip(b) {
        *o = ((u16::from(b.wrapping_mul(power)) * 3) >> 8) as u8;
    }
    out
}
const THREE: [u8; 5] = [1, 3, 9, 27, 81];

/// One block, as groups of 16 weights.
#[inline(always)]
fn block<const T: u32>(b: &[u8], out: &mut [[f32; 16]], steps: impl Steps, look: impl Look, turns: impl Turns) {
    match T {
        2 | 3 => {
            let d = read_f16(b, 0);
            let (at, m) = if T == 2 { (2, -8. * d) } else { (4, read_f16(b, 2)) };
            for (o, c) in out.iter_mut().zip(halves(b, at)) {
                steps(o, d, m, c);
            }
        }
        6 | 7 => {
            let d = read_f16(b, 0);
            let (at, m) = if T == 6 { (2, -16. * d) } else { (4, read_f16(b, 2)) };
            for (g, (o, c)) in out.iter_mut().zip(halves(b, at + 4)).enumerate() {
                steps(o, d, m, c | singles(part(b, at + 2 * g)) << 4);
            }
        }
        10 => {
            let (unit, lower, scales) = (read_f16(b, 80), read_f16(b, 82), part::<16>(b, 0));
            let (d, m) = (scales.map(|s| unit * f32::from(s & 15)), scales.map(|s| -(lower * f32::from(s >> 4))));
            for (g, (o, c)) in out.iter_mut().zip(planes(part(b, 16)).as_chunks().0).enumerate() {
                steps(o, d[g], m[g], u128::from_le_bytes(*c));
            }
        }
        11 => {
            let (low, top, unit) = (part::<8>(b, 96), part::<4>(b, 104), read_f16(b, 108));
            let mut codes = planes(part(b, 32));
            for (r, codes) in codes.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                for (c, high) in codes.iter_mut().zip(part::<32>(b, 0)) {
                    *c |= (high >> r & 1) << 2;
                }
            }
            let (low, top) = (u64::from_le_bytes(*low), u32::from_le_bytes(*top));
            let d: [f32; 16] = std::array::from_fn(|g| {
                let (low, top) = (low >> (8 * (g % 8) + g / 8 * 4) & 15, top >> (8 * (g % 4) + g / 4 * 2) & 3);
                unit * ((low as u32 | top << 4) as i32 - 32) as f32
            });
            for (g, (o, c)) in out.iter_mut().zip(codes.as_chunks().0).enumerate() {
                // A code without the third bit is negative.
                steps(o, d[g], -4. * d[g], u128::from_le_bytes(*c));
            }
        }
        19 => {
            let unit = read_f16(b, 0);
            for (h, o) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let word = usize::from(u16::from_le_bytes(*part(b, 34 + 2 * h)));
                let (d, m) = (unit * (2 * (word >> 12 & 7) + 1) as f32, if word >> 15 == 0 { -0.875 } else { -1.125 });
                let eight = |i: usize| grids::ONE_2048[usize::from(b[2 + 4 * h + i]) | (word >> (3 * i) & 7) << 8].to_le_bytes();
                for (i, o) in o.iter_mut().enumerate() {
                    let ([a, b], [c, e]) = (eight(2 * i), eight(2 * i + 1));
                    steps(o, d, d * m, doubles(&[a, b, c, e]));
                }
            }
        }
        29 => {
            let of = |i: usize| u16::from_le_bytes(*part(b, 48 + 2 * i));
            // The scale of the block is in the top bits of the others.
            let unit = f16_to_f32((0..4).fold(0, |s, i| s | (of(i) >> 12) << (4 * i)));
            for (g, o) in out.iter_mut().enumerate() {
                let d = unit * f32::from((of(g / 4) >> (3 * (g % 4)) & 7) * 2 + 1);
                // In eighths, as the two halves can be shifted by one up or down.
                let eight = |i: usize| u128::from(iq::one_m(b[i], b[32 + i / 2] >> (4 * (i % 2))));
                steps(o, d / 8., 0., eight(2 * g) | eight(2 * g + 1) << 64);
            }
        }
        20 => {
            let table = const { four() };
            for (o, c) in out.iter_mut().zip(halves(b, 2)) {
                look(o, read_f16(b, 0), &table, c);
            }
        }
        23 => {
            let (unit, tops, table) = (read_f16(b, 0), u16::from_le_bytes(*part(b, 2)), const { four() });
            for (h, o) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let scale = i32::from(b[4 + h / 2] >> (4 * (h % 2)) & 15) + i32::from(tops >> (2 * h) & 3) * 16 - 32;
                for (o, c) in o.iter_mut().zip(halves(b, 8 + 16 * h)) {
                    look(o, unit * scale as f32, &table, c);
                }
            }
        }
        43 => out.as_flattened_mut().iter_mut().zip(b).for_each(|(o, &c)| *o = e4m3(c)),
        34 => {
            let d = read_f16(b, 52);
            let mut codes = [0; 256];
            let (first, last) = codes.split_at_mut(160);
            first.as_chunks_mut::<32>().0.iter_mut().zip(THREE).for_each(|(o, p)| *o = digits(part(b, 0), p));
            last.as_chunks_mut::<16>().0.iter_mut().zip(THREE).for_each(|(o, p)| *o = digits(part(b, 32), p));
            // Four bytes with four digits each.
            last[80..].as_chunks_mut::<4>().0.iter_mut().zip(THREE).for_each(|(o, p)| *o = digits(part(b, 48), p));
            out.iter_mut().zip(codes.as_chunks().0).for_each(|(o, c)| steps(o, d, -d, u128::from_le_bytes(*c)));
        }
        143 => {
            let d = read_f16(b, 26);
            let mut codes = [0; 128];
            let (first, last) = codes.split_at_mut(80);
            first.as_chunks_mut::<16>().0.iter_mut().zip(THREE).for_each(|(o, p)| *o = digits(part(b, 0), p));
            last.as_chunks_mut::<8>().0.iter_mut().zip(THREE).for_each(|(o, p)| *o = digits(part(b, 16), p));
            last[40..].as_chunks_mut::<2>().0.iter_mut().zip(THREE).for_each(|(o, p)| *o = digits(part(b, 24), p));
            out.iter_mut().zip(codes.as_chunks().0).for_each(|(o, c)| steps(o, d, -d, u128::from_le_bytes(*c)));
        }
        35 => {
            let d = read_f16(b, 64);
            out.iter_mut().zip(planes(part(b, 0)).as_chunks().0).for_each(|(o, c)| steps(o, d, -d, u128::from_le_bytes(*c)));
        }
        40 => {
            for (g, o) in out.iter_mut().enumerate() {
                let v = u64::from_le_bytes(*part(b, 4 + 8 * g));
                let c = (u128::from(v) | u128::from(v >> 4) << 64) & LOW;
                look(o, blocks::small_scale(b[g]), &FP4_VALUES, c);
            }
        }
        41 => {
            let d = read_f16(b, 0);
            for (g, o) in out.iter_mut().enumerate() {
                steps(o, 2. * d, -d, singles(part(b, 2 + 2 * g)));
            }
        }
        42 => {
            let d = read_f16(b, 0);
            for (g, o) in out.iter_mut().enumerate() {
                steps(o, d, -d, doubles(part(b, 2 + 4 * g)));
            }
        }
        // Codes of eight bits with a scale for each 32.
        46 | blocks::FP8 => {
            for (h, o) in out.as_flattened_mut().as_chunks_mut::<32>().0.iter_mut().enumerate() {
                let d = if T == blocks::FP8 { float(b, 0) } else { mxfp8::power(b[h]) };
                for (o, &c) in o.iter_mut().zip(part::<32>(b, 4 + 32 * h)) {
                    *o = d * e4m3(c);
                }
            }
        }
        blocks::AFFINE => {
            for (g, o) in out.iter_mut().enumerate() {
                steps(o, float(b, 0), float(b, 4), sixteen(b, 8 + 16 * g));
            }
        }
        _ => {
            let table = match T {
                blocks::NF4 => grids::NORMAL,
                blocks::FP4 => FP4_VALUES,
                _ => const { four() },
            };
            for (g, (o, c)) in out.iter_mut().zip(turns(halves(b, 4))).enumerate() {
                look(o, read_f16(b, 2 * g), &table, c);
            }
        }
    }
}
/// The levels of IQ4_NL.
const fn four() -> [f32; 16] {
    let (mut out, mut i) = ([0.; 16], 0);
    while i < 16 {
        out[i] = grids::FOUR[i] as f32;
        i += 1;
    }
    out
}

#[inline(always)]
fn run_grid(kind: Kind, data: &[u8], out: &mut [f32], steps: impl Steps) {
    let mut c = iq::Codes::default();
    assert!(data.len() / kind.bytes() * iq::BLOCK == out.len(), "weights of the wrong size");
    for (b, out) in data.chunks_exact(kind.bytes()).zip(out.as_chunks_mut::<{ iq::BLOCK }>().0) {
        iq::read(kind, b, &mut c);
        for ((o, codes), &scale) in out.as_chunks_mut::<16>().0.iter_mut().zip(c.codes.as_chunks::<16>().0).zip(&c.scales) {
            steps(o, c.unit * f32::from(scale), 0., u128::from_le_bytes(codes.map(i8::cast_unsigned)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cpu::packed::{MatrixView, Product}, quant::blocks::tests::{ALL, sample}, sys::cpu::limit};

    #[test]
    fn every_level_reads_blocks_as_their_types_say() {
        let mut seed = 77u32;
        let mut byte = || {
            seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1);
            (seed >> 24) as u8
        };
        for id in ALL {
            let Some(kind @ (WeightKind::Low(_) | WeightKind::Grid(_))) = WeightKind::from_gguf(id) else { continue };
            let data = sample(id, 20, &mut byte);
            let mut want = vec![0.; 20 * 256];
            match kind {
                WeightKind::Low(k) => data.chunks(k.layout().0).zip(want.chunks_mut(k.layout().1)).for_each(|(b, w)| k.decode(b, w)),
                WeightKind::Grid(k) => want = iq::floats(k, &data),
                _ => unreachable!(),
            }
            for level in limit::ALL {
                let mut got = vec![9.; want.len()];
                limit::with(level, || floats(kind, &data, &mut got));
                let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
                for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                    assert!((a - b).abs() <= 3e-7 * top, "{level:?}, type {id}, weight {i}: {a}, not {b}");
                }
                // Products of a few inputs and of many, with inputs that stay as they are.
                for n in [1, 5, 9] {
                    let (cols, count) = (1280, 4);
                    let x: Vec<f32> = (0..n * cols).map(|_| f32::from(byte()) / 64. - 2.).collect();
                    let xs: Vec<&[f32]> = x.chunks(cols).collect();
                    let mut y = vec![9f32; n * count];
                    let view = MatrixView::new(kind, count, cols, &data).unwrap();
                    let codes = vec![&[][..]; n];
                    limit::with(level, || Product::new(view, &codes, &xs, true).rows(0..count, &mut y.chunks_mut(count).collect::<Vec<_>>()));
                    for (i, y) in y.iter().enumerate() {
                        let (w, x) = (&want[i % count * cols..][..cols], xs[i / count]);
                        let (sum, size) = w.iter().zip(x).map(|(w, x)| f64::from(*w) * f64::from(*x)).fold((0., 0.), |(a, b), v| (a + v, b + v.abs()));
                        assert!((f64::from(*y) - sum).abs() <= 2e-6 * size, "{level:?}, type {id}, {n} inputs: {y}, not {sum}");
                    }
                }
            }
        }
    }
}
