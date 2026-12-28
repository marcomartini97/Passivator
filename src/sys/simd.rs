//! Loads and stores of x86-64 vectors without `unsafe`. `std::arch` takes raw pointers for them; these take arrays,
//! whose size is known, and build the register from its values. The compiler makes one move instruction of that.
//!
//! Each function needs its CPU features from the caller. `super::cpu::on_cpu` is the way in from ordinary code.
use std::arch::x86_64::*;

macro_rules! load { ($($(#[$m:meta])* $name:ident $t:ty as $u:ty, $n:literal;)*) => { $(
    $(#[$m])*
    #[target_feature(enable = "avx2")]
    #[inline]
    pub fn $name(a: &[$t; $n]) -> __m256i {
        // One 64-bit word of the register.
        const W: usize = 8 / size_of::<$t>();
        let word = |w: usize| {
            let mut bits = 0u64;
            for i in 0..W {
                bits |= u64::from(a[W * w + i] as $u) << (i * (64 / W));
            }
            bits as i64
        };
        _mm256_setr_epi64x(word(0), word(1), word(2), word(3))
    }
)* } }
load! {
    load_u32x8 u32 as u32, 8;
    load_i8x32 i8 as u8, 32;
    load_i16x16 i16 as u16, 16;
    load_u16x16 u16 as u16, 16;
}

#[target_feature(enable = "avx2")]
#[inline]
pub fn load_i8x16(a: &[i8; 16]) -> __m128i {
    let word = |i: usize| i64::from_le_bytes(a.as_chunks::<8>().0[i].map(i8::cast_unsigned));
    _mm_set_epi64x(word(1), word(0))
}

#[target_feature(enable = "avx2")]
#[inline]
pub fn load_u16x8(a: &[u16; 8]) -> __m128i {
    let word = |i: usize| a.as_chunks::<4>().0[i].iter().rev().fold(0, |bits, &v| bits << 16 | u64::from(v)) as i64;
    _mm_set_epi64x(word(1), word(0))
}

#[target_feature(enable = "avx2")]
#[inline]
pub fn load_u8x32(a: &[u8; 32]) -> __m256i {
    let word = |i: usize| i64::from_le_bytes(a.as_chunks::<8>().0[i]);
    _mm256_setr_epi64x(word(0), word(1), word(2), word(3))
}

#[target_feature(enable = "avx512f")]
#[inline]
pub fn load_u8x64(a: &[u8; 64]) -> __m512i {
    let word = |i: usize| i64::from_le_bytes(a.as_chunks::<8>().0[i]);
    _mm512_setr_epi64(
        word(0),
        word(1),
        word(2),
        word(3),
        word(4),
        word(5),
        word(6),
        word(7),
    )
}

/// The bytes of `s`, up to 64, and zeros after them.
#[target_feature(enable = "avx512f")]
#[inline]
pub fn load_start(s: &[u8]) -> __m512i {
    if let Some(a) = s.first_chunk() {
        return load_u8x64(a);
    }
    let mut a = [0; 64];
    a[..s.len()].copy_from_slice(s);
    load_u8x64(&a)
}

/// Sixteen little-endian pairs of 16 bits.
#[target_feature(enable = "avx512f")]
#[inline]
pub fn load_u16x32(a: &[u16; 32]) -> __m512i {
    let word = |i: usize| {
        let a = &a.as_chunks::<4>().0[i];
        (u64::from(a[0]) | u64::from(a[1]) << 16 | u64::from(a[2]) << 32 | u64::from(a[3]) << 48)
            as i64
    };
    _mm512_setr_epi64(
        word(0),
        word(1),
        word(2),
        word(3),
        word(4),
        word(5),
        word(6),
        word(7),
    )
}

#[target_feature(enable = "avx512f")]
#[inline]
pub fn load_i16x32(a: &[i16; 32]) -> __m512i {
    let word = |i: usize| {
        let a = a.as_chunks::<4>().0[i].map(|v| u64::from(v.cast_unsigned()));
        (a[0] | a[1] << 16 | a[2] << 32 | a[3] << 48) as i64
    };
    _mm512_setr_epi64(
        word(0),
        word(1),
        word(2),
        word(3),
        word(4),
        word(5),
        word(6),
        word(7),
    )
}

#[target_feature(enable = "avx512f")]
#[inline]
pub fn load_f32x16(a: &[f32; 16]) -> __m512 {
    _mm512_setr_ps(
        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13],
        a[14], a[15],
    )
}

#[target_feature(enable = "avx2")]
#[inline]
pub fn load_f32x8(a: &[f32; 8]) -> __m256 {
    _mm256_setr_ps(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7])
}

/// The sum of the eight lanes.
#[target_feature(enable = "avx2")]
#[inline]
pub fn total(v: __m256) -> f32 {
    let four = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    _mm_cvtss_f32(_mm_add_ss(two, _mm_movehdup_ps(two)))
}

#[target_feature(enable = "avx2")]
#[inline]
fn words(v: __m256i) -> [u64; 4] {
    [
        _mm256_extract_epi64::<0>(v) as u64,
        _mm256_extract_epi64::<1>(v) as u64,
        _mm256_extract_epi64::<2>(v) as u64,
        _mm256_extract_epi64::<3>(v) as u64,
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
pub fn store_f32x8(a: &mut [f32; 8], v: __m256) {
    for (a, w) in a
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(words(_mm256_castps_si256(v)))
    {
        *a = [f32::from_bits(w as u32), f32::from_bits((w >> 32) as u32)];
    }
}

#[target_feature(enable = "avx2")]
#[inline]
pub fn store_i16x16(a: &mut [i16; 16], v: __m256i) {
    for (a, w) in a.as_chunks_mut::<4>().0.iter_mut().zip(words(v)) {
        *a = [
            w as i16,
            (w >> 16) as i16,
            (w >> 32) as i16,
            (w >> 48) as i16,
        ];
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
pub fn store_f32x16(a: &mut [f32; 16], v: __m512) {
    let [low, high] = a.as_chunks_mut::<8>().0 else {
        unreachable!()
    };
    let v = _mm512_castps_si512(v);
    store_f32x8(low, _mm256_castsi256_ps(_mm512_castsi512_si256(v)));
    store_f32x8(high, _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(v)));
}

#[target_feature(enable = "avx512f")]
#[inline]
pub fn store_i16x32(a: &mut [i16; 32], v: __m512i) {
    let [low, high] = a.as_chunks_mut::<16>().0 else {
        unreachable!()
    };
    store_i16x16(low, _mm512_castsi512_si256(v));
    store_i16x16(high, _mm512_extracti64x4_epi64::<1>(v));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sys::cpu::{self, on_cpu};

    on_cpu! { avx512 =>
        fn round_trips() {
            let f: [f32; 16] = std::array::from_fn(|i| i as f32 - 7.5);
            let mut g = [0.0; 16];
            store_f32x16(&mut g, load_f32x16(&f));
            assert_eq!(f, g);

            let w: [i16; 32] = std::array::from_fn(|i| (i as i16 - 9).wrapping_mul(7777));
            let (mut a, mut b, mut c) = ([0; 32], [0; 32], [0; 16]);
            store_i16x32(&mut a, load_i16x32(&w));
            store_i16x32(&mut b, load_u16x32(&w.map(i16::cast_unsigned)));
            store_i16x16(&mut c, load_i16x16(w.first_chunk().unwrap()));
            assert!(a == w && b == w && c == w[..16]);

            let bytes: [u8; 65] = std::array::from_fn(|i| (i * 91 + 5) as u8);
            for n in 0..=65 {
                let mut got = [0; 32];
                store_i16x32(&mut got, load_start(&bytes[..n]));
                let got: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
                let kept = n.min(64);
                assert!(got[..kept] == bytes[..kept] && got[kept..].iter().all(|&b| b == 0));
            }
            let head = _mm256_cvtepi8_epi16(load_i8x16(&std::array::from_fn(|i| bytes[i].cast_signed())));
            store_i16x16(&mut c, head);
            assert_eq!(c, std::array::from_fn(|i| i16::from(bytes[i].cast_signed())));
            let (mut u, mut i) = ([0; 16], [0; 16]);
            let low: &[u8; 32] = bytes.first_chunk().unwrap();
            store_i16x16(&mut u, load_u8x32(low));
            store_i16x16(&mut i, load_i8x32(&low.map(u8::cast_signed)));
            assert!(u == i && u[1] == i16::from_le_bytes([low[2], low[3]]));
        }
    }

    #[test]
    fn values_keep_their_places() {
        if cpu::avx512() {
            round_trips();
        }
    }
}
