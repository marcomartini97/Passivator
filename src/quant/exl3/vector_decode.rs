//! Exact EXL3 decoding, eight weights at a time in output order.
//!
//! A codebook entry is `(1024 + b) * SCALE + BIAS` rounded to a half, for the byte sum b of the state's product. That
//! is exact in an f32 before the rounding, so it is computed here instead of gathered from the table.
use super::{HAD, MUL1_MULT, TilePlan};
use crate::sys::{
    cpu::on_cpu,
    simd::{load_f32x8, load_u32x8, store_f32x8},
};
use std::arch::x86_64::*;

/// The halves 0x1EEE and 0xC931.
const SCALE: f32 = 0.00676727294921875;
const BIAS: f32 = -10.3828125;

on_cpu! { fma_f16c =>
    pub(super) fn decode(bytes: &[u8], plan: &TilePlan, out: &mut [f32; 256]) {
        // One word early, so that a window of the words before those of a row starts at the same index. Rows 0 to 7
        // read the same words as rows 8 to 15.
        let mut words = [0u32; 80];
        let tile = bytes[..4 * plan.nw].as_chunks::<4>().0;
        for (w, b) in words[1..].iter_mut().zip(tile) {
            *w = u32::from_le_bytes(*b);
        }
        words[0] = words[plan.nw];
        let places = plan.hi.as_chunks::<8>().0.iter().zip(plan.sh.as_chunks::<8>().0);
        for (i, ((hi, sh), out)) in places.zip(out.as_chunks_mut::<8>().0).enumerate() {
            // The states of a row end in at most eight words.
            let first = i / 2 % 8 * plan.nw / 8;
            let window = |at: usize| load_u32x8(words[at..].first_chunk().unwrap());
            let widen = |b: &[u8; 8]| _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(*b)));
            let index = _mm256_sub_epi32(widen(hi), _mm256_set1_epi32(first as i32));
            let shift = widen(sh);
            let high = _mm256_permutevar8x32_epi32(window(first + 1), index);
            let low = _mm256_permutevar8x32_epi32(window(first), index);
            // A shift by 32 gives 0.
            let state = _mm256_or_si256(
                _mm256_srlv_epi32(high, shift),
                _mm256_sllv_epi32(low, _mm256_sub_epi32(_mm256_set1_epi32(32), shift)),
            );
            let state = _mm256_and_si256(state, _mm256_set1_epi32(0xFFFF));
            let product = _mm256_mullo_epi32(state, _mm256_set1_epi32(MUL1_MULT as i32));
            let pairs = _mm256_maddubs_epi16(product, _mm256_set1_epi8(1));
            let sum = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
            let sum = _mm256_cvtepi32_ps(_mm256_add_epi32(sum, _mm256_set1_epi32(1024)));
            let value = _mm256_fmadd_ps(sum, _mm256_set1_ps(SCALE), _mm256_set1_ps(BIAS));
            let half = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(value);
            store_f32x8(out, _mm256_cvtph_ps(half));
        }
    }
}

on_cpu! { fma_f16c =>
    /// Adds the products of a decoded tile with columns `16 * at..` of every row of `xs` to outputs `16 * to..` of the
    /// same row of `outs`, which have `HAD` each.
    pub(super) fn add_products(tile: &[f32; 256], xs: &[f32], cols: usize, at: usize, outs: &mut [f32], to: usize) {
        let tile = tile.as_chunks::<8>().0.as_chunks::<2>().0.as_chunks::<8>().0;
        for (x, out) in xs.chunks_exact(cols).zip(outs.chunks_exact_mut(HAD)) {
            let x = &x.as_chunks::<8>().0.as_chunks::<2>().0[at];
            let out = &mut out.as_chunks_mut::<8>().0.as_chunks_mut::<2>().0[to];
            let x = [load_f32x8(&x[0]), load_f32x8(&x[1])];
            for (rows, out) in tile.iter().zip(out) {
                let v = rows.each_ref().map(|w| _mm256_fmadd_ps(load_f32x8(&w[1]), x[1], _mm256_mul_ps(load_f32x8(&w[0]), x[0])));
                // Each step leaves half as many registers with twice as many terms in a lane.
                let four = |i: usize| _mm256_hadd_ps(_mm256_hadd_ps(v[i], v[i + 1]), _mm256_hadd_ps(v[i + 2], v[i + 3]));
                let (a, b) = (four(0), four(4));
                let sum = _mm256_add_ps(_mm256_permute2f128_ps::<0x20>(a, b), _mm256_permute2f128_ps::<0x31>(a, b));
                store_f32x8(out, _mm256_add_ps(load_f32x8(out), sum));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{is_valid_k2, plan_for, unpack_tile, unpack_tile_scalar};
    use super::*;
    fn fill(bytes: &mut [u8], seed: &mut u32) {
        for b in bytes {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (*seed >> 24) as u8;
        }
    }

    #[test]
    fn exact_all_rates() {
        let mut seed = 123;
        for rate in (2..=16).filter(|&r| is_valid_k2(r)) {
            let plan = plan_for(rate);
            let mut storage = [0; 257];
            let bytes = &mut storage[1..1 + 4 * plan.nw];
            for case in 0..68 {
                match case {
                    0 => bytes.fill(0),
                    1 => bytes.fill(255),
                    2 => {
                        bytes.fill(0);
                        bytes[0] = 1;
                    }
                    3 => {
                        bytes.fill(0);
                        *bytes.last_mut().unwrap() = 128;
                    }
                    _ => fill(bytes, &mut seed),
                }
                let mut expected = [0.; 256];
                unpack_tile_scalar(bytes, rate, &mut expected);
                let mut out = [f32::NAN; 256];
                let check = |got: [f32; 256]| {
                    assert_eq!(
                        got.map(f32::to_bits),
                        expected.map(f32::to_bits),
                        "rate {rate} case {case}"
                    )
                };
                unpack_tile(bytes, rate, &mut out);
                check(out);
            }
        }
    }

    #[test]
    fn every_state_has_the_value_of_the_table() {
        if !crate::sys::cpu::fma_f16c() {
            return;
        }
        // At eight bits a weight, every weight has a state of its own: 16 bits that end at a multiple of 8.
        let mut seed = 7;
        let mut seen = vec![false; 65536];
        for _ in 0..8000 {
            let mut bytes = [0; 256];
            fill(&mut bytes, &mut seed);
            let (mut got, mut want) = ([0.0; 256], [0.0; 256]);
            decode(&bytes, plan_for(16), &mut got);
            unpack_tile_scalar(&bytes, 16, &mut want);
            assert_eq!(got, want);
            let words: Vec<u8> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|w| [w[3], w[2], w[1], w[0]])
                .collect();
            for i in 0..256 {
                seen[usize::from(words[(i + 255) % 256]) << 8 | usize::from(words[i])] = true;
            }
        }
        assert!(seen.iter().all(|s| *s));
    }

    #[test]
    #[ignore = "manual release throughput measurement"]
    fn timing() {
        use std::{hint::black_box, time::Instant};
        let mut seed = 23;
        for rate in [3, 8, 16] {
            let size = rate as usize * 16;
            let mut data = vec![0; 4096 * size];
            fill(&mut data, &mut seed);
            let mut out = [0.; 256];
            for (name, decode) in [
                (
                    "scalar",
                    unpack_tile_scalar as fn(&[u8], u8, &mut [f32; 256]),
                ),
                ("dispatch", unpack_tile),
            ] {
                let mut samples = [0u128; 7];
                for sample in &mut samples {
                    let start = Instant::now();
                    for bytes in data.chunks_exact(size) {
                        decode(bytes, rate, &mut out);
                        black_box(&out);
                    }
                    *sample = start.elapsed().as_nanos();
                }
                samples.sort_unstable();
                eprintln!("k2={rate} {name} {} ns/tile", samples[3] / 4096);
            }
        }
    }

    #[test]
    fn products_of_a_tile_match_plain_ones() {
        if !crate::sys::cpu::fma_f16c() {
            return;
        }
        let value = |i: usize| ((i * 37 + 11) % 101) as f32 / 50.0 - 1.0;
        let tile: [f32; 256] = std::array::from_fn(value);
        let (cols, at, to) = (HAD, 3, 5);
        let xs: Vec<f32> = (0..3 * cols).map(|i| value(7 * i)).collect();
        let mut outs = vec![0.5; 3 * HAD];
        add_products(&tile, &xs, cols, at, &mut outs, to);
        for (i, got) in outs.iter().enumerate() {
            let (t, out) = (i / HAD, i % HAD);
            let sum: f32 = if out / 16 == to { (0..16).map(|r| tile[out % 16 * 16 + r] * xs[t * cols + at * 16 + r]).sum() } else { 0.0 };
            assert!((got - 0.5 - sum).abs() < 1e-5, "{i}: {got}, not {}", 0.5 + sum);
        }
    }
}
