//! Types of weights that lie in blocks of one tensor: their sizes, their values, and which of them the kernels read.
//!
//! A type has a number. Those below 128 and 143 are the ones of GGML, whatever file the tensor comes from. The files only say
//! where the bytes are.
#[cfg(test)]
use super::grids;
use super::{half, iq, mxfp8::e4m3, ternary, trellis};
use crate::cpu::{low_bits::Encoding, quant as cpu};
use std::io::{Error, ErrorKind, Result};

/// 32 signed bytes `c` after two floats: `d * c + m`. For eight bits with an offset, and steps too small for a half float.
pub const AFFINE: u32 = 130;
/// 32 E4M3 codes after a float that scales them.
pub const FP8: u32 = 131;
/// 32 codes of four bits after a half float for each 16 of them, the low half of a byte first. The codes stand for the values
/// of bitsandbytes' NF4,
pub const NF4: u32 = 132;
/// of E2M1, times two,
pub const FP4: u32 = 133;
/// or of IQ4_NL.
pub const NL4: u32 = 134;

/// Twice the values of the E2M1 codes.
pub const FP4_VALUES: [f32; 16] = [0., 1., 2., 3., 4., 6., 8., 12., -0., -1., -2., -3., -4., -6., -8., -12.];

fn bad(why: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, why.into())
}

/// Weights of a block and its bytes.
pub const fn layout(kind: u32) -> Option<(usize, usize)> {
    Some(match kind {
        0 | 26 => (1, 4),
        1 | 25 | 30 => (1, 2),
        24 | 43 => (1, 1),
        27 | 28 => (1, 8),
        2 | 20 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 50),
        21 => (256, 110),
        22 => (256, 82),
        23 => (256, 136),
        29 => (256, 56),
        crate::basalt::MXFP8 => (128, 132),
        34 => (256, ternary::TQ1_BYTES),
        35 => (256, ternary::TQ2_BYTES),
        39 => (32, 17),
        40 => (64, 36),
        41 => (128, 18),
        42 => (64, 18),
        143 => (128, 28),
        AFFINE => (32, 40),
        FP8 => (32, 36),
        NF4 | FP4 | NL4 => (32, 20),
        _ => return None,
    })
}
/// Bytes of a tensor of this shape, whose neighbouring values come first.
pub fn bytes(kind: u32, dims: &[u64]) -> Result<u64> {
    let of = || layout(kind).or_else(|| trellis::Kind::from_gguf(kind).map(|k| (trellis::BLOCK, k.block_bytes())));
    let (block, bytes) = of().ok_or_else(|| bad(format!("unsupported type {kind} of a tensor")))?;
    if dims.is_empty() || dims.contains(&0) || !dims[0].is_multiple_of(block as u64) {
        return Err(bad("invalid tensor shape or block width"));
    }
    let size = dims[1..].iter().chain([&(bytes as u64)]).try_fold(dims[0] / block as u64, |a, &b| a.checked_mul(b));
    size.ok_or_else(|| bad("tensor size overflow"))
}
/// Whether rows of a matrix lie one after the other, and every 256 weights end a block.
pub fn divides(kind: u32) -> bool {
    layout(kind).is_some()
}

#[cfg(test)]
fn float(b: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
}
/// A scale of NVFP4, whose codes have twice their value here. As in GGML, one that is no number counts as zero.
pub(crate) fn small_scale(code: u8) -> f32 {
    if code & 127 == 127 { 0. } else { e4m3(code & 127) * 0.5 }
}
/// The two codes of a byte, the low half first.
fn halves(b: u8) -> [usize; 2] {
    [usize::from(b & 15), usize::from(b >> 4)]
}

/// One block of some types, a weight at a time: what the decoders are tested against.
#[cfg(test)]
pub(crate) fn decode(kind: u32, b: &[u8], out: &mut [f32]) {
    match kind {
        2 | 3 | 6 | 7 | 20 => {
            let (d, codes) = (half::read(b, 0), &b[b.len() - 16..]);
            let (high, m) = match kind {
                2 => (0, -8. * d),
                3 => (0, half::read(b, 1)),
                6 => (u32::from_le_bytes([b[2], b[3], b[4], b[5]]), -16. * d),
                7 => (u32::from_le_bytes([b[4], b[5], b[6], b[7]]), half::read(b, 1)),
                _ => (0, 0.),
            };
            for (i, o) in out.iter_mut().enumerate() {
                let c = halves(codes[i % 16])[i / 16];
                *o = if kind == 20 { d * f32::from(grids::FOUR[c]) } else { d * (c as u32 | (high >> i & 1) << 4) as f32 + m };
            }
        }
        40 => {
            for (i, o) in out.iter_mut().enumerate() {
                // Four scales, without a sign.
                *o = small_scale(b[i / 16]) * FP4_VALUES[halves(b[4 + i / 16 * 8 + i % 8])[i / 8 % 2]];
            }
        }
        41 => {
            let d = half::read(b, 0);
            out.iter_mut().enumerate().for_each(|(i, o)| *o = if b[2 + i / 8] >> (i % 8) & 1 == 1 { d } else { -d });
        }
        42 => {
            let d = half::read(b, 0);
            out.iter_mut().enumerate().for_each(|(i, o)| *o = d * (f32::from(b[2 + i / 4] >> (2 * (i % 4)) & 3) - 1.));
        }
        AFFINE => {
            let (d, m) = (float(b, 0), float(b, 1));
            out.iter_mut().zip(&b[8..]).for_each(|(o, &c)| *o = d * f32::from(c.cast_signed()) + m);
        }
        FP8 => out.iter_mut().zip(&b[4..]).for_each(|(o, &c)| *o = float(b, 0) * e4m3(c)),
        NF4 | FP4 | NL4 => {
            for (i, o) in out.iter_mut().enumerate() {
                let c = halves(b[4 + i / 2])[i % 2];
                let v = match kind {
                    NF4 => grids::NORMAL[c],
                    FP4 => FP4_VALUES[c],
                    _ => f32::from(grids::FOUR[c]),
                };
                *o = half::read(b, i / 16) * v;
            }
        }
        _ => out.copy_from_slice(&floats(kind, b).expect("a type with a decoder")),
    }
}

/// The values of a tensor of any type.
pub fn floats(kind: u32, data: &[u8]) -> Result<Vec<f32>> {
    fn blocks<const B: usize, const N: usize>(data: &[u8], f: impl Fn(&[u8; B], &mut [f32; N])) -> Vec<f32> {
        let mut out = vec![0.0; data.len() / B * N];
        for (b, o) in data.as_chunks::<B>().0.iter().zip(out.as_chunks_mut::<N>().0) {
            f(b, o);
        }
        out
    }
    if let Some(k) = trellis::Kind::from_gguf(kind) {
        let mut out = vec![0.; data.len() / k.block_bytes() * trellis::BLOCK];
        k.decode(data, &mut out)?;
        return Ok(out);
    }
    let (_, size) = layout(kind).ok_or_else(|| bad(format!("no decoder for type {kind}")))?;
    if !data.len().is_multiple_of(size) {
        return Err(bad("partial quantized block"));
    }
    Ok(match kind {
        0 => data.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
        1 => (0..data.len() / 2).map(|i| half::read(data, i)).collect(),
        30 => data.as_chunks::<2>().0.iter().map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16)).collect(),
        crate::basalt::MXFP8 => super::mxfp8::decode(data),
        43 => data.iter().map(|&b| e4m3(b)).collect(),
        8 => blocks::<34, 32>(data, |b, o| cpu::dequantize_q8_0_block(b, o)),
        12 => blocks::<144, 256>(data, |b, o| cpu::dequantize_q4_k_block(b, o)),
        13 => blocks::<176, 256>(data, |b, o| cpu::dequantize_q5_k_block(b, o)),
        14 => blocks::<210, 256>(data, |b, o| cpu::dequantize_q6_k_block(b, o)),
        19 => blocks::<50, 256>(data, iq::one_s),
        34 => blocks(data, ternary::tq1_0),
        35 => blocks(data, ternary::tq2_0),
        143 => blocks(data, ternary::ptq1_0),
        24..=28 => return Err(bad("whole numbers are not weights")),
        _ => match (Encoding::of(kind), iq::Kind::from_gguf(kind)) {
            (Some(k), _) => k.expand(data)?,
            (_, Some(k)) => iq::floats(k, data),
            _ => return Err(bad(format!("no decoder for type {kind}"))),
        },
    })
}

/// A type without kernels as one that has some, with the same values and in little more memory. The others stay.
pub fn native(kind: u32, cols: usize, data: Vec<u8>) -> Result<(u32, Vec<u8>)> {
    let each = |from: usize, to: usize, f: &(dyn Fn(&[u8], &mut Vec<u8>) + Sync)| {
        let parts = crate::sys::parallel::map(data.len().div_ceil(from * 4096), |i| {
            let mut out = Vec::with_capacity(4096 * to);
            data[i * from * 4096..].chunks_exact(from).take(4096).for_each(|b| f(b, &mut out));
            out
        });
        parts.concat()
    };
    /// Ternary weights of one step, as Q2_0.
    fn two<const B: usize, const N: usize>(b: &[u8], out: &mut Vec<u8>, step: usize, read: impl Fn(&[u8; B], &mut [f32; N])) {
        let (mut unit, mut v): ([u8; B], _) = (b.try_into().expect("the size of a block"), [0.; N]);
        // With a step of 1 the values are the digits.
        unit[step..step + 2].copy_from_slice(&half::from_f32(1.).to_le_bytes());
        read(&unit, &mut v);
        for v in v.chunks_exact(64) {
            out.extend(&b[step..step + 2]);
            out.extend(v.chunks_exact(4).map(|v| v.iter().enumerate().fold(0, |a, (i, &v)| a | ((v + 1.) as u8) << (2 * i))));
        }
    }
    Ok(match kind {
        20 => {
            let one = |b: &[u8], out: &mut Vec<u8>| {
                out.extend([b[0], b[1], b[0], b[1]]);
                let codes = |high: usize| (0..8).map(move |i| (halves(b[2 + 2 * i])[high] | halves(b[3 + 2 * i])[high] << 4) as u8);
                out.extend(codes(0).chain(codes(1)));
            };
            (NL4, each(18, 20, &one))
        }
        34 => (42, each(ternary::TQ1_BYTES, 72, &|b, out| two(b, out, 52, ternary::tq1_0))),
        35 => (42, each(ternary::TQ2_BYTES, 72, &|b, out| two(b, out, 64, ternary::tq2_0))),
        143 => (42, each(28, 36, &|b, out| two(b, out, 26, ternary::ptq1_0))),
        // Two scales in E4M3, and codes 16 apart in a byte.
        40 => {
            let one = |b: &[u8], out: &mut Vec<u8>| {
                for (s, c) in b[..4].chunks_exact(2).zip(b[4..].chunks_exact(16)) {
                    out.extend(s.iter().flat_map(|&s| half::from_f32(small_scale(s)).to_le_bytes()));
                    let codes = |c: &[u8], high: usize| (0..4).map(|i| (halves(c[2 * i])[high] | halves(c[2 * i + 1])[high] << 4) as u8).collect::<Vec<_>>();
                    c.chunks_exact(8).for_each(|c| (0..2).for_each(|h| out.extend(codes(c, h))));
                }
            };
            (FP4, each(36, 40, &one))
        }
        41 => {
            let one = |b: &[u8], out: &mut Vec<u8>| {
                for bits in b[2..].chunks_exact(8) {
                    out.extend(&b[..2]);
                    // A bit that is set is code 2, and one that is not code 0.
                    out.extend(bits.iter().flat_map(|&b| [b & 15, b >> 4]).map(|b| (0..4).fold(0, |a, i| a | (b >> i & 1) << (2 * i + 1))));
                }
            };
            (42, each(18, 36, &one))
        }
        43 if cols.is_multiple_of(32) => (FP8, each(32, 36, &|b, out| {
            out.extend(1f32.to_le_bytes());
            out.extend(b);
        })),
        43 => (30, data.iter().flat_map(|&c| ((e4m3(c).to_bits() >> 16) as u16).to_le_bytes()).collect()),
        // Three levels for each 32 weights, not around zero.
        19 => {
            let one = |b: &[u8], out: &mut Vec<u8>| {
                let mut v = [0.; 256];
                iq::one_s(b.try_into().expect("the size of a block"), &mut v);
                for v in v.as_chunks::<32>().0 {
                    let g = super::pack::Group::of_levels(v, 2);
                    super::pack::block(3, g, &v.map(|v| g.code(v)), out);
                }
            };
            (3, each(50, 160, &one))
        }
        k if trellis::Kind::from_gguf(k).is_some() => (1, floats(k, &data)?.iter().flat_map(|&v| half::from_f32(v).to_le_bytes()).collect()),
        crate::basalt::MXFP8 => {
            let one = |b: &[u8], out: &mut Vec<u8>| {
                for (s, codes) in b[..4].iter().zip(b[4..].chunks_exact(32)) {
                    out.extend(super::mxfp8::power(*s).to_le_bytes());
                    out.extend(codes);
                }
            };
            (FP8, each(132, 144, &one))
        }
        _ => (kind, data),
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Every type of weights with blocks.
    pub(crate) const ALL: [u32; 37] = [
        0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 34, 35, 39, 40, 41, 42, 43, 46, 143,
        AFFINE, FP8, NF4, FP4, NL4, 144,
    ];
    /// Blocks of random codes, with scales that are ordinary numbers.
    pub(crate) fn sample(kind: u32, count: usize, next: &mut impl FnMut() -> u8) -> Vec<u8> {
        let size = bytes(kind, &[256]).unwrap() as usize;
        let mut data: Vec<u8> = (0..count * size).map(|_| next()).collect();
        // The high bytes of half floats, or the whole of floats, by the size of a block.
        let (_, block) = layout(kind).unwrap_or((256, size));
        for b in data.chunks_exact_mut(block) {
            let halves: &[usize] = match kind {
                0 => {
                    b.copy_from_slice(&(f32::from(b[0]) / 99. - 1.).to_le_bytes());
                    &[]
                }
                1 | 30 => {
                    b[1] = b[1] & 0x80 | 0x3c;
                    &[]
                }
                2 | 6 | 8 | 16..=23 | 41 | 42 => &[0],
                3 | 7 | 12 | 13 | NF4 | FP4 | NL4 => &[0, 2],
                10 => &[80, 82],
                11 => &[108],
                14 => &[208],
                34 => &[52],
                35 => &[64],
                143 => &[26],
                29 => {
                    b[55] = b[55] & 0x0f | 0x20;
                    &[]
                }
                39 => {
                    b[0] = 120 + b[0] % 8;
                    &[]
                }
                40 => {
                    b[..4].iter_mut().for_each(|s| *s = 0x20 | *s & 15);
                    &[]
                }
                43 => {
                    b[0] = b[0] & 0x80 | b[0] % 0x7f;
                    &[]
                }
                46 => {
                    b[..4].iter_mut().for_each(|s| *s = 118 + *s % 4);
                    b[4..].iter_mut().for_each(|c| *c = *c & 0x80 | *c % 0x7f);
                    &[]
                }
                AFFINE => {
                    let of = |v: u8| (f32::from(v) / 9000.).to_le_bytes();
                    let (d, m) = (of(b[0]), of(b[1]));
                    (b[..4].copy_from_slice(&d), b[4..8].copy_from_slice(&m));
                    &[]
                }
                FP8 => {
                    let d = (f32::from(b[0]) / 9000.).to_le_bytes();
                    b[..4].copy_from_slice(&d);
                    b[4..].iter_mut().for_each(|c| *c = *c & 0x80 | *c % 0x7f);
                    &[]
                }
                _ => &[],
            };
            halves.iter().for_each(|&h| b[h + 1] = 0x2c);
        }
        data
    }

    #[test]
    fn types_without_kernels_keep_their_values() {
        let mut seed = 3u32;
        let mut next = || {
            seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1);
            (seed >> 24) as u8
        };
        for kind in ALL.into_iter().filter(|&k| k != 144) {
            let data = sample(kind, 9, &mut next);
            let want = floats(kind, &data).unwrap();
            assert_eq!(want.len(), 9 * 256, "type {kind}");
            assert!(want.iter().all(|v| v.is_finite()), "type {kind}");
            let (new, data) = native(kind, 256, data).unwrap();
            assert_eq!(data.len() as u64, bytes(new, &[256, 9]).unwrap(), "type {kind} as {new}");
            let got = floats(new, &data).unwrap();
            for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                // Steps of half floats are rounded.
                let limit = if kind == 19 { 2e-3 * want.iter().fold(0f32, |m, v| m.max(v.abs())) } else { 0. };
                assert!((a - b).abs() <= limit, "type {kind} as {new}, weight {i}: {a} and {b}");
            }
        }
    }

    #[test]
    fn blocks_are_as_their_types_say() {
        let one = 0x3c00u16.to_le_bytes();
        let two = 0x4000u16.to_le_bytes();
        // Weight 1 is code 3, and weight 17 code 12.
        let mut codes = [0u8; 16];
        codes[1] = 0xc3;
        let of = |kind, head: &[&[u8]]| {
            let v = floats(kind, &[&head.concat()[..], &codes].concat()).unwrap();
            [v[0], v[1], v[17]]
        };
        assert_eq!(of(2, &[&two]), [-16., -10., 8.]);
        assert_eq!(of(3, &[&two, &one]), [1., 7., 25.]);
        assert_eq!(of(6, &[&two, &(1u32 << 17).to_le_bytes()]), [-32., -26., 24.]);
        assert_eq!(of(7, &[&two, &one, &(1u32 << 17).to_le_bytes()]), [1., 7., 57.]);
        assert_eq!(of(20, &[&one]), [-127., -65., 53.]);
        let v = floats(41, &[&two[..], &[2; 16]].concat()).unwrap();
        assert_eq!((v[0], v[1], v[9], v.len()), (-2., 2., 2., 128));
        let v = floats(42, &[&two[..], &[0b1001; 16]].concat()).unwrap();
        assert_eq!((v[0], v[1], v[2], v.len()), (0., 2., -2., 64));
        // E4M3 has 1 as 0x38, and the scales of NVFP4 are for codes with twice their value.
        let mut b = [0u8; 36];
        (b[0], b[1], b[4], b[12]) = (0x38, 0x40, 0x72, 0x0f);
        let v = floats(40, &b).unwrap();
        assert_eq!((v[0], v[8], v[16]), (1., 6., -12.));
        assert_eq!(floats(43, &[0x38, 0xb8]).unwrap(), [1., -1.]);
        assert!(floats(26, &[0; 4]).is_err() && floats(99, &[0; 4]).is_err() && floats(2, &[0; 17]).is_err());
    }

    #[test]
    fn products_of_every_type_match_its_weights() {
        use crate::cpu::matrix::Matrix;
        let mut seed = 8u32;
        let mut next = || {
            seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1);
            (seed >> 24) as u8
        };
        for kind in ALL.into_iter().filter(|&k| k != 144) {
            let (cols, rows) = (512, 5);
            let data = sample(kind, cols / 256 * rows, &mut next);
            let w = floats(kind, &data).unwrap();
            // Four rows go together, and one that is left alone.
            let x: Vec<f32> = (0..5 * cols).map(|_| f32::from(next()) / 128. - 1.).collect();
            let y = Matrix::new(kind, cols, rows, data).unwrap().mul(&x);
            for (i, y) in y.iter().enumerate() {
                let (w, x) = (&w[i % rows * cols..][..cols], &x[i / rows * cols..][..cols]);
                let (want, size) = w.iter().zip(x).fold((0., 0.), |(a, b), (w, x)| (a + w * x, b + (w * x).abs()));
                // Some round the input to eight bits.
                let limit = if matches!(kind, 0..=7 | 10 | 11 | 19 | 20 | 34.. | 30) && kind != 39 { 2e-6 } else { 5e-3 };
                assert!((y - want).abs() < limit * size, "type {kind}, {i}: {y} and {want}");
            }
        }
    }
}
