//! The weight encodings of Strata files, to f32.
//!
//! The `S*_K` types hold 256 weights a block: a half-float step, four bytes that scale it by n/255 for 64 weights each,
//! then the codes. Codes of 2 and 4 bits are packed from the low bit up. Wider ones keep their low 2 or 4 bits first,
//! for the whole block, then their high bits. The levels lie symmetrically around zero without having it, except for
//! 8 bits, which are signed bytes. Blocks follow the whole matrix, so one may end a row and start the next.
use crate::{quant::half, sys::parallel};
use std::io::{self, Error, ErrorKind};

const BLOCK: usize = 256;
const HEAD: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    F32,
    F16,
    Bf16,
    /// A float per row, all of them first, then signed bytes.
    Q8Row,
    S2,
    S3,
    S4,
    S5,
    S6,
    S8,
    /// NVFP4: E2M1 codes, low nibble first, then an E4M3 scale per 16 of them. A float scales the matrix.
    Sf4,
    /// MXFP8: E4M3 codes, then a power of two per 32 of them.
    Mx8,
}

fn invalid(why: &str) -> Error {
    Error::new(ErrorKind::InvalidData, why)
}

impl Kind {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "F32" | "float32" => Self::F32,
            "F16" | "float16" => Self::F16,
            "BF16" | "bfloat16" => Self::Bf16,
            "Q8_ROW" => Self::Q8Row,
            "S2_K" => Self::S2,
            "S3_K" => Self::S3,
            "S4_K" => Self::S4,
            "S5_K" => Self::S5,
            "S6_K" => Self::S6,
            "S8_K" => Self::S8,
            "SF4" => Self::Sf4,
            "MX8" => Self::Mx8,
            _ => return None,
        })
    }

    /// The type of an expert matrix by its number in the expert index.
    pub fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            2 => Self::S2,
            3 => Self::S3,
            4 => Self::S4,
            15 => Self::Sf4,
            16 => Self::Mx8,
            _ => return None,
        })
    }

    /// Bits of a code of the `S*_K` types.
    fn bits(self) -> Option<usize> {
        Some(match self {
            Self::S2 => 2,
            Self::S3 => 3,
            Self::S4 => 4,
            Self::S5 => 5,
            Self::S6 => 6,
            Self::S8 => 8,
            _ => return None,
        })
    }

    /// Bytes of a matrix. None when it does not fill whole blocks.
    pub fn bytes(self, rows: usize, cols: usize) -> Option<usize> {
        let whole = |n: usize| cols.is_multiple_of(n).then_some(cols / n);
        if let Some(bits) = self.bits() {
            let n = rows.checked_mul(cols)?;
            return n
                .is_multiple_of(BLOCK)
                .then_some(n / BLOCK)?
                .checked_mul(32 * bits + HEAD);
        }
        let row = match self {
            Self::F32 => cols.checked_mul(4)?,
            Self::F16 | Self::Bf16 => cols.checked_mul(2)?,
            Self::Q8Row => cols.checked_add(4)?,
            Self::Sf4 => whole(16)?.checked_mul(9)?,
            Self::Mx8 => whole(32)?.checked_mul(33)?,
            _ => return None,
        };
        row.checked_mul(rows)
    }

    /// The weights of a matrix, row by row. `scale` multiplies all of them.
    pub fn decode(self, src: &[u8], cols: usize, scale: f32, out: &mut [f32]) -> io::Result<()> {
        if cols == 0
            || !out.len().is_multiple_of(cols)
            || self.bytes(out.len() / cols, cols) != Some(src.len())
        {
            return Err(invalid("the size of a matrix does not match its shape"));
        }
        if let Some(bits) = self.bits() {
            let size = 32 * bits + HEAD;
            parallel::chunks(out, 64 * BLOCK, |c, out| {
                for (b, o) in src[c * 64 * size..]
                    .chunks_exact(size)
                    .zip(out.as_chunks_mut().0)
                {
                    block(bits, b, o);
                    o.iter_mut().for_each(|o| *o *= scale);
                }
            });
            return Ok(());
        }
        let rows = out.len() / cols;
        parallel::chunks(out, cols, |r, out| {
            let part = |at: usize, each: usize| &src[at + r * each..][..each];
            match self {
                Self::F32 => out
                    .iter_mut()
                    .zip(part(0, 4 * cols).as_chunks::<4>().0)
                    .for_each(|(o, b)| *o = f32::from_le_bytes(*b)),
                Self::F16 => out
                    .iter_mut()
                    .zip(part(0, 2 * cols).as_chunks::<2>().0)
                    .for_each(|(o, b)| *o = half::to_f32(u16::from_le_bytes(*b))),
                Self::Bf16 => out
                    .iter_mut()
                    .zip(part(0, 2 * cols).as_chunks::<2>().0)
                    .for_each(|(o, b)| {
                        *o = f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16)
                    }),
                Self::Q8Row => {
                    let step = f32::from_le_bytes(part(0, 4).try_into().unwrap());
                    for (o, &q) in out.iter_mut().zip(part(4 * rows, cols)) {
                        *o = f32::from(q as i8) * step;
                    }
                }
                Self::Sf4 => {
                    let (codes, scales) = (part(0, cols / 2), part(rows * (cols / 2), cols / 16));
                    for (i, o) in out.iter_mut().enumerate() {
                        *o = e2m1(codes[i / 2] >> (4 * (i % 2))) * e4m3(scales[i / 16]);
                    }
                }
                Self::Mx8 => {
                    let (codes, scales) = (part(0, cols), part(rows * cols, cols / 32));
                    for (i, o) in out.iter_mut().enumerate() {
                        *o = e4m3(codes[i]) * power(scales[i / 32]);
                    }
                }
                _ => unreachable!("blocks were decoded above"),
            }
            if scale != 1.0 {
                out.iter_mut().for_each(|o| *o *= scale);
            }
        });
        Ok(())
    }
}

/// One block of an `S*_K` type.
fn block(bits: usize, src: &[u8], out: &mut [f32; BLOCK]) {
    let (step, codes) = (half::read(src, 0), &src[HEAD..]);
    let field = |at: usize, width: usize, i: usize| {
        usize::from(codes[at + i * width / 8] >> (i * width % 8)) & ((1 << width) - 1)
    };
    let low = if bits < 4 { 2 } else { 4 };
    for (i, o) in out.iter_mut().enumerate() {
        let level = if bits == 8 {
            f32::from(codes[i] as i8)
        } else {
            let high = if bits > low {
                field(32 * low, bits - low, i) << low
            } else {
                0
            };
            (field(0, low, i) | high) as f32 - ((1 << bits) - 1) as f32 / 2.0
        };
        *o = level * (step * f32::from(src[2 + i / 64]) / 255.0);
    }
}

/// The low four bits: a sign, two exponent bits and one of mantissa.
fn e2m1(code: u8) -> f32 {
    let v = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
    if code & 8 == 0 { v } else { -v }
}

/// A sign, four exponent bits and three of mantissa, without infinities.
fn e4m3(code: u8) -> f32 {
    let (e, m) = (u32::from(code >> 3) & 15, u32::from(code & 7));
    let v = match (e, m) {
        (15, 7) => f32::NAN,
        (0, _) => m as f32 / 512.0,
        _ => f32::from_bits((e + 120) << 23 | m << 20),
    };
    if code & 128 == 0 { v } else { -v }
}

/// An exponent alone: 2^(e - 127).
fn power(e: u8) -> f32 {
    match e {
        255 => f32::NAN,
        0 => f32::from_bits(1 << 22),
        _ => f32::from_bits(u32::from(e) << 23),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(kind: Kind, src: &[u8], cols: usize, n: usize) -> Vec<f32> {
        let mut out = vec![0.0; n];
        kind.decode(src, cols, 1.0, &mut out).unwrap();
        out
    }

    #[test]
    fn every_code_lands_on_its_level() {
        for (kind, bits) in [
            (Kind::S2, 2),
            (Kind::S3, 3),
            (Kind::S4, 4),
            (Kind::S5, 5),
            (Kind::S6, 6),
            (Kind::S8, 8),
        ] {
            let code = |r: usize, i: usize| (i * 7 + i / 13 + r) % (1 << bits);
            let mut src = Vec::new();
            for r in 0..3 {
                let mut b = vec![0u8; 32 * bits + HEAD];
                b[..2].copy_from_slice(&half::from_f32(0.5).to_le_bytes());
                b[2..6].copy_from_slice(&[255, 51, 0, 102]);
                let low = if bits == 8 {
                    8
                } else if bits < 4 {
                    2
                } else {
                    4
                };
                for i in 0..BLOCK {
                    for k in 0..bits {
                        let at = if k < low {
                            i * low + k
                        } else {
                            BLOCK * low + i * (bits - low) + k - low
                        };
                        b[HEAD + at / 8] |= ((code(r, i) >> k & 1) << (at % 8)) as u8;
                    }
                }
                src.extend(b);
            }
            for (n, v) in decode(kind, &src, BLOCK, 3 * BLOCK).into_iter().enumerate() {
                let (r, i) = (n / BLOCK, n % BLOCK);
                let level = if bits == 8 {
                    f32::from(code(r, i) as u8 as i8)
                } else {
                    code(r, i) as f32 - ((1 << bits) - 1) as f32 / 2.0
                };
                assert!(
                    (v - level * [0.5, 0.1, 0.0, 0.2][i / 64]).abs() < 1e-4,
                    "{kind:?} {n}"
                );
            }
            assert_eq!(kind.bytes(3, BLOCK), Some(src.len()));
            assert!(kind.bytes(1, 255).is_none());
            // Two rows of one and a half blocks.
            assert_eq!(decode(kind, &src, 384, 768), decode(kind, &src, BLOCK, 768));
            assert!(kind.decode(&src, 512, 1.0, &mut [0.0; 768]).is_err());
        }
    }

    #[test]
    fn small_floats() {
        assert_eq!(
            (e2m1(7), e2m1(9), e4m3(0x7e), e4m3(0xb8), e4m3(1)),
            (6.0, -0.5, 448.0, -1.0, 1.0 / 512.0)
        );
        assert!(e4m3(0x7f).is_nan() && power(255).is_nan());
        assert_eq!(
            (power(127), power(130), power(0)),
            (1.0, 8.0, 2f32.powi(-127))
        );
        // Two rows: the scales follow all the codes.
        let mut src = [0x21u8; 16].to_vec();
        src.extend([0x38, 0x40]);
        let v = decode(Kind::Sf4, &src, 16, 32);
        assert_eq!((v[0], v[1], v[16], v[31]), (0.5, 1.0, 1.0, 2.0));
        let mut src = [0x38u8; 64].to_vec();
        src.extend([126, 128]);
        let v = decode(Kind::Mx8, &src, 32, 64);
        assert_eq!((v[0], v[63]), (0.5, 2.0));
    }

    #[test]
    fn plain_rows() {
        let mut src = [2.0f32.to_le_bytes(), 0.5f32.to_le_bytes()].concat();
        src.extend([1, 255, 128, 4]);
        assert_eq!(decode(Kind::Q8Row, &src, 2, 4), [2.0, -2.0, -64.0, 2.0]);
        assert_eq!(
            decode(Kind::Bf16, &[0x80, 0x3f, 0, 0xc0], 2, 2),
            [1.0, -2.0]
        );
        assert_eq!(decode(Kind::F16, &[0, 0x3c], 1, 1), [1.0]);
        let mut out = [0.0; 2];
        Kind::F32
            .decode(
                &[1.0f32.to_le_bytes(), 3.0f32.to_le_bytes()].concat(),
                2,
                0.5,
                &mut out,
            )
            .unwrap();
        assert_eq!(out, [0.5, 1.5]);
        assert!(Kind::F32.decode(&[0; 7], 2, 1.0, &mut out).is_err());
        assert!(Kind::F32.decode(&[], 0, 1.0, &mut []).is_err());
    }
}
