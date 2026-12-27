//! GGUF blocks with two-bit planes or nonlinear four-bit codes.
use super::quant::read_f16;
use crate::quant::blocks;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    Q2K,
    Q3K,
    /// Another type of `quant::blocks`.
    Other(u32),
}

impl Encoding {
    pub const fn of(kind: u32) -> Option<Self> {
        Some(match kind {
            10 => Self::Q2K,
            11 => Self::Q3K,
            2 | 3 | 6 | 7 | 19 | 20 | 34 | 35 | 40..=43 | 143 | crate::basalt::MXFP8 | blocks::AFFINE..=blocks::NL4 => Self::Other(kind),
            _ => return None,
        })
    }
    /// Bytes of a block and its weights.
    pub const fn layout(self) -> (usize, usize) {
        match self {
            Self::Q2K => (84, 256),
            Self::Q3K => (110, 256),
            Self::Other(k) => match blocks::layout(k) {
                Some((weights, bytes)) => (bytes, weights),
                None => panic!("only types with blocks are made"),
            },
        }
    }

    fn decode(self, b: &[u8], out: &mut [f32]) {
        if let Self::Other(k) = self {
            return blocks::decode(k, b, out);
        }
        // Each 32-byte plane contains four consecutive runs of 32 codes.
        for (g, dst) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let lane = (g % 2) * 16;
            let start = (g / 8) * 32 + lane;
            let shift = (g / 2 % 4) * 2;
            if self == Self::Q2K {
                let d = read_f16(b, 80) * (b[g] & 15) as f32;
                let min = read_f16(b, 82) * (b[g] >> 4) as f32;
                for (v, &q) in dst.iter_mut().zip(&b[16 + start..]) {
                    *v = d * ((q >> shift) & 3) as f32 - min;
                }
            } else {
                let lo = (b[96 + g % 8] >> (4 * (g / 8))) & 15;
                let hi = (b[104 + g % 4] >> (2 * (g / 4))) & 3;
                let d = read_f16(b, 108) * ((lo | hi << 4) as f32 - 32.);
                for (i, v) in dst.iter_mut().enumerate() {
                    let code = (b[32 + start + i] >> shift) & 3;
                    let negative = b[lane + i] & (1 << (g / 2)) == 0;
                    *v = d * (code as f32 - if negative { 4. } else { 0. });
                }
            }
        }
    }

    pub(crate) fn expand(self, data: &[u8]) -> std::io::Result<Vec<f32>> {
        let (bytes, width) = self.layout();
        if !data.len().is_multiple_of(bytes) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "partial quantized block",
            ));
        }
        let mut out = vec![0.; data.len() / bytes * width];
        for (b, dst) in data.chunks_exact(bytes).zip(out.chunks_exact_mut(width)) {
            self.decode(b, dst);
        }
        Ok(out)
    }

    pub(super) fn dot(self, data: &[u8], x: &[f32]) -> f32 {
        let (bytes, width) = self.layout();
        let mut scratch = [0.; 256];
        let w = &mut scratch[..width];
        data.chunks_exact(bytes)
            .zip(x.chunks_exact(width))
            .map(|(b, x)| {
                self.decode(b, w);
                super::ops::dot_f32(w, x)
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use crate::{cpu::matrix::Matrix, quant::blocks::floats};

    #[test]
    fn planes_scales_and_sign_bits() {
        let mut two = [0u8; 84];
        two[80..].copy_from_slice(&[0, 60, 0, 56]); // 1, 0.5
        two[16..48].fill(0b11_10_01_00);
        two[48..80].fill(0b00_01_10_11);
        for i in 0..16 {
            two[i] = 0x20 + i as u8
        }
        let mut three = [0u8; 110];
        three[108..].copy_from_slice(&[0, 60]);
        three[32..96].copy_from_slice(&two[16..80]);
        three[..32].fill(0b1010_0101);
        three[96..104].copy_from_slice(&[0x80, 0x91, 0xa2, 0xb3, 0xc4, 0xd5, 0xe6, 0xf7]);
        three[104..108].fill(0b11_10_01_00);
        let x = floats(10, &two).unwrap();
        let y = floats(11, &three).unwrap();
        for (g, q) in [0, 1, 2, 3, 3, 2, 1, 0].into_iter().enumerate() {
            for j in g * 32..g * 32 + 32 {
                let s = (j / 16) as i32;
                assert_eq!(x[j], (q * s - 1) as f32);
                let signed = if [0, 2, 5, 7].contains(&g) { q } else { q - 4 };
                assert_eq!(y[j], (signed * (s + 16 * (s / 4) - 32)) as f32);
            }
        }
    }

    #[test]
    fn nonlinear_halves_and_repeated_products() {
        let mut b = [0u8; 18];
        b[1] = 60;
        b[2..].fill(0xf0);
        let v = floats(20, &b).unwrap();
        assert_eq!(v[..16], [-127.; 16]);
        assert_eq!(v[16..], [113.; 16]);
        for (kind, n) in [(10, 84), (11, 110), (20, 18)] {
            let mut raw = vec![0u8; n];
            for (j, a) in raw.iter_mut().enumerate() {
                *a = (j * 19 + 37) as u8
            }
            let offsets: &[usize] = match kind {
                10 => &[80, 82],
                11 => &[108],
                _ => &[0],
            };
            for &i in offsets {
                raw[i..i + 2].copy_from_slice(&[0, 60]);
            }
            assert!(floats(kind, &raw[1..]).is_err());
            let data = raw.repeat(if kind == 20 { 16 } else { 2 });
            let w = floats(kind, &data).unwrap();
            let m = Matrix::new(kind, 256, 2, data).unwrap();
            let input: Vec<_> = (0..512).map(|i| (i % 7) as f32 - 3.).collect();
            let mut expected = vec![];
            for x in input.chunks_exact(256) {
                for row in w.chunks_exact(256) {
                    expected.push(row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>());
                }
            }
            assert_eq!(m.mul(&input), expected);
            assert_eq!(m.mul(&input), expected);
        }
    }
}
