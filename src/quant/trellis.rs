//! The trellis types of agentionai's Gyro models (TQ2_T, TQK4 to TQK7, TQP5 to TQP7) and the rotation of their weights,
//! after the published specification 1.1: <https://gitlab.com/agentionai-group/agention-gyro>.
//!
//! A block of 128 weights is a half-float step and a ring of bits. A window of 15 bits moves around the ring by K bits a
//! step, and its hash names points of a codebook: two points for four weights, or one for two in the TQP types.
use super::half;
use crate::sys::parallel;
use std::{
    io::{self, Error, ErrorKind},
    sync::LazyLock,
};

pub const BLOCK: usize = 128;
const POINTS: usize = 2048;

fn invalid(why: &str) -> Error {
    Error::new(ErrorKind::InvalidData, why)
}

/// The points that all types share, from Gyro's table of little-endian half floats (Apache-2.0, see `gyro/NOTICE`).
static CODEBOOK: LazyLock<Codebook> = LazyLock::new(|| Codebook::read(TABLE));
const TABLE: &[u8; 4 * POINTS] = include_bytes!("gyro/codebook.bin");

struct Codebook(Box<[[f32; 2]]>);

impl Codebook {
    fn read(table: &[u8]) -> Self {
        Self(
            (0..POINTS)
                .map(|i| [half::read(table, 2 * i), half::read(table, 2 * i + 1)])
                .collect(),
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kind {
    /// New bits a step.
    bits: usize,
    /// Weights a step: 4, or 2 for the TQP types.
    each: usize,
}

impl Kind {
    pub fn from_gguf(id: u32) -> Option<Self> {
        let (bits, each) = match id {
            151 => (4, 4),
            150 => (5, 4),
            145 => (6, 4),
            146 => (7, 4),
            144 => (8, 4),
            147 => (5, 2),
            148 => (6, 2),
            149 => (7, 2),
            _ => return None,
        };
        Some(Self { bits, each })
    }

    fn ring(self) -> usize {
        BLOCK / self.each * self.bits / 8
    }
    pub fn block_bytes(self) -> usize {
        2 + self.ring()
    }

    /// The window of a step. It starts at the new bits, which lie in order for TQ2_T and from the end of the ring for
    /// the others.
    fn state(self, ring: &[u8], step: usize) -> u32 {
        let byte = |i: usize| u32::from(ring[i % ring.len()]);
        if self.bits == 8 {
            return ((byte(step + ring.len() - 1) << 8) | byte(step)) & 0x7fff;
        }
        let at = (BLOCK / self.each - 1 - step) * self.bits;
        let w = byte(at / 8) | (byte(at / 8 + 1) << 8) | (byte(at / 8 + 2) << 16);
        (w >> (at % 8)) & 0x7fff
    }

    /// The weights of whole blocks.
    pub fn decode(self, src: &[u8], out: &mut [f32]) -> io::Result<()> {
        self.decode_with(&CODEBOOK, src, out)
    }

    fn decode_with(self, codebook: &Codebook, src: &[u8], out: &mut [f32]) -> io::Result<()> {
        let size = self.block_bytes();
        if !out.len().is_multiple_of(BLOCK) || src.len() != out.len() / BLOCK * size {
            return Err(invalid(
                "the size of a trellis tensor does not match its shape",
            ));
        }
        parallel::chunks(out, 32 * BLOCK, |c, out| {
            for (b, out) in src[c * 32 * size..]
                .chunks_exact(size)
                .zip(out.as_chunks_mut::<BLOCK>().0)
            {
                let (step, ring) = (half::read(b, 0), &b[2..]);
                for (t, w) in out.chunks_exact_mut(self.each).enumerate() {
                    for (w, point) in w
                        .as_chunks_mut()
                        .0
                        .iter_mut()
                        .zip(points(self.state(ring, t)))
                    {
                        let [x, y] = codebook.0[point];
                        *w = [step * x, step * y];
                    }
                }
            }
        });
        Ok(())
    }
}

/// The points that a state names, the second one only for steps of four weights.
fn points(state: u32) -> [usize; 2] {
    let x = state.wrapping_mul(0x9e37_79b1);
    [(x >> 21) as usize, (x >> 10) as usize & (POINTS - 1)]
}

/// The basis that rotated weights are stored in, for one input width: signs, then a normalized Hadamard transform of
/// each run of `block` values. Rotating the input of a product instead gives the same result.
#[derive(Debug)]
pub struct Rotation {
    block: usize,
    signs: Vec<f32>,
}

impl Rotation {
    /// From `prism.hadamard.block_size` and the part of `sign_values` for this width.
    pub fn new(block: usize, signs: &[i32]) -> io::Result<Self> {
        if !block.is_power_of_two()
            || signs.is_empty()
            || !signs.len().is_multiple_of(block)
            || signs.iter().any(|s| s.abs() != 1)
        {
            return Err(invalid("the rotation of a tensor"));
        }
        Ok(Self {
            block,
            signs: signs.iter().map(|&s| s as f32).collect(),
        })
    }

    /// Rotates rows of this width, such as the input of a rotated weight.
    pub fn rotate(&self, rows: &mut [f32]) -> io::Result<()> {
        self.rows(rows, |row| {
            self.flip(row);
            self.hadamard(row);
        })
    }

    /// Brings rotated weights back to the plain basis.
    pub fn undo(&self, rows: &mut [f32]) -> io::Result<()> {
        self.rows(rows, |row| {
            self.hadamard(row);
            self.flip(row);
        })
    }

    fn rows(&self, rows: &mut [f32], f: impl Fn(&mut [f32]) + Sync) -> io::Result<()> {
        if !rows.len().is_multiple_of(self.signs.len()) {
            return Err(invalid("rows of another width than their rotation"));
        }
        parallel::chunks(rows, self.signs.len(), |_, row| f(row));
        Ok(())
    }

    fn flip(&self, row: &mut [f32]) {
        for (v, s) in row.iter_mut().zip(&self.signs) {
            *v *= s;
        }
    }

    fn hadamard(&self, row: &mut [f32]) {
        let scale = (self.block as f32).sqrt().recip();
        for v in row.chunks_exact_mut(self.block) {
            let mut h = 1;
            while h < v.len() {
                for pair in v.chunks_exact_mut(2 * h) {
                    let (a, b) = pair.split_at_mut(h);
                    for (a, b) in a.iter_mut().zip(b) {
                        (*a, *b) = (*a + *b, *a - *b);
                    }
                }
                h *= 2;
            }
            v.iter_mut().for_each(|v| *v *= scale);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A codebook whose points say their number, in halves that hold it exactly.
    fn numbers() -> Codebook {
        Codebook::read(
            &(0..POINTS)
                .flat_map(|i| [i as f32, -(i as f32)])
                .flat_map(|v| half::from_f32(v).to_le_bytes())
                .collect::<Vec<_>>(),
        )
    }
    fn decode(id: u32, step: f32, ring: impl Iterator<Item = u8>) -> Vec<f32> {
        let kind = Kind::from_gguf(id).unwrap();
        let mut b = half::from_f32(step).to_le_bytes().to_vec();
        b.extend(ring.take(kind.ring()));
        assert_eq!(b.len(), kind.block_bytes());
        let mut out = vec![0.0; 2 * BLOCK];
        kind.decode_with(&numbers(), &b.repeat(2), &mut out)
            .unwrap();
        assert_eq!(out[..BLOCK], out[BLOCK..]);
        out.truncate(BLOCK);
        out
    }

    #[test]
    fn the_points_of_the_worked_examples() {
        // Section 10 of the specification: the points of its first and last steps.
        let v = decode(151, 1.0, (0..).map(|i: u32| (i * 17 + 7) as u8));
        for (t, a, b) in [
            (0, 450., 335.),
            (1, 461., 44.),
            (2, 1786., 716.),
            (15, 641., 1222.),
            (30, 1622., 1126.),
            (31, 1079., 826.),
        ] {
            assert_eq!(v[4 * t..][..4], [a, -a, b, -b], "TQK4 step {t}");
        }
        let v = decode(144, 0.5, (0..).map(|i: u32| (i * 37 + 11) as u8));
        for (t, a, b) in [
            (0, 201., 1816.),
            (1, 101., 91.),
            (2, 1913., 1829.),
            (30, 1948., 678.),
            (31, 1713., 368.),
        ] {
            assert_eq!(
                v[4 * t..][..4],
                [a / 2., -a / 2., b / 2., -b / 2.],
                "TQ2_T step {t}"
            );
        }
        let v = decode(147, -2.0, (0..).map(|i: u32| (i * 101 + 3) as u8));
        for (t, a) in [(0, 1531.), (1, 1552.), (2, 105.), (62, 1517.), (63, 800.)] {
            assert_eq!(v[2 * t..][..2], [-2. * a, 2. * a], "TQP5 step {t}");
        }
    }

    #[test]
    fn the_codebook_is_the_published_one() {
        let hash: String = crate::sha256::sha256(TABLE)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hash,
            "ee481f151d8947ce8b08817fdf89d0a56d647b6435ceb3df0f079ea748e0e588"
        );
        // The weights that the specification prints for its TQK4 block.
        let mut block = vec![0x00, 0x3c];
        block.extend((0..16u32).map(|i| (i * 17 + 7) as u8));
        let mut v = [0.0; BLOCK];
        Kind::from_gguf(151)
            .unwrap()
            .decode(&block, &mut v)
            .unwrap();
        let ends = [
            0.986816, 0.455322, -0.211914, 0.653809, 1.384766, 2.029297, 0.327148, -1.681641,
        ];
        for (v, want) in v[..4].iter().chain(&v[BLOCK - 4..]).zip(ends) {
            assert!((v - want).abs() < 1e-6, "{v} {want}");
        }
    }

    #[test]
    fn sizes_and_damage() {
        let sizes = [
            (151, 18),
            (150, 22),
            (145, 26),
            (146, 30),
            (144, 34),
            (147, 42),
            (148, 50),
            (149, 58),
        ];
        for (id, size) in sizes {
            assert_eq!(Kind::from_gguf(id).unwrap().block_bytes(), size);
        }
        assert!(Kind::from_gguf(143).is_none());
        let k = Kind::from_gguf(145).unwrap();
        assert!(k.decode(&[0; 25], &mut [0.0; 128]).is_err());
        assert!(k.decode(&[0; 26], &mut [0.0; 127]).is_err());
    }

    #[test]
    fn rotation() {
        let r = Rotation::new(4, &[1, -1, 1, 1]).unwrap();
        let mut v = [1.0, 2.0, 3.0, 4.0];
        r.rotate(&mut v).unwrap();
        assert_eq!(v, [3.0, 1.0, -4.0, 2.0]);
        r.undo(&mut v).unwrap();
        assert_eq!(v, [1.0, 2.0, 3.0, 4.0]);
        // Rotating both sides leaves a product as it was, over several runs and rows.
        let signs: Vec<i32> = (0..256)
            .map(|i| if i * i % 7 < 3 { 1 } else { -1 })
            .collect();
        let r = Rotation::new(64, &signs).unwrap();
        let (mut a, mut b): (Vec<f32>, Vec<f32>) = (0..512)
            .map(|i| ((i as f32).sin(), (i as f32 * 0.7).cos()))
            .unzip();
        let dot = |a: &[f32], b: &[f32]| {
            a[256..]
                .iter()
                .zip(&b[256..])
                .map(|(a, b)| a * b)
                .sum::<f32>()
        };
        let want = dot(&a, &b);
        r.rotate(&mut a).unwrap();
        r.rotate(&mut b).unwrap();
        assert!((dot(&a, &b) - want).abs() < 1e-3);
        assert!(r.rotate(&mut a[1..]).is_err());
        for (block, signs) in [
            (3, vec![1; 3]),
            (4, vec![1; 6]),
            (2, vec![1, 0]),
            (2, vec![]),
        ] {
            assert!(Rotation::new(block, &signs).is_err());
        }
    }
}
