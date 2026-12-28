//! The IQ types of GGUF. Their weights come in groups from a table (`super::grids`), with a scale for each 16 or 32.
//! MXFP4 is read the same way: 4-bit floats with a power of two for each 32.
use super::{grids, half};

/// Weights in a block.
pub const BLOCK: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    TwoXxs,
    TwoXs,
    TwoS,
    ThreeXxs,
    ThreeS,
    FourXs,
    OneM,
    MxFour,
}
impl Kind {
    pub const fn from_gguf(kind: u32) -> Option<Self> {
        Some(match kind {
            16 => Self::TwoXxs,
            17 => Self::TwoXs,
            18 => Self::ThreeXxs,
            21 => Self::ThreeS,
            22 => Self::TwoS,
            23 => Self::FourXs,
            29 => Self::OneM,
            39 => Self::MxFour,
            _ => return None,
        })
    }
    pub const fn bytes(self) -> usize {
        match self {
            Self::TwoXxs => 66,
            Self::TwoXs => 74,
            Self::TwoS => 82,
            Self::ThreeXxs => 98,
            Self::ThreeS => 110,
            Self::FourXs => 136,
            Self::OneM => 56,
            // Eight of its own blocks.
            Self::MxFour => 8 * 17,
        }
    }
}

/// A block as whole numbers: weight `i` is `unit * scales[i / 16] * codes[i]`.
#[derive(Clone)]
pub struct Codes {
    pub unit: f32,
    pub scales: [i16; 16],
    pub codes: [i8; BLOCK],
}
impl Default for Codes {
    fn default() -> Self {
        Self { unit: 0.0, scales: [0; 16], codes: [0; BLOCK] }
    }
}

/// Entries of `N` codes of `bits` bits as bytes, by what each code stands for.
const fn spread<const N: usize>(from: &[u16; N], bits: u32, values: &[u8]) -> [u64; N] {
    let (mut out, mut i) = ([0; N], 0);
    let count = if bits == 2 { 8 } else { 4 };
    while i < N {
        let mut j = 0;
        while j < count {
            let code = (from[i] >> (bits * j)) & ((1 << bits) - 1);
            out[i] |= (values[code as usize] as u64) << (8 * j);
            j += 1;
        }
        i += 1;
    }
    out
}
const PAIR: [u8; 4] = [8, 25, 43, 0];
const TRIPLE: [u8; 8] = [4, 12, 20, 28, 36, 44, 52, 62];
pub(crate) static TWO_256: [u64; 256] = spread(&grids::TWO_256, 2, &PAIR);
pub(crate) static TWO_512: [u64; 512] = spread(&grids::TWO_512, 2, &PAIR);
static TWO_1024: [u64; 1024] = spread(&grids::TWO_1024, 2, &PAIR);
pub(crate) static THREE_256: [u64; 256] = spread(&grids::THREE_256, 3, &TRIPLE);
static THREE_512: [u64; 512] = spread(&grids::THREE_512, 3, &[1, 3, 5, 7, 9, 11, 13, 15]);
// An eighth is added to these or taken from them, so they are kept in eighths.
static ONE_UP: [u64; 2048] = spread(&grids::ONE_2048, 2, &[-7i8 as u8, 1, 9, 0]);
static ONE_DOWN: [u64; 2048] = spread(&grids::ONE_2048, 2, &[-9i8 as u8, -1i8 as u8, 7, 0]);

/// Twice the values of the 4-bit floats of the OCP Microscaling formats: two bits of exponent and two of fraction.
const FLOAT_FOUR: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// For each byte of signs, a byte of ones for each negative value.
static SIGNS: [u64; 256] = {
    let (mut out, mut i) = ([0; 256], 0);
    while i < 256 {
        let mut j = 0;
        while j < 8 {
            if i >> j & 1 != 0 {
                out[i] |= 0xff << (8 * j);
            }
            j += 1;
        }
        i += 1;
    }
    out
};
/// Four times seven signs as bytes, each with an eighth sign that makes the number of negative ones even.
#[inline]
fn even(sevens: u32) -> u32 {
    let x = sevens & 127 | (sevens & 127 << 7) << 1 | (sevens & 127 << 14) << 2 | (sevens & 127 << 21) << 3;
    let odd = x ^ x >> 4 & 0x0f0f_0f0f;
    let odd = odd ^ odd >> 2;
    let odd = odd ^ odd >> 1;
    x | (odd & 0x0101_0101) << 7
}
/// Negates the bytes of `x` where `signs` has ones. The values are never zero, so no byte carries into the next.
#[inline]
fn signed(x: u64, signs: usize) -> [i8; 8] {
    let m = SIGNS[signs];
    ((x ^ m) + (m & 0x0101_0101_0101_0101)).to_le_bytes().map(u8::cast_signed)
}
#[inline]
fn word(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}
/// Two scales of four bits a byte.
#[inline]
fn nibble(b: &[u8], i: usize) -> i16 {
    i16::from(b[i / 2] >> (4 * (i % 2)) & 15)
}

/// 32 weights of a type whose table has sizes and that keeps the signs apart.
pub(crate) struct Group {
    /// Eight sizes in each.
    pub sizes: [u64; 4],
    /// A byte for each eight weights.
    pub signs: u32,
    /// Of each 16 weights.
    pub scales: [i16; 2],
}
impl Group {
    #[inline]
    pub fn negative(&self, i: usize) -> usize {
        self.signs.to_le_bytes()[i].into()
    }
}
/// What the sizes and scales of the groups are multiplied by. None for the other types.
#[inline]
pub(crate) fn unit(kind: Kind, b: &[u8]) -> Option<f32> {
    Some(match kind {
        Kind::TwoXxs | Kind::TwoXs | Kind::TwoS => half::read(b, 0) / 8.0,
        Kind::ThreeXxs => half::read(b, 0) / 4.0,
        Kind::ThreeS => half::read(b, 0),
        _ => return None,
    })
}
/// Group `i` of the eight in a block of a type with a `unit`.
#[inline(always)]
pub(crate) fn group(kind: Kind, b: &[u8], i: usize) -> Group {
    let b = &b[..kind.bytes()];
    let from = |f: &dyn Fn(usize) -> u64| [f(0), f(1), f(2), f(3)];
    let odd = |s: i16| 2 * s + 1;
    // Two scales, four entries of two bytes or eight of one.
    let pair = |at: usize| [odd((b[at + i] & 15).into()), odd((b[at + i] >> 4).into())];
    let (two, eight) = (&b[2 + 8 * i..][..8], word(b, 2 + 4 * i));
    match kind {
        Kind::TwoXxs => {
            let signs = word(two, 4);
            Group { sizes: from(&|j| TWO_256[usize::from(two[j])]), signs: even(signs), scales: [odd((signs >> 28) as i16); 2] }
        }
        Kind::TwoXs => {
            let v = u64::from_le_bytes([two[0], two[1], two[2], two[3], two[4], two[5], two[6], two[7]]);
            let sevens = v >> 9 & 127 | (v >> 25 & 127) << 7 | (v >> 41 & 127) << 14 | v >> 57 << 21;
            Group { sizes: from(&|j| TWO_512[(v >> (16 * j) & 511) as usize]), signs: even(sevens as u32), scales: pair(66) }
        }
        Kind::TwoS => {
            let high = usize::from(b[66 + i]);
            let sizes = from(&|j| TWO_1024[(eight >> (8 * j) & 255) as usize | (high >> (2 * j) & 3) << 8]);
            Group { sizes, signs: word(b, 34 + 4 * i), scales: pair(74) }
        }
        Kind::ThreeXxs => {
            let signs = word(b, 66 + 4 * i);
            let of = |j: usize| THREE_256[usize::from(two[j])];
            Group { sizes: from(&|j| of(2 * j) | of(2 * j + 1) << 32), signs: even(signs), scales: [odd((signs >> 28) as i16); 2] }
        }
        Kind::ThreeS => {
            let high = usize::from(b[66 + i]);
            let of = |j: usize| THREE_512[usize::from(two[j]) | (high >> j & 1) << 8];
            Group { sizes: from(&|j| of(2 * j) | of(2 * j + 1) << 32), signs: word(b, 74 + 4 * i), scales: [odd(nibble(&b[106..], i)); 2] }
        }
        Kind::FourXs | Kind::OneM | Kind::MxFour => unreachable!("types without a `unit`"),
    }
}

/// Eight weights of IQ1_M in eighths, by a byte and the three bits above it. The fourth says which way they are shifted.
#[inline(always)]
pub(crate) fn one_m(low: u8, high: u8) -> u64 {
    let table = if high & 8 == 0 { &ONE_UP } else { &ONE_DOWN };
    table[usize::from(low) | usize::from(high & 7) << 8]
}

/// Reads one block. `b` has `kind.bytes()` bytes.
#[inline]
pub fn read(kind: Kind, b: &[u8], out: &mut Codes) {
    let b = &b[..kind.bytes()];
    let Codes { unit: one, scales, codes } = out;
    if let Some(u) = unit(kind, b) {
        *one = u;
        for (i, (o, s)) in codes.as_chunks_mut::<32>().0.iter_mut().zip(scales.as_chunks_mut::<2>().0).enumerate() {
            let g = group(kind, b, i);
            *s = g.scales;
            for (j, o) in o.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                *o = signed(g.sizes[j], g.negative(j));
            }
        }
        return;
    }
    let unit = one;
    let eights = codes.as_chunks_mut::<8>().0.iter_mut().enumerate();
    match kind {
        Kind::OneM => {
            let of = |i: usize| u16::from_le_bytes([b[48 + 2 * i], b[49 + 2 * i]]);
            // The scale of the block is in the top bits of the others.
            let bits: [u8; 2] = (0..4).fold(0, |s, i| s | (of(i) >> 12) << (4 * i)).to_le_bytes();
            *unit = half::read(&bits, 0) / 8.0;
            eights.for_each(|(i, o)| {
                scales[i / 2] = (of(i / 8) >> (3 * (i / 2 % 4)) & 7) as i16 * 2 + 1;
                *o = one_m(b[i], b[32 + i / 2] >> (4 * (i % 2))).to_le_bytes().map(u8::cast_signed);
            });
        }
        Kind::MxFour => {
            // A scale byte, then the low halves of 16 bytes and the high ones. The scales are kept beside the largest:
            // up to 2^12, with which a block's sum still fits 32 bits. What is smaller than a 4096th of it is dropped.
            let parts = b.as_chunks::<17>().0;
            let top = parts.iter().map(|p| p[0]).max().unwrap_or(0);
            *unit = (2f64.powi(i32::from(top) - 127 - 12) / 2.0) as f32;
            for ((i, o), p) in codes.as_chunks_mut::<32>().0.iter_mut().enumerate().zip(parts) {
                scales[2 * i..2 * i + 2].fill(4096i16.checked_shr(u32::from(top - p[0])).unwrap_or(0));
                let (low, up) = o.split_at_mut(16);
                for ((c, l), u) in p[1..].iter().zip(low).zip(up) {
                    (*l, *u) = (FLOAT_FOUR[usize::from(c & 15)], FLOAT_FOUR[usize::from(c >> 4)]);
                }
            }
        }
        Kind::FourXs => {
            *unit = half::read(b, 0);
            let high = u16::from_le_bytes([b[2], b[3]]);
            for (i, o) in codes.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                let scale = nibble(&b[4..], i) | (high >> (2 * i) & 3) as i16 * 16;
                scales[2 * i..2 * i + 2].fill(scale - 32);
                let (low, up) = o.split_at_mut(16);
                for ((c, l), u) in b[8 + 16 * i..][..16].iter().zip(low).zip(up) {
                    (*l, *u) = (grids::FOUR[usize::from(c & 15)], grids::FOUR[usize::from(c >> 4)]);
                }
            }
        }
        _ => unreachable!("types with a `unit`"),
    }
}

/// The weights of whole blocks.
pub fn floats(kind: Kind, data: &[u8]) -> Vec<f32> {
    let (mut out, mut c) = (Vec::with_capacity(data.len() / kind.bytes() * BLOCK), Codes::default());
    for b in data.chunks_exact(kind.bytes()) {
        read(kind, b, &mut c);
        out.extend(c.codes.iter().enumerate().map(|(i, &v)| c.unit * f32::from(c.scales[i / 16]) * f32::from(v)));
    }
    out
}

/// Gives a block of random bytes scales that are numbers of ordinary size.
#[cfg(test)]
pub(crate) fn ordinary(kind: Kind, b: &mut [u8]) {
    match kind {
        Kind::OneM => b[55] = b[55] & 0x0f | 0x20,
        Kind::MxFour => b.iter_mut().step_by(17).for_each(|s| *s = 118 + *s % 8),
        _ => b[1] = 0x2c,
    }
}

/// IQ1_S, which shares its table with IQ1_M: a byte for eight weights, and for each 32 a word with three more bits for each
/// byte, a scale and which way the levels are shifted.
pub(crate) fn one_s(b: &[u8; 50], out: &mut [f32; BLOCK]) {
    let unit = half::read(b, 0);
    for (g, out) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let word = usize::from(u16::from_le_bytes([b[34 + 2 * g], b[35 + 2 * g]]));
        let (d, shift) = (unit * (2 * (word >> 12 & 7) + 1) as f32, if word >> 15 == 0 { 0.125 } else { -0.125 });
        for (i, o) in out.iter_mut().enumerate() {
            let entry = grids::ONE_2048[usize::from(b[2 + 4 * g + i / 8]) | (word >> (3 * (i / 8)) & 7) << 8];
            *o = d * (f32::from(entry >> (2 * (i % 8)) & 3) - 1. + shift);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The weights by the published description of each type, one at a time and in f32.
    fn plain(kind: Kind, b: &[u8], i: usize) -> f32 {
        let bit = |at: usize, n: usize| (0..n).fold(0usize, |v, j| v | usize::from(b[(at + j) / 8] >> ((at + j) % 8) & 1) << j);
        let half = |bits: usize| half::read(&(bits as u16).to_le_bytes(), 0);
        let (e, j) = (i / 8, i % 8);
        let two = |t: &[u16], k: usize| [8.0, 25.0, 43.0][usize::from(t[k] >> (2 * j) & 3)];
        let code = |t: &[u16], k: usize| usize::from(t[k] >> (3 * (i % 4)) & 7);
        let sign = |on: usize| if on == 0 { 1.0 } else { -1.0 };
        // Where only seven signs are stored, there is an even number of negative values.
        let seven = |at: usize| sign(if j < 7 { bit(at + j, 1) } else { bit(at, 7).count_ones() as usize % 2 });
        let d = half(bit(0, 16));
        match kind {
            Kind::TwoXxs => {
                let g = 16 + i / 32 * 64;
                d * (0.5 + bit(g + 60, 4) as f32) * 0.25 * two(&grids::TWO_256, bit(g + e % 4 * 8, 8)) * seven(g + 32 + e % 4 * 7)
            }
            Kind::TwoXs => {
                let s = bit(16 + 512 + i / 16 * 4, 4) as f32;
                d * (0.5 + s) * 0.25 * two(&grids::TWO_512, bit(16 + e * 16, 9)) * seven(16 + e * 16 + 9)
            }
            Kind::TwoS => {
                let k = bit(16 + e * 8, 8) | bit(16 + 512 + e * 2, 2) << 8;
                let s = bit(16 + 512 + 64 + i / 16 * 4, 4) as f32;
                d * (0.5 + s) * 0.25 * two(&grids::TWO_1024, k) * sign(bit(16 + 256 + i, 1))
            }
            Kind::ThreeXxs => {
                let g = 16 + 512 + i / 32 * 32;
                d * (0.5 + bit(g + 28, 4) as f32) * 0.5 * [4., 12., 20., 28., 36., 44., 52., 62.][code(&grids::THREE_256, bit(16 + i / 4 * 8, 8))] * seven(g + e % 4 * 7)
            }
            Kind::ThreeS => {
                let k = bit(16 + i / 4 * 8, 8) | bit(16 + 512 + i / 4, 1) << 8;
                let s = bit(16 + 512 + 64 + 256 + i / 32 * 4, 4) as f32;
                d * (1.0 + 2.0 * s) * (2 * code(&grids::THREE_512, k) + 1) as f32 * sign(bit(16 + 512 + 64 + i, 1))
            }
            Kind::FourXs => {
                let s = bit(32 + i / 32 * 4, 4) | bit(16 + i / 32 * 2, 2) << 4;
                let c = bit(64 + i / 32 * 128 + i % 16 * 8 + i % 32 / 16 * 4, 4);
                d * (s as f32 - 32.0) * f32::from(grids::FOUR[c])
            }
            Kind::MxFour => {
                let (at, j) = (i / 32 * 136, i % 32);
                let c = bit(at + 8 + j % 16 * 8 + j / 16 * 4, 4);
                let v = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][c & 7];
                sign(c >> 3) * v * 2f32.powi(bit(at, 8) as i32 - 127)
            }
            Kind::OneM => {
                let word = |w: usize| 384 + 16 * w;
                let d = half((0..4).fold(0, |v, w| v | bit(word(w) + 12, 4) << (4 * w)));
                let s = bit(word(i / 64) + i % 64 / 16 * 3, 3) as f32;
                let k = bit(e * 8, 8) | bit(256 + e * 4, 3) << 8;
                let shift = if bit(256 + e * 4 + 3, 1) == 0 { 0.125 } else { -0.125 };
                d * (2.0 * s + 1.0) * (f32::from(grids::ONE_2048[k] >> (2 * j) & 3) - 1.0 + shift)
            }
        }
    }

    #[test]
    fn blocks_have_the_bits_of_their_fields() {
        // The scale of the block, then for each group: index, signs and small scales.
        let sizes = [(16, 16 + 8 * (32 + 28 + 4)), (17, 16 + 32 * 16 + 16 * 4), (18, 16 + 64 * 8 + 8 * (28 + 4)),
            (21, 16 + 64 * 9 + 256 + 8 * 4), (22, 16 + 32 * 10 + 256 + 16 * 4), (23, 16 + 8 * 6 + 256 * 4), (29, 32 * 12 + 4 * 16), (39, 8 * (8 + 32 * 4))];
        for (kind, bits) in sizes {
            assert_eq!(8 * Kind::from_gguf(kind).unwrap().bytes(), bits, "{kind}");
            assert_eq!(crate::quant::blocks::bytes(kind, &[256, 3]).unwrap(), 3 * bits as u64 / 8, "{kind}");
        }
    }

    #[test]
    fn blocks_read_as_their_types_say() {
        let mut seed = 5u32;
        for kind in [16, 17, 18, 21, 22, 23, 29, 39].map(|k| Kind::from_gguf(k).unwrap()) {
            let mut data: Vec<u8> = (0..6 * kind.bytes())
                .map(|_| {
                    seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1);
                    (seed >> 24) as u8
                })
                .collect();
            for b in data.chunks_exact_mut(kind.bytes()) {
                // A scale that is a number.
                ordinary(kind, b);
            }
            let got = floats(kind, &data);
            for (i, v) in got.iter().enumerate() {
                let want = plain(kind, &data[i / BLOCK * kind.bytes()..][..kind.bytes()], i % BLOCK);
                assert!((v - want).abs() <= want.abs() * 1e-6, "{kind:?} {i}: {v} {want}");
            }
        }
    }

    #[test]
    fn products_match_the_weights() {
        use crate::cpu::{matrix::Matrix, quant::quantize_q8_k_vec};
        let (cols, rows) = (512, 37);
        let mut seed = 9u32;
        let mut next = || {
            seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1);
            seed >> 24
        };
        for id in [16, 17, 18, 21, 22, 23, 29, 39] {
            let kind = Kind::from_gguf(id).unwrap();
            let mut data: Vec<u8> = (0..rows * cols / BLOCK * kind.bytes()).map(|_| next() as u8).collect();
            for b in data.chunks_exact_mut(kind.bytes()) {
                ordinary(kind, b);
            }
            let w = floats(kind, &data);
            let x: Vec<f32> = (0..3 * cols).map(|_| next() as f32 / 128.0 - 1.0).collect();
            // Most products read the vector in 8 bits, so compare with that.
            let coded = crate::cpu::quant::WeightKind::Grid(kind).coded();
            let rounded: Vec<f32> = quantize_q8_k_vec(&x).iter().flat_map(|b| b.qs.map(|q| b.d * f32::from(q))).collect();
            let rounded = if coded { rounded } else { x.clone() };
            let y = Matrix::new(id, cols, rows, data).unwrap().mul(&x);
            for (i, y) in y.iter().enumerate() {
                let (w, x) = (&w[i % rows * cols..][..cols], &rounded[i / rows * cols..][..cols]);
                let (want, size) = w.iter().zip(x).fold((0.0, 0.0), |(a, b), (w, x)| (a + w * x, b + (w * x).abs()));
                assert!((y - want).abs() <= 1e-4 * size, "{kind:?} {i}: {y} {want}");
            }
        }
    }
}
