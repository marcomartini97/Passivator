//! Attention rows (keys or values) in fewer bits.
//!
//! `Uniform` keeps groups of 32 values with a scale each. `Turbo` follows the idea of TurboQuant (arXiv 2504.19874): a
//! random rotation spreads a row evenly over its coordinates, which are then near a normal distribution, so that one
//! table of levels fits every row. The levels are the Lloyd-Max quantizer of that distribution, computed here. Products
//! do not change under a rotation, so queries are rotated once and the rows are read as they are.
use crate::{engine::shelf::{self, Bytes}, quant::half};
use std::{io, str::FromStr, sync::OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Format {
    #[default]
    F32,
    F16,
    Uniform(u32),
    Turbo(u32),
}
impl FromStr for Format {
    type Err = io::Error;
    fn from_str(s: &str) -> io::Result<Self> {
        Ok(match s {
            "f32" => Self::F32,
            "f16" => Self::F16,
            "q8" => Self::Uniform(8),
            "q5" => Self::Uniform(5),
            "q4" => Self::Uniform(4),
            "q2" => Self::Uniform(2),
            "turbo4" => Self::Turbo(4),
            "turbo3" => Self::Turbo(3),
            "turbo2" => Self::Turbo(2),
            _ => return Err(io::Error::other(format!("unknown K/V format {s}"))),
        })
    }
}
impl Format {
    /// Bytes of a row of `width` values.
    pub fn bytes(self, width: usize) -> usize {
        match self {
            Self::F32 => 4 * width,
            Self::F16 => 2 * width,
            Self::Uniform(b) => width / GROUP * (4 + GROUP * b as usize / 8),
            Self::Turbo(b) => 4 + width * b as usize / 8,
        }
    }
}
/// The formats of keys and values: one name for both, or two with a comma.
pub fn pair(s: &str) -> io::Result<(Format, Format)> {
    let (k, v) = s.split_once(',').unwrap_or((s, s));
    Ok((k.parse()?, v.parse()?))
}

const GROUP: usize = 32;

/// Rows of the same width.
#[derive(Clone)]
pub struct Rows {
    format: Format,
    width: usize,
    floats: Vec<f32>,
    bytes: Vec<u8>,
}

/// The best levels for a normal distribution, by alternating between cells and their means.
pub(crate) fn levels(bits: u32) -> &'static [f32] {
    static ALL: [OnceLock<Vec<f32>>; 5] = [const { OnceLock::new() }; 5];
    ALL[bits as usize].get_or_init(|| {
        let n = 1usize << bits;
        let mut l: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64 * 5.0 - 2.5).collect();
        for _ in 0..200 {
            let (mut mass, mut sum) = (vec![0.0; n], vec![0.0; n]);
            for i in -3000..3000 {
                let x = (f64::from(i) + 0.5) / 500.0;
                let cell = l.windows(2).take_while(|w| x > (w[0] + w[1]) / 2.0).count();
                let p = (-x * x / 2.0).exp();
                (mass[cell], sum[cell]) = (mass[cell] + p, sum[cell] + p * x);
            }
            l = sum.iter().zip(&mass).map(|(s, m)| s / m).collect();
        }
        l.into_iter().map(|v| v as f32).collect()
    })
}

/// Signs that depend only on the place, and the Hadamard transform. Its own transpose is `unrotate`.
fn sign(i: usize) -> f32 {
    let x = (i as u32).wrapping_add(1).wrapping_mul(0x9E37_79B9);
    if (x ^ (x >> 15)).count_ones() & 1 == 0 { 1.0 } else { -1.0 }
}
fn hadamard(x: &mut [f32]) {
    let mut half = 1;
    while half < x.len() {
        for pair in x.chunks_exact_mut(2 * half) {
            let (a, b) = pair.split_at_mut(half);
            for (a, b) in a.iter_mut().zip(b) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        half *= 2;
    }
    let scale = (x.len() as f32).sqrt().recip();
    x.iter_mut().for_each(|v| *v *= scale);
}

fn pack(codes: impl Iterator<Item = u32>, bits: u32, out: &mut Vec<u8>) {
    let (mut word, mut used) = (0u32, 0);
    for c in codes {
        word |= c << used;
        used += bits;
        while used >= 8 {
            out.push(word as u8);
            (word, used) = (word >> 8, used - 8);
        }
    }
    if used > 0 {
        out.push(word as u8);
    }
}
fn unpack(data: &[u8], bits: u32, out: &mut [f32], of: impl Fn(u32) -> f32) {
    let (mut word, mut have, mut next) = (0u32, 0, data.iter());
    for o in out {
        while have < bits {
            word |= u32::from(*next.next().expect("enough codes")) << have;
            have += 8;
        }
        *o = of(word & ((1 << bits) - 1));
        (word, have) = (word >> bits, have - bits);
    }
}

impl Rows {
    pub fn new(format: Format, width: usize) -> io::Result<Self> {
        let fits = match format {
            Format::Turbo(_) => width.is_power_of_two() && width >= 8,
            Format::Uniform(_) => width.is_multiple_of(GROUP),
            _ => width > 0,
        };
        if !fits {
            return Err(io::Error::other(format!("K/V format {format:?} does not fit rows of {width}")));
        }
        Ok(Self { format, width, floats: vec![], bytes: vec![] })
    }
    /// Bytes of a stored row.
    fn stride(&self) -> usize {
        self.format.bytes(self.width)
    }
    pub fn len(&self) -> usize {
        self.floats.len() / self.width + self.bytes.len() / self.stride()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn size(&self) -> usize {
        4 * self.floats.len() + self.bytes.len()
    }
    pub fn save(&self) -> Bytes {
        if self.format == Format::F32 { shelf::bytes(&self.floats) } else { Bytes::Ram(self.bytes.clone()) }
    }
    /// The first `rows` of what `save` gave.
    pub fn load(&mut self, b: &Bytes, rows: usize) -> io::Result<()> {
        let bytes = b.first(rows * self.stride())?;
        if self.format == Format::F32 { self.floats = shelf::floats(&bytes) } else { self.bytes = bytes }
        Ok(())
    }
    /// Forgets the first `rows`.
    pub fn skip(&mut self, rows: usize) {
        self.skip_after(0, rows);
    }
    /// Drops `rows` entries starting after the first `keep` entries (preserving attention sinks).
    pub fn skip_after(&mut self, keep: usize, rows: usize) {
        let kf = (keep * self.width).min(self.floats.len());
        let ef = ((keep + rows) * self.width).min(self.floats.len());
        self.floats.drain(kf..ef);
        let kb = (keep * self.stride()).min(self.bytes.len());
        let eb = ((keep + rows) * self.stride()).min(self.bytes.len());
        self.bytes.drain(kb..eb);
    }
    pub fn truncate(&mut self, rows: usize) {
        self.floats.truncate(rows * self.width);
        self.bytes.truncate(rows * self.stride());
    }

    /// Puts a query, or anything that meets rows of this format, in the basis of the rows.
    pub fn rotate(&self, x: &mut [f32]) {
        if let Format::Turbo(_) = self.format {
            x.iter_mut().enumerate().for_each(|(i, v)| *v *= sign(i));
            hadamard(x);
        }
    }
    /// Brings a sum of rows back from their basis.
    pub fn unrotate(&self, x: &mut [f32]) {
        if let Format::Turbo(_) = self.format {
            hadamard(x);
            x.iter_mut().enumerate().for_each(|(i, v)| *v *= sign(i));
        }
    }

    pub fn push(&mut self, rows: &[f32]) {
        assert!(rows.len().is_multiple_of(self.width));
        for row in rows.chunks_exact(self.width) {
            match self.format {
                Format::F32 => self.floats.extend_from_slice(row),
                Format::F16 => self.bytes.extend(row.iter().flat_map(|&v| half::from_f32(v).to_le_bytes())),
                Format::Uniform(bits) => {
                    // An odd number of codes, so that zero stays zero.
                    let top = ((1i32 << (bits - 1)) - 1) as f32;
                    for g in row.chunks_exact(GROUP) {
                        let step = g.iter().fold(0f32, |m, v| m.max(v.abs())) / top;
                        let inv = if step > 0.0 { step.recip() } else { 0.0 };
                        self.bytes.extend(step.to_le_bytes());
                        pack(g.iter().map(|v| ((v * inv).round() + top) as u32), bits, &mut self.bytes);
                    }
                }
                Format::Turbo(bits) => {
                    let mut x = row.to_vec();
                    self.rotate(&mut x);
                    let l = levels(bits);
                    let square: f32 = x.iter().map(|v| v * v).sum();
                    let inv = if square > 0.0 { (self.width as f32 / square).sqrt() } else { 0.0 };
                    let codes: Vec<usize> = x
                        .iter()
                        .map(|v| l.windows(2).take_while(|w| v * inv > (w[0] + w[1]) / 2.0).count())
                        .collect();
                    // The scale that keeps the product of the row with itself, so that scores are not biased.
                    let own: f32 = x.iter().zip(&codes).map(|(v, &c)| v * l[c]).sum();
                    let scale = if own > 0.0 { square / own } else { 0.0 };
                    self.bytes.extend(scale.to_le_bytes());
                    pack(codes.iter().map(|&c| c as u32), bits, &mut self.bytes);
                }
            }
        }
    }

    /// Row `i`, in `buffer` unless it is stored as it is.
    #[inline]
    pub fn row<'a>(&'a self, i: usize, buffer: &'a mut [f32]) -> &'a [f32] {
        if self.format == Format::F32 {
            return &self.floats[i * self.width..][..self.width];
        }
        let data = &self.bytes[i * self.stride()..][..self.stride()];
        let scale = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        match self.format {
            Format::F16 => half::read_all(data, buffer),
            Format::Uniform(bits) => {
                let top = ((1i32 << (bits - 1)) - 1) as f32;
                let size = 4 + GROUP * bits as usize / 8;
                for (g, o) in data.chunks_exact(size).zip(buffer.chunks_exact_mut(GROUP)) {
                    let step = scale(g);
                    if bits == 8 {
                        o.iter_mut().zip(&g[4..]).for_each(|(o, &c)| *o = (f32::from(c) - top) * step);
                    } else {
                        unpack(&g[4..], bits, o, |c| (c as f32 - top) * step);
                    }
                }
            }
            Format::Turbo(bits) => {
                let (l, s) = (levels(bits), scale(data));
                unpack(&data[4..], bits, buffer, |c| l[c as usize] * s);
            }
            Format::F32 => unreachable!(),
        }
        buffer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::ops::dot_f32;

    fn noise(n: usize, mut seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1);
                // A few large coordinates, as real keys have.
                ((seed >> 8) as f32 / 8_388_608.0 - 1.0) * if i % 61 == 0 { 6.0 } else { 1.0 }
            })
            .collect()
    }

    #[test]
    fn products_survive_each_format_as_well_as_its_bits_allow() {
        let w = 256;
        let (rows, q) = (noise(40 * w, 7), noise(w, 99));
        let exact: Vec<f32> = rows.chunks(w).map(|r| dot_f32(r, &q)).collect();
        for (name, limit) in [
            ("f32", 0.0), ("f16", 1e-3), ("q8", 0.02), ("q5", 0.12), ("q4", 0.25), ("q2", 1.2),
            ("turbo4", 0.2), ("turbo3", 0.35), ("turbo2", 0.6),
        ] {
            let mut r = Rows::new(name.parse().unwrap(), w).unwrap();
            r.push(&rows);
            assert_eq!((r.len(), r.size()), (40, 40 * r.stride()));
            let (mut buffer, mut turned) = (vec![0.0; w], q.clone());
            r.rotate(&mut turned);
            let norm = (dot_f32(&q, &q) * dot_f32(&rows[..w], &rows[..w])).sqrt();
            let off: f32 = exact.iter().enumerate().map(|(i, e)| (dot_f32(r.row(i, &mut buffer), &turned) - e).powi(2)).sum();
            let off = (off / 40.0).sqrt() / norm;
            assert!(off <= limit / (w as f32).sqrt() * 2.0, "{name}: {off}");
            let mut back = r.row(3, &mut buffer).to_vec();
            r.unrotate(&mut back);
            let miss: f32 = back.iter().zip(&rows[3 * w..]).map(|(a, b)| (a - b).powi(2)).sum();
            assert!((miss / dot_f32(&rows[3 * w..4 * w], &rows[3 * w..4 * w])).sqrt() <= limit, "{name}: {miss}");
            r.truncate(5);
            r.push(&rows[5 * w..6 * w]);
            let mut same = Rows::new(name.parse().unwrap(), w).unwrap();
            same.push(&rows[..6 * w]);
            assert!(r.floats == same.floats && r.bytes == same.bytes);
        }
    }

    #[test]
    fn names_and_shapes_are_checked() {
        assert_eq!(pair("q8").unwrap(), (Format::Uniform(8), Format::Uniform(8)));
        assert_eq!(pair("f16,turbo3").unwrap(), (Format::F16, Format::Turbo(3)));
        assert!(pair("q9").is_err() && Rows::new(Format::Turbo(4), 96).is_err());
        let mut r = Rows::new(Format::Turbo(2), 64).unwrap();
        r.push(&[0.0; 64]);
        assert_eq!(r.row(0, &mut [1.0; 64]), [0.0; 64]);
    }
}
