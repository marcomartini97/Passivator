//! Whole numbers with a scale and an offset for each group of them, as the smallest type of `blocks` that keeps their values.
//! Scales that go into half floats are rounded to eleven bits, as they are in every GGUF file.
use super::{
    blocks::{AFFINE, FP4, NF4},
    half,
};
use crate::{engine::compute::Raw, sys::parallel};
use std::io::{Error, ErrorKind, Result};

/// Weight = `step * code + zero`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Group {
    pub step: f32,
    pub zero: f32,
}
impl Group {
    /// The group of values that are `steps + 1` levels at the most, evenly apart.
    pub(super) fn of_levels(v: &[f32], steps: u32) -> Self {
        let (low, high) = v.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        // Between two levels lies one step or two. The smallest distance says which.
        let least = v.iter().filter(|&&x| x > low).fold(f32::MAX, |a, &x| a.min(x - low));
        let step = if high == low { 0. } else { least.max((high - low) / steps as f32) };
        Self { step: if high == low { 0. } else if (high - low) / step > 1.5 { (high - low) / steps as f32 } else { step }, zero: low }
    }
    /// The code that stands for nothing.
    fn middle(self) -> f32 {
        if self.step == 0. { 0. } else { -self.zero / self.step }
    }
    pub(super) fn code(self, v: f32) -> i32 {
        if self.step == 0. { 0 } else { ((v - self.zero) / self.step).round() as i32 }
    }
}

/// 32 codes from 0 on as a block of type 2, 3, 6 or 7. Those of 2 and 6 have their zero in the middle.
pub(super) fn block(kind: u32, g: Group, codes: &[i32; 32], out: &mut Vec<u8>) {
    out.extend(half::from_f32(g.step).to_le_bytes());
    if matches!(kind, 3 | 7) {
        out.extend(half::from_f32(g.zero).to_le_bytes());
    }
    if matches!(kind, 6 | 7) {
        out.extend(codes.iter().enumerate().fold(0u32, |a, (i, &c)| a | (c as u32 >> 4 & 1) << i).to_le_bytes());
    }
    out.extend((0..16).map(|i| (codes[i] & 15 | (codes[i + 16] & 15) << 4) as u8));
}

/// A matrix of codes.
pub struct Codes<'a> {
    pub cols: usize,
    pub rows: usize,
    /// The least and the greatest that a code can be.
    pub range: (i32, i32),
    /// This many neighbours in a row have the same scale and offset.
    pub run: usize,
    /// Writes the codes of a row.
    pub row: &'a (dyn Fn(usize, &mut [i32]) + Sync),
    /// The group of the weights of a row from a column on.
    pub group: &'a (dyn Fn(usize, usize) -> Group + Sync),
}

/// Rows, each made on its own, one after the other.
pub(super) fn rows(count: usize, size: usize, row: impl Fn(usize, &mut Vec<u8>) + Sync) -> Vec<u8> {
    let mut out = vec![0; count * size];
    parallel::chunks(&mut out, size.max(1), |i, to| {
        let mut v = Vec::with_capacity(size);
        row(i, &mut v);
        to.copy_from_slice(&v);
    });
    out
}
/// Weights that no smaller type can hold.
pub(super) fn halves(cols: usize, count: usize, row: impl Fn(usize, &mut [f32]) + Sync) -> Raw {
    let data = rows(count, 2 * cols, |i, out| {
        let mut v = vec![0.; cols];
        row(i, &mut v);
        out.extend(v.iter().flat_map(|&v| half::from_f32(v).to_le_bytes()));
    });
    Raw { kind: 1, dims: vec![cols as u64, count as u64], data }
}

impl Codes<'_> {
    pub fn pack(&self) -> Result<Raw> {
        let (cols, count, (low, high)) = (self.cols, self.rows, self.range);
        if cols == 0 || count == 0 || self.run == 0 || low >= high {
            return Err(Error::new(ErrorKind::InvalidData, "an empty matrix of codes"));
        }
        // Blocks of 32 within which a scale changes have no type.
        if !cols.is_multiple_of(32) || self.run < cols && !self.run.is_multiple_of(32) {
            return Ok(halves(cols, count, |i, out| {
                let mut codes = vec![0; cols];
                (self.row)(i, &mut codes);
                for (j, (o, c)) in out.chunks_mut(self.run).zip(codes.chunks(self.run)).enumerate() {
                    let g = (self.group)(i, j * self.run);
                    o.iter_mut().zip(c).for_each(|(o, &c)| *o = g.step * c as f32 + g.zero);
                }
            }));
        }
        // What the groups have in common decides on the type.
        let of = |i: usize| {
            // Whether the values are from -a to b - 1 steps, for the types without an offset.
            let (mut fits, mut within) = (true, [true; 4]);
            for at in (0..cols).step_by(self.run) {
                let g = (self.group)(i, at);
                let (d, m) = (g.step.abs(), g.zero.abs().max((g.step * low as f32 + g.zero).abs()));
                // Ordinary half floats have eleven bits.
                fits &= (d == 0. || d >= 2f32.powi(-14)) && d < 65504. && m < 65504.;
                let z = g.middle();
                let whole = z == z.round() && (g.step != 0. || g.zero == 0.);
                for (w, (a, b)) in within.iter_mut().zip([(1., 3.), (8., 8.), (16., 16.), (128., 128.)]) {
                    *w &= whole && low as f32 - z >= -a && (high as f32 - z) < b;
                }
            }
            (fits, within)
        };
        let all = parallel::map(count, of).into_iter().fold((true, [true; 4]), |a, b| (a.0 & b.0, std::array::from_fn(|i| a.1[i] & b.1[i])));
        let (fits, [two, four, five, eight]) = all;
        let pairs = cols.is_multiple_of(64) && (self.run >= cols || self.run.is_multiple_of(64));
        let kind = match (high - low, fits) {
            (0..4, true) if two && pairs => 42,
            (0..16, true) => if four { 2 } else { 3 },
            (16..32, true) => if five { 6 } else { 7 },
            (32..256, true) if eight => 8,
            (0..256, _) => AFFINE,
            _ => return Err(Error::new(ErrorKind::InvalidData, "codes of more than eight bits")),
        };
        let dims = vec![cols as u64, count as u64];
        let size = super::blocks::bytes(kind, &dims[..1])? as usize;
        let data = rows(count, size, |i, out| {
            let mut codes = vec![0; cols];
            (self.row)(i, &mut codes);
            if kind == 42 {
                for (j, c) in codes.chunks_exact(64).enumerate() {
                    let g = (self.group)(i, 64 * j / self.run * self.run);
                    out.extend(half::from_f32(g.step).to_le_bytes());
                    let z = g.middle() as i32 - 1;
                    out.extend(c.chunks_exact(4).map(|c| c.iter().enumerate().fold(0, |a, (i, &c)| a | ((c - z) as u8) << (2 * i))));
                }
                return;
            }
            for (j, c) in codes.as_chunks::<32>().0.iter().enumerate() {
                let g = (self.group)(i, 32 * j / self.run * self.run);
                match kind {
                    8 => {
                        let z = g.middle() as i32;
                        out.extend(half::from_f32(g.step).to_le_bytes());
                        out.extend(c.map(|c| (c - z) as i8 as u8));
                    }
                    AFFINE => {
                        // Bytes with a sign, whatever the codes are.
                        let shift = if low < 0 && high < 128 { 0 } else { low + 128 };
                        out.extend(g.step.to_le_bytes());
                        out.extend((g.step * shift as f32 + g.zero).to_le_bytes());
                        out.extend(c.map(|c| (c - shift) as i8 as u8));
                    }
                    2 | 6 => {
                        let z = g.middle() as i32 - if kind == 2 { 8 } else { 16 };
                        block(kind, g, &c.map(|c| c - z), out);
                    }
                    _ => block(kind, Group { step: g.step, zero: g.step * low as f32 + g.zero }, &c.map(|c| c - low), out),
                }
            }
        });
        Ok(Raw { kind, dims, data })
    }
}

/// Codes of four bits that stand for the values of a table, with a scale for each `run` of them.
pub struct Table<'a> {
    pub cols: usize,
    pub rows: usize,
    pub values: [f32; 16],
    pub run: usize,
    /// Writes the codes of a row.
    pub row: &'a (dyn Fn(usize, &mut [u8]) + Sync),
    /// The scale of the weights of a row from a column on.
    pub scale: &'a (dyn Fn(usize, usize) -> f32 + Sync),
}
impl Table<'_> {
    pub fn pack(&self) -> Result<Raw> {
        let (cols, count) = (self.cols, self.rows);
        if cols == 0 || count == 0 || self.run == 0 {
            return Err(Error::new(ErrorKind::InvalidData, "an empty matrix of codes"));
        }
        let near = |t: &[f32; 16], by: f32| t.iter().zip(&self.values).all(|(a, b)| (a * by - b).abs() < 1e-6);
        let known = [(NF4, &super::grids::NORMAL, 1.), (FP4, &super::blocks::FP4_VALUES, 0.5), (FP4, &super::blocks::FP4_VALUES, 1.)];
        let known = known.iter().find(|k| near(k.1, k.2)).filter(|_| cols.is_multiple_of(32) && (self.run >= cols || self.run.is_multiple_of(16)));
        let fits = |by: f32| {
            let one = |i: usize| (0..cols).step_by(self.run).all(|at| {
                let d = ((self.scale)(i, at) * by).abs();
                d == 0. || (2f32.powi(-14)..65504.).contains(&d)
            });
            parallel::map(count, one).into_iter().all(|f| f)
        };
        let Some(&(kind, _, by)) = known.filter(|k| fits(k.2)) else {
            return Ok(halves(cols, count, |i, out| {
                let mut codes = vec![0; cols];
                (self.row)(i, &mut codes);
                for (j, (o, c)) in out.chunks_mut(self.run).zip(codes.chunks(self.run)).enumerate() {
                    let d = (self.scale)(i, j * self.run);
                    o.iter_mut().zip(c).for_each(|(o, &c)| *o = d * self.values[usize::from(c & 15)]);
                }
            }));
        };
        let data = rows(count, cols / 32 * 20, |i, out| {
            let mut codes = vec![0; cols];
            (self.row)(i, &mut codes);
            for (j, c) in codes.chunks_exact(32).enumerate() {
                for at in [32 * j, 32 * j + 16] {
                    out.extend(half::from_f32((self.scale)(i, at / self.run * self.run) * by).to_le_bytes());
                }
                out.extend(c.chunks_exact(2).map(|c| c[0] & 15 | c[1] << 4));
            }
        });
        Ok(Raw { kind, dims: vec![cols as u64, count as u64], data })
    }
}
