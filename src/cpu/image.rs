//! The operations of an image encoder on the CPU, as plainly as can be.
use super::{
    compute::Cpu,
    matrix::Matrix,
    ops::{dot_f32, silu, softmax_in_place},
};
use crate::{
    sys::parallel,
    vision::encoder::{Bend, Eyes, Heads, Plan, Source},
};
use std::io::{self, Result};

/// The error function (Abramowitz and Stegun, 7.1.26), to 1.5e-7.
pub(crate) fn erf(x: f32) -> f32 {
    let t = 1. / (1. + 0.327_591_1 * x.abs());
    let p = [1.061_405_4, -1.453_152, 1.421_413_7, -0.284_496_74, 0.254_829_6].iter().fold(0., |p, c| p * t + c);
    (1. - p * t * (-x * x).exp()).copysign(x)
}
fn bend(x: &[f32], bias: Option<&Vec<f32>>, how: Bend, scale: f32, out: &mut [f32]) {
    let n = if how == Bend::Gated { x.len() / 2 } else { x.len() };
    for (i, o) in out[..n].iter_mut().enumerate() {
        let v = x[i] + bias.map_or(0., |b| b[i]);
        *o = match how {
            Bend::None => v,
            Bend::GeluTanh => 0.5 * v * (1. + (0.797_884_6 * (v + 0.044_715 * v * v * v)).tanh()),
            Bend::Gelu => 0.5 * v * (1. + erf(v * std::f32::consts::FRAC_1_SQRT_2)),
            Bend::Gated => silu(v) * x[n + i] * scale,
        };
    }
}
fn plus(mut y: Vec<f32>, bias: Option<&Vec<f32>>, base: Option<&Vec<f32>>) -> Vec<f32> {
    if let Some(b) = bias {
        y.chunks_exact_mut(b.len()).for_each(|y| y.iter_mut().zip(b).for_each(|(y, b)| *y += b));
    }
    if let Some(b) = base {
        y.iter_mut().zip(b).for_each(|(y, b)| *y += b);
    }
    y
}

pub struct Groups(Source);

impl Eyes for Cpu {
    type Groups = Groups;
    type Sheet = Matrix;

    fn groups(&self, _: &[Vec<Plan>], source: Source) -> Result<Groups> {
        Ok(Groups(source))
    }
    fn window(&self, _: &Groups) -> usize {
        0
    }
    fn group(&self, all: &Groups, i: usize, work: &mut dyn FnMut(&[Matrix]) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
        let sheet = |raw: crate::engine::compute::Raw| {
            let data = crate::quant::blocks::floats(raw.kind, &raw.data)?.iter().flat_map(|v| v.to_le_bytes()).collect();
            Matrix::new(0, raw.dims[0] as usize, raw.dims[1] as usize, data)
        };
        work(&all.0(i)?.into_iter().map(sheet).collect::<Result<Vec<_>>>()?)
    }
    fn project(&self, m: &Matrix, x: &Vec<f32>, bias: Option<&Vec<f32>>, base: Option<&Vec<f32>>) -> Result<Vec<f32>> {
        if !x.len().is_multiple_of(m.cols()) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "matrix input has the wrong width"));
        }
        Ok(plus(m.mul(x), bias, base))
    }
    fn unit(&self, [up, down]: [&Matrix; 2], x: &Vec<f32>, bias: [Option<&Vec<f32>>; 2], how: Bend, scale: f32, base: Option<&Vec<f32>>) -> Result<Vec<f32>> {
        let (size, wide) = (up.rows(), down.cols());
        let middle = self.project(up, x, None, None)?;
        let mut bent = vec![0.; middle.len() / size * wide];
        parallel::chunks(&mut bent, wide, |i, out| bend(&middle[i * size..][..size], bias[0], how, scale, out));
        self.project(down, &bent, bias[1], base)
    }
    fn look(&self, h: Heads, qkv: &Vec<f32>, turns: &Vec<f32>) -> Result<Vec<f32>> {
        let (width, size) = (h.count * h.size, h.size);
        let patches = qkv.len() / (3 * width);
        // Queries and keys, turned.
        let mut turned = vec![0.; patches * 2 * width];
        parallel::chunks(&mut turned, 2 * width, |t, out| {
            out.copy_from_slice(&qkv[t * 3 * width..][..2 * width]);
            for v in out.chunks_exact_mut(size) {
                for (i, turn) in turns[t * size..][..size].as_chunks::<2>().0.iter().enumerate() {
                    let (a, b) = if h.near { (2 * i, 2 * i + 1) } else { (i, i + size / 2) };
                    (v[a], v[b]) = (turn[0] * v[a] - turn[1] * v[b], turn[1] * v[a] + turn[0] * v[b]);
                }
            }
        });
        let mut out = vec![0.; patches * width];
        parallel::chunks(&mut out, width, |t, out| {
            for (head, out) in out.chunks_exact_mut(size).enumerate() {
                let of = |t: usize, at: usize| &turned[t * 2 * width + at + head * size..][..size];
                let mut w: Vec<f32> = (0..patches).map(|k| dot_f32(of(t, 0), of(k, width)) / (size as f32).sqrt()).collect();
                softmax_in_place(&mut w);
                for (k, w) in w.iter().enumerate() {
                    let v = &qkv[(k * 3 + 2) * width + head * size..][..size];
                    out.iter_mut().zip(v).for_each(|(o, v)| *o += w * v);
                }
            }
        });
        Ok(out)
    }
}
