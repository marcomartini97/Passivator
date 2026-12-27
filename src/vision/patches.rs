//! Row-major image patches and convolutional merging for streamed vision towers.
use super::{
    Image, bad,
    encoder::{Eyes, Heads},
    resize::{Cubic, cubic},
};
use crate::{cpu::image::erf, engine::streamed::Weights};
use std::io::Result;

pub(crate) fn resize(img: &Image, factor: usize, low: usize, high: usize) -> Result<Image> {
    let (w, h) = (img.width, img.height);
    if w.min(h) == 0
        || w.max(h) > 200usize.saturating_mul(w.min(h))
        || w.checked_mul(h).and_then(|n| n.checked_mul(3)) != Some(img.rgb.len())
        || img.rgb.len() > 3 * super::MOST
    {
        return Err(bad("invalid image dimensions"));
    }
    let snap = |n: usize| (n as f64 / factor as f64).round_ties_even() as usize * factor;
    let area = snap(w) * snap(h);
    let size = |n| {
        if area > high || area < low {
            let scale = ((if area > high { high } else { low }) as f64 / (w * h) as f64).sqrt();
            let v = n as f64 * scale / factor as f64;
            ((if area > high { v.floor() } else { v.ceil() }) as usize).max(1) * factor
        } else {
            snap(n)
        }
    };
    let (width, height) = (size(w), size(h));
    let how = Cubic { slope: -0.5, smooth: true };
    let rgb = cubic(img, width, height, how).iter().map(|&v| v as u8).collect();
    Ok(Image { width, height, rgb })
}

pub(crate) fn patches(img: &Image, p: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(img.rgb.len());
    for y in (0..img.height).step_by(p) {
        for x in (0..img.width).step_by(p) {
            for c in 0..3 {
                for j in 0..p {
                    for i in 0..p {
                        out.push(img.rgb[3 * ((y + j) * img.width + x + i) + c] as f32 / 127.5 - 1.)
                    }
                }
            }
        }
    }
    out
}
pub(crate) fn merge(x: &[f32], width: usize, height: usize, d: usize, factor: usize) -> Vec<f32> {
    let mut y = Vec::with_capacity(x.len());
    for r in (0..height).step_by(factor) {
        for c in (0..width).step_by(factor) {
            for channel in 0..d {
                for j in 0..factor {
                    for i in 0..factor {
                        y.push(x[((r + j) * width + c + i) * d + channel])
                    }
                }
            }
        }
    }
    y
}
pub(crate) fn positions(grid: &[f32], edge: usize, d: usize, w: usize, h: usize) -> Vec<f32> {
    let axis = |i: usize, n: usize| {
        let t =
            ((i as f32 + 0.5) * edge as f32 / (n as f32 + 0.1) - 0.5).clamp(0., (edge - 1) as f32);
        [(t as usize, 1. - t.fract()), (t.ceil() as usize, t.fract())]
    };
    let mut out = vec![0.; w * h * d];
    for (i, p) in out.chunks_exact_mut(d).enumerate() {
        for (r, a) in axis(i / w, h) {
            for (c, b) in axis(i % w, w) {
                crate::engine::streamed::axpy(p, &grid[(r * edge + c) * d..][..d], a * b)
            }
        }
    }
    out
}

impl<C: Eyes> Weights<C> {
    pub fn affine(&self, name: &str, x: &C::Row, shape: &[u64], n: usize) -> Result<C::Row> {
        let d = &self.device;
        let m = self.matrix(&format!("{name}.weight"), shape, None)?;
        let bias = self.vector(&format!("{name}.bias"), shape[0] as usize)?;
        d.add(&d.mul(&m, x)?, &d.row(&bias.repeat(n))?)
    }
    pub fn layer(&self, name: &str, x: &C::Row, width: usize, eps: f32) -> Result<C::Row> {
        let d = &self.device;
        let row = |s| d.row(&self.vector(&format!("{name}.{s}"), width)?);
        d.layer_norm(x, &row("weight")?, &row("bias")?, eps)
    }
    pub fn gelu(&self, x: &C::Row) -> Result<C::Row> {
        let mut x = self.device.host(x)?;
        for v in &mut x {
            *v *= 0.5 * (1. + erf(*v * std::f32::consts::FRAC_1_SQRT_2))
        }
        self.device.row(&x)
    }
    pub fn full_attention(
        &self,
        names: [&str; 3],
        x: &C::Row,
        n: usize,
        heads: Heads,
    ) -> Result<C::Row> {
        let d = &self.device;
        let width = heads.count * heads.size;
        let mut packed = vec![0.; 3 * width * n];
        for (part, name) in names.into_iter().enumerate() {
            let v = d.host(&self.affine(name, x, &[width as u64, width as u64], n)?)?;
            for (dest, src) in packed
                .chunks_exact_mut(3 * width)
                .zip(v.chunks_exact(width))
            {
                dest[part * width..][..width].copy_from_slice(src)
            }
        }
        d.look(
            heads,
            &d.row(&packed)?,
            &d.row(&[1., 0.].repeat(n * heads.size / 2))?,
        )
    }
}
#[test]
fn channels_before_neighbors() {
    assert_eq!(
        merge(&[1., 2., 3., 4., 5., 6., 7., 8.], 2, 2, 2, 2),
        [1., 3., 5., 7., 2., 4., 6., 8.]
    );
}
