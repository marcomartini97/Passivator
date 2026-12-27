//! A weight matrix in whatever format its file has, and its product with the rows of a pass.
use super::{
    ops::dot_f32,
    packed::{self, MatrixView, PackedMatrix},
    quant::{
        BlockQ8K, QK_K, WeightKind, quantize_q8_k_vec,
    },
};
use crate::{
    quant::blocks::floats,
    sys::parallel,
};
use std::io::{Error, ErrorKind, Result};

fn bad(why: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, why.into())
}

enum Store {
    Floats(Vec<f32>),
    Tiles(PackedMatrix),
    Raw(WeightKind, Vec<u8>),
}
pub struct Matrix {
    cols: usize,
    rows: usize,
    store: Store,
}

impl Matrix {
    pub fn new(kind: u32, cols: usize, rows: usize, data: Vec<u8>) -> Result<Self> {
        let store = match WeightKind::from_gguf(kind) {
            Some(k) if k != WeightKind::F32 && cols.is_multiple_of(QK_K) => {
                let view = MatrixView::new(k, rows, cols, &data).ok_or_else(|| bad("matrix has the wrong size"))?;
                match PackedMatrix::pack(view, usize::MAX) {
                    Some(tiles) => Store::Tiles(tiles),
                    None => Store::Raw(k, data),
                }
            }
            _ => Store::Floats(floats(kind, &data)?),
        };
        if matches!(&store, Store::Floats(f) if f.len() != cols * rows) || cols * rows == 0 {
            return Err(bad("matrix has the wrong size"));
        }
        Ok(Self { cols, rows, store })
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub(super) fn mul_transposed_blocks(&self, x: &[f32]) -> Result<Vec<f32>> {
        let Store::Floats(w) = &self.store else { return Err(bad("expected decoded blocks")) };
        if self.cols != 32 || x.is_empty() || !self.rows.is_multiple_of(x.len()) {
            return Err(bad("invalid transposed block shape"));
        }
        let mut y = vec![0.; self.rows / x.len() * 32];
        parallel::chunks(&mut y, 32, |i, out| {
            for (block, &v) in w[i * x.len() * 32..].chunks_exact(32).zip(x) {
                for (o, &a) in out.iter_mut().zip(block) { *o += a * v; }
            }
        });
        Ok(y)
    }

    /// The products with the rows of `x`, one after the other.
    pub fn mul(&self, x: &[f32]) -> Vec<f32> {
        assert!(x.len().is_multiple_of(self.cols), "matrix input has the wrong width");
        let mut y = vec![0.0; x.len() / self.cols * self.rows];
        if let Store::Floats(w) = &self.store {
            const ROWS: usize = 64;
            let per = self.rows.div_ceil(ROWS);
            let mut parts: Vec<&mut [f32]> = y.chunks_mut(self.rows).flat_map(|y| y.chunks_mut(ROWS)).collect();
            parallel::chunks(&mut parts, 1, |i, part| {
                let (x, first) = (&x[i / per * self.cols..][..self.cols], i % per * ROWS);
                for (y, w) in part[0].iter_mut().zip(w[first * self.cols..].chunks_exact(self.cols)) {
                    *y = dot_f32(w, x);
                }
            });
            return y;
        }
        let codes: Vec<Vec<BlockQ8K>> = x.chunks_exact(self.cols).map(quantize_q8_k_vec).collect();
        let codes: Vec<&[BlockQ8K]> = codes.iter().map(Vec::as_slice).collect();
        let mut outs: Vec<&mut [f32]> = y.chunks_exact_mut(self.rows).collect();
        match &self.store {
            Store::Tiles(t) => t.matmul_q8k(&codes, &mut outs),
            Store::Raw(kind, data) => {
                let view = MatrixView::new(*kind, self.rows, self.cols, data).expect("checked when it was made");
                let xs: Vec<&[f32]> = x.chunks_exact(self.cols).collect();
                packed::matmul(view, &codes, &xs, &mut outs);
            }
            Store::Floats(_) => unreachable!(),
        }
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_agree_on_a_product() {
        let (cols, rows, n) = (256, 72, 3);
        let w: Vec<f32> = (0..cols * rows).map(|i| ((i * 37 % 101) as f32 - 50.0) / 60.0).collect();
        let x: Vec<f32> = (0..cols * n).map(|i| ((i * 53 % 97) as f32 - 48.0) / 40.0).collect();
        let bytes = |w: &[f32]| w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let exact = Matrix::new(0, cols, rows, bytes(&w)).unwrap().mul(&x);
        for (row, y) in exact.iter().enumerate() {
            let (t, r) = (row / rows, row % rows);
            let sum: f64 = (0..cols).map(|c| f64::from(w[r * cols + c]) * f64::from(x[t * cols + c])).sum();
            assert!((sum - f64::from(*y)).abs() < 1e-3);
        }
        let small = |w: &[f32]| {
            let raw = crate::engine::compute::Raw::of_floats(w, vec![cols as u64, (w.len() / cols) as u64]).smaller().unwrap();
            assert_eq!(raw.kind, 8);
            Matrix::new(8, cols, w.len() / cols, raw.data).unwrap()
        };
        let odd = small(&w[cols..]);
        let small = small(&w);
        assert!(matches!(small.store, Store::Tiles(_)));
        // One row more than a tile: the unpacked path.
        assert!(matches!(odd.store, Store::Raw(..)));
        for (t, y) in small.mul(&x).chunks(rows).enumerate() {
            assert!(y.iter().zip(&exact[t * rows..]).all(|(a, b)| (a - b).abs() < 0.5), "{t}");
            assert!(odd.mul(&x)[t * (rows - 1)..][..rows - 1].iter().zip(&exact[t * rows + 1..]).all(|(a, b)| (a - b).abs() < 0.5));
        }
        assert!(Matrix::new(0, 4, 4, vec![0; 60]).is_err() && Matrix::new(5, 256, 1, vec![0; 50]).is_err());
    }
}
