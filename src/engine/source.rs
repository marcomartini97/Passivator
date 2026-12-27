//! On-demand access to named tensors in outermost-first shape order.
use super::compute::{Raw, bad};
use crate::{safetensors::Archive, shards::Shards, sys::parallel};
use std::io::Result;

pub(crate) trait Source {
    fn load(&self, name: &str, shape: &[u64], index: Option<usize>) -> Result<Raw>;
    fn integers(&self, name: &str, n: u64) -> Result<Vec<i32>>;
}
impl Source for Archive {
    fn load(&self, name: &str, shape: &[u64], index: Option<usize>) -> Result<Raw> {
        self.load(name, shape, index)
    }
    fn integers(&self, name: &str, n: u64) -> Result<Vec<i32>> {
        self.integers(name, n)
    }
}
impl Shards {
    /// Select a contiguous run of outer slices without loading the enclosing tensor.
    pub(crate) fn slices(
        &self,
        name: &str,
        dims: &[usize],
        first: usize,
        count: usize,
    ) -> Result<Raw> {
        let (mut m, kind) = self.place(name, dims)?;
        let n = *dims.last().ok_or_else(|| bad("empty shape"))?;
        if count == 0
            || first.checked_add(count).is_none_or(|end| end > n)
            || !m.len.is_multiple_of(n)
        {
            return Err(bad(format!("invalid range of {name}")));
        }
        let stride = m.len / n;
        m.offset += (first * stride) as u64;
        m.len = count * stride;
        let mut dims: Vec<_> = dims[..dims.len() - 1].iter().map(|&x| x as u64).collect();
        if count > 1 {
            dims.push(count as u64)
        }
        Ok(Raw {
            kind,
            dims,
            data: self.read(m)?,
        })
    }

    /// Transpose whole Q8_0 blocks. Each block keeps its original scale and
    /// 32 codes. Consecutive blocks now advance along the input features.
    pub(crate) fn transpose_q8(
        &self,
        name: &str,
        heads: usize,
        cols: usize,
        outputs: usize,
    ) -> Result<Raw> {
        let raw = self.raw(name, &[outputs, cols, heads])?;
        if raw.kind != 8 || !outputs.is_multiple_of(32) || !cols.is_multiple_of(4) {
            return Err(bad("expected a Q8_0 block transpose"));
        }
        let groups = outputs / 32;
        let mut data = vec![0; raw.data.len()];
        parallel::chunks(&mut data, cols * 34, |i, dst| {
            let first = (i / groups * cols * groups + i % groups) * 34;
            for (to, from) in dst
                .chunks_exact_mut(34)
                .zip(raw.data[first..].chunks(groups * 34))
            {
                to.copy_from_slice(&from[..34]);
            }
        });
        Ok(Raw {
            kind: 8,
            dims: vec![32, (data.len() / 34) as u64],
            data,
        })
    }

    /// Join per-head transposed keys and ordinary values into a single projection.
    pub(crate) fn join_kv(
        &self,
        keys: &str,
        values: &str,
        heads: usize,
        cols: usize,
        k: usize,
        v: usize,
    ) -> Result<Raw> {
        let a = self.floats(keys, &[k, cols, heads])?;
        let b = self.floats(values, &[cols, v, heads])?;
        let mut data = vec![0; heads * (k + v) * cols * 4];
        parallel::chunks(&mut data, (k + v) * cols * 4, |h, dst| {
            let (left, right) = dst.split_at_mut(k * cols * 4);
            let block = &a[h * cols * k..][..cols * k];
            for (j, row) in left.chunks_exact_mut(cols * 4).enumerate() {
                for (bytes, input) in row
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(block.chunks_exact(k))
                {
                    *bytes = input[j].to_le_bytes();
                }
            }
            for (bytes, x) in right
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(&b[h * cols * v..])
            {
                *bytes = x.to_le_bytes();
            }
        });
        Ok(Raw {
            kind: 0,
            dims: vec![cols as u64, (heads * (k + v)) as u64],
            data,
        })
    }
}

#[test]
fn q8_transpose_preserves_blocks_and_head_order() -> Result<()> {
    use crate::{cpu::compute::Cpu, engine::compute::Compute};
    let path = std::env::temp_dir().join(format!("passivator-q8-{}.gguf", std::process::id()));
    let mut data = vec![];
    for i in 0..32 {
        data.extend(crate::quant::half::from_f32((i + 1) as f32 / 64.).to_le_bytes());
        data.extend((0..32).map(|j| (i * 13 + j * 7) as u8));
    }
    let keys = Raw {
        kind: 8,
        dims: vec![64, 8, 2],
        data,
    };
    let reference = keys.floats()?;
    crate::shards::write(&path, "test", &[], &[], &[], &[("k".into(), keys)]);
    let s = Shards::open(&path)?;
    let transposed = s.transpose_q8("k", 2, 8, 64)?;
    assert_eq!((transposed.kind, transposed.data.len()), (8, 32 * 34));
    let m = Cpu.mat(transposed)?;
    let x = vec![1., 2., -1., 3., 0., 1., -2., 4.];
    let actual = Cpu.mul_transposed_q8(&m, &x)?;
    assert_eq!(actual.len(), 128);
    for (i, &got) in actual.iter().enumerate() {
        let expected = (0..8)
            .map(|j| reference[(i / 64 * 8 + j) * 64 + i % 64] * x[j])
            .sum::<f32>();
        assert_eq!(got, expected);
    }
    drop(s);
    std::fs::remove_file(path)
}

#[test]
fn separate_heads_and_partial_reads() -> Result<()> {
    let path = std::env::temp_dir().join(format!("passivator-heads-{}.gguf", std::process::id()));
    let keys = Raw::of_floats(
        &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
        vec![2, 3, 2],
    );
    let values = Raw::of_floats(&[13., 14., 15., 16., 17., 18.], vec![3, 1, 2]);
    crate::shards::write(
        &path,
        "test",
        &[],
        &[],
        &[],
        &[("k".into(), keys), ("v".into(), values)],
    );
    let s = Shards::open(&path)?;
    let raw = s.join_kv("k", "v", 2, 3, 2, 1)?;
    assert_eq!(raw.dims, [3, 6]);
    assert_eq!(
        raw.floats()?,
        [
            1., 3., 5., 2., 4., 6., 13., 14., 15., 7., 9., 11., 8., 10., 12., 16., 17., 18.
        ]
    );
    assert_eq!(s.slices("v", &[3, 1, 2], 1, 1)?.floats()?, [16., 17., 18.]);
    assert!(s.slices("v", &[3, 1, 2], 2, 1).is_err());
    assert!(s.slices("v", &[3, 1, 2], usize::MAX, 1).is_err());
    drop(s);
    std::fs::remove_file(path)
}
