//! Products of rows of plain numbers, F32, F16 and BF16, as their files have them.
//!
//! Weights of 16 bits widen in the registers, so memory is read for no more than the file has. That is what limits the
//! speed for a single row. Several rows of a pass share each weight that was read.
use super::quant::WeightKind;

/// Columns that are multiplied before the next ones, so that the inputs of a few rows stay in the nearest cache.
pub(super) const COLS: usize = 512;

/// `outs[t][r]` becomes row `r` of `data` times `xs[t]`. False for types that are no plain numbers.
pub(super) fn rows(kind: WeightKind, data: &[u8], xs: &[&[f32]], outs: &mut [&mut [f32]]) -> bool {
    if !matches!(kind, WeightKind::F32 | WeightKind::F16 | WeightKind::BF16) {
        return false;
    }
    outs.iter_mut().for_each(|o| o.fill(0.0));
    let cols = xs.first().map_or(0, |x| x.len());
    match kind {
        WeightKind::F32 => f32_512::add(data.as_chunks().0, xs, 0, cols, outs),
        WeightKind::F16 => f16_512::add(data.as_chunks().0, xs, 0, cols, outs),
        _ => bf16_512::add(data.as_chunks().0, xs, 0, cols, outs),
    }
    true
}

/// Adds the products of decoded weights with `cols` columns of the inputs, those after `from`.
pub(super) fn add(w: &[f32], xs: &[&[f32]], from: usize, cols: usize, outs: &mut [&mut [f32]]) {
    value_512::add(w, xs, from, cols, outs);
}

/// A kernel for one type and level. Each result has one register of sums, whatever the other rows are, so a row of a long
/// pass is the same as one alone.
#[cfg(target_arch = "x86_64")]
macro_rules! kernel { ($level:ident, $features:literal, $t:ty, $lanes:literal, $high:literal, $reg:ty,
    $zero:ident, $fma:ident, $total:path, $x:path, $w:expr) => {
    use crate::cpu::plain::COLS;

    /// The sums over whole registers. On its own, as with more around it the compiler keeps some of them in memory.
    #[target_feature(enable = $features)]
    #[inline(never)]
    fn whole<const R: usize, const N: usize>(w: [&[[$t; $lanes]]; R], x: [&[[f32; $lanes]]; N], len: usize) -> [[$reg; N]; R] {
        let (w, x) = (w.map(|w| &w[..len]), x.map(|x| &x[..len]));
        let mut sums = [[$zero(); N]; R];
        for i in 0..len {
            for r in 0..R {
                let w = ($w)(&w[r][i]);
                for n in 0..N {
                    sums[r][n] = $fma(w, $x(&x[n][i]), sums[r][n]);
                }
            }
        }
        sums
    }
    /// The products of `R` rows of weights with `N` of inputs.
    #[target_feature(enable = $features)]
    #[inline]
    fn block<const R: usize, const N: usize>(w: [&[$t]; R], x: [&[f32]; N]) -> [[f32; N]; R] {
        let (whole, len) = (x[0].len() / $lanes, x[0].len());
        let mut sums = self::whole(w.map(|w| w.as_chunks().0), x.map(|x| x.as_chunks().0), whole);
        if whole * $lanes < len {
            // The rest, with zeros after it.
            let mut ends = [[0.0; $lanes]; N];
            ends.iter_mut().zip(x).for_each(|(end, x)| end[..len % $lanes].copy_from_slice(&x[whole * $lanes..]));
            for r in 0..R {
                let mut end = [<$t>::default(); $lanes];
                end[..len % $lanes].copy_from_slice(&w[r][whole * $lanes..len]);
                let w = ($w)(&end);
                for n in 0..N {
                    sums[r][n] = $fma(w, $x(&ends[n]), sums[r][n]);
                }
            }
        }
        let mut out = [[0.0; N]; R];
        for r in 0..R {
            for n in 0..N {
                out[r][n] = $total(sums[r][n]);
            }
        }
        out
    }
    crate::sys::cpu::on_cpu! { $level =>
        pub(in crate::cpu::plain) fn panel(w: &[$t], xs: &[&[f32]], from: usize, cols: usize, outs: &mut [&mut [f32]]) {
            let (rows, n) = (w.len() / cols, xs.len());
            // One row of inputs goes along the weights as they are in memory.
            let tile = if n == 1 { $high } else { rows };
            for top in (0..rows).step_by(tile) {
                let end = rows.min(top + tile);
                for left in (0..cols).step_by(COLS) {
                    let wide = COLS.min(cols - left);
                    let w = |r: usize| &w[r * cols + left..][..wide];
                    let x = |t: usize| &xs[t][from + left..][..wide];
                    let mut add = |r: usize, t: usize, v: f32| outs[t][r] += v;
                    let (many, high) = (n / 4 * 4, top + (end - top) / $high * $high);
                    for t in (0..many).step_by(4) {
                        let xs = [x(t), x(t + 1), x(t + 2), x(t + 3)];
                        for r in (top..high).step_by($high) {
                            let sums = block::<$high, 4>(std::array::from_fn(|i| w(r + i)), xs);
                            for (i, row) in sums.iter().enumerate() {
                                for (j, &v) in row.iter().enumerate() { add(r + i, t + j, v); }
                            }
                        }
                        for r in high..end {
                            for (j, &v) in block([w(r)], xs)[0].iter().enumerate() { add(r, t + j, v); }
                        }
                    }
                    for t in many..n {
                        for r in (top..high).step_by($high) {
                            let sums = block::<$high, 1>(std::array::from_fn(|i| w(r + i)), [x(t)]);
                            for (i, row) in sums.iter().enumerate() { add(r + i, t, row[0]); }
                        }
                        for r in high..end { add(r, t, block([w(r)], [x(t)])[0][0]); }
                    }
                }
            }
        }
    }
} }

macro_rules! numbers { ($($name:ident, $half:ident, $t:ty, $value:expr, $w512:expr, $w256:expr;)*) => { $(
    #[cfg(target_arch = "x86_64")]
    mod $half {
        use crate::sys::simd::*;
        use std::arch::x86_64::*;
        kernel!(fma_f16c, "avx2,fma,f16c", $t, 8, 2, __m256, _mm256_setzero_ps, _mm256_fmadd_ps, total, load_f32x8, $w256);
    }
    mod $name {
        #[cfg(target_arch = "x86_64")]
        mod wide {
            use crate::sys::simd::*;
            use std::arch::x86_64::*;
            kernel!(avx512_f16c, "avx512f,avx512bw,f16c", $t, 16, 4, __m512, _mm512_setzero_ps, _mm512_fmadd_ps, _mm512_reduce_add_ps, load_f32x16, $w512);
        }
        /// Adds the products with `cols` columns of the inputs, those after `from`, by the best kernel of the CPU.
        pub(super) fn add(w: &[$t], xs: &[&[f32]], from: usize, cols: usize, outs: &mut [&mut [f32]]) {
            if xs.is_empty() { return; }
            assert!(xs.len() == outs.len() && xs.iter().all(|x| x.len() >= from + cols) && outs.iter().all(|o| o.len() * cols == w.len()), "product of the wrong size");
            #[cfg(target_arch = "x86_64")]
            {
                if crate::sys::cpu::avx512_f16c() { return wide::panel(w, xs, from, cols, outs); }
                if crate::sys::cpu::fma_f16c() { return super::$half::panel(w, xs, from, cols, outs); }
            }
            for (out, x) in outs.iter_mut().zip(xs) {
                for (o, w) in out.iter_mut().zip(w.chunks_exact(cols)) { *o += crate::cpu::ops::dot_plain(w, &x[from..from + cols], $value); }
            }
        }
    }
)* } }
numbers! {
    value_512, value_256, f32, |v| v, |a: &[f32; 16]| load_f32x16(a), |a: &[f32; 8]| load_f32x8(a);
    f32_512, f32_256, [u8; 4], f32::from_le_bytes,
        |a: &[[u8; 4]; 16]| load_f32x16(&a.map(f32::from_le_bytes)),
        |a: &[[u8; 4]; 8]| load_f32x8(&a.map(f32::from_le_bytes));
    bf16_512, bf16_256, [u8; 2], |v| f32::from_bits(u32::from(u16::from_le_bytes(v)) << 16),
        |a: &[[u8; 2]; 16]| _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(load_u16x16(&a.map(u16::from_le_bytes))))),
        |a: &[[u8; 2]; 8]| _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(load_u16x8(&a.map(u16::from_le_bytes)))));
    f16_512, f16_256, [u8; 2], |v| crate::quant::half::read(&v, 0),
        |a: &[[u8; 2]; 16]| _mm512_cvtph_ps(load_u16x16(&a.map(u16::from_le_bytes))),
        |a: &[[u8; 2]; 8]| _mm256_cvtph_ps(load_u16x8(&a.map(u16::from_le_bytes)));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{quant::{blocks::floats, half}, sys::cpu::limit};

    #[test]
    fn products_are_right_at_every_level() {
        // Rows and columns that fill registers, blocks and tiles, and some that do not.
        for (cols, high, n) in [(1, 1, 1), (7, 3, 5), (32, 9, 4), (1040, 66, 6), (2100, 5, 1)] {
            let w: Vec<f32> = (0..cols * high).map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0).collect();
            let x: Vec<f32> = (0..cols * n).map(|i| ((i * 53 % 97) as f32 - 48.0) / 40.0).collect();
            let xs: Vec<&[f32]> = x.chunks(cols).collect();
            let halves = |of: fn(f32) -> u16| w.iter().flat_map(|&v| of(v).to_le_bytes()).collect::<Vec<u8>>();
            let all = [(0, w.iter().flat_map(|v| v.to_le_bytes()).collect()), (1, halves(half::from_f32)), (30, halves(|v| (v.to_bits() >> 16) as u16))];
            for (id, data) in all {
                let (kind, w) = (WeightKind::from_gguf(id).unwrap(), floats(id, &data).unwrap());
                for level in limit::ALL {
                    let run = |xs: &[&[f32]]| {
                        let mut y = vec![9.0; xs.len() * high];
                        assert!(limit::with(level, || rows(kind, &data, xs, &mut y.chunks_mut(high).collect::<Vec<_>>())));
                        y
                    };
                    let y = run(&xs);
                    for (i, y) in y.iter().enumerate() {
                        let sum: f64 = w[i % high * cols..][..cols].iter().zip(xs[i / high]).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
                        assert!((sum - f64::from(*y)).abs() < 2e-3, "{level:?} {kind:?} {cols} {high} {n}");
                    }
                    assert_eq!(y, xs.iter().flat_map(|&x| run(&[x])).collect::<Vec<_>>(), "a row alone, {level:?} {kind:?}");
                }
            }
        }
    }
}
