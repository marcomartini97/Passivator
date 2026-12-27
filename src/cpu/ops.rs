//! Core CPU elementwise, normalization, rotation, and selection operations.
//!
//! Uses only the Rust standard library, with runtime-dispatched AVX2+FMA
//! acceleration on `x86_64` and portable scalar fallbacks everywhere else.

#[cfg(target_arch = "x86_64")]
use crate::sys::cpu;

/// Logistic sigmoid: `1 / (1 + exp(-x))`.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// SiLU / Swish activation: `x * sigmoid(x)`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Dot product of two equal-length `f32` slices.
///
/// # Panics
/// Panics if `a.len() != b.len()`.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_f32 length mismatch");
    #[cfg(target_arch = "x86_64")]
    if cpu::fma() {
        return fused::dot(a, b);
    }
    dot_plain(a, b, |v| v)
}

/// The dot product without fused multiply-adds. `get` reads an element of `a`, a float or its bytes.
#[inline(always)]
pub(crate) fn dot_plain<A: Copy>(a: &[A], b: &[f32], get: impl Fn(A) -> f32) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;

    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 += get(ac[0]) * bc[0];
        s1 += get(ac[1]) * bc[1];
        s2 += get(ac[2]) * bc[2];
        s3 += get(ac[3]) * bc[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&av, &bv) in a_rem.iter().zip(b_rem.iter()) {
        sum += get(av) * bv;
    }
    sum
}

/// Dot product with fused multiply-adds on fixed-size arrays, which the compiler turns into vector registers.
/// Inline this into a function compiled for FMA: elsewhere `mul_add` is a slow library call.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn dot_fused<A: Copy>(a: &[A], b: &[f32], get: impl Fn(A) -> f32) -> f32 {
    let (a_wide, a) = a.as_chunks::<32>();
    let (b_wide, b) = b.as_chunks::<32>();
    let mut wide = [0.0f32; 32];
    for (a, b) in a_wide.iter().zip(b_wide) {
        for i in 0..32 {
            wide[i] = get(a[i]).mul_add(b[i], wide[i]);
        }
    }
    let mut acc: [f32; 8] =
        std::array::from_fn(|i| (wide[i] + wide[i + 8]) + (wide[i + 16] + wide[i + 24]));
    let (a_chunks, a) = a.as_chunks::<8>();
    let (b_chunks, b) = b.as_chunks::<8>();
    for (a, b) in a_chunks.iter().zip(b_chunks) {
        for i in 0..8 {
            acc[i] = get(a[i]).mul_add(b[i], acc[i]);
        }
    }
    let half: [f32; 4] = std::array::from_fn(|i| acc[i] + acc[i + 4]);
    let mut sum = (half[0] + half[2]) + (half[1] + half[3]);
    for (&a, b) in a.iter().zip(b) {
        sum += get(a) * b;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
mod fused {
    crate::sys::cpu::on_cpu! { fma =>
        pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 { super::dot_fused(a, b, |v| v) }

        pub(super) fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
            super::scale_by_rms(x, weight, super::dot_fused(x, x, |v| v), eps, out)
        }
    }
}

/// Root-mean-square layer normalization:
/// `out[i] = x[i] * weight[i] / sqrt(mean(x^2) + eps)`.
///
/// # Panics
/// Panics if `x`, `weight`, and `out` do not have the same length.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    assert_eq!(x.len(), weight.len(), "rms_norm weight length mismatch");
    assert_eq!(x.len(), out.len(), "rms_norm output length mismatch");
    if x.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if cpu::fma() {
        return fused::rms_norm(x, weight, eps, out);
    }
    scale_by_rms(x, weight, dot_plain(x, x, |v| v), eps, out);
}

#[inline(always)]
fn scale_by_rms(x: &[f32], weight: &[f32], squares: f32, eps: f32, out: &mut [f32]) {
    let inv_rms = 1.0 / (squares / x.len() as f32 + eps).sqrt();
    for ((&xv, &wv), ov) in x.iter().zip(weight.iter()).zip(out.iter_mut()) {
        *ov = xv * inv_rms * wv;
    }
}

/// In-place RMS normalization: `x[i] = x[i] * weight[i] / sqrt(mean(x^2) + eps)`.
///
/// # Panics
/// Panics if `x.len() != weight.len()`.
pub fn rms_norm_in_place(x: &mut [f32], weight: &[f32], eps: f32) {
    assert_eq!(x.len(), weight.len(), "rms_norm_in_place length mismatch");
    if x.is_empty() {
        return;
    }
    let inv_rms = 1.0 / (dot_f32(x, x) / x.len() as f32 + eps).sqrt();
    for (xv, &wv) in x.iter_mut().zip(weight.iter()) {
        *xv = *xv * inv_rms * wv;
    }
}

/// SwiGLU gated activation: `out[i] = silu(gate[i]) * up[i]`.
///
/// # Panics
/// Panics if `gate`, `up`, and `out` do not have the same length.
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    assert_eq!(gate.len(), up.len(), "swiglu up length mismatch");
    assert_eq!(gate.len(), out.len(), "swiglu output length mismatch");
    for ((&g, &u), o) in gate.iter().zip(up.iter()).zip(out.iter_mut()) {
        *o = silu(g) * u;
    }
}

/// In-place SwiGLU gated activation: `gate[i] = silu(gate[i]) * up[i]`.
///
/// # Panics
/// Panics if `gate.len() != up.len()`.
pub fn swiglu_in_place(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len(), "swiglu_in_place length mismatch");
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        *g = silu(*g) * u;
    }
}

/// Numerically stable in-place softmax.
pub fn softmax_in_place(xs: &mut [f32]) {
    if xs.is_empty() {
        return;
    }
    let max_v = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for x in xs.iter_mut() {
        let e = (*x - max_v).exp();
        *x = e;
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for x in xs.iter_mut() {
            *x *= inv;
        }
    }
}

/// In-place adjacent-pair rotary position embedding (RoPE).
///
/// Applies `(x0, x1) -> (x0 * c - x1 * s, x0 * s + x1 * c)` for each pair
/// `i` with `c = cos[i]`, `s = sin[i]`.
///
/// # Panics
/// Panics if `cos.len() != sin.len()` or `vec.len() != 2 * cos.len()`.
pub fn rope_in_place(vec: &mut [f32], cos: &[f32], sin: &[f32]) {
    assert_eq!(cos.len(), sin.len(), "rope_in_place trig length mismatch");
    assert_eq!(
        vec.len(),
        cos.len() * 2,
        "rope_in_place vector must have 2 * cos.len() elements"
    );
    for (pair, (&c, &s)) in vec
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(cos.iter().zip(sin.iter()))
    {
        let x0 = pair[0];
        let x1 = pair[1];
        pair[0] = x0 * c - x1 * s;
        pair[1] = x0 * s + x1 * c;
    }
}

/// Returns up to `k` highest-scoring `(index, score)` pairs sorted descending.
///
/// Ties break deterministically in favor of the smaller index.
pub fn top_k(scores: &[f32], k: usize) -> Vec<(usize, f32)> {
    let take = k.min(scores.len());
    if take == 0 {
        return Vec::new();
    }
    let mut pairs: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    let cmp = |a: &(usize, f32), b: &(usize, f32)| {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    };
    if take < pairs.len() {
        pairs.select_nth_unstable_by(take - 1, cmp);
        pairs.truncate(take);
    }
    pairs.sort_unstable_by(cmp);
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn dot_f32_matches_scalar_across_lengths() {
        for len in [0, 1, 3, 4, 7, 8, 15, 16, 31, 32, 33, 64, 65, 129] {
            let a: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.13).sin()).collect();
            let b: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.29).cos()).collect();
            let expected = dot_plain(&a, &b, |v| v);
            let actual = dot_f32(&a, &b);
            assert!(
                approx_eq(actual, expected, 1e-4),
                "len={len}: actual={actual}, expected={expected}"
            );
        }
    }

    #[test]
    fn rms_norm_matches_reference_and_in_place() {
        let x: Vec<f32> = (0..37).map(|i| (i as f32 - 18.0) * 0.25).collect();
        let w: Vec<f32> = (0..37).map(|i| 0.5 + (i as f32) * 0.03).collect();
        let eps = 1e-5;

        let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        let expected: Vec<f32> = x
            .iter()
            .zip(w.iter())
            .map(|(&xv, &wv)| xv * inv_rms * wv)
            .collect();

        let mut out = vec![0.0; x.len()];
        rms_norm(&x, &w, eps, &mut out);
        let mut in_place = x.clone();
        rms_norm_in_place(&mut in_place, &w, eps);

        for i in 0..x.len() {
            assert!(approx_eq(out[i], expected[i], 1e-5));
            assert!(approx_eq(in_place[i], expected[i], 1e-5));
        }
    }

    #[test]
    fn activations_match_definitions() {
        assert!(approx_eq(sigmoid(0.0), 0.5, 1e-7));
        assert!(approx_eq(silu(0.0), 0.0, 1e-7));
        assert!(approx_eq(silu(2.0), 2.0 / (1.0 + (-2.0f32).exp()), 1e-6));

        let gate = [-2.0, -0.5, 0.0, 1.5, 3.0];
        let up = [0.25, -1.0, 4.0, 2.0, -0.5];
        let mut out = [0.0; 5];
        swiglu(&gate, &up, &mut out);
        let mut in_place = gate;
        swiglu_in_place(&mut in_place, &up);
        for i in 0..5 {
            let expected = silu(gate[i]) * up[i];
            assert!(approx_eq(out[i], expected, 1e-6));
            assert!(approx_eq(in_place[i], expected, 1e-6));
        }
    }

    #[test]
    fn softmax_is_stable_and_normalized() {
        let mut empty: [f32; 0] = [];
        softmax_in_place(&mut empty);

        let mut a = [1.0, 2.0, 3.0, -1.0];
        let mut b = [1001.0, 1002.0, 1003.0, 999.0];
        softmax_in_place(&mut a);
        softmax_in_place(&mut b);

        let sum_a: f32 = a.iter().sum();
        assert!(approx_eq(sum_a, 1.0, 1e-6));
        for i in 0..a.len() {
            assert!(approx_eq(a[i], b[i], 1e-6));
        }
        assert!(a[2] > a[1] && a[1] > a[0] && a[0] > a[3]);
    }

    #[test]
    fn rope_preserves_norm_and_rotates_pairs() {
        let mut v = [1.0, 0.0, 0.0, 2.0, 3.0, -4.0];
        let norm_before = dot_f32(&v, &v);
        let angles = [0.0f32, std::f32::consts::FRAC_PI_2, 0.7];
        let cos: Vec<f32> = angles.iter().map(|a| a.cos()).collect();
        let sin: Vec<f32> = angles.iter().map(|a| a.sin()).collect();

        rope_in_place(&mut v, &cos, &sin);
        let norm_after = dot_f32(&v, &v);
        assert!(approx_eq(norm_before, norm_after, 1e-5));
        assert!(approx_eq(v[0], 1.0, 1e-6));
        assert!(approx_eq(v[1], 0.0, 1e-6));
        assert!(approx_eq(v[2], -2.0, 1e-6));
        assert!(approx_eq(v[3], 0.0, 1e-6));
    }

    #[test]
    fn top_k_sorts_descending_with_deterministic_ties() {
        let scores = [0.1, 2.5, -3.0, 2.5, 1.0, 4.0];
        assert_eq!(top_k(&scores, 0), vec![]);
        assert_eq!(top_k(&scores, 3), vec![(5, 4.0), (1, 2.5), (3, 2.5)]);
        assert_eq!(top_k(&scores, 10).len(), scores.len());
    }
}
