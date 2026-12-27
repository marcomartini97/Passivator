//! Independent `std`-only CPU causal MHA/GQA attention over head-major `f32`
//! KV caches using single-pass online softmax, with the heads spread over the
//! threads of `sys::parallel`.

use crate::cpu::ops;
#[cfg(target_arch = "x86_64")]
use crate::sys::cpu;
use crate::sys::parallel;

/// Per-layer head-major `f32` KV cache with fixed token capacity.
///
/// Layout for both `k` and `v`: `[n_kv_heads, capacity, head_dim]`.
#[derive(Debug, Clone)]
pub struct KvCache {
    n_kv_heads: usize,
    head_dim: usize,
    capacity: usize,
    len: usize,
    k: Vec<f32>,
    v: Vec<f32>,
}

impl KvCache {
    /// Allocates an empty KV cache for `capacity` tokens.
    ///
    /// # Panics
    /// Panics if `n_kv_heads == 0`, `head_dim == 0`, or total size overflows.
    pub fn new(n_kv_heads: usize, head_dim: usize, capacity: usize) -> Self {
        assert!(n_kv_heads > 0 && head_dim > 0, "invalid KV cache dimensions");
        let total = n_kv_heads
            .checked_mul(capacity)
            .and_then(|n| n.checked_mul(head_dim))
            .expect("KV cache size overflow");
        Self {
            n_kv_heads,
            head_dim,
            capacity,
            len: 0,
            k: vec![0.0; total],
            v: vec![0.0; total],
        }
    }

    #[inline]
    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn k_data(&self) -> &[f32] {
        &self.k
    }

    #[inline]
    pub fn v_data(&self) -> &[f32] {
        &self.v
    }

    /// Rewinds the cache to `new_len` tokens (no-op if `new_len >= self.len`).
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
        }
    }

    /// Clears all stored tokens while preserving the allocated capacity.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Appends one token's K and V projections (`[n_kv_heads * head_dim]` each).
    ///
    /// # Panics
    /// Panics if the cache is full or slice lengths do not match.
    pub fn push_token(&mut self, k_tok: &[f32], v_tok: &[f32]) {
        assert!(self.len < self.capacity, "KV cache capacity exceeded");
        let expected = self.n_kv_heads * self.head_dim;
        assert_eq!(k_tok.len(), expected, "k_tok length mismatch");
        assert_eq!(v_tok.len(), expected, "v_tok length mismatch");

        let pos = self.len;
        let head_stride = self.capacity * self.head_dim;
        for h in 0..self.n_kv_heads {
            let src = h * self.head_dim;
            let dst = h * head_stride + pos * self.head_dim;
            self.k[dst..dst + self.head_dim].copy_from_slice(&k_tok[src..src + self.head_dim]);
            self.v[dst..dst + self.head_dim].copy_from_slice(&v_tok[src..src + self.head_dim]);
        }
        self.len += 1;
    }

    /// Computes single-token GQA decode attention over all currently stored
    /// tokens using default `1 / sqrt(head_dim)` scaling.
    pub fn decode(&self, q: &[f32], n_heads: usize, out: &mut [f32]) {
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        decode_gqa(
            q,
            &self.k,
            &self.v,
            n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.len,
            self.capacity,
            scale,
            out,
        );
    }
}

/// Single-token grouped-query / multi-head attention over head-major `f32` KV
/// buffers (`[n_kv_heads, kv_stride, head_dim]`), attending to positions
/// `0..kv_len`.
///
/// # Panics
/// Panics if head counts are invalid (`n_heads % n_kv_heads != 0`), `kv_len > kv_stride`,
/// or buffer lengths do not match.
#[allow(clippy::too_many_arguments)]
pub fn decode_gqa(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_len: usize,
    kv_stride: usize,
    scale: f32,
    out: &mut [f32],
) {
    assert!(
        n_heads > 0 && n_kv_heads > 0 && head_dim > 0 && n_heads.is_multiple_of(n_kv_heads),
        "invalid GQA head configuration"
    );
    assert!(kv_len <= kv_stride, "kv_len exceeds kv_stride");
    assert_eq!(q.len(), n_heads * head_dim, "q length mismatch");
    assert_eq!(out.len(), n_heads * head_dim, "out length mismatch");
    let min_kv = n_kv_heads * kv_stride * head_dim;
    assert!(k_cache.len() >= min_kv && v_cache.len() >= min_kv, "KV buffer too short");

    if kv_len == 0 {
        out.fill(0.0);
        return;
    }

    // The last cached token attends to all of them.
    prefill_gqa(
        q, k_cache, v_cache, 1, kv_len - 1, n_heads, n_kv_heads, head_dim, kv_stride, scale, out,
    );
}

/// Multi-token causal GQA prefill over head-major `f32` KV buffers.
///
/// `q` and `out` are token-major `[n_tokens, n_heads * head_dim]`. Token `t`
/// sits at sequence position `start_pos + t` and attends causally to positions
/// `0..(start_pos + t + 1)` in `k_cache`/`v_cache`.
#[allow(clippy::too_many_arguments)]
pub fn prefill_gqa(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_tokens: usize,
    start_pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_stride: usize,
    scale: f32,
    out: &mut [f32],
) {
    if n_tokens == 0 {
        return;
    }
    assert!(
        n_heads > 0 && n_kv_heads > 0 && head_dim > 0 && n_heads.is_multiple_of(n_kv_heads),
        "invalid GQA head configuration"
    );
    let total_len = start_pos + n_tokens;
    assert!(total_len <= kv_stride, "prefill length exceeds kv_stride");
    let tok_stride = n_heads * head_dim;
    assert_eq!(q.len(), n_tokens * tok_stride, "prefill q length mismatch");
    assert_eq!(out.len(), n_tokens * tok_stride, "prefill out length mismatch");
    let min_kv = n_kv_heads * kv_stride * head_dim;
    assert!(k_cache.len() >= min_kv && v_cache.len() >= min_kv, "KV buffer too short");

    let group_size = n_heads / n_kv_heads;
    let head_stride = kv_stride * head_dim;
    let attend = |job: usize, out: &mut [f32]| {
        let (token, head) = (job / n_heads, job % n_heads);
        let visible = start_pos + token + 1;
        let cached = head / group_size * head_stride..;
        attend_head_online(
            &q[job * head_dim..][..head_dim],
            &k_cache[cached.clone()][..visible * head_dim],
            &v_cache[cached][..visible * head_dim],
            scale,
            out,
        );
    };
    // Below this many cached floats the work is done before other threads wake up.
    if (n_tokens * n_heads * head_dim).saturating_mul(total_len) < 1 << 18 {
        for (job, out) in out.chunks_exact_mut(head_dim).enumerate() {
            attend(job, out);
        }
    } else {
        parallel::chunks(out, head_dim, attend);
    }
}

/// Single-pass online softmax attention for one query head.
fn attend_head_online(
    q_head: &[f32],
    k_head: &[f32],
    v_head: &[f32],
    scale: f32,
    out_head: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if cpu::fma() {
        return fused::attend(q_head, k_head, v_head, scale, out_head);
    }
    attend(q_head, k_head, v_head, scale, out_head, ops::dot_f32, |a, b, c| a * b + c);
}

/// `attend_head_online` for a dot product and a multiply-add of the caller's choice. One call covers a whole head, so
/// the CPU is checked once and not at every cached position.
#[inline(always)]
fn attend(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    scale: f32,
    out: &mut [f32],
    dot: impl Fn(&[f32], &[f32]) -> f32,
    mul_add: impl Fn(f32, f32, f32) -> f32,
) {
    out.fill(0.0);
    let mut peak = f32::NEG_INFINITY;
    let mut total = 0.0f32;
    for (key, value) in keys.chunks_exact(query.len()).zip(values.chunks_exact(query.len())) {
        let score = dot(query, key) * scale;
        if score > peak {
            // A new peak: shrink what is summed so far to its scale.
            let shrink = if peak.is_finite() { (peak - score).exp() } else { 0.0 };
            total = total * shrink + 1.0;
            for (o, &v) in out.iter_mut().zip(value) {
                *o = mul_add(*o, shrink, v);
            }
            peak = score;
        } else {
            let weight = (score - peak).exp();
            total += weight;
            for (o, &v) in out.iter_mut().zip(value) {
                *o = mul_add(weight, v, *o);
            }
        }
    }
    if total > 0.0 {
        let inv = 1.0 / total;
        for o in out {
            *o *= inv;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod fused {
    crate::sys::cpu::on_cpu! { fma =>
        pub(super) fn attend(query: &[f32], keys: &[f32], values: &[f32], scale: f32, out: &mut [f32]) {
            super::attend(query, keys, values, scale, out, |a, b| super::ops::dot_fused(a, b, |v| v), f32::mul_add)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_decode_gqa(
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        kv_len: usize,
        kv_stride: usize,
        scale: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; n_heads * head_dim];
        let group_size = n_heads / n_kv_heads;
        let head_stride = kv_stride * head_dim;

        for h in 0..n_heads {
            let kv_h = h / group_size;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let mut scores = Vec::with_capacity(kv_len);
            for p in 0..kv_len {
                let off = kv_h * head_stride + p * head_dim;
                scores.push(ops::dot_f32(qh, &k_cache[off..off + head_dim]) * scale);
            }
            ops::softmax_in_place(&mut scores);
            let oh = &mut out[h * head_dim..(h + 1) * head_dim];
            for p in 0..kv_len {
                let off = kv_h * head_stride + p * head_dim;
                let w = scores[p];
                for d in 0..head_dim {
                    oh[d] += w * v_cache[off + d];
                }
            }
        }
        out
    }

    fn synth(seed: usize, len: usize, amp: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (((i + seed * 31) as f32) * 0.13).sin() * amp)
            .collect()
    }

    #[test]
    fn decode_gqa_matches_two_pass_reference_for_mha_and_gqa() {
        for (n_heads, n_kv_heads, head_dim, seq_len) in
            [(4, 4, 37, 19), (8, 2, 64, 65), (8, 2, 128, 40)]
        {
            let cap = seq_len + 16;
            let mut cache = KvCache::new(n_kv_heads, head_dim, cap);
            for t in 0..seq_len {
                let k_tok = synth(t * 2 + 1, n_kv_heads * head_dim, 1.2);
                let v_tok = synth(t * 2 + 2, n_kv_heads * head_dim, 0.9);
                cache.push_token(&k_tok, &v_tok);
            }
            let q = synth(99, n_heads * head_dim, 1.1);
            let scale = 1.0 / (head_dim as f32).sqrt();

            let expected = reference_decode_gqa(
                &q,
                cache.k_data(),
                cache.v_data(),
                n_heads,
                n_kv_heads,
                head_dim,
                seq_len,
                cap,
                scale,
            );
            let mut actual = vec![0.0f32; n_heads * head_dim];
            cache.decode(&q, n_heads, &mut actual);

            for i in 0..actual.len() {
                assert!(
                    (actual[i] - expected[i]).abs() < 1e-4,
                    "cfg=({n_heads},{n_kv_heads},{head_dim},{seq_len}) i={i}: actual={} expected={}",
                    actual[i],
                    expected[i]
                );
            }
        }
    }

    #[test]
    fn prefill_gqa_matches_step_by_step_decode() {
        let n_heads = 8;
        let n_kv_heads = 2;
        let head_dim = 64;
        let prefix_len = 5;
        let prefill_len = 12;
        let cap = 32;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let mut cache = KvCache::new(n_kv_heads, head_dim, cap);
        for t in 0..prefix_len {
            let k = synth(t * 3 + 1, n_kv_heads * head_dim, 1.0);
            let v = synth(t * 3 + 2, n_kv_heads * head_dim, 1.0);
            cache.push_token(&k, &v);
        }

        let mut q_batch = Vec::with_capacity(prefill_len * n_heads * head_dim);
        let mut expected_batch = Vec::with_capacity(prefill_len * n_heads * head_dim);
        for t in 0..prefill_len {
            let k = synth((prefix_len + t) * 3 + 1, n_kv_heads * head_dim, 1.0);
            let v = synth((prefix_len + t) * 3 + 2, n_kv_heads * head_dim, 1.0);
            let q = synth((prefix_len + t) * 3 + 3, n_heads * head_dim, 1.0);
            cache.push_token(&k, &v);

            let mut step_out = vec![0.0f32; n_heads * head_dim];
            cache.decode(&q, n_heads, &mut step_out);
            q_batch.extend_from_slice(&q);
            expected_batch.extend_from_slice(&step_out);
        }

        let mut actual_batch = vec![0.0f32; prefill_len * n_heads * head_dim];
        prefill_gqa(
            &q_batch,
            cache.k_data(),
            cache.v_data(),
            prefill_len,
            prefix_len,
            n_heads,
            n_kv_heads,
            head_dim,
            cap,
            scale,
            &mut actual_batch,
        );

        for i in 0..actual_batch.len() {
            assert!(
                (actual_batch[i] - expected_batch[i]).abs() < 1e-5,
                "i={i}: actual={} expected={}",
                actual_batch[i],
                expected_batch[i]
            );
        }
    }

    #[test]
    fn kv_cache_truncate_and_large_logits_are_stable() {
        let mut cache = KvCache::new(2, 16, 16);
        let q = synth(7, 4 * 16, 20.0); // large logits to test online softmax stability
        for t in 0..6 {
            let k = synth(t + 10, 2 * 16, 20.0);
            let v = synth(t + 20, 2 * 16, 1.0);
            cache.push_token(&k, &v);
        }
        let mut out_at_6 = vec![0.0f32; 4 * 16];
        cache.decode(&q, 4, &mut out_at_6);
        assert!(out_at_6.iter().all(|v| v.is_finite()));

        for t in 6..10 {
            cache.push_token(&synth(t + 10, 2 * 16, 20.0), &synth(t + 20, 2 * 16, 1.0));
        }
        cache.truncate(6);
        assert_eq!(cache.len(), 6);
        let mut out_after_truncate = vec![0.0f32; 4 * 16];
        cache.decode(&q, 4, &mut out_after_truncate);
        assert_eq!(out_at_6, out_after_truncate);
    }
}
