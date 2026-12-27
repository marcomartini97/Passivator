//! Independent `std`-only routed Mixture-of-Experts (MoE) CPU execution.
//!
//! Supports softmax + top-k routing, stacked 3D expert weight banks
//! (`[n_experts, rows, cols]`), zero-allocation decode via reusable
//! `ExpertScratch`, and token-by-expert batched prefill so each active
//! expert's weights are read once per batch.

use crate::cpu::{
    ops,
    packed::{self, MatrixView},
    quant::{self, BlockQ8K, QK_K, WeightKind},
};

/// Single selected expert and its routing weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Route {
    pub expert: usize,
    pub weight: f32,
}

/// Computes softmax over all `logits`, selects the top `k` experts, and
/// optionally renormalizes the selected weights to sum to 1.
pub fn route_softmax_top_k(logits: &[f32], k: usize, renormalize: bool) -> Vec<Route> {
    if logits.is_empty() || k == 0 {
        return Vec::new();
    }
    let mut probs = logits.to_vec();
    ops::softmax_in_place(&mut probs);
    let top = ops::top_k(&probs, k);
    let mut routes: Vec<Route> = top
        .into_iter()
        .map(|(expert, weight)| Route { expert, weight })
        .collect();
    if renormalize {
        let sum: f32 = routes.iter().map(|r| r.weight).sum();
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for r in &mut routes {
                r.weight *= inv;
            }
        }
    }
    routes
}

/// Selects the top `k` experts by raw logit and applies softmax over those `k`
/// logits only.
pub fn route_top_k_softmax(logits: &[f32], k: usize) -> Vec<Route> {
    if logits.is_empty() || k == 0 {
        return Vec::new();
    }
    let top = ops::top_k(logits, k);
    let mut vals: Vec<f32> = top.iter().map(|&(_, v)| v).collect();
    ops::softmax_in_place(&mut vals);
    top.into_iter()
        .zip(vals)
        .map(|((expert, _), weight)| Route { expert, weight })
        .collect()
}

/// Borrowed view of a stacked 3D expert weight tensor `[n_experts, rows, cols]`.
#[derive(Debug, Clone, Copy)]
pub struct ExpertBank<'a> {
    pub kind: WeightKind,
    pub n_experts: usize,
    pub rows: usize,
    pub cols: usize,
    expert_bytes: usize,
    data: &'a [u8],
}

impl<'a> ExpertBank<'a> {
    /// Creates a validated `ExpertBank`, returning `None` if dimensions are
    /// zero, incompatible with `kind`, or `data` is too short.
    pub fn new(
        kind: WeightKind,
        n_experts: usize,
        rows: usize,
        cols: usize,
        data: &'a [u8],
    ) -> Option<Self> {
        if n_experts == 0 || rows == 0 || cols == 0 {
            return None;
        }
        let rb = kind.row_bytes(cols)?;
        let expert_bytes = rb.checked_mul(rows)?;
        let total_bytes = expert_bytes.checked_mul(n_experts)?;
        if data.len() < total_bytes {
            return None;
        }
        Some(Self {
            kind,
            n_experts,
            rows,
            cols,
            expert_bytes,
            data: &data[..total_bytes],
        })
    }

    /// Returns a `MatrixView` for expert `idx`.
    ///
    /// # Panics
    /// Panics if `idx >= self.n_experts`.
    #[inline]
    pub fn expert(&self, idx: usize) -> MatrixView<'a> {
        assert!(idx < self.n_experts, "expert index {idx} out of range {}", self.n_experts);
        let off = idx * self.expert_bytes;
        MatrixView {
            kind: self.kind,
            rows: self.rows,
            cols: self.cols,
            data: &self.data[off..off + self.expert_bytes],
        }
    }
}

/// Reusable host scratch buffers for single-token MoE decode.
#[derive(Default)]
pub struct ExpertScratch {
    x_q8k: Vec<BlockQ8K>,
    h_q8k: Vec<BlockQ8K>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

impl ExpertScratch {
    /// Pre-allocates buffers for a given `(hidden_dim, ffn_dim)` so decode
    /// steps perform zero heap allocations.
    pub fn with_dims(hidden_dim: usize, ffn_dim: usize) -> Self {
        Self {
            x_q8k: Vec::with_capacity(hidden_dim / QK_K),
            h_q8k: Vec::with_capacity(ffn_dim / QK_K),
            gate: vec![0.0; ffn_dim],
            up: vec![0.0; ffn_dim],
            down: vec![0.0; hidden_dim],
        }
    }
}

fn should_quantize_input(kind: WeightKind, cols: usize) -> bool {
    kind != WeightKind::F32 && cols.is_multiple_of(QK_K)
}

/// Evaluates one SwiGLU expert: `out = down(silu(gate(x)) * up(x))`.
pub fn eval_swiglu_expert(
    gate: MatrixView<'_>,
    up: MatrixView<'_>,
    down: MatrixView<'_>,
    x_q8k: &[BlockQ8K],
    x_f32: &[f32],
    scratch: &mut ExpertScratch,
    out: &mut [f32],
) {
    assert_eq!(gate.rows, up.rows, "expert gate/up row mismatch");
    assert_eq!(gate.cols, up.cols, "expert gate/up col mismatch");
    assert_eq!(down.cols, gate.rows, "expert down col mismatch");
    assert_eq!(x_f32.len(), gate.cols, "expert input width mismatch");
    assert_eq!(out.len(), down.rows, "expert output width mismatch");

    let ffn_dim = gate.rows;
    scratch.gate.resize(ffn_dim, 0.0);
    scratch.up.resize(ffn_dim, 0.0);

    packed::matvec(gate, x_q8k, x_f32, &mut scratch.gate);
    packed::matvec(up, x_q8k, x_f32, &mut scratch.up);
    ops::swiglu_in_place(&mut scratch.gate, &scratch.up);

    if should_quantize_input(down.kind, ffn_dim) {
        quant::quantize_q8_k(&scratch.gate, &mut scratch.h_q8k);
    } else {
        scratch.h_q8k.clear();
    }
    packed::matvec(down, &scratch.h_q8k, &scratch.gate, out);
}

/// Runs routed SwiGLU MoE for a single token, accumulating weighted expert
/// outputs into `out` (overwriting `out`).
pub fn run_routed_decode(
    gate: ExpertBank<'_>,
    up: ExpertBank<'_>,
    down: ExpertBank<'_>,
    routes: &[Route],
    x_f32: &[f32],
    scratch: &mut ExpertScratch,
    out: &mut [f32],
) {
    assert_eq!(gate.n_experts, up.n_experts, "gate/up expert count mismatch");
    assert_eq!(gate.n_experts, down.n_experts, "gate/down expert count mismatch");
    assert_eq!(gate.rows, up.rows, "gate/up ffn_dim mismatch");
    assert_eq!(gate.cols, up.cols, "gate/up hidden_dim mismatch");
    assert_eq!(down.cols, gate.rows, "down input width mismatch");
    assert_eq!(x_f32.len(), gate.cols, "decode input width mismatch");
    assert_eq!(out.len(), down.rows, "decode output width mismatch");

    out.fill(0.0);
    if routes.is_empty() {
        return;
    }

    let need_x_q8k =
        should_quantize_input(gate.kind, gate.cols) || should_quantize_input(up.kind, up.cols);
    if need_x_q8k {
        quant::quantize_q8_k(x_f32, &mut scratch.x_q8k);
    } else {
        scratch.x_q8k.clear();
    }

    scratch.down.resize(down.rows, 0.0);
    for route in routes {
        if route.weight == 0.0 {
            continue;
        }
        let g = gate.expert(route.expert);
        let u = up.expert(route.expert);
        let d = down.expert(route.expert);

        let ffn_dim = g.rows;
        scratch.gate.resize(ffn_dim, 0.0);
        scratch.up.resize(ffn_dim, 0.0);

        packed::matvec(g, &scratch.x_q8k, x_f32, &mut scratch.gate);
        packed::matvec(u, &scratch.x_q8k, x_f32, &mut scratch.up);
        ops::swiglu_in_place(&mut scratch.gate, &scratch.up);

        if should_quantize_input(d.kind, ffn_dim) {
            quant::quantize_q8_k(&scratch.gate, &mut scratch.h_q8k);
        } else {
            scratch.h_q8k.clear();
        }
        packed::matvec(d, &scratch.h_q8k, &scratch.gate, &mut scratch.down);

        let w = route.weight;
        for (o, &v) in out.iter_mut().zip(scratch.down.iter()) {
            *o += w * v;
        }
    }
}

/// Runs routed SwiGLU MoE for a batch of tokens, grouping assignments by
/// expert so each active expert's weight matrices are read once for all tokens
/// assigned to it.
pub fn run_routed_batch(
    gate: ExpertBank<'_>,
    up: ExpertBank<'_>,
    down: ExpertBank<'_>,
    routes_per_token: &[&[Route]],
    xs_f32: &[&[f32]],
    outs: &mut [&mut [f32]],
) {
    assert_eq!(gate.n_experts, up.n_experts, "gate/up expert count mismatch");
    assert_eq!(gate.n_experts, down.n_experts, "gate/down expert count mismatch");
    assert_eq!(gate.rows, up.rows, "gate/up ffn_dim mismatch");
    assert_eq!(gate.cols, up.cols, "gate/up hidden_dim mismatch");
    assert_eq!(down.cols, gate.rows, "down input width mismatch");
    assert_eq!(routes_per_token.len(), xs_f32.len(), "batch route/input length mismatch");
    assert_eq!(routes_per_token.len(), outs.len(), "batch route/output length mismatch");

    let n_tokens = xs_f32.len();
    for t in 0..n_tokens {
        assert_eq!(xs_f32[t].len(), gate.cols, "batch input width mismatch");
        assert_eq!(outs[t].len(), down.rows, "batch output width mismatch");
        outs[t].fill(0.0);
    }
    if n_tokens == 0 {
        return;
    }

    let need_x_q8k =
        should_quantize_input(gate.kind, gate.cols) || should_quantize_input(up.kind, up.cols);
    let xs_q8k: Vec<Vec<BlockQ8K>> = if need_x_q8k {
        xs_f32.iter().map(|x| quant::quantize_q8_k_vec(x)).collect()
    } else {
        vec![Vec::new(); n_tokens]
    };

    // Group (token_idx, weight) by expert_id.
    let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); gate.n_experts];
    for (t, routes) in routes_per_token.iter().enumerate() {
        for r in *routes {
            assert!(r.expert < gate.n_experts, "expert index {} out of range", r.expert);
            if r.weight != 0.0 {
                by_expert[r.expert].push((t, r.weight));
            }
        }
    }

    let ffn_dim = gate.rows;
    let out_dim = down.rows;
    let quant_h = should_quantize_input(down.kind, ffn_dim);

    for (expert_id, assignments) in by_expert.iter().enumerate() {
        if assignments.is_empty() {
            continue;
        }
        let m = assignments.len();
        let batch_x_f32: Vec<&[f32]> = assignments.iter().map(|&(t, _)| xs_f32[t]).collect();
        let batch_x_q8k: Vec<&[BlockQ8K]> = assignments
            .iter()
            .map(|&(t, _)| xs_q8k[t].as_slice())
            .collect();

        let mut gate_bufs: Vec<Vec<f32>> = vec![vec![0.0; ffn_dim]; m];
        let mut up_bufs: Vec<Vec<f32>> = vec![vec![0.0; ffn_dim]; m];
        {
            let mut gate_slices: Vec<&mut [f32]> =
                gate_bufs.iter_mut().map(|v| v.as_mut_slice()).collect();
            let mut up_slices: Vec<&mut [f32]> =
                up_bufs.iter_mut().map(|v| v.as_mut_slice()).collect();
            packed::matmul(gate.expert(expert_id), &batch_x_q8k, &batch_x_f32, &mut gate_slices);
            packed::matmul(up.expert(expert_id), &batch_x_q8k, &batch_x_f32, &mut up_slices);
        }

        for i in 0..m {
            ops::swiglu_in_place(&mut gate_bufs[i], &up_bufs[i]);
        }

        let hs_q8k: Vec<Vec<BlockQ8K>> = if quant_h {
            gate_bufs
                .iter()
                .map(|g| quant::quantize_q8_k_vec(g))
                .collect()
        } else {
            vec![Vec::new(); m]
        };
        let batch_h_f32: Vec<&[f32]> = gate_bufs.iter().map(|v| v.as_slice()).collect();
        let batch_h_q8k: Vec<&[BlockQ8K]> = hs_q8k.iter().map(|v| v.as_slice()).collect();

        let mut down_bufs: Vec<Vec<f32>> = vec![vec![0.0; out_dim]; m];
        {
            let mut down_slices: Vec<&mut [f32]> =
                down_bufs.iter_mut().map(|v| v.as_mut_slice()).collect();
            packed::matmul(
                down.expert(expert_id),
                &batch_h_q8k,
                &batch_h_f32,
                &mut down_slices,
            );
        }

        for (i, &(tok_idx, weight)) in assignments.iter().enumerate() {
            let dst = &mut outs[tok_idx];
            for (o, &v) in dst.iter_mut().zip(down_bufs[i].iter()) {
                *o += weight * v;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::quant::Q4_K_BYTES;

    fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let frac = bits & 0x007f_ffff;
        if exp <= 0 {
            return sign;
        }
        if exp >= 31 {
            return sign | 0x7c00;
        }
        sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
    }

    fn synth_f32_bank(n_experts: usize, rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n_experts * rows * cols * 4);
        for e in 0..n_experts {
            for r in 0..rows {
                for c in 0..cols {
                    let v = (((e * 101 + r * 17 + c * 7 + seed) as f32) * 0.09).sin() * 0.25;
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        out
    }

    fn synth_q4k_bank(n_experts: usize, rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        let n_super = cols / QK_K;
        let mut out = Vec::with_capacity(n_experts * rows * n_super * Q4_K_BYTES);
        for e in 0..n_experts {
            for r in 0..rows {
                for b in 0..n_super {
                    out.extend_from_slice(
                        &f32_to_f16(0.02 + ((e + r + b + seed) % 5) as f32 * 0.005).to_le_bytes(),
                    );
                    out.extend_from_slice(
                        &f32_to_f16(0.008 + ((e + r + b) % 3) as f32 * 0.003).to_le_bytes(),
                    );
                    for j in 4..Q4_K_BYTES {
                        out.push(((e * 41 + r * 29 + b * 17 + j * 13 + seed) & 0xff) as u8);
                    }
                }
            }
        }
        out
    }

    #[test]
    fn routing_helpers_select_top_k_and_normalize() {
        let logits = [0.2, 1.5, -0.4, 2.1, 0.8];
        let r_norm = route_softmax_top_k(&logits, 2, true);
        assert_eq!(r_norm.len(), 2);
        assert_eq!(r_norm[0].expert, 3);
        assert_eq!(r_norm[1].expert, 1);
        let sum: f32 = r_norm.iter().map(|r| r.weight).sum();
        assert!((sum - 1.0).abs() < 1e-6);

        let r_raw = route_softmax_top_k(&logits, 2, false);
        assert!(r_raw[0].weight < r_norm[0].weight);

        let r_tks = route_top_k_softmax(&logits, 2);
        assert_eq!(r_tks[0].expert, 3);
        assert_eq!(r_tks[1].expert, 1);
        let sum2: f32 = r_tks.iter().map(|r| r.weight).sum();
        assert!((sum2 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn routed_batch_matches_decode_and_repeated_scratch_is_clean() {
        let n_experts = 4;
        let hidden = 256;
        let ffn = 256;

        for kind in [WeightKind::F32, WeightKind::Q4K] {
            let (gate_raw, up_raw, down_raw) = match kind {
                WeightKind::F32 => (
                    synth_f32_bank(n_experts, ffn, hidden, 1),
                    synth_f32_bank(n_experts, ffn, hidden, 2),
                    synth_f32_bank(n_experts, hidden, ffn, 3),
                ),
                WeightKind::Q4K => (
                    synth_q4k_bank(n_experts, ffn, hidden, 1),
                    synth_q4k_bank(n_experts, ffn, hidden, 2),
                    synth_q4k_bank(n_experts, hidden, ffn, 3),
                ),
                _ => unreachable!(),
            };
            let gate = ExpertBank::new(kind, n_experts, ffn, hidden, &gate_raw).unwrap();
            let up = ExpertBank::new(kind, n_experts, ffn, hidden, &up_raw).unwrap();
            let down = ExpertBank::new(kind, n_experts, hidden, ffn, &down_raw).unwrap();

            let x0: Vec<f32> = (0..hidden).map(|i| (i as f32 * 0.05).sin()).collect();
            let x1: Vec<f32> = (0..hidden).map(|i| (i as f32 * 0.08).cos()).collect();
            let x2: Vec<f32> = (0..hidden).map(|i| (i as f32 * 0.11).sin() * 0.7).collect();

            let r0 = [Route { expert: 0, weight: 0.6 }, Route { expert: 2, weight: 0.4 }];
            let r1 = [Route { expert: 2, weight: 0.7 }, Route { expert: 3, weight: 0.3 }];
            let r2 = [Route { expert: 0, weight: 0.5 }, Route { expert: 3, weight: 0.5 }];

            let mut scratch = ExpertScratch::with_dims(hidden, ffn);
            let mut d0 = vec![0.0f32; hidden];
            let mut d1 = vec![0.0f32; hidden];
            let mut d2 = vec![0.0f32; hidden];
            run_routed_decode(gate, up, down, &r0, &x0, &mut scratch, &mut d0);
            run_routed_decode(gate, up, down, &r1, &x1, &mut scratch, &mut d1);
            run_routed_decode(gate, up, down, &r2, &x2, &mut scratch, &mut d2);

            // Re-run token 0 with the same scratch to verify zero stale-state leakage.
            let mut d0_repeat = vec![0.0f32; hidden];
            run_routed_decode(gate, up, down, &r0, &x0, &mut scratch, &mut d0_repeat);
            assert_eq!(d0, d0_repeat);

            let mut b0 = vec![0.0f32; hidden];
            let mut b1 = vec![0.0f32; hidden];
            let mut b2 = vec![0.0f32; hidden];
            run_routed_batch(
                gate,
                up,
                down,
                &[&r0, &r1, &r2],
                &[&x0, &x1, &x2],
                &mut [&mut b0, &mut b1, &mut b2],
            );

            for (dec, bat) in [(&d0, &b0), (&d1, &b1), (&d2, &b2)] {
                for i in 0..hidden {
                    assert!(
                        (dec[i] - bat[i]).abs() < 1e-4,
                        "kind={kind:?} i={i}: dec={} bat={}",
                        dec[i],
                        bat[i]
                    );
                }
            }
        }
    }
}
