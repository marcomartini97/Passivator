//! GGUF tensor names and packed layouts for the text backbone.
use super::*;
use crate::{
    engine::{
        compute::{Raw, bad as invalid},
        source::Source,
    },
    shards::Shards,
};

struct File {
    s: Shards,
    offsets: HashMap<usize, usize>,
    total: usize,
}

/// Whether it is the model that this code is for.
pub(super) fn check(s: &Shards) -> Result<()> {
    if s.architecture != "hy_v4_flash"
        || s.int("block_count")? != 42
        || s.int("embedding_length")? != D
        || s.int("vocab_size")? != VOCAB as usize
        || s.int("expert_count")? != 512
        || s.int("expert_used_count")? != 16
        || s.list("attention.head_count")?
            .iter()
            .copied()
            .ne((0..42).map(|i| if indexed_layer(i) { 32 } else { 64 }))
    {
        return Err(invalid("unsupported Hy4.1 Flash configuration"));
    }
    Ok(())
}

impl<C: Compute> Hy41<C> {
    pub(super) fn gguf(
        root: &Path,
        device: C,
        ram: usize,
        budget: usize,
        formats: (Format, Format),
    ) -> Result<Self> {
        let s = Shards::open(root)?;
        check(&s)?;
        let mut offsets = HashMap::new();
        let mut sizes = HashMap::new();
        let mut hashes = HashMap::new();
        let mut total = 0usize;
        let layers = s.list("ple.layers")?;
        let lengths = s.list("ple.head_vocab_sizes")?;
        let starts = s.list("ple.head_offsets")?;
        let multipliers = s.list("ple.layer_multipliers")?;
        if layers.len() * 16 != lengths.len()
            || lengths.len() != starts.len()
            || multipliers.len() != layers.len() * 3
        {
            return Err(bad());
        }
        for (j, &layer) in layers.iter().enumerate() {
            let i = layer as usize;
            if i >= 42 || offsets.insert(i, total).is_some() {
                return Err(bad());
            }
            let mut group = [0; 16];
            for (h, size) in group.iter_mut().enumerate() {
                let p = j * 16 + h;
                if lengths[p] <= 0 || starts[p] != total as i64 {
                    return Err(bad());
                }
                *size = lengths[p] as u64;
                total = total.checked_add(*size as usize).ok_or_else(bad)?;
            }
            sizes.insert(i, group);
            hashes.insert(i, std::array::from_fn(|h| multipliers[j * 3 + h] as u64));
        }
        s.place("per_layer_token_embd.weight", &[96, total])?;
        let map = s.list("engram.token_map")?;
        if map.len() != VOCAB as usize || map.iter().any(|&v| !(0..VOCAB as i64).contains(&v)) {
            return Err(bad());
        }
        let table = map.iter().map(|&v| v as u64).collect();
        let (places, r) = resident::places(&s)?;
        let files = s.paths.iter().map(|p| p.as_path()).collect::<Vec<_>>();
        let dense = (ram / 3).min(3 << 30);
        let mut experts = Experts::streamed(&s.architecture, &files, places, r, ram - dense)?;
        let budget = device.place_streamed(&mut experts, budget)?;
        let mut packed_kv = [false; 42];
        for (i, packed) in packed_kv.iter_mut().enumerate() {
            *packed = s.place_of(&format!("blk.{i}.attn_k_b.weight"))?.1.kind == 8;
        }
        let w = Weights::new(File { s, offsets, total }, device, dense, budget);
        // Keep the expensive transposes ahead of ordinary streaming weights.
        let mut left = budget;
        for (i, &packed) in packed_kv.iter().enumerate() {
            let heads = if indexed_layer(i) { 32 } else { 64 };
            let (projection, rows, bytes) = if packed {
                ("k_b_proj", heads * 192, 512 / 32 * 34)
            } else {
                ("kv_b_proj", heads * 448, 512 * 4)
            };
            let Some(rest) = left.checked_sub(rows * bytes) else {
                continue;
            };
            w.matrix(
                &format!("model.layers.{i}.self_attn.{projection}.weight"),
                &[rows as u64, 512],
                None,
            )?;
            left = rest;
        }
        if left >= VOCAB as usize * D * 2 {
            w.matrix("lm_head.weight", &[VOCAB, D as u64], None)?;
        }
        Ok(Self {
            w,
            sizes,
            formats,
            packed: Some(Packed {
                packed_kv,
                experts: std::cell::RefCell::new(experts),
                table,
                hashes,
            }),
        })
    }
}
impl Source for File {
    fn integers(&self, _: &str, _: u64) -> Result<Vec<i32>> {
        Err(invalid("no integer tensor"))
    }
    fn load(&self, name: &str, shape: &[u64], index: Option<usize>) -> Result<Raw> {
        let dims = shape.iter().rev().map(|&n| n as usize).collect::<Vec<_>>();
        let get = |key: &str| match index {
            Some(i) => self.s.slices(key, &dims, i, 1),
            None => self.s.raw(key, &dims),
        };
        let Some(layer) = name.strip_prefix("model.layers.") else {
            return get(match name {
                "model.embed_tokens.weight" => "token_embd.weight",
                "model.norm.weight" => "output_norm.weight",
                "lm_head.weight" => "output.weight",
                "model.hc_head.hc_head_base" => "output_hc_base.weight",
                "model.hc_head.hc_head_scale" => "output_hc_scale.weight",
                "model.hc_head.hc_head_fn" => "output_hc_fn.weight",
                _ => return Err(invalid(name)),
            });
        };
        let (num, key) = layer.split_once('.').ok_or_else(bad)?;
        let i: usize = num.parse().map_err(|_| bad())?;
        let full = |n: &str| format!("blk.{i}.{n}.weight");
        let key = key.strip_suffix(".weight").unwrap_or(key);
        if key == "self_attn.k_b_proj" {
            return self
                .s
                .transpose_q8(&full("attn_k_b"), dims[1] / 192, dims[0], 192);
        }
        if key == "self_attn.v_b_proj" {
            let mut raw = self
                .s
                .raw(&full("attn_v_b"), &[dims[0], 256, dims[1] / 256])?;
            raw.dims = vec![dims[0] as u64, dims[1] as u64];
            return Ok(raw);
        }
        if key == "self_attn.kv_b_proj" {
            return self.s.join_kv(
                &full("attn_k_b"),
                &full("attn_v_b"),
                if indexed_layer(i) { 32 } else { 64 },
                512,
                192,
                256,
            );
        }
        if let Some(key) = key.strip_prefix("engram_layer.") {
            let head = |n: &str| n.parse::<usize>().map_err(|_| bad());
            let slice = |k: &str, width, n, h| self.s.slices(&full(k), &[width, n], h, 1);
            return match key {
                "multi_head_embedding.embedding" => self.s.slices(
                    "per_layer_token_embd.weight",
                    &[96, self.total],
                    self.offsets.get(&i).ok_or_else(bad)? + index.ok_or_else(bad)?,
                    1,
                ),
                "unified_pre_gamma" => get(&full("engram_pre_gamma")),
                "lookup_per_head_norms" => get(&full("engram_lookup_norm")),
                "kv" => get(&full("engram_kv")),
                "kv.bias" => self.s.raw(&full("engram_kv_b"), &[D, 5]),
                _ => {
                    let (field, h) = key.split_once('.').ok_or_else(bad)?;
                    match field {
                        "unified_per_hc_scales" => slice("engram_hc_scale", D, 4, head(h)?),
                        // The exporter folds the two RMS gains into one dot-product gain.
                        "norm_query" => slice("engram_gate", D, 4, head(h)?),
                        "norm_key" => Ok(Raw {
                            kind: 0,
                            dims: vec![D as u64],
                            data: 1f32.to_le_bytes().repeat(D),
                        }),
                        _ => Err(invalid(name)),
                    }
                }
            };
        }
        let n = match key {
            "input_layernorm" => "attn_norm",
            "post_attention_layernorm" => "ffn_norm",
            "hc_attn_layer.hc_pre.hc_base" => "hc_attn_base",
            "hc_attn_layer.hc_pre.hc_fn" => "hc_attn_fn",
            "hc_attn_layer.hc_pre.hc_scale" => "hc_attn_scale",
            "hc_mlp_layer.hc_pre.hc_base" => "hc_ffn_base",
            "hc_mlp_layer.hc_pre.hc_fn" => "hc_ffn_fn",
            "hc_mlp_layer.hc_pre.hc_scale" => "hc_ffn_scale",
            "self_attn.q_a_layernorm" => "attn_q_a_norm",
            "self_attn.q_a_proj" => "attn_q_a",
            "self_attn.q_b_proj" => "attn_q_b",
            "self_attn.kv_a_proj_with_mqa" => "attn_kv_a_mqa",
            "self_attn.kv_a_layernorm" => "attn_kv_a_norm",
            "self_attn.learnable_sink_param" => "attn_sinks",
            "self_attn.linear_gate" => "attn_gate",
            "self_attn.o_proj" => "attn_output",
            "self_attn.post_proj_norm" => "post_attention_norm",
            "self_attn.compressed_indexer.token_key_norm" => "indexer.k_norm",
            "self_attn.compressed_indexer.token_key_projection" => "indexer.attn_k",
            "self_attn.compressed_indexer.key_value_projection" => "indexer_compressor_value",
            "self_attn.compressed_indexer.key_gate_projection" => "indexer_compressor_gate",
            "self_attn.compressed_indexer.intra_group_ape" => "indexer_compressor_ape",
            "self_attn.compressed_indexer.key_norm" => "indexer_compressor_norm",
            "self_attn.compressed_indexer.query_projection" => "indexer.attn_q_b",
            "self_attn.compressed_indexer.head_weight_projection" => "indexer.proj",
            "mlp.gate" => "ffn_gate_inp",
            "mlp.gate.e_score_correction_bias" => return get(&format!("blk.{i}.exp_probs_b.bias")),
            "mlp.routed_expert_down_proj" => "ffn_routed_down",
            "mlp.routed_expert_up_proj" => "ffn_routed_up",
            "mlp.gate_proj" => "ffn_gate",
            "mlp.up_proj" => "ffn_up",
            "mlp.down_proj" => "ffn_down",
            "mlp.shared_experts.gate_proj" => "ffn_gate_shexp",
            "mlp.shared_experts.up_proj" => "ffn_up_shexp",
            "mlp.shared_experts.down_proj" => "ffn_down_shexp",
            "mlp.post_fc2_norm" | "mlp.combine_output_norm" => "post_ffw_norm",
            _ => return Err(invalid(name)),
        };
        get(&full(n))
    }
}
