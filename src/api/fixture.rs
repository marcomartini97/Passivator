//! Synthetic byte vocabulary and routed model with a deterministic B output.
fn string(dst: &mut Vec<u8>, s: &str) {
    dst.extend((s.len() as u64).to_le_bytes());
    dst.extend(s.as_bytes());
}
pub fn bytes() -> Vec<u8> {
    let mut tensors = Vec::new();
    let mut payload = Vec::new();
    let mut count = 0u64;
    let mut add = |name: &str, dims: &[u64], data: &[f32]| {
        count += 1;
        let offset = payload.len() as u64;
        for value in data {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        payload.resize(payload.len().next_multiple_of(32), 0);
        // Tensor record: name, rank, dimensions, type F32 (0), offset into the data.
        string(&mut tensors, name);
        tensors.extend((dims.len() as u32).to_le_bytes());
        tensors.extend(dims.iter().flat_map(|dim| dim.to_le_bytes()));
        tensors.extend([0; 4]);
        tensors.extend(offset.to_le_bytes());
    };
    add(
        "token_embd.weight",
        &[4, 258],
        &[1., 0., 0., 0.].repeat(258),
    );
    let mut head = vec![0.; 4 * 258];
    head[4 * 66] = 40.;
    add("output.weight", &[4, 258], &head);
    add("output_norm.weight", &[4], &[1.; 4]);
    for name in ["attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm"] {
        add(&format!("blk.0.{name}.weight"), &[4], &[1.; 4]);
    }
    for name in ["attn_q", "attn_k", "attn_v", "attn_output"] {
        add(&format!("blk.0.{name}.weight"), &[4, 4], &[0.; 16]);
    }
    add("blk.0.ffn_gate_inp.weight", &[4, 3], &[0.; 12]);
    for name in ["gate", "up", "down"] {
        add(
            &format!("blk.0.ffn_{name}_exps.weight"),
            &[4, 4, 3],
            &[0.; 48],
        );
    }
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(count.to_le_bytes());
    b.extend(13u64.to_le_bytes());
    string(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    string(&mut b, "qwen3moe");
    for (name, value) in [
        ("block_count", 1u32),
        ("context_length", 512),
        ("embedding_length", 4),
        ("expert_count", 3),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", 4),
        ("attention.head_count", 1),
        ("attention.head_count_kv", 1),
    ] {
        string(&mut b, &format!("qwen3moe.{name}"));
        b.extend(4u32.to_le_bytes());
        b.extend(value.to_le_bytes());
    }
    for (name, value) in [
        ("rope.freq_base", 10000f32),
        ("attention.layer_norm_rms_epsilon", 1e-6),
    ] {
        string(&mut b, &format!("qwen3moe.{name}"));
        b.extend(6u32.to_le_bytes());
        b.extend(value.to_le_bytes());
    }
    string(&mut b, "tokenizer.ggml.eos_token_id");
    b.extend(4u32.to_le_bytes());
    b.extend(257u32.to_le_bytes());
    string(&mut b, "tokenizer.ggml.tokens");
    b.extend(9u32.to_le_bytes());
    b.extend(8u32.to_le_bytes());
    b.extend(258u64.to_le_bytes());
    for c in crate::tokenizer::alphabet() {
        string(&mut b, &c.to_string());
    }
    for token in ["<|im_start|>", "<|im_end|>"] {
        string(&mut b, token);
    }
    b.extend(tensors);
    b.resize(b.len().next_multiple_of(32), 0);
    b.extend(payload);
    b
}
