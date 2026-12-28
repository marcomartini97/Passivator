//! Synthetic byte vocabulary and a routed model (Qwen 4) whose output is always B.
/// Width of a token and of an expert, and residual streams.
pub const W: usize = 32;
const STREAMS: usize = 4;
const LOW: usize = 8;
fn string(dst: &mut Vec<u8>, s: &str) {
    dst.extend((s.len() as u64).to_le_bytes());
    dst.extend(s.as_bytes());
}
pub fn bytes(alphabet: [char; 256]) -> Vec<u8> {
    let (mut tensors, mut payload, mut count) = (Vec::new(), Vec::new(), 0u64);
    let mut add = |name: &str, dims: &[usize], data: &[f32]| {
        assert_eq!(data.len(), dims.iter().product::<usize>(), "{name}");
        count += 1;
        let offset = payload.len() as u64;
        payload.extend(data.iter().flat_map(|v| v.to_le_bytes()));
        payload.resize(payload.len().next_multiple_of(32), 0);
        // Tensor record: name, rank, dimensions, type F32 (0), offset into the data.
        string(&mut tensors, name);
        tensors.extend((dims.len() as u32).to_le_bytes());
        tensors.extend(dims.iter().flat_map(|&dim| (dim as u64).to_le_bytes()));
        tensors.extend([0; 4]);
        tensors.extend(offset.to_le_bytes());
    };
    let wide = STREAMS * W;
    let first: Vec<f32> = (0..W).map(|i| if i == 0 { 1. } else { 0. }).collect();
    add("token_embd.weight", &[W, 258], &first.repeat(258));
    let mut head = vec![0.; W * 258];
    head[W * 66] = 40.;
    add("output.weight", &[W, 258], &head);
    let mut zeros = |name: &str, dims: &[usize]| add(name, dims, &vec![0.; dims.iter().product()]);
    // Each layer adds nothing, so the output sees only the embedding.
    for (name, rows) in [("output_hc_down", LOW), ("blk.0.hc_attn_down_inject", LOW + STREAMS), ("blk.0.hc_ffn_down_inject", LOW + STREAMS)] {
        zeros(&format!("{name}.weight"), &[wide, rows]);
    }
    for name in ["output_hc_up", "blk.0.hc_attn_up", "blk.0.hc_ffn_up"] {
        zeros(&format!("{name}.weight"), &[LOW, wide]);
    }
    // One head of queries, each with its gate, of keys and of values, and one of the index.
    for (name, rows) in [("attn_q", 2 * W), ("attn_k", W), ("attn_v", W), ("attn_output", W), ("indexer.q_proj", 16), ("indexer.k_proj", 16), ("ffn_gate_inp", 3)] {
        zeros(&format!("blk.0.{name}.weight"), &[W, rows]);
    }
    zeros("blk.0.ffn_gate_inp_shexp.weight", &[W]);
    for name in ["gate", "up", "down"] {
        zeros(&format!("blk.0.ffn_{name}_exps.weight"), &[W, W, 3]);
        zeros(&format!("blk.0.ffn_{name}_shexp.weight"), &[W, W]);
    }
    for (name, n) in [("output_hc_norm", wide), ("blk.0.hc_attn_norm", wide), ("blk.0.hc_ffn_norm", wide), ("blk.0.attn_q_norm", W),
        ("blk.0.attn_k_norm", W), ("blk.0.indexer.q_norm", 16), ("blk.0.indexer.k_norm", 16)] {
        add(&format!("{name}.weight"), &[n], &vec![1.; n]);
    }
    let (mut keys, mut entries) = (Vec::new(), 0u64);
    let mut key = |name: &str, kind: u32, value: &[u8]| {
        entries += 1;
        string(&mut keys, name);
        keys.extend(kind.to_le_bytes());
        keys.extend(value);
    };
    let text = |s: &str| {
        let mut b = Vec::new();
        string(&mut b, s);
        b
    };
    key("general.architecture", 8, &text("qwen4exp"));
    for (name, value) in [
        ("block_count", 1),
        ("context_length", 512),
        ("embedding_length", W),
        ("attention.head_count", 1),
        ("attention.head_count_kv", 1),
        ("attention.key_length", W),
        ("attention.indexer.head_count", 1),
        ("attention.indexer.key_length", 16),
        ("attention.indexer.top_k", 8),
        ("expert_count", 3),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", W),
        ("expert_shared_feed_forward_length", W),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 8),
        ("ssm.group_count", 1),
        ("ssm.time_step_rank", 1),
        ("ssm.inner_size", 16),
        ("rope.dimension_count", 8),
        ("hyper_connection.count", STREAMS),
        ("hyper_connection.low_rank", LOW),
    ] {
        key(&format!("qwen4exp.{name}"), 4, &(value as u32).to_le_bytes());
    }
    for (name, value) in [("rope.freq_base", 10000f32), ("attention.layer_norm_rms_epsilon", 1e-6)] {
        key(&format!("qwen4exp.{name}"), 6, &value.to_le_bytes());
    }
    for (name, value) in [("attention.recurrent_layers", 0i64), ("attention.compress_ratios", 4)] {
        let list = [&11u32.to_le_bytes()[..], &1u64.to_le_bytes(), &value.to_le_bytes()].concat();
        key(&format!("qwen4exp.{name}"), 9, &list);
    }
    key("tokenizer.ggml.eos_token_id", 4, &257u32.to_le_bytes());
    let mut tokens = [&8u32.to_le_bytes()[..], &258u64.to_le_bytes()].concat();
    alphabet.iter().for_each(|c| string(&mut tokens, &c.to_string()));
    ["<|im_start|>", "<|im_end|>"].iter().for_each(|t| string(&mut tokens, t));
    key("tokenizer.ggml.tokens", 9, &tokens);
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(count.to_le_bytes());
    b.extend(entries.to_le_bytes());
    b.extend(keys);
    b.extend(tensors);
    b.resize(b.len().next_multiple_of(32), 0);
    b.extend(payload);
    b
}
