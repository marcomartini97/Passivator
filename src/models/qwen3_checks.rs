use super::*;
use crate::generation::generate;
use std::io::Cursor;

fn string(dst: &mut Vec<u8>, s: &str) {
    dst.extend((s.len() as u64).to_le_bytes());
    dst.extend(s.as_bytes());
}
// A two-layer, tied-weight model. An identity attention path and a zero
// feed-forward update preserve the active basis direction on repeated tokens.
fn fixture() -> Vec<u8> {
    model_bytes(false)
}
fn model_bytes(untied: bool) -> Vec<u8> {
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
    let eye: Vec<_> = (0..16).map(|i| if i % 5 == 0 { 1. } else { 0. }).collect();
    add("token_embd.weight", &[4, 4], &eye);
    let small: Vec<_> = eye.iter().map(|x| x * 0.125).collect();
    if untied {
        // Rotate the rows so token 0 produces 1, then 2, then EOS.
        let mut head = eye.clone();
        head.rotate_right(4);
        add("output.weight", &[4, 4], &head);
    }
    add("output_norm.weight", &[4], &[1.; 4]);
    for i in 0..2 {
        for name in ["attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm"] {
            add(&format!("blk.{i}.{name}.weight"), &[4], &[1.; 4]);
        }
        for name in [
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ] {
            add(
                &format!("blk.{i}.{name}.weight"),
                &[4, 4],
                match name {
                    "attn_output" | "ffn_down" if untied => &small,
                    "ffn_down" => &[0.; 16],
                    _ => &eye,
                },
            );
        }
    }
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(count.to_le_bytes());
    b.extend(11u64.to_le_bytes());
    string(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    string(&mut b, "qwen3");
    for (name, value) in [
        ("block_count", 2u32),
        ("context_length", 10),
        ("embedding_length", 4),
        ("feed_forward_length", 4),
        ("attention.head_count", 1),
        ("attention.head_count_kv", 1),
    ] {
        string(&mut b, &format!("qwen3.{name}"));
        b.extend(4u32.to_le_bytes());
        b.extend(value.to_le_bytes());
    }
    for (name, value) in [
        ("rope.freq_base", 10000f32),
        ("attention.layer_norm_rms_epsilon", 1e-6),
    ] {
        string(&mut b, &format!("qwen3.{name}"));
        b.extend(6u32.to_le_bytes());
        b.extend(value.to_le_bytes());
    }
    string(&mut b, "tokenizer.ggml.eos_token_id");
    b.extend(4u32.to_le_bytes());
    b.extend(3u32.to_le_bytes());
    string(&mut b, "tokenizer.ggml.tokens");
    b.extend(9u32.to_le_bytes());
    b.extend(8u32.to_le_bytes());
    b.extend(4u64.to_le_bytes());
    for token in ["A", "B", "C", "<eos>"] {
        string(&mut b, token);
    }
    b.extend(tensors);
    b.resize(b.len().next_multiple_of(32), 0);
    b.extend(payload);
    b
}
#[test]
fn metadata() {
    let (model, meta) = gguf::read_with_metadata(Cursor::new(fixture())).unwrap();
    assert_eq!(model.tensors.len(), 24);
    assert_eq!(meta.integers["qwen3.block_count"], 2);
    assert_eq!(meta.tokens[3], "<eos>");
}
#[test]
fn rotated_tensors_are_refused() {
    // The fixture, with the keys of a rotation in front of its own.
    let read = |name: &str| {
        let mut keys = Vec::new();
        for (key, value) in [("version", 1u32), ("block_size", 4)] {
            string(&mut keys, &format!("prism.hadamard.{key}"));
            keys.extend(4u32.to_le_bytes());
            keys.extend(value.to_le_bytes());
        }
        string(&mut keys, "prism.hadamard.sign_mode");
        keys.extend(8u32.to_le_bytes());
        string(&mut keys, "identity");
        string(&mut keys, "prism.hadamard.weight_names");
        keys.extend(9u32.to_le_bytes());
        keys.extend(8u32.to_le_bytes());
        keys.extend(1u64.to_le_bytes());
        string(&mut keys, name);
        // Keeps the payload aligned.
        string(&mut keys, "pad");
        keys.extend(8u32.to_le_bytes());
        let pad = (keys.len() + 8).next_multiple_of(32) - keys.len() - 8;
        string(&mut keys, &" ".repeat(pad));
        let mut b = fixture();
        b[16..24].copy_from_slice(&16u64.to_le_bytes());
        b.splice(24..24, keys);
        gguf::read(Cursor::new(b)).unwrap()
    };
    let error = ensure_plain(&read("blk.1.ffn_up.weight")).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("rotated tensor blk.1.ffn_up.weight")
    );
    assert!(ensure_plain(&read("in another file")).is_ok());
}
#[test]
#[ignore = "requires NVIDIA GPU"]
fn generate_from_gguf() {
    let e = Engine::new(0).unwrap();
    let m = Qwen3::load(&e, Cursor::new(fixture())).unwrap();
    assert_eq!(m.decode(&[0, 1, 2]).as_deref(), Some("ABC"));
    let start = e.stats();
    assert_eq!(
        generate(&m, &[2, 2], 4, Sampling::default()).unwrap(),
        [2; 4]
    );
    assert_eq!(e.stats().downloaded - start.downloaded, 16);
    assert_eq!(e.stats().uploaded, start.uploaded);
    assert!(
        generate(&m, &[3], 4, Sampling::default())
            .unwrap()
            .is_empty()
    );
    assert!(generate(&m, &[1], 11, Sampling::default()).is_err());
    let mut s = m.sequence(2).unwrap();
    assert!(m.step(&mut s, 4, None).is_err());
    assert!(
        m.step(
            &mut s,
            0,
            Some(Sampling {
                temperature: -1.,
                seed: 0
            })
        )
        .is_err()
    );
    assert_eq!(s.position(), 0);
    assert_eq!(
        m.step(&mut s, 1, Some(Sampling::default())).unwrap(),
        Some(1)
    );
    s.reset();
    assert_eq!(s.position(), 0);
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn separate_head_advances_and_stops() {
    let e = Engine::new(0).unwrap();
    let m = Qwen3::load(&e, Cursor::new(model_bytes(true))).unwrap();
    let tokens = generate(&m, &[0], 8, Sampling::default()).unwrap();
    assert_eq!(tokens, [1, 2]);
    assert_eq!(m.decode(&tokens).as_deref(), Some("BC"));
    let other = Qwen3::load(&e, Cursor::new(fixture())).unwrap();
    let mut state = other.sequence(3).unwrap();
    assert!(m.step(&mut state, 0, None).is_err());
    assert_eq!(state.position(), 0);
}
