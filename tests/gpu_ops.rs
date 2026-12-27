//! GPU row operations through the public API, against sums computed here. Inputs are synthetic.
//! Run with `cargo test --test gpu_ops -- --ignored`.
#![cfg(backend = "cuda")]
use passivator::gguf::Tensor;
use passivator::gpu::{Engine, Transform, attention, multiply, transform};
use std::io::Cursor;

const WIDTH: usize = 6;
const ROWS: usize = 5;

fn values(len: usize, stream: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * 37 + stream * 11) % 41) as f32 / 16.0 - 1.25)
        .collect()
}

fn close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() < 1e-4, "value {i}: {g} != {w}");
    }
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn rms_norm_scales_each_row() {
    let (x, gain, epsilon) = (values(WIDTH * ROWS, 1), values(WIDTH, 2), 1e-5);
    let want: Vec<f32> = x
        .chunks(WIDTH)
        .flat_map(|row| {
            let mean = row.iter().map(|v| v * v).sum::<f32>() / WIDTH as f32;
            let scale = (mean + epsilon).sqrt().recip();
            row.iter().zip(&gain).map(move |(v, g)| v * scale * g)
        })
        .collect();
    let gain = &gain;
    close(
        &transform(&x, WIDTH, Transform::RmsNorm { gain, epsilon }).unwrap(),
        &want,
    );
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn rope_turns_adjacent_pairs() {
    let x = values(WIDTH * ROWS, 3);
    let angles = [0.0f32, 0.7, -1.9];
    let want: Vec<f32> = x
        .chunks(2)
        .enumerate()
        .flat_map(|(i, p)| {
            let (sin, cos) = angles[i % angles.len()].sin_cos();
            [p[0] * cos - p[1] * sin, p[0] * sin + p[1] * cos]
        })
        .collect();
    let angles = &angles;
    close(
        &transform(&x, WIDTH, Transform::Rope { angles }).unwrap(),
        &want,
    );
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn swiglu_and_add_on_one_engine() {
    let (x, up) = (values(WIDTH * ROWS, 4), values(WIDTH * ROWS, 5));
    let gated: Vec<f32> = x
        .iter()
        .zip(&up)
        .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
        .collect();
    let summed: Vec<f32> = gated.iter().zip(&x).map(|(a, b)| a + b).collect();
    let engine = Engine::new(0).unwrap();
    let (gate, up) = (engine.upload(&x).unwrap(), engine.upload(&up).unwrap());
    // Twice on the same inputs: neither is written to.
    for _ in 0..2 {
        let out = engine.swiglu(&gate, &up).unwrap();
        close(&engine.download(&out).unwrap(), &gated);
        let out = engine.add(&out, &gate).unwrap();
        close(&engine.download(&out).unwrap(), &summed);
    }
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn matrix_times_vector() {
    let (matrix, x) = (values(WIDTH * ROWS, 6), values(WIDTH, 7));
    let bytes: Vec<u8> = matrix.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tensor = Tensor {
        name: "matrix".into(),
        dims: vec![WIDTH as u64, ROWS as u64],
        kind: 0,
        offset: 0,
        bytes: bytes.len() as u64,
    };
    let want: Vec<f32> = matrix
        .chunks(WIDTH)
        .map(|row| row.iter().zip(&x).map(|(a, b)| a * b).sum())
        .collect();
    close(
        &multiply(&mut Cursor::new(bytes), &tensor, &x).unwrap(),
        &want,
    );
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn attention_weighs_values_by_softmax() {
    let (heads, tokens) = (2, 4);
    let query = values(heads * WIDTH, 8);
    let keys = values(heads * tokens * WIDTH, 9);
    let held = values(heads * tokens * WIDTH, 10);
    let mut want = vec![0.0; heads * WIDTH];
    for h in 0..heads {
        let q = &query[h * WIDTH..][..WIDTH];
        let row = |t: usize| (h * tokens + t) * WIDTH;
        let scores: Vec<f32> = (0..tokens)
            .map(|t| {
                let dot: f32 = q.iter().zip(&keys[row(t)..]).map(|(a, b)| a * b).sum();
                (dot / (WIDTH as f32).sqrt()).exp()
            })
            .collect();
        let total: f32 = scores.iter().sum();
        for (t, score) in scores.iter().enumerate() {
            for (out, v) in want[h * WIDTH..][..WIDTH].iter_mut().zip(&held[row(t)..]) {
                *out += score / total * v;
            }
        }
    }
    close(&attention(&query, &keys, &held, WIDTH).unwrap(), &want);
}
