use super::standard::Map;
use crate::gguf::Model;
use super::*;
use crate::gguf::Tensor;
use std::io::{self, Cursor};
fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= 3e-5 * (1. + b.abs()),
            "index {i}: got {a}, expected {b}"
        );
    }
}

#[test]
fn rejects_shapes_before_opening_the_driver() {
    assert!(attention(&[1.; 257], &[0.; 257], &[1.; 257], 257).is_err());
    assert!(attention(&[0.; 4], &[1.; 8], &[1.; 7], 4).is_err());
    assert!(transform(&[0.; 3], 3, Transform::Rope { angles: &[0.] }).is_err());
    assert!(transform(&[0.; 4], 0, Transform::SwiGlu { up: &[] }).is_err());
    let t = Tensor {
        name: "short".into(),
        kind: 12,
        dims: vec![256, 1],
        bytes: 143,
        offset: 0,
    };
    assert!(multiply(&mut Cursor::new([]), &t, &[0.; 256]).is_err());
}

// Construct encoded planes from known integers. The reference consumes only
// the original coefficients and codes, never the serialized buffer.
fn block(kind: u32, seed: usize, bytes: &mut Vec<u8>, plain: &mut Vec<f32>) {
    let half = if seed.is_multiple_of(2) {
        0x3800u16
    } else {
        0xb800u16
    };
    let d = if seed.is_multiple_of(2) { 0.5 } else { -0.5 };
    let code = |i: usize| ((i * 37 + seed * 19 + i / 11) % 256) as u8;
    if kind == 8 {
        bytes.extend(half.to_le_bytes());
        for i in 0..32 {
            bytes.push(code(i));
            plain.push(d * code(i) as i8 as f32);
        }
    } else if kind == 14 {
        for start in [0, 128] {
            for i in start..start + 64 {
                bytes.push(code(i) & 15 | code(i + 64) << 4);
            }
        }
        for start in [0, 128] {
            for i in start..start + 32 {
                bytes.push(
                    (0..4).fold(0, |bits, j| bits | ((code(i + 32 * j) >> 4) & 3) << (2 * j)),
                );
            }
        }
        for group in 0..16 {
            let s = group as i8 - 9;
            bytes.push(s as u8);
            for j in 0..16 {
                plain.push(d * s as f32 * ((code(group * 16 + j) & 63) as f32 - 32.));
            }
        }
        bytes.extend(half.to_le_bytes());
    } else {
        bytes.extend(half.to_le_bytes());
        bytes.extend(0x3400u16.to_le_bytes());
        let sc = [2u8, 63, 18, 0, 49, 21, 32, 15];
        let min = [44u8, 8, 0, 63, 25, 11, 62, 35];
        for vals in [sc, min] {
            for i in 0..4 {
                bytes.push(vals[i] | (vals[i + 4] / 16) << 6);
            }
        }
        for i in 4..8 {
            bytes.push((sc[i] % 16) | (min[i] << 4));
        }
        if kind == 13 {
            for i in 0..32 {
                bytes.push((0..8).fold(0, |bits, j| bits | ((code(i + 32 * j) >> 4) & 1) << j));
            }
        }
        for start in (0..256).step_by(64) {
            for i in start..start + 32 {
                bytes.push(code(i) & 15 | code(i + 32) << 4);
            }
        }
        for i in 0..256 {
            let q = code(i) % if kind == 12 { 16 } else { 32 };
            plain.push(d * sc[i / 32] as f32 * q as f32 - 0.25 * min[i / 32] as f32);
        }
    }
}

#[test]
#[ignore = "requires GPU"]
fn packed_products() {
    for kind in [8, 12, 13, 14] {
        let mut data = vec![0; 64];
        let mut plain = vec![];
        for seed in 0..6 {
            block(kind, seed, &mut data, &mut plain);
        }
        let width = plain.len() / 3;
        let t = Tensor {
            name: "weights".into(),
            kind,
            dims: vec![width as u64, 3],
            offset: 64,
            bytes: data.len() as u64 - 64,
        };
        let x: Vec<_> = (0..width).map(|i| (i % 13) as f32 - 6.).collect();
        let expected: Vec<f32> = plain
            .chunks(width)
            .map(|r| r.iter().zip(&x).map(|(a, b)| a * b).sum())
            .collect();
        let result = multiply(&mut Cursor::new(data), &t, &x).unwrap();
        // One row for packed weights is rounded to eight bits.
        for ((a, b), r) in result.iter().zip(&expected).zip(plain.chunks(width)) {
            let size = r.iter().zip(&x).map(|(a, b)| (a * b).powi(2)).sum::<f32>().sqrt();
            assert!((a - b).abs() < 0.02 * size, "type {kind}: {a}, not {b}");
        }
    }
}

#[test]
#[ignore = "requires GPU"]
fn row_math() {
    let width = 70;
    let x: Vec<_> = (0..width * 3).map(|i| (i as f32 - 70.) / 13.).collect();
    let gain = &x[..width];
    let eps = 1e-5;
    let mut expected = vec![];
    for row in x.chunks(width) {
        let norm = (eps + row.iter().map(|a| a * a).sum::<f32>() / width as f32).sqrt();
        expected.extend(row.iter().zip(gain).map(|(v, g)| v * g / norm));
    }
    close(
        &transform(&x, width, Transform::RmsNorm { gain, epsilon: eps }).unwrap(),
        &expected,
    );
    let angles = &gain[..width / 2];
    expected.clear();
    for (i, pair) in x.as_chunks::<2>().0.iter().enumerate() {
        let (s, c) = angles[i % angles.len()].sin_cos();
        expected.extend([c * pair[0] - s * pair[1], s * pair[0] + c * pair[1]]);
    }
    close(
        &transform(&x, width, Transform::Rope { angles }).unwrap(),
        &expected,
    );
    let up: Vec<_> = x.iter().rev().copied().collect();
    expected = x
        .iter()
        .zip(&up)
        .map(|(a, b)| a * b / (1. + (-a).exp()))
        .collect();
    close(
        &transform(&x, width, Transform::SwiGlu { up: &up }).unwrap(),
        &expected,
    );
}

#[test]
#[ignore = "requires GPU"]
fn online_attention() {
    for width in [1, 37, 128, 256] {
        let tokens = 9;
        let q: Vec<_> = (0..2 * width).map(|i| (i % 7) as f32 - 2.).collect();
        let k: Vec<_> = (0..q.len() * tokens)
            .map(|i| (i % 11) as f32 / 7. + if i / width == 4 { 100. } else { 0. })
            .collect();
        let v: Vec<_> = (0..k.len()).map(|i| (i % 23) as f32 / 11.).collect();
        let mut expected = vec![];
        for (h, query) in q.chunks(width).enumerate() {
            let start = h * tokens * width;
            let mut scores: Vec<f64> = k[start..start + tokens * width]
                .chunks(width)
                .map(|row| {
                    row.iter()
                        .zip(query)
                        .map(|(&a, &b)| a as f64 * b as f64)
                        .sum::<f64>()
                        / (width as f64).sqrt()
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for s in &mut scores {
                *s = (*s - max).exp();
            }
            for j in 0..width {
                expected.push(
                    (scores
                        .iter()
                        .enumerate()
                        .map(|(i, s)| s * v[start + i * width + j] as f64)
                        .sum::<f64>()
                        / scores.iter().sum::<f64>()) as f32,
                );
            }
        }
        close(&attention(&q, &k, &v, width).unwrap(), &expected);
    }
}

#[test]
#[ignore = "requires GPU"]
fn resident_feed_forward() {
    let mut data = Vec::new();
    let mut matrix = |rows: usize, kind: u32| {
        let offset = data.len();
        let mut weights = vec![];
        for seed in 0..rows {
            block(kind, seed, &mut data, &mut weights);
        }
        let cols = weights.len() / rows;
        (
            Tensor {
                name: "ffn".into(),
                kind,
                dims: vec![cols as u64, rows as u64],
                offset: offset as u64,
                bytes: (data.len() - offset) as u64,
            },
            weights,
        )
    };
    let (gate, g) = matrix(32, 12);
    let (up, u) = matrix(32, 14);
    let (down, d) = matrix(3, 8);
    let input: Vec<_> = (0..256).map(|i| (i % 5) as f32 / 65536.).collect();
    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }
    let hidden: Vec<_> = g
        .chunks(256)
        .zip(u.chunks(256))
        .map(|(l, r)| {
            let v = dot(l, &input);
            v / (1. + (-v).exp()) * dot(r, &input)
        })
        .collect();
    let expected: Vec<_> = d.chunks(32).map(|row| dot(row, &hidden)).collect();
    let actual = feed_forward(&mut Cursor::new(data), &gate, &up, &down, &input).unwrap();
    // The rows are rounded to eight bits before each product.
    for (a, b) in actual.iter().zip(&expected) {
        assert!(actual.len() == 3 && (a - b).abs() < 0.01 * b.abs(), "{a}, not {b}");
    }
}

#[test]
#[ignore = "requires GPU"]
fn cache_isolation_and_gqa() {
    let e = Engine::new(0).unwrap();
    let mut cache = e.kv_cache(2, 2, 2).unwrap();
    let q = e.upload(&[0.; 8]).unwrap();
    let k = e.upload(&[1.; 4]).unwrap();
    let v1 = e.upload(&[1., 3., 5., 7.]).unwrap();
    let v2 = e.upload(&[3., 5., 7., 9.]).unwrap();
    let bad = e.upload(&[1.]).unwrap();
    assert!(cache.attend(&q).is_err());
    assert!(cache.append(&k, &bad).is_err());
    assert_eq!(cache.tokens(), 0);
    cache.append(&k, &v1).unwrap();
    assert!(cache.attend(&bad).is_err());
    cache.append(&k, &v2).unwrap();
    assert!(cache.append(&k, &v1).is_err());
    let out = cache.attend(&q).unwrap();
    assert_eq!(e.stats().downloaded, 0);
    close(
        &e.download(&out).unwrap(),
        &[2., 4., 2., 4., 6., 8., 6., 8.],
    );
    cache.reset();
    cache.append(&k, &v2).unwrap();
    close(
        &e.download(&cache.attend(&q).unwrap()).unwrap(),
        &[3., 5., 3., 5., 7., 9., 7., 9.],
    );
}

#[test]
#[ignore = "requires GPU"]
fn causal_steps_with_shared_weights() {
    let e = Engine::new(0).unwrap();
    let data: Vec<_> = [1f32, 0., 0., 1.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let t = Tensor {
        name: "identity".into(),
        kind: 0,
        dims: vec![2, 2],
        offset: 0,
        bytes: 16,
    };
    let weight = e.load(&mut Cursor::new(data), &t).unwrap();
    let linear = || Linear::new(weight.clone()).unwrap();
    let layer = SelfAttention {
        query: linear(),
        key: linear(),
        value: linear(),
        output: linear(),
        frequencies: Some(e.upload(&[std::f32::consts::FRAC_PI_2]).unwrap()),
    };
    let mut a = e.kv_cache(1, 2, 2).unwrap();
    let mut b = e.kv_cache(1, 2, 2).unwrap();
    let x = e.upload(&[1., 0.]).unwrap();
    let y = e.upload(&[0., 1.]).unwrap();
    let before = e.stats();
    let first = layer.step(&mut a, &x).unwrap();
    let second = layer.step(&mut a, &y).unwrap();
    let independent = layer.step(&mut b, &y).unwrap();
    assert_eq!(e.stats().uploaded, before.uploaded);
    assert_eq!(e.stats().downloaded, 0);
    assert!(layer.step(&mut a, &x).is_err());
    assert_eq!(b.tokens(), 1);
    close(&e.download(&first).unwrap(), &[1., 0.]);
    close(&e.download(&independent).unwrap(), &[0., 1.]);
    let p = 1. / (1. + std::f32::consts::SQRT_2.exp());
    close(&e.download(&second).unwrap(), &[p, 1. - p]);
}

#[test]
#[ignore = "requires GPU"]
fn staging_ring_preserves_multiple_chunks() {
    let e = Engine::new(0).unwrap();
    let x: Vec<_> = (0..(2 << 20) + 17).map(|i| i as f32).collect();
    let uploaded = e.upload(&x).unwrap();
    assert_eq!(e.download(&uploaded).unwrap(), x);
}

#[test]
#[ignore = "requires GPU"]
fn decoder_accepts_alternate_layer_and_rolls_back() {
    struct Identity;
    impl Layer for Identity {
        fn forward(&self, _: &Engine, x: &Vector) -> io::Result<Vector> {
            Ok(x.clone())
        }
    }
    let e = Engine::new(0).unwrap();
    let data: Vec<_> = [1f32, 0., 0., 1.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let weight = e
        .load(
            &mut Cursor::new(data),
            &Tensor {
                name: "unit".into(),
                kind: 0,
                dims: vec![2, 2],
                offset: 0,
                bytes: 16,
            },
        )
        .unwrap();
    let linear = || Linear::new(weight.clone()).unwrap();
    let mut block = DecoderBlock {
        before_attention: RmsNorm {
            gain: e.upload(&[1., 1.]).unwrap(),
            epsilon: 1e-6,
        },
        attention: SelfAttention {
            query: linear(),
            key: linear(),
            value: linear(),
            output: linear(),
            frequencies: None,
        },
        before_ffn: RmsNorm {
            gain: e.upload(&[1., 1.]).unwrap(),
            epsilon: 0.,
        },
        ffn: Identity,
    };
    let x = e.upload(&[1., -1.]).unwrap();
    let mut cache = e.kv_cache(1, 2, 1).unwrap();
    assert!(block.step(&mut cache, &x).is_err());
    assert_eq!(cache.tokens(), 0);
    block.before_ffn.epsilon = 1e-6;
    let result = block.step(&mut cache, &x).unwrap();
    assert_eq!(e.stats().downloaded, 0);
    close(&e.download(&result).unwrap(), &[3., -3.]);
}

#[test]
#[ignore = "requires GPU"]
fn small_float_formats() {
    let e = Engine::new(0).unwrap();
    for (kind, words) in [
        (1, [0x3c00u16, 0xc000, 0x3800, 0x4000]),
        (30, [0x3f80, 0xc000, 0x3f00, 0x4000]),
    ] {
        let t = Tensor {
            name: "test".into(),
            kind,
            dims: vec![2, 2],
            offset: 0,
            bytes: 8,
        };
        let bytes: Vec<_> = words.into_iter().flat_map(u16::to_le_bytes).collect();
        let matrix = Linear::new(e.load(&mut Cursor::new(bytes), &t).unwrap()).unwrap();
        close(
            &e.download(&matrix.embedding(&e, 1).unwrap()).unwrap(),
            &[0.5, 2.],
        );
        let x = e.upload(&[1., 2.]).unwrap();
        close(
            &e.download(&matrix.forward(&e, &x).unwrap()).unwrap(),
            &[-3., 4.5],
        );
    }
}


#[test]
#[ignore = "requires GPU"]
fn packed_embeddings_match_cpu_including_last_half_word() {
    use crate::quant::blocks;
    let e = Engine::new(0).unwrap();
    for kind in [2, 3, 6, 7, 8, 10, 11, 12, 13, 14] {
        let (width, size) = blocks::layout(kind).unwrap();
        let mut bytes: Vec<_> = (0..size * 3).map(|i| (i * 197 + i / 3 + 53) as u8).collect();
        let offsets: &[usize] = match kind {
            2 | 6 | 8 => &[0],
            3 | 7 | 12 | 13 => &[0, 2],
            10 => &[80, 82],
            11 => &[108],
            14 => &[208],
            _ => unreachable!(),
        };
        let mut want = vec![0.; width * 3];
        for (row, b) in bytes.chunks_exact_mut(size).enumerate() {
            for (j, &at) in offsets.iter().enumerate() {
                let half = [0x3800u16, 0xb400, 0x3000][(row + j) % 3];
                b[at..at + 2].copy_from_slice(&half.to_le_bytes());
            }
            blocks::decode(kind, b, &mut want[row * width..][..width]);
        }
        let tensor = Tensor {
            name: "packed".into(), kind, dims: vec![width as u64, 3], offset: 0, bytes: bytes.len() as u64,
        };
        let table = Linear::new(e.load(&mut Cursor::new(bytes), &tensor).unwrap()).unwrap();
        let before = e.stats();
        assert!(table.embedding(&e, 3).is_err());
        for token in 0..3 {
            let v = table.embedding(&e, token as u32).unwrap();
            let got = e.download(&v).unwrap();
            assert_eq!(got, &want[token * width..][..width], "type {kind}, token {token}");
        }
        assert_eq!(e.stats().uploaded, before.uploaded);
    }
}

#[test]
#[ignore = "requires GPU"]
fn chained_dispatch_reuses_storage_and_rejects_foreign_buffers() {
    let a = Engine::new(0).unwrap();
    let b = Engine::new(0).unwrap();
    let input = a.upload(&[1.; 67]).unwrap();
    let foreign = b.upload(&[2.; 67]).unwrap();
    let before = a.stats();
    assert!(a.add(&input, &foreign).is_err());
    assert!(a.download(&foreign).is_err());
    assert!(a.swiglu(&foreign, &input).is_err());
    assert_eq!(a.stats().allocations, before.allocations);
    assert_eq!(a.stats().launches, before.launches);
    let mut value = a.add(&input, &input).unwrap();
    value = a.add(&value, &input).unwrap();
    let warm = a.stats();
    for _ in 0..300 {
        value = a.add(&value, &input).unwrap();
    }
    let after = a.stats();
    assert_eq!(after.uploaded, warm.uploaded);
    assert_eq!(after.downloaded, warm.downloaded);
    assert_eq!(after.allocations, warm.allocations);
    assert_eq!(after.launches - warm.launches, 300);
    assert_eq!(after.reuses - warm.reuses, 300);
    assert_eq!(a.download(&value).unwrap(), [303.; 67]);
    assert_eq!(a.download(&input).unwrap(), [1.; 67]);
    assert_eq!(b.download(&foreign).unwrap(), [2.; 67]);
}

#[test]
#[ignore = "requires GPU"]
fn rewind_overwrites_only_the_selected_sequence() {
    let e = Engine::new(0).unwrap();
    let mut a = e.kv_cache(1, 37, 3).unwrap();
    let mut b = e.kv_cache(1, 37, 3).unwrap();
    let query = e.upload(&[0.; 74]).unwrap();
    let k = e.upload(&[1.; 37]).unwrap();
    let v = e.upload(&[5.; 37]).unwrap();
    let start = e.stats();
    a.append(&k, &k).unwrap();
    a.append(&k, &k).unwrap();
    b.append(&k, &v).unwrap();
    let original = a.attend(&query).unwrap();
    a.rewind(1);
    a.append(&k, &v).unwrap();
    let changed = a.attend(&query).unwrap();
    let other = b.attend(&query).unwrap();
    assert_eq!(e.stats().uploaded, start.uploaded);
    assert_eq!(e.stats().downloaded, start.downloaded);
    close(&e.download(&original).unwrap(), &[1.; 74]);
    close(&e.download(&changed).unwrap(), &[3.; 74]);
    close(&e.download(&other).unwrap(), &[5.; 74]);
}

#[test]
#[ignore = "requires GPU"]
fn repeated_layers_reuse_memory() {
    let e = Engine::new(0).unwrap();
    let data: Vec<_> = [1f32, 2., 3., 4.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let model = Model {
        architecture: None,
        tensors: vec![Tensor {
            name: "projection".into(),
            kind: 0,
            dims: vec![2, 2],
            offset: 0,
            bytes: 16,
        }],
        rotations: Default::default(),
    };
    let weights = e.stage(&mut Cursor::new(data), &model, 64 << 20).unwrap();
    let layer = Residual(Linear::new(weights.get("projection").unwrap().clone()).unwrap());
    drop(weights);
    let x = e.upload(&[1., 2.]).unwrap();
    let z = layer.forward(&e, &x).unwrap();
    close(&e.download(&z).unwrap(), &[6., 13.]);
    drop(z);
    let start = e.stats();
    for _ in 0..64 {
        let _ = layer.forward(&e, &x).unwrap();
    }
    let end = e.stats();
    assert_eq!(end.uploaded, start.uploaded);
    assert_eq!(end.downloaded, start.downloaded);
    assert_eq!(end.allocations, start.allocations);
    assert_eq!(end.live_bytes, start.live_bytes);
    assert_eq!(end.reuses - start.reuses, 128);
    assert_eq!(end.launches - start.launches, 128);
    let e2 = Engine::new(0).unwrap();
    assert!(e2.download(&x).is_err());
    assert!(e2.add(&x, &x).is_err());
    assert!(layer.forward(&e2, &x).is_err());
    close(
        &e.download(&layer.forward(&e, &x).unwrap()).unwrap(),
        &[6., 13.],
    );
}

#[test]
#[ignore = "requires GPU"]
fn gpu_token_operations() {
    let e = Engine::new(0).unwrap();
    let mut bytes = Vec::new();
    let mut plain = Vec::new();
    for seed in 0..3 {
        block(12, seed, &mut bytes, &mut plain);
    }
    let t = Tensor {
        name: "embedding".into(),
        kind: 12,
        dims: vec![256, 3],
        bytes: bytes.len() as u64,
        offset: 0,
    };
    let table = Linear::new(e.load(&mut Cursor::new(bytes), &t).unwrap()).unwrap();
    let before = e.stats();
    let row = table.embedding(&e, 2).unwrap();
    assert!(table.embedding(&e, 3).is_err());
    assert_eq!(e.stats().uploaded, before.uploaded);
    close(&e.download(&row).unwrap(), &plain[512..]);
    let mut logits = vec![-20.; 151937];
    logits[151936] = 9.;
    logits[77123] = 9.;
    let v = e.upload(&logits).unwrap();
    let before = e.stats();
    assert_eq!(e.sample(&v, Sampling::default()).unwrap(), 77123);
    assert_eq!(e.stats().downloaded - before.downloaded, 4);
    let v = e.upload(&[0., 0., 0.]).unwrap();
    let mut seen = [false; 3];
    for seed in 0..32 {
        let opts = Sampling {
            temperature: 1.,
            seed,
        };
        let choice = e.sample(&v, opts).unwrap();
        assert_eq!(choice, e.sample(&v, opts).unwrap());
        seen[choice as usize] = true;
    }
    assert!(seen.iter().all(|x| *x));
    assert!(
        e.sample(
            &e.upload(&[f32::NEG_INFINITY; 2]).unwrap(),
            Sampling::default()
        )
        .is_err()
    );
    let x = e.upload(&[1., 2., 3., 4.]).unwrap();
    let angle = e.upload(&[0., std::f32::consts::FRAC_PI_2]).unwrap();
    let y = e.transform(&x, &angle, 4, Map::Rope { split: true, position: 1. }).unwrap();
    close(&e.download(&y).unwrap(), &[1., -4., 3., 2.]);
}

#[test]
#[ignore = "requires GPU"]
fn expert_routing_and_weighting() {
    let e = Engine::new(0).unwrap();
    let load = |dims: &[u64], data: &[f32]| {
        let b: Vec<_> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        e.load(
            &mut Cursor::new(&b),
            &Tensor {
                name: "bank".into(),
                kind: 0,
                dims: dims.to_vec(),
                bytes: b.len() as u64,
                offset: 0,
            },
        )
        .unwrap()
    };
    let router = Linear::new(load(&[1, 3], &[0., 2., 1.])).unwrap();
    let bank = |data: &[f32]| load(&[1, 1, 3], data);
    let f = Experts::new(
        router,
        bank(&[100., 1., 1.]),
        bank(&[100., 2., 3.]),
        bank(&[100., 1., 2.]),
        2,
    )
    .unwrap();
    let batch = e.upload(&[1., 2.]).unwrap();
    let launches = e.stats().launches;
    assert!(f.forward(&e, &batch).is_err());
    assert_eq!(e.stats().launches, launches);
    let x = e.upload(&[1.]).unwrap();
    let before = e.stats();
    let y = f.forward(&e, &x).unwrap();
    assert_eq!(e.stats().downloaded, before.downloaded);
    let p = 1. / (1. + (-1f32).exp());
    close(&e.download(&y).unwrap(), &[p * (p * 2. + (1. - p) * 6.)]);
}

#[test]
#[ignore = "requires a GPU"]
fn unlikely_tokens_are_drawn_as_often_as_their_share() {
    let e = Engine::new(0).unwrap();
    const TAIL: usize = 240_000;
    const DRAWS: usize = 20_000;
    // The share of all unlikely tokens together. The first is so small that not one may ever be drawn.
    for share in [1e-9f64, 0.002, 0.01, 0.05, 0.3] {
        let mut scores = vec![(share / (1. - share) / TAIL as f64).ln() as f32; TAIL + 1];
        scores[100_003] = 0.;
        let (scores, mut seed, mut drawn) = (e.upload(&scores).unwrap(), 12345u32, 0);
        for _ in 0..DRAWS / 8 {
            let all: Vec<_> = (0..8).map(|_| {
                seed = seed.wrapping_add(0x9e3779b9);
                (&scores, Sampling { temperature: 1., seed })
            }).collect();
            drawn += e.sample_each(&all).unwrap().into_iter().filter(|&t| t != 100_003).count();
        }
        let want = share * DRAWS as f64;
        println!("share {share}: {drawn} drawn, {want:.1} expected");
        assert!((drawn as f64 - want).abs() <= 5. * want.sqrt(), "share {share}: {drawn} drawn, {want:.1} expected");
    }
}

#[test]
#[ignore = "requires GPU"]
fn device_sampling_controls() {
    let e = Engine::new(0).unwrap();
    let mut p = Processor::new(
        &e,
        4,
        &Filters {
            frequency: 1.,
            presence: 0.5,
            bias: vec![(2, 3.)],
            ..Filters::default()
        },
    )
    .unwrap();
    for expected in [2, 0, 2] {
        let result = p
            .sample(
                &e,
                e.upload(&[2., 0., 0., 0.]).unwrap(),
                Sampling::default(),
            )
            .unwrap();
        assert_eq!(result, expected);
    }
    let mut p = Processor::new(
        &e,
        129,
        &Filters {
            top_p: 0.001,
            ..Filters::default()
        },
    )
    .unwrap();
    for seed in 0..5 {
        let mode = Sampling {
            temperature: 1.,
            seed,
        };
        let mut v = [-2.; 129];
        assert_eq!(p.sample(&e, e.upload(&v).unwrap(), mode).unwrap(), 0);
        v[127] = -1.9;
        assert_eq!(p.sample(&e, e.upload(&v).unwrap(), mode).unwrap(), 127);
    }
}

#[test]
#[ignore = "requires GPU"]
fn nucleus_matches_sorted_scores_across_groups() {
    let e = Engine::new(0).unwrap();
    let check = |scores: &[f32], temperature: f32, top_p: f32| {
        // A stable sort breaks equal scores by token ID, including signed zeros.
        let mut order: Vec<_> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
        let peak = scores[order[0]] as f64;
        let weight = |&i: &usize| ((scores[i] as f64 - peak) / temperature as f64).exp();
        let target = order.iter().map(weight).sum::<f64>() * top_p as f64;
        let mut expected = vec![f32::NEG_INFINITY; scores.len()];
        let mut mass = 0.;
        for i in order {
            expected[i] = scores[i];
            mass += weight(&i);
            if mass >= target {
                break;
            }
        }
        let settings = Filters { top_p, ..Filters::default() };
        let processor = Processor::new(&e, scores.len(), &settings).unwrap();
        for repeat in 0..2 {
            let mut x = e.upload(scores).unwrap();
            let before = e.stats();
            processor.apply(&e, &mut x, Sampling { temperature, seed: 1 }).unwrap();
            let after = e.stats();
            assert_eq!(before.uploaded, after.uploaded);
            assert_eq!(before.downloaded, after.downloaded);
            if repeat != 0 {
                assert_eq!(before.allocations, after.allocations);
            }
            let actual = e.download(&x).unwrap();
            for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "token {i} of {} at p={top_p}", scores.len());
            }
        }
    };
    for len in [1, 31, 32, 33, 257, 1025, 8193, 262144] {
        check(&vec![-3.; len], 1., 0.5);
    }
    let mut scores = vec![f32::NEG_INFINITY; 262144];
    for i in (0..scores.len()).step_by(7) {
        scores[i] = if i % 2 == 0 { 0. } else { -0. };
    }
    scores[262143] = 2.;
    check(&scores, 0.7, 0.87);
    check(&scores, 0.01, 0.999);
    for (i, s) in scores.iter_mut().enumerate() {
        *s = ((i * 773) % 4093) as f32 * 0.01 - 20.;
    }
    check(&scores, 0.8, 0.95);
    check(&scores[..15923], 1.1, 0.42);
}

#[test]
#[ignore = "requires GPU"]
fn layer_norm_activations_and_broadcast_gates() {
    use crate::engine::compute::Activation;
    let e = Engine::new(0).unwrap();
    let width = 259;
    let x: Vec<_> = (0..3 * width).map(|i| (i % 41) as f32 * 0.125 - 2.).collect();
    let gain: Vec<_> = (0..width).map(|i| (1 + i % 9) as f32 / 8.).collect();
    let bias: Vec<_> = (0..width).map(|i| (i % 7) as f32 / 5.).collect();
    let input = e.upload(&x).unwrap();
    let (a, b) = (e.upload(&gain).unwrap(), e.upload(&bias).unwrap());
    let gates = [-1.25, 0., 1.75];
    let g = e.upload(&gates).unwrap();
    let before = e.stats();
    assert!(e.layer_norm(&input, &a, &g, 1e-5).is_err());
    assert!(e.layer_norm(&input, &a, &b, f32::NAN).is_err());
    assert!(e.hadamard(&a, &g).is_err());
    assert!(e.gated(Some(&a), &input, &g).is_err());
    assert_eq!(e.stats().allocations, before.allocations);
    assert_eq!(e.stats().launches, before.launches);
    let normalized = e.layer_norm(&input, &a, &b, 1e-5).unwrap();
    let sigmoid = e.activate(&input, Activation::sigmoid(0.7, 1.25)).unwrap();
    let silu = e.activate(&input, Activation::silu(-1.)).unwrap();
    let product = e.hadamard(&sigmoid, &silu).unwrap();
    let gated = e.gated(None, &input, &g).unwrap();
    let residual = e.gated(Some(&product), &input, &g).unwrap();
    assert_eq!(e.stats().uploaded, before.uploaded);
    assert_eq!(e.stats().downloaded, before.downloaded);
    assert_eq!(e.stats().launches - before.launches, 6);
    let mut norm = vec![];
    for row in x.chunks_exact(width) {
        let mean = row.iter().sum::<f32>() / width as f32;
        let var = row.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / width as f32;
        norm.extend(row.iter().enumerate().map(|(i, v)| (v - mean) / (var + 1e-5).sqrt() * gain[i] + bias[i]));
    }
    let logistic = |v: f32| 1. / (1. + (-v).exp());
    let products: Vec<_> = x.iter().map(|&v| 1.25 * logistic(0.7 * v) * -v * logistic(-v)).collect();
    let values: Vec<_> = x.iter().enumerate().map(|(i, &v)| v * logistic(gates[i / width])).collect();
    let sums: Vec<_> = values.iter().zip(&products).map(|(v, p)| v + p).collect();
    for (got, expected) in [(normalized, norm), (product, products), (gated, values), (residual, sums)] {
        close(&e.download(&got).unwrap(), &expected);
    }
}

#[test]
#[ignore = "requires the compiled GPU backends"]
fn stream_kernel_profile() {
    use crate::{cpu::compute::Cpu, engine::compute::Compute};
    fn run(g: impl Compute, backend: &str, stats: impl Fn() -> Stats) {
        for (streams, rows, width) in [(5, 3, 67), (3, 2, 161), (4, 128, 2048)] {
            let len = rows * width;
            let data = |n, step| (0..n).map(|i: usize| (i * step % 127usize) as f32 / 64. - 1.).collect::<Vec<_>>();
            let (x, gates, value) = (data(len * streams, 7usize), data(len * streams, 13), data(len, 11));
            let (a, b, v) = (g.row(&x).unwrap(), g.row(&gates).unwrap(), g.row(&value).unwrap());
            for matched in [false, true] {
                let expected = if matched {
                    Cpu.matched(&x, &gates, &value, streams, width)
                } else {
                    Cpu.gated_mean(&x, &gates, streams, width)
                }.unwrap();
                let launch = || if matched {
                    g.matched(&a, &b, &v, streams, width)
                } else {
                    g.gated_mean(&a, &b, streams, width)
                }.unwrap();
                close(&g.host(&launch()).unwrap(), &expected);
                let mut times = [0.; 7];
                for time in &mut times {
                    let before = stats();
                    let start = std::time::Instant::now();
                    let mut out = launch();
                    for _ in 1..64 {
                        out = launch();
                    }
                    let after = stats();
                    assert_eq!(after.uploaded, before.uploaded);
                    assert_eq!(after.downloaded, before.downloaded);
                    let got = g.host(&out).unwrap();
                    *time = start.elapsed().as_secs_f64() * 1e6 / 64.;
                    close(&got, &expected);
                }
                times.sort_by(f64::total_cmp);
                eprintln!("{backend} width={width} matched={matched} {:.2} us/call", times[3]);
            }
        }
    }
    #[cfg(backend = "cuda")]
    {
        let e = cuda::Engine::new(0).unwrap();
        run(cuda::compute::Cuda::new(&e, 0), "CUDA", || e.stats());
    }
    #[cfg(backend = "vulkan")]
    {
        let e = vulkan::Engine::new(0).unwrap();
        run(vulkan::compute::Vulkan::new(&e, 0), "Vulkan", || e.stats());
    }
}

#[test]
#[ignore = "requires the compiled GPU backends"]
fn shared_stream_updates_and_norms() {
    use crate::{cpu::compute::Cpu, engine::compute::Compute};

    fn run(g: &impl Compute, width: usize) -> Vec<f32> {
        let data = |n: usize, k: usize| {
            let v: Vec<_> = (0..n).map(|i| (i * k % 101) as f32 / 64. - 0.75).collect();
            g.row(&v).unwrap()
        };
        let (rows, streams) = (5, 3);
        let x = data(rows * streams * width, 7);
        let mut state = g.from_rows(&x, streams, width).unwrap();
        let other = g.from_rows(&x, streams, width).unwrap();
        let update = data(rows * width, 3);
        let weights = g.gate(&[0.5, 0.25, -0.5, 1., 0.75, 0.25]).unwrap();
        let strengths = data(rows * streams, 17);
        for _ in 0..2 {
            g.write(&mut state, &weights, &update).unwrap();
            g.write_plain(&mut state, &strengths, &update).unwrap();
        }
        let read = g.read(&state, &g.gate(&[0.5, -0.25, 1.]).unwrap()).unwrap();
        let gain = data(width, 11);
        let layer = g.layer_norm(&read, &gain, &data(width, 5), 1e-5).unwrap();
        let rms = g.rms_norm(&read, &gain, 1e-5).unwrap();
        let unchanged = g.stream_rows(&other, width).unwrap();
        assert_eq!(g.host(&unchanged).unwrap(), g.host(&x).unwrap());
        [read, layer, rms].iter().flat_map(|v| g.host(v).unwrap()).collect()
    }
    fn check(g: impl Compute) {
        for width in [31, 259, 1024, 1057, 4096] {
            close(&run(&g, width), &run(&Cpu, width));
        }
    }
    #[cfg(backend = "cuda")]
    check(cuda::compute::Cuda::new(&cuda::Engine::new(0).unwrap(), 0));
    #[cfg(backend = "vulkan")]
    check(vulkan::compute::Vulkan::new(&vulkan::Engine::new(0).unwrap(), 0));
}
