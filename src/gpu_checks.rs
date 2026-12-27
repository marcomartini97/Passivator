use super::*;
use std::io::Cursor;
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
fn rejects_shapes_before_opening_cuda() {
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
#[ignore = "requires NVIDIA GPU"]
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
#[ignore = "requires NVIDIA GPU"]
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
#[ignore = "requires NVIDIA GPU"]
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
#[ignore = "requires NVIDIA GPU"]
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
#[ignore = "requires NVIDIA GPU"]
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
#[ignore = "requires NVIDIA GPU"]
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
#[ignore = "requires NVIDIA GPU"]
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
#[ignore = "requires NVIDIA GPU"]
fn staging_ring_preserves_multiple_chunks() {
    let e = Engine::new(0).unwrap();
    let x: Vec<_> = (0..(2 << 20) + 17).map(|i| i as f32).collect();
    let uploaded = e.upload(&x).unwrap();
    assert_eq!(e.download(&uploaded).unwrap(), x);
}

#[test]
#[ignore = "requires NVIDIA GPU"]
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
#[ignore = "requires NVIDIA GPU"]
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
    let y = e.transform(&x, &angle, 4, 4, 1.).unwrap();
    close(&e.download(&y).unwrap(), &[1., -4., 3., 2.]);
}

#[test]
#[ignore = "requires NVIDIA GPU"]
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
#[ignore = "requires NVIDIA GPU"]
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
    let x = e.upload(&[1.]).unwrap();
    let before = e.stats();
    let y = f.forward(&e, &x).unwrap();
    assert_eq!(e.stats().downloaded, before.downloaded);
    let p = 1. / (1. + (-1f32).exp());
    close(&e.download(&y).unwrap(), &[p * (p * 2. + (1. - p) * 6.)]);
}

#[test]
#[ignore = "requires NVIDIA GPU"]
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
#[ignore = "requires NVIDIA GPU"]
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
#[ignore = "requires NVIDIA GPU"]
fn rows_of_mixed_matrices_have_the_bits_of_single_rows() {
    let e = Engine::new(0).unwrap();
    // Whole blocks of 256 columns, and a part of one.
    for (cols, height) in [(256usize, 512usize), (320, 7), (3072, 513)] {
        let noise = |n: usize, by: usize| (0..n).map(|i| ((i * by + 11) % 1009) as f32 / 504.5 - 1.).collect::<Vec<_>>();
        let floats = noise(cols * height, 773).iter().flat_map(|v| v.to_le_bytes()).collect();
        // Blocks of 32 bytes with a half float before each.
        let packed = (0..cols * height / 32).flat_map(|b| {
            let codes = (0..32).map(move |i| ((b * 31 + i * 7) % 255) as u8);
            0x1c00u16.to_le_bytes().into_iter().chain(codes)
        }).collect();
        let dims = || vec![cols as u64, height as u64];
        let a = crate::gpu::layers::Linear::new(e.matrix(0, dims(), floats).unwrap()).unwrap();
        let b = crate::gpu::layers::Linear::new(e.matrix(8, dims(), packed).unwrap()).unwrap();
        for rows in 1..=9 {
            let x = noise(cols * rows, 331);
            let all = crate::gpu::layers::Linear::forward_each(&[&a, &b], &e, &e.upload(&x).unwrap()).unwrap();
            let all: Vec<_> = all.iter().map(|y| e.download(y).unwrap()).collect();
            for (r, x) in x.chunks_exact(cols).enumerate().take(if rows > 8 { 0 } else { rows }) {
                let one = crate::gpu::layers::Linear::forward_each(&[&a, &b], &e, &e.upload(x).unwrap()).unwrap();
                for (all, one) in all.iter().zip(&one) {
                    let one = e.download(one).unwrap();
                    assert!(all[r * height..][..height].iter().zip(&one).all(|(a, b)| a.to_bits() == b.to_bits()), "{cols} x {height}, row {r} of {rows}");
                    assert!(one.iter().any(|v| *v != 0.));
                }
            }
        }
    }
}

/// What stays after a pass must not lie in the block that passes get when little VRAM is left, as nothing else could have that
/// memory then.
#[test]
#[ignore = "requires NVIDIA GPU"]
fn what_outlives_a_pass_lets_its_memory_go() {
    use crate::{cpu::kv::Format, engine::compute::AttentionShape};
    let e = Engine::new(0).unwrap();
    e.0.reserve(512 << 20).unwrap();
    assert!(e.0.reserved());
    let of_a_pass = e.output(4 << 20).unwrap();
    let shape = AttentionShape::dense(4, 4, 64, 256, (Format::Turbo(4), Format::Turbo(4)));
    let _cache = rows::RowCache::new(&e, &shape, 256).unwrap();
    let _kept = e.keep(&vec![1.0; 1 << 20]).unwrap();
    let _hidden = e.upload(&[1.0; 4096]).unwrap();
    e.0.trim().unwrap();
    assert!(e.0.reserved(), "a pass still uses it");
    drop(of_a_pass);
    e.0.trim().unwrap();
    assert!(!e.0.reserved(), "small buffers hold the whole block");
}
