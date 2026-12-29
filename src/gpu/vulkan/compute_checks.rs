//! Operations of `Compute` against those of the CPU.
use super::{Engine, compute::Vulkan};
use crate::{
    cpu::{compute::Cpu, kv::Format},
    engine::{
        compute::{Activation, Compute, Raw, Rope},
        latent::{Mixing, tests::{STEPS, WIDTH, Weights, close, inputs, read}},
        testing::Random,
    },
};

fn device() -> Vulkan {
    Vulkan::new(&Engine::new(0).unwrap(), 0)
}
fn some(r: &mut Random, n: usize) -> Vec<f32> {
    (0..n).map(|_| r.unit()).collect()
}

/// The same calls on both.
macro_rules! both {
    ($g:expr, |$o:ident| $work:expr) => {{
        let want: Vec<f32> = { let $o = &Cpu; let y = $work; $o.host(&y).unwrap() };
        let got: Vec<f32> = { let $o = $g; let y = $work; $o.host(&y).unwrap() };
        close(&got, &want, 1e-3, stringify!($work));
    }};
}

/// A matrix whose panels do not fit is read as it is, such as the one that makes the scores of a large vocabulary.
#[test]
#[ignore = "requires Vulkan"]
fn products_do_without_panels_where_memory_is_short() {
    let (cols, rows, n) = (1024, 100_000, 9);
    // Blocks of 32 values with a scale of 1/32.
    let data: Vec<u8> = (0..rows * cols / 32).flat_map(|b| {
        [0, 0x28].into_iter().chain((0..32).map(move |i| (b * 7 + i * 13) as u8))
    }).collect();
    let raw = || Raw { kind: 8, dims: vec![cols as u64, rows as u64], data: data.clone() };
    let x = some(&mut Random(5), n * cols);
    let run = |limit: Option<u64>| {
        let e = Engine::new(0).unwrap();
        limit.into_iter().for_each(|b| e.0.limit(b));
        let g = Vulkan::new(&e, 0);
        let y = g.mul(&g.mat(raw()).unwrap(), &g.row(&x).unwrap()).unwrap();
        (g.host(&y).unwrap(), e.stats().peak_bytes)
    };
    let ((want, most), (got, less)) = (run(None), run(Some(320 << 20)));
    close(&got, &want, 4e-3, "without panels");
    assert!(less + (150 << 20) < most, "{less} of {most} bytes");
}

#[test]
#[ignore = "requires Vulkan"]
fn operations_match_the_cpu() {
    let (g, mut r) = (&device(), Random(3));
    let (n, rows, w) = (4, 5, 48);
    let (all, one) = (some(&mut r, n * rows * w), some(&mut r, rows * w));
    let (gain, other, few) = (some(&mut r, n * w), some(&mut r, n * rows * w), some(&mut r, n * rows));
    let factors = some(&mut r, 2 * n);
    both!(g, |o| o.stream_rows(&o.from_rows(&o.row(&all).unwrap(), n, w).unwrap(), w).unwrap());
    both!(g, |o| o.norm_streams(&o.from_rows(&o.row(&all).unwrap(), n, w).unwrap(), &o.row(&gain).unwrap(), 1e-5).unwrap());
    both!(g, |o| o.read(&o.from_rows(&o.row(&all).unwrap(), n, w).unwrap(), &o.gate(&factors[..n]).unwrap()).unwrap());
    both!(g, |o| {
        let mut s = o.streams(&o.row(&one).unwrap(), n).unwrap();
        o.write(&mut s, &o.gate(&factors).unwrap(), &o.row(&all[..rows * w]).unwrap()).unwrap();
        o.write_all(&mut s, &o.row(&other).unwrap(), w).unwrap();
        o.write_each(&mut s, &o.row(&few).unwrap(), Activation::sigmoid(0.3, 2.), &o.row(&one).unwrap()).unwrap();
        o.write_plain(&mut s, &o.row(&few).unwrap(), &o.row(&one).unwrap()).unwrap();
        o.stream_rows(&s, w).unwrap()
    });
    both!(g, |o| o.gated_mean(&o.row(&all).unwrap(), &o.row(&other).unwrap(), n, w).unwrap());
    both!(g, |o| o.matched(&o.row(&all).unwrap(), &o.row(&other).unwrap(), &o.row(&one).unwrap(), n, w).unwrap());
    let at: Vec<[u32; 3]> = (0..rows as u32).map(|i| [i * 7, i + 3, 2 * i]).collect();
    let rope = Rope { dims: 32, pairs: 14, base: 1e4, sides: (2, 1) };
    both!(g, |o| o.rotate(&o.row(&all).unwrap(), w, rope, &at).unwrap());
    both!(g, |o| o.norm_turn(&o.row(&all).unwrap(), None, w, 16, rope, &at).unwrap());
    both!(g, |o| o.norm_turn(&o.row(&all).unwrap(), Some((&o.row(&gain[..16]).unwrap(), 1e-6)), w, 16, rope, &at).unwrap());
    let matrix = some(&mut r, 4 * w * 7);
    both!(g, |o| o.mul_capped(&o.mat(Raw::of_floats(&matrix, vec![w as u64, 28])).unwrap(), &o.row(&all).unwrap(), 1.5).unwrap());
    both!(g, |o| {
        let mut x = o.row(&all).unwrap();
        let before = x.clone();
        o.put(&mut x, 7, &o.part(&before, 60, 30).unwrap()).unwrap();
        o.join(&[x, before]).unwrap()
    });
    for (silu, apart) in [(true, 1), (false, 3)] {
        both!(g, |o| {
            let taps = o.taps(&other[..4 * w], 4, apart, silu).unwrap();
            let (mut a, mut b) = (o.history(&taps).unwrap(), o.history(&taps).unwrap());
            let mut out = vec![];
            for at in 0..2 {
                use crate::engine::{compute::State, rows::Span};
                o.begin(State::History(&mut a), true).unwrap();
                let x = o.part(&o.row(&all).unwrap(), at * rows * w, rows * w).unwrap();
                out.push(o.convolve(&taps, &x, &mut [(Span { at: 0, rows: 3 }, &mut a), (Span { at: 3, rows: 2 }, &mut b)]).unwrap());
                o.undo(State::History(&mut a), 0, 1).unwrap();
            }
            o.join(&out).unwrap()
        });
    }
}

#[test]
#[ignore = "requires Vulkan"]
fn mixed_streams_match_the_cpu() {
    let (g, mut r) = (&device(), Random(5));
    let (w, rows) = (96, 7);
    for kinds in [1, 3] {
        let [x, matrix, scales, base, gain] = [4 * w * rows, 16 * kinds * w, kinds, 4 * kinds, w].map(|n| some(&mut r, n));
        both!(g, |o| {
            let row = |x: &[f32]| o.row(x).unwrap();
            let m = Mixing { matrix: row(&matrix), scales: row(&scales), base: row(&base), gain: row(&gain), eps: 1e-6, floor: 0.1, magnitude: 0.7 };
            let mut s = o.from_rows(&row(&x), 4, w).unwrap();
            let (y, strengths) = o.mixed_read(&mut s, &m).unwrap();
            strengths.map_or(y.clone(), |s| o.join(&[y, s]).unwrap())
        });
    }
}

#[test]
#[ignore = "requires Vulkan"]
fn transposed_blocks_match_the_cpu() {
    let (g, mut r) = (&device(), Random(9));
    let (n, groups) = (64, 5);
    let x = some(&mut r, n * groups * 32);
    let mut data = vec![0; n * groups * 34];
    crate::quant::kquant::q8_0(&x, &mut data);
    let v = some(&mut r, n);
    both!(g, |o| {
        let m = o.mat(Raw { kind: 8, dims: vec![32, (n * groups) as u64], data: data.clone() }).unwrap();
        o.mul_transposed_q8(&m, &o.row(&v).unwrap()).unwrap()
    });
}

/// Matrices of every rate, with any bits as their trellis.
#[test]
#[ignore = "requires Vulkan"]
fn every_exl3_rate_matches_the_cpu() {
    use crate::quant::{exl3, half};
    let (g, mut r) = (&device(), Random(11));
    let (cols, rows) = (256, 128);
    let x = some(&mut r, 3 * cols);
    for k2 in (2..=16).filter(|&k| exl3::is_valid_k2(k)) {
        let mut data: Vec<u8> = (0..exl3::trellis_bytes(cols, rows, k2)).map(|_| (r.bits() >> 9) as u8).collect();
        data.extend((0..cols + rows).flat_map(|_| half::from_f32(r.unit() + 0.1).to_le_bytes()));
        both!(g, |o| {
            let m = o.mat(Raw { kind: exl3::EXL3_TYPE_BASE + u32::from(k2), dims: vec![cols as u64, rows as u64], data: data.clone() }).unwrap();
            o.mul(&m, &o.row(&x).unwrap()).unwrap()
        });
    }
}

#[test]
#[ignore = "requires Vulkan"]
fn latent_attention_matches_keys_and_values() {
    let o = device();
    for indexed in [false, true] {
        for (format, limit) in [(Format::F32, 2e-3), (Format::F16, 2e-3), (Format::Uniform(8), 1e-2), (Format::Uniform(4), 0.2), (Format::Uniform(5), 0.1)] {
            let a = Weights::new(indexed, format).load(&o);
            for steps in STEPS {
                let x = inputs(steps.iter().sum());
                close(&read(&o, &a, &x, steps), &Weights::new(indexed, Format::F32).plain(&x), limit, &format!("indexed {indexed}, {format:?}, {steps:?}"));
            }
        }
    }
    assert!(o.latents(&Weights::new(false, Format::Turbo(4)).load(&o).shape, 8).is_err());
}

#[test]
#[ignore = "requires Vulkan"]
fn a_window_takes_the_same_memory_for_any_text() {
    use crate::engine::compute::{Keeps, Sequence};
    let o = device();
    let a = Weights::new(false, Format::F16).load(&o);
    let mut s = Sequence::of(&o, &[Keeps::Latent(&a.shape)], 4096, 4096).unwrap();
    let x = inputs(300);
    let mut step = |t: usize| {
        s.advance(&o, &[0], |on, spans| a.forward(&o, &o.row(&x[t * WIDTH..][..WIDTH]).unwrap(), 1, 0, on, spans)).unwrap();
    };
    (0..60).for_each(&mut step);
    o.engine().synchronize().unwrap();
    let before = o.engine().stats();
    (60..300).for_each(&mut step);
    o.engine().synchronize().unwrap();
    let after = o.engine().stats();
    assert_eq!(before.live_bytes, after.live_bytes);
    // Warm passes use the memory of earlier ones again, and nothing comes back to the host.
    assert!(after.allocations - before.allocations <= 8, "{} allocations", after.allocations - before.allocations);
    assert_eq!(after.downloaded, before.downloaded);
}


#[test]
#[ignore = "requires Vulkan"]
fn split_products_and_profiles() {
    use crate::engine::gpu::Gpu;
    assert!(Vulkan::open(&[0, 0], &[1.]).is_err());
    let g = Vulkan::on(Vulkan::open(&[0, 0], &[3., 1.]).unwrap(), 0);
    let weights: Vec<f32> = (0..1024 * 1024).map(|i| (i / 1024) as f32).collect();
    let w = g.mat(Raw::of_floats(&weights, vec![1024, 1024])).unwrap();
    let used = g.used();
    assert_eq!(used[0][0], 3 * used[1][0]);
    let x = g.row(&[vec![1.; 1024], vec![-1.; 1024]].concat()).unwrap();
    g.timelines(true).unwrap();
    for _ in 0..2 {
        let y = g.within("projection", || g.mul(&w, &x)).unwrap();
        let data = g.host(&y).unwrap();
        for i in 0..1024 {
            assert_eq!(data[i], (1024 * i) as f32);
            assert_eq!(data[1024 + i], -data[i]);
        }
    }
    let times = g.timelines(false).unwrap();
    assert_eq!(times.len(), 2);
    assert!(times.iter().all(|t| t.iter().any(|s| s.part == "projection" && s.seconds > 0.)));
    assert!(!g.is_timed());
}


#[test]
#[ignore = "requires Vulkan"]
fn tiled_products_keep_tails_and_reuse_buffers() {
    let g = device();
    let mut random = Random(13);
    let (cols, rows) = (256usize, 128usize);
    let weights = some(&mut random, cols * rows);
    let w = g.mat(Raw::of_floats(&weights, vec![cols as u64, rows as u64])).unwrap();
    for count in [1, 7, 8, 15, 17, 33, 65, 130] {
        let input = some(&mut random, cols * count);
        let x = g.row(&input).unwrap();
        let want: Vec<f32> = input.chunks_exact(cols).flat_map(|x| {
            weights.chunks_exact(cols).map(move |w| x.iter().zip(w).map(|(x,w)| x * w).sum::<f32>())
        }).collect();
        for pass in 0..2 {
            let before = g.engine().stats();
            let y = g.mul(&w, &x).unwrap();
            let after = g.engine().stats();
            assert_eq!(before.uploaded, after.uploaded);
            assert_eq!(before.downloaded, after.downloaded);
            assert_eq!(after.launches, before.launches + 1);
            if pass == 1 { assert_eq!(after.allocations, before.allocations); }
            close(&g.host(&y).unwrap(), &want, 1e-4, "tiled product");
        }
    }
}

#[test]
#[ignore = "requires Vulkan"]
fn delta128_matches_generic_across_passes() {
    use super::kernels::Shader;
    let e = Engine::new(0).unwrap();
    let mut random = Random(27);
    let mut input = |n| some(&mut random, n).into_iter().map(|x| x * 0.1).collect::<Vec<_>>();
    // Seven columns go one by one, eight in groups of four.
    for values in [7, 8] {
        let wide = values == 8;
        if wide && !e.0.shuffles() { continue }
        let initial = input(4 * 128 * values);
        let states = [e.upload(&initial).unwrap(), e.upload(&initial).unwrap()];
        let per = 2 * 4 * 128 + 4 * 3 * values;
        for tokens in [5, 1, 3] {
            let mixed = e.upload(&input(tokens * per)).unwrap();
            let decays = e.upload(&input((tokens + 2) * 4 * 4)).unwrap();
            let params = [4, 128, values as u32, 3, 2, tokens as u32, per as u32, 2];
            let run = |i: usize, shader, groups: usize| {
                let y = e.output(tokens * 4 * values).unwrap();
                e.run(shader, &y.0, [&states[i].0, &mixed.0, &decays.0], groups as u32, &params).unwrap();
                e.download(&y).unwrap()
            };
            let fast = run(1, Shader::Delta128 { wide }, 4 * values / if wide { 4 } else { 1 });
            close(&fast, &run(0, Shader::Delta, 4 * values), 1e-6, "delta output");
            close(&e.download(&states[1]).unwrap(), &e.download(&states[0]).unwrap(), 1e-6, "delta state");
        }
    }
}

#[test]
#[ignore = "requires Vulkan"]
fn q8_products_use_both_scale_alignments() {
    let g = device();
    let mut random = Random(31);
    let mut data = Vec::new();
    for block in 0..64 * 8 {
        data.extend((0x2000u16 + block).to_le_bytes());
        data.extend((0..32).map(|i| (block * 37 + i * 19) as u8));
    }
    let raw = Raw { kind: 8, dims: vec![256, 64], data };
    let weights = raw.floats().unwrap();
    let w = g.mat(raw).unwrap();
    for batch in [1, 3, 17] {
        let input = some(&mut random, batch * 256);
        let y = g.mul(&w, &g.row(&input).unwrap()).unwrap();
        let want: Vec<_> = input.chunks_exact(256).flat_map(|x| {
            weights.chunks_exact(256).map(move |w| x.iter().zip(w).map(|(x, w)| x * w).sum::<f32>())
        }).collect();
        close(&g.host(&y).unwrap(), &want, if batch >= 8 { 2e-3 } else { 1e-4 }, "Q8 product");
    }
}

#[test]
#[ignore = "requires Vulkan"]
fn packed8_quantized_products_match_cpu() {
    let g = device();
    let mut random = Random(47);
    let (cols, rows) = (512usize, 128usize);
    // Test every format specialized in packed8: F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K.
    let specs: &[(u32, usize, usize)] = &[
        (0, 1, 4),
        (1, 1, 2),
        (30, 1, 2),
        (2, 32, 18),
        (8, 32, 34),
        (12, 256, 144),
        (13, 256, 176),
        (14, 256, 210),
        (23, 256, 136),
    ];
    for &(kind, block, bytes) in specs {
        let count = (cols * rows) / block;
        let mut data = vec![0u8; count * bytes];
        for (b, chunk) in data.chunks_exact_mut(bytes).enumerate() {
            for (i, byte) in chunk.iter_mut().enumerate() {
                *byte = ((b * 37 + i * 19 + kind as usize * 13) & 0xFF) as u8;
            }
            // Keep scales finite and well-scaled so float dot products have predictable magnitude.
            match kind {
                0 => {
                    let v = ((b % 17) as f32 - 8.) * 0.125;
                    chunk.copy_from_slice(&v.to_le_bytes());
                }
                1 => chunk.copy_from_slice(&(0x3400u16 + (b % 256) as u16).to_le_bytes()),
                30 => chunk.copy_from_slice(&(0x3e00u16 + (b % 64) as u16).to_le_bytes()),
                2 | 8 | 23 => chunk[0..2].copy_from_slice(&(0x2800u16 + (b % 64) as u16).to_le_bytes()),
                12 | 13 => {
                    chunk[0..2].copy_from_slice(&(0x2800u16 + (b % 32) as u16).to_le_bytes());
                    chunk[2..4].copy_from_slice(&(0x2400u16 + (b % 32) as u16).to_le_bytes());
                }
                14 => chunk[208..210].copy_from_slice(&(0x2800u16 + (b % 32) as u16).to_le_bytes()),
                _ => {}
            }
        }
        let raw = Raw { kind, dims: vec![cols as u64, rows as u64], data };
        let weights = raw.floats().unwrap();
        let w = g.mat(raw).unwrap();
        for batch in [1, 3, 8, 17, 33, 48, 64, 70, 130] {
            let input = some(&mut random, batch * cols);
            let x = g.row(&input).unwrap();
            let want: Vec<f32> = input
                .chunks_exact(cols)
                .flat_map(|row| {
                    weights
                        .chunks_exact(cols)
                        .map(move |w| row.iter().zip(w).map(|(a, b)| a * b).sum::<f32>())
                })
                .collect();
            let y = g.mul(&w, &x).unwrap();
            let got = g.host(&y).unwrap();
            // The same sums through the activation, which other code writes.
            let capped = g.host(&g.mul_capped(&w, &x, 4.).unwrap()).unwrap();
            for (c, y) in capped.iter().zip(&got) {
                let want = (4. * (y / 4.).tanh()).max(0.).powi(2);
                assert!((c - want).abs() <= 1e-3 * want.max(1.), "kind {kind} batch {batch}: capped {c}, want {want}");
            }
            for (idx, (g_v, w_v)) in got.iter().zip(&want).enumerate() {
                let row_in = &input[(idx / rows) * cols..(idx / rows + 1) * cols];
                let row_w = &weights[(idx % rows) * cols..(idx % rows + 1) * cols];
                let l1: f32 = row_in.iter().zip(row_w).map(|(a, b)| (a * b).abs()).sum();
                let rel = if batch >= 8 && kind != 0 { 1e-3 } else { 2e-4 };
                let tol = rel * l1.max(1.);
                assert!(
                    (g_v - w_v).abs() <= tol,
                    "kind {kind} batch {batch}: got {g_v}, want {w_v}, l1 {l1}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires Vulkan"]
fn dp4a_dot_products_match_cpu() {
    let mut random = Random(73);
    let (cols, rows) = (1024usize, 64usize);
    let input = some(&mut random, cols);
    let specs: &[(u32, usize, usize)] = &[
        (2, 32, 18),
        (3, 32, 20),
        (6, 32, 22),
        (7, 32, 24),
        (8, 32, 34),
        (10, 256, 84),
        (11, 256, 110),
        (12, 256, 144),
        (13, 256, 176),
        (14, 256, 210),
    ];
    // Test on every available Vulkan compute device (e.g. NVIDIA Wave32 + AMD RADV forced Wave32).
    let devices = super::driver::enumerate();
    assert!(!devices.is_empty());
    for probe in devices {
        let g = Vulkan::new(&Engine::new(probe.ordinal).unwrap(), 0);
        let x = g.row(&input).unwrap();
        for &(kind, block, bytes) in specs {
            let count = (cols * rows) / block;
            let mut data = vec![0u8; count * bytes];
            for (b, chunk) in data.chunks_exact_mut(bytes).enumerate() {
                for (i, byte) in chunk.iter_mut().enumerate() {
                    *byte = ((b * 41 + i * 23 + kind as usize * 17) & 0xFF) as u8;
                }
                match kind {
                    2 | 6 | 8 => chunk[0..2].copy_from_slice(&(0x2800u16 + (b % 64) as u16).to_le_bytes()),
                    3 | 7 | 12 | 13 => {
                        chunk[0..2].copy_from_slice(&(0x2800u16 + (b % 32) as u16).to_le_bytes());
                        chunk[2..4].copy_from_slice(&(0x2400u16 + (b % 32) as u16).to_le_bytes());
                    }
                    10 => {
                        chunk[80..82].copy_from_slice(&(0x2800u16 + (b % 32) as u16).to_le_bytes());
                        chunk[82..84].copy_from_slice(&(0x2400u16 + (b % 32) as u16).to_le_bytes());
                    }
                    11 => chunk[108..110].copy_from_slice(&(0x2800u16 + (b % 32) as u16).to_le_bytes()),
                    14 => chunk[208..210].copy_from_slice(&(0x2800u16 + (b % 32) as u16).to_le_bytes()),
                    _ => {}
                }
            }
            let raw = Raw { kind, dims: vec![cols as u64, rows as u64], data };
            let weights = raw.floats().unwrap();
            let w = g.mat(raw).unwrap();
            let y = g.mul(&w, &x).unwrap();
            let got = g.host(&y).unwrap();
            let want: Vec<f32> = weights
                .chunks_exact(cols)
                .map(|row| input.iter().zip(row).map(|(a, b)| a * b).sum::<f32>())
                .collect();
            for (row_w, (&g_v, &w_v)) in weights.chunks_exact(cols).zip(got.iter().zip(&want)) {
                let l1: f32 = input.iter().zip(row_w).map(|(a, b)| (a * b).abs()).sum();
                assert!(
                    (g_v - w_v).abs() <= 0.005 * l1.max(1.),
                    "device {} dp4a kind {kind}: got {g_v}, want {w_v}, l1 {l1}",
                    probe.name
                );
            }
        }
    }
}

/// Uploads beside the kernels neither overtake those that read the old bytes nor come late for the next ones.
#[test]
#[ignore = "requires Vulkan"]
fn uploads_beside_kernels_keep_their_order() {
    let g = device();
    let e = g.engine();
    const N: usize = 1 << 20;
    let data = |k: usize| -> Vec<u8> { (0..N).flat_map(|i| ((k * 7 + i % 1000) as f32).to_le_bytes()).collect() };
    let same = super::standard::Vector(std::rc::Rc::new(e.0.allocate(4 * N, false).unwrap()));
    let one = e.upload(&vec![1.; N]).unwrap();
    let mut sums = vec![];
    for k in 0..40 {
        let bytes = data(k);
        // Memory of its own, which the pool gives again and again, and a buffer that the last kernel may still read.
        let own = super::standard::Vector(std::rc::Rc::new(e.0.allocate_unused(4 * N).unwrap()));
        e.0.write_beside(&own.0, &[(0, &bytes)]).unwrap();
        // Two halves, the second one first.
        e.0.write_beside(&same.0, &[(2 * N, &bytes[2 * N..])]).unwrap();
        e.0.write_beside(&same.0, &[(0, &bytes[..2 * N])]).unwrap();
        sums.push([e.add(&own, &one).unwrap(), e.add(&same, &one).unwrap()]);
        if k % 3 == 0 { e.0.flush().unwrap(); }
    }
    for (k, pair) in sums.iter().enumerate() {
        for y in pair {
            let y = e.download(y).unwrap();
            assert!(y.iter().enumerate().all(|(i, y)| *y == (k * 7 + i % 1000 + 1) as f32), "upload {k}");
        }
    }
    // Values travel while other work follows, also when more come than one batch holds.
    let late: Vec<_> = sums.iter().map(|p| e.0.read_later(&[&p[0].0, &p[1].0]).unwrap()).collect();
    for (k, y) in late.into_iter().enumerate() {
        let y = y.wait().unwrap();
        assert!(y.len() == 2 * N && y[0] == (k * 7 + 1) as f32 && y[N] == y[0]);
    }
}
