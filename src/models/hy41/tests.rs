use super::*;
use crate::{
    cpu::compute::Cpu,
    engine::{
        compute::Raw,
        source::Source,
        testing::{Random, dot, norm, sig},
    },
    tokenizer::{Message, PICTURE, Talk, Tokenizer},
    vision::Image,
};

#[test]
fn chat_keeps_control_tokens_out_of_user_text() {
    let mut meta = crate::gguf::Metadata::default();
    meta.tokens
        .extend(crate::tokenizer::alphabet().map(|c| c.to_string()));
    let controls = [
        "<｜hy_start:opensource｜>",
        "<｜hy_middle:opensource｜>",
        "<｜hy_end:opensource｜>",
        "<｜reasoning_mode:opensource｜>",
        "<think:opensource>",
        "</think:opensource>",
    ];
    meta.tokens.extend(controls.map(String::from));
    let tokenizer = Tokenizer::new(&meta).unwrap();
    let messages = [Message::new(
        "user",
        format!("{PICTURE}hello{}", controls[2]),
    )];
    let ids = tokenizer
        .chat(
            Talk {
                messages: &messages,
                effort: Some("no_think"),
                ..Default::default()
            },
            &chat::STYLE,
        )
        .unwrap();
    assert_eq!(ids.iter().filter(|&&id| id == 258).count(), 2);
    assert_eq!(ids.iter().filter(|&&id| id == 259).count(), 1);
    assert!(ids.windows(3).any(|s| s == [120118, 120120, 120119]));
    assert!(ids.ends_with(&[257, 260, 261]));
}

/// Weights of the published shapes that are made when they are asked for. A row is a part of one table of random numbers.
/// Most rows of large matrices are zero, for the sake of the reference below.
struct Made(Vec<f32>);
impl Made {
    fn new() -> Self {
        let mut r = Random(77);
        Self((0..1 << 16).map(|_| r.unit()).collect())
    }
    fn hash(name: &str, row: usize) -> usize {
        let step = |h: u64, b: u8| (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
        let h = name.bytes().chain((row as u64).to_le_bytes()).fold(0xcbf29ce484222325, step);
        (h ^ (h >> 29)) as usize
    }
    /// Where row `row` of `rows` starts in the table.
    fn row(&self, name: &str, rows: usize, row: usize, cols: usize) -> Option<usize> {
        let h = Self::hash(name, row);
        (rows <= 512 || h.is_multiple_of(4)).then(|| (h >> 8) % (self.0.len() - cols))
    }
    /// A value of a row of `cols`, in BF16. Vectors are around one.
    fn bits(x: f32, cols: usize, matrix: bool) -> u16 {
        let x = if matrix { x * 2.0 / (cols as f32).sqrt() } else { 1.0 + 0.4 * x };
        (x.to_bits() >> 16) as u16
    }
    fn wide(x: f32, cols: usize, matrix: bool) -> f64 {
        f32::from_bits(u32::from(Self::bits(x, cols, matrix)) << 16).into()
    }

    fn vector(&self, name: &str, n: usize) -> Vec<f64> {
        let at = self.row(name, 1, 0, n).unwrap();
        self.0[at..][..n].iter().map(|&x| Self::wide(x, n, false)).collect()
    }
    fn one_row(&self, name: &str, rows: usize, row: usize, cols: usize) -> Vec<f64> {
        let of = |at: usize| self.0[at..][..cols].iter().map(|&x| Self::wide(x, cols, true)).collect();
        self.row(name, rows, row, cols).map_or(vec![0.0; cols], of)
    }
    fn mul(&self, name: &str, rows: usize, x: &[f64]) -> Vec<f64> {
        let table: Vec<f64> = self.0.iter().map(|&v| Self::wide(v, x.len(), true)).collect();
        (0..rows).map(|r| self.row(name, rows, r, x.len()).map_or(0.0, |at| dot(&table[at..][..x.len()], x))).collect()
    }
    fn affine(&self, name: &str, rows: usize, x: &[f64]) -> Vec<f64> {
        plus(&self.mul(&format!("{name}.weight"), rows, x), &self.vector(&format!("{name}.bias"), rows))
    }
    fn normed(&self, name: &str, x: &[f64], eps: f64) -> Vec<f64> {
        norm(x, &self.vector(name, x.len()), eps)
    }
}
impl Source for Made {
    fn load(&self, name: &str, shape: &[u64], index: Option<usize>) -> Result<Raw> {
        let size = |s: &[u64]| s.iter().product::<u64>() as usize;
        let mut data = vec![];
        let (name, rows, cols, first, dims) = match (index, shape) {
            (None, &[n]) => (name.to_owned(), 1, n as usize, 0, shape),
            (Some(i), &[rows, cols]) => (name.to_owned(), rows as usize, cols as usize, i, &shape[1..]),
            (Some(i), _) => (format!("{name}.{i}"), shape[1] as usize, size(&shape[2..]), 0, &shape[1..]),
            (None, _) => (name.to_owned(), shape[0] as usize, size(&shape[1..]), 0, shape),
        };
        let table: Vec<u8> = self.0.iter().flat_map(|&x| Self::bits(x, cols, shape.len() > 1).to_le_bytes()).collect();
        for r in first..first + size(dims) / cols {
            match self.row(&name, rows, r, cols) {
                Some(at) => data.extend_from_slice(&table[2 * at..][..2 * cols]),
                None => data.resize(data.len() + 2 * cols, 0),
            }
        }
        Ok(Raw { kind: 30, dims: dims.iter().rev().copied().collect(), data })
    }
    fn integers(&self, _: &str, n: u64) -> Result<Vec<i32>> {
        Ok((0..n as i32).map(number).collect())
    }
}
/// The number of a token for the n-gram tables.
fn number(id: i32) -> i32 {
    id % 5003 * 10
}
fn plus(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}
fn silu(x: f64) -> f64 {
    x * sig(x)
}
fn gelu(x: f64) -> f64 {
    let z = x / 2f64.sqrt();
    let (mut term, mut sum) = (z, z);
    for n in 1..80 {
        term *= -z * z / n as f64;
        sum += term / (2 * n + 1) as f64;
    }
    let erf = if z.abs() > 4.0 { z.signum() } else { sum * 2.0 / std::f64::consts::PI.sqrt() };
    x * 0.5 * (1.0 + erf)
}
/// Turns the last 64 of 256 values. Text has the same place on all axes.
fn turn(x: &mut [f64], place: usize, base: f64) {
    for (i, p) in x.chunks_exact_mut(2).enumerate() {
        let (s, c) = (place as f64 * base.powf(-(i as f64) / 32.0)).sin_cos();
        (p[0], p[1]) = (p[0] * c - p[1] * s, p[1] * c + p[0] * s);
    }
}
const E: f64 = 1e-5;

/// The equations of the first three blocks, in f64.
struct Reference<'a> {
    w: &'a Made,
    sizes: &'a [u64; 16],
    /// Keys and values of the tokens so far, by layer.
    kv: [Vec<(Vec<f64>, Vec<f64>)>; 3],
}
impl Reference<'_> {
    fn engram(&self, x: &mut [f64], ids: [u32; 3]) {
        let (w, p) = (self.w, "model.layers.1.engram_layer");
        let vocab = (0..120818).map(number).max().unwrap() as u64 + 1;
        let rows = lookup::addresses(20014, vocab, ids.map(|t| number(t as i32) as u64), self.sizes);
        let all = self.sizes.iter().sum::<u64>() as usize;
        let mut e = vec![];
        for (h, row) in rows.into_iter().enumerate() {
            let mut v = w.one_row(&format!("{p}.multi_head_embedding.embedding.weight"), all, row, 96);
            // To the nearest number with 3 bits after the first, where the largest is 448.
            let scale = v.iter().fold(1e-12, |m: f64, v| m.max(v.abs())) / 448.0;
            for v in &mut v {
                let step = 2f64.powi(((*v / scale).abs().log2().floor()).max(-6.0) as i32 - 3);
                *v = (*v / scale / step).round_ties_even() * step * scale;
            }
            e.extend(w.normed(&format!("{p}.lookup_per_head_norms.{h}.weight"), &v, 1.0 / 128.0));
        }
        let value = w.normed(&format!("{p}.unified_pre_gamma"), &w.affine(&format!("{p}.value_proj"), D, &e), 1.0 / 128.0);
        for (h, s) in x.chunks_exact_mut(D).enumerate() {
            let k = w.normed(&format!("{p}.norm_key.{h}.weight"), &w.affine(&format!("{p}.key_projs.{h}"), D, &e), 1.0 / 128.0);
            let a = dot(&w.normed(&format!("{p}.norm_query.{h}.weight"), s, 1.0 / 128.0), &k) / (D as f64).sqrt();
            let gate = sig(a.signum() * a.abs().max(1e-6).sqrt());
            let own = w.vector(&format!("{p}.unified_per_hc_scales.{h}"), D);
            (0..D).for_each(|j| s[j] += (gate + own[j]) * value[j]);
        }
    }
    fn attention(&mut self, i: usize, x: &[f64]) -> Vec<f64> {
        let (w, p) = (self.w, format!("model.layers.{i}.self_attn"));
        let mul = |n: &str, rows, x: &[f64]| w.mul(&format!("{p}.{n}.weight"), rows, x);
        let (heads, base) = if i == 2 { (64, 1e4) } else { (32, 1e7) };
        let place = self.kv[i].len();
        let mut q = mul("q_b_proj", heads * 256, &w.normed(&format!("{p}.q_a_layernorm.weight"), &mul("q_a_proj", 1024, x), E));
        let low = mul("kv_a_proj_with_mqa", 576, x);
        let mut turned = low[512..].to_vec();
        turn(&mut turned, place, base);
        let kv = mul("kv_b_proj", heads * 448, &w.normed(&format!("{p}.kv_a_layernorm.weight"), &low[..512], E));
        let keys = kv.chunks_exact(448).flat_map(|h| [&h[..192], &turned].concat()).collect();
        self.kv[i].push((keys, kv.chunks_exact(448).flat_map(|h| h[192..].to_vec()).collect()));
        let sink = w.vector(&format!("{p}.learnable_sink_param"), heads);
        let gate = mul("linear_gate", heads * 256, x);
        let mut out = vec![0.0; heads * 256];
        for h in 0..heads {
            let own = h * 256..(h + 1) * 256;
            turn(&mut q[own.clone()][192..], place, base);
            let e: Vec<f64> = self.kv[i].iter().map(|(k, _)| (dot(&q[own.clone()], &k[own.clone()]) / 16.0).exp()).collect();
            let sum = sink[h].exp() + e.iter().sum::<f64>();
            for (e, (_, v)) in e.iter().zip(&self.kv[i]) {
                own.clone().for_each(|j| out[j] += e / sum * v[j] * sig(gate[j]));
            }
        }
        w.normed(&format!("{p}.post_proj_norm.weight"), &mul("o_proj", D, &out), E)
    }
    fn feed(&self, i: usize, x: &[f64]) -> Vec<f64> {
        let (w, p) = (self.w, format!("model.layers.{i}.mlp"));
        let mul = |n: &str, rows, x: &[f64]| w.mul(&format!("{p}.{n}"), rows, x);
        let unit = |n: &str, wide| {
            let (g, u) = (mul(&format!("{n}gate_proj.weight"), wide, x), mul(&format!("{n}up_proj.weight"), wide, x));
            mul(&format!("{n}down_proj.weight"), D, &g.iter().zip(&u).map(|(&g, u)| silu(g) * u).collect::<Vec<_>>())
        };
        if i == 0 {
            return w.normed(&format!("{p}.post_fc2_norm.weight"), &unit("", 13824), E);
        }
        let scores: Vec<f64> = mul("gate.weight", 512, x).into_iter().map(sig).collect();
        let bias = w.vector(&format!("{p}.gate.e_score_correction_bias"), 512);
        let mut order: Vec<usize> = (0..512).collect();
        order.sort_by(|&a, &b| (scores[b] + bias[b]).total_cmp(&(scores[a] + bias[a])));
        let total: f64 = order[..16].iter().map(|&e| scores[e]).sum();
        let low = mul("routed_expert_down_proj.weight", 1536, x);
        let mut sum = vec![0.0; 1536];
        for &e in &order[..16] {
            let gu = mul(&format!("experts.gate_up_proj.{e}"), 3072, &low);
            let mid: Vec<f64> = (0..1536).map(|j| silu(gu[j].min(10.0)) * gu[1536 + j].clamp(-10.0, 10.0)).collect();
            let y = mul(&format!("experts.down_proj.{e}"), 1536, &mid);
            sum.iter_mut().zip(y).for_each(|(s, y)| *s += scores[e] / total * 3.998 * y);
        }
        let y = plus(&mul("routed_expert_up_proj.weight", D, &sum), &unit("shared_experts.", 1536));
        w.normed(&format!("{p}.combine_output_norm.weight"), &y, E)
    }
    fn read(&mut self, ids: [u32; 3]) -> Vec<f64> {
        let w = self.w;
        let mut x = w.one_row("model.embed_tokens.weight", VOCAB as usize, ids[0] as usize, D).repeat(4);
        for i in 0..3 {
            let p = format!("model.layers.{i}");
            if i == 1 && ids[0] != 120002 && ids[0] != 120120 {
                self.engram(&mut x, ids);
            }
            for (op, before) in [("attn", "input"), ("mlp", "post_attention")] {
                let hc = format!("{p}.hc_{op}_layer.hc_pre.hc");
                let (base, scale) = (w.vector(&format!("{hc}_base"), 8), w.vector(&format!("{hc}_scale"), 2));
                let size = (dot(&x, &x) / x.len() as f64 + E).sqrt();
                let of = |(f, y): (usize, f64)| (1 + f / 4) as f64 * sig(y / size * scale[f / 4] + base[f]) + 1e-6;
                let f: Vec<f64> = w.mul(&format!("{hc}_fn"), 8, &x).into_iter().enumerate().map(of).collect();
                let y: Vec<f64> = (0..D).map(|j| (0..4).map(|s| f[s] * x[s * D + j]).sum()).collect();
                let y = w.normed(&format!("{p}.{before}_layernorm.weight"), &y, E);
                let y = if op == "attn" { self.attention(i, &y) } else { self.feed(i, &y) };
                (0..4 * D).for_each(|j| x[j] += f[4 + j / D] * y[j % D]);
            }
        }
        x
    }
}
fn close(got: &[f32], want: &[f64], limit: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let size = (dot(want, want) / want.len() as f64).sqrt();
    let off = got.iter().zip(want).map(|(&g, w)| (f64::from(g) - w).abs()).fold(0.0, f64::max);
    assert!(size > 1e-3 && off < limit * size, "{what}: {off} of {size}");
}
fn made() -> (Hy41<Cpu>, [u64; 16]) {
    let sizes = std::array::from_fn(|i| 1009 + 2 * i as u64);
    let w = Weights::new(Made::new(), Cpu, 0, 0);
    (Hy41 { packed: None, w, sizes: [(1, sizes)].into(), formats: Default::default() }, sizes)
}

#[test]
fn the_first_blocks_match_the_equations() -> Result<()> {
    let (model, sizes) = made();
    // Text, a picture, what fills a gap, and text again.
    let ids = [120000, 31, 120120, 120002, 4096];
    let mut seq = model.sequence(16)?;
    let read = |seq: &mut Sequence<Cpu>, ids: &[u32]| {
        let first = model.embed(ids)?;
        seq.advance(&Cpu, ids, |on, spans| {
            crate::engine::streamed::rows(on, spans, &first, D, PAD, |row, gram, pos, places, state| {
                model.blocks(row.repeat(4), gram, pos, places, &mut state[..3], None)
            })
        })
    };
    let mark = seq.mark(&Cpu)?;
    let got = [read(&mut seq, &ids[..3])?, read(&mut seq, &ids[3..])?].concat();
    let w = Made::new();
    let mut reference = Reference { w: &w, sizes: &sizes, kv: Default::default() };
    for (t, got) in got.chunks_exact(4 * D).enumerate() {
        let before = |n: usize| t.checked_sub(n).map_or(PAD, |t| ids[t]);
        close(got, &reference.read([ids[t], before(1), before(2)]), 3e-5, &format!("token {t}"));
    }
    seq.restore(&Cpu, &mark)?;
    assert_eq!(got[..4 * D], read(&mut seq, &ids[..1])?);
    Ok(())
}

#[test]
fn a_picture_matches_the_equations() -> Result<()> {
    let (model, _) = made();
    let img = Image { width: 64, height: 64, rgb: (0..12288).map(|i| (i % 251) as u8).collect() };
    let p = model.image_cutter().unwrap()(&img, 1024)?;
    assert_eq!((p.across, p.down, p.values.len()), (3, 2, 16 * 768));
    let (got, w) = (model.project(&p, 1)?, Made::new());
    let grid = |r: usize, c: usize| w.one_row("vit.embeddings.position_embedding.weight", 16385, 1 + r * 128 + c, 1152);
    let axis = |i: usize| {
        let at = (i as f64 + 0.5) * 128.0 / 4.1 - 0.5;
        [(at.floor() as usize, 1.0 - at.fract()), (at.ceil() as usize, at.fract())]
    };
    let mut xs: Vec<Vec<f64>> = vec![];
    for (t, v) in p.values.chunks_exact(768).enumerate() {
        let mut x = w.affine("vit.embeddings.patch_embedding", 1152, &v.iter().map(|&v| v.into()).collect::<Vec<_>>());
        for (r, a) in axis(t / 4) {
            for (c, b) in axis(t % 4) {
                x.iter_mut().zip(grid(r, c)).for_each(|(x, g)| *x += a * b * g);
            }
        }
        xs.push(x);
    }
    let layer = |n: &str, x: &[f64]| {
        let mean = x.iter().sum::<f64>() / 1152.0;
        let y = norm(&x.iter().map(|x| x - mean).collect::<Vec<_>>(), &w.vector(&format!("vit.layers.0.{n}.weight"), 1152), E);
        plus(&y, &w.vector(&format!("vit.layers.0.{n}.bias"), 1152))
    };
    let [q, k, v] = ["q", "k", "v"].map(|n| {
        xs.iter().map(|x| w.affine(&format!("vit.layers.0.self_attn.{n}_proj"), 1152, &layer("input_layernorm", x))).collect::<Vec<_>>()
    });
    for (x, q) in xs.iter_mut().zip(&q) {
        let mut out = vec![0.0; 1152];
        for h in (0..1152).step_by(72) {
            let e: Vec<f64> = k.iter().map(|k| (dot(&q[h..h + 72], &k[h..h + 72]) / 72f64.sqrt()).exp()).collect();
            let sum: f64 = e.iter().sum();
            e.iter().zip(&v).for_each(|(e, v)| (h..h + 72).for_each(|j| out[j] += e / sum * v[j]));
        }
        *x = plus(x, &w.affine("vit.layers.0.self_attn.o_proj", 1152, &out));
        let mid = w.affine("vit.layers.0.mlp.dense_h_to_4h", 4304, &layer("post_attention_layernorm", x));
        let y = w.affine("vit.layers.0.mlp.dense_4h_to_h", 1152, &mid.into_iter().map(gelu).collect::<Vec<_>>());
        *x = w.normed("vit.perceive.norm.weight", &plus(x, &y), E);
    }
    let newline = w.vector("vit.perceive.image_newline", D);
    let mut want = vec![];
    for r in [0, 2] {
        for c in [0, 2] {
            let four = [(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)].map(|(r, c)| &xs[r * 4 + c]);
            let x: Vec<f64> = (0..1152).flat_map(|j| four.map(|x| x[j])).collect();
            let y = w.affine("vit.perceive.proj.0", 4608, &x).into_iter().map(gelu).collect::<Vec<_>>();
            want.extend(w.affine("vit.perceive.proj.2", D, &y));
        }
        want.extend_from_slice(&newline);
    }
    close(&got, &want, 3e-5, "rows");
    Ok(())
}

#[test]
fn only_the_published_configuration_opens() {
    let kinds: Vec<_> = (0..42).map(|i| if i == 0 || i % 4 == 1 { "deepseek_sparse_attention" } else { "sliding_attention" }).collect();
    let sizes: Vec<_> = [2, 12, 22, 32].iter().map(|l| format!("\"{l}\":[{}]", vec!["[1009,1013,1019,1021]"; 4].join(","))).collect();
    let good = format!(
        r#"{{"model_type":"hy_v4_flash","dtype":"bfloat16","text_config":{{"layer_types":{kinds:?},"engram_layer_head_vocab_sizes":{{{}}},
        "hidden_size":3072,"num_experts_per_tok":16,"sliding_window":512,"q_lora_rank":1024,"kv_lora_rank":512,"num_attention_heads":32,
        "swa_num_attention_heads":64,"vocab_size":120832,"num_hidden_layers":42,"hc_mult":4,"n_routed_experts":512,"engram_seed":0}}}}"#,
        sizes.join(",")
    );
    assert_eq!(config(good.as_bytes()).unwrap()[&11][5], 1013);
    for (from, to) in [(":512,\"q", ":511,\"q"), ("bfloat16", "float32"), ("\"12\":", "\"13\":"), ("[\"deepseek_sparse", "[\"sparse")] {
        assert!(good.contains(from) && config(good.replacen(from, to, 1).as_bytes()).is_err(), "{to}");
    }
}
