//! A small synthetic model with every kind of layer, against a reference in f64 written from the equations.
use super::*;
use crate::{
    basalt::tests::Scratch,
    cpu::{compute::Cpu, kv},
    engine::{
        Model as _,
        rows::Area,
        ngram::{self, Drafts as _},
        testing::{self, Random, dot, sig},
        text::{self, Part, Text},
    },
    shards,
    vision::view::Picture,
};
use std::{collections::HashMap, path::PathBuf, rc::Rc};

const W: usize = 32;
const S: usize = 4;
const WIDE: usize = S * W;
const LOW: usize = 8;
const VOCAB: usize = 40;
/// Heads, K/V heads, width; index heads and width; blocks of the index that are read, and tokens in one.
const A: [usize; 3] = [4, 2, 32];
const I: [usize; 2] = [2, 16];
const TOP: usize = 2;
const RATIO: usize = 4;
const TURN: usize = 8;
/// Heads, key heads, key and value width.
const D: [usize; 4] = [4, 2, 8, 16];
const E: [usize; 3] = [6, 2, 24];
const RECURRENT: [i64; 6] = [1, 1, 0, 1, 0, 0];
const LAYERS: usize = 5;
const EOS: u32 = 3;
const FACTORS: [i64; 3] = [23703573157769, 20109073645365, 8052911324071];
const SIZES: [i64; 4] = [11, 13, 17, 19];
const OFFSETS: [i64; 4] = [0, 11, 24, 41];
const EPS: f64 = 1e-6;

struct File {
    _dir: Scratch,
    path: PathBuf,
    w: HashMap<String, Vec<f64>>,
}

fn file(drafts: usize) -> File {
    file_with(drafts, false)
}
/// `rates`: `ssm_a` has the negative rates of decay, and not their logarithms.
fn file_with(drafts: usize, rates: bool) -> File {
    file_in(drafts, rates, 0)
}
/// `experts`: the GGUF type of their matrices, of plain numbers.
fn file_in(drafts: usize, rates: bool, experts: u32) -> File {
    let mut r = Random(4242);
    let (mut tensors, mut w) = (vec![], HashMap::new());
    let mut put = |name: String, dims: &[usize], center: f32, spread: f32| {
        let x: Vec<f32> = (0..dims.iter().product()).map(|_| center + spread * r.unit()).collect();
        let stored: Vec<f32> = if rates && name.ends_with("ssm_a") { x.iter().map(|a| -a.exp()).collect() } else { x.clone() };
        let mut raw = Raw::of_floats(&stored, dims.iter().map(|&d| d as u64).collect());
        if experts != 0 && name.contains("_exps.") {
            let half = |v: &f32| if experts == 1 { crate::quant::half::from_f32(*v) } else { (v.to_bits() >> 16) as u16 };
            raw = Raw { kind: experts, data: stored.iter().flat_map(|v| half(v).to_le_bytes()).collect(), ..raw };
        }
        tensors.push((name.clone(), raw));
        w.insert(name, x.into_iter().map(f64::from).collect::<Vec<f64>>());
    };
    let stream = |put: &mut dyn FnMut(String, &[usize], f32, f32), n: String, writes: bool| {
        let (what, rows) = if writes { ("down_inject", LOW + S) } else { ("down", LOW) };
        put(format!("{n}_{what}.weight"), &[WIDE, rows], 0.0, 0.3);
        put(format!("{n}_norm.weight"), &[WIDE], 1.0, 0.4);
        put(format!("{n}_up.weight"), &[LOW, WIDE], 0.0, 0.6);
    };
    put("token_embd.weight".into(), &[W, VOCAB], 0.0, 1.0);
    put("output.weight".into(), &[W, VOCAB], 0.0, 0.5);
    stream(&mut put, "output_hc".into(), false);
    put("per_layer_token_embd.weight".into(), &[W / 4, 60], 0.0, 1.0);
    let [heads, kv, head] = A;
    let [dh, kh, dk, dv] = D;
    for (i, &recurrent) in RECURRENT.iter().enumerate().take(LAYERS + drafts) {
        let n = |what: &str| format!("blk.{i}.{what}");
        stream(&mut put, n("hc_attn"), true);
        stream(&mut put, n("hc_ffn"), true);
        if recurrent == 1 {
            let (key, value) = (kh * dk, dh * dv);
            put(n("attn_qkv_gate.weight"), &[W, 2 * (key + value)], 0.0, 0.4);
            put(n("ssm_a"), &[dh], 0.2, 0.9);
            put(n("ssm_dt.bias"), &[dh], -1.0, 0.8);
            put(n("ssm_beta_alpha.weight"), &[W, 2 * dh], 0.0, 0.4);
            put(n("ssm_conv1d.weight"), &[4, 2 * key + value], 0.2, 0.7);
            put(n("ssm_norm.weight"), &[dv], 1.0, 0.4);
            put(n("ssm_out.weight"), &[value, W], 0.0, 0.3);
        } else {
            put(n("attn_q.weight"), &[W, 2 * heads * head], 0.0, 0.4);
            put(n("attn_k.weight"), &[W, kv * head], 0.0, 0.4);
            put(n("attn_v.weight"), &[W, kv * head], 0.0, 0.4);
            put(n("attn_output.weight"), &[heads * head, W], 0.0, 0.3);
            put(n("attn_q_norm.weight"), &[head], 1.0, 0.4);
            put(n("attn_k_norm.weight"), &[head], 1.0, 0.4);
            put(n("indexer.q_proj.weight"), &[W, I[0] * I[1]], 0.0, 0.4);
            put(n("indexer.k_proj.weight"), &[W, I[1]], 0.0, 0.4);
            put(n("indexer.q_norm.weight"), &[I[1]], 1.0, 0.4);
            put(n("indexer.k_norm.weight"), &[I[1]], 1.0, 0.4);
        }
        put(n("ffn_gate_inp.weight"), &[W, E[0]], 0.0, 0.5);
        put(n("ffn_gate_inp_shexp.weight"), &[W], 0.0, 0.5);
        for (kind, a, b) in [("gate", W, E[2]), ("up", W, E[2]), ("down", E[2], W)] {
            put(n(&format!("ffn_{kind}_exps.weight")), &[a, b, E[0]], 0.0, 0.4);
            put(n(&format!("ffn_{kind}_shexp.weight")), &[a, b], 0.0, 0.4);
        }
    }
    put("blk.1.ple_key.weight".into(), &[W, WIDE], 0.0, 0.4);
    put("blk.1.ple_value.weight".into(), &[W, W], 0.0, 0.4);
    put("blk.1.ple_conv1d.weight".into(), &[4, WIDE], 0.1, 0.5);
    for what in ["query", "key", "conv"] {
        put(format!("blk.1.ple_norm_{what}.weight"), &[WIDE], 1.0, 0.4);
    }
    if drafts > 0 {
        let n = |what: &str| format!("blk.{LAYERS}.nextn.{what}");
        put(n("eh_proj.weight"), &[2 * W, W], 0.0, 0.3);
        put(n("enorm.weight"), &[W], 1.0, 0.4);
        put(n("hnorm.weight"), &[WIDE], 1.0, 0.4);
        stream(&mut put, n("hc_head"), false);
    }
    let ints = [
        ("block_count", LAYERS + drafts),
        ("context_length", 4096),
        ("embedding_length", W),
        ("attention.head_count", heads),
        ("attention.head_count_kv", kv),
        ("attention.key_length", head),
        ("expert_count", E[0]),
        ("expert_used_count", E[1]),
        ("expert_feed_forward_length", E[2]),
        ("expert_shared_feed_forward_length", E[2]),
        ("nextn_predict_layers", drafts),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", dk),
        ("ssm.group_count", kh),
        ("ssm.time_step_rank", dh),
        ("ssm.inner_size", dh * dv),
        ("rope.dimension_count", TURN),
        ("hyper_connection.count", S),
        ("hyper_connection.low_rank", LOW),
        ("attention.indexer.head_count", I[0]),
        ("attention.indexer.key_length", I[1]),
        ("attention.indexer.top_k", TOP * RATIO),
        ("ple.ngram_size", 3),
        ("ple.conv_kernel", 4),
        ("ple.eos_token_id", EOS as usize),
        ("embedding_length_per_layer_input", W / 4),
    ]
    .map(|(k, v)| (k, v as u32));
    let ratios: Vec<i64> = RECURRENT.iter().map(|r| if *r == 1 { 1 } else { RATIO as i64 }).collect();
    let lists: [(&str, &[i64]); 7] = [
        ("attention.recurrent_layers", &RECURRENT[..LAYERS + drafts]),
        ("attention.compress_ratios", &ratios[..LAYERS + drafts]),
        ("ple.layers", &[1]),
        ("ple.layer_multipliers", &FACTORS),
        ("ple.head_vocab_sizes", &SIZES),
        ("ple.head_offsets", &OFFSETS),
        ("rope.dimension_sections", &[2, 1, 1, 0]),
    ];
    let dir = Scratch::new();
    let path = dir.path().join("small.gguf");
    let floats = [("attention.layer_norm_rms_epsilon", 1e-6), ("rope.freq_base", 1e4)];
    shards::write(&path, "qwen4exp", &ints, &floats, &lists, &tensors);
    File { _dir: dir, path, w }
}

// ---- the reference: one text from its start, token by token

fn silu(x: f64) -> f64 {
    x * sig(x)
}
fn norm(x: &[f64], gain: &[f64]) -> Vec<f64> {
    testing::norm(x, gain, EPS)
}
/// Where each token is. Text goes on behind the longer side of an image.
fn places(n: usize, images: &[Picture]) -> Vec<[usize; 3]> {
    let (mut all, mut next) = (vec![], 0);
    while all.len() < n {
        match images.iter().find(|p| p.area.at as usize == all.len()) {
            Some(p) => {
                let (down, across) = p.area.grid.unwrap();
                all.extend((0..down * across).map(|i| [next, next + (i / across) as usize, next + (i % across) as usize]));
                next += down.max(across) as usize;
            }
            None => {
                all.push([next; 3]);
                next += 1;
            }
        }
    }
    all
}
fn turn(x: &mut [f64], place: [usize; 3]) {
    for i in 0..TURN / 2 {
        let (s, c) = (place[[0, 1, 2, 0][i]] as f64 / 1e4f64.powf(2.0 * i as f64 / TURN as f64)).sin_cos();
        let (a, b) = (x[i], x[i + TURN / 2]);
        (x[i], x[i + TURN / 2]) = (a * c - b * s, a * s + b * c);
    }
}
impl File {
    fn t(&self, name: &str) -> &[f64] {
        self.w.get(&format!("{name}.weight")).or_else(|| self.w.get(name)).unwrap()
    }
    fn mul(&self, name: &str, x: &[f64]) -> Vec<f64> {
        self.t(name).chunks_exact(x.len()).map(|row| dot(row, x)).collect()
    }
    /// The input that the streams of a token give, and how strongly each takes the output.
    fn read(&self, n: &str, streams: &[f64], writes: bool) -> (Vec<f64>, Vec<f64>) {
        let gain = self.t(&format!("{n}_norm"));
        let x: Vec<f64> = (0..S).flat_map(|s| norm(&streams[s * W..][..W], &gain[s * W..])).collect();
        let small = self.mul(&format!("{n}_down{}", if writes { "_inject" } else { "" }), &x);
        let low: Vec<f64> = small[..LOW].iter().map(|v| silu(v / S as f64)).collect();
        let gate = self.mul(&format!("{n}_up"), &low);
        let y = (0..W).map(|i| (0..S).map(|s| x[s * W + i] * sig(gate[s * W + i])).sum::<f64>() / S as f64).collect();
        (y, small[LOW..].iter().map(|v| 2.0 * sig(v / S as f64)).collect())
    }
    fn delta(&self, b: &str, xs: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let [heads, kh, dk, dv] = D;
        let (key, value) = (kh * dk, heads * dv);
        let all: Vec<Vec<f64>> = xs.iter().map(|x| self.mul(&format!("{b}.attn_qkv_gate"), x)).collect();
        let (taps, a, bias) = (self.t(&format!("{b}.ssm_conv1d")), self.t(&format!("{b}.ssm_a")), self.t(&format!("{b}.ssm_dt.bias")));
        let mut state = vec![vec![vec![0.0; dv]; dk]; heads];
        let one = |t: usize| {
            let mixed: Vec<f64> = (0..2 * key + value)
                .map(|c| silu((0..4).filter(|j| t + j >= 3).map(|j| taps[c * 4 + j] * all[t + j - 3][c]).sum()))
                .collect();
            let rates = self.mul(&format!("{b}.ssm_beta_alpha"), &xs[t]);
            let mut out = vec![];
            for h in 0..heads {
                let g = h % kh;
                let unit = |x: &[f64]| -> Vec<f64> { x.iter().map(|v| v / (dot(x, x) + 1e-24).sqrt()).collect() };
                let (q, k) = (unit(&mixed[g * dk..][..dk]), unit(&mixed[key + g * dk..][..dk]));
                let v = &mixed[2 * key + h * dv..][..dv];
                let keep = (-a[h].exp() * (1.0 + (rates[heads + h] + bias[h]).exp()).ln()).exp();
                let m = &mut state[h];
                m.iter_mut().flatten().for_each(|m| *m *= keep);
                let known: Vec<f64> = (0..dv).map(|j| (0..dk).map(|i| m[i][j] * k[i]).sum()).collect();
                for i in 0..dk {
                    for j in 0..dv {
                        m[i][j] += k[i] * (v[j] - known[j]) * sig(rates[h]);
                    }
                }
                let y: Vec<f64> = (0..dv).map(|j| (0..dk).map(|i| m[i][j] * q[i]).sum::<f64>() / (dk as f64).sqrt()).collect();
                let z = &all[t][2 * key + value + h * dv..];
                out.extend(norm(&y, self.t(&format!("{b}.ssm_norm"))).iter().zip(z).map(|(y, z)| y * sig(*z)));
            }
            self.mul(&format!("{b}.ssm_out"), &out)
        };
        (0..xs.len()).map(one).collect()
    }
    fn attention(&self, b: &str, xs: &[Vec<f64>], at: &[[usize; 3]]) -> Vec<Vec<f64>> {
        let ([heads, kv, head], [ih, iw]) = (A, I);
        let of = |what: &str, x: &[f64]| self.mul(&format!("{b}.{what}"), x);
        let gain = |what: &str| self.t(&format!("{b}.{what}"));
        let turned = |x: &[f64], g: &[f64], t: usize| {
            let mut x = norm(x, g);
            turn(&mut x, at[t]);
            x
        };
        let blocks: Vec<Vec<f64>> = (0..xs.len() / RATIO)
            .map(|j| {
                let raw: Vec<Vec<f64>> = (0..RATIO).map(|i| of("indexer.k_proj", &xs[j * RATIO + i])).collect();
                let mean: Vec<f64> = (0..iw).map(|c| raw.iter().map(|r| r[c]).sum::<f64>() / RATIO as f64).collect();
                turned(&mean, gain("indexer.k_norm"), j * RATIO)
            })
            .collect();
        let one = |t: usize| {
            let iq = of("indexer.q_proj", &xs[t]);
            let iq: Vec<Vec<f64>> = (0..ih).map(|h| turned(&iq[h * iw..][..iw], gain("indexer.q_norm"), t)).collect();
            let done = (t + 1) / RATIO;
            let mut order: Vec<(f64, usize)> =
                (0..done).map(|j| (iq.iter().map(|q| dot(q, &blocks[j]).max(0.0)).sum(), j)).collect();
            order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut seen: Vec<usize> = order.iter().take(TOP).flat_map(|&(_, j)| j * RATIO..(j + 1) * RATIO).collect();
            seen.extend(done * RATIO..=t);
            let q = of("attn_q", &xs[t]);
            let mut y = vec![0.0; heads * head];
            for h in 0..heads {
                let (own, g) = (turned(&q[2 * h * head..][..head], gain("attn_q_norm"), t), h / (heads / kv));
                let part = |what: &str, s: usize| of(what, &xs[s])[g * head..][..head].to_vec();
                let e: Vec<f64> = seen
                    .iter()
                    .map(|&s| (dot(&own, &turned(&part("attn_k", s), gain("attn_k_norm"), s)) / (head as f64).sqrt()).exp())
                    .collect();
                let sum: f64 = e.iter().sum();
                for (&s, e) in seen.iter().zip(&e) {
                    for (c, v) in part("attn_v", s).iter().enumerate() {
                        y[h * head + c] += e / sum * v * sig(q[(2 * h + 1) * head + c]);
                    }
                }
            }
            of("attn_output", &y)
        };
        (0..xs.len()).map(one).collect()
    }
    fn experts(&self, b: &str, x: &[f64]) -> Vec<f64> {
        let unit = |kind: &str, e: usize| {
            let part = |what: &str, x: &[f64]| -> Vec<f64> {
                let w = self.t(&format!("{b}.ffn_{what}_{kind}"));
                w[e * W * E[2]..][..W * E[2]].chunks_exact(x.len()).map(|r| dot(r, x)).collect()
            };
            let mid: Vec<f64> = part("gate", x).iter().zip(part("up", x)).map(|(g, u)| silu(*g) * u).collect();
            part("down", &mid)
        };
        let mut p: Vec<(f64, usize)> = self.mul(&format!("{b}.ffn_gate_inp"), x).iter().map(|s| s.exp()).zip(0..).collect();
        p.sort_by(|a, b| b.0.total_cmp(&a.0));
        let sum: f64 = p[..E[1]].iter().map(|p| p.0).sum();
        let g = sig(dot(self.t(&format!("{b}.ffn_gate_inp_shexp")), x));
        let mut y: Vec<f64> = unit("shexp", 0).iter().map(|v| v * g).collect();
        for &(w, e) in &p[..E[1]] {
            y.iter_mut().zip(unit("exps", e)).for_each(|(y, v)| *y += w / sum * v);
        }
        y
    }
    fn recall(&self, ids: &[u32], streams: &mut [Vec<f64>]) {
        let id = |t: usize, back: usize| t.checked_sub(back).map_or(EOS, |t| ids[t]) as u64;
        let b = "blk.1.ple";
        let norms = |what: &str, x: &[f64]| -> Vec<f64> {
            let gain = self.t(&format!("{b}_norm_{what}"));
            (0..S).flat_map(|s| norm(&x[s * W..][..W], &gain[s * W..])).collect()
        };
        let (mut gated, mut normed) = (vec![], vec![]);
        for (t, x) in streams.iter().enumerate() {
            let two = (id(t, 0) * FACTORS[0] as u64) ^ (id(t, 1) * FACTORS[1] as u64);
            let three = two ^ (id(t, 2) * FACTORS[2] as u64);
            let e: Vec<f64> = (0..4)
                .flat_map(|h| {
                    let row = [two, three][h / 2] % SIZES[h] as u64 + OFFSETS[h] as u64;
                    &self.t("per_layer_token_embd")[row as usize * W / 4..][..W / 4]
                })
                .copied()
                .collect();
            let (q, k, v) = (norms("query", x), norms("key", &self.mul(&format!("{b}_key"), &e)), self.mul(&format!("{b}_value"), &e));
            let y: Vec<f64> = (0..S)
                .flat_map(|s| {
                    let d = dot(&q[s * W..][..W], &k[s * W..][..W]) / (W as f64).sqrt();
                    let g = sig(d.abs().max(1e-6).sqrt() * d.signum());
                    v.iter().map(move |v| g * v).collect::<Vec<_>>()
                })
                .collect();
            normed.push(norms("conv", &y));
            gated.push(y);
        }
        let taps = self.t(&format!("{b}_conv1d"));
        for (t, x) in streams.iter_mut().enumerate() {
            for (c, x) in x.iter_mut().enumerate() {
                let sum = (0..4).filter(|j| t + 3 * j >= 9).map(|j| taps[c * 4 + j] * normed[t + 3 * j - 9][c]).sum();
                *x += gated[t][c] + silu(sum);
            }
        }
    }
    fn layer(&self, i: usize, streams: &mut [Vec<f64>], at: &[[usize; 3]]) {
        let b = format!("blk.{i}");
        let write = |x: &mut Vec<f64>, s: &[f64], y: &[f64]| x.iter_mut().enumerate().for_each(|(c, x)| *x += s[c / W] * y[c % W]);
        let (xs, s): (Vec<_>, Vec<_>) = streams.iter().map(|x| self.read(&format!("{b}.hc_attn"), x, true)).unzip();
        let ys = if RECURRENT[i] == 1 { self.delta(&b, &xs) } else { self.attention(&b, &xs, at) };
        for ((x, s), y) in streams.iter_mut().zip(&s).zip(&ys) {
            write(x, s, y);
            let (input, s) = self.read(&format!("{b}.hc_ffn"), x, true);
            write(x, &s, &self.experts(&b, &input));
        }
    }
    fn embed(&self, id: u32) -> &[f64] {
        &self.t("token_embd")[id as usize * W..][..W]
    }
    /// The streams after the last layer.
    fn hidden(&self, ids: &[u32]) -> Vec<Vec<f64>> {
        self.seeing(ids, &[])
    }
    fn seeing(&self, ids: &[u32], images: &[Picture]) -> Vec<Vec<f64>> {
        let mut x: Vec<Vec<f64>> = ids.iter().map(|&id| self.embed(id).repeat(S)).collect();
        for p in images {
            for (x, row) in x[p.area.at as usize..].iter_mut().zip(p.rows.chunks_exact(W)) {
                *x = wide(row).repeat(S);
            }
        }
        let at = places(ids.len(), images);
        for i in 0..LAYERS {
            if i == 1 {
                self.recall(ids, &mut x);
            }
            self.layer(i, &mut x, &at);
        }
        x
    }
    fn scores(&self, head: &str, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
        x.iter().map(|x| self.mul("output", &self.read(head, x, false).0)).collect()
    }
}

// ---- the model

fn options() -> Options {
    Options { ram: 1 << 20, formats: Default::default(), smaller: false, drafts: true, head: None }
}
fn on<C: Compute>(f: &File, c: C, o: Options) -> Rc<Qwen4<C>> {
    Rc::new(Qwen4::open(&f.path, c, o).unwrap())
}
fn model(f: &File, o: Options) -> Rc<Qwen4<Cpu>> {
    on(f, Cpu, o)
}
fn text<C: Compute>(m: &Rc<Qwen4<C>>, chunk: usize, drafts: usize) -> Text<C, Qwen4<C>> {
    Text::new(m.clone(), text::Options { context: 256, chunk, drafts, copies: 0 }).unwrap()
}
fn ids(n: usize, seed: u32) -> Vec<u32> {
    let mut r = Random(seed);
    (0..n).map(|_| ((r.unit() + 1.0) * 0.4999 * VOCAB as f32) as u32).collect()
}
#[track_caller]
fn close(a: &[f32], b: &[f64], tolerance: f64) {
    assert_eq!(a.len(), b.len());
    let worst = a.iter().zip(b).map(|(a, b)| (f64::from(*a) - b).abs()).fold(0.0, f64::max);
    assert!(worst < tolerance, "off by {worst}");
}
fn wide(x: &[f32]) -> Vec<f64> {
    x.iter().map(|&x| x.into()).collect()
}
fn best(x: &[f32]) -> u32 {
    (0..x.len()).fold(0, |a, b| if x[b] > x[a] { b } else { a }) as u32
}

fn every_token_matches_the_equations<C: Compute>(c: C, loose: f64) {
    let f = file(1);
    let ids = ids(41, 9);
    let want = f.scores("output_hc", &f.hidden(&ids));
    let m = on(&f, c, options());
    // In one pass, in uneven ones, and token by token.
    for cut in [vec![41], vec![1, 6, 2, 15, 17], vec![1; 41]] {
        let (mut t, mut at) = (text(&m, 64, 0), 0);
        for n in cut {
            for (got, want) in t.read_each(&ids[at..at + n]).unwrap().iter().zip(&want[at..]) {
                close(got, want, 2e-3 * loose);
            }
            at += n;
        }
    }
}

#[test]
fn decays_may_be_stored_in_two_ways() {
    let ids = ids(20, 14);
    let of = |rates| text(&model(&file_with(0, rates), options()), 64, 0).read(&ids).unwrap();
    close(&of(true), &wide(&of(false)), 1e-3);
}

fn prompts_may_be_cut_anywhere<C: Compute>(c: C, loose: f64) {
    let f = file(1);
    let (m, ids) = (on(&f, c, options()), ids(60, 5));
    let want = wide(&text(&m, 64, 0).read(&ids).unwrap());
    for chunk in [1, 5, 16, 33] {
        close(&text(&m, chunk, 2).read(&ids).unwrap(), &want, 1e-3 * loose);
    }
}

fn a_wrong_draft_leaves_no_trace<C: Compute>(c: C, loose: f64) {
    let f = file(1);
    let (m, ids) = (on(&f, c, options()), ids(50, 6));
    for keep in 1..7 {
        let mut t = text(&m, 64, 0);
        t.read(&ids[..30]).unwrap();
        let mut wrong = ids[30..30 + keep].to_vec();
        wrong.extend((keep..7).map(|i| (ids[30 + i] + 1) % VOCAB as u32));
        t.read_each(&wrong).unwrap();
        t.rewind(30 + keep).unwrap();
        assert_eq!(t.toks(), &ids[..30 + keep]);
        let got = t.read_each(&ids[30 + keep..]).unwrap();
        let mut plain = text(&m, 64, 0);
        plain.read(&ids[..30 + keep]).unwrap();
        for (a, b) in got.iter().zip(plain.read_each(&ids[30 + keep..]).unwrap()) {
            close(a, &wide(&b), 1e-3 * loose);
        }
    }
}

fn the_next_turn_goes_on_from_a_mark<C: Compute>(c: C, loose: f64) {
    let f = file(1);
    let (m, mut ids) = (on(&f, c, options()), ids(47, 7));
    let mut t = text(&m, 16, 2);
    t.read(&ids).unwrap();
    for id in 0..5 {
        t.step(id).unwrap();
    }
    ids.extend([9, 8, 7]);
    // The reply is not in the new prompt. The mark is at the last whole block before the end of the old one.
    let same = t.reusable(&ids);
    assert_eq!(same, 44);
    t.rewind(same).unwrap();
    let got = t.read(&ids[same..]).unwrap();
    close(&got, &wide(&text(&m, 64, 0).read(&ids).unwrap()), 1e-3 * loose);
    assert!(t.rewind(13).is_err());
    t.rewind(0).unwrap();
    close(&t.read(&ids).unwrap(), &wide(&got), 1e-3 * loose);
}

fn requests_go_on_from_the_last_one<C: Compute>(c: C, loose: f64) {
    let (f, ids) = (file(0), ids(90, 21));
    let m = on(&f, c, options());
    let mut t = text(&m, 16, 0);
    let answered = [&ids[..60], &[7]].concat();
    let longer = [&answered[..], &ids[60..70]].concat();
    let other = [&ids[..64], &ids[..20]].concat();
    // The same with its reply, more after that, another end, the same again, its start only, and nothing in common.
    let turns: [(&[u32], usize); 7] =
        [(&ids[..60], 0), (&answered, 61), (&longer, 0), (&other, 40), (&other, 40), (&ids[..5], 0), (&ids[70..], 0)];
    for (i, (turn, least)) in turns.into_iter().enumerate() {
        let kept = t.turn(turn).unwrap();
        assert!(kept >= least && kept <= turn.len(), "turn {i} kept {kept}");
        assert_eq!(t.toks(), turn);
        let after = m.compute().host(&t.next(7).unwrap()).unwrap();
        let all = [turn, &[7]].concat();
        close(&after, &f.scores("output_hc", &f.hidden(&all))[turn.len()], 2e-3 * loose);
    }
}

fn picture(at: u32, grid: (u32, u32), seed: u32) -> Picture {
    let (mut r, tokens) = (Random(seed), grid.0 * grid.1);
    let rows = (0..tokens as usize * W).map(|_| r.unit()).collect();
    Picture { area: Area { at, tokens, grid: Some(grid), hash: seed.into() }, rows: Rc::new(rows) }
}
fn images_are_read_at_their_places<C: Compute>(c: C, loose: f64) {
    let f = file(1);
    // With some other texts two experts score nearly the same, and rounding decides between them.
    let (m, mut ids) = (on(&f, c, options()), ids(60, 34));
    let images = [picture(3, (3, 5), 1), picture(18, (2, 2), 2), picture(30, (6, 2), 3)];
    for p in &images {
        ids[p.area.at as usize..][..p.area.tokens as usize].fill(5);
    }
    let of = |ids: &[u32], images: &[Picture]| f.scores("output_hc", &f.seeing(&[ids, &[7]].concat(), images)).pop().unwrap();
    for (chunk, drafts) in [(64, 0), (7, 2), (1, 0)] {
        let mut t = text(&m, chunk, drafts);
        let mut check = |ids: &[u32], images: &[Picture], least: usize, most: usize| {
            let kept = t.look(ids, images).unwrap();
            assert!((least..=most).contains(&kept), "kept {kept}");
            close(&m.compute().host(&t.next(7).unwrap()).unwrap(), &of(ids, images), 2e-3 * loose);
        };
        check(&ids, &images, 0, 0);
        // Its answer and more text, then the last image is another one, then its tokens are text.
        check(&[&ids[..], &[7, 1, 2, 3]].concat(), &images, 61, 61);
        let other = [images[0].clone(), images[1].clone(), picture(30, (6, 2), 4)];
        check(&ids, &other, 0, 30);
        check(&ids, &other[..2], 0, 30);
        check(&ids, &[], 0, 3);
        // A prompt that stops inside an image, and goes on later.
        t.reset();
        t.show(ids.len(), &images).unwrap();
        t.read(&ids[..8]).unwrap();
        assert!(t.shared(&ids, images.iter().map(|p| &p.area)) >= 3 && t.shared(&ids, []) <= 3);
        t.look(&ids, &images).unwrap();
        close(&m.compute().host(&t.next(7).unwrap()).unwrap(), &of(&ids, &images), 2e-3 * loose);
    }
}

/// `n` tokens of a greedy reply, and the passes it took.
fn reply<C: Compute>(t: &mut Text<C, Qwen4<C>>, prompt: &[u32], n: usize) -> (Vec<u32>, usize) {
    let mut out = vec![best(&t.read(prompt).unwrap())];
    let mut passes = 0;
    while out.len() < n {
        let last = *out.last().unwrap();
        out.extend(ngram::step(t, last, |x| Some(best(x))).unwrap().0);
        passes += 1;
    }
    out.truncate(n);
    (out, passes)
}

fn drafts_do_not_change_the_reply<C: Compute>(c: C, _loose: f64) {
    let f = file(1);
    let (m, ids) = (on(&f, c, options()), ids(37, 8));
    let (want, passes) = reply(&mut text(&m, 64, 0), &ids, 40);
    assert_eq!(passes, 39);
    for drafts in 1..4 {
        assert_eq!(reply(&mut text(&m, 10, drafts), &ids, 40).0, want, "{drafts}");
    }
}

fn others_can_drive_it<C: Compute>(c: C, _loose: f64) {
    let f = file(1);
    let m = on(&f, c, options());
    for drafts in [0, 2] {
        crate::engine::testing::drive(text(&m, 64, drafts), text(&m, 64, 0), &ids(61, 8));
    }
}
fn texts_have_embeddings<C: Compute>(c: C, loose: f64) {
    let f = file(1);
    let m = on(&f, c, options());
    crate::engine::testing::embeds(text(&m, 16, 0), &ids(45, 6), 2e-3 * loose as f32, |m, x| {
        let o = &m.compute;
        o.host(&o.mul(&m.output, &o.row(x).unwrap()).unwrap()).unwrap()
    });
}
fn a_small_model_helps<C: Compute + 'static>(c: C, _loose: f64) {
    let f = file(1);
    let m = on(&f, c, options());
    crate::engine::helper::tests::helps(&|| text(&m, 64, 0), &ids(61, 8), 30);
}
/// A text that leaves the memory of the model and comes back says the same as one that stayed.
fn a_saved_text_goes_on<C: Compute>(c: C, _loose: f64) {
    let f = file(1);
    let (m, ids) = (on(&f, c, options()), ids(61, 8));
    for drafts in [0, 2] {
        let mut one = text(&m, 64, drafts);
        one.read(&ids[..40]).unwrap();
        let place = one.place(40);
        let (want, _) = reply(&mut text(&m, 64, 0), &ids, 30);
        one.read(&ids[40..60]).unwrap();
        let saved = crate::engine::shelf::tests::filed(one.save().unwrap().unwrap());
        for tokens in [60, place] {
            let mut two = text(&m, 64, drafts);
            two.load(&saved, tokens).unwrap();
            assert_eq!(two.toks(), &ids[..tokens]);
            let (got, _) = reply(&mut two, &ids[tokens..], 30);
            assert_eq!(got, want, "{drafts} drafts, from {tokens}");
        }
    }
}
fn the_draft_network_matches_the_equations<C: Compute>(c: C, loose: f64) {
    let f = file(1);
    guesses_match(&f, &on(&f, c, options()), loose);
}
/// The draft layer of another file does the same for a model without one.
fn a_draft_layer_comes_from_another_file<C: Compute>(c: C, loose: f64) {
    let (bare, f) = (file(0), file(1));
    let m = on(&bare, c, Options { head: Some(f.path.clone()), ..options() });
    guesses_match(&f, &m, loose);
    let ids = ids(37, 8);
    let want = reply(&mut text(&on(&bare, Cpu, options()), 64, 0), &ids, 30).0;
    assert_eq!(reply(&mut text(&m, 64, 2), &ids, 30).0, want);
    let off = on(&f, Cpu, Options { drafts: false, ..options() });
    assert!(off.drafting().is_none());
    assert!(off.has_draft_layer());
    assert!(!on(&bare, Cpu, options()).has_draft_layer());
    assert!(Qwen4::open(&bare.path, Cpu, Options { head: Some(bare.path.clone()), ..options() }).is_err());
}
/// An embedded MTP layer appended after `block_count` without `nextn_predict_layers` metadata is still detected.
#[test]
fn appended_draft_layer_without_metadata_is_detected() {
    for prefix in ["nextn", "mtp"] {
        let mut f = file(1);
        let s = shards::Shards::open(&f.path).unwrap();
        let tensors: Vec<(String, Raw)> = s
            .tensors()
            .map(|t| {
                let raw = s.raw(&t.name, &t.dims.iter().map(|&d| d as usize).collect::<Vec<_>>()).unwrap();
                let name = if prefix == "mtp" { t.name.replace(".nextn.", ".mtp.") } else { t.name.clone() };
                (name, raw)
            })
            .collect();
        let ints: Vec<(&str, u32)> = s
            .metadata
            .integers
            .iter()
            .filter_map(|(k, &v)| {
                let key = k.strip_prefix("qwen4exp.")?;
                if key == "nextn_predict_layers" {
                    return None;
                }
                let val = if key == "block_count" { LAYERS as u32 } else { v };
                Some((key, val))
            })
            .collect();
        let floats: Vec<(&str, f32)> = s
            .metadata
            .floats
            .iter()
            .filter_map(|(k, &v)| Some((k.strip_prefix("qwen4exp.")?, v)))
            .collect();
        let lists_owned: Vec<(&str, Vec<i64>)> = s
            .metadata
            .arrays
            .iter()
            .filter_map(|(k, v)| {
                let key = k.strip_prefix("qwen4exp.")?;
                let vals = if matches!(key, "attention.recurrent_layers" | "attention.compress_ratios") {
                    v[..LAYERS].to_vec()
                } else {
                    v.clone()
                };
                Some((key, vals))
            })
            .collect();
        let lists: Vec<(&str, &[i64])> = lists_owned.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let path = f._dir.path().join(format!("appended_{prefix}.gguf"));
        shards::write(&path, "qwen4exp", &ints, &floats, &lists, &tensors);
        f.path = path;
        let off = on(&f, Cpu, Options { drafts: false, ..options() });
        assert!(off.drafting().is_none());
        assert!(off.has_draft_layer());
        let m = on(&f, Cpu, options());
        assert!(m.has_draft_layer());
        guesses_match(&f, &m, 1.0);
    }
}
fn guesses_match<C: Compute>(f: &File, m: &Qwen4<C>, loose: f64) {
    let ids = ids(24, 10);
    let (o, net) = (m.compute(), m.drafting().unwrap());
    let hidden = f.hidden(&ids);
    let b = format!("blk.{LAYERS}.nextn");
    let mut x: Vec<Vec<f64>> = (0..23)
        .map(|t| {
            let e = norm(f.embed(ids[t + 1]), f.t(&format!("{b}.enorm")));
            let gain = f.t(&format!("{b}.hnorm"));
            (0..S).flat_map(|s| f.mul(&format!("{b}.eh_proj"), &[&e[..], &norm(&hidden[t][s * W..][..W], &gain[s * W..])].concat())).collect()
        })
        .collect();
    f.layer(LAYERS, &mut x, &places(23, &[]));
    let want = f.scores(&format!("{b}.hc_head"), &x);
    let rows: Vec<f32> = hidden.concat().iter().map(|&x| x as f32).collect();
    for cut in [vec![23], vec![9, 1, 13]] {
        let (mut s, mut at) = (net.sequence(o, 64).unwrap(), 0);
        for n in cut {
            let out = net.read(o, &mut s, &o.row(&rows[at * WIDE..][..n * WIDE]).unwrap(), &ids[at + 1..][..n]).unwrap();
            for i in 0..n {
                close(&o.host(&net.logits(&out, i).unwrap()).unwrap(), &want[at + i], 2e-3 * loose);
            }
            at += n;
        }
    }
}

fn texts_in_one_pass_do_not_mix<C: Compute>(c: C, loose: f64) {
    let f = file(0);
    let m = on(&f, c, options());
    assert!(m.drafting().is_none());
    // Longer than the caches are at first, so that they grow.
    let (a, b) = (ids(270, 11), ids(290, 12));
    let options = text::Options { context: 300, chunk: 64, drafts: 0, copies: 0 };
    let mut both = Text::group(m.clone(), options, 2, usize::MAX).unwrap();
    let [one, two] = &mut both[..] else { panic!() };
    let mut at = [0, 0];
    for n in [[200, 3], [1, 1], [2, 60], [60, 200], [1, 4]] {
        let parts = [&a[at[0]..][..n[0]], &b[at[1]..][..n[1]]];
        at = [at[0] + n[0], at[1] + n[1]];
        assert!(one.room(at[0]).unwrap() && two.room(at[1]).unwrap());
        let got = Text::read_together(&mut [
            Part { text: one, ids: parts[0], scores: 1 },
            Part { text: two, ids: parts[1], scores: 1 },
        ]).unwrap();
        for (got, whole) in got.into_iter().zip([&a[..at[0]], &b[..at[1]]]) {
            let got = m.compute().host(&got[0]).unwrap();
            close(&got, &wide(&Text::new(m.clone(), options).unwrap().read(whole).unwrap()), 1e-3 * loose);
        }
    }
    // One of them may have a whole context. The other then keeps what it has at first.
    let mut both = Text::group(m.clone(), options, 2, 0).unwrap();
    assert!(both[0].room(300).unwrap() && !both[1].room(257).unwrap());
    both[0].reset();
    assert!(both[1].room(257).unwrap() && !both[0].room(300).unwrap());
    drop(both);
    let mut one = Text::group(m.clone(), options, 1, 0).unwrap();
    assert!(one[0].room(300).unwrap() && one[0].room(301).is_err());
}

#[test]
fn smaller_keys_and_values_stay_close() {
    let f = file(0);
    let texts: Vec<Vec<u32>> = (20..28).map(|seed| ids(45, seed)).collect();
    let of = |formats| {
        let m = model(&f, Options { formats, ..options() });
        texts.iter().flat_map(|ids| text(&m, 7, 0).read(ids).unwrap()).collect::<Vec<f32>>()
    };
    let want = of(Default::default());
    // The size of the difference, relative to the scores.
    let off = |name: &str| {
        let sum = |x: &mut dyn Iterator<Item = f32>| x.map(|x| x * x).sum::<f32>();
        let got = of(kv::pair(name).unwrap());
        (sum(&mut got.iter().zip(&want).map(|(a, b)| a - b)) / sum(&mut want.iter().copied())).sqrt()
    };
    let e = ["f16", "q8", "q5", "q4", "q2"].map(off);
    assert!(e[0] < 0.003 && e.is_sorted(), "{e:?}");
    let e = ["turbo4", "turbo3", "turbo2"].map(off);
    assert!(e.is_sorted(), "{e:?}");
    assert!(off("q8,turbo3") < 0.3);
}

#[test]
fn unknown_variants_are_refused() {
    let f = file(0);
    let mut data = std::fs::read(&f.path).unwrap();
    let key = b"qwen4exp.ssm.conv_kernel";
    let at = data.windows(key.len()).position(|w| w == key).unwrap() + key.len() + 4;
    data[at] = 5;
    std::fs::write(&f.path, data).unwrap();
    assert!(Qwen4::open(&f.path, Cpu, options()).is_err());
}

mod cpu {
    use super::*;
    #[test]
    fn served_replies_are_the_same_with_drafts() {
        super::served_replies_are_the_same_with_drafts(Cpu, 1.0);
    }
    macro_rules! check { ($($name:ident)*) => { $(#[test] fn $name() { super::$name(Cpu, 1.0) })* }; }
    check! {
        every_token_matches_the_equations
        prompts_may_be_cut_anywhere
        a_wrong_draft_leaves_no_trace
        the_next_turn_goes_on_from_a_mark
        requests_go_on_from_the_last_one
        images_are_read_at_their_places
        drafts_do_not_change_the_reply
        a_saved_text_goes_on
        others_can_drive_it
        texts_have_embeddings
        a_small_model_helps
        the_draft_network_matches_the_equations
        a_draft_layer_comes_from_another_file
        texts_in_one_pass_do_not_mix
    }
}

use crate::engine::gpu::Gpu;
/// Tokens of each reply, and the passes that all of them took.
fn served<C: Gpu>(m: &Rc<Qwen4<C>>, at_once: usize, drafts: usize, copies: usize) -> (Vec<Vec<u32>>, usize) {
    use crate::{api::Host, engine::sched::{End, Request, Sched, Writer}, gpu_options::{Filters, Sampling}};
    struct Kept(Rc<std::cell::RefCell<Vec<u32>>>);
    impl Writer for Kept {
        fn token(&mut self, id: u32, _: bool) -> bool {
            self.0.borrow_mut().push(id);
            true
        }
        fn end(self, how: Result<End>) {
            assert_eq!(how.unwrap().tokens, self.0.borrow().len());
        }
    }
    let options = text::Options { context: 200, chunk: 64, drafts, copies };
    let texts = Text::group(m.clone(), options, at_once, usize::MAX).unwrap();
    // Few tokens are likely, so that texts repeat and drafts are right now and then.
    let few: Vec<_> = (10..13).map(|t| (t, 30.0)).collect();
    let kinds = [
        (0.0, Filters { bias: few.clone(), ..Default::default() }),
        (0.4, Filters { bias: few.clone(), frequency: 0.02, ..Default::default() }),
        (0.0, Filters { bias: few.clone(), presence: 0.5, frequency: 0.05, ..Default::default() }),
        (0.7, Filters { bias: few, top_p: 0.8, ..Default::default() }),
        (0.0, Filters::default()),
    ];
    let choice = |i: usize, (temperature, f): &(f32, Filters)| texts[0].choice(Sampling { temperature: *temperature, seed: i as u32 }, f).unwrap();
    let choices: Vec<_> = kinds.iter().enumerate().map(|(i, k)| choice(i, k)).collect();
    let (mut s, mut all, mut passes) = (Sched::new(texts), vec![], 0);
    for (i, choice) in choices.into_iter().enumerate() {
        let kept = Rc::default();
        all.push(Rc::clone(&kept));
        s.push(Request { owner: i as u64, prompt: ids(20 + 9 * i, i as u32 + 60), opening: 0, extra: vec![], max: 60 + i, drafts: true, cold: false, choice, writer: Kept(kept), cancel: Default::default() });
    }
    while !s.is_idle() {
        s.tick();
        passes += 1;
    }
    (all.iter().map(|k| k.take()).collect(), passes)
}
fn served_replies_are_the_same_with_drafts<C: Gpu>(compute: C, _: f64) {
    let m = on(&file(1), compute, options());
    let (want, slow) = served(&m, 1, 0, 0);
    assert!(want[..4].iter().enumerate().all(|(i, r)| r.len() == 60 + i), "{want:?}");
    for (at_once, drafts, copies) in [(1, 3, 0), (1, 0, 12), (1, 2, 6), (3, 0, 0), (3, 2, 6)] {
        let (got, passes) = served(&m, at_once, drafts, copies);
        assert_eq!(got, want, "{at_once} {drafts} {copies}");
        // The draft network is random, and hardly ever right.
        assert!(at_once > 1 || copies == 0 || passes < slow, "{passes} of {slow} passes with {drafts} {copies}");
        println!("{at_once} at once, drafts {drafts}, copies {copies}: {passes} passes, {slow} without");
    }
}

/// Experts of 16 bits, in memory of the device and not, give what those of 32 bits do.
fn experts_may_have_half_the_bits<C: Compute>(new: impl Fn() -> C) {
    let ids = ids(45, 21);
    let want = wide(&text(&model(&file(0), options()), 7, 0).read(&ids).unwrap());
    for kind in [1, 30] {
        let got = text(&on(&file_in(0, false, kind), new(), options()), 7, 0).read(&ids).unwrap();
        close(&got, &want, 0.03);
    }
}
#[test]
fn experts_may_have_half_the_bits_on_the_cpu() {
    experts_may_have_half_the_bits(|| Cpu);
}

#[cfg(any(backend = "cuda", backend = "vulkan"))]
fn every_format_matches_the_cpu<C: Gpu>(new: impl Fn() -> C) {
    let f = file(0);
    let ids = ids(45, 21);
    for name in ["f16", "q8", "q5", "q4", "q2", "turbo4", "turbo3", "turbo2", "q8,turbo3"] {
        let o = Options { formats: kv::pair(name).unwrap(), ..options() };
        let want = text(&model(&f, o.clone()), 7, 0).read(&ids).unwrap();
        let got = text(&on(&f, new(), o), 7, 0).read(&ids).unwrap();
        let off = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(off < 2e-3, "{name}: {off}");
    }
}

#[cfg(backend = "vulkan")]
mod vulkan {
    use super::*;
    use crate::gpu::vulkan::{Engine, compute::Vulkan};

    const HALF: f64 = 2.5;
    fn card(limit: usize) -> Vulkan {
        Vulkan::new(&Engine::new(0).unwrap(), limit)
    }
    macro_rules! check { ($($name:ident)*) => { $(#[test] #[ignore = "requires Vulkan"] fn $name() { super::$name(card(usize::MAX), HALF) })* }; }
    check! {
        every_token_matches_the_equations
        prompts_may_be_cut_anywhere
        a_wrong_draft_leaves_no_trace
        the_next_turn_goes_on_from_a_mark
        requests_go_on_from_the_last_one
        images_are_read_at_their_places
        drafts_do_not_change_the_reply
        a_saved_text_goes_on
        others_can_drive_it
        texts_have_embeddings
        a_small_model_helps
        the_draft_network_matches_the_equations
        a_draft_layer_comes_from_another_file
        texts_in_one_pass_do_not_mix
        served_replies_are_the_same_with_drafts
    }

    #[test]
    #[ignore = "requires Vulkan"]
    fn every_format_matches_the_cpu() {
        super::every_format_matches_the_cpu(|| card(usize::MAX));
    }
    #[test]
    #[ignore = "requires Vulkan"]
    fn experts_may_have_half_the_bits() {
        for limit in [0, usize::MAX] {
            super::experts_may_have_half_the_bits(|| card(limit));
        }
    }
    #[test]
    #[ignore = "requires Vulkan"]
    fn experts_may_stay_outside() {
        let f = file(1);
        let ids = ids(41, 9);
        let want = f.scores("output_hc", &f.hidden(&ids));
        let size = 3 * 4 * W * E[2];
        for (limit, some) in [(0, 0), (20 * size, 16)] {
            let m = on(&f, card(limit), options());
            assert_eq!(m.compute.resident().0, some);
            let mut t = text(&m, 64, 0);
            for (got, want) in t.read_each(&ids).unwrap().iter().zip(&want) {
                close(got, want, 2e-3 * HALF);
            }
        }
    }
}

#[cfg(backend = "cuda")]
mod gpu {
    use super::*;
    use crate::gpu::{Engine, Team, compute::Cuda};

    /// Products of prompts take half floats, whose rounding is all that is above the limits of the CPU.
    const HALF: f64 = 2.5;
    fn cuda(limit: usize) -> Cuda {
        Cuda::new(&Engine::new(0).unwrap(), limit)
    }
    macro_rules! check { ($($name:ident)*) => { $(#[test] #[ignore = "requires NVIDIA GPU"] fn $name() { super::$name(cuda(usize::MAX), HALF) })* }; }
    check! {
        every_token_matches_the_equations
        prompts_may_be_cut_anywhere
        a_wrong_draft_leaves_no_trace
        the_next_turn_goes_on_from_a_mark
        requests_go_on_from_the_last_one
        images_are_read_at_their_places
        drafts_do_not_change_the_reply
        a_saved_text_goes_on
        others_can_drive_it
        texts_have_embeddings
        a_small_model_helps
        the_draft_network_matches_the_equations
        a_draft_layer_comes_from_another_file
        texts_in_one_pass_do_not_mix
        served_replies_are_the_same_with_drafts
    }

    /// One GPU as two, with rows of every matrix on both.
    fn two() -> Cuda {
        two_with(usize::MAX)
    }
    /// `limit`: most bytes of experts on each. If all fit on the first, they are there.
    fn two_with(limit: usize) -> Cuda {
        // Each has its part of the card, or one could take all that is free for a long pass.
        let half = "0=3500".parse().unwrap();
        Cuda::on(Team::open_specs(crate::gpu::BackendKind::Cuda, &[half; 2], &Default::default()).unwrap().least(1), limit)
    }
    mod split {
        use super::*;
        macro_rules! check { ($($name:ident)*) => { $(#[test] #[ignore = "requires NVIDIA GPU"] fn $name() { super::super::$name(two(), HALF) })* }; }
        check! {
            every_token_matches_the_equations
            prompts_may_be_cut_anywhere
            a_wrong_draft_leaves_no_trace
            the_next_turn_goes_on_from_a_mark
            requests_go_on_from_the_last_one
            images_are_read_at_their_places
            drafts_do_not_change_the_reply
            a_saved_text_goes_on
            others_can_drive_it
            texts_have_embeddings
            a_small_model_helps
            the_draft_network_matches_the_equations
            a_draft_layer_comes_from_another_file
            texts_in_one_pass_do_not_mix
        }
        /// The experts of some layers are on the second one. Neither has all of its layers in VRAM.
        mod experts {
            use super::*;
            fn some() -> Cuda {
                two_with(17 * 3 * 4 * W * E[2])
            }
            macro_rules! check { ($($name:ident)*) => { $(#[test] #[ignore = "requires NVIDIA GPU"] fn $name() { super::super::super::$name(some(), HALF) })* }; }
            check! {
                every_token_matches_the_equations
                prompts_may_be_cut_anywhere
                a_wrong_draft_leaves_no_trace
                the_next_turn_goes_on_from_a_mark
                requests_go_on_from_the_last_one
                images_are_read_at_their_places
                drafts_do_not_change_the_reply
                a_saved_text_goes_on
                others_can_drive_it
                texts_have_embeddings
                a_small_model_helps
                the_draft_network_matches_the_equations
                a_draft_layer_comes_from_another_file
                texts_in_one_pass_do_not_mix
            }
            #[test]
            #[ignore = "requires NVIDIA GPU"]
            fn both_have_some() {
                let m = on(&file(0), some(), options());
                let slots = m.compute.slots();
                assert!(slots.len() == 2 && slots.iter().all(|&n| n > 0), "{slots:?}");
            }
        }
        #[test]
        #[ignore = "requires NVIDIA GPU"]
        fn both_have_weights() {
            let m = on(&file(0), two(), options());
            let used = m.compute.team().used();
            assert!(used.len() == 2 && used[1] > 0, "{used:?}");
        }
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn experts_may_stay_outside() {
        let f = file(1);
        let ids = ids(41, 9);
        let want = f.scores("output_hc", &f.hidden(&ids));
        let size = 3 * 4 * W * E[2];
        for (limit, some) in [(0, 0), (20 * size, 16)] {
            let m = on(&f, cuda(limit), options());
            assert_eq!(m.compute.resident().0, some);
            let mut t = text(&m, 64, 0);
            for (got, want) in t.read_each(&ids).unwrap().iter().zip(&want) {
                close(got, want, 2e-3 * HALF);
            }
        }
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn every_format_matches_the_cpu() {
        super::every_format_matches_the_cpu(|| cuda(usize::MAX));
    }
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn experts_may_have_half_the_bits() {
        for limit in [0, usize::MAX] {
            super::experts_may_have_half_the_bits(|| cuda(limit));
        }
    }
}

/// The experts of some layers are on the first GPU, those of others on a GPU of another backend, which is the same card.
#[cfg(all(backend = "cuda", backend = "vulkan"))]
mod mixed {
    use super::*;
    fn two<C: Gpu>(gpus: &str) -> C {
        let specs: Vec<_> = gpus.split(',').map(|s| s.parse().unwrap()).collect();
        C::on(C::open_specs(&specs, &"experts".parse().unwrap()).unwrap(), 17 * 3 * 4 * W * E[2])
    }
    fn cuda() -> crate::gpu::compute::Cuda {
        two("cuda:0=3500,vulkan:0=3500")
    }
    fn vulkan() -> crate::gpu::vulkan::compute::Vulkan {
        two("vulkan:0=3500,cuda:0=3500")
    }
    fn some_on_both<C: Gpu>(compute: C) {
        let used = on(&file(0), compute, options()).compute.used();
        assert!(used.len() == 2 && used.iter().all(|u| u[1] > 0), "{used:?}");
    }
    macro_rules! check { ($($first:ident: $($name:ident)*;)*) => { $(mod $first {
        use super::super as all;
        #[test] #[ignore = "requires NVIDIA GPU and Vulkan"] fn both_have_some() { super::some_on_both(super::$first()) }
        #[test] #[ignore = "requires NVIDIA GPU and Vulkan"] fn experts_may_have_half_the_bits() { all::experts_may_have_half_the_bits(super::$first) }
        $(#[test] #[ignore = "requires NVIDIA GPU and Vulkan"] fn $name() { all::$name(super::$first(), 2.5) })*
    })* }; }
    macro_rules! both { ($($name:ident)*) => { check! { cuda: $($name)*; vulkan: $($name)*; } }; }
    both! {
        every_token_matches_the_equations
        prompts_may_be_cut_anywhere
        a_wrong_draft_leaves_no_trace
        the_next_turn_goes_on_from_a_mark
        requests_go_on_from_the_last_one
        images_are_read_at_their_places
        drafts_do_not_change_the_reply
        a_saved_text_goes_on
        others_can_drive_it
        texts_have_embeddings
        a_small_model_helps
        the_draft_network_matches_the_equations
        a_draft_layer_comes_from_another_file
        texts_in_one_pass_do_not_mix
        served_replies_are_the_same_with_drafts
    }
}
