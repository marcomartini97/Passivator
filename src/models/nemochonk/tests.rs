//! A small synthetic pack with every kind of sublayer, against a reference in f64 written from the equations.
use super::*;
use crate::engine::{compute::{TAPS, bf16}, testing::{self, Random, dot, sig}};
use crate::{
    basalt::MXFP8,
    cpu::{compute::Cpu, kv},
    basalt::tests::{Scratch, write},
    quant::{exl3, half, mxfp8},
};
use std::{cell::Cell, collections::HashMap, path::PathBuf, rc::Rc};

const PATTERN: &str = "M-*EMEM-*E";
const W: usize = 128;
const VOCAB: usize = 50;
const TOP: usize = 6;
/// Delta heads, key and value width, steps; attention heads and width; index heads and width; streams.
const D: [usize; 4] = [4, 32, 32, 3];
const A: [usize; 2] = [4, 64];
const I: [usize; 2] = [2, 16];
const S: usize = 3;
const EXPERTS: usize = 12;
const USED: usize = 3;
const FF: usize = 256;
const LATENT: usize = 128;
const CAP: f64 = 2.0;
const SCALE: f64 = 1.7;
const FORGET: f64 = 0.1;

trait Exl3 {
    fn exl3(&mut self, cols: usize, rows: usize, k2: u8) -> Vec<u8>;
}
impl Exl3 for Random {
    fn exl3(&mut self, cols: usize, rows: usize, k2: u8) -> Vec<u8> {
        let mut out: Vec<u8> = (0..exl3::trellis_bytes(cols, rows, k2)).map(|_| self.bits() as u8).collect();
        for n in [cols, rows] {
            for _ in 0..n {
                let s = self.unit().signum() * (0.2 + 0.05 * self.unit());
                out.extend(half::from_f32(s).to_le_bytes());
            }
        }
        out
    }
}

struct Pack {
    dir: Scratch,
    path: PathBuf,
    dense: HashMap<String, Vec<f64>>,
    experts: Vec<[Vec<f64>; 2]>,
    /// The closest choice so far between taking and leaving an expert or a key. Exact ties do not count: they go to
    /// the lower number everywhere.
    margin: Cell<f64>,
}
fn wide(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| x.into()).collect()
}

fn pack() -> Pack {
    made(false)
}
/// The same model with or without a draft layer.
fn made(draft: bool) -> Pack {
    let mut r = Random(77);
    let (mut data, mut list, mut dense) = (Vec::new(), String::new(), HashMap::new());
    let mut put = |r: &mut Random, name: String, dims: &[usize], kind: u32, center: f32, spread: f32| {
        let n: usize = dims.iter().product();
        let (bytes, values) = match exl3::k2_from_type_id(kind) {
            Some(k2) => {
                let b = r.exl3(dims[0], dims[1], k2);
                let v = exl3::unpack_dense_to_f32(&b, k2, dims[0], dims[1]).unwrap();
                (b, v)
            }
            None if kind == MXFP8 => {
                let mut b = Vec::new();
                for _ in 0..n / 128 {
                    b.extend([123, 122, 124, 121]);
                    b.extend((0..128).map(|_| (r.bits() as u8) & 0xbf));
                }
                let v = mxfp8::decode(&b);
                (b, v)
            }
            None => {
                let v: Vec<f32> = (0..n).map(|_| center + spread * r.unit()).collect();
                if kind == 0 {
                    (v.iter().flat_map(|x| x.to_le_bytes()).collect(), v)
                } else {
                    let b: Vec<u8> = v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect();
                    let v = bf16(&b);
                    (b, v)
                }
            }
        };
        let sep = if list.is_empty() { "" } else { "," };
        list += &format!("{sep}\"{name}\":{{\"type_id\":{kind},\"shape\":{dims:?},\"offset\":{},\"bytes\":{}}}", data.len(), bytes.len());
        data.extend(bytes);
        dense.insert(name, wide(&values));
    };
    let mut routed = 0;
    for (i, kind) in PATTERN.chars().enumerate() {
        let n = |s: &str| format!("blk.{i}.{s}");
        let ffn = |r: &mut Random, put: &mut dyn FnMut(&mut Random, String, &[usize], u32, f32, f32), at: usize| {
            put(r, format!("blk.{at}.ffn_norm"), &[W], 0, 1.0, 0.3);
            for g in ["read", "write", "retain"] {
                put(r, format!("blk.{at}.ffn_{g}"), &[S], 0, 0.0, 1.0);
            }
        };
        if matches!(kind, 'M' | '*') {
            put(&mut r, n("attn_norm"), &[W], 0, 1.0, 0.3);
            for g in ["read", "write", "retain"] {
                put(&mut r, n(&format!("attn_{g}")), &[S], 0, 0.0, 1.0);
            }
        }
        match kind {
            'M' => {
                let [h, dk, dv, s] = D;
                put(&mut r, n("gdp_in.0"), &[W, h * dk], 170, 0.0, 0.0);
                put(&mut r, n("gdp_in.1"), &[W, s * h * dk], 165, 0.0, 0.0);
                put(&mut r, n("gdp_in.2"), &[W, s * h * dv], 172, 0.0, 0.0);
                put(&mut r, n("gdp_in.3"), &[W, h * dv], 167, 0.0, 0.0);
                put(&mut r, n("gdp_ab"), &[W, h * (1 + s)], 30, 0.0, 0.1);
                put(&mut r, n("gdp_conv"), &[TAPS, s * h * (dk + dv) + h * dk], 0, 0.1, 0.5);
                put(&mut r, n("gdp_a_log"), &[h], 0, -1.0, 0.5);
                put(&mut r, n("gdp_dt_bias"), &[h], 0, -1.0, 0.5);
                put(&mut r, n("gdp_norm"), &[h * dv], 0, 1.0, 0.3);
                put(&mut r, n("gdp_out"), &[h * dv, W], 176, 0.0, 0.0);
            }
            '*' => {
                put(&mut r, n("attn_qkv.0"), &[W, A[0] * A[1]], 172, 0.0, 0.0);
                put(&mut r, n("attn_qkv.1"), &[W, A[1]], 30, 0.0, 0.2);
                put(&mut r, n("attn_qkv.2"), &[W, A[1]], 0, 0.0, 0.2);
                put(&mut r, n("attn_out"), &[A[0] * A[1], W], 162, 0.0, 0.0);
                put(&mut r, n("idx_q"), &[W, I[0] * I[1]], MXFP8, 0.0, 0.0);
                put(&mut r, n("idx_kw"), &[W, I[1] + 16], 30, 0.0, 0.2);
                for (k, w) in [("q", W), ("k", I[1])] {
                    put(&mut r, n(&format!("idx_{k}_norm")), &[w], 0, 1.0, 0.3);
                    put(&mut r, n(&format!("idx_{k}_norm_b")), &[w], 0, 0.0, 0.3);
                }
            }
            '-' => {
                ffn(&mut r, &mut put, i);
                put(&mut r, n("ffn_up"), &[W, FF], 170, 0.0, 0.0);
                put(&mut r, n("ffn_down"), &[FF, W], 164, 0.0, 0.0);
            }
            _ => {
                let n = |s: &str| format!("blk.{}.{s}", i - 1);
                ffn(&mut r, &mut put, i - 1);
                put(&mut r, n("moe_read"), &[S], 0, 0.0, 1.0);
                put(&mut r, n("moe_norm"), &[W], 0, 1.0, 0.3);
                put(&mut r, n("moe_router"), &[W, EXPERTS], 30, 0.0, 0.2);
                put(&mut r, n("moe_router_bias"), &[EXPERTS], 0, 0.0, 0.2);
                put(&mut r, n("moe_lat_down"), &[W, LATENT], 30, 0.0, 0.2);
                put(&mut r, n("moe_lat_norm"), &[LATENT], 0, 1.0, 0.3);
                put(&mut r, n("moe_lat_up"), &[LATENT, W], 30, 0.0, 0.2);
                put(&mut r, n("shexp_up"), &[W, FF], 170, 0.0, 0.0);
                put(&mut r, n("shexp_down"), &[FF, W], 170, 0.0, 0.0);
                routed += 1;
            }
        }
    }
    put(&mut r, "output_norm".into(), &[W], 0, 1.0, 0.3);
    put(&mut r, "readout".into(), &[S], 0, 0.0, 1.0);
    put(&mut r, "token_embd".into(), &[W, VOCAB], 30, 0.0, 1.0);
    put(&mut r, "output".into(), &[W, VOCAB], 30, 0.0, 0.3);

    let mut own = Random(5);
    if draft {
        let mut put = |name: &str, dims: &[usize], center: f32, spread: f32| put(&mut own, format!("mtp.{name}"), dims, 0, center, spread);
        put("eh_proj", &[2 * W, W], 0.0, 0.2);
        ["enorm", "hnorm", "norm", "attn_norm", "ffn_norm", "moe_norm"].iter().for_each(|n| put(n, &[W], 1.0, 0.3));
        put("attn_qkv", &[W, (A[0] + 2) * A[1]], 0.0, 0.2);
        put("attn_out", &[A[0] * A[1], W], 0.0, 0.2);
        put("idx_q", &[W, I[0] * I[1]], 0.0, 0.2);
        put("idx_kw", &[W, I[1] + 16], 0.0, 0.2);
        for (k, w) in [("q", W), ("k", I[1])] {
            put(&format!("idx_{k}_norm"), &[w], 1.0, 0.3);
            put(&format!("idx_{k}_norm_b"), &[w], 0.0, 0.3);
        }
        put("moe_router", &[W, EXPERTS], 0.0, 0.2);
        put("moe_router_bias", &[EXPERTS], 0.0, 0.2);
        put("moe_lat_down", &[W, LATENT], 0.0, 0.2);
        put("moe_lat_norm", &[LATENT], 1.0, 0.3);
        put("moe_lat_up", &[LATENT, W], 0.0, 0.2);
        put("shexp_up", &[W, FF], 0.0, 0.2);
        put("shexp_down", &[FF, W], 0.0, 0.2);
    }

    let (mut blob, mut layout, mut experts) = (Vec::new(), String::from("# experts v8, gateless\n"), Vec::new());
    for l in 0..routed + usize::from(draft) {
        layout += &format!("{l} 164 164 {} {} 164\n", blob.len(), 4 * (LATENT + FF) + 2 * exl3::trellis_bytes(LATENT, FF, 4));
        for _ in 0..EXPERTS {
            let (up, down) = (r.exl3(LATENT, FF, 4), r.exl3(FF, LATENT, 4));
            let n = exl3::trellis_bytes(LATENT, FF, 4);
            for part in [&up[..n], &down[..n], &up[n..], &down[n..]] {
                blob.extend_from_slice(part);
            }
            experts.push([
                wide(&exl3::unpack_dense_to_f32(&up, 4, LATENT, FF).unwrap()),
                wide(&exl3::unpack_dense_to_f32(&down, 4, FF, LATENT).unwrap()),
            ]);
        }
    }
    let kv = [
        ("embedding_length", W), ("vocab_size", VOCAB), ("context_length", 4096), ("attention.head_count", A[0]),
        ("attention.head_count_kv", 1), ("attention.key_length", A[1]), ("attention.indexer.head_count", I[0]),
        ("attention.indexer.key_length", I[1]), ("attention.indexer.top_k", TOP), ("gdp.head_count", D[0]),
        ("gdp.key_length", D[1]), ("gdp.value_length", D[2]), ("gdp.householder_count", D[3]), ("gdp.conv_kernel", TAPS),
        ("residual.stream_count", S), ("expert_count", EXPERTS), ("expert_used_count", USED), ("expert_shared_count", 1),
        ("expert_feed_forward_length", FF), ("expert_latent_length", LATENT),
    ];
    let mut meta = kv.iter().map(|(k, v)| format!("\"mistral5.{k}\":{v},")).collect::<String>();
    meta += &format!(
        "\"mistral5.layer_pattern\":\"{PATTERN}\",\"mistral5.attention.layer_norm_rms_epsilon\":1e-5,\
         \"mistral5.attention.indexer.layer_norm_epsilon\":1e-6,\"mistral5.residual.max_forget\":{FORGET},\
         \"mistral5.expert_weights_scale\":{SCALE},\"mistral5.activation_clamp\":{CAP:?},\"general.architecture\":\"mistral5\",\
         \"tokenizer.ggml.eos_token_id\":2"
    );
    let meta = format!("{{\"arch\":\"mistral5\",\"gguf_kv\":{{{meta}}},\"tensors\":{{{list}}}}}");
    let dir = Scratch::new();
    let path = write(
        &dir,
        &[("meta", 0, meta.as_bytes()), ("gguf", 0, &data), ("experts", 0, &blob), ("experts.layout", 0, layout.as_bytes())],
        1,
    );
    Pack { dir, path, dense, experts, margin: Cell::new(1.0) }
}

type Rows = Vec<Vec<f64>>;
fn mul(w: &[f64], x: &[f64]) -> Vec<f64> {
    w.chunks_exact(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}
fn rms(x: &[f64], g: &[f64]) -> Vec<f64> {
    testing::norm(x, g, 1e-5)
}
fn layer(x: &[f64], g: &[f64], b: &[f64]) -> Vec<f64> {
    let n = x.len() as f64;
    let m = x.iter().sum::<f64>() / n;
    let s = (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n + 1e-6).sqrt();
    x.iter().zip(g).zip(b).map(|((x, g), b)| (x - m) / s * g + b).collect()
}
fn act(x: Vec<f64>) -> Vec<f64> {
    x.into_iter().map(|x| (CAP * (x / CAP).tanh()).max(0.0).powi(2)).collect()
}
fn normal(x: &[f64]) -> Vec<f64> {
    let s = dot(x, x).sqrt();
    x.iter().map(|v| v / s).collect()
}

impl Pack {
    fn get(&self, i: usize, what: &str) -> &[f64] {
        &self.dense[&format!("blk.{i}.{what}")]
    }
    /// Notes how close a choice was.
    fn choice(&self, taken: f64, left: f64) {
        if taken != left {
            self.margin.set(self.margin.get().min((taken - left) / taken.abs().max(left.abs())));
        }
    }
    /// A text of `n` tokens whose choices of experts do not hang on the rounding of half floats, and its hidden rows.
    /// Few seeds pass and each try is slow, so callers start at one that does.
    fn text(&self, n: u32, seed: u32) -> (Vec<u32>, Rows) {
        (seed..seed + 50)
            .find_map(|s| {
                let mut random = Random(s);
                let ids: Vec<u32> = (0..n).map(|_| (random.bits() >> 8) % VOCAB as u32).collect();
                self.margin.set(1.0);
                let rows = self.reference(&ids);
                (self.margin.get() > 7e-3).then_some((ids, rows))
            })
            .expect("a text with clear choices")
    }
    fn delta(&self, i: usize, x: &Rows) -> Rows {
        let [h, dk, dv, ns] = D;
        let taps = self.get(i, "gdp_conv");
        let raw: Rows = x.iter().map(|x| ["gdp_in.0", "gdp_in.1", "gdp_in.2"].iter().flat_map(|p| mul(self.get(i, p), x)).collect()).collect();
        let mut state = vec![vec![vec![0.0; dk]; dv]; h];
        (0..x.len())
            .map(|t| {
                let conv: Vec<f64> = (0..raw[0].len())
                    .map(|c| {
                        let y: f64 = (0..TAPS).filter(|lag| *lag <= t).map(|lag| taps[c * TAPS + 3 - lag] * raw[t - lag][c]).sum();
                        y * sig(y)
                    })
                    .collect();
                let (gate, ab) = (mul(self.get(i, "gdp_in.3"), &x[t]), mul(self.get(i, "gdp_ab"), &x[t]));
                let mut out = Vec::new();
                for (e, s) in state.iter_mut().enumerate() {
                    let keep = (-self.get(i, "gdp_a_log")[e].exp() * (ab[e] + self.get(i, "gdp_dt_bias")[e]).exp().ln_1p()).exp();
                    s.iter_mut().flatten().for_each(|v| *v *= keep);
                    for j in 0..ns {
                        let k = normal(&conv[h * dk + (e * ns + j) * dk..][..dk]);
                        let v = &conv[h * dk * (1 + ns) + (e * ns + j) * dv..][..dv];
                        let beta = sig(ab[h + e * ns + j]);
                        for (row, v) in s.iter_mut().zip(v) {
                            let d = dot(row, &k) - v;
                            row.iter_mut().zip(&k).for_each(|(r, k)| *r -= beta * d * k);
                        }
                    }
                    let q = normal(&conv[e * dk..][..dk]);
                    let y: Vec<f64> = s
                        .iter()
                        .zip(&gate[e * dv..])
                        .map(|(row, g)| dot(row, &q) / (dk as f64).sqrt() * g * sig(*g))
                        .collect();
                    out.extend(rms(&y, &self.get(i, "gdp_norm")[e * dv..][..dv]));
                }
                mul(self.get(i, "gdp_out"), &out)
            })
            .collect()
    }
    fn attention(&self, i: usize, x: &Rows) -> Rows {
        let all = |what: &str| -> Rows { x.iter().map(|x| mul(self.get(i, what), x)).collect() };
        let (q, k, v, kw) = (all("attn_qkv.0"), all("attn_qkv.1"), all("attn_qkv.2"), all("idx_kw"));
        let ik: Rows = kw.iter().map(|r| layer(&r[..I[1]], self.get(i, "idx_k_norm"), self.get(i, "idx_k_norm_b"))).collect();
        (0..x.len())
            .map(|t| {
                let iq = mul(self.get(i, "idx_q"), &layer(&x[t], self.get(i, "idx_q_norm"), self.get(i, "idx_q_norm_b")));
                let score = |j: usize| -> f64 { (0..I[0]).map(|h| kw[t][I[1] + h] * dot(&iq[h * I[1]..][..I[1]], &ik[j]).max(0.0)).sum() };
                let mut ids: Vec<usize> = (0..=t).collect();
                ids.sort_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
                if let Some(&next) = ids.get(TOP) {
                    self.choice(score(ids[TOP - 1]), score(next));
                }
                ids.truncate(TOP);
                let mut out = Vec::new();
                for q in q[t].chunks_exact(A[1]) {
                    let p: Vec<f64> = ids.iter().map(|&j| (dot(q, &k[j]) / (A[1] as f64).sqrt()).exp()).collect();
                    let sum: f64 = p.iter().sum();
                    out.extend((0..A[1]).map(|c| ids.iter().zip(&p).map(|(&j, p)| p / sum * v[j][c]).sum::<f64>()));
                }
                mul(self.get(i, "attn_out"), &out)
            })
            .collect()
    }
    fn moe(&self, i: usize, l: usize, x: &[f64]) -> Vec<f64> {
        let s: Vec<f64> = mul(self.get(i, "moe_router"), x).into_iter().map(sig).collect();
        let key = |e: usize| s[e] + self.get(i, "moe_router_bias")[e];
        let mut ids: Vec<usize> = (0..EXPERTS).collect();
        ids.sort_by(|&a, &b| key(b).total_cmp(&key(a)));
        self.choice(key(ids[USED - 1]), key(ids[USED]));
        ids.truncate(USED);
        let (sum, z) = (ids.iter().map(|&e| s[e]).sum::<f64>(), mul(self.get(i, "moe_lat_down"), x));
        let mut y = vec![0.0; LATENT];
        for e in ids {
            let [up, down] = &self.experts[l * EXPERTS + e];
            for (y, v) in y.iter_mut().zip(mul(down, &act(mul(up, &z)))) {
                *y += SCALE * s[e] / sum * v;
            }
        }
        mul(self.get(i, "moe_lat_up"), &rms(&y, self.get(i, "moe_lat_norm")))
    }
    /// The normed hidden rows of a text.
    fn reference(&self, ids: &[u32]) -> Rows {
        let emb = &self.dense["token_embd"];
        // [stream][token]
        let mut x: Vec<Rows> = vec![ids.iter().map(|&t| emb[t as usize * W..][..W].to_vec()).collect(); S];
        let read = |x: &[Rows], g: &[f64], norm: &[f64]| -> Rows {
            (0..ids.len()).map(|t| rms(&(0..W).map(|c| (0..S).map(|s| sig(g[s]) * x[s][t][c]).sum()).collect::<Vec<_>>(), norm)).collect()
        };
        let write = |x: &mut [Rows], (w, r): (&[f64], &[f64]), u: &Rows| {
            for (s, x) in x.iter_mut().enumerate() {
                for (x, u) in x.iter_mut().flatten().zip(u.iter().flatten()) {
                    *x = (1.0 - FORGET * sig(-r[s])) * *x + 2.0 * sig(w[s]) * u;
                }
            }
        };
        let (mut routed, mut before) = (0, vec![]);
        for (i, kind) in PATTERN.chars().enumerate() {
            if matches!(kind, 'M' | '*') {
                before = x.clone();
                let h = read(&x, self.get(i, "attn_read"), self.get(i, "attn_norm"));
                let u = if kind == 'M' { self.delta(i, &h) } else { self.attention(i, &h) };
                write(&mut x, (self.get(i, "attn_write"), self.get(i, "attn_retain")), &u);
                continue;
            }
            let at = if kind == 'E' { i - 1 } else { i };
            let h = read(&x, self.get(at, "ffn_read"), self.get(at, "ffn_norm"));
            let name = if kind == 'E' { "shexp" } else { "ffn" };
            let (up, down) = (self.get(at, &format!("{name}_up")), self.get(at, &format!("{name}_down")));
            let mut u: Rows = h.iter().map(|h| mul(down, &act(mul(up, h)))).collect();
            if kind == 'E' {
                let h = read(&before, self.get(at, "moe_read"), self.get(at, "moe_norm"));
                for (u, h) in u.iter_mut().zip(&h) {
                    u.iter_mut().zip(self.moe(at, routed, h)).for_each(|(u, v)| *u += v);
                }
                routed += 1;
            }
            write(&mut x, (self.get(at, "ffn_write"), self.get(at, "ffn_retain")), &u);
        }
        read(&x, &self.dense["readout"], &self.dense["output_norm"])
    }
}

fn close(got: &[f32], want: &[Vec<f64>], what: &str) {
    let want: Vec<f64> = want.iter().flatten().copied().collect();
    assert_eq!(got.len(), want.len());
    let error = got.iter().zip(&want).map(|(&a, b)| (f64::from(a) - b).powi(2)).sum::<f64>();
    let size = want.iter().map(|v| v * v).sum::<f64>();
    let relative = (error / size).sqrt();
    // The products approximate the codebook to half a step of fp16.
    assert!(relative < 5e-3, "{what}: relative error {relative}");
}

/// One pass, token by token, uneven chunks, two texts at once.
fn check<C: Compute>(compute: C) -> Nemo<C> {
    let p = pack();
    let m = Nemo::open(&p.path, compute, 64 << 20, true, Default::default()).unwrap();
    let (text, want) = p.text(30, 4366);
    let o = &m.compute;
    let mut a = Decoder::sequence(&m, 64).unwrap();
    close(&o.host(&Decoder::read(&m, &mut [(&mut a, &text)]).unwrap()).unwrap(), &want, "one pass");

    a = Decoder::sequence(&m, 64).unwrap();
    let mut b = Decoder::sequence(&m, 64).unwrap();
    let mut at = 0;
    for n in [1, 1, 2, 17, 3, 1, 1, 4] {
        close(&o.host(&Decoder::read(&m, &mut [(&mut a, &text[at..at + n])]).unwrap()).unwrap(), &want[at..at + n], "chunks");
        at += n;
    }
    assert_eq!(a.tokens(), 30);

    // Another text beside it changes neither.
    let (other, second) = p.text(20, 600);
    a = Decoder::sequence(&m, 64).unwrap();
    Decoder::read(&m, &mut [(&mut b, &other[..9])]).unwrap();
    Decoder::read(&m, &mut [(&mut a, &text[..19])]).unwrap();
    for i in 0..11 {
        let got = o.host(&Decoder::read(&m, &mut [(&mut a, &text[19 + i..20 + i]), (&mut b, &other[9 + i..10 + i])]).unwrap()).unwrap();
        close(&got[..W], &want[19 + i..20 + i], "first text");
        close(&got[W..], &second[9 + i..10 + i], "second text");
    }
    let hidden = m.compute.row(&want[29].iter().map(|&v| v as f32).collect::<Vec<_>>()).unwrap();
    let logits = m.compute.host(&Decoder::logits(&m, &hidden, 0).unwrap()).unwrap();
    close(&logits, &[mul(&p.dense["output"], &want[29])], "logits");
    assert!(Decoder::read(&m, &mut [(&mut a, &text.repeat(2))]).is_err(), "over capacity");
    drop(p.dir);
    m
}

/// The draft layer of `p` as a GGUF file of its own, with plain numbers, in block 9.
fn draft_file(p: &Pack) -> PathBuf {
    use crate::{engine::compute::Raw, shards};
    let path = p.path.with_extension("gguf");
    let mut all = vec![];
    let mut put = |name: &str, x: &[f64], dims: &[usize]| {
        let x: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        all.push((format!("blk.9.{name}"), Raw::of_floats(&x, dims.iter().map(|&d| d as u64).collect())));
    };
    let t = |name: &str| &p.dense[&format!("mtp.{name}")][..];
    put("nextn.eh_proj.weight", t("eh_proj"), &[2 * W, W]);
    for (to, from) in [
        ("nextn.enorm", "enorm"), ("nextn.hnorm", "hnorm"), ("nextn.shared_head_norm", "norm"), ("attn_norm", "attn_norm"), ("ffn_norm", "ffn_norm"),
        ("ffn_pre_exp_norm", "moe_norm"),
    ] {
        put(&format!("{to}.weight"), t(from), &[W]);
    }
    let (qkv, kw, q, one) = (t("attn_qkv"), t("idx_kw"), W * A[0] * A[1], W * A[1]);
    put("attn_q.weight", &qkv[..q], &[W, A[0] * A[1]]);
    put("attn_k.weight", &qkv[q..q + one], &[W, A[1]]);
    put("attn_v.weight", &qkv[q + one..], &[W, A[1]]);
    put("attn_output.weight", t("attn_out"), &[A[0] * A[1], W]);
    put("indexer.attn_q_b.weight", t("idx_q"), &[W, I[0] * I[1]]);
    put("indexer.attn_k.weight", &kw[..W * I[1]], &[W, I[1]]);
    put("indexer.proj.weight", &kw[W * I[1]..W * (I[1] + I[0])], &[W, I[0]]);
    for (k, w) in [("q", W), ("k", I[1])] {
        put(&format!("indexer.{k}_norm.weight"), t(&format!("idx_{k}_norm")), &[w]);
        put(&format!("indexer.{k}_norm.bias"), t(&format!("idx_{k}_norm_b")), &[w]);
    }
    put("ffn_gate_inp.weight", t("moe_router"), &[W, EXPERTS]);
    put("exp_probs_b.bias", t("moe_router_bias"), &[EXPERTS]);
    put("ffn_latent_down.weight", t("moe_lat_down"), &[W, LATENT]);
    put("ffn_routed_norm.weight", t("moe_lat_norm"), &[LATENT]);
    put("ffn_latent_up.weight", t("moe_lat_up"), &[LATENT, W]);
    put("ffn_up_shexp.weight", t("shexp_up"), &[W, FF]);
    put("ffn_down_shexp.weight", t("shexp_down"), &[FF, W]);
    let own = &p.experts[p.experts.len() - EXPERTS..];
    put("ffn_up_exps.weight", &own.iter().flat_map(|e| e[0].clone()).collect::<Vec<_>>(), &[LATENT, FF, EXPERTS]);
    put("ffn_down_exps.weight", &own.iter().flat_map(|e| e[1].clone()).collect::<Vec<_>>(), &[FF, LATENT, EXPERTS]);
    shards::write(&path, "nemochonk", &[], &[], &[], &all);
    path
}
/// A draft layer from another file, in either format, guesses what it does in a file with the whole model.
fn a_draft_layer_can_come_from_another_file<C: Compute>(compute: impl Fn() -> C) {
    let (bare, whole) = (made(false), made(true));
    let gguf = draft_file(&whole);
    let open = |path: &Path, head: Option<&Path>, own| Nemo::with_head(path, head, compute(), 64 << 20, own, Default::default());
    let ids: Vec<u32> = (0..24).map(|i| (i * i * 7 + 3) % VOCAB as u32).collect();
    let guesses = |m: &Nemo<C>| -> Vec<f32> {
        let mut s = Decoder::sequence(m, 64).unwrap();
        let (o, net) = (&m.compute, m.drafting().unwrap());
        let hidden = Decoder::read(m, &mut [(&mut s, &ids)]).unwrap();
        let mut d = net.sequence(o, 64).unwrap();
        let x = net.read(o, &mut d, &o.part(&hidden, 0, 23 * W).unwrap(), &ids[1..]).unwrap();
        o.host(&x).unwrap()
    };
    let want = guesses(&open(&whole.path, None, true).unwrap());
    assert!(want.iter().any(|v| v.abs() > 0.1));
    let want: Rows = want.chunks(W).map(wide).collect();
    for head in [&whole.path, &gguf] {
        close(&guesses(&open(&bare.path, Some(head), false).unwrap()), &want, "a draft layer from elsewhere");
        // It also takes the place of the model's own.
        close(&guesses(&open(&whole.path, Some(head), true).unwrap()), &want, "another draft layer");
    }
    let off = open(&whole.path, None, false).unwrap();
    assert!(off.drafting().is_none());
    assert!(off.has_draft_layer());
    let bare_m = open(&bare.path, None, true).unwrap();
    assert!(bare_m.drafting().is_none());
    assert!(!bare_m.has_draft_layer());
    assert!(open(&bare.path, Some(&bare.path), true).is_err());
}
/// A DFlash 2 network changes no reply, however wrong its guesses are, and reads the right rows.
fn a_block_network_guesses<C: Compute>(compute: impl Fn() -> C) {
    use crate::engine::{Model, ngram::Drafts, text::{Options, Text}};
    let p = pack();
    let dir = p.path.with_extension("flash");
    let layers = PATTERN.len();
    let at = PATTERN.rfind('*').unwrap();
    crate::engine::flash::synthetic(&dir, W, VOCAB, &[0, at, layers], layers, 3);
    let open = |head: Option<&Path>| Rc::new(Nemo::with_head(&p.path, head, compute(), 64 << 20, false, Default::default()).unwrap());
    let ids: Vec<u32> = (0..40).map(|i| (i * i * 7 + 3) % VOCAB as u32).collect();
    let options = |drafts| Options { context: 160, chunk: 17, drafts, copies: 0 };
    let mut plain = Text::new(open(None), options(0)).unwrap();
    let mut want = vec![plain.read(&ids).map(|s| crate::engine::compute::highest(&s)).unwrap()];
    for i in 0..50 {
        want.push(plain.best_each(&[want[i]]).unwrap()[0]);
    }
    let m = open(Some(&dir));
    assert_eq!(m.config.taps, [0, PATTERN[..at].chars().filter(|k| matches!(k, 'M' | '*')).count()]);
    let mut text = Text::new(m.clone(), options(5)).unwrap();
    for _ in 0..2 {
        text.turn(&ids).unwrap();
        let (mut got, mut offered) = (vec![want[0]], 0);
        while got.len() < want.len() {
            let last = *got.last().unwrap();
            let draft = text.propose(last, 5).unwrap();
            offered += draft.len();
            let best = text.best_each(&[&[last][..], &draft].concat()).unwrap();
            let right = draft.iter().zip(&best).take_while(|(a, b)| a == b).count();
            text.judged(draft.len(), right);
            text.rewind(text.toks().len() - (draft.len() - right)).unwrap();
            got.extend(&best[..=right]);
        }
        assert_eq!(got[..want.len()], want);
        assert!(offered > 0);
    }
    // The rows of a text in parts, beside another, are those of one pass.
    let o = &m.compute;
    let known = |on: &mut Batch<C>| -> Vec<f32> { o.host(&m.noted(&Decoder::read(&*m, on).unwrap()).unwrap()).unwrap() };
    let new = || Decoder::sequence(&*m, 64).unwrap();
    let (mut a, mut b, mut c) = (new(), new(), new());
    let whole: Rows = known(&mut [(&mut a, &ids)]).chunks(W).map(wide).collect();
    close(&known(&mut [(&mut b, &ids[..9])]), &whole[..9], "the first part");
    let both = known(&mut [(&mut c, &ids[..4]), (&mut b, &ids[9..12])]);
    close(&both, &[&whole[..4], &whole[9..12]].concat(), "two texts");
    crate::engine::flash::synthetic(&dir, W, VOCAB, &[1, layers], layers + 1, 3);
    assert!(Nemo::with_head(&p.path, Some(&dir), Cpu, 64 << 20, false, Default::default()).is_err());
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn a_block_network() {
    a_block_network_guesses(|| Cpu);
}
#[test]
fn a_draft_layer_from_another_file() {
    a_draft_layer_can_come_from_another_file(|| Cpu);
}

#[test]
fn cpu_matches_the_equations() {
    check(Cpu);
}

/// Every format of keys and values stays close to the plain one, in one pass and token by token, and takes less memory.
fn quantized<C: Compute>(compute: impl Fn() -> C) {
    let p = pack();
    let (text, want) = p.text(30, 4366);
    let want: Vec<f64> = want.concat();
    let mut before = usize::MAX;
    for (name, most) in FORMATS {
        let m = Nemo::open(&p.path, compute(), 64 << 20, true, kv::pair(name).unwrap()).unwrap();
        let bytes = Decoder::sequence_bytes(&m, 64);
        assert!(bytes < before, "{name}: {bytes} bytes");
        before = bytes;
        for part in [30, 1] {
            let (o, mut s, mut got) = (&m.compute, Decoder::sequence(&m, 64).unwrap(), vec![]);
            for ids in text.chunks(part) {
                got.extend(o.host(&Decoder::read(&m, &mut [(&mut s, ids)]).unwrap()).unwrap());
            }
            let error: f64 = got.iter().zip(&want).map(|(&a, b)| (f64::from(a) - b).powi(2)).sum();
            let off = (error / dot(&want, &want)).sqrt();
            eprintln!("{name}, {part} at a time: off by {off:.5}");
            assert!(off < most, "{name}, {part} at a time: off by {off}");
        }
    }
}
/// From large to small, with the largest relative error. With few bits, some rows of this random model go to other experts.
const FORMATS: [(&str, f64); 6] = [("f32", 5e-3), ("f16", 5e-3), ("q8", 6e-3), ("q8,q4", 0.3), ("q4", 0.3), ("turbo3", 0.3)];

#[test]
fn quantized_caches_stay_close() {
    quantized(|| Cpu);
}

#[cfg(backend = "vulkan")]
mod vulkan {
    use super::*;
    use crate::gpu::vulkan::{Engine, compute::Vulkan};

    fn card(limit: usize) -> Vulkan {
        Vulkan::new(&Engine::new(0).unwrap(), limit)
    }
    fn expert_bytes() -> usize {
        4 * (LATENT + FF) + 2 * exl3::trellis_bytes(LATENT, FF, 4)
    }
    #[test]
    #[ignore = "requires Vulkan"]
    fn experts_on_two_devices() {
        use crate::engine::gpu::Gpu;
        let team = Vulkan::open(&[0, 0], &[]).unwrap();
        let m = check(Vulkan::on(team, 20 * expert_bytes()));
        assert!(m.compute.used().iter().all(|card| card[1] > 0));
    }
    /// Every matrix is split, and the experts are on the first GPU, in RAM or on both.
    #[cfg(backend = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU and Vulkan"]
    fn mixed_kernels_on_one_card() {
        use crate::engine::gpu::Gpu;
        for limit in [usize::MAX, 20 * expert_bytes(), 0] {
            let some = |used: Vec<[usize; 2]>| {
                assert!(used.len() == 2 && used[1][0] > 0 && (used[1][1] > 0) == (limit > 0 && limit < usize::MAX), "{limit}: {used:?}");
            };
            some(check(mixed::<Vulkan>("vulkan:0=3500,cuda:0=3500", "all", limit, |t| t.least(1))).compute.used());
            some(check(mixed::<Cuda>("cuda:0=3500,vulkan:0=3500", "all", limit, |t| t.least(1))).compute.used());
        }
    }
    #[cfg(backend = "cuda")]
    use crate::gpu::compute::Cuda;
    #[cfg(backend = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU and Vulkan"]
    fn split_prompt_preserves_rows_and_weights() {
        fn run<C: crate::engine::gpu::Gpu>(gpus: &str) {
            let p = pack();
            let c = mixed::<C>(gpus, "experts", 16 * expert_bytes(), |t| t);
            let m = Nemo::open(&p.path, c, 64 << 20, false, Default::default()).unwrap();
            let o = &m.compute;
            let mut all = m.experts.borrow_mut();
            let mut random = Random(859);
            assert_eq!(all.usage.history(), vec![0.; all.layers() * EXPERTS]);
            let used = o.used();
            assert!(used.iter().all(|card| card[1] > 0));
            // Equal budgets place layer 1 on the peer. Include an uneven split and a short pass after it.
            for n in [257, 513, 1, 257] {
                let x: Vec<_> = (0..LATENT * n).map(|_| random.unit()).collect();
                let scores: Vec<_> = (0..EXPERTS * n).map(|_| random.unit()).collect();
                let want = Cpu.experts(&mut all, 1, &[], &scores, &x, &mut || Ok(())).unwrap();
                o.make_room(&mut all, n).unwrap();
                let mut calls = 0;
                let got = o.experts(&mut all, 1, &[], &o.row(&scores).unwrap(), &o.row(&x).unwrap(), &mut || {
                    calls += 1;
                    Ok(())
                }).unwrap();
                let got = o.host(&got).unwrap();
                assert_eq!(calls, 1);
                assert_eq!(got.len(), want.len());
                for (a, b) in got.iter().zip(want) {
                    assert!((a - b).abs() < 0.001 * (1. + b.abs()), "{a} vs {b}");
                }
                o.place(&mut all, n).unwrap();
                assert_eq!(o.used().iter().map(|u| u[1]).collect::<Vec<_>>(), used.iter().map(|u| u[1]).collect::<Vec<_>>());
            }
        }
        run::<Cuda>("cuda:0=3500,vulkan:0=3500");
        run::<Vulkan>("vulkan:0=3500,cuda:0=3500");
    }
    #[cfg(backend = "cuda")]
    fn mixed<C: crate::engine::gpu::Gpu>(gpus: &str, split: &str, limit: usize, small: impl Fn(C::Team) -> C::Team) -> C {
        let specs: Vec<_> = gpus.split(',').map(|s| s.parse().unwrap()).collect();
        C::on(small(C::open_specs(&specs, &split.parse().unwrap()).unwrap()), limit)
    }
    /// Experts alone on two backends: repeated passes take no more memory on either, and both serve their layers.
    #[cfg(backend = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU and Vulkan"]
    fn experts_on_two_backends() {
        fn run<C: crate::engine::gpu::Gpu>(gpus: &str) {
            let m = check(mixed::<C>(gpus, "experts", 20 * expert_bytes(), |t| t));
            let mut s = Decoder::sequence(&m, 64).unwrap();
            let mut pass = |n: u32| {
                (0..n).for_each(|t| drop(Decoder::read(&m, &mut [(&mut s, &[t % 40])]).unwrap()));
                m.compute.used()
            };
            let used = pass(20);
            assert!(used.len() == 2 && used.iter().all(|u| u[1] > 0), "{used:?}");
            assert_eq!(pass(10), pass(10));
            m.compute.timelines(true).unwrap();
            pass(4);
            let times = m.compute.timelines(false).unwrap();
            assert!(times.len() == 2 && times.iter().all(|t| !t.is_empty()));
        }
        run::<Vulkan>("vulkan:0=3500,cuda:0=3500");
        run::<Cuda>("cuda:0=3500,vulkan:0=3500");
    }
    /// With `matrices` all experts are on the first GPU, and with `experts` only they are on the second.
    fn split_parts<C: crate::engine::gpu::Gpu>(small: impl Fn(C::Team) -> C::Team) {
        let used = |split: &str| {
            let specs: Vec<_> = "0,0".split(',').map(|s| s.parse().unwrap()).collect();
            let team = small(C::open_specs(&specs, &split.parse().unwrap()).unwrap());
            check(C::on(team, 20 * expert_bytes())).compute.used()
        };
        let [both, matrices, experts] = ["all", "matrices", "experts"].map(used);
        assert!(both[0][1] > 0 && both[1][1] > 0, "{both:?}");
        assert!(matrices[0][1] > 0 && matrices[1][1] == 0 && matrices[1][0] > 0, "{matrices:?}");
        assert!(experts[1][1] > 0 && experts[1][0] < both[1][0] && experts[0][0] > both[0][0], "{experts:?}");
    }
    #[test]
    #[ignore = "requires Vulkan"]
    fn each_part_can_be_split() {
        split_parts::<Vulkan>(|t| t.least(1));
    }
    #[cfg(backend = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn each_part_can_be_split_on_cuda() {
        split_parts::<crate::gpu::compute::Cuda>(|t| t.least(1));
    }
    #[test]
    #[ignore = "requires Vulkan"]
    fn matrices_on_two_devices() {
        use crate::engine::gpu::Gpu;
        let team = Vulkan::open(&[0, 0], &[]).unwrap().least(1);
        let m = check(Vulkan::on(team, usize::MAX));
        assert!(m.compute.used().iter().all(|card| card[0] > 0));
    }
    #[test]
    #[ignore = "requires Vulkan"]
    fn experts_anywhere() {
        for (limit, least, most) in [(usize::MAX, 2 * EXPERTS + 1, usize::MAX), (0, 0, 0), (20 * expert_bytes(), 1, 20)] {
            let m = check(card(limit));
            let (experts, bytes) = m.compute.resident();
            assert!((least..=most).contains(&experts) && bytes >= experts * expert_bytes(), "{experts} experts in {bytes} bytes");
        }
    }
    #[test]
    #[ignore = "requires Vulkan"]
    fn quantized_caches_stay_close() {
        quantized(|| card(usize::MAX));
    }
    #[test]
    #[ignore = "requires Vulkan"]
    fn a_block_network() {
        a_block_network_guesses(|| card(usize::MAX));
    }
    #[test]
    #[ignore = "requires Vulkan"]
    fn a_draft_layer_from_another_file() {
        [0, usize::MAX].into_iter().for_each(|limit| a_draft_layer_can_come_from_another_file(|| card(limit)));
    }
}

#[cfg(backend = "cuda")]
mod gpu {
    use super::*;
    use crate::{
        generation::{CausalModel, generate},
        gpu::{Engine, Sampling, Team, compute::Cuda},
    };

    /// Compare the same LUT and cache with and without staging misses.
    #[test]
    #[ignore = "release benchmark, requires NVIDIA GPU"]
    fn benchmark_adaptive_decode() {
        let p = pack();
        let engine = Engine::new(0).unwrap();
        let mut random = Random(4366);
        let tokens: Vec<_> = (0..48).map(|_| (random.bits() >> 8) % VOCAB as u32).collect();
        for limit in [0, 20 * expert_bytes(), usize::MAX] {
            let m = Nemo::open(&p.path, Cuda::new(&engine, limit), 64 << 20, true, Default::default()).unwrap();
            let c = &m.compute;
            let resident = c.resident().0;
            assert_eq!(resident, match limit {
                0 => 0,
                usize::MAX => (m.experts.borrow().layers() * EXPERTS) / 16 * 16, // whole VRAM blocks
                _ => 16,
            }, "insufficient VRAM for requested benchmark");
            let mut times = [vec![], vec![]];
            let mut reference = None;
            let mut counts = [(0usize, 0usize); 2];
            let mut uploads = [0; 2];
            for round in 0..11 {
                for mode in [round % 2, 1 - round % 2] {
                    let mut state = CausalModel::sequence(&m, 64).unwrap();
                    c.benchmark_policy(&mut m.experts.borrow_mut(), mode == 1);
                    engine.synchronize().unwrap();
                    let before = engine.stats();
                    let mut output = Vec::with_capacity(tokens.len());
                    let start = std::time::Instant::now();
                    for &token in &tokens {
                        output.push(m.step(&mut state, token, Some(Sampling::default())).unwrap().unwrap());
                    }
                    engine.synchronize().unwrap();
                    let seconds = start.elapsed().as_secs_f64();
                    assert_eq!(&output, reference.get_or_insert_with(|| output.clone()));
                    assert_eq!(resident, c.resident().0, "VRAM availability changed during benchmark");
                    if round >= 2 {
                        let (cpu, total) = c.benchmark_policy(&mut m.experts.borrow_mut(), mode == 1);
                        counts[mode].0 += cpu;
                        counts[mode].1 += total;
                        uploads[mode] += engine.stats().uploaded - before.uploaded;
                        times[mode].push(tokens.len() as f64 / seconds);
                    }
                }
            }
            let mut ratios: Vec<_> = times[1].iter().zip(&times[0]).map(|(a,b)| a/b).collect();
            ratios.sort_by(f64::total_cmp);
            for mode in 0..2 {
                times[mode].sort_by(f64::total_cmp);
                let t = &times[mode];
                eprintln!("resident={resident} adaptive={mode} tok/s median={:.2} range={:.2}..{:.2} cpu/total={:?} upload_B/token={}", t[4], t[0], t[8], counts[mode], uploads[mode]/432);
            }
            eprintln!("paired median change={:+.2}% wins={}/9", 100.*(ratios[4]-1.), ratios.iter().filter(|&&r| r>1.).count());
        }
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn all_experts_in_vram() {
        let m = check(Cuda::new(&Engine::new(0).unwrap(), usize::MAX));
        let (experts, bytes) = m.compute.resident();
        eprintln!("{experts} experts in {bytes} bytes");
        assert!(experts * expert_bytes() == bytes && experts > 2 * EXPERTS);
    }
    /// One GPU as two. Matrices in EXL3 stay whole.
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn two_gpus() {
        let m = check(Cuda::on(Team::open(&[0, 0], &[]).unwrap().least(1), usize::MAX));
        eprintln!("bytes on each GPU: {:?}", m.compute.team().used());
    }
    /// The EXL3 experts of some layers are on the second GPU.
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn experts_on_two_gpus() {
        let m = check(Cuda::on(Team::open(&[0, 0], &[]).unwrap(), 20 * expert_bytes()));
        let slots = m.compute.slots();
        eprintln!("bytes of experts on each GPU: {slots:?}");
        assert!(slots.iter().all(|&n| n > 0), "{slots:?}");
        // Repeated passes take no more memory on either.
        let mut s = CausalModel::sequence(&m, 64).unwrap();
        let mut pass = |n: u32| {
            for t in 0..n {
                m.step(&mut s, t % 40, Some(Sampling::default())).unwrap();
            }
            m.compute.team().used()
        };
        pass(20);
        assert_eq!(pass(10), pass(10));
    }
    fn expert_bytes() -> usize {
        4 * (LATENT + FF) + 2 * exl3::trellis_bytes(LATENT, FF, 4)
    }
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn decode_switches_between_cpu_mixed_and_gpu() {
        let p = pack();
        let m = Nemo::open(&p.path, Cuda::new(&Engine::new(0).unwrap(), 0), 64 << 20, true, Default::default()).unwrap();
        m.compute.check_decode_split(&mut m.experts.borrow_mut());
    }
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn quantized_caches_stay_close() {
        quantized(|| Cuda::new(&Engine::new(0).unwrap(), usize::MAX));
    }
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn a_block_network() {
        a_block_network_guesses(|| Cuda::new(&Engine::new(0).unwrap(), usize::MAX));
    }
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn a_draft_layer_from_another_file() {
        for limit in [0, usize::MAX] {
            a_draft_layer_can_come_from_another_file(|| Cuda::new(&Engine::new(0).unwrap(), limit));
        }
    }
    /// Launches split small matrices in as many ways as there are numbers of rows.
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn passes_of_any_length_agree() {
        let p = pack();
        let ids: Vec<u32> = (0..40).map(|i| (i * i * 7 + 3) % VOCAB as u32).collect();
        for vram in [0, usize::MAX] {
            let m = Nemo::open(&p.path, Cuda::new(&Engine::new(0).unwrap(), vram), 64 << 20, false, Default::default()).unwrap();
            let read = |ids: &[u32]| m.compute.host(&Decoder::read(&m, &mut [(&mut Decoder::sequence(&m, 64).unwrap(), ids)]).unwrap()).unwrap();
            let want: Rows = read(&ids).chunks(W).map(wide).collect();
            (1..34).for_each(|n| close(&read(&ids[..n]), &want[..n], &format!("{n} rows")));
        }
    }
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn no_experts_in_vram() {
        let m = check(Cuda::new(&Engine::new(0).unwrap(), 0));
        assert_eq!(m.compute.resident().0, 0);
    }
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn few_experts_in_vram() {
        let m = check(Cuda::new(&Engine::new(0).unwrap(), 20 * expert_bytes()));
        let (experts, bytes) = m.compute.resident();
        eprintln!("{experts} experts in {bytes} bytes");
        assert!(experts > 0 && experts <= 20);
    }
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn greedy_generation_follows_the_reference() {
        let p = pack();
        let m = Nemo::open(&p.path, Cuda::new(&Engine::new(0).unwrap(), usize::MAX), 64 << 20, true, Default::default()).unwrap();
        let mut text = p.text(9, 3354).0;
        let got = generate(&m, &text, 8, Sampling::default()).unwrap();
        for id in got {
            let last = p.reference(&text).pop().unwrap();
            let scores = mul(&p.dense["output"], &last);
            let best = (0..VOCAB).max_by(|&a, &b| scores[a].total_cmp(&scores[b])).unwrap();
            assert_eq!(id, best as u32);
            text.push(id);
        }
        // A warm pass allocates nothing new.
        let mut s = CausalModel::sequence(&m, 64).unwrap();
        for t in 0..4 {
            m.step(&mut s, t, Some(Sampling::default())).unwrap();
        }
        let before = m.compute.engine().stats();
        for t in 0..4 {
            m.step(&mut s, t, Some(Sampling::default())).unwrap();
        }
        let after = m.compute.engine().stats();
        eprintln!("4 tokens: {} launches, {} allocations", after.launches - before.launches, after.allocations - before.allocations);
        assert!(after.allocations - before.allocations < 40);
    }
}
