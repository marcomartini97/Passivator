//! DeepSeek-V4.1-Flash (`deepseek41`) text backbone adapter.
//! Keeps only configuration, tensor names, and layer order here; all state, caches,
//! experts, Engram lookups, Sinkhorn hyper-connections, and math use shared modules.
use crate::{
    cpu::kv::Format,
    engine::{
        compute::{Batch, Compute, Decoder, GatedUnit, Keeps, Raw, Rope, Sequence, bad},
        engram::{Engram, EngramParts},
        latent::{LatentShape, Latents, SinkhornMixing},
        rows::Span,
    },
    experts::routed::{Experts, Form, Gating, Place, Routing},
    rows::{Ahead, RowTable, TokenHash},
    shards::Shards,
    tokenizer::{Chat, Tools},
    vision::view::Marks,
};
use std::{
    cell::RefCell,
    io::Result,
    path::{Path, PathBuf},
    sync::Arc,
};

const PART: usize = 64;
const STREAMS: usize = 4;

pub const STYLE: Chat = Chat {
    thinks: true,
    start: "<｜begin▁of▁sentence｜>",
    opening: None,
    system: ("", "\n\n"),
    user: ("<｜User｜>", ""),
    assistant: ("<｜Assistant｜>", "<｜end▁of▁sentence｜>"),
    results: ("", ""),
    result: ("", ""),
    tools: Tools::Bare,
    reply: "<｜Assistant｜><think>",
    thoughts: Some(("<think>", "</think>")),
    efforts: &[("high", ""), ("low", ""), ("max", ""), ("none", "")],
    images: None,
};

pub struct Config {
    pub layers: usize,
    pub width: usize,
    pub vocab: usize,
    pub context: u32,
    pub eps: f32,
    pub heads: u32,
    pub head_dim: u32,
    pub rope_dim: u32,
    pub rope_base: f32,
    pub q_lora: usize,
    pub out_groups: usize,
    pub out_lora: usize,
    pub window: u32,
    pub sinkhorn_iters: usize,
    pub sinkhorn_eps: f32,
    pub pad_token: u32,
    pub stop: Vec<u32>,
    pub routing: Routing,
    pub format: Format,
    pub shapes: Vec<LatentShape>,
    pub images: Option<Marks>,
}

impl Config {
    fn read(s: &Shards, format: Format) -> Result<Self> {
        let int = |k: &str| s.int(k).and_then(|v| if v > 0 && v <= 1 << 24 { Ok(v) } else { Err(bad(format!("invalid {k}"))) });
        let layers = int("block_count")?;
        let width = int("embedding_length")?;
        let vocab = s.place_of("token_embd.weight")?.1.dims.get(1).copied().unwrap_or(0) as usize;
        let heads = int("attention.head_count")? as u32;
        let head_dim = int("attention.key_length")? as u32;
        let rope_dim = int("rope.dimension_count")? as u32;
        let rope_base = s.real("rope.freq_base").unwrap_or(10000.0);
        let window = s.int("attention.sliding_window").unwrap_or(128) as u32;
        let ratios = s.list("attention.compress_ratios").ok();
        let shapes = (0..layers)
            .map(|i| {
                let is_sliding = ratios.and_then(|r| r.get(i).copied()).unwrap_or(0) == 0;
                LatentShape {
                    heads,
                    head: head_dim,
                    latent: head_dim,
                    turned: rope_dim,
                    value: head_dim,
                    window: if is_sliding { window } else { u32::MAX },
                    index: None,
                    format,
                }
            })
            .collect::<Vec<_>>();
        let pad_token = s.int("engram.pad_token_id").unwrap_or(2) as u32;
        let stop = ["tokenizer.ggml.eos_token_id"]
            .iter()
            .filter_map(|k| s.metadata.integers.get(*k))
            .copied()
            .collect();
        let images = s
            .metadata
            .tokens
            .iter()
            .position(|t| t == "<｜deepseek_image｜>")
            .map(|image| Marks { image: image as u32, around: None, lines: None, grid: true });
        let routing = Routing {
            per_layer: int("expert_count")?,
            used: int("expert_used_count")?,
            latent: width,
            width: int("expert_feed_forward_length")?,
            scale: s.real("expert_weights_scale").unwrap_or(1.0),
            cap: 10.0,
            gating: match s.int("expert_gating_func").unwrap_or(2) {
                1 => Gating::Softmax,
                4 => Gating::SqrtSoftplus,
                _ => Gating::Sigmoid,
            },
        };
        if !routing.fits() || vocab == 0 || !shapes.iter().all(LatentShape::fits) {
            return Err(bad("unsupported DeepSeek-V4.1 variant"));
        }
        Ok(Self {
            layers,
            width,
            vocab,
            context: int("context_length")? as u32,
            eps: s.real("attention.layer_norm_rms_epsilon").unwrap_or(1e-6).max(1e-12),
            heads,
            head_dim,
            rope_dim,
            rope_base,
            q_lora: int("attention.q_lora_rank")?,
            out_groups: int("attention.output_group_count")?,
            out_lora: int("attention.output_lora_rank")?,
            window,
            sinkhorn_iters: s.int("hyper_connection.sinkhorn_iterations").unwrap_or(20),
            sinkhorn_eps: s.real("hyper_connection.epsilon").unwrap_or(1e-6),
            pad_token,
            stop,
            routing,
            format,
            shapes,
            images,
        })
    }
}

/// Companion Engram shard auto-discovery (e.g. `DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf`).
fn find_engram_shard(model_path: &Path) -> Option<PathBuf> {
    let dir = model_path.parent()?;
    let stem = model_path.file_name()?.to_str()?;
    let prefix = stem.split("-GSQ").next().or_else(|| stem.split("-00001").next()).unwrap_or(stem);
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if let Some(name) = p.file_name().and_then(|n| n.to_str())
            && name.ends_with(".gguf")
            && name.starts_with(prefix)
            && name.contains("Engram")
        {
            return Some(p);
        }
    }
    None
}

fn large(kind: u32, bytes: usize) -> bool {
    matches!(kind, 0 | 30) && bytes > 1 << 20
}

struct DirectAttention<C: Compute> {
    shape: LatentShape,
    rope: Rope,
    q_a: C::Mat,
    q_a_norm: C::Row,
    q_b: C::Mat,
    kv: C::Mat,
    kv_norm: C::Row,
    sinks: C::Row,
    out_a: C::Mat,
    out_b: C::Mat,
}

struct Block<C: Compute> {
    engram: Option<Engram<C>>,
    mix: [SinkhornMixing<C>; 2],
    attn: DirectAttention<C>,
    router: C::Mat,
    bias: Vec<f32>,
    shared: GatedUnit<C>,
}

pub struct DeepSeek41<C: Compute> {
    pub config: Config,
    compute: C,
    embedding: RowTable,
    engram_table: Option<(Vec<u32>, usize, RefCell<Ahead>)>,
    blocks: Vec<Block<C>>,
    out_norm: C::Row,
    head: C::Mat,
    experts: RefCell<Experts>,
    /// Shared static helpers (allocated once across all layers).
    ones_4d: C::Row,
    mean_gate: C::Gate,
    expand_kv: C::Mat,
    q_nope_mask_one: C::Row,
    q_nope_mask_host: Vec<f32>,
}

struct Loader<'a, C> {
    s: &'a Shards,
    o: &'a C,
    c: &'a Config,
}

impl<C: Compute> Loader<'_, C> {
    fn mat(&self, name: &str, cols: usize, rows: usize) -> Result<C::Mat> {
        let raw = self.s.raw(&format!("{name}.weight"), &[cols, rows])?;
        self.o.mat(if large(raw.kind, raw.data.len()) { raw.smaller()? } else { raw })
    }
    fn row(&self, name: &str, n: usize) -> Result<C::Row> {
        self.o.row(&self.s.floats(&format!("{name}.weight"), &[n])?)
    }
    fn mixing(&self, name: &str, norm: &str) -> Result<SinkhornMixing<C>> {
        Ok(SinkhornMixing {
            fn_mat: self.mat(&format!("{name}_fn"), STREAMS * self.c.width, 24)?,
            base: self.row(&format!("{name}_base"), 24)?,
            scale: self.row(&format!("{name}_scale"), 3)?,
            gain: self.row(norm, self.c.width)?,
            eps: self.c.eps,
            sinkhorn_iters: self.c.sinkhorn_iters,
            sinkhorn_eps: self.c.sinkhorn_eps,
        })
    }
    fn attention(&self, i: usize) -> Result<DirectAttention<C>> {
        let (c, n) = (self.c, |what: &str| format!("blk.{i}.{what}"));
        let (heads, hd) = (c.heads as usize, c.head_dim as usize);
        let out_a_raw = self.s.raw(&format!("{}.weight", n("attn_output_a")), &[heads * hd / c.out_groups, c.out_lora, c.out_groups])?;
        let out_a_flat = Raw {
            dims: vec![(heads * hd / c.out_groups) as u64, (c.out_lora * c.out_groups) as u64],
            ..out_a_raw
        }
        .as_q8()?;
        let q_a_norm = self.row(&n("attn_q_a_norm"), c.q_lora)?;
        Ok(DirectAttention {
            shape: c.shapes[i],
            rope: Rope { dims: c.rope_dim, pairs: c.rope_dim / 2, base: c.rope_base, sides: (0, 0) },
            q_a: self.mat(&n("attn_q_a"), c.width, c.q_lora)?,
            q_a_norm,
            q_b: self.mat(&n("attn_q_b"), c.q_lora, heads * hd)?,
            kv: self.mat(&n("attn_kv"), c.width, hd)?,
            kv_norm: self.row(&n("attn_kv_a_norm"), hd)?,
            sinks: self.row(&n("attn_sinks"), heads)?,
            out_a: self.o.head_mat(out_a_flat, c.out_groups)?,
            out_b: self.mat(&n("attn_output_b"), c.out_groups * c.out_lora, c.width)?,
        })
    }
    fn engram(&self, i: usize, at: usize, rows: u64, dim: usize, heads_per_layer: usize, ngram_factors: usize) -> Result<Engram<C>> {
        let n = |what: &str| format!("blk.{i}.engram_{what}");
        let part = |key: &str, each: usize| {
            self.s.list(key)?.get(at * each..(at + 1) * each).ok_or_else(|| bad("an n-gram memory is missing"))
        };
        let silent = self.s.list("engram.token_map")?.get(self.c.pad_token as usize).copied().unwrap_or(0) as u32;
        let hash = TokenHash::new(
            part("ple.layer_multipliers", ngram_factors)?,
            part("ple.head_vocab_sizes", heads_per_layer)?,
            part("ple.head_offsets", heads_per_layer)?,
            silent,
            rows,
        )?;
        let total_in = heads_per_layer * dim;
        let d = self.c.width;
        Engram::new(
            self.o,
            EngramParts {
                hash,
                lookup: vec![],
                project: self.s.raw(&format!("{}.weight", n("kv")), &[total_in, (STREAMS + 1) * d])?,
                bias: vec![],
                query: self.s.floats(&format!("{}.weight", n("gate")), &[d, STREAMS])?,
                key: vec![1.0; STREAMS * d],
                value: vec![],
                share: vec![],
                eps: self.c.eps,
            },
        )
    }
    fn block(&self, i: usize, engram: Option<Engram<C>>) -> Result<Block<C>> {
        let (c, n) = (self.c, |what: &str| format!("blk.{i}.{what}"));
        let r = &c.routing;
        Ok(Block {
            engram,
            mix: [self.mixing(&n("hc_attn"), &n("attn_norm"))?, self.mixing(&n("hc_ffn"), &n("ffn_norm"))?],
            attn: self.attention(i)?,
            router: self.mat(&n("ffn_gate_inp"), c.width, r.per_layer)?,
            bias: self.s.floats(&n("exp_probs_b.bias"), &[r.per_layer])?,
            shared: GatedUnit {
                gate: self.mat(&n("ffn_gate_shexp"), c.width, r.width)?,
                up: self.mat(&n("ffn_up_shexp"), c.width, r.width)?,
                down: self.mat(&n("ffn_down_shexp"), r.width, c.width)?,
            },
        })
    }
    fn experts(&self, ram: usize) -> Result<Experts> {
        let (s, r) = (self.s, &self.c.routing);
        let mut places = Vec::new();
        for i in 0..self.c.layers {
            let of = |what: &str, a: usize, b: usize| s.stack(&format!("blk.{i}.ffn_{what}_exps.weight"), [a, b, r.per_layer]);
            let ((g, gate), (u, up), (d, down)) = (of("gate", r.latent, r.width)?, of("up", r.latent, r.width)?, of("down", r.width, r.latent)?);
            let form = Form::Gated { gate, up, down };
            places.extend(g.into_iter().zip(u).zip(d).map(|((g, u), d)| Place { runs: vec![g, u, d], form }));
        }
        let files: Vec<&Path> = s.paths.iter().map(|p| p.as_path()).collect();
        Experts::open("deepseek41", &files, places, *r, ram)
    }
}

impl<C: Compute> DeepSeek41<C> {
    pub fn open(path: impl AsRef<Path>, compute: C, ram: usize, formats: (Format, Format)) -> Result<Self> {
        if formats.0 != formats.1 {
            return Err(bad("this model keeps one row a token for keys and values. Give --kv one format"));
        }
        let path = path.as_ref();
        let mut s = Shards::open(path)?;
        if s.architecture != "deepseek41" {
            return Err(bad("not a DeepSeek-V4.1 (deepseek41) model"));
        }
        if !s.has("per_layer_token_embd.weight")
            && let Some(engram_path) = find_engram_shard(path)
        {
            eprintln!("attaching companion Engram shard: {}", engram_path.display());
            s.attach(engram_path)?;
        }
        let c = Config::read(&s, formats.0)?;
        let l = Loader { s: &s, o: &compute, c: &c };
        let (embedding, emb_kind) = s.place("token_embd.weight", &[c.width, c.vocab])?;
        let ple_layers = s.list("ple.layers").unwrap_or(&[]).to_vec();
        let (engram_table, engram_dim, engram_heads, engram_factors) = if !ple_layers.is_empty() && s.has("per_layer_token_embd.weight") {
            let (table, t) = s.place_of("per_layer_token_embd.weight")?;
            let dim = t.dims[0] as usize;
            let rows = t.dims.get(1).copied().unwrap_or(0);
            let numbers: Vec<u32> = s.list("engram.token_map")?.iter().map(|&n| n as u32).collect();
            let heads_per_layer = s.list("ple.head_vocab_sizes")?.len() / ple_layers.len();
            let factors_per_layer = s.list("ple.layer_multipliers")?.len() / ple_layers.len();
            let ahead = Ahead::new(Arc::new(RowTable::new(s.file(&table)?, table, t.kind, dim, rows)?))?;
            (Some((numbers, heads_per_layer * dim, RefCell::new(ahead))), dim, heads_per_layer, factors_per_layer)
        } else {
            (None, 0, 0, 0)
        };
        let engram_rows = if engram_table.is_some() {
            s.place_of("per_layer_token_embd.weight")?.1.dims.get(1).copied().unwrap_or(0)
        } else {
            0
        };
        let make_engram = |i: usize| -> Result<Option<Engram<C>>> {
            if engram_table.is_none() {
                return Ok(None);
            }
            ple_layers
                .iter()
                .position(|&layer| layer == i as i64)
                .map(|at| l.engram(i, at, engram_rows, engram_dim, engram_heads, engram_factors))
                .transpose()
        };
        let mut experts = l.experts(ram)?;
        let blocks = (0..c.layers).map(|i| l.block(i, make_engram(i)?)).collect::<Result<Vec<_>>>()?;
        let out_norm = l.row("output_norm", c.width)?;
        let head = l.mat("output", c.width, c.vocab)?;
        let ones_4d = compute.row(&vec![1.0f32; STREAMS * c.width])?;
        let mean_gate = compute.gate(&[0.25, 0.25, 0.25, 0.25])?;
        // Maps [512] -> [576] = [kv[0..512], kv[448..512]] so shared `attend_latents` computes
        // exact 512-dim Q·K (448 nope + 64 RoPE) and 512-dim V with zero new GPU kernels.
        let (hd, rd) = (c.head_dim as usize, c.rope_dim as usize);
        let mut exp_w = vec![0.0f32; (hd + rd) * hd];
        for r in 0..hd {
            exp_w[r * hd + r] = 1.0;
        }
        for r in 0..rd {
            exp_w[(hd + r) * hd + (hd - rd + r)] = 1.0;
        }
        let expand_kv = compute.mat(Raw::of_floats(&exp_w, vec![hd as u64, (hd + rd) as u64]))?;
        let mut q_nope_mask_host = Vec::with_capacity(c.heads as usize * hd);
        for _ in 0..c.heads {
            q_nope_mask_host.extend(std::iter::repeat_n(1.0f32, hd - rd));
            q_nope_mask_host.extend(std::iter::repeat_n(0.0f32, rd));
        }
        let q_nope_mask_one = compute.row(&q_nope_mask_host)?;
        compute.place(&mut experts, 0)?;
        Ok(Self {
            config: c,
            compute,
            embedding: RowTable::new(s.file(&embedding)?, embedding, emb_kind, width_of(&s)?, vocab_of(&s)?)?,
            engram_table,
            blocks,
            out_norm,
            head,
            experts: RefCell::new(experts),
            ones_4d,
            mean_gate,
            expand_kv,
            q_nope_mask_one,
            q_nope_mask_host,
        })
    }

    fn attend(&self, a: &DirectAttention<C>, x: &C::Row, n: usize, i: usize, on: &mut Batch<C>, spans: &[Span]) -> Result<C::Row> {
        let o = &self.compute;
        let at = Sequence::places(on, spans);
        let mut on_lat: Vec<_> = on
            .iter_mut()
            .zip(spans)
            .filter_map(|((s, _), span)| s.latent(i).map(|(places, m)| (*span, places, m)))
            .collect();
        if on_lat.len() != spans.len() || at.len() != n {
            return Err(bad("no latents of this layer"));
        }
        let run_part = |x_part: &C::Row, at_part: &[[u32; 3]], on_part: &mut [(Span, crate::engine::rows::Places, &mut C::Latents)]| -> Result<C::Row> {
            let rows = at_part.len();
            let [low, kv_raw] = o.mul_each([&a.q_a, &a.kv], x_part)?;
            let low = o.rms_norm(&low, &a.q_a_norm, self.config.eps)?;
            let kv = o.rms_norm(&kv_raw, &a.kv_norm, self.config.eps)?;
            let kv_exp = o.mul(&self.expand_kv, &kv)?;
            let kv_rows = o.norm_turn(&kv_exp, None, a.shape.width() as usize, a.shape.latent as usize, a.rope, at_part)?;
            let near = o.mul(&a.q_b, &low)?;
            let q = if rows == 1 {
                o.times(&near, &self.q_nope_mask_one)?
            } else {
                o.times(&near, &o.row(&self.q_nope_mask_host.repeat(rows))?)?
            };
            let found = o.attend_latents(
                &a.shape,
                Latents { rows: kv_rows, q, near, sinks: &a.sinks, rope: a.rope, index: None },
                at_part,
                on_part,
            )?;
            let mid = o.mul_heads(&a.out_a, &found, self.config.out_groups, (self.config.heads * self.config.head_dim) as usize / self.config.out_groups)?;
            o.mul(&a.out_b, &mid)
        };
        if n <= PART {
            return run_part(x, &at, &mut on_lat);
        }
        let mut parts = Vec::new();
        for from in (0..n).step_by(PART) {
            let rows = PART.min(n - from);
            let (first, end) = (from as u32, (from + rows) as u32);
            let mut some: Vec<_> = on_lat
                .iter_mut()
                .filter_map(|(s, places, m)| {
                    let (a0, b0) = (s.at.max(first), (s.at + s.rows).min(end));
                    (a0 < b0).then(|| (Span { at: a0 - first, rows: b0 - a0 }, places.clone(), &mut **m))
                })
                .collect();
            let x_part = o.part(x, from * self.config.width, rows * self.config.width)?;
            parts.push(run_part(&x_part, &at[from..from + rows], &mut some)?);
        }
        o.join(&parts)
    }

    fn feed(&self, b: &Block<C>, i: usize, x: &C::Row, experts: &mut Experts) -> Result<C::Row> {
        let o = &self.compute;
        let [scores, gate, up] = o.within("router and dense inputs", || o.mul_each([&b.router, &b.shared.gate, &b.shared.up], x))?;
        let mut shared = None;
        let mut beside = || {
            shared = Some(o.within("dense feed-forward", || b.shared.join(o, &gate, &up))?);
            Ok(())
        };
        let y = o.within("experts", || o.experts(experts, i, &b.bias, &scores, x, &mut beside))?;
        drop((scores, gate, up));
        o.add(&y, &shared.ok_or_else(|| bad("experts ran alone"))?)
    }

    fn keeps(&self) -> Vec<Keeps<'_, C>> {
        self.blocks.iter().map(|b| Keeps::Latent(&b.attn.shape)).collect()
    }
}

fn width_of(s: &Shards) -> Result<usize> {
    s.int("embedding_length")
}
fn vocab_of(s: &Shards) -> Result<u64> {
    Ok(s.place_of("token_embd.weight")?.1.dims.get(1).copied().unwrap_or(0))
}

impl<C: Compute> Decoder<C> for DeepSeek41<C> {
    fn compute(&self) -> &C {
        &self.compute
    }
    fn vocab(&self) -> usize {
        self.config.vocab
    }
    fn is_stop(&self, id: u32) -> bool {
        self.config.stop.contains(&id)
    }
    fn chat(&self) -> Chat {
        Chat { images: self.config.images, ..STYLE }
    }
    fn experts(&self) -> Option<&RefCell<Experts>> {
        Some(&self.experts)
    }
    fn sequence_bytes(&self, capacity: u32) -> usize {
        Keeps::bytes(&self.keeps(), capacity)
    }
    fn marked_bytes(&self) -> usize {
        Keeps::marked(&self.keeps())
    }
    fn sequence(&self, capacity: u32) -> Result<Sequence<C>> {
        Sequence::of(&self.compute, &self.keeps(), capacity, self.config.context)
    }
    fn embed(&self, ids: &[u32]) -> Result<Vec<f32>> {
        self.embedding.tokens(ids)
    }
    fn pass(&self, on: &mut Batch<C>, spans: &[Span], embedded: &[f32], experts: Option<&mut Experts>) -> Result<C::Row> {
        let (o, w) = (&self.compute, self.config.width);
        let n = embedded.len() / w;
        let experts = experts.ok_or_else(|| bad("missing routed experts"))?;
        let mut keep = Vec::with_capacity(n);
        if let Some((numbers, _, table)) = &self.engram_table {
            let mut texts = Vec::new();
            let pad = self.config.pad_token;
            let num = |id: u32| numbers.get(id as usize).copied().unwrap_or(pad);
            for (s, new) in on.iter() {
                keep.extend(new.iter().map(|&id| id != pad));
                let old = &s.text()[s.text().len().saturating_sub(3)..];
                texts.push((old.iter().map(|&id| num(id)).collect::<Vec<_>>(), new.iter().map(|&id| num(id)).collect::<Vec<_>>()));
            }
            let hashes = self.blocks.iter().filter_map(|b| b.engram.as_ref()).map(|e| &e.hash);
            table.borrow_mut().start(hashes.flat_map(|h| texts.iter().flat_map(|(old, new)| h.rows(old, new))).collect());
        }
        let mut found = None;
        let mut x = o.streams(&o.row(embedded)?, STREAMS)?;
        let mut at = 0;
        for (i, b) in self.blocks.iter().enumerate() {
            if let (Some(e), Some((_, row_size, table))) = (&b.engram, &self.engram_table) {
                if found.is_none() {
                    found = Some(table.borrow_mut().finish()?);
                }
                let size = n * row_size;
                let all = found.as_deref().unwrap_or_default();
                o.within("n-gram memory", || e.recall(o, &mut x, &all[at..at + size], &keep))?;
                at += size;
            }
            let (h_in, factors) = o.within("streams and norms", || b.mix[0].prepare(o, &x, w, &self.ones_4d))?;
            let y = o.within("attention", || self.attend(&b.attn, &h_in, n, i, on, spans))?;
            o.within("streams and norms", || SinkhornMixing::apply(o, &mut x, &factors, &y))?;
            let (h_in, factors) = o.within("streams and norms", || b.mix[1].prepare(o, &x, w, &self.ones_4d))?;
            let y = self.feed(b, i, &h_in, experts)?;
            o.within("streams and norms", || SinkhornMixing::apply(o, &mut x, &factors, &y))?;
        }
        let mean = o.read(&x, &self.mean_gate)?;
        o.rms_norm(&mean, &self.out_norm, self.config.eps)
    }
    fn scores(&self, hidden: &C::Row, row: usize, n: usize) -> Result<C::Row> {
        let w = self.config.width;
        self.compute.within("output", || self.compute.mul(&self.head, &self.compute.part(hidden, row * w, n * w)?))
    }
}
