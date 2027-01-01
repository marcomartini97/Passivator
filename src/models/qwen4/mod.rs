//! Qwen 4 (GGUF architecture `qwen4exp`): gated DeltaNet and sparse-attention mixers with routed experts on four gated
//! residual streams, an n-gram memory in front of one layer, and a small network for drafts.
//!
//! Only what is particular to the model is here. The pass runs on any [`Compute`], and `engine::text` does the rest.
#[cfg(test)]
mod tests;

use crate::{
    tokenizer::{Chat, Tools},
    cpu::kv::Format,
    engine::{
        compute::{
            Attention, AttentionShape, Batch, Compute, Decoder, DeltaWeights, Drafting, GatedResidual, GatedUnit, Index,
            Keeps, OutputGate, Pool, Raw, Recurrent, Rope, STREAMS, Sequence, TAPS, bad,
        },
        lastkv::LastKvConfig,
        rows::{DeltaShape, Span},
    },
    experts::routed::{Experts, Form, Place, Routing},
    rows::{Ahead, RowTable, TokenHash},
    shards::Shards,
    vision::view::Marks,
};
use std::{
    cell::RefCell,
    io::Result,
    path::{Path, PathBuf},
    sync::Arc,
};

/// Choices of the user.
#[derive(Clone, Debug)]
pub struct Options {
    /// The most bytes of host memory for experts.
    pub ram: usize,
    /// How keys and values are kept.
    pub formats: (Format, Format),
    /// Whether matrices stored as plain numbers become Q8_0.
    pub smaller: bool,
    /// Whether to load the draft layer, if there is one.
    pub drafts: bool,
    /// A file with a draft layer, instead of the model's own.
    pub head: Option<PathBuf>,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub width: usize,
    pub vocab: usize,
    pub context: u32,
    pub eps: f32,
    pub streams: usize,
    pub low_rank: usize,
    pub attention: AttentionShape,
    pub rope: Rope,
    pub delta: DeltaShape,
    pub key_heads: usize,
    /// Which layers are recurrent. The layers of the draft network come last.
    pub recurrent: Vec<bool>,
    pub drafts: usize,
    pub routing: Routing,
    pub stop: Vec<u32>,
    pub images: Option<Marks>,
    /// Optional LastKV chunk-wise shared donor-layer KV configuration from GGUF metadata.
    pub last_kv: Option<LastKvConfig>,
}
/// The pairs that turn with the rows and with the columns of an image. A file without the entry has none.
fn sides(s: &Shards) -> (u32, u32) {
    match s.list("rope.dimension_sections") {
        Ok(v) if v.len() >= 3 => (v[1] as u32, v[2] as u32),
        _ => (0, 0),
    }
}
impl Config {
    fn read(s: &Shards, formats: (Format, Format)) -> Result<Self> {
        let int = |key: &str| s.int(key).and_then(|v| if v > 0 && v <= 1 << 24 { Ok(v) } else { Err(bad(format!("invalid {key}"))) });
        let small = |key: &str| int(key).map(|v| v as u32);
        let block_count = int("block_count")?;
        let mut recurrent: Vec<bool> = s.list("attention.recurrent_layers")?.iter().map(|&v| v != 0).collect();
        let ratios = s.list("attention.compress_ratios")?;
        let of_attention = || ratios.iter().zip(&recurrent).filter(|(_, r)| !**r).map(|(&v, _)| v);
        let ratio = of_attention().next().filter(|&r| r > 0 && of_attention().all(|v| v == r)).unwrap_or(0) as u32;
        let (keys, values) = (small("ssm.state_size")?, int("ssm.inner_size")? / int("ssm.time_step_rank")?);
        let width = int("embedding_length")?;
        let vocab = s.place_of("token_embd.weight")?.1.dims.get(1).copied().unwrap_or(0) as usize;
        let ids = &s.metadata.integers;
        // Detect an embedded MTP draft block from the actual tensors so models work whether `block_count`
        // includes the MTP layer or appends it after the backbone, and even if `nextn_predict_layers` is absent.
        let (drafts, draft_ok) = match s.draft_block() {
            Some(b) if b < block_count && b < recurrent.len() => {
                // MTP block(s) are included in `block_count`; keep the first one.
                recurrent.truncate(b + 1);
                (1, b > 0 && !recurrent[b])
            }
            Some(b) if b == block_count && b == recurrent.len() => {
                // Standard GGUF layout: `block_count` counts backbone layers and MTP is appended at `blk.{block_count}`.
                recurrent.push(false);
                (1, b > 0)
            }
            Some(_) => (0, false),
            None => (0, true),
        };
        let c = Self {
            width,
            vocab,
            context: small("context_length")?,
            eps: s.real("attention.layer_norm_rms_epsilon")?,
            streams: int("hyper_connection.count")?,
            low_rank: int("hyper_connection.low_rank")?,
            attention: AttentionShape {
                heads: small("attention.head_count")?,
                kv_heads: small("attention.head_count_kv")?,
                head: small("attention.key_length")?,
                index_heads: small("attention.indexer.head_count")?,
                index_width: small("attention.indexer.key_length")?,
                index_top: small("attention.indexer.top_k")?.div_ceil(ratio.max(1)),
                index_ratio: ratio,
                window: u32::MAX,
                sink: 0,
                formats,
            },
            rope: Rope { dims: small("rope.dimension_count")?, pairs: small("rope.dimension_count")? / 2, base: s.real("rope.freq_base")?, sides: sides(s) },
            delta: DeltaShape { heads: small("ssm.time_step_rank")?, keys, values: values as u32, steps: 1 },
            key_heads: int("ssm.group_count")?,
            drafts,
            routing: Routing {
                per_layer: int("expert_count")?,
                used: int("expert_used_count")?,
                latent: width,
                width: int("expert_feed_forward_length")?,
                scale: 1.0,
                cap: 0.0,
                gating: crate::experts::routed::Gating::Softmax,
            },
            images: ids.get("qwen4exp.ple.image_token_id").map(|&image| {
                let of = |name: &str| s.metadata.tokens.iter().position(|t| t == name).map(|i| i as u32);
                Marks { image, around: of("<|vision_start|>").zip(of("<|vision_end|>")), lines: None, grid: true }
            }),
            stop: ["tokenizer.ggml.eos_token_id", "qwen4exp.ple.eos_token_id"].iter().filter_map(|k| ids.get(*k)).copied().collect(),
            last_kv: LastKvConfig::read(s, recurrent.iter().filter(|&&r| !r).count())?,
            recurrent,
        };
        let a = &c.attention;
        let fits = draft_ok
            && ratios.len() == block_count
            && c.drafts <= 1
            && c.drafts < c.recurrent.len()
            && !c.recurrent.iter().rev().take(c.drafts).any(|&r| r)
            && a.fits()
            && c.routing.fits()
            && c.rope.dims.is_multiple_of(2)
            && c.rope.dims <= a.head.min(a.index_width)
            && (c.delta.heads as usize).is_multiple_of(c.key_heads)
            && c.delta.fits()
            && c.streams <= STREAMS
            && int("ssm.conv_kernel")? == TAPS
            && vocab > 0;
        if !fits {
            return Err(bad("unsupported Qwen 4 variant"));
        }
        Ok(c)
    }
    fn layers(&self) -> usize {
        self.recurrent.len() - self.drafts
    }
}

enum Mixer<C: Compute> {
    Delta(Recurrent<C>),
    Attention(Box<Sparse<C>>),
}
struct Sparse<C: Compute> {
    q: C::Mat,
    gate: C::Mat,
    k: C::Mat,
    v: C::Mat,
    out: C::Mat,
    norms: [C::Row; 2],
    index_q: C::Mat,
    index_k: C::Mat,
    index_norm: C::Row,
    pool: Pool<C::Row>,
}
struct Block<C: Compute> {
    /// Its place among the layers with experts.
    layer: usize,
    mixer: (GatedResidual<C>, Mixer<C>),
    experts: GatedResidual<C>,
    router: C::Mat,
    shared: GatedUnit<C>,
    shared_gate: C::Mat,
}
/// The memory of the last tokens, which writes to the streams before layer `at`.
struct Lookup<C: Compute> {
    at: usize,
    hash: TokenHash,
    table: RefCell<Ahead>,
    key: C::Mat,
    value: C::Mat,
    /// Of the queries, the keys and the input of the convolution.
    norms: [C::Row; 3],
    taps: C::Taps,
}
/// Joins the hidden streams of a token with the embedding of the next one.
struct Drafter<C: Compute> {
    token: C::Mat,
    hidden: C::Mat,
    norms: [C::Row; 2],
    block: Block<C>,
    head: GatedResidual<C>,
}

pub struct Qwen4<C: Compute> {
    pub config: Config,
    compute: C,
    embedding: RowTable,
    lookup: Option<Lookup<C>>,
    blocks: Vec<Block<C>>,
    head: GatedResidual<C>,
    output: C::Mat,
    drafter: Option<Drafter<C>>,
    has_draft_layer: bool,
    experts: RefCell<Experts>,
}

/// Loads tensors for one backend.
struct Loader<'a, C> {
    s: &'a Shards,
    o: &'a C,
    c: &'a Config,
    smaller: bool,
    /// Whether `ssm_a` holds negative rates of decay, as in other recurrent models, and not their logarithms.
    negated: bool,
}
/// A layer alone may have only small rates, whose logarithms are negative too, so this looks at all of them.
fn negated(s: &Shards, c: &Config) -> Result<bool> {
    for i in (0..c.recurrent.len()).filter(|&i| c.recurrent[i]) {
        if s.floats(&format!("blk.{i}.ssm_a"), &[c.delta.heads as usize])?.iter().any(|&a| a >= 0.0) {
            return Ok(false);
        }
    }
    Ok(true)
}
impl<C: Compute> Loader<'_, C> {
    fn mat(&self, raw: Raw) -> Result<C::Mat> {
        self.o.mat(if self.smaller { raw.smaller()? } else { raw })
    }
    fn matrix(&self, name: &str, cols: usize, rows: usize) -> Result<C::Mat> {
        self.mat(self.s.raw(&format!("{name}.weight"), &[cols, rows])?)
    }
    fn row(&self, name: &str, n: usize) -> Result<C::Row> {
        self.o.row(&self.s.floats(&format!("{name}.weight"), &[n])?)
    }
    /// `writes`: the matrix to the bottleneck also has the rows that make the write strengths.
    fn residual(&self, name: &str, writes: bool) -> Result<GatedResidual<C>> {
        let (n, wide, low) = (self.c.streams, self.c.streams * self.c.width, self.c.low_rank);
        let down = if writes { "down_inject" } else { "down" };
        let down = self.s.raw(&format!("{name}_{down}.weight"), &[wide, low + if writes { n } else { 0 }])?;
        Ok(GatedResidual {
            streams: n,
            width: self.c.width,
            norm: self.row(&format!("{name}_norm"), wide)?,
            up: self.matrix(&format!("{name}_up"), low, wide)?,
            inject: if writes { Some(self.mat(down.rows(low, n)?)?) } else { None },
            down: self.mat(down.rows(0, low)?)?,
            eps: self.c.eps,
        })
    }

    fn delta(&self, b: &str) -> Result<Mixer<C>> {
        let c = self.c;
        let (heads, dv) = (c.delta.heads as usize, c.delta.values as usize);
        let (key, value) = (c.key_heads * c.delta.keys as usize, heads * dv);
        let all = self.s.raw(&format!("{b}.attn_qkv_gate.weight"), &[c.width, 2 * (key + value)])?;
        let part = |from: usize, n: usize| self.mat(all.rows(from, n)?);
        // The file has the write strengths first.
        let rates = self.s.raw(&format!("{b}.ssm_beta_alpha.weight"), &[c.width, 2 * heads])?;
        let mut decay = self.s.floats(&format!("{b}.ssm_a"), &[heads])?;
        decay.iter_mut().for_each(|a| *a = if self.negated { -*a } else { a.exp() });
        decay.extend(self.s.floats(&format!("{b}.ssm_dt.bias"), &[heads])?);
        let w = DeltaWeights {
            shape: c.delta,
            key_heads: c.key_heads as u32,
            taps: self.s.floats(&format!("{b}.ssm_conv1d.weight"), &[TAPS, 2 * key + value])?,
            decay,
            norm: self.s.floats(&format!("{b}.ssm_norm.weight"), &[dv])?.repeat(heads),
            eps: c.eps,
            gate: OutputGate::Sigmoid,
        };
        Ok(Mixer::Delta(Recurrent {
            parts: [
                part(0, key)?, part(key, key)?, part(2 * key, value)?, part(2 * key + value, value)?,
                self.mat(rates.pick([heads..2 * heads, 0..heads])?)?,
            ],
            w: self.o.delta(w)?,
            out: self.matrix(&format!("{b}.ssm_out"), value, c.width)?,
        }))
    }
    fn sparse(&self, b: &str) -> Result<Mixer<C>> {
        let (c, a) = (self.c, &self.c.attention);
        let (heads, head, kv) = (a.heads as usize, a.head as usize, (a.kv_heads * a.head) as usize);
        let (iw, n) = (a.index_width as usize, |what: &str| format!("{b}.{what}"));
        // Each head has the rows of its query, then those of its gate.
        let q = self.s.raw(&n("attn_q.weight"), &[c.width, 2 * heads * head])?;
        let half = |which: usize| self.mat(q.pick((0..heads).map(|h| (2 * h + which) * head..(2 * h + which + 1) * head))?);
        Ok(Mixer::Attention(Box::new(Sparse {
            q: half(0)?,
            gate: half(1)?,
            k: self.matrix(&n("attn_k"), c.width, kv)?,
            v: self.matrix(&n("attn_v"), c.width, kv)?,
            out: self.matrix(&n("attn_output"), heads * head, c.width)?,
            norms: [self.row(&n("attn_q_norm"), head)?, self.row(&n("attn_k_norm"), head)?],
            index_q: self.matrix(&n("indexer.q_proj"), c.width, a.index_heads as usize * iw)?,
            index_k: self.matrix(&n("indexer.k_proj"), c.width, iw)?,
            index_norm: self.row(&n("indexer.q_norm"), iw)?,
            pool: Pool { gain: self.row(&n("indexer.k_norm"), iw)?, eps: c.eps, rope: c.rope },
        })))
    }
    fn block(&self, i: usize) -> Result<Block<C>> {
        let (c, b) = (self.c, format!("blk.{i}"));
        let n = |what: &str| format!("{b}.{what}");
        let gate = Raw { dims: vec![c.width as u64, 1], ..self.s.raw(&n("ffn_gate_inp_shexp.weight"), &[c.width])? };
        let hidden = self.s.int("expert_shared_feed_forward_length")?;
        Ok(Block {
            layer: i,
            mixer: (self.residual(&n("hc_attn"), true)?, if c.recurrent[i] { self.delta(&b)? } else { self.sparse(&b)? }),
            experts: self.residual(&n("hc_ffn"), true)?,
            router: self.matrix(&n("ffn_gate_inp"), c.width, c.routing.per_layer)?,
            shared: GatedUnit {
                gate: self.matrix(&n("ffn_gate_shexp"), c.width, hidden)?,
                up: self.matrix(&n("ffn_up_shexp"), c.width, hidden)?,
                down: self.matrix(&n("ffn_down_shexp"), hidden, c.width)?,
            },
            shared_gate: self.o.mat(gate)?,
        })
    }
    fn lookup(&self) -> Result<Option<Lookup<C>>> {
        let (s, c) = (self.s, self.c);
        let Some(&[at]) = s.list("ple.layers").ok() else {
            return Ok(None);
        };
        let at = usize::try_from(at).ok().filter(|&at| at < c.layers()).ok_or_else(|| bad("invalid n-gram layer"))?;
        let (table, t) = s.place_of("per_layer_token_embd.weight")?;
        let (row, rows) = (s.int("embedding_length_per_layer_input")?, t.dims.get(1).copied().unwrap_or(0));
        let hash = TokenHash::new(
            s.list("ple.layer_multipliers")?,
            s.list("ple.head_vocab_sizes")?,
            s.list("ple.head_offsets")?,
            s.int("ple.eos_token_id")? as u32,
            rows,
        )?;
        let grams = s.int("ple.ngram_size")?;
        if hash.factors.len() != grams || hash.sizes.len() * row != c.width || t.dims[0] != row as u64 {
            return Err(bad("unsupported n-gram memory"));
        }
        let (table, wide) = (Arc::new(RowTable::new(s.file(&table)?, table, t.kind, row, rows)?), c.streams * c.width);
        let (b, taps) = (format!("blk.{at}.ple"), s.int("ple.conv_kernel")?);
        Ok(Some(Lookup {
            at,
            hash,
            table: RefCell::new(Ahead::new(table)?),
            key: self.matrix(&format!("{b}_key"), c.width, wide)?,
            value: self.matrix(&format!("{b}_value"), c.width, c.width)?,
            norms: [
                self.row(&format!("{b}_norm_query"), wide)?,
                self.row(&format!("{b}_norm_key"), wide)?,
                self.row(&format!("{b}_norm_conv"), wide)?,
            ],
            // Its taps are as far apart as an n-gram is long.
            taps: self.o.taps(&s.floats(&format!("{b}_conv1d.weight"), &[taps, wide])?, taps, grams, true)?,
        }))
    }
    fn drafter(&self) -> Result<Drafter<C>> {
        let (c, i) = (self.c, self.c.layers());
        let prefix = self.s.draft_prefix(i);
        let n = |what: &str| format!("blk.{i}.{prefix}.{what}");
        let joined = self.s.raw(&n("eh_proj.weight"), &[2 * c.width, c.width])?;
        // One matrix for the two halves of its input, so each half has its own columns.
        let half = |from: usize| self.o.mat(joined.columns(from..from + c.width)?.smaller()?);
        Ok(Drafter {
            token: half(0)?,
            hidden: half(c.width)?,
            norms: [self.row(&n("enorm"), c.width)?, self.row(&n("hnorm"), c.streams * c.width)?],
            block: self.block(i)?,
            head: self.residual(&n("hc_head"), false)?,
        })
    }
    fn experts(&self, ram: usize) -> Result<Experts> {
        let (s, r) = (self.s, &self.c.routing);
        let mut places = Vec::new();
        for i in 0..self.c.recurrent.len() {
            let of = |what: &str, a: usize, b: usize| s.stack(&format!("blk.{i}.ffn_{what}_exps.weight"), [a, b, r.per_layer]);
            let ((gate, g), (up, u), (down, d)) = (of("gate", r.latent, r.width)?, of("up", r.latent, r.width)?, of("down", r.width, r.latent)?);
            let form = Form::Gated { gate: g, up: u, down: d };
            places.extend(gate.into_iter().zip(up).zip(down).map(|((gate, up), down)| Place { runs: vec![gate, up, down], form }));
        }
        let files: Vec<&Path> = s.paths.iter().map(|p| p.as_path()).collect();
        Experts::open("qwen4", &files, places, *r, ram)
    }
}

impl<C: Compute> Qwen4<C> {
    pub fn open(path: impl AsRef<Path>, compute: C, options: Options) -> Result<Self> {
        let mut s = Shards::open(path)?;
        if s.architecture != "qwen4exp" {
            return Err(bad("not a Qwen 4 (qwen4exp) model"));
        }
        let mut c = Config::read(&s, options.formats)?;
        let has_draft_layer = c.drafts > 0 || options.head.is_some();
        if let Some(head) = &options.head {
            s.graft(head, c.layers())?;
            if c.drafts == 0 {
                c.recurrent.push(false);
                c.drafts = 1;
            }
        } else if !options.drafts {
            let layers = c.layers();
            c.recurrent.truncate(layers);
            c.drafts = 0;
        }
        let l = Loader { s: &s, o: &compute, c: &c, smaller: options.smaller, negated: negated(&s, &c)? };
        let (at, kind) = s.place("token_embd.weight", &[c.width, c.vocab])?;
        let mut experts = l.experts(options.ram)?;
        let m = Self {
            embedding: RowTable::new(s.file(&at)?, at, kind, c.width, c.vocab as u64)?,
            lookup: l.lookup()?,
            blocks: (0..c.layers()).map(|i| l.block(i)).collect::<Result<_>>()?,
            head: l.residual("output_hc", false)?,
            output: l.matrix("output", c.width, c.vocab)?,
            drafter: if c.drafts > 0 { Some(l.drafter()?) } else { None },
            has_draft_layer,
            experts: {
                compute.place(&mut experts, 0)?;
                RefCell::new(experts)
            },
            config: c,
            compute,
        };
        Ok(m)
    }

    fn mix(&self, m: &Mixer<C>, i: usize, x: &C::Row, n: u32, on: &mut Batch<C>, spans: &[Span]) -> Result<C::Row> {
        let (o, c) = (&self.compute, &self.config);
        match m {
            Mixer::Delta(r) => r.forward(o, x, n, i, on, spans),
            Mixer::Attention(s) => {
                let (at, a) = (Sequence::places(on, spans), &c.attention);
                let [q, k, index_q, v, index_k, gate] = o.mul_each([&s.q, &s.k, &s.index_q, &s.v, &s.index_k, &s.gate], x)?;
                let turned = |x: &C::Row, norm: &C::Row, width: u32| {
                    o.rotate(&o.rms_norm(x, norm, c.eps)?, width as usize, c.rope, &at)
                };
                let parts = Attention {
                    q: turned(&q, &s.norms[0], a.head)?,
                    k: turned(&k, &s.norms[1], a.head)?,
                    v,
                    index: Some(Index {
                        q: turned(&index_q, &s.index_norm, a.index_width)?,
                        k: index_k,
                        w: None,
                        pool: Some(&s.pool),
                    }),
                };
                let y = o.attend(a, parts, &mut Sequence::caches(on, i, spans))?;
                o.mul(&s.out, &o.gated(&y, &gate, n as usize)?)
            }
        }
    }
    /// One layer on the streams `x`. `i`: its place in the sequences.
    fn layer(&self, b: &Block<C>, i: usize, x: &mut C::Streams, n: u32, on: &mut Batch<C>, spans: &[Span], experts: &mut Experts) -> Result<()> {
        let o = &self.compute;
        let (input, strengths) = b.mixer.0.read(o, x)?;
        let mixer = if matches!(b.mixer.1, Mixer::Delta(_)) { "recurrence" } else { "attention" };
        let y = o.within(mixer, || self.mix(&b.mixer.1, i, &input, n, on, spans))?;
        b.mixer.0.write(o, x, strengths, &y)?;

        let (input, strengths) = b.experts.read(o, x)?;
        let unit = &b.shared;
        let [scores, gate, up, share] = o.within("router and dense inputs", || o.mul_each([&b.router, &unit.gate, &unit.up, &b.shared_gate], &input))?;
        let mut shared = None;
        let mut beside = || {
            shared = Some(o.within("dense feed-forward", || unit.join(o, &gate, &up))?);
            Ok(())
        };
        let y = o.within("experts", || o.experts(experts, b.layer, &[], &scores, &input, &mut beside))?;
        let y = o.add_gated(&y, &shared.ok_or_else(|| bad("experts ran alone"))?, &share, n as usize)?;
        b.experts.write(o, x, strengths, &y)
    }
    /// Adds what the memory has for the last tokens. `rows`: its rows for each token.
    fn recall(&self, l: &Lookup<C>, x: &mut C::Streams, rows: &[f32], on: &mut Batch<C>, spans: &[Span]) -> Result<()> {
        let (o, c) = (&self.compute, &self.config);
        let rows = o.row(rows)?;
        let per_stream = |x: &C::Row, gain: &C::Row| o.norm_streams(&o.from_rows(x, c.streams, c.width)?, gain, c.eps);
        let q = o.norm_streams(x, &l.norms[0], c.eps)?;
        let k = per_stream(&o.mul(&l.key, &rows)?, &l.norms[1])?;
        let y = o.matched(&q, &k, &o.mul(&l.value, &rows)?, c.streams, c.width)?;
        let before = o.convolve(&l.taps, &per_stream(&y, &l.norms[2])?, &mut Sequence::histories(on, self.blocks.len(), spans))?;
        o.write_all(x, &o.add(&y, &before)?, c.width)
    }
    fn scores_by(&self, head: &GatedResidual<C>, hidden: &C::Row, row: usize, n: usize) -> Result<C::Row> {
        let (o, c) = (&self.compute, &self.config);
        let wide = c.streams * c.width;
        let x = o.from_rows(&o.part(hidden, row * wide, n * wide)?, c.streams, c.width)?;
        o.mul(&self.output, &head.read(o, &x)?.0)
    }
}

impl<C: Compute> Qwen4<C> {
    /// What each layer of a sequence remembers.
    fn keeps(&self) -> Vec<Keeps<'_, C>> {
        let blocks = self.blocks.iter().map(|b| match &b.mixer.1 {
            Mixer::Delta(r) => Keeps::Delta(&r.w),
            Mixer::Attention(_) => Keeps::Attention(&self.config.attention),
        });
        blocks.chain(self.lookup.iter().map(|l| Keeps::History(&l.taps))).collect()
    }
}
impl<C: Compute> Decoder<C> for Qwen4<C> {
    fn compute(&self) -> &C {
        &self.compute
    }
    fn vocab(&self) -> usize {
        self.config.vocab
    }
    fn is_stop(&self, token: u32) -> bool {
        self.config.stop.contains(&token)
    }
    fn chat(&self) -> Chat {
        Chat {
            opening: Some("Reasoning effort is set to off."),
            results: ("", ""),
            result: ("<|im_start|>tool\n", "\n<|im_end|>\n"),
            tools: Tools::Blocks,
            assistant: ("<|im_start|>assistant\n<think></think>", "<|im_end|>\n"),
            reply: "<|im_start|>assistant\n<think></think>",
            images: self.config.images,
            ..Chat::IM
        }
    }
    fn experts(&self) -> Option<&RefCell<Experts>> {
        Some(&self.experts)
    }
    fn sequence_bytes(&self, capacity: u32) -> usize {
        Keeps::bytes(&self.keeps(), capacity)
    }
    fn sequence(&self, capacity: u32) -> Result<Sequence<C>> {
        Sequence::of(&self.compute, &self.keeps(), capacity, self.config.context)
    }
    fn embed(&self, ids: &[u32]) -> Result<Vec<f32>> {
        self.embedding.tokens(ids)
    }
    fn pass(&self, on: &mut Batch<C>, spans: &[Span], embedded: &[f32], experts: Option<&mut Experts>) -> Result<C::Row> {
        let experts = experts.ok_or_else(|| std::io::Error::other("missing routed experts"))?;
        let (o, c) = (&self.compute, &self.config);
        let n = (embedded.len() / c.width) as u32;
        if let Some(l) = &self.lookup {
            // The rows depend only on the tokens, so they can be on their way while the first layers run.
            l.table.borrow_mut().start(on.iter().flat_map(|(s, new)| l.hash.rows(s.text(), new)).collect());
        }
        let mut x = o.streams(&o.row(embedded)?, c.streams)?;
        for (i, b) in self.blocks.iter().enumerate() {
            if let Some(l) = self.lookup.as_ref().filter(|l| l.at == i) {
                let rows = l.table.borrow_mut().finish()?;
                self.recall(l, &mut x, &rows, on, spans)?;
            }
            self.layer(b, i, &mut x, n, on, spans, experts)?;
        }
        o.stream_rows(&x, c.width)
    }
    fn features(&self, hidden: &C::Row) -> Result<C::Row> {
        let (o, c) = (&self.compute, &self.config);
        Ok(self.head.read(o, &o.from_rows(hidden, c.streams, c.width)?)?.0)
    }
    fn scores(&self, hidden: &C::Row, row: usize, n: usize) -> Result<C::Row> {
        self.scores_by(&self.head, hidden, row, n)
    }
    fn drafting(&self) -> Option<&dyn Drafting<C>> {
        self.drafter.as_ref().map(|_| self as _)
    }
    fn has_draft_layer(&self) -> bool {
        self.has_draft_layer
    }
}

impl<C: Compute> Drafting<C> for Qwen4<C> {
    fn width(&self) -> usize {
        self.config.streams * self.config.width
    }
    fn sequence_bytes(&self, capacity: u32) -> usize {
        self.config.attention.bytes(capacity)
    }
    fn sequence(&self, o: &C, capacity: u32) -> Result<Sequence<C>> {
        Sequence::of(o, &[Keeps::Attention(&self.config.attention)], capacity, self.config.context)
    }
    fn read(&self, o: &C, s: &mut Sequence<C>, hidden: &C::Row, next: &[u32]) -> Result<C::Row> {
        let c = &self.config;
        let d = self.drafter.as_ref().ok_or_else(|| bad("the model has no draft network"))?;
        let token = o.rms_norm(&o.row(&self.embed(next)?)?, &d.norms[0], c.eps)?;
        let token = o.streams(&o.mul(&d.token, &token)?, c.streams)?;
        let hidden = o.norm_streams(&o.from_rows(hidden, c.streams, c.width)?, &d.norms[1], c.eps)?;
        // Each stream goes through the same matrix, as a row of its own.
        let mut x = token;
        o.write_all(&mut x, &o.mul(&d.hidden, &hidden)?, c.width)?;
        s.advance(o, next, |on, spans| {
            self.layer(&d.block, 0, &mut x, next.len() as u32, on, spans, &mut self.experts.borrow_mut())
        })?;
        o.stream_rows(&x, c.width)
    }
    fn logits(&self, hidden: &C::Row, row: usize) -> Result<C::Row> {
        let d = self.drafter.as_ref().ok_or_else(|| bad("the model has no draft network"))?;
        self.scores_by(&d.head, hidden, row, 1)
    }
}
