//! LFM3: short convolutions and attention in turn, on one residual stream, without experts. Every other attention layer
//! sees only the last tokens.
use crate::{
    cpu::kv::Format,
    engine::{
        compute::{Attention, AttentionShape, Batch, Compute, Decoder, GatedUnit, Keeps, Rope, Sequence, bad},
        rows::Span,
    },
    experts::routed::Experts,
    rows::RowTable,
    shards::Shards,
    tokenizer::{Chat, Tools},
};
use std::{
    io::Result,
    path::Path,
};

pub struct Config {
    pub width: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub context: u32,
    pub eps: f32,
    pub stop: u32,
    pub taps: usize,
    /// None for a convolution.
    pub layers: Vec<Option<(AttentionShape, Rope)>>,
}
impl Config {
    fn read(s: &Shards, formats: (Format, Format)) -> Result<Self> {
        if s.architecture != "lfm3" {
            return Err(bad("not an LFM3 model"));
        }
        let small = |key: &str| u32::try_from(s.int(key)?).map_err(|_| bad("a number of the configuration is too large"));
        if s.int("use_sandwich_norm")? != 1 || s.int("conv_bias")? != 0 || s.int("tie_word_embeddings")? != 1 {
            return Err(bad("an LFM3 model with other norms, biases or a head of its own"));
        }
        let head = small("head_dim")?;
        let attention = |kind: &str, window: u32| {
            let key = |k: &str| format!("rope_parameters.{kind}.{k}");
            if s.names(&key("rope_type"))? != ["default"] {
                return Err(bad("unknown rotary positions"));
            }
            let part = s.real(&key("partial_rotary_factor")).unwrap_or(1.0);
            if !(0.0..=1.0).contains(&part) || head == 0 || !head.is_multiple_of(2) {
                return Err(bad("invalid rotary positions"));
            }
            let rope = Rope { dims: head, pairs: (part * head as f32) as u32 / 2, base: s.real(&key("rope_theta"))?, sides: (0, 0) };
            let shape = AttentionShape::dense(small("num_attention_heads")?, small("num_key_value_heads")?, head, window, formats);
            if shape.fits() { Ok(Some((shape, rope))) } else { Err(bad("attention heads do not fit each other")) }
        };
        let layer = |kind: &String| match kind.as_str() {
            "conv" => Ok(None),
            "full_attention" => attention(kind, u32::MAX),
            "sliding_attention" => attention(kind, small("sliding_window")?),
            _ => Err(bad("unknown layer type")),
        };
        let c = Self {
            width: s.int("hidden_size")?,
            ffn: s.int("intermediate_size")?,
            vocab: s.int("vocab_size")?,
            context: small("max_position_embeddings")?,
            eps: s.real("norm_eps")?,
            stop: small("eos_token_id")?,
            taps: s.int("conv_L_cache")?,
            layers: s.names("layer_types")?.iter().map(layer).collect::<Result<_>>()?,
        };
        if c.layers.len() != s.int("num_hidden_layers")? || c.layers.is_empty() || c.taps < 2 || c.width == 0 || c.vocab == 0 {
            return Err(bad("invalid LFM3 configuration"));
        }
        Ok(c)
    }
}

enum Mixer<C: Compute> {
    /// The gate, the factor and the input of the convolution.
    Convolution { parts: [C::Mat; 3], taps: C::Taps, out: C::Mat },
    Attention { parts: [C::Mat; 4], norms: [C::Row; 2], out: C::Mat, shape: AttentionShape, rope: Rope },
}
struct Block<C: Compute> {
    mixer: Mixer<C>,
    ffn: GatedUnit<C>,
    /// Before and after the mixer, then the same for the feed-forward unit.
    norms: [C::Row; 4],
}
pub struct Lfm3<C: Compute> {
    pub config: Config,
    pub compute: C,
    embedding: RowTable,
    blocks: Vec<Block<C>>,
    norm: C::Row,
    head: C::Mat,
}

impl<C: Compute> Lfm3<C> {
    /// `formats`: how keys and values are kept.
    pub fn open(path: impl AsRef<Path>, compute: C, formats: (Format, Format)) -> Result<Self> {
        let path = path.as_ref();
        let s = if path.is_dir() { Shards::bare(path)? } else { Shards::open(path)? };
        let c = Config::read(&s, formats)?;
        let row = |name: String, n: usize| compute.row(&s.floats(&name, &[n])?);
        let blocks = c.layers.iter().enumerate().map(|(i, kind)| {
            let (b, w) = (format!("model.layers.{i}"), c.width);
            let mat = |name: &str, cols: usize, rows: usize| compute.mat(s.raw(&format!("{b}.{name}.weight"), &[cols, rows])?);
            let norm = |name: &str| row(format!("{b}.{name}.weight"), w);
            let mixer = match *kind {
                None => {
                    let all = s.raw(&format!("{b}.conv.in_proj.weight"), &[w, 3 * w])?;
                    let part = |i: usize| compute.mat(all.rows(i * w, w)?);
                    let taps = s.floats(&format!("{b}.conv.conv.weight"), &[c.taps, 1, w])?;
                    Mixer::Convolution {
                        parts: [part(0)?, part(1)?, part(2)?],
                        taps: compute.taps(&taps, c.taps, 1, false)?,
                        out: mat("conv.out_proj", w, w)?,
                    }
                }
                Some((shape, rope)) => {
                    let (heads, kv, head) = (shape.heads as usize, shape.kv_heads as usize, shape.head as usize);
                    let of = |name: &str, rows: usize| mat(&format!("self_attn.{name}_proj"), w, rows);
                    let norm = |name: &str| row(format!("{b}.self_attn.{name}_norm.weight"), head);
                    Mixer::Attention {
                        parts: [of("q", heads * head)?, of("k", kv * head)?, of("v", kv * head)?, of("gate", heads)?],
                        norms: [norm("q")?, norm("k")?],
                        out: mat("self_attn.o_proj", heads * head, w)?,
                        shape,
                        rope,
                    }
                }
            };
            let ffn = GatedUnit {
                gate: mat("feed_forward.w1", w, c.ffn)?,
                up: mat("feed_forward.w3", w, c.ffn)?,
                down: mat("feed_forward.w2", c.ffn, w)?,
            };
            let norms = [norm("operator_norm")?, norm("post_operator_norm")?, norm("ffn_norm")?, norm("post_ffn_norm")?];
            Ok(Block { mixer, ffn, norms })
        });
        let blocks = blocks.collect::<Result<_>>()?;
        let (name, dims) = ("model.embed_tokens.weight", [c.width, c.vocab]);
        Ok(Self {
            embedding: s.table(name, dims)?,
            blocks,
            norm: row("model.embedding_norm.weight".into(), c.width)?,
            head: compute.mat(s.raw(name, &dims)?)?,
            config: c,
            compute,
        })
    }

    fn keeps(&self) -> Vec<Keeps<'_, C>> {
        self.blocks
            .iter()
            .map(|b| match &b.mixer {
                Mixer::Convolution { taps, .. } => Keeps::History(taps),
                Mixer::Attention { shape, .. } => Keeps::Attention(shape),
            })
            .collect()
    }
    fn mix(&self, m: &Mixer<C>, i: usize, x: &C::Row, on: &mut Batch<C>, spans: &[Span]) -> Result<C::Row> {
        let o = &self.compute;
        match m {
            Mixer::Convolution { parts: [gate, factor, input], taps, out } => o.within("convolution", || {
                let [gate, factor, input] = o.mul_each([gate, factor, input], x)?;
                let y = o.convolve(taps, &o.times(&gate, &input)?, &mut Sequence::histories(on, i, spans))?;
                o.mul(out, &o.times(&factor, &y)?)
            }),
            Mixer::Attention { parts: [q, k, v, gate], norms, out, shape, rope } => o.within("attention", || {
                let at = Sequence::places(on, spans);
                let [q, k, v, gate] = o.mul_each([q, k, v, gate], x)?;
                let turned = |x: &C::Row, norm| o.rotate(&o.rms_norm(x, norm, self.config.eps)?, shape.head as usize, *rope, &at);
                let x = Attention { q: turned(&q, &norms[0])?, k: turned(&k, &norms[1])?, v, index: None };
                let y = o.attend(shape, x, &mut Sequence::caches(on, i, spans))?;
                // A gate for each head.
                o.mul(out, &o.gated(&y, &gate, at.len())?)
            }),
        }
    }
}

impl<C: Compute> Decoder<C> for Lfm3<C> {
    fn compute(&self) -> &C {
        &self.compute
    }
    fn vocab(&self) -> usize {
        self.config.vocab
    }
    fn is_stop(&self, token: u32) -> bool {
        token == self.config.stop
    }
    fn chat(&self) -> Chat {
        Chat {
            start: "<|startoftext|>",
            results: ("", ""),
            result: ("<|im_start|>tool\n<tool_response>\n", "\n</tool_response><|im_end|>\n"),
            tools: Tools::Bare,
            reply: "<|im_start|>assistant\n",
            // It thinks or it does not. How much, it cannot be told.
            efforts: &[("high", ""), ("medium", ""), ("low", ""), ("none", "")],
            thoughts: Some(("<think>", "</think>")),
            thinks: true,
            ..Chat::IM
        }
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
    fn pass(&self, on: &mut Batch<C>, spans: &[Span], embedded: &[f32], _: Option<&mut Experts>) -> Result<C::Row> {
        let (o, eps) = (&self.compute, self.config.eps);
        let mut x = o.row(embedded)?;
        for (i, b) in self.blocks.iter().enumerate() {
            let y = self.mix(&b.mixer, i, &o.rms_norm(&x, &b.norms[0], eps)?, on, spans)?;
            x = o.add(&o.rms_norm(&y, &b.norms[1], eps)?, &x)?;
            let y = o.rms_norm(&x, &b.norms[2], eps)?;
            let y = o.within("dense feed-forward", || b.ffn.forward(o, &y))?;
            x = o.add(&o.rms_norm(&y, &b.norms[3], eps)?, &x)?;
        }
        o.rms_norm(&x, &self.norm, eps)
    }
    fn scores(&self, hidden: &C::Row, row: usize, n: usize) -> Result<C::Row> {
        let w = self.config.width;
        self.compute.within("output", || self.compute.mul(&self.head, &self.compute.part(hidden, row * w, n * w)?))
    }
}

#[cfg(test)]
mod tests;
