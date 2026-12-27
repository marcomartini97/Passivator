//! Dense and routed Qwen3 GGUF adapter. Model names and shape decisions stay here.
use crate::{
    generation::CausalModel,
    gguf::{self, Metadata, Tensor},
    gpu::*,
};
use std::{
    collections::HashMap,
    io::{self, Read, Seek},
    rc::Rc,
};

enum Ffn {
    Dense(FeedForward),
    Routed(Experts),
    Paged(PagedExperts),
}
impl Layer for Ffn {
    fn forward(&self, e: &Engine, x: &Vector) -> io::Result<Vector> {
        match self {
            Self::Dense(m) => m.forward(e, x),
            Self::Routed(m) => m.forward(e, x),
            Self::Paged(m) => m.forward(e, x),
        }
    }
}
struct Block {
    decoder: DecoderBlock<Ffn>,
    norm: QueryKeyNorm,
}
pub struct Qwen3 {
    engine: Engine,
    embedding: Linear,
    output: Linear,
    final_norm: RmsNorm,
    blocks: Vec<Block>,
    width: usize,
    kv_heads: u32,
    context: u32,
    metadata: Metadata,
    identity: Rc<()>,
}
pub struct Sequence {
    processor: Option<Processor>,
    owner: Rc<()>,
    caches: Vec<KvCache>,
}
impl Sequence {
    pub fn reset(&mut self) {
        self.processor = None;
        for cache in &mut self.caches {
            cache.reset();
        }
    }
    pub fn position(&self) -> u32 {
        self.caches[0].tokens()
    }
}
fn ensure(ok: bool, what: &str) -> io::Result<()> {
    if ok {
        Ok(())
    } else {
        Err(io::Error::other(format!(
            "invalid or unsupported Qwen3 {what}"
        )))
    }
}
/// Rotated weights need a rotated input, which these layers do not compute.
fn ensure_plain(model: &gguf::Model) -> io::Result<()> {
    let rotated = model.tensors.iter().find(|t| model.rotation(t).is_some());
    rotated.map_or(Ok(()), |t| {
        ensure(false, &format!("rotated tensor {}", t.name))
    })
}
impl Qwen3 {
    pub fn load(engine: &Engine, file: impl Read + Seek) -> io::Result<Self> {
        Self::load_inner(engine, file, None, engine.available_bytes()?)
    }
    /// Automatically page stacked MoE weights if they exceed the weight budget.
    pub fn open(
        engine: &Engine,
        path: impl AsRef<std::path::Path>,
        budget: u64,
    ) -> io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let backing = file.try_clone()?;
        Self::load_inner(
            engine,
            io::BufReader::new(file),
            Some(backing),
            budget.min(engine.available_bytes()?),
        )
    }
    fn load_inner(
        engine: &Engine,
        mut file: impl Read + Seek,
        backing: Option<std::fs::File>,
        budget: u64,
    ) -> io::Result<Self> {
        let (directory, metadata) = gguf::read_with_metadata(&mut file)?;
        let arch = directory.architecture.as_deref().unwrap_or("");
        ensure(
            matches!(arch, "qwen3" | "qwen3moe"),
            "architecture (expected qwen3 or qwen3moe)",
        )?;
        ensure_plain(&directory)?;
        let routed = arch == "qwen3moe";
        let number = |key: &str| {
            metadata
                .integers
                .get(&format!("{arch}.{key}"))
                .copied()
                .filter(|&v| v > 0)
                .ok_or_else(|| io::Error::other(format!("missing or zero qwen3.{key}")))
        };
        let count = number("block_count")?;
        let hidden = number("embedding_length")? as usize;
        let intermediate = number(if routed {
            "expert_feed_forward_length"
        } else {
            "feed_forward_length"
        })? as usize;
        let (experts, used) = if routed {
            (
                number("expert_count")? as usize,
                number("expert_used_count")?,
            )
        } else {
            (0, 0)
        };
        let heads = number("attention.head_count")?;
        let kv_heads = number("attention.head_count_kv")?;
        let context = number("context_length")?;
        ensure(
            heads.is_multiple_of(kv_heads) && count <= 4096,
            "head or block count",
        )?;
        let tensors: HashMap<&str, &Tensor> = directory
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t))
            .collect();
        let get = |name: &str| {
            tensors
                .get(name)
                .copied()
                .ok_or_else(|| io::Error::other(format!("missing tensor {name}")))
        };
        let width = get("blk.0.attn_q_norm.weight")?.dims[0] as usize;
        ensure(
            (2..=256).contains(&width) && width.is_multiple_of(2),
            "head width",
        )?;
        for key in [
            "attention.key_length",
            "attention.value_length",
            "rope.dimension_count",
        ] {
            if let Some(&v) = metadata.integers.get(&format!("{arch}.{key}")) {
                ensure(v as usize == width, key)?;
            }
        }
        ensure(
            !metadata
                .integers
                .contains_key(&format!("{arch}.attention.sliding_window"))
                && !tensors.contains_key("rope_freqs.weight"),
            "attention or scaled RoPE variant",
        )?;
        let eps = *metadata
            .floats
            .get(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .ok_or_else(|| io::Error::other("missing Qwen3 RMS epsilon"))?;
        let base = *metadata
            .floats
            .get(&format!("{arch}.rope.freq_base"))
            .ok_or_else(|| io::Error::other("missing Qwen3 RoPE base"))?;
        ensure(
            eps.is_finite() && eps > 0. && base.is_finite() && base > 1.,
            "normalization or rotary parameters",
        )?;
        let vocab = *get("token_embd.weight")?
            .dims
            .get(1)
            .ok_or_else(|| io::Error::other("invalid embedding rank"))?
            as usize;
        ensure(vocab <= 1 << 24, "vocabulary size")?;
        let q = width * heads as usize;
        let kv = width * kv_heads as usize;
        let bytes = directory.tensors.iter().map(|t| t.bytes).sum::<u64>();
        let cache = if routed && bytes > budget {
            let fixed = directory
                .tensors
                .iter()
                .filter(|t| !t.name.ends_with("_exps.weight"))
                .map(|t| t.bytes)
                .sum::<u64>();
            let remaining = budget
                .checked_sub(fixed)
                .ok_or_else(|| io::Error::other("non-expert weights exceed VRAM budget"))?;
            let file =
                backing.ok_or_else(|| io::Error::other("file-backed expert paging required"))?;
            Some(ExpertCache::new(file, remaining))
        } else {
            ensure(bytes <= budget, "weight size for available VRAM")?;
            None
        };
        let frequencies: Vec<_> = (0..width / 2)
            .map(|i| base.powf(-2. * i as f32 / width as f32))
            .collect();
        let freq = engine.upload(&frequencies)?;
        let mut load = |name: &str, dims: &[u64]| {
            let t = get(name)?;
            ensure(t.dims == dims, name)?;
            engine.load(&mut file, t)
        };
        let table = load("token_embd.weight", &[hidden as u64, vocab as u64])?;
        let output = if tensors.contains_key("output.weight") {
            load("output.weight", &[hidden as u64, vocab as u64])?
        } else {
            table.clone()
        };
        let final_norm = RmsNorm {
            gain: load("output_norm.weight", &[hidden as u64])?.as_f32()?,
            epsilon: eps,
        };
        let mut blocks = Vec::new();
        for i in 0..count {
            let mut norm = |name: &str, n: usize| -> io::Result<RmsNorm> {
                Ok(RmsNorm {
                    gain: load(&format!("blk.{i}.{name}.weight"), &[n as u64])?.as_f32()?,
                    epsilon: eps,
                })
            };
            let before_attention = norm("attn_norm", hidden)?;
            let before_ffn = norm("ffn_norm", hidden)?;
            let norm = QueryKeyNorm {
                query: norm("attn_q_norm", width)?,
                key: norm("attn_k_norm", width)?,
            };
            let mut proj = |name: &str, n: usize, m: usize| {
                Linear::new(load(
                    &format!("blk.{i}.{name}.weight"),
                    &[n as u64, m as u64],
                )?)
            };
            let attention = SelfAttention {
                query: proj("attn_q", hidden, q)?,
                key: proj("attn_k", hidden, kv)?,
                value: proj("attn_v", hidden, kv)?,
                output: proj("attn_output", q, hidden)?,
                frequencies: Some(freq.clone()),
            };
            let ffn = if routed {
                let router = proj("ffn_gate_inp", hidden, experts)?;
                if let Some(cache) = &cache {
                    let bank = |key: &str| get(&format!("blk.{i}.ffn_{key}_exps.weight"));
                    let banks = [bank("gate")?, bank("up")?, bank("down")?];
                    ensure(
                        banks[0].dims.get(1) == Some(&(intermediate as u64)),
                        "expert width",
                    )?;
                    Ffn::Paged(PagedExperts::new(cache.clone(), router, used, banks)?)
                } else {
                    let mut bank = |key: &str, n: usize, m: usize| {
                        load(
                            &format!("blk.{i}.ffn_{key}_exps.weight"),
                            &[n as u64, m as u64, experts as u64],
                        )
                    };
                    Ffn::Routed(Experts::new(
                        router,
                        bank("gate", hidden, intermediate)?,
                        bank("up", hidden, intermediate)?,
                        bank("down", intermediate, hidden)?,
                        used,
                    )?)
                }
            } else {
                Ffn::Dense(FeedForward::new(
                    proj("ffn_gate", hidden, intermediate)?,
                    proj("ffn_up", hidden, intermediate)?,
                    proj("ffn_down", intermediate, hidden)?,
                )?)
            };
            blocks.push(Block {
                decoder: DecoderBlock {
                    before_attention,
                    before_ffn,
                    attention,
                    ffn,
                },
                norm,
            });
        }
        Ok(Self {
            engine: engine.clone(),
            embedding: Linear::new(table)?,
            output: Linear::new(output)?,
            final_norm,
            blocks,
            width,
            kv_heads,
            context,
            metadata,
            identity: Rc::new(()),
        })
    }
    /// Decode byte-level vocabulary pieces together so UTF-8 can span tokens.
    /// The CLI escapes control characters when displaying this string.
    pub fn decode(&self, tokens: &[u32]) -> Option<String> {
        if self.metadata.tokens.is_empty() {
            return None;
        }
        let escaped: Vec<_> = (0..=255u8)
            .filter(|v| !matches!(v,33..=126|161..=172|174..=255))
            .collect();
        let mut bytes = Vec::new();
        for &id in tokens {
            let piece = self.metadata.tokens.get(id as usize)?;
            for ch in piece.chars() {
                match ch as u32 {
                    n @ 0..=255 => bytes.push(n as u8),
                    n if ((n - 256) as usize) < escaped.len() => {
                        bytes.push(escaped[(n - 256) as usize])
                    }
                    _ => bytes.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes()),
                }
            }
        }
        Some(String::from_utf8_lossy(&bytes).into_owned())
    }
    fn advance(&self, state: &mut Sequence, token: u32) -> io::Result<Vector> {
        let e = &self.engine;
        let mut x = self.embedding.embedding(e, token)?;
        for (layer, cache) in self.blocks.iter().zip(&mut state.caches) {
            x = layer.decoder.step_with(
                cache,
                &x,
                AttentionOptions {
                    norm: Some(&layer.norm),
                    rotary: RotaryLayout::SplitHalf,
                },
            )?;
        }
        Ok(x)
    }
    pub fn tokenizer(&self) -> io::Result<crate::tokenizer::Tokenizer> {
        crate::tokenizer::Tokenizer::new(&self.metadata)
    }
    pub fn context(&self) -> u32 {
        self.context
    }
    pub fn embedding(&self, tokens: &[u32]) -> io::Result<Vec<f32>> {
        let mut state = self.sequence(u32::try_from(tokens.len()).map_err(io::Error::other)?)?;
        let mut last = None;
        for &token in tokens {
            last = Some(self.advance(&mut state, token)?);
        }
        self.engine.download(&self.final_norm.forward(
            &self.engine,
            &last.ok_or_else(|| io::Error::other("empty prompt"))?,
        )?)
    }
    pub fn vocabulary(&self) -> &[String] {
        &self.metadata.tokens
    }
}
impl CausalModel for Qwen3 {
    type Sequence = Sequence;
    fn sequence(&self, capacity: u32) -> io::Result<Sequence> {
        ensure(
            capacity > 0 && capacity <= self.context,
            "requested sequence capacity",
        )?;
        let caches = self
            .blocks
            .iter()
            .map(|_| self.engine.kv_cache(self.kv_heads, self.width, capacity))
            .collect::<io::Result<_>>()?;
        Ok(Sequence {
            processor: None,
            owner: self.identity.clone(),
            caches,
        })
    }
    fn configure(&self, state: &mut Sequence, options: &Filters) -> io::Result<()> {
        ensure(Rc::ptr_eq(&self.identity, &state.owner), "sequence owner")?;
        state.processor = if options == &Filters::default() {
            None
        } else {
            Some(Processor::new(
                &self.engine,
                self.output.output_width(),
                options,
            )?)
        };
        Ok(())
    }
    fn is_stop(&self, token: u32) -> bool {
        ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"]
            .iter()
            .any(|k| self.metadata.integers.get(*k) == Some(&token))
    }
    fn step(
        &self,
        state: &mut Sequence,
        token: u32,
        sampling: Option<Sampling>,
    ) -> io::Result<Option<u32>> {
        ensure(Rc::ptr_eq(&self.identity, &state.owner), "sequence owner")?;
        let e = &self.engine;
        let start = state.position();
        ensure(start < state.caches[0].capacity(), "sequence length")?;
        let result = (|| {
            let x = self.advance(state, token)?;
            if let Some(mode) = sampling {
                let normalized = self.final_norm.forward(e, &x)?;
                let logits = self.output.forward(e, &normalized)?;
                return match &mut state.processor {
                    Some(p) => p.sample(e, logits, mode),
                    None => e.sample(&logits, mode),
                }
                .map(Some);
            }
            Ok(None)
        })();
        if result.is_err() {
            for cache in &mut state.caches {
                cache.rewind(start);
            }
        }
        result
    }
}

#[cfg(test)]
#[path = "qwen3_checks.rs"]
mod checks;
