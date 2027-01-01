//! The two kinds of file that NemoChonk comes in. A Basalt pack names a tensor after its place in the layer pattern
//! and stores gates before their sigmoid. A GGUF file numbers blocks and stores the finished gates. The names here are
//! the pack's.
use super::{Config, bad};
use crate::{
    basalt::{self, Pack, Value},
    cpu::ops::sigmoid,
    engine::{
        compute::{AttentionShape, Raw, TAPS},
        rows::DeltaShape,
    },
    experts::{
        host::Matrix,
        routed::{Experts, Form, Place, Routing},
    },
    gguf::Tensor,
    quant::exl3::{Exl3Slice, k2_from_type_id, trellis_bytes},
    rows::RowTable,
    shards::Shards,
};
use std::{
    collections::HashMap,
    fs::File,
    io::Result,
    path::{Path, PathBuf},
};

pub(super) enum Files {
    Pack { pack: Box<Pack>, at: HashMap<String, (usize, Tensor)>, paths: Vec<PathBuf>, forget: f32 },
    Gguf { s: Box<Shards>, names: Names, delta: DeltaShape },
}
/// What the names of a GGUF file depend on.
pub(super) struct Names {
    pattern: String,
    /// The block that is the draft layer, and its sub-prefix (`nextn` or `mtp`).
    draft: Option<(usize, &'static str)>,
}

const GGUF_NAMES: [(&str, &str); 41] = [
    ("eh_proj", "nextn.eh_proj.weight"),
    ("enorm", "nextn.enorm.weight"),
    ("hnorm", "nextn.hnorm.weight"),
    ("norm", "nextn.shared_head_norm.weight"),
    ("readout", "hc_head_read.weight"),
    ("output", "output.weight"),
    ("output_norm", "output_norm.weight"),
    ("token_embd", "token_embd.weight"),
    ("attn_read", "hc_attn_read.weight"),
    ("attn_write", "hc_attn_write.weight"),
    ("attn_norm", "attn_norm.weight"),
    ("ffn_read", "hc_ffn_read.weight"),
    ("ffn_write", "hc_ffn_write.weight"),
    ("ffn_norm", "ffn_norm.weight"),
    ("ffn_up", "ffn_up.weight"),
    ("ffn_down", "ffn_down.weight"),
    ("shexp_up", "ffn_up_shexp.weight"),
    ("shexp_down", "ffn_down_shexp.weight"),
    ("moe_read", "hc_moe_read.weight"),
    ("moe_norm", "ffn_pre_exp_norm.weight"),
    ("moe_router", "ffn_gate_inp.weight"),
    ("moe_router_bias", "exp_probs_b.bias"),
    ("moe_lat_down", "ffn_latent_down.weight"),
    ("moe_lat_norm", "ffn_routed_norm.weight"),
    ("moe_lat_up", "ffn_latent_up.weight"),
    ("gdp_in.0", "attn_q.weight"),
    ("gdp_in.1", "attn_k.weight"),
    ("gdp_in.2", "attn_v.weight"),
    ("gdp_in.3", "attn_gate.weight"),
    ("gdp_out", "attn_output.weight"),
    ("gdp_dt_bias", "ssm_dt.bias"),
    ("gdp_norm", "ssm_norm.weight"),
    ("attn_qkv.0", "attn_q.weight"),
    ("attn_qkv.1", "attn_k.weight"),
    ("attn_qkv.2", "attn_v.weight"),
    ("attn_out", "attn_output.weight"),
    ("idx_q", "indexer.attn_q_b.weight"),
    ("idx_q_norm", "indexer.q_norm.weight"),
    ("idx_q_norm_b", "indexer.q_norm.bias"),
    ("idx_k_norm", "indexer.k_norm.weight"),
    ("idx_k_norm_b", "indexer.k_norm.bias"),
];

impl Names {
    /// The GGUF name of a tensor of the pack.
    fn of(&self, name: &str) -> Result<String> {
        let (block, what, draft_prefix) = match name.strip_prefix("blk.").and_then(|n| n.split_once('.')) {
            Some((i, what)) => {
                let i: usize = i.parse().map_err(|_| bad("invalid block"))?;
                let mixers = self.pattern.chars().take(i + 1).filter(|k| matches!(k, 'M' | '*')).count();
                (format!("blk.{}.", mixers.checked_sub(1).ok_or_else(|| bad("invalid block"))?), what, None)
            }
            None => match name.strip_prefix("mtp.") {
                Some(what) => {
                    let (b, prefix) = self.draft.ok_or_else(|| bad("no draft layer"))?;
                    (format!("blk.{b}."), what, Some(prefix))
                }
                None => (String::new(), name, None),
            },
        };
        let what = GGUF_NAMES.iter().find(|n| n.0 == what).map(|n| n.1);
        let what = what.ok_or_else(|| bad(format!("no GGUF name for {name}")))?;
        let what = match (draft_prefix, what.strip_prefix("nextn.")) {
            (Some(prefix), Some(rest)) if prefix != "nextn" => format!("{prefix}.{rest}"),
            _ => what.to_string(),
        };
        Ok(block + &what)
    }
}

impl Files {
    pub fn open(path: &Path) -> Result<(Self, Config)> {
        if path.extension().is_some_and(|e| e == "gguf") {
            let s = Box::new(Shards::open(path)?);
            if s.architecture != "nemochonk" {
                return Err(bad("not a NemoChonk model"));
            }
            let c = gguf_config(&s)?;
            let draft = s.draft_block().map(|b| (b, s.draft_prefix(b)));
            let names = Names { pattern: c.pattern.clone(), draft };
            return Ok((Self::Gguf { names, delta: c.delta, s }, c));
        }
        let pack = Box::new(Pack::open(path)?);
        if pack.architecture.as_deref() != Some("mistral5") {
            return Err(bad("not a NemoChonk (mistral5) pack"));
        }
        let (c, forget) = pack_config(&pack)?;
        Ok((Self::pack(path, pack, forget)?, c))
    }
    /// A file whose draft layer is for a model with this configuration. It can be a whole model, and in the other format.
    pub fn head(path: &Path, c: &Config) -> Result<Self> {
        if path.extension().is_some_and(|e| e == "gguf") {
            let s = Box::new(Shards::open(path)?);
            let b = s.head_for("nemochonk", path)?;
            let draft = Some((b, s.draft_prefix(b)));
            return Ok(Self::Gguf { names: Names { pattern: c.pattern.clone(), draft }, delta: c.delta, s });
        }
        let pack = Box::new(Pack::open(path)?);
        if pack.architecture.as_deref() != Some("mistral5") {
            return Err(bad(format!("{} is not for NemoChonk", path.display())));
        }
        // The draft layer has a plain residual, which forgets nothing.
        let l = Self::pack(path, pack, 0.0)?;
        if l.has("mtp.eh_proj") { Ok(l) } else { Err(bad(format!("{} has no draft layer", path.display()))) }
    }
    fn pack(path: &Path, pack: Box<Pack>, forget: f32) -> Result<Self> {
        let at = |e: &basalt::Entry| {
            let t = &e.tensor;
            (t.name.clone(), (e.part, Tensor { name: t.name.clone(), dims: t.dims.clone(), ..*t }))
        };
        let at = pack.tensors.iter().map(at).collect();
        let mut paths = vec![path.to_path_buf()];
        for i in 1..=pack.header.part_bytes.len() {
            paths.push(basalt::part_path(path, i)?);
        }
        Ok(Self::Pack { pack, at, paths, forget })
    }

    pub fn raw(&mut self, name: &str, dims: &[usize]) -> Result<Raw> {
        match self {
            Self::Pack { pack, at, .. } => {
                let (part, t) = at.get(name).ok_or_else(|| bad(format!("pack has no {name}")))?;
                if !t.dims.iter().map(|&d| d as usize).eq(dims.iter().copied()) {
                    return Err(bad(format!("{name} is {:?}, expected {dims:?}", t.dims)));
                }
                Ok(Raw { kind: t.kind, dims: t.dims.clone(), data: pack.read_at(*part, t.offset, t.bytes)? })
            }
            Self::Gguf { s, names, .. } => s.raw(&names.of(name)?, dims),
        }
    }
    pub fn floats(&mut self, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
        self.raw(name, dims)?.floats()
    }
    /// Rows of a matrix whose number the metadata does not have.
    pub fn count(&self, name: &str) -> Result<usize> {
        let dims = match self {
            Self::Pack { at, .. } => at.get(name).map(|t| t.1.dims.clone()),
            Self::Gguf { s, names, .. } => Some(s.place_of(&names.of(name)?)?.1.dims.clone()),
        };
        dims.and_then(|d| d.get(1).copied()).map(|n| n as usize).ok_or_else(|| bad(format!("model has no {name}")))
    }

    /// The factors with which a sublayer reads the streams.
    pub fn reads(&mut self, name: &str, streams: usize) -> Result<Vec<f32>> {
        if streams == 1 {
            // The draft layer has a plain residual.
            return Ok(vec![1.0]);
        }
        let x = self.floats(name, &[streams])?;
        Ok(if matches!(self, Self::Pack { .. }) { x.into_iter().map(sigmoid).collect() } else { x })
    }
    /// The factors with which an update goes into the streams, then what they keep. `name`: `blk.0.attn`
    pub fn writes(&mut self, name: &str, n: usize) -> Result<Vec<f32>> {
        if n == 1 {
            return Ok(vec![1.0; 2]);
        }
        let mut write = self.floats(&format!("{name}_write"), &[n])?;
        let keep = match self {
            Self::Pack { forget, .. } => {
                let forget = *forget;
                write.iter_mut().for_each(|w| *w = 2.0 * sigmoid(*w));
                self.floats(&format!("{name}_retain"), &[n])?.into_iter().map(|r| 1.0 - forget * sigmoid(-r)).collect()
            }
            Self::Gguf { s, names, .. } => {
                let name = names.of(&format!("{name}_write"))?.replace("_write", "_mix");
                let mix = s.floats(&name, &[n, n])?;
                if (0..n * n).any(|i| i % (n + 1) != 0 && mix[i] != 0.0) {
                    return Err(bad("streams that mix are not supported"));
                }
                (0..n).map(|i| mix[i * (n + 1)]).collect::<Vec<_>>()
            }
        };
        write.extend(keep);
        Ok(write)
    }

    /// Keys, values and rates of the recurrent mixers are [head][step] here. GGUF files have [step][head].
    fn by_head(d: &DeltaShape, width: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
        let (heads, steps) = (d.heads as usize, d.steps as usize);
        (0..heads * steps).map(move |i| (i % steps * heads + i / steps) * width).map(move |at| at..at + width)
    }
    /// Projection `part` to queries, keys, values or the gate.
    pub fn delta_input(&mut self, b: &str, part: usize, dims: &[usize]) -> Result<Raw> {
        let x = self.raw(&format!("{b}.gdp_in.{part}"), dims)?;
        match self {
            Self::Gguf { delta: d, .. } if part == 1 => x.pick(Self::by_head(d, d.keys as usize)),
            Self::Gguf { delta: d, .. } if part == 2 => x.pick(Self::by_head(d, d.values as usize)),
            _ => Ok(x),
        }
    }
    /// The projection to the forgetting rate of each head, then the writing rates.
    pub fn delta_rates(&mut self, b: &str, width: usize) -> Result<Raw> {
        let (s, names, d) = match self {
            Self::Pack { .. } => {
                let n = self.count(&format!("{b}.gdp_ab"))?;
                return self.raw(&format!("{b}.gdp_ab"), &[width, n]);
            }
            Self::Gguf { s, names, delta } => (s, names, *delta),
        };
        let own = names.of(&format!("{b}.attn_norm"))?.replace("attn_norm.weight", "");
        let mut x = s.raw(&format!("{own}ssm_alpha.weight"), &[width, d.heads as usize])?;
        let beta = s.raw(&format!("{own}ssm_beta.weight"), &[width, (d.heads * d.steps) as usize])?;
        if x.kind != beta.kind {
            return Err(bad("rates of different types"));
        }
        x.data.extend(beta.pick(Self::by_head(&d, 1))?.data);
        x.dims[1] += beta.dims[1];
        Ok(x)
    }
    /// The convolution of queries, keys and values: [channel][tap].
    pub fn delta_taps(&mut self, b: &str, channels: usize) -> Result<Vec<f32>> {
        let (s, names, d) = match self {
            Self::Pack { .. } => return self.floats(&format!("{b}.gdp_conv"), &[TAPS, channels]),
            Self::Gguf { s, names, delta } => (s, names, *delta),
        };
        let name = names.of(&format!("{b}.attn_norm"))?.replace("attn_norm", "ssm_conv1d");
        let x = s.raw(&name, &[TAPS, channels])?;
        let (q, k) = ((d.heads * d.keys) as usize, (d.heads * d.steps * d.keys) as usize);
        let of = |from: usize, n: u32| Self::by_head(&d, n as usize).map(move |r| from + r.start..from + r.end);
        x.pick(std::iter::once(0..q).chain(of(q, d.keys)).chain(of(q + k, d.values)))?.floats()
    }
    /// The decay of each head.
    pub fn delta_decay(&mut self, b: &str, heads: usize) -> Result<Vec<f32>> {
        match self {
            Self::Pack { .. } => Ok(self.floats(&format!("{b}.gdp_a_log"), &[heads])?.into_iter().map(f32::exp).collect()),
            Self::Gguf { s, names, .. } => {
                let name = names.of(&format!("{b}.attn_norm"))?.replace("attn_norm", "ssm_a");
                Ok(s.floats(&name, &[heads])?.into_iter().map(|a| -a).collect())
            }
        }
    }
    /// The projections to queries, keys and values. The draft layer has them in one matrix.
    pub fn qkv(&mut self, b: &str, width: usize, rows: [usize; 3]) -> Result<[Raw; 3]> {
        if self.has(&format!("{b}.attn_qkv")) {
            let (all, [q, k, v]) = (self.raw(&format!("{b}.attn_qkv"), &[width, rows.iter().sum()])?, rows);
            return Ok([all.rows(0, q)?, all.rows(q, k)?, all.rows(q + k, v)?]);
        }
        let mut one = |i: usize| self.raw(&format!("{b}.attn_qkv.{i}"), &[width, rows[i]]);
        Ok([one(0)?, one(1)?, one(2)?])
    }
    pub fn has(&self, name: &str) -> bool {
        match self {
            Self::Pack { at, .. } => at.contains_key(name),
            Self::Gguf { s, names, .. } => names.of(name).is_ok_and(|n| s.has(&n)),
        }
    }
    /// The projections to the keys of the sparse index, and to the weights of its heads.
    pub fn index(&mut self, b: &str, width: usize, keys: usize, heads: usize) -> Result<[Raw; 2]> {
        match self {
            Self::Pack { .. } => {
                // One matrix, padded to a multiple of 16 rows.
                let both = self.raw(&format!("{b}.idx_kw"), &[width, keys + 16])?;
                Ok([both.rows(0, keys)?, both.rows(keys, heads)?])
            }
            Self::Gguf { s, names, .. } => {
                let own = names.of(&format!("{b}.idx_q"))?.replace("attn_q_b.weight", "");
                Ok([s.raw(&format!("{own}attn_k.weight"), &[width, keys])?, s.raw(&format!("{own}proj.weight"), &[width, heads])?])
            }
        }
    }

    pub fn embedding(&self, c: &Config) -> Result<RowTable> {
        let dims = [c.width, c.vocab];
        let (file, at, kind) = match self {
            Self::Pack { at, paths, .. } => {
                let (part, t) = at.get("token_embd").ok_or_else(|| bad("pack has no token_embd"))?;
                if !t.dims.iter().map(|&d| d as usize).eq(dims) {
                    return Err(bad("unsupported token embedding"));
                }
                (File::open(&paths[*part])?, Matrix { file: *part, offset: t.offset, len: t.bytes as usize }, t.kind)
            }
            Self::Gguf { s, .. } => {
                let (at, kind) = s.place("token_embd.weight", &dims)?;
                (s.file(&at)?, at, kind)
            }
        };
        RowTable::new(file, at, kind, c.width, c.vocab as u64)
    }

    /// `ram`: the most bytes of host memory for them. `head`: another file whose draft layer takes the place of the model's own.
    /// `keep_draft`: whether to keep the model's own embedded draft layer experts when `head` is None.
    pub fn experts(&self, c: &Config, ram: usize, head: Option<&Self>, keep_draft: bool) -> Result<Experts> {
        let (r, layers) = (&c.routing, c.pattern.matches('E').count());
        let (mut places, mut paths) = (self.layers_of_experts(r)?, self.paths().to_vec());
        if let Some(head) = head {
            places.truncate(layers * r.per_layer);
            for mut p in head.draft_experts(r)? {
                p.runs.iter_mut().for_each(|m| m.file += paths.len());
                places.push(p);
            }
            paths.extend_from_slice(head.paths());
        } else if !keep_draft {
            places.truncate(layers * r.per_layer);
        }
        Experts::open("nemochonk", &paths.iter().map(PathBuf::as_path).collect::<Vec<_>>(), places, *r, ram)
    }
    fn paths(&self) -> &[PathBuf] {
        match self {
            Self::Pack { paths, .. } => paths,
            Self::Gguf { s, .. } => &s.paths,
        }
    }
    /// The experts of all layers in order. Those of the draft layer come last, if there is one.
    fn layers_of_experts(&self, r: &Routing) -> Result<Vec<Place>> {
        match self {
            Self::Pack { pack, .. } => pack.experts.iter().enumerate().map(|(i, e)| pack_expert(r, i, e)).collect(),
            Self::Gguf { names, .. } => {
                let mut places = Vec::new();
                for i in names.pattern.chars().enumerate().filter(|k| k.1 == 'E').map(|k| k.0) {
                    // Experts share a block with the mixer before them.
                    places.extend(self.stacked(r, &format!("blk.{i}"))?);
                }
                if names.draft.is_some() {
                    places.extend(self.stacked(r, "mtp")?);
                }
                Ok(places)
            }
        }
    }
    fn draft_experts(&self, r: &Routing) -> Result<Vec<Place>> {
        let Self::Pack { pack, .. } = self else { return self.stacked(r, "mtp") };
        let layers = pack.metadata.get("mistral5.layer_pattern").and_then(Value::text).map_or(0, |p| p.matches('E').count());
        // A file with the draft layer alone has no others.
        let first = pack.experts.len().checked_sub(r.per_layer).filter(|&n| n == 0 || n == layers * r.per_layer);
        let first = first.ok_or_else(|| bad("the draft layer has no experts of its own"))?;
        (first..pack.experts.len()).map(|i| pack_expert(r, i, &pack.experts[i])).collect()
    }
    /// The experts of block `b` of a GGUF file.
    fn stacked(&self, r: &Routing, b: &str) -> Result<Vec<Place>> {
        let Self::Gguf { s, names, .. } = self else { return Err(bad("a pack has no stacks")) };
        let b = names.of(&format!("{b}.ffn_norm"))?.replace("ffn_norm.weight", "");
        let (up, u) = s.stack(&format!("{b}ffn_up_exps.weight"), [r.latent, r.width, r.per_layer])?;
        let (down, d) = s.stack(&format!("{b}ffn_down_exps.weight"), [r.width, r.latent, r.per_layer])?;
        let form = Form::Plain { up: u, down: d };
        Ok(up.into_iter().zip(down).map(|(up, down)| Place { runs: vec![up, down], form }).collect())
    }
}

fn pack_config(pack: &Pack) -> Result<(Config, f32)> {
    let get = |key: &str| {
        let v = pack.metadata.get(&format!("mistral5.{key}"));
        v.or_else(|| pack.metadata.get(key)).ok_or_else(|| bad(format!("pack has no {key}")))
    };
    let int = |key: &str| {
        let v = get(key)?.number::<u32>().filter(|&v| v > 0 && v <= 1 << 24);
        v.ok_or_else(|| bad(format!("invalid {key}")))
    };
    let real = |key: &str| {
        let v = get(key)?.number::<f32>().filter(|v| v.is_finite() && *v > 0.0);
        v.ok_or_else(|| bad(format!("invalid {key}")))
    };
    let c = Config {
        pattern: get("layer_pattern")?.text().unwrap_or_default().into(),
        width: int("embedding_length")? as usize,
        vocab: int("vocab_size")? as usize,
        context: int("context_length")?,
        eps: real("attention.layer_norm_rms_epsilon")?,
        attention: AttentionShape {
            heads: int("attention.head_count")?,
            kv_heads: 1,
            index_ratio: 1,
            window: u32::MAX,
            sink: 0,
            formats: Default::default(),
            head: int("attention.key_length")?,
            index_heads: int("attention.indexer.head_count")?,
            index_width: int("attention.indexer.key_length")?,
            index_top: int("attention.indexer.top_k")?,
        },
        index_eps: real("attention.indexer.layer_norm_epsilon")?,
        delta: DeltaShape {
            heads: int("gdp.head_count")?,
            keys: int("gdp.key_length")?,
            values: int("gdp.value_length")?,
            steps: int("gdp.householder_count")?,
        },
        streams: int("residual.stream_count")? as usize,
        routing: Routing {
            per_layer: int("expert_count")? as usize,
            used: int("expert_used_count")? as usize,
            width: int("expert_feed_forward_length")? as usize,
            latent: int("expert_latent_length")? as usize,
            scale: real("expert_weights_scale")?,
            cap: real("activation_clamp")?,
            gating: crate::experts::routed::Gating::Sigmoid,
        },
        taps: vec![],
        stop: pack.metadata.get("tokenizer.ggml.eos_token_id").and_then(Value::number).unwrap_or(2),
    };
    let forget = real("residual.max_forget")?;
    let fits = int("attention.head_count_kv")? == 1
        && int("gdp.conv_kernel")? == TAPS as u32
        && int("expert_shared_count")? == 1
        && forget < 1.0;
    if !fits {
        return Err(bad("unsupported NemoChonk variant"));
    }
    Ok((c, forget))
}

fn gguf_config(s: &Shards) -> Result<Config> {
    let small = |key: &str| s.int(key).and_then(|v| u32::try_from(v).ok().filter(|&v| v > 0 && v <= 1 << 24).ok_or_else(|| bad(format!("invalid {key}"))));
    let (kv, dense, routed) = (s.list("attention.head_count_kv")?, s.list("feed_forward_length")?, s.list("expert_feed_forward_length")?);
    let blocks = s.int("block_count")?;
    if [kv, dense, routed].iter().any(|l| l.len() != blocks) || kv.iter().any(|&n| n > 1) {
        return Err(bad("unsupported NemoChonk variant"));
    }
    // If the GGUF includes the MTP draft block inside `block_count`, keep only the backbone blocks in `pattern`.
    let main_blocks = s.draft_block().map_or(blocks, |b| b.min(blocks));
    let mut pattern = String::new();
    for i in 0..main_blocks {
        pattern.push(if kv[i] == 1 { '*' } else { 'M' });
        match (dense[i] > 0, routed[i] > 0) {
            (true, false) => pattern.push('-'),
            (false, true) => pattern.push('E'),
            (false, false) => {}
            _ => return Err(bad("unsupported NemoChonk variant")),
        }
    }
    let width = routed.iter().copied().max().unwrap_or(0) as usize;
    let first = kv.iter().position(|&n| n == 0).ok_or_else(|| bad("no recurrent layers"))?;
    let (heads, rates) = (small("ssm.group_count")?, s.place_of(&format!("blk.{first}.ssm_beta.weight"))?.1.dims.get(1).copied());
    let c = Config {
        pattern,
        width: small("embedding_length")? as usize,
        vocab: small("vocab_size")? as usize,
        context: small("context_length")?,
        eps: s.real("attention.layer_norm_rms_epsilon")?,
        attention: AttentionShape {
            heads: small("attention.head_count")?,
            kv_heads: 1,
            index_ratio: 1,
            window: u32::MAX,
            sink: 0,
            formats: Default::default(),
            head: small("attention.key_length")?,
            index_heads: small("attention.indexer.head_count")?,
            index_width: small("attention.indexer.key_length")?,
            index_top: small("attention.indexer.top_k")?,
        },
        index_eps: s.real("attention.layer_norm_epsilon")?,
        delta: DeltaShape {
            heads,
            keys: small("ssm.state_size")?,
            values: small("ssm.inner_size")? / heads,
            steps: rates.map_or(0, |n| n as u32 / heads),
        },
        streams: small("hyper_connection.count")? as usize,
        routing: Routing {
            per_layer: small("expert_count")? as usize,
            used: small("expert_used_count")? as usize,
            width,
            latent: small("moe_latent_size")? as usize,
            scale: s.real("expert_weights_scale")?,
            // GGUF files leave it out. The model's own configuration has it.
            cap: 16.0,
            gating: crate::experts::routed::Gating::Sigmoid,
        },
        taps: vec![],
        stop: s.metadata.integers.get("tokenizer.ggml.eos_token_id").map_or(2, |&v| v as u32),
    };
    // Two is a sigmoid, and the bias counts for the choice alone.
    let fits = small("ssm.conv_kernel")? == TAPS as u32
        && small("expert_shared_count")? == 1
        && small("expert_gating_func")? == 2
        && routed.iter().all(|&w| w == 0 || w as usize == width);
    if !fits {
        return Err(bad("unsupported NemoChonk variant"));
    }
    Ok(c)
}

/// Finds an expert's parts: the trellises of `[up | down]`, then the scales of both.
fn pack_expert(r: &Routing, i: usize, e: &basalt::Expert) -> Result<Place> {
    let (a, b) = (r.latent, r.width);
    let (Some(up), Some(down)) = (k2_from_type_id(e.up_kind), k2_from_type_id(e.down_kind)) else {
        return Err(bad("only EXL3 experts are supported"));
    };
    let (u, d) = (trellis_bytes(a, b, up), trellis_bytes(b, a, down));
    let s = u + d;
    let ordered = (e.layer as usize, e.expert as usize) == (i / r.per_layer, i % r.per_layer);
    if !ordered || e.gate_kind.is_some() || e.bytes != (s + 4 * (a + b)) as u64 {
        return Err(bad("unexpected expert layout"));
    }
    let slice = |k2, at, len, suh, svh| Exl3Slice {
        k2,
        trellis_off: at,
        trellis_len: len,
        suh_off: suh,
        svh_off: svh,
        groups: [1, 1],
    };
    Ok(Place {
        runs: vec![Matrix { file: e.part, offset: e.offset, len: e.bytes as usize }],
        form: Form::Exl3 {
            up: slice(up, 0, u, s, s + 2 * a),
            down: slice(down, u, d, s + 2 * (a + b), s + 2 * (a + b) + 2 * b),
        },
    })
}
