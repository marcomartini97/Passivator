//! Tencent Hy4.1 Flash, BF16 and GGUF text backbone. Layer numbers here are zero based.
mod chat;
mod lookup;
pub(crate) mod tokenizer;
use crate::{
    cpu::kv::Format,
    cpu::ops::{dot_f32, sigmoid},
    engine::{
        compute::{Batch, Compute, Decoder, Sequence},
        rows::{Places, Span},
        streamed::{History, Weights, axpy, mix, pool, rotate, round_e4m3, route},
    },
    experts::routed::Experts,
    json_pull::Json,
    safetensors::Archive,
    tokenizer::Chat,
    vision::{
        encoder::{Eyes, Patches},
        view::Cut,
    },
};
use lookup::addresses;
use std::{
    collections::HashMap,
    fs,
    io::{self, Result},
    path::Path,
};
const D: usize = 3072;
const EPS: f32 = 1e-5;
const VOCAB: u64 = 120832;
const PAD: u32 = 120002;
const STOP: u32 = 120025;

mod gguf;
pub mod resident;
struct Packed {
    packed_kv: [bool; 42],
    experts: std::cell::RefCell<Experts>,
    table: Vec<u64>,
    hashes: HashMap<usize, [u64; 3]>,
}
pub struct Hy41<C: Compute> {
    packed: Option<Packed>,
    w: Weights<C>,
    sizes: HashMap<usize, [u64; 16]>,
    formats: (Format, Format),
}
fn bad() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "expected Hy4.1 Flash BF16 text configuration",
    )
}
fn indexed_layer(i: usize) -> bool {
    i == 0 || i % 4 == 1
}
fn config(bytes: &[u8]) -> Result<HashMap<usize, [u64; 16]>> {
    let mut j = Json::new(bytes);
    let mut sizes = HashMap::new();
    let mut arch = String::new();
    let mut dtype = String::new();
    let mut attention = Vec::new();
    let mut fields = HashMap::new();
    j.object(|j, k| match k.as_str() {
        "dtype" => {
            dtype = j.string()?;
            Ok(())
        }
        "model_type" => {
            arch = j.string()?;
            Ok(())
        }
        "text_config" => j.object(|j, k| match k.as_str() {
            "layer_types" => j.array(|j| {
                attention.push(j.string()?);
                Ok(())
            }),
            "num_experts_per_tok"
            | "sliding_window"
            | "q_lora_rank"
            | "kv_lora_rank"
            | "num_attention_heads"
            | "swa_num_attention_heads"
            | "hidden_size"
            | "num_hidden_layers"
            | "vocab_size"
            | "n_routed_experts"
            | "hc_mult"
            | "engram_seed" => {
                fields.insert(k, j.unsigned()?);
                Ok(())
            }
            "engram_layer_head_vocab_sizes" => j.object(|j, k| {
                let id: usize = k.parse().map_err(|_| bad())?;
                let mut v = vec![];
                j.array(|j| {
                    j.array(|j| {
                        let n = j.unsigned()?;
                        if !(1..=100_000_000).contains(&n) {
                            return Err(bad());
                        }
                        v.push(n);
                        Ok(())
                    })
                })?;
                sizes.insert(
                    id.checked_sub(1).ok_or_else(bad)?,
                    v.try_into().map_err(|_| bad())?,
                );
                Ok(())
            }),
            _ => j.skip(),
        }),
        _ => j.skip(),
    })?;
    j.finish()?;
    if arch != "hy_v4_flash"
        || dtype != "bfloat16"
        || attention.len() != 42
        || attention.iter().enumerate().any(|(i, name)| {
            name != if indexed_layer(i) {
                "deepseek_sparse_attention"
            } else {
                "sliding_attention"
            }
        })
        || sizes.len() != 4
        || ![1, 11, 21, 31].iter().all(|i| sizes.contains_key(i))
    {
        return Err(bad());
    }
    for (k, v) in [
        ("hidden_size", 3072),
        ("num_experts_per_tok", 16),
        ("sliding_window", 512),
        ("q_lora_rank", 1024),
        ("kv_lora_rank", 512),
        ("num_attention_heads", 32),
        ("swa_num_attention_heads", 64),
        ("vocab_size", VOCAB),
        ("num_hidden_layers", 42),
        ("hc_mult", 4),
        ("n_routed_experts", 512),
        ("engram_seed", 0),
    ] {
        if fields.get(k) != Some(&v) {
            return Err(bad());
        }
    }
    Ok(sizes)
}

impl<C: Compute> Hy41<C> {
    pub fn open(
        root: impl AsRef<Path>,
        device: C,
        ram: usize,
        budget: usize,
        formats: (Format, Format),
    ) -> Result<Self> {
        let root = root.as_ref();
        if root.is_file() {
            return Self::gguf(root, device, ram, budget, formats);
        }
        let sizes = config(&fs::read(root.join("config.json"))?)?;
        Ok(Self {
            packed: None,
            w: Weights::new(Archive::open(root)?, device, ram, budget),
            sizes,
            formats,
        })
    }
    fn collapse(&self, p: &str, x: &[f32], n: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let w = &self.w;
        Ok(mix(
            x,
            &w.vector(&format!("{p}_base"), 4 * n)?,
            &w.vector(&format!("{p}_scale"), n)?,
            &w.values(&format!("{p}_fn"), &[(4 * n) as u64, 12288])?,
            EPS,
            1e-6,
            2.,
        ))
    }
    fn engram(&self, i: usize, x: &mut [f32], ids: [u32; 3], sizes: &[u64; 16]) -> Result<()> {
        let w = &self.w;
        let p = format!("model.layers.{i}.engram_layer");
        let rows = if let Some(pack) = &self.packed {
            let m = pack.hashes[&i];
            let t: [u64; 3] = std::array::from_fn(|j| {
                m[j].wrapping_mul(
                    pack.table
                        .get(ids[j] as usize)
                        .copied()
                        .unwrap_or(pack.table[PAD as usize]),
                )
            });
            lookup::rows(t, sizes)
        } else {
            let table = w.files.integers(&format!("{p}.lookup_table"), 120818)?;
            if table.iter().any(|&v| v < 0) {
                return Err(bad());
            }
            let vocab = *table.iter().max().unwrap() as u64 + 1;
            let ids = ids.map(|t| {
                table
                    .get(t as usize)
                    .copied()
                    .unwrap_or(table[PAD as usize]) as u64
            });
            addresses(10007 * (i + 1) as u32, vocab, ids, sizes)
        };
        let mut e = Vec::with_capacity(1536);
        // Engram uses the BF16 machine epsilon for its RMS norms.
        let eps = 1. / 128.;
        let joined = if self.packed.is_some() {
            Some(w.device.within("Engram lookup", || {
                w.lookup_project(
                    [
                        &format!("{p}.multi_head_embedding.embedding.weight"),
                        &format!("{p}.lookup_per_head_norms.weight"),
                        &format!("{p}.kv.weight"),
                        &format!("{p}.kv.bias"),
                    ],
                    [sizes.iter().sum(), 96],
                    &rows,
                    D * 5,
                    eps,
                )
            })?)
        } else {
            for (h, row) in rows.into_iter().enumerate() {
                let mut v = w
                    .files
                    .load(
                        &format!("{p}.multi_head_embedding.embedding.weight"),
                        &[sizes.iter().sum(), 96],
                        Some(row),
                    )?
                    .floats()?;
                round_e4m3(&mut v);
                e.extend(w.norm(&format!("{p}.lookup_per_head_norms.{h}.weight"), v, eps)?);
            }
            None
        };
        let project = |name: &str, slot: usize| -> Result<Vec<f32>> {
            if let Some(y) = &joined {
                return Ok(y[slot * D..][..D].to_vec());
            }
            let mut y = w.project(&format!("{p}.{name}.weight"), &e, D)?;
            axpy(&mut y, &w.vector(&format!("{p}.{name}.bias"), D)?, 1.);
            Ok(y)
        };
        let value = w.norm(
            &format!("{p}.unified_pre_gamma"),
            project("value_proj", 4)?,
            eps,
        )?;
        for (h, s) in x.chunks_exact_mut(D).enumerate() {
            let k = w.norm(
                &format!("{p}.norm_key.{h}.weight"),
                project(&format!("key_projs.{h}"), h)?,
                eps,
            )?;
            let q = w.norm(&format!("{p}.norm_query.{h}.weight"), s.to_vec(), eps)?;
            let a = dot_f32(&q, &k) / (D as f32).sqrt();
            let gate = sigmoid(a.signum() * a.abs().max(1e-6).sqrt());
            let scales = w.vector(&format!("{p}.unified_per_hc_scales.{h}"), D)?;
            for j in 0..D {
                s[j] += (gate + scales[j]) * value[j]
            }
        }
        Ok(())
    }
    fn feed(&self, i: usize, x: &[f32], experts: Option<&mut Experts>) -> Result<Vec<f32>> {
        let w = &self.w;
        let p = format!("model.layers.{i}.mlp");
        let unit = |name: &str, n| {
            w.glu(
                [
                    &format!("{name}.gate_proj.weight"),
                    &format!("{name}.up_proj.weight"),
                    &format!("{name}.down_proj.weight"),
                ],
                x,
                n,
            )
        };
        if i == 0 {
            return w.norm(&format!("{p}.post_fc2_norm.weight"), unit(&p, 13824)?, EPS);
        }
        if let Some(all) = experts {
            let y = w.routed_glu(
                all,
                i - 1,
                x,
                [
                    &format!("{p}.gate.weight"),
                    &format!("{p}.gate.e_score_correction_bias"),
                    &format!("{p}.routed_expert_down_proj.weight"),
                    &format!("{p}.routed_expert_up_proj.weight"),
                ],
                [
                    &format!("{p}.shared_experts.gate_proj.weight"),
                    &format!("{p}.shared_experts.up_proj.weight"),
                    &format!("{p}.shared_experts.down_proj.weight"),
                ],
                1536,
            )?;
            return w.norm(&format!("{p}.combine_output_norm.weight"), y, EPS);
        }
        let logits = w.project(&format!("{p}.gate.weight"), x, 512)?;
        let routes = route(
            &logits,
            &w.vector(&format!("{p}.gate.e_score_correction_bias"), 512)?,
            16,
            3.998,
        );
        let input = w.project(&format!("{p}.routed_expert_down_proj.weight"), x, 1536)?;
        let y = w.experts(
            [
                &format!("{p}.experts.gate_up_proj"),
                &format!("{p}.experts.down_proj"),
            ],
            &input,
            &routes,
            512,
            1536,
            10.,
        )?;
        let mut out = w.project(&format!("{p}.routed_expert_up_proj.weight"), &y, D)?;
        axpy(&mut out, &unit(&format!("{p}.shared_experts"), 1536)?, 1.);
        w.norm(&format!("{p}.combine_output_norm.weight"), out, EPS)
    }
    fn indexed(
        &self,
        p: &str,
        x: &[f32],
        q: &[f32],
        h: &mut History,
        pos: usize,
        places: &Places,
    ) -> Result<Vec<usize>> {
        let w = &self.w;
        let p = format!("{p}.compressed_indexer");
        let linear = |name: &str, x: &[f32], n| w.project(&format!("{p}.{name}.weight"), x, n);
        h.index.push(w.norm(
            &format!("{p}.token_key_norm.weight"),
            linear("token_key_projection", x, 128)?,
            EPS,
        )?);
        if pos % 4 == 3 {
            let last = &h.index[pos - 3..];
            let projections = |name| {
                last.iter()
                    .map(|r| linear(name, r, 128))
                    .collect::<Result<Vec<_>>>()
            };
            let v = pool(
                &projections("key_value_projection")?,
                &projections("key_gate_projection")?,
                &w.values(&format!("{p}.intra_group_ape"), &[4, 128])?,
            );
            let mut k = w.norm(&format!("{p}.key_norm.weight"), v, EPS)?;
            rotate(
                &mut k[64..],
                places.of((pos - 3) as u32).map(|p| p as usize),
                1e7,
                10,
            );
            h.pooled.push(k);
        }
        if pos < 2048 {
            return Ok((0..=pos).collect());
        }
        let mut query = linear("query_projection", q, 2048)?;
        for r in query.chunks_exact_mut(128) {
            rotate(
                &mut r[64..],
                places.of(pos as u32).map(|p| p as usize),
                1e7,
                10,
            )
        }
        Ok(h.recall(&query, &linear("head_weight_projection", x, 16)?, 4, 2048))
    }
    fn attend(
        &self,
        i: usize,
        x: &[f32],
        pos: usize,
        places: &Places,
        h: &mut History,
    ) -> Result<Vec<f32>> {
        let w = &self.w;
        let p = format!("model.layers.{i}.self_attn");
        let linear = |name: &str, x: &[f32], n| w.project(&format!("{p}.{name}.weight"), x, n);
        let indexed = indexed_layer(i);
        let (heads, theta) = if indexed { (32, 1e7) } else { (64, 1e4) };
        let low = w.norm(
            &format!("{p}.q_a_layernorm.weight"),
            linear("q_a_proj", x, 1024)?,
            EPS,
        )?;
        let mut q = linear("q_b_proj", &low, heads * 256)?;
        for head in q.chunks_exact_mut(256) {
            rotate(
                &mut head[192..],
                places.of(pos as u32).map(|p| p as usize),
                theta,
                10,
            )
        }
        let mut kv = linear("kv_a_proj_with_mqa", x, 576)?;
        let mut rot = kv.split_off(512);
        rotate(
            &mut rot,
            places.of(pos as u32).map(|p| p as usize),
            theta,
            10,
        );
        let kv = w.norm(&format!("{p}.kv_a_layernorm.weight"), kv, EPS)?;
        let projected = if self.packed.as_ref().is_some_and(|p| p.packed_kv[i]) {
            w.project_kv(
                [
                    &format!("{p}.k_b_proj.weight"),
                    &format!("{p}.v_b_proj.weight"),
                ],
                &kv,
                heads,
                192,
                256,
            )?
        } else {
            linear("kv_b_proj", &kv, heads * 448)?
        };
        h.append(&projected, &rot);
        let selected = if indexed {
            self.indexed(&p, x, &low, h, pos, places)?
        } else {
            (pos.saturating_sub(511)..=pos).collect()
        };
        let out = h.attention(
            &mut q,
            &w.vector(&format!("{p}.learnable_sink_param"), heads)?,
            &selected,
            &linear("linear_gate", x, heads * 256)?,
        );
        w.norm(
            &format!("{p}.post_proj_norm.weight"),
            linear("o_proj", &out, D)?,
            EPS,
        )
    }
    fn blocks(
        &self,
        mut x: Vec<f32>,
        ids: [u32; 3],
        pos: usize,
        places: &Places,
        state: &mut [History],
        mut experts: Option<&mut Experts>,
    ) -> Result<Vec<f32>> {
        let id = ids[0];
        for (i, h) in state.iter_mut().enumerate() {
            let p = format!("model.layers.{i}");
            if id != PAD
                && id != 120120
                && let Some(sizes) = self.sizes.get(&i)
            {
                self.engram(i, &mut x, ids, sizes)?
            }
            for (op, norm) in [("attn", "input"), ("mlp", "post_attention")] {
                let (y, g) = self.collapse(&format!("{p}.hc_{op}_layer.hc_pre.hc"), &x, 2)?;
                let y = self
                    .w
                    .norm(&format!("{p}.{norm}_layernorm.weight"), y, EPS)?;
                let z = if op == "attn" {
                    self.attend(i, &y, pos, places, h)?
                } else {
                    self.feed(i, &y, experts.as_deref_mut())?
                };
                for (stream, scale) in x.chunks_exact_mut(D).zip(g) {
                    axpy(stream, &z, scale)
                }
            }
        }
        Ok(x)
    }
}
mod image;
pub const CONTEXT: u32 = 1048576;
impl<C: Eyes> Decoder<C> for Hy41<C> {
    fn experts(&self) -> Option<&std::cell::RefCell<Experts>> {
        self.packed.as_ref().map(|p| &p.experts)
    }
    fn compute(&self) -> &C {
        &self.w.device
    }
    fn vocab(&self) -> usize {
        VOCAB as usize
    }
    fn is_stop(&self, id: u32) -> bool {
        id == STOP
    }
    fn chat(&self) -> Chat {
        chat::STYLE
    }
    fn image_cutter(&self) -> Option<Cut> {
        if self.packed.is_some() {
            None
        } else {
            Some(image::cut)
        }
    }
    fn encode_image(&self, p: &Patches) -> Result<Vec<f32>> {
        self.project(p, 27)
    }
    fn sequence_bytes(&self, capacity: u32) -> usize {
        let row = self.formats.0.bytes(256) + self.formats.1.bytes(256);
        (0..42)
            .map(|i| {
                if indexed_layer(i) {
                    32 * row + 128 * 5
                } else {
                    64 * row
                }
            })
            .sum::<usize>()
            * capacity as usize
    }
    fn sequence(&self, capacity: u32) -> Result<Sequence<C>> {
        if capacity == 0 || capacity > CONTEXT {
            return Err(io::Error::other("context length out of range"));
        }
        let caches = (0..42)
            .map(|i| History::new(self.formats, if indexed_layer(i) { 32 } else { 64 }, 256, 4))
            .collect::<Result<_>>()?;
        Ok(Sequence::streamed(capacity, caches))
    }
    fn embed(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(ids.len() * D);
        for &id in ids {
            out.extend(
                self.w
                    .files
                    .load(
                        "model.embed_tokens.weight",
                        &[VOCAB, D as u64],
                        Some(id as usize),
                    )?
                    .floats()?,
            )
        }
        Ok(out)
    }
    fn pass(
        &self,
        on: &mut Batch<C>,
        spans: &[Span],
        embedded: &[f32],
        mut experts: Option<&mut Experts>,
    ) -> Result<C::Row> {
        let out = crate::engine::streamed::rows(
            on,
            spans,
            embedded,
            D,
            PAD,
            |row, gram, pos, places, state| {
                if state.len() != 42 {
                    return Err(bad());
                }
                let x = self.blocks(
                    row.repeat(4),
                    gram,
                    pos,
                    places,
                    state,
                    experts.as_deref_mut(),
                )?;
                let (y, _) = self.collapse("model.hc_head.hc_head", &x, 1)?;
                self.w.norm("model.norm.weight", y, EPS)
            },
        )?;
        self.compute().row(&out)
    }
    fn scores(&self, hidden: &C::Row, row: usize, n: usize) -> Result<C::Row> {
        let head = self.w.matrix("lm_head.weight", &[VOCAB, D as u64], None)?;
        self.compute()
            .mul(&head, &self.compute().part(hidden, row * D, n * D)?)
    }
}

#[cfg(test)]
mod tests;
