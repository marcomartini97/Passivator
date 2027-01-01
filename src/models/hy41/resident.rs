//! The text model of a GGUF file with all dense weights in the memory of the GPU: tensor names, and the order of the layers.
use super::*;
use crate::{
    engine::{
        compute::{GatedUnit, Keeps, Raw, Rope, bad as invalid},
        engram::{Engram, EngramParts},
        text::MARKS,
        latent::{GatedPool, LatentAttention, LatentIndex, LatentIndexer, LatentShape, Mixing},
    },
    experts::routed::{Form, Place, Routing},
    rows::{Ahead, RowTable, TokenHash},
    shards::Shards,
};
use std::{cell::RefCell, sync::Arc};

/// Tokens that no n-gram ends with.
const SILENT: [u32; 2] = [PAD, 120120];

struct Block<C: Compute> {
    engram: Option<Engram<C>>,
    mix: [Mixing<C::Row>; 2],
    attention: LatentAttention<C>,
    /// The dense unit of the first layer, or the shared expert.
    unit: GatedUnit<C>,
    moe: Option<Moe<C>>,
    /// Of the results of the attention and of the experts.
    after: C::Row,
    norm: C::Row,
}
struct Moe<C: Compute> {
    router: C::Mat,
    bias: Vec<f32>,
    down: C::Mat,
    up: C::Mat,
}
pub struct Resident<C: Compute> {
    compute: C,
    embedding: RowTable,
    /// The number of each token in n-grams.
    numbers: Vec<u32>,
    table: RefCell<Ahead>,
    blocks: Vec<Block<C>>,
    last: Mixing<C::Row>,
    head: C::Mat,
    experts: RefCell<Experts>,
}

/// Whether a matrix of plain numbers is worth the rounding to Q8_0.
fn large(kind: u32, bytes: usize) -> bool {
    matches!(kind, 0 | 30) && bytes > 1 << 20
}
fn shape(layer: usize, format: Format) -> LatentShape {
    let (heads, window, index) = if indexed_layer(layer) {
        (32, u32::MAX, Some(LatentIndex { heads: 16, width: 128, still: 64, top: 511, ratio: 4 }))
    } else {
        (64, 512, None)
    };
    LatentShape { heads, head: 256, latent: 512, turned: 64, value: 256, window, index, format }
}
/// What a text of `tokens` keeps on the GPU, with its marks.
pub fn kept(tokens: u32, format: Format) -> usize {
    let layers: Vec<_> = (0..42).map(|i| shape(i, format)).collect();
    let keeps: Vec<Keeps<crate::cpu::compute::Cpu>> = layers.iter().map(Keeps::Latent).collect();
    Keeps::bytes(&keeps, tokens) + MARKS * Keeps::marked(&keeps)
}
/// What the dense weights take in the memory of the GPU.
pub fn size(path: impl AsRef<Path>) -> Result<usize> {
    let dense = |name: &str| !name.contains("_exps.") && !name.contains("token_embd");
    Ok(Shards::open(path)?.tensors().filter(|t| dense(&t.name)).map(|t| {
        let bytes = t.bytes as usize;
        if large(t.kind, bytes) { bytes / if t.kind == 0 { 64 } else { 32 } * 17 } else { bytes }
    }).sum())
}

struct Loader<'a, C> {
    s: &'a Shards,
    o: &'a C,
    format: Format,
}
impl<C: Compute> Loader<'_, C> {
    fn mat(&self, name: &str, cols: usize, rows: usize) -> Result<C::Mat> {
        let raw = self.s.raw(&format!("{name}.weight"), &[cols, rows])?;
        self.o.mat(if large(raw.kind, raw.data.len()) { raw.smaller()? } else { raw })
    }
    fn floats(&self, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
        self.s.floats(&format!("{name}.weight"), dims)
    }
    fn row(&self, name: &str, n: usize) -> Result<C::Row> {
        self.o.row(&self.floats(name, &[n])?)
    }
    fn heads(&self, name: &str, cols: usize, rows: usize, heads: usize) -> Result<C::Mat> {
        let raw = self.s.raw(&format!("{name}.weight"), &[cols, rows, heads])?;
        self.o.head_mat(Raw { dims: vec![cols as u64, (rows * heads) as u64], ..raw }, heads)
    }
    fn mixing(&self, name: &str, norm: &str, kinds: usize) -> Result<Mixing<C::Row>> {
        Ok(Mixing {
            matrix: self.o.row(&self.floats(&format!("{name}_fn"), &[4 * D, 4 * kinds])?)?,
            scales: self.row(&format!("{name}_scale"), kinds)?,
            base: self.row(&format!("{name}_base"), 4 * kinds)?,
            gain: self.row(norm, D)?,
            eps: EPS,
            floor: 1e-6,
            magnitude: 2.0,
        })
    }
    fn attention(&self, i: usize) -> Result<LatentAttention<C>> {
        let n = |what: &str| format!("blk.{i}.{what}");
        let (heads, base) = if indexed_layer(i) { (32, 1e7) } else { (64, 1e4) };
        let rope = |base| Rope { dims: 64, pairs: 32, base, sides: (10, 10) };
        let indexer = || {
            Ok::<_, io::Error>(LatentIndexer {
                key: self.mat(&n("indexer.attn_k"), D, 128)?,
                norm: self.row(&n("indexer.k_norm"), 128)?,
                value: self.mat(&n("indexer_compressor_value"), 128, 128)?,
                gate: self.mat(&n("indexer_compressor_gate"), 128, 128)?,
                pool: GatedPool {
                    bias: self.o.row(&self.floats(&n("indexer_compressor_ape"), &[128, 4])?)?,
                    gain: self.row(&n("indexer_compressor_norm"), 128)?,
                    eps: EPS,
                    rope: rope(1e7),
                },
                query: self.mat(&n("indexer.attn_q_b"), 1024, 16 * 128)?,
                weights: self.mat(&n("indexer.proj"), D, 16)?,
            })
        };
        Ok(LatentAttention {
            shape: shape(i, self.format),
            rope: rope(base),
            eps: EPS,
            short: self.mat(&n("attn_q_a"), D, 1024)?,
            latent: self.mat(&n("attn_kv_a_mqa"), D, 576)?,
            norms: [self.row(&n("attn_q_a_norm"), 1024)?, self.row(&n("attn_kv_a_norm"), 512)?],
            query: self.mat(&n("attn_q_b"), 1024, heads * 256)?,
            keys: self.heads(&n("attn_k_b"), 192, 512, heads)?,
            values: self.heads(&n("attn_v_b"), 512, 256, heads)?,
            sinks: self.row(&n("attn_sinks"), heads)?,
            gate: self.mat(&n("attn_gate"), D, heads * 256)?,
            out: self.mat(&n("attn_output"), heads * 256, D)?,
            index: indexed_layer(i).then(indexer).transpose()?,
        })
    }
    /// `at`: the place of the layer among those with a memory.
    fn engram(&self, i: usize, at: usize, rows: u64) -> Result<Engram<C>> {
        let n = |what: &str| format!("blk.{i}.engram_{what}");
        let part = |key: &str, each: usize| self.s.list(key)?.get(at * each..(at + 1) * each).ok_or_else(|| invalid("an n-gram memory is missing"));
        let silent = self.s.list("engram.token_map")?.get(PAD as usize).copied().unwrap_or(0) as u32;
        let hash = TokenHash::new(part("ple.layer_multipliers", 3)?, part("ple.head_vocab_sizes", 16)?, part("ple.head_offsets", 16)?, silent, rows)?;
        Engram::new(self.o, EngramParts {
            hash,
            lookup: self.floats(&n("lookup_norm"), &[96, 16])?,
            project: self.s.raw(&format!("{}.weight", n("kv")), &[1536, 5 * D])?,
            bias: self.floats(&n("kv_b"), &[D, 5])?,
            query: self.floats(&n("gate"), &[D, 4])?,
            // The file has both gains in that of the query.
            key: vec![1.0; 4 * D],
            value: self.floats(&n("pre_gamma"), &[D])?,
            share: self.floats(&n("hc_scale"), &[D, 4])?,
            // That of BF16.
            eps: 1.0 / 128.0,
        })
    }
    fn block(&self, i: usize, engram: Option<Engram<C>>) -> Result<Block<C>> {
        let n = |what: &str| format!("blk.{i}.{what}");
        let (end, wide) = if i == 0 { ("", 13824) } else { ("_shexp", 1536) };
        let unit = |what: &str, cols, rows| self.mat(&n(&format!("ffn_{what}{end}")), cols, rows);
        let moe = || {
            Ok::<_, io::Error>(Moe {
                router: self.mat(&n("ffn_gate_inp"), D, 512)?,
                bias: self.s.floats(&n("exp_probs_b.bias"), &[512])?,
                down: self.mat(&n("ffn_routed_down"), D, 1536)?,
                up: self.mat(&n("ffn_routed_up"), 1536, D)?,
            })
        };
        Ok(Block {
            engram,
            mix: [self.mixing(&n("hc_attn"), &n("attn_norm"), 2)?, self.mixing(&n("hc_ffn"), &n("ffn_norm"), 2)?],
            attention: self.attention(i)?,
            unit: GatedUnit { gate: unit("gate", D, wide)?, up: unit("up", D, wide)?, down: unit("down", wide, D)? },
            moe: (i > 0).then(moe).transpose()?,
            after: self.row(&n("post_attention_norm"), D)?,
            norm: self.row(&n("post_ffw_norm"), D)?,
        })
    }
}
/// The routed experts of all layers but the first.
pub(super) fn places(s: &Shards) -> Result<(Vec<Place>, Routing)> {
    let mut places = Vec::new();
    for i in 1..42 {
        let stack = |name| s.stack(&format!("blk.{i}.ffn_{name}_exps.weight"), [1536, 1536, 512]);
        let ((g, gate), (u, up), (d, down)) = (stack("gate")?, stack("up")?, stack("down")?);
        let form = Form::Gated { gate, up, down };
        places.extend(g.into_iter().zip(u).zip(d).map(|((g, u), d)| Place { runs: vec![g, u, d], form }));
    }
    let scale = s.real("expert_weights_scale")?;
    Ok((places, Routing { per_layer: 512, used: 16, latent: 1536, width: 1536, scale, gating: crate::experts::routed::Gating::Sigmoid, cap: 10.0 }))
}

impl<C: Compute> Resident<C> {
    /// `ram`: bytes of experts to keep in memory.
    pub fn open(path: impl AsRef<Path>, compute: C, ram: usize, formats: (Format, Format)) -> Result<Self> {
        if formats.0 != formats.1 {
            return Err(invalid("this model keeps one row a token for keys and values. Give --kv one format"));
        }
        let s = Shards::open(path)?;
        gguf::check(&s)?;
        let l = Loader { s: &s, o: &compute, format: formats.0 };
        let (embedding, kind) = s.place("token_embd.weight", &[D, VOCAB as usize])?;
        let (table, t) = s.place_of("per_layer_token_embd.weight")?;
        let rows = t.dims.get(1).copied().unwrap_or(0);
        let numbers = s.list("engram.token_map")?;
        if t.dims[0] != 96 || numbers.len() != VOCAB as usize || numbers.iter().any(|n| !(0..VOCAB as i64).contains(n)) {
            return Err(bad());
        }
        let layers = s.list("ple.layers")?;
        let engram = |i: usize| layers.iter().position(|&l| l == i as i64).map(|at| l.engram(i, at, rows)).transpose();
        let (places, routing) = places(&s)?;
        let files: Vec<&Path> = s.paths.iter().map(|p| p.as_path()).collect();
        let mut experts = Experts::open(&s.architecture, &files, places, routing, ram)?;
        Ok(Self {
            embedding: RowTable::new(s.file(&embedding)?, embedding, kind, D, VOCAB)?,
            numbers: numbers.iter().map(|&n| n as u32).collect(),
            table: RefCell::new(Ahead::new(Arc::new(RowTable::new(s.file(&table)?, table, t.kind, 96, rows)?))?),
            blocks: (0..42).map(|i| l.block(i, engram(i)?)).collect::<Result<_>>()?,
            last: l.mixing("output_hc", "output_norm", 1)?,
            head: l.mat("output", D, VOCAB as usize)?,
            experts: {
                compute.place(&mut experts, 0)?;
                RefCell::new(experts)
            },
            compute,
        })
    }
    /// The number of a token in n-grams.
    fn number(&self, id: u32) -> u32 {
        self.numbers[if (id as usize) < self.numbers.len() { id } else { PAD } as usize]
    }
    fn feed(&self, b: &Block<C>, i: usize, x: &C::Row, experts: &mut Experts) -> Result<C::Row> {
        let o = &self.compute;
        let Some(m) = &b.moe else {
            return o.within("dense feed-forward", || o.rms_norm(&o.sliced(x, o.size(x) / D, 128, |x| b.unit.forward(o, x))?, &b.norm, EPS));
        };
        let [scores, latent, gate, up] = o.within("router and dense inputs", || o.mul_each([&m.router, &m.down, &b.unit.gate, &b.unit.up], x))?;
        let mut shared = None;
        let mut beside = || {
            shared = Some(o.within("dense feed-forward", || b.unit.join(o, &gate, &up))?);
            Ok(())
        };
        let y = o.within("experts", || o.experts(experts, i - 1, &m.bias, &scores, &latent, &mut beside))?;
        // For a long chunk, what is not needed any more would be a large part of the memory.
        drop((scores, latent, gate, up));
        let y = o.add(&o.mul(&m.up, &y)?, &shared.ok_or_else(|| invalid("experts ran alone"))?)?;
        o.rms_norm(&y, &b.norm, EPS)
    }
    fn keeps(&self) -> Vec<Keeps<'_, C>> {
        self.blocks.iter().map(|b| Keeps::Latent(&b.attention.shape)).collect()
    }
}
impl<C: Compute> Decoder<C> for Resident<C> {
    fn compute(&self) -> &C {
        &self.compute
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
        Sequence::of(&self.compute, &self.keeps(), capacity, CONTEXT)
    }
    fn embed(&self, ids: &[u32]) -> Result<Vec<f32>> {
        self.embedding.tokens(ids)
    }
    fn pass(&self, on: &mut Batch<C>, spans: &[Span], embedded: &[f32], experts: Option<&mut Experts>) -> Result<C::Row> {
        let (o, n) = (&self.compute, embedded.len() / D);
        let experts = experts.ok_or_else(|| invalid("missing routed experts"))?;
        let mut keep = Vec::with_capacity(n);
        let mut texts = vec![];
        for (s, new) in on.iter() {
            keep.extend(new.iter().map(|id| !SILENT.contains(id)));
            let of = |ids: &[u32]| ids.iter().map(|&id| self.number(id)).collect::<Vec<_>>();
            // An n-gram has up to two older tokens.
            texts.push((of(&s.text()[s.text().len().saturating_sub(2)..]), of(new)));
        }
        // They depend only on the tokens, so they can be on their way while the first layer runs.
        let hashes = self.blocks.iter().filter_map(|b| b.engram.as_ref()).map(|e| &e.hash);
        self.table.borrow_mut().start(hashes.flat_map(|h| texts.iter().flat_map(|(old, new)| h.rows(old, new))).collect());
        let mut found = None;
        let mut x = o.streams(&o.row(embedded)?, 4)?;
        let mut at = 0;
        for (i, b) in self.blocks.iter().enumerate() {
            if let Some(e) = &b.engram {
                if found.is_none() {
                    found = Some(self.table.borrow_mut().finish()?);
                }
                let (all, size) = (found.as_deref().unwrap_or_default(), n * 1536);
                o.within("n-gram memory", || e.recall(o, &mut x, &all[at..at + size], &keep))?;
                at += size;
            }
            let (input, strengths) = o.mixed_read(&mut x, &b.mix[0])?;
            let y = o.within("attention", || b.attention.forward(o, &input, n, i, on, spans))?;
            o.write_plain(&mut x, &strengths.ok_or_else(bad)?, &o.rms_norm(&y, &b.after, EPS)?)?;
            let (input, strengths) = o.mixed_read(&mut x, &b.mix[1])?;
            let y = self.feed(b, i, &input, experts)?;
            o.write_plain(&mut x, &strengths.ok_or_else(bad)?, &y)?;
        }
        Ok(o.mixed_read(&mut x, &self.last)?.0)
    }
    fn scores(&self, hidden: &C::Row, row: usize, n: usize) -> Result<C::Row> {
        self.compute.within("output", || self.compute.mul(&self.head, &self.compute.part(hidden, row * D, n * D)?))
    }
}
