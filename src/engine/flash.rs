//! DFlash 2: a small network that guesses a whole block of tokens in one pass, written from its public description
//! (inco.ai/blog/dflash2 and arXiv 2602.06036). Its layers read what the model made of the text so far as keys and values.
//! Behind them is a block: the last token, then one masked row for each guess, which reads the rows before it.
//!
//! The guesses of a block are first made apart from each other. A selector then walks through the best candidates of each
//! place and takes those that follow each other well.
use super::compute::{Attention, AttentionShape, Compute, Drafting, GatedUnit, Keeps, Rope, Sequence, Target, bad};
use crate::{cpu::kv::Format, rows::RowTable, shards::Shards, sys::parallel};
use std::{cell::RefCell, io::Result, path::{Path, PathBuf}};

/// Channels of one factor, and the taps of a convolution: the row itself and the one before it.
const GROUP: usize = 16;
const TAPS: usize = 2;
/// Guesses that bring most of what a longer block does. With the last token they are as many rows as the fast products of a few
/// rows take, and more would cost twice the time.
pub const USUAL: usize = 7;
/// Guesses that are scored first.
const AT_ONCE: usize = 3;

#[derive(Clone, Debug)]
pub struct Config {
    pub width: usize,
    pub vocab: usize,
    /// The rows that it wants of the model: the input of these layers. The number of layers stands for the last hidden row.
    pub reads: Vec<usize>,
    /// Layers of the model.
    pub model: usize,
    /// Rows of a block, with the last token.
    pub block: usize,
    mask: u32,
    ffn: usize,
    eps: f32,
    context: u32,
    attention: AttentionShape,
    rope: Rope,
    rank: usize,
    candidates: usize,
}

/// `(base + correction) * row` for the row itself and the one before it, summed.
struct Convolution<C: Compute> {
    base: [Vec<f32>; TAPS],
    /// The same for each row of the last block. Blocks nearly always have as many rows as the one before.
    rows: RefCell<Option<(usize, [C::Row; TAPS])>>,
}
struct Around<C: Compute> {
    /// The corrections before and after the sublayer, for each tap. All come from the sublayer's input.
    corrections: [C::Mat; 2 * TAPS],
    before: Convolution<C>,
    after: Convolution<C>,
    norm: C::Row,
}
struct Layer<C: Compute> {
    around: [Around<C>; 2],
    q: C::Mat,
    k: C::Mat,
    v: C::Mat,
    out: C::Mat,
    norms: [C::Row; 2],
    ffn: GatedUnit<C>,
}
pub struct Flash<C: Compute> {
    pub config: Config,
    inputs: Vec<C::Mat>,
    known: C::Row,
    layers: Vec<Layer<C>>,
    norm: C::Row,
    zero: C::Row,
    gate: C::Mat,
    /// What tokens are like as the one before, and as the one after. They stay in host memory.
    pairs: [RowTable; 2],
}

/// The most tokens that the network at `path` guesses. None if there is no such network.
pub fn most(path: &Path) -> Result<Option<usize>> {
    folder(path)?.map(|dir| Ok(Config::read(&Shards::bare(&dir)?)?.block - 1)).transpose()
}
/// The folder of such a network, if `path` is one or the file in it.
pub fn folder(path: &Path) -> Result<Option<PathBuf>> {
    let dir = if path.is_dir() { path } else if path.extension().is_some_and(|e| e == "safetensors") { path.parent().unwrap_or(path) } else { return Ok(None) };
    let s = Shards::bare(dir)?;
    Ok(s.names("architectures").is_ok_and(|a| a == ["DFlash2DraftModel"]).then(|| dir.into()))
}

impl Config {
    fn read(s: &Shards) -> Result<Self> {
        let small = |key: &str| u32::try_from(s.int(key)?).map_err(|_| bad(format!("invalid {key}")));
        let own = |key: &str| s.int(&format!("dflash_config.{key}"));
        let head = small("head_dim")?;
        let known = s.names("dflash_config.tap_mode")? == ["readout"] && s.names("rope_parameters.rope_type")? == ["default"] && s.names("hidden_act")? == ["silu"];
        let c = Self {
            width: s.int("hidden_size")?,
            vocab: s.int("vocab_size")?,
            reads: s.list("dflash_config.target_layer_ids")?.iter().map(|&i| i as usize).collect(),
            model: s.int("num_target_layers")?,
            block: own("block_size")?,
            mask: small("dflash_config.mask_token_id")?,
            ffn: s.int("intermediate_size")?,
            eps: s.real("rms_norm_eps")?,
            context: small("max_position_embeddings")?,
            attention: AttentionShape::dense(small("num_attention_heads")?, small("num_key_value_heads")?, head, small("sliding_window")?, (Format::F16, Format::F16)),
            rope: Rope { dims: head, pairs: head / 2, base: s.real("rope_parameters.rope_theta")?, sides: (0, 0) },
            rank: own("selector_rank")?,
            candidates: own("selector_top_k")?,
        };
        let sliding = s.names("layer_types")?.iter().all(|k| k == "sliding_attention");
        let sizes = own("conv_kernel_size")? == TAPS && own("conv_group_size")? == GROUP && c.width.is_multiple_of(GROUP) && c.width > 0;
        let block = (2..=64).contains(&c.block) && !c.reads.is_empty() && (1..=256).contains(&c.candidates) && c.candidates <= c.vocab && (c.mask as usize) < c.vocab;
        if !(known && sliding && sizes && block && c.attention.fits() && head > 0 && head.is_multiple_of(2)) {
            return Err(bad("a DFlash 2 network of an unknown kind"));
        }
        Ok(c)
    }
    fn heads(&self) -> [usize; 2] {
        [self.attention.heads, self.attention.kv_heads].map(|n| (n * self.attention.head) as usize)
    }
}

impl<C: Compute> Flash<C> {
    /// For a model with rows of `width` values.
    pub fn open(path: &Path, o: &C, width: usize, vocab: usize) -> Result<Self> {
        let s = Shards::bare(path)?;
        let c = Config::read(&s)?;
        if (c.width, c.vocab) != (width, vocab) {
            return Err(bad(format!("{} is for a model of another size", path.display())));
        }
        let row = |name: &str, n: usize| o.row(&s.floats(&format!("{name}.weight"), &[n])?);
        let raw = |name: &str, cols: usize, rows: usize| s.raw(&format!("{name}.weight"), &[cols, rows]);
        let mat = |name: &str, cols: usize, rows: usize| o.mat(raw(name, cols, rows)?.smaller()?);
        let (w, [q, kv]) = (c.width, c.heads());
        let around = |name: String, norm: String| -> Result<Around<C>> {
            let all = raw(&format!("{name}.kernel_projection"), w, 2 * TAPS * w / GROUP)?;
            let base = s.floats(&format!("{name}.base_kernel"), &[w, TAPS, 2])?;
            let part = |i: usize| o.mat(all.rows(i * w / GROUP, w / GROUP)?.smaller()?);
            let taps = |i: usize| Convolution { base: [i, i + 1].map(|i| base[i * w..][..w].to_vec()), rows: RefCell::default() };
            Ok(Around {
                corrections: [part(0)?, part(1)?, part(2)?, part(3)?],
                before: taps(0),
                after: taps(2),
                norm: row(&norm, w)?,
            })
        };
        let layers = (0..s.int("num_hidden_layers")?).map(|i| {
            let n = |what: &str| format!("layers.{i}.{what}");
            let head = c.attention.head as usize;
            Ok(Layer {
                around: [around(n("attention_conv"), n("input_layernorm"))?, around(n("mlp_conv"), n("post_attention_layernorm"))?],
                q: mat(&n("self_attn.q_proj"), w, q)?,
                k: mat(&n("self_attn.k_proj"), w, kv)?,
                v: mat(&n("self_attn.v_proj"), w, kv)?,
                out: mat(&n("self_attn.o_proj"), q, w)?,
                norms: [row(&n("self_attn.q_norm"), head)?, row(&n("self_attn.k_norm"), head)?],
                ffn: GatedUnit { gate: mat(&n("mlp.gate_proj"), w, c.ffn)?, up: mat(&n("mlp.up_proj"), w, c.ffn)?, down: mat(&n("mlp.down_proj"), c.ffn, w)? },
            })
        });
        let layers = layers.collect::<Result<_>>()?;
        let joined = raw("fc", c.reads.len() * w, w)?;
        let table = |name: &str| RowTable::held(s.raw(&format!("candidate_selector.{name}_codebook"), &[c.rank, c.vocab])?);
        Ok(Self {
            inputs: (0..c.reads.len()).map(|i| o.mat(joined.columns(i * w..(i + 1) * w)?.smaller()?)).collect::<Result<_>>()?,
            known: row("hidden_norm", w)?,
            layers,
            norm: row("norm", w)?,
            zero: o.row(&vec![0.0; w])?,
            gate: mat("candidate_selector.hidden_projection", w, c.rank)?,
            pairs: [table("predecessor")?, table("successor")?],
            config: c,
        })
    }

    /// What the network keeps of a pass of the model, from the rows that `Config::reads` names.
    pub fn digest(&self, o: &C, rows: &[C::Row]) -> Result<C::Row> {
        if rows.len() != self.inputs.len() {
            return Err(bad("the draft network misses rows of the model"));
        }
        let mut sum = o.mul(&self.inputs[0], &rows[0])?;
        for (m, x) in self.inputs.iter().zip(rows).skip(1) {
            sum = o.add(&sum, &o.mul(m, x)?)?;
        }
        o.rms_norm(&sum, &self.known, self.config.eps)
    }

    fn convolve(&self, o: &C, c: &Convolution<C>, by: [&C::Row; TAPS], x: &C::Row) -> Result<C::Row> {
        let (w, n) = (self.config.width, o.size(x));
        let past = if n == w { self.zero.clone() } else { o.join(&[self.zero.clone(), o.part(x, 0, n - w)?])? };
        let mut kept = c.rows.borrow_mut();
        let base = match kept.take().filter(|k| k.0 == n) {
            Some(k) => &kept.insert(k).1,
            None => &kept.insert((n, [o.row(&c.base[0].repeat(n / w))?, o.row(&c.base[1].repeat(n / w))?])).1,
        };
        // A group is a row of its own here, with one factor.
        let mut y = o.streams(&o.add(&o.times(x, &base[0])?, &o.times(&past, &base[1])?)?, 1)?;
        o.write_plain(&mut y, by[0], x)?;
        o.write_plain(&mut y, by[1], &past)?;
        o.stream_rows(&y, GROUP)
    }
    /// `x` plus what `work` makes of it, between two convolutions.
    fn wrapped(&self, o: &C, a: &Around<C>, x: &C::Row, work: impl FnOnce(&C::Row) -> Result<C::Row>) -> Result<C::Row> {
        let y = o.rms_norm(x, &a.norm, self.config.eps)?;
        let [b0, b1, a0, a1] = o.mul_each(a.corrections.each_ref(), &y)?;
        let y = work(&self.convolve(o, &a.before, [&b0, &b1], &y)?)?;
        o.add(x, &self.convolve(o, &a.after, [&a0, &a1], &y)?)
    }

    /// Reads digested rows and then the block, if there is one: the last hidden rows of the block.
    fn run(&self, o: &C, s: &mut Sequence<C>, known: &C::Row, block: Option<C::Row>, ids: &[u32]) -> Result<Option<C::Row>> {
        let (c, a) = (&self.config, &self.config.attention);
        let (mut x, [wide, _], n) = (block, c.heads(), o.size(known) / c.width);
        s.advance(o, ids, |on, spans| {
            let at = Sequence::places(on, spans);
            // Nobody asks what the known rows would read.
            let still = o.row(&vec![0.0; n * wide])?;
            for (i, l) in self.layers.iter().enumerate() {
                let mut attend = |own: Option<&C::Row>| -> Result<C::Row> {
                    let turned = |x: &C::Row, norm, at: &[[u32; 3]]| o.rotate(&o.rms_norm(x, norm, c.eps)?, a.head as usize, c.rope, at);
                    let (all, q) = match own {
                        Some(y) => (o.join(&[known.clone(), y.clone()])?, o.join(&[still.clone(), turned(&o.mul(&l.q, y)?, &l.norms[0], &at[n..])?])?),
                        None => (known.clone(), still.clone()),
                    };
                    let [k, v] = o.mul_each([&l.k, &l.v], &all)?;
                    let x = Attention { q, k: turned(&k, &l.norms[1], &at)?, v, index: None };
                    o.attend(a, x, &mut Sequence::caches(on, i, spans))
                };
                let Some(h) = &x else {
                    attend(None)?;
                    continue;
                };
                let h = self.wrapped(o, &l.around[0], h, |y| {
                    let y = attend(Some(y))?;
                    o.mul(&l.out, &o.part(&y, n * wide, o.size(&y) - n * wide)?)
                })?;
                x = Some(self.wrapped(o, &l.around[1], &h, |y| l.ffn.forward(o, y))?);
            }
            Ok(())
        })?;
        x.map(|x| o.rms_norm(&x, &self.norm, c.eps)).transpose()
    }

    /// The best way through the candidates, with how likely each step is among those of its place.
    fn walk(&self, scores: &[f32], gates: &[f32], last: u32) -> Result<Vec<(u32, f32)>> {
        let (vocab, rank, n) = (self.config.vocab, self.config.rank, self.config.candidates);
        let best = parallel::map(scores.len() / vocab, |i| top(&scores[i * vocab..][..vocab], n));
        let after = self.pairs[1].tokens(&best.iter().flatten().map(|b| b.0).collect::<Vec<_>>())?;
        let (mut out, mut before) = (vec![], last);
        for ((best, after), gate) in best.iter().zip(after.chunks_exact(n * rank)).zip(gates.chunks_exact(rank)) {
            let like: Vec<f32> = self.pairs[0].tokens(&[before])?.iter().zip(gate).map(|(a, h)| a * h).collect();
            let all: Vec<f32> = best.iter().zip(after.chunks_exact(rank)).map(|(b, y)| b.1 + like.iter().zip(y).map(|(a, b)| a * b).sum::<f32>()).collect();
            let (i, p) = super::text::likeliest(&all);
            before = best[i].0;
            out.push((before, p));
        }
        Ok(out)
    }
}

/// The `n` highest scores and where they are, from high to low, the first of equal ones first.
fn top(scores: &[f32], n: usize) -> Vec<(u32, f32)> {
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(n + 1);
    let mut least = f32::NEG_INFINITY;
    for (at, part) in scores.chunks(64).enumerate() {
        // Nearly all are too low.
        if best.len() == n && part.iter().fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a }) <= least {
            continue;
        }
        for (i, &s) in part.iter().enumerate() {
            if best.len() < n || s > least {
                best.insert(best.partition_point(|b| b.1 >= s), ((at * 64 + i) as u32, s));
                best.truncate(n);
                least = best[best.len() - 1].1;
            }
        }
    }
    best
}

impl<C: Compute> Drafting<C> for Flash<C> {
    fn width(&self) -> usize {
        self.config.width
    }
    fn sequence(&self, o: &C, capacity: u32) -> Result<Sequence<C>> {
        let keeps: Vec<_> = self.layers.iter().map(|_| Keeps::Attention(&self.config.attention)).collect();
        Sequence::of(o, &keeps, capacity, self.config.context)
    }
    fn sequence_bytes(&self, capacity: u32) -> usize {
        self.layers.len() * self.config.attention.bytes(capacity)
    }
    fn marked_bytes(&self) -> usize {
        self.sequence_bytes(super::slide::marked(self.config.attention.window))
    }
    fn read(&self, o: &C, s: &mut Sequence<C>, known: &C::Row, next: &[u32]) -> Result<C::Row> {
        self.run(o, s, known, None, next)?;
        Ok(known.clone())
    }
    fn block(&self) -> Option<usize> {
        Some(self.config.block - 1)
    }
    fn guesses(&self, o: &C, s: &mut Sequence<C>, known: &C::Row, next: &[u32], most: usize, of: Target<C>) -> Result<Vec<(u32, f32)>> {
        let (Some(&last), most) = (next.last(), most.min(self.config.block - 1)) else { return Err(bad("nothing to go on from")) };
        if most == 0 {
            return Ok(vec![]);
        }
        let mut block = vec![self.config.mask; 1 + most];
        block[0] = last;
        let rows = o.row(&(of.embed)(&block)?)?;
        let hidden = self.run(o, s, known, Some(rows), &[next, &block].concat())?.ok_or_else(|| bad("the block is missing"))?;
        let w = self.config.width;
        let gates = o.mul(&self.gate, &o.part(&hidden, w, most * w)?)?;
        let (mut out, mut wide) = (vec![], None);
        // The scores of the whole vocabulary take as long as the layers, and often the first guesses are not worth more.
        while out.len() < most && (out.is_empty() || (of.more)(&out)) {
            let (at, n) = (out.len(), if out.is_empty() { AT_ONCE.min(most) } else { (most - out.len()).min(USUAL + 1) });
            let scores = o.host(&(of.scores)(&hidden, 1 + at, n)?)?;
            let gates = match &wide {
                Some(g) => g,
                None => wide.insert(o.host(&gates)?),
            };
            let before = out.last().map_or(last, |g: &(u32, f32)| g.0);
            out.extend(self.walk(&scores, &gates[at * self.config.rank..], before)?);
        }
        Ok(out)
    }
    fn logits(&self, _: &C::Row, _: usize) -> Result<C::Row> {
        Err(bad("this network guesses whole blocks"))
    }
}

/// A network with numbers of its own, for tests of models.
#[cfg(test)]
pub(crate) fn synthetic(dir: &Path, width: usize, vocab: usize, reads: &[usize], model: usize, seed: u32) -> std::collections::HashMap<String, Vec<f64>> {
    use super::compute::Raw;
    let mut r = super::testing::Random(seed);
    let (mut all, mut values) = (vec![], std::collections::HashMap::new());
    let mut put = |name: String, dims: &[usize], center: f32, spread: f32| {
        let x: Vec<f32> = (0..dims.iter().product()).map(|_| center + spread * r.unit()).collect();
        values.insert(name.clone(), x.iter().map(|&x| f64::from(x)).collect());
        all.push((name, Raw::of_floats(&x, dims.iter().map(|&d| d as u64).collect())));
    };
    let (w, s) = (width, (width as f32).sqrt().recip());
    put("fc.weight".into(), &[reads.len() * w, w], 0.0, s);
    put("hidden_norm.weight".into(), &[w], 1.0, 0.3);
    put("norm.weight".into(), &[w], 1.0, 0.3);
    put("candidate_selector.hidden_projection.weight".into(), &[w, 8], 0.0, 4.0 * s);
    put("candidate_selector.predecessor_codebook".into(), &[8, vocab], 0.0, 1.0);
    put("candidate_selector.successor_codebook".into(), &[8, vocab], 0.0, 1.0);
    for i in 0..2 {
        for name in ["attention_conv", "mlp_conv"] {
            put(format!("layers.{i}.{name}.base_kernel"), &[w, 2, 2], 0.5, 0.5);
            put(format!("layers.{i}.{name}.kernel_projection.weight"), &[w, w / 4], 0.0, s);
        }
        for (name, n) in [("input_layernorm", w), ("post_attention_layernorm", w), ("self_attn.q_norm", 32), ("self_attn.k_norm", 32)] {
            put(format!("layers.{i}.{name}.weight"), &[n], 1.0, 0.3);
        }
        for (name, a, b) in [("self_attn.q_proj", w, 128), ("self_attn.k_proj", w, 64), ("self_attn.v_proj", w, 64), ("self_attn.o_proj", 128, w), ("mlp.gate_proj", w, 96), ("mlp.up_proj", w, 96), ("mlp.down_proj", 96, w)] {
            put(format!("layers.{i}.{name}.weight"), &[a, b], 0.0, 2.0 * s);
        }
    }
    let config = format!(
        r#"{{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":{w},"intermediate_size":96,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"hidden_act":"silu","rms_norm_eps":1e-6,"rope_parameters":{{"rope_theta":10000.0,"rope_type":"default"}},"vocab_size":{vocab},"max_position_embeddings":4096,"num_target_layers":{model},"sliding_window":12,"layer_types":["sliding_attention","sliding_attention"],"dflash_config":{{"block_size":6,"mask_token_id":3,"target_layer_ids":{reads:?},"tap_mode":"readout","conv_kernel_size":2,"conv_group_size":16,"selector_rank":8,"selector_top_k":4}}}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), config).unwrap();
    crate::folder::tensors(&dir.join("model.safetensors"), &all);
    values
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cpu::compute::Cpu, engine::compute::Raw, engine::testing::{Random, dot, norm, sig}};
    use std::collections::HashMap;

    const W: usize = 64;
    const VOCAB: usize = 90;
    type Rows = Vec<Vec<f64>>;

    fn mul(w: &[f64], x: &[f64]) -> Vec<f64> {
        w.chunks_exact(x.len()).map(|r| dot(r, x)).collect()
    }
    fn turn(x: &[f64], at: usize) -> Vec<f64> {
        let (mut y, half) = (x.to_vec(), x.len() / 2);
        for i in 0..half {
            let (s, c) = (at as f64 / 10000f64.powf(i as f64 / half as f64)).sin_cos();
            (y[i], y[i + half]) = (c * x[i] - s * x[i + half], s * x[i] + c * x[i + half]);
        }
        y
    }
    /// The guesses after the known rows, and how likely each is, from the equations.
    fn reference(t: &HashMap<String, Vec<f64>>, known: &Rows, block: Rows, last: u32, head: &[f64]) -> Vec<(u32, f64)> {
        let mut x = block;
        for i in 0..2 {
            let g = |name: &str| &t[&format!("layers.{i}.{name}")][..];
            for (conv, gain) in [("attention_conv", "input_layernorm.weight"), ("mlp_conv", "post_attention_layernorm.weight")] {
                let y: Rows = x.iter().map(|x| norm(x, g(gain), 1e-6)).collect();
                let by: Rows = y.iter().map(|y| mul(g(&format!("{conv}.kernel_projection.weight")), y)).collect();
                let base = g(&format!("{conv}.base_kernel"));
                let mix = |x: &Rows, side: usize| -> Rows {
                    let factor = |r: usize, tap: usize, c: usize| base[(2 * side + tap) * W + c] + by[r][(2 * side + tap) * W / 16 + c / 16];
                    (0..x.len()).map(|r| (0..W).map(|c| factor(r, 0, c) * x[r][c] + if r > 0 { factor(r, 1, c) * x[r - 1][c] } else { 0.0 }).collect()).collect()
                };
                let y = mix(&y, 0);
                let y: Rows = if conv == "mlp_conv" {
                    let one = |y: &Vec<f64>| {
                        let (gate, up) = (mul(g("mlp.gate_proj.weight"), y), mul(g("mlp.up_proj.weight"), y));
                        mul(g("mlp.down_proj.weight"), &gate.iter().zip(&up).map(|(g, u)| g * sig(*g) * u).collect::<Vec<_>>())
                    };
                    y.iter().map(one).collect()
                } else {
                    let all: Vec<&Vec<f64>> = known.iter().chain(&y).collect();
                    let split = |name: &str, x: &[f64]| -> Rows { mul(g(name), x).chunks(32).map(<[f64]>::to_vec).collect() };
                    let k: Vec<Rows> = all.iter().enumerate().map(|(at, x)| split("self_attn.k_proj.weight", x).iter().map(|k| turn(&norm(k, g("self_attn.k_norm.weight"), 1e-6), at)).collect()).collect();
                    let v: Vec<Rows> = all.iter().map(|x| split("self_attn.v_proj.weight", x)).collect();
                    let one = |(r, y): (usize, &Vec<f64>)| {
                        let at = known.len() + r;
                        let of = |(h, q): (usize, &Vec<f64>)| {
                            let q = turn(&norm(q, g("self_attn.q_norm.weight"), 1e-6), at);
                            let seen = (at + 1).saturating_sub(12)..at + 1;
                            let p: Vec<f64> = seen.clone().map(|j| (dot(&q, &k[j][h / 2]) / 32f64.sqrt()).exp()).collect();
                            let sum: f64 = p.iter().sum();
                            (0..32).map(|c| seen.clone().zip(&p).map(|(j, p)| p / sum * v[j][h / 2][c]).sum::<f64>()).collect::<Vec<_>>()
                        };
                        mul(g("self_attn.o_proj.weight"), &split("self_attn.q_proj.weight", y).iter().enumerate().flat_map(of).collect::<Vec<_>>())
                    };
                    y.iter().enumerate().map(one).collect()
                };
                for (x, y) in x.iter_mut().flatten().zip(mix(&y, 1).iter().flatten()) {
                    *x += y;
                }
            }
        }
        let (mut before, mut out) = (last as usize, vec![]);
        let pair = |name: &str, id: usize| t[&format!("candidate_selector.{name}_codebook")][id * 8..][..8].to_vec();
        for x in &x[1..] {
            let h = norm(x, &t["norm.weight"], 1e-6);
            let (u, gate) = (mul(head, &h), mul(&t["candidate_selector.hidden_projection.weight"], &h));
            let mut ids: Vec<usize> = (0..VOCAB).collect();
            ids.sort_by(|&a, &b| u[b].total_cmp(&u[a]));
            let like: Vec<f64> = pair("predecessor", before).iter().zip(&gate).map(|(a, h)| a * h).collect();
            let s: Vec<f64> = ids[..4].iter().map(|&b| u[b] + dot(&like, &pair("successor", b))).collect();
            let best = (0..4).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap();
            before = ids[best];
            out.push((before as u32, 1.0 / s.iter().map(|x| (x - s[best]).exp()).sum::<f64>()));
        }
        out
    }

    fn matches_the_equations<C: Compute>(o: C) {
        let dir = std::env::temp_dir().join(format!("passivator-flash-{}-{}", std::process::id(), std::any::type_name::<C>().len()));
        let t = synthetic(&dir, W, VOCAB, &[1, 4], 4, 9);
        assert_eq!(folder(&dir).unwrap().as_ref(), Some(&dir));
        assert!(Flash::open(&dir, &o, W, VOCAB + 1).is_err());
        let net = Flash::open(&dir, &o, W, VOCAB).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let mut r = Random(31);
        let mut some = |n: usize, by: f32| -> Vec<f32> { (0..n).map(|_| by * r.unit()).collect() };
        let (head, table, seen) = (some(W * VOCAB, 0.4), some(W * VOCAB, 1.0), [some(40 * W, 1.0), some(40 * W, 1.0)]);
        let wide = |x: &[f32]| -> Vec<f64> { x.iter().map(|&x| f64::from(x)).collect() };
        let known: Rows = (0..40).map(|i| norm(&mul(&t["fc.weight"], &wide(&[&seen[0][i * W..][..W], &seen[1][i * W..][..W]].concat())), &t["hidden_norm.weight"], 1e-6)).collect();
        let m = o.mat(Raw::of_floats(&head, vec![W as u64, VOCAB as u64])).unwrap();
        let embed = |ids: &[u32]| Ok(ids.iter().flat_map(|&i| table[i as usize * W..][..W].to_vec()).collect());
        let scores = |x: &C::Row, row: usize, n: usize| o.mul(&m, &o.part(x, row * W, n * W)?);
        let rows = net.digest(&o, &[o.row(&seen[0]).unwrap(), o.row(&seen[1]).unwrap()]).unwrap();
        let mut s = net.sequence(&o, 60).unwrap();
        // Guesses leave nothing behind, however the rows before them came in. The window is shorter than the text.
        for (from, to, most) in [(0, 1, 5), (1, 9, 5), (9, 30, 3), (30, 31, 5), (31, 40, 1)] {
            let last = to as u32 + 7;
            let (part, ids) = (o.part(&rows, from * W, (to - from) * W).unwrap(), vec![last; to - from]);
            let block = std::iter::once(last).chain(std::iter::repeat_n(3, most)).map(|i| wide(&table[i as usize * W..][..W])).collect();
            let want = reference(&t, &known[..to].to_vec(), block, last, &wide(&head));
            for again in [true, false] {
                s.tentative = true;
                let got = net.guesses(&o, &mut s, &part, &ids, most, Target { embed: &embed, scores: &scores, more: &|_| true }).unwrap();
                assert_eq!((got.len(), s.tokens() as usize), (most, to + most + 1));
                for (g, w) in got.iter().zip(&want) {
                    assert!(g.0 == w.0 && (f64::from(g.1) - w.1).abs() < 4e-3, "after {to}: {got:?}, expected {want:?}");
                }
                s.undo(&o, if again { from } else { to }).unwrap();
            }
            s.tentative = false;
        }
        // The same rows without a guess.
        let mut other = net.sequence(&o, 60).unwrap();
        net.read(&o, &mut other, &o.part(&rows, 0, 39 * W).unwrap(), &[5; 39]).unwrap();
        let end = |s: &mut Sequence<C>, from: usize| net.guesses(&o, s, &o.part(&rows, from * W, (40 - from) * W).unwrap(), &vec![8; 40 - from], 5, Target { embed: &embed, scores: &scores, more: &|_| true }).unwrap();
        let mut whole = net.sequence(&o, 60).unwrap();
        for (a, b) in end(&mut other, 39).iter().zip(&end(&mut whole, 0)) {
            assert!(a.0 == b.0 && (a.1 - b.1).abs() < 4e-3);
        }
    }
    #[test]
    fn cpu_matches_the_equations() {
        matches_the_equations(Cpu);
    }
    #[cfg(backend = "vulkan")]
    #[test]
    #[ignore = "requires Vulkan"]
    fn vulkan_matches_the_equations() {
        matches_the_equations(crate::gpu::vulkan::compute::Vulkan::new(&crate::gpu::vulkan::Engine::new(0).unwrap(), 0));
    }
    #[cfg(backend = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn gpu_matches_the_equations() {
        matches_the_equations(crate::gpu::compute::Cuda::new(&crate::gpu::Engine::new(0).unwrap(), 0));
    }
    #[test]
    fn the_highest_scores() {
        let x: Vec<f32> = (0..500).map(|i| ((i * 37) % 101) as f32).collect();
        let mut want: Vec<(u32, f32)> = x.iter().enumerate().map(|(i, &x)| (i as u32, x)).collect();
        want.sort_by(|a, b| b.1.total_cmp(&a.1));
        assert_eq!(top(&x, 9), want[..9]);
    }
}
