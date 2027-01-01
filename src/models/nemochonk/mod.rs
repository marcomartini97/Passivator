//! Mistral 5 Nano (NemoChonk): recurrent DeltaProduct mixers, sparse attention and routed experts on three residual
//! streams.
//!
//! Only what is particular to the model is here. The pass runs on any [`Compute`].
mod files;
#[cfg(test)]
mod tests;

use crate::{
    cpu::kv::Format,
    engine::{
        compute::{Attention, AttentionShape, Batch, Compute, Decoder, DeltaWeights, Drafting, Index, Keeps, OutputGate, Recurrent, STREAMS, Sequence, bad},
        flash::{self, Flash},
        rows::{DeltaShape, Span},
    },
    experts::routed::{Experts, Routing},
    rows::RowTable,
    tokenizer::Chat,
    vision::view::Marks,
};
use files::Files;
use std::{
    cell::RefCell,
    io::Result,
    path::Path,
};

#[derive(Clone, Debug)]
pub struct Config {
    pub pattern: String,
    pub width: usize,
    pub vocab: usize,
    pub context: u32,
    pub eps: f32,
    pub attention: AttentionShape,
    pub index_eps: f32,
    pub delta: DeltaShape,
    pub streams: usize,
    pub routing: Routing,
    pub stop: u32,
    /// Blocks whose input a draft network from elsewhere reads.
    taps: Vec<usize>,
}
impl Config {
    fn check(&self) -> Result<()> {
        let c = self;
        if c.attention.fits() && c.delta.fits() && c.routing.fits() && c.streams <= STREAMS { Ok(()) } else { Err(bad("unsupported NemoChonk variant")) }
    }
}
/// How a sublayer reads the streams and writes its update back.
struct Gates<C: Compute> {
    read: C::Gate,
    norm: C::Row,
    write: C::Gate,
}
enum Mixer<C: Compute> {
    Delta(Recurrent<C>),
    Attention { qkv: [C::Mat; 3], out: C::Mat, q: C::Mat, k: C::Mat, w: C::Mat, q_norm: [C::Row; 2], k_norm: [C::Row; 2] },
}
struct Moe<C: Compute> {
    layer: usize,
    read: C::Gate,
    norm: C::Row,
    router: C::Mat,
    bias: Vec<f32>,
    down: C::Mat,
    mid: C::Row,
    up: C::Mat,
}
struct Ffn<C: Compute> {
    gates: Gates<C>,
    up: C::Mat,
    down: C::Mat,
    moe: Option<Moe<C>>,
}
struct Block<C: Compute> {
    gates: Gates<C>,
    mixer: Mixer<C>,
    ffn: Option<Ffn<C>>,
}

/// Guesses the token after the next one: a layer on a plain residual that joins a hidden row with the next token.
struct Drafter<C: Compute> {
    /// The norm and the projection of the token's embedding, then of the hidden row.
    inputs: [(C::Row, C::Mat); 2],
    block: Block<C>,
    norm: C::Row,
}

pub struct Nemo<C: Compute> {
    pub config: Config,
    pub compute: C,
    blocks: Vec<Block<C>>,
    drafter: Option<Drafter<C>>,
    readout: C::Gate,
    norm: C::Row,
    head: C::Mat,
    embedding: RowTable,
    /// A draft network of its own kind, and what it reads of the last pass.
    flash: Option<(Flash<C>, RefCell<Vec<C::Row>>)>,
    has_draft_layer: bool,
    experts: RefCell<Experts>,
}

impl<C: Compute> Nemo<C> {
    /// `ram`: the most bytes of host memory for experts. `drafts`: whether to load the draft layer, if there is one.
    /// `formats`: how keys and values are kept.
    pub fn open(path: impl AsRef<Path>, compute: C, ram: usize, drafts: bool, formats: (Format, Format)) -> Result<Self> {
        Self::with_head(path, None, compute, ram, drafts, formats)
    }
    /// The same with the draft layer of another file, if there is one.
    pub fn with_head(path: impl AsRef<Path>, head: Option<&Path>, compute: C, ram: usize, drafts: bool, formats: (Format, Format)) -> Result<Self> {
        let (mut l, mut c) = Files::open(path.as_ref())?;
        c.attention.formats = formats;
        c.check()?;
        let flash = match head.map(flash::folder).transpose()?.flatten() {
            Some(dir) => Some(Self::flash(&dir, &compute, &mut c)?),
            None => None,
        };
        let mut head = head.filter(|_| flash.is_none()).map(|p| Files::head(p, &c)).transpose()?;
        let keep_own_experts = drafts && flash.is_none() && head.is_none();
        let experts = l.experts(&c, ram, head.as_ref(), keep_own_experts)?;
        let embedding = l.embedding(&c)?;
        let mut blocks: Vec<Block<C>> = Vec::new();
        let mut routed = 0;
        for (i, kind) in c.pattern.chars().enumerate() {
            match kind {
                'M' | '*' => blocks.push(Block {
                    gates: Self::gates(&compute, &mut l, &c, &format!("blk.{i}.attn"), c.streams)?,
                    mixer: Self::mixer(&compute, &mut l, &c, &format!("blk.{i}"), kind == '*')?,
                    ffn: None,
                }),
                'E' | '-' => {
                    // Experts are named after the mixer that they share a block with.
                    let at = if kind == 'E' { i.wrapping_sub(1) } else { i };
                    let b = blocks.last_mut().filter(|b| b.ffn.is_none());
                    let b = b.ok_or_else(|| bad("feed-forward layer without a mixer"))?;
                    b.ffn = Some(Self::ffn(&compute, &mut l, &c, &format!("blk.{at}"), c.streams, (kind == 'E').then_some(routed))?);
                    routed += usize::from(kind == 'E');
                }
                k => return Err(bad(format!("unknown sublayer {k:?}"))),
            }
        }
        if blocks.is_empty() || routed > experts.layers() {
            return Err(bad("the pack misses layers"));
        }
        let has_own_draft = flash.is_none() && head.is_none() && l.has("mtp.eh_proj");
        let own = drafts && has_own_draft && routed < experts.layers();
        let from = head.as_mut().or(own.then_some(&mut l));
        let drafter = from.map(|l| Self::drafter(&compute, l, &c, routed)).transpose()?;
        let has_draft_layer = drafter.is_some() || flash.is_some() || has_own_draft;
        let readout = compute.gate(&l.reads("readout", c.streams)?)?;
        let norm = compute.row(&l.floats("output_norm", &[c.width])?)?;
        let head = compute.mat(l.raw("output", &[c.width, c.vocab])?)?;
        let mut m = Self {
            compute,
            blocks,
            drafter,
            readout,
            norm,
            head,
            embedding,
            flash,
            has_draft_layer,
            experts: RefCell::new(experts),
            config: c,
        };
        m.compute.place(m.experts.get_mut(), 0)?;
        Ok(m)
    }

    /// It reads the normed input of some sublayers, which count as they do in the pattern, and the last hidden rows.
    fn flash(dir: &Path, o: &C, c: &mut Config) -> Result<(Flash<C>, RefCell<Vec<C::Row>>)> {
        let f = Flash::open(dir, o, c.width, c.vocab)?;
        let mixer = |&i: &usize| c.pattern.chars().nth(i).filter(|k| matches!(k, 'M' | '*')).map(|_| c.pattern.chars().take(i).filter(|k| matches!(k, 'M' | '*')).count());
        let taps = match f.config.reads.split_last() {
            Some((&end, rest)) if end == c.pattern.len() && f.config.model == end && rest.is_sorted() => rest.iter().map(mixer).collect::<Option<Vec<_>>>(),
            _ => None,
        };
        c.taps = taps.ok_or_else(|| bad(format!("{} reads layers that this model does not have", dir.display())))?;
        Ok((f, RefCell::default()))
    }

    fn drafter(o: &C, l: &mut Files, c: &Config, layer: usize) -> Result<Drafter<C>> {
        let joined = l.raw("mtp.eh_proj", &[2 * c.width, c.width])?;
        let mut input = |norm: &str, i: usize| -> Result<_> {
            Ok((o.row(&l.floats(norm, &[c.width])?)?, o.mat(joined.columns(i * c.width..(i + 1) * c.width)?)?))
        };
        Ok(Drafter {
            inputs: [input("mtp.enorm", 0)?, input("mtp.hnorm", 1)?],
            block: Block {
                gates: Self::gates(o, l, c, "mtp.attn", 1)?,
                mixer: Self::mixer(o, l, c, "mtp", true)?,
                ffn: Some(Self::ffn(o, l, c, "mtp", 1, Some(layer))?),
            },
            norm: o.row(&l.floats("mtp.norm", &[c.width])?)?,
        })
    }

    fn gates(o: &C, l: &mut Files, c: &Config, name: &str, streams: usize) -> Result<Gates<C>> {
        let (read, write) = (l.reads(&format!("{name}_read"), streams)?, l.writes(name, streams)?);
        Ok(Gates {
            read: o.gate(&read)?,
            norm: o.row(&l.floats(&format!("{name}_norm"), &[c.width])?)?,
            write: o.gate(&write)?,
        })
    }

    fn mixer(o: &C, l: &mut Files, c: &Config, b: &str, attention: bool) -> Result<Mixer<C>> {
        let n = |what: &str| format!("{b}.{what}");
        if attention {
            let a = c.attention;
            let (q, one) = ((a.heads * a.head) as usize, a.head as usize);
            let (iq, ik) = ((a.index_heads * a.index_width) as usize, a.index_width as usize);
            let [index_k, index_w] = l.index(b, c.width, ik, a.index_heads as usize)?;
            let [query, key, value] = l.qkv(b, c.width, [q, one, one])?;
            let qkv = [o.mat(query)?, o.mat(key)?, o.mat(value)?];
            let mut mat = |what: &str, a: usize, b: usize| o.mat(l.raw(&n(what), &[a, b])?);
            let (out, index) = (mat("attn_out", q, c.width)?, mat("idx_q", c.width, iq)?);
            let mut row = |what: &str, w: usize| o.row(&l.floats(&n(what), &[w])?);
            return Ok(Mixer::Attention {
                qkv,
                out,
                q: index,
                k: o.mat(index_k)?,
                w: o.mat(index_w)?,
                q_norm: [row("idx_q_norm", c.width)?, row("idx_q_norm_b", c.width)?],
                k_norm: [row("idx_k_norm", ik)?, row("idx_k_norm_b", ik)?],
            });
        }
        let DeltaShape { heads, keys, values, steps } = c.delta;
        let (h, s) = (heads as usize, steps as usize);
        let (q, v) = (h * keys as usize, h * values as usize);
        let (channels, wide) = (q + s * q + s * v, v);
        let mut input = |part: usize, rows: usize| o.mat(l.delta_input(b, part, &[c.width, rows])?);
        let [q, k, v, g] = [input(0, q)?, input(1, s * q)?, input(2, s * v)?, input(3, v)?];
        let parts = [q, k, v, g, o.mat(l.delta_rates(b, c.width)?)?];
        let out = o.mat(l.raw(&n("gdp_out"), &[wide, c.width])?)?;
        let mut decay = l.delta_decay(b, h)?;
        decay.extend(l.floats(&n("gdp_dt_bias"), &[h])?);
        let w = DeltaWeights {
            shape: c.delta,
            key_heads: c.delta.heads,
            gate: OutputGate::Silu,
            taps: l.delta_taps(b, channels)?,
            decay,
            norm: l.floats(&n("gdp_norm"), &[wide])?,
            eps: c.eps,
        };
        Ok(Mixer::Delta(Recurrent { parts, w: o.delta(w)?, out }))
    }

    fn ffn(o: &C, l: &mut Files, c: &Config, b: &str, streams: usize, routed: Option<usize>) -> Result<Ffn<C>> {
        let n = |what: &str| format!("{b}.{what}");
        let gates = Self::gates(o, l, c, &n("ffn"), streams)?;
        let Some(layer) = routed else {
            let hidden = l.count(&n("ffn_up"))?;
            let up = o.mat(l.raw(&n("ffn_up"), &[c.width, hidden])?)?;
            let down = o.mat(l.raw(&n("ffn_down"), &[hidden, c.width])?)?;
            return Ok(Ffn { gates, up, down, moe: None });
        };
        let moe = Moe {
            layer,
            read: o.gate(&l.reads(&n("moe_read"), streams)?)?,
            norm: o.row(&l.floats(&n("moe_norm"), &[c.width])?)?,
            router: o.mat(l.raw(&n("moe_router"), &[c.width, c.routing.per_layer])?)?,
            bias: l.floats(&n("moe_router_bias"), &[c.routing.per_layer])?,
            down: o.mat(l.raw(&n("moe_lat_down"), &[c.width, c.routing.latent])?)?,
            mid: o.row(&l.floats(&n("moe_lat_norm"), &[c.routing.latent])?)?,
            up: o.mat(l.raw(&n("moe_lat_up"), &[c.routing.latent, c.width])?)?,
        };
        let up = o.mat(l.raw(&n("shexp_up"), &[c.width, c.routing.width])?)?;
        let down = o.mat(l.raw(&n("shexp_down"), &[c.routing.width, c.width])?)?;
        Ok(Ffn { gates, up, down, moe: Some(moe) })
    }

    fn mix(&self, b: &Block<C>, i: usize, x: &C::Row, n: u32, on: &mut Batch<C>, spans: &[Span]) -> Result<C::Row> {
        let (o, c) = (&self.compute, &self.config);
        match &b.mixer {
            Mixer::Delta(r) => r.forward(o, x, n, i, on, spans),
            Mixer::Attention { qkv: [q, k, v], out, q: iq, k: ik, w, q_norm, k_norm } => {
                let [index, q, k, v, w] = o.mul_each([ik, q, k, v, w], x)?;
                let a = Attention {
                    q,
                    k,
                    v,
                    index: Some(Index {
                        q: o.mul(iq, &o.layer_norm(x, &q_norm[0], &q_norm[1], c.index_eps)?)?,
                        k: o.layer_norm(&index, &k_norm[0], &k_norm[1], c.index_eps)?,
                        w: Some(w),
                        pool: None,
                    }),
                };
                o.mul(out, &o.attend(&c.attention, a, &mut Sequence::caches(on, i, spans))?)
            }
        }
    }

    /// The blocks on `n` rows of the streams `x`.
    /// `seen` gets the input of each.
    fn run(&self, blocks: &[Block<C>], x: &mut C::Streams, n: u32, on: &mut Batch<C>, spans: &[Span], experts: &mut Experts, mut seen: impl FnMut(usize, &C::Row)) -> Result<()> {
        let (o, c) = (&self.compute, &self.config);
        for (i, b) in blocks.iter().enumerate() {
            let input = o.rms_norm(&o.read(x, &b.gates.read)?, &b.gates.norm, c.eps)?;
            seen(i, &input);
            // The routed experts read the streams before the mixer writes to them.
            let routed = match b.ffn.as_ref().and_then(|f| f.moe.as_ref()) {
                Some(m) => {
                    let r = o.rms_norm(&o.read(x, &m.read)?, &m.norm, c.eps)?;
                    let [scores, latent] = o.within("router", || o.mul_each([&m.router, &m.down], &r))?;
                    Some((m, scores, latent))
                }
                None => None,
            };
            let mut shared = None;
            let mut main = || o.within("streams and norms", || -> Result<()> {
                let mixer = if matches!(b.mixer, Mixer::Delta(_)) { "recurrence" } else { "attention" };
                let update = o.within(mixer, || self.mix(b, i, &input, n, on, spans))?;
                o.write(x, &b.gates.write, &update)?;
                if let Some(f) = &b.ffn {
                    let r = o.rms_norm(&o.read(x, &f.gates.read)?, &f.gates.norm, c.eps)?;
                    shared = Some(o.within("dense feed-forward", || o.mul(&f.down, &o.mul_capped(&f.up, &r, c.routing.cap)?))?);
                }
                Ok(())
            });
            let Some((m, scores, latent)) = routed else {
                main()?;
                if let (Some(f), Some(y)) = (&b.ffn, shared) {
                    o.write(x, &f.gates.write, &y)?;
                }
                continue;
            };
            let y = o.within("experts", || {
                let y = o.experts(experts, m.layer, &m.bias, &scores, &latent, &mut main)?;
                o.mul(&m.up, &o.rms_norm(&y, &m.mid, c.eps)?)
            })?;
            let y = o.add(&y, &shared.ok_or_else(|| bad("experts ran without their mixer"))?)?;
            o.write(x, &b.ffn.as_ref().unwrap().gates.write, &y)?;
        }
        Ok(())
    }
}

impl<C: Compute> Nemo<C> {
    /// What each layer of a sequence remembers.
    fn keeps(&self) -> Vec<Keeps<'_, C>> {
        let blocks = self.blocks.iter().map(|b| match &b.mixer {
            Mixer::Delta(r) => Keeps::Delta(&r.w),
            Mixer::Attention { .. } => Keeps::Attention(&self.config.attention),
        });
        blocks.collect()
    }
}
impl<C: Compute> Decoder<C> for Nemo<C> {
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
            efforts: &[
                ("high", "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"),
                ("low", "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]"),
                ("max", "[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS]"),
            ],
            // [IMG], and [IMG_BREAK] and [IMG_END] after its lines.
            images: Some(Marks { image: 10, around: None, lines: Some((12, 13)), grid: false }),
            ..Chat::INST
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

    fn pass(&self, on: &mut Batch<C>, spans: &[Span], emb: &[f32], experts: Option<&mut Experts>) -> Result<C::Row> {
        let experts = experts.ok_or_else(|| std::io::Error::other("missing routed experts"))?;
        let (o, c) = (&self.compute, &self.config);
        let mut x = o.streams(&o.row(emb)?, c.streams)?;
        let mut rows = vec![];
        self.run(&self.blocks, &mut x, (emb.len() / c.width) as u32, on, spans, experts, |i, input| {
            if c.taps.contains(&i) {
                rows.push(input.clone());
            }
        })?;
        let hidden = o.rms_norm(&o.read(&x, &self.readout)?, &self.norm, c.eps)?;
        if let Some((f, notes)) = &self.flash {
            rows.push(hidden.clone());
            notes.borrow_mut().push(o.within("drafts", || f.digest(o, &rows))?);
        }
        Ok(hidden)
    }
    fn scores(&self, hidden: &C::Row, row: usize, n: usize) -> Result<C::Row> {
        let w = self.config.width;
        self.compute.mul(&self.head, &self.compute.part(hidden, row * w, n * w)?)
    }
    fn drafting(&self) -> Option<&dyn Drafting<C>> {
        let own = self.drafter.is_some().then_some(self as &dyn Drafting<C>);
        self.flash.as_ref().map(|f| &f.0 as _).or(own)
    }
    fn has_draft_layer(&self) -> bool {
        self.has_draft_layer
    }
    fn notes(&self) -> Option<&RefCell<Vec<C::Row>>> {
        self.flash.as_ref().map(|f| &f.1)
    }
}

impl<C: Compute> Drafting<C> for Nemo<C> {
    fn width(&self) -> usize {
        self.config.width
    }
    fn sequence_bytes(&self, capacity: u32) -> usize {
        self.config.attention.bytes(capacity)
    }
    fn sequence(&self, o: &C, capacity: u32) -> Result<Sequence<C>> {
        Sequence::of(o, &[Keeps::Attention(&self.config.attention)], capacity, self.config.context)
    }
    fn read(&self, o: &C, s: &mut Sequence<C>, hidden: &C::Row, next: &[u32]) -> Result<C::Row> {
        let c = &self.config;
        let d = self.drafter.as_ref().ok_or_else(|| bad("the model has no draft layer"))?;
        let token = o.row(&self.embed(next)?)?;
        let part = |x: &C::Row, (norm, m): &(C::Row, C::Mat)| o.mul(m, &o.rms_norm(x, norm, c.eps)?);
        let joined = o.add(&part(&token, &d.inputs[0])?, &part(hidden, &d.inputs[1])?)?;
        let mut x = o.streams(&joined, 1)?;
        s.advance(o, next, |on, spans| {
            self.run(std::slice::from_ref(&d.block), &mut x, next.len() as u32, on, spans, &mut self.experts.borrow_mut(), |_, _| {})
        })?;
        o.rms_norm(&o.read(&x, &o.gate(&[1.0])?)?, &d.norm, c.eps)
    }
    fn logits(&self, hidden: &C::Row, row: usize) -> Result<C::Row> {
        Decoder::logits(self, hidden, row)
    }
}
