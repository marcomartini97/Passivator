//! Keys and values, latents and the keys of a sparse index on the device, as in `cpu::sparse` and `cpu::latent`.
use super::{
    Engine, Vector,
    compute::{Vulkan, small},
    driver::Buffer,
    kernels::{Reach, Shader, words},
    shader::{Epilogue, HIGH, PanelPlaces, To, panel_plan, panel_words},
    spirv::LANES,
};
use crate::{
    cpu::kv::Format,
    engine::{
        compute::{Attention, AttentionShape, Pool, Rope, bad},
        latent::{LatentShape, Latents},
        rows::{Places, Span},
        shelf::{self, Bytes, Kept},
        slide::{Room, Slide},
    },
};
use std::io::Result;

/// Scores of tokens that are there at a time. A pass with more goes on in parts.
const SCORES: usize = 16 << 20;
/// From so many tokens on, the tensor cores score all rows of the cache.
const DENSE: u32 = 32;
/// Fewer tokens than this have so few vectors that their keys go to many groups.
const SPREAD: u32 = 8;

/// Stored rows of `width` values, some for each token, backed by shared [`crate::gpu::state::Stored`].
struct Rows {
    stored: crate::gpu::state::Stored<super::Device>,
    /// Rows of a token.
    each: usize,
    /// Tokens that fit.
    capacity: u32,
}
impl Rows {
    fn new(e: &Engine, format: Format, width: usize, each: usize, capacity: u32) -> Result<Self> {
        if each == 0 {
            return Err(bad("K/V format requires at least one head"));
        }
        let capacity = capacity.max(1);
        let stored = crate::gpu::state::Stored::new(e, format, small(width)?, each * capacity as usize)?;
        // Kernels count words in 32 bits.
        small(stored.data.size() / 4)?;
        Ok(Self { stored, each, capacity })
    }
    fn bytes(&self, tokens: u32) -> usize {
        self.stored.stride() * self.each * tokens as usize
    }
    /// The same rows with other memory for `capacity`, preserving `[0..sink]` and skipping `drop` after `sink`.
    fn moved(&self, e: &Engine, sink: u32, drop: u32, tokens: u32, capacity: u32) -> Result<Self> {
        let new = Self::new(e, self.stored.format, self.stored.width as usize, self.each, capacity.max(tokens - drop))?;
        let sink = sink.min(tokens);
        if sink > 0 {
            e.0.copy_part(&new.stored.data, 0, &self.stored.data, 0, self.bytes(sink))?;
        }
        if tokens > sink + drop {
            e.0.copy_part(&new.stored.data, self.bytes(sink), &self.stored.data, self.bytes(sink + drop), self.bytes(tokens - sink - drop))?;
        }
        Ok(new)
    }
    /// Makes room for `more` rows after the `tokens` that are there. How many of the oldest are gone.
    fn room(all: &mut [&mut Self], e: &Engine, slide: &mut Slide, tokens: u32, more: u32) -> Result<u32> {
        let capacity = all.iter().map(|r| r.capacity).min().unwrap_or(0);
        let drop = match slide.room(tokens, more, capacity)? {
            Room::Enough => return Ok(0),
            Room::Shift { sink, drop } => {
                for r in all {
                    let (dst, from, size) = (r.bytes(sink), r.bytes(sink + drop), r.bytes(tokens - sink - drop));
                    if size > 0 {
                        e.0.copy_part(&r.stored.data, dst, &r.stored.data, from, size)?;
                    }
                }
                drop
            }
            Room::Move { sink, drop, capacity } => {
                for r in all {
                    **r = r.moved(e, sink, drop, tokens, capacity)?;
                }
                drop
            }
        };
        slide.dropped(drop);
        Ok(drop)
    }
    /// Stores the rows of `tokens` tokens from `from` on in `x`, which is in the basis of the format, as those from `at` on.
    fn store(&self, e: &Engine, x: &Vector, from: usize, at: u32, tokens: usize) -> Result<()> {
        if (from + tokens) * self.each * self.stored.width as usize > x.elements() || at as usize + tokens > self.capacity as usize {
            return Err(bad("rows do not fit their cache"));
        }
        <super::Device as crate::gpu::Device>::kv_store(
            e,
            x,
            small(from * self.each)?,
            &self.stored,
            small(at as usize * self.each)?,
            small(tokens * self.each)?,
        )
    }
    fn save(&self, e: &Engine, tokens: u32) -> Result<Bytes> {
        e.save_part(&self.stored.data, self.bytes(tokens))
    }
    fn load(&mut self, e: &Engine, b: &Bytes, tokens: u32) -> Result<()> {
        if tokens > self.capacity {
            *self = Self::new(e, self.stored.format, self.stored.width as usize, self.each, tokens)?;
        }
        e.load_part(&self.stored.data, b, self.bytes(tokens))
    }
}

/// Keys that stand for `ratio` tokens each, of the first ones to the last complete group.
struct Index {
    ratio: u32,
    width: usize,
    heads: usize,
    top: u32,
    /// Tokens at the end that the choice of a token leaves out when it counts groups: its own, for latents.
    apart: u32,
    keys: Buffer,
    /// Groups that fit.
    capacity: u32,
    /// What the tokens from `base` on give to the key of their group.
    parts: Vec<Option<Vector>>,
    base: u32,
}
/// How a group becomes a key.
struct Pooling<'a> {
    bias: Option<&'a Vector>,
    gain: &'a Vector,
    eps: f32,
    rope: Rope,
    /// The first value that turns, and whether it does so with its neighbour.
    still: usize,
    near: bool,
}
/// What the tokens of a part of a pass chose: a list for each of them, or one for all.
#[derive(Clone)]
struct Lists {
    x: Vector,
    /// Words of a list. 0: all tokens use the first.
    each: u32,
    /// For one list: the rows of its keys, and the first of those after them.
    of: Option<(u32, u32)>,
}
impl Index {
    fn new(e: &Engine, (ratio, width, heads, top): (u32, u32, u32, u32), apart: u32, parts: usize, tokens: u32) -> Result<Self> {
        let capacity = (tokens / ratio).max(1);
        let keys = e.0.allocate(4 * width as usize * capacity as usize, false)?;
        Ok(Self { ratio, width: width as usize, heads: heads as usize, top, apart, keys, capacity, parts: vec![None; parts], base: 0 })
    }
    fn grow(&mut self, e: &Engine, tokens: u32) -> Result<()> {
        if tokens / self.ratio > self.capacity {
            let capacity = tokens / self.ratio;
            let keys = e.0.allocate(4 * self.width * capacity as usize, false)?;
            e.0.copy(&keys, 0, &self.keys)?;
            (self.keys, self.capacity) = (keys, capacity);
        }
        Ok(())
    }
    /// Keeps the parts of `tokens` tokens from `from` on.
    fn keep(&mut self, e: &Engine, from: u32, tokens: u32) -> Result<()> {
        for p in &mut self.parts {
            *p = match p {
                Some(x) if tokens > 0 => Some(e.part(x, (from - self.base) as usize * self.width, tokens as usize * self.width)?),
                _ => None,
            };
        }
        self.base = from;
        Ok(())
    }
    /// Forgets the parts of keys that are complete, where the text has `tokens`.
    fn begin(&mut self, e: &Engine, tokens: u32) -> Result<()> {
        let full = (tokens - self.base) / self.ratio * self.ratio;
        if full > 0 { self.keep(e, self.base + full, tokens - self.base - full) } else { Ok(()) }
    }
    fn truncate(&mut self, e: &Engine, tokens: u32) -> Result<()> {
        if tokens < self.base {
            // The parts are gone, so a key has to end here.
            assert!(tokens.is_multiple_of(self.ratio), "cannot cut inside an old index key");
            self.parts.fill(None);
            self.base = tokens;
        }
        self.keep(e, self.base, tokens - self.base)
    }
    /// Adds the rows `span` of each of `new` after `tokens` others, and the keys of the groups that they complete.
    fn add(&mut self, o: &Vulkan, new: &[&Vector], span: Span, tokens: u32, pool: Option<Pooling>, places: &Places) -> Result<()> {
        let (e, w) = (o.engine(), self.width);
        for (p, x) in self.parts.iter_mut().zip(new) {
            let x = e.part(x, span.at as usize * w, span.rows as usize * w)?;
            *p = Some(match p.take() {
                Some(p) => e.join(&[p, x])?,
                None => x,
            });
        }
        let (have, all) = (tokens / self.ratio, (tokens + span.rows) / self.ratio);
        if all == have {
            return Ok(());
        }
        self.grow(e, all * self.ratio)?;
        let parts = self.parts[0].as_ref().ok_or_else(|| bad("an index without keys"))?;
        let first = have * self.ratio - self.base;
        let n = (all - have) as usize * w;
        let keys = match pool {
            None if self.ratio == 1 => e.part(parts, first as usize * w, n)?,
            None => return Err(bad("pooled index keys need a norm")),
            Some(p) => {
                let gates = self.parts.get(1).and_then(Option::as_ref);
                let inputs = [parts, gates.unwrap_or(parts), p.bias.unwrap_or(parts)];
                if p.bias.is_some_and(|b| b.elements() != self.ratio as usize * w) {
                    return Err(bad("the bias of the gates does not fit"));
                }
                let mean = e.each(Shader::Pool { gated: p.bias.is_some() }, n, inputs, &[w as u32, self.ratio, first])?;
                let at = (have..all).map(|g| places.of(g * self.ratio)).collect();
                let angles = o.angles(p.rope, at)?;
                e.turn(&e.rms_norm(&mean, p.gain, p.eps)?, &angles, (all - have) as usize, p.near, w, p.still, p.rope.dims)?
            }
        };
        e.0.copy(&self.keys, 4 * have as usize * w, &keys.0)
    }
    /// Complete groups before the token that is the last of `end`.
    fn count(&self, end: u32) -> u32 {
        (end - self.apart) / self.ratio
    }
    /// The most rows that a token reads, the last of `end`.
    fn most(&self, end: u32) -> u32 {
        let count = self.count(end);
        if count > self.top { end - (count - self.top) * self.ratio } else { end }
    }
    /// What `n` tokens after `start` read, whose queries start at row `at` of `q`. None if that is everything.
    fn choose(&self, e: &Engine, q: &Vector, weights: Option<&Vector>, at: usize, start: u32, n: u32) -> Result<Option<Lists>> {
        let keys = self.count(start + n);
        if keys <= self.top {
            return Ok(None);
        }
        let scores = e.output(n as usize * keys as usize)?;
        let inputs = [&*q.0, &weights.unwrap_or(q).0, &self.keys];
        let params = [keys, self.heads as u32, self.width as u32, small(at)?];
        e.each_into(Shader::Rank { weighed: weights.is_some() }, &scores.0, scores.elements(), inputs, &params)?;
        let each = self.top + 2;
        let x = e.output(n as usize * each as usize)?;
        e.run(Shader::Best, &x.0, [&scores.0; 3], n, &[keys, self.top, self.ratio, start + 1, self.apart])?;
        Ok(Some(Lists { x, each, of: None }))
    }
    fn save(&self, e: &Engine, tokens: u32) -> Result<Vec<Bytes>> {
        let keys = e.0.read_part(&self.keys, 0, 4 * self.width * (tokens / self.ratio) as usize)?;
        let mut all = vec![shelf::bytes(&keys)];
        for p in &self.parts {
            all.push(shelf::bytes(&p.as_ref().map_or(Ok(vec![]), |p| e.download(p))?));
        }
        Ok(all)
    }
    fn load(&mut self, e: &Engine, saved: &[Bytes], at: shelf::Rows) -> Result<()> {
        let (keys, parts) = saved.split_first().filter(|s| s.1.len() == self.parts.len()).ok_or_else(|| bad("a saved text without an index"))?;
        self.grow(e, at.rows)?;
        let n = 4 * self.width * (at.rows / self.ratio) as usize;
        if n > 0 {
            e.0.write(&self.keys, 0, &mut keys.reader(n)?, n)?;
        }
        let n = 4 * self.width * (at.rows - at.base) as usize;
        for (p, b) in self.parts.iter_mut().zip(parts) {
            *p = (n > 0).then(|| e.upload(&shelf::floats(&b.first(n)?))).transpose()?;
        }
        self.base = at.base;
        Ok(())
    }
}

/// How the heads of a token look for rows.
struct Look<'a> {
    keys: &'a Rows,
    values: &'a Rows,
    heads: u32,
    /// Heads that share a row, and the width of a result.
    group: u32,
    width: u32,
    window: u32,
    /// Values of a query, and the factor of the scores.
    query: u32,
    scale: f32,
    /// A score for each head that finding nothing has.
    sinks: Option<&'a Vector>,
}
impl Look<'_> {
    /// Attention of `n` tokens after `start`, whose rows in `q` and `out` start at `at`.
    fn run(&self, e: &Engine, q: &Vector, at: u32, start: u32, n: u32, most: u32, lists: Option<&Lists>, ratio: u32, out: &Vector) -> Result<()> {
        let reach = |rows: &Rows| Ok::<_, std::io::Error>(Reach {
            heads: self.heads, most, unit: rows.stored.width, units: small(rows.each)?, group: self.group,
            words: words(rows.stored.format, rows.stored.width as usize) as u32, end: start + 1, window: self.window, ratio,
            list: lists.map_or(0, |l| l.each), lists: 0, row: at, step: 1, ..Reach::default()
        });
        let sources = Sources {
            q, sinks: self.sinks, list: lists.map(|l| &*l.x.0), out,
            keys: (self.keys.stored.format, &self.keys.stored.data), values: (self.values.stored.format, &self.values.stored.data),
        };
        let ask = Reach { width: self.query, scale: self.scale, ..reach(self.keys)? };
        sources.attend(e, n, ask, Reach { width: self.width, ..reach(self.values)? })
    }
}
/// What attention reads, and where its results go. Without a list a token reads all rows of its window.
struct Sources<'a> {
    q: &'a Vector,
    sinks: Option<&'a Vector>,
    list: Option<&'a Buffer>,
    keys: (Format, &'a Buffer),
    values: (Format, &'a Buffer),
    out: &'a Vector,
}
impl Sources<'_> {
    /// Attention of `n` tokens: `ask` tells how they read keys, and `sum` how they read values.
    fn attend(&self, e: &Engine, n: u32, ask: Reach, sum: Reach) -> Result<()> {
        self.attend_by(e, n, ask, sum, n >= DENSE)
    }
    fn attend_by(&self, e: &Engine, n: u32, ask: Reach, sum: Reach, dense: bool) -> Result<()> {
        let first = if self.list.is_some() { 0 } else { ask.end.saturating_sub(ask.window) };
        let rows = ask.end + (n - 1) * ask.step - first;
        // Scores of rows that a token does not read are for nothing, but come so much faster that some do not matter.
        let whole = [ask.width, sum.width].iter().all(|w| w.is_multiple_of(HIGH));
        if e.0.coop() && dense && whole && rows / 4 <= ask.most {
            let wide = rows.next_multiple_of(HIGH);
            let most = (SCORES as u32 / (ask.heads * wide)).max(HIGH).min(n);
            // The stored rows stay the same for all parts.
            let keys = self.panels(e, self.keys, &ask, [first, rows], false)?;
            let values = self.panels(e, self.values, &sum, [first, rows], true)?;
            for from in (0..n).step_by(most as usize) {
                let part = |r: Reach| Reach { row: r.row + from, end: r.end + from * r.step, lists: r.lists + from * r.list, ..r };
                self.dense(e, most.min(n - from), part(ask), part(sum), [first, wide], [&keys, &values])?;
            }
            return Ok(());
        }
        let (vectors, listed) = (n * ask.heads, self.list.is_some());
        let count = small(vectors as usize * ask.most as usize)?;
        let scores = e.output(count as usize)?;
        let list = self.list.unwrap_or(&self.q.0);
        let (ask, spread) = (Reach { n: count, ..ask }, n < SPREAD);
        let groups = if spread { vectors * ask.most.div_ceil(LANES) } else { vectors };
        e.run(Shader::Scores { format: self.keys.0, listed, spread }, &scores.0, [&self.q.0, list, self.keys.1], groups, &ask.params())?;
        let sinks = self.sinks.map_or(&self.q.0, |s| &s.0);
        e.run(Shader::Softmax { sink: self.sinks.is_some(), listed }, &scores.0, [sinks, list, list], vectors, &ask.params())?;
        let sum = Reach { n: small(vectors as usize * sum.width as usize)?, ..sum };
        e.run(Shader::Sum { format: self.values.0, listed }, &self.out.0, [&scores.0, list, self.values.1], sum.n.div_ceil(LANES), &sum.params())
    }

    /// Stored rows for each head that has its own, or their columns, in panels.
    fn panels(&self, e: &Engine, (format, data): (Format, &Buffer), r: &Reach, [first, rows]: [u32; 2], columns: bool) -> Result<Buffer> {
        let each = if columns { panel_words(r.width, rows.next_multiple_of(HIGH)) } else { panel_words(rows, r.width) };
        let words = each * r.heads.div_ceil(r.group);
        let out = e.0.allocate(words as usize * 4, true)?;
        e.run(Shader::StoredPanels { format, columns }, &out, [data; 3], words.div_ceil(LANES), &[words, rows, r.width, first, r.unit, r.units, r.words])?;
        Ok(out)
    }

    /// The same with the tensor cores, over `wide` rows of the cache from `first` on.
    fn dense(&self, e: &Engine, n: u32, ask: Reach, sum: Reach, [first, wide]: [u32; 2], [keys, values]: [&Buffer; 2]) -> Result<()> {
        let (heads, listed) = (ask.heads, self.list.is_some());
        let words = panel_words(n, ask.width) * heads;
        let q = e.0.allocate(words as usize * 4, true)?;
        e.run(Shader::Queries, &q, [&self.q.0; 3], words.div_ceil(LANES), &[words, n, ask.width, heads, ask.row, ask.scale.to_bits()])?;
        let vectors = n * heads;
        let count = small(vectors as usize * wide as usize)?;
        let scores = e.output(count as usize)?;
        // Each head writes rows of its own.
        let each = |w: &Buffer, x: &Buffer, out: &Buffer, [cols, rows]: [u32; 2], base: u32| e.0.together(|| {
            for head in 0..heads {
                let at = PanelPlaces {
                    w: head / ask.group * panel_words(rows, cols), x: head * panel_words(n, cols), out: base * heads + head, step: heads, ..Default::default()
                };
                e.0.run(panel_plan(To::Rows(Epilogue::Plain), [out, w, x, x], [cols, rows, n], at))?;
            }
            Ok(())
        });
        each(keys, &q, &scores.0, [ask.width, wide], 0)?;
        let shares = e.output(count as usize)?;
        e.each_into(Shader::Zero, &shares.0, count as usize, [&scores.0; 3], &[])?;
        let list = self.list.unwrap_or(&self.q.0);
        let mut params = [0; 18];
        params[..16].copy_from_slice(&Reach { n: count, ..ask }.params());
        params[16..].copy_from_slice(&[wide, first]);
        let sinks = self.sinks.map_or(&self.q.0, |s| &s.0);
        e.run(Shader::Attend { sink: self.sinks.is_some(), listed }, &shares.0, [sinks, list, &scores.0], vectors, &params)?;
        let words = panel_words(n, wide) * heads;
        let x = e.0.allocate(words as usize * 4, true)?;
        e.run(Shader::SharePanels, &x, [&shares.0; 3], words.div_ceil(LANES), &[words, n, wide, heads])?;
        each(values, &x, &self.out.0, [wide, sum.width], sum.row)
    }
}
/// Attention of every patch to every other: queries, keys and values as `[patch][head][value]`.
pub(super) fn everywhere(e: &Engine, h: crate::vision::encoder::Heads, x: [&Vector; 3], patches: usize) -> Result<Vector> {
    let [q, k, v] = x;
    let (heads, size, most) = (small(h.count)?, small(h.size)?, small(patches)?);
    let out = e.output(q.elements())?;
    let mut at = 0;
    while at < most {
        let n = together(most - at, |_| patches * h.count);
        let all = Reach {
            heads, most, unit: size, units: heads, group: 1, words: size, end: most, window: u32::MAX, ratio: 1,
            width: size, scale: (h.size as f32).sqrt().recip(), row: at, ..Reach::default()
        };
        Sources { q, sinks: None, list: None, keys: (Format::F32, &k.0), values: (Format::F32, &v.0), out: &out }.attend(e, n, all, all)?;
        at += n;
    }
    Ok(out)
}
/// How many tokens after `start` go through together, so that `scores` for the last of them fit.
fn together(left: u32, scores: impl Fn(u32) -> usize) -> u32 {
    let mut n = left;
    while n > 1 && n as usize * scores(n) > SCORES {
        n = n.div_ceil(2);
    }
    n
}

/// Keys and values of a text.
pub struct Cache {
    keys: Rows,
    values: Rows,
    tokens: u32,
    index: Option<Index>,
    /// The choice to use again, once there is one: None in it reads everything.
    held: Option<Option<Option<Lists>>>,
    slide: Slide,
}
/// The inputs of attention, in the basis of the formats.
pub struct Read<'a> {
    x: Attention<'a, Vector>,
}
impl<'a> Read<'a> {
    pub fn new(e: &Engine, s: &AttentionShape, mut x: Attention<'a, Vector>) -> Result<Self> {
        let per = |x: &Vector, heads: u32| x.elements() / (heads * s.head) as usize;
        let rows = per(&x.q, s.heads);
        if per(&x.k, s.kv_heads) != rows || per(&x.v, s.kv_heads) != rows {
            return Err(bad("queries, keys and values do not fit each other"));
        }
        if let Some(i) = &x.index {
            let (w, heads) = (s.index_width as usize, s.index_heads as usize);
            if i.k.elements() != rows * w || i.q.elements() != rows * heads * w || i.w.as_ref().is_some_and(|w| w.elements() != rows * heads) {
                return Err(bad("index queries and keys do not fit"));
            }
        }
        let head = s.head as usize;
        if let Format::Turbo(_) = s.formats.0 {
            (x.q, x.k) = (e.spread(&x.q, head, false)?, e.spread(&x.k, head, false)?);
        }
        if let Format::Turbo(_) = s.formats.1 {
            x.v = e.spread(&x.v, head, false)?;
        }
        Ok(Self { x })
    }
    pub fn finish(&self, e: &Engine, s: &AttentionShape, out: Vector) -> Result<Vector> {
        if let Format::Turbo(_) = s.formats.1 { e.spread(&out, s.head as usize, true) } else { Ok(out) }
    }
}
impl Cache {
    pub fn new(e: &Engine, s: &AttentionShape, tokens: u32) -> Result<Self> {
        if !s.fits() {
            return Err(bad("invalid attention shape"));
        }
        let slide = Slide::with_sink(s.window, s.sink, tokens);
        let rows = |f| Rows::new(e, f, s.head as usize, s.kv_heads as usize, slide.limit);
        let index = (s.index_width > 0).then(|| Index::new(e, (s.index_ratio, s.index_width, s.index_heads, s.index_top), 0, 1, tokens)).transpose()?;
        Ok(Self { keys: rows(s.formats.0)?, values: rows(s.formats.1)?, tokens: 0, index, held: None, slide })
    }
    /// The text may have `tokens`.
    pub fn grow(&mut self, e: &Engine, tokens: u32) -> Result<()> {
        let limit = self.slide.grow(tokens);
        for r in [&mut self.keys, &mut self.values] {
            if r.capacity < limit {
                *r = r.moved(e, 0, 0, self.tokens, limit)?;
            }
        }
        self.index.as_mut().map_or(Ok(()), |i| i.grow(e, tokens))
    }
    /// What a mark needs of a cache that forgets. Those with an index keep everything.
    pub fn copy(&self, e: &Engine) -> Result<Option<Self>> {
        let Some((rows, slide)) = self.slide.copy(self.tokens) else { return Ok(None) };
        let sink = self.slide.sink().min(rows);
        let last = |r: &Rows| r.moved(e, sink, self.tokens - rows, self.tokens, rows);
        Ok(Some(Self { keys: last(&self.keys)?, values: last(&self.values)?, tokens: rows, index: None, held: None, slide }))
    }
    pub fn save(&self, e: &Engine) -> Result<Kept> {
        let at = shelf::Rows { rows: self.tokens, base: self.index.as_ref().map_or(0, |i| i.base), gone: self.slide.gone() };
        let mut parts = vec![self.keys.save(e, self.tokens)?, self.values.save(e, self.tokens)?];
        if let Some(i) = &self.index {
            parts.extend(i.save(e, self.tokens)?);
        }
        Ok(Kept { numbers: at.numbers(), parts })
    }
    pub fn load(&mut self, e: &Engine, p: &Kept, tokens: u32) -> Result<()> {
        let at = shelf::Rows::until(p, tokens)?;
        let [keys, values, index @ ..] = &p.parts[..] else { return Err(bad("not a saved K/V cache")) };
        self.keys.load(e, keys, at.rows)?;
        self.values.load(e, values, at.rows)?;
        if let Some(i) = &mut self.index {
            i.load(e, index, at)?;
        }
        self.tokens = at.rows;
        self.slide.found(at.gone, at.rows);
        Ok(())
    }
    pub fn begin(&mut self, e: &Engine) -> Result<()> {
        self.slide.begin(self.tokens);
        self.index.as_mut().map_or(Ok(()), |i| i.begin(e, self.tokens))
    }
    /// Keeps the first `tokens`.
    pub fn truncate(&mut self, e: &Engine, tokens: usize) -> Result<()> {
        self.tokens = self.tokens.min(self.slide.cut(small(tokens)?)?);
        if self.held.is_some() {
            self.held = Some(None);
        }
        self.index.as_mut().map_or(Ok(()), |i| i.truncate(e, self.tokens))
    }
    pub fn hold(&mut self, on: bool) {
        self.held = (on && self.index.is_some()).then_some(None);
    }
    /// Attention of the rows `span`, which it adds to the cache.
    pub fn attend(&mut self, o: &Vulkan, s: &AttentionShape, read: &Read, span: Span, places: &Places, out: &Vector) -> Result<()> {
        let (e, x) = (o.engine(), &read.x);
        self.tokens -= Rows::room(&mut [&mut self.keys, &mut self.values], e, &mut self.slide, self.tokens, span.rows)?;
        self.keys.store(e, &x.k, span.at as usize, self.tokens, span.rows as usize)?;
        self.values.store(e, &x.v, span.at as usize, self.tokens, span.rows as usize)?;
        match (&mut self.index, &x.index) {
            (Some(i), Some(k)) => {
                let pool = k.pool.map(|p: &Pool<Vector>| Pooling { bias: None, gain: &p.gain, eps: p.eps, rope: p.rope, still: 0, near: false });
                i.add(o, &[&k.k], span, self.tokens, pool, places)?;
            }
            (None, None) => {}
            _ => return Err(bad("an index without keys")),
        }
        let start = self.tokens;
        self.tokens += span.rows;
        let window = s.effective_window();
        let look = Look {
            keys: &self.keys, values: &self.values, heads: s.heads, group: s.heads / s.kv_heads, width: s.head, window,
            query: s.head, scale: (s.head as f32).sqrt().recip(), sinks: None,
        };
        let known = self.held.as_ref().and_then(Option::as_ref);
        let most = |end: u32| match (known, &self.index) {
            (Some(Some(Lists { of: Some((rows, rest)), .. })), _) => rows + end - rest,
            (None, Some(i)) => i.most(end).max(i.most(start + 1)),
            _ => end.min(window),
        };
        let (mut from, mut last) = (0, None);
        while from < span.rows {
            let need = |n: u32| {
                let keys = if known.is_none() { self.index.as_ref().map_or(0, |i| i.count(start + from + n)) } else { 0 };
                (most_of(&most, start + from, n) as usize * s.heads as usize).max(keys as usize)
            };
            let n = together(span.rows - from, need);
            let (at, before) = (span.at + from, start + from);
            let lists = match (known, &self.index, &x.index) {
                (Some(l), ..) => l.clone(),
                (None, Some(i), Some(k)) => i.choose(e, &k.q, k.w.as_ref(), at as usize, before, n)?,
                _ => None,
            };
            look.run(e, &x.q, at, before, n, most_of(&most, before, n), lists.as_ref(), s.index_ratio, out)?;
            from += n;
            last = Some((lists, n));
        }
        if let (Some(None), Some(i), Some((lists, n))) = (&self.held, &self.index, last) {
            // The later tokens go on from the last one, if that chose at all.
            let count = i.count(self.tokens);
            let one = lists.filter(|_| count > i.top).map(|l| {
                let x = e.part(&l.x, ((n - 1) * l.each) as usize, l.each as usize)?;
                Ok::<_, std::io::Error>(Lists { x, each: 0, of: Some((i.top * i.ratio, count * i.ratio)) })
            }).transpose()?;
            self.held = Some(Some(one));
        }
        Ok(())
    }
}
/// The most rows that any of `n` tokens after `start` reads. It falls where a group ends, so all of a group count.
fn most_of(most: &impl Fn(u32) -> u32, start: u32, n: u32) -> u32 {
    (start + 1..=start + n).map(most).max().unwrap_or(0)
}

/// Runs Vulkan latent attention over a shared [`crate::gpu::state::Stored`] cache.
#[allow(clippy::too_many_arguments)]
pub(super) fn latent_attend(
    e: &Engine,
    s: &LatentShape,
    x: &Latents<Vector>,
    q: &Vector,
    cache: &crate::gpu::state::Stored<super::Device>,
    keys: Option<&Buffer>,
    span: Span,
    start: u32,
    out: &Vector,
) -> Result<()> {
    let each = (s.width() / s.turned) as usize;
    let width = s.turned as usize;
    let count = |end: u32| s.index.map_or(0, |i| (end - 1) / i.ratio);
    let most = |end: u32| match s.index {
        Some(i) => {
            let c = (end - 1) / i.ratio;
            if c > i.top { end - (c - i.top) * i.ratio } else { end }
        }
        None => end.min(s.window),
    };
    let mut from = 0;
    while from < span.rows {
        let n = together(span.rows - from, |n| {
            let k = count(start + from + n);
            (most_of(&most, start + from, n) as usize * s.heads as usize).max(k as usize)
        });
        let (at, before) = (span.at + from, start + from);
        let lists = match (s.index, &x.index, keys) {
            (Some(i), Some(k), Some(keys_buf)) => {
                let c = count(before + n);
                if c <= i.top {
                    None
                } else {
                    let scores = e.output(n as usize * c as usize)?;
                    let inputs = [&*k.q.0, &*k.weights.0, keys_buf];
                    let params = [c, i.heads, i.width, small(at as usize)?];
                    e.each_into(Shader::Rank { weighed: true }, &scores.0, scores.elements(), inputs, &params)?;
                    let list_each = i.top + 2;
                    let lx = e.output(n as usize * list_each as usize)?;
                    e.run(Shader::Best, &lx.0, [&scores.0; 3], n, &[c, i.top, i.ratio, before + 1, 1])?;
                    Some(Lists { x: lx, each: list_each, of: None })
                }
            }
            _ => None,
        };
        let m = most_of(&most, before, n);
        let ratio = s.index.map_or(1, |i| i.ratio);
        let reach = Reach {
            heads: s.heads, most: m, unit: small(width)?, units: small(each)?, group: s.heads,
            words: words(cache.format, width) as u32, end: before + 1, window: s.window, ratio,
            list: lists.as_ref().map_or(0, |l| l.each), lists: 0, row: at, step: 1, ..Reach::default()
        };
        let (stored, list) = ((cache.format, &cache.data), lists.as_ref().map(|l| &*l.x.0));
        let sources = Sources { q, sinks: Some(&x.sinks), list, keys: stored, values: stored, out };
        let ask = Reach { width: s.width(), scale: (s.head as f32).sqrt().recip(), ..reach };
        sources.attend(e, n, ask, Reach { width: s.latent, ..reach })?;
        from += n;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scores of whole tiles and scores one by one agree for windows, lists, sinks, shared keys and split rows.
    #[test]
    #[ignore = "requires Vulkan"]
    fn dense_attention_matches_single_scores() {
        let e = Engine::new(0).unwrap();
        let mut seed = 5u32;
        let mut some = |n: usize| -> Vec<f32> {
            (0..n).map(|_| { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 8) as f32 / (1 << 23) as f32 - 1. }).collect()
        };
        // Heads, those that share a row, values of a row and rows of a head, tokens in the cache before, new ones.
        for (heads, group, unit, pieces, old, n) in [(4u32, 1u32, 32u32, 1u32, 0u32, 50u32), (6, 3, 64, 1, 37, 33), (3, 3, 32, 2, 40, 60)] {
            let (width, units, rows) = (unit * pieces, heads / group * pieces, old + n);
            let q = e.upload(&some(((n + 2) * heads * width) as usize)).unwrap();
            let sinks = e.upload(&some(heads as usize)).unwrap();
            for format in [Format::F32, Format::F16, Format::Uniform(8), Format::Uniform(5)] {
                let store = |x: Vec<f32>| {
                    let kept = Rows::new(&e, format, unit as usize, units as usize, rows).unwrap();
                    kept.store(&e, &e.upload(&x).unwrap(), 0, 0, rows as usize).unwrap();
                    kept
                };
                let (keys, values) = (store(some((rows * units * unit) as usize)), store(some((rows * units * unit) as usize)));
                // Two groups of four rows, then the last twenty rows.
                let list: Vec<f32> = (0..n).flat_map(|t| [2, (old + t + 1).saturating_sub(20), 0, 3]).map(f32::from_bits).collect();
                let list = e.upload(&list).unwrap();
                for (window, listed, sink) in [(u32::MAX, false, false), (20, false, true), (u32::MAX, true, true)] {
                    if listed && old < 21 { continue }
                    let most = if listed { 28 } else { rows.min(window) };
                    let reach = Reach {
                        heads, most, unit, units, group, words: words(format, unit as usize) as u32, end: old + 1, window, ratio: 4,
                        list: if listed { 4 } else { 0 }, row: 2, step: 1, width, scale: 0.5, ..Reach::default()
                    };
                    let run = |dense| {
                        let out = e.each(Shader::Zero, ((n + 2) * heads * width) as usize, [&q; 3], &[]).unwrap();
                        let sources = Sources {
                            q: &q, sinks: sink.then_some(&sinks), list: listed.then_some(&*list.0), out: &out,
                            keys: (format, &keys.stored.data), values: (format, &values.stored.data),
                        };
                        let before = e.stats().launches;
                        sources.attend_by(&e, n, reach, reach, dense).unwrap();
                        // Three passes one by one, and more with panels.
                        assert_eq!(e.stats().launches - before > 3, dense && e.0.coop());
                        e.download(&out).unwrap()
                    };
                    let (want, got) = (run(false), run(true));
                    let off = got.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                    let most = want.iter().fold(0f32, |m, v| m.max(v.abs()));
                    assert!(most > 0.05 && off <= 2e-3 * most.max(1.), "{format:?}, {heads} heads, window {window}, listed {listed}: off by {off} of {most}");
                }
            }
        }
    }
}
