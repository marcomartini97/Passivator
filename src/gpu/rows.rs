//! Operations over several rows (tokens of a prompt chunk, or one token of several sequences).
use super::{
    Buffer, Engine, Vector, Weight,
    driver::Values,
    exl3::Block,
    ops::{self, Op, Pending},
};
use crate::{
    cpu::kv::{Format, levels},
    engine::{
        compute::{Activation, Attention, AttentionShape, Index},
        latent::Mixing,
        rows::{DeltaShape, Places, Span},
        shelf::{self, Bytes, Kept},
        slide::{Room, Slide},
    },
};
use std::{cell::RefCell, io, rc::Rc};

/// Weighted input rows for each output row of `Engine::gather`.
pub(crate) struct Pairs {
    pub(super) buffer: Buffer,
    pub(super) rows: u32,
    pub(super) used: u32,
    pub(super) reach: u32,
}

/// What `Pairs` are made from: for each output row, room for `used` pairs of an input row and its weight.
pub(crate) struct Table {
    pairs: Vec<(u32, f32)>,
    filled: Vec<u32>,
    used: usize,
    reach: u32,
}
impl Table {
    pub(crate) fn new(rows: usize, used: usize) -> Self {
        Self { pairs: vec![(u32::MAX, 0.); rows * used], filled: vec![0; rows], used, reach: 0 }
    }
    pub(crate) fn add(&mut self, row: usize, from: u32, w: f32) -> io::Result<()> {
        let full = || io::Error::other("too many pairs for a row");
        let n = self.filled.get_mut(row).filter(|n| (**n as usize) < self.used).ok_or_else(full)?;
        self.reach = self.reach.max(from.checked_add(1).ok_or_else(|| io::Error::other("invalid row"))?);
        self.pairs[row * self.used + *n as usize] = (from, w);
        *n += 1;
        Ok(())
    }
}

/// Device memory that kernels change in place: recurrent state, caches and residual streams.
pub struct State(Buffer);
impl From<Buffer> for State {
    fn from(b: Buffer) -> Self {
        Self(b)
    }
}
impl State {
    pub(super) fn buffer(&self) -> &Buffer {
        &self.0
    }
    pub fn elements(&self) -> usize {
        self.0.size() / 4
    }
}

/// Per-stream write and retention factors, and read factors.
pub struct StreamGate(Vector);

impl Engine {
    pub(super) fn matmul(&self, w: &Weight, x: &Vector, rows: u32) -> io::Result<Vector> {
        let (cols, height) = (w.dims[0] as u32, w.dims[1] as u32);
        let y = self.output(rows as usize * height as usize)?;
        self.0.run(Op::Matmul { w: &w.buffer, from: 0, kind: w.kind, cols, height, x: &x.0, y: &y.0, rows })?;
        Ok(y)
    }
    /// The products of several matrices with the same rows, in one launch if these are few.
    pub(super) fn matmul_each(&self, ws: &[&Weight], x: &Vector, rows: u32) -> io::Result<Vec<Vector>> {
        use super::ops::{JOBS, Job, ONES, tensor_cores};
        let cols = ws.first().map_or(0, |w| w.dims[0] as u32);
        if rows > ONES || !ws.iter().all(|w| w.dims[0] as u32 == cols && tensor_cores(w.kind, cols)) {
            return ws.iter().map(|w| self.matmul(w, x, rows)).collect();
        }
        let mut all = Vec::with_capacity(ws.len());
        for ws in ws.chunks(JOBS) {
            let ys = ws.iter().map(|w| self.output(rows as usize * w.dims[1] as usize)).collect::<io::Result<Vec<_>>>()?;
            let job = |(w, y): (&&Weight, &Vector)| (w.buffer.clone(), w.kind, w.dims[1] as u32, y.0.clone());
            let held: Vec<_> = ws.iter().zip(&ys).map(job).collect();
            let jobs: Vec<_> = held.iter().map(|(w, kind, height, y)| Job { w: Some(w), which: 0, kind: *kind, height: *height, y }).collect();
            self.0.run(Op::Products { jobs: &jobs, parts: None, x: &x.0, cols, rows })?;
            all.extend(ys);
        }
        Ok(all)
    }
    /// The capped squared ReLU, `max(0, cap * tanh(x / cap))^2`. Takes a result nobody else holds.
    pub fn capped(&self, x: Vector, cap: f32) -> io::Result<Vector> {
        if Rc::strong_count(&x.0) != 1 || !(cap > 0.) {
            return Err(io::Error::other("activation needs its own row and a cap"));
        }
        let n = u32::try_from(x.elements()).map_err(io::Error::other)?;
        self.0.run(Op::Capped { x: &x.0, n, cap })?;
        Ok(x)
    }
    /// Room for `n` values, which hold anything until a kernel writes them.
    pub(crate) fn vector(&self, n: usize) -> io::Result<Vector> {
        self.output(n)
    }
    /// Values `from..from + n`.
    pub fn part(&self, x: &Vector, from: usize, n: usize) -> io::Result<Vector> {
        self.check(&x.0)?;
        let out = self.output(n)?;
        self.0.copy_part(&out.0, 0, &x.0, from * 4, n * 4)?;
        Ok(out)
    }
    /// Queues a copy to the host. Work queued after it does not wait.
    pub(crate) fn read_later(&self, x: &Vector) -> io::Result<Pending> {
        self.0.read_later(&x.0).map(Pending)
    }
    /// `of[row]` lists (input row, weight). At least one row needs a pair.
    pub(crate) fn pairs(&self, of: &[Vec<(u32, f32)>]) -> io::Result<Pairs> {
        let used = of.iter().map(Vec::len).max().unwrap_or(0).max(1);
        let mut table = Table::new(of.len(), used);
        for (row, list) in of.iter().enumerate() {
            for &(from, w) in list {
                table.add(row, from, w)?;
            }
        }
        self.pair_table(&table)
    }
    pub(crate) fn pair_table(&self, t: &Table) -> io::Result<Pairs> {
        let mut bytes = Values(&t.pairs, |&(row, w): &(u32, f32)| (u64::from(w.to_bits()) << 32 | u64::from(row)).to_le_bytes());
        Ok(Pairs {
            buffer: self.0.upload(&mut bytes, 8 * t.pairs.len(), true)?,
            rows: t.filled.len() as u32,
            used: t.used as u32,
            reach: t.reach,
        })
    }
    /// `base` plus the weighted rows of `x`.
    pub(crate) fn gather(&self, x: &Vector, pairs: &Pairs, base: &Vector, width: u32) -> io::Result<Vector> {
        let out = self.output(pairs.rows as usize * width as usize)?;
        self.0.run(Op::Gather { x: &x.0, pairs, base: &base.0, out: &out.0, width })?;
        Ok(out)
    }
    pub fn layer_norm(&self, x: &Vector, gain: &Vector, bias: &Vector, eps: f32) -> io::Result<Vector> {
        let width = gain.elements();
        let rows = super::rows(x.elements(), width)?;
        let out = self.output(x.elements())?;
        self.0.run(Op::LayerNorm { x: &x.0, gain: &gain.0, bias: &bias.0, out: &out.0, width: width as u32, rows, eps })?;
        Ok(out)
    }

    /// Zeroed memory of `n` values.
    pub fn state(&self, n: usize) -> io::Result<State> {
        let bytes = n.checked_mul(4).ok_or_else(|| io::Error::other("state size overflow"))?;
        let mut zeros = io::Read::take(io::repeat(0), bytes as u64);
        Ok(State(self.0.upload(&mut zeros, bytes, false)?))
    }
    pub fn clear(&self, s: &State) -> io::Result<()> {
        let bytes = s.0.size();
        self.0.write(&s.0, 0, &mut io::Read::take(io::repeat(0), bytes as u64), bytes)
    }
    /// Memory of the same size with the same content.
    pub fn duplicate(&self, s: &State) -> io::Result<State> {
        let to = self.0.allocate(s.0.size(), false)?;
        self.0.copy(&to, 0, &s.0)?;
        Ok(State(to))
    }
    /// Overwrites values `at..` with `x`.
    pub fn store(&self, s: &State, at: usize, x: &Vector) -> io::Result<()> {
        self.check(&s.0)?;
        self.check(&x.0)?;
        self.0.copy(&s.0, at * 4, &x.0)
    }
    /// Copies values `from..from + n` of `x` to `at..`.
    pub fn store_part(&self, s: &State, at: usize, x: &Vector, from: usize, n: usize) -> io::Result<()> {
        self.check(&s.0)?;
        self.check(&x.0)?;
        self.0.copy_part(&s.0, at * 4, &x.0, from * 4, n * 4)
    }

    /// `streams` copies of `x`.
    pub fn streams(&self, x: &Vector, streams: usize) -> io::Result<State> {
        self.check(&x.0)?;
        let s = self.0.allocate(x.0.size() * streams, true)?;
        for i in 0..streams {
            self.0.copy(&s, i * x.0.size(), &x.0)?;
        }
        Ok(State(s))
    }
    /// A read gate, or a write gate as the write factors and then the retention factors.
    pub fn stream_gate(&self, factors: &[f32]) -> io::Result<StreamGate> {
        self.upload(factors).map(StreamGate)
    }
    pub fn read_streams(&self, s: &State, gate: &StreamGate) -> io::Result<Vector> {
        let streams = gate.0.elements();
        let n = s.elements() / streams;
        let out = self.output(n)?;
        self.0.run(Op::StreamsRead { x: &s.0, weights: &gate.0.0, out: &out.0, n: n as u32, streams: streams as u32 })?;
        Ok(out)
    }
    pub fn write_streams(&self, s: &State, gate: &StreamGate, update: &Vector) -> io::Result<()> {
        let streams = gate.0.elements() / 2;
        let n = update.elements();
        if s.elements() != streams * n {
            return Err(io::Error::other("update does not fit the residual streams"));
        }
        self.0.run(Op::StreamsWrite { x: &s.0, weights: &gate.0.0, update: &update.0, n: n as u32, streams: streams as u32 })
    }
}

/// Causal convolution over several projections that share one history.
pub struct Convolution {
    /// [channel][tap]
    pub taps: Vector,
    pub count: u32,
    /// Rows from one tap to the next.
    pub apart: u32,
    pub silu: bool,
}
fn runs<'a>(spans: &[(Span, &'a State)]) -> Vec<ops::Run<'a>> {
    spans.iter().map(|(s, state)| (*s, &state.0)).collect()
}
impl Convolution {
    fn total(&self) -> u32 {
        self.taps.elements() as u32 / self.count
    }
    pub fn history(&self, e: &Engine) -> io::Result<State> {
        e.state(((self.count - 1) * self.apart) as usize * self.total() as usize)
    }
    /// The convolved rows of `parts`, which are the channels in order. `spans` pairs rows with their histories.
    pub fn forward(&self, e: &Engine, parts: &[&Vector], n: u32, spans: &[(Span, &State)]) -> io::Result<Vec<Vector>> {
        let wide = |x: &Vector| x.elements() as u32 / n;
        if n <= ops::ONES && parts.len() <= 3 && parts.iter().all(|x| wide(x).is_multiple_of(32)) {
            let out: Vec<Vector> = parts.iter().map(|x| e.output(x.elements())).collect::<io::Result<_>>()?;
            let all: Vec<_> = parts.iter().zip(&out).map(|(x, y)| (&*x.0, &*y.0, wide(x))).collect();
            e.0.run(Op::ConvolveFew { parts: &all, taps: &self.taps.0, runs: &runs(spans), count: self.count, apart: self.apart, silu: self.silu })?;
            return Ok(out);
        }
        let mut offset = 0;
        parts
            .iter()
            .map(|x| {
                let width = x.elements() as u32 / n;
                let out = e.output(x.elements())?;
                for (s, history) in spans {
                    e.0.run(Op::Convolve {
                        x: &x.0, taps: &self.taps.0, history: &history.0, out: &out.0,
                        width, at: s.at, rows: s.rows, total: self.total(), offset, count: self.count, apart: self.apart, silu: self.silu,
                    })?;
                }
                offset += width;
                Ok(out)
            })
            .collect()
    }
}

/// The recurrence of a gated DeltaProduct layer, with its norm and gate.
pub struct DeltaProduct {
    pub shape: DeltaShape,
    pub key_heads: u32,
    /// Whether the gate is a sigmoid after the norm, and not a SiLU before it.
    pub late: bool,
    /// [rate | bias] by head.
    pub decay: Vector,
    pub norm: Vector,
    pub epsilon: f32,
}
impl DeltaProduct {
    pub fn state_elements(&self) -> usize {
        self.shape.heads as usize * self.shape.keys as usize * self.shape.values as usize
    }
    /// `qkv` are convolved. `gate` and `ab` (decays, then betas) come straight from their projections.
    pub fn forward(&self, e: &Engine, qkv: &[Vector], gate: &Vector, ab: &Vector, spans: &[(Span, &State)]) -> io::Result<Vector> {
        let [q, k, v] = qkv else {
            return Err(io::Error::other("DeltaProduct needs q, k and v"));
        };
        let out = e.output(gate.elements())?;
        e.0.run(Op::DeltaProduct {
            q: &q.0, k: &k.0, v: &v.0, gate: &gate.0, ab: &ab.0, decay: &self.decay.0, norm: &self.norm.0, runs: &runs(spans),
            out: &out.0, shape: self.shape, key_heads: self.key_heads, late: self.late, eps: self.epsilon,
        })?;
        Ok(out)
    }
}

/// State that kernels move on, and what it takes to go back inside the last pass: a copy from before it, and the
/// inputs since, which run again up to the wanted row.
pub struct Undo<X> {
    now: Vec<State>,
    before: Vec<State>,
    saved: bool,
    passes: Vec<(X, Span, u32)>,
}
impl<X> Undo<X> {
    pub fn new(now: Vec<State>) -> Self {
        Self { now, before: vec![], saved: false, passes: vec![] }
    }
    pub fn now(&self) -> &[State] {
        &self.now
    }
    pub fn duplicate(&self, e: &Engine) -> io::Result<Self> {
        Ok(Self::new(self.now.iter().map(|s| e.duplicate(s)).collect::<io::Result<_>>()?))
    }
    pub fn begin(&mut self, e: &Engine, undoable: bool) -> io::Result<()> {
        self.passes.clear();
        self.saved = undoable;
        if undoable && self.before.is_empty() {
            self.before = self.duplicate(e)?.now;
        } else if undoable {
            for (to, from) in self.before.iter().zip(&self.now) {
                e.0.copy(&to.0, 0, &from.0)?;
            }
        }
        Ok(())
    }
    /// Remembers a pass of `n` rows, of which `span` are for this state.
    pub fn record(&mut self, x: impl FnOnce() -> X, span: Span, n: u32) {
        if self.saved {
            self.passes.push((x(), span, n));
        }
    }
    /// Goes back to the first `keep` rows since `begin`.
    pub fn undo(&mut self, e: &Engine, mut keep: u32, run: impl Fn(&X, u32, Span, &[State]) -> io::Result<()>) -> io::Result<()> {
        if !self.saved {
            return Err(io::Error::other("nothing was kept to go back to"));
        }
        for (to, from) in self.now.iter().zip(&self.before) {
            e.0.copy(&to.0, 0, &from.0)?;
        }
        for (x, span, n) in &mut self.passes {
            span.rows = span.rows.min(keep);
            keep -= span.rows;
            if span.rows > 0 {
                run(x, *n, *span, &self.now)?;
            }
        }
        self.passes.retain(|p| p.1.rows > 0);
        Ok(())
    }
}

impl Engine {
    /// The first `n` bytes of a buffer.
    pub(super) fn save_part(&self, b: &Buffer, n: usize) -> io::Result<Bytes> {
        let mut out = Vec::with_capacity(n);
        self.0.read_part(b, 0, n, |x| out.extend_from_slice(x))?;
        Ok(Bytes::Ram(out))
    }
    pub(super) fn load_part(&self, b: &Buffer, x: &Bytes, n: usize) -> io::Result<()> {
        if n == 0 { Ok(()) } else { self.0.write(b, 0, &mut x.reader(n)?, n) }
    }
}
impl<X> Undo<X> {
    pub fn save(&self, e: &Engine) -> io::Result<Kept> {
        let parts = self.now.iter().map(|s| e.save_part(&s.0, s.0.size())).collect::<io::Result<_>>()?;
        Ok(Kept { numbers: vec![], parts })
    }
    /// For a state that no pass has changed yet.
    pub fn load(&self, e: &Engine, p: &Kept) -> io::Result<()> {
        if p.parts.len() != self.now.len() || p.parts.iter().zip(&self.now).any(|(b, s)| b.len() != s.0.size()) {
            return Err(io::Error::other("a saved state of another layer"));
        }
        self.now.iter().zip(&p.parts).try_for_each(|(s, b)| e.load_part(&s.0, b, b.len()))
    }
}

/// Rows in one of the K/V formats, laid out as `cpu::kv` has them.
pub(crate) struct Stored {
    pub(super) data: Buffer,
    pub(super) width: u32,
    format: Format,
    levels: Option<Vector>,
}
impl Stored {
    pub(super) fn new(e: &Engine, format: Format, width: u32, rows: usize) -> io::Result<Self> {
        let fits = match format {
            Format::F32 => width > 0,
            Format::Turbo(bits) => (1..=4).contains(&bits) && width.is_power_of_two() && width >= 32,
            Format::Uniform(bits) => (2..=8).contains(&bits) && width.is_multiple_of(32),
            Format::F16 => width.is_multiple_of(32),
        };
        if !fits || width == 0 || width > 256 {
            return Err(io::Error::other(format!("no kernel for K/V format {format:?} and heads of {width}")));
        }
        let bytes = format.bytes(width as usize).checked_mul(rows).ok_or_else(|| io::Error::other("KV capacity overflow"))?;
        let levels = match format {
            Format::Turbo(bits) => Some(e.keep(levels(bits))?),
            _ => None,
        };
        Ok(Self { data: e.0.allocate(bytes, false)?, width, format, levels })
    }
    pub(super) fn stride(&self) -> usize {
        self.format.bytes(self.width as usize)
    }
    /// The address of a row that `check` found inside.
    pub(super) fn at(&self, row: u32) -> u64 {
        self.data.ptr + row as u64 * self.stride() as u64
    }
    pub(super) fn levels(&self) -> u64 {
        self.levels.as_ref().map_or(0, |l| l.0.ptr)
    }
    /// The format as the kernels know it.
    pub(super) fn code(&self) -> u32 {
        match self.format {
            Format::F32 => 0,
            Format::F16 => 1,
            Format::Uniform(b) => 2 | b << 8,
            Format::Turbo(b) => 3 | b << 8,
        }
    }
    /// It belongs to `d` and has room for `rows`.
    pub(super) fn check(&self, d: &Rc<super::Device>, rows: u32) -> io::Result<()> {
        if !self.data.belongs(d) || (rows as usize).checked_mul(self.stride()).is_none_or(|n| n > self.data.size()) {
            return Err(io::Error::other("KV rows outside their cache"));
        }
        Ok(())
    }
    fn turns(&self) -> bool {
        matches!(self.format, Format::Turbo(_))
    }
}

/// Keys and values of a sequence, and the index keys that choose which of them are read.
pub struct RowCache {
    shape: AttentionShape,
    keys: Stored,
    values: Stored,
    index: State,
    capacity: u32,
    /// From the oldest row on, as everything here.
    tokens: u32,
    slide: Slide,
    /// Index rows from token `base` on, while they wait for the others of their key.
    parts: Option<State>,
    base: u32,
    /// On: the choice of the first pass, once there is one, is used again.
    held: Option<Option<Choice>>,
}
pub(super) enum Choice {
    Scores { scores: Vector, cuts: Vector, count: u32 },
    List { indices: Vector, top: u32 },
}
/// What rows look for in the keys of an index, each of which stands for `ratio` tokens.
pub(super) struct Search<'a> {
    pub q: &'a Vector,
    pub weights: Option<&'a Vector>,
    pub keys: &'a State,
    pub heads: u32,
    pub width: u32,
    pub top: u32,
    pub ratio: u32,
    /// Whether the key of a row's own group does not count, even when it is complete.
    pub apart: bool,
}
impl Search<'_> {
    /// Entries of a row in the list of tokens.
    fn size(&self) -> u32 {
        if self.ratio == 1 && !self.apart { self.top } else { (self.top + 1) * self.ratio }
    }
    /// Whether lists of tokens are worth their making after `tokens`, and every row from `start` on has enough keys for one.
    pub fn listed(&self, start: u32, tokens: u32) -> bool {
        self.top > 0 && tokens >= 4096 && start >= self.size() && self.top <= tokens / self.ratio / 2
    }
    pub fn scores(&self, e: &Engine, panels: Option<&Vector>, out: &Vector, (at, start, rows, count): (u32, u32, u32, u32)) -> io::Result<()> {
        e.0.run(Op::IndexScores {
            q: &self.q.0, weights: self.weights.map(|w| &*w.0), keys: self.keys.buffer(), panels: panels.map(|p| &*p.0), count,
            ratio: self.ratio, out: &out.0, heads: self.heads, width: self.width, at, start: start - u32::from(self.apart), rows,
        })
    }
    /// The tokens that the rows of `span` read, in a list for each: those of its best keys and those after its last key. Also how
    /// many entries a row has.
    pub fn list(&self, e: &Engine, span: Span, start: u32) -> io::Result<(Vector, u32)> {
        let keys = |tokens: u32| (tokens - u32::from(self.apart)) / self.ratio;
        let count = keys(start + span.rows);
        // One set of half floats serves all tiles of a long pass. A short history is quick to score in single precision.
        let panels = if span.rows >= PANELS && ops::index_panels(self.heads, self.width) {
            let out = e.output(count.next_multiple_of(64) as usize * self.width as usize / 2)?;
            e.0.run(Op::IndexKeys { keys: self.keys.buffer(), count, out: &out.0 })?;
            Some(out)
        } else {
            None
        };
        // Bound temporary scores even at long context. Only the key lists
        // survive between tiles, so attention still uses the original span.
        let batch = (SCORES / count).clamp(1, span.rows);
        let batch = if batch < span.rows && batch >= 64 { batch / 64 * 64 } else { batch };
        let scores = e.output(batch as usize * count as usize)?;
        let best = e.output(span.rows as usize * self.top as usize)?;
        let mut at = 0;
        while at < span.rows {
            let rows = batch.min(span.rows - at);
            let count = keys(start + at + rows);
            self.scores(e, panels.as_ref(), &scores, (span.at + at, start + at, rows, count))?;
            e.0.run(Op::IndexList { scores: &scores.0, out: &best.0, at, tokens: count, top: self.top, rows })?;
            at += rows;
        }
        let size = self.size();
        if size == self.top {
            return Ok((best, size));
        }
        let tokens = e.output(span.rows as usize * size as usize)?;
        e.0.run(Op::IndexTokens { groups: &best.0, out: &tokens.0, top: self.top, ratio: self.ratio, start, rows: span.rows, apart: self.apart })?;
        Ok((tokens, size))
    }
}
impl Choice {
    pub(super) fn keys(&self, ratio: u32, held: bool) -> ops::Keys<'_> {
        match self {
            Self::Scores { scores, cuts, count } => ops::Keys::Scores(ops::Sparse {
                scores: &scores.0, cuts: &cuts.0, count: *count, ratio, held,
            }),
            Self::List { indices, top } => ops::Keys::List { indices: &indices.0, top: *top },
        }
    }
}
/// From this many rows on, attention is done as matrix products over up to `COLUMNS` tokens, with `SCORES` at a time.
const SHEET: u32 = 16;
const COLUMNS: u32 = 1 << 15;
const SCORES: u32 = 16 << 20;
/// Up to so many rows of a unit go one by one, where tiles for 32 rows would be mostly empty.
const ALONE: u32 = 4;
/// From this many rows on, index scores come from the tensor cores.
const PANELS: u32 = 64;
impl RowCache {
    /// For a text of `tokens`.
    pub fn new(e: &Engine, s: &AttentionShape, tokens: u32) -> io::Result<Self> {
        if tokens == 0 || !s.fits() {
            return Err(io::Error::other("invalid KV cache dimensions"));
        }
        let slide = Slide::new(s.window, tokens);
        Self::with(e, s, slide.limit, slide)
    }
    fn with(e: &Engine, s: &AttentionShape, capacity: u32, slide: Slide) -> io::Result<Self> {
        let rows = capacity as usize * s.kv_heads as usize;
        let index = (capacity.div_ceil(s.index_ratio) as usize).checked_mul(4 * s.index_width as usize);
        let index = index.ok_or_else(|| io::Error::other("KV capacity overflow"))?;
        Ok(Self {
            shape: *s,
            keys: Stored::new(e, s.formats.0, s.head, rows)?,
            values: Stored::new(e, s.formats.1, s.head, rows)?,
            index: State(e.0.allocate(index.max(4), false)?),
            capacity,
            tokens: 0,
            slide,
            parts: None,
            base: 0,
            held: None,
        })
    }
    /// Memory for a text of `tokens`.
    pub fn grow(&mut self, e: &Engine, tokens: u32) -> io::Result<()> {
        let capacity = self.slide.grow(tokens);
        if capacity <= self.capacity { Ok(()) } else { self.resize(e, 0, capacity) }
    }
    /// The rows from `from` on, so many, become the first of `to`.
    fn copy_rows(&self, e: &Engine, to: &Self, from: u32, rows: u32) -> io::Result<()> {
        for (to, x) in [(&to.keys, &self.keys), (&to.values, &self.values)] {
            let each = self.shape.kv_heads as usize * x.stride();
            if rows > 0 {
                e.0.copy_part(&to.data, 0, &x.data, from as usize * each, rows as usize * each)?;
            }
        }
        Ok(())
    }
    /// What a mark needs of a cache that forgets.
    pub fn copy(&self, e: &Engine) -> io::Result<Option<Self>> {
        let Some((rows, slide)) = self.slide.copy(self.tokens) else { return Ok(None) };
        let mut new = Self::with(e, &self.shape, rows.max(1), slide)?;
        self.copy_rows(e, &new, self.tokens - rows, rows)?;
        (new.tokens, new.base) = (rows, rows);
        Ok(Some(new))
    }
    /// Bytes of so many keys, values, index keys and waiting parts of those.
    fn sizes(&self, at: shelf::Rows) -> [usize; 4] {
        let (rows, w) = (at.rows as usize * self.shape.kv_heads as usize, 4 * self.shape.index_width as usize);
        [rows * self.keys.stride(), rows * self.values.stride(), (at.rows / self.shape.index_ratio) as usize * w, (at.rows - at.base) as usize * w]
    }
    pub fn save(&self, e: &Engine) -> io::Result<Kept> {
        let at = shelf::Rows { rows: self.tokens, base: self.base, gone: self.slide.gone() };
        let [k, v, i, p] = self.sizes(at);
        let parts = match &self.parts {
            Some(parts) => e.save_part(&parts.0, p)?,
            None => Bytes::Ram(vec![]),
        };
        let parts = vec![e.save_part(&self.keys.data, k)?, e.save_part(&self.values.data, v)?, e.save_part(&self.index.0, i)?, parts];
        Ok(Kept { numbers: at.numbers(), parts })
    }
    pub fn load(&mut self, e: &Engine, p: &Kept, tokens: u32) -> io::Result<()> {
        let (at, [keys, values, index, parts]) = (shelf::Rows::until(p, tokens)?, &p.parts[..]) else { return Err(io::Error::other("not a saved K/V cache")) };
        if at.rows > self.capacity {
            *self = Self::with(e, &self.shape, at.rows, self.slide)?;
        }
        let [k, v, i, n] = self.sizes(at);
        e.load_part(&self.keys.data, keys, k)?;
        e.load_part(&self.values.data, values, v)?;
        e.load_part(&self.index.0, index, i)?;
        self.parts = None;
        if n > 0 {
            let new = State(e.0.allocate(n.next_power_of_two(), false)?);
            e.load_part(&new.0, parts, n)?;
            self.parts = Some(new);
        }
        (self.tokens, self.base) = (at.rows, at.base);
        self.slide.found(at.gone, at.rows);
        Ok(())
    }
    /// Moves to new memory, without the first `drop` rows.
    fn resize(&mut self, e: &Engine, drop: u32, capacity: u32) -> io::Result<()> {
        let (s, new) = (self.shape, Self::with(e, &self.shape, capacity, self.slide)?);
        self.copy_rows(e, &new, drop, self.tokens - drop)?;
        // Only caches that keep everything have an index.
        let index = (self.tokens / s.index_ratio) as usize * 4 * s.index_width as usize;
        if index > 0 {
            e.0.copy_part(&new.index.0, 0, &self.index.0, 0, index)?;
        }
        (self.keys, self.values, self.index, self.capacity) = (new.keys, new.values, new.index, capacity);
        self.forget(drop);
        Ok(())
    }
    fn forget(&mut self, rows: u32) {
        self.tokens -= rows;
        self.base = self.base.saturating_sub(rows);
        self.slide.dropped(rows);
    }
    fn room(&mut self, e: &Engine, more: u32) -> io::Result<()> {
        match self.slide.room(self.tokens, more, self.capacity)? {
            Room::Enough => {}
            Room::Shift(drop) => {
                self.copy_rows(e, self, drop, self.tokens - drop)?;
                self.forget(drop);
            }
            Room::Move { drop, capacity } => self.resize(e, drop, capacity)?,
        }
        Ok(())
    }
    /// Forgets the index rows of keys that are complete.
    pub fn begin(&mut self, e: &Engine) -> io::Result<()> {
        self.slide.begin(self.tokens);
        let r = self.shape.index_ratio;
        let full = (self.tokens - self.base) / r * r;
        if let Some(parts) = self.parts.as_ref().filter(|_| full > 0) {
            let (w, rest) = (4 * self.shape.index_width as usize, self.tokens - self.base - full);
            if rest > 0 {
                // They cannot overlap: fewer than `r` rows move by at least `r`.
                e.0.copy_part(&parts.0, 0, &parts.0, full as usize * w, rest as usize * w)?;
            }
        }
        self.base += full;
        Ok(())
    }
    pub fn truncate(&mut self, tokens: u32) -> io::Result<()> {
        let tokens = self.slide.cut(tokens)?;
        if tokens < self.base {
            if !tokens.is_multiple_of(self.shape.index_ratio) {
                return Err(io::Error::other("cannot cut inside an old index key"));
            }
            self.base = tokens;
        }
        self.tokens = self.tokens.min(tokens);
        if self.held.is_some() {
            self.held = Some(None);
        }
        Ok(())
    }
    pub fn hold(&mut self, on: bool) {
        self.held = (on && self.shape.index_width > 0).then_some(None);
    }

    /// Stores the rows of `span`. `angles` gives those of the rotary positions of index keys, from one on, so many.
    fn append(&mut self, e: &Engine, span: Span, x: &Attention<Vector>, angles: &dyn Fn(u32, u32) -> io::Result<Vector>) -> io::Result<()> {
        self.room(e, span.rows)?;
        let (s, start) = (self.shape, self.tokens);
        let h = s.kv_heads;
        for (x, out) in [(&x.k, &self.keys), (&x.v, &self.values)] {
            e.0.run(Op::KvStore { x: &x.0, from: span.at * h, out, to: start * h, rows: span.rows * h })?;
        }
        self.tokens += span.rows;
        let w = s.index_width as usize;
        let Some(Index { k, pool, .. }) = &x.index else {
            self.base = self.tokens;
            return if w == 0 { Ok(()) } else { Err(io::Error::other("an index without keys")) };
        };
        let Some(pool) = pool else {
            if s.index_ratio != 1 {
                return Err(io::Error::other("pooled index keys need a norm"));
            }
            self.base = self.tokens;
            return e.store_part(&self.index, start as usize * w, k, span.at as usize * w, span.rows as usize * w);
        };
        let need = (self.tokens - self.base) as usize * w;
        let old = self.parts.take();
        let parts = match old {
            Some(p) if p.elements() >= need => p,
            old => {
                let new = State(e.0.allocate(4 * need.next_power_of_two(), false)?);
                if let Some(old) = old.filter(|_| start > self.base) {
                    e.0.copy_part(&new.0, 0, &old.0, 0, 4 * (start - self.base) as usize * w)?;
                }
                new
            }
        };
        e.store_part(&parts, (start - self.base) as usize * w, k, span.at as usize * w, span.rows as usize * w)?;
        let (first, end) = (start / s.index_ratio, self.tokens / s.index_ratio);
        if end > first {
            let angles = angles(first, end - first)?;
            e.0.run(Op::IndexPool {
                x: &parts.0, from: first * s.index_ratio - self.base, gain: &pool.gain.0, angles: &angles.0,
                out: &self.index.0, to: first, count: end - first, width: s.index_width, ratio: s.index_ratio,
                dims: pool.rope.dims, eps: pool.eps,
            })?;
        }
        self.parts = Some(parts);
        Ok(())
    }
    /// A sparse history with one key per token can share a compact list between
    /// query heads. A draft holding an earlier cutoff also reads its newer keys.
    fn list(&self, rows: u32) -> bool {
        let s = self.shape;
        s.index_width > 0 && self.held.is_none()
            && (rows < SHEET || self.tokens > COLUMNS || rows >= PANELS && ops::gathers(rows, s.heads, s.kv_heads, s.head))
    }
    /// Which old tokens the rows of `span`, already stored, look at. None: all of them.
    fn choose(&self, e: &Engine, span: Span, start: u32, x: &Attention<Vector>, list: bool) -> io::Result<Option<Choice>> {
        let (s, count) = (self.shape, (start + span.rows) / self.shape.index_ratio);
        let Some(index) = x.index.as_ref().filter(|_| count > s.index_top) else { return Ok(None) };
        let search = Search {
            q: &index.q, weights: index.w.as_ref(), keys: &self.index, heads: s.index_heads, width: s.index_width, top: s.index_top,
            ratio: s.index_ratio, apart: false,
        };
        if list && search.listed(start, start + span.rows) {
            let (indices, top) = search.list(e, span, start)?;
            return Ok(Some(Choice::List { indices, top }));
        }
        let scores = e.output(span.rows as usize * count as usize)?;
        search.scores(e, None, &scores, (span.at, start, span.rows, count))?;
        let cuts = e.output(2 * span.rows as usize)?;
        e.0.run(Op::IndexCut { scores: &scores.0, out: &cuts.0, tokens: count, top: s.index_top, rows: span.rows })?;
        Ok(Some(Choice::Scores { scores, cuts, count }))
    }
    /// How many blocks share the tokens of each head. One warp a head would read all of them in turn, and with few rows there
    /// are warps to spare.
    fn parts(&self, e: &Engine, rows: u32, tokens: u32) -> u32 {
        let (s, warps) = (self.shape, rows * self.shape.heads);
        if ops::shares_keys(rows, s.heads, s.kv_heads, s.head, (self.keys.code(), self.values.code())) {
            // At least 32 tokens a warp, and no more blocks than the card has cores.
            let blocks = rows * s.heads / if s.head == 256 { 4 } else { 8 };
            tokens.div_ceil(256).min(e.0.cores() / blocks).max(1)
        } else if rows <= ops::ONES {
            // Blocks of 16 warps. Below about 1000 tokens, putting the parts together costs more than they save.
            (tokens / 512).min(e.0.cores() / warps).max(1)
        } else {
            (e.0.busy() / warps).min(tokens / 16).max(1)
        }
    }
    /// `attend` for a few rows of several sequences, which follow each other from row 0 on, in one go. False, with nothing done:
    /// they do not fit into one.
    pub(crate) fn attend_together(e: &Engine, on: &mut [(Span, u32, Places, &mut RowCache)], x: &Attention<Vector>, angles: &dyn Fn(&Places, u32, u32) -> io::Result<Vector>, out: &Vector) -> io::Result<bool> {
        let rows: u32 = on.iter().map(|o| o.0.rows).sum();
        let Some(s) = on.first().map(|o| o.3.shape) else { return Ok(false) };
        if on.len() < 2 || rows > ops::ONES || !matches!(s.head, 32 | 64 | 128 | 256) || on.iter().any(|o| o.3.held.is_some()) {
            return Ok(false);
        }
        // Rows that begin at different tokens cannot share a span.
        if on.iter().any(|o| o.0.rows > 1 && s.first(o.3.tokens + o.0.rows) > 0) {
            return Ok(false);
        }
        let (mut choices, mut tokens) = (vec![], 0);
        for (span, _, places, c) in on.iter_mut() {
            c.append(e, *span, x, &|first, n| angles(places, first, n))?;
            let start = c.tokens - span.rows;
            choices.push((start, c.choose(e, *span, start, x, c.list(rows))?));
            tokens = tokens.max(c.tokens - s.first(c.tokens));
        }
        let first = &on[0].3;
        let turn = |x: &Vector, out: &Vector, back| e.0.run(Op::KvTurn { x: &x.0, out: &out.0, width: s.head, at: 0, rows: rows * s.heads, back });
        let turned = if first.keys.turns() {
            let t = e.output(x.q.elements())?;
            turn(&x.q, &t, false)?;
            Some(t)
        } else {
            None
        };
        let parts = first.parts(e, rows, tokens);
        let split = if parts > 1 { Some(e.output((rows * s.heads * parts * (s.head + 2)) as usize)?) } else { None };
        let seen: Vec<_> = on.iter().zip(&choices).map(|((span, _, _, c), (start, choice))| ops::Seen {
            k: &c.keys,
            v: &c.values,
            sparse: choice.as_ref().map(|c| c.keys(s.index_ratio, false)),
            from: s.first(c.tokens),
            start: *start,
            rows: span.rows,
        }).collect();
        let to = &split.as_ref().unwrap_or(out).0;
        e.0.run(Op::AttendSpans { q: &turned.as_ref().unwrap_or(&x.q).0, on: &seen, out: to, heads: s.heads, kv_heads: s.kv_heads, parts })?;
        if let Some(x) = &split {
            e.0.run(Op::AttendJoin { x: &x.0, out: &out.0, width: s.head, at: 0, rows: rows * s.heads, parts })?;
        }
        if first.values.turns() {
            turn(out, out, true)?;
        }
        Ok(true)
    }
    /// Attention of the rows of `span`, which it stores, written to the same rows of `out`.
    pub(crate) fn attend(&mut self, e: &Engine, span: Span, x: &Attention<Vector>, angles: &dyn Fn(u32, u32) -> io::Result<Vector>, out: &Vector) -> io::Result<()> {
        let s = self.shape;
        self.append(e, span, x, angles)?;
        let start = self.tokens - span.rows;
        let turned = if self.keys.turns() {
            let t = e.output(x.q.elements())?;
            let (at, rows) = (span.at * s.heads, span.rows * s.heads);
            e.0.run(Op::KvTurn { x: &x.q.0, out: &t.0, width: s.head, at, rows, back: false })?;
            Some(t)
        } else {
            None
        };
        let q = turned.as_ref().unwrap_or(&x.q);
        let list = self.list(span.rows);
        let (holds, old) = (self.held.is_some(), self.held.take());
        let again = matches!(&old, Some(Some(_)));
        let choice = match old {
            Some(Some(c)) => Some(c),
            _ => self.choose(e, span, start, x, list)?,
        };
        let sparse = choice.as_ref().map(|c| c.keys(s.index_ratio, again));
        let sheets = match sparse {
            Some(ops::Keys::Scores(scores)) => Some(Some(scores)),
            None => Some(None),
            Some(ops::Keys::List { .. }) => None,
        };
        if let Some(scores) = sheets.filter(|_| span.rows >= SHEET && !again) {
            if (start + span.rows).min(s.window) > COLUMNS {
                self.segments(e, span, start, q, scores, out)?;
                return self.finish(e, span, out, None, holds);
            }
            self.products(e, span, start, q, scores, out)?;
            return self.finish(e, span, out, choice.filter(|_| span.rows == 1), holds);
        }
        if s.first(start + span.rows) == 0 {
            self.rows(e, span, (0, start), q, sparse, out)?;
        } else {
            // Each row begins at another token.
            for t in 0..span.rows {
                let one = Span { at: span.at + t, rows: 1 };
                self.rows(e, one, (s.first(start + t + 1), start + t), q, None, out)?;
            }
        }
        // The scores of several rows are no choice for the row after them.
        self.finish(e, span, out, choice.filter(|_| again || span.rows == 1), holds)
    }
    /// The rows of `span` go through the tokens from `from` on, one after the other.
    fn rows(&self, e: &Engine, span: Span, (from, start): (u32, u32), q: &Vector, sparse: Option<ops::Keys>, out: &Vector) -> io::Result<()> {
        let s = self.shape;
        let warps = span.rows * s.heads;
        let parts = match &sparse {
            Some(ops::Keys::List { top, .. }) if ops::gathers(span.rows, s.heads, s.kv_heads, s.head) => {
                (e.0.busy() / (span.rows * s.kv_heads)).min(top / 128).max(1)
            }
            _ => self.parts(e, span.rows, start + span.rows - from),
        };
        let split = if parts > 1 { Some(e.output((warps * parts * (s.head + 2)) as usize)?) } else { None };
        e.0.run(Op::AttendRows {
            q: &q.0, k: &self.keys, v: &self.values, sparse, out: &split.as_ref().unwrap_or(out).0,
            heads: s.heads, kv_heads: s.kv_heads, at: span.at, from, start, rows: span.rows, parts,
        })?;
        if let Some(x) = split {
            e.0.run(Op::AttendJoin { x: &x.0, out: &out.0, width: s.head, at: span.at * s.heads, rows: warps, parts })?;
        }
        Ok(())
    }
    fn finish(&mut self, e: &Engine, span: Span, out: &Vector, choice: Option<Choice>, holds: bool) -> io::Result<()> {
        let s = self.shape;
        if self.values.turns() {
            let (at, rows) = (span.at * s.heads, span.rows * s.heads);
            e.0.run(Op::KvTurn { x: &out.0, out: &out.0, width: s.head, at, rows, back: true })?;
        }
        if holds {
            self.held = Some(choice);
        }
        Ok(())
    }
    /// Attention of many rows, as two matrix products for each key head: queries with keys, and the softmax of that with
    /// the values.
    fn products(&self, e: &Engine, span: Span, start: u32, q: &Vector, sparse: Option<ops::Sparse>, out: &Vector) -> io::Result<()> {
        let (s, tokens) = (self.shape, start + span.rows);
        // Rows that begin at different tokens go together as long as they share about half of what they read.
        let (window, together) = if s.first(tokens) > 0 { (s.window, s.window.max(64)) } else { (u32::MAX, span.rows) };
        // As the product kernels want it.
        let cols = tokens.min(window.saturating_add(together)).next_multiple_of(64);
        let (sharing, whole) = (s.heads / s.kv_heads, (span.rows * s.heads * s.head) as usize);
        let (from, row) = (4 * (span.at * s.heads * s.head) as usize, (sharing * s.head) as usize);
        let mine = e.output(whole)?;
        e.0.copy_part(&mine.0, 0, &q.0, from, 4 * whole)?;
        // The query heads that share a key head come together: `[key head][row][head][value]`.
        let turn = |x: &State, y: &Vector, mode| {
            e.0.run(Op::StreamsRows { x: &x.0, y: &y.0, width: row as u32, rows: span.rows, streams: s.kv_heads, mode })
        };
        let apart = State(e.0.allocate(4 * whole, true)?);
        turn(&apart, &mine, 1)?;
        let most = (SCORES / (sharing * cols)).min(together).clamp(1, span.rows);
        let part = e.output(most as usize * row)?;
        for own in 0..s.kv_heads {
            // A long prefix is shared by every tile. Decode and transpose it
            // once per K/V head. Future columns are masked by AttendWeights.
            let common = window == u32::MAX && start >= span.rows && most < span.rows;
            let sheets = |from: u32, tokens: u32| -> io::Result<_> {
                let cols = tokens.next_multiple_of(64);
                let keys = e.output(cols as usize * s.head as usize)?;
                let values = e.output(cols as usize * s.head as usize)?;
                e.0.run(Op::KvSheets { k: &self.keys, v: &self.values, keys: &keys.0, values: &values.0, from, tokens, cols, kv_heads: s.kv_heads, own })?;
                Ok((keys, values, cols))
            };
            let shared = common.then(|| sheets(0, tokens)).transpose()?;
            let mut first = 0;
            while first < span.rows {
                let rows = most.min(span.rows - first);
                let from = s.first(start + first + 1);
                let tile;
                let (keys, values, cols) = match &shared {
                    Some((k, v, cols)) => (k, v, *cols),
                    None => {
                        tile = sheets(from, start + first + rows - from)?;
                        (&tile.0, &tile.1, tile.2)
                    }
                };
                let (n, at, size) = (rows * sharing, 4 * (own * span.rows + first) as usize * row, 4 * rows as usize * row);
                e.0.copy_part(&part.0, 0, &apart.0, at, size)?;
                let weights = e.output((n * cols) as usize)?;
                e.0.run(Op::Matmul { w: &keys.0, from: 0, kind: 0, cols: s.head, height: cols, x: &part.0, y: &weights.0, rows: n })?;
                let (start, row) = if from == 0 { (start, first) } else { (start + first - from, 0) };
                e.0.run(Op::AttendWeights { s: &weights.0, sparse, heads: sharing, cols, start, first: row, rows, window, part: None })?;
                e.0.run(Op::Matmul { w: &values.0, from: 0, kind: 0, cols, height: s.head, x: &weights.0, y: &part.0, rows: n })?;
                e.0.copy_part(&apart.0, at, &part.0, 0, size)?;
                first += rows;
            }
        }
        turn(&apart, &mine, 0)?;
        e.0.copy_part(&out.0, from, &mine.0, 0, 4 * whole)
    }
    /// `products` over more tokens than one product takes: `COLUMNS` of them at a time, whose results come together at the end.
    fn segments(&self, e: &Engine, span: Span, start: u32, q: &Vector, sparse: Option<ops::Sparse>, out: &Vector) -> io::Result<()> {
        let (s, tokens) = (self.shape, start + span.rows);
        let (sharing, whole) = (s.heads / s.kv_heads, (span.rows * s.heads * s.head) as usize);
        let (from, row) = (4 * (span.at * s.heads * s.head) as usize, (sharing * s.head) as usize);
        let (mine, apart) = (e.output(whole)?, State(e.0.allocate(4 * whole, true)?));
        e.0.copy_part(&mine.0, 0, &q.0, from, 4 * whole)?;
        let turn = |mode| e.0.run(Op::StreamsRows { x: &apart.0, y: &mine.0, width: row as u32, rows: span.rows, streams: s.kv_heads, mode });
        turn(1)?;
        let base = s.first(start + 1);
        let (parts, most) = ((tokens - base).div_ceil(COLUMNS), (SCORES / (sharing * COLUMNS)).clamp(1, span.rows));
        let (heads, each) = (span.rows * sharing, span.rows as usize * row);
        let part = e.output(most as usize * row)?;
        let (sums, ends, joined) = (e.output(parts as usize * each)?, e.output(2 * (parts * heads) as usize)?, e.output(each)?);
        for own in 0..s.kv_heads {
            for i in 0..parts {
                let from = base + i * COLUMNS;
                let n = COLUMNS.min(tokens - from);
                let cols = n.next_multiple_of(64);
                let (keys, values) = (e.output((cols * s.head) as usize)?, e.output((cols * s.head) as usize)?);
                e.0.run(Op::KvSheets { k: &self.keys, v: &self.values, keys: &keys.0, values: &values.0, from, tokens: n, cols, kv_heads: s.kv_heads, own })?;
                let mut first = 0;
                while first < span.rows {
                    let rows = most.min(span.rows - first);
                    let (n, size) = (rows * sharing, 4 * rows as usize * row);
                    e.0.copy_part(&part.0, 0, &apart.0, 4 * (own * span.rows + first) as usize * row, size)?;
                    let weights = e.output((n * cols) as usize)?;
                    e.0.run(Op::Matmul { w: &keys.0, from: 0, kind: 0, cols: s.head, height: cols, x: &part.0, y: &weights.0, rows: n })?;
                    let at = i * heads + first * sharing;
                    e.0.run(Op::AttendWeights { s: &weights.0, sparse, heads: sharing, cols, start, first, rows, window: s.window, part: Some((from, &ends.0, at)) })?;
                    e.0.run(Op::Matmul { w: &values.0, from: 0, kind: 0, cols, height: s.head, x: &weights.0, y: &part.0, rows: n })?;
                    e.0.copy_part(&sums.0, 4 * at as usize * s.head as usize, &part.0, 0, size)?;
                    first += rows;
                }
            }
            e.0.run(Op::SegmentJoin { x: &sums.0, ends: &ends.0, out: &joined.0, width: s.head, rows: heads, parts })?;
            e.0.copy_part(&apart.0, 4 * own as usize * each, &joined.0, 0, 4 * each)?;
        }
        turn(0)?;
        e.0.copy_part(&out.0, from, &mine.0, 0, 4 * whole)
    }
}

/// Units, and the input row of each: `down (silu(gate x) * (up x))`, or `down (max(0, cap * tanh(up x / cap))^2)`
/// without a gate.
pub(crate) struct Units {
    pub(super) jobs: Buffer,
    /// The matrices that `jobs` points to.
    _blocks: Vec<Block>,
    pub(super) count: u32,
    pub(super) cols: u32,
    pub(super) rows: u32,
    /// Without a gate, `up` stands in its place too.
    pub(super) kinds: [u32; 3],
    pub(super) gated: bool,
    pub(super) cap: f32,
    /// One past the highest input row.
    pub(super) reach: u32,
}
/// The same for `kernels/src/{vector,tiles}.rs`: runs of one row that a unit reads, of up to `FEW` and of up to `MANY`.
pub(crate) struct Parts {
    pub(super) parts: [Option<(Buffer, u32)>; 3],
    /// The input row of each result.
    pub(super) index: Rc<Buffer>,
    /// The matrices that `parts` points to.
    pub(super) _blocks: Vec<Block>,
    pub(super) count: u32,
    pub(super) cols: u32,
    pub(super) rows: u32,
    pub(super) kinds: [u32; 3],
    /// One past the highest input row.
    pub(super) reach: u32,
}
/// Where the matrices of a unit start in a block. Without a gate, `up` is there twice.
pub(crate) struct Unit {
    pub block: Block,
    pub at: [usize; 3],
}
impl Engine {
    /// Each unit with the rows of `x` that it reads. `cols` to `rows` and back. The results in that order.
    pub(crate) fn units(&self, jobs: &[(Unit, Vec<u32>)], (gate, up, down): (Option<u32>, u32, u32), cap: f32, cols: u32, rows: u32, x: &Vector) -> io::Result<Vector> {
        let kinds = [gate.unwrap_or(up), up, down];
        let fast = kinds.iter().zip([cols, cols, rows]).all(|(&k, n)| super::ops::tensor_cores(k, n));
        let (mut bytes, mut reach, mut count) = (Vec::new(), 0, 0u32);
        let (mut parts, mut index) = ([vec![], vec![], vec![]], vec![]);
        let mut sizes = [0; 3];
        for ((size, shape), kind) in sizes.iter_mut().zip([[cols, rows], [cols, rows], [rows, cols]]).zip(kinds) {
            *size = crate::quant::blocks::bytes(kind, &shape.map(u64::from))? as usize;
        }
        for (u, on) in jobs {
            let mut at = [0; 3];
            for (i, kind) in kinds.into_iter().enumerate() {
                let known = crate::gpu::readable(kind) && u.at[i].is_multiple_of(4);
                at[i] = u.block.address(self, u.at[i], sizes[i]).filter(|_| known).ok_or_else(|| io::Error::other("invalid gated unit"))?;
            }
            for run in on.chunks(super::ops::MANY as usize) {
                let n = run.len() as u32;
                let (class, each) = if n <= ALONE { (0, 1) } else { (if n <= super::ops::FEW { 1 } else { 2 }, run.len()) };
                for run in run.chunks(each) {
                    at.iter().for_each(|p| parts[class].extend(p.to_ne_bytes()));
                    parts[class].extend((index.len() as u32).to_ne_bytes());
                    parts[class].extend((run.len() as u32).to_ne_bytes());
                    index.extend_from_slice(run);
                }
            }
            for &row in on {
                reach = reach.max(row.checked_add(1).ok_or_else(|| io::Error::other("invalid row"))?);
                if !fast {
                    at.iter().for_each(|p| bytes.extend(p.to_ne_bytes()));
                    bytes.extend(u64::from(row).to_ne_bytes());
                }
            }
            count += on.len() as u32;
        }
        if fast {
            let up = |b: &[u8]| self.0.upload(&mut &b[..], b.len(), true);
            let some = |b: &Vec<u8>| if b.is_empty() { Ok(None) } else { io::Result::Ok(Some((up(b)?, b.len() as u32 / 32))) };
            let table = Parts {
                parts: [some(&parts[0])?, some(&parts[1])?, some(&parts[2])?],
                index: Rc::new(self.0.upload(&mut Values(&index, |i: &u32| i.to_ne_bytes()), 4 * index.len(), true)?),
                _blocks: jobs.iter().map(|j| j.0.block.clone()).collect(),
                count, cols, rows, kinds, reach,
            };
            return self.unit_products(&table, gate.is_some(), cap, x);
        }
        let table = Units {
            jobs: self.0.upload(&mut &bytes[..], bytes.len(), true)?,
            _blocks: jobs.iter().map(|j| j.0.block.clone()).collect(),
            count, cols, rows, kinds, reach, cap,
            gated: gate.is_some(),
        };
        let mid = self.output(count as usize * rows as usize)?;
        self.0.run(Op::UnitsIn { table: &table, x: &x.0, x_rows: super::rows(x.elements(), cols as usize)?, out: &mid.0 })?;
        let out = self.output(count as usize * cols as usize)?;
        self.0.run(Op::UnitsOut { table: &table, x: &mid.0, out: &out.0 })?;
        Ok(out)
    }

    /// The results of the parts of a table, in order.
    pub(super) fn unit_products(&self, t: &Parts, gated: bool, cap: f32, x: &Vector) -> io::Result<Vector> {
        let product = |which: usize, x: &Vector, width: u32| {
            let out = self.output(t.count as usize * width as usize)?;
            let x_rows = super::rows(x.elements(), if which == 2 { t.rows } else { t.cols } as usize)?;
            self.0.run(Op::UnitProducts { table: t, which, x: &x.0, x_rows, out: &out.0 })?;
            io::Result::Ok(out)
        };
        // Parts of one row have their gate and up in one launch.
        if gated && t.parts[1..].iter().all(Option::is_none) {
            use super::ops::Job;
            let (n, x_rows) = (t.count as usize * t.rows as usize, super::rows(x.elements(), t.cols as usize)?);
            let (gate, up) = (self.output(n)?, self.output(n)?);
            let jobs = [(0, &gate), (1, &up)].map(|(which, y)| Job { w: None, which, kind: t.kinds[which], height: t.rows, y: &y.0 });
            self.0.run(Op::Products { jobs: &jobs, parts: Some(t), x: &x.0, cols: t.cols, rows: x_rows })?;
            return product(2, &self.transform(&gate, &up, n, 2, cap)?, t.cols);
        }
        let up = product(1, x, t.rows)?;
        let mid = if gated { self.transform(&product(0, x, t.rows)?, &up, up.elements(), 2, cap)? } else { self.capped(up, cap)? };
        product(2, &mid, t.cols)
    }

    /// `x` has `each` vectors a row, and `angles` a row of cosines and sines for each of its rows.
    pub(crate) fn rotate(&self, x: &Vector, angles: &Vector, width: usize, rows: usize) -> io::Result<Vector> {
        let each = super::rows(x.elements(), width)? / rows as u32;
        let out = self.output(x.elements())?;
        let dims = (angles.elements() / rows) as u32;
        self.0.run(Op::Rotate { x: &x.0, angles: &angles.0, out: &out.0, width: width as u32, each, rows: rows as u32, dims })?;
        Ok(out)
    }
    pub(crate) fn activate(&self, x: &Vector, sigmoid: bool, share: f32, scale: f32) -> io::Result<Vector> {
        let out = self.output(x.elements())?;
        self.0.run(Op::Activate { x: &x.0, out: &out.0, n: x.elements() as u32, sigmoid, share, scale })?;
        Ok(out)
    }
    /// The product value by value.
    pub(crate) fn hadamard(&self, x: &Vector, y: &Vector) -> io::Result<Vector> {
        if x.elements() != y.elements() {
            return Err(io::Error::other("factors of different sizes"));
        }
        let out = self.output(x.elements())?;
        self.0.run(Op::Times { x: &x.0, y: &y.0, out: &out.0, n: x.elements() as u32 })?;
        Ok(out)
    }
    /// `x * sigmoid(gate)`, a value of `gate` for as many of `x` as there are more of them. Plus `base`, if any.
    pub(crate) fn gated(&self, base: Option<&Vector>, x: &Vector, gate: &Vector) -> io::Result<Vector> {
        let each = super::rows(x.elements(), gate.elements())?;
        let out = self.output(x.elements())?;
        self.0.run(Op::Gated { base: base.map(|b| &*b.0), x: &x.0, gate: &gate.0, out: &out.0, n: x.elements() as u32, each })?;
        Ok(out)
    }
}

/// `n` residual streams, `[stream][row][value]`.
pub struct Streams {
    x: State,
    n: u32,
    /// What `x` still lacks. The next norm adds it in the same launch.
    pending: RefCell<Option<Write>>,
    /// The same with factors that are used as they are, for the next `mixed_read`.
    plain: RefCell<Option<(Vector, Vector)>>,
}
/// `how(strengths[row][stream]) * update[row]` for each stream.
pub(crate) struct Write {
    pub(super) strengths: Vector,
    pub(super) how: Activation,
    pub(super) update: Vector,
}
impl Streams {
    pub fn repeat(e: &Engine, x: &Vector, n: usize) -> io::Result<Self> {
        Ok(Self { x: e.streams(x, n)?, n: n as u32, pending: RefCell::default(), plain: RefCell::default() })
    }
    pub fn state(&self, e: &Engine) -> io::Result<&State> {
        if let Some(w) = self.pending.take() {
            let rows = w.strengths.elements() as u32 / self.n;
            let strengths = e.activate(&w.strengths, w.how.sigmoid, w.how.share, w.how.scale)?;
            let width = (w.update.elements() / rows as usize) as u32;
            e.0.run(Op::WriteEach { x: &self.x.0, strengths: &strengths.0, update: &w.update.0, width, rows, streams: self.n })?;
        }
        if let Some((strengths, update)) = self.plain.take() {
            let rows = strengths.elements() as u32 / self.n;
            let width = super::rows(update.elements(), rows as usize)?;
            e.0.run(Op::WriteEach { x: &self.x.0, strengths: &strengths.0, update: &update.0, width, rows, streams: self.n })?;
        }
        Ok(&self.x)
    }
    /// Adds `strengths[row][stream] * update[row]` to each stream, at the latest when somebody reads them.
    pub fn write_plain(&self, e: &Engine, strengths: &Vector, update: &Vector) -> io::Result<()> {
        let rows = strengths.elements() / self.n as usize;
        if rows == 0 || strengths.elements() != rows * self.n as usize || update.elements() * self.n as usize != self.x.elements() || !update.elements().is_multiple_of(rows) {
            return Err(io::Error::other("update does not fit the residual streams"));
        }
        self.state(e)?;
        *self.plain.borrow_mut() = Some((strengths.clone(), update.clone()));
        Ok(())
    }
    pub fn mixed_read(&self, e: &Engine, m: &Mixing<Vector>) -> io::Result<(Vector, Option<Vector>)> {
        let (width, kinds) = (m.gain.elements() as u32, m.scales.elements() as u32);
        let rows = self.rows(width)?;
        if self.n != 4 {
            return Err(io::Error::other("this read takes four streams"));
        }
        let plain = self.plain.take();
        let x = &self.state(e)?.0;
        let out = e.output(rows as usize * width as usize)?;
        let factors = (kinds > 1).then(|| e.output((rows * 4 * (kinds - 1)) as usize)).transpose()?;
        e.0.run(Op::MixedRead {
            x, write: plain.as_ref().map(|(s, u)| (&*s.0, &*u.0)), matrix: &m.matrix.0, scales: &m.scales.0, base: &m.base.0, gain: &m.gain.0,
            out: &out.0, factors: factors.as_ref().map(|f| &*f.0), width, rows, kinds, eps: m.eps, floor: m.floor, magnitude: m.magnitude,
        })?;
        Ok((out, factors))
    }
    /// Rows of so many values.
    fn rows(&self, width: u32) -> io::Result<u32> {
        super::rows(self.x.elements(), width as usize * self.n as usize)
    }
    fn swap(&self, e: &Engine, y: &Vector, width: usize, mode: u32) -> io::Result<()> {
        if y.elements() != self.x.elements() {
            return Err(io::Error::other("rows do not fit the residual streams"));
        }
        let rows = self.rows(width as u32)?;
        e.0.run(Op::StreamsRows { x: &self.state(e)?.0, y: &y.0, width: width as u32, rows, streams: self.n, mode })
    }
    pub fn from_rows(e: &Engine, x: &Vector, n: usize, width: usize) -> io::Result<Self> {
        let s = Self { x: State(e.0.allocate(x.0.size(), true)?), n: n as u32, pending: RefCell::default(), plain: RefCell::default() };
        s.swap(e, x, width, 1)?;
        Ok(s)
    }
    pub fn to_rows(&self, e: &Engine, width: usize) -> io::Result<Vector> {
        let out = e.output(self.x.elements())?;
        self.swap(e, &out, width, 0)?;
        Ok(out)
    }
    pub fn add_rows(&self, e: &Engine, x: &Vector, width: usize) -> io::Result<()> {
        self.swap(e, x, width, 2)
    }
    pub fn norm(&self, e: &Engine, gain: &Vector, eps: f32) -> io::Result<Vector> {
        let width = gain.elements() as u32 / self.n;
        let (out, rows) = (e.output(self.x.elements())?, self.rows(width)?);
        // For many rows, one after the other is faster.
        if rows <= super::ops::ONES && width.is_multiple_of(256) && width <= 4096 && self.plain.borrow().is_none() {
            let write = self.pending.take();
            e.0.run(Op::WriteNorm { x: &self.x.0, write: write.as_ref(), gain: &gain.0, out: &out.0, width, rows, streams: self.n, eps })?;
            return Ok(out);
        }
        e.0.run(Op::StreamsNorm { x: &self.state(e)?.0, gain: &gain.0, out: &out.0, width, rows, streams: self.n, eps })?;
        Ok(out)
    }
    pub fn write_each(&self, e: &Engine, strengths: &Vector, how: Activation, update: &Vector) -> io::Result<()> {
        let rows = strengths.elements() as u32 / self.n;
        let width = super::rows(update.elements(), rows as usize)?;
        if self.rows(width)? != rows || strengths.elements() != rows as usize * self.n as usize {
            return Err(io::Error::other("update does not fit the residual streams"));
        }
        self.state(e)?;
        *self.pending.borrow_mut() = Some(Write { strengths: strengths.clone(), how, update: update.clone() });
        Ok(())
    }
    /// `gated_mean` with `gates = up * how(low)`. None when there is no launch for all of it.
    pub(super) fn gated_read(e: &Engine, x: &Vector, low: &Vector, how: Activation, up: &Weight, n: usize) -> io::Result<Option<Vector>> {
        let width = up.dims[1] as usize / n;
        let rows = super::rows(x.elements(), n * width)? as u32;
        if rows > super::ops::ONES || up.dims[0] != 256 || !super::ops::gated_read(up.kind) || !width.is_multiple_of(32) {
            return Ok(None);
        }
        let out = e.output(x.elements() / n)?;
        e.0.run(Op::GatedRead { x: &x.0, low: &low.0, how, up, out: &out.0, width: width as u32, rows, streams: n as u32 })?;
        Ok(Some(out))
    }
    pub fn gated_mean(e: &Engine, x: &Vector, gates: &Vector, n: usize, width: usize) -> io::Result<Vector> {
        let (rows, out) = (super::rows(x.elements(), n * width)?, e.output(x.elements() / n)?);
        e.0.run(Op::GatedMean { x: &x.0, gates: &gates.0, out: &out.0, width: width as u32, rows, streams: n as u32 })?;
        Ok(out)
    }
    pub fn matched(e: &Engine, q: &Vector, k: &Vector, value: &Vector, n: usize, width: usize) -> io::Result<Vector> {
        let (rows, out) = (super::rows(q.elements(), n * width)?, e.output(q.elements())?);
        e.0.run(Op::Matched { q: &q.0, k: &k.0, value: &value.0, out: &out.0, width: width as u32, rows, streams: n as u32 })?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn compact_index_matches_stable_top_k() {
        use super::Op;
        let e = Engine::new(0).unwrap();
        let mut seed = 41u32;
        for (tokens, top) in [(31, 1), (224, 224), (225, 112), (1792, 55), (1793, 224), (4097, 2048), (199_950, 2048), (40_001, 129), (32_768, 2048)] {
            // With many rows, candidates are looked for first.
            let rows = if tokens >= 32_768 { 18 } else { 4 };
            let mut scores = Vec::new();
            let mut expected = Vec::new();
            for row in 0..rows {
                let values: Vec<_> = (0..tokens).map(|i| {
                    seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1);
                    let random = seed as i32 as f32 * (1. / 2147483648.);
                    match row % 6 {
                        0 => seed as i32 as f32 * (1. / 2147483648.),
                        1 => if i % 2 == 0 { 0. } else { -0. },
                        2 => match seed % 997 {
                            0 => f32::INFINITY,
                            1 => f32::NEG_INFINITY,
                            _ => -1.,
                        },
                        3 => (seed % 13) as f32 - 7.,
                        // The sample, eight of every 64, has none of the high scores, or nothing else.
                        4 => if i % 64 >= 8 { 2. + random } else { random - 2. },
                        _ => if i % 64 < 8 && i / 64 < top / 10 { 2. + random } else { random - 2. },
                    }
                }).collect();
                let mut ids: Vec<_> = (0..tokens).collect();
                ids.sort_unstable_by(|&a, &b| values[b as usize].partial_cmp(&values[a as usize]).unwrap().then(a.cmp(&b)));
                ids.truncate(top as usize);
                ids.sort_unstable();
                expected.extend(ids);
                scores.extend(values);
            }
            let input = e.upload(&scores).unwrap();
            let out = e.output(((rows + 1) * top) as usize).unwrap();
            let run = |at, top| e.0.run(Op::IndexList { scores: &input.0, out: &out.0, at, tokens, top, rows });
            run(0, top).unwrap();
            let before = e.stats();
            run(1, top).unwrap();
            let after = e.stats();
            assert_eq!(before.allocations, after.allocations);
            assert_eq!((before.uploaded, before.downloaded), (after.uploaded, after.downloaded));
            let got = e.download(&out).unwrap();
            for (i, (&x, &want)) in got[top as usize..].iter().zip(&expected).enumerate() {
                assert_eq!(x.to_bits(), want, "{tokens} scores, top {top}, item {i}");
            }
            assert!(run(2, top).is_err());
            assert!(run(0, 0).is_err());
            assert!(run(0, tokens + 1).is_err());
        }
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn index_scores_of_many_rows_are_close_to_single_precision() {
        use super::Op;
        let e = Engine::new(0).unwrap();
        let mut seed = 5u32;
        let mut noise = |n: u32| -> Vec<f32> {
            (0..n).map(|_| { seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1); seed as i32 as f32 / 2147483648. }).collect()
        };
        for (rows, heads, count, ratio, start) in [(64, 4, 1000, 1, 990), (83, 2, 777, 1, 694), (70, 3, 500, 2, 940), (129, 1, 65, 1, 0)] {
            let [q, w, keys] = [rows * heads * 128, rows * heads, count * 128].map(|n| e.upload(&noise(n)).unwrap());
            let panels = e.output(count.next_multiple_of(64) as usize * 64).unwrap();
            e.0.run(Op::IndexKeys { keys: &keys.0, count, out: &panels.0 }).unwrap();
            let [a, b] = [None, Some(&*panels.0)].map(|panels| {
                let out = e.output((rows * count) as usize).unwrap();
                e.0.run(Op::IndexScores { q: &q.0, weights: Some(&w.0), keys: &keys.0, panels, count, ratio, out: &out.0, heads, width: 128, at: 0, start, rows }).unwrap();
                e.download(&out).unwrap()
            });
            for (i, (a, b)) in a.iter().zip(&b).enumerate() {
                assert!(a == b || (a - b).abs() < 1e-3, "{rows} rows, {heads} heads, {count} keys, score {i}: {b} for {a}");
            }
        }
    }

    /// The compact path must keep the original assignment of keys to partial
    /// sums, even at the boundary between two tiles of scores.
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn compact_attention_matches_cutoffs_and_keeps_sequences_apart() {
        let e = Engine::new(0).unwrap();
        for pair in ["turbo4", "q8", "f32", "f16", "q5", "q4", "q2", "turbo3", "turbo2", "f16,q8", "turbo4,q4", "f32,turbo3"] {
            check_attention(&e, pair);
        }
    }
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn compact_attention_matches_cutoffs_on_other_cards() {
        for (cores, most) in [(14, 8), (170, 13)] {
            let e = Engine::new(0).unwrap();
            e.0.pretend(cores, most);
            for pair in ["turbo4", "q8", "f32", "f16,q8"] {
                check_attention(&e, pair);
            }
        }
    }

    fn check_attention(e: &Engine, pair: &str) {
        use super::{Attention, AttentionShape, Op, Span};
        let gpu = Cuda::new(e, 0);
        let formats = crate::cpu::kv::pair(pair).unwrap();
        let s = AttentionShape {
            heads: 16, kv_heads: 1, head: 256, index_width: 128, index_heads: 2,
            index_top: 129, index_ratio: 1, window: u32::MAX, formats,
        };
        let n = 34_000;
        let mut seed = 907u32;
        let mut next = || { seed = seed.wrapping_mul(15113393).wrapping_add(91169); seed };
        let mut noise = |len| e.upload(&(0..len).map(|_| next() as i32 as f32 / 2147483648.).collect::<Vec<_>>()).unwrap();
        let (mut a, mut b) = (gpu.cache(&s, n + 512).unwrap(), gpu.cache(&s, 32).unwrap());
        for (cache, rows) in [(&mut a, n), (&mut b, 17)] {
            for out in [&cache.keys, &cache.values] {
                e.0.run(Op::KvStore { x: &noise(rows * s.head).0, from: 0, out, to: 0, rows }).unwrap();
            }
            let len = rows * s.index_width;
            e.store_part(&cache.index, 0, &noise(len), 0, len as usize).unwrap();
            cache.tokens = rows;
            cache.base = rows;
        }
        for (rows, extra) in [(1, 0), (4, 0), (9, 0), (16, 0), (512, 0), (7, 1)] {
            if rows == 512 && !matches!(pair, "turbo4" | "q8") { continue; }
            let mut input = |width| noise((rows + extra) * width);
            let (q, k, v, iq, ik, w) = (input(4096), input(256), input(256), input(256), input(128), input(2));
            let x = || Attention {
                q: q.clone(), k: k.clone(), v: v.clone(),
                index: Some(Index { q: iq.clone(), k: ik.clone(), w: Some(w.clone()), pool: None }),
            };
            let mut run = |held| {
                a.truncate(n).unwrap();
                b.truncate(17).unwrap();
                a.hold(held);
                b.hold(held);
                let mut on = vec![(Span { at: 0, rows }, n, Default::default(), &mut a)];
                if extra > 0 { on.push((Span { at: rows, rows: extra }, 17, Default::default(), &mut b)); }
                let before = e.stats();
                let y = gpu.attend(&s, x(), &mut on).unwrap_or_else(|e| panic!("{pair} {rows}+{extra}, held {held}: {e}"));
                let after = e.stats();
                assert_eq!(before.downloaded, after.downloaded);
                if extra == 0 { assert_eq!(before.uploaded, after.uploaded); }
                e.download(&y).unwrap()
            };
            let want = run(true);
            if rows >= super::PANELS {
                // Half floats may swap keys right at the cut, which only the rows that have them show. Every tile of scores must
                // have mostly rows without.
                let got = run(false);
                let same: Vec<_> = got.chunks(4096).zip(want.chunks(4096)).map(|(a, b)| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-3)).collect();
                let worst = same.chunks(16).map(|s| s.iter().filter(|&&s| s).count()).min().unwrap();
                eprintln!("{pair}: {} of {rows} rows with the same keys, at least {worst} of 16", same.iter().filter(|&&s| s).count());
                assert!(worst >= 12, "{pair} {rows} rows");
                continue;
            }
            for _ in 0..2 {
                for (i, (v, &w)) in run(false).into_iter().zip(&want).enumerate() {
                    if rows > super::ops::ONES {
                        // Half floats on the tensor cores.
                        assert!((v - w).abs() < 1e-3, "{pair} {rows} rows, value {i}: {v} for {w}");
                    } else if extra > 0 && e.0.cores() != 48 {
                        // Sequences together may be divided into other parts than each alone, which add up in another order.
                        assert!((v - w).abs() < 1e-6, "{pair} {rows}+{extra} rows, value {i}: {v} for {w}");
                    } else {
                        assert_eq!(v, w, "{pair} {rows}+{extra} rows, value {i}");
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn transposed_q8_stays_packed() {
        let e = Engine::new(0).unwrap();
        let gpu = Cuda::new(&e, 0);
        let mut data = vec![];
        for i in 0..512 * 6 {
            data.extend(crate::quant::half::from_f32((i % 7 + 1) as f32 / 64.).to_le_bytes());
            data.extend((0..32).map(|j| (i * 3 + j * 5) as u8));
        }
        let raw = || Raw { kind: 8, dims: vec![32, 512 * 6], data: data.clone() };
        let cpu = Cpu.mat(raw()).unwrap();
        let before = e.stats();
        let m = gpu.mat(raw()).unwrap();
        assert_eq!(e.stats().uploaded - before.uploaded, data.len() as u64);
        for n in [1, 2, 1] {
            let x: Vec<_> = (0..512).map(|i| (i % 11 - 5) as f32 * n as f32).collect();
            let want = Cpu.mul_transposed_q8(&cpu, &x).unwrap();
            let input = gpu.row(&x).unwrap();
            let before = e.stats();
            let out = gpu.mul_transposed_q8(&m, &input).unwrap();
            let after = e.stats();
            assert_eq!(after.uploaded, before.uploaded);
            assert_eq!(after.downloaded, before.downloaded);
            assert_eq!(gpu.host(&out).unwrap(), want);
        }
        assert!(gpu.mul_transposed_q8(&m, &gpu.row(&[1., 2.]).unwrap()).is_err());
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn packed_lookup_transfers_only_codes() {
        let e = Engine::new(0).unwrap();
        let gpu = Cuda::new(&e, 0);
        for seed in [7, 81, 7] {
            let mut data = vec![0; 16 * 3 * 18];
            for (i, b) in data.chunks_exact_mut(18).enumerate() {
                b[..2].copy_from_slice(&0x2400u16.to_le_bytes());
                for (j, q) in b[2..].iter_mut().enumerate() {
                    *q = (seed + 11 * i + 37 * j) as u8;
                }
            }
            let raw = Raw { kind: 20, dims: vec![1536, 1], data };
            let expected = raw.floats().unwrap();
            let before = e.stats();
            let got = gpu.packed_row(raw).unwrap();
            let after = e.stats();
            assert_eq!(after.uploaded - before.uploaded, 864);
            assert_eq!(after.downloaded, before.downloaded);
            assert_eq!(e.download(&got).unwrap(), expected);
        }
    }

    /// Experts keep the type that their file has, also one that other matrices are converted from.
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn experts_of_every_type_match_the_cpu() {
        use crate::{cpu::ops::{dot_f32, silu}, quant::blocks::{floats, tests::{ALL, sample}}};
        let e = Engine::new(0).unwrap();
        let x: Vec<_> = (0..256).map(|i| (i % 19) as f32 / 40. - 0.2).collect();
        let (input, mut seed) = (e.upload(&x).unwrap(), 5u32);
        for kind in ALL.into_iter().filter(|&k| k != 144) {
            let mut next = || {
                seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1);
                (seed >> 24) as u8
            };
            let data = sample(kind, 3 * 256, &mut next);
            let (size, weights) = (data.len() / 3, floats(kind, &data).unwrap());
            let product = |i: usize, x: &[f32]| weights[i * 65536..][..65536].chunks_exact(256).map(|row| dot_f32(row, x)).collect::<Vec<_>>();
            let mid: Vec<_> = product(0, &x).into_iter().zip(product(1, &x)).map(|(g, u)| silu(g) * u).collect();
            let want = product(2, &mid);
            let block = e.block(data.len()).unwrap();
            e.fill(&block, 0, &data).unwrap();
            let jobs = [(super::Unit { block, at: [0, size, 2 * size] }, vec![0])];
            let got = e.download(&e.units(&jobs, (Some(kind), kind, kind), 1e30, 256, 256, &input).unwrap()).unwrap();
            let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                // Some round the input of each product to eight bits.
                assert!((a - b).abs() < 0.03 * top, "type {kind}, value {i}: {a} and {b}, at most {top}");
            }
        }
    }
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn clamped_expert_planes_match_cpu() {
        use crate::{cpu::ops::{dot_f32, silu}, quant::blocks::floats};
        // The DP4A path rounds activations independently per group of 32.
        // Keep the reference products in float after applying that rounding.
        fn rounded(x: &[f32]) -> Vec<f32> {
            x.chunks_exact(32).flat_map(|group| {
                let max = group.iter().fold(0f32, |m, v| m.max(v.abs()));
                let scale = if max == 0. { 0. } else { 127. / max };
                group.iter().map(move |v| ((v * scale + 128.5).floor() - 128.) * (max / 127.))
            }).collect()
        }
        let e = Engine::new(0).unwrap();
        let x: Vec<_> = (0..256).map(|i| (i % 19) as f32 - 9.).collect();
        let input = e.upload(&x).unwrap();
        let mut seed = 120001u32;
        for kinds in [[10, 11, 10], [11, 10, 11], [23, 23, 23], [23, 11, 10], [10, 23, 11]] {
            let mut data = Vec::new();
            let mut at = [0; 3];
            let mut weights = Vec::new();
            for (i, kind) in kinds.into_iter().enumerate() {
                let bytes = crate::quant::blocks::bytes(kind, &[256]).unwrap() as usize;
                at[i] = data.len();
                for _ in 0..256 {
                    let start = data.len();
                    data.extend((0..bytes).map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        (seed >> 24) as u8
                    }));
                    let scales: &[usize] = match kind { 10 => &[80, 82], 11 => &[108], _ => &[0] };
                    for &offset in scales {
                        let scale = if kind == 23 { 0.0001 } else { 0.003 };
                        data[start + offset..][..2].copy_from_slice(&crate::quant::half::from_f32(scale).to_le_bytes());
                    }
                }
                weights.push(floats(kind, &data[at[i]..]).unwrap());
            }
            let product = |i: usize, x: &[f32]| weights[i].chunks_exact(256).map(|row| dot_f32(row, x)).collect::<Vec<_>>();
            let rounded_x = rounded(&x);
            let mid: Vec<_> = product(0, &rounded_x).into_iter().zip(product(1, &rounded_x))
                .map(|(g, u)| silu(g.min(1.)) * u.clamp(-1., 1.)).collect();
            let want = product(2, &rounded(&mid));
            let block = e.block(data.len()).unwrap();
            e.fill(&block, 0, &data).unwrap();
            let jobs = [(super::Unit { block, at }, vec![0])];
            for _ in 0..2 {
                let out = e.units(&jobs, (Some(kinds[0]), kinds[1], kinds[2]), 1., 256, 256, &input).unwrap();
                let got = e.download(&out).unwrap();
                assert_eq!(got.len(), want.len());
                for (a, b) in got.iter().zip(&want) {
                    assert!((a-b).abs() < 0.0001, "{kinds:?} {a} versus {b}");
                }
            }
        }
    }

    use crate::{cpu::compute::Cpu, engine::compute::{Compute, Index, Raw}, gpu::{Engine, Vector, compute::Cuda}};

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn both_recurrences_match_the_cpu() {
        use crate::engine::{compute::{DeltaWeights, OutputGate, TAPS}, rows::{DeltaShape, Span}};
        let gpu = Cuda::new(&Engine::new(0).unwrap(), 0);
        let mut seed = 11u32;
        let mut row = |n: usize| -> Vec<f32> {
            let mut next = || {
                seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1);
                (seed >> 16) as f32 / 32768.0 - 1.0
            };
            (0..n).map(|_| next()).collect()
        };
        // Keys of 128 values have a kernel of their own.
        let kinds = [(128, 128, 1, OutputGate::Sigmoid), (128, 64, 2, OutputGate::Silu), (128, 64, 3, OutputGate::Silu), (128, 32, 4, OutputGate::Silu), (64, 64, 2, OutputGate::Sigmoid)];
        // A few rows have one too.
        for ((keys, values, steps, gate), n) in kinds.into_iter().flat_map(|k| [(k, 23), (k, 1), (k, 5), (k, 64), (k, 300)]) {
            let shape = DeltaShape { heads: 8, keys, values, steps };
            let key_heads = 4;
            let (key, value) = ((key_heads * keys) as usize, (8 * values) as usize);
            let s = steps as usize;
            let mut decay = row(16);
            decay[..8].iter_mut().for_each(|d| *d = d.abs());
            let (taps, norm) = (row((key + s * (key + value)) * TAPS), row(value));
            let weights = || DeltaWeights { shape, key_heads, taps: taps.clone(), decay: decay.clone(), norm: norm.clone(), eps: 1e-6, gate };
            let x = [key, s * key, s * value, value, 8 * (1 + s)].map(|width| row(n * width));
            let (a, b) = (Cpu.delta(weights()).unwrap(), gpu.delta(weights()).unwrap());
            let (mut c, mut d) = (Cpu.memory(&a).unwrap(), gpu.memory(&b).unwrap());
            // Twice, so that the second pass starts from the state of the first.
            for _ in 0..2 {
                let span = Span { at: 0, rows: n as u32 };
                let want = Cpu.delta_product(&a, x.clone().map(|x| Cpu.row(&x).unwrap()), n as u32, &mut [(span, &mut c)]).unwrap();
                let got = gpu.delta_product(&b, x.clone().map(|x| gpu.row(&x).unwrap()), n as u32, &mut [(span, &mut d)]).unwrap();
                let (want, got) = (Cpu.host(&want).unwrap(), gpu.host(&got).unwrap());
                let off = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                assert!(off < 1e-3, "keys {keys}, values {values}, {steps} steps: {off}");
            }
        }
    }
    /// What a layer does to its streams for a few rows takes one launch where the CPU takes several steps.
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn fused_steps_match_the_cpu() {
        use crate::engine::compute::Activation;
        let gpu = Cuda::new(&Engine::new(0).unwrap(), 0);
        let mut seed = 5u32;
        let mut row = |n: usize| -> Vec<f32> {
            let mut next = || {
                seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1);
                (seed >> 16) as f32 / 32768.0 - 1.0
            };
            (0..n).map(|_| next()).collect()
        };
        let close = |what: &str, a: &Vec<f32>, b: &Vector, limit: f32| {
            let b = gpu.host(b).unwrap();
            let off = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(a.len() == b.len() && off < limit, "{what}: off by {off}");
        };
        let (n, width) = (4usize, 512usize);
        // Up to `ONES` rows in one launch, more in several.
        for rows in [1usize, 3, 8, 9] {
            let (x, gain) = (row(rows * n * width), row(n * width));
            let (mut a, mut b) = (Cpu.from_rows(&x, n, width).unwrap(), gpu.from_rows(&gpu.row(&x).unwrap(), n, width).unwrap());
            let g = gpu.row(&gain).unwrap();
            // The second write finds the first one still open.
            for _ in 0..2 {
                let (s, u, how) = (row(rows * n), row(rows * width), Activation::sigmoid(0.25, 2.0));
                Cpu.write_each(&mut a, &s, how, &u).unwrap();
                gpu.write_each(&mut b, &gpu.row(&s).unwrap(), how, &gpu.row(&u).unwrap()).unwrap();
            }
            let (na, nb) = (Cpu.norm_streams(&a, &gain, 1e-6).unwrap(), gpu.norm_streams(&b, &g, 1e-6).unwrap());
            close("norm", &na, &nb, 1e-5);
            close("streams", &Cpu.stream_rows(&a, width).unwrap(), &gpu.stream_rows(&b, width).unwrap(), 1e-5);

            let gates = row(n * width * 256);
            let up = || Raw::of_floats(&gates, vec![256, (n * width) as u64]).smaller().unwrap();
            let low = row(rows * 256);
            let how = Activation::silu(0.25);
            let weights = crate::quant::blocks::floats(8, &up().data).unwrap();
            let plain = Cpu.mat(Raw::of_floats(&weights, vec![256, (n * width) as u64])).unwrap();
            let want = Cpu.gated_read(&na, &low, how, &plain, n, width).unwrap();
            let read = gpu.gated_read(&nb, &gpu.row(&low).unwrap(), how, &gpu.mat(up()).unwrap(), n, width).unwrap();
            close("gated read", &want, &read, 2e-3);

            // Matrices of several types and heights at once, on an input that was rounded on the way.
            let sizes = [(37usize, true), (4, true), (700, true), (1, false)];
            let raws: Vec<Raw> = sizes.iter().map(|&(h, small)| {
                let raw = Raw::of_floats(&row(h * width), vec![width as u64, h as u64]);
                if small { raw.smaller().unwrap() } else { raw }
            }).collect();
            let host = gpu.host(&read).unwrap();
            let ms: Vec<_> = raws.iter().map(|r| gpu.mat(Raw { kind: r.kind, dims: r.dims.clone(), data: r.data.clone() }).unwrap()).collect();
            let got = gpu.mul_each([&ms[0], &ms[1], &ms[2], &ms[3]], &read).unwrap();
            for (raw, got) in raws.iter().zip(&got) {
                let plain = Cpu.mat(Raw::of_floats(&raw.floats().unwrap(), raw.dims.clone())).unwrap();
                // As in `every_type_matches_the_cpu`, for weights of up to one.
                let longest = host.chunks(width).map(|x| x.iter().map(|x| x * x).sum::<f32>().sqrt()).fold(0.0, f32::max);
                close("one of several products", &Cpu.mul(&plain, &host).unwrap(), got, 5.0 * 1.7 / 440.0 * longest);
            }

            let (base, x, gate) = (row(rows * width), row(rows * width), row(rows));
            let of = |x: &Vec<f32>| gpu.row(x).unwrap();
            close("gated sum", &Cpu.add_gated(&base, &x, &gate, rows).unwrap(), &gpu.add_gated(&of(&base), &of(&x), &of(&gate), rows).unwrap(), 1e-5);
        }
    }
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn every_type_matches_the_cpu() {
        let gpu = Cuda::new(&Engine::new(0).unwrap(), 0);
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1);
            seed >> 24
        };
        // Sizes around those of a warp, and one that is no multiple of a block.
        use crate::quant::blocks;
        for (kind, cols, rows) in blocks::tests::ALL.into_iter().filter(|&k| !matches!(k, 46 | 144)).flat_map(|k| [(k, 512, 37), (k, 256, 1), (k, 256, 1030)]).chain([(0, 65, 3), (8, 96, 40), (8, 320, 1030), (2, 96, 40), (3, 320, 70), (7, 320, 1030), (42, 192, 40), (131, 320, 70), (132, 320, 1030), (132, 96, 9), (130, 160, 9), (18, 12288, 66)]) {
            let size = crate::quant::blocks::bytes(kind, &[cols as u64, 1]).unwrap() as usize;
            // Whole blocks of 256, of which the rows take what they need.
            let mut data = blocks::tests::sample(kind, usize::div_ceil(rows * cols, 256), &mut || next() as u8);
            data.truncate(rows * size);
            let dims = vec![cols as u64, rows as u64];
            // As plain numbers, since the CPU rounds the input for packed ones.
            let weights = crate::quant::blocks::floats(kind, &data).unwrap();
            let w = gpu.mat(Raw { kind, dims: dims.clone(), data }).unwrap();
            let plain = Cpu.mat(Raw::of_floats(&weights, dims)).unwrap();
            // Many rows of a tall matrix go by way of panels, with four warps for a tile unless there are many tiles.
            let few = [1, 2, 3, 8, 16, 17, 64, 65, 130];
            for n in if rows >= 1024 { vec![33, 257, 1536] } else { few.to_vec() } {
                let x: Vec<f32> = (0..n * cols).map(|_| next() as f32 / 128.0 - 1.0).collect();
                let want = Cpu.mul(&plain, &x).unwrap();
                let got = gpu.host(&gpu.mul(&w, &gpu.row(&x).unwrap()).unwrap()).unwrap();
                // Half floats have eleven bits, which the steps of type 19 are rounded to as well, and the inputs of a few rows for packed weights eight. The error grows with the lengths of the two vectors, not with their product.
                let length = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>().sqrt();
                // A value rounded to seven bits and a sign is off by a 440th of the largest of 32, which is 1.7 times the typical
                // one, and the errors of `cols` values add up like their root. Five times that never happens.
                // FP4 goes by way of bytes for many rows too, where the matrix is tall.
                let bytes = n <= 8 && !matches!(kind, 0 | 1 | 30 | 43 | 131..=133) || n > 32 && rows >= 1024 && matches!(kind, 39 | 40 | 133);
                // Among the millions of values of many rows, a few are.
                let times = if n <= 8 { 5.0 } else { 6.5 };
                let limit = if bytes { times * 1.7 / 440.0 / (cols as f32).sqrt() } else if kind == 19 { 3e-4 } else { 1.5e-4 };
                for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                    let (t, r) = (i / rows, i % rows);
                    let size = length(&x[t * cols..][..cols]) * length(&weights[r * cols..][..cols]);
                    assert!((a - b).abs() < limit * size, "type {kind}, {cols}x{rows}, {n} rows, value {r} of row {t}: {a} and {b}, size {size}");
                }
            }
        }
    }

    /// FP4 and FP8 with bytes on both sides, against products of the same numbers as floats: as far off as the rounding of the
    /// input makes them, and no further. On cards without FP8, half floats stand in for its products.
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn small_floats_match_the_cpu() {
        use crate::quant::blocks::{FP4, FP8, bytes, floats, tests::sample};
        let e = Engine::new(0).unwrap();
        e.0.pretend_fp8();
        let gpu = Cuda::new(&e, 0);
        let mut seed = 11u32;
        let mut next = || {
            seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1);
            seed >> 24
        };
        for (kind, cols, height) in [(39u32, 512usize, 1030usize), (FP4, 512, 1030), (FP8, 512, 1030), (39, 256, 1024), (FP4, 64, 1024), (FP4, 2048, 1601), (FP8, 1088, 1601)] {
            let size = bytes(kind, &[cols as u64, 1]).unwrap() as usize;
            let mut data = sample(kind, (height * cols).div_ceil(256), &mut || next() as u8);
            data.truncate(height * size);
            if kind == FP8 {
                // No code for something that is no number.
                data.chunks_exact_mut(36).for_each(|b| b[4..].iter_mut().for_each(|c| *c = *c & 0x80 | *c % 0x7f));
            }
            let (weights, dims) = (floats(kind, &data).unwrap(), vec![cols as u64, height as u64]);
            let (w, plain) = (gpu.mat(Raw { kind, dims: dims.clone(), data }).unwrap(), Cpu.mat(Raw::of_floats(&weights, dims)).unwrap());
            for rows in [33usize, 130, 700] {
                // Some rows are much larger than others, and some parts of them are zero.
                let x: Vec<f32> = (0..rows * cols).map(|i| if i / 32 % 7 == 3 { 0. } else { (next() as f32 / 128. - 1.) * [1., 300., 1e-3][i / cols % 3] }).collect();
                let want = Cpu.mul(&plain, &x).unwrap();
                let input = gpu.row(&x).unwrap();
                // Again with what is kept of the input.
                let (got, again) = (gpu.host(&gpu.mul(&w, &input).unwrap()).unwrap(), gpu.host(&gpu.mul(&w, &input).unwrap()).unwrap());
                assert!(got == again);
                let length = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>().sqrt();
                let (tall, wide): (Vec<_>, Vec<_>) = (x.chunks_exact(cols).map(length).collect(), weights.chunks_exact(cols).map(length).collect());
                let (mut most, mut all) = (0f32, 0f64);
                for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                    let off = (a - b).abs() / (tall[i / height] * wide[i % height]) * (cols as f32).sqrt();
                    most = most.max(off);
                    all += f64::from(off * off);
                }
                let typical = (all / want.len() as f64).sqrt();
                eprintln!("type {kind}, {cols}x{height}, {rows} rows: off by {typical:.5}, at most {most:.5}, of a typical product");
                // E4M3 has steps of an eighth, so values are off by a 40th, and bytes by a 440th of the largest of 32.
                let limit = if kind == FP8 { 0.035 } else { 0.005 };
                assert!(typical < limit && f64::from(most) < 8. * limit, "type {kind}, {cols}x{height}, {rows} rows");
            }
        }
    }
    /// New rows read a long text, so each head is split over warps.
    /// Keys of several tokens, latents, and more tokens than one matrix product takes, for one row up to many.
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn long_histories_match_the_cpu() {
        long_histories(&Engine::new(0).unwrap());
    }
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn long_histories_match_the_cpu_on_other_cards() {
        for (cores, most) in [(14, 8), (170, 13)] {
            let e = Engine::new(0).unwrap();
            e.0.pretend(cores, most);
            long_histories(&e);
        }
    }
    fn long_histories(e: &Engine) {
        use crate::engine::{
            compute::{Attention, AttentionShape, Pool, Rope, State},
            latent::{GatedPool, LatentIndex, LatentKeys, LatentShape, Latents},
            rows::Span,
            shelf::{Bytes, Kept, bytes},
        };
        let gpu = Cuda::new(e, 0);
        let mut seed = 5u32;
        let mut noise = |n: usize| -> Vec<f32> {
            (0..n).map(|_| { seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1); (seed >> 8) as f32 / 8388608.0 - 1.0 }).collect()
        };
        let own = |v: &Vec<f32>| gpu.row(v).unwrap();
        let close = |got: &[f32], want: &[f32], rows: usize, limit: f32, swaps: bool, what: &str| {
            let width = want.len() / rows;
            let off: Vec<f32> = got.chunks(width).zip(want.chunks(width)).map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)).collect();
            // Half floats may swap keys right at the cut.
            let same = off.iter().filter(|&&o| o < limit).count();
            eprintln!("{what}: {same} of {rows} rows, off by {:?}", off.iter().copied().fold(0.0, f32::max));
            assert!(got.iter().all(|v| v.is_finite()) && same >= if swaps { rows * 3 / 4 } else { rows }, "{what}");
        };
        let rope = |dims| Rope { dims, pairs: dims / 2, base: 1e4, sides: (0, 0) };
        let format = crate::cpu::kv::pair("f32").unwrap();
        // Tokens before the pass do not fill the last group, and rows of a pass complete some.
        for (ratio, n, window) in [(4, 6002u32, u32::MAX), (3, 6001, u32::MAX), (0, 33_000, u32::MAX), (0, 70_000, 33_500)] {
            let index = ratio > 0;
            let s = AttentionShape {
                heads: 8, kv_heads: 2, head: 64, index_heads: 2 * u32::from(index), index_width: 128 * u32::from(index),
                index_top: if index { 100 } else { u32::MAX }, index_ratio: ratio.max(1), window, formats: format,
            };
            let base = if index { n / ratio * ratio } else { n };
            let kept = Kept {
                numbers: vec![n, base, 0],
                parts: vec![
                    bytes(&noise((n * 128) as usize)), bytes(&noise((n * 128) as usize)),
                    if index { bytes(&noise((n / ratio * 128) as usize)) } else { Bytes::Ram(vec![]) },
                    if index { bytes(&noise(((n - base) * 128) as usize)) } else { Bytes::Ram(vec![]) },
                ],
            };
            let gain = vec![1.0; 128];
            let (near, far) = (Pool { gain: gain.clone(), eps: 1e-5, rope: rope(128) }, Pool { gain: own(&gain), eps: 1e-5, rope: rope(128) });
            for spans in [&[1u32][..], &[5], &[2, 3], &[20], &[150]] {
                let rows: u32 = spans.iter().sum();
                let r = rows as usize;
                let x = [noise(r * 512), noise(r * 128), noise(r * 128), noise(r * 256), noise(r * 128), noise(r * 2)];
                let mut a: Vec<_> = spans.iter().map(|_| Cpu.cache(&s, n + rows).unwrap()).collect();
                let mut b: Vec<_> = spans.iter().map(|_| gpu.cache(&s, n + rows).unwrap()).collect();
                a.iter_mut().for_each(|c| Cpu.load(State::Attention(c), &kept, n).unwrap());
                b.iter_mut().for_each(|c| gpu.load(State::Attention(c), &kept, n).unwrap());
                let at = |i: usize| Span { at: spans[..i].iter().sum(), rows: spans[i] };
                let [q, k, v, iq, ik, w] = x.clone();
                let mut on: Vec<_> = a.iter_mut().enumerate().map(|(i, c)| (at(i), n, Default::default(), c)).collect();
                let want = Cpu.attend(&s, Attention { q, k, v, index: index.then_some(Index { q: iq, k: ik, w: Some(w), pool: Some(&near) }) }, &mut on).unwrap();
                let [q, k, v, iq, ik, w] = x.each_ref().map(own);
                let mut on: Vec<_> = b.iter_mut().enumerate().map(|(i, c)| (at(i), n, Default::default(), c)).collect();
                let got = gpu.attend(&s, Attention { q, k, v, index: index.then_some(Index { q: iq, k: ik, w: Some(w), pool: Some(&far) }) }, &mut on).unwrap();
                close(&gpu.host(&got).unwrap(), &want, r, 1e-3, index && rows >= super::PANELS, &format!("groups of {ratio}, window {window}, rows {spans:?}"));
            }
        }
        for (heads, format) in [(8, "f32"), (24, "f16"), (32, "q8")] {
            let format = crate::cpu::kv::pair(format).unwrap().0;
            let n = 6002u32;
            let s = LatentShape {
                heads, head: 256, latent: 512, turned: 64, value: 256, window: u32::MAX,
                index: Some(LatentIndex { heads: 6, width: 128, still: 64, top: 90, ratio: 4 }), format,
            };
            let base = n / 4 * 4;
            let latents = |c: &mut crate::cpu::latent::Cache, rows: &[f32], keys: &[f32], parts: [&[f32]; 2]| {
                // In the format of the cache, as `save` has them.
                let mut kept = Cpu.save(State::Latent(c)).unwrap();
                let mut all = crate::cpu::kv::Rows::new(format, 64).unwrap();
                all.push(rows);
                kept.numbers = vec![n, base, 0];
                kept.parts = vec![all.save(), bytes(keys), bytes(parts[0]), bytes(parts[1])];
                kept
            };
            let left = ((n - base) * 128) as usize;
            let mut a = Cpu.latents(&s, n + 200).unwrap();
            let kept = latents(&mut a, &noise((n * 576) as usize), &noise((n / 4 * 128) as usize), [&noise(left), &noise(left)]);
            let (bias, gain, sinks) = (noise(512), vec![1.0; 128], noise(heads as usize));
            let near = GatedPool { bias: bias.clone(), gain: gain.clone(), eps: 1e-5, rope: rope(64) };
            let far = GatedPool { bias: own(&bias), gain: own(&gain), eps: 1e-5, rope: rope(64) };
            let mut b = gpu.latents(&s, n + 200).unwrap();
            for rows in [1u32, 5, 20, 150] {
                Cpu.load(State::Latent(&mut a), &kept, n).unwrap();
                gpu.load(State::Latent(&mut b), &kept, n).unwrap();
                let (r, h) = (rows as usize, heads as usize);
                let x = [noise(r * 576), noise(r * h * 512), noise(r * h * 256), noise(r * 6 * 128), noise(r * 6), noise(r * 128), noise(r * 128)];
                let at: Vec<_> = (n..n + rows).map(|t| [t; 3]).collect();
                let span = Span { at: 0, rows };
                let [y, q, m, iq, weights, values, gates] = x.clone();
                let want = Cpu.attend_latents(&s, Latents { rows: y, q, near: m, sinks: &sinks, rope: rope(64), index: Some(LatentKeys { q: iq, weights, values, gates, pool: &near }) }, &at, &mut [(span, Default::default(), &mut a)]).unwrap();
                let [y, q, m, iq, weights, values, gates] = x.each_ref().map(own);
                let got = gpu.attend_latents(&s, Latents { rows: y, q, near: m, sinks: &own(&sinks), rope: rope(64), index: Some(LatentKeys { q: iq, weights, values, gates, pool: &far }) }, &at, &mut [(span, Default::default(), &mut b)]).unwrap();
                close(&gpu.host(&got).unwrap(), &want, r, 2e-3, rows >= super::PANELS, &format!("latents, {heads} heads, {format:?}, {rows} rows"));
            }
        }
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn shared_attention_matches_the_cpu() {
        use crate::engine::{compute::{Attention, AttentionShape}, rows::Span};
        let gpu = Cuda::new(&Engine::new(0).unwrap(), 0);
        let mut seed = 5u32;
        let mut noise = |n: usize| -> Vec<f32> {
            (0..n).map(|_| { seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1); (seed >> 8) as f32 / 8388608.0 - 1.0 }).collect()
        };
        // Many rows are matrix products, whose inputs are half floats.
        // Index keys of 128 values have a kernel of their own.
        for (top, kv_heads, wide, limit, head, formats) in [(40, 2, 32, 1e-3), (40, 2, 128, 1e-3), (4000, 2, 32, 1e-3), (40, 1, 32, 1e-3), (40, 1, 128, 1e-3), (4000, 1, 32, 1e-3)].into_iter().flat_map(|c| [(c, 64, "f32"), (c, 64, "f16"), (c, 128, "q8"), (c, 128, "f16"), (c, 256, "f32"), (c, 256, "f16")]).map(|((a, b, c, d), head, f)| (a, b, c, d, head, f)) {
            let formats = crate::cpu::kv::pair(formats).unwrap();
            // With 16 heads, eight or more of them share a key head.
            let count = if wide == 128 { 16 } else { 4 };
            let s = AttentionShape {
                heads: count, kv_heads, head, index_heads: 2, index_width: wide, index_top: top, index_ratio: 1, window: u32::MAX, formats,
            };
            let (mut a, mut b) = (Cpu.cache(&s, 400).unwrap(), gpu.cache(&s, 400).unwrap());
            let mut start = 0;
            // The last ones read about 300 tokens each.
            for rows in [300, 1, 3, 40, 1] {
                let n = rows as usize;
                let (heads, kv) = ((count * head) as usize, (head * kv_heads) as usize);
                let x = [noise(n * heads), noise(n * kv), noise(n * kv), noise(n * 2 * wide as usize), noise(n * wide as usize), noise(n * 2)];
                let of = |x: &[Vec<f32>; 6]| x.clone();
                let [q, k, v, index_q, index_k, w] = of(&x);
                let span = Span { at: 0, rows };
                let want = Cpu.attend(&s, Attention { q, k, v, index: Some(Index { q: index_q, k: index_k, w: Some(w), pool: None }) }, &mut [(span, start, Default::default(), &mut a)]).unwrap();
                let [q, k, v, index_q, index_k, w] = of(&x).map(|x| gpu.row(&x).unwrap());
                let got = gpu.attend(&s, Attention { q, k, v, index: Some(Index { q: index_q, k: index_k, w: Some(w), pool: None }) }, &mut [(span, start, Default::default(), &mut b)]).unwrap();
                let got = gpu.host(&got).unwrap();
                let off = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                assert!(off < limit, "top {top}, {kv_heads} key heads, index keys of {wide}, start {start}: off by {off}");
                start += rows;
            }
        }
    }
    /// Sequences that share a launch give what each gives alone, on their first pass and on later ones.
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn sequences_together_match_each_alone() {
        sequences_together(&Engine::new(0).unwrap());
    }
    /// The same with work divided as on smaller and larger cards, whose cores may take fewer warps of a kernel.
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn sequences_together_match_each_alone_on_other_cards() {
        for (cores, most) in [(14, 8), (170, 13)] {
            let e = Engine::new(0).unwrap();
            e.0.pretend(cores, most);
            sequences_together(&e);
        }
    }
    fn sequences_together(e: &Engine) {
        use crate::engine::{compute::{Attention, AttentionShape, DeltaWeights, OutputGate, TAPS}, rows::{DeltaShape, Places, Span}};
        let gpu = Cuda::new(e, 0);
        let mut seed = 9u32;
        let mut noise = |n: usize| -> Vec<f32> {
            (0..n).map(|_| { seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1); (seed >> 8) as f32 / 8388608.0 - 1.0 }).collect()
        };
        let off = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len());
            a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
        };
        // Rows of each sequence in a pass: one each, uneven, and more than one launch takes.
        let passes: [&[u32]; 4] = [&[1, 1, 1], &[1, 4, 2], &[1; 8], &[6, 1, 5]];
        // Tokens that the sequences have before: some with sparse attention, some without.
        let before = [3u32, 700, 90, 41, 1, 300, 39, 1100];
        for (kv_heads, head, formats) in [(2, 64, "f32"), (1, 128, "q8"), (4, 128, "q8"), (1, 256, "f32"), (2, 32, "q8"), (1, 128, "f16"), (2, 256, "f16")] {
            let s = AttentionShape { heads: 16, kv_heads, head, index_heads: 2, index_width: 32, index_top: 40, index_ratio: 1, window: u32::MAX, formats: crate::cpu::kv::pair(formats).unwrap() };
            for rows in passes {
                let mut pass = |n: usize| {
                    let (h, kv) = ((16 * head) as usize, (head * kv_heads) as usize);
                    [noise(n * h), noise(n * kv), noise(n * kv), noise(n * 64), noise(n * 32), noise(n * 2)]
                };
                let run = |x: &[Vec<f32>; 6], on: &mut [(Span, u32, Places, &mut super::RowCache)]| {
                    let [q, k, v, index_q, index_k, w] = x.clone().map(|x| gpu.row(&x).unwrap());
                    gpu.host(&gpu.attend(&s, Attention { q, k, v, index: Some(Index { q: index_q, k: index_k, w: Some(w), pool: None }) }, on).unwrap()).unwrap()
                };
                let (mut one, mut all) = (vec![], vec![]);
                for &n in &before[..rows.len()] {
                    let x = pass(n as usize);
                    for to in [&mut one, &mut all] {
                        let mut c = gpu.cache(&s, 1200).unwrap();
                        run(&x, &mut [(Span { at: 0, rows: n }, 0, Places::default(), &mut c)]);
                        to.push(c);
                    }
                }
                for turn in 0..2 {
                    let total: u32 = rows.iter().sum();
                    let x = pass(total as usize);
                    let (mut at, mut want) = (0, vec![]);
                    for (i, &n) in rows.iter().enumerate() {
                        let part = std::array::from_fn(|j| {
                            let w = x[j].len() / total as usize;
                            x[j][at as usize * w..(at + n) as usize * w].to_vec()
                        });
                        want.extend(run(&part, &mut [(Span { at: 0, rows: n }, before[i] + turn * n, Places::default(), &mut one[i])]));
                        at += n;
                    }
                    let mut at = 0;
                    let mut on: Vec<_> = all.iter_mut().zip(rows).enumerate().map(|(i, (c, &n))| {
                        at += n;
                        (Span { at: at - n, rows: n }, before[i] + turn * n, Places::default(), c)
                    }).collect();
                    let off = off(&want, &run(&x, &mut on));
                    assert!(off < 1e-4, "attention, {kv_heads} key heads of {head}, {formats}, rows {rows:?}, pass {turn}: off by {off}");
                }
            }
        }
        for (values, gate) in [(128u32, OutputGate::Sigmoid), (64, OutputGate::Silu)] {
            let (shape, value) = (DeltaShape { heads: 8, keys: 128, values, steps: 2 }, 8 * values as usize);
            let mut decay = noise(16);
            decay[..8].iter_mut().for_each(|d| *d = d.abs());
            let a = gpu.delta(DeltaWeights { shape, key_heads: 4, taps: noise((512 + 2 * (512 + value)) * TAPS), decay, norm: noise(value), eps: 1e-6, gate }).unwrap();
            let widths = [512, 1024, 2 * value, value, 24];
            for rows in passes {
                let mut one: Vec<_> = rows.iter().map(|_| gpu.memory(&a).unwrap()).collect();
                let mut all: Vec<_> = rows.iter().map(|_| gpu.memory(&a).unwrap()).collect();
                let total: u32 = rows.iter().sum();
                for turn in 0..3 {
                    let x = widths.map(|w| noise(total as usize * w));
                    let (mut at, mut want) = (0usize, vec![]);
                    for (m, &n) in one.iter_mut().zip(rows) {
                        let part = std::array::from_fn(|j| gpu.row(&x[j][at * widths[j]..(at + n as usize) * widths[j]]).unwrap());
                        want.extend(gpu.host(&gpu.delta_product(&a, part, n, &mut [(Span { at: 0, rows: n }, m)]).unwrap()).unwrap());
                        at += n as usize;
                    }
                    let mut at = 0;
                    let mut on: Vec<_> = all.iter_mut().zip(rows).map(|(m, &n)| {
                        at += n;
                        (Span { at: at - n, rows: n }, m)
                    }).collect();
                    let got = gpu.host(&gpu.delta_product(&a, x.map(|x| gpu.row(&x).unwrap()), total, &mut on).unwrap()).unwrap();
                    let off = off(&want, &got);
                    assert!(off < 1e-5, "recurrence with values of {values}, rows {rows:?}, pass {turn}: off by {off}");
                }
            }
        }
    }
    /// The weights are read once for several rows. Each row still gets exactly what it gets alone.
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn products_of_several_rows_match_single_ones() {
        let gpu = Cuda::new(&Engine::new(0).unwrap(), 0);
        let mut seed = 3u32;
        let mut noise = |n: usize| -> Vec<f32> {
            (0..n).map(|_| { seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1); (seed >> 8) as f32 / 8388608.0 - 1.0 }).collect()
        };
        for (cols, height) in [(512usize, 700usize), (2048, 1500), (1024, 37)] {
            let raw = Raw::of_floats(&noise(cols * height), vec![cols as u64, height as u64]).smaller().unwrap();
            let m = gpu.mat(raw).unwrap();
            for rows in 1..=9 {
                let x = noise(rows * cols);
                let alone: Vec<f32> = x.chunks(cols).flat_map(|x| gpu.host(&gpu.mul(&m, &gpu.row(x).unwrap()).unwrap()).unwrap()).collect();
                let all = gpu.host(&gpu.mul(&m, &gpu.row(&x).unwrap()).unwrap()).unwrap();
                let off = alone.iter().zip(&all).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                // More rows than `ONES` take another kernel.
                assert!(if rows <= 8 { off == 0.0 } else { off < 1.0 }, "{cols} by {height}, {rows} rows: off by {off}");
            }
            // Packed weights go by four rows of the matrix for one row of input, and one by one for several.
            for kind in [12, 13, 21, 23].into_iter().filter(|_| cols % 256 == 0) {
                let dims = vec![cols as u64, height as u64];
                let size = crate::quant::blocks::bytes(kind, &dims).unwrap() as usize;
                let m = gpu.mat(Raw { kind, dims, data: (0..size).map(|i| (i * 7 % 61) as u8).collect() }).unwrap();
                for rows in [3, 5] {
                    let x = noise(rows * cols);
                    let alone: Vec<f32> = x.chunks(cols).flat_map(|x| gpu.host(&gpu.mul(&m, &gpu.row(x).unwrap()).unwrap()).unwrap()).collect();
                    assert!(alone == gpu.host(&gpu.mul(&m, &gpu.row(&x).unwrap()).unwrap()).unwrap(), "type {kind}, {cols} by {height}, {rows} rows");
                }
            }
            // Weights of 16 bits have a kernel for two rows and more. From there it makes no difference how many there are.
            let bits = noise(cols * height).iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
            let m = gpu.mat(Raw { kind: 30, dims: vec![cols as u64, height as u64], data: bits }).unwrap();
            let x = noise(8 * cols);
            let all = gpu.host(&gpu.mul(&m, &gpu.row(&x).unwrap()).unwrap()).unwrap();
            for rows in 2..8 {
                let some = gpu.host(&gpu.mul(&m, &gpu.row(&x[..rows * cols]).unwrap()).unwrap()).unwrap();
                assert!(some == all[..rows * height], "{cols} by {height}, {rows} rows and 8");
            }
            // One row alone is multiplied in 32 bits, and that is as good as the same.
            let one = gpu.host(&gpu.mul(&m, &gpu.row(&x[..cols]).unwrap()).unwrap()).unwrap();
            let off = one.iter().zip(&all).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(off < 1e-4, "{cols} by {height}: off by {off}");
        }
    }
}
