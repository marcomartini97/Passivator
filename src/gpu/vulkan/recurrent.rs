//! State of a fixed size: the past inputs of a short convolution and the memory of a gated delta rule, as in `cpu::recurrent`.
use super::{Engine, Vector, compute::small, kernels::Shader, spirv::LANES};
use crate::engine::{
    compute::{Activation, DeltaWeights, OutputGate, TAPS, bad},
    rows::{DeltaShape, Span},
    shelf::{self, Kept},
};
use std::io::Result;

pub struct Taps {
    /// By tap and channel, the oldest tap first.
    factors: Vector,
    count: usize,
    apart: usize,
    silu: bool,
}
impl Taps {
    /// `w` has the taps of a channel next to each other.
    pub fn new(e: &Engine, w: &[f32], count: usize, apart: usize, silu: bool) -> Result<Self> {
        if count == 0 || w.is_empty() || !w.len().is_multiple_of(count) {
            return Err(bad("invalid taps"));
        }
        let channels = w.len() / count;
        let factors: Vec<f32> = (0..w.len()).map(|i| w[i % channels * count + i / channels]).collect();
        Ok(Self { factors: e.upload(&factors)?, count, apart, silu })
    }
    pub fn history(&self, e: &Engine) -> Result<History> {
        let (channels, reach) = (self.factors.elements() / self.count, (self.count - 1) * self.apart);
        let rows = (reach > 0).then(|| e.upload(&vec![0.; reach * channels])).transpose()?;
        Ok(History { channels, reach, rows, whole: true })
    }
}

/// The inputs that the convolution still needs, then those of the last pass if that may be undone. Nobody writes to them, so
/// copies share them.
#[derive(Clone)]
pub struct History {
    channels: usize,
    reach: usize,
    /// Whether the rows of a pass stay until the next one.
    whole: bool,
    /// None if there are none.
    rows: Option<Vector>,
}
impl History {
    fn len(&self) -> usize {
        self.rows.as_ref().map_or(0, |r| r.elements() / self.channels)
    }
    fn keep(&mut self, e: &Engine, from: usize, n: usize) -> Result<()> {
        self.rows = match &self.rows {
            Some(r) if n > 0 => Some(e.part(r, from * self.channels, n * self.channels)?),
            _ => None,
        };
        Ok(())
    }
    /// A new pass begins: what the last one added can no longer be undone. `undoable`: whether the new one can be.
    pub fn begin(&mut self, e: &Engine, undoable: bool) -> Result<()> {
        self.whole = undoable;
        self.recent(e)
    }
    /// Keeps only what the convolution needs.
    fn recent(&mut self, e: &Engine) -> Result<()> {
        let len = self.len();
        if len > self.reach { self.keep(e, len - self.reach, self.reach) } else { Ok(()) }
    }
    /// Keeps the first `n` rows of the pass.
    pub fn undo(&mut self, e: &Engine, n: usize) -> Result<()> {
        let keep = self.reach + n;
        if self.len() <= keep {
            return if self.whole || n == 0 { Ok(()) } else { Err(bad("the pass cannot be undone")) };
        }
        self.keep(e, 0, keep)
    }
    /// The old rows, with room for `n` more.
    fn longer(&self, e: &Engine, n: usize) -> Result<Vector> {
        let all = e.output((self.len() + n) * self.channels)?;
        if let Some(r) = &self.rows {
            e.0.copy(&all.0, 0, &r.0)?;
        }
        Ok(all)
    }
    pub fn convolve(&mut self, e: &Engine, w: &Taps, x: &Vector) -> Result<Vector> {
        if !x.elements().is_multiple_of(self.channels) {
            return Err(bad("rows do not fit the convolution"));
        }
        let all = match &self.rows {
            Some(_) => {
                let all = self.longer(e, x.elements() / self.channels)?;
                e.0.copy(&all.0, 4 * self.len() * self.channels, &x.0)?;
                all
            }
            None => x.clone(),
        };
        self.advance(e, w, all)
    }
    /// The convolution of the rows of `all` after the old ones, which are in it too.
    fn advance(&mut self, e: &Engine, w: &Taps, all: Vector) -> Result<Vector> {
        let old = self.len();
        if w.factors.elements() != w.count * self.channels {
            return Err(bad("rows do not fit the convolution"));
        }
        let params = [self.channels, old, w.count, w.apart].map(|v| v as u32);
        let n = all.elements() - old * self.channels;
        let y = e.each(Shader::Convolve { silu: w.silu }, n, [&all, &w.factors, &all], &params)?;
        self.rows = Some(all);
        if !self.whole {
            self.recent(e)?;
        }
        Ok(y)
    }
    fn state(&self, e: &Engine) -> Result<Vec<f32>> {
        let row = 4 * self.channels;
        self.rows.as_ref().map_or(Ok(vec![]), |r| e.0.read_part(&r.0, (self.len() - self.reach) * row, self.reach * row))
    }
    pub fn save(&self, e: &Engine) -> Result<Kept> {
        Ok(Kept { numbers: vec![], parts: vec![shelf::bytes(&self.state(e)?)] })
    }
    pub fn load(&mut self, e: &Engine, p: &Kept) -> Result<()> {
        let n = self.reach * self.channels;
        self.rows = (n > 0).then(|| load(e, p, 0, n)).transpose()?;
        Ok(())
    }
}
/// `n` values of a part of a saved state.
fn load(e: &Engine, p: &Kept, part: usize, n: usize) -> Result<Vector> {
    let b = p.parts.get(part).filter(|b| b.len() == 4 * n).ok_or_else(|| bad("a saved state of another layer"))?;
    e.upload(&shelf::floats(&b.first(4 * n)?))
}

pub struct DeltaLayer {
    shape: DeltaShape,
    key_heads: usize,
    taps: Taps,
    decay: Vector,
    norm: Vector,
    eps: f32,
    gate: OutputGate,
}
/// What some tokens of a pass bring, with queries and keys of their length, and where their decays and betas are.
#[derive(Clone)]
struct Brought {
    mixed: Vector,
    decays: Vector,
    first: usize,
    tokens: usize,
}
pub struct Memory {
    shape: DeltaShape,
    key_heads: usize,
    history: History,
    /// `[head][key][value]`
    state: Vector,
    /// The state before the pass, and what its tokens brought, when that may be undone.
    undo: Option<(Vector, Vec<Brought>)>,
}

impl DeltaLayer {
    pub fn new(e: &Engine, w: DeltaWeights) -> Result<Self> {
        let (s, heads) = (w.shape, w.shape.heads as usize);
        let channels = heads * (s.steps * s.values) as usize + (w.key_heads * (1 + s.steps) * s.keys) as usize;
        if !s.fits() || s.keys == 0 || w.key_heads == 0 || !s.heads.is_multiple_of(w.key_heads)
            || w.taps.len() != channels * TAPS || w.decay.len() != 2 * heads || w.norm.len() != heads * s.values as usize
        {
            return Err(bad("invalid delta layer"));
        }
        Ok(Self {
            shape: s, key_heads: w.key_heads as usize, taps: Taps::new(e, &w.taps, TAPS, 1, true)?,
            decay: e.upload(&w.decay)?, norm: e.upload(&w.norm)?, eps: w.eps, gate: w.gate,
        })
    }
    pub fn memory(&self, e: &Engine) -> Result<Memory> {
        let state = e.upload(&vec![0.; (self.shape.heads * self.shape.keys * self.shape.values) as usize])?;
        Ok(Memory { shape: self.shape, key_heads: self.key_heads, history: self.taps.history(e)?, state, undo: None })
    }
    /// `x`: the projections q, k, v, gate, and decays with betas, of `n` rows.
    pub fn product(&self, e: &Engine, x: [Vector; 5], n: usize, on: &mut [(Span, &mut Memory)]) -> Result<Vector> {
        let ([q, k, v, gate, ab], s) = (x, &self.shape);
        let (heads, keys, values, steps) = (s.heads as usize, s.keys as usize, s.values as usize, s.steps as usize);
        let widths = [self.key_heads * keys, self.key_heads * steps * keys, heads * steps * values];
        let per: usize = widths.iter().sum();
        let fits = [&q, &k, &v].iter().zip(widths).all(|(x, w)| x.elements() == n * w);
        if !fits || gate.elements() != n * heads * values || ab.elements() != n * heads * (1 + steps) {
            return Err(bad("projections do not fit the delta layer"));
        }
        let decays = e.each(Shader::Decays, ab.elements(), [&ab, &self.decay, &ab], &[small(heads * (1 + steps))?, s.heads])?;
        let out = e.output(n * heads * values)?;
        // The projections are large. They go as soon as nobody needs them.
        let (mut inputs, last) = (Some([q, k, v]), on.len().saturating_sub(1));
        for (i, (span, m)) in on.iter_mut().enumerate() {
            let (first, tokens) = (span.at as usize, span.rows as usize);
            let old = m.history.len();
            let all = m.history.longer(e, tokens)?;
            if let Some([q, k, v]) = &inputs {
                let params = [per, widths[0], widths[1], first, old].map(|v| v as u32);
                let count = small(tokens * per)?;
                e.run(Shader::Beside, &all.0, [&q.0, &k.0, &v.0], count.div_ceil(LANES), &[&[count][..], &params].concat())?;
            }
            if i == last {
                inputs = None;
            }
            let mixed = m.history.advance(e, &self.taps, all)?;
            let vectors = self.key_heads * (1 + steps);
            let units = [keys, vectors, self.key_heads, per].map(|v| v as u32);
            e.run(Shader::Units, &mixed.0, [&mixed.0; 3], small(tokens * vectors)?, &units)?;
            let new = Brought { mixed, decays: decays.clone(), first, tokens };
            m.pass(e, &new, &out, first)?;
            if let Some((_, log)) = &mut m.undo {
                log.push(new);
            }
        }
        // Each token and head has its own norm.
        let norm = |x: &Vector| e.norm(x, Some(&self.norm), 1., self.eps, values, values);
        match self.gate {
            OutputGate::Silu => norm(&e.hadamard(&out, &e.activate(&gate, Activation::silu(1.))?)?),
            OutputGate::Sigmoid => e.gated(None, &norm(&out)?, &gate),
        }
    }
}
impl Memory {
    /// Takes tokens in. What they read, `[token][head][value]`, goes to `y` from row `at` on.
    fn pass(&self, e: &Engine, x: &Brought, y: &Vector, at: usize) -> Result<()> {
        let (s, key_heads) = (&self.shape, small(self.key_heads)?);
        if y.elements() < (at + x.tokens) * (s.heads * s.values) as usize {
            return Err(bad("rows do not fit the delta layer"));
        }
        let per = key_heads * (1 + s.steps) * s.keys + s.heads * s.steps * s.values;
        let params = [s.heads, s.keys, s.values, s.steps, key_heads, small(x.tokens)?, per, small(x.first)?, small(at)?];
        let wide = e.0.shuffles() && s.values.is_multiple_of(4);
        let shader = if s.keys == 128 { Shader::Delta128 { wide } } else { Shader::Delta };
        let groups = s.heads * s.values / if s.keys == 128 && wide { 4 } else { 1 };
        e.run(shader, &y.0, [&self.state.0, &x.mixed.0, &x.decays.0], groups, &params)
    }
    fn fresh(&self, e: &Engine, from: &Vector) -> Result<Vector> {
        let new = e.output(from.elements())?;
        e.0.copy(&new.0, 0, &from.0)?;
        Ok(new)
    }
    pub fn begin(&mut self, e: &Engine, undoable: bool) -> Result<()> {
        self.history.begin(e, undoable)?;
        self.undo = undoable.then(|| Ok::<_, std::io::Error>((self.fresh(e, &self.state)?, vec![]))).transpose()?;
        Ok(())
    }
    /// Keeps the first `n` tokens of the pass.
    pub fn undo(&mut self, e: &Engine, n: usize) -> Result<()> {
        self.history.undo(e, n)?;
        let (before, mut log) = self.undo.take().ok_or_else(|| bad("the pass cannot be undone"))?;
        self.state = self.fresh(e, &before)?;
        let mut left = n;
        for x in &mut log {
            x.tokens = x.tokens.min(left);
            left -= x.tokens;
            if x.tokens > 0 {
                let y = e.output(x.tokens * (self.shape.heads * self.shape.values) as usize)?;
                self.pass(e, x, &y, 0)?;
            }
        }
        log.retain(|x| x.tokens > 0);
        self.undo = Some((before, log));
        Ok(())
    }
    pub fn copy(&self, e: &Engine) -> Result<Self> {
        Ok(Self { shape: self.shape, key_heads: self.key_heads, history: self.history.clone(), state: self.fresh(e, &self.state)?, undo: self.undo.clone() })
    }
    pub fn save(&self, e: &Engine) -> Result<Kept> {
        let mut kept = self.history.save(e)?;
        kept.parts.push(shelf::bytes(&e.download(&self.state)?));
        Ok(kept)
    }
    pub fn load(&mut self, e: &Engine, p: &Kept) -> Result<()> {
        self.state = load(e, p, 1, self.state.elements())?;
        self.history.load(e, p)
    }
}
