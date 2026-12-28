//! Shared mutable device state, rollback checkpoints, and K/V row storage over [`Device`].
use super::{
    DefaultDevice,
    device::{Buffer, Device},
    standard::{Engine, Vector},
};
use crate::{
    cpu::{
        kv::{Format, levels},
        sparse::turns,
    },
    engine::{compute::Rope, rows::Span, shelf::Kept},
};
use std::{cell::RefCell, collections::VecDeque, io, rc::Rc};

/// Cached rotary cosines and sines shared across the layers of a pass.
pub(crate) struct AngleCache<D: Device>(RefCell<VecDeque<(Rope, Vec<[u32; 3]>, Vector<D>)>>);
impl<D: Device> Default for AngleCache<D> {
    fn default() -> Self {
        Self(RefCell::new(VecDeque::new()))
    }
}
impl<D: Device> AngleCache<D> {
    pub(crate) fn get(&self, e: &Engine<D>, rope: Rope, positions: Vec<[u32; 3]>) -> io::Result<Vector<D>> {
        let mut known = self.0.borrow_mut();
        if let Some((_, _, v)) = known.iter().find(|k| k.0 == rope && k.1 == positions) {
            return Ok(v.clone());
        }
        const PART: usize = 128;
        let part = |i: usize| {
            positions[i * PART..]
                .iter()
                .take(PART)
                .flat_map(|&p| turns(rope, p))
                .flatten()
                .collect::<Vec<f32>>()
        };
        let x = crate::sys::parallel::map(positions.len().div_ceil(PART), part).concat();
        let v = e.upload(&x)?;
        known.push_back((rope, positions, v.clone()));
        if known.len() > 8 {
            known.pop_front();
        }
        Ok(v)
    }
}

/// Device memory that kernels change in place: recurrent state, caches and residual streams.
pub struct State<D: Device = DefaultDevice>(pub(crate) D::Buffer);
impl<D: Device> State<D> {
    pub(crate) fn new(b: D::Buffer) -> Self {
        Self(b)
    }
    pub(crate) fn buffer(&self) -> &D::Buffer {
        &self.0
    }
    pub fn elements(&self) -> usize {
        self.0.size() / 4
    }
}

/// Per-stream write and retention factors, and read factors.
pub struct StreamGate<D: Device = DefaultDevice>(pub(crate) Vector<D>);

impl<D: Device> Engine<D> {
    pub(crate) fn duplicate(&self, s: &State<D>) -> io::Result<State<D>> {
        let b = self.0.allocate(s.0.size(), false)?;
        self.0.copy(&b, 0, &s.0)?;
        Ok(State(b))
    }
    /// Copies values `from..from + n` of `x` to `at..`.
    pub(crate) fn store_part(
        &self,
        s: &State<D>,
        at: usize,
        x: &Vector<D>,
        from: usize,
        n: usize,
    ) -> io::Result<()> {
        self.check(&s.0)?;
        self.check(&x.0)?;
        self.0.copy_part(&s.0, at * 4, &x.0, from * 4, n * 4)
    }
}

/// Checkpoint and replay state for speculative / tentative passes.
pub struct Undo<X, D: Device = DefaultDevice> {
    now: Vec<State<D>>,
    before: Vec<State<D>>,
    saved: bool,
    passes: Vec<(X, Span, u32)>,
}
impl<X, D: Device> Undo<X, D> {
    pub fn new(now: Vec<State<D>>) -> Self {
        Self { now, before: vec![], saved: false, passes: vec![] }
    }
    pub fn now(&self) -> &[State<D>] {
        &self.now
    }
    pub fn duplicate(&self, e: &Engine<D>) -> io::Result<Self> {
        Ok(Self::new(self.now.iter().map(|s| e.duplicate(s)).collect::<io::Result<_>>()?))
    }
    pub fn begin(&mut self, e: &Engine<D>, undoable: bool) -> io::Result<()> {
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
    pub fn undo(
        &mut self,
        e: &Engine<D>,
        mut keep: u32,
        run: impl Fn(&X, u32, Span, &[State<D>]) -> io::Result<()>,
    ) -> io::Result<()> {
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
    pub fn save(&self, e: &Engine<D>) -> io::Result<Kept> {
        let parts = self
            .now
            .iter()
            .map(|s| e.save_part(&s.0, s.0.size()))
            .collect::<io::Result<_>>()?;
        Ok(Kept { numbers: vec![], parts })
    }
    /// For a state that no pass has changed yet.
    pub fn load(&self, e: &Engine<D>, p: &Kept) -> io::Result<()> {
        if p.parts.len() != self.now.len()
            || p.parts.iter().zip(&self.now).any(|(b, s)| b.len() != s.0.size())
        {
            return Err(io::Error::other("a saved state of another layer"));
        }
        self.now
            .iter()
            .zip(&p.parts)
            .try_for_each(|(s, b)| e.load_part(&s.0, b, b.len()))
    }
}

/// Rows in one of the K/V formats, laid out per backend `Device::kv_stride`.
pub struct Stored<D: Device = DefaultDevice> {
    pub(crate) data: D::Buffer,
    pub(crate) width: u32,
    pub(crate) format: Format,
    pub(crate) stride: usize,
    pub(crate) levels: Option<Vector<D>>,
}
impl<D: Device> Stored<D> {
    pub(crate) fn new(e: &Engine<D>, format: Format, width: u32, rows: usize) -> io::Result<Self> {
        let stride = D::kv_stride(format, width as usize)?;
        let bytes = stride
            .checked_mul(rows)
            .ok_or_else(|| io::Error::other("KV capacity overflow"))?;
        let levels = match format {
            Format::Turbo(bits) => Some(e.keep(levels(bits))?),
            _ => None,
        };
        Ok(Self { data: e.0.allocate(bytes, false)?, width, format, stride, levels })
    }
    pub(crate) fn stride(&self) -> usize {
        self.stride
    }
    /// The format as the kernels know it.
    pub(crate) fn code(&self) -> u32 {
        match self.format {
            Format::F32 => 0,
            Format::F16 => 1,
            Format::Uniform(b) => 2 | b << 8,
            Format::Turbo(b) => 3 | b << 8,
        }
    }
    /// It belongs to `d` and has room for `rows`.
    pub(crate) fn check(&self, d: &Rc<D>, rows: u32) -> io::Result<()> {
        if !self.data.belongs(d)
            || (rows as usize)
                .checked_mul(self.stride)
                .is_none_or(|n| n > self.data.size())
        {
            return Err(io::Error::other("KV rows outside their cache"));
        }
        Ok(())
    }
    pub(crate) fn turns(&self) -> bool {
        matches!(self.format, Format::Turbo(_))
    }
}
