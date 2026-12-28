use super::{
    DefaultDevice,
    device::{Buffer, Device},
    layers::Linear,
    standard::{Command, Engine, Layer, Vector, Weight},
};
use std::io;

/// A bank of resident GGUF matrices [input, output, expert].
/// Only the selected expert slices are read during a forward pass.
pub struct Experts<D: Device = DefaultDevice> {
    router: Linear<D>,
    gate: Weight<D>,
    up: Weight<D>,
    down: Weight<D>,
    used: u32,
}
impl<D: Device> Experts<D> {
    pub fn new(
        router: Linear<D>,
        gate: Weight<D>,
        up: Weight<D>,
        down: Weight<D>,
        used: u32,
    ) -> io::Result<Self> {
        let count = router.output_width() as u64;
        let width = router.input_width() as u64;
        let hidden = *gate
            .dims
            .get(1)
            .ok_or_else(|| io::Error::other("missing expert width"))?;
        if used == 0
            || used as u64 > count
            || count > 4096
            || used > 128
            || gate.dims != [width, hidden, count]
            || up.dims != gate.dims
            || down.dims != [hidden, width, count]
            || [&gate, &up, &down]
                .iter()
                .any(|w| !D::readable(w.kind))
            || width.max(hidden) > i32::MAX as u64 / used as u64
        {
            return Err(io::Error::other(
                "unsupported expert layout or routing count",
            ));
        }
        Ok(Self {
            router,
            gate,
            up,
            down,
            used,
        })
    }
    fn project(
        &self,
        e: &Engine<D>,
        bank: &Weight<D>,
        x: &Vector<D>,
        plan: &Vector<D>,
        down: bool,
    ) -> io::Result<Vector<D>> {
        e.check(&bank.buffer)?;
        let cols = bank.dims[0] as usize;
        if x.elements() != cols * if down { self.used as usize } else { 1 }
            || D::bytes(bank.kind, &bank.dims)? > bank.buffer.size() as u64
        {
            return Err(io::Error::other("invalid expert projection"));
        }
        // Only a plan from this router can reach here. Its IDs refer to slices
        // of this bank, and its length matches the number of outputs.
        e.dispatch(bank.dims[1] as usize * self.used as usize, Command::Expert {
            bank, x: &x.0, plan: &plan.0, used: self.used, down,
        })
    }
}
impl<D: Device> Layer<D> for Experts<D> {
    fn forward(&self, e: &Engine<D>, x: &Vector<D>) -> io::Result<Vector<D>> {
        let plan = route(e, &self.router, x, self.used)?;
        let gate = self.project(e, &self.gate, x, &plan, false)?;
        let up = self.project(e, &self.up, x, &plan, false)?;
        let h = e.swiglu(&gate, &up)?;
        let contributions = self.project(e, &self.down, &h, &plan, true)?;
        combine(e, x, &plan, &contributions, self.used)
    }
}
fn route<D: Device>(e: &Engine<D>, router: &Linear<D>, x: &Vector<D>, used: u32) -> io::Result<Vector<D>> {
    // Routing several input rows as one would allow IDs beyond the expert bank.
    if x.elements() != router.input_width() {
        return Err(io::Error::other("expected one router input"));
    }
    let scores = router.forward(e, x)?;
    e.dispatch(2 * used as usize, Command::Route { scores: &scores.0, count: scores.elements() as u32, used })
}
fn combine<D: Device>(
    e: &Engine<D>,
    x: &Vector<D>,
    plan: &Vector<D>,
    contributions: &Vector<D>,
    used: u32,
) -> io::Result<Vector<D>> {
    let width = x.elements() as u32;
    e.dispatch(x.elements(), Command::Combine { x: &contributions.0, plan: &plan.0, width, used })
}
