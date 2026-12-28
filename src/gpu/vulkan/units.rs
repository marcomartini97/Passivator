//! Many experts at once, each on its own rows of a prompt. The matrices and the rows become panels of half floats for the
//! tensor cores, and the experts of a group go side by side, with a barrier only between the steps.
use super::{Engine, Vector, compute::small, driver::Buffer, kernels::Shader, shader::{Epilogue, HIGH, PanelPlaces, To, input_panels_plan, panel_plan, panel_words, weight_panels_plan}};
use crate::{engine::compute::bad, experts::routed::{Form, Place, Routing}};
use std::io::Result;

/// Bytes of matrices in panels at a time.
pub(super) const WEIGHTS: usize = 96 << 20;

/// An expert at a byte of a buffer, and the rows that use it with their weights.
pub(super) struct Unit<'a> {
    pub place: &'a Place,
    pub block: &'a Buffer,
    pub at: usize,
    pub rows: &'a [(u32, f32)],
}

/// Whether the device can run an expert like this one.
pub(super) fn fits(e: &Engine, p: &Place, r: &Routing) -> bool {
    // The activation is at most the square of its cap, which has to fit a half float.
    let gated = matches!(p.form, Form::Gated { .. });
    let holds = gated || r.cap > 0. && r.cap * r.cap < 65504.;
    let exact = p.form.kinds().0.contains(&0) || p.form.kinds().1 == 0;
    e.0.coop() && !exact && !matches!(p.form, Form::Exl3 { .. }) && holds && [r.latent, r.width].iter().all(|n| n.is_multiple_of(HIGH as usize))
}
/// Bytes of the matrices of an expert in panels.
pub(super) fn bytes(p: &Place, r: &Routing) -> usize {
    (p.form.kinds().0.len() + 1) * r.latent * r.width * 2
}

/// The results of experts, one row after the other, and where each token finds its own.
pub(super) struct Shares {
    out: Vector,
    used: usize,
    filled: usize,
    /// A row of `out` and a weight for each choice of each token.
    table: Vec<[u32; 2]>,
}
impl Shares {
    /// For `n` tokens that use experts `rows` times in all.
    pub fn new(e: &Engine, r: &Routing, n: usize, rows: usize) -> Result<Self> {
        Ok(Self { out: e.output(rows * r.latent)?, used: r.used, filled: 0, table: vec![[u32::MAX, 0]; n * r.used] })
    }

    /// Runs experts of one form.
    pub fn run(&mut self, e: &Engine, r: &Routing, units: &[Unit], latent: &Vector) -> Result<()> {
        let Some(first) = units.first() else { return Ok(()) };
        let (kinds, down) = first.place.form.kinds();
        let kinds: Vec<u32> = kinds.into_iter().chain([down]).collect();
        let (a, b) = (small(r.latent)?, small(r.width)?);
        let shape = |i: usize| if i + 1 == kinds.len() { [b, a] } else { [a, b] };
        let matrix = panel_words(b, a).max(panel_words(a, b));
        // The rows of each expert start a panel of their own, and rows without a number are zeros.
        let (mut list, mut starts) = (vec![], vec![]);
        for u in units {
            starts.push((small(list.len())?, small(self.filled)?, small(u.rows.len())?));
            for &(token, weight) in u.rows {
                let own = self.table.get_mut(token as usize * self.used..).and_then(|t| t[..self.used].iter_mut().find(|t| t[0] == u32::MAX));
                *own.ok_or_else(|| bad("a row uses too many experts"))? = [small(self.filled)?, weight.to_bits()];
                self.filled += 1;
                list.push(token);
            }
            list.resize(list.len().next_multiple_of(HIGH as usize), u32::MAX);
        }
        if self.filled * r.latent > self.out.elements() {
            return Err(bad("more rows of experts than announced"));
        }
        let rows = small(list.len())?;
        let words = |n: u32| e.0.allocate(n as usize * 4, true);
        let list: Vec<u8> = list.into_iter().flat_map(u32::to_le_bytes).collect();
        let list = e.0.upload(&mut &list[..], list.len(), true)?;
        // All memory of the group before its first step, so that none is used twice in a step.
        let w = words(matrix * small(units.len() * kinds.len())?)?;
        let (x, mid) = (words(panel_words(rows, a))?, words(panel_words(rows, b))?);
        let gate = if kinds.len() == 3 { Some(words(panel_words(rows, b))?) } else { None };
        let place = |unit: usize, i: usize| (unit * kinds.len() + i) as u32 * matrix;
        e.0.together(|| {
            e.0.run(input_panels_plan([&x, &latent.0], Some(&list), [a, rows]))?;
            for (n, u) in units.iter().enumerate() {
                let runs = u.place.layout().0;
                for (i, &kind) in kinds.iter().enumerate() {
                    e.0.run(weight_panels_plan(kind, [&w, u.block], shape(i), small((u.at + runs[i]) / 4)?, place(n, i)))?;
                }
            }
            Ok(())
        })?;
        let step = |i: usize, to: To, out: &Buffer, from: &Buffer, gate: &Buffer| e.0.together(|| {
            for (n, &(start, filled, count)) in starts.iter().enumerate() {
                let [cols, high] = shape(i);
                let last = matches!(to, To::Rows(_));
                let at = PanelPlaces {
                    w: place(n, i),
                    x: panel_words(start, cols),
                    out: if last { filled } else { panel_words(start, high) },
                    gate: panel_words(start, high),
                    arg: r.cap.to_bits(),
                    ..Default::default()
                };
                e.0.run(panel_plan(to, [out, &w, from, gate], [cols, high, count], at))?;
            }
            Ok(())
        });
        match &gate {
            Some(gate) => {
                step(0, To::Panels, gate, &x, &x)?;
                step(1, To::Gated, &mid, &x, gate)?;
            }
            None => step(0, To::Capped, &mid, &x, &x)?,
        }
        step(kinds.len() - 1, To::Rows(Epilogue::Plain), &self.out.0, &mid, &mid)
    }

    /// The weighted sum for each token.
    pub fn sum(self, e: &Engine, r: &Routing) -> Result<Vector> {
        let n = self.table.len() / self.used * r.latent;
        let table: Vec<f32> = self.table.into_iter().flatten().map(f32::from_bits).collect();
        let table = e.upload(&table)?;
        e.each(Shader::Shares, n, [&self.out, &table, &table], &[small(r.latent)?, small(r.used)?])
    }
}
