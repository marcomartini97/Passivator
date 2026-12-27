//! The operations of an image encoder on the GPU. Its matrices wait in page-locked memory. Three groups of them fit into the
//! window on the GPU: one that kernels read, one that is copied meanwhile, and one that is done.
use super::{
    Engine, Vector,
    compute::Cuda,
    exl3::{Block, Staging},
    ops::{Op, image_groups},
};
use crate::{
    experts::routed::Experts,
    sys::pool::{Held, Pool},
    vision::encoder::{Bend, Eyes, Heads, Plan, Source},
};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    io::{self, Result},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
    time::Duration,
};

/// Patches that go through the wide middle of a unit together.
const ROWS: usize = 1024;

fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}

/// A matrix in the window.
pub struct Sheet {
    block: Block,
    from: usize,
    plan: Plan,
}
/// Where the matrices of a group start, and its bytes.
fn layout(group: &[Plan]) -> Result<(Vec<usize>, usize)> {
    let mut end = 0usize;
    let starts = group.iter().map(|&(cols, rows, kind)| {
        let at = end.next_multiple_of(256);
        end = at + super::bytes(kind, &[cols as u64, rows as u64])? as usize;
        Ok(at)
    });
    Ok((starts.collect::<Result<_>>()?, end))
}
pub struct Groups {
    plan: Vec<Vec<Plan>>,
    /// None inside: the file could not be read.
    held: Arc<[OnceLock<Option<Held>>]>,
    largest: usize,
    window: RefCell<Option<Staging>>,
}

/// Threads that prepare matrices.
const LOADERS: usize = 4;
/// Fills the slots in order. Nobody waits much longer than for the group that is needed.
fn fetch(plan: &[Vec<Plan>], pools: &BTreeMap<usize, Arc<Pool>>, source: &Source, held: &[OnceLock<Option<Held>>]) {
    let mut used = BTreeMap::<usize, usize>::new();
    let slots: Vec<Option<usize>> = plan.iter().map(|group| {
        let slot = used.entry(layout(group).ok()?.1).or_default();
        *slot += 1;
        Some(*slot - 1)
    }).collect();
    let one = |i: usize| {
        let (group, held) = (&plan[i], &held[i]);
        let load = || -> Option<Held> {
            let (starts, len) = layout(group).ok()?;
            let all = source(i).ok()?;
            let mut data = vec![0; len];
            for (raw, at) in all.iter().zip(&starts) {
                data.get_mut(*at..at + raw.data.len())?.copy_from_slice(&raw.data);
            }
            let (pool, slot) = (pools.get(&len)?, slots[i]?);
            while !pool.prepared() {
                std::thread::sleep(Duration::from_micros(200));
            }
            let mut parts = pool.fill(slot, len, len)?;
            let out = pool.hold(slot, 0..len);
            parts.pop()?.finish(&data);
            Some(out)
        };
        let _ = held.set(load());
    };
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..LOADERS {
            s.spawn(|| while let Some(i) = Some(next.fetch_add(1, Relaxed)).filter(|&i| i < plan.len()) { one(i) });
        }
    });
}

impl Engine {
    fn times(&self, m: &Sheet, x: &Vector) -> Result<Vector> {
        let (cols, height, kind) = m.plan;
        let rows = super::rows(x.elements(), cols)?;
        let y = self.output(rows as usize * height)?;
        self.0.run(Op::Matmul { w: &m.block.0, from: m.from, kind, cols: cols as u32, height: height as u32, x: &x.0, y: &y.0, rows })?;
        Ok(y)
    }
    /// Adds to `y` in place.
    fn plus(&self, y: Vector, width: usize, bias: Option<&Vector>, base: Option<&Vector>) -> Result<Vector> {
        if bias.is_some() || base.is_some() {
            let (rows, size) = (super::rows(y.elements(), width)?, width as u32);
            let (bias, base) = (bias.map(|b| &*b.0), base.map(|b| &*b.0));
            self.0.run(Op::ImageUnit { x: &y.0, bias, base, out: &y.0, size, wide: size, rows, how: Bend::None, scale: 1. })?;
        }
        Ok(y)
    }
}

impl Eyes for Cuda {
    type Groups = Groups;
    type Sheet = Sheet;

    fn groups(&self, plan: &[Vec<Plan>], source: Source) -> Result<Groups> {
        let lens = plan.iter().map(|g| Ok(layout(g)?.1)).collect::<Result<Vec<_>>>()?;
        let mut count = BTreeMap::<usize, usize>::new();
        lens.iter().for_each(|&len| *count.entry(len).or_default() += 1);
        let pools = count.into_iter().map(|(len, n)| {
            let pool = Pool::new(len, n)?;
            pool.memory_from(self.engine().locked_memory(len * n));
            Ok((len, pool))
        });
        let pools = pools.collect::<Result<BTreeMap<_, _>>>()?;
        let held: Arc<[OnceLock<Option<Held>>]> = plan.iter().map(|_| OnceLock::new()).collect();
        let (to, of) = (held.clone(), plan.to_vec());
        std::thread::Builder::new().name("image encoder".into()).spawn(move || fetch(&of, &pools, &source, &to))?;
        Ok(Groups { plan: plan.to_vec(), held, largest: lens.into_iter().max().unwrap_or(0), window: RefCell::default() })
    }
    fn window(&self, all: &Groups) -> usize {
        3 * all.largest
    }
    fn group(&self, all: &Groups, i: usize, work: &mut dyn FnMut(&[Sheet]) -> Result<Vector>) -> Result<Vector> {
        let e = self.engine();
        let held = all.held.get(i).ok_or_else(|| bad("no such group of matrices"))?;
        let held = held.wait().as_ref().ok_or_else(|| bad("reading the image encoder failed"))?;
        // It goes back when the last group is done, or something failed.
        let window = match all.window.take() {
            Some(w) => w,
            None => Staging::new(e, all.largest)?,
        };
        let group = &all.plan[i];
        let starts = layout(group)?.0;
        let out = window.turn(e, |block, put| put(0, held).map(|()| block.clone()), |block| {
            let sheets: Vec<Sheet> = group.iter().zip(starts).map(|(&plan, from)| Sheet { block: block.clone(), from, plan }).collect();
            work(&sheets)
        })?;
        if i + 1 < all.plan.len() {
            *all.window.borrow_mut() = Some(window);
        }
        Ok(out)
    }
    fn project(&self, m: &Sheet, x: &Vector, bias: Option<&Vector>, base: Option<&Vector>) -> Result<Vector> {
        let e = self.engine();
        e.plus(e.times(m, x)?, m.plan.1, bias, base)
    }
    fn unit(&self, [up, down]: [&Sheet; 2], x: &Vector, bias: [Option<&Vector>; 2], how: Bend, scale: f32, base: Option<&Vector>) -> Result<Vector> {
        let (e, cols, height) = (self.engine(), up.plan.0, down.plan.1);
        let (rows, wide) = (super::rows(x.elements(), cols)? as usize, down.plan.0);
        let size = if how == Bend::Gated { up.plan.1 / 2 } else { up.plan.1 };
        let part = |x: &Vector, n: usize| -> Result<Vector> {
            let middle = e.times(up, x)?;
            // In place, unless the rows change their length.
            let bent = if size == wide && how != Bend::Gated { middle.clone() } else { e.output(n * wide)? };
            let bias = bias[0].map(|b| &*b.0);
            e.0.run(Op::ImageUnit { x: &middle.0, bias, base: None, out: &bent.0, size: size as u32, wide: wide as u32, rows: n as u32, how, scale })?;
            drop(middle);
            e.times(down, &bent)
        };
        let y = if rows <= ROWS {
            part(x, rows)?
        } else {
            let out = e.output(rows * height)?;
            for first in (0..rows).step_by(ROWS) {
                let n = ROWS.min(rows - first);
                let y = part(&e.part(x, first * cols, n * cols)?, n)?;
                e.0.copy_part(&out.0, 4 * first * height, &y.0, 0, 4 * n * height)?;
            }
            out
        };
        e.plus(y, height, bias[1], base)
    }
    fn lend<T>(&self, all: &Experts, bytes: usize, work: impl FnOnce() -> Result<T>) -> Result<T> {
        self.lent(all, bytes, work)
    }
    fn look(&self, h: Heads, qkv: &Vector, turns: &Vector) -> Result<Vector> {
        let (e, width) = (self.engine(), h.count * h.size);
        let patches = super::rows(qkv.elements(), 3 * width)?;
        let (heads, size, panels) = (h.count as u32, h.size as u32, patches.div_ceil(64) * 8);
        let groups = image_groups(size, patches, panels)?;
        let out = e.output(patches as usize * width)?;
        let sheet = || e.output((heads * panels * groups * 32) as usize);
        let of = [sheet()?, sheet()?, sheet()?];
        let to = of.each_ref().map(|v| &*v.0);
        e.0.run(Op::ImageHeads { qkv: &qkv.0, turns: &turns.0, to, heads, size, patches, panels, near: h.near })?;
        e.0.run(Op::ImageAttend { of: to, out: &out.0, heads, size, patches, panels })?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn images_give_the_rows_of_the_cpu() {
        let e = Engine::new(0).unwrap();
        crate::vision::encoder::tests::same_as_on_the_cpu(&Cuda::new(&e, 0), 5e-3);
    }
}
