//! Vulkan image-encoder group prefetch over shared [`crate::gpu::image`] helpers.
use super::{Linear, Vector, compute::Vulkan};
use crate::{
    engine::compute::{Compute, Raw},
    experts::routed::Experts,
    gpu::image as shared,
    vision::encoder::{Bend, Eyes, Heads, Plan, Source},
};
use std::{cell::RefCell, io::Result, sync::mpsc::{Receiver, sync_channel}};

pub struct Groups {
    source: Source,
    ahead: RefCell<Receiver<(usize, Result<Vec<Raw>>)>>,
    largest: usize,
}

impl Eyes for Vulkan {
    type Groups = Groups;
    type Sheet = Linear;

    fn groups(&self, plan: &[Vec<Plan>], source: Source) -> Result<Groups> {
        let size = |g: &Vec<Plan>| g.iter().try_fold(0, |n, &(cols, rows, kind)| Ok::<_, std::io::Error>(n + super::bytes(kind, &[cols as u64, rows as u64])?));
        let largest = plan.iter().map(size).collect::<Result<Vec<_>>>()?.into_iter().max().unwrap_or(0) as usize;
        let ((to, ahead), of, n) = (sync_channel(1), source.clone(), plan.len());
        // It ends early when nobody listens any more.
        std::thread::Builder::new().name("image encoder".into()).spawn(move || {
            let _ = (0..n).try_for_each(|i| to.send((i, of(i))));
        })?;
        Ok(Groups { source, ahead: RefCell::new(ahead), largest })
    }
    fn window(&self, all: &Groups) -> usize {
        // Work on its way still holds the group before.
        3 * all.largest
    }
    fn group(&self, all: &Groups, i: usize, work: &mut dyn FnMut(&[Linear]) -> Result<Vector>) -> Result<Vector> {
        let next = all.ahead.borrow().recv().ok().filter(|g| g.0 == i);
        let raws = next.map_or_else(|| (all.source)(i), |g| g.1)?;
        let sheets = raws.into_iter().map(|raw| self.mat(raw)).collect::<Result<Vec<_>>>()?;
        let y = work(&sheets)?;
        // The host would get far ahead otherwise, with the memory of many groups.
        self.engine().synchronize()?;
        Ok(y)
    }
    fn project(&self, m: &Linear, x: &Vector, bias: Option<&Vector>, base: Option<&Vector>) -> Result<Vector> {
        shared::plus(self.engine(), self.mul(m, x)?, m.output_width(), bias, base)
    }
    fn unit(&self, [up, down]: [&Linear; 2], x: &Vector, bias: [Option<&Vector>; 2], how: Bend, scale: f32, base: Option<&Vector>) -> Result<Vector> {
        shared::unit(
            self.engine(),
            up.input_width(),
            up.output_width(),
            down.input_width(),
            down.output_width(),
            x,
            bias,
            how,
            scale,
            base,
            |x| self.mul(up, x),
            |x| self.mul(down, x),
        )
    }
    fn lend<T>(&self, all: &Experts, bytes: usize, work: impl FnOnce() -> Result<T>) -> Result<T> {
        self.resident.lend(all, bytes, work)
    }
    fn look(&self, h: Heads, qkv: &Vector, turns: &Vector) -> Result<Vector> {
        shared::look(self.engine(), h, qkv, turns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires Vulkan"]
    fn images_give_the_rows_of_the_cpu() {
        let e = crate::gpu::vulkan::Engine::new(0).unwrap();
        crate::vision::encoder::tests::same_as_on_the_cpu(&Vulkan::new(&e, 0), 5e-3);
    }
}
