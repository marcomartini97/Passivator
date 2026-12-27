use super::*;

/// A bank of resident GGUF matrices [input, output, expert].
/// Only the selected expert slices are read during a forward pass.
pub struct Experts {
    router: Linear,
    gate: Weight,
    up: Weight,
    down: Weight,
    used: u32,
}
impl Experts {
    pub fn new(
        router: Linear,
        gate: Weight,
        up: Weight,
        down: Weight,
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
                .any(|w| !crate::gpu::readable(w.kind))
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
        e: &Engine,
        bank: &Weight,
        x: &Vector,
        plan: &Vector,
        down: bool,
    ) -> io::Result<Vector> {
        let result = e.output(bank.dims[1] as usize * self.used as usize)?;
        e.0.run(Op::Expert { bank, x: &x.0, plan: &plan.0, out: &result.0, used: self.used, down })?;
        Ok(result)
    }
}
impl Layer for Experts {
    fn forward(&self, e: &Engine, x: &Vector) -> io::Result<Vector> {
        let plan = route(e, &self.router, x, self.used)?;
        let gate = self.project(e, &self.gate, x, &plan, false)?;
        let up = self.project(e, &self.up, x, &plan, false)?;
        let h = e.swiglu(&gate, &up)?;
        let contributions = self.project(e, &self.down, &h, &plan, true)?;
        combine(e, x, &plan, &contributions, self.used)
    }
}
fn route(e: &Engine, router: &Linear, x: &Vector, used: u32) -> io::Result<Vector> {
    let scores = router.forward(e, x)?;

    let plan = e.output(2 * used as usize)?;
    e.0.run(Op::Route { scores: &scores.0, plan: &plan.0, count: scores.elements() as u32, used })?;
    Ok(plan)
}
fn combine(
    e: &Engine,
    x: &Vector,
    plan: &Vector,
    contributions: &Vector,
    used: u32,
) -> io::Result<Vector> {
    let result = e.output(x.elements())?;
    let width = x.elements() as u32;
    e.0.run(Op::Combine { x: &contributions.0, plan: &plan.0, out: &result.0, width, used })?;
    Ok(result)
}

use std::{cell::RefCell, collections::VecDeque, fs::File};
/// One file and one byte-bounded LRU shared by every routed layer.
struct Store {
    file: File,
    limit: u64,
    live: u64,
    entries: VecDeque<(u64, u64, FeedForward)>,
}
#[derive(Clone)]
pub(crate) struct ExpertCache(Rc<RefCell<Store>>);
impl ExpertCache {
    pub(crate) fn new(file: File, limit: u64) -> Self {
        Self(Rc::new(RefCell::new(Store {
            file,
            limit,
            live: 0,
            entries: VecDeque::new(),
        })))
    }
}
pub(crate) struct PagedExperts {
    cache: ExpertCache,
    router: Linear,
    used: u32,
    slices: [Tensor; 3],
    bytes: u64,
}
impl PagedExperts {
    pub(crate) fn new(
        cache: ExpertCache,
        router: Linear,
        used: u32,
        banks: [&Tensor; 3],
    ) -> io::Result<Self> {
        let count = router.output_width() as u64;
        let width = router.input_width() as u64;
        if count > 4096
            || used == 0
            || used > 128
            || used as u64 > count
            || banks.iter().any(|b| {
                b.dims.len() != 3
                    || b.dims[2] != count
                    || !crate::gpu::readable(b.kind)
                    || !b.bytes.is_multiple_of(count)
            })
            || banks[0].dims != banks[1].dims
            || banks[0].dims[0] != width
            || banks[2].dims != [banks[0].dims[1], width, count]
        {
            return Err(io::Error::other("invalid paged expert shapes"));
        }
        let slices = banks.map(|t| Tensor {
            name: t.name.clone(),
            dims: t.dims[..2].to_vec(),
            offset: t.offset,
            kind: t.kind,
            bytes: t.bytes / count,
        });
        let bytes = slices.iter().map(|t| t.bytes).sum();
        if cache.0.borrow().limit < bytes {
            return Err(io::Error::other("weight budget cannot hold one expert"));
        }
        Ok(Self {
            cache,
            router,
            used,
            slices,
            bytes,
        })
    }
    fn run(&self, e: &Engine, x: &Vector, index: u64) -> io::Result<Vector> {
        if index >= self.router.output_width() as u64 {
            return Err(io::Error::other("invalid expert index"));
        }
        let mut store = self.cache.0.borrow_mut();
        let key = self.slices[0].offset + index * self.slices[0].bytes;
        if let Some(i) = store.entries.iter().position(|v| v.0 == key) {
            let entry = store.entries.remove(i).unwrap();
            store.entries.push_back(entry);
        } else {
            while store.live > store.limit - self.bytes {
                let (_, bytes, _) = store.entries.pop_front().unwrap();
                store.live -= bytes;
            }
            let mut load = |t: &Tensor| {
                let slice = Tensor {
                    offset: t.offset + index * t.bytes,
                    bytes: t.bytes,
                    dims: t.dims.clone(),
                    name: t.name.clone(),
                    kind: t.kind,
                };
                Linear::new(e.load(&mut store.file, &slice)?)
            };
            let f = FeedForward::new(
                load(&self.slices[0])?,
                load(&self.slices[1])?,
                load(&self.slices[2])?,
            )?;
            store.live += self.bytes;
            store.entries.push_back((key, self.bytes, f));
        }
        store.entries.back().unwrap().2.forward(e, x)
    }
}
impl Layer for PagedExperts {
    fn forward(&self, e: &Engine, x: &Vector) -> io::Result<Vector> {
        let plan = route(e, &self.router, x, self.used)?;
        // Only selected IDs and their coefficients cross the bus. Expert arithmetic
        // and combination still use device buffers on the same ordered stream.
        let selected = e.download(&plan)?;
        let contributions = e.output(x.elements() * self.used as usize)?;
        for (i, pair) in selected.as_chunks::<2>().0.iter().enumerate() {
            let v = self.run(e, x, pair[0] as u64)?;
            e.0.copy(&contributions.0, i * x.elements() * 4, &v.0)?;
        }
        combine(e, x, &plan, &contributions, self.used)
    }
}
