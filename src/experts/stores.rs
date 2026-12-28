//! Experts on GPUs of several backends. The first GPU's backend has a store for all of its GPUs, and each GPU of another backend
//! has one of its own. A store holds the experts of whole layers and decides which of them are in VRAM. Rows for another backend's
//! store travel through host memory, once there and once back for each of its layers.
use super::{Id, routed::Experts};
use crate::engine::gpu::homes;
use std::{cell::RefCell, io::Result, rc::Rc};

/// In place of a GPU: the layer belongs to another store.
pub(crate) const AWAY: usize = usize::MAX;

/// The experts that GPUs of one backend have.
pub trait ExpertStore {
    /// Measures what copies and the CPU take, and allocates what passes need. The bytes for experts on each GPU.
    fn measure(&self, all: &mut Experts, limit: usize, streamed: bool) -> Result<Vec<usize>>;
    /// Bytes of the experts of each layer that its kernels can run.
    fn reads(&self, all: &Experts) -> Vec<usize>;
    /// Plans slots for the layers that have a GPU of this store in `homes`. The others are `AWAY`.
    fn open(&self, all: &Experts, limit: usize, homes: Vec<usize>) -> Result<()>;
    /// Opens as many slots as fit, and fills them with the most used experts.
    fn fill(&self, all: &Experts) -> Result<()>;
    fn has(&self, id: Id) -> bool;
    /// Before a pass of `n` rows.
    fn make_room(&self, all: &Experts, n: usize) -> Result<()>;
    /// After a pass of `n` rows: counts the experts that it used.
    fn observe(&self, all: &mut Experts, n: usize) -> Result<()>;
    /// Follows these counts.
    fn follow(&self, all: &Experts, n: usize) -> Result<()>;
    /// `Compute::room`: moves experts out until `bytes` fit beside what passes need.
    fn room(&self, all: &Experts, bytes: usize) -> Result<()>;
    /// `Compute::short`
    fn short(&self) -> bool;
    /// `Compute::most`
    fn most(&self) -> usize;
    /// Experts in VRAM, and the bytes of all slots.
    fn usage(&self) -> (usize, usize);
    /// Experts outside VRAM that the CPU ran, and all of them.
    fn jobs(&self) -> (u64, u64);
    /// `Compute::experts` of a layer that it has, for rows in host memory.
    fn run(&self, all: &mut Experts, layer: usize, bias: &[f32], scores: &[f32], latent: &[f32]) -> Result<Vec<f32>>;
}

/// The stores of other backends beside the first GPU's own.
#[derive(Default)]
pub(crate) struct Beside {
    stores: Vec<Rc<dyn ExpertStore>>,
    /// The store of each layer: 0 for the own one, then those above.
    homes: RefCell<Vec<usize>>,
}
impl Beside {
    pub fn new(stores: Vec<Rc<dyn ExpertStore>>) -> Self {
        Self { stores, homes: RefCell::default() }
    }
    /// Those that have layers.
    fn busy(&self) -> Vec<&dyn ExpertStore> {
        let homes = self.homes.borrow();
        self.stores.iter().enumerate().filter(|(i, _)| homes.contains(&(i + 1))).map(|(_, s)| &**s).collect()
    }
    /// The store of another backend that has a layer.
    pub fn of(&self, layer: usize) -> Option<&dyn ExpertStore> {
        let home = self.homes.borrow().get(layer).copied().unwrap_or(0);
        home.checked_sub(1).map(|i| &*self.stores[i])
    }
    pub fn open(&self, own: &dyn ExpertStore, all: &mut Experts, limit: usize, streamed: bool) -> Result<()> {
        self.homes.borrow_mut().clear();
        let mut room = own.measure(all, limit, streamed)?;
        let gpus = room.len();
        let mut reads = vec![own.reads(all)];
        // Without a need for them the others only cost time.
        let fits = all.bytes(|_| true) == reads[0] && reads[0].iter().sum::<usize>() <= room[0];
        if limit > 0 && !fits {
            for s in &self.stores {
                room.push(s.measure(all, limit, streamed)?.into_iter().sum());
                reads.push(s.reads(all));
            }
        }
        // When every matrix fits, the ranked reads can work ahead of the first copies. Smaller caches wait for the placement, to
        // know which experts to skip.
        let early = !streamed && all.fits_in_ram();
        if early {
            all.warm(|_| false);
        }
        let layers: Vec<usize> = (0..all.layers()).map(|l| reads.iter().map(|r| r[l]).max().unwrap_or(0)).collect();
        let at = homes(&layers, &room, |gpu, l| reads[(gpu + 1).saturating_sub(gpus)][l] > 0);
        *self.homes.borrow_mut() = at.iter().map(|&h| (h + 1).saturating_sub(gpus)).collect();
        own.open(all, limit, at.iter().map(|&h| if h < gpus { h } else { AWAY }).collect())?;
        for (i, s) in self.stores.iter().enumerate().take(room.len() - gpus) {
            s.open(all, limit, at.iter().map(|&h| if h == gpus + i { 0 } else { AWAY }).collect())?;
        }
        let others = self.busy();
        own.fill(all)?;
        others.iter().try_for_each(|s| s.fill(all))?;
        if !streamed && !early {
            all.warm(|id| own.has(id) || others.iter().any(|s| s.has(id)));
        }
        Ok(())
    }
    pub fn make_room(&self, own: &dyn ExpertStore, all: &Experts, n: usize) -> Result<()> {
        own.make_room(all, n)?;
        self.busy().iter().try_for_each(|s| s.make_room(all, n))
    }
    /// After a pass of `n` rows.
    pub fn follow(&self, own: &dyn ExpertStore, all: &mut Experts, n: usize) -> Result<()> {
        let others = self.busy();
        own.observe(all, n)?;
        others.iter().try_for_each(|s| s.observe(all, n))?;
        // Once for all of them, as they share the counts.
        if all.usage.advance(n) {
            own.follow(all, n)?;
            others.iter().try_for_each(|s| s.follow(all, n))?;
            all.usage.age();
        }
        Ok(())
    }
    pub fn short(&self, own: &dyn ExpertStore) -> bool {
        self.busy().iter().fold(own.short(), |give, s| s.short() | give)
    }
    pub fn most(&self, own: &dyn ExpertStore) -> usize {
        self.busy().iter().map(|s| s.most()).fold(own.most(), usize::min)
    }
    pub fn usage(&self, own: &dyn ExpertStore) -> (usize, usize) {
        self.stores.iter().map(|s| s.usage()).fold(own.usage(), |a, b| (a.0 + b.0, a.1 + b.1))
    }
    /// Bytes of slots of each store of another backend.
    pub fn bytes(&self) -> Vec<usize> {
        self.stores.iter().map(|s| s.usage().1).collect()
    }
    pub fn cpu_frac(&self, own: &dyn ExpertStore) -> Option<f64> {
        let (cpu, all) = self.stores.iter().map(|s| s.jobs()).fold(own.jobs(), |a, b| (a.0 + b.0, a.1 + b.1));
        (all != 0).then(|| cpu as f64 / all as f64)
    }
}
