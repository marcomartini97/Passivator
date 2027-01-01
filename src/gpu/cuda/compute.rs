//! GPU operations for a pass. Resident experts run on the device. CPU and staged GPU jobs share misses.
use crate::{
    basalt::MXFP8,
    engine::{
        gpu::Gpu,
        compute::{Activation, Attention, AttentionShape, Compute, DeltaWeights, OutputGate, Raw, Rope, State as Of, TAPS},
        latent::{LatentShape, Latents, Mixing},
        shelf::Kept,
        rows::{Places, Span},
    },
    experts::{
        Id,
        relay::{self, Relay},
        routed::{self, Experts, Form, Place, Routing, Stock},
        split::{Coordinator, HostBatch, HostPace, split},
        stores::{AWAY, Beside, ExpertStore},
        vram::{self, Limits, Vram},
    },
    quant::exl3::Exl3Slice,
    sys::pool::Held,
    gpu::cuda::{
        Bank, Block, Engine, Filters, LatentCache, Layer, Linear, Piece, Processor, Sampling, Spent, Staging, Team, Vector,
        relay::{Post, Slots},
        rows::{Convolution, DeltaProduct, RowCache, State, StreamGate, Streams, Table, Undo, Unit},
    },
};
use std::{
    cell::{Cell, RefCell},
    io::{self, Result},
    rc::Rc,
    time::Instant,
};

fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}

/// Tokens of a prompt that are read in one pass.
/// VRAM that stays free for the scratch of a short pass. Experts give way to a longer chunk (`Seat::need`), so more would only
/// keep some of them out while replies are written.
const RESERVE: usize = 192 << 20;
/// The first guess of what a pass needs for each row of a prompt.
const ROW: usize = 256 << 10;
/// From this many values on, only the rows that the CPU works on travel to it and back. They are known late, when the GPU is
/// at other work already, while all rows can go before that.
const SOME: usize = 4 << 20;
/// Experts copied to the GPU for one pass go through a block of this many slots, or of fewer when dense weights leave little VRAM.
const STAGED: usize = 16;
const FEW: usize = 6;
/// Bytes that the products of experts use at a time where memory is short. More rows take several turns, which is slower.
const PIECE: usize = 32 << 20;
/// VRAM that a chunk of a prompt leaves, as other programs may want some.
const LEFT: usize = 128 << 20;

#[derive(Clone, Copy)]
struct Slot {
    card: usize,
    block: usize,
    at: usize,
}
/// The blocks behind `experts::vram`. A shape is an expert's size in bytes.
/// Experts on their way into slots.
#[derive(Default)]
struct Late {
    copies: Option<super::exl3::Later>,
    ids: Vec<Id>,
}
/// What counts as free memory.
#[derive(Clone, Copy)]
enum Room {
    /// Also what the driver's pools hold without use.
    Any,
    /// Large buffers follow, so only memory in large pieces.
    Exact,
    /// Enough is free as soon as no more bytes than these are in use, as then everything has fitted before.
    Within(usize),
}
struct Card<'a> {
    /// Loads run beside the kernels, those of each GPU for itself. The experts get visible when these copies are over.
    late: Option<&'a mut [Late]>,
    room: Room,
    e: &'a Team,
    /// The GPU of each layer's experts, or `AWAY`.
    homes: &'a [usize],
    blocks: &'a mut Vec<Option<Block>>,
    all: &'a Experts,
    ahead: &'a RefCell<Ahead>,
}
/// What passes of a few rows need (`experts::relay`).
#[derive(Default)]
struct Ahead {
    /// By layer, `(card, table)` of slots that are up to date. None inside: this path cannot run the layer.
    slots: Vec<Option<(usize, Option<Slots>)>>,
    misses: Vec<usize>,
}
impl vram::Device for Card<'_> {
    type Slot = Slot;
    fn free(&self, card: usize) -> Result<usize> {
        Ok(match self.room {
            Room::Any => self.e.free(card, false)?,
            Room::Exact => self.e.free(card, true)?,
            Room::Within(most) => if self.e.engine(card).stats().live_bytes <= most { usize::MAX } else { 0 },
        })
    }
    fn add(&mut self, card: usize, shape: usize, n: usize) -> Option<Vec<Slot>> {
        let b = self.e.engine(card).block(shape.checked_mul(n)?).ok()?;
        self.blocks.push(Some(b));
        let block = self.blocks.len() - 1;
        Some((0..n).map(|i| Slot { card, block, at: i * shape }).collect())
    }
    fn remove(&mut self, card: usize, slots: &[Slot]) -> Result<()> {
        // They hold the blocks too.
        self.ahead.borrow_mut().slots.clear();
        for s in slots {
            self.blocks[s.block] = None;
        }
        // Frees are queued. The caller counts free bytes next, and would drop more blocks than it needs.
        self.e.engine(card).synchronize()
    }
    fn load(&mut self, s: Slot, (layer, e): Id) -> Result<()> {
        let held = self.all.fetch(layer, &[e], &[true])?;
        let b = self.blocks[s.block].as_ref().ok_or_else(|| bad("expert slot was freed"))?;
        let place = self.all.place(layer, e);
        let card = s.card;
        let gpu = self.e.engine(card);
        match &mut self.late {
            Some(late) => {
                let late = &mut late[card];
                late.ids.push((layer, e));
                let copies = RefCell::new(&mut late.copies);
                fill(&|at, held| gpu.fill_later(&mut copies.borrow_mut(), b, at, held), s.at, place, &held[0])?;
            }
            None => fill(&|at, held| gpu.fill_held(b, at, held), s.at, place, &held[0])?,
        }
        self.changed(layer);
        if card == self.homes[layer] {
            self.all.demote(layer, e);
        }
        Ok(())
    }
    fn unload(&mut self, _: Slot, (layer, _): Id, _: bool) -> Result<()> {
        self.changed(layer);
        // The file and the RAM cache still have it.
        Ok(())
    }
    fn trim(&mut self, card: usize) -> Result<()> {
        // The pools would only map the same memory again, for which the GPU waits.
        if matches!(self.room, Room::Within(_)) {
            return Ok(());
        }
        self.e.trim(card)
    }
}

impl Card<'_> {
    fn changed(&self, layer: usize) {
        if let Some(s) = self.ahead.borrow_mut().slots.get_mut(layer) {
            *s = None;
        }
    }
}
/// Copies an expert to `at`, as its place lays it out.
fn fill(put: &dyn Fn(usize, &Held) -> Result<()>, at: usize, p: &Place, held: &[Held]) -> Result<()> {
    for (from, held) in p.layout().0.iter().zip(held) {
        put(at + from, held)?;
    }
    Ok(())
}
/// An expert in VRAM, and the rows that use it with their weights.
type Job<'a> = (&'a Place, Block, usize, &'a [(u32, f32)]);

/// Measured costs of an expert that is not in VRAM.
#[derive(Clone, Copy)]
struct Pace {
    gpu: f64,
    /// Seconds of transfer hidden by previously queued GPU work.
    hidden: f64,
    setup: f64,
    /// Seconds to copy a byte.
    copy: f64,
    cpu: HostPace,
}

/// One outstanding sample. Reuse its events and only read them after completion.
struct Profile {
    ready: super::driver::Event,
    start: super::driver::Event,
    copied: super::driver::Event,
    launch: super::driver::Event,
    done: super::driver::Event,
    pending: Option<(usize, usize)>,
}
impl Profile {
    fn new(e: &Engine) -> Result<Self> {
        let timer = || e.0.timer();
        Ok(Self { ready: timer()?, start: timer()?, copied: timer()?, launch: timer()?, done: timer()?, pending: None })
    }
    fn poll(&mut self, pace: &Cell<Pace>) -> Result<()> {
        let Some((bytes, rows)) = self.pending else { return Ok(()) };
        if !self.done.over()? { return Ok(()); }
        let copy = self.start.seconds_to(&self.copied)?;
        let gpu = self.launch.seconds_to(&self.done)?;
        let delay = self.ready.seconds_to(&self.launch)?;
        let mut p = pace.get();
        let update = |old: f64, new: f64| if old == 0. { new } else { old * 0.9 + new * 0.1 };
        p.copy = update(p.copy, copy / bytes as f64);
        p.gpu = update(p.gpu, gpu / rows as f64);
        p.hidden = update(p.hidden, (copy - delay).max(0.));
        p.setup = update(p.setup, (delay - copy).max(0.));
        pace.set(p);
        self.pending = None;
        Ok(())
    }
}

/// What each GPU has for the experts on it.
struct Seat {
    card: usize,
    e: Engine,
    bias: RefCell<Vec<Option<Vector>>>,
    staging: RefCell<Option<Staging>>,
    /// Slots of a block of `staging`.
    staged: Cell<usize>,
    /// Bytes that this program can have in use here. 0 before anybody asked.
    whole: Cell<usize>,
    /// The relay stops before the GPU loses the letters.
    open: RefCell<Option<(Relay, Post)>>,
    coordinator: RefCell<Coordinator>,
    /// Bytes in use before the pass, and the most that a row of a prompt has needed so far.
    scratch: Cell<(usize, usize)>,
    late: RefCell<Late>,
    /// The longest chunk so far that found room, and the bytes in use before it.
    fits: Cell<(usize, usize)>,
    /// Bytes in use when a pass of a few rows last asked the driver for room, and how many such passes may still go by without.
    asked: Cell<(usize, u32)>,
    pace: Cell<Pace>,
    profile: RefCell<Option<Profile>>,
    /// Zeros to add to, for all layers.
    zeros: RefCell<Option<Vector>>,
}
impl Seat {
    fn new(card: usize, e: &Engine) -> Self {
        Self {
            card,
            e: e.clone(),
            bias: RefCell::default(),
            staging: RefCell::default(),
            staged: Cell::new(STAGED),
            whole: Cell::default(),
            open: RefCell::default(),
            coordinator: RefCell::default(),
            scratch: Cell::new((0, ROW)),
            late: RefCell::default(),
            fits: Cell::default(),
            asked: Cell::default(),
            pace: Cell::new(Pace { gpu: 0., hidden: 0., setup: 0., copy: 1e-10, cpu: HostPace::default() }),
            profile: RefCell::default(),
            zeros: RefCell::default(),
        }
    }
    /// At least `n` zeros, for `gather` to add to.
    fn zeros(&self, n: usize) -> Result<Vector> {
        let mut held = self.zeros.borrow_mut();
        if let Some(z) = held.as_ref().filter(|z| z.elements() >= n) {
            return Ok(z.clone());
        }
        let z = self.e.keep(&vec![0.0; n])?;
        *held = Some(z.clone());
        Ok(z)
    }
    /// What a chunk of `n` rows needs beside the bytes in use. More than measured, as the driver's pools have gaps.
    fn need(&self, n: usize) -> usize {
        RESERVE.max(chunk_bytes(n, self.scratch.get().1))
    }
    /// What has to be free for a chunk of `n` rows and how to count it. None while no more is in use than at a time when there
    /// was room: to ask the driver takes long, and to give back what its pools hold much longer.
    fn wants(&self, n: usize, driver_free: Option<usize>) -> Option<Room> {
        let used = self.e.stats().live_bytes;
        if n >= 32 {
            if driver_free.is_some_and(|free| free < self.need(n)) {
                return Some(Room::Exact);
            }
            let (rows, before) = self.fits.get();
            // A shorter chunk leaves room for more.
            let most = before + (rows * self.scratch.get().1).saturating_sub(self.need(n));
            return (n > rows || used > most).then_some(if n <= rows { Room::Within(most) } else { Room::Exact });
        }
        let (before, left) = self.asked.get();
        let known = left > 0 && used <= before;
        // Another program may have taken memory, so now and then it asks anyway.
        self.asked.set(if known { (before, left - 1) } else { (used, 64) });
        (!known).then_some(Room::Any)
    }
    /// A chunk of `n` rows found room.
    fn fitted(&self, n: usize) {
        let (before, row) = self.scratch.get();
        if (n, before) > self.fits.get() {
            self.fits.set((n, before));
        }
        // The first pass of some length replaces the guess. Subsequent passes adapt smoothly
        // both up and down so a transient spike or OOM bump never permanently crushes chunk size.
        if n >= 128 {
            let used = ((self.e.stats().peak_bytes.saturating_sub(before)).saturating_sub(ONCE) / n).clamp(16 << 10, 2 << 20);
            let target = used + used / 8;
            let next = if row == ROW || target > row { target } else { (row * 3 + target) / 4 };
            self.scratch.set((before, next));
        }
    }
}
use crate::engine::gpu::{ONCE, chunk_beside_experts, chunk_bytes};

pub struct Cuda {
    e: Team,
    seats: Vec<Seat>,
    /// The experts on GPUs of other backends.
    beside: Beside,
    /// The GPU of each layer's experts, or `AWAY`.
    homes: RefCell<Vec<usize>>,
    /// Most bytes of experts in the VRAM of each GPU.
    limit: usize,
    vram: RefCell<Option<Vram<Slot>>>,
    blocks: RefCell<Vec<Option<Block>>>,
    ahead: RefCell<Ahead>,
    #[cfg(test)]
    cpu_only: Cell<bool>,
    decisions: Cell<usize>,
    allocation: Cell<(usize, usize)>,
    streamed: Cell<bool>,
    /// Cosines and sines of the last few sets of positions, which the layers of a pass share.
    angles: crate::gpu::state::AngleCache<super::Device>,
}
impl Cuda {
    pub fn new(e: &Engine, limit: usize) -> Self {
        Self::on(Team::from(e.clone()), limit)
    }
    /// The same on several GPUs.
    pub fn on(e: Team, limit: usize) -> Self {
        Self {
            seats: (0..e.count()).map(|i| Seat::new(i, e.engine(i))).collect(),
            homes: RefCell::default(),
            beside: e.beside(limit),
            e,
            limit,
            vram: RefCell::default(),
            blocks: RefCell::default(),
            ahead: RefCell::default(),
            #[cfg(test)]
            cpu_only: Cell::default(),
            decisions: Cell::default(),
            allocation: Cell::default(),
            streamed: Cell::default(),
            angles: Default::default(),
        }
    }
    pub fn team(&self) -> &Team {
        &self.e
    }
    pub fn engine(&self) -> &Engine {
        &self.e
    }
    /// Experts in VRAM, and the slots for them.
    pub fn resident(&self) -> (usize, usize) {
        self.beside.usage(self)
    }
    /// Bytes of the slots for experts on each GPU.
    pub fn slots(&self) -> Vec<usize> {
        (0..self.seats.len()).map(|i| self.vram.borrow().as_ref().map_or(0, |v| v.bytes_on(i))).collect()
    }
    /// Experts that kernels do not see yet.
    fn late(&self) -> Vec<Late> {
        self.seats.iter().map(|_| Late::default()).collect()
    }
    /// All copies of `late` are queued.
    fn sent(&self, late: Vec<Late>) -> Result<()> {
        for (seat, late) in self.seats.iter().zip(late) {
            if let Some(copies) = &late.copies {
                copies.end(&seat.e)?;
            }
            *seat.late.borrow_mut() = late;
        }
        Ok(())
    }
    /// A row of angles for each position.
    fn angles(&self, rope: Rope, positions: Vec<[u32; 3]>) -> Result<Vector> {
        self.angles.get(&self.e, rope, positions)
    }
    /// `sum` plus the weighted results of the experts, in a few launches for any number of them.
    fn launch(e: &Engine, r: &Routing, jobs: &[Job], latent: &Vector, sum: &Vector) -> Result<Vector> {
        let rows = latent.elements() / r.latent;
        let ids = |on: &[(u32, f32)]| on.iter().map(|r| r.0).collect::<Vec<u32>>();
        let Some((first, ..)) = jobs.first() else {
            return Ok(sum.clone());
        };
        match first.form {
            Form::Exl3 { .. } => {
                let mut pieces = Vec::with_capacity(jobs.len());
                for (p, b, at, on) in jobs {
                    let Form::Exl3 { up, down } = &p.form else {
                        return Err(bad("experts of a layer in different formats"));
                    };
                    let of = |s: &Exl3Slice, cols, rows| {
                        Piece::within(b, [at + s.trellis_off, at + s.suh_off, at + s.svh_off], s.k2, cols, rows)
                    };
                    pieces.push((of(up, r.latent, r.width)?, of(down, r.width, r.latent)?, ids(on)));
                }
                let refs: Vec<_> = pieces.iter().map(|p| (&p.0, &p.1, p.2.as_slice())).collect();
                let mut sum = sum.clone();
                let mut pairs: Vec<_> = (0..rows).map(|_| Vec::with_capacity(r.used)).collect();
                Bank { cap: r.cap }.run(e, latent, rows as u32, &refs, |y, places| {
                    pairs.iter_mut().for_each(Vec::clear);
                    for (job, i, at) in places {
                        let (row, w) = jobs[job].3[i];
                        pairs[row as usize].push((at, w));
                    }
                    sum = e.gather(&y, &e.pairs(&pairs)?, &sum, r.latent as u32)?;
                    Ok(())
                })?;
                return Ok(sum);
            }
            Form::Gated { .. } | Form::Plain { .. } => {
                let (kinds, down) = first.form.kinds();
                // Without a gate, the capped activation takes its place.
                let (up, gate) = (kinds[kinds.len() - 1], (kinds.len() > 1).then(|| kinds[0]));
                // Two inputs of the last product, that product and its input take most memory.
                let most = (PIECE / (4 * (3 * r.width + r.latent))).max(super::ops::MANY as usize);
                if e.0.reserved() && jobs.iter().map(|j| j.3.len()).sum::<usize>() > most {
                    let (mut sum, mut some, mut left) = (sum.clone(), Vec::<Job>::new(), most);
                    for (p, b, at, on) in jobs {
                        let mut on = *on;
                        while !on.is_empty() {
                            let (now, rest) = on.split_at(on.len().min(left));
                            some.push((p, b.clone(), *at, now));
                            (on, left) = (rest, left - now.len());
                            if left == 0 {
                                sum = Self::launch(e, r, &some, latent, &sum)?;
                                some.clear();
                                left = most;
                            }
                        }
                    }
                    return Self::launch(e, r, &some, latent, &sum);
                }
                let mut units = Vec::with_capacity(jobs.len());
                for (p, b, start, on) in jobs {
                    if p.form.kinds() != (kinds.clone(), down) {
                        return Err(bad("experts of a layer in different formats"));
                    }
                    let runs = p.layout().0;
                    let n = runs.len();
                    units.push((Unit { block: b.clone(), at: [0, n - 2, n - 1].map(|i| start + runs[i]) }, ids(on)));
                }
                let y = e.units(&units, (gate, up, down), r.cap, r.latent as u32, r.width as u32, latent)?;
                // Made while the products run.
                let mut pairs = Table::new(rows, r.used);
                for (at, &(row, w)) in jobs.iter().flat_map(|j| j.3).enumerate() {
                    pairs.add(row as usize, at as u32, w)?;
                }
                e.gather(&y, &e.pair_table(&pairs)?, sum, r.latent as u32)
            }
        }
    }
    /// The router's bias of a layer, which stays in VRAM on `seat`. None if it has none.
    fn bias(&self, seat: &Seat, layers: usize, layer: usize, bias: &[f32]) -> Result<Option<Vector>> {
        if bias.is_empty() {
            return Ok(None);
        }
        let mut known = seat.bias.borrow_mut();
        known.resize_with(layers, || None);
        if known[layer].is_none() {
            known[layer] = Some(seat.e.keep(bias)?);
        }
        Ok(known[layer].clone())
    }
    /// Observed CPU fraction of nonresident decode jobs since opening the cache.
    pub fn cpu_frac(&self) -> Option<f64> {
        self.beside.cpu_frac(self)
    }
    fn account(&self, cpu: usize, staged: usize) {
        let (a, b) = self.allocation.get();
        self.allocation.set((a + cpu, b + cpu + staged));
    }
    fn costs(&self, seat: &Seat) -> Result<relay::Costs> {
        if let Some(profile) = seat.profile.borrow_mut().as_mut() {
            profile.poll(&seat.pace)?;
        }
        let p = seat.pace.get();
        let n = self.decisions.get().wrapping_add(1);
        self.decisions.set(n);
        Ok(relay::Costs { cpu: p.cpu.0[0], copy: p.copy, hidden: p.hidden, setup: p.setup, gpu: p.gpu, probe: n.is_multiple_of(64) })
    }

    /// The relay and host-routed passes share the same bounded staging ring.
    #[allow(clippy::too_many_arguments)]
    fn stage(&self, seat: &Seat, all: &Stock, layer: usize, latent: &Vector, copied: &[(usize, &[(u32, f32)])], resident: &[(usize, Job)], mut sum: Vector) -> Result<Vector> {
        let (e, rows) = (&seat.e, latent.elements() / all.routing.latent);
        let staging = seat.staging.borrow();
        let staging = staging.as_ref().ok_or_else(|| bad("no staging block"))?;
        let mut profile = seat.profile.borrow_mut();
        if !self.streamed.get() && rows <= relay::ROWS && profile.is_none() {
            *profile = Some(Profile::new(e)?);
        }
        for part in copied.chunks(seat.staged.get()) {
            let sample = profile.as_mut().filter(|p| rows <= relay::ROWS && p.pending.is_none());
            if let Some(p) = &sample { e.0.mark(&p.ready)?; }
            let ids: Vec<usize> = part.iter().map(|m| m.0).collect();
            let held = all.fetch(layer, &ids, &vec![rows < 32; ids.len()])?;
            let copy = |b: &Block, put: &dyn Fn(usize, &Held) -> Result<()>| {
                if let Some(p) = &sample { e.0.record(&p.start, true)?; }
                let (mut jobs, mut at) = (Vec::new(), 0);
                for ((id, rows), held) in part.iter().zip(&held) {
                    let p = all.place(layer, *id);
                    fill(put, at, p, held)?;
                    jobs.push((p, b.clone(), at, *rows));
                    at += p.layout().1;
                }
                if let Some(p) = &sample { e.0.record(&p.copied, true)?; }
                // A streamed row fits one staging block. Merge hits back in
                // expert order so residency cannot change the reduction order.
                for (index, job) in resident {
                    jobs.insert(*index, job.clone());
                }
                Ok(jobs)
            };
            sum = staging.turn(e, copy, |jobs: Vec<Job>| {
                if let Some(p) = &sample { e.0.mark(&p.launch)?; }
                Self::launch(e, &all.routing, &jobs, latent, &sum)
            })?;
            if let Some(p) = sample {
                e.0.mark(&p.done)?;
                p.pending = Some((ids.iter().map(|&id| all.place(layer, id).len()).sum(), part.iter().map(|m| m.1.len()).sum()));
            }
        }
        Ok(sum)
    }

    /// GPU lookup for a few rows. A layer with recent misses can return a staging
    /// plan while resident kernels and independent work are already queued.
    fn relayed(&self, seat: &Seat, all: &Experts, layer: usize, bias: &[f32], scores: &Vector, latent: &Vector, during: &mut dyn FnMut() -> Result<()>) -> Result<Option<Vector>> {
        let home = self.homes.borrow().get(layer).copied().unwrap_or(0);
        if home != seat.card && !(seat.card == 0 && home != AWAY && self.beside.peer_local(home, 1)) {
            return Ok(None);
        }
        let (r, rows) = (&all.routing, latent.elements() / all.routing.latent);
        let (vram, blocks, late) = (self.vram.borrow(), self.blocks.borrow(), seat.late.borrow());
        let gains = self.bias(seat, all.layers(), layer, bias)?;
        let ahead = &mut *self.ahead.borrow_mut();
        let Some(vram) = vram.as_ref().filter(|_| {
            rows <= relay::ROWS
                && (bias.is_empty() || r.gating != crate::experts::routed::Gating::Softmax)
        }) else {
            return Ok(None);
        };
        ahead.slots.resize_with(all.layers(), || None);
        ahead.misses.resize(all.layers(), 0);
        if !matches!(ahead.slots[layer], Some((c, _)) if c == seat.card) {
            let (kinds, down) = all.place(layer, 0).form.kinds();
            let same = (0..r.per_layer).all(|e| all.place(layer, e).form.kinds() == (kinds.clone(), down));
            let exl3 = (0..r.per_layer).all(|e| matches!(all.place(layer, e).form, Form::Exl3 { .. }));
            ahead.slots[layer] = Some((seat.card, if exl3 {
                let pieces = |e: usize| {
                    let Some(s) = vram.get_on(seat.card, (layer, e)).filter(|_| !late.ids.contains(&(layer, e))) else { return Ok(None) };
                    let (Some(b), Form::Exl3 { up, down }) = (blocks[s.block].as_ref(), &all.place(layer, e).form) else { return Ok(None) };
                    let of = |x: &Exl3Slice, cols, rows| Piece::within(b, [x.trellis_off, x.suh_off, x.svh_off].map(|i| s.at + i), x.k2, cols, rows);
                    Ok(Some((of(up, r.latent, r.width)?, of(down, r.width, r.latent)?)))
                };
                let at = (0..r.per_layer).map(pieces).collect::<Result<Vec<_>>>()?;
                seat.e.exl3_slots(&at, r.latent as u32, r.width as u32, r.used as u32)?
            } else if kinds.is_empty() || !same {
                None
            } else {
                let unit = |e: usize| {
                    let s = vram.get_on(seat.card, (layer, e)).filter(|_| !late.ids.contains(&(layer, e)))?;
                    let (runs, block) = (all.place(layer, e).layout().0, blocks[s.block].as_ref()?.clone());
                    Some(Unit { block, at: [0, runs.len() - 2, runs.len() - 1].map(|i| s.at + runs[i]) })
                };
                let at: Vec<_> = (0..r.per_layer).map(unit).collect();
                let gate = (kinds.len() > 1).then(|| kinds[0]);
                seat.e.slots(&at, (gate, kinds[kinds.len() - 1], down), r.latent as u32, r.width as u32, r.used as u32)?
            }));
        }
        let Some(slots) = ahead.slots[layer].as_ref().and_then(|(_, s)| s.as_ref()) else {
            return Ok(None);
        };
        let mut open = seat.open.borrow_mut();
        if open.is_none() {
            let relay = Relay::new(&all.stock)?;
            let post = seat.e.post(&relay)?;
            *open = Some((relay, post));
        }
        let Some((relay, post)) = &mut *open else { return Ok(None) };
        let (at, number) = relay.next(layer);
        // A hit-only layer never needs a host handoff. If the last miss
        // pattern predicts CPU-only work, stay asynchronous until the next probe.
        let adaptive = slots.partial && ahead.misses[layer] != 0;
        #[cfg(test)]
        let adaptive = adaptive && !self.cpu_only.get();
        let plan = if adaptive {
            let costs = self.costs(seat)?;
            let cpu = ahead.misses[layer] as f64 * (costs.cpu.0 + costs.cpu.1 * rows as f64);
            let first = costs.setup + costs.gpu + (all.place(layer, 0).len() as f64 * costs.copy).max(costs.hidden);
            (costs.probe || first < cpu).then(|| {
                let (tx, rx) = std::sync::mpsc::channel();
                ((costs, tx), rx)
            })
        } else { None };
        let (send, receive) = plan.unzip();
        let sent = move || relay.send(layer, rows, number, send);
        let stage = || {
            let Some(rx) = receive else { return Ok(None) };
            let batch: relay::Batch = rx.recv().map_err(|_| bad("expert relay dropped the staging plan"))?;
            if batch.is_empty() { return Ok(None); }
            let jobs: Vec<_> = batch.iter().map(|(id, rows)| (*id, rows.as_slice())).collect();
            self.stage(seat, all, layer, latent, &jobs, &[], seat.zeros(latent.elements())?).map(Some)
        };
        let how = (super::relay::gating_code(r.gating), r.scale, r.cap);
        seat.e.relayed(slots, post, (at, number), gains.as_ref(), how, scores, latent, sent, stage, during).map(Some)
    }
    /// Shows the experts that have arrived. With `wait`, all that are on their way.
    fn arrived(&self, wait: bool) -> Result<()> {
        for seat in &self.seats {
            let mut late = seat.late.borrow_mut();
            if late.copies.as_ref().map_or(Ok(false), |c| Ok::<_, io::Error>(wait || c.over()?))? {
                late.copies = None;
                let slots = &mut self.ahead.borrow_mut().slots;
                for (layer, _) in late.ids.drain(..) {
                    if let Some(s) = slots.get_mut(layer) {
                        *s = None;
                    }
                }
            }
        }
        Ok(())
    }
    /// What the relays have done since the last pass.
    fn caught_up(&self, all: &mut Experts) -> Result<()> {
        for seat in &self.seats {
            let Some(log) = seat.open.borrow().as_ref().map(|o| o.0.look()).transpose()? else { continue };
            self.account(log.jobs, log.staged);
            for (layer, n) in log.layers {
                self.ahead.borrow_mut().misses[layer] = n;
            }
            for (layer, rows, uses) in log.uses {
                all.usage.observe(layer, rows, uses);
            }
            if log.missed > 0 {
                let mut pace = seat.pace.get();
                pace.cpu.learn(0, log.jobs, log.missed, log.seconds);
                seat.pace.set(pace);
            }
        }
        Ok(())
    }
}

pub struct DeltaLayer {
    mix: Convolution,
    product: DeltaProduct,
}
impl DeltaLayer {
    fn run(&self, e: &Engine, x: &[Vector; 5], n: u32, spans: &[(Span, &[State])]) -> Result<Vector> {
        let [q, k, v, gate, ab] = x;
        let of = |i: usize| spans.iter().map(|(s, m)| (*s, &m[i])).collect::<Vec<_>>();
        let qkv = self.mix.forward(e, &[q, k, v], n, &of(0))?;
        self.product.forward(e, &qkv, gate, ab, &of(1))
    }
}
/// The history of the convolution, and the memory.
pub struct Memory {
    layer: Rc<DeltaLayer>,
    state: Undo<[Vector; 5]>,
}
pub struct History {
    taps: Rc<Convolution>,
    state: Undo<Vector>,
}
impl Compute for Cuda {
    type Row = Vector;
    type Mat = Linear;
    type Gate = StreamGate;
    type Streams = Streams;
    type Delta = Rc<DeltaLayer>;
    type Memory = Memory;
    type Cache = RowCache;
    type Latents = LatentCache;
    type Taps = Rc<Convolution>;
    type History = History;

    fn component(&self, name: &'static str) -> &'static str {
        self.e.component(name)
    }
    fn resident_bytes(&self, raw: &Raw) -> usize {
        match raw.kind {
            0 | 1 | 8 | 30 => raw.data.len(),
            _ => raw.data.len().saturating_mul(2),
        }
    }
    fn streamed_mat(&self, raw: &Raw) -> Result<Linear> {
        if self.e.count() == 1 && matches!(raw.kind, 0 | 1 | 8 | 30) {
            let t = crate::gguf::Tensor {
                name: String::new(), kind: raw.kind, dims: raw.dims.clone(),
                offset: 0, bytes: raw.data.len() as u64,
            };
            return Linear::new(self.e.load(&mut io::Cursor::new(&raw.data), &t)?);
        }
        self.mat(Raw { kind: raw.kind, dims: raw.dims.clone(), data: raw.data.clone() })
    }
    fn mat(&self, mut raw: Raw) -> Result<Linear> {
        // A transposed Q8_0 block is one physical row. Splitting those
        // rows arbitrarily would split the reduction of an output.
        if raw.kind == 8 && raw.dims.first() == Some(&32) {
            return Linear::new(self.e.engine(0).matrix(raw.kind, raw.dims, raw.data)?);
        }
        if raw.kind == MXFP8 {
            // Exact: BF16 has more bits for both the exponent and the fraction.
            let half = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
            raw = Raw { kind: 30, data: raw.floats()?.into_iter().flat_map(half).collect(), dims: raw.dims };
        }
        self.e.matrix(raw.native()?)
    }
    fn head_mat(&self, raw: Raw, heads: usize) -> Result<Linear> {
        if raw.kind != 8 || raw.dims.len() != 2 || heads == 0 || !raw.dims[1].is_multiple_of(heads as u64) {
            return Err(bad("expected Q8_0 matrices of heads"));
        }
        // On one GPU, as a head is too little to split.
        Linear::new(self.e.engine(0).matrix(raw.kind, raw.dims, raw.data)?)
    }
    fn mul_heads(&self, m: &Linear, x: &Vector, heads: usize, apart: usize) -> Result<Vector> {
        let (w, per) = (m.plain().ok_or_else(|| bad("expected plain matrices of heads"))?, heads * apart);
        if per == 0 || !x.elements().is_multiple_of(per) {
            return Err(bad("vectors do not fit their heads"));
        }
        let rows = x.elements() / per;
        let out = self.e.output(rows * m.output_width())?;
        self.e.0.run(super::ops::Op::HeadProducts { w, x: &x.0, out: &out.0, heads: heads as u32, apart: apart as u32, rows: rows as u32 })?;
        Ok(out)
    }
    fn size(&self, x: &Vector) -> usize {
        x.elements()
    }
    fn row(&self, x: &[f32]) -> Result<Vector> {
        self.e.upload(x)
    }
    fn packed_row(&self, raw: Raw) -> Result<Vector> {
        if !matches!(raw.dims.as_slice(), [width, 1] if *width > 0) || !super::readable(raw.kind) {
            return Err(bad("expected one packed row"));
        }
        let t = crate::gguf::Tensor {
            name: String::new(), kind: raw.kind, dims: raw.dims,
            offset: 0, bytes: raw.data.len() as u64,
        };
        let weight = self.e.load(&mut io::Cursor::new(raw.data), &t)?;
        Linear::new(weight)?.embedding(&self.e, 0)
    }
    fn best(&self, scores: &Vector) -> Result<u32> {
        self.e.sample(scores, Sampling::default())
    }
    fn best_rows(&self, scores: &Vector, n: usize) -> Result<Vec<u32>> {
        if n == 0 {
            return Ok(vec![]);
        }
        let width = scores.elements() / n;
        let parts: Vec<Vector> = (0..n).map(|i| self.e.part(scores, i * width, width)).collect::<Result<_>>()?;
        let reqs: Vec<_> = parts.iter().map(|p| (p, Sampling::default())).collect();
        self.e.sample_each(&reqs)
    }
    fn host(&self, x: &Vector) -> Result<Vec<f32>> {
        self.e.download(x)
    }
    fn part(&self, x: &Vector, from: usize, n: usize) -> Result<Vector> {
        self.e.part(x, from, n)
    }
    fn put(&self, to: &mut Vector, at: usize, x: &Vector) -> Result<()> {
        self.e.0.copy_part(&to.0, 4 * at, &x.0, 0, 4 * x.elements())
    }
    fn join(&self, parts: &[Vector]) -> Result<Vector> {
        self.e.join(parts)
    }
    fn mul_transposed_q8(&self, m: &Linear, x: &Vector) -> Result<Vector> {
        let w = m.plain().ok_or_else(|| bad("expected one Q8_0 block matrix"))?;
        let n = x.elements();
        if w.kind != 8 || m.input_width() != 32 || n == 0 || !m.output_width().is_multiple_of(n) {
            return Err(bad("invalid transposed projection"));
        }
        let out = self.e.output(m.output_width() / n * 32)?;
        let width = u32::try_from(n).map_err(io::Error::other)?;
        self.e.0.run(super::ops::Op::TransposedQ8 {
            w, x: &x.0, y: &out.0, width,
        })?;
        Ok(out)
    }
    fn mul(&self, m: &Linear, x: &Vector) -> Result<Vector> {
        m.forward(&self.e, x)
    }
    fn mul_each<const N: usize>(&self, m: [&Linear; N], x: &Vector) -> Result<[Vector; N]> {
        Linear::forward_each(&m, &self.e, x)?.try_into().map_err(|_| bad("a product is missing"))
    }
    fn mul_capped(&self, m: &Linear, x: &Vector, cap: f32) -> Result<Vector> {
        m.forward_capped(&self.e, x, cap)
    }
    fn rms_norm(&self, x: &Vector, gain: &Vector, eps: f32) -> Result<Vector> {
        self.e.rms_norm(x, gain, eps)
    }
    fn layer_norm(&self, x: &Vector, gain: &Vector, bias: &Vector, eps: f32) -> Result<Vector> {
        self.e.layer_norm(x, gain, bias, eps)
    }
    fn times(&self, a: &Vector, b: &Vector) -> Result<Vector> {
        self.e.hadamard(a, b)
    }
    fn add(&self, a: &Vector, b: &Vector) -> Result<Vector> {
        self.e.add(a, b)
    }
    fn swiglu(&self, gate: &Vector, up: &Vector) -> Result<Vector> {
        self.e.swiglu(gate, up)
    }

    fn gate(&self, factors: &[f32]) -> Result<StreamGate> {
        self.e.stream_gate(factors)
    }
    fn streams(&self, x: &Vector, n: usize) -> Result<Streams> {
        Streams::repeat(&self.e, x, n)
    }
    fn read(&self, s: &Streams, g: &StreamGate) -> Result<Vector> {
        self.e.read_streams(s.state(&self.e)?, g)
    }
    fn write(&self, s: &mut Streams, g: &StreamGate, update: &Vector) -> Result<()> {
        self.e.write_streams(s.state(&self.e)?, g, update)
    }
    fn norm_streams(&self, s: &Streams, gain: &Vector, eps: f32) -> Result<Vector> {
        s.norm(&self.e, gain, eps)
    }
    fn stream_rows(&self, s: &Streams, width: usize) -> Result<Vector> {
        s.to_rows(&self.e, width)
    }
    fn from_rows(&self, x: &Vector, n: usize, width: usize) -> Result<Streams> {
        Streams::from_rows(&self.e, x, n, width)
    }
    fn gated_mean(&self, x: &Vector, gates: &Vector, n: usize, width: usize) -> Result<Vector> {
        Streams::gated_mean(&self.e, x, gates, n, width)
    }
    fn gated_read(&self, x: &Vector, low: &Vector, how: Activation, up: &Linear, n: usize, width: usize) -> Result<Vector> {
        if let Some(w) = up.plain()
            && let Some(y) = Streams::gated_read(&self.e, x, low, how, w, n)?
        {
            return Ok(y);
        }
        self.gated_mean(x, &self.mul(up, &self.activate(low, how)?)?, n, width)
    }
    fn write_each(&self, s: &mut Streams, strengths: &Vector, how: Activation, update: &Vector) -> Result<()> {
        s.write_each(&self.e, strengths, how, update)
    }
    fn mixed_read(&self, s: &mut Streams, m: &Mixing<Vector>) -> Result<(Vector, Option<Vector>)> {
        s.mixed_read(&self.e, m)
    }
    fn write_plain(&self, s: &mut Streams, strengths: &Vector, update: &Vector) -> Result<()> {
        s.write_plain(&self.e, strengths, update)
    }
    fn write_all(&self, s: &mut Streams, update: &Vector, width: usize) -> Result<()> {
        s.add_rows(&self.e, update, width)
    }
    fn sinkhorn_prepare(
        &self,
        s: &Streams,
        raw: &Vector,
        base: &Vector,
        scale: &Vector,
        gain: &Vector,
        iters: usize,
        eps: f32,
        sinkhorn_eps: f32,
    ) -> Result<(Vector, Vector)> {
        s.sinkhorn_prepare(&self.e, raw, base, scale, gain, iters, eps, sinkhorn_eps)
    }
    fn sinkhorn_apply(&self, s: &mut Streams, factors: &Vector, y: &Vector) -> Result<()> {
        s.sinkhorn_apply(&self.e, factors, y)
    }
    fn matched(&self, q: &Vector, k: &Vector, value: &Vector, n: usize, width: usize) -> Result<Vector> {
        Streams::matched(&self.e, q, k, value, n, width)
    }
    fn activate(&self, x: &Vector, a: Activation) -> Result<Vector> {
        self.e.activate(x, a)
    }
    fn gated(&self, x: &Vector, gate: &Vector, _: usize) -> Result<Vector> {
        self.e.gated(None, x, gate)
    }
    fn add_gated(&self, base: &Vector, x: &Vector, gate: &Vector, _: usize) -> Result<Vector> {
        self.e.gated(Some(base), x, gate)
    }
    fn rotate(&self, x: &Vector, width: usize, rope: Rope, at: &[[u32; 3]]) -> Result<Vector> {
        self.e.rotate(x, &self.angles(rope, at.to_vec())?, width, at.len())
    }
    fn norm_turn(&self, x: &Vector, gain: Option<(&Vector, f32)>, width: usize, still: usize, rope: Rope, at: &[[u32; 3]]) -> Result<Vector> {
        let (all, out) = (x.elements(), self.e.output(x.elements())?);
        if width == 0 || at.is_empty() || !all.is_multiple_of(at.len() * width) || still + rope.dims as usize != width {
            return Err(bad("vectors do not fit their positions"));
        }
        let (gain, eps) = gain.map_or((None, 0.), |(g, eps)| (Some(&*g.0), eps));
        self.e.0.run(super::ops::Op::LatentRows {
            x: &x.0, gain, angles: &self.angles(rope, at.to_vec())?.0, out: &out.0, width: width as u32, still: still as u32,
            each: (all / at.len() / width) as u32, rows: at.len() as u32, eps,
        })?;
        Ok(out)
    }
    fn latents(&self, s: &LatentShape, capacity: u32) -> Result<LatentCache> {
        LatentCache::new(&self.e, s, capacity)
    }
    fn grow_latents(&self, c: &mut LatentCache, capacity: u32) -> Result<()> {
        c.grow(&self.e, capacity)
    }
    fn copy_latents(&self, c: &LatentCache) -> Result<Option<LatentCache>> {
        c.copy(&self.e)
    }
    fn copy_cache(&self, c: &RowCache) -> Result<Option<RowCache>> {
        c.copy(&self.e)
    }
    fn attend_latents(&self, s: &LatentShape, x: Latents<Vector>, at: &[[u32; 3]], on: &mut [(Span, Places, &mut LatentCache)]) -> Result<Vector> {
        let (out, turns) = (self.e.output(at.len() * (s.heads * s.latent) as usize)?, self.angles(x.rope, at.to_vec())?);
        let (ratio, rope) = (s.index.map_or(1, |i| i.ratio), x.index.as_ref().map(|i| i.pool.rope));
        for (span, places, c) in on.iter_mut() {
            let angles = |first: u32, n: u32| {
                let rope = rope.ok_or_else(|| bad("index keys without positions"))?;
                self.angles(rope, (first..first + n).map(|k| places.of(k * ratio)).collect())
            };
            c.attend(&self.e, *span, &x, &turns, &angles, &out)?;
        }
        Ok(out)
    }

    fn taps(&self, w: &[f32], count: usize, apart: usize, silu: bool) -> Result<Rc<Convolution>> {
        Ok(Rc::new(Convolution { taps: self.e.upload(w)?, count: count as u32, apart: apart as u32, silu }))
    }
    fn history(&self, w: &Rc<Convolution>) -> Result<History> {
        Ok(History { taps: w.clone(), state: Undo::new(vec![w.history(&self.e)?]) })
    }
    fn convolve(&self, w: &Rc<Convolution>, x: &Vector, on: &mut [(Span, &mut History)]) -> Result<Vector> {
        let n: u32 = on.iter().map(|(s, _)| s.rows).sum();
        on.iter_mut().for_each(|(s, h)| h.state.record(|| x.clone(), *s, n));
        let spans: Vec<_> = on.iter().map(|(s, h)| (*s, &h.state.now()[0])).collect();
        w.forward(&self.e, &[x], n, &spans)?.pop().ok_or_else(|| bad("empty convolution"))
    }

    fn delta(&self, w: DeltaWeights) -> Result<Rc<DeltaLayer>> {
        let up = |x: &[f32]| self.e.upload(x);
        let mix = Convolution { taps: up(&w.taps)?, count: TAPS as u32, apart: 1, silu: true };
        let product = DeltaProduct {
            shape: w.shape,
            key_heads: w.key_heads,
            late: w.gate == OutputGate::Sigmoid,
            decay: up(&w.decay)?,
            norm: up(&w.norm)?,
            epsilon: w.eps,
        };
        Ok(Rc::new(DeltaLayer { mix, product }))
    }
    fn memory(&self, l: &Rc<DeltaLayer>) -> Result<Memory> {
        let state = vec![l.mix.history(&self.e)?, self.e.state(l.product.state_elements())?];
        Ok(Memory { layer: l.clone(), state: Undo::new(state) })
    }
    fn delta_product(&self, l: &Rc<DeltaLayer>, x: [Vector; 5], n: u32, on: &mut [(Span, &mut Memory)]) -> Result<Vector> {
        on.iter_mut().for_each(|(s, m)| m.state.record(|| x.clone(), *s, n));
        let spans: Vec<_> = on.iter().map(|(s, m)| (*s, m.state.now())).collect();
        l.run(&self.e, &x, n, &spans)
    }

    fn begin(&self, m: Of<Self>, undoable: bool) -> Result<()> {
        match m {
            Of::Delta(m) => m.state.begin(&self.e, undoable),
            Of::Attention(c) => c.begin(&self.e),
            Of::Latent(c) => c.begin(&self.e),
            Of::History(h) => h.state.begin(&self.e, undoable),
        }
    }
    fn undo(&self, m: Of<Self>, tokens: usize, keep: usize) -> Result<()> {
        let e = &self.e;
        match m {
            Of::Delta(Memory { layer, state }) => {
                state.undo(e, keep as u32, |x, n, span, now| layer.run(e, x, n, &[(span, now)]).map(drop))
            }
            Of::Attention(c) => c.truncate(tokens as u32),
            Of::Latent(c) => c.truncate(tokens as u32),
            Of::History(History { taps, state }) => {
                state.undo(e, keep as u32, |x, n, span, now| taps.forward(e, &[x], n, &[(span, &now[0])]).map(drop))
            }
        }
    }
    fn copy_memory(&self, m: &Memory) -> Result<Memory> {
        Ok(Memory { layer: m.layer.clone(), state: m.state.duplicate(&self.e)? })
    }
    fn copy_history(&self, h: &History) -> Result<History> {
        Ok(History { taps: h.taps.clone(), state: h.state.duplicate(&self.e)? })
    }
    fn save(&self, m: Of<Self>) -> Result<Kept> {
        match m {
            Of::Delta(m) => m.state.save(&self.e),
            Of::Attention(c) => c.save(&self.e),
            Of::Latent(c) => c.save(&self.e),
            Of::History(h) => h.state.save(&self.e),
        }
    }
    fn load(&self, m: Of<Self>, p: &Kept, tokens: u32) -> Result<()> {
        match m {
            Of::Delta(m) => m.state.load(&self.e, p),
            Of::Attention(c) => c.load(&self.e, p, tokens),
            Of::Latent(c) => c.load(&self.e, p, tokens),
            Of::History(h) => h.state.load(&self.e, p),
        }
    }
    fn hold(&self, c: &mut RowCache, on: bool) {
        c.hold(on);
    }

    fn cache(&self, s: &AttentionShape, capacity: u32) -> Result<RowCache> {
        RowCache::new(&self.e, s, capacity)
    }
    fn short(&self) -> bool {
        self.beside.short(self)
    }
    fn most(&self) -> usize {
        self.beside.most(self)
    }
    fn taken(&self) -> usize {
        self.e.stats().live_bytes
    }
    fn grow(&self, c: &mut RowCache, capacity: u32) -> Result<()> {
        c.grow(&self.e, capacity)
    }
    fn attend(&self, s: &AttentionShape, x: Attention<Vector>, on: &mut [(Span, u32, Places, &mut RowCache)]) -> Result<Vector> {
        let out = self.e.vector(x.q.elements())?;
        let rope = x.index.as_ref().and_then(|i| i.pool).map(|p| p.rope);
        let angles = |places: &Places, first: u32, n: u32| {
            let rope = rope.ok_or_else(|| bad("index keys without positions"))?;
            self.angles(rope, (first..first + n).map(|k| places.of(k * s.index_ratio)).collect())
        };
        if RowCache::attend_together(&self.e, on, &x, &angles, &out)? {
            return Ok(out);
        }
        for (span, _, places, c) in on.iter_mut() {
            c.attend(&self.e, *span, &x, &|first, n| angles(places, first, n), &out)?;
        }
        Ok(out)
    }

    fn experts(&self, all: &mut Experts, layer: usize, bias: &[f32], scores: &Vector, latent: &Vector, during: &mut dyn FnMut() -> Result<()>) -> Result<Vector> {
        let rows = latent.elements() / all.routing.latent;
        if let Some(other) = self.beside.of(layer, rows) {
            if let Some(n) = self.beside.prefix(layer, rows) {
                return crate::gpu::team::split_prompt(self.engine(), &self.beside, other, all, layer, bias, scores, latent, n,
                    |all, s, x| self.experts_on(&self.seats[0], all, layer, bias, s, x, during));
            }
            // The mixer and the shared expert run here meanwhile.
            let (scores, latent) = (self.e.read_later(scores)?, self.e.read_later(latent)?);
            during()?;
            return self.e.upload(&other.run(all, layer, bias, &scores.wait()?, &latent.wait()?)?);
        }
        let home = self.homes.borrow().get(layer).copied().unwrap_or(0);
        if home == 0 || home == AWAY || self.beside.peer_local(home, rows) {
            return self.experts_on(&self.seats[0], all, layer, bias, scores, latent, during);
        }
        let seat = &self.seats[home];
        if let Some(n) = self.beside.peer_prefix(home, rows) {
            // Route once on the lead GPU (overlapped with `during`) so `scores` never crosses
            // the peer link and the peer GPU launches its resident experts 100% asynchronously.
            let (picks, counted) = self.route_on(&self.seats[0], all, layer, bias, scores, rows, during)?;
            if !counted {
                routed::count(&mut all.usage, layer, rows, &picks);
            }
            let (head_picks, tail_picks) = routed::split_picks(&picks, n);
            return self.e.visit_split_latent(
                home, &self.beside, all, latent, n,
                |all, x| self.experts_with_picks(seat, all, layer, &x, &head_picks, None, true),
                |all, x| self.experts_with_picks(&self.seats[0], all, layer, &x, &tail_picks, None, true),
            );
        }
        self.e.visit(home, [scores, latent], latent.elements(), |[scores, latent]| {
            self.experts_on(seat, all, layer, bias, &scores, &latent, during)
        })
    }

    fn room(&self, all: &Experts, bytes: usize) -> Result<()> {
        ExpertStore::room(self, all, bytes)
    }
    fn make_room(&self, all: &mut Experts, n: usize) -> Result<()> {
        self.beside.make_room(self, all, n)
    }
    fn place_streamed(&self, all: &mut Experts, budget: usize) -> Result<usize> {
        // Every token uses the dense weights. Keep most space for them,
        // and stage selected experts without prefetching the file.
        let slots = (budget / 8).min(256 << 20).min(self.limit);
        self.beside.open(self, all, slots, true)?;
        Ok(budget - slots)
    }
    fn place(&self, all: &mut Experts, n: usize) -> Result<()> {
        if n == 0 { self.beside.open(self, all, self.limit, false) } else { self.beside.follow(self, all, n) }
    }
}

impl ExpertStore for Cuda {
    fn trial(&self, card: usize, limit: usize) -> Box<dyn ExpertStore> {
        Box::new(Self::new(self.e.engine(card), limit))
    }
    fn time_layer(&self, card: usize, all: &mut Experts, layer: usize, limit: usize) -> Result<Option<[f64; 2]>> {
        const PROMPT: usize = 512;
        let r = all.routing;
        let trial = Self::new(self.e.engine(card), limit);
        let mut at = vec![AWAY; all.layers()];
        at[layer] = 0;
        trial.open(all, limit, at)?;
        for _ in 0..32 {
            if (0..r.per_layer).all(|e| trial.has((layer, e))) {
                break;
            }
            let before = (0..r.per_layer).filter(|&e| trial.has((layer, e))).count();
            trial.fill(all)?;
            let after = (0..r.per_layer).filter(|&e| trial.has((layer, e))).count();
            if after == before {
                break;
            }
        }
        if !(0..r.per_layer).all(|e| trial.has((layer, e))) {
            return Ok(None);
        }
        let mut times = [0.; 2];
        // Run the prompt batch first so GPUs boost out of idle clocks before timing one token.
        for (slot, rows) in [(1, PROMPT), (0, 1)] {
            let input = vec![0.5f32; rows * r.latent];
            let scores: Vec<_> = (0..rows * r.per_layer).map(|i| {
                let rank = (i % r.per_layer + (i / r.per_layer) * r.used) % r.per_layer;
                rank as f32 / r.per_layer as f32
            }).collect();
            let (q0, x0) = (self.e.upload(&scores)?, self.e.upload(&input)?);
            let mut samples = [0.; 3];
            for i in 0..=samples.len() {
                let start = Instant::now();
                if card == 0 {
                    let _y = trial.experts_on(&trial.seats[0], all, layer, &[], &q0, &x0, &mut || Ok(()))?;
                    self.e.synchronize()?;
                } else {
                    let _y = self.e.visit(card, [&q0, &x0], x0.elements(), |[qp, xp]| {
                        trial.experts_on(&trial.seats[0], all, layer, &[], &qp, &xp, &mut || Ok(()))
                    })?;
                    self.e.synchronize()?;
                }
                let seconds = start.elapsed().as_secs_f64();
                trial.observe(all, rows)?;
                if i > 0 { samples[i - 1] = seconds; }
            }
            samples.sort_by(f64::total_cmp);
            times[slot] = samples[1];
        }
        Ok(Some(times))
    }
    fn time_miss(&self, all: &mut Experts, layer: usize) -> Result<Option<f64>> {
        const PROMPT: usize = 512;
        let r = all.routing;
        let largest = all.ids().map(|(_, p)| p.layout().1).max().unwrap_or(0);
        if largest == 0 {
            return Ok(None);
        }
        let trial = Self::new(self.e.engine(0), 0);
        trial.seats[0].pace.set(self.seats[0].pace.get());
        *trial.seats[0].staging.borrow_mut() = Some(Staging::new(&trial.seats[0].e, largest * FEW)?);
        trial.seats[0].staged.set(FEW);
        trial.open(all, 0, vec![0; all.layers()])?;
        let input = vec![0.5f32; PROMPT * r.latent];
        let scores: Vec<_> = (0..PROMPT * r.per_layer).map(|i| {
            let rank = (i % r.per_layer + (i / r.per_layer) * r.used) % r.per_layer;
            rank as f32 / r.per_layer as f32
        }).collect();
        let (q0, x0) = (self.e.upload(&scores)?, self.e.upload(&input)?);
        let mut best = f64::INFINITY;
        for iter in 0..2 {
            let start = Instant::now();
            let _y = trial.experts_on(&trial.seats[0], all, layer, &[], &q0, &x0, &mut || Ok(()))?;
            self.e.synchronize()?;
            let secs = start.elapsed().as_secs_f64();
            if iter > 0 {
                best = best.min(secs);
            }
        }
        Ok(best.is_finite().then_some(best))
    }
    fn prompt_room(&self) -> Option<(usize, usize)> {
        let seat = self.seats.first()?;
        let whole = seat.whole.get();
        if whole == 0 {
            return None;
        }
        let live = seat.e.stats().live_bytes;
        let experts = self.vram.borrow().as_ref().map_or(0, |v| v.bytes_on(0));
        let logical = whole.saturating_sub(live.saturating_sub(experts));
        // Account for actual driver free VRAM (pool fragmentation, draft buffers, external load).
        let actual = self.e.free(0, false).ok().map_or(logical, |free| free.saturating_add(experts));
        let shared = logical.min(actual).saturating_sub(RESERVE + LEFT);
        Some((shared, seat.scratch.get().1))
    }
    fn measure(&self, all: &mut Experts, limit: usize, streamed: bool) -> Result<Vec<usize>> {
        let largest = all.ids().map(|(_, p)| p.layout().1).max().unwrap_or(0);
        self.streamed.set(streamed && all.routing.used <= STAGED);
        if !self.streamed.get() {
            // How fast copies to each GPU are, from one page-locked staging block (matching real expert RAM).
            for seat in &self.seats {
                let len = largest * STAGED;
                let e = &seat.e;
                let pinned = match e.locked_memory(len)(len) {
                    crate::sys::pool::Supply::Now(mem) => Some(mem),
                    _ => None,
                };
                let fallback = if pinned.is_none() { vec![0u8; len] } else { vec![] };
                let data = pinned.as_ref().map_or(fallback.as_slice(), |m| m.bytes());
                let b = e.block(data.len())?;
                e.fill(&b, 0, data)?;
                e.synchronize()?;
                let t = Instant::now();
                e.fill(&b, 0, data)?;
                e.synchronize()?;
                let mut pace = seat.pace.get();
                pace.copy = t.elapsed().as_secs_f64() / data.len() as f64;
                seat.pace.set(pace);
            }
            let cpu = HostPace::measure(all)?;
            self.seats.iter().for_each(|s| s.pace.set(Pace { cpu, ..s.pace.get() }));
        }
        // Only now, as it keeps the driver busy for a while and would spoil these times. The rest of the system keeps a quarter
        // of what is free for sure.
        let free = crate::cpu::memory::available_ram().unwrap_or(0) as usize;
        all.memory_from(&self.e.locked_memory(free / 4 * 3));
        self.seats.iter().enumerate().map(|(i, seat)| {
            seat.e.synchronize()?;
            let free = self.e.free(i, false)?;
            seat.whole.set(free + seat.e.stats().live_bytes);
            seat.staged.set(if self.streamed.get() || free > 2 * RESERVE { STAGED } else { FEW });
            *seat.staging.borrow_mut() = Some(Staging::new(&seat.e, largest * seat.staged.get())?);
            // The copies of another stream need memory that is surely there.
            seat.e.synchronize()?;
            let free = self.e.free(i, false)?.saturating_sub(RESERVE).min(limit);
            Ok(if self.e.takes_experts(i) { free } else { 0 })
        }).collect()
    }
    fn reads(&self, all: &Experts) -> Vec<usize> {
        all.bytes(|_| true)
    }
    fn open(&self, all: &Experts, limit: usize, homes: Vec<usize>) -> Result<()> {
        self.allocation.set((0, 0));
        let mut blocks = self.blocks.borrow_mut();
        let card = Card { late: None, room: Room::Any, e: &self.e, homes: &homes, blocks: &mut blocks, all, ahead: &self.ahead };
        let lead_takes = self.e.takes_experts(0);
        let mut places = Vec::new();
        for (id, p) in all.ids() {
            let home = homes[id.0];
            if home == AWAY {
                continue;
            }
            let bytes = p.layout().1;
            places.push((id, vram::Place { card: home, shape: bytes, bytes }));
            // When a slower peer is bypassed on short passes, let the lead GPU also cache
            // its hottest experts so decode hits fast VRAM across all layers.
            if home > 0 && lead_takes && self.beside.peer_local(home, 1) {
                places.push((id, vram::Place { card: 0, shape: bytes, bytes }));
            }
        }
        *self.vram.borrow_mut() = Vram::new(&card, places, Limits { reserve: RESERVE, promised: 0, card: limit })?;
        *self.homes.borrow_mut() = homes;
        Ok(())
    }
    fn fill(&self, all: &Experts) -> Result<()> {
        let Some(v) = &mut *self.vram.borrow_mut() else { return Ok(()) };
        let mut card = Card { late: None, room: Room::Any, e: &self.e, homes: &self.homes.borrow(), blocks: &mut self.blocks.borrow_mut(), all, ahead: &self.ahead };
        v.place(&mut card, &all.usage, usize::MAX, usize::MAX, true)
    }
    fn has(&self, id: Id) -> bool {
        self.vram.borrow().as_ref().is_some_and(|v| v.get(id).is_some())
    }
    fn make_room(&self, all: &Experts, n: usize) -> Result<()> {
        // Only a block that no copy goes to can give its memory back.
        self.arrived(n >= 32)?;
        for (i, seat) in self.seats.iter().enumerate() {
            let driver_free = if n >= 32 { self.e.free(i, false).ok() } else { None };
            if let Some(room) = seat.wants(n, driver_free) && let Some(v) = &mut *self.vram.borrow_mut() {
                let mut card = Card { late: None, room, e: &self.e, homes: &self.homes.borrow(), blocks: &mut self.blocks.borrow_mut(), all, ahead: &self.ahead };
                v.make_room(&mut card, &all.usage, i, n)?;
                if n >= 32 {
                    // Only the lead GPU holds full-model activations and KV scratch; peer GPUs only run
                    // one expert layer at a time, so reserve proportional expert-layer scratch instead of full-model scratch.
                    let need = if i == 0 { seat.need(n) } else { RESERVE.max(n * (128 << 10)) };
                    v.shrink(&mut card, &all.usage, i, need)?;
                }
            }
            if n >= 32 && self.vram.borrow().as_ref().is_none_or(|v| v.bytes_on(i) < RESERVE) {
                seat.e.0.reserve(LEFT)?;
            }
            seat.scratch.set((seat.e.0.watch(), seat.scratch.get().1));
        }
        Ok(())
    }
    fn observe(&self, all: &mut Experts, n: usize) -> Result<()> {
        self.caught_up(all)?;
        if n >= 32 {
            self.seats.iter().for_each(|s| s.fitted(n));
        }
        Ok(())
    }
    fn follow(&self, all: &Experts, n: usize) -> Result<()> {
        self.arrived(true)?;
        if let Some(v) = &mut *self.vram.borrow_mut() {
            // A long prompt took slots away. Tokens after it bring them back, as many as one call fills.
            let mut late = self.late();
            let beside = (n < 32).then_some(&mut late[..]);
            let mut card = Card { late: beside, room: Room::Any, e: &self.e, homes: &self.homes.borrow(), blocks: &mut self.blocks.borrow_mut(), all, ahead: &self.ahead };
            v.place(&mut card, &all.usage, v.swaps_after(n), if n >= 32 { 2 } else { 16 }, false)?;
            self.sent(late)?;
        }
        Ok(())
    }
    /// Of the first GPU.
    fn room(&self, all: &Experts, bytes: usize) -> Result<()> {
        self.arrived(true)?;
        if let Some(v) = &mut *self.vram.borrow_mut() {
            let mut card = Card { late: None, room: Room::Exact, e: &self.e, homes: &self.homes.borrow(), blocks: &mut self.blocks.borrow_mut(), all, ahead: &self.ahead };
            v.shrink(&mut card, &all.usage, 0, bytes.saturating_add(RESERVE))?;
        }
        Ok(())
    }
    fn short(&self) -> bool {
        let vram = self.vram.borrow();
        let Some(seat) = self.seats.first() else { return false };
        let (before, row) = seat.scratch.get();
        // Bump scratch estimate (capped at 4 MiB/row so it never overflows or permanently locks chunk size)
        // and immediately release pooled CUDA memory back to the driver.
        let bumped = ((row / 2).saturating_mul(3).max(row.saturating_add(1))).min(4 << 20);
        seat.scratch.set((before, bumped));
        seat.fits.set((0, 0));
        seat.asked.set((0, 0));
        let _ = self.e.trim(0);
        // Only retry if the lead GPU still has resident experts to evict; peer GPUs do not
        // use `seat.scratch` in `make_room`, so counting peer bytes here would loop forever.
        vram.as_ref().is_some_and(|v| v.bytes_on(0) > 0)
    }
    fn most(&self) -> usize {
        let vram = self.vram.borrow();
        let Some(seat) = self.seats.first() else { return usize::MAX };
        let live = seat.e.stats().live_bytes;
        // Experts on the lead GPU give way to a chunk in `make_room`. Dense weights and caches do not.
        let experts = vram.as_ref().map_or(0, |v| v.bytes_on(0));
        if experts > 0 && seat.whole.get() > 0 {
            let shared = seat.whole.get().saturating_sub(live.saturating_sub(experts));
            if experts >= RESERVE || shared >= 4 * RESERVE {
                return chunk_beside_experts(shared, seat.scratch.get().1);
            }
        }
        let fixed = live;
        // The buffers of the pass lie in one block, whose gaps take little.
        let row = seat.scratch.get().1 / 8 * 9;
        if seat.whole.get() == 0 { usize::MAX } else { (seat.whole.get().saturating_sub(fixed + LEFT + ONCE) / row).max(32) }
    }
    fn usage(&self) -> (usize, usize) {
        self.vram.borrow().as_ref().map_or((0, 0), Vram::usage)
    }
    fn jobs(&self) -> (u64, u64) {
        let (cpu, all) = self.allocation.get();
        (cpu as u64, all as u64)
    }
    fn submit(&self, all: &mut Experts, layer: usize, bias: &[f32], scores: &[f32], latent: &[f32]) -> Result<crate::experts::stores::Answer> {
        let before = self.e.component("experts");
        let y = self.experts_on(&self.seats[0], all, layer, bias, &self.e.upload(scores)?, &self.e.upload(latent)?, &mut || Ok(()))?;
        let pending = self.e.read_later(&y);
        self.e.component(before);
        let pending = pending?;
        Ok(Box::new(move || pending.wait()))
    }
}

impl Cuda {
    /// Runs top-k expert routing on `seat` while executing `during` on the lead GPU.
    #[allow(clippy::too_many_arguments)]
    fn route_on(
        &self,
        seat: &Seat,
        all: &mut Experts,
        layer: usize,
        bias: &[f32],
        scores: &Vector,
        rows: usize,
        during: &mut dyn FnMut() -> Result<()>,
    ) -> Result<(routed::Picks, bool)> {
        let e = &seat.e;
        let gains = self.bias(seat, all.layers(), layer, bias)?;
        let best = e.best(scores, gains.as_ref(), &all.routing)?;
        let scores = if best.is_none() { Some(e.read_later(scores)?) } else { None };
        during()?;
        match (best, scores) {
            (Some(best), _) => {
                let (best, used) = (best.wait()?, all.routing.used);
                let of = |(i, p): (usize, &[f32; 2])| ((i / used) as u32, p[0].to_bits() as usize, p[1]);
                Ok((all.chosen(rows, best.as_chunks::<2>().0.iter().enumerate().map(of)), false))
            }
            (None, scores) => Ok((all.route(layer, bias, &scores.ok_or_else(|| bad("no scores"))?.wait()?), true)),
        }
    }
    /// `Compute::experts` on the GPU that has the layer, where `scores` and `latent` are. What `during` queues is on the first.
    #[allow(clippy::too_many_arguments)]
    fn experts_on(&self, seat: &Seat, all: &mut Experts, layer: usize, bias: &[f32], scores: &Vector, latent: &Vector, during: &mut dyn FnMut() -> Result<()>) -> Result<Vector> {
        if let Some(y) = self.relayed(seat, all, layer, bias, scores, latent, during)? {
            return Ok(y);
        }
        let e = &seat.e;
        let rows = latent.elements() / all.routing.latent;
        // The GPU chooses if it can. Then few bytes travel, and the host has little to do while the GPU waits for it.
        let gains = self.bias(seat, all.layers(), layer, bias)?;
        let best = e.best(scores, gains.as_ref(), &all.routing)?;
        let scores = if best.is_none() { Some(e.read_later(scores)?) } else { None };
        // Of many rows the CPU gets only those that its experts read.
        // Skip downloading `latent` altogether when every expert of the layer is resident on this card.
        let streamed = self.streamed.get() && rows == 1;
        let all_here = {
            let (vram, late) = (self.vram.borrow(), seat.late.borrow());
            vram.as_ref().is_some_and(|v| {
                (0..all.routing.per_layer).all(|id| v.get_on(seat.card, (layer, id)).is_some() && !late.ids.contains(&(layer, id)))
            })
        };
        // Speculatively download `latent` only on short passes (a few KiB); on prompts, wait until `split`
        // decides whether any misses actually go to CPU so we never waste PCIe D2H bandwidth.
        let whole = if !streamed && !all_here && rows < 32 && latent.elements() < SOME { Some(e.read_later(latent)?) } else { None };
        // The mixer and the shared expert run while the scores come back.
        during()?;
        let mut counted = false;
        let picks = match (best, scores) {
            (Some(best), _) => {
                let (best, used) = (best.wait()?, all.routing.used);
                let of = |(i, p): (usize, &[f32; 2])| ((i / used) as u32, p[0].to_bits() as usize, p[1]);
                all.chosen(rows, best.as_chunks::<2>().0.iter().enumerate().map(of))
            }
            (None, scores) => {
                counted = true;
                all.route(layer, bias, &scores.ok_or_else(|| bad("no scores"))?.wait()?)
            }
        };
        self.experts_with_picks(seat, all, layer, latent, &picks, whole, counted)
    }
    #[allow(clippy::too_many_arguments)]
    fn experts_with_picks(
        &self,
        seat: &Seat,
        all: &mut Experts,
        layer: usize,
        latent: &Vector,
        picks: &routed::Picks,
        whole: Option<super::ops::Pending>,
        counted: bool,
    ) -> Result<Vector> {
        let e = &seat.e;
        let rows = latent.elements() / all.routing.latent;
        let streamed = self.streamed.get() && rows == 1;
        let (usage, all) = (&mut all.usage, &all.stock);
        let (mut hits, mut misses) = (Vec::new(), Vec::new());
        let mut resident = Vec::new();
        {
            let (vram, blocks, late) = (self.vram.borrow(), self.blocks.borrow(), seat.late.borrow());
            for (index, (&id, rows)) in picks.iter().enumerate() {
                let slot = vram.as_ref().and_then(|v| v.get_on(seat.card, (layer, id))).filter(|_| !late.ids.contains(&(layer, id)));
                match slot.and_then(|s| Some((s, blocks[s.block].as_ref()?))) {
                    Some((s, b)) => {
                        let job = (all.place(layer, id), b.clone(), s.at, rows.as_slice());
                        if streamed { resident.push((index, job)); } else { hits.push(job); }
                    }
                    None => misses.push((id, rows.as_slice())),
                }
            }
        }
        if streamed {
            if !counted { routed::count(usage, layer, rows, &picks); }
            let zero = seat.zeros(latent.elements())?;
            if misses.is_empty() {
                let jobs: Vec<_> = resident.into_iter().map(|(_, job)| job).collect();
                return Self::launch(e, &all.routing, &jobs, latent, &zero);
            }
            self.account(0, misses.len());
            return self.stage(seat, all, layer, latent, &misses, &resident, zero);
        }
        misses.sort_by_key(|m| std::cmp::Reverse(m.1.len()));
        let kind = HostPace::kind(rows);
        let take = if rows <= relay::ROWS && !misses.is_empty() {
            let sizes: Vec<_> = misses.iter().map(|m| (all.place(layer, m.0).len(), m.1.len())).collect();
            let take = self.costs(seat)?.count(&sizes);
            self.account(misses.len() - take, take);
            take
        } else {
            let pace = seat.pace.get();
            let uses: Vec<usize> = misses.iter().map(|m| m.1.len()).collect();
            let each = misses.iter().map(|m| all.place(layer, m.0).len()).sum::<usize>() / misses.len().max(1);
            let xfer = 2.0 * (latent.elements() * 4) as f64 * pace.copy;
            let take = split(&uses, each as f64 * pace.copy, pace.cpu.0[kind], xfer);
            self.account(misses.len() - take, take);
            take
        };
        let (copied, rest) = misses.split_at(take);
        // Only compact the rows when the full latent was too large to send in advance.
        let mut few = Vec::new();
        let (host, jobs): (_, relay::Batch) = if whole.is_some() || rest.is_empty() {
            (whole, rest.iter().map(|m| (m.0, m.1.to_vec())).collect())
        } else {
            let mut places = vec![u32::MAX; rows];
            rest.iter().flat_map(|m| m.1).for_each(|r| places[r.0 as usize] = 0);
            for (row, place) in places.iter_mut().enumerate().filter(|p| *p.1 == 0) {
                *place = few.len() as u32;
                few.push(row as u32);
            }
            if few.len() == rows {
                (Some(e.read_later(latent)?), rest.iter().map(|m| (m.0, m.1.to_vec())).collect())
            } else {
                let mut from = Table::new(few.len(), 1);
                few.iter().enumerate().try_for_each(|(i, &row)| from.add(i, row, 1.0))?;
                let x = e.gather(latent, &e.pair_table(&from)?, &seat.zeros(few.len() * all.routing.latent)?, all.routing.latent as u32)?;
                let place = |row: &u32| places[*row as usize];
                (Some(e.read_later(&x)?), rest.iter().map(|m| (m.0, m.1.iter().map(|(row, w)| (place(row), *w)).collect())).collect())
            }
        };
        let gpu_work = !hits.is_empty() || !copied.is_empty();
        let sum = Self::launch(e, &all.routing, &hits, latent, &seat.zeros(rows * all.routing.latent)?)?;
        // The blocks are not needed after their launch, so that experts can give way to a new sequence.
        drop(hits);
        // The GPU has work now.
        if !counted {
            routed::count(usage, layer, rows, &picks);
        }
        if jobs.is_empty() {
            return if copied.is_empty() { Ok(sum) } else { self.stage(seat, all, layer, latent, copied, &[], sum) };
        }
        let host = host.ok_or_else(|| bad("missing expert inputs"))?.wait()?;
        let used: usize = jobs.iter().map(|m| m.1.len()).sum();
        let batch = HostBatch { stock: all.clone(), layer, jobs, latent: host };
        let ((y, took), sum) = if copied.is_empty() {
            (batch.run()?, sum)
        } else {
            let (cpu, gpu) = seat.coordinator.borrow_mut().both(batch, || self.stage(seat, all, layer, latent, copied, &[], sum))?;
            (cpu?, gpu?)
        };
        let mut pace = seat.pace.get();
        pace.cpu.learn(kind, rest.len(), used, took);
        seat.pace.set(pace);
        let y = e.upload(&y)?;
        if y.elements() == latent.elements() {
            // Stock::run leaves zero contributions for rows without a host expert.
            return if gpu_work { e.add(&sum, &y) } else { Ok(y) };
        }
        let mut to = Table::new(rows, 1);
        few.iter().enumerate().try_for_each(|(i, &row)| to.add(row as usize, i as u32, 1.0))?;
        e.gather(&y, &e.pair_table(&to)?, &sum, all.routing.latent as u32)
    }
    /// Runs `work` with `bytes` of memory free that the least used experts give up, and brings them back after it. Their copies
    /// run beside what comes next.
    pub(super) fn lent<T>(&self, all: &Experts, bytes: usize, work: impl FnOnce() -> Result<T>) -> Result<T> {
        let hold = |on| self.vram.borrow_mut().as_mut().map_or((0, 0), |v| (v.hold(on), v.usage()).1);
        let before = hold(true).1;
        let out = Compute::room(self, all, bytes).and_then(|()| work());
        let after = hold(false).1;
        if let Some(v) = self.vram.borrow_mut().as_mut().filter(|_| after < before) {
            let mut late = self.late();
            // The pools give back what `work` had.
            self.e.trim(0)?;
            let mut card = Card { late: Some(&mut late), room: Room::Any, e: &self.e, homes: &self.homes.borrow(), blocks: &mut self.blocks.borrow_mut(), all, ahead: &self.ahead };
            v.regrow(&mut card, &all.usage, before)?;
            self.sent(late)?;
        }
        out
    }
}

impl Gpu for Cuda {
    const NAME: &'static str = super::NAME;
    const TIMED: bool = true;
    type Team = Team;
    type Processor = Processor;

    fn open(gpus: &[i32], shares: &[f64]) -> Result<Team> {
        Team::open(gpus, shares)
    }
    fn open_specs(specs: &[crate::gpu::DeviceSpec], split: &crate::engine::gpu::Split) -> Result<Team> {
        Team::open_specs(crate::gpu::BackendKind::Cuda, specs, split)
    }
    fn tune_matrices(team: &mut Team, dense: Option<u64>) -> Result<()> {
        team.tune_matrices(dense)
    }
    fn free(team: &Team) -> Result<Vec<u64>> {
        team.unused()
    }
    fn on(team: Team, limit: usize) -> Self {
        Cuda::on(team, limit)
    }
    fn space(&self) -> Result<[u64; 2]> {
        Ok([self.e.total_bytes()?, self.e.available_bytes()?])
    }
    fn used(&self) -> Vec<[usize; 2]> {
        self.e.used_with(self.slots().into_iter(), &self.beside)
    }
    fn resident(&self) -> (usize, usize) {
        self.resident()
    }
    fn cpu_frac(&self) -> Option<f64> {
        Cuda::cpu_frac(self)
    }
    fn calibration(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if let Some(line) = self.e.calibration() {
            lines.push(line);
        }
        lines.extend(self.beside.calibration());
        lines
    }
    fn finish(&self) -> Result<()> {
        self.e.finish()
    }
    fn timelines(&self, on: bool) -> Result<Vec<Vec<Spent>>> {
        self.e.timelines(on)
    }
    fn is_timed(&self) -> bool {
        self.e.is_timed()
    }
    fn processor(&self, vocab: usize, options: &Filters) -> Result<Option<Processor>> {
        self.e.processor(vocab, options)
    }
    fn sample(&self, on: &mut [(&mut Option<Processor>, Vector, Sampling)]) -> Result<Vec<u32>> {
        self.e.sample_filtered(on)
    }
}

pub type CudaSequence = crate::gpu::GpuSequence<Cuda>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::compute::Sequence;

    #[test]
    #[ignore = "needs a GPU"]
    fn testing_a_prefix_does_not_copy_state() {
        use crate::{cpu::kv::Format, engine::compute::Keeps};
        let o = Cuda::new(&Engine::new(0).unwrap(), 0);
        let taps = o.taps(&[0.5; 64], 2, 1, false).unwrap();
        let shape = |window| AttentionShape::dense(1, 1, 32, window, (Format::F32, Format::F32));
        let (full, short) = (shape(u32::MAX), shape(4));
        let full = Sequence::of(&o, &[Keeps::Attention(&full)], 16, 16).unwrap();
        let window = Sequence::of(&o, &[Keeps::Attention(&short)], 16, 16).unwrap();
        let mixed = Sequence::of(&o, &[Keeps::Attention(&short), Keeps::History(&taps)], 16, 16).unwrap();
        let before = o.engine().stats();
        for _ in 0..4 {
            assert!(full.cut_at(&o, 0).unwrap().is_some());
            assert!(full.cut_at(&o, 1).unwrap().is_none());
            assert!(window.cut_at(&o, 0).unwrap().is_none());
            assert!(mixed.cut_at(&o, 0).unwrap().is_none());
        }
        let after = o.engine().stats();
        assert_eq!((after.allocations, after.reuses), (before.allocations, before.reuses));
        assert_eq!((after.uploaded, after.downloaded), (before.uploaded, before.downloaded));
    }

    impl Cuda {
        pub(crate) fn benchmark_policy(&self, all: &mut Experts, adaptive: bool) -> (usize, usize) {
            self.caught_up(all).unwrap();
            self.cpu_only.set(!adaptive);
            self.allocation.replace((0, 0))
        }

        /// Drive a single layer with synthetic relative costs, independently of
        /// the speed of the test machine. All experts must be outside VRAM.
        pub(crate) fn check_decode_split(&self, all: &mut Experts) {
            let r = all.routing;
            assert_eq!(r.used, 3);
            assert_eq!(self.resident().0, 0);
            let scores: Vec<_> = (0..r.per_layer).map(|i| -(i as f32)).collect();
            let input: Vec<_> = (0..r.latent).map(|i| (i % 7) as f32 / 7.).collect();
            let picks = all.route(0, &[], &scores);
            let jobs: Vec<_> = picks.iter().map(|(&id, rows)| (id, rows.as_slice())).collect();
            let want = all.run(0, &jobs, &input).unwrap().0;
            let scores = self.e.upload(&scores).unwrap();
            let input = self.e.upload(&input).unwrap();
            // The first pass establishes the miss history. Reuse the same
            // letters across transitions, including a zero CPU contribution.
            let mut warm = false;
            for (gpu, cpu) in [(5., 3), (0., 0), (1., 2), (5., 3), (0., 0), (0., 0)] {
                self.allocation.set((0, 0));
                self.seats[0].pace.set(Pace { gpu, hidden: 0., copy: 0., setup: 0., cpu: HostPace([(1., 0.); 2]) });
                let before = self.e.stats();
                let out = self.relayed(&self.seats[0], all, 0, &[], &scores, &input, &mut || Ok(())).unwrap().unwrap();
                let after = self.e.stats();
                assert_eq!(before.downloaded, after.downloaded);
                let bytes = all.place(0, 0).len() as u64;
                assert_eq!((after.uploaded - before.uploaded) / bytes, 3 - cpu);
                if warm && cpu == 0 { assert_eq!(after.allocations, before.allocations); }
                warm |= cpu == 0;
                let got = self.e.download(&out).unwrap();
                self.caught_up(all).unwrap();
                assert_eq!(self.cpu_frac(), Some(cpu as f64 / 3.));
                let error: f32 = got.iter().zip(&want).map(|(x, y)| (x - y).powi(2)).sum();
                assert!(error < 0.005f32.powi(2) * want.iter().map(|y| y * y).sum::<f32>());
                if cpu < 3 {
                    let mut sample = self.seats[0].profile.borrow_mut();
                    let sample = sample.as_mut().unwrap();
                    assert!(sample.pending.is_some());
                    sample.poll(&self.seats[0].pace).unwrap();
                    assert!(sample.pending.is_none());
                    assert!(self.seats[0].pace.get().copy > 0. && self.seats[0].pace.get().gpu > 0.);
                }
            }
            // Prompt routing uses the same split, with one coordinator across layers.
            let rows = relay::ROWS + 1;
            let scores = self.e.upload(&self.e.download(&scores).unwrap().repeat(rows)).unwrap();
            let input = self.e.upload(&self.e.download(&input).unwrap().repeat(rows)).unwrap();
            let seat = &self.seats[0];
            let mut last = None;
            for copy in [3., 1., 1., 0., 1.] {
                let bytes = all.place(0, 0).len() as f64;
                seat.pace.set(Pace { gpu: 0., hidden: 0., copy: copy / bytes, setup: 0., cpu: HostPace([(1., 0.); 2]) });
                let before = self.e.stats();
                let out = self.experts_on(seat, all, 0, &[], &scores, &input, &mut || Ok(())).unwrap();
                let after = self.e.stats();
                let expected = if copy == 3. { 0 } else if copy == 0. { 3 } else { 1 };
                assert_eq!((after.uploaded - before.uploaded) / bytes as u64, expected);
                assert_eq!(after.downloaded - before.downloaded, (rows * (8 * r.used + 4 * r.latent)) as u64);
                if last == Some(copy) { assert_eq!(after.allocations, before.allocations); }
                last = Some(copy);
                for got in self.e.download(&out).unwrap().chunks_exact(r.latent) {
                    let error: f32 = got.iter().zip(&want).map(|(x, y)| (x - y).powi(2)).sum();
                    assert!(error < 0.005f32.powi(2) * want.iter().map(|y| y * y).sum::<f32>());
                }
            }
        }
    }

    #[test]
    fn layers_go_where_there_is_room() {
        let homes = |layers: &[usize], room: &[usize]| crate::engine::gpu::homes(layers, room, |_, _| true);
        assert_eq!(homes(&[10; 4], &[40, 100]), [0; 4]);
        assert_eq!(homes(&[10; 4], &[20, 20]), [0, 1, 0, 1]);
        assert_eq!(homes(&[10; 4], &[39, 0]), [0; 4]);
        assert_eq!(homes(&[10; 3], &[0, 0]), [0; 3]);
        assert_eq!(homes(&[10; 3], &[0, 5]), [1; 3]);
        // Where a GPU has no kernels for a layer, another one takes it.
        assert_eq!(crate::engine::gpu::homes(&[10; 4], &[90, 20], |gpu, l| gpu == 1 || l != 2), [0, 0, 1, 0]);
        // Three times the room, three times the layers.
        assert_eq!(homes(&[10; 8], &[10, 30]).iter().filter(|h| **h == 1).count(), 6);
    }
}

#[cfg(test)]
mod rates {
    use super::*;
    use crate::{cpu::compute::Cpu, quant::exl3};

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn every_exl3_rate_matches_the_cpu() {
        let gpu = Cuda::new(&Engine::new(0).unwrap(), 0);
        let (cols, rows, mut seed) = (256, 128, 9u32);
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 16
        };
        let mut tried = 0;
        for kind in (0..256).filter(|&k| exl3::k2_from_type_id(k).is_some()) {
            let k2 = exl3::k2_from_type_id(kind).unwrap();
            let mut data: Vec<u8> = (0..exl3::trellis_bytes(cols, rows, k2)).map(|_| next() as u8).collect();
            for _ in 0..cols + rows {
                // Plus or minus one in F16.
                data.extend((0x3c00u16 | ((next() as u16 & 1) << 15)).to_le_bytes());
            }
            let raw = || Raw { kind, dims: vec![cols as u64, rows as u64], data: data.clone() };
            let (a, b) = (Cpu.mat(raw()).unwrap(), gpu.mat(raw()).unwrap());
            for n in [1, 3, 33] {
                let x: Vec<f32> = (0..n * cols).map(|_| next() as f32 / 32768.0 - 1.0).collect();
                let want = Cpu.mul(&a, &x).unwrap();
                let got = gpu.host(&gpu.mul(&b, &gpu.row(&x).unwrap()).unwrap()).unwrap();
                let error: f32 = want.iter().zip(&got).map(|(a, b)| (a - b) * (a - b)).sum();
                let size: f32 = want.iter().map(|a| a * a).sum();
                assert!((error / size).sqrt() < 2e-3, "type {kind}, {n} rows: {}", (error / size).sqrt());
            }
            tried += 1;
        }
        eprintln!("{tried} rates");
        assert!(tried > 0);
    }
}
