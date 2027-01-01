//! Routed experts on the device. The most used ones stay in slots (`experts::vram`), and the CPU runs the others meanwhile.
use super::units::{Shares, Unit, WEIGHTS, bytes, fits};
use super::{Engine, Team, Vector, compute::small, driver::Buffer, kernels::{Shader, Side}, readable, shader::{self, Epilogue, PANELS_FROM}};
use crate::{
    engine::compute::{Activation, bad},
    experts::{Id, stores::{AWAY, Beside, ExpertStore}, split::{Coordinator, HostBatch, HostPace, split}, routed::{Experts, Job, Form, Place, Routing}, vram::{self, Limits, Vram}},
    quant::exl3::{Exl3Slice, HAD},
};
use crate::engine::gpu::{ONCE, chunk_beside_experts, chunk_bytes};
use std::{cell::{Cell, RefCell}, io::Result, rc::Rc};

// Expert strides are multiples of 16. The low bit in a placement class
// distinguishes buffers that need the IQ magnitude tables at word zero.
fn shape(p: &Place) -> usize {
    let (first, down) = p.form.kinds();
    p.layout().1 | usize::from(first.into_iter().chain([down]).any(shader::tabled))
}

/// Kernels load whole words, also the one after a value at the end of a matrix. Nothing stops such a read at the end of the buffer
/// if they have its address, and there the memory may end as well.
const BEHIND: usize = 256;
const GRID_BYTES: usize = shader::GRID_WORDS as usize * 4;

/// Memory for experts of a shape, and the byte of the first one. The tables before it come with `tables`.
fn allocate(e: &Engine, shape: usize, n: usize, recycle: bool) -> Result<(Buffer, usize)> {
    let prefix = (shape & 1) * GRID_BYTES;
    let size = (shape & !1).checked_mul(n).and_then(|s| s.checked_add(prefix + BEHIND)).ok_or_else(|| bad("expert block too large"))?;
    let b = if recycle { e.0.allocate_unused(size)? } else { e.0.allocate(size, false)? };
    let tables = tables(shape);
    if !recycle && !tables.is_empty() {
        e.0.write(&b, 0, &mut &tables[..], tables.len())?;
    }
    Ok((b, prefix))
}
/// The magnitudes of the IQ grids, for the shapes that need them.
fn tables(shape: usize) -> Vec<u8> {
    use crate::quant::{grids::{ONE_2048, THREE_512, TWO_1024}, iq::{THREE_256, TWO_256, TWO_512}};
    if shape & 1 == 0 {
        return vec![];
    }
    // `shader::GRID_WORDS` and the words before it say where each starts.
    let eights = TWO_256.iter().chain(&TWO_512).flat_map(|v| v.to_le_bytes());
    let entries = TWO_1024.iter().chain(&THREE_512).chain(&ONE_2048).flat_map(|v| v.to_le_bytes());
    THREE_256.iter().flat_map(|&v| (v as u32).to_le_bytes()).chain(eights).chain(entries).collect()
}

/// Sends experts of one layer to the device, each to its own byte, after `tables` at the start.
fn stage(engine: &Engine, all: &Experts, layer: usize, ids: &[usize], tables: &[u8], b: &Buffer, at: impl Fn(usize) -> usize) -> Result<()> {
    let held = all.fetch(layer, ids, &vec![true; ids.len()])?;
    let mut parts = if tables.is_empty() { vec![] } else { vec![(0, tables)] };
    for (i, (&id, held)) in ids.iter().zip(&held).enumerate() {
        for (from, held) in all.place(layer, id).layout().0.iter().zip(held) {
            parts.push((at(i) + from, held.get().ok_or_else(|| bad("reading an expert failed"))?));
        }
    }
    engine.0.write_beside(b, &parts)
}

/// Memory that stays free for the scratch of a short pass.
const RESERVE: usize = 256 << 20;
/// The first guess of what a pass needs for each row of a prompt.
const ROW: usize = 384 << 10;
/// From this many rows on, a pass is a part of a prompt.
const LONG: usize = 32;
/// How many experts with a few rows each go side by side.
const ABREAST: usize = 16;
/// In passes of so many rows, all experts go side by side with matrices in panels, else those that have enough rows for these.
const GROUPED: usize = 128;

#[derive(Clone, Copy)]
struct Slot {
    card: usize,
    block: usize,
    at: usize,
}
struct Card<'a> {
    team: &'a Team,
    blocks: &'a mut Vec<Option<Rc<Buffer>>>,
    all: &'a Experts,
    /// Experts make room for a pass, which also has what earlier ones kept.
    shrinks: bool,
}
impl vram::Device for Card<'_> {
    type Slot = Slot;
    fn free(&self, i: usize) -> Result<usize> {
        // What passes keep is for them. Experts that grew into it would have to leave with the next prompt.
        let spare = if self.shrinks { self.team.engine(i).0.spare() } else { 0 };
        Ok(self.team.free(i, false)?.saturating_add(spare))
    }
    fn add(&mut self, i: usize, shape: usize, n: usize) -> Option<Vec<Slot>> {
        let (b, prefix) = allocate(self.team.engine(i), shape, n, false).ok()?;
        self.blocks.push(Some(Rc::new(b)));
        let block = self.blocks.len() - 1;
        Some((0..n).map(|j| Slot { card: i, block, at: prefix + j * (shape & !1) }).collect())
    }
    fn remove(&mut self, i: usize, slots: &[Slot]) -> Result<()> {
        for s in slots {
            self.blocks[s.block] = None;
        }
        // Work on its way holds the memory, and the caller counts free bytes next.
        self.team.engine(i).synchronize()
    }
    fn load(&mut self, s: Slot, (layer, e): Id) -> Result<()> {
        let b = self.blocks[s.block].as_ref().ok_or_else(|| bad("expert slot was freed"))?;
        stage(self.team.engine(s.card), self.all, layer, &[e], &[], b, |_| s.at)?;
        self.all.demote(layer, e);
        Ok(())
    }
    fn unload(&mut self, _: Slot, _: Id, _: bool) -> Result<()> {
        // The file and the RAM cache still have it.
        Ok(())
    }
    fn trim(&mut self, i: usize) -> Result<()> {
        self.team.trim(i)
    }
}
/// Whether one kernel can run a step of all chosen experts, which it finds by address.
fn reads_far(e: &Engine, p: &Place, r: &Routing) -> bool {
    if !e.0.far() || matches!(p.form, Form::Exl3 { .. }) {
        return false;
    }
    let (first, down) = p.form.kinds();
    let (latent, width) = (r.latent as u32, r.width as u32);
    first.into_iter().all(|k| shader::by_rows(k, latent, width)) && shader::by_rows(down, width, latent)
}
/// Whether kernels can read an expert.
fn runs(p: &Place) -> bool {
    match &p.form {
        Form::Exl3 { up, down } => {
            let words = |s: &Exl3Slice| [s.trellis_off, s.suh_off, s.svh_off].iter().all(|o| o.is_multiple_of(4));
            [up, down].into_iter().all(|s| s.groups == [1, 1] && words(s))
        }
        form => {
            let (first, down) = form.kinds();
            first.into_iter().chain([down]).all(|k| readable(k) || shader::tabled(k) || k == 39 || k == 41)
        }
    }
}

/// Seconds to copy a byte to the device, and those of experts on the CPU.
#[derive(Clone, Copy)]
struct Pace {
    copy: f64,
    cpu: HostPace,
}

pub(super) struct Resident {
    pace: Cell<Pace>,
    coordinator: RefCell<Coordinator>,
    team: Team,
    /// Those of other backends.
    pub(super) beside: Beside,
    /// The GPU of each layer here, or `AWAY`.
    homes: RefCell<Vec<usize>>,
    limit: usize,
    expert_count: Cell<usize>,
    vram: RefCell<Option<Vram<Slot>>>,
    blocks: RefCell<Vec<Option<Rc<Buffer>>>>,
    tables: RefCell<std::collections::HashMap<(usize, usize), Table>>,
    jobs: Cell<(u64, u64)>,
    pending: RefCell<Vec<(usize, Vector)>>,
    /// Bytes in use before the pass, and what a row of a prompt has needed so far.
    scratch: Cell<(usize, usize)>,
}
impl Resident {
    pub fn new(limit: usize, team: Team) -> Self {
        let beside = team.beside(limit);
        Self { beside, pace: Cell::new(Pace { copy: 1e-10, cpu: HostPace::default() }), coordinator: RefCell::default(), limit, team, expert_count: Cell::default(), jobs: Cell::default(), homes: RefCell::default(), tables: RefCell::default(), pending: RefCell::default(), vram: RefCell::default(), blocks: RefCell::default(), scratch: Cell::new((0, ROW)) }
    }
    fn bytes(&self) -> usize {
        self.usage().1
    }
    fn bytes_on(&self, i: usize) -> usize {
        self.vram.borrow().as_ref().map_or(0, |v| v.bytes_on(i))
    }
    /// Bytes of slots on each GPU here.
    pub fn slots(&self) -> impl Iterator<Item = usize> {
        (0..self.team.count()).map(|i| self.bytes_on(i))
    }
    /// How fast copies to the device and the CPU are, before anything else keeps them busy.
    fn time(&self, all: &Experts) -> Result<()> {
        const SIZE: usize = 64 << 20;
        let e = self.team.engine(0);
        let (b, data) = (e.0.allocate(SIZE, false)?, vec![0; SIZE]);
        let mut copy = f64::MAX;
        for _ in 0..3 {
            let clock = std::time::Instant::now();
            e.0.write_parts(&b, &[(0, &data)])?;
            e.synchronize()?;
            copy = copy.min(clock.elapsed().as_secs_f64() / SIZE as f64);
        }
        self.pace.set(Pace { copy, cpu: HostPace::measure(all)? });
        Ok(())
    }
    /// Slots beside dense weights that are loaded on demand. The rest of the budget.
    pub fn open_beside(&self, all: &mut Experts, budget: usize) -> Result<usize> {
        let slots = (budget / 8).min(256 << 20).min(self.limit);
        self.beside.open(self, all, slots, true)?;
        Ok(budget - slots)
    }
    /// Opens the slots, or follows the routing after a pass of `n` tokens.
    pub fn place(&self, all: &mut Experts, n: usize) -> Result<()> {
        if n == 0 { self.beside.open(self, all, self.limit, false) } else { self.beside.follow(self, all, n) }
    }
    /// Runs `work` with so many bytes free, and brings the experts back that gave them up.
    pub fn lend<T>(&self, all: &Experts, bytes: usize, work: impl FnOnce() -> Result<T>) -> Result<T> {
        let hold = |on| if let Some(v) = &mut *self.vram.borrow_mut() { v.hold(on) };
        let before = self.bytes();
        hold(true);
        let out = self.room(all, bytes).and_then(|()| work());
        hold(false);
        if self.bytes() < before && let Some(v) = &mut *self.vram.borrow_mut() {
            let mut card = Card { team: &self.team, blocks: &mut self.blocks.borrow_mut(), all, shrinks: false };
            v.regrow(&mut card, &all.usage, before)?;
        }
        out
    }
    #[allow(clippy::too_many_arguments)]
    pub fn route(&self, e: &Engine, all: &mut Experts, layer: usize, bias: &[f32], scores: &Vector, latent: &Vector, during: &mut dyn FnMut() -> Result<()>) -> Result<Vector> {
        let rows = latent.elements() / all.routing.latent;
        let home = self.homes.borrow().get(layer).copied().unwrap_or(0);
        if let Some(other) = self.beside.of(layer, rows) {
            if let Some(n) = self.beside.prefix(layer, rows) {
                return crate::gpu::team::split_prompt(e, &self.beside, other, all, layer, bias, scores, latent, n,
                    |all, s, x| self.local(0, e, all, layer, bias, s, x, during));
            }
            // One wait for both. The device goes on with the independent mixer meanwhile.
            let rows = e.0.read_later(&[&scores.0, &latent.0])?;
            during()?;
            e.0.flush()?;
            let mut scores = rows.wait()?;
            let latent = scores.split_off(scores.len() - latent.elements());
            return e.upload(&other.run(all, layer, bias, &scores, &latent)?);
        }
        if home == 0 || home == AWAY || self.beside.peer_local(home, rows) {
            return self.local(0, e, all, layer, bias, scores, latent, during);
        }
        if let Some(n) = self.beside.peer_prefix(home, rows) {
            return self.team.visit_split(
                home, &self.beside, all, scores, latent, n,
                |all, s, x| self.local(home, self.team.engine(home), all, layer, bias, &s, &x, &mut || Ok(())),
                |all, s, x| self.local(0, e, all, layer, bias, &s, &x, during),
            );
        }
        during()?;
        self.team.visit(home, [scores, latent], latent.elements(), |[scores, latent]| {
            self.local(home, self.team.engine(home), all, layer, bias, &scores, &latent, &mut || Ok(()))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn local(&self, card: usize, e: &Engine, all: &mut Experts, layer: usize, bias: &[f32], scores: &Vector, latent: &Vector, during: &mut dyn FnMut() -> Result<()>) -> Result<Vector> {
        let (r, vram) = (all.routing, self.vram.borrow());
        let slot = |id: usize| vram.as_ref().and_then(|v| v.get_on(card, (layer, id)));
        let version = vram.as_ref().map_or(0, Vram::version);
        let mut tables = self.tables.borrow_mut();
        if !tables.get(&(card, layer)).is_some_and(|t| t.version == version && t.bias == bias) {
            let mut data = Vec::new();
            let mut blocks = Vec::new();
            let first = all.place(layer, 0);
            let layout = first.layout();
            let (mut whole, mut alike) = (true, true);
            let mut addresses = vec![];
            for id in 0..r.per_layer {
                let p = all.place(layer, id);
                let same = p.form == first.form && p.layout() == layout;
                alike &= same;
                let mut address = None;
                let (block, at) = if let Some(s) = slot(id) {
                    whole &= same;
                    address = self.blocks.borrow()[s.block].as_ref().and_then(|b| b.address());
                    alike &= address.is_some();
                    if !blocks.contains(&s.block) {
                        blocks.push(s.block);
                    }
                    (small(s.block)?, small(s.at / 4)?)
                } else {
                    whole = false;
                    (u32::MAX, 0)
                };
                data.extend([f32::from_bits(block), f32::from_bits(at), bias.get(id).copied().unwrap_or(0.)]);
                addresses.extend(address.unwrap_or_default().map(f32::from_bits));
            }
            data.append(&mut addresses);
            tables.insert((card, layer), Table { version, whole, alike, blocks, data: e.upload(&data)?, bias: bias.to_vec() });
        }
        let t = &tables[&(card, layer)];
        let plan = t.plan(e, &r, scores)?;
        let n = scores.elements() / r.per_layer;
        // With addresses a single dispatch covers every chosen expert of every row.
        // Leave batches that can reuse weights on tensor cores to the panel path.
        let direct = n == 1 || t.whole && (n < GROUPED || !fits(e, all.place(layer, 0), &r));
        let far = direct && t.alike && !t.blocks.is_empty() && reads_far(e, all.place(layer, 0), &r);
        // Bank::run scans every row once per block. For large split banks group
        // prompt rows by expert instead, so only the owning block sees each row.
        let grouped = n >= GROUPED && t.blocks.len() > 1 || n > 1 && t.blocks.len() > r.used;
        if t.whole && (far || !grouped) {
            during()?;
            let bank = Bank { e, table: t, plan: &plan, blocks: &self.blocks.borrow(), routing: r };
            let result = if far { bank.chosen(all.place(layer, 0), latent)? } else { bank.run(all.place(layer, 0), latent)? };
            let ids = e.columns(&plan, 4, 3, 1)?;
            self.pending.borrow_mut().push((layer, ids));
            return Ok(result);
        }
        // One wait for selected IDs, weights and the rows the CPU may need.
        let pairs = e.columns(&plan, 4, 2, 2)?;
        let choices = if t.whole {
            e.0.read_later(&[&pairs.0])?
        } else {
            e.0.read_later(&[&pairs.0, &latent.0])?
        };
        // The device goes on with the independent mixer while they travel.
        during()?;
        // Nor does it wait for the host to know which experts it has. It leaves the others out.
        let made = if far {
            let bank = Bank { e, table: t, plan: &plan, blocks: &self.blocks.borrow(), routing: r };
            Some(bank.chosen(all.place(layer, 0), latent)?)
        } else {
            None
        };
        e.0.flush()?;
        let mut choices = choices.wait()?;
        let mut rows = choices.split_off(pairs.elements());
        let picks = all.chosen(n, choices.as_chunks::<2>().0.iter().enumerate().map(|(i, pair)| {
            ((i / r.used) as u32, pair[1] as usize, pair[0])
        }));
        crate::experts::routed::count(&mut all.usage, layer, n, &picks);
        let (mut here, mut there): (Vec<_>, Vec<_>) = picks.iter().map(|(&id, on)| (id, on.as_slice())).partition(|j| slot(j.0).is_some());
        let kind = HostPace::kind(n);
        if let Some(made) = made {
            self.account(there.len(), 0);
            if there.is_empty() {
                return Ok(made);
            }
            let (y, took) = all.run(layer, &there, &rows)?;
            self.learn(kind, &there, took);
            return e.add(&made, &e.upload(&y)?);
        }
        // Prompts send some of the others to the device, as many as it takes for both sides to end together. A single row does
        // not pay for a copy.
        if n > 1 && self.limit != 0 {
            there.sort_by_key(|j| (!runs(all.place(layer, j.0)), std::cmp::Reverse(j.1.len())));
            let able: Vec<_> = there.iter().map_while(|j| runs(all.place(layer, j.0)).then_some(j.1.len())).collect();
            let each = there.iter().map(|j| all.place(layer, j.0).len()).sum::<usize>() / there.len().max(1);
            let pace = self.pace.get();
            let xfer = 2.0 * (latent.elements() * 4) as f64 * pace.copy;
            here.extend(there.drain(..split(&able, each as f64 * pace.copy, pace.cpu.0[kind], xfer)));
        }

        let mut staged = 0;
        let mut sum = None;
        if !here.is_empty() {
            let blocks = self.blocks.borrow();
            let all_plain_decode = n == 1
                && here.iter().all(|(id, _)| {
                    slot(*id).is_some() && !matches!(all.place(layer, *id).form, Form::Exl3 { .. })
                });
            if all_plain_decode {
                // Single-token decode fast path: no zeroing pass, no pairs upload, no Gather/Scatter.
                // The same step of all experts goes side by side, so that one barrier serves them all. Every result has
                // a buffer of its own until the step has ended: to use one again would take a barrier, too.
                let experts = here.iter().map(|(id, on)| {
                    let s = slot(*id).unwrap();
                    let b = blocks[s.block].as_deref().ok_or_else(|| bad("expert slot was freed"))?;
                    Ok((all.place(layer, *id), b, s.at, on[0].1))
                }).collect::<Result<Vec<_>>>()?;
                let mul = |(p, b, at): (&Place, &Buffer, usize), kind: u32, run: usize, x: &Vector, down: bool, epilogue: Epilogue, arg: f32| {
                    let (cols, rows) = if down { (r.width, r.latent) } else { (r.latent, r.width) };
                    let y = e.output(rows)?;
                    let params = [small(cols)?, small(rows)?, small((at + p.layout().0[run]) / 4)?, 1, arg.to_bits()];
                    e.run(Shader::Product(kind, epilogue), &y.0, [b, &x.0, &x.0], small(rows)?, &params)?;
                    Ok::<_, std::io::Error>(y)
                };
                let firsts = experts.iter().map(|&(p, b, at, _)| {
                    let (first, _) = p.form.kinds();
                    Ok(if let Some(&up) = first.get(1) {
                        let gate = mul((p, b, at), first[0], 0, latent, false, Epilogue::Plain, 0.)?;
                        (gate, Some(mul((p, b, at), up, 1, latent, false, Epilogue::Plain, 0.)?))
                    } else {
                        (mul((p, b, at), first[0], 0, latent, false, Epilogue::Capped, r.cap)?, None)
                    })
                }).collect::<Result<Vec<_>>>()?;
                let mids = firsts.iter().map(|(a, b)| match b {
                    Some(b) => e.gated_sum(a, b, r.cap),
                    None => Ok(a.clone()),
                }).collect::<Result<Vec<_>>>()?;
                let mut shares = experts.iter().zip(&mids).map(|(&(p, b, at, weight), x)| {
                    let (first, down) = p.form.kinds();
                    mul((p, b, at), down, first.len(), x, true, Epilogue::Scale, weight)
                }).collect::<Result<Vec<_>>>()?;
                // Sums of pairs, so that few steps wait for each other.
                while shares.len() > 1 {
                    shares = shares.chunks(2).map(|p| match p {
                        [a, b] => e.add(a, b),
                        _ => Ok(p[0].clone()),
                    }).collect::<Result<_>>()?;
                }
                sum = shares.pop();
                // The device starts on them while the host records the next layer, or has the other experts.
                e.0.flush()?;
            } else {
                drop(blocks);
                let mut late = vec![];
                let work = |late: &mut Vec<_>, staged: &mut u64| self.shares(card, e, all, layer, latent, &here, late, staged);
                let made = if there.is_empty() {
                    work(&mut late, &mut staged)?
                } else {
                    // The CPU has the rest meanwhile, on a thread that waits for it.
                    let jobs = there.iter().map(|j| (j.0, j.1.to_vec())).collect();
                    let batch = HostBatch { stock: all.stock.clone(), layer, jobs, latent: std::mem::take(&mut rows) };
                    let (host, made) = self.coordinator.borrow_mut().both(batch, || work(&mut late, &mut staged))?;
                    let ((y, took), made) = (host?, made?);
                    self.learn(kind, &there, took);
                    e.add(&made, &e.upload(&y)?)?
                };
                self.account(there.len() + late.len(), staged);
                if late.is_empty() {
                    return Ok(made);
                }
                let rows = e.download(latent)?;
                return e.add(&made, &e.upload(&all.run(layer, &late, &rows)?.0)?);
            }
        }
        self.account(there.len(), staged);
        if there.is_empty() {
            return sum.ok_or_else(|| bad("a row without experts"));
        }
        let (y, took) = all.run(layer, &there, &rows)?;
        self.learn(kind, &there, took);
        let others = e.upload(&y)?;
        sum.map_or(Ok(others.clone()), |s| e.add(&s, &others))
    }

    fn account(&self, on_cpu: usize, staged: u64) {
        let (cpu, total) = self.jobs.get();
        self.jobs.set((cpu + on_cpu as u64, total + on_cpu as u64 + staged));
    }
    fn learn(&self, kind: usize, jobs: &[Job], took: f64) {
        let mut pace = self.pace.get();
        pace.cpu.learn(kind, jobs.len(), jobs.iter().map(|j| j.1.len()).sum(), took);
        self.pace.set(pace);
    }

    /// What experts make of the rows of a prompt. Those that find no memory go to `there`.
    #[allow(clippy::too_many_arguments)]
    fn shares<'j>(&self, card: usize, e: &Engine, all: &Experts, layer: usize, latent: &Vector, here: &[Job<'j>], there: &mut Vec<Job<'j>>, staged: &mut u64) -> Result<Vector> {
        let (r, vram, blocks) = (all.routing, self.vram.borrow(), self.blocks.borrow());
        let slot = |id: usize| vram.as_ref().and_then(|v| v.get_on(card, (layer, id)));
        let n = latent.elements() / r.latent;
        let (many, rest): (Vec<_>, Vec<_>) = here.iter().copied().partition(|j| {
            (n >= GROUPED || j.1.len() >= PANELS_FROM as usize) && fits(e, all.place(layer, j.0), &r)
        });
        let mut sum = None;
        if !many.is_empty() {
            let mut shares = Shares::new(e, &r, n, many.iter().map(|j| j.1.len()).sum())?;
            // The device starts on those that it has, while the host sends it the others.
            let (own, sent): (Vec<_>, Vec<_>) = many.into_iter().partition(|j| slot(j.0).is_some());
            let place = |j: &Job| all.place(layer, j.0);
            for (jobs, own) in [(own, true), (sent, false)] {
                for jobs in jobs.chunk_by(|a, b| place(a).form.kinds() == place(b).form.kinds() && shape(place(a)) == shape(place(b))) {
                    let p = place(&jobs[0]);
                    let held = if own { usize::MAX } else { all.at_once(layer) };
                    // A short pass finds only the reserve.
                    let weights = if n >= GROUPED { WEIGHTS } else { WEIGHTS / 2 };
                    for jobs in jobs.chunks((weights / bytes(p, &r)).max(1).min(held)) {
                        let unit = |j: &Job<'j>, block, at| Unit { place: place(j), block, at, rows: j.1 };
                        if own {
                            let units = jobs.iter().filter_map(|j| Some((j, slot(j.0)?))).map(|(j, s)| {
                                Ok(unit(j, blocks[s.block].as_deref().ok_or_else(|| bad("expert slot was freed"))?, s.at))
                            }).collect::<Result<Vec<_>>>()?;
                            shares.run(e, &r, &units, latent)?;
                        } else {
                            let shape = shape(p);
                            let (b, offset) = match allocate(e, shape, jobs.len(), true) {
                                Ok(b) => b,
                                Err(err) if matches!(err.kind(), std::io::ErrorKind::OutOfMemory | std::io::ErrorKind::InvalidInput) => {
                                    there.extend(jobs);
                                    continue;
                                }
                                Err(err) => return Err(err),
                            };
                            let at = |i: usize| offset + i * (shape & !1);
                            let ids: Vec<usize> = jobs.iter().map(|j| j.0).collect();
                            stage(e, all, layer, &ids, &tables(shape), &b, at)?;
                            *staged += jobs.len() as u64;
                            let units: Vec<_> = jobs.iter().enumerate().map(|(i, j)| unit(j, &b, at(i))).collect();
                            shares.run(e, &r, &units, latent)?;
                        }
                        e.0.flush()?;
                    }
                }
            }
            sum = Some(shares.sum(e, &r)?);
        }
        if rest.is_empty() && let Some(sum) = sum {
            return Ok(sum);
        }
        // Zeros. Each expert adds its share.
        let y = e.activate(latent, Activation::sigmoid(0., 0.))?;
        let pairs: Vec<u8> = rest.iter().flat_map(|j| j.1).flat_map(|&(row, w)| [row, w.to_bits()]).flat_map(u32::to_le_bytes).collect();
        let pairs = super::standard::Vector(Rc::new(e.0.upload(&mut &pairs[..], pairs.len(), true)?));
        // Their steps take turns, so that those of one kind go side by side. Those on the device start while the others come.
        let (mut starts, mut first) = (vec![], 0);
        for j in &rest {
            starts.push(first);
            first += small(j.1.len())?;
        }
        let (own, sent): (Vec<usize>, Vec<usize>) = (0..rest.len()).partition(|&i| slot(rest[i].0).is_some());
        for group in own.chunks(ABREAST).chain(sent.chunks(ABREAST)) {
            let mut sent = vec![];
            for &i in group {
                let (id, on) = rest[i];
                if slot(id).is_some() { continue }
                let shape = shape(all.place(layer, id));
                match allocate(e, shape, 1, true) {
                    Ok((b, at)) => {
                        stage(e, all, layer, &[id], &tables(shape), &b, |_| at)?;
                        *staged += 1;
                        sent.push((i, b, at));
                    }
                    Err(err) if matches!(err.kind(), std::io::ErrorKind::OutOfMemory | std::io::ErrorKind::InvalidInput) => there.push((id, on)),
                    Err(err) => return Err(err),
                }
            }
            let mut on_device = vec![];
            for &i in group {
                if let Some(s) = slot(rest[i].0) {
                    on_device.push((i, blocks[s.block].as_deref().ok_or_else(|| bad("expert slot was freed"))?, s.at));
                }
            }
            on_device.extend(sent.iter().map(|(i, b, at)| (*i, b, *at)));
            let inputs = on_device.iter().map(|&(i, ..)| if n == 1 { Ok(latent.clone()) } else {
                e.each(Shader::Gather, rest[i].1.len() * r.latent, [latent, &pairs, latent], &[small(r.latent)?, starts[i]])
            }).collect::<Result<Vec<_>>>()?;
            let out = abreast(e, &on_device.iter().map(|&(i, b, at)| (all.place(layer, rest[i].0), b, at)).collect::<Vec<_>>(), &r, inputs)?;
            for (&(i, ..), out) in on_device.iter().zip(&out) {
                e.each_into(Shader::Scatter, &y.0, out.elements(), [&out.0, &pairs.0, &out.0], &[small(r.latent)?, starts[i]])?;
            }
            e.0.flush()?;
        }
        match sum {
            Some(s) => e.add(&s, &y),
            None => Ok(y),
        }
    }
}
impl ExpertStore for Resident {
    fn trial(&self, card: usize, limit: usize) -> Box<dyn ExpertStore> {
        Box::new(Self::new(limit, Team::from(self.team.engine(card).clone())))
    }
    fn measure(&self, all: &mut Experts, limit: usize, streamed: bool) -> Result<Vec<usize>> {
        if !streamed && self.limit != 0 {
            self.time(all)?;
        }
        (0..self.team.count()).map(|i| {
            if !self.team.takes_experts(i) { return Ok(0) }
            self.team.free(i, false).map(|free| free.saturating_sub(RESERVE).min(limit))
        }).collect()
    }
    fn reads(&self, all: &Experts) -> Vec<usize> {
        all.bytes(runs)
    }
    fn open(&self, all: &Experts, limit: usize, homes: Vec<usize>) -> Result<()> {
        let mut blocks = self.blocks.borrow_mut();
        self.jobs.set((0, 0));
        self.expert_count.set(homes.iter().filter(|&&h| h != AWAY).count() * all.routing.per_layer);
        blocks.clear();
        self.tables.borrow_mut().clear();
        self.pending.borrow_mut().clear();
        let card = Card { team: &self.team, blocks: &mut blocks, all, shrinks: false };
        let lead_takes = self.team.takes_experts(0);
        let mut places = Vec::new();
        for (id, p) in all.ids() {
            let home = homes[id.0];
            if home == AWAY || !runs(p) {
                continue;
            }
            let shape = shape(p);
            let bytes = (shape & !1) + (shape & 1) * GRID_BYTES;
            places.push((id, vram::Place { card: home, shape, bytes }));
            if home > 0 && lead_takes && self.beside.peer_local(home, 1) {
                places.push((id, vram::Place { card: 0, shape, bytes }));
            }
        }
        *self.vram.borrow_mut() = Vram::new(&card, places, Limits { reserve: RESERVE, promised: 0, card: limit })?;
        *self.homes.borrow_mut() = homes;
        Ok(())
    }
    fn fill(&self, all: &Experts) -> Result<()> {
        let Some(v) = &mut *self.vram.borrow_mut() else { return Ok(()) };
        let mut card = Card { team: &self.team, blocks: &mut self.blocks.borrow_mut(), all, shrinks: false };
        v.place(&mut card, &all.usage, usize::MAX, usize::MAX, true)
    }
    fn has(&self, id: Id) -> bool {
        self.vram.borrow().as_ref().is_some_and(|v| v.get(id).is_some())
    }
    fn make_room(&self, all: &Experts, n: usize) -> Result<()> {
        let e = self.team.engine(0);
        self.pending.borrow_mut().clear();
        if n >= LONG {
            let bytes = chunk_bytes(n, self.scratch.get().1);
            self.room(all, bytes)?;
            e.0.reserve(bytes)?;
        }
        self.scratch.set((e.0.watch(), self.scratch.get().1));
        Ok(())
    }
    fn observe(&self, all: &mut Experts, n: usize) -> Result<()> {
        // Collect usage at the pass boundary, never between resident layers.
        let pending = self.pending.take();
        let homes = self.homes.borrow();
        for i in 0..self.team.count() {
            let card = self.team.engine(i);
            let on_card = pending.iter().filter(|(layer, _)| homes[*layer] == i);
            let ids: Vec<_> = on_card.clone().map(|(_, ids)| ids.clone()).collect();
            if ids.is_empty() { continue }
            let values = card.download(&card.join(&ids)?)?;
            let mut start = 0;
            for (layer, ids) in on_card {
                let end = start + ids.elements();
                let rows = ids.elements() / all.routing.used;
                all.usage.observe(*layer, rows, values[start..end].iter().map(|&id| id as usize));
                start = end;
            }
        }
        let (before, row) = self.scratch.get();
        if n >= 128 {
            // A short pass says little about longer ones, as most of its memory does not depend on its length.
            let used = (self.team.engine(0).stats().peak_bytes.saturating_sub(before).saturating_sub(ONCE) / n).clamp(16 << 10, 2 << 20);
            let target = used + used / 8;
            let next = if row == ROW || target > row { target } else { (row * 3 + target) / 4 };
            self.scratch.set((before, next));
        }
        Ok(())
    }
    fn follow(&self, all: &Experts, n: usize) -> Result<()> {
        let Some(v) = &mut *self.vram.borrow_mut() else { return Ok(()) };
        let mut card = Card { team: &self.team, blocks: &mut self.blocks.borrow_mut(), all, shrinks: false };
        v.place(&mut card, &all.usage, v.swaps_after(n), if n >= LONG { 2 } else { 16 }, false)
    }
    fn room(&self, all: &Experts, bytes: usize) -> Result<()> {
        if let Some(v) = &mut *self.vram.borrow_mut() {
            let mut card = Card { team: &self.team, blocks: &mut self.blocks.borrow_mut(), all, shrinks: true };
            for i in 0..self.team.count() {
                v.shrink(&mut card, &all.usage, i, bytes.saturating_add(RESERVE))?;
            }
        }
        Ok(())
    }
    /// A long pass found too little memory. Whether experts can give way to it.
    fn short(&self) -> bool {
        let (before, row) = self.scratch.get();
        let bumped = ((row / 2).saturating_mul(3).max(row.saturating_add(1))).min(4 << 20);
        self.scratch.set((before, bumped));
        self.bytes() > 0
    }
    fn prompt_room(&self) -> Option<(usize, usize)> {
        let (_, bytes) = self.usage();
        let free = self.team.free(0, false).unwrap_or(0).saturating_add(self.team.engine(0).0.spare());
        Some((bytes.saturating_add(free).saturating_sub(RESERVE), self.scratch.get().1))
    }
    fn most(&self) -> usize {
        // Every chunk stages the experts that are not resident, so few long ones are best while enough slots stay.
        let (loaded, bytes) = self.usage();
        if loaded > 0 && loaded < self.expert_count.get() {
            let free = self.team.free(0, false).unwrap_or(0).saturating_add(self.team.engine(0).0.spare());
            chunk_beside_experts(bytes.saturating_add(free).saturating_sub(RESERVE), self.scratch.get().1)
        } else {
            usize::MAX
        }
    }
    fn usage(&self) -> (usize, usize) {
        self.vram.borrow().as_ref().map_or((0, 0), Vram::usage)
    }
    fn jobs(&self) -> (u64, u64) {
        self.jobs.get()
    }
    fn submit(&self, all: &mut Experts, layer: usize, bias: &[f32], scores: &[f32], latent: &[f32]) -> Result<crate::experts::stores::Answer> {
        let e = self.team.engine(0);
        let before = crate::gpu::Device::component(&*e.0, "experts");
        let y = self.local(0, e, all, layer, bias, &e.upload(scores)?, &e.upload(latent)?, &mut || Ok(()))?;
        let pending = e.0.read_later(&[&y.0]);
        crate::gpu::Device::component(&*e.0, before);
        let pending = pending?;
        Ok(Box::new(move || pending.wait()))
    }
}
/// What experts, each at a byte of a buffer, make of their own rows. The same step of all of them goes side by side.
fn abreast(e: &Engine, experts: &[(&Place, &Buffer, usize)], r: &Routing, rows: Vec<Vector>) -> Result<Vec<Vector>> {
    let mul = |&(p, b, at): &(&Place, &Buffer, usize), kind: u32, run: usize, x: &Vector, down: bool, epilogue: Epilogue| {
        let (cols, rows) = if down { (r.width, r.latent) } else { (r.latent, r.width) };
        let batch = x.elements() / cols;
        let y = e.output(batch * rows)?;
        let params = [small(cols)?, small(rows)?, small((at + p.layout().0[run]) / 4)?, small(batch)?, r.cap.to_bits()];
        e.run(Shader::Product(kind, epilogue), &y.0, [b, &x.0, &x.0], small(y.elements())?, &params)?;
        Ok::<_, std::io::Error>(y)
    };
    let all = || experts.iter().zip(&rows);
    let first = all().map(|(j, x)| match &j.0.form {
        Form::Exl3 { up, .. } => e.exl3(j.1, j.2, up, r.latent, r.width, x),
        form => {
            let (first, _) = form.kinds();
            mul(j, first[0], 0, x, false, if first.len() == 1 { Epilogue::Capped } else { Epilogue::Plain })
        }
    }).collect::<Result<Vec<_>>>()?;
    let second = all().map(|(j, x)| match &j.0.form {
        Form::Exl3 { .. } => Ok(None),
        form => form.kinds().0.get(1).map(|&up| mul(j, up, 1, x, false, Epilogue::Plain)).transpose(),
    }).collect::<Result<Vec<_>>>()?;
    let mid = experts.iter().zip(first.into_iter().zip(second)).map(|(j, (a, b))| match (&j.0.form, b) {
        (Form::Exl3 { .. }, _) => e.capped(&a, r.cap),
        (_, Some(b)) => e.gated_sum(&a, &b, r.cap),
        (_, None) => Ok(a),
    }).collect::<Result<Vec<_>>>()?;
    experts.iter().zip(&mid).map(|(j, x)| match &j.0.form {
        Form::Exl3 { down, .. } => e.exl3(j.1, j.2, down, r.width, r.latent, x),
        form => {
            let (first, down) = form.kinds();
            mul(j, down, first.len(), x, true, Epilogue::Plain)
        }
    }).collect()
}


struct Table {
    whole: bool,
    /// All experts have the same formats, and those on the device an address, which `data` has after the rest.
    alike: bool,
    version: u64,
    blocks: Vec<usize>,
    data: Vector,
    bias: Vec<f32>,
}

impl Table {
    fn plan(&self, e: &Engine, r: &Routing, scores: &Vector) -> Result<Vector> {
        let rows = super::standard::rows(scores.elements(), r.per_layer)?;
        let plan = e.output(rows as usize * r.used * 4)?;
        let shader = Shader::Picks { gating: r.gating, biased: !self.bias.is_empty() };
        e.run(shader, &plan.0, [&scores.0, &self.data.0, &scores.0], rows,
            &[small(r.per_layer)?, small(r.used)?, r.scale.to_bits()])?;
        Ok(plan)
    }
}

/// Each block runs only the workgroups whose selected expert lives there.
struct Bank<'a> {
    e: &'a Engine,
    table: &'a Table,
    plan: &'a Vector,
    blocks: &'a [Option<Rc<Buffer>>],
    routing: Routing,
}

impl Bank<'_> {
    fn each(&self, mut work: impl FnMut(u32, &Buffer) -> Result<()>) -> Result<()> {
        for &id in &self.table.blocks {
            work(small(id)?, self.blocks[id].as_ref().ok_or_else(|| bad("missing expert block"))?)?;
        }
        Ok(())
    }

    fn exl3(&self, s: Exl3Slice, x: &Vector, cols: usize, rows: usize, repeat: usize) -> Result<Vector> {
        let count = self.plan.elements() / 4;
        let had = |side, input: &Vector, at, width, copies| {
            let y = self.e.output(count * width)?;
            self.each(|id, b| {
                let params = [HAD as u32, (HAD as f32).sqrt().recip().to_bits(), small(at / 4)?, small(width)?, id, small(copies)?];
                self.e.each_into(Shader::ExpertHadamard(side), &y.0, y.elements(), [&input.0, b, &self.plan.0], &params)
            })?;
            Ok::<_, std::io::Error>(y)
        };
        let x = had(Side::Before, x, s.suh_off, cols, repeat)?;
        let y = self.e.output(count * rows)?;
        self.each(|id, b| {
            let args = [small(cols)?, small(rows)?, small(s.trellis_off / 4)?, id];
            self.e.run(Shader::ExpertExl3(s.k2.into()), &y.0, [b, &x.0, &self.plan.0], small(y.elements())?, &args)
        })?;
        had(Side::After, &y, s.svh_off, rows, 1)
    }

    fn chosen(&self, p: &Place, x: &Vector) -> Result<Vector> {
        let blocks = self.table.blocks.iter().map(|&i| self.blocks[i].as_deref().ok_or_else(|| bad("missing expert block"))).collect::<Result<Vec<_>>>()?;
        chosen(self.e, self.table, self.plan, &blocks, &self.routing, p, x)
    }

    fn run(&self, p: &Place, x: &Vector) -> Result<Vector> {
        let (e, r) = (self.e, self.routing);

        let y = if let Form::Exl3 { up, down } = p.form {
            let mid = e.capped(&self.exl3(up, x, r.latent, r.width, r.used)?, r.cap)?;
            self.exl3(down, &mid, r.width, r.latent, 1)?
        } else {
            let (first, down) = p.form.kinds();
            let offsets = p.layout().0;
            let mul = |kind, run: usize, x: &Vector, down| {
                let (cols, rows) = if down { (r.width, r.latent) } else { (r.latent, r.width) };
                let y = e.output(self.plan.elements() / 4 * rows)?;
                self.each(|id, b| {
                    let args = [small(cols)?, small(rows)?, small(offsets[run] / 4)?, id, small(r.used)?];
                    e.run(Shader::Routed { kind, down, wide: cols.is_multiple_of(256) }, &y.0, [b, &x.0, &self.plan.0], small(y.elements())?, &args)
                })?;
                Ok::<_, std::io::Error>(y)
            };
            let mid = mul(first[0], 0, x, false)?;
            let mid = match first.get(1) {
                Some(&up) => e.gated_sum(&mid, &mul(up, 1, x, false)?, r.cap)?,
                None => e.capped(&mid, r.cap)?,
            };
            mul(down, first.len(), &mid, true)?
        };
        e.each(Shader::Mix, x.elements(), [&y, self.plan, x], &[small(r.latent)?, small(r.used)?])
    }
}


/// What the resident experts make of the input rows, for places that `reads_far` allows. `blocks`: all that the
/// table names.
fn chosen(e: &Engine, table: &Table, plan: &Vector, blocks: &[&Buffer], r: &Routing, p: &Place, x: &Vector) -> Result<Vector> {
    let reach = e.0.reach(blocks.iter().copied())?;
    let slots = plan.elements() / 4;
    if slots != x.elements() / r.latent * r.used {
        return Err(bad("expert plan and input batch differ"));
    }
    let ((first, down), offsets) = (p.form.kinds(), p.layout().0);
    let mul = |kind, run: usize, x: &Buffer, dims: [usize; 2], down, dot, epilogue, arg| {
        let y = e.output(slots.checked_mul(dims[1]).ok_or_else(|| bad("expert product too large"))?)?;
        let buffers = [&*y.0, &*table.data.0, x, &*plan.0];
        let [cols, rows] = [small(dims[0])?, small(dims[1])?];
        let step = shader::chosen_plan(kind, [cols, rows], down, dot, epilogue, buffers, small(offsets[run] / 4)?, [small(r.per_layer)?, small(r.used)?, small(slots)?], arg)?;
        e.0.run_reaching(step, Some(&reach))?;
        Ok::<_, std::io::Error>(y)
    };
    let up = |kind, run, epilogue, arg| {
        let dims = [r.latent, r.width];
        // All experts share the row, so that it is rounded once.
        if e.0.dot4() && shader::rounds(kind, small(r.latent)?) {
            mul(kind, run, &e.0.round(&x.0)?, dims, false, true, epilogue, arg)
        } else {
            mul(kind, run, &x.0, dims, false, false, epilogue, arg)
        }
    };
    let mid = match first.get(1) {
        Some(&second) => {
            let (gate, y) = (up(first[0], 0, Epilogue::Plain, 0.)?, up(second, 1, Epilogue::Plain, 0.)?);
            e.gated_sum(&gate, &y, r.cap)?
        }
        None => up(first[0], 0, Epilogue::Capped, r.cap)?,
    };
    let y = mul(down, first.len(), &mid.0, [r.width, r.latent], true, false, Epilogue::Plain, 0.)?;
    e.each(Shader::Mix, x.elements(), [&y, plan, x], &[small(r.latent)?, small(r.used)?])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::iq;

    #[test]
    #[ignore = "requires Vulkan"]
    fn device_choices_preserve_bias_and_scale() {
        let e = Engine::new(0).unwrap();
        let scores = e.upload(&[0., 1., 1., -2., 0., 0.]).unwrap();
        for softmax in [true, false] {
            for biased in [true, false] {
                let gating = if softmax { crate::experts::routed::Gating::Softmax } else { crate::experts::routed::Gating::Sigmoid };
                let r = Routing { per_layer: 3, used: 2, latent: 1, width: 1, scale: 2., gating, cap: 0. };
                let bias = if biased { vec![1., 0., 0.] } else { vec![] };
                let data = e.upload(&[0., 0., f32::from(biased), 0., 0., 0., 0., 0., 0.]).unwrap();
                let t = Table { version: 0, whole: true, alike: false, blocks: vec![], data, bias };
                let before = e.stats();
                let plan = t.plan(&e, &r, &scores).unwrap();
                assert_eq!(e.stats().downloaded, before.downloaded);
                let choices = e.download(&plan).unwrap();
                for (row, (a, b)) in choices.as_chunks::<8>().0.iter().zip([(0f32, 1f32), (-2., 0.)]) {
                    let prob = |x: f32| if softmax { x.exp() } else { 1. / (1. + (-x).exp()) };
                    let weight = if biased { 2. * prob(a) / (prob(a) + prob(b)) } else { 1. };
                    assert_eq!([row[3], row[7]], if biased { [0., 1.] } else { [1., 2.] });
                    assert!((row[2] - weight).abs() < 1e-5 && (row[6] + weight - 2.).abs() < 1e-5);
                }
            }
        }
    }

    /// Experts side by side give what they give one by one, whatever number of rows each has.
    #[test]
    #[ignore = "requires Vulkan"]
    fn grouped_experts_match_single_ones() {
        let e = Engine::new(0).unwrap();
        let (a, b, n, used) = (256, 512, 70, 3);
        let run = |kind: u32| crate::experts::host::Matrix { file: 0, offset: 0, len: a * b / 32 * if kind == 8 { 34 } else { 18 } };
        for (form, cap) in [(Form::Plain { up: 2, down: 8 }, 8.), (Form::Gated { gate: 8, up: 2, down: 8 }, 0.)] {
            let r = Routing { per_layer: 5, used, latent: a, width: b, scale: 1., gating: crate::experts::routed::Gating::Sigmoid, cap };
            let (first, down) = form.kinds();
            let p = Place { runs: first.into_iter().chain([down]).map(run).collect(), form };
            if !fits(&e, &p, &r) { return }
            let size = p.layout().1;
            let mut data: Vec<u8> = (0..5 * size).map(|i| (i * 193 + i / 7) as u8).collect();
            // Scales of about 1/32, as the first two bytes of each block.
            for x in data.chunks_exact_mut(size) {
                for ((from, m), kind) in p.layout().0.into_iter().zip(&p.runs).zip(form.kinds().0.into_iter().chain([down])) {
                    for c in x[from..from + m.len].chunks_exact_mut(if kind == 8 { 34 } else { 18 }) {
                        c[..2].copy_from_slice(&(if kind == 8 { 0x1400u16 } else { 0x2400 }).to_le_bytes());
                    }
                }
            }
            let (block, _) = allocate(&e, size, 5, true).unwrap();
            e.0.write(&block, 0, &mut &data[..], data.len()).unwrap();
            let input: Vec<f32> = (0..n * a).map(|i| ((i * 37 % 101) as f32 - 50.) / 50.).collect();
            let x = e.upload(&input).unwrap();
            // The first has one row, others end within a panel or at its end, and some tokens have fewer choices.
            let rows: Vec<Vec<(u32, f32)>> = [1, 16, 70, 33, 47].iter().enumerate().map(|(i, &c)| {
                (0..c).map(|t| if i % 2 == 0 { t } else { n as u32 - 1 - t }).map(|t| (t, 0.1 + i as f32 / 8.)).collect()
            }).collect();
            let mut want = vec![0f32; n * a];
            for (i, on) in rows.iter().enumerate().filter(|(i, _)| *i != 4) {
                let some: Vec<f32> = on.iter().flat_map(|r| &input[r.0 as usize * a..][..a]).copied().collect();
                let y = e.download(&abreast(&e, &[(&p, &block, i * size)], &r, vec![e.upload(&some).unwrap()]).unwrap()[0]).unwrap();
                for (&(t, w), y) in on.iter().zip(y.chunks_exact(a)) {
                    want[t as usize * a..][..a].iter_mut().zip(y).for_each(|(to, y)| *to += w * y);
                }
            }
            let most = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(most > 1e-3 && most.is_finite());
            for _ in 0..3 {
                let mut shares = Shares::new(&e, &r, n, 120).unwrap();
                for group in [&[2, 0][..], &[1, 3]] {
                    let units: Vec<_> = group.iter().map(|&i| Unit { place: &p, block: &block, at: i * size, rows: &rows[i] }).collect();
                    shares.run(&e, &r, &units, &x).unwrap();
                }
                let got = e.download(&shares.sum(&e, &r).unwrap()).unwrap();
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!((g - w).abs() <= 3e-3 * most, "cap {cap}, value {i}: {g}, want {w}, most {most}");
                }
            }
        }
    }

    /// Experts that one kernel finds by address give what they give one by one, also when others are not on the device, and
    /// when new ones come right behind the kernels that read them.
    #[test]
    #[ignore = "requires Vulkan"]
    fn chosen_experts_match_single_ones() {
        let e = Engine::new(0).unwrap();
        if !e.0.far() {
            return;
        }
        let used = 4;
        for (latent, kinds) in [256, 1024].into_iter().flat_map(|l| [[8, 2, 8], [3, 6, 7], [10, 11, 13], [16, 17, 18], [19, 41, 19], [21, 22, 21], [23, 29, 22], [12, 14, 39], [1, 13, 10]].map(|k| (l, k))) {
            for (form, cap) in [
                (Form::Gated { gate: kinds[0], up: kinds[1], down: kinds[2] }, 0.),
                (Form::Plain { up: kinds[0], down: kinds[2] }, 8.),
            ] {
                let r = Routing { per_layer: 5, used, latent, width: 512, scale: 1., gating: crate::experts::routed::Gating::Sigmoid, cap };
                let (first, down) = form.kinds();
                let all: Vec<u32> = first.into_iter().chain([down]).collect();
                let len = |kind: u32| latent * 512 / 256 * match kind {
                    1 => 512, 2 => 144, 3 => 160, 6 => 176, 7 => 192, 8 => 272, 10 => 84, 11 => 110, 12 => 144, 13 => 176, 14 => 210, 19 => 50, 39 => 136, 41 => 36,
                    k => iq::Kind::from_gguf(k).unwrap().bytes(),
                };
                let p = Place { runs: all.iter().map(|&k| crate::experts::host::Matrix { file: 0, offset: 0, len: len(k) }).collect(), form };
                assert!(reads_far(&e, &p, &r), "{all:?} with {latent} columns");
                let stride = shape(&p) & !1;
                // Weights around one, whatever the format: halves of an exponent that stays small, in every pair of bytes.
                let bytes = |seed: usize| -> Vec<u8> {
                    let mut data: Vec<u8> = (0..stride).map(|i| ((i + seed) * 193 + (i + seed) / 7) as u8).collect();
                    for ((from, m), &kind) in p.layout().0.into_iter().zip(&p.runs).zip(&all) {
                        let run = &mut data[from..from + m.len];
                        // Where the scales of a block are, and its size. For the rest `ordinary` makes them.
                        let (block, at): (usize, &[usize]) = match kind {
                            1 => (2, &[0]),
                            2 => (18, &[0]),
                            3 => (20, &[0, 2]),
                            6 => (22, &[0]),
                            7 => (24, &[0, 2]),
                            8 => (34, &[0]),
                            10 => (84, &[80, 82]),
                            11 => (110, &[108]),
                            12 => (144, &[0, 2]),
                            13 => (176, &[0, 2]),
                            14 => (210, &[208]),
                            19 => (50, &[0]),
                            39 => (17, &[]),
                            41 => (18, &[0]),
                            k => {
                                let k = iq::Kind::from_gguf(k).unwrap();
                                run.chunks_exact_mut(k.bytes()).for_each(|b| iq::ordinary(k, b));
                                continue;
                            }
                        };
                        for b in run.chunks_exact_mut(block) {
                            if kind == 39 { b[0] = 120 }
                            for &at in at {
                                b[at + 1] = 0x14 | (b[at + 1] & 0x83);
                            }
                        }
                    }
                    data
                };
                // Three experts in two blocks. The one in the middle of the choices and another are not there.
                let class = shape(&p);
                let blocks: Vec<_> = [2, 1].map(|n| allocate(&e, class, n, false).unwrap()).into_iter().collect();
                let homes = [Some((0, 0)), None, Some((1, 0)), Some((0, 1)), None];
                let place = |(b, i): (usize, usize)| blocks[b].1 + i * stride;
                let input: Vec<f32> = (0..latent).map(|i| ((i * 37 % 101) as f32 - 50.) / 50.).collect();
                let x = e.upload(&input).unwrap();
                let mut data = vec![];
                for home in homes {
                    data.extend(home.map_or([u32::MAX, 0], |h| [h.0 as u32, place(h) as u32 / 4]).map(f32::from_bits));
                    data.push(0.);
                }
                for home in homes {
                    data.extend(home.map_or([0; 2], |h: (usize, usize)| blocks[h.0].0.address().unwrap()).map(f32::from_bits));
                }
                let choices = [(3, 0.5), (1, 9.), (0, 0.25), (2, 1.5)];
                let plan: Vec<f32> = choices.iter().flat_map(|&(id, w)| [data[id * 3], data[id * 3 + 1], w, id as f32]).collect();
                let plan = e.upload(&plan).unwrap();
                let table = Table { version: 0, whole: false, alike: true, blocks: vec![0, 1], data: e.upload(&data).unwrap(), bias: vec![] };
                let write = |round: usize| for (id, home) in homes.iter().enumerate() {
                    if let Some(h) = *home {
                        let data = bytes(1000 * round + 77 * id);
                        e.0.write(&blocks[h.0].0, place(h), &mut &data[..], data.len()).unwrap();
                    }
                };
                let want = |round| {
                    write(round);
                    let mut want = vec![0f32; latent];
                    for (id, w) in choices {
                        let Some(h) = homes[id] else { continue };
                        let y = &abreast(&e, &[(&p, &blocks[h.0].0, place(h))], &r, vec![x.clone()]).unwrap()[0];
                        want.iter_mut().zip(e.download(y).unwrap()).for_each(|(to, y)| *to += w * y);
                    }
                    want
                };
                let wants = [0, 1, 2].map(want);
                // Nothing waits in between, so that only barriers keep the rounds apart.
                let made: Vec<_> = [0, 1, 2].map(|round| {
                    write(round);
                    let held: Vec<&Buffer> = blocks.iter().map(|b| &b.0).collect();
                    chosen(&e, &table, &plan, &held, &r, &p, &x).unwrap()
                }).into();
                for (round, (made, want)) in made.iter().zip(&wants).enumerate() {
                    let most = want.iter().fold(0f32, |m, v| m.max(v.abs()));
                    assert!(most > 1e-6 && most.is_finite(), "{all:?}: {most}");
                    for (i, (g, w)) in e.download(made).unwrap().iter().zip(want).enumerate() {
                        assert!((g - w).abs() <= 1e-4 * most, "{all:?}, {latent} columns, cap {cap}, round {round}, value {i}: {g}, want {w}, most {most}");
                    }
                }
                assert!(wants[0] != wants[1]);

                // A second token has different input and choice order. Check both the
                // rounded up projection and the per-choice down projection across rows.
                let second = e.upload(&input.iter().rev().copied().collect::<Vec<_>>()).unwrap();
                let mut next = e.download(&plan).unwrap();
                next.rotate_left(4);
                let next = e.upload(&next).unwrap();
                let held: Vec<&Buffer> = blocks.iter().map(|b| &b.0).collect();
                let single = chosen(&e, &table, &next, &held, &r, &p, &second).unwrap();
                let inputs = e.join(&[x, second]).unwrap();
                let plans = e.join(&[plan, next]).unwrap();
                let before = e.stats();
                let pair = chosen(&e, &table, &plans, &held, &r, &p, &inputs).unwrap();
                let after = e.stats();
                assert_eq!((after.downloaded, after.uploaded), (before.downloaded, before.uploaded));
                assert_eq!(e.download(&pair).unwrap(), [e.download(&made[2]).unwrap(), e.download(&single).unwrap()].concat());
            }
        }
    }

    #[test]
    #[ignore = "requires Vulkan"]
    fn packed_expert_blocks() {
        let e = Engine::new(0).unwrap();
        // Rows of 1024 weights go through the integer products where the device has them.
        for (kind, blocks) in [16, 17, 18, 21, 22, 23, 29, 39].into_iter().flat_map(|k| [(k, 2), (k, 4)]) {
            let k = iq::Kind::from_gguf(kind).unwrap();
            let cols = blocks * iq::BLOCK;
            let mut seed = kind;
            let mut data: Vec<u8> = (0..64 * blocks * k.bytes()).map(|_| {
                seed = seed.wrapping_mul(0x915F_77F5).wrapping_add(1);
                (seed >> 24) as u8
            }).collect();
            for block in data.chunks_exact_mut(k.bytes()) {
                iq::ordinary(k, block);
            }
            let want = iq::floats(k, &data);
            let (b, at) = allocate(&e, data.len().next_multiple_of(16) | 1, 1, false).unwrap();
            e.0.write(&b, at, &mut &data[..], data.len()).unwrap();
            let x = e.upload(&[1.]).unwrap();
            let y = e.output(want.len()).unwrap();
            e.run(Shader::Product(kind, Epilogue::Plain), &y.0, [&b, &x.0, &x.0], want.len() as u32,
                &[1, want.len() as u32, at as u32 / 4]).unwrap();
            assert_eq!(e.download(&y).unwrap(), want, "kind {kind}");
            for batch in [1, 9, 33] {
                let input: Vec<_> = (0..batch * cols).map(|i| (i % 13) as f32 / 13. - 0.5).collect();
                let x = e.upload(&input).unwrap();
                let y = e.output(batch * 64).unwrap();
                e.run(Shader::Product(kind, Epilogue::Plain), &y.0, [&b, &x.0, &x.0], (batch * 64) as u32,
                    &[cols as u32, 64, at as u32 / 4]).unwrap();
                for (row, result) in input.chunks_exact(cols).zip(e.download(&y).unwrap().chunks_exact(64)) {
                    for (i, (w, v)) in want.chunks_exact(cols).zip(result).enumerate() {
                        let dot = row.iter().zip(w).map(|(x, w)| x * w).sum::<f32>();
                        let norm = row.iter().zip(w).map(|(x, w)| (x * w).abs()).sum::<f32>();
                        // Integer products read the input in 8 bits.
                        let rel = if batch >= 8 { 2e-3 } else if cols >= 768 { 5e-3 } else { 1e-5 };
                        assert!((v - dot).abs() <= rel * norm, "kind {kind}, {cols} columns, batch {batch}, row {i}: {v}, want {dot}");
                    }
                }
            }
        }
    }
}
