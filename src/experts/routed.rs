//! Routed experts: where their bytes are, which ones a token uses, and their products on the CPU.
use crate::{
    cpu::{
        ops::{sigmoid, softmax_in_place, swiglu_in_place, top_k},
        packed::{MatrixView, Product, in_ranges, products},
        quant::{BlockQ8K, QK_K, WeightKind, quantize_q8_k_vec},
    },
    experts::{
        host::{HostCache, Matrix},
        usage::{self, Profile, Usage},
    },
    quant::exl3::{self, Banded, Exl3Slice, ExpertScratch},
    sys::{parallel, pool::Held},
};
use std::{
    collections::BTreeMap,
    io::{self, Result},
    path::Path,
    sync::Arc,
};

fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}

/// One expert: its runs of bytes in the files, and its matrices within them, as if the runs were joined.
#[derive(Clone)]
pub struct Place {
    pub runs: Vec<Matrix>,
    pub form: Form,
}
impl Place {
    pub fn len(&self) -> usize {
        self.runs.iter().map(|m| m.len).sum()
    }
    /// Where each run starts when they are stored one after the other, each at a multiple of 16, and the end.
    pub fn layout(&self) -> (Vec<usize>, usize) {
        let (mut at, mut end) = (Vec::with_capacity(self.runs.len()), 0);
        for m in &self.runs {
            at.push(end);
            end = (end + m.len).next_multiple_of(16);
        }
        (at, end)
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// One run. Capped squared ReLU between two matrices.
    Exl3 { up: Exl3Slice, down: Exl3Slice },
    /// A run for each of three matrices of a GGUF type: `down (silu(gate x) * (up x))`.
    Gated { gate: u32, up: u32, down: u32 },
    /// A run for each of two matrices of a GGUF type. Capped squared ReLU between them.
    Plain { up: u32, down: u32 },
}
impl Form {
    /// The GGUF types of the matrices that read the input, and of the one after them.
    pub(crate) fn kinds(&self) -> (Vec<u32>, u32) {
        match *self {
            Self::Exl3 { .. } => (vec![], 0),
            Self::Gated { gate, up, down } => (vec![gate, up], down),
            Self::Plain { up, down } => (vec![up], down),
        }
    }
}
/// The experts of a pass, each with the rows that use it and their weights.
pub type Picks = BTreeMap<usize, Vec<(u32, f32)>>;

/// Splits routed expert picks into rows `0..n` and rows `n..` (rebased to `0..`).
/// Lets a multi-GPU team route once on the lead GPU and dispatch the peer's rows asynchronously
/// without copying `scores` or stalling the host on a second routing download.
pub(crate) fn split_picks(picks: &Picks, n: usize) -> (Picks, Picks) {
    let n = n as u32;
    let (mut head, mut tail) = (Picks::new(), Picks::new());
    for (&id, rows) in picks {
        let (mut h, mut t) = (Vec::new(), Vec::new());
        for &(row, weight) in rows {
            if row < n {
                h.push((row, weight));
            } else {
                t.push((row - n, weight));
            }
        }
        if !h.is_empty() {
            head.insert(id, h);
        }
        if !t.is_empty() {
            tail.insert(id, t);
        }
    }
    (head, tail)
}

/// An expert, and the rows that use it with their weights.
pub(crate) type Job<'a> = (usize, &'a [(u32, f32)]);

pub struct Experts {
    pub(crate) stock: Arc<Stock>,
    pub(crate) usage: Usage,
}
impl std::ops::Deref for Experts {
    type Target = Stock;
    fn deref(&self) -> &Stock {
        &self.stock
    }
}
/// The experts themselves. Any thread can run them.
pub struct Stock {
    places: Vec<Place>,
    ram: HostCache,
    pub(crate) routing: Routing,
}
/// How router logits become expert affinities before top-k selection and normalization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Gating {
    Sigmoid,
    Softmax,
    SqrtSoftplus,
}

/// The shape of the experts, and how a token's scores choose among them.
#[derive(Clone, Copy, Debug)]
pub struct Routing {
    pub per_layer: usize,
    pub used: usize,
    pub latent: usize,
    pub width: usize,
    /// Factor of the weights, which sum to one before it.
    pub scale: f32,
    /// How router logits become expert affinities.
    pub gating: Gating,
    pub cap: f32,
}
impl Routing {
    pub fn fits(&self) -> bool {
        (1..=self.per_layer).contains(&self.used) && self.scale > 0.0
    }
}

/// `max(0, cap * tanh(x / cap))^2`
pub(crate) fn activate(x: &mut [f32], cap: f32) {
    for v in x {
        let t = if *v > 0.0 { cap * (*v / cap).tanh() } else { 0.0 };
        *v = t * t;
    }
}

/// The gate's side `g` of a gated expert, times what it lets through of `u`. Both are capped if `cap` is not 0.
fn gate(g: &mut [f32], u: &mut [f32], cap: f32) {
    if cap > 0. {
        g.iter_mut().for_each(|g| *g = g.min(cap));
        u.iter_mut().for_each(|u| *u = u.clamp(-cap, cap));
    }
    swiglu_in_place(g, u);
}
/// Values between the two products of experts that are not EXL3, at most, unless a single expert has more.
const BETWEEN: usize = 16 << 20;

/// Notes what a pass of `rows` rows used.
pub(crate) fn count(usage: &mut Usage, layer: usize, rows: usize, picks: &Picks) {
    usage.observe(layer, rows, picks.iter().flat_map(|(&e, rows)| std::iter::repeat_n(e, rows.len())));
}

impl Experts {
    /// `places`: every expert of a layer, then those of the next. `name` tells profiles of models apart.
    pub fn open(name: &str, files: &[&Path], places: Vec<Place>, r: Routing, ram: usize) -> Result<Self> {
        Self::with_slots(name, files, places, r, ram, 0)
    }
    pub(crate) fn streamed(name: &str, files: &[&Path], places: Vec<Place>, r: Routing, ram: usize) -> Result<Self> {
        // The driver can still hold one group while the next is being read.
        let runs = places.iter().map(|p| p.runs.len()).max().unwrap_or(0);
        Self::with_slots(name, files, places, r, ram, 2 * r.used * runs)
    }
    fn with_slots(name: &str, files: &[&Path], places: Vec<Place>, r: Routing, ram: usize, minimum: usize) -> Result<Self> {
        let known = |p: &Place| match p.form {
            Form::Exl3 { .. } => p.runs.len() == 1,
            Form::Gated { .. } | Form::Plain { .. } => {
                let (first, down) = p.form.kinds();
                let shapes = first.iter().map(|&k| (k, r.latent, r.width)).chain([(down, r.width, r.latent)]);
                p.runs.len() == first.len() + 1
                    && p.runs.iter().zip(shapes).all(|(m, (kind, cols, rows))| {
                        let kind = WeightKind::from_gguf(kind).filter(|&k| matches!(k, WeightKind::F32 | WeightKind::F16 | WeightKind::BF16) || cols.is_multiple_of(QK_K));
                        kind.and_then(|k| k.row_bytes(cols)).is_some_and(|n| n * rows == m.len)
                    })
            }
        };
        if !places.iter().all(known) {
            return Err(bad("experts in a format without kernels"));
        }
        if places.is_empty() || r.per_layer == 0 || !places.len().is_multiple_of(r.per_layer) || r.used > r.per_layer {
            return Err(bad("incomplete expert layout"));
        }
        let lens: Vec<usize> = places.iter().map(Place::len).collect();
        let runs: Vec<usize> = places.iter().flat_map(|p| p.runs.iter().map(|m| m.len)).collect();
        let cache = HostCache::with_slots(files, &runs, ram, minimum)?.ok_or_else(|| bad("no RAM for experts"))?;
        let bytes: Vec<usize> = lens.chunks(r.per_layer).map(|l| l.iter().sum::<usize>() / l.len()).collect();
        let mut usage = Usage::new(bytes, r.per_layer, 0, true);
        // The most used experts of earlier runs come first.
        let key = usage::key(format!("{name} {} {}", places.len(), lens.iter().sum::<usize>()).as_bytes(), files)?;
        if !cfg!(test) {
            usage.attach(Profile::new(&crate::dirs::state(), key));
        }
        Ok(Self { stock: Arc::new(Stock { places, ram: cache, routing: r }), usage })
    }

    /// The best experts by score plus bias, if there is one. Their weights are the scores without it, normed over the chosen.
    pub(crate) fn route(&mut self, layer: usize, bias: &[f32], scores: &[f32]) -> Picks {
        let rows = scores.len() / self.routing.per_layer;
        let r = self.routing;
        let one = |row: usize| {
            let s = &scores[row * r.per_layer..][..r.per_layer];
            let sqrt_softplus = |x: f32| {
                let sp = if x > 20.0 { x } else { x.max(0.0) + (-x.abs()).exp().ln_1p() };
                sp.sqrt()
            };
            if r.gating != Gating::Softmax && bias.is_empty() {
                // Both sigmoid and sqrt(softplus) are strictly monotone, so only the best need theirs.
                let mut best = top_k(s, r.used);
                match r.gating {
                    Gating::Sigmoid => best.iter_mut().for_each(|b| b.1 = sigmoid(b.1)),
                    Gating::SqrtSoftplus => best.iter_mut().for_each(|b| b.1 = sqrt_softplus(b.1)),
                    Gating::Softmax => unreachable!(),
                }
                let sum: f32 = best.iter().map(|b| b.1).sum();
                best.iter_mut().for_each(|b| b.1 = r.scale * b.1 / sum);
                return best;
            }
            let mut s = s.to_vec();
            match r.gating {
                Gating::Softmax => softmax_in_place(&mut s),
                Gating::Sigmoid => s.iter_mut().for_each(|s| *s = sigmoid(*s)),
                Gating::SqrtSoftplus => s.iter_mut().for_each(|s| *s = sqrt_softplus(*s)),
            }
            let mut keys = s.clone();
            keys.iter_mut().zip(bias).for_each(|(k, b)| *k += b);
            let best = top_k(&keys, r.used);
            let sum: f32 = best.iter().map(|b| s[b.0]).sum();
            best.into_iter().map(|(e, _)| (e, r.scale * s[e] / sum)).collect::<Vec<_>>()
        };
        // Many rows are worth the threads.
        const PART: usize = 64;
        let part = |i: usize| (i * PART..((i + 1) * PART).min(rows)).map(one).collect::<Vec<_>>();
        let best = if rows > PART { parallel::map(rows.div_ceil(PART), part) } else { vec![part(0)] };
        let best = best.into_iter().flatten().enumerate();
        let picks = self.chosen(rows, best.flat_map(|(row, best)| best.into_iter().map(move |(e, w)| (row as u32, e, w))));
        count(&mut self.usage, layer, rows, &picks);
        picks
    }
    /// The same from a choice made elsewhere, for `count` to count: rows, their experts and the weights, with the rows in order. Experts that
    /// there are not have no place in it.
    pub(crate) fn chosen(&self, rows: usize, best: impl Iterator<Item = (u32, usize, f32)>) -> Picks {
        let (n, used) = (self.routing.per_layer, self.routing.used);
        let mut lists: Vec<Vec<(u32, f32)>> = (0..n).map(|_| Vec::with_capacity(2 * rows * used / n)).collect();
        for (row, e, w) in best {
            if let Some(list) = lists.get_mut(e) {
                list.push((row, w));
            }
        }
        lists.into_iter().enumerate().filter(|l| !l.1.is_empty()).collect()
    }

    /// Where the RAM cache gets its memory from now on.
    #[cfg(backend = "cuda")]
    pub(crate) fn memory_from(&self, source: &Arc<crate::sys::pool::Source>) {
        self.ram.memory_from(source);
    }
    #[cfg(any(backend = "cuda", backend = "vulkan"))]
    pub(crate) fn fits_in_ram(&self) -> bool {
        self.ram.fits_all(self.places.iter().map(|p| p.runs.len()).sum())
    }
    /// Fills free RAM in the background, the most used experts first. It pauses while passes fetch.
    #[cfg(any(backend = "cuda", backend = "vulkan"))]
    pub(crate) fn warm(&self, skip: impl Fn((usize, usize)) -> bool) {
        let n = self.routing.per_layer;
        let mut ids: Vec<usize> = (0..self.places.len()).filter(|i| !skip((i / n, i % n))).collect();
        let score = |i: &usize| self.usage.score(i / n, i % n);
        ids.sort_by(|a, b| score(b).total_cmp(&score(a)));
        self.ram.warm(ids.into_iter().flat_map(|i| self.places[i].runs.clone()));
    }
}
impl Stock {
    /// Bytes read, matrix hits, misses, and whether direct I/O remains active.
    pub fn traffic(&self) -> (u64, u64, u64, bool) {
        let (bytes, hits, misses) = self.ram.traffic();
        (bytes, hits, misses, self.ram.direct())
    }
    pub fn layers(&self) -> usize {
        self.places.len() / self.routing.per_layer
    }
    pub(crate) fn place(&self, layer: usize, e: usize) -> &Place {
        &self.places[layer * self.routing.per_layer + e]
    }
    #[cfg(any(backend = "cuda", backend = "vulkan"))]
    pub(crate) fn ids(&self) -> impl Iterator<Item = ((usize, usize), &Place)> {
        self.places.iter().enumerate().map(|(i, p)| ((i / self.routing.per_layer, i % self.routing.per_layer), p))
    }

    /// Bytes that the experts of each layer take in VRAM, without those that `runs` leaves out.
    #[cfg(any(backend = "cuda", backend = "vulkan"))]
    pub(crate) fn bytes(&self, runs: impl Fn(&Place) -> bool) -> Vec<usize> {
        let mut layers = vec![0; self.layers()];
        self.ids().filter(|(_, p)| runs(p)).for_each(|((layer, _), p)| layers[layer] += p.layout().1);
        layers
    }
    /// The runs of each expert, from RAM or on their way there. `keep`: whether RAM should hold on to them.
    pub(crate) fn fetch(&self, layer: usize, ids: &[usize], keep: &[bool]) -> Result<Vec<Vec<Held>>> {
        let places = || ids.iter().map(|&e| self.place(layer, e));
        let of: Vec<Matrix> = places().flat_map(|p| p.runs.clone()).collect();
        let keep: Vec<bool> = places().zip(keep).flat_map(|(p, &k)| vec![k; p.runs.len()]).collect();
        let mut got = self.ram.fetch(&of, &keep).into_iter();
        let all = |p: &Place| got.by_ref().take(p.runs.len()).collect::<Option<Vec<_>>>();
        places().map(all).collect::<Option<Vec<_>>>().ok_or_else(|| bad("no room in RAM for an expert"))
    }
    /// VRAM serves this one now, so RAM gives it up first.
    #[cfg(any(backend = "cuda", backend = "vulkan"))]
    pub(crate) fn demote(&self, layer: usize, e: usize) {
        self.ram.demote(&self.place(layer, e).runs);
    }

    /// Experts of a layer that `fetch` can hold together.
    pub(crate) fn at_once(&self, layer: usize) -> usize {
        let size = self.places[layer * self.routing.per_layer].len() + 4 * 4096 * 3;
        (self.ram.capacity() / size / 2).max(1)
    }

    /// The weighted sum of some experts for each of the `latent` rows, and the seconds it took without the wait for
    /// the disk.
    pub(crate) fn run(&self, layer: usize, jobs: &[Job], latent: &[f32]) -> Result<(Vec<f32>, f64)> {
        let a = self.routing.latent;
        let mut seconds = 0.0;
        let mut sum = vec![0.0; latent.len()];
        if jobs.is_empty() {
            return Ok((sum, 0.0));
        }
        let ids: Vec<usize> = jobs.iter().map(|j| j.0).collect();
        // A long prompt uses many experts once. Those must not push out the ones that replies need.
        let long = latent.len() / a >= 32;
        let keep: Vec<bool> = jobs.iter().map(|j| !long || j.1.len() > 1).collect();
        // As many at a time as RAM surely has room for.
        let group = self.at_once(layer).min(jobs.len());
        let codes = self.codes(jobs, latent);
        for (jobs, (ids, keep)) in jobs.chunks(group).zip(ids.chunks(group).zip(keep.chunks(group))) {
            let held = self.fetch(layer, ids, keep)?;
            if held.iter().flatten().any(|h| h.get().is_none()) {
                return Err(bad("reading an expert failed"));
            }
            let start = std::time::Instant::now();
            let done = self.gguf(layer, ids, &held, jobs, latent, &codes).unwrap_or_else(|| self.exl3(layer, ids, &held, jobs, latent));
            let done = done.ok_or_else(|| bad("reading an expert failed"))?;
            // What each row gets, in the order of the experts.
            let mut parts = vec![vec![]; latent.len() / a];
            for (out, job) in done.iter().zip(jobs) {
                out.chunks_exact(a).zip(job.1).for_each(|(y, &(row, w))| parts[row as usize].push((y, w)));
            }
            parallel::chunks(&mut sum, a, |row, sum| {
                for (y, w) in &parts[row] {
                    sum.iter_mut().zip(*y).for_each(|(s, y)| *s += w * y);
                }
            });
            seconds += start.elapsed().as_secs_f64();
        }
        Ok((sum, seconds))
    }

    /// The rows that the products of packed matrices need, coded once for all experts.
    fn codes(&self, jobs: &[Job], latent: &[f32]) -> Vec<Vec<BlockQ8K>> {
        let a = self.routing.latent;
        // Experts of one model may differ in type, but not in whether they are packed.
        let packed = |p: &Place| p.form.kinds().0.iter().any(|&k| WeightKind::from_gguf(k).is_some_and(WeightKind::coded));
        if !packed(&self.places[0]) || !a.is_multiple_of(QK_K) {
            return vec![vec![]; latent.len() / a];
        }
        let mut used = vec![false; latent.len() / a];
        jobs.iter().flat_map(|j| j.1).for_each(|r| used[r.0 as usize] = true);
        parallel::map(used.len(), |t| if used[t] { quantize_q8_k_vec(&latent[t * a..][..a]) } else { vec![] })
    }

    /// A few experts, each on all threads. None when their format cannot be split.
    fn split(&self, layer: usize, ids: &[usize], held: &[Vec<Held>], jobs: &[Job], latent: &[f32]) -> Option<Vec<Option<Vec<f32>>>> {
        let (a, b) = (self.routing.latent, self.routing.width);
        let (mut ups, mut downs) = (Vec::new(), Vec::new());
        for ((&e, held), job) in ids.iter().zip(held).zip(jobs) {
            let Form::Exl3 { up, down } = self.place(layer, e).form else { return None };
            let data = held[0].get()?;
            let xs: Vec<f32> = job.1.iter().flat_map(|&(row, _)| &latent[row as usize * a..][..a]).copied().collect();
            ups.push(Banded::new(up, data, a, b, &xs)?);
            downs.push((down, data));
        }
        let mid = exl3::banded(&ups, |x| activate(x, self.routing.cap));
        let products = parallel::map(mid.len(), |i| Banded::new(downs[i].0, downs[i].1, b, a, &mid[i]));
        let products = products.into_iter().collect::<Option<Vec<_>>>()?;
        Some(exl3::banded(&products, |_| ()).into_iter().map(Some).collect())
    }

    /// EXL3 experts: a few are each on all threads, many each on one. None when bytes could not be read.
    fn exl3(&self, layer: usize, ids: &[usize], held: &[Vec<Held>], jobs: &[Job], latent: &[f32]) -> Option<Vec<Vec<f32>>> {
        let few = 2 * jobs.len() <= parallel::threads();
        let split = if few { self.split(layer, ids, held, jobs, latent) } else { None };
        split.unwrap_or_else(|| parallel::map(jobs.len(), |i| self.one(self.place(layer, ids[i]), &held[i], jobs[i].1, latent))).into_iter().collect()
    }

    /// Experts of any other type, on the products that all matrices use. None if they are EXL3, and within it when bytes could not
    /// be read.
    fn gguf(&self, layer: usize, ids: &[usize], held: &[Vec<Held>], jobs: &[Job], latent: &[f32], codes: &[Vec<BlockQ8K>]) -> Option<Option<Vec<Vec<f32>>>> {
        if ids.iter().any(|&e| matches!(self.place(layer, e).form, Form::Exl3 { .. })) {
            return None;
        }
        let (mut done, mut from) = (Vec::with_capacity(jobs.len()), 0);
        while from < jobs.len() {
            let (mut to, mut size) = (from, 0);
            while to < jobs.len() && (to == from || size + jobs[to].1.len() * self.routing.width <= BETWEEN) {
                size += jobs[to].1.len() * self.routing.width;
                to += 1;
            }
            let Some(some) = self.some(layer, &ids[from..to], &held[from..to], &jobs[from..to], latent, codes) else { return Some(None) };
            done.extend(some);
            from = to;
        }
        Some(Some(done))
    }
    /// A loop over ranges of rows of all these experts for what goes up, and one for what goes down.
    fn some(&self, layer: usize, ids: &[usize], held: &[Vec<Held>], jobs: &[Job], latent: &[f32], codes: &[Vec<BlockQ8K>]) -> Option<Vec<Vec<f32>>> {
        let (a, b, cap) = (self.routing.latent, self.routing.width, self.routing.cap);
        let (mut ups, mut downs) = (Vec::with_capacity(jobs.len()), Vec::with_capacity(jobs.len()));
        for ((&e, held), job) in ids.iter().zip(held).zip(jobs) {
            let (first, down) = self.place(layer, e).form.kinds();
            let coded: Vec<&[BlockQ8K]> = job.1.iter().map(|r| &codes[r.0 as usize][..]).collect();
            let xs: Vec<&[f32]> = job.1.iter().map(|r| &latent[r.0 as usize * a..][..a]).collect();
            let floats = cap > 0. && first.len() == 2;
            let up = first.iter().zip(held).map(|(&k, h)| Some(Product::new(MatrixView::new(WeightKind::from_gguf(k)?, b, a, h.get()?)?, &coded, &xs, floats)));
            ups.push(up.collect::<Option<Vec<_>>>()?);
            downs.push((MatrixView::new(WeightKind::from_gguf(down)?, a, b, held[first.len()].get()?)?, floats));
        }
        let sizes: Vec<_> = ups.iter().map(|u| u[0].size()).collect();
        let mid = in_ranges(&sizes, |i, rows, outs| {
            let n = rows.len();
            ups[i][0].rows(rows.clone(), outs);
            let Some(up) = ups[i].get(1) else {
                return outs.iter_mut().for_each(|o| activate(o, cap));
            };
            let mut other = vec![0.0; outs.len() * n];
            up.rows(rows, &mut other.chunks_exact_mut(n).collect::<Vec<_>>());
            for (g, u) in outs.iter_mut().zip(other.chunks_exact_mut(n)) {
                gate(g, u, cap);
            }
        });
        let coded = parallel::map(jobs.len(), |i| {
            let (view, floats) = downs[i];
            let plain = !view.kind.coded() || floats && matches!(view.kind, WeightKind::Grid(_));
            mid[i].chunks_exact(b).map(|m| if plain { vec![] } else { quantize_q8_k_vec(m) }).collect::<Vec<_>>()
        });
        let downs: Vec<_> = downs.iter().zip(&mid).zip(&coded).map(|((&(view, floats), mid), coded)| {
            let codes: Vec<&[BlockQ8K]> = coded.iter().map(Vec::as_slice).collect();
            Product::new(view, &codes, &mid.chunks_exact(b).collect::<Vec<_>>(), floats)
        }).collect();
        Some(products(&downs))
    }

    /// One EXL3 expert on the rows that use it. None when its bytes could not be read.
    fn one(&self, p: &Place, held: &[Held], rows: &[(u32, f32)], latent: &[f32]) -> Option<Vec<f32>> {
        let (a, b) = (self.routing.latent, self.routing.width);
        let Form::Exl3 { up, down } = p.form else { return None };
        let xs: Vec<&[f32]> = rows.iter().map(|&(row, _)| &latent[row as usize * a..][..a]).collect();
        let mut out = vec![0.0; xs.len() * a];
        let data = held[0].get()?;
        let act = |x: &mut [f32]| activate(x, self.routing.cap);
        let mut scratch = ExpertScratch::default();
        if !exl3::expert((up, data, 1.0), (down, data, 1.0), a, b, &xs, act, &mut scratch, &mut out) {
            let mut mid = vec![0.0; xs.len() * b];
            exl3::matmul(up, data, a, b, &xs.concat(), xs.len(), &mut mid, 1.0);
            act(&mut mid);
            exl3::matmul(down, data, b, a, &mid, xs.len(), &mut out, 1.0);
        }
        Some(out)
    }
}
impl Drop for Experts {
    fn drop(&mut self) {
        // The next start then ranks from scratch.
        let _ = self.usage.save();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::blocks::{floats, layout};

    #[test]
    #[ignore = "release benchmark of decode misses"]
    fn benchmark_decode_misses() {
        let (a, b, n, kind) = (1024, 1024, 8, 18);
        let (weights, bytes) = layout(kind).unwrap();
        let len = a * b / weights * bytes;
        let mut random = crate::engine::testing::Random(17);
        let data: Vec<_> = (0..2 * n * len).map(|_| (random.bits() >> 8) as u8 % 60).collect();
        let path = std::env::temp_dir().join(format!("passivator-decode-{}", std::process::id()));
        std::fs::write(&path, data).unwrap();
        let places = (0..n).map(|e| Place {
            form: Form::Plain { up: kind, down: kind },
            runs: (2 * e..2 * e + 2).map(|i| Matrix { file: 0, offset: (i * len) as u64, len }).collect(),
        }).collect();
        let r = Routing { per_layer: n, used: n, latent: a, width: b, scale: 1., gating: Gating::Sigmoid, cap: 8. };
        let all = Experts::open("decode", &[path.as_path()], places, r, 1 << 26).unwrap();
        let _ = std::fs::remove_file(path);
        let latent: Vec<_> = (0..a).map(|_| random.unit()).collect();
        for count in [1, 4, 8] {
            let jobs: Vec<Job> = (0..count).map(|e| (e, &[(0, 0.125)][..])).collect();
            let run = || all.run(0, &jobs, &latent).unwrap().0;
            let expected = run();
            let traffic = all.traffic();
            let mut times = Vec::new();
            for _ in 0..11 {
                let start = std::time::Instant::now();
                for _ in 0..100 {
                    assert_eq!(run(), expected);
                }
                times.push(start.elapsed() / 100);
            }
            assert_eq!(traffic.0, all.traffic().0);
            times.sort();
            eprintln!("{count} misses per layer, median {:?}", times[5]);
        }
    }


    /// Experts that come from RAM, alone or many at once, for one row or for many, against the equations.
    /// Types whose products round their inputs to 8 bits have wider limits.
    #[test]
    fn misses_are_right_in_every_format() {
        let (a, b, n) = (256usize, 512usize, 5usize);
        for (kind, near) in [(0u32, 1e-4), (1, 1e-4), (30, 1e-4), (8, 0.07), (12, 0.07), (13, 0.07), (14, 0.07), (10, 1e-3), (11, 1e-3), (18, 0.07), (23, 0.07), (2, 1e-3), (crate::basalt::MXFP8, 1e-3)] {
            for gated in [true, false] {
                let (weights, bytes) = layout(kind).unwrap();
                let (len, runs) = (a * b / weights * bytes, if gated { 3 } else { 2 });
                let mut random = crate::engine::testing::Random(kind + 5);
                let value = |r: &mut crate::engine::testing::Random| 0.1 * r.unit();
                let data: Vec<u8> = match kind {
                    0 => (0..n * runs * len / 4).flat_map(|_| value(&mut random).to_le_bytes()).collect(),
                    1 => (0..n * runs * len / 2).flat_map(|_| crate::quant::half::from_f32(value(&mut random)).to_le_bytes()).collect(),
                    30 => (0..n * runs * len / 2).flat_map(|_| ((value(&mut random).to_bits() >> 16) as u16).to_le_bytes()).collect(),
                    // Four scales near 1, then codes.
                    crate::basalt::MXFP8 => (0..n * runs * len).map(|i| if i % 132 < 4 { 120 + (random.bits() >> 8) as u8 % 6 } else { (random.bits() >> 8) as u8 & 0xbf }).collect(),
                    // Bytes below this one keep all scales small and finite.
                    _ => (0..n * runs * len).map(|_| (random.bits() >> 8) as u8 % 60).collect(),
                };
                let path = std::env::temp_dir().join(format!("passivator-misses-{}-{kind}-{gated}", std::process::id()));
                std::fs::write(&path, &data).unwrap();
                let form = if gated { Form::Gated { gate: kind, up: kind, down: kind } } else { Form::Plain { up: kind, down: kind } };
                let run = |i: usize| Matrix { file: 0, offset: (i * len) as u64, len };
                let places = (0..n).map(|e| Place { form, runs: (0..runs).map(|r| run(e * runs + r)).collect() }).collect();
                let cap = if gated { 0. } else { 8. };
                let r = Routing { per_layer: n, used: 2, latent: a, width: b, scale: 1., gating: Gating::Sigmoid, cap };
                let all = Experts::open("misses", &[path.as_path()], places, r, 1 << 26).unwrap();
                let _ = std::fs::remove_file(&path);
                let latent: Vec<f32> = (0..40 * a).map(|_| random.unit()).collect();
                let w: Vec<Vec<f32>> = data.chunks(len).map(|d| floats(kind, d).unwrap()).collect();
                let times = |w: &[f32], x: &[f64]| -> Vec<f64> { w.chunks(x.len()).map(|w| w.iter().zip(x).map(|(w, x)| f64::from(*w) * x).sum()).collect() };
                let one = |e: usize, row: u32| {
                    let x: Vec<f64> = latent[row as usize * a..][..a].iter().map(|&x| x.into()).collect();
                    let w = &w[e * runs..][..runs];
                    let mut mid = times(&w[0], &x);
                    if gated {
                        mid.iter_mut().zip(times(&w[1], &x)).for_each(|(g, u)| *g *= u / (1. + (-*g).exp()));
                    } else {
                        mid.iter_mut().for_each(|v| *v = (f64::from(cap) * (*v / f64::from(cap)).tanh()).max(0.).powi(2));
                    }
                    times(&w[runs - 1], &mid)
                };
                for uses in [vec![vec![(3u32, 1f32)]], vec![(0..40).map(|r| (r, 0.5)).collect(), vec![(39, 0.25), (1, 1.)], vec![], (5..9).map(|r| (r, 2.)).collect(), vec![(7, 1.)]]] {
                    let jobs: Vec<Job> = uses.iter().enumerate().map(|(e, u)| (e, u.as_slice())).collect();
                    let got = all.run(0, &jobs, &latent).unwrap().0;
                    let mut want = vec![0f64; latent.len()];
                    for (e, uses) in &jobs {
                        for &(row, w) in *uses {
                            want[row as usize * a..][..a].iter_mut().zip(one(*e, row)).for_each(|(s, y)| *s += f64::from(w) * y);
                        }
                    }
                    let size = want.iter().fold(0f64, |m, v| m.max(v.abs()));
                    let off = got.iter().zip(&want).fold(0f64, |m, (g, w)| m.max((f64::from(*g) - w).abs()));
                    assert!(size > 0. && off <= near * size, "type {kind}, gated {gated}, {} experts: off by {off} of {size}", jobs.len());
                }
            }
        }
    }
}
