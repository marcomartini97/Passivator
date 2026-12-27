//! Several GPUs for one model. Each holds some rows of the large matrices, and all of them compute their part of a product
//! at the same time. The first one joins the results. States and caches are there too, and all work but that of experts: the
//! routed experts of a layer are all on one GPU, which chooses among them and runs them (`Team::visit`).
//!
//! The list of GPUs may name one more than once. Each entry then is a device of its own, with a context, streams and memory
//! that the others cannot reach directly. So one card is enough to test all of this, though not to gain any speed.
use super::{Engine, Vector, Weight, driver::Event, layers::{Linear, product}};
use crate::engine::compute::Raw;
use std::{io, ops::Deref, rc::Rc};

fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, why)
}
/// A smaller matrix stays whole: its product takes less time than the copies between GPUs.
const LEAST: usize = 4 << 20;
/// Rows that a block of the kernels takes at once, so parts end at a multiple of it.
const ROWS: usize = 64;

/// A GPU beside the first one.
pub(super) struct Member {
    engine: Engine,
    ordinal: i32,
    /// On the first GPU: the input is there, and the memory for the results.
    ready: Event,
    /// On this one: the results have arrived.
    over: Event,
}
/// The rows of a matrix that another GPU has.
pub(super) struct Share {
    member: Rc<Member>,
    pub(super) weight: Weight,
}

/// Acts as the first GPU wherever an [`Engine`] is asked for.
#[derive(Clone)]
pub struct Team {
    first: Engine,
    ordinal: i32,
    others: Vec<Rc<Member>>,
    shares: Vec<f64>,
    least: usize,
}
impl From<Engine> for Team {
    fn from(first: Engine) -> Self {
        Self { first, ordinal: 0, others: vec![], shares: vec![1.0], least: LEAST }
    }
}
impl Deref for Team {
    type Target = Engine;
    fn deref(&self) -> &Engine {
        &self.first
    }
}
impl Team {
    /// `shares`: how much of a matrix each GPU gets, in any unit. Without them all get the same.
    pub fn open(gpus: &[i32], shares: &[f64]) -> io::Result<Self> {
        let (&ordinal, rest) = gpus.split_first().ok_or_else(|| bad("no GPU"))?;
        let shares = if shares.is_empty() { vec![1.0; gpus.len()] } else { shares.to_vec() };
        if shares.len() != gpus.len() {
            return Err(bad("a split needs a share for each GPU"));
        }
        if !shares.iter().all(|s| s.is_finite() && *s >= 0.0) || shares[0] == 0.0 {
            return Err(bad("shares cannot be negative, and the first GPU needs one"));
        }
        let first = Engine::new(ordinal)?;
        let join = |&ordinal: &i32| {
            let engine = Engine::new(ordinal)?;
            let m = Member { ready: first.0.event()?, over: engine.0.event()?, engine, ordinal };
            m.probe(&first)?;
            Ok(Rc::new(m))
        };
        let others = rest.iter().map(join).collect::<io::Result<_>>()?;
        Ok(Self { first, ordinal, others, shares, least: LEAST })
    }
    /// Splits matrices of `bytes` and more.
    pub fn least(self, bytes: usize) -> Self {
        Self { least: bytes, ..self }
    }
    /// `Engine::timeline` of each GPU.
    pub fn timelines(&self, on: bool) -> io::Result<Vec<Vec<super::Spent>>> {
        (0..self.count()).map(|i| self.engine(i).timeline(on)).collect()
    }
    /// How many GPUs the list has.
    pub fn count(&self) -> usize {
        1 + self.others.len()
    }
    /// GPU `i` of the list.
    pub(super) fn engine(&self, i: usize) -> &Engine {
        if i == 0 { &self.first } else { &self.others[i - 1].engine }
    }
    /// GPU `i` and all others of the list on the same card.
    fn neighbours(&self, i: usize) -> impl Iterator<Item = &Engine> {
        let ordinal = |i: usize| if i == 0 { self.ordinal } else { self.others[i - 1].ordinal };
        (0..self.count()).filter(move |&j| ordinal(j) == ordinal(i)).map(|j| self.engine(j))
    }
    /// Bytes free on GPU `i`. `exact`: only memory in large pieces, for which the pools of its card give back what they keep.
    /// Several on one card have equal shares of what they use and what is free there, so that none counts on memory of another.
    pub(super) fn free(&self, i: usize, exact: bool) -> io::Result<usize> {
        if exact {
            self.trim(i)?;
        }
        // Gaps between the pieces of the pools do not count: only small buffers fit there.
        let kept = |e: &Engine| Ok::<_, io::Error>(if exact { 0 } else { e.0.spare()? as usize });
        let e = self.engine(i);
        let free = e.0.unused()?.0 as usize;
        let (mut all, mut n) = (free, 0);
        for e in self.neighbours(i) {
            all += e.stats().live_bytes + kept(e)?;
            n += 1;
        }
        Ok((free + kept(e)?).min((all / n).saturating_sub(e.stats().live_bytes)))
    }
    /// `Engine::trim` for GPU `i` and its neighbours.
    pub(super) fn trim(&self, i: usize) -> io::Result<()> {
        self.neighbours(i).try_for_each(|e| e.trim().map(drop))
    }
    /// Does `work` on GPU `i`, which is not the first one. It gets copies of `inputs`, and its result of `n` values comes back.
    /// Meanwhile the first GPU goes on with what `work` queues there. Nobody waits here.
    pub(super) fn visit<const N: usize>(
        &self, i: usize, inputs: [&Vector; N], n: usize, work: impl FnOnce([Vector; N]) -> io::Result<Vector>,
    ) -> io::Result<Vector> {
        let m = &self.others[i - 1];
        let out = self.first.vector(n)?;
        self.first.0.mark(&m.ready)?;
        let go = || {
            let d = &m.engine.0;
            d.component(self.first.0.part());
            d.after(&m.ready)?;
            let mut near = Vec::with_capacity(N);
            for x in inputs {
                near.push(m.near(x)?);
            }
            let y = work(near.try_into().map_err(|_| bad("an input is missing"))?)?;
            d.copy_between(&out.0, &y.0)?;
            d.mark(&m.over)?;
            // From here on the first GPU may free or change the inputs, and read the result.
            self.first.0.after(&m.over)
        };
        go().inspect_err(|_| drop(m.engine.synchronize()))?;
        Ok(out)
    }
    /// Free bytes of all GPUs.
    pub fn unused(&self) -> io::Result<usize> {
        (0..self.count()).map(|i| self.engine(i).available_bytes().map(|n| n as usize)).sum()
    }
    /// Bytes in use on each GPU of the list.
    pub fn used(&self) -> Vec<usize> {
        (0..self.count()).map(|i| self.engine(i).stats().live_bytes).collect()
    }

    /// Loads a matrix, split if that is worth it and its format allows it.
    pub(super) fn matrix(&self, raw: Raw) -> io::Result<Linear> {
        let rows = match raw.dims[..] {
            [_, rows] if crate::quant::blocks::divides(raw.kind) && raw.data.len() >= self.least && !self.others.is_empty() => rows as usize,
            _ => return Linear::new(self.first.matrix(raw.kind, raw.dims, raw.data)?),
        };
        let parts = cut(rows, &self.shares);
        let load = |e: &Engine, from: usize, n: usize| {
            let part = raw.rows(from, n)?;
            e.matrix(part.kind, part.dims, part.data)
        };
        let (mut at, mut rest) = (parts[0], vec![]);
        for (member, &n) in self.others.iter().zip(&parts[1..]).filter(|p| *p.1 > 0) {
            rest.push(Share { member: member.clone(), weight: load(&member.engine, at, n)? });
            at += n;
        }
        Ok(Linear::new(load(&self.first, 0, parts[0])?)?.with(rest))
    }
}
/// The rows of each GPU. All but the last end at a multiple of `ROWS`, and the first one has some.
fn cut(rows: usize, shares: &[f64]) -> Vec<usize> {
    let all: f64 = shares.iter().sum();
    let (mut sum, mut at) = (0.0, 0);
    let mut parts: Vec<usize> = shares.iter().enumerate().map(|(i, share)| {
        sum += share;
        let end = ((rows as f64 * sum / all / ROWS as f64).round() as usize * ROWS).clamp(if i == 0 { ROWS } else { at }, rows.max(ROWS)).min(rows);
        let n = end - at;
        at = end;
        n
    }).collect();
    // The rest, after rounding, goes to the last one that has a share.
    let last = shares.iter().rposition(|&s| s > 0.0).unwrap_or(0);
    parts[last] += rows - at;
    parts
}

/// The products that one GPU computes for the first one.
struct Task<'a> {
    member: &'a Member,
    weights: Vec<&'a Weight>,
    /// On the first GPU.
    results: Vec<Vector>,
}
impl Member {
    /// Queues the products and the copies of their results. Nobody waits for them here.
    fn run(&self, part: &'static str, x: &Vector, rows: u32, weights: &[&Weight], results: &[Vector]) -> io::Result<()> {
        let d = &self.engine.0;
        d.component(part);
        d.after(&self.ready)?;
        for (y, to) in several(&self.engine, weights, &self.near(x)?, rows)?.iter().zip(results) {
            d.copy_between(&to.0, &y.0)?;
        }
        d.mark(&self.over)
    }
    /// A copy of `x`, which is on the first GPU. This one waits for that already.
    fn near(&self, x: &Vector) -> io::Result<Vector> {
        let d = &self.engine.0;
        let copy = || {
            let b = Rc::new(d.allocate(x.0.size(), true)?);
            d.copy_between(&b, &x.0)?;
            Ok(b)
        };
        x.0.mirror(d, copy).map(Vector)
    }
    /// Whether values survive the way here and back, so that a system where they do not is refused at the start.
    fn probe(&self, first: &Engine) -> io::Result<()> {
        let x: Vec<f32> = (0..5000).map(|i| i as f32).collect();
        let (there, back, d) = (first.upload(&x)?, first.vector(x.len())?, &self.engine.0);
        let work = || {
            first.0.mark(&self.ready)?;
            d.after(&self.ready)?;
            let near = d.allocate(there.0.size(), true)?;
            d.copy_between(&near, &there.0)?;
            d.copy_between(&back.0, &near)?;
            d.sync()?;
            first.download(&back)
        };
        let got = work();
        if got.is_err() {
            let _ = d.sync();
        }
        if got? == x { Ok(()) } else { Err(io::Error::other(format!("copies between the GPUs and GPU {} fail", self.ordinal))) }
    }
}
fn several(e: &Engine, ws: &[&Weight], x: &Vector, rows: u32) -> io::Result<Vec<Vector>> {
    match ws {
        [w] => Ok(vec![product(e, w, x, rows)?]),
        _ => e.matmul_each(ws, x, rows),
    }
}
/// The products of matrices, some of them split, with the same input on the first GPU, which is `e`.
pub(super) fn products(all: &[&Linear], e: &Engine, x: &Vector) -> io::Result<Vec<Vector>> {
    let cols = all.first().ok_or_else(|| bad("no matrix"))?.input_width();
    let rows = super::rows(x.elements(), cols)?;
    let mut tasks: Vec<Task> = vec![];
    for s in all.iter().flat_map(|m| m.others()) {
        let i = tasks.iter().position(|t| std::ptr::eq(t.member, &*s.member)).unwrap_or_else(|| {
            tasks.push(Task { member: &s.member, weights: vec![], results: vec![] });
            tasks.len() - 1
        });
        tasks[i].results.push(e.vector(rows as usize * s.weight.dims[1] as usize)?);
        tasks[i].weights.push(&s.weight);
    }
    let work = || {
        for t in &tasks {
            e.0.mark(&t.member.ready)?;
            t.member.run(e.0.part(), x, rows, &t.weights, &t.results)?;
        }
        let own = several(e, &all.iter().map(|m| m.own()).collect::<Vec<_>>(), x, rows)?;
        // From here on the first GPU may free or change what the others read and write.
        tasks.iter().try_for_each(|t| e.0.after(&t.member.over))?;
        Ok(own)
    };
    let own = work().inspect_err(|_: &io::Error| {
        // They may still use the input and the results, which go now.
        tasks.iter().for_each(|t| drop(t.member.engine.synchronize()));
    })?;
    // Each task has its results in the order of the matrices.
    let mut results: Vec<_> = tasks.iter().map(|t| t.results.iter()).collect();
    let mut join = |(m, own): (&&Linear, Vector)| {
        if m.others().is_empty() {
            return Ok(own);
        }
        let wide = m.output_width();
        let (out, mut at) = (e.vector(rows as usize * wide)?, 0);
        let mut put = |part: &Vector| {
            let n = part.elements() / rows as usize;
            let done = e.0.copy_columns(&out.0, 4 * wide, 4 * at, &part.0, 4 * n, rows as usize);
            at += n;
            done
        };
        put(&own)?;
        for s in m.others() {
            let i = tasks.iter().position(|t| std::ptr::eq(t.member, &*s.member));
            put(i.and_then(|i| results[i].next()).ok_or_else(|| bad("a part is missing"))?)?;
        }
        Ok(out)
    };
    all.iter().zip(own).map(&mut join).collect()
}
/// Whether a launch takes all of these together.
pub(super) fn alike(all: &[&Linear]) -> bool {
    all.iter().all(|m| m.plain_kind() && m.input_width() == all[0].input_width())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::Layer;

    #[test]
    fn parts_cover_all_rows() {
        assert_eq!(cut(1000, &[1.0, 1.0]), [512, 488]);
        assert_eq!(cut(1024, &[3.0, 1.0]), [768, 256]);
        assert_eq!(cut(1000, &[1.0, 0.0, 1.0]), [512, 0, 488]);
        assert_eq!(cut(1000, &[1.0, 1.0, 0.0]), [512, 488, 0]);
        assert_eq!(cut(40, &[1.0, 1.0]), [40, 0]);
        for rows in [1, 63, 64, 65, 129, 777, 4096] {
            for shares in [&[1.0, 9.0][..], &[0.01, 1.0, 1.0], &[1.0], &[5.0, 0.0, 0.1, 2.0]] {
                let parts = cut(rows, shares);
                assert!(parts.iter().sum::<usize>() == rows && parts[0] > 0, "{rows} {shares:?}: {parts:?}");
                assert!(parts.iter().zip(shares).all(|(n, s)| *n == 0 || *s > 0.0));
            }
        }
    }
    #[test]
    fn refuses_bad_shares() {
        assert!(Team::open(&[], &[]).is_err());
        assert!(Team::open(&[0, 0], &[1.0]).is_err());
        assert!(Team::open(&[0, 0], &[0.0, 1.0]).is_err());
        assert!(Team::open(&[0, 0], &[1.0, -1.0]).is_err());
        assert!(Team::open(&[0, 0], &[1.0, f64::NAN]).is_err());
    }

    /// Finite weights of each type: small floats, or blocks with small scales.
    fn matrix(kind: u32, cols: usize, rows: usize) -> Raw {
        let x: Vec<f32> = (0..cols * rows).map(|i| ((i * 7919 + i / 31) % 201) as f32 / 100.0 - 1.0).collect();
        let half = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
        let dims = vec![cols as u64, rows as u64];
        match kind {
            0 => Raw::of_floats(&x, dims),
            30 => Raw { kind, dims, data: x.into_iter().flat_map(half).collect() },
            8 => Raw::of_floats(&x, dims).smaller().unwrap(),
            _ => {
                let size = crate::quant::blocks::bytes(kind, &dims).unwrap() as usize;
                let block = size / (cols * rows / 256);
                let mut data: Vec<u8> = (0..size).map(|i| (i * 37 + i / 251) as u8).collect();
                // Q6_K ends with the scale of its block, a half float.
                data.chunks_exact_mut(block).for_each(|b| b[block - 2..].copy_from_slice(&0x1400u16.to_le_bytes()));
                Raw { kind, dims, data }
            }
        }
    }
    fn values(n: usize, seed: usize) -> Vec<f32> {
        (0..n).map(|i| (((i + seed) * 104_729) % 1009) as f32 / 500.0 - 1.0).collect()
    }
    fn near(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        let size = (want.iter().map(|v| v * v).sum::<f32>() / want.len() as f32).sqrt();
        assert!(size > 0.0, "{what}");
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            assert!((a - b).abs() <= 1e-5 * size, "{what}, value {i}: {a}, not {b}");
        }
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn split_products_are_the_same() {
        let gpus: [(&[i32], &[f64]); 4] = [(&[0, 0], &[]), (&[0, 0], &[3.0, 1.0]), (&[0, 0], &[1.0, 5.0]), (&[0, 0, 0], &[1.0, 1.0, 2.0])];
        for (gpus, shares) in gpus {
            let team = Team::open(gpus, shares).unwrap().least(1);
            for kind in [0, 30, 8, 14] {
                let (cols, heights) = (512, [777, 1024]);
                let whole = heights.map(|n| { let r = matrix(kind, cols, n); Linear::new(team.first.matrix(r.kind, r.dims, r.data).unwrap()).unwrap() });
                let split = heights.map(|n| team.matrix(matrix(kind, cols, n)).unwrap());
                for (s, n) in split.iter().zip(heights) {
                    assert_eq!((s.others().len(), s.output_width(), s.input_width()), (gpus.len() - 1, n, cols));
                    assert!(s.plain().is_none());
                }
                for rows in [1, 2, 5, 40, 300] {
                    let x = team.upload(&values(cols * rows, rows)).unwrap();
                    let what = format!("{gpus:?} {shares:?} type {kind}, {rows} rows");
                    let (s, w) = ([&split[0], &split[1]], [&whole[0], &whole[1]]);
                    let (got, want) = (Linear::forward_each(&s, &team, &x).unwrap(), Linear::forward_each(&w, &team, &x).unwrap());
                    for (a, b) in got.iter().zip(&want) {
                        near(&team.download(a).unwrap(), &team.download(b).unwrap(), &what);
                    }
                    // A split and a whole one together, and one alone.
                    let mixed = Linear::forward_each(&[&whole[0], &split[1]], &team, &x).unwrap();
                    for (a, b) in mixed.iter().zip(&want) {
                        near(&team.download(a).unwrap(), &team.download(b).unwrap(), &what);
                    }
                    let (a, b) = (split[0].forward(&team, &x).unwrap(), whole[0].forward(&team, &x).unwrap());
                    near(&team.download(&a).unwrap(), &team.download(&b).unwrap(), &what);
                }
            }
        }
    }
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn each_gpu_has_its_rows_and_no_value_goes_through_the_host() {
        let team = Team::open(&[0, 0], &[3.0, 1.0]).unwrap().least(1);
        let (a, b) = (team.matrix(matrix(8, 1024, 2048)).unwrap(), team.matrix(matrix(8, 1024, 2048)).unwrap());
        let bytes = 1024 * 2048 / 32 * 34;
        let used = team.used();
        assert!(used[0] >= 2 * bytes / 4 * 3 && used[0] < 2 * bytes && used[1] >= 2 * bytes / 4 && used[1] < bytes, "{used:?}");
        let stats = || (0..2).map(|i| team.engine(i).stats()).collect::<Vec<_>>();
        let x = team.upload(&values(1024 * 7, 3)).unwrap();
        // The second product uses the copy of the input that the first one made.
        let pass = || (a.forward(&team, &x).unwrap(), b.forward(&team, &x).unwrap());
        drop(pass());
        team.others[0].engine.synchronize().unwrap();
        let before = stats();
        for _ in 0..50 {
            drop(pass());
        }
        for (now, before) in stats().iter().zip(&before) {
            assert_eq!((now.uploaded, now.downloaded), (before.uploaded, before.downloaded));
            assert_eq!((now.launches - before.launches, now.allocations), (100, before.allocations));
            assert_eq!(now.live_bytes, before.live_bytes);
        }
    }
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn changed_inputs_reach_the_other_gpu() {
        let team = Team::open(&[0, 0], &[]).unwrap().least(1);
        let (raw, small) = (matrix(30, 256, 512), matrix(30, 256, 64));
        let whole = Linear::new(team.first.matrix(raw.kind, raw.dims.clone(), raw.data.clone()).unwrap()).unwrap();
        let split = team.matrix(raw).unwrap();
        assert!(team.matrix(small).unwrap().others().is_empty());
        let x = team.upload(&values(256 * 3, 1)).unwrap();
        for seed in 2..30 {
            drop(split.forward(&team, &x).unwrap());
            // In place, right behind the product that reads it.
            team.first.0.copy(&x.0, 0, &team.upload(&values(256 * 3, seed)).unwrap().0).unwrap();
            let (got, want) = (split.forward(&team, &x).unwrap(), whole.forward(&team, &x).unwrap());
            near(&team.download(&got).unwrap(), &team.download(&want).unwrap(), "changed");
        }
        assert!(split.embedding(&team, 0).is_err());
        assert!(split.forward(&Engine::new(0).unwrap(), &x).is_err());
    }
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn one_card_is_not_counted_twice() {
        let (one, team) = (Team::open(&[0], &[]).unwrap(), Team::open(&[0, 0], &[]).unwrap());
        let near = |a: usize, b: usize| a.abs_diff(b) < 64 << 20;
        let all = one.free(0, true).unwrap();
        let free = || [0, 1].map(|i| team.free(i, false).unwrap());
        assert!(free().iter().all(|&n| near(n, all / 2)), "{:?} of {all}", free());
        // What one takes is missing there only.
        let held = team.engine(1).block(512 << 20).unwrap();
        assert!(near(free()[0], all / 2) && near(free()[1], all / 2 - (512 << 20)), "{:?} of {all}", free());
        drop(held);
    }
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn large_buffers_do_not_count_on_gaps_in_the_pools() {
        let one = Team::open(&[0], &[]).unwrap();
        // The pool takes more than this from the card, and keeps the rest.
        let small = one.upload(&[1.0; 5000]).unwrap();
        let (exact, any) = (one.free(0, true).unwrap(), one.free(0, false).unwrap());
        let (free, kept, _) = one.0.unused().unwrap();
        assert!(kept > 0 && exact == free as usize && any == exact, "{exact} {any} {free} {kept}");
        // What a pass gave back to the pool does count.
        let len = 100 << 20;
        drop(one.0.allocate(len, true).unwrap());
        assert!((one.0.unused().unwrap().0 as usize) + len <= exact);
        assert!(one.free(0, false).unwrap() >= exact);
        drop(small);
    }
}
