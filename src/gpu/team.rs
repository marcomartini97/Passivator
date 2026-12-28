//! Several GPUs for one model, shared by CUDA and Vulkan over [`Device`].
//! Supports both same-backend multi-GPU peers and cross-backend heterogeneous shards
//! (e.g. CUDA + Vulkan) via [`ShardDevice`](super::registry::ShardDevice).
use super::{
    DefaultDevice,
    device::{Buffer, Device},
    layers::{Linear, product},
    profile::Spent,
    registry::{BackendKind, DeviceSpec, ShardDevice, ShardWeight, open_shard},
    standard::{Engine, Vector, Weight, rows},
};
use crate::experts::stores::Beside;
use crate::engine::{
    compute::Raw,
    gpu::{LEAST, Split, cut},
};
use std::{io, ops::Deref, rc::Rc};

fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, why)
}

/// A same-backend GPU beside the first one.
pub(crate) struct Member<D: Device> {
    engine: Engine<D>,
    ordinal: i32,
    limited: bool,
    /// On the first GPU: the input is there, and the memory for the results.
    ready: D::Event,
    /// On this one: the results have arrived.
    over: D::Event,
}
/// The rows of a matrix that another same-backend GPU has.
pub(crate) struct Share<D: Device> {
    member: Rc<Member<D>>,
    pub(crate) weight: Weight<D>,
}
/// The rows of a matrix resident on a different-backend GPU shard (e.g. Vulkan beside CUDA).
pub(crate) struct RemoteShare {
    pub(crate) weight: Box<dyn ShardWeight>,
}

/// Acts as the first GPU wherever an [`Engine`] is asked for.
pub struct Team<D: Device = DefaultDevice> {
    first: Engine<D>,
    ordinal: i32,
    /// Whether there is a limit to its bytes.
    limited: bool,
    others: Vec<Rc<Member<D>>>,
    remotes: Vec<Rc<dyn ShardDevice>>,
    /// With a share for each.
    split: Split,
    least: usize,
}
impl<D: Device> Clone for Team<D> {
    fn clone(&self) -> Self {
        Self {
            first: self.first.clone(),
            ordinal: self.ordinal,
            limited: self.limited,
            others: self.others.clone(),
            remotes: self.remotes.clone(),
            split: self.split.clone(),
            least: self.least,
        }
    }
}
impl<D: Device> From<Engine<D>> for Team<D> {
    fn from(first: Engine<D>) -> Self {
        Self { first, ordinal: 0, limited: false, others: vec![], remotes: vec![], split: Split { shares: vec![1.0], ..Split::default() }, least: LEAST }
    }
}
impl<D: Device> Deref for Team<D> {
    type Target = Engine<D>;
    fn deref(&self) -> &Engine<D> {
        &self.first
    }
}
impl<D: Device> Team<D> {
    /// `shares`: how much of a matrix each GPU gets, in any unit. Without them all get the same.
    pub fn open(gpus: &[i32], shares: &[f64]) -> io::Result<Self> {
        let specs: Vec<DeviceSpec> = gpus
            .iter()
            .map(|&ordinal| DeviceSpec { backend: None, ordinal, limit: None })
            .collect();
        let primary = D::NAME.parse::<BackendKind>().unwrap_or(BackendKind::Cuda);
        Self::open_specs(primary, &specs, &Split { shares: shares.to_vec(), ..Split::default() })
    }
    /// Opens a team that may span multiple backends (e.g. `0:cuda,0:vulkan`).
    /// The first entry runs on the primary backend `primary`; subsequent entries on the same
    /// backend use native peer transfers, while entries on other backends attach as heterogeneous shards.
    pub fn open_specs(primary: BackendKind, specs: &[DeviceSpec], split: &Split) -> io::Result<Self> {
        let (&first_spec, rest) = specs.split_first().ok_or_else(|| bad("no GPU"))?;
        if let Some(b) = first_spec.backend && b != primary {
            return Err(bad(&format!("first GPU must use the primary backend {primary}, got {b}")));
        }
        let shares = &split.shares;
        let shares = if shares.is_empty() { vec![1.0; specs.len()] } else { shares.to_vec() };
        if shares.len() != specs.len() {
            return Err(bad("a split needs a share for each GPU"));
        }
        if !shares.iter().all(|s| s.is_finite() && *s >= 0.0) || shares[0] == 0.0 {
            return Err(bad("shares cannot be negative, and the first GPU needs one"));
        }
        let open = |spec: DeviceSpec| {
            let e = Engine::<D>::new(spec.ordinal)?;
            spec.limit.into_iter().for_each(|n| e.0.limit(n));
            Ok::<_, io::Error>(e)
        };
        let first = open(first_spec)?;
        let mut others = Vec::new();
        let mut remotes = Vec::new();
        let mut ordered_shares = vec![shares[0]];
        let mut remote_shares = Vec::new();
        for (&spec, &share) in rest.iter().zip(&shares[1..]) {
            if let Some(other) = spec.backend.filter(|&b| b != primary) {
                let shard = open_shard(other, spec.ordinal)?;
                spec.limit.into_iter().for_each(|n| shard.limit(n));
                remotes.push(shard);
                remote_shares.push(share);
            } else {
                let engine = open(spec)?;
                let m = Member { ready: first.0.event()?, over: engine.0.event()?, engine, ordinal: spec.ordinal, limited: spec.limit.is_some() };
                m.probe(&first)?;
                others.push(Rc::new(m));
                ordered_shares.push(share);
            }
        }
        ordered_shares.extend(remote_shares);
        Ok(Self {
            first,
            ordinal: first_spec.ordinal,
            limited: first_spec.limit.is_some(),
            others,
            remotes,
            split: Split { shares: ordered_shares, ..split.clone() },
            least: LEAST,
        })
    }
    /// Splits matrices of `bytes` and more.
    pub fn least(self, bytes: usize) -> Self {
        Self { least: bytes, ..self }
    }
    /// `Engine::timeline` of each GPU, those of other backends last.
    pub fn timelines(&self, on: bool) -> io::Result<Vec<Vec<Spent>>> {
        let own = (0..self.count()).map(|i| self.engine(i).0.timeline(on));
        own.chain(self.remotes.iter().map(|r| r.timeline(on))).collect()
    }
    /// Waits for all work on all GPUs.
    pub(crate) fn finish(&self) -> io::Result<()> {
        (0..self.count()).try_for_each(|i| self.engine(i).synchronize())?;
        self.remotes.iter().try_for_each(|r| r.synchronize())
    }
    /// The experts of GPUs of other backends, at most `limit` bytes on each.
    pub(crate) fn beside(&self, limit: usize) -> Beside {
        let some = self.split.experts && limit > 0;
        Beside::new(self.remotes.iter().filter(|_| some).filter_map(|r| r.experts(limit)).collect())
    }
    /// Bytes in use on each GPU, those of other backends last, and what of that is for experts.
    pub(crate) fn used_with(&self, own: impl Iterator<Item = usize>, beside: &Beside) -> Vec<[usize; 2]> {
        let live = self.used().into_iter().zip(own);
        let others = beside.bytes().into_iter().chain(std::iter::repeat(0));
        live.chain(self.remotes.iter().map(|r| r.live_bytes()).zip(others)).map(|(all, experts)| [all, experts]).collect()
    }
    /// How many same-backend GPUs the list has.
    pub fn count(&self) -> usize {
        1 + self.others.len()
    }
    /// Cross-backend remote shards attached to this team.
    pub fn remotes(&self) -> &[Rc<dyn ShardDevice>] {
        &self.remotes
    }
    /// GPU `i` of the same-backend list.
    pub(crate) fn engine(&self, i: usize) -> &Engine<D> {
        if i == 0 { &self.first } else { &self.others[i - 1].engine }
    }
    /// Whether GPU `i` may have experts.
    pub(crate) fn takes_experts(&self, i: usize) -> bool {
        i == 0 || self.split.experts
    }
    /// GPU `i` and all others of the list on the same card.
    fn neighbours(&self, i: usize) -> impl Iterator<Item = &Engine<D>> {
        let ordinal = |i: usize| if i == 0 { self.ordinal } else { self.others[i - 1].ordinal };
        (0..self.count()).filter(move |&j| ordinal(j) == ordinal(i)).map(|j| self.engine(j))
    }
    /// Bytes free on GPU `i`. `exact`: only memory in large pieces, for which the pools of its card give back what they keep.
    pub(crate) fn free(&self, i: usize, exact: bool) -> io::Result<usize> {
        if exact {
            self.trim(i)?;
        }
        let kept = |e: &Engine<D>| Ok::<_, io::Error>(if exact { 0 } else { e.0.spare()? as usize });
        let e = self.engine(i);
        let free = e.0.free_bytes()? as usize;
        // Those with a limit know their part of the card.
        if if i == 0 { self.limited } else { self.others[i - 1].limited } {
            return Ok(free + kept(e)?);
        }
        let (mut all, mut n) = (free, 0);
        for e in self.neighbours(i) {
            all += e.stats().live_bytes + kept(e)?;
            n += 1;
        }
        Ok((free + kept(e)?).min((all / n).saturating_sub(e.stats().live_bytes)))
    }
    /// `Engine::trim` for GPU `i` and its neighbours.
    pub(crate) fn trim(&self, i: usize) -> io::Result<()> {
        self.neighbours(i).try_for_each(|e| e.trim().map(drop))
    }
    /// Does `work` on GPU `i`, which is not the first one.
    pub(crate) fn visit<const N: usize>(
        &self,
        i: usize,
        inputs: [&Vector<D>; N],
        n: usize,
        work: impl FnOnce([Vector<D>; N]) -> io::Result<Vector<D>>,
    ) -> io::Result<Vector<D>> {
        let m = &self.others[i - 1];
        let out = self.first.output(n)?;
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
            self.first.0.after(&m.over)
        };
        go().inspect_err(|_| drop(m.engine.synchronize()))?;
        Ok(out)
    }
    /// Free bytes of each GPU (same-backend first, then remote shards).
    pub fn unused(&self) -> io::Result<Vec<u64>> {
        let mut out: Vec<u64> = (0..self.count())
            .map(|i| self.engine(i).available_bytes())
            .collect::<io::Result<_>>()?;
        for r in &self.remotes {
            out.push(r.available_bytes()?);
        }
        Ok(out)
    }
    /// Bytes in use on each same-backend GPU.
    pub fn used(&self) -> Vec<usize> {
        (0..self.count()).map(|i| self.engine(i).stats().live_bytes).collect()
    }

    /// Loads a matrix, split across same-backend peers and/or cross-backend remote shards
    /// when its size and format allow it.
    pub(crate) fn matrix(&self, raw: Raw) -> io::Result<Linear<D>> {
        let total_others = self.others.len() + self.remotes.len();
        let rows = match raw.dims[..] {
            [_, rows]
                if crate::quant::blocks::divides(raw.kind)
                    && self.split.matrices
                    && raw.data.len() >= self.least
                    && total_others > 0 =>
            {
                rows as usize
            }
            _ => return Linear::new(D::matrix(&self.first, raw.kind, raw.dims, raw.data)?),
        };
        let parts = cut(rows, &self.split.shares);
        let load = |e: &Engine<D>, from: usize, n: usize| {
            let part = raw.rows(from, n)?;
            D::matrix(e, part.kind, part.dims, part.data)
        };
        let (mut at, mut rest, mut remotes) = (parts[0], vec![], vec![]);
        for (member, &n) in self.others.iter().zip(&parts[1..1 + self.others.len()]) {
            if n > 0 {
                rest.push(Share { member: member.clone(), weight: load(&member.engine, at, n)? });
                at += n;
            }
        }
        for (shard, &n) in self.remotes.iter().zip(&parts[1 + self.others.len()..]) {
            if n > 0 {
                let part = raw.rows(at, n)?;
                remotes.push(RemoteShare { weight: shard.load_matrix(part)? });
                at += n;
            }
        }
        Ok(Linear::new(load(&self.first, 0, parts[0])?)?.with(rest, remotes))
    }
}

/// The products that one same-backend GPU computes for the first one.
struct Task<'a, D: Device> {
    member: &'a Member<D>,
    weights: Vec<&'a Weight<D>>,
    /// On the first GPU.
    results: Vec<Vector<D>>,
}
impl<D: Device> Member<D> {
    fn run(
        &self,
        part: &'static str,
        x: &Vector<D>,
        rows: u32,
        weights: &[&Weight<D>],
        results: &[Vector<D>],
    ) -> io::Result<()> {
        let d = &self.engine.0;
        d.component(part);
        d.after(&self.ready)?;
        for (y, to) in several(&self.engine, weights, &self.near(x)?, rows)?.iter().zip(results) {
            d.copy_between(&to.0, &y.0)?;
        }
        d.mark(&self.over)
    }
    fn near(&self, x: &Vector<D>) -> io::Result<Vector<D>> {
        let d = &self.engine.0;
        let copy = || {
            let b = Rc::new(d.allocate(x.0.size(), true)?);
            d.copy_between(&b, &x.0)?;
            Ok(b)
        };
        x.0.mirror(d, copy).map(Vector)
    }
    fn probe(&self, first: &Engine<D>) -> io::Result<()> {
        let x: Vec<f32> = (0..5000).map(|i| i as f32).collect();
        let (there, back, d) = (first.upload(&x)?, first.output(x.len())?, &self.engine.0);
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
        if got? == x {
            Ok(())
        } else {
            Err(io::Error::other(format!("copies between the GPUs and GPU {} fail", self.ordinal)))
        }
    }
}
fn several<D: Device>(e: &Engine<D>, ws: &[&Weight<D>], x: &Vector<D>, rows: u32) -> io::Result<Vec<Vector<D>>> {
    match ws {
        [w] => Ok(vec![product(e, w, x, rows)?]),
        _ => D::matmul_each(e, ws, x, rows),
    }
}
/// The products of matrices, some of them split across same-backend peers and/or cross-backend shards,
/// with the same input on the first GPU `e`.
pub(crate) fn products<D: Device>(all: &[&Linear<D>], e: &Engine<D>, x: &Vector<D>) -> io::Result<Vec<Vector<D>>> {
    let cols = all.first().ok_or_else(|| bad("no matrix"))?.input_width();
    let n = rows(x.elements(), cols)?;
    let mut tasks: Vec<Task<D>> = vec![];
    for s in all.iter().flat_map(|m| m.others()) {
        let i = tasks.iter().position(|t| std::ptr::eq(t.member, &*s.member)).unwrap_or_else(|| {
            tasks.push(Task { member: &s.member, weights: vec![], results: vec![] });
            tasks.len() - 1
        });
        tasks[i].results.push(e.output(n as usize * s.weight.dims[1] as usize)?);
        tasks[i].weights.push(&s.weight);
    }
    let has_remote = all.iter().any(|m| !m.remotes().is_empty());
    let host_x = if has_remote { Some(e.download(x)?) } else { None };
    let work = || {
        for t in &tasks {
            e.0.mark(&t.member.ready)?;
            t.member.run(e.0.part(), x, n, &t.weights, &t.results)?;
        }
        let own = several(e, &all.iter().map(|m| m.own()).collect::<Vec<_>>(), x, n)?;
        tasks.iter().try_for_each(|t| e.0.after(&t.member.over))?;
        Ok(own)
    };
    let own = work().inspect_err(|_: &io::Error| {
        tasks.iter().for_each(|t| drop(t.member.engine.synchronize()));
    })?;
    let mut results: Vec<_> = tasks.iter().map(|t| t.results.iter()).collect();
    let mut join = |(m, own): (&&Linear<D>, Vector<D>)| {
        if !m.is_split() {
            return Ok(own);
        }
        let wide = m.output_width();
        let (out, mut at) = (e.output(n as usize * wide)?, 0);
        let mut put = |part: &Vector<D>| {
            let k = part.elements() / n as usize;
            let done = e.0.copy_columns(&out.0, 4 * wide, 4 * at, &part.0, 4 * k, n as usize);
            at += k;
            done
        };
        put(&own)?;
        for s in m.others() {
            let i = tasks.iter().position(|t| std::ptr::eq(t.member, &*s.member));
            put(i.and_then(|i| results[i].next()).ok_or_else(|| bad("a part is missing"))?)?;
        }
        if let Some(hx) = host_x.as_deref() {
            for r in m.remotes() {
                let y = r.weight.forward_host(hx)?;
                let uploaded = e.upload(&y)?;
                put(&uploaded)?;
            }
        }
        Ok(out)
    };
    all.iter().zip(own).map(&mut join).collect()
}
/// Whether a launch takes all of these together.
pub(crate) fn alike<D: Device>(all: &[&Linear<D>]) -> bool {
    all.iter().all(|m| m.plain_kind() && m.input_width() == all[0].input_width())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(any(backend = "cuda", backend = "vulkan"))]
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
                assert_eq!(parts.len(), shares.len());
                assert_eq!(parts.iter().sum::<usize>(), rows);
                assert!(parts[0] > 0);
            }
        }
    }

    #[cfg(backend = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn split_products_match_one_gpu() {
        let team = Team::<crate::gpu::cuda::Device>::open(&[0, 0], &[3.0, 1.0]).unwrap().least(0);
        let one = Engine::<crate::gpu::cuda::Device>::new(0).unwrap();
        let raw = |cols: usize, rows: usize, by: usize| {
            let x: Vec<f32> = (0..cols * rows).map(|i| ((i * by + 7) % 997) as f32 / 498.5 - 1.).collect();
            Raw::of_floats(&x, vec![cols as u64, rows as u64])
        };
        let a = team.matrix(raw(256, 300, 13)).unwrap();
        let b = team.matrix(raw(256, 180, 29)).unwrap();
        let a1 = Linear::new(one.load(&mut io::Cursor::new(raw(256, 300, 13).data), &crate::gguf::Tensor { name: String::new(), dims: vec![256, 300], kind: 0, offset: 0, bytes: 256 * 300 * 4 }).unwrap()).unwrap();
        let b1 = Linear::new(one.load(&mut io::Cursor::new(raw(256, 180, 29).data), &crate::gguf::Tensor { name: String::new(), dims: vec![256, 180], kind: 0, offset: 0, bytes: 256 * 180 * 4 }).unwrap()).unwrap();
        let x: Vec<f32> = (0..256 * 3).map(|i| ((i * 19 + 3) % 251) as f32 / 125.5 - 1.).collect();
        let all = Linear::forward_each(&[&a, &b], &team, &team.upload(&x).unwrap()).unwrap();
        let want = [a1.forward(&one, &one.upload(&x).unwrap()).unwrap(), b1.forward(&one, &one.upload(&x).unwrap()).unwrap()];
        for (got, want) in all.iter().zip(&want) {
            let (g, w) = (team.download(got).unwrap(), one.download(want).unwrap());
            assert_eq!(g.len(), w.len());
            assert!(g.iter().zip(&w).all(|(a, b)| (a - b).abs() < 1e-4));
        }
    }

    #[test]
    fn the_option_says_what_is_split() {
        let split = |s: &str| s.parse::<Split>();
        assert_eq!(split("all").unwrap(), Split::default());
        assert_eq!(split("all: 3, 1").unwrap(), Split { shares: vec![3., 1.], ..Split::default() });
        assert_eq!(split("matrices:1,0.5").unwrap(), Split { matrices: true, experts: false, shares: vec![1., 0.5] });
        assert_eq!(split("experts").unwrap(), Split { matrices: false, experts: true, shares: vec![] });
        for wrong in ["", "3,1", "layers", "all:", "all:a", "experts:1,1"] {
            assert!(split(wrong).is_err(), "{wrong}");
        }
    }

    /// One card twice, with each pair of kernels: the rows of both halves, joined, are those of the whole matrix.
    #[cfg(any(backend = "cuda", backend = "vulkan"))]
    /// No buffers go beyond the limit of a GPU, and what they give back is free again.
    #[allow(dead_code)]
    fn limits_hold<D: Device>(primary: BackendKind) {
        const MIB: usize = 1 << 20;
        let team = Team::<D>::open_specs(primary, &["0=400".parse().unwrap()], &Split::default()).unwrap();
        let free = team.free(0, true).unwrap();
        assert!(free <= 400 * MIB && free > 300 * MIB, "{free}");
        for recycle in [true, false] {
            for _ in 0..3 {
                let get = |mib: usize| team.0.allocate(mib * MIB, recycle);
                let held = [get(150).unwrap(), get(150).unwrap()];
                assert!(team.free(0, false).unwrap() <= 101 * MIB);
                assert_eq!(get(150).map(drop).unwrap_err().kind(), io::ErrorKind::OutOfMemory);
                drop(held);
                assert!(team.free(0, true).unwrap() > 300 * MIB);
            }
        }
    }
    #[cfg(backend = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn limits_hold_with_cuda() {
        limits_hold::<crate::gpu::cuda::Device>(BackendKind::Cuda);
    }
    #[cfg(backend = "vulkan")]
    #[test]
    #[ignore = "requires Vulkan"]
    fn limits_hold_with_vulkan() {
        limits_hold::<crate::gpu::vulkan::Device>(BackendKind::Vulkan);
    }
    fn halves_join<D: Device>(primary: BackendKind, gpus: &str, shares: &[f64]) {
        let specs: Vec<DeviceSpec> = gpus.split(',').map(|s| s.parse().unwrap()).collect();
        let team = Team::<D>::open_specs(primary, &specs, &Split { shares: shares.to_vec(), ..Split::default() }).unwrap().least(0);
        assert_eq!(1 + team.others.len() + team.remotes.len(), specs.len());
        let one = Engine::<D>::new(0).unwrap();
        let (cols, rows) = (512, 777);
        let made = |n: usize, by: usize| (0..n).map(|i| ((i * by + 7) % 997) as f32 / 498.5 - 1.).collect::<Vec<_>>();
        let plain = Raw::of_floats(&made(cols * rows, 13), vec![cols as u64, rows as u64]);
        let (weights, small) = (plain.floats().unwrap(), plain.rows(0, rows).unwrap().smaller().unwrap());
        assert_eq!(small.kind, 8);
        for raw in [plain, small] {
            let kind = raw.kind;
            let split = team.matrix(raw.rows(0, rows).unwrap()).unwrap();
            assert_eq!(split.others().len() + split.remotes().len(), shares[1..].iter().filter(|&&s| s > 0.).count());
            assert_eq!((split.input_width(), split.output_width()), (cols, rows));
            let whole = Linear::new(D::matrix(&one, raw.kind, raw.dims, raw.data).unwrap()).unwrap();
            // Each number of rows may have kernels of its own. The second time finds the pipelines and buffers of the first.
            // Q8_0 rounds weights and inputs.
            let most = if kind == 0 { 0.02 } else { 0.4 };
            for n in [1, 3, 8, 17, 64, 1] {
                let x = made(cols * n, 19 + n);
                let got = team.download(&split.forward(&team, &team.upload(&x).unwrap()).unwrap()).unwrap();
                let same = one.download(&whole.forward(&one, &one.upload(&x).unwrap()).unwrap()).unwrap();
                assert_eq!((got.len(), same.len()), (n * rows, n * rows));
                for (i, (g, w)) in got.iter().zip(&same).enumerate() {
                    let (x, m) = (&x[i / rows * cols..][..cols], &weights[i % rows * cols..][..cols]);
                    let want: f32 = x.iter().zip(m).map(|(a, b)| a * b).sum();
                    assert!((g - w).abs() < most && (g - want).abs() < most, "{gpus} {shares:?}, kind {kind}, {n} rows, {i}: {g}, whole {w}, exact {want}");
                }
            }
        }
    }
    #[cfg(backend = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn halves_with_the_same_kernels_join_on_cuda() {
        halves_join::<crate::gpu::cuda::Device>(BackendKind::Cuda, "cuda:0,cuda:0", &[1., 1.]);
        halves_join::<crate::gpu::cuda::Device>(BackendKind::Cuda, "0,0,0", &[1., 0., 3.]);
    }
    #[cfg(backend = "vulkan")]
    #[test]
    #[ignore = "requires Vulkan"]
    fn halves_with_the_same_kernels_join_on_vulkan() {
        halves_join::<crate::gpu::vulkan::Device>(BackendKind::Vulkan, "vulkan:0,vulkan:0", &[1., 1.]);
        halves_join::<crate::gpu::vulkan::Device>(BackendKind::Vulkan, "0,0,0", &[1., 0., 3.]);
    }
    #[cfg(all(backend = "cuda", backend = "vulkan"))]
    #[test]
    #[ignore = "requires NVIDIA GPU and Vulkan"]
    fn halves_with_mixed_kernels_join() {
        use crate::gpu::{cuda, vulkan};
        halves_join::<cuda::Device>(BackendKind::Cuda, "cuda:0,vulkan:0", &[1., 1.]);
        halves_join::<cuda::Device>(BackendKind::Cuda, "cuda:0,vulkan:0,cuda:0", &[1., 2., 1.]);
        halves_join::<vulkan::Device>(BackendKind::Vulkan, "vulkan:0,cuda:0", &[1., 3.]);
        halves_join::<vulkan::Device>(BackendKind::Vulkan, "vulkan:0,cuda:0,vulkan:0", &[1., 2., 1.]);
    }
}
