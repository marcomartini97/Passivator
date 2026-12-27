//! Attention over latents on the GPU: the cache of a text and the choice of its index.
use super::{
    Engine, Vector,
    ops::{LATENT, Op},
    rows::{Choice, Search, State, Stored},
};
use crate::{
    cpu::kv::Format,
    engine::{
        latent::{LatentShape, Latents},
        rows::Span,
        shelf::{self, Bytes, Kept},
        slide::{Room, Slide},
    },
};
use std::io;

fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, why)
}

pub struct LatentCache {
    shape: LatentShape,
    /// Pieces as long as the turned part, which is the last one of a token.
    rows: Stored,
    keys: Option<State>,
    capacity: u32,
    /// From the oldest row on, as everything here.
    tokens: u32,
    slide: Slide,
    /// Values and gates of the rows from token `base` on, while they wait for the others of their key.
    parts: Option<[State; 2]>,
    base: u32,
}
impl LatentCache {
    /// For a text of `tokens`.
    pub fn new(e: &Engine, s: &LatentShape, tokens: u32) -> io::Result<Self> {
        if tokens == 0 || !s.fits() {
            return Err(bad("no cache for latents of this shape"));
        }
        let slide = Slide::new(s.window, tokens);
        Self::with(e, s, slide.limit, slide)
    }
    fn with(e: &Engine, s: &LatentShape, capacity: u32, slide: Slide) -> io::Result<Self> {
        if capacity == 0 || !s.fits() || (s.latent, s.turned) != (LATENT, 64) || !s.heads.is_multiple_of(4) {
            return Err(bad("no kernel for latents of this shape"));
        }
        if let Format::Turbo(_) = s.format {
            return Err(bad("latents cannot be kept in a turbo format. Use --kv f32, f16, q8, q5, q4 or q2"));
        }
        let pieces = (capacity as usize).checked_mul((s.width() / s.turned) as usize).ok_or_else(|| bad("K/V capacity overflow"))?;
        let keys = s.index.map(|i| e.0.allocate(4 * i.width as usize * capacity.div_ceil(i.ratio) as usize, false).map(State::from)).transpose()?;
        Ok(Self { shape: *s, rows: Stored::new(e, s.format, s.turned, pieces)?, keys, capacity, tokens: 0, slide, parts: None, base: 0 })
    }
    fn pieces(&self) -> u32 {
        self.shape.width() / self.shape.turned
    }
    /// Memory for a text of `tokens`.
    pub fn grow(&mut self, e: &Engine, tokens: u32) -> io::Result<()> {
        let capacity = self.slide.grow(tokens);
        if capacity <= self.capacity { Ok(()) } else { self.resize(e, 0, capacity) }
    }
    /// The rows from `from` on, so many, become the first of `to`.
    fn copy_rows(&self, e: &Engine, to: &Self, from: u32, rows: u32) -> io::Result<()> {
        let each = self.pieces() as usize * self.rows.stride();
        if rows == 0 { Ok(()) } else { e.0.copy_part(&to.rows.data, 0, &self.rows.data, from as usize * each, rows as usize * each) }
    }
    /// What a mark needs of a cache that forgets.
    pub fn copy(&self, e: &Engine) -> io::Result<Option<Self>> {
        let Some((rows, slide)) = self.slide.copy(self.tokens) else { return Ok(None) };
        let mut new = Self::with(e, &self.shape, rows.max(1), slide)?;
        self.copy_rows(e, &new, self.tokens - rows, rows)?;
        new.tokens = rows;
        Ok(Some(new))
    }
    /// Bytes of so many rows, index keys and waiting parts of those.
    fn sizes(&self, at: shelf::Rows) -> [usize; 3] {
        let (ratio, w) = self.shape.index.map_or((1, 0), |i| (i.ratio, 4 * i.width as usize));
        [(at.rows * self.pieces()) as usize * self.rows.stride(), (at.rows / ratio) as usize * w, (at.rows - at.base) as usize * w]
    }
    pub fn save(&self, e: &Engine) -> io::Result<Kept> {
        let at = shelf::Rows { rows: self.tokens, base: self.base, gone: self.slide.gone() };
        let [rows, keys, n] = self.sizes(at);
        let some = |s: Option<&State>, n| s.map_or(Ok(Bytes::Ram(vec![])), |s| e.save_part(s.buffer(), n));
        let [a, b] = [0, 1].map(|i| some(self.parts.as_ref().map(|p| &p[i]), n));
        Ok(Kept { numbers: at.numbers(), parts: vec![e.save_part(&self.rows.data, rows)?, some(self.keys.as_ref(), keys)?, a?, b?] })
    }
    pub fn load(&mut self, e: &Engine, p: &Kept, tokens: u32) -> io::Result<()> {
        let (at, [rows, keys, a, b]) = (shelf::Rows::until(p, tokens)?, &p.parts[..]) else { return Err(bad("not a saved cache of latents")) };
        if at.rows > self.capacity {
            *self = Self::with(e, &self.shape, at.rows, self.slide)?;
        }
        let [r, k, n] = self.sizes(at);
        e.load_part(&self.rows.data, rows, r)?;
        if let Some(to) = &self.keys {
            e.load_part(to.buffer(), keys, k)?;
        }
        self.parts = None;
        if n > 0 {
            let part = |x: &Bytes| {
                let new = State::from(e.0.allocate(n.next_power_of_two(), false)?);
                e.load_part(new.buffer(), x, n).map(|()| new)
            };
            self.parts = Some([part(a)?, part(b)?]);
        }
        (self.tokens, self.base) = (at.rows, at.base);
        self.slide.found(at.gone, at.rows);
        Ok(())
    }
    /// Moves to new memory, without the first `drop` rows.
    fn resize(&mut self, e: &Engine, drop: u32, capacity: u32) -> io::Result<()> {
        let new = Self::with(e, &self.shape, capacity, self.slide)?;
        self.copy_rows(e, &new, drop, self.tokens - drop)?;
        if let (Some(to), Some(from), Some(i)) = (&new.keys, &self.keys, self.shape.index) {
            let bytes = (self.tokens / i.ratio) as usize * 4 * i.width as usize;
            if bytes > 0 {
                e.0.copy_part(to.buffer(), 0, from.buffer(), 0, bytes)?;
            }
        }
        (self.rows, self.keys, self.capacity) = (new.rows, new.keys, capacity);
        self.forget(drop);
        Ok(())
    }
    fn forget(&mut self, rows: u32) {
        self.tokens -= rows;
        self.slide.dropped(rows);
    }
    fn room(&mut self, e: &Engine, more: u32) -> io::Result<()> {
        match self.slide.room(self.tokens, more, self.capacity)? {
            Room::Enough => {}
            Room::Shift(drop) => {
                self.copy_rows(e, self, drop, self.tokens - drop)?;
                self.forget(drop);
            }
            Room::Move { drop, capacity } => self.resize(e, drop, capacity)?,
        }
        Ok(())
    }
    /// Forgets the parts of keys that are complete.
    pub fn begin(&mut self, e: &Engine) -> io::Result<()> {
        self.slide.begin(self.tokens);
        let Some(i) = self.shape.index else { return Ok(()) };
        let full = (self.tokens - self.base) / i.ratio * i.ratio;
        let (w, rest) = (4 * i.width as usize, self.tokens - self.base - full);
        if let Some(parts) = self.parts.as_ref().filter(|_| full > 0 && rest > 0) {
            // They cannot overlap: fewer than `ratio` rows move by at least as many.
            for p in parts {
                e.0.copy_part(p.buffer(), 0, p.buffer(), full as usize * w, rest as usize * w)?;
            }
        }
        self.base += full;
        Ok(())
    }
    pub fn truncate(&mut self, tokens: u32) -> io::Result<()> {
        let tokens = self.slide.cut(tokens)?;
        if let Some(i) = self.shape.index && tokens < self.base {
            if !tokens.is_multiple_of(i.ratio) {
                return Err(bad("cannot cut inside an old index key"));
            }
            self.base = tokens;
        }
        self.tokens = self.tokens.min(tokens);
        Ok(())
    }
    /// Stores the rows of `span`. `angles`: those of the groups from one on, so many.
    fn append(&mut self, e: &Engine, span: Span, x: &Latents<Vector>, angles: &dyn Fn(u32, u32) -> io::Result<Vector>) -> io::Result<()> {
        self.room(e, span.rows)?;
        let (start, n) = (self.tokens, self.pieces());
        e.0.run(Op::KvStore { x: &x.rows.0, from: span.at * n, out: &self.rows, to: start * n, rows: span.rows * n })?;
        self.tokens += span.rows;
        let (Some(i), Some(keys)) = (self.shape.index, &self.keys) else { return Ok(()) };
        let k = x.index.as_ref().ok_or_else(|| bad("an index without keys"))?;
        let w = i.width as usize;
        let need = (self.tokens - self.base) as usize * w;
        let parts = match self.parts.take() {
            Some(p) if p[0].elements() >= need => p,
            old => {
                let new = || e.0.allocate(4 * need.next_power_of_two(), false).map(State::from);
                let new = [new()?, new()?];
                if let Some(old) = old.filter(|_| start > self.base) {
                    for (to, from) in new.iter().zip(&old) {
                        e.0.copy_part(to.buffer(), 0, from.buffer(), 0, 4 * (start - self.base) as usize * w)?;
                    }
                }
                new
            }
        };
        for (to, from) in parts.iter().zip([&k.values, &k.gates]) {
            e.store_part(to, (start - self.base) as usize * w, from, span.at as usize * w, span.rows as usize * w)?;
        }
        let (first, end) = (start / i.ratio, self.tokens / i.ratio);
        if end > first {
            e.0.run(Op::GatedPool {
                x: parts[0].buffer(), gates: parts[1].buffer(), from: first * i.ratio - self.base, bias: &k.pool.bias.0, gain: &k.pool.gain.0,
                angles: &angles(first, end - first)?.0, out: keys.buffer(), to: first, count: end - first, width: i.width, still: i.still,
                ratio: i.ratio, eps: k.pool.eps,
            })?;
        }
        self.parts = Some(parts);
        Ok(())
    }
    /// What the heads of the rows of `span` find, which it stores first, to the same rows of `out`. `turns`: the angles of the rows.
    pub(crate) fn attend(&mut self, e: &Engine, span: Span, x: &Latents<Vector>, turns: &Vector, angles: &dyn Fn(u32, u32) -> io::Result<Vector>, out: &Vector) -> io::Result<()> {
        let s = self.shape;
        self.append(e, span, x, angles)?;
        let start = self.tokens - span.rows;
        for (from, end, indexed) in s.runs(start, self.tokens) {
            let (at, rows) = (span.at + from - start, end - from);
            let choice = match (s.index, &x.index, &self.keys) {
                (Some(i), Some(k), Some(keys)) if indexed => {
                    // The group of a token itself is read anyway, so its key does not count, even when it is complete.
                    let search = Search {
                        q: &k.q, weights: Some(&k.weights), keys, heads: i.heads, width: i.width, top: i.top, ratio: i.ratio, apart: true,
                    };
                    if search.listed(from, end) {
                        let (indices, top) = search.list(e, Span { at, rows }, from)?;
                        Some(Choice::List { indices, top })
                    } else {
                        let count = (end - 1) / i.ratio;
                        let (scores, cuts) = (e.output(rows as usize * count as usize)?, e.output(2 * rows as usize)?);
                        search.scores(e, None, &scores, (at, from, rows, count))?;
                        e.0.run(Op::IndexCut { scores: &scores.0, out: &cuts.0, tokens: count, top: i.top, rows })?;
                        Some(Choice::Scores { scores, cuts, count })
                    }
                }
                _ => None,
            };
            let sparse = choice.as_ref().map(|c| c.keys(s.index.map_or(1, |i| i.ratio), false));
            e.0.run(Op::LatentAttend {
                q: &x.q.0, near: &x.near.0, angles: &turns.0, cache: &self.rows, sinks: &x.sinks.0, sparse, out: &out.0,
                heads: s.heads, apart: s.head, at, start: from, rows, window: s.window,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        cpu::{compute::Cpu, kv::Format},
        engine::{
            compute::{Compute, Raw},
            engram::{Engram, EngramParts},
            latent::{Mixing, tests::{STEPS, Weights, close, inputs, read}},
            testing::Random,
        },
        gpu::{Engine, compute::Cuda},
        rows::TokenHash,
    };

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn latent_attention_matches_keys_and_values() {
        let o = Cuda::new(&Engine::new(0).unwrap(), 0);
        for indexed in [false, true] {
            for format in [Format::F32, Format::F16, Format::Uniform(8), Format::Uniform(4), Format::Uniform(5)] {
                let w = Weights::new(indexed, format);
                let a = w.load(&o);
                for steps in STEPS {
                    let x = inputs(steps.iter().sum());
                    let what = format!("indexed {indexed}, {format:?}, {steps:?}");
                    let limit = match format {
                        Format::Uniform(4) => 0.2,
                        Format::Uniform(5) => 0.1,
                        Format::Uniform(_) => 1e-2,
                        _ => 2e-3,
                    };
                    let got = read(&o, &a, &x, steps);
                    close(&got, &Weights::new(indexed, Format::F32).plain(&x), limit, &what);
                    println!("{what}");
                }
            }
        }
        let turbo = Weights::new(false, Format::Turbo(4)).load(&o).shape;
        assert!(o.latents(&turbo, 8).is_err());
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn a_window_takes_the_same_memory_for_any_text() {
        use crate::engine::{compute::{Keeps, Sequence}, latent::tests::WIDTH};
        let e = Engine::new(0).unwrap();
        let o = Cuda::new(&e, 0);
        let a = Weights::new(false, Format::F16).load(&o);
        let mut s = Sequence::of(&o, &[Keeps::Latent(&a.shape)], 4096, 4096).unwrap();
        let x = inputs(300);
        let mut step = |t: usize| {
            s.advance(&o, &[0], |on, spans| a.forward(&o, &o.row(&x[t * WIDTH..][..WIDTH]).unwrap(), 1, 0, on, spans)).unwrap();
        };
        (0..60).for_each(&mut step);
        o.host(&o.row(&[0.0]).unwrap()).unwrap();
        let before = e.stats();
        (60..300).for_each(&mut step);
        o.host(&o.row(&[0.0]).unwrap()).unwrap();
        let after = e.stats();
        assert_eq!(before.live_bytes, after.live_bytes);
        assert_eq!(a.shape.bytes(300), a.shape.bytes(4096));
    }

    fn mixing<C: Compute>(o: &C, width: usize, kinds: usize) -> Mixing<C::Row> {
        let mut r = Random(5);
        let mut row = |n: usize, size: f32| o.row(&(0..n).map(|_| r.unit() * size).collect::<Vec<_>>()).unwrap();
        Mixing { matrix: row(16 * width * kinds, 0.05), scales: row(kinds, 2.0), base: row(4 * kinds, 1.0), gain: row(width, 1.0), eps: 1e-5, floor: 1e-6, magnitude: 2.0 }
    }
    fn mixed<C: Compute>(o: &C, width: usize, rows: usize) -> Vec<f32> {
        let mut r = Random(6);
        let mut row = |n: usize| o.row(&(0..n).map(|_| r.unit()).collect::<Vec<_>>()).unwrap();
        let (m, last) = (mixing(o, width, 2), mixing(o, width, 1));
        let mut s = o.streams(&row(rows * width), 4).unwrap();
        let mut out = vec![];
        for i in 0..3 {
            let (y, g) = o.mixed_read(&mut s, &m).unwrap();
            let g = g.unwrap();
            o.write_plain(&mut s, &g, &row(rows * width)).unwrap();
            if i == 1 {
                // Other readers see the write too.
                out.extend(o.host(&o.stream_rows(&s, width).unwrap()).unwrap());
            }
            out.extend(o.host(&y).unwrap().into_iter().chain(o.host(&g).unwrap()));
        }
        let (y, none) = o.mixed_read(&mut s, &last).unwrap();
        assert!(none.is_none());
        out.extend(o.host(&y).unwrap());
        out
    }
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn mixed_streams_match_the_cpu() {
        let o = Cuda::new(&Engine::new(0).unwrap(), 0);
        for (width, rows) in [(256, 1), (3072, 1), (3072, 5), (4096, 70), (768, 9)] {
            close(&mixed(&o, width, rows), &mixed(&Cpu, width, rows), 2e-5, &format!("{rows} rows of {width}"));
        }
        let mut odd = o.streams(&o.row(&[1.0; 100]).unwrap(), 4).unwrap();
        assert!(o.mixed_read(&mut odd, &mixing(&o, 100, 1)).is_err());
    }

    fn recalled<C: Compute>(o: &C, rows: usize) -> Vec<f32> {
        let mut r = Random(8);
        let mut some = |n: usize| (0..n).map(|_| r.unit()).collect::<Vec<f32>>();
        let hash = TokenHash::new(&[3, 5, 7], &[11; 8], &[0; 8], 0, 11).unwrap();
        let project = Raw::of_floats(&some(256 * 5 * 256), vec![256, 5 * 256]);
        let e = Engram::new(o, EngramParts {
            hash, lookup: some(256), project, bias: some(5 * 256), query: some(1024), key: some(1024), value: some(256), share: some(1024), eps: 1.0 / 128.0,
        }).unwrap();
        let mut x = o.streams(&o.row(&some(rows * 256)).unwrap(), 4).unwrap();
        let keep: Vec<bool> = (0..rows).map(|i| i % 3 != 1).collect();
        let before = o.host(&o.stream_rows(&x, 256).unwrap()).unwrap();
        e.recall(o, &mut x, &some(rows * 256), &keep).unwrap();
        let after = o.host(&o.stream_rows(&x, 256).unwrap()).unwrap();
        for (i, (a, b)) in before.chunks(1024).zip(after.chunks(1024)).enumerate() {
            assert_eq!(a != b, keep[i], "row {i}");
        }
        after
    }
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn n_gram_memories_match_the_cpu() {
        let o = Cuda::new(&Engine::new(0).unwrap(), 0);
        for rows in [1, 3, 300] {
            close(&recalled(&o, rows), &recalled(&Cpu, rows), 1e-3, &format!("{rows} rows"));
        }
    }

    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn steps_stay_on_the_gpu() {
        let o = Cuda::new(&Engine::new(0).unwrap(), 0);
        let (a, x) = (Weights::new(true, Format::F16).load(&o), inputs(32));
        read(&o, &a, &x, &[16, 8, 8]);
        let mut seq = crate::engine::compute::Sequence::of(&o, &[crate::engine::compute::Keeps::Latent(&a.shape)], 64, 64).unwrap();
        let rows: Vec<_> = x.chunks(256).map(|x| o.row(x).unwrap()).collect();
        let mut step = |x: &crate::gpu::Vector| drop(seq.advance(&o, &[0], |on, spans| a.forward(&o, x, 1, 0, on, spans)).unwrap());
        rows[..20].iter().for_each(&mut step);
        let before = o.engine().stats();
        rows[20..].iter().for_each(step);
        let after = o.engine().stats();
        assert_eq!(after.downloaded, before.downloaded);
        // Only the two sets of angles of 12 tokens go there. A group has those of a token before.
        assert_eq!(after.uploaded - before.uploaded, 24 * 256);
    }
}
