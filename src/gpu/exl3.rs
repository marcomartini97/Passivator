//! EXL3 products on the GPU: dense projections, and many small matrices (routed experts) in one launch a step.
use super::{Buffer, Engine, Vector, Weight, ops::Op};
use crate::quant::exl3::{HAD, dense_bytes, is_valid_k2, trellis_bytes};
use crate::sys::pool::{Held, Source};
use std::{cell::Cell, cell::RefCell, collections::HashMap, io, rc::Rc};

/// Input rows of a job when a matrix has `n` of them: one by one, or as many as go through the tensor cores together.
/// Even one row goes there faster when the launch has few `weights`, as their threads need fewer steps.
fn width(n: usize, weights: usize) -> usize {
    match n {
        0..=1 if weights > 8 << 20 => 1,
        0..=8 => 8,
        9..=16 => 16,
        17..=64 => 64,
        _ => 128,
    }
}
/// Ranges of columns for a launch. The kernel gives each of them the same number of tiles but the last, which must not begin
/// behind the end. `busy`: warps that keep the GPU busy.
fn parts(busy: u32, jobs: usize, rows: usize, cols: usize) -> u32 {
    let (tiles, most) = (cols / 16, (busy as usize / (jobs * rows / 16)).clamp(1, 8));
    (1..=most).rev().find(|n| tiles.div_ceil(*n) * (n - 1) < tiles).unwrap_or(1) as u32
}

/// One EXL3 matrix inside a buffer. Offsets are in bytes.
#[derive(Clone)]
pub(crate) struct Piece {
    buffer: Rc<Buffer>,
    at: [usize; 3],
    k2: u8,
    cols: usize,
    rows: usize,
}
/// Uninitialized device memory for matrices that come and go.
#[derive(Clone)]
pub(crate) struct Block(pub(super) Rc<Buffer>);
impl Block {
    /// The address of `len` bytes at `at`, if they are there.
    pub(super) fn address(&self, e: &Engine, at: usize, len: usize) -> Option<u64> {
        let inside = self.0.belongs(&e.0) && at.checked_add(len).is_some_and(|end| end <= self.0.size());
        inside.then(|| self.0.ptr + at as u64)
    }
}
/// Copies of `fill_later`. Waits for them when dropped.
pub(crate) struct Later(super::driver::Later);
impl Later {
    /// All are queued.
    pub(crate) fn end(&self, e: &Engine) -> io::Result<()> {
        e.0.end(&self.0)
    }
    pub(crate) fn over(&self) -> io::Result<bool> {
        self.0.over()
    }
}
impl Engine {
    /// Queues the copy of all that `held` has.
    pub(crate) fn fill_held(&self, b: &Block, at: usize, held: &Held) -> io::Result<()> {
        self.0.write_held(false, &b.0, at, held)
    }
    /// The same beside the kernels, which must not read these bytes until `Later::over`.
    pub(crate) fn fill_later(&self, copies: &mut Option<Later>, b: &Block, at: usize, held: &Held) -> io::Result<()> {
        if copies.is_none() {
            *copies = Some(Later(self.0.later()?));
        }
        copies.as_mut().map_or(Ok(()), |c| self.0.write_later(&mut c.0, &b.0, at, held))
    }
    /// Page-locked memory for up to `most` bytes.
    pub(crate) fn locked_memory(&self, most: usize) -> std::sync::Arc<Source> {
        self.0.locked_memory(most)
    }
    pub(crate) fn block(&self, bytes: usize) -> io::Result<Block> {
        Ok(Block(Rc::new(self.0.allocate_lasting(bytes)?)))
    }
    /// Queues the copy; launches queued before it still read the old bytes.
    pub(crate) fn fill(&self, b: &Block, at: usize, data: &[u8]) -> io::Result<()> {
        self.0.write(&b.0, at, &mut &data[..], data.len())
    }
}

/// Blocks for matrices that are used once. While the GPU uses one, copies go to the next.
pub(crate) struct Staging {
    blocks: Vec<(Block, super::driver::Event)>,
    next: Cell<usize>,
}
impl Staging {
    pub(crate) fn new(e: &Engine, bytes: usize) -> io::Result<Self> {
        let blocks = (0..3).map(|_| Ok((e.block(bytes)?, e.0.event()?))).collect::<io::Result<_>>()?;
        Ok(Self { blocks, next: Cell::new(0) })
    }
    /// Fills a block by `copy`, which gets a function that puts data at a place of it. Then `launch` queues the work that
    /// reads it, for which `copy` returned what it needs.
    pub(crate) fn turn<T, R, E: From<io::Error>>(
        &self, e: &Engine, copy: impl FnOnce(&Block, &dyn Fn(usize, &Held) -> io::Result<()>) -> Result<T, E>, launch: impl FnOnce(T) -> Result<R, E>,
    ) -> Result<R, E> {
        let (block, over) = &self.blocks[self.next.get()];
        self.next.set((self.next.get() + 1) % self.blocks.len());
        e.0.copies_after(over)?;
        let copied = copy(block, &|at, held| e.0.write_held(true, &block.0, at, held))?;
        e.0.join()?;
        let out = launch(copied)?;
        e.0.mark(over)?;
        Ok(out)
    }
}

impl Piece {
    /// Its entry in a table of jobs, as `Job` in `kernels/src/trellis.rs`.
    fn job(&self, rows: usize) -> Vec<u8> {
        let at = self.at.iter().flat_map(|&at| (self.buffer.ptr + at as u64).to_ne_bytes());
        at.chain(u32::from(self.k2).to_ne_bytes()).chain((rows as u32).to_ne_bytes()).collect()
    }
    /// The matrix whose parts start at these bytes of `block`.
    pub(crate) fn within(
        block: &Block,
        at: [usize; 3],
        k2: u8,
        cols: usize,
        rows: usize,
    ) -> io::Result<Self> {
        Self::new(block.0.clone(), at, k2, cols, rows)
    }
    fn new(
        buffer: Rc<Buffer>,
        [trellis, suh, svh]: [usize; 3],
        k2: u8,
        cols: usize,
        rows: usize,
    ) -> io::Result<Self> {
        let whole = |n: usize| n > 0 && n.is_multiple_of(HAD) && n <= 1 << 24;
        let inside = |at: usize, len: usize, align: usize| {
            at.is_multiple_of(align) && at.checked_add(len).is_some_and(|end| end <= buffer.size())
        };
        if !is_valid_k2(k2)
            || !whole(cols)
            || !whole(rows)
            || !inside(trellis, trellis_bytes(cols, rows, k2), 4)
            || !inside(suh, 2 * cols, 2)
            || !inside(svh, 2 * rows, 2)
        {
            return Err(io::Error::other("invalid EXL3 matrix"));
        }
        Ok(Self { buffer, at: [trellis, suh, svh], k2, cols, rows })
    }
}

/// Which matrix multiplies which input rows. Built once for a dense projection, for every pass for experts.
pub(crate) struct Table {
    pub(super) jobs: Buffer,
    pub(super) index: Rc<Buffer>,
    /// The matrices that `jobs` points to.
    _pieces: Vec<Rc<Buffer>>,
    pub(super) count: u32,
    pub(super) lanes: u32,
    pub(super) cols: u32,
    pub(super) rows: u32,
    /// Ranges of columns that are summed apart, so that few outputs still fill the GPU.
    pub(super) parts: u32,
    /// One past the highest input row.
    pub(super) reach: u32,
}

impl Table {
    /// Warps of the product, each for 16 outputs, or for 32 with many lanes.
    pub(super) fn warps(&self) -> [u32; 3] {
        [self.count, self.parts, self.rows / if self.lanes >= 64 { 32 } else { 16 }]
    }
}

impl Engine {
    /// Each job is a matrix and its input rows, `lanes` at most. All matrices have one shape.
    fn table(&self, jobs: &[(&Piece, &[u32])], lanes: usize) -> io::Result<Table> {
        let bad = || io::Error::other("invalid EXL3 job");
        let first = jobs.first().ok_or_else(bad)?.0;
        if !matches!(lanes, 1 | 8 | 16 | 64 | 128) {
            return Err(bad());
        }
        let (mut bytes, mut index, mut reach) = (Vec::with_capacity(32 * jobs.len()), Vec::new(), 0);
        for (p, rows) in jobs {
            self.check(&p.buffer)?;
            if (p.cols, p.rows) != (first.cols, first.rows) || rows.is_empty() || rows.len() > lanes {
                return Err(bad());
            }
            bytes.extend(p.job(rows.len()));
            for lane in 0..lanes {
                let row = rows.get(lane).copied().unwrap_or(u32::MAX);
                if lane < rows.len() {
                    reach = reach.max(row.checked_add(1).ok_or_else(bad)?);
                }
                index.extend(row.to_ne_bytes());
            }
        }
        Ok(Table {
            jobs: self.0.upload(&mut &bytes[..], bytes.len(), true)?,
            index: Rc::new(self.0.upload(&mut &index[..], index.len(), true)?),
            _pieces: jobs.iter().map(|j| j.0.buffer.clone()).collect(),
            count: u32::try_from(jobs.len()).map_err(io::Error::other)?,
            lanes: lanes as u32,
            cols: first.cols as u32,
            rows: first.rows as u32,
            parts: parts(self.0.busy(), jobs.len(), first.rows, first.cols),
            reach,
        })
    }

    /// Row `job * lanes + lane` of the result is that job's product with its lane's input row.
    fn exl3(&self, t: &Table, x: &Vector, x_rows: u32, rows: u32, cap: f32) -> io::Result<Vector> {
        let slots = t.count as usize * t.lanes as usize;
        let z = self.output(slots * t.cols as usize)?;
        let y = self.output(slots * t.parts as usize * t.rows as usize)?;
        let out = self.output(rows as usize * t.rows as usize)?;
        self.0.run(Op::Exl3In { table: t, x: &x.0, x_rows, z: &z.0 })?;
        self.0.run(Op::Exl3Mul { table: t, z: &z.0, y: &y.0 })?;
        self.0.run(Op::Exl3Out { table: t, y: &y.0, out: &out.0, count: rows, cap })?;
        Ok(out)
    }
}

/// A dense projection. Its tables are kept, by number of input rows.
pub(crate) struct Dense {
    piece: Piece,
    tables: RefCell<HashMap<u32, Rc<Table>>>,
}
impl Dense {
    pub(crate) fn new(w: &Weight, k2: u8) -> io::Result<Self> {
        let &[cols, rows] = w.dims.as_slice() else {
            return Err(io::Error::other("linear weight must have rank two"));
        };
        let (cols, rows) = (cols as usize, rows as usize);
        let n = trellis_bytes(cols, rows, k2);
        if w.buffer.size() != dense_bytes(cols, rows, k2) {
            return Err(io::Error::other("wrong size of an EXL3 matrix"));
        }
        let piece = Piece::new(w.buffer.clone(), [0, n, n + 2 * cols], k2, cols, rows)?;
        Ok(Self { piece, tables: RefCell::default() })
    }
    pub(crate) fn forward(&self, e: &Engine, x: &Vector, rows: u32, cap: f32) -> io::Result<Vector> {
        let mut tables = self.tables.borrow_mut();
        if !tables.contains_key(&rows) {
            if tables.len() == 8 {
                tables.clear();
            }
            let all: Vec<u32> = (0..rows).collect();
            let lanes = width(rows as usize, self.piece.cols * self.piece.rows);
            let jobs: Vec<_> = all.chunks(lanes).map(|r| (&self.piece, r)).collect();
            tables.insert(rows, Rc::new(e.table(&jobs, lanes)?));
        }
        e.exl3(&tables[&rows], x, rows, rows, cap)
    }
}

/// Routed experts without a gate: `down(act(up(x)))` for each, over the rows of `x` that chose it.
pub(crate) struct Bank {
    pub(crate) cap: f32,
}
/// Experts that the GPU chooses from by itself, each for one row.
pub(crate) struct Choices {
    /// Row `i` of the results of the first matrix, for job `i` of the second.
    own: Rc<Buffer>,
    /// The memory of the experts.
    pieces: Vec<Rc<Buffer>>,
}
impl Choices {
    /// The tables of the first and the second matrix, with jobs without rows for the experts that are not here.
    pub(super) fn new(e: &Engine, at: &[Option<(Piece, Piece)>], [cols, rows]: [usize; 2], most: u32) -> io::Result<([Buffer; 2], Self)> {
        let mut bytes = [vec![], vec![]];
        for x in at {
            let Some((up, down)) = x else {
                bytes.iter_mut().for_each(|b| b.extend([0; 32]));
                continue;
            };
            for (p, shape, b) in [(up, (cols, rows), 0), (down, (rows, cols), 1)] {
                e.check(&p.buffer)?;
                if (p.cols, p.rows) != shape {
                    return Err(io::Error::other("experts of different shapes"));
                }
                bytes[b].extend(p.job(1));
            }
        }
        let up = |b: &[u8]| e.0.upload(&mut &b[..], b.len(), true);
        let own: Vec<u8> = (0..most).flat_map(u32::to_ne_bytes).collect();
        let pieces = at.iter().flatten().map(|p| p.0.buffer.clone()).collect();
        Ok(([up(&bytes[0])?, up(&bytes[1])?], Self { own: Rc::new(up(&own)?), pieces }))
    }
    /// The results of `count` jobs that `choose` wrote. `index` has the row of `x` of each.
    pub(super) fn run(&self, e: &Engine, jobs: [Buffer; 2], index: &Rc<Buffer>, [cols, rows]: [u32; 2], count: u32, x: (&Vector, u32), cap: f32) -> io::Result<Vector> {
        let table = |jobs, index: &Rc<Buffer>, cols, rows: u32, reach| Table {
            jobs, index: index.clone(), _pieces: self.pieces.clone(), count, lanes: 1, cols, rows, parts: parts(e.0.busy(), count as usize, rows as usize, cols as usize), reach,
        };
        let [up, down] = jobs;
        let h = e.exl3(&table(up, index, cols, rows, x.1), x.0, x.1, count, cap)?;
        e.exl3(&table(down, &self.own, rows, cols, count), &h, count, count, 0.)
    }
}

/// Most bytes of one of the buffers of a launch. More work is cut into several launches.
const SCRATCH: usize = 48 << 20;

/// Cuts the rows of each job, by their number, into runs for launches of one width: (lanes, (job, first row, rows)).
/// So few lanes stay empty, though some experts have far more rows than others.
fn runs(counts: &[usize], weights: usize, values: usize) -> Vec<(usize, Vec<(usize, usize, usize)>)> {
    let most = counts.iter().copied().max().unwrap_or(0);
    let mut classes = [(width(most.min(1), weights), vec![]), (8, vec![]), (16, vec![]), (64, vec![]), (128, vec![])];
    for (job, &n) in counts.iter().enumerate() {
        for at in (0..n).step_by(128) {
            let len = (n - at).min(128);
            let class = if most == 1 { 0 } else { classes.iter().skip(1).position(|c| len <= c.0).map_or(4, |i| i + 1) };
            classes[class].1.push((job, at, len));
        }
    }
    // A launch of its own is not worth it for a few rows when a wider one follows.
    for i in 1..4 {
        if classes[i].0 * classes[i].1.len() < 128 && classes[i + 1..].iter().any(|c| !c.1.is_empty()) {
            let few = std::mem::take(&mut classes[i].1);
            classes[i + 1].1.extend(few);
        }
    }
    let mut out = Vec::new();
    for (lanes, all) in classes {
        let fit = (SCRATCH / (4 * lanes * values.max(1))).max(1);
        out.extend(all.chunks(fit).map(|part| (lanes, part.to_vec())));
    }
    out
}
impl Bank {
    /// Gives `each` the results of one launch after the other, with (job, row of the job, row of the results) for all.
    pub(crate) fn run(
        &self,
        e: &Engine,
        x: &Vector,
        x_rows: u32,
        jobs: &[(&Piece, &Piece, &[u32])],
        mut each: impl FnMut(Vector, Vec<(usize, usize, u32)>) -> io::Result<()>,
    ) -> io::Result<()> {
        let weights = jobs.iter().map(|j| j.0.cols * j.0.rows).sum();
        let values = jobs.iter().map(|j| j.0.cols.max(j.0.rows)).max().unwrap_or(0);
        let counts: Vec<_> = jobs.iter().map(|j| j.2.len()).collect();
        for (lanes, runs) in runs(&counts, weights, values) {
            let (mut up, mut own, mut places) = (Vec::new(), Vec::<Vec<u32>>::new(), Vec::new());
            for (i, &(job, at, len)) in runs.iter().enumerate() {
                let start = (i * lanes) as u32;
                up.push((jobs[job].0, &jobs[job].2[at..at + len]));
                own.push((start..start + len as u32).collect());
                places.extend((0..len).map(|k| (job, at + k, start + k as u32)));
            }
            let slots = (runs.len() * lanes) as u32;
            let h = e.exl3(&e.table(&up, lanes)?, x, x_rows, slots, self.cap)?;
            let down: Vec<_> = runs.iter().zip(&own).map(|(r, own)| (jobs[r.0].1, own.as_slice())).collect();
            each(e.exl3(&e.table(&down, lanes)?, &h, slots, slots, 0.)?, places)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_range_of_columns_begins_behind_the_end() {
        for busy in [42, 853, 2048, 7253] {
            for tiles in (8..=256).step_by(8) {
                for jobs in 1..200 {
                    let n = parts(busy, jobs, 256, 16 * tiles) as usize;
                    assert!((1..=8).contains(&n) && tiles.div_ceil(n) * (n - 1) < tiles, "{busy} warps, {jobs} jobs, {tiles} tiles");
                }
            }
        }
        // Wide matrices keep as many as before.
        assert_eq!([(18, 768), (21, 768), (18, 128)].map(|(jobs, cols)| parts(2048, jobs, 256, cols)), [7, 6, 4]);
    }
    #[test]
    fn every_row_is_in_one_run() {
        for counts in [vec![], vec![1; 40], vec![1, 3], vec![700, 1, 9, 130, 64, 65, 128, 17], vec![5; 300], vec![2000; 30]] {
            let mut seen: Vec<_> = counts.iter().map(|&n| vec![0; n]).collect();
            for (lanes, runs) in runs(&counts, 1 << 20, 4096) {
                assert!(!runs.is_empty() && (runs.len() == 1 || 4 * lanes * runs.len() * 4096 <= SCRATCH));
                for (job, at, len) in runs {
                    assert!(len > 0 && len <= lanes);
                    seen[job][at..at + len].iter_mut().for_each(|n| *n += 1);
                }
            }
            assert!(seen.iter().flatten().all(|&n| n == 1), "{counts:?}");
        }
    }
}
