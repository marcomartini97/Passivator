//! Experts for passes of a few rows. The GPU chooses the experts
//! and writes a letter for each row: which ones, and the row itself if one is not in VRAM. A thread here reads the letters in
//! order, sends any staging plan, and answers with the CPU share. It depends on nobody else, so it answers
//! even while the thread that queues waits for the GPU, and also after an error: the GPU would otherwise wait forever.
use super::routed::Stock;
use std::{
    collections::BTreeMap,
    io,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU32, Ordering},
        mpsc,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

/// Words of a letter, as in `kernels/src/relay.rs`.
const ASKED: usize = 0;
pub(crate) const ANSWERED: usize = 1;
const PICKS: usize = 16;
const WEIGHTS: usize = 48;
pub(crate) const INPUT: usize = 80;
pub(crate) const MOST_USED: usize = 32;
pub(crate) const MOST_EXPERTS: usize = 1024;
/// The most rows of a pass.
pub(crate) const ROWS: usize = 8;
/// A GPU that has not come to a layer by then has failed.
const PATIENCE: Duration = Duration::from_secs(20);

pub(crate) fn spacing(width: usize) -> usize {
    INPUT + (2 * width).next_multiple_of(16)
}

pub(crate) type Batch = Vec<(usize, Vec<(u32, f32)>)>;

/// Cost in seconds for the two branches of a decode layer.
#[derive(Clone, Copy, Default)]
pub(crate) struct Costs {
    pub cpu: (f64, f64),
    pub copy: f64,
    pub gpu: f64,
    pub hidden: f64,
    pub setup: f64,
    pub probe: bool,
}
impl Costs {
    /// Jobs are ordered by reuse. Minimize the slower parallel branch, including
    /// both endpoints. A periodic sample keeps an idle branch measurable.
    pub fn count(&self, jobs: &[(usize, usize)]) -> usize {
        let cost = |rows: usize| self.cpu.0 + self.cpu.1 * rows as f64;
        let mut cpu: f64 = jobs.iter().map(|&(_, rows)| cost(rows)).sum();
        // The CPU and the upload start together, while resident work is in flight.
        // Both can use that time. The staged kernels must wait for both the
        // resident kernels and their own weights.
        let (mut best, mut time, mut gpu) = (0, cpu.max(self.hidden), self.setup);
        let mut transfer = 0.;
        for (i, &(bytes, rows)) in jobs.iter().enumerate() {
            cpu -= cost(rows);
            transfer += self.copy * bytes as f64;
            gpu += self.gpu * rows as f64;
            let elapsed = (gpu + transfer.max(self.hidden)).max(cpu);
            if elapsed < time {
                (best, time) = (i + 1, elapsed);
            }
        }
        if self.probe && !jobs.is_empty() {
            if best == 0 { return 1; }
            if best == jobs.len() { return best - 1; }
        }
        best
    }
}

struct Task {
    stage: Option<(Costs, mpsc::Sender<Batch>)>,
    layer: usize,
    rows: usize,
    number: u32,
}
/// What the thread has to say since the last look.
#[derive(Default)]
pub(crate) struct Log {
    /// Layer, rows, and an entry for each use of an expert.
    pub uses: Vec<(usize, usize, Vec<usize>)>,
    /// Uses of experts that were not in VRAM, and the seconds that they took.
    pub missed: usize,
    pub jobs: usize,
    pub staged: usize,
    pub layers: Vec<(usize, usize)>,
    pub seconds: f64,
    error: Option<io::Error>,
}

pub(crate) struct Relay {
    words: Arc<[AtomicU32]>,
    log: Arc<Mutex<Log>>,
    tasks: Option<mpsc::Sender<Task>>,
    thread: Option<JoinHandle<()>>,
    number: u32,
    width: usize,
}
impl Relay {
    pub fn new(stock: &Arc<Stock>) -> io::Result<Self> {
        let width = stock.routing.latent;
        let words: Arc<[AtomicU32]> = (0..stock.layers() * ROWS * spacing(width)).map(|_| AtomicU32::new(0)).collect();
        let (log, (tasks, queue)) = (Arc::<Mutex<Log>>::default(), mpsc::channel::<Task>());
        let desk = Desk { words: words.clone(), stock: stock.clone(), log: log.clone() };
        let thread = std::thread::Builder::new().name("experts".into()).spawn(move || {
            for t in queue {
                desk.answer(&t);
            }
        })?;
        Ok(Self { words, log, tasks: Some(tasks), thread: Some(thread), number: 0, width })
    }
    pub fn words(&self) -> &Arc<[AtomicU32]> {
        &self.words
    }
    /// Where the letters of a layer start, and the number of its next ones.
    pub fn next(&mut self, layer: usize) -> (usize, u32) {
        self.number = self.number.wrapping_add(1);
        (layer * ROWS * spacing(self.width), self.number)
    }
    /// Letters `number` of `layer` are going to come.
    pub fn send(&self, layer: usize, rows: usize, number: u32, stage: Option<(Costs, mpsc::Sender<Batch>)>) -> io::Result<()> {
        let gone = || io::Error::other("the expert thread is gone");
        self.tasks.as_ref().ok_or_else(gone)?.send(Task { layer, rows, number, stage }).map_err(|_| gone())
    }
    /// An error means that a sum since the last look was wrong.
    pub fn look(&self) -> io::Result<Log> {
        let mut log = std::mem::take(&mut *self.log.lock().unwrap_or_else(PoisonError::into_inner));
        log.error.take().map_or(Ok(log), Err)
    }
}
impl Drop for Relay {
    fn drop(&mut self) {
        // It first answers what is queued.
        self.tasks = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

struct Desk {
    words: Arc<[AtomicU32]>,
    stock: Arc<Stock>,
    log: Arc<Mutex<Log>>,
}
impl Desk {
    fn letter(&self, t: &Task, row: usize) -> &[AtomicU32] {
        let n = spacing(self.stock.routing.latent);
        &self.words[(t.layer * ROWS + row) * n..][..n]
    }
    fn answer(&self, t: &Task) {
        let done = catch_unwind(AssertUnwindSafe(|| self.work(t)));
        let error = done.unwrap_or_else(|_| Err(io::Error::other("expert thread panicked"))).err();
        for row in 0..t.rows {
            let letter = self.letter(t, row);
            // The GPU answers itself when it misses nothing. This thread may be late then, and must not undo a newer number.
            if error.is_some() || letter[ASKED].load(Ordering::Acquire) == t.number {
                // After the sum.
                letter[ANSWERED].store(t.number, Ordering::Release);
            }
        }
        if error.is_some() {
            self.log.lock().unwrap_or_else(PoisonError::into_inner).error = error;
        }
    }
    fn work(&self, t: &Task) -> io::Result<()> {
        let (r, start) = (&self.stock.routing, Instant::now());
        let wait = |ready: &dyn Fn() -> bool| {
            let mut spins = 0u32;
            while !ready() {
                std::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if spins.is_multiple_of(1 << 16) && start.elapsed() > PATIENCE {
                    return Err(io::Error::other("the GPU does not come to its experts"));
                }
            }
            Ok(())
        };
        let (mut uses, mut missing) = (Vec::with_capacity(t.rows * r.used), BTreeMap::<usize, Vec<(u32, f32)>>::new());

        for row in 0..t.rows {
            let (letter, mut asks) = (self.letter(t, row), vec![]);
            for i in 0..r.used {
                // 20 bits of a number. A later letter has overwritten this one if it asked for nothing.
                let age = |w: u32| (w >> 12).wrapping_sub(t.number) & 0xf_ffff;
                wait(&|| age(letter[PICKS + i].load(Ordering::Acquire)) < 1 << 19)?;
                let w = letter[PICKS + i].load(Ordering::Acquire);
                let e = (w & 0x7ff) as usize;
                if e >= r.per_layer {
                    return Err(io::Error::other("the GPU chose no expert"));
                }
                uses.push(e);
                if age(w) == 0 && w >> 11 & 1 != 0 {
                    asks.push((i, e));
                }
            }
            if asks.is_empty() {
                continue;
            }
            wait(&|| letter[ASKED].load(Ordering::Acquire) == t.number)?;
            let float = |w: &AtomicU32| f32::from_bits(w.load(Ordering::Relaxed));
            for (i, e) in asks {
                missing.entry(e).or_default().push((row as u32, float(&letter[WEIGHTS + i])));
            }
        }
        let total = missing.len();
        if let Some((costs, tx)) = &t.stage {
            let mut ids: Vec<_> = missing.keys().copied().collect();
            ids.sort_by_key(|e| std::cmp::Reverse(missing[e].len()));
            let sizes: Vec<_> = ids.iter().map(|&e| (self.stock.place(t.layer, e).len(), missing[&e].len())).collect();
            let batch = ids.into_iter().take(costs.count(&sizes)).map(|e| (e, missing.remove(&e).unwrap())).collect();
            // The caller may have abandoned this pass. Never block the stream's answer.
            let _ = tx.send(batch);
        }
        let mut seconds = 0.0;
        if total != 0 {
            // The staging stream can start before we read the input. Only
            // rows with CPU work need their activations. ASKED was acquired
            // above, and the GPU waits for ANSWERED before reusing them.
            let mut needed = [false; ROWS];
            for &(row, _) in missing.values().flatten() {
                needed[row as usize] = true;
            }
            let mut input = vec![0.0; t.rows * r.latent];
            for (row, x) in input.chunks_exact_mut(r.latent).enumerate() {
                if needed[row] {
                    let letter = self.letter(t, row);
                    x.iter_mut().zip(&letter[INPUT..]).for_each(|(x, w)| *x = f32::from_bits(w.load(Ordering::Relaxed)));
                }
            }
            let jobs: Vec<_> = missing.iter().map(|(&e, rows)| (e, rows.as_slice())).collect();
            let (sum, took) = self.stock.run(t.layer, &jobs, &input)?;
            seconds = took;
            for (row, sum) in sum.chunks_exact(r.latent).enumerate() {
                let to = &self.letter(t, row)[INPUT + r.latent..];
                to.iter().zip(sum).for_each(|(w, y)| w.store(y.to_bits(), Ordering::Relaxed));
            }
        }
        let mut log = self.log.lock().unwrap_or_else(PoisonError::into_inner);
        log.layers.push((t.layer, total));
        log.staged += total - missing.len();
        log.jobs += missing.len();
        log.missed += missing.values().map(Vec::len).sum::<usize>();
        log.seconds += seconds;
        log.uses.push((t.layer, t.rows, uses));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::Costs;
    #[test]
    fn allocation_tracks_the_slower_branch() {
        let mut c = Costs { cpu: (1., 0.), copy: 2., ..Costs::default() };
        let jobs = [(2, 1); 4];
        assert_eq!(c.count(&jobs), 0);
        c.copy = 0.5;
        assert_eq!(c.count(&jobs), 2);
        c.hidden = 4.;
        assert_eq!(c.count(&jobs), 0);
        c.hidden = 3.;
        assert_eq!(c.count(&jobs), 1);
        c.hidden = 0.;
        c.copy = 0.01;
        assert_eq!(c.count(&jobs), 4);
        c.gpu = 4.;
        assert_eq!(c.count(&jobs), 0);
        c.probe = true;
        assert_eq!(c.count(&jobs), 1);
        assert_eq!(c.count(&[]), 0);
        c.gpu = 0.;
        assert_eq!(c.count(&jobs), 3);
    }
}
