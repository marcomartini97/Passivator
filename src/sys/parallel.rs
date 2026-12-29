//! Loops over the CPU's threads. The threads are started once and sleep between loops. The caller always works on its
//! own loop, so loops inside loops cannot block each other.
use std::sync::{
    Arc, Condvar, Mutex, MutexGuard, OnceLock,
    atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
};
use std::{
    any::Any,
    collections::VecDeque,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    time::{Duration, Instant},
};

type Body<'a> = dyn Fn(usize) + Sync + 'a;

struct Job {
    /// Really borrowed from the caller of `run`: only called with an index below `count`, which `run` waits for.
    body: &'static Body<'static>,
    count: usize,
    next: AtomicUsize,
    left: Mutex<Left>,
    done: Condvar,
    /// A hint that `left` is 0, which only `left` itself is sure to tell.
    ended: AtomicBool,
}
struct Left {
    count: usize,
    panic: Option<Box<dyn Any + Send>>,
}

impl Job {
    /// Takes indices until there are none.
    fn work(&self) {
        loop {
            let i = self.next.fetch_add(1, Relaxed);
            if i >= self.count {
                return;
            }
            let result = catch_unwind(AssertUnwindSafe(|| (self.body)(i)));
            let mut left = lock(&self.left);
            left.count -= 1;
            if let Err(e) = result {
                if left.panic.is_none() {
                    left.panic = Some(e);
                } else {
                    // Dropping it could panic again, and that would leave `run` before the loop has ended.
                    std::mem::forget(e);
                }
            }
            if left.count == 0 {
                self.ended.store(true, Relaxed);
                self.done.notify_all();
            }
        }
    }
    fn open(&self) -> bool {
        self.next.load(Relaxed) < self.count
    }
}

struct Workers {
    jobs: Mutex<VecDeque<Arc<Job>>>,
    wake: Condvar,
    /// Loops started so far, for threads that watch for the next one.
    started: AtomicUsize,
    /// Threads that wait for `wake`. Changes only with `jobs` locked.
    asleep: AtomicUsize,
    threads: usize,
}

/// Loops often follow each other closely, and waking a thread takes longer than some of them. So a thread first looks for a
/// while whether `ready`.
fn watch(ready: impl Fn() -> bool) -> bool {
    const LONG: Duration = Duration::from_micros(50);
    let start = Instant::now();
    loop {
        for _ in 0..32 {
            if ready() {
                return true;
            }
            std::hint::spin_loop();
        }
        if start.elapsed() > LONG {
            return false;
        }
    }
}

/// No panic can leave these half changed.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Loops of so few parts have threads of their own on Windows, which takes long to wake one. The same few are then still awake
/// for the next loop, while a call to any of many finds another one asleep.
pub const FEW: usize = 8;

fn all() -> usize {
    static ALL: OnceLock<usize> = OnceLock::new();
    *ALL.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}
fn workers(count: usize) -> &'static Workers {
    static MANY: (OnceLock<Workers>, std::sync::Once) = (OnceLock::new(), std::sync::Once::new());
    static SOME: (OnceLock<Workers>, std::sync::Once) = (OnceLock::new(), std::sync::Once::new());
    if cfg!(windows) && count <= FEW && all() > FEW { start(&SOME, FEW) } else { start(&MANY, all()) }
}
fn start((workers, started): &'static (OnceLock<Workers>, std::sync::Once), threads: usize) -> &'static Workers {
    let w = workers.get_or_init(|| Workers {
        jobs: Mutex::default(),
        wake: Condvar::new(),
        started: AtomicUsize::new(0),
        asleep: AtomicUsize::new(0),
        threads,
    });
    started.call_once(|| {
        for i in 1..w.threads {
            // Without the thread the others do its share.
            let _ = std::thread::Builder::new()
                .name(format!("passivator-cpu-{i}-of-{threads}"))
                .spawn(move || {
                    let mut seen = 0;
                    loop {
                        watch(|| w.started.load(Relaxed) != seen);
                        let job = {
                            let mut jobs = lock(&w.jobs);
                            loop {
                                while jobs.front().is_some_and(|j| !j.open()) {
                                    jobs.pop_front();
                                }
                                seen = w.started.load(Relaxed);
                                if let Some(j) = jobs.front() {
                                    break j.clone();
                                }
                                w.asleep.fetch_add(1, Relaxed);
                                jobs = w.wake.wait(jobs).unwrap_or_else(|e| e.into_inner());
                                w.asleep.fetch_sub(1, Relaxed);
                            }
                        };
                        job.work();
                    }
                });
        }
    });
    w
}

/// Threads a loop runs on, with the caller.
pub fn threads() -> usize {
    all()
}

/// Calls `f` with every index below `count`, each once and in any order. A panic in one of them comes out here, after
/// the others.
pub fn run(count: usize, f: impl Fn(usize) + Sync) {
    if count <= 1 || threads() == 1 {
        return (0..count).for_each(f);
    }
    let body: &Body<'_> = &f;
    // SAFETY: only the lifetime changes. A thread calls `body` only for an index it took below `count`, and lowers
    // `left` after the call. This function neither returns nor unwinds before `left` is 0: `work` catches the panics
    // of the body, and `lock` and `wait` accept a poisoned mutex. So `f` outlives every call.
    #[allow(unsafe_code)]
    let body = unsafe { std::mem::transmute::<&Body<'_>, &'static Body<'static>>(body) };
    let job = Arc::new(Job {
        body,
        count,
        next: AtomicUsize::new(0),
        left: Mutex::new(Left { count, panic: None }),
        done: Condvar::new(),
        ended: AtomicBool::new(false),
    });
    let w = workers(count);
    let asleep = {
        let mut jobs = lock(&w.jobs);
        jobs.push_back(job.clone());
        w.started.fetch_add(1, Relaxed);
        w.asleep.load(Relaxed)
    };
    if count > asleep {
        if asleep > 0 {
            w.wake.notify_all();
        }
    } else {
        for _ in 1..count {
            w.wake.notify_one();
        }
    }
    job.work();
    // Most often the others are about to end too.
    watch(|| job.ended.load(Relaxed));
    let mut left = lock(&job.left);
    while left.count > 0 {
        left = job.done.wait(left).unwrap_or_else(|e| e.into_inner());
    }
    let panic = left.panic.take();
    drop(left);
    if let Some(e) = panic {
        resume_unwind(e);
    }
}

/// `run` with a value of its own for each thread, such as a buffer.
pub fn run_with<S>(count: usize, init: impl Fn() -> S + Sync, f: impl Fn(&mut S, usize) + Sync) {
    run_on(threads(), count, init, f);
}
/// The same on at most `most` threads.
pub fn run_on<S>(most: usize, count: usize, init: impl Fn() -> S + Sync, f: impl Fn(&mut S, usize) + Sync) {
    let next = AtomicUsize::new(0);
    run(count.min(threads()).min(most.max(1)), |_| {
        let mut state = None;
        loop {
            let i = next.fetch_add(1, Relaxed);
            if i >= count {
                return;
            }
            f(state.get_or_insert_with(&init), i);
        }
    });
}

/// Calls `f(state, i, chunk)` for the chunks of `size` elements, the last of which can be shorter.
pub fn chunks_with<T: Send, S>(
    data: &mut [T],
    size: usize,
    init: impl Fn() -> S + Sync,
    f: impl Fn(&mut S, usize, &mut [T]) + Sync,
) {
    assert!(size > 0);
    let count = data.len().div_ceil(size);
    if count == 0 { return; }
    if count == 1 || threads() == 1 {
        let mut state = init();
        return data.chunks_mut(size).enumerate().for_each(|(i, part)| f(&mut state, i, part));
    }
    // Sharing a single iterator serializes short chunks behind a contended mutex.
    // Give each group its own exclusive slice. The atomic index in run_with hands
    // it out exactly once, so acquiring its lock never waits for another worker.
    let group = count.div_ceil(8 * threads());
    let parts: Vec<_> = data.chunks_mut(size * group).map(Mutex::new).collect();
    run_with(parts.len(), init, |state, i| {
        for (j, part) in lock(&parts[i]).chunks_mut(size).enumerate() {
            f(state, i * group + j, part);
        }
    });
}

pub fn chunks<T: Send>(data: &mut [T], size: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    chunks_with(data, size, || (), |_, i, c| f(i, c));
}

/// The results of `f` in order.
pub fn map<R: Send>(count: usize, f: impl Fn(usize) -> R + Sync) -> Vec<R> {
    let mut out: Vec<Option<R>> = (0..count).map(|_| None).collect();
    chunks(&mut out, 1, |i, r| r[0] = Some(f(i)));
    out.into_iter()
        .map(|r| r.expect("every index ran"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_index_runs_once_also_in_nested_loops() {
        for n in [0, 1, 2, 7, 1000] {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            run(n, |i| {
                hits[i].fetch_add(1, Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Relaxed) == 1));
        }
        for most in [0, 1, 3, 1000] {
            let hits: Vec<AtomicUsize> = (0..100).map(|_| AtomicUsize::new(0)).collect();
            let states = AtomicUsize::new(0);
            run_on(most, 100, || states.fetch_add(1, Relaxed), |_, i| {
                hits[i].fetch_add(1, Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Relaxed) == 1));
            assert!((1..=most.max(1)).contains(&states.load(Relaxed)));
        }
        let sums = map(40, |i| map(50, |j| i * j).into_iter().sum::<usize>());
        assert!(sums.iter().enumerate().all(|(i, &s)| s == i * 1225));
    }

    #[test]
    fn chunks_cover_the_data() {
        let mut v = vec![0; 1003];
        chunks_with(
            &mut v,
            10,
            || 5,
            |s, i, c| {
                assert_eq!(*s, 5);
                c.fill(i);
            },
        );
        assert!(v.iter().enumerate().all(|(i, &x)| x == i / 10));
    }

    #[test]
    fn loops_of_several_callers_run_side_by_side() {
        std::thread::scope(|s| {
            for t in 0..8 {
                s.spawn(move || {
                    for n in 0..200 {
                        assert_eq!(map(n, |i| i + t).len(), n);
                    }
                });
            }
        });
    }

    #[test]
    fn a_panic_reaches_the_caller_and_the_threads_go_on() {
        let ran = AtomicUsize::new(0);
        let r = catch_unwind(AssertUnwindSafe(|| {
            run(100, |i| {
                ran.fetch_add(1, Relaxed);
                assert!(i != 13);
            })
        }));
        assert!(r.is_err());
        assert_eq!(ran.load(Relaxed), 100);
        assert_eq!(map(100, |i| i).len(), 100);
    }

    #[test]
    fn a_panic_that_panics_again_when_dropped_does_not_end_the_loop_early() {
        struct Bomb;
        impl Drop for Bomb {
            fn drop(&mut self) {
                if !std::thread::panicking() {
                    panic!("dropped");
                }
            }
        }
        let ran = AtomicUsize::new(0);
        let r = catch_unwind(AssertUnwindSafe(|| {
            run(64, |_| {
                ran.fetch_add(1, Relaxed);
                std::panic::panic_any(Bomb);
            })
        }));
        std::mem::forget(r.unwrap_err());
        assert_eq!(ran.load(Relaxed), 64);
    }
}
