//! A thread that runs one half of a step while its caller runs the other, such as the host's experts beside a device.
//! The data of a job moves to the thread and back with its result.
//!
//! Steps follow each other within microseconds, less than waking a thread takes. So both sides first spin for a short
//! while, and only then sleep.
use std::{
    hint::spin_loop,
    io,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{
            AtomicU8,
            Ordering::{Acquire, Release},
        },
    },
    thread::{self, JoinHandle, Thread},
    time::{Duration, Instant},
};

const SPIN: Duration = Duration::from_micros(50);
const IDLE: u8 = 0;
const JOB: u8 = 1;
const DONE: u8 = 2;
const QUIT: u8 = 3;

enum Slot<T, R> {
    Empty,
    Job(T, Thread),
    Result(thread::Result<R>),
}

struct Shared<T, R> {
    state: AtomicU8,
    slot: Mutex<Slot<T, R>>,
}

impl<T, R> Shared<T, R> {
    /// Waits for a state that `ready` accepts. Whoever sets it unparks this thread.
    fn wait(&self, ready: impl Fn(u8) -> bool) -> u8 {
        let start = Instant::now();
        loop {
            for _ in 0..64 {
                let s = self.state.load(Acquire);
                if ready(s) {
                    return s;
                }
                spin_loop();
            }
            // Returns at once if the unpark came after the check above.
            if start.elapsed() > SPIN {
                thread::park();
            }
        }
    }
    fn slot(&self) -> MutexGuard<'_, Slot<T, R>> {
        self.slot.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn take(&self) -> Slot<T, R> {
        std::mem::replace(&mut *self.slot(), Slot::Empty)
    }
}

pub struct Worker<T, R> {
    shared: Arc<Shared<T, R>>,
    thread: Option<JoinHandle<()>>,
    busy: bool,
}

impl<T: Send + 'static, R: Send + 'static> Worker<T, R> {
    /// A thread that runs `work` for each job.
    pub fn new(name: &str, mut work: impl FnMut(T) -> R + Send + 'static) -> io::Result<Self> {
        let shared = Arc::new(Shared {
            state: AtomicU8::new(IDLE),
            slot: Mutex::new(Slot::Empty),
        });
        let s = shared.clone();
        let thread = thread::Builder::new().name(name.into()).spawn(move || {
            while s.wait(|x| x == JOB || x == QUIT) == JOB {
                let Slot::Job(job, caller) = s.take() else {
                    return;
                };
                let result = catch_unwind(AssertUnwindSafe(|| work(job)));
                *s.slot() = Slot::Result(result);
                s.state.store(DONE, Release);
                caller.unpark();
            }
        })?;
        Ok(Self {
            shared,
            thread: Some(thread),
            busy: false,
        })
    }

    /// Hands over a job. The result of an earlier one that nobody took is dropped.
    pub fn start(&mut self, job: T) {
        self.settle();
        *self.shared.slot() = Slot::Job(job, thread::current());
        self.busy = true;
        self.shared.state.store(JOB, Release);
        if let Some(t) = &self.thread {
            t.thread().unpark();
        }
    }

    /// The result of the last job, or None without one. A panic of the job goes on here.
    pub fn finish(&mut self) -> Option<R> {
        match self.settle()? {
            Ok(r) => Some(r),
            Err(panic) => resume_unwind(panic),
        }
    }

    /// Runs `job` on the thread and `here` on this one, and returns when both are done.
    pub fn both<B>(&mut self, job: T, here: impl FnOnce() -> B) -> (R, B) {
        self.start(job);
        let mine = here();
        (self.finish().expect("a job was started"), mine)
    }
}

impl<T, R> Worker<T, R> {
    fn settle(&mut self) -> Option<thread::Result<R>> {
        if !std::mem::take(&mut self.busy) {
            return None;
        }
        self.shared.wait(|s| s == DONE);
        let Slot::Result(r) = self.shared.take() else {
            return None;
        };
        self.shared.state.store(IDLE, Release);
        Some(r)
    }
}

impl<T, R> Drop for Worker<T, R> {
    fn drop(&mut self) {
        self.settle();
        self.shared.state.store(QUIT, Release);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_halves_run_and_the_data_comes_back() {
        let mut w = Worker::new("test-worker", |(mut v, x): (Vec<u64>, u64)| {
            v[(x % 100) as usize] += x;
            v
        })
        .unwrap();
        let (mut theirs, mut mine) = (vec![0; 100], vec![0; 100]);
        for x in 1..=20_000u64 {
            (theirs, _) = w.both((theirs, x), || mine[(x % 100) as usize] += x);
        }
        assert_eq!(theirs, mine);
        // After a pause both sides sleep.
        thread::sleep(Duration::from_millis(5));
        w.start((theirs, 100));
        thread::sleep(Duration::from_millis(5));
        assert_eq!(w.finish().unwrap()[0], mine[0] + 100);
        assert!(w.finish().is_none());
    }

    #[test]
    fn a_panic_reaches_the_caller_and_the_thread_goes_on() {
        let mut w = Worker::new("test-panic", |x: u32| {
            assert!(x != 3, "three");
            x + 1
        })
        .unwrap();
        assert!(catch_unwind(AssertUnwindSafe(|| w.both(3, || ()))).is_err());
        assert_eq!(w.both(4, || 'a'), (5, 'a'));
        // The caller's half fails: the result is dropped with the next job.
        assert!(catch_unwind(AssertUnwindSafe(|| w.both(7, || panic!("here")))).is_err());
        assert_eq!(w.both(1, || ()).0, 2);
        w.start(9);
    }
}
