//! Memory cut into slots of one size that some threads fill while others wait to read them.
//!
//! A slot's bytes always have one owner the compiler can see. While a slot is filled they are behind a lock, and each
//! part copies its bytes in. The last part moves them to where readers share them until the slot is filled again.
use std::ops::Range;
use std::sync::{
    Arc, Mutex, MutexGuard, OnceLock,
    atomic::{
        AtomicUsize,
        Ordering::{Acquire, Relaxed, Release},
    },
};

/// The bytes of a slot.
pub trait Memory: Send + Sync {
    fn bytes(&self) -> &[u8];
    fn bytes_mut(&mut self) -> &mut [u8];
    /// Whether a GPU can copy from it by itself.
    fn locked(&self) -> bool {
        false
    }
}
impl Memory for Vec<u8> {
    fn bytes(&self) -> &[u8] {
        self
    }
    fn bytes_mut(&mut self) -> &mut [u8] {
        self
    }
}
/// Makes the memory of slots of so many bytes. Without it they get ordinary memory.
pub type Source = dyn Fn(usize) -> Supply + Send + Sync;
/// What a source has at the moment.
pub enum Supply {
    Now(Box<dyn Memory>),
    Later,
    Never,
}

/// The slots. A slot is filled only while nobody holds or fills it, and read only once every part of it is dropped.
pub struct Pool {
    slot: usize,
    slots: Box<[Mutex<Arc<Slot>>]>,
    source: OnceLock<Arc<Source>>,
    /// What the source gave for the next fill.
    next: Mutex<Option<Box<dyn Memory>>>,
}

struct Slot {
    /// `Held`s of this slot.
    readers: AtomicUsize,
    fill: Mutex<Fill>,
    /// Set once no part is left: the bytes, or None when a part failed.
    ready: OnceLock<Option<Box<dyn Memory>>>,
}

#[derive(Default)]
struct Fill {
    /// None before the first fill, and while readers have it.
    bytes: Option<Box<dyn Memory>>,
    /// Parts still to be written.
    left: usize,
    failed: bool,
}

/// No panic can leave what these guard half changed.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Slot {
    /// A slot that was never filled, or whose fill failed.
    fn empty() -> Self {
        Slot {
            readers: AtomicUsize::new(0),
            fill: Mutex::default(),
            ready: OnceLock::from(None),
        }
    }
    fn idle(&self) -> bool {
        self.ready.get().is_some() && self.readers.load(Acquire) == 0
    }
}

impl Pool {
    /// The memory of a slot is taken when it is first filled.
    pub fn new(slot: usize, count: usize) -> std::io::Result<Arc<Pool>> {
        slot.checked_mul(count)
            .filter(|&len| len <= isize::MAX as usize)
            .ok_or(std::io::ErrorKind::OutOfMemory)?;
        let slots = (0..count).map(|_| Mutex::new(Arc::new(Slot::empty())));
        Ok(Arc::new(Pool {
            slot,
            slots: slots.collect(),
            source: OnceLock::new(),
            next: Mutex::new(None),
        }))
    }
    /// Where slots get their memory. Those that are filled while the source has none get it at a later fill. Only the first call
    /// counts. The source must not wait for anybody.
    pub fn memory_from(&self, source: Arc<Source>) {
        let _ = self.source.set(source);
        // It may need the size in advance.
        self.prepared();
    }

    /// Bytes of a slot, and how many there are.
    pub fn slot(&self) -> usize {
        self.slot
    }
    pub fn count(&self) -> usize {
        self.slots.len()
    }
    /// Whether nobody holds or fills slot `s`.
    pub fn idle(&self, s: usize) -> bool {
        lock(&self.slots[s]).idle()
    }

    /// Whether it is no use to wait before a fill: the source has memory for it, or will never have any.
    pub fn prepared(&self) -> bool {
        let mut next = lock(&self.next);
        if next.is_none() {
            match self.source.get().map(|make| make(self.slot)) {
                Some(Supply::Now(m)) => *next = Some(m).filter(|m| m.bytes().len() == self.slot),
                Some(Supply::Later) => return false,
                Some(Supply::Never) | None => {}
            }
        }
        true
    }

    /// The first `len` bytes of slot `s` in parts of `step` bytes, to write from any thread. None when the slot is in use.
    pub fn fill(&self, s: usize, len: usize, step: usize) -> Option<Vec<Part>> {
        assert!(0 < len && len <= self.slot && step > 0);
        let mut current = lock(&self.slots[s]);
        if !current.idle() {
            return None;
        }
        // New readers need the lock held here. A part or reader that has just finished may still be letting go of the
        // slot, which takes it a few instructions.
        let slot = loop {
            if Arc::get_mut(&mut current).is_some() {
                break Arc::get_mut(&mut current).expect("the only owner");
            }
            std::thread::yield_now();
        };
        let fill = slot.fill.get_mut().unwrap_or_else(|e| e.into_inner());
        if let Some(Some(bytes)) = slot.ready.take() {
            fill.bytes = Some(bytes);
        }
        if fill.bytes.as_ref().is_none_or(|b| !b.locked()) {
            self.prepared();
            let special = lock(&self.next).take();
            // Zeroed by the system page by page, when first touched.
            fill.bytes = special.or_else(|| fill.bytes.take()).or_else(|| Some(Box::new(vec![0; self.slot])));
        }
        (fill.left, fill.failed) = (len.div_ceil(step), false);
        let part = |at| Part {
            slot: current.clone(),
            at,
            len: step.min(len - at),
            written: false,
        };
        Some((0..len).step_by(step).map(part).collect())
    }

    /// Bytes `at` of slot `s`, which nothing refills while this lives.
    pub fn hold(&self, s: usize, at: Range<usize>) -> Held {
        assert!(at.start <= at.end && at.end <= self.slot);
        Held::new(&lock(&self.slots[s]), at)
    }
}

/// A part of a slot that only this may write. Dropped without `finish`, the fill failed.
pub struct Part {
    slot: Arc<Slot>,
    at: usize,
    len: usize,
    written: bool,
}

impl Part {
    /// Bytes that `finish` takes.
    pub fn size(&self) -> usize {
        self.len
    }
    /// Writes the part.
    ///
    /// # Panics
    /// Panics when `bytes` has another length than the part.
    pub fn finish(mut self, bytes: &[u8]) {
        assert_eq!(bytes.len(), self.len, "the bytes of a part");
        let mut fill = lock(&self.slot.fill);
        let to = fill.bytes.as_mut().expect("memory while it is filled");
        to.bytes_mut()[self.at..][..self.len].copy_from_slice(bytes);
        drop(fill);
        self.written = true;
    }
}
impl Drop for Part {
    fn drop(&mut self) {
        let mut fill = lock(&self.slot.fill);
        fill.failed |= !self.written;
        fill.left -= 1;
        if fill.left == 0 {
            let bytes = if fill.failed { None } else { fill.bytes.take() };
            let _ = self.slot.ready.set(bytes);
        }
    }
}

/// A reader of a slot.
pub struct Held {
    slot: Arc<Slot>,
    at: Range<usize>,
}

impl Held {
    fn new(slot: &Arc<Slot>, at: Range<usize>) -> Self {
        slot.readers.fetch_add(1, Relaxed);
        Held {
            slot: slot.clone(),
            at,
        }
    }

    /// Whether no part is left to be written.
    #[inline]
    pub fn ready(&self) -> bool {
        self.slot.ready.get().is_some()
    }

    /// The bytes, once no part is left. None when one of them failed.
    #[inline]
    pub fn get(&self) -> Option<&[u8]> {
        for _ in 0..128 {
            if self.ready() {
                break;
            }
            std::hint::spin_loop();
        }
        self.slot.ready.wait().as_ref().map(|b| &b.bytes()[self.at.clone()])
    }
    /// Whether the bytes are there and a GPU can copy them by itself.
    pub fn locked(&self) -> bool {
        matches!(self.slot.ready.get(), Some(Some(b)) if b.locked())
    }
}
impl Clone for Held {
    fn clone(&self) -> Self {
        Held::new(&self.slot, self.at.clone())
    }
}
impl Drop for Held {
    fn drop(&mut self) {
        self.slot.readers.fetch_sub(1, Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_in_use_is_not_filled() {
        let p = Pool::new(8192, 2).unwrap();
        let parts = p.fill(1, 8000, 3000).unwrap();
        assert_eq!(
            parts.iter().map(Part::size).collect::<Vec<_>>(),
            [3000, 3000, 2000]
        );
        let held = p.hold(1, 2999..6001);
        assert!(!held.ready() && p.fill(1, 1, 1).is_none() && p.idle(0));
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(5));
                for (i, part) in parts.into_iter().enumerate() {
                    let bytes = vec![i as u8 + 1; part.size()];
                    part.finish(&bytes);
                }
            });
            let b = held.get().unwrap();
            assert!(b[0] == 1 && b[1..3001].iter().all(|&b| b == 2) && b[3001] == 3);
        });
        let again = held.clone();
        drop(held);
        assert!(p.fill(1, 1, 1).is_none());
        drop(again);
        assert!(p.idle(1) && p.fill(1, 1, 1).is_some());
        assert!(
            p.hold(1, 0..1).get().is_none(),
            "that fill was never finished"
        );
        p.fill(1, 1, 1).unwrap().pop().unwrap().finish(&[9]);
        assert_eq!(
            p.hold(1, 0..1).get(),
            Some(&[9][..]),
            "filled after a failure"
        );
    }

    /// Threads that refill and read few slots never see half a fill.
    #[test]
    fn readers_see_whole_fills() {
        let p = Pool::new(4096, 3).unwrap();
        std::thread::scope(|s| {
            for t in 0..4usize {
                let p = &p;
                s.spawn(move || {
                    for i in 0..3000usize {
                        let at = (i * 7 + t) % 3;
                        if let Some(parts) = p.fill(at, 4096, 1024) {
                            for part in parts {
                                part.finish(&[(i + t) as u8; 1024]);
                            }
                        }
                        let held = p.hold(at, 0..4096);
                        let b = held.get().unwrap();
                        assert!(b.iter().all(|&v| v == b[0]));
                    }
                });
            }
        });
    }

    /// Memory as if a GPU could read it by itself.
    struct Special(Vec<u8>);
    impl Memory for Special {
        fn bytes(&self) -> &[u8] {
            &self.0
        }
        fn bytes_mut(&mut self) -> &mut [u8] {
            &mut self.0
        }
        fn locked(&self) -> bool {
            true
        }
    }
    #[test]
    fn slots_get_special_memory_once_there_is_some() {
        let (pool, some) = (Pool::new(8, 1).unwrap(), Arc::new(std::sync::atomic::AtomicBool::new(false)));
        let there = some.clone();
        pool.memory_from(Arc::new(move |n| if there.load(Relaxed) { Supply::Now(Box::new(Special(vec![0; n]))) } else { Supply::Later }));
        assert!(!pool.prepared());
        for (fill, locked) in [(1u8, false), (2, true), (3, true)] {
            some.store(fill == 2, Relaxed);
            pool.fill(0, 8, 8).unwrap().pop().unwrap().finish(&[fill; 8]);
            let held = pool.hold(0, 0..8);
            assert_eq!((held.get(), held.locked()), (Some(&[fill; 8][..]), locked));
        }
    }
}
