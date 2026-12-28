//! A host-memory cache of routed expert matrices for models larger than RAM.
//!
//! The kernel's page cache is a poor cache for this access pattern: readahead pages enter reclaim's coldest
//! generation, and pages touched only through a mapping are aged late. Here a matrix that misses VRAM is copied into
//! anonymous memory with direct reads (no second copy in the page cache), and a plain LRU in each size class decides
//! what stays.
//!
//! Reads run on threads of their own, in 512 KiB steps, so the CPU kernels can start on the cached experts while the
//! missing ones arrive (`sys::pool`).
use crate::sys::pool::{Held, Part, Pool};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::{
    fs::File,
    io,
    path::Path,
    time::Duration,
};

const PAGE: usize = 4096;
const NONE: u32 = u32::MAX;
/// Reads in steps of this size keep many requests in flight per matrix.
const STEP: usize = 512 << 10;
const THREADS: usize = 16;
/// Where a matrix lies: the file by its place in the list given to `HostCache::new`, and the bytes in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Matrix {
    pub file: usize,
    pub offset: u64,
    pub len: usize,
}

struct Source {
    len: u64,
    /// The file for reads past the page cache, if the system allows them, and the one for others. Each read thread takes its
    /// own where the system lets only one at a time read through the same.
    open: Vec<(Option<File>, File)>,
}
/// How often each file is open.
const HANDLES: usize = if cfg!(windows) { THREADS } else { 1 };

/// The LRU of one pool: slot links, most recent at `head`.
struct Lru {
    key: Vec<Option<Matrix>>,
    prev: Vec<u32>,
    next: Vec<u32>,
    head: u32,
    tail: u32,
    used: u32,
}

impl Lru {
    fn new(count: usize) -> Self {
        Lru {
            key: vec![None; count],
            prev: vec![NONE; count],
            next: vec![NONE; count],
            head: NONE,
            tail: NONE,
            used: 0,
        }
    }

    fn unlink(&mut self, s: u32) {
        let (p, n) = (self.prev[s as usize], self.next[s as usize]);
        if p == NONE {
            self.head = n
        } else {
            self.next[p as usize] = n
        }
        if n == NONE {
            self.tail = p
        } else {
            self.prev[n as usize] = p
        }
        self.prev[s as usize] = NONE;
        self.next[s as usize] = NONE;
    }

    fn push_front(&mut self, s: u32) {
        self.next[s as usize] = self.head;
        self.prev[s as usize] = NONE;
        if self.head != NONE {
            self.prev[self.head as usize] = s;
        }
        self.head = s;
        if self.tail == NONE {
            self.tail = s;
        }
    }

    fn linked(&self, s: u32) -> bool {
        self.head == s || self.prev[s as usize] != NONE
    }

    /// Make `s` the next slot to reuse.
    fn demote(&mut self, s: u32) {
        if self.linked(s) {
            self.unlink(s);
        }
        self.prev[s as usize] = self.tail;
        self.next[s as usize] = NONE;
        if self.tail != NONE {
            self.next[self.tail as usize] = s;
        }
        self.tail = s;
        if self.head == NONE {
            self.head = s;
        }
    }

    fn touch(&mut self, s: u32) {
        if self.head != s {
            self.unlink(s);
            self.push_front(s);
        }
    }

    /// A never used slot, else the least recent one nobody holds or fills.
    fn take(&mut self, busy: impl Fn(u32) -> bool) -> Option<u32> {
        if (self.used as usize) < self.key.len() {
            self.used += 1;
            return Some(self.used - 1);
        }
        let mut s = self.tail;
        while s != NONE && busy(s) {
            s = self.prev[s as usize];
        }
        (s != NONE).then_some(s)
    }
}

/// One step of a slot's fill: `part` from `off` on in file `src`.
struct Chunk {
    pool: usize,
    slot: u32,
    src: usize,
    off: u64,
    part: Part,
}

/// Reads a dispatched layer waits for, then warming, and the matrices to warm after those.
#[derive(Default)]
struct Queue {
    urgent: VecDeque<Chunk>,
    warm: VecDeque<Chunk>,
    later: VecDeque<Matrix>,
    /// Parts of requests that are being read now.
    awaited: usize,
    warming: bool,
    closed: bool,
}

struct State {
    map: HashMap<Matrix, (usize, u32)>,
    lru: Vec<Lru>,
}

/// The cache proper, shared with its read threads.
pub struct Cache {
    sources: Vec<Source>,
    pools: Vec<Arc<Pool>>,
    state: Mutex<State>,
    queue: Mutex<Queue>,
    wake: Condvar,
    read: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    direct: AtomicBool,
}

impl Cache {
    fn run(&self, thread: usize) {
        // Direct reads need whole pages of memory. Zeroed pages take none until a read touches them.
        let mut pages = vec![0u8; STEP + PAGE];
        let at = pages.as_ptr().addr().next_multiple_of(PAGE) - pages.as_ptr().addr();
        while let Some((c, awaited)) = self.next() {
            self.fill(thread, c, &mut pages[at..][..STEP]);
            if awaited {
                let mut q = self.queue.lock().unwrap();
                q.awaited -= 1;
                if q.awaited == 0 && !q.later.is_empty() {
                    self.wake.notify_one();
                }
            }
        }
    }

    fn next(&self) -> Option<(Chunk, bool)> {
        let mut q = self.queue.lock().unwrap();
        loop {
            if q.closed {
                return None;
            }
            if let Some(c) = q.urgent.pop_front() {
                q.awaited += 1;
                return Some((c, true));
            }
            if let Some(c) = q.warm.pop_front() {
                return Some((c, false));
            }
            if q.later.is_empty() {
                q = self.wake.wait(q).unwrap();
                continue;
            }
            // Not while someone waits for the drive. Requests that find all in RAM do not stop it: a reply makes those all
            // the time, and is slow until RAM is full.
            if q.warming || q.awaited > 0 {
                q = self.wake.wait_timeout(q, Duration::from_millis(100)).unwrap().0;
                continue;
            }
            // Nor before there is memory that the GPU can copy from. The threads must stay free for urgent reads meanwhile.
            let size = q.later.front().map_or(0, |m| slot_for(m.len));
            if !self.pools.iter().filter(|p| p.slot() == size).all(|p| p.prepared()) {
                q = self.wake.wait_timeout(q, Duration::from_millis(2)).unwrap().0;
                continue;
            }
            // One thread at a time, or the matrices would lose their order.
            let m = q.later.pop_front().unwrap();
            q.warming = true;
            drop(q);
            self.request(&[m], None);
            q = self.queue.lock().unwrap();
            q.warming = false;
        }
    }

    /// Reads into this thread's `buffer`, then copies to the slot. A part whose read fails is dropped unfinished, which
    /// fails the slot.
    fn fill(&self, thread: usize, c: Chunk, buffer: &mut [u8]) {
        let buffer = &mut buffer[..c.part.size()];
        let src = &self.sources[c.src];
        // The file may end inside the last page.
        let want = buffer
            .len()
            .min((src.len - c.off).min(usize::MAX as u64) as usize);
        let (direct, file) = &src.open[thread % src.open.len()];
        let direct = direct.as_ref().filter(|_| self.direct.load(Relaxed));
        let mut done = direct.is_some_and(|f| read_all(f, buffer, c.off, want).is_ok());
        if !done {
            if direct.is_some() {
                self.direct.store(false, Relaxed);
            }
            done = read_all(file, buffer, c.off, want).is_ok();
        }
        if done {
            self.read.fetch_add(want as u64, Relaxed);
            c.part.finish(buffer);
        }
    }

    /// See `Pool::memory_from`.
    pub fn memory_from(&self, source: &Arc<crate::sys::pool::Source>) {
        self.pools.iter().for_each(|p| p.memory_from(source.clone()));
    }
    #[cfg(any(test, backend = "cuda", backend = "vulkan"))]
    /// Each pool is capped at the number of matrices in its size class.
    pub(crate) fn fits_all(&self, matrices: usize) -> bool {
        self.pools.iter().map(|p| p.count()).sum::<usize>() == matrices
    }
    pub fn capacity(&self) -> usize {
        self.pools.iter().map(|p| p.count() * p.slot()).sum()
    }

    /// Whether reads bypass the page cache.
    pub fn direct(&self) -> bool {
        self.direct.load(Relaxed) && self.sources.iter().all(|s| s.open.iter().all(|o| o.0.is_some()))
    }

    /// Bytes read, hits and misses so far.
    pub fn traffic(&self) -> (u64, u64, u64) {
        (
            self.read.load(Relaxed),
            self.hits.load(Relaxed),
            self.misses.load(Relaxed),
        )
    }

    /// Makes the copies of these matrices the next to evict: a VRAM copy now serves them, and a second copy here would
    /// take the room of an expert only RAM can hold. Kept until then, should VRAM drop them.
    pub fn demote(&self, mats: &[Matrix]) {
        let st = &mut *self.state.lock().unwrap();
        for m in mats {
            if let Some(&(p, s)) = st.map.get(m) {
                st.lru[p].demote(s);
            }
        }
    }

    /// Reads `mats` in this order whenever no request waits for the drive, into free slots only.
    pub fn warm(&self, mats: impl IntoIterator<Item = Matrix>) {
        self.queue.lock().unwrap().later.extend(mats);
        self.wake.notify_all();
    }

    /// Copies of `mats`, some still being read. Missing ones are queued in the given order, ahead of warming; warming
    /// ones are promoted. A matrix whose `keep` is false (used by few tokens of a long prompt) is cached as the next to
    /// evict, so one prompt cannot flush the experts decode keeps using. None for a matrix the cache cannot hold now.
    pub fn fetch(&self, mats: &[Matrix], keep: &[bool]) -> Vec<Option<Held>> {
        assert_eq!(mats.len(), keep.len());
        self.request(mats, Some(keep))
    }

    /// `fetch`, or without `keep` a warming read.
    fn request(&self, mats: &[Matrix], keep: Option<&[bool]>) -> Vec<Option<Held>> {
        let mut out: Vec<Option<Held>> = mats.iter().map(|_| None).collect();
        let (mut jobs, mut promote) = (Vec::new(), Vec::new());
        let mut guard = self.state.lock().unwrap();
        let st = &mut *guard;
        for (i, m) in mats.iter().enumerate() {
            let into = (m.offset % PAGE as u64) as usize;
            let hold = |p: usize, s: u32| self.pools[p].hold(s as usize, into..into + m.len);
            if let Some(&(p, s)) = st.map.get(m) {
                let held = hold(p, s);
                if !(held.ready() && held.get().is_none()) {
                    // Warming does not make an entry recent.
                    let Some(keep) = keep else { continue };
                    if keep[i] {
                        st.lru[p].touch(s);
                    }
                    if !held.ready() {
                        promote.push((p, s));
                    }
                    out[i] = Some(held);
                    self.hits.fetch_add(1, Relaxed);
                    continue;
                }
                // Its read failed: forget it and try again.
                st.map.remove(m);
                st.lru[p].key[s as usize] = None;
                st.lru[p].demote(s);
            }
            if keep.is_some() {
                self.misses.fetch_add(1, Relaxed);
            }
            let Some(src) = self.sources.get(m.file) else {
                continue;
            };
            if m.len == 0
                || m.offset
                    .checked_add(m.len as u64)
                    .is_none_or(|end| end > src.len)
            {
                continue;
            }
            let Some(p) = self.pools.iter().position(|p| p.slot() == slot_for(m.len)) else {
                continue;
            };
            let (pool, lru) = (&self.pools[p], &mut st.lru[p]);
            // Warming fills free slots only, never evicting what requests used.
            if keep.is_none() && lru.used as usize >= pool.count() {
                continue;
            }
            let Some(s) = lru.take(|s| !pool.idle(s as usize)) else {
                continue;
            };
            let Some(parts) = pool.fill(s as usize, (into + m.len).next_multiple_of(PAGE), STEP)
            else {
                continue;
            };
            let old = lru.key[s as usize].replace(*m);
            if lru.linked(s) {
                lru.unlink(s);
            }
            if keep.is_none_or(|keep| keep[i]) {
                lru.push_front(s);
            } else {
                lru.demote(s);
            }
            if let Some(old) = old {
                st.map.remove(&old);
            }
            st.map.insert(*m, (p, s));
            let start = m.offset - into as u64;
            jobs.extend(parts.into_iter().enumerate().map(|(k, part)| Chunk {
                pool: p,
                slot: s,
                src: m.file,
                off: start + (k * STEP) as u64,
                part,
            }));
            if keep.is_some() {
                out[i] = Some(hold(p, s));
            }
        }
        let n = jobs.len();
        let mut q = self.queue.lock().unwrap();
        if keep.is_none() {
            q.warm.extend(jobs);
        } else {
            if !promote.is_empty() {
                let (now, later): (VecDeque<_>, VecDeque<_>) = std::mem::take(&mut q.warm)
                    .into_iter()
                    .partition(|c| promote.contains(&(c.pool, c.slot)));
                q.urgent.extend(now);
                q.warm = later;
            }
            q.urgent.extend(jobs);
        }
        drop(q);
        drop(guard);
        if n >= THREADS {
            self.wake.notify_all();
        } else {
            for _ in 0..n {
                self.wake.notify_one();
            }
        }
        out
    }
}

/// The cache and its read threads, joined on drop.
pub struct HostCache {
    cache: Arc<Cache>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl std::ops::Deref for HostCache {
    type Target = Cache;
    fn deref(&self) -> &Cache {
        &self.cache
    }
}

impl Drop for HostCache {
    fn drop(&mut self) {
        self.cache
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .closed = true;
        self.cache.wake.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

impl HostCache {
    /// A cache of `bytes` for matrices of the given lengths, each size class with its share of `lens` (one entry per
    /// matrix in the model). None when it could hold nothing. The files must not change while it lives.
    pub fn new(files: &[&Path], lens: &[usize], bytes: usize) -> io::Result<Option<Self>> {
        Self::with_slots(files, lens, bytes, 0)
    }

    /// Reserve slots for in-flight transfers before dividing spare cache space
    /// by the frequency of each size. A rare size can fill a whole layer.
    pub(crate) fn with_slots(files: &[&Path], lens: &[usize], bytes: usize, minimum: usize) -> io::Result<Option<Self>> {
        let sources = files
            .iter()
            .map(|path| {
                let open = (0..HANDLES).map(|_| Ok((open_direct(path), File::open(path)?))).collect::<io::Result<Vec<_>>>()?;
                Ok(Source { len: open[0].1.metadata()?.len(), open })
            })
            .collect::<io::Result<Vec<_>>>()?;
        let mut classes = BTreeMap::<usize, usize>::new();
        for &l in lens {
            *classes.entry(slot_for(l)).or_default() += 1;
        }
        let working = classes.iter().try_fold(0usize, |n, (&s, &c)| {
            n.checked_add(s.checked_mul(c.min(minimum))?)
        }).ok_or_else(|| io::Error::other("expert working set overflow"))?;
        let spare = bytes.saturating_sub(working);
        let total: f64 = classes.iter().map(|(&s, &c)| s as f64 * c as f64).sum();
        let mut pools = Vec::new();
        for (slot, count) in classes {
            let share = spare as f64 * (slot as f64 * count as f64 / total);
            let count = count.min(minimum.saturating_add((share / slot as f64) as usize));
            if count > 0 {
                pools.push(Pool::new(slot, count)?);
            }
        }
        if pools.is_empty() {
            return Ok(None);
        }
        let lru = pools.iter().map(|p| Lru::new(p.count())).collect();
        let cache = Arc::new(Cache {
            sources,
            pools,
            state: Mutex::new(State {
                map: HashMap::new(),
                lru,
            }),
            queue: Mutex::default(),
            wake: Condvar::new(),
            read: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            direct: AtomicBool::new(true),
        });
        // Dropped on an error, this ends the threads that did start.
        let mut all = Self {
            cache,
            threads: Vec::new(),
        };
        for i in 0..THREADS {
            let cache = all.cache.clone();
            all.threads.push(
                std::thread::Builder::new()
                    .name(format!("passivator-read-{i}"))
                    .spawn(move || cache.run(i))?,
            );
        }
        Ok(Some(all))
    }
}

/// Slot bytes for a matrix of `len` bytes at any offset within its page.
fn slot_for(len: usize) -> usize {
    (len + PAGE - 1).next_multiple_of(PAGE)
}

/// Reads at least `want` bytes to `dst`, which may be longer for the sake of whole pages.
pub(crate) fn read_all(f: &File, dst: &mut [u8], off: u64, want: usize) -> io::Result<()> {
    let mut done = 0;
    while done < want {
        match read_at(f, &mut dst[done..], off + done as u64) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => done += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(unix)]
fn read_at(f: &File, dst: &mut [u8], off: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(f, dst, off)
}
#[cfg(windows)]
fn read_at(f: &File, dst: &mut [u8], off: u64) -> io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(f, dst, off)
}

#[cfg(target_os = "linux")]
fn open_direct(path: &Path) -> Option<File> {
    use std::os::unix::fs::OpenOptionsExt;
    #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
    const O_DIRECT: i32 = 0o200000;
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
    const O_DIRECT: i32 = 0o40000;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_DIRECT)
        .open(path)
        .ok()
}
#[cfg(windows)]
fn open_direct(path: &Path) -> Option<File> {
    use std::os::windows::fs::OpenOptionsExt;
    // FILE_FLAG_NO_BUFFERING. Like Linux, it wants whole pages of the file in whole pages of memory.
    std::fs::OpenOptions::new().read(true).custom_flags(0x2000_0000).open(path).ok()
}
#[cfg(not(any(target_os = "linux", windows)))]
fn open_direct(_: &Path) -> Option<File> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn byte(i: usize) -> u8 {
        (i.wrapping_mul(2654435761) >> 11) as u8
    }

    /// A file of `n` matrices of `len` bytes that starts at an odd offset and ends inside a page.
    fn file(name: &str, len: usize, n: usize) -> (std::path::PathBuf, Vec<Matrix>) {
        let path =
            std::env::temp_dir().join(format!("passivator-host-{}-{name}", std::process::id()));
        std::fs::write(&path, (0..100 + n * len).map(byte).collect::<Vec<_>>()).unwrap();
        (
            path,
            (0..n)
                .map(|i| Matrix {
                    file: 0,
                    offset: (100 + i * len) as u64,
                    len,
                })
                .collect(),
        )
    }
    fn right(h: &Held, m: &Matrix) -> bool {
        h.get()
            .unwrap()
            .iter()
            .enumerate()
            .all(|(i, &b)| b == byte(m.offset as usize + i))
    }

    #[test]
    fn rare_matrix_size_has_room_for_two_live_groups() {
        let (path, m) = file("groups", 8192, 8);
        let mut lengths = vec![16384; 1024];
        lengths.extend([8192; 8]);
        let c = HostCache::with_slots(&[&path], &lengths, 0, 8).unwrap().unwrap();
        assert_eq!(c.capacity(), 8 * (slot_for(8192) + slot_for(16384)));
        let first = c.fetch(&m[..4], &[true; 4]);
        let next = c.fetch(&m[4..], &[true; 4]);
        for (h, matrix) in first.iter().chain(&next).zip(&m) {
            assert!(right(h.as_ref().unwrap(), matrix));
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn copies_are_the_files_bytes_and_the_oldest_go() {
        let (path, m) = file("lru", 700_001, 6);
        let c = HostCache::new(&[&path], &[700_001; 6], 4 * slot_for(700_001))
            .unwrap()
            .unwrap();
        assert_eq!(c.capacity(), 4 * slot_for(700_001));
        for m in &m[..4] {
            assert!(right(c.fetch(&[*m], &[true])[0].as_ref().unwrap(), m));
        }
        // 0 becomes recent, 3 the next to go, then 1.
        assert!(right(c.fetch(&m[..1], &[true])[0].as_ref().unwrap(), &m[0]));
        c.demote(&m[3..4]);
        let held = c.fetch(&m[4..6], &[true, true]);
        assert!(
            held.iter()
                .zip(&m[4..])
                .all(|(h, m)| right(h.as_ref().unwrap(), m))
        );
        assert_eq!((c.traffic().1, c.traffic().2), (1, 6));
        c.fetch(&[m[0], m[2]], &[true; 2]);
        assert_eq!((c.traffic().1, c.traffic().2), (3, 6), "0 and 2 stayed");
        // Nothing gives way while all of it is held.
        let all = c.fetch(&[m[0], m[2], m[4], m[5]], &[true; 4]);
        assert!(all.iter().all(Option::is_some) && c.fetch(&m[1..2], &[true])[0].is_none());
        let outside = Matrix {
            offset: 100 + 5 * 700_001 + 1,
            ..m[0]
        };
        assert!(
            c.fetch(&[outside, Matrix { file: 1, ..m[0] }], &[true; 2])
                .iter()
                .all(Option::is_none)
        );
        drop(c);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn warming_and_demand_share_the_same_slots() {
        let (path, m) = file("ahead", 5000, 4);
        let c = HostCache::new(&[&path], &[5000; 4], 4 * slot_for(5000)).unwrap().unwrap();
        assert!(c.fits_all(m.len()));
        c.warm(m.iter().copied());
        for _ in 0..2 {
            let held = c.fetch(&m, &[true; 4]);
            for (h, matrix) in held.iter().zip(&m) {
                assert!(right(h.as_ref().unwrap(), matrix));
            }
        }
        let (_, hits, misses) = c.traffic();
        assert_eq!(hits + misses, 8);
        assert!(misses <= 4);
        drop(c);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn warming_waits_for_the_drive_but_not_for_hits() {
        let (path, m) = file("warm", 5000, 4);
        let c = HostCache::new(&[&path], &[5000; 4], 3 * slot_for(5000))
            .unwrap()
            .unwrap();
        assert!(!c.fits_all(m.len()));
        c.queue.lock().unwrap().awaited += 1;
        c.warm(m.iter().copied());
        std::thread::sleep(Duration::from_millis(250));
        assert_eq!(c.traffic().0, 0);
        c.queue.lock().unwrap().awaited -= 1;
        let (t, mut hits) = (Instant::now(), 0);
        while c.state.lock().unwrap().map.len() < 3 {
            assert!(t.elapsed() < Duration::from_secs(20));
            // A reply that finds its expert in RAM all the time.
            if c.state.lock().unwrap().map.contains_key(&m[0]) {
                hits += 1;
                assert!(right(c.fetch(&m[..1], &[true])[0].as_ref().unwrap(), &m[0]));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            c.fetch(&m[..3], &[true; 3])
                .iter()
                .zip(&m)
                .all(|(h, m)| right(h.as_ref().unwrap(), m))
        );
        assert_eq!((c.traffic().1, c.traffic().2), (3 + hits, 0));
        drop(c);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_failed_read_is_no_copy_and_is_tried_again() {
        let (path, m) = file("short", 9000, 2);
        let c = HostCache::new(&[&path], &[9000; 2], 1 << 20)
            .unwrap()
            .unwrap();
        let whole = std::fs::read(&path).unwrap();
        std::fs::write(&path, &whole[..4096]).unwrap();
        assert!(
            c.fetch(&m[..1], &[true])[0]
                .as_ref()
                .unwrap()
                .get()
                .is_none()
        );
        std::fs::write(&path, &whole).unwrap();
        assert!(right(c.fetch(&m[..1], &[true])[0].as_ref().unwrap(), &m[0]));
        drop(c);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn lru_reuses_the_oldest_slot_nobody_holds() {
        let mut l = Lru::new(3);
        for _ in 0..3 {
            let s = l.take(|_| false).unwrap();
            l.push_front(s);
        }
        // Order (recent first): 2 1 0.
        l.touch(0);
        // 0 2 1: the oldest is 1, unless held or still filling.
        assert_eq!(l.take(|s| s == 1), Some(2));
        assert_eq!(l.take(|_| false), Some(1));
        assert_eq!(l.take(|_| true), None);
    }
}
