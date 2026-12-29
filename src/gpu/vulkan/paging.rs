//! What Windows has moved out of the memory of a card. Its usual drivers never refuse memory, and their budget may promise more
//! than fits. Then parts of buffers lie in RAM, and kernels that read them are up to a hundred times slower.
use std::{
    ffi::c_void,
    ptr::{null, null_mut},
    sync::{Arc, Weak, atomic::{AtomicU64, Ordering::Relaxed}},
    time::Duration,
};

type Handle = *mut c_void;

/// PDH_FMT_COUNTERVALUE_ITEM_W with a number of 64 bits.
#[repr(C)]
#[derive(Clone, Copy)]
struct Item {
    name: *const u16,
    status: u32,
    value: i64,
}

#[link(name = "pdh", kind = "raw-dylib")]
unsafe extern "system" {
    fn PdhOpenQueryW(source: *const u16, user: usize, query: *mut Handle) -> u32;
    fn PdhAddEnglishCounterW(query: Handle, path: *const u16, user: usize, counter: *mut Handle) -> u32;
    fn PdhCollectQueryData(query: Handle) -> u32;
    fn PdhGetFormattedCounterArrayW(counter: Handle, format: u32, bytes: *mut u32, count: *mut u32, items: *mut Item) -> u32;
    fn PdhCloseQuery(query: Handle) -> u32;
}

const EVERY: Duration = Duration::from_millis(500);

/// Bytes of host memory that the card uses for this program, and how often they were read.
#[derive(Default)]
pub(super) struct Watch {
    shared: AtomicU64,
    readings: AtomicU64,
}
impl Watch {
    /// Reads them twice a second on a thread of its own, which ends with the last use of the result. `luid` names the card.
    pub fn new(luid: [u32; 2]) -> Arc<Self> {
        let watch = Arc::new(Self::default());
        let weak = Arc::downgrade(&watch);
        // Without the thread there are no readings.
        let _ = std::thread::Builder::new().name("GPU memory".into()).spawn(move || follow(&weak, luid));
        watch
    }
    /// The last reading and its number, which starts at one.
    pub fn read(&self) -> Option<(u64, u64)> {
        let n = self.readings.load(Relaxed);
        (n > 0).then(|| (n, self.shared.load(Relaxed)))
    }
}

/// Left free of the budget: with less, Windows 11 moved parts of buffers out, with other programs on the card and without.
pub(super) const RESERVE: u64 = 640 << 20;
/// Drivers have some shared memory of their own.
const USUAL: u64 = 64 << 20;
const STEP: u64 = 256 << 20;
/// Readings before a new limit has shown its effect, and before the first try to raise it.
const SETTLE: u64 = 6;
const CALM: u64 = 60;

/// The most bytes that stay in the memory of the card, as far as readings tell.
#[derive(Clone, Copy)]
pub(super) struct Fit {
    limit: Option<u64>,
    last: u64,
    /// Bytes out at the last reading.
    before: u64,
    /// The reading after which the limit may change, and how long to wait for the next raise.
    until: u64,
    patience: u64,
}
impl Default for Fit {
    fn default() -> Self {
        Self { limit: None, last: 0, before: 0, until: 0, patience: CALM }
    }
}
impl Fit {
    pub fn limit(&self) -> Option<u64> {
        self.limit
    }
    /// Takes reading `n`: `shared` bytes in RAM, of which `host` belong there, while the program has `local` bytes on the card.
    /// Whether it is a new one.
    pub fn learn(&mut self, (n, shared): (u64, u64), host: u64, local: u64) -> bool {
        if n == self.last {
            return false;
        }
        self.last = n;
        let out = shared.saturating_sub(host.saturating_add(USUAL));
        // Two in a row, as host memory comes and goes between them.
        let sure = out.min(std::mem::replace(&mut self.before, out));
        // Nor may it change before the program has given the memory back.
        let over = self.limit.is_some_and(|l| local > l);
        if over {
            self.until = n + SETTLE;
        }
        if n < self.until {
            return true;
        }
        if sure > 0 {
            // A raise did not last. The next one waits longer.
            if self.limit.is_some() {
                self.patience = (2 * self.patience).min(32 * CALM);
            }
            self.limit = Some(local.min(self.limit.unwrap_or(u64::MAX)).saturating_sub(sure + USUAL));
            self.until = n + SETTLE;
        } else if let Some(limit) = &mut self.limit && n >= self.until + self.patience {
            *limit = limit.saturating_add(STEP);
            self.until = n;
        }
        true
    }
}

struct Query(Handle);

impl Drop for Query {
    fn drop(&mut self) {
        // SAFETY: an open query, which also owns its counter.
        unsafe { PdhCloseQuery(self.0) };
    }
}

fn follow(watch: &Weak<Watch>, [low, high]: [u32; 2]) {
    let path = format!("\\GPU Process Memory(pid_{}_luid_0x{high:08X}_0x{low:08X}*)\\Shared Usage\0", std::process::id());
    let path: Vec<u16> = path.encode_utf16().collect();
    let (mut query, mut counter) = (null_mut(), null_mut());
    // SAFETY: the path ends with a zero, and both results live through the calls. `Query` closes what was opened.
    let _open = unsafe {
        if PdhOpenQueryW(null(), 0, &mut query) != 0 {
            return;
        }
        let open = Query(query);
        if PdhAddEnglishCounterW(query, path.as_ptr(), 0, &mut counter) != 0 {
            return;
        }
        open
    };
    // Items, and after them their names.
    let mut items = vec![Item { name: null(), status: 0, value: 0 }; 64];
    loop {
        std::thread::sleep(EVERY);
        let Some(watch) = watch.upgrade() else { return };
        let (mut bytes, mut count) = ((items.len() * size_of::<Item>()) as u32, 0);
        // SAFETY: the query and its counter are open, and `bytes` is the size of `items`. PDH_FMT_LARGE.
        let good = unsafe {
            PdhCollectQueryData(query) == 0
                && PdhGetFormattedCounterArrayW(counter, 0x400, &mut bytes, &mut count, items.as_mut_ptr()) == 0
        };
        if good {
            let all = items.iter().take(count as usize).filter(|i| i.status <= 1).map(|i| i.value.max(0).cast_unsigned());
            watch.shared.store(all.sum(), Relaxed);
            watch.readings.fetch_add(1, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_follow_what_windows_moves_out() {
        const MB: u64 = 1 << 20;
        let mut fit = Fit::default();
        // Usual readings, and one that was late to see host memory go.
        for (n, shared) in [(1, 80), (2, 240), (3, 80)] {
            fit.learn((n, shared * MB), 40 * MB, 6000 * MB);
            assert!(fit.limit().is_none(), "reading {n}");
        }
        fit.learn((4, 504 * MB), 40 * MB, 6000 * MB);
        // The same reading again says nothing new.
        fit.learn((4, 504 * MB), 40 * MB, 6000 * MB);
        assert!(fit.limit().is_none());
        fit.learn((5, 504 * MB), 40 * MB, 6000 * MB);
        assert_eq!(fit.limit(), Some(5536 * MB));
        // Nothing more until the program has less, however long a pass takes. Then it takes time until everything is back.
        for n in 6..40 {
            fit.learn((n, 504 * MB), 40 * MB, 6000 * MB);
        }
        fit.learn((40, 504 * MB), 40 * MB, 5536 * MB);
        assert_eq!(fit.limit(), Some(5536 * MB));
        // Later there is room again, and if not, the next try waits longer.
        let raise = |fit: &mut Fit, from: u64| (from..).find(|&n| {
            let old = fit.limit();
            fit.learn((n, 50 * MB), 40 * MB, old.unwrap());
            fit.limit() > old
        }).unwrap();
        let first = raise(&mut fit, 41);
        assert_eq!(first, 39 + SETTLE + CALM);
        for n in [first + 1, first + 2] {
            fit.learn((n, 300 * MB), 40 * MB, 5792 * MB);
        }
        assert_eq!(fit.limit(), Some(5532 * MB));
        assert_eq!(raise(&mut fit, first + 3), first + 2 + SETTLE + 2 * CALM);
    }

    #[test]
    fn the_counters_of_windows_can_be_read() {
        // No card has this name, so the sum is zero if there is one at all. The thread must end with the watch.
        let watch = Watch::new([u32::MAX; 2]);
        std::thread::sleep(3 * EVERY);
        assert!(watch.read().is_none_or(|(_, bytes)| bytes == 0));
        let weak = Arc::downgrade(&watch);
        drop(watch);
        std::thread::sleep(3 * EVERY);
        assert_eq!(weak.strong_count(), 0);
    }
}
