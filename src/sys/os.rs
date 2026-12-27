//! Memory from the operating system and hints about it, over the C library that `std` already links.
use std::{fs::File, io, ops::Deref};

/// What will happen to some pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hint {
    Random,
    WillNeed,
    Cold,
    Huge,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod imp {
    use super::Hint;
    use std::{ffi::c_void, fs::File, io, os::fd::AsRawFd, sync::OnceLock};

    unsafe extern "C" {
        fn mmap(
            at: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            off: i64,
        ) -> *mut c_void;
        fn munmap(at: *mut c_void, len: usize) -> i32;
        fn madvise(at: *mut c_void, len: usize, what: i32) -> i32;
        fn mincore(at: *mut c_void, len: usize, out: *mut u8) -> i32;
        fn getpagesize() -> i32;
    }

    pub fn page_size() -> usize {
        static SIZE: OnceLock<usize> = OnceLock::new();
        // SAFETY: no arguments and no effects.
        *SIZE.get_or_init(|| unsafe { getpagesize() } as usize)
    }

    /// Memory of its own, or `file` for reading.
    pub fn map(len: usize, file: Option<&File>) -> io::Result<*mut u8> {
        const READ: i32 = 1;
        const WRITE: i32 = 2;
        const SHARED: i32 = 1;
        const PRIVATE: i32 = 2;
        #[cfg(not(any(target_arch = "mips64", target_arch = "mips64r6")))]
        const ANONYMOUS: i32 = 0x20;
        #[cfg(any(target_arch = "mips64", target_arch = "mips64r6"))]
        const ANONYMOUS: i32 = 0x800;
        let (prot, flags, fd) = match file {
            Some(f) => (READ, SHARED, f.as_raw_fd()),
            None => (READ | WRITE, PRIVATE | ANONYMOUS, -1),
        };
        // SAFETY: the kernel picks an unused address.
        let at = unsafe { mmap(std::ptr::null_mut(), len, prot, flags, fd, 0) };
        if at as isize == -1 {
            Err(io::Error::last_os_error())
        } else {
            Ok(at.cast())
        }
    }

    /// # Safety
    /// `map` returned `at` for `len` bytes, and nothing uses them any more.
    pub unsafe fn unmap(at: *mut u8, len: usize) {
        // SAFETY: as the caller promises.
        unsafe { munmap(at.cast(), len) };
    }

    pub fn hint(at: usize, len: usize, what: Hint) -> bool {
        // None of these changes what a private or file page holds.
        let what = match what {
            Hint::Random => 1,
            Hint::WillNeed => 3,
            Hint::Huge => 14,
            Hint::Cold => 20,
        };
        // SAFETY: the kernel checks the range and only takes advice.
        unsafe { madvise(at as *mut c_void, len, what) == 0 }
    }

    pub fn resident(at: usize, len: usize, out: &mut [u8]) -> bool {
        assert!(len.div_ceil(page_size()) <= out.len());
        // SAFETY: the kernel checks the range and writes a byte a page, for which there is room.
        unsafe { mincore(at as *mut c_void, len, out.as_mut_ptr()) == 0 }
    }
}

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
mod imp {
    use super::Hint;
    use std::{
        alloc::{Layout, alloc_zeroed, dealloc},
        fs::File,
        io::{self, Read, Seek},
    };

    pub fn page_size() -> usize {
        4096
    }
    fn layout(len: usize) -> io::Result<Layout> {
        Layout::from_size_align(len, 4096).map_err(|_| io::ErrorKind::OutOfMemory.into())
    }
    /// Without a mapping call the file is read into memory.
    pub fn map(len: usize, file: Option<&File>) -> io::Result<*mut u8> {
        // SAFETY: the callers never ask for zero bytes.
        let at = unsafe { alloc_zeroed(layout(len)?) };
        if at.is_null() {
            return Err(io::ErrorKind::OutOfMemory.into());
        }
        if let Some(mut f) = file {
            // SAFETY: just allocated, zeroed and not shared yet.
            let to = unsafe { std::slice::from_raw_parts_mut(at, len) };
            if let Err(e) = f.rewind().and_then(|_| f.read_exact(to)) {
                // SAFETY: from `map`, and unused.
                unsafe { unmap(at, len) };
                return Err(e);
            }
        }
        Ok(at)
    }
    /// # Safety
    /// As on Linux.
    pub unsafe fn unmap(at: *mut u8, len: usize) {
        // SAFETY: allocated with this layout.
        if let Ok(l) = layout(len) {
            unsafe { dealloc(at, l) };
        }
    }
    pub fn hint(_: usize, _: usize, _: Hint) -> bool {
        false
    }
    pub fn resident(_: usize, _: usize, _: &mut [u8]) -> bool {
        false
    }
}

pub use imp::page_size;

/// Advice for the pages of `data`: every one it touches for `WillNeed`, else only those entirely inside.
/// False when there is nothing to advise or the system does not take it.
pub fn hint(data: &[u8], what: Hint) -> bool {
    let (a, page) = (data.as_ptr() as usize, page_size());
    let (start, end) = if what == Hint::WillNeed {
        (a / page * page, a + data.len())
    } else {
        (a.next_multiple_of(page), (a + data.len()) / page * page)
    };
    end > start && imp::hint(start, end - start, what)
}

/// Calls `f(first, flags)` for the pages of `data` in order: the byte in `data` that a run of pages starts at, and
/// whether each page is in memory. False when the system does not say.
pub fn resident(data: &[u8], mut f: impl FnMut(usize, &[bool])) -> bool {
    let (a, page) = (data.as_ptr() as usize, page_size());
    let (mut at, end) = (a / page * page, a + data.len());
    let mut raw = [0u8; 1024];
    while at < end && !data.is_empty() {
        let len = (end - at).min(page * raw.len());
        if !imp::resident(at, len, &mut raw) {
            return false;
        }
        let n = len.div_ceil(page);
        let flags: [bool; 1024] = std::array::from_fn(|i| i < n && raw[i] & 1 == 1);
        f(at.saturating_sub(a), &flags[..n]);
        at += len;
    }
    true
}

/// Zeroed memory, from which pages are taken when they are first touched. Aligned to a page.
pub struct Anon {
    at: *mut u8,
    len: usize,
}

// SAFETY: it owns the bytes, and only the methods below reach them.
unsafe impl Send for Anon {}
unsafe impl Sync for Anon {}

impl Anon {
    pub fn new(len: usize) -> io::Result<Self> {
        if len == 0 {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        Ok(Self {
            at: imp::map(len, None)?,
            len,
        })
    }
    pub fn as_ptr(&self) -> *mut u8 {
        self.at
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    /// Asks for large pages.
    pub fn huge(&self) -> bool {
        imp::hint(self.at as usize, self.len, Hint::Huge)
    }
}
impl Drop for Anon {
    // SAFETY: from `imp::map`, and dropped once.
    fn drop(&mut self) {
        unsafe { imp::unmap(self.at, self.len) }
    }
}

/// A file mapped for reading.
pub struct Map(Option<Anon>);

impl Map {
    /// # Safety
    /// Nobody changes or truncates the file while this lives.
    pub unsafe fn open(file: &File) -> io::Result<Self> {
        let len =
            usize::try_from(file.metadata()?.len()).map_err(|_| io::ErrorKind::OutOfMemory)?;
        Ok(Self(if len == 0 {
            None
        } else {
            Some(Anon {
                at: imp::map(len, Some(file))?,
                len,
            })
        }))
    }
}
impl Deref for Map {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: mapped for as long as `self`, and unchanged as `open` demands.
        self.0
            .as_ref()
            .map_or(&[], |m| unsafe { std::slice::from_raw_parts(m.at, m.len) })
    }
}
impl AsRef<[u8]> for Map {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_files_and_sees_their_pages() {
        let path = std::env::temp_dir().join(format!("passivator-map-{}", std::process::id()));
        let want: Vec<u8> = (0..3 * page_size() + 17).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &want).unwrap();
        // SAFETY: only this test knows the file.
        let map = unsafe { Map::open(&File::open(&path).unwrap()) }.unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(map[..] == want[..]);
        #[cfg(target_os = "linux")]
        {
            // Every page was just read, also those of a part that starts inside a page.
            let mut pages = 0;
            assert!(resident(&map[5..], |_, f| {
                assert!(f.iter().all(|&x| x));
                pages += f.len();
            }));
            assert_eq!(pages, 4);
            assert!(hint(&map, Hint::WillNeed) && hint(&map, Hint::Random));
            assert!(!hint(&map[1..100], Hint::Cold), "no whole page inside");
        }
    }

    #[test]
    fn own_memory_is_zeroed_and_aligned() {
        let m = Anon::new(10_000).unwrap();
        assert!((m.as_ptr() as usize).is_multiple_of(4096));
        // SAFETY: inside the allocation, which nothing else uses.
        assert!((0..m.len()).all(|i| unsafe { *m.as_ptr().add(i) } == 0));
        assert!(Anon::new(0).is_err());
    }
}
