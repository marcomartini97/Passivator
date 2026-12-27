//! Hints for read-only file-backed expert slices (`sys::os::Map`). They never alter model
//! bytes. An unavailable hint simply leaves the normal fault path in place.
use crate::sys::os::{self, Hint};

/// Pages whose missing part is asked for in one go.
const RUN: usize = 512 << 10;

/// Asks for the pages of a matrix that are not in memory. How many bytes those are, or None when the system does not
/// say and all of it was asked for.
///
/// A matrix can be partly resident, especially after reclaim. Sampling only its first page leaves long gaps that
/// fault in the dot products.
pub fn prefetch(data: &[u8]) -> Option<usize> {
    let (page, mut missing) = (os::page_size(), 0);
    let into = data.as_ptr() as usize % page;
    let known = os::resident(data, |first, flags| {
        // `first` is a page's first byte in `data`, and 0 for the page that `data` starts inside.
        let start = if first == 0 { 0 } else { first + into };
        for (i, run) in flags.chunks((RUN / page).max(1)).enumerate() {
            let Some(a) = run.iter().position(|r| !r) else {
                continue;
            };
            let b = run.iter().rposition(|r| !r).unwrap() + 1;
            missing += page * run.iter().filter(|r| !**r).count();
            let at = start + i * (RUN / page).max(1) * page;
            let part = |p: usize| (at + p * page).saturating_sub(into).min(data.len());
            os::hint(&data[part(a)..part(b)], Hint::WillNeed);
        }
    });
    if known {
        return Some(missing);
    }
    os::hint(data, Hint::WillNeed);
    None
}

/// The pages of `data` are the first to go when memory is short.
pub fn cool(data: &[u8]) {
    os::hint(data, Hint::Cold);
}

/// No read-ahead for `data`.
pub fn random_access(data: &[u8]) {
    os::hint(data, Hint::Random);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hints_leave_the_bytes_alone() {
        let path = std::env::temp_dir().join(format!("passivator-pages-{}", std::process::id()));
        let want: Vec<u8> = (0..(3 << 20) + 5).map(|i: u32| (i % 253) as u8).collect();
        std::fs::write(&path, &want).unwrap();
        // SAFETY: only this test knows the file.
        let map = unsafe { os::Map::open(&std::fs::File::open(&path).unwrap()) }.unwrap();
        std::fs::remove_file(&path).unwrap();
        for part in [0..map.len(), 1..2, 4095..4097, 5000..(2 << 20) + 77, 9..9] {
            random_access(&map[part.clone()]);
            cool(&map[part.clone()]);
            prefetch(&map[part.clone()]);
            assert!(map[part.clone()] == want[part.clone()]);
            #[cfg(target_os = "linux")]
            assert_eq!(prefetch(&map[part]), Some(0), "just read");
        }
    }
}
