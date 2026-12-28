//! Which parts of one block of memory are in use. The driver's pools cannot join what is free in different pieces of theirs, and
//! where little memory is left for a pass, that can be more than the pass needs.

/// Parts start at multiples of this.
const STEP: u64 = 256;
/// Buffers up to this size only come here when there is no other memory. Some of them stay long, and one is enough to keep the
/// whole block from being given back. Those that do come lie at the end, where they do not split the room for large ones.
pub(crate) const LITTLE: u64 = 1 << 20;

// Only addresses of CUDA start somewhere, and are looked up.
#[cfg_attr(not(backend = "cuda"), allow(dead_code))]
pub(crate) struct Arena {
    start: u64,
    size: u64,
    /// Start and size of each free part, in order. No two of them touch.
    free: Vec<(u64, u64)>,
}
#[cfg_attr(not(backend = "cuda"), allow(dead_code))]
impl Arena {
    pub(crate) fn new(start: u64, size: u64) -> Self {
        Self { start, size, free: vec![(start, size)] }
    }
    pub(crate) fn start(&self) -> u64 {
        self.start
    }
    #[cfg(backend = "vulkan")]
    pub(crate) fn size(&self) -> u64 {
        self.size
    }
    pub(crate) fn has(&self, at: u64) -> bool {
        (self.start..self.start + self.size).contains(&at)
    }
    /// Whether nothing is in use.
    pub(crate) fn idle(&self) -> bool {
        self.left() == self.size
    }
    pub(crate) fn left(&self) -> u64 {
        self.free.iter().map(|f| f.1).sum()
    }
    /// A part of `size` bytes, from the smallest free one that has room.
    pub(crate) fn take(&mut self, size: usize) -> Option<u64> {
        let size = (size as u64).checked_next_multiple_of(STEP)?;
        let fits = self.free.iter().enumerate().filter(|(_, f)| f.1 >= size);
        if size <= LITTLE {
            let i = fits.last()?.0;
            let f = &mut self.free[i];
            f.1 -= size;
            let at = f.0 + f.1;
            if f.1 == 0 { self.free.remove(i); }
            return Some(at);
        }
        let i = fits.min_by_key(|(_, f)| f.1)?.0;
        let f = &mut self.free[i];
        let at = f.0;
        *f = (at + size, f.1 - size);
        if f.1 == 0 { self.free.remove(i); }
        Some(at)
    }
    /// Gives back what `take` returned for `size` bytes.
    pub(crate) fn give(&mut self, at: u64, size: usize) {
        let size = (size as u64).next_multiple_of(STEP);
        let i = self.free.partition_point(|f| f.0 < at);
        self.free.insert(i, (at, size));
        if self.free.get(i + 1).is_some_and(|f| f.0 == at + size) {
            self.free[i].1 += self.free.remove(i + 1).1;
        }
        if i > 0 && self.free[i - 1].0 + self.free[i - 1].1 == at {
            self.free[i - 1].1 += self.free.remove(i).1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_never_overlap_and_join_again() {
        let (start, size) = (1 << 30, 64 << 20);
        let mut a = Arena::new(start, size);
        let (mut seed, mut held) = (5u64, Vec::<(u64, usize)>::new());
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize
        };
        for _ in 0..20000 {
            if next() % 2 == 0 && !held.is_empty() {
                let (at, n) = held.swap_remove(next() % held.len());
                a.give(at, n);
            } else {
                let n = 1 + next() % if next() % 3 == 0 { 9 << 20 } else { 40000 };
                if let Some(at) = a.take(n) {
                    assert!(at % STEP == 0 && at >= start && at + n as u64 <= start + size);
                    assert!(held.iter().all(|&(b, m)| at + n as u64 <= b || b + m as u64 <= at));
                    held.push((at, n));
                }
            }
            let used: u64 = held.iter().map(|h| (h.1 as u64).next_multiple_of(STEP)).sum();
            assert_eq!(a.left(), size - used);
        }
        held.drain(..).for_each(|(at, n)| a.give(at, n));
        assert!(a.idle() && a.take(size as usize) == Some(start) && a.take(1).is_none());
    }
}
