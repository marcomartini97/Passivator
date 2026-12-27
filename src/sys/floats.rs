//! One output that many threads fill, each its own rows.
#![allow(clippy::chunks_exact_to_as_chunks)]
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Floats every thread may write. Which thread writes what is up to the caller: a mistake there gives a wrong number,
/// not a data race. Values another thread wrote are there once the caller has synchronized with it.
#[derive(Clone, Copy)]
pub struct Floats<'a>(&'a [AtomicU32]);

impl<'a> Floats<'a> {
    pub fn new(v: &'a mut [f32]) -> Self {
        // SAFETY: the same size and alignment, any bits are valid in both, and the borrow is exclusive for 'a.
        Floats(unsafe { &*(std::ptr::from_mut(v) as *const [AtomicU32]) })
    }
    #[inline(always)]
    pub fn set(&self, i: usize, v: f32) {
        self.0[i].store(v.to_bits(), Relaxed);
    }
    #[inline(always)]
    pub fn get(&self, i: usize) -> f32 {
        f32::from_bits(self.0[i].load(Relaxed))
    }
    /// Writes `v` from `at` on.
    #[inline(always)]
    pub fn put(&self, at: usize, v: &[f32]) {
        for (o, v) in self.0[at..][..v.len()].iter().zip(v) {
            o.store(v.to_bits(), Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threads_fill_their_rows() {
        let mut v = vec![0f32; 4000];
        let f = Floats::new(&mut v);
        std::thread::scope(|s| {
            for t in 0..4 {
                s.spawn(move || {
                    for i in (t..1000).step_by(4) {
                        f.put(4 * i, &[i as f32, t as f32, -1.0]);
                        f.set(4 * i + 3, f.get(4 * i));
                    }
                });
            }
        });
        assert!(
            v.chunks_exact(4)
                .enumerate()
                .all(|(i, r)| r == [i as f32, (i % 4) as f32, -1.0, i as f32])
        );
    }
}
