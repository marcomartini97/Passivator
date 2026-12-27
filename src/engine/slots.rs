//! Several sequences on the same weights: how many fit next to the first one.
use super::Model;

/// A sequence that can have others next to it on the same weights.
pub trait Forks: Model + Sized {
    /// Another, empty sequence. For a model that is `Clone`: [`copy`].
    fn fork(&self) -> Self;
    /// Before the first fork: turns off what only a lone sequence can do, and allocates what all of them share.
    fn before_forks(&mut self, _n: usize) {}
    /// The VRAM that each sequence keeps on this card. What gives way when VRAM is short does not count.
    fn vram_on(&self, _card: usize) -> usize {
        0
    }
}

/// A fork of a model whose fields are all either shared (`Arc`) or its own.
pub fn copy<T: Model + Clone>(m: &T) -> T {
    let mut s = m.clone();
    s.reset();
    s
}

/// VRAM that stays free for the caches that come and go.
const ROOM: usize = 256 << 20;

/// Sequences of `each` bytes that fit in `free`, after `ROOM`.
fn fit(free: usize, each: usize) -> usize {
    free.saturating_sub(ROOM)
        .checked_div(each)
        .unwrap_or(usize::MAX)
}

/// Up to `n` forks of `m`, as many as fit next to it. `cards` says, once `before_forks` has run, what is free on each
/// card and what experts take there, half of which they may have.
pub fn forks<T: Forks>(m: &mut T, n: usize, cards: impl FnOnce() -> Vec<(usize, usize)>) -> Vec<T> {
    if n == 0 {
        return vec![];
    }
    m.before_forks(n);
    let fits = cards()
        .into_iter()
        .enumerate()
        .map(|(i, (free, experts))| fit(free.saturating_add(experts / 2), m.vram_on(i)))
        .min();
    // The first sequence has its state only once it reads, so it counts as well.
    (1..(n + 1).min(fits.unwrap_or(usize::MAX)))
        .map(|_| m.fork())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone)]
    struct Tiny(Vec<u32>);
    impl Model for Tiny {
        fn toks(&self) -> &[u32] {
            &self.0
        }
        fn ctx(&self) -> usize {
            8
        }
        fn reset(&mut self) {
            self.0.clear();
        }
        fn rewind(&mut self, n: usize) -> std::io::Result<()> {
            self.0.truncate(n);
            Ok(())
        }
        fn read(&mut self, _: &[u32]) -> std::io::Result<Vec<f32>> {
            unreachable!()
        }
        fn step(&mut self, _: u32) -> std::io::Result<Vec<f32>> {
            unreachable!()
        }
    }
    impl Forks for Tiny {
        fn fork(&self) -> Self {
            copy(self)
        }
        fn vram_on(&self, card: usize) -> usize {
            [100, 0][card]
        }
    }

    #[test]
    fn sequences_fit_after_the_room_for_caches() {
        assert_eq!(fit(ROOM + 600, 100), 6);
        assert_eq!(fit(ROOM - 1, 100), 0);
        assert_eq!(fit(ROOM - 1, 0), usize::MAX); // a card without state limits nothing
        let mut m = Tiny(vec![1, 2]);
        assert_eq!(
            forks(&mut m, 7, || vec![(ROOM + 100, 600), (0, 0)]).len(),
            3
        );
        assert_eq!(forks(&mut m, 7, Vec::new).len(), 7);
        assert!(
            forks(&mut m, 2, Vec::new)
                .iter()
                .all(|f| f.toks().is_empty())
        );
        assert!(forks(&mut m, 2, || vec![(0, 0)]).is_empty());
    }
}
