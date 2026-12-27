//! Bytes of a model file that keep the file in memory, for what outlives a borrow of it: caches, worker threads and
//! draft models.
use std::{ops::Range, sync::Arc};

pub trait Memory: AsRef<[u8]> + Send + Sync {}
impl<T: AsRef<[u8]> + Send + Sync> Memory for T {}

#[derive(Clone)]
pub struct Shared {
    memory: Arc<dyn Memory>,
    at: Range<usize>,
}

impl Shared {
    /// `part` as a share of `memory`. None when it lies elsewhere.
    pub fn of(memory: Arc<dyn Memory>, part: &[u8]) -> Option<Self> {
        let start = (part.as_ptr() as usize).checked_sub((*memory).as_ref().as_ptr() as usize)?;
        let at = start..start.checked_add(part.len())?;
        (at.end <= (*memory).as_ref().len()).then_some(Self { memory, at })
    }
    pub fn whole(memory: Arc<dyn Memory>) -> Self {
        let at = 0..(*memory).as_ref().len();
        Self { memory, at }
    }
    pub fn part(&self, at: Range<usize>) -> Self {
        assert!(at.start <= at.end && at.end <= self.at.len());
        Self {
            memory: Arc::clone(&self.memory),
            at: self.at.start + at.start..self.at.start + at.end,
        }
    }
    pub fn holds(&self, part: &[u8]) -> bool {
        let r = self.as_ptr_range();
        r.start <= part.as_ptr() && part.as_ptr_range().end <= r.end
    }
}

impl std::ops::Deref for Shared {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &(*self.memory).as_ref()[self.at.clone()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_share_outlives_its_file_and_knows_its_own_bytes() {
        let file: Arc<dyn Memory> = Arc::new((0..100u8).collect::<Vec<_>>());
        let s = Shared::of(file.clone(), &(*file).as_ref()[10..20]).unwrap();
        assert!(Shared::of(file.clone(), &[0u8; 4]).is_none());
        drop(file);
        assert_eq!(
            (s[0], s.len(), s.part(3..5)[..].to_vec()),
            (10, 10, vec![13, 14])
        );
        assert!(s.holds(&s[2..4]) && !s.part(0..3).holds(&s[2..4]));
    }
}
