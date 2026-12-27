//! A smaller model with the same vocabulary, which guesses how the text of a larger one goes on.
use super::{
    Model,
    compute::{Compute, Decoder},
    text::{LIKELY, Text, likeliest},
};
use std::io::{ErrorKind, Result};

pub trait Helper {
    /// What it expects after `text` and then `last`: up to `most` tokens, fewer when it is not sure. It keeps its own state of
    /// the text and reads only what is new, or all of it if this is another text.
    fn continuation(&mut self, text: &[u32], last: u32, most: usize) -> Result<Vec<u32>>;
}

impl<C: Compute, M: Decoder<C>> Helper for Text<C, M> {
    fn continuation(&mut self, text: &[u32], last: u32, most: usize) -> Result<Vec<u32>> {
        let all = [text, &[last]].concat();
        let vocab = self.model().vocab();
        let most = most.min(self.ctx().saturating_sub(all.len()));
        if most == 0 || all.iter().any(|&id| id as usize >= vocab) {
            return Ok(vec![]);
        }
        let out = self.expect(&all, most, LIKELY);
        if out.is_err() {
            self.reset();
        }
        match out {
            // The larger model needs the memory more.
            Err(e) if e.kind() == ErrorKind::OutOfMemory => Ok(vec![]),
            out => out,
        }
    }
}
impl<C: Compute, M: Decoder<C>> Text<C, M> {
    /// How `all` goes on, for as long as each token is at least so `likely`.
    fn expect(&mut self, all: &[u32], most: usize, likely: f32) -> Result<Vec<u32>> {
        self.rewind(self.shared(all, &[]))?;
        let mut scores = self.read(&all[self.toks().len()..])?;
        let mut out = vec![];
        loop {
            let (best, p) = likeliest(&scores);
            if p < likely {
                break;
            }
            out.push(best as u32);
            if out.len() == most || self.model().is_stop(best as u32) {
                break;
            }
            scores = self.try_out(best as u32)?;
        }
        // Only the tokens before the guesses are sure to stay.
        self.tried(all.len())?;
        Ok(out)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::engine::ngram::step_best;
    use std::{cell::RefCell, rc::Rc};

    /// Random models are never sure.
    struct Bold<C: Compute, M: Decoder<C>>(Text<C, M>);
    impl<C: Compute, M: Decoder<C>> Helper for Bold<C, M> {
        fn continuation(&mut self, text: &[u32], last: u32, most: usize) -> Result<Vec<u32>> {
            self.0.expect(&[text, &[last]].concat(), most, 0.0)
        }
    }
    struct Wrong;
    impl Helper for Wrong {
        fn continuation(&mut self, text: &[u32], _: u32, most: usize) -> Result<Vec<u32>> {
            Ok((text.len() as u32..).map(|i| i % 20).take(most).collect())
        }
    }
    fn reply<C: Compute, M: Decoder<C>>(t: &mut Text<C, M>, ids: &[u32], n: usize) -> (Vec<u32>, usize) {
        let scores = t.read(ids).unwrap();
        let (mut out, mut passes) = (vec![likeliest(&scores).0 as u32], 0);
        while out.len() < n {
            out.extend(step_best(t, *out.last().unwrap(), |_| false).unwrap().0);
            passes += 1;
        }
        out.truncate(n);
        (out, passes)
    }
    /// `text` makes an empty text of a model. As its own helper it is nearly always right, and `Wrong` is not. Neither changes the
    /// reply.
    pub(crate) fn helps<C: Compute + 'static, M: Decoder<C> + 'static>(text: &dyn Fn() -> Text<C, M>, ids: &[u32], n: usize) {
        let want = reply(&mut text(), ids, n);
        assert_eq!(want.1, n - 1);
        let same: Rc<RefCell<dyn Helper>> = Rc::new(RefCell::new(Bold(text())));
        assert_eq!(same.borrow_mut().continuation(ids, want.0[0], 5).unwrap(), want.0[1..6]);
        for (helper, good) in [(same, true), (Rc::new(RefCell::new(Wrong)), false)] {
            let mut t = text().helped(helper.clone(), 3);
            let (got, passes) = reply(&mut t, ids, n);
            assert_eq!(got, want.0);
            if good {
                assert!(passes < n - 3, "{passes}");
            }
            // It has to notice that this is another text.
            let other = [&ids[..ids.len() / 2], &[1, 2, 3]].concat();
            let want = reply(&mut text(), &other, n);
            assert_eq!(reply(&mut text().helped(helper, 3), &other, n).0, want.0);
        }
        // What it says itself does not depend on what it said before.
        let mut one = text();
        let first = one.continuation(ids, 5, 4).unwrap();
        one.continuation(&[ids, &[5]].concat(), 9, 4).unwrap();
        one.continuation(&[1, 2, 3, 4], 9, 4).unwrap();
        assert_eq!(one.continuation(ids, 5, 4).unwrap(), first);
        assert_eq!(one.toks().len(), ids.len() + 1);
        assert!(one.continuation(ids, u32::MAX, 4).unwrap().is_empty());
    }
}
