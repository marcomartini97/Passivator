//! What the references of the models' tests share: random numbers, and arithmetic in f64 written from the equations.

pub struct Random(pub u32);
impl Random {
    pub fn bits(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    /// Within -1..1.
    pub fn unit(&mut self) -> f32 {
        self.bits() as f32 / u32::MAX as f32 * 2.0 - 1.0
    }
}
pub fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
/// The RMS norm.
pub fn norm(x: &[f64], gain: &[f64], eps: f64) -> Vec<f64> {
    let rms = (dot(x, x) / x.len() as f64 + eps).sqrt();
    x.iter().zip(gain).map(|(x, g)| x / rms * g).collect()
}

/// A prompt that differs from the last one near its end, or right after the opening, goes on from there as if it was read alone.
fn again<C: super::compute::Compute, M: super::compute::Decoder<C>>(one: &mut super::text::Text<C, M>, two: &mut super::text::Text<C, M>, ids: &[u32]) {
    use super::{Model, text::MARKS};
    let (n, stride) = (ids.len(), one.model().sequence(1).unwrap().stride);
    let whole = |at: usize| at / stride * stride;
    let (half, near) = (whole(n / 2), whole(n - 8));
    assert_eq!(one.open_at(n / 2), half);
    for part in [&ids[..half], &ids[half..near]] {
        one.prompt(part).unwrap();
        one.mark_early().unwrap();
    }
    one.read(&ids[near..]).unwrap();
    // The opening is still there after more turns than there are marks.
    let turns = std::iter::once((n - 4, near)).chain((0..MARKS + 2).map(|_| (n / 2 + 1, half)));
    for (turn, (same, least)) in turns.enumerate() {
        let other: Vec<u32> = ids.iter().enumerate().map(|(i, &id)| if i < same { id } else { (id + 1 + turn as u32) % one.model().vocab() as u32 }).collect();
        let kept = one.reusable(&other);
        assert!((least..=same).contains(&kept), "{kept} of {same}");
        one.rewind(kept).unwrap();
        let (a, b) = (one.read(&other[kept..]).unwrap(), two.read(&other).unwrap());
        let far = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(far < 0.05, "{far} after {kept}");
        two.reset();
        // Its next turns.
        for i in 0..MARKS as u32 {
            one.step(i).unwrap();
            one.mark_early().unwrap();
        }
    }
    one.reset();
}

/// An embedding is the row whose product with the output matrix, `scores`, gives the scores after the last token. Getting it leaves
/// the text as it was.
pub fn embeds<C: super::compute::Compute, M: super::compute::Decoder<C>>(mut text: super::text::Text<C, M>, ids: &[u32], limit: f32, scores: impl Fn(&M, &[f32]) -> Vec<f32>) {
    use super::Model;
    let (own, other) = ids.split_at(ids.len() / 3);
    text.read(own).unwrap();
    let first = text.embedding(ids).unwrap();
    assert_eq!(text.embedding(other).unwrap().len(), first.len());
    let far = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    // Experts that changed places in between can round in another way.
    assert!(far(&text.embedding(ids).unwrap(), &first) < limit, "another one the second time");
    assert_eq!(text.toks(), own);
    assert!(text.embedding(&[]).is_err());
    let (got, want) = (scores(text.model(), &first), text.read(other).unwrap());
    assert!(got.len() == want.len() && far(&got, &want) < limit, "off by {}", far(&got, &want));
}

/// Drives two empty texts of a model as other programs do (`session`). Everything has to come out as it does token by token.
pub(crate) fn drive<C: super::compute::Compute, M: super::compute::Decoder<C>>(mut one: super::text::Text<C, M>, mut two: super::text::Text<C, M>, ids: &[u32]) {
    use super::{Model, session::{MOST, Session}};
    again(&mut one, &mut two, ids);
    let best = |all: &[super::session::Said]| all.iter().map(|s| s.best).collect::<Vec<_>>();
    // Experts round in another way on the CPU than on the GPU, and which of them compute where can change.
    let loose = one.facts().unwrap().experts;
    let same = |a: &super::session::Said, b: &super::session::Said, keep: usize| {
        let near = a.best == b.best && (a.margin - b.margin).abs() < 1e-3 && (a.entropy - b.entropy).abs() < 1e-3;
        assert!(a == b || loose && near, "back to {keep}: {a:?} {b:?}");
    };
    // A greedy reply, one token at a time.
    let mut plain = vec![two.feed(ids).unwrap().best];
    for i in 0..90 {
        plain.push(two.check(&[plain[i]], 1, false).unwrap()[0].best);
    }
    two.reset();
    same(&one.feed(&ids[..ids.len() - 3]).unwrap(), &two.feed(&ids[..ids.len() - 3]).unwrap(), 0);
    assert_eq!(best(&one.check(&ids[ids.len() - 3..], 1, false).unwrap())[2], plain[0]);
    let start = ids.len();
    // Right candidates, then wrong ones, and back to each place among them.
    for keep in 0..6 {
        let all = [&plain[..3], &[1, 2, 3]].concat();
        let said = one.check(&all, 1, false).unwrap();
        assert_eq!((said.len(), &best(&said)[..3]), (6, &plain[1..4]));
        assert!(one.back(start + keep).unwrap());
        two.reset();
        two.feed(&ids[..start - 3]).unwrap();
        two.check(&[&ids[start - 3..], &all[..keep]].concat(), 1, false).unwrap();
        let next = [one.check(&[7], 1, false).unwrap(), two.check(&[7], 1, false).unwrap()];
        same(&next[0][0], &next[1][0], keep);
        assert!(one.back(start).unwrap());
    }
    let wrong = (plain[1] + 1) % 100;
    assert_eq!(one.check(&[plain[0], wrong, 5, 6], 1, true).unwrap().len(), 1);
    assert!(one.back(start).unwrap());
    // Rounds, with drafts and without, write the same.
    for most in [0, 4] {
        let mut new = vec![plain[0]];
        while new.len() < plain.len() {
            let r = one.round(*new.last().unwrap(), most).unwrap();
            let c = r.counts;
            assert!(c.offered <= most as u64 && c.accepted <= c.offered && r.tokens.len() as u64 == c.accepted + 1);
            new.extend(&r.tokens);
            assert_eq!(one.toks().len(), start + new.len() - 1);
        }
        assert_eq!(new[..plain.len()], plain);
        // Deep, but not deeper than promised.
        let len = one.toks().len();
        assert!(one.back(len - MOST).unwrap());
        assert_eq!(one.toks()[start..], new[..len - MOST - start]);
        assert_eq!(best(&one.check(&[new[len - MOST - start]], 1, false).unwrap())[0], new[len - MOST - start + 1]);
        assert!(!one.back(len + 1).unwrap());
        one.reset();
        one.feed(ids).unwrap();
    }
    if !one.facts().unwrap().cuts {
        let before = one.toks().to_vec();
        assert!(!one.back(1).unwrap());
        assert_eq!(one.toks(), before);
    }
    assert!(one.back(0).unwrap());
    assert!(one.toks().is_empty());
}
