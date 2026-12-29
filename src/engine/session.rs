//! One text under the control of someone else, token by token: read a prompt, look at candidates for the next tokens, go back
//! exactly, or let the model draft for itself. `api::oecp` offers this to other programs.
use super::{
    Model,
    compute::{Compute, Decoder, highest},
    ngram::Drafts,
    text::Text,
};
use std::{
    io::{Error, Result},
    time::{Duration, Instant},
};

/// The most tokens of one `check`.
pub const MOST: usize = 64;
/// The widths that `calibrate` tries.
const WIDTHS: [usize; 3] = [2, 4, 8];

/// What the model says after a token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Said {
    /// The most likely next token, the first of equal ones.
    pub best: u32,
    /// Between the two highest scores.
    pub margin: f32,
    /// How likely the best one is.
    pub sure: f32,
    /// Of the whole distribution, in nats.
    pub entropy: f32,
}
impl Said {
    fn of(scores: &[f32]) -> Self {
        let best = highest(scores);
        let top = scores.get(best as usize).copied().unwrap_or(f32::NAN);
        let second = scores.iter().enumerate().filter(|&(i, _)| i != best as usize).map(|(_, &s)| s).fold(f32::NEG_INFINITY, f32::max);
        // With p = e^d / sum: the entropy is ln(sum) - the mean of d.
        let (sum, mean) = scores.iter().map(|&s| f64::from(s - top)).fold((0.0, 0.0), |(sum, mean), d| {
            let p = d.exp();
            (sum + p, if p > 0.0 { mean + p * d } else { mean })
        });
        Self { best, margin: top - second, sure: (1.0 / sum) as f32, entropy: (sum.ln() - mean / sum) as f32 }
    }
}

/// Drafts so far, and the time that they and their checks took.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Counts {
    pub rounds: u64,
    pub offered: u64,
    pub accepted: u64,
    /// Tokens of the passes with a draft.
    pub rows: u64,
    pub draft: Duration,
    pub check: Duration,
    pub commit: Duration,
}
impl Counts {
    /// How many tokens of drafts were right since `old`, for people. None if there were no drafts.
    pub fn since(&self, old: &Self) -> Option<String> {
        let (offered, accepted) = (self.offered - old.offered, self.accepted - old.accepted);
        (offered > 0).then(|| format!("drafts {:.0}% accepted ({accepted} of {offered} tokens)", 100. * accepted as f64 / offered as f64))
    }
}
impl std::ops::AddAssign for Counts {
    fn add_assign(&mut self, o: Self) {
        self.rounds += o.rounds;
        self.offered += o.offered;
        self.accepted += o.accepted;
        self.rows += o.rows;
        self.draft += o.draft;
        self.check += o.check;
        self.commit += o.commit;
    }
}

/// The tokens after an anchor, from one pass.
#[derive(Clone, Debug, PartialEq)]
pub struct Round {
    /// The drafts that were right, then one that the model chose. That one is not part of the text yet.
    pub tokens: Vec<u32>,
    pub last: Said,
    pub counts: Counts,
}

/// What others have to know of a model before they work with it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Facts {
    pub vocab: usize,
    /// The tokens that end a reply.
    pub ends: Vec<u32>,
    /// The kind of each layer's state.
    pub layers: Vec<&'static str>,
    /// Whether it has experts. Which of them the CPU computes depends on the time that it took before, and it rounds in
    /// another way than the GPU, so the same text can get other scores.
    pub experts: bool,
    /// Whether a text can be cut anywhere. Otherwise only at places that were remembered.
    pub cuts: bool,
    /// Who can make drafts.
    pub drafters: Vec<&'static str>,
}

/// All that `api::oecp` needs of a text.
pub trait Session {
    fn facts(&self) -> Result<Facts>;
    /// Reads a prompt or more of it. `solid` is the place before which `back` has no exact way.
    fn feed(&mut self, ids: &[u32]) -> Result<Said>;
    /// Reads candidates, `width` of them in a pass, and says what comes after each. With `prefix`, it stops after a pass with
    /// a token that the model would not have chosen.
    fn check(&mut self, ids: &[u32], width: usize, prefix: bool) -> Result<Vec<Said>>;
    /// Goes back to the first `keep` tokens as if the others had never been there. False if that is not possible. Then nothing
    /// has changed.
    fn back(&mut self, keep: usize) -> Result<bool>;
    /// Reads `anchor` and up to `most` drafts.
    fn round(&mut self, anchor: u32, most: usize) -> Result<Round>;
    /// The most tokens that one pass can read without ever changing what is most likely, on these samples. 1 if there is none.
    fn calibrate(&mut self, ids: &[u32]) -> Result<usize>;
    /// Bytes of the state.
    fn bytes(&self) -> usize;
}

impl<C: Compute, M: Decoder<C>> Text<C, M> {
    /// A place to go back to, unless there is one.
    fn stop_here(&mut self) -> Result<()> {
        if !self.can_mark() {
            return Ok(());
        }
        self.thin(MOST);
        self.mark()
    }
    fn one(&mut self, id: u32) -> Result<Said> {
        Ok(Said::of(&self.step(id)?))
    }
}
impl<C: Compute, M: Decoder<C>> Session for Text<C, M> {
    fn facts(&self) -> Result<Facts> {
        let m = self.model();
        let ends = (0..m.vocab() as u32).filter(|&id| m.is_stop(id)).collect();
        Ok(Facts { vocab: m.vocab(), ends, layers: self.layers(), experts: m.experts().is_some(), cuts: self.cuts()?, drafters: self.drafters() })
    }
    fn feed(&mut self, ids: &[u32]) -> Result<Said> {
        let start = self.toks().len();
        let place = self.place(start + ids.len()).saturating_sub(start);
        if place > 0 {
            self.prompt(&ids[..place])?;
        }
        self.solid = start + place;
        self.stop_here()?;
        // One by one, as `back` would read them again.
        let mut said = None;
        for &id in &ids[place..] {
            said = Some(self.one(id)?);
        }
        said.ok_or_else(|| Error::other("nothing to read"))
    }
    fn check(&mut self, ids: &[u32], width: usize, prefix: bool) -> Result<Vec<Said>> {
        self.stop_here()?;
        let mut out: Vec<Said> = vec![];
        for part in ids.chunks(width.max(1)) {
            match part {
                &[id] => out.push(self.one(id)?),
                _ => out.extend(self.read_each(part)?.iter().map(|s| Said::of(s))),
            }
            if prefix && out.iter().zip(&ids[1..]).any(|(said, id)| said.best != *id) {
                break;
            }
        }
        Ok(out)
    }
    fn back(&mut self, keep: usize) -> Result<bool> {
        let len = self.toks().len();
        if keep >= len {
            return Ok(keep == len);
        }
        if keep == 0 {
            self.rewind(0)?;
            return Ok(true);
        }
        let again = self.toks()[..keep].to_vec();
        let Some(place) = self.nearest(keep)?.filter(|&at| at == keep || at >= self.solid) else {
            return Ok(false);
        };
        self.solid = self.solid.min(place);
        self.rewind(place)?;
        for &id in &again[place..] {
            self.step(id)?;
        }
        Ok(true)
    }
    fn round(&mut self, anchor: u32, most: usize) -> Result<Round> {
        self.stop_here()?;
        let clock = Instant::now();
        let draft = if most > 0 { self.propose(anchor, most)? } else { vec![] };
        let drafted = clock.elapsed();
        let all = [&[anchor][..], &draft].concat();
        let said: Vec<_> = if draft.is_empty() { vec![self.one(anchor)?] } else { self.read_each(&all)?.iter().map(|s| Said::of(s)).collect() };
        let checked = clock.elapsed();
        let right = said.iter().zip(&draft).take_while(|(s, id)| s.best == **id && !self.model().is_stop(**id)).count();
        if right < draft.len() {
            self.rewind(self.toks().len() - (draft.len() - right))?;
        }
        if most > 0 {
            self.judged(draft.len(), right);
            self.timed(right + 1, clock.elapsed());
        }
        let mut counts = Counts::default();
        if !draft.is_empty() {
            let (offered, accepted) = (draft.len() as u64, right as u64);
            counts = Counts { rounds: 1, offered, accepted, rows: offered + 1, draft: drafted, check: checked - drafted, commit: clock.elapsed() - checked };
            self.counts += counts;
        }
        Ok(Round { tokens: said[..=right].iter().map(|s| s.best).collect(), last: said[right], counts })
    }
    fn calibrate(&mut self, ids: &[u32]) -> Result<usize> {
        let half = ids.len() / 2;
        if half == 0 || self.model().experts().is_some() {
            return Ok(1);
        }
        let mut run = |width| {
            self.clear()?;
            // Clearing a shared sequence releases the reservation from startup.
            if !self.room(ids.len())? {
                return Err(Error::other("not enough room for calibration"));
            }
            self.feed(&ids[..half])?;
            Ok::<_, Error>(self.check(&ids[half..], width, false)?.iter().map(|s| s.best).collect::<Vec<_>>())
        };
        let (want, mut most) = (run(1)?, 1);
        for width in WIDTHS {
            if run(width)? != want {
                break;
            }
            most = width;
        }
        self.clear()?;
        Ok(most)
    }
    fn bytes(&self) -> usize {
        self.model().sequence_bytes(self.toks().len() as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_scores_say() {
        let s = Said::of(&[0.0, 3f32.ln(), 0.0, f32::NEG_INFINITY]);
        assert_eq!(s.best, 1);
        assert!((s.margin - 3f32.ln()).abs() < 1e-6 && (s.sure - 0.6).abs() < 1e-6);
        let want = -(0.6 * 0.6f32.ln() + 0.4 * 0.2f32.ln());
        assert!((s.entropy - want).abs() < 1e-5, "{} {want}", s.entropy);
        assert_eq!(Said::of(&[1.0, 1.0]).best, 0);
    }
}
