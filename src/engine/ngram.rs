//! Drafts copied from earlier text, or from passages that were given. A reply that repeats its prompt, such as edited code, goes on as the text did the
//! last time its latest tokens came up. The model reads the draft in one pass and keeps what it would have said itself.
use super::{Model, compute::highest};
use std::{
    collections::HashMap,
    io::{self, Result},
    rc::Rc,
    time::{Duration, Instant},
};

/// Tokens that have to match before anything is copied.
const GRAM: usize = 3;
/// Earlier places that are compared, latest first, and how far back.
const PLACES: usize = 16;
const LONGEST: usize = 64;
const FIRST: usize = 4;
/// The most steps without a draft after drafts that failed.
const PAUSE: u32 = 32;

/// Whether drafts save time. Each token of one costs time too, whether it is right or not, and how much depends on the model and
/// on where its weights are. So this compares passes with a draft to those without.
#[derive(Default)]
struct Worth {
    /// Seconds for a token without a draft, by the texts in the pass. 0: not known yet.
    plain: Vec<f64>,
    /// Of the latest passes with a draft: how many, what they took, and what their tokens take without. Old ones fade.
    count: u32,
    spent: f64,
    earned: f64,
    /// Passes until the next draft, and how long the next break is.
    rest: u32,
    pause: u32,
    /// Passes since one without a draft was measured.
    since: u32,
}
impl Worth {
    /// Passes with a draft that a verdict needs.
    const ENOUGH: u32 = 4;
    const BREAK: [u32; 2] = [8, 256];
    /// After so many drafts in a row, one pass without any shows what it takes by now.
    const AGAIN: u32 = 48;

    fn ready(&mut self, texts: usize) -> bool {
        if self.rest > 0 {
            self.rest -= 1;
            return false;
        }
        self.since < Self::AGAIN && self.plain.get(texts).is_some_and(|&s| s > 0.0)
    }
    /// A pass over `texts` gave each of them `tokens`, on average.
    fn passed(&mut self, texts: usize, drafted: bool, tokens: f64, time: Duration) {
        let time = time.as_secs_f64();
        if self.plain.len() <= texts {
            self.plain.resize(texts + 1, 0.0);
        }
        let plain = &mut self.plain[texts];
        if !drafted {
            let new = time / tokens;
            *plain = if *plain == 0.0 { new } else { 0.8 * *plain + 0.2 * new };
            self.since = 0;
            return;
        }
        self.since += 1;
        self.count += 1;
        self.spent = 0.9 * self.spent + time;
        self.earned = 0.9 * self.earned + tokens * *plain;
        if self.count < Self::ENOUGH {
            return;
        }
        let [first, longest] = Self::BREAK;
        if self.spent > self.earned {
            self.rest = self.pause.max(first);
            self.pause = (2 * self.rest).min(longest);
            (self.count, self.spent, self.earned) = (0, 0.0, 0.0);
        } else {
            self.pause = first;
        }
    }
}

/// Tokens, and where each gram of them was.
#[derive(Default)]
struct Grams {
    toks: Vec<u32>,
    /// The last token of the latest place of each gram, and by token the place before that one.
    latest: HashMap<[u32; GRAM], usize>,
    before: Vec<Option<usize>>,
}
impl Grams {
    fn gram(&self, end: usize) -> Option<[u32; GRAM]> {
        self.toks.get((end + 1).checked_sub(GRAM)?..=end)?.try_into().ok()
    }
    fn extend(&mut self, ids: &[u32]) {
        for &id in ids {
            self.toks.push(id);
            let end = self.toks.len() - 1;
            let before = self.gram(end).and_then(|g| self.latest.insert(g, end));
            self.before.push(before);
        }
    }
    fn truncate(&mut self, n: usize) {
        while self.toks.len() > n {
            let end = self.toks.len() - 1;
            if let Some(g) = self.gram(end) {
                match self.before[end] {
                    Some(p) => {
                        self.latest.insert(g, p);
                    }
                    None => {
                        self.latest.remove(&g);
                    }
                }
            }
            self.toks.pop();
            self.before.pop();
        }
    }
    /// The place, among the one at `from` and those before it, that shares the most tokens with the end of `text`, and how many.
    /// The latest of equal ones.
    fn best(&self, from: Option<usize>, text: &[u32]) -> Option<(usize, usize)> {
        let places = std::iter::successors(from, |&p| self.before[p]).take(PLACES);
        let shared = |p: usize| self.toks[..=p].iter().rev().zip(text.iter().rev()).take(LONGEST + 1).take_while(|(a, b)| a == b).count();
        places.map(|p| (shared(p), p)).max()
    }
}

/// Text that replies may quote, such as the files of a project. Many of them can use it at the same time.
#[derive(Default)]
pub struct Passages(Grams);
impl Passages {
    pub fn new(ids: &[u32]) -> Self {
        let mut all = Grams::default();
        all.extend(ids);
        Self(all)
    }
}

pub struct Drafter {
    own: Grams,
    others: Option<Rc<Passages>>,
    /// How many of its tokens the text had when it was last asked. The one after them was only chosen.
    sure: usize,
    max: usize,
    /// Tokens of the next draft: more while they are right.
    len: usize,
    failed: u32,
    pause: u32,
    worth: Worth,
}

impl Drafter {
    /// `max`: the most tokens of a draft.
    pub fn new(max: usize) -> Self {
        Self { own: Grams::default(), others: None, sure: 0, max, len: FIRST.min(max), failed: 0, pause: 0, worth: Worth::default() }
    }
    /// Also copies from here, when more of the text matches than anywhere in the text itself.
    pub fn quoting(self, from: Rc<Passages>) -> Self {
        Self { others: Some(from), ..self }
    }

    pub fn max(&self) -> usize {
        self.max
    }

    /// The text goes back to its first `n` tokens, if it has more.
    pub fn truncate(&mut self, n: usize) {
        self.sure = self.sure.min(n);
        self.own.truncate(n);
    }

    /// Another reply begins: how the drafts of the last one went no longer counts.
    pub fn restart(&mut self) {
        (self.len, self.failed, self.pause) = (FIRST.min(self.max), 0, 0);
    }
    /// What may follow `last`, which comes after `text`, in a pass over so many `texts`. Between two calls the text only grows,
    /// or `truncate` tells. Nothing for as long as drafts take more time than they save.
    pub fn after(&mut self, text: &[u32], last: u32, texts: usize) -> Vec<u32> {
        self.truncate(self.sure);
        self.own.extend(&text[self.own.toks.len()..]);
        self.sure = text.len();
        self.own.extend(&[last]);
        if self.worth.ready(texts) { self.draft() } else { vec![] }
    }
    /// What a pass over `texts` took, and how many tokens each got on average. `drafted`: whether this text had a draft of
    /// `after`. Only for passes where it had one or none of the texts did.
    pub fn passed(&mut self, texts: usize, drafted: bool, tokens: f64, time: Duration) {
        self.worth.passed(texts, drafted, tokens, time);
    }

    /// What came after the earlier place that shares the most tokens with the end of the text. Often empty.
    fn draft(&mut self) -> Vec<u32> {
        if self.pause > 0 {
            self.pause -= 1;
            return vec![];
        }
        let toks = &self.own.toks;
        let Some(end) = toks.len().checked_sub(1) else {
            return vec![];
        };
        let here = self.own.best(self.own.before[end], toks);
        let there = self.others.as_ref().and_then(|o| {
            let from = o.0.latest.get(&self.own.gram(end)?).copied();
            Some((o, o.0.best(from, toks)?))
        });
        if let Some((o, (shared, at))) = there.filter(|t| here.is_none_or(|h| t.1.0 > h.0)) {
            debug_assert!(shared >= GRAM);
            return o.0.toks[at + 1..].iter().copied().take(self.len).collect();
        }
        let Some((_, at)) = here else { return vec![] };
        let mut out: Vec<u32> = Vec::with_capacity(self.len);
        for i in at + 1..=at + self.len {
            // A loop runs into its own copy.
            out.push(if i <= end { toks[i] } else { out[i - end - 1] });
        }
        out
    }

    /// How many tokens of the last draft, which had `n`, were right.
    pub fn judge(&mut self, n: usize, right: usize) {
        if n == 0 {
            return;
        }
        if right == 0 {
            self.failed += 1;
            self.pause = (1 << self.failed.min(5)).min(PAUSE);
        } else {
            self.failed = 0;
        }
        self.len = if right == n { 2 * n } else { right + 1 }
            .clamp(1, self.max.max(1))
            .min(self.max);
    }
}

/// A model that can read a draft.
pub trait Drafts: Model {
    /// Reads `ids`. The logits after each one.
    fn read_each(&mut self, ids: &[u32]) -> Result<Vec<Vec<f32>>>;
    /// Reads `ids`. The most likely token after each one.
    fn best_each(&mut self, ids: &[u32]) -> Result<Vec<u32>> {
        Ok(self.read_each(ids)?.iter().map(|row| highest(row)).collect())
    }
    /// A guess of what follows `last`, the token after the text, of at most `most` tokens.
    fn propose(&mut self, last: u32, most: usize) -> Result<Vec<u32>>;
    /// How many tokens of the last guess, which had `n`, were right.
    fn judged(&mut self, n: usize, right: usize);
    /// After that: the tokens that the step gave, and the time it took.
    fn timed(&mut self, _tokens: usize, _time: Duration) {}
}

/// Reads `last`, the latest token of the reply, and a draft after it. `pick` chooses from the logits after each token
/// that stands, exactly as it would without drafts, and returns None to end the reply. The new tokens, and whether the
/// reply is over.
pub fn step<M: Drafts>(
    m: &mut M,
    last: u32,
    mut pick: impl FnMut(&mut [f32]) -> Option<u32>,
) -> Result<(Vec<u32>, bool)> {
    advance(m, last, M::read_each, |row| pick(row))
}
/// `step` with the most likely token each time, until `stop` says that one ends the reply. The scores can stay on the GPU.
pub fn step_best<M: Drafts>(m: &mut M, last: u32, stop: impl Fn(u32) -> bool) -> Result<(Vec<u32>, bool)> {
    advance(m, last, M::best_each, |&mut id| Some(id).filter(|&id| !stop(id)))
}
/// `read` gives something for each token that it reads, from which `pick` takes the next one.
fn advance<M: Drafts, T>(
    m: &mut M,
    last: u32,
    read: impl FnOnce(&mut M, &[u32]) -> Result<Vec<T>>,
    mut pick: impl FnMut(&mut T) -> Option<u32>,
) -> Result<(Vec<u32>, bool)> {
    let (start, clock) = (m.toks().len(), Instant::now());
    let mut ids = vec![last];
    ids.extend(m.propose(last, m.ctx().saturating_sub(start + 1))?);
    let mut rows = read(m, &ids)?;
    if rows.len() != ids.len() {
        return Err(io::Error::other("wrong number of rows for a draft"));
    }
    let (mut new, mut over) = (vec![], false);
    for (i, row) in rows.iter_mut().enumerate() {
        let Some(t) = pick(row) else {
            over = true;
            break;
        };
        new.push(t);
        if ids.get(i + 1) != Some(&t) {
            break;
        }
    }
    // The last new token was picked, not read. One that ends the reply is not in `new`.
    let read = if over { new.len() + 1 } else { new.len() };
    m.judged(ids.len() - 1, read - 1);
    if read < ids.len() {
        m.rewind(start + read)?;
    }
    m.timed(read, clock.elapsed());
    Ok((new, over))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_after_the_longest_match() {
        let mut d = Drafter::new(8);
        d.own.extend(&[7, 1, 2, 3, 40, 41, 8, 1, 2, 3, 50, 51, 7, 1, 2, 3]);
        assert_eq!(d.draft(), [40, 41, 8, 1]);
        d.truncate(12);
        d.own.extend(&[9, 1, 2, 3]);
        assert_eq!(d.draft(), [50, 51, 9, 1], "the latest of equal ones");
        d.own.extend(&[60]);
        assert!(d.draft().is_empty());
    }

    #[test]
    fn drafts_that_cost_time_take_breaks() {
        let ms = |n| Duration::from_millis(n);
        let mut w = Worth::default();
        assert!(!w.ready(1), "nothing to compare with yet");
        w.passed(1, false, 1.0, ms(10));
        assert!(w.ready(1) && !w.ready(2));
        // Two tokens in the time of three.
        let lose = |w: &mut Worth| {
            for _ in 0..Worth::ENOUGH {
                assert!(w.ready(1));
                w.passed(1, true, 2.0, ms(30));
            }
            let mut rest = 0;
            while !w.ready(1) {
                w.passed(1, false, 1.0, ms(10));
                rest += 1;
            }
            rest
        };
        assert_eq!([lose(&mut w), lose(&mut w), lose(&mut w)], [8, 16, 32]);
        for i in 0..Worth::AGAIN {
            assert!(w.ready(1), "draft {i}");
            w.passed(1, true, 5.0, ms(30));
        }
        assert!(!w.ready(1), "time to look at a pass without a draft");
        w.passed(1, false, 1.0, ms(10));
        // What it won before counts for a while, and then breaks are short again.
        while w.rest == 0 {
            w.passed(1, true, 1.0, ms(90));
        }
        assert_eq!(w.rest, 8);
    }

    #[test]
    fn passages_are_quoted() {
        let from = Rc::new(Passages::new(&[50, 1, 2, 3, 60, 61, 62, 70, 2, 3, 4]));
        let mut d = Drafter::new(8).quoting(from.clone());
        d.own.extend(&[9, 1, 2, 3]);
        assert_eq!(d.draft(), [60, 61, 62, 70]);
        // The text itself wins when it matches as well, and loses when it matches less.
        d.own.extend(&[8, 9, 1, 2, 3]);
        assert_eq!(d.draft()[..2], [8, 9]);
        let mut d = Drafter::new(8).quoting(from.clone());
        d.own.extend(&[1, 2, 3, 7, 7, 50, 1, 2, 3]);
        assert_eq!(d.draft(), [60, 61, 62, 70]);
        // At its end there is nothing to quote.
        let mut d = Drafter::new(8).quoting(from);
        d.own.extend(&[2, 3, 4]);
        assert!(d.draft().is_empty());
    }
    #[test]
    fn a_loop_goes_on() {
        let mut d = Drafter::new(8);
        d.own.extend(&[5, 6, 5, 6, 5, 6]);
        assert_eq!(d.draft(), [5, 6, 5, 6]);
        d.judge(4, 4);
        assert_eq!(d.draft().len(), 8);
        d.judge(8, 2);
        assert_eq!(d.draft().len(), 3);
        d.judge(3, 0);
        assert!(d.draft().is_empty() && d.draft().is_empty());
        assert_eq!(d.draft(), [5]);
        assert!(Drafter::new(0).draft().is_empty());
    }

    #[test]
    fn going_back_forgets() {
        let text: Vec<u32> = (0..200u32).map(|i| i * i % 7).collect();
        let mut d = Drafter::new(8);
        d.own.extend(&text);
        d.truncate(90);
        // The token after the text was a guess of the caller, and another one came.
        d.after(&text[..100], 9, 1);
        d.after(&text[..119], text[119], 1);
        let mut fresh = Drafter::new(8);
        fresh.own.extend(&text[..120]);
        assert_eq!(
            (&d.own.toks, &d.own.latest, &d.own.before),
            (&fresh.own.toks, &fresh.own.latest, &fresh.own.before)
        );
        d.truncate(0);
        assert!(d.own.latest.is_empty() && d.draft().is_empty());
    }

    /// The next token depends on the last two, so texts repeat, with a break now and then.
    struct Tiny {
        toks: Vec<u32>,
        copy: Drafter,
        drafted: bool,
        passes: usize,
    }
    impl Tiny {
        fn new(max: usize) -> Self {
            Self { toks: vec![], copy: Drafter::new(max), drafted: false, passes: 0 }
        }
        fn next(&self) -> Vec<f32> {
            let n = self.toks.len();
            let t = if n.is_multiple_of(37) {
                11
            } else {
                (self.toks[n - 1] * 5 + self.toks[n.max(2) - 2] + 3) % 12
            };
            let mut l = vec![0.0; 13];
            l[t as usize] = 1.0;
            l
        }
    }
    impl Model for Tiny {
        fn toks(&self) -> &[u32] {
            &self.toks
        }
        fn ctx(&self) -> usize {
            400
        }
        fn reset(&mut self) {
            self.toks.clear();
        }
        fn rewind(&mut self, n: usize) -> Result<()> {
            assert!(n < self.toks.len());
            self.toks.truncate(n);
            self.copy.truncate(n);
            Ok(())
        }
        fn read(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
            Ok(self.read_each(ids)?.pop().unwrap())
        }
        fn step(&mut self, id: u32) -> Result<Vec<f32>> {
            self.read(&[id])
        }
    }
    impl Drafts for Tiny {
        fn read_each(&mut self, ids: &[u32]) -> Result<Vec<Vec<f32>>> {
            self.passes += 1;
            Ok(ids
                .iter()
                .map(|&id| {
                    self.toks.push(id);
                    assert!(self.toks.len() <= 400);
                    self.next()
                })
                .collect())
        }
        fn propose(&mut self, last: u32, most: usize) -> Result<Vec<u32>> {
            let mut out = self.copy.after(&self.toks, last, 1);
            self.drafted = !out.is_empty();
            out.truncate(most);
            Ok(out)
        }
        fn judged(&mut self, n: usize, right: usize) {
            self.copy.judge(n, right);
        }
        fn timed(&mut self, tokens: usize, _: Duration) {
            // A pass takes the same time with a draft.
            self.copy.passed(1, self.drafted, tokens as f64, Duration::from_millis(5));
        }
    }

    #[test]
    fn the_best_tokens_are_the_same_without_scores() {
        let (mut m, mut n) = (Tiny::new(4), Tiny::new(4));
        let (mut a, mut b) = (1, 1);
        for _ in 0..40 {
            let x = step(&mut m, a, |row| Some(highest(row))).unwrap();
            let y = step_best(&mut n, b, |_| false).unwrap();
            assert_eq!(x, y);
            (a, b) = (*x.0.last().unwrap(), *y.0.last().unwrap());
        }
        assert_eq!(step_best(&mut n, b, |_| true).unwrap(), (vec![], true));
    }

    #[test]
    fn a_reply_is_the_same_with_drafts() {
        let pick = |l: &mut [f32], n: usize| {
            if n >= 300 {
                None
            } else {
                l.iter().position(|&x| x == 1.0).map(|t| t as u32)
            }
        };
        let run = |max| {
            let mut m = Tiny::new(max);
            m.read(&[1]).unwrap();
            let (mut out, mut last) = (vec![], 2);
            loop {
                let mut n = out.len();
                let (new, over) = step(&mut m, last, |l| {
                    let t = pick(l, n);
                    n += 1;
                    t
                })
                .unwrap();
                out.extend(&new);
                if over {
                    break;
                }
                last = *out.last().unwrap();
            }
            // Everything but what was picked last has been read, and nothing else.
            assert_eq!(m.toks, [&[1, 2][..], &out].concat());
            (out, m.passes)
        };
        let (plain, slow) = run(0);
        let (same, fast) = run(16);
        assert_eq!(plain, same);
        assert_eq!(slow, 302);
        assert!(fast < 150, "{fast} passes");
    }
}
