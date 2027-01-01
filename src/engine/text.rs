//! One text on any [`Decoder`]: prompts in chunks, going back for the next turn or after a wrong draft, drafts by the
//! model's own small network, and several texts in one pass. A model gets all of it by being a `Decoder`.
use super::{
    Model,
    compute::{Compute, Decoder, Drafting, Mark, Sequence, Target},
    helper::Helper,
    ngram::{Drafter, Drafts, Passages},
    rows::Area,
    session::Counts,
    shelf::{Known as Waiting, Place, Saved},
    slots::Forks,
};
use crate::vision::view::Picture;
use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    io::{self, Result},
    rc::Rc,
    time::{Duration, Instant},
};

/// Places of a text to go back to. Each holds a copy of the recurrent state.
pub(crate) const MARKS: usize = 4;
/// A shorter opening is read again as fast as the pass that it would need of its own.
const OPENING: usize = if cfg!(test) { 8 } else { 1024 };
/// A shorter prompt gets no mark of its own.
pub const WORTH: usize = 16;
/// Tokens that a text which grows has room for at first.
const FIRST: u32 = 256;
/// A guess less likely than this ends a draft.
pub(super) const LIKELY: f32 = 0.3;
/// Hidden rows that wait for the draft network while others are written too, when it has no use for them.
const WAIT: usize = 24;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// The most tokens of a text.
    pub context: u32,
    /// Tokens of a prompt that are read in one pass.
    pub chunk: usize,
    /// The most tokens that the model's own drafts have. 0 turns them off.
    pub drafts: usize,
    /// The most tokens that are copied from earlier in the text as a draft. 0 turns it off.
    pub copies: usize,
}

pub struct Text<C: Compute, M: Decoder<C>> {
    model: Rc<M>,
    options: Options,
    seq: Sequence<C>,
    draft: Option<Draft<C>>,
    copy: Option<Drafter>,
    /// Another model that guesses instead of the draft network, and how far.
    helper: Option<(Rc<RefCell<dyn Helper>>, Pace)>,
    /// Who made the last draft.
    asked: Asked,
    marks: VecDeque<(Mark<C>, Option<DraftMark<C>>)>,
    /// The mark here stays longer than the others: other chats begin like this one up to there.
    opening: usize,
    /// Of all drafts so far.
    pub counts: Counts,
    /// Tokens before this place were read many at a time (`engine::session`).
    pub(super) solid: usize,
    /// What the text takes of memory that it shares with others.
    share: Option<(Rc<Share>, usize)>,
}
#[derive(Clone, Copy, PartialEq)]
enum Asked {
    Nobody,
    Copy,
    Network,
    Helper,
}
/// Memory for the state of several texts.
struct Share {
    limit: usize,
    used: Cell<usize>,
    /// The state of a text that does not grow with it, which each mark holds again.
    fixed: usize,
}

/// The draft network's place in a text. Its token `i` is the pair of hidden row `i` and token `i + 1`.
struct Draft<C: Compute> {
    seq: Sequence<C>,
    known: Known<C>,
    /// False after going back to a place that it kept nothing of.
    live: bool,
    pace: Pace,
    /// The same for a network that guesses whole blocks.
    costs: Costs,
}
/// Hidden rows from token `seq.tokens()` of the draft on, in the order of the text.
type Known<C> = VecDeque<(<C as Compute>::Row, usize)>;
struct DraftMark<C: Compute> {
    mark: Mark<C>,
    known: Known<C>,
}

/// When a network that guesses whole blocks pays off, and how much of a block. One pass brings one token and another brings
/// eight, so this compares sums over many passes, where old ones fade.
struct Costs {
    /// The tokens and seconds of passes without and with the network.
    spent: [[f64; 2]; 2],
    /// Of passes with it, whose time is about a line over the length of the draft: weight, then the weighted sums of the
    /// length, the seconds, their product and the squared length.
    sums: [f64; 5],
    step: usize,
    /// Whether this pass has the network, and since when it runs.
    on: bool,
    since: Instant,
}
/// So many passes are measured in a row, since the first ones after a change are not like the others.
const TRIAL: usize = 4;
/// What a pass counts after the next one. The tokens of a pass vary so much that the last twenty alone often say the opposite of
/// what is true on average.
const FADE: f64 = 0.98;
impl Costs {
    fn new() -> Self {
        Self { spent: [[0.0; 2]; 2], sums: [0.0; 5], step: 0, on: true, since: Instant::now() }
    }
    fn speed(&self, on: bool) -> f64 {
        let [tokens, seconds] = self.spent[usize::from(on)];
        if seconds > 0.0 { tokens / seconds } else { 0.0 }
    }
    /// Whether the next pass should have a draft.
    fn next(&mut self) -> bool {
        let better = self.speed(true) >= self.speed(false);
        // What does worse is tried again now and then, as the text changes. The network goes first, and longer.
        let (every, at) = (if better { 96 } else { 32 }, self.step);
        self.on = if at < 3 * TRIAL { true } else if at < 4 * TRIAL { false } else { better != (at % every < TRIAL) };
        self.step += 1;
        self.since = Instant::now();
        self.on
    }
    fn done(&mut self, n: usize, tokens: usize) {
        self.took(n, tokens, self.since.elapsed().as_secs_f64());
    }
    fn took(&mut self, n: usize, tokens: usize, seconds: f64) {
        for (s, new) in self.spent[usize::from(self.on)].iter_mut().zip([tokens as f64, seconds]) {
            *s = FADE * *s + new;
        }
        let n = n as f64;
        for (s, new) in self.sums.iter_mut().zip([1.0, n, seconds, n * seconds, n * n]).filter(|_| self.on) {
            *s = 0.95 * *s + new;
        }
    }
    /// How many of these guesses to check, each so likely after those before it: as long as the next one brings more tokens
    /// for its time than passes do on average.
    fn best(&self, likely: impl Iterator<Item = f32>) -> usize {
        let [w, n, t, nt, nn] = self.sums;
        if w == 0.0 {
            return likely.take_while(|&p| p >= LIKELY).count();
        }
        let (n, t) = (n / w, t / w);
        // Until passes tell, a token more takes a tenth of a pass more.
        let guess = 4.0 * 4.0;
        let slope = ((nt - w * n * t + guess * 0.1 * t) / (nn - w * n * n + guess)).max(0.0);
        let (mut right, least) = (1.0, slope * self.speed(true));
        likely.take_while(|&p| {
            right *= f64::from(p);
            right >= least
        }).count()
    }
}

/// Tokens a second by draft length, measured, and the length to use.
struct Pace {
    speed: Vec<f64>,
    step: usize,
    len: usize,
    since: Instant,
}
impl Pace {
    fn new(max: usize) -> Self {
        Self { speed: vec![0.0; max + 1], step: 0, len: max, since: Instant::now() }
    }
    fn most(&self) -> usize {
        self.speed.len() - 1
    }
    fn next(&mut self) -> usize {
        self.step += 1;
        let best = (0..self.speed.len()).max_by(|&a, &b| self.speed[a].total_cmp(&self.speed[b])).unwrap_or(0);
        self.len = if let Some(new) = self.speed.iter().rposition(|&s| s == 0.0) {
            new
        } else if self.step.is_multiple_of(24) {
            // The text changes, so now and then the others get another chance.
            self.step / 24 % self.speed.len()
        } else {
            best
        };
        self.since = Instant::now();
        self.len
    }
    fn done(&mut self, tokens: usize) {
        let new = tokens as f64 / self.since.elapsed().as_secs_f64().max(1e-9);
        let s = &mut self.speed[self.len];
        *s = if *s == 0.0 { new } else { 0.8 * *s + 0.2 * new };
    }
}

/// Room to ask for when a text of up to `capacity` tokens needs `tokens`, the most first.
/// Scales headroom down as shared KV `fillage_pct` rises so high-fillage growth prunes only
/// the cold experts actually needed instead of over-allocating unused KV slack.
fn sizes(tokens: u32, capacity: u32, fillage_pct: usize) -> impl Iterator<Item = u32> {
    let slack = if fillage_pct >= 75 {
        0
    } else if fillage_pct >= 50 {
        tokens / 16
    } else {
        tokens / 4
    };
    let more = std::iter::successors(Some(slack), |n| Some(n / 2))
        .take_while(|&n| n > FIRST)
        .chain([FIRST, 0]);
    more.map(move |n| tokens.saturating_add(n).checked_next_multiple_of(FIRST).unwrap_or(u32::MAX).min(capacity))
}

fn waiting<C: Compute>(o: &C, known: &Known<C>) -> Result<Waiting> {
    known.iter().map(|(rows, n)| Ok((o.host(rows)?, *n))).collect()
}

/// The first of the highest scores, and its probability. What is e^16 times less likely does not count.
pub(super) fn likeliest(scores: &[f32]) -> (usize, f32) {
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = scores.iter().filter(|&&s| s > top - 16.0).map(|s| (s - top).exp()).sum();
    (scores.iter().position(|&s| s == top).unwrap_or(0), 1.0 / sum)
}

impl<C: Compute> Draft<C> {
    /// With room for `held` tokens at first.
    fn new(o: &C, net: &dyn Drafting<C>, options: &Options, held: u32) -> Result<Self> {
        let mut seq = net.sequence(o, held)?;
        seq.grows_to(options.context);
        Ok(Self { seq, known: VecDeque::new(), live: true, pace: Pace::new(options.drafts), costs: Costs::new() })
    }
    /// Reads what it can of the text while a prompt is read, whose hidden rows are not kept.
    fn follow(&mut self, o: &C, net: &dyn Drafting<C>, text: &[u32]) -> Result<()> {
        let to = (text.len() - 1) / self.seq.stride * self.seq.stride;
        self.commit(o, net, text, to)
    }
    /// The next hidden rows. Those of single tokens come together, since one pass over them is much faster than many.
    fn bundle(&mut self, o: &C) -> Result<(C::Row, usize)> {
        let (first, n) = self.known.pop_front().ok_or_else(|| io::Error::other("a hidden row is missing"))?;
        let (mut all, mut total) = (vec![first], n);
        while let Some((rows, n)) = self.known.pop_front_if(|k| total + k.1 <= WAIT + 1) {
            all.push(rows);
            total += n;
        }
        Ok((if all.len() == 1 { all.remove(0) } else { o.join(&all)? }, total))
    }
    /// Reads the pairs before `to`. `text` has all tokens so far.
    fn commit(&mut self, o: &C, net: &dyn Drafting<C>, text: &[u32], to: usize) -> Result<()> {
        while self.live && (self.seq.tokens() as usize) < to {
            let at = self.seq.tokens() as usize;
            let (rows, n) = self.bundle(o)?;
            // Bound draft-network prefill chunks to 512 rows so a long prompt chunk (1536-4096 rows)
            // does not spike scratch VRAM and OOM-disable `d.live` at large contexts (e.g. 200k).
            let use_now = n.min(to - at).min(512);
            let (now, w) = (o.part(&rows, 0, use_now * net.width())?, net.width());
            if use_now < n {
                self.known.push_front((o.part(&rows, use_now * w, (n - use_now) * w)?, n - use_now));
            }
            if let Err(e) = net.read(o, &mut self.seq, &now, &text[at + 1..=at + use_now]) {
                // Keep unconsumed hidden rows at the front so an OOM recovery retry can resume cleanly.
                self.known.push_front((now, use_now));
                return Err(e);
            }
        }
        Ok(())
    }
    /// Forgets the hidden rows from token `tokens` of the text on.
    fn cut(&mut self, o: &C, net: &dyn Drafting<C>, tokens: usize) -> Result<()> {
        let mut left = match tokens.checked_sub(self.seq.tokens() as usize) {
            Some(n) if n > 0 => n,
            _ => {
                self.live = false;
                self.known.clear();
                return Ok(());
            }
        };
        let mut kept = VecDeque::new();
        while let Some((rows, n)) = self.known.pop_front().filter(|_| left > 0) {
            let keep = n.min(left);
            kept.push_back((if keep < n { o.part(&rows, 0, keep * net.width())? } else { rows }, keep));
            left -= keep;
        }
        self.known = kept;
        Ok(())
    }
}

impl<C: Compute, M: Decoder<C>> Text<C, M> {
    pub fn new(model: Rc<M>, options: Options) -> Result<Self> {
        let net = model.drafting().filter(|_| options.drafts > 0);
        model.room(model.sequence_bytes(options.context))?;
        let seq = model.sequence(options.context)?;
        // Request room for the draft sequence *after* `model.sequence` allocates its fixed recurrent state.
        let draft = net
            .map(|net| {
                model.room(net.sequence_bytes(options.context))?;
                Draft::new(model.compute(), net, &options, options.context)
            })
            .transpose()?;
        Ok(Self::with(model, options, seq, draft, None))
    }
    fn with(model: Rc<M>, options: Options, seq: Sequence<C>, draft: Option<Draft<C>>, share: Option<(Rc<Share>, usize)>) -> Self {
        let copy = (options.copies > 0).then(|| Drafter::new(options.copies));
        Self { model, options, seq, draft, copy, helper: None, asked: Asked::Nobody, marks: VecDeque::new(), opening: 0, counts: Counts::default(), solid: 0, share }
    }
    /// Lets another model make drafts of up to `most` tokens. Several texts can share it. It works for one that is alone in its
    /// passes, so it has the state of one text at a time.
    pub fn helped(mut self, helper: Rc<RefCell<dyn Helper>>, most: usize) -> Self {
        self.helper = Some((helper, Pace::new(most)));
        self
    }
    /// Drafts can also be copied from these passages, if copies are on.
    pub fn quoting(mut self, from: Rc<Passages>) -> Self {
        self.copy = self.copy.take().map(|c| c.quoting(from));
        self
    }
    /// Reads a guess, which `tried` takes back. Others can follow it.
    pub(super) fn try_out(&mut self, id: u32) -> Result<Vec<f32>> {
        let hidden = self.pass(&[id], true)?;
        self.seq.joined = true;
        self.scores(&hidden, 0)
    }
    /// The text ends after `tokens` again.
    pub(super) fn tried(&mut self, tokens: usize) -> Result<()> {
        self.seq.joined = false;
        self.seq.undo(self.model.compute(), tokens)
    }
    pub fn model(&self) -> &M {
        &self.model
    }
    pub fn shared_model(&self) -> Rc<M> {
        self.model.clone()
    }

    /// One pass. The draft network, if any, gets to know the hidden rows.
    fn pass(&mut self, ids: &[u32], tentative: bool) -> Result<C::Row> {
        self.seq.tentative = tentative;
        let hidden = self.model.read(&mut [(&mut self.seq, ids)])?;
        if let Some(d) = self.draft.as_mut().filter(|d| d.live) {
            d.known.push_back((self.model.noted(&hidden)?, ids.len()));
        }
        Ok(hidden)
    }
    /// Reads part of a prompt, chunk by chunk. The last hidden rows, and how many they are.
    pub(super) fn prompt(&mut self, ids: &[u32]) -> Result<(C::Row, usize)> {
        let mut last = Err(io::Error::other("nothing to read"));
        let mut left = ids;
        while !left.is_empty() {
            // The room for a chunk is known better after the first.
            let (part, rest) = left.split_at(self.chunk().min(left.len()));
            left = rest;
            last = Ok((self.pass(part, false)?, part.len()));
            // Hidden rows of a long prompt are not kept.
            let model = self.model.clone();
            if let (Some(d), Some(net)) = (&mut self.draft, model.drafting()) {
                if let Err(e) = d.follow(model.compute(), net, self.seq.text()) {
                    if e.kind() == io::ErrorKind::OutOfMemory {
                        let _ = model.room(256 << 20);
                        if d.follow(model.compute(), net, self.seq.text()).is_err() {
                            d.live = false;
                            d.known.clear();
                        }
                    } else {
                        return Err(e);
                    }
                }
            }
        }
        last
    }
    /// Whether `mark` works here and would be of use.
    pub(super) fn can_mark(&self) -> bool {
        let n = self.seq.text().len();
        n > 0 && n.is_multiple_of(self.seq.stride) && self.marks.back().is_none_or(|m| m.0.tokens != n)
    }
    /// Before a new mark: drops the last one if it is less than `least` tokens after the one before it. So with marks at every
    /// step, there is always one that is `least` tokens back.
    pub(super) fn thin(&mut self, least: usize) {
        let n = self.marks.len();
        if n > 1 && self.marks[n - 1].0.tokens - self.marks[n - 2].0.tokens < least {
            self.marks.pop_back();
        }
    }
    pub(super) fn layers(&self) -> Vec<&'static str> {
        self.seq.kinds()
    }
    /// Whether the text can be cut anywhere.
    pub(super) fn cuts(&self) -> Result<bool> {
        Ok(self.seq.stride == 1 && self.seq.cuts(self.model.compute())?)
    }
    /// The last place up to `n` that `rewind` can go to. It makes one if it can.
    pub(super) fn nearest(&mut self, n: usize) -> Result<Option<usize>> {
        if self.seq.undoable().is_some_and(|start| start <= n && start > 0) {
            return Ok(Some(n));
        }
        let at = n / self.seq.stride * self.seq.stride;
        let known = self.marks.iter().map(|m| m.0.tokens).filter(|&t| t <= n).max();
        if known == Some(at) || at == 0 {
            return Ok(known);
        }
        let Some(cut) = self.seq.cut_at(self.model.compute(), at)? else { return Ok(known) };
        let after = self.marks.partition_point(|m| m.0.tokens < at);
        self.marks.insert(after, (cut, None));
        Ok(Some(at))
    }
    /// Who can make drafts for this text.
    pub(super) fn drafters(&self) -> Vec<&'static str> {
        let all = [(self.copy.is_some(), "ngram"), (self.draft.is_some(), if self.model.drafting().is_some_and(|n| n.block().is_some()) { "dflash" } else { "mtp" }), (self.helper.is_some(), "draft_model")];
        all.into_iter().filter(|d| d.0).map(|d| d.1).collect()
    }
    /// Drops the oldest mark, and the one after the opening last. False if there is none.
    fn drop_mark(&mut self) -> bool {
        let kept = self.marks.len() > 1 && self.marks[0].0.tokens == self.opening;
        self.marks.remove(usize::from(kept)).is_some()
    }
    /// Where to mark a prompt whose first `n` tokens others may share, or 0.
    pub fn open_at(&mut self, n: usize) -> usize {
        let at = n / self.seq.stride * self.seq.stride;
        self.opening = if at < OPENING { 0 } else { at };
        self.opening
    }
    /// Marks a place inside a prompt, if that is possible and of use.
    pub fn mark_early(&mut self) -> Result<()> {
        if self.can_mark() { self.mark() } else { Ok(()) }
    }
    /// About what `save` takes for so many tokens.
    pub fn saved_bytes(&self, tokens: usize, marks: usize) -> usize {
        let tokens = u32::try_from(tokens).unwrap_or(u32::MAX);
        self.share.as_ref().map_or_else(|| self.model.sequence_bytes(tokens), |s| self.bytes(&s.0, tokens, marks))
    }
    /// What `save` takes at most.
    pub fn most_saved(&self) -> usize {
        self.saved_bytes(self.seq.capacity() as usize, MARKS)
    }
    /// How many marks there are.
    pub fn marked(&self) -> usize {
        self.marks.len()
    }
    /// Remembers this place, to go back to it.
    pub fn mark(&mut self) -> Result<()> {
        if self.marks.len() == MARKS {
            self.drop_mark();
        }
        if let Some(share) = self.share.as_ref().map(|s| s.0.clone()) {
            while !self.take(self.bytes(&share, self.seq.held(), self.marks.len() + 1))? {
                if !self.drop_mark() {
                    return Ok(());
                }
            }
        }
        let o = self.model.compute();
        // Its own text can be at a place where no mark is possible. After going back here it then makes no more guesses.
        let draft = match self.draft.as_ref().filter(|d| d.live && d.seq.text().len().is_multiple_of(d.seq.stride)) {
            Some(d) => Some(DraftMark { mark: d.seq.mark(o)?, known: d.known.clone() }),
            None => None,
        };
        self.marks.push_back((self.seq.mark(o)?, draft));
        Ok(())
    }
    /// Reads one token. The scores after it stay where the model computes.
    pub fn next(&mut self, id: u32) -> Result<C::Row> {
        let hidden = self.pass(&[id], false)?;
        self.model.compute().within("output", || self.model.logits(&hidden, 0))
    }
    /// Makes the text begin with `ids`, and end there. Keeps what it can of the text so far: how many tokens.
    pub fn turn(&mut self, ids: &[u32]) -> Result<usize> {
        self.look(ids, &[])
    }
    /// The same, with these images in the text.
    pub fn look(&mut self, ids: &[u32], pictures: &[Picture]) -> Result<usize> {
        let areas = || pictures.iter().map(|p| &p.area);
        let same = self.seq.same(ids, areas());
        let kept = if same == ids.len() && same == self.seq.text().len() { same } else { self.shared(ids, areas()) };
        self.rewind(kept)?;
        self.show(ids.len(), pictures)?;
        if kept < ids.len() {
            self.read(&ids[kept..])?;
        }
        Ok(kept)
    }
    /// Tells which images are in the text that will have `n` tokens, before the rest of it is read.
    pub fn show(&mut self, n: usize, pictures: &[Picture]) -> Result<()> {
        let kept = self.seq.text().len();
        self.copy.iter_mut().for_each(Drafter::restart);
        self.seq.look_away();
        if let Some(d) = &mut self.draft {
            d.seq.look_away();
        }
        for p in pictures {
            let end = (p.area.at + p.area.tokens) as usize;
            if end > n {
                return Err(io::Error::other("an image behind the end of the text"));
            }
            self.seq.show(p.area.clone(), if end > kept { p.rows.clone() } else { Rc::default() })?;
            if let Some(d) = &mut self.draft {
                // Its guesses only need the places.
                d.seq.show(p.area.clone(), Rc::default())?;
            }
        }
        Ok(())
    }
    /// What the model makes of another text: the normed hidden row after its last token. This text does not change.
    pub fn embedding(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let model = &self.model;
        let tokens = u32::try_from(ids.len()).map_err(io::Error::other)?;
        model.room(model.sequence_bytes(tokens))?;
        let mut seq = model.sequence(tokens)?;
        let (mut left, mut last) = (ids, None);
        while !left.is_empty() {
            let (part, rest) = left.split_at(self.chunk().min(left.len()));
            left = rest;
            last = Some((model.read(&mut [(&mut seq, part)])?, part.len()));
        }
        let (hidden, n) = last.ok_or_else(|| io::Error::other("nothing to read"))?;
        let all = model.compute().host(&model.features(&hidden)?)?;
        Ok(all[all.len() / n * (n - 1)..].to_vec())
    }
    fn scores(&self, hidden: &C::Row, row: usize) -> Result<Vec<f32>> {
        let o = self.model.compute();
        o.within("output", || o.host(&self.model.logits(hidden, row)?))
    }
    pub(super) fn clear(&mut self) -> Result<()> {
        // The old state goes first, so that there is room for the new one.
        self.marks.clear();
        self.solid = 0;
        self.copy.iter_mut().for_each(|c| c.truncate(0));
        // What drafts cost stays known.
        let drafts = self.draft.take().map(|d| (d.pace, d.costs));
        self.seq = self.model.sequence(1)?;
        let first = if self.share.is_some() { FIRST.min(self.options.context) } else { self.options.context };
        self.seq = self.model.sequence(first)?;
        self.seq.grows_to(self.options.context);
        if let (Some(net), Some((pace, costs))) = (self.model.drafting(), drafts) {
            self.draft = Some(Draft { pace, costs, ..Draft::new(self.model.compute(), net, &self.options, first)? });
        }
        if let Some(share) = self.share.as_ref().map(|s| s.0.clone()) {
            let new = self.bytes(&share, first, 0);
            let others = share.used.get() - self.share.as_ref().map_or(0, |s| s.1);
            share.used.set(others + new);
            self.share = Some((share, new));
        }
        Ok(())
    }
}

impl<C: Compute, M: Decoder<C>> Model for Text<C, M> {
    fn toks(&self) -> &[u32] {
        self.seq.text()
    }
    fn ctx(&self) -> usize {
        self.seq.capacity() as usize
    }
    fn reset(&mut self) {
        // Without memory for a new sequence the old one stays, and rewinding it reports the error.
        let _ = self.clear();
    }
    fn chunk(&self) -> usize {
        self.options.chunk.min(self.model.compute().most()).max(1)
    }
    fn rewind(&mut self, n: usize) -> Result<()> {
        if n == self.seq.text().len() {
            return Ok(());
        }
        if n == 0 {
            return self.clear();
        }
        self.copy.iter_mut().for_each(|c| c.truncate(n));
        let model = self.model.clone();
        let o = model.compute();
        if self.seq.undoable().is_some_and(|start| start <= n) {
            self.seq.undo(o, n)?;
            if let (Some(d), Some(net)) = (&mut self.draft, model.drafting()) {
                d.cut(o, net, n)?;
            }
        } else {
            let (m, draft) = self.marks.iter().find(|m| m.0.tokens == n).ok_or_else(|| io::Error::other("cannot go back that far"))?;
            self.seq.restore(o, m)?;
            if let Some(d) = &mut self.draft {
                d.live = draft.is_some();
                d.known.clear();
                if let Some(m) = draft {
                    d.seq.restore(o, &m.mark)?;
                    d.known = m.known.clone();
                }
            }
        }
        self.marks.retain(|m| m.0.tokens <= n);
        Ok(())
    }
    fn read(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        // The next turn, or another try, most likely shares all but the end of the prompt.
        let start = self.seq.text().len();
        let place = self.place(start + ids.len()).saturating_sub(start);
        let mut rest = ids;
        if place >= WORTH {
            self.prompt(&ids[..place])?;
            self.mark()?;
            rest = &ids[place..];
        }
        let (hidden, n) = self.prompt(rest)?;
        self.scores(&hidden, n - 1)
    }
    fn step(&mut self, id: u32) -> Result<Vec<f32>> {
        let hidden = self.pass(&[id], false)?;
        self.scores(&hidden, 0)
    }
    fn reusable(&self, ids: &[u32]) -> usize {
        self.shared(ids, &[])
    }
}

impl<C: Compute, M: Decoder<C>> Text<C, M> {
    /// How many tokens at the start of `ids`, a text with these images, need not be read again.
    pub fn shared<'a>(&self, ids: &[u32], areas: impl IntoIterator<Item = &'a Area>) -> usize {
        let same = self.seq.same(&ids[..ids.len().saturating_sub(1)], areas);
        if same == self.seq.text().len() || self.seq.undoable().is_some_and(|start| start <= same && start > 0) {
            return same;
        }
        self.marks.iter().map(|m| m.0.tokens).filter(|&t| t <= same).max().unwrap_or(0)
    }
}

impl<C: Compute, M: Decoder<C>> Drafts for Text<C, M> {
    fn read_each(&mut self, ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        let hidden = self.pass(ids, ids.len() > 1)?;
        self.model.compute().within("output", || self.model.each_logits(&hidden, ids.len()))
    }
    fn best_each(&mut self, ids: &[u32]) -> Result<Vec<u32>> {
        if ids.len() == 1 {
            // The scores stay where they are.
            let scores = self.next(ids[0])?;
            let o = self.model.compute();
            return Ok(vec![o.within("output", || o.best(&scores))?]);
        }
        let hidden = self.pass(ids, true)?;
        let o = self.model.compute();
        o.within("output", || {
            let scores = self.model.scores(&hidden, 0, ids.len())?;
            o.best_rows(&scores, ids.len())
        })
    }
    fn propose(&mut self, last: u32, most: usize) -> Result<Vec<u32>> {
        let copied = self.copied(last, most, 1);
        if copied.is_empty() { self.guess(last, most) } else { Ok(copied) }
    }
    fn judged(&mut self, n: usize, right: usize) {
        if let (Asked::Helper, Some((_, pace))) = (self.asked, &mut self.helper) {
            pace.done(right + 1);
        }
        match (self.asked, &mut self.copy, &mut self.draft) {
            (Asked::Copy, Some(c), _) => c.judge(n, right),
            (Asked::Network, _, Some(d)) => {
                d.costs.done(n, right + 1);
                d.pace.done(right + 1);
            }
            _ => {}
        }
    }
    fn timed(&mut self, tokens: usize, time: Duration) {
        self.passed(1, true, tokens as f64, time);
    }
}
impl<C: Compute, M: Decoder<C>> Text<C, M> {
    /// The most tokens of a draft.
    pub fn ahead(&self) -> usize {
        let own = self.draft.as_ref().map_or(0, |_| self.options.drafts);
        self.copy.as_ref().map_or(0, Drafter::max).max(own).max(self.helper.as_ref().map_or(0, |h| h.1.most()))
    }
    /// After `judged`: what the pass over so many `texts` took, with the tokens that each got on average. `plain`: whether none
    /// of the others had a draft.
    pub fn passed(&mut self, texts: usize, plain: bool, tokens: f64, time: Duration) {
        let copied = std::mem::replace(&mut self.asked, Asked::Nobody) == Asked::Copy;
        if let Some(c) = self.copy.as_mut().filter(|_| copied || plain) {
            c.passed(texts, copied, tokens, time);
        }
    }
    /// What followed the last tokens the last time they came up in this text, for a pass over so many `texts`. Often nothing.
    pub fn copied(&mut self, last: u32, most: usize, texts: usize) -> Vec<u32> {
        let Some(c) = &mut self.copy else { return vec![] };
        let mut out = c.after(self.seq.text(), last, texts);
        out.truncate(most);
        self.asked = if out.is_empty() { Asked::Nobody } else { Asked::Copy };
        out
    }
    /// What the draft network or the helper expects after `last`. It pays off when no other text is in the pass.
    pub fn guess(&mut self, last: u32, most: usize) -> Result<Vec<u32>> {
        if let Some((helper, pace)) = &mut self.helper {
            // It cannot see.
            if most == 0 || !self.seq.where_tokens_are().areas().is_empty() {
                return Ok(vec![]);
            }
            self.asked = Asked::Helper;
            let most = pace.next().min(most);
            return if most == 0 { Ok(vec![]) } else { helper.borrow_mut().continuation(self.seq.text(), last, most) };
        }
        let model = self.model.clone();
        let (o, tokens) = (model.compute(), self.seq.text().len());
        let (Some(d), Some(net)) = (self.draft.as_mut().filter(|d| d.live), model.drafting()) else {
            return Ok(vec![]);
        };
        if tokens == 0 || most == 0 {
            return Ok(vec![]);
        }
        self.asked = Asked::Network;
        let next = if net.block().is_none() { d.pace.next() } else if d.costs.next() { self.options.drafts } else { 0 };
        let max = next.min(most).min((d.seq.held() as usize).saturating_sub(tokens + 1));
        if max == 0 {
            return Ok(vec![]);
        }
        if let Some(block) = net.block() {
            if tokens - d.seq.tokens() as usize > WAIT {
                if let Err(e) = d.commit(o, net, self.seq.text(), tokens - 1) {
            if e.kind() == io::ErrorKind::OutOfMemory {
                let _ = model.room(256 << 20);
                if d.commit(o, net, self.seq.text(), tokens - 1).is_err() {
                    d.live = false;
                    d.known.clear();
                    return Ok(vec![]);
                }
            } else {
                return Err(e);
            }
        }
            }
            let (at, (rows, n)) = (d.seq.tokens() as usize, d.bundle(o)?);
            if at + n != tokens {
                return Err(io::Error::other("a hidden row is missing"));
            }
            let next = [&self.seq.text()[at + 1..], &[last]].concat();
            let (embed, scores) = (|ids: &[u32]| model.embed(ids), |x: &C::Row, row: usize, n: usize| model.scores(x, row, n));
            let costs = &d.costs;
            let more = |all: &[(u32, f32)]| costs.best(all.iter().map(|g| g.1)) == all.len();
            d.seq.tentative = true;
            let all = o.within("drafts", || net.guesses(o, &mut d.seq, &rows, &next, max.min(block), Target { embed: &embed, scores: &scores, more: &more }))?;
            d.seq.tentative = false;
            d.seq.undo(o, tokens)?;
            let n = d.costs.best(all.iter().map(|g| g.1));
            return Ok(all[..n].iter().map(|g| g.0).collect());
        }
        if let Err(e) = d.commit(o, net, self.seq.text(), tokens - 1) {
            if e.kind() == io::ErrorKind::OutOfMemory {
                let _ = model.room(256 << 20);
                if d.commit(o, net, self.seq.text(), tokens - 1).is_err() {
                    d.live = false;
                    d.known.clear();
                    return Ok(vec![]);
                }
            } else {
                return Err(e);
            }
        }
        let (mut hidden, _) = d.known.pop_front().ok_or_else(|| io::Error::other("a hidden row is missing"))?;
        let (mut token, mut out) = (last, vec![]);
        d.seq.tentative = true;
        // The steps read nearly the same text, so the first choice of its index serves all of them.
        d.seq.hold(o, true);
        while out.len() < max {
            hidden = o.within("drafts", || net.read(o, &mut d.seq, &hidden, &[token]))?;
            d.seq.joined = true;
            let (best, p) = likeliest(&o.within("drafts", || o.host(&net.logits(&hidden, 0)?))?);
            if p < LIKELY {
                break;
            }
            token = best as u32;
            out.push(token);
        }
        (d.seq.joined, d.seq.tentative) = (false, false);
        d.seq.hold(o, false);
        // The first pair is real, since `last` is part of the text. The others were guesses.
        d.seq.undo(o, tokens)?;
        Ok(out)
    }
}

/// One text of a pass over several.
pub struct Part<'a, C: Compute, M: Decoder<C>> {
    pub text: &'a mut Text<C, M>,
    pub ids: &'a [u32],
    /// After how many of the last `ids` the scores are wanted. With more than one, the text can go back to any of them.
    pub scores: usize,
}
impl<C: Compute, M: Decoder<C>> Text<C, M> {
    /// Reads tokens into several texts in one pass. The scores that each wants, in the order of its text, where the model
    /// computes. An error loses all of these texts.
    pub fn read_together(on: &mut [Part<C, M>]) -> Result<Vec<Vec<C::Row>>> {
        let Some(first) = on.first() else {
            return Ok(vec![]);
        };
        let model = first.text.model.clone();
        if on.iter().any(|p| !Rc::ptr_eq(&p.text.model, &model)) {
            return Err(io::Error::other("texts of different models in one pass"));
        }
        if on.iter().any(|p| p.scores > p.ids.len()) {
            return Err(io::Error::other("scores of tokens that are not in the pass"));
        }
        on.iter_mut().for_each(|p| p.text.seq.tentative = p.scores > 1);
        let mut seqs: Vec<_> = on.iter_mut().map(|p| (&mut p.text.seq, p.ids)).collect();
        let hidden = model.read(&mut seqs)?;
        let (o, mut at, mut wanted) = (model.compute(), 0, vec![]);
        let known = if model.drafting().is_some() && on.iter().any(|p| p.text.draft.is_some()) { model.noted(&hidden)? } else { hidden.clone() };
        for p in on.iter_mut() {
            let n = p.ids.len();
            if let (Some(d), Some(net)) = (p.text.draft.as_mut().filter(|d| d.live), model.drafting()) {
                let mut step = || -> Result<()> {
                    d.known.push_back((o.part(&known, at * net.width(), n * net.width())?, n));
                    let text = p.text.seq.text();
                    if p.scores == 0 {
                        d.follow(o, net, text)?;
                    } else if p.scores == 1 && d.known.len() > WAIT {
                        d.commit(o, net, text, text.len() - 1)?;
                    }
                    Ok(())
                };
                if let Err(e) = step() {
                    if e.kind() == io::ErrorKind::OutOfMemory {
                        let _ = model.room(192 << 20);
                        d.live = false;
                        d.known.clear();
                    } else {
                        return Err(e);
                    }
                }
            }
            at += n;
            wanted.extend(at - p.scores..at);
        }
        // Rows next to each other go through the head together.
        let mut scores = VecDeque::with_capacity(wanted.len());
        for run in wanted.chunk_by(|a, b| a + 1 == *b) {
            let all = o.within("output", || model.scores(&hidden, run[0], run.len()))?;
            if run.len() == 1 {
                scores.push_back(all);
                continue;
            }
            for i in 0..run.len() {
                scores.push_back(o.part(&all, i * model.vocab(), model.vocab())?);
            }
        }
        Ok(on.iter().map(|p| scores.drain(..p.scores).collect()).collect())
    }

    /// `n` texts whose keys and values grow as they are read, up to `limit` bytes together with the rest of their state, but
    /// always one whole context.
    pub fn group(model: Rc<M>, options: Options, n: usize, limit: usize) -> Result<Vec<Self>> {
        let o = model.compute();
        // The parts of the state that do not grow, measured. Experts have filled the memory by now, and what other programs and the
        // driver take since then comes out of the reserve, so they give way to this one too.
        model.room(model.sequence_bytes(FIRST.min(options.context)))?;
        let before = o.taken();
        let seq = model.sequence(FIRST.min(options.context))?;
        let fixed = (o.taken() - before).saturating_sub(model.sequence_bytes(seq.held()));
        drop(seq);
        let net = model.drafting().filter(|_| options.drafts > 0);
        let size = |tokens| fixed + model.sequence_bytes(tokens) + net.map_or(0, |net| net.sequence_bytes(tokens));
        let min_empty = n * size(FIRST.min(options.context));
        let least = size(options.context) + (n - 1) * size(FIRST.min(options.context));
        model.room(n * size(FIRST))?;
        // A positive `limit` is a hard physical VRAM budget; only `limit == 0` falls back to one full context.
        let share_limit = if limit == 0 { least } else { limit.max(min_empty) };
        let share = Rc::new(Share { limit: share_limit, used: Cell::new(0), fixed });
        let one = |_| {
            let share = Some((share.clone(), 0));
            let draft = net.map(|net| Draft::new(o, net, &options, 1)).transpose()?;
            let mut text = Self::with(model.clone(), options, model.sequence(1)?, draft, share);
            text.clear()?;
            Ok(text)
        };
        (0..n).map(one).collect()
    }
    /// What the text takes with caches for `tokens` and so many marks.
    fn bytes(&self, share: &Share, tokens: u32, marks: usize) -> usize {
        let net = self.model.drafting().filter(|_| self.draft.is_some());
        let (own, marked) = net.map_or((0, 0), |net| (net.sequence_bytes(tokens), net.marked_bytes()));
        self.model.sequence_bytes(tokens) + own + (1 + marks) * share.fixed + marks * (self.model.marked_bytes() + marked)
    }
    /// Takes `bytes` in all of the shared memory, if the others leave so much.
    fn take(&mut self, bytes: usize) -> Result<bool> {
        let Some((share, mine)) = &mut self.share else { return Ok(true) };
        let others = share.used.get() - *mine;
        if bytes > *mine {
            if others + bytes > share.limit {
                return Ok(false);
            }
            self.model.room(bytes - *mine)?;
        }
        share.used.set(others + bytes);
        *mine = bytes;
        Ok(true)
    }
    fn reserve(&mut self, tokens: u32) -> Result<()> {
        let o = self.model.compute();
        self.draft.as_mut().map_or(Ok(()), |d| d.seq.reserve(o, tokens))?;
        self.seq.reserve(o, tokens)
    }
    /// Room for `tokens` in all. False when the texts that share the memory have too much of it.
    pub fn room(&mut self, tokens: usize) -> Result<bool> {
        let tokens = u32::try_from(tokens).unwrap_or(u32::MAX);
        if tokens <= self.seq.held() {
            return Ok(true);
        }
        let Some(share) = self.share.as_ref().filter(|_| tokens <= self.seq.capacity()).map(|s| s.0.clone()) else {
            return Err(io::Error::other("the text is full"));
        };
        loop {
            let fillage_pct = share.used.get().saturating_mul(100) / share.limit.max(1);
            for size in sizes(tokens, self.seq.capacity(), fillage_pct) {
                if !self.take(self.bytes(&share, size, self.marks.len()))? {
                    continue;
                }
                match self.reserve(size) {
                    // Other programs can have the memory that the share still allows. Less may fit, or another text can go.
                    Err(e) if e.kind() == io::ErrorKind::OutOfMemory => {
                        self.take(self.bytes(&share, self.seq.held(), self.marks.len()))?;
                    }
                    done => return done.map(|()| true),
                }
            }
            // The text itself is worth more than places to go back to.
            if !self.drop_mark() {
                return Ok(false);
            }
        }
    }
    /// All that it takes to go on with this text later. None if that cannot be saved.
    pub fn save(&mut self) -> Result<Option<Saved>> {
        let (model, mut places) = (self.model.clone(), vec![]);
        let o = model.compute();
        let Some(state) = self.seq.save(o)? else { return Ok(None) };
        for (m, draft) in &mut self.marks {
            let draft = match draft {
                Some(d) => Some((d.mark.tokens, d.mark.save(o)?, waiting(o, &d.known)?)),
                None => None,
            };
            places.push(Place { tokens: m.tokens, layers: m.save(o)?, draft });
        }
        let draft = match self.draft.as_mut().filter(|d| d.live) {
            Some(d) => d.seq.save(o)?.map(|s| Ok::<_, io::Error>((s, waiting(o, &d.known)?))).transpose()?,
            None => None,
        };
        Ok(Some(Saved { state, places, draft }))
    }
    /// Goes on with the first `tokens` of a saved text, as many as `Saved::shared` says. The text must be empty and have room
    /// for them. After an error it is empty.
    pub fn load(&mut self, s: &Saved, tokens: usize) -> Result<()> {
        let done = self.bring(s, tokens);
        if done.is_err() {
            self.clear()?;
        } else if tokens.is_multiple_of(self.seq.stride) {
            // Another try may begin here too. It can do without.
            let _ = self.mark();
        }
        done
    }
    fn bring(&mut self, s: &Saved, tokens: usize) -> Result<()> {
        let model = self.model.clone();
        let o = model.compute();
        let place = s.places.iter().find(|p| p.tokens == tokens).filter(|_| tokens < s.state.text.len());
        self.seq.load(o, &s.state, tokens, place.map(|p| &p.layers))?;
        let Some(d) = &mut self.draft else { return Ok(()) };
        let known = match (&s.draft, place) {
            (Some((state, known)), None) => {
                d.seq.load(o, state, state.text.len(), None)?;
                Some(known)
            }
            (Some((state, _)), Some(Place { draft: Some((tokens, layers, known)), .. })) => {
                d.seq.load(o, state, *tokens, Some(layers))?;
                Some(known)
            }
            _ => None,
        };
        d.live = known.is_some();
        d.known = known.into_iter().flatten().map(|(rows, n)| Ok((o.row(rows)?, *n))).collect::<Result<_>>()?;
        Ok(())
    }
    /// Where a prompt of `n` tokens is worth a mark, for the next turn or another try.
    pub fn place(&self, n: usize) -> usize {
        n.saturating_sub(1) / self.seq.stride * self.seq.stride
    }
}
impl<C: Compute, M: Decoder<C>> Drop for Text<C, M> {
    fn drop(&mut self) {
        if let Some((share, mine)) = &self.share {
            share.used.set(share.used.get() - mine);
        }
    }
}

impl<C: Compute, M: Decoder<C>> Forks for Text<C, M> {
    fn fork(&self) -> Self {
        Self::new(self.model.clone(), self.options).expect("room for another sequence")
    }
    fn before_forks(&mut self, _: usize) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_draft_is_as_long_as_it_pays() {
        let mut c = Costs::new();
        assert_eq!(c.best([0.9, 0.2, 0.9].into_iter()), 1);
        for i in 0..90 {
            let n = [1, 4, 8][i % 3];
            c.took(n, 2, 0.02 + 0.005 * n as f64);
        }
        // About 48 tokens a second, and one more takes 5 ms: worth it from 0.24 on.
        assert_eq!(c.best([0.9, 0.8, 0.5, 0.6, 0.9].into_iter()), 3);
        assert_eq!((c.best([1.0; 8].into_iter()), c.best(std::iter::empty())), (8, 0));
    }
    #[test]
    fn a_text_that_fills_the_memory_grows_rarely() {
        // Another text leaves room for 90000 tokens.
        let (limit, mut held, mut moves) = (90000, 0, 0);
        for tokens in 80034.. {
            if tokens > held {
                let Some(new) = sizes(tokens, 200000, 0).find(|&n| n <= limit) else { break };
                assert!(new >= tokens);
                (held, moves) = (new, moves + 1);
            }
        }
        assert!(held > limit - 2 * FIRST && moves < 12, "{held} tokens after {moves} moves");
        assert_eq!(sizes(80000, 200000, 0).next(), Some(100096));
        assert!(sizes(80000, 200000, 60).next().unwrap() < 90000, "mid fillage trims slack");
        assert!(sizes(80000, 200000, 80).next().unwrap() <= 80000 + 2 * FIRST, "high fillage avoids over-allocation");
        assert!(sizes(199990, 200000, 0).chain(sizes(200000, 200000, 80)).all(|n| n == 200000), "a whole context always fits");
    }
    #[test]
    fn a_network_has_to_pay_off() {
        for (with, without) in [(0.03, 0.02), (0.03, 0.01)] {
            let mut c = Costs::new();
            let on = (0..960).filter(|_| {
                let on = c.next();
                // Two tokens a pass, though never the same number twice in a row.
                if on { c.took(4, 1 + 2 * (c.step % 2), with) } else { c.took(0, 1, without) }
                on
            }).count();
            assert!(if with < 2.0 * without { on > 900 } else { on < 140 }, "{on} passes");
        }
    }
    #[test]
    fn the_likeliest_token() {
        assert_eq!(likeliest(&[1.0]), (0, 1.0));
        let (i, p) = likeliest(&[0.0, 2.0, 2.0, -50.0]);
        assert!(i == 1 && (p - 1.0 / (2.0 + (-2f32).exp())).abs() < 1e-6);
    }
}
