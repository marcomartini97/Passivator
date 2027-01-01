//! Continuous batching: requests wait for an idle sequence, share the passes that read prompts, and decode together. The
//! thread that owns the model calls `tick` for as long as there is work.
use super::{
    Model,
    session::Counts,
    shelf::{Saved, Shelf},
};
use std::{
    collections::VecDeque,
    io::{self, Result},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

/// Several sequences on the same weights.
pub trait Batch: Model + Sized {
    /// How a reply chooses its tokens.
    type Choice;
    /// What a prompt has beside its tokens, such as images.
    type Extra: Default;
    /// One pass. The next tokens of each part that has a choice, at least one and at most `most`. More than one come from a
    /// draft, and none follows one that `ends` the reply. The text then has all of them but the last. An error loses all of
    /// these sequences.
    fn pass(on: &mut [Turn<Self>]) -> Result<Vec<Vec<u32>>>;
    /// The most tokens of a draft that it can make.
    fn ahead(&self) -> usize {
        0
    }
    /// Whether this token ends a reply.
    fn ends(&self, token: u32) -> bool;
    /// The most rows of a pass that decodes.
    fn rows(&self) -> usize {
        usize::MAX
    }
    /// A single prompt can sometimes produce its first choice in a larger
    /// pass than a batch of replies.
    fn first_rows(&self) -> usize {
        self.rows()
    }
    /// The most tokens of prompts in a pass while others decode, who wait for it.
    fn beside(&self) -> usize {
        self.chunk()
    }
    /// How many tokens at the start of a prompt it can keep.
    fn known(&self, prompt: &[u32], _: &Self::Extra) -> usize {
        self.reusable(prompt)
    }
    /// It will read the rest of this prompt.
    fn look(&mut self, _prompt: &[u32], _: &Self::Extra) -> Result<()> {
        Ok(())
    }
    /// A request starts that will have `most` tokens in all.
    fn begin(&mut self, _most: usize) -> Result<()> {
        Ok(())
    }
    /// Memory for `tokens` in all. False when others have to give up theirs first.
    fn room(&mut self, _tokens: usize) -> Result<bool> {
        Ok(true)
    }
    /// Its drafts so far.
    fn counts(&self) -> Counts {
        Counts::default()
    }
    /// How much of a prompt of `n` tokens to read before `mark`. The few tokens after it are read with those of replies.
    fn place(&self, n: usize) -> usize {
        n - 1
    }
    /// Remembers this place of the text.
    fn mark(&mut self) -> Result<()> {
        Ok(())
    }
    /// A prompt begins with `n` tokens that other chats are likely to begin with too. Where to `mark` it for them, or 0.
    fn opening(&mut self, _n: usize) -> usize {
        0
    }
    /// The same as `mark` inside a long prompt, for another one that differs only near its end. Not if this place cannot have one.
    fn early(&mut self) -> Result<()> {
        Ok(())
    }
    /// About how many bytes `save` takes.
    fn size(&self) -> usize {
        0
    }
    /// The text, to go on with it after it lost its place. None if this model cannot do that.
    fn save(&mut self) -> Result<Option<Saved>> {
        Ok(None)
    }
    /// How many tokens at the start of a prompt a saved text can give.
    fn saved(s: &Saved, prompt: &[u32], _: &Self::Extra) -> usize {
        s.shared(prompt, &[])
    }
    /// So many tokens of a saved text come to this one, which is empty and has room for them. After an error it is empty.
    fn load(&mut self, _: &Saved, _tokens: usize) -> Result<()> {
        Err(io::Error::other("this model cannot load a text"))
    }
}
/// The part of a sequence in a pass.
pub struct Turn<'a, M: Batch> {
    pub model: &'a mut M,
    pub ids: &'a [u32],
    pub choice: Option<&'a mut M::Choice>,
    /// The most tokens that it may choose.
    pub most: usize,
}

/// Hears what happens to a request.
pub trait Writer {
    /// It has a sequence, which knows the first `cached` tokens of the prompt.
    fn start(&mut self, _cached: usize) {}
    /// The next token of the reply. `ends`: the model ends it with this one. False ends it too.
    fn token(&mut self, id: u32, ends: bool) -> bool;
    fn end(self, how: Result<End>);
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct End {
    /// Tokens of the reply, with the one that ended it.
    pub tokens: usize,
    /// Whether the model or the writer ended it, before any limit.
    pub stopped: bool,
}

pub struct Request<M: Batch, W> {
    /// Whose tokens these are: one owner never continues the text of another.
    pub owner: u64,
    pub prompt: Vec<u32>,
    /// Tokens at its start that other chats may share, such as instructions and functions. 0 if that is not known.
    pub opening: usize,
    pub extra: M::Extra,
    /// The most tokens of the reply.
    pub max: usize,
    /// Whether drafts may help.
    pub drafts: bool,
    /// Whether to read all of the prompt, even what is known.
    pub cold: bool,
    pub choice: M::Choice,
    pub writer: W,
    pub cancel: Arc<AtomicBool>,
}

/// A sequence, whose text it holds and when it last answered.
struct Slot<M> {
    model: M,
    owner: Option<u64>,
    used: u64,
    busy: bool,
    /// Somebody else has it, and not a request.
    lent: bool,
}
/// A request that has a slot. It reads `r.prompt` up to `place` in shared passes, and is then one of the replies.
struct Job<M: Batch, W> {
    r: Request<M, W>,
    slot: usize,
    /// Place in the order of arrival.
    order: u64,
    place: usize,
    /// Where the pass ends that reads the opening, or 0.
    opening: usize,
    /// Whether there is a mark near the end of the prompt.
    early: bool,
    /// Whether the slot has memory for the prompt.
    backed: bool,
    /// Tokens of the reply so far.
    n: usize,
    /// To read before the next token.
    next: Vec<u32>,
}

/// The mark near the end of a long prompt is at least so many tokens before it, if it can be.
const EARLY: usize = if cfg!(test) { 2 } else { 512 };

/// Tokens and the time that their passes took.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Work {
    pub tokens: u64,
    pub time: Duration,
}

pub struct Sched<M: Batch, W> {
    slots: Vec<Slot<M>>,
    /// Texts that had to make room.
    shelf: Shelf,
    waiting: VecDeque<Request<M, W>>,
    reading: Vec<Job<M, W>>,
    active: Vec<Job<M, W>>,
    /// Time that the replies get before the next prompt pass.
    owed: Duration,
    clock: u64,
    read: Work,
    written: Work,
}

/// The idle slot (`None`: busy) for `owner`, from each one's owner, the prompt tokens it would save and when it last answered:
/// the one that saves the most, else the least recently used, so other conversations keep their texts.
fn pick(idle: &[Option<(Option<u64>, usize, u64)>], owner: u64) -> Option<usize> {
    let known = |(i, s): (usize, &Option<_>)| s.map(|(o, reuse, used)| (i, if o == Some(owner) { reuse } else { 0 }, used));
    idle.iter().enumerate().filter_map(known).max_by(|a, b| a.1.cmp(&b.1).then(b.2.cmp(&a.2))).map(|(i, ..)| i)
}
/// The waiting request, by its owner, that goes next: the first of the one with the fewest `running`.
fn turn(waiting: impl Iterator<Item = u64>, running: impl Fn(u64) -> usize) -> Option<usize> {
    waiting.enumerate().min_by_key(|&(_, o)| running(o)).map(|(i, _)| i)
}
/// Divides `most` tokens so that who wants less than an equal part gets all of it.
fn shares(wants: &[usize], most: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..wants.len()).collect();
    order.sort_by_key(|&i| wants[i]);
    let (mut left, mut out) = (most, vec![0; wants.len()]);
    for (k, &i) in order.iter().enumerate() {
        out[i] = wants[i].min(left.div_ceil(wants.len() - k));
        left -= out[i];
    }
    out
}

impl<M: Batch, W: Writer> Sched<M, W> {
    pub fn new(models: Vec<M>) -> Self {
        let slots = models.into_iter().map(|model| Slot { model, owner: None, used: 0, busy: false, lent: false }).collect();
        Self { slots, shelf: Shelf::default(), waiting: VecDeque::new(), reading: vec![], active: vec![], owed: Duration::ZERO, clock: 0, read: Work::default(), written: Work::default() }
    }
    /// Texts that have to make room go there.
    pub fn keep_on(mut self, shelf: Shelf) -> Self {
        self.shelf = shelf;
        self
    }
    pub fn push(&mut self, r: Request<M, W>) {
        self.waiting.push_back(r);
    }
    /// Whether no request waits or runs.
    pub fn is_idle(&self) -> bool {
        self.waiting.is_empty() && self.reading.is_empty() && self.active.is_empty()
    }
    /// The part of all tokens that the slots could hold which running requests do.
    pub fn filled(&self) -> f64 {
        let sum = |f: &dyn Fn(&Slot<M>) -> usize| self.slots.iter().map(f).sum::<usize>() as f64;
        sum(&|s| if s.busy { s.model.toks().len() } else { 0 }) / sum(&|s| s.model.ctx()).max(1.0)
    }
    /// What the passes for prompts have read so far, and what those for replies have written.
    pub fn work(&self) -> [Work; 2] {
        [self.read, self.written]
    }
    /// The drafts of all models so far.
    pub fn counts(&self) -> Counts {
        self.slots.iter().fold(Counts::default(), |mut all, s| {
            all += s.model.counts();
            all
        })
    }
    /// Takes an idle slot out of the hands of requests, with an empty text. At least one stays. None: there is no other.
    pub fn lend(&mut self) -> Option<usize> {
        if self.slots.iter().filter(|s| s.lent).count() + 1 >= self.slots.len() {
            return None;
        }
        let idle = self.slots.iter().enumerate().filter(|(_, s)| !s.busy);
        let (slot, _) = idle.min_by_key(|(_, s)| s.used)?;
        self.save(slot);
        let s = &mut self.slots[slot];
        s.model.reset();
        (s.busy, s.lent, s.owner) = (true, true, None);
        Some(slot)
    }
    /// The model of a lent slot, with room for `tokens` in all. None if there is too little memory.
    pub fn lent(&mut self, slot: usize, tokens: usize) -> Result<Option<&mut M>> {
        Ok(if self.room(slot, tokens)? { Some(&mut self.slots[slot].model) } else { None })
    }
    pub fn give_back(&mut self, slot: usize) {
        self.slots[slot].lent = false;
        self.release(slot, true);
    }
    /// One of the models, between two ticks. It must not touch its text.
    pub fn model(&self) -> Option<&M> {
        self.slots.first().map(|s| &s.model)
    }

    /// Lets new requests in, then runs a pass for prompts, if it is their turn, and one for all replies.
    pub fn tick(&mut self) {
        self.admit();
        let mut i = 0;
        while i < self.reading.len() {
            // What a cancelled prompt has read so far stays: another try continues from there.
            if self.reading[i].r.cancel.load(Relaxed) {
                let j = self.reading.remove(i);
                self.over(j, false);
            } else {
                i += 1;
            }
        }
        if !self.reading.is_empty() && (self.active.is_empty() || self.owed.is_zero()) {
            let (t, others) = (Instant::now(), !self.active.is_empty());
            self.read(others);
            self.read.time += t.elapsed();
            // Half as long, so that replies go on but prompts do not take forever.
            self.owed = if others { t.elapsed() / 2 } else { Duration::ZERO };
        }
        let t = Instant::now();
        self.step();
        self.owed = self.owed.saturating_sub(t.elapsed());
    }

    /// Saves the text of a slot, which is about to lose it. Without that it is read again when it is asked for.
    fn save(&mut self, slot: usize) {
        let s = &mut self.slots[slot];
        if let Some(owner) = s.owner.filter(|_| self.shelf.wants(s.model.toks().len(), s.model.size())) && let Ok(Some(saved)) = s.model.save() {
            self.shelf.put(owner, saved);
        }
    }
    fn release(&mut self, slot: usize, reset: bool) {
        self.clock += 1;
        let s = &mut self.slots[slot];
        if reset {
            s.model.reset();
        }
        (s.used, s.busy) = (self.clock, false);
    }
    fn fail(&mut self, j: Job<M, W>, e: io::Error) {
        j.r.writer.end(Err(e));
        self.release(j.slot, true);
    }
    fn over(&mut self, j: Job<M, W>, stopped: bool) {
        j.r.writer.end(Ok(End { tokens: j.n, stopped }));
        self.release(j.slot, false);
    }

    /// Gives waiting requests the idle slots.
    fn admit(&mut self) {
        let gone: Vec<_> = (0..self.waiting.len()).rev().filter(|&i| self.waiting[i].cancel.load(Relaxed)).collect();
        for i in gone {
            self.waiting.remove(i).into_iter().for_each(|r| r.writer.end(Ok(End { tokens: 0, stopped: false })));
        }
        while self.slots.iter().any(|s| !s.busy) {
            let running = |o| self.slots.iter().filter(|s| s.busy && s.owner == Some(o)).count();
            let next = turn(self.waiting.iter().map(|r| r.owner), running);
            let Some(mut r) = next.and_then(|i| self.waiting.remove(i)) else { return };
            let (n, most) = (r.prompt.len(), self.slots[0].model.ctx());
            if n == 0 || n > most {
                let why = format!("a prompt of {n} tokens for a context of {most}");
                r.writer.end(Err(io::Error::new(io::ErrorKind::InvalidInput, why)));
                continue;
            }
            let idle: Vec<_> = self.slots.iter().map(|s| (!s.busy).then(|| (s.owner, if r.cold { 0 } else { s.model.known(&r.prompt, &r.extra) }, s.used))).collect();
            let Some(slot) = pick(&idle, r.owner) else { return };
            let known = |s: &Slot<M>| if s.owner == Some(r.owner) && !r.cold { s.model.known(&r.prompt, &r.extra).min(n - 1) } else { 0 };
            let (mut slot, mut keep) = (slot, known(&self.slots[slot]));
            let saved = if r.cold { 0 } else { self.shelf.best(r.owner, |s| M::saved(s, &r.prompt, &r.extra)) };
            if saved > keep {
                // That text comes to the slot that waited longest. `read` brings it, once it has memory.
                keep = 0;
                let idle = self.slots.iter().enumerate().filter(|(_, s)| !s.busy);
                slot = idle.min_by_key(|(_, s)| s.used).map_or(slot, |(i, _)| i);
            }
            // The most of its text will be gone.
            if keep < self.slots[slot].model.toks().len() / 2 {
                self.save(slot);
            }
            let s = &mut self.slots[slot];
            (s.busy, s.owner) = (true, Some(r.owner));
            if keep == 0 {
                s.model.reset();
            }
            let ready = if keep == 0 { Ok(()) } else { s.model.rewind(keep) }.and_then(|()| s.model.begin((n + r.max).min(most)));
            self.clock += 1;
            r.writer.start(keep.max(saved));
            let opening = s.model.opening(r.opening.min(n - 1));
            let j = Job { place: s.model.place(n), opening, early: false, r, slot, order: self.clock, backed: false, n: 0, next: vec![] };
            match ready {
                Err(e) => self.fail(j, e),
                Ok(()) if j.r.max == 0 => self.over(j, false),
                Ok(()) => self.reading.push(j),
            }
        }
    }

    /// Memory for `tokens` in a slot. Idle texts give theirs first, the one that waited longest before the others.
    fn room(&mut self, slot: usize, tokens: usize) -> Result<bool> {
        while !self.slots[slot].model.room(tokens)? {
            let idle = self.slots.iter().enumerate().filter(|(_, s)| !s.busy && !s.model.toks().is_empty());
            let Some((oldest, _)) = idle.min_by_key(|(_, s)| s.used) else { return Ok(false) };
            self.save(oldest);
            self.slots[oldest].model.reset();
        }
        Ok(true)
    }

    /// One pass over the prompts that have memory, with equal parts for them.
    fn read(&mut self, others: bool) {
        let mut i = 0;
        while let Some(j) = self.reading.get(i) {
            if !j.backed {
                let (slot, n) = (j.slot, j.r.prompt.len());
                let ready = self.room(slot, n).and_then(|ok| {
                    let r = &self.reading[i].r;
                    if ok && !r.cold && self.slots[slot].model.toks().is_empty()
                        && let Some((saved, tokens)) = self.shelf.take(r.owner, 0, |s| M::saved(s, &r.prompt, &r.extra))
                    {
                        // After an error the text is empty, and is read.
                        let _ = self.slots[slot].model.load(&saved, tokens);
                    }
                    if ok { self.slots[slot].model.look(&r.prompt, &r.extra)?; }
                    Ok(ok)
                });
                match ready {
                    Ok(true) => self.reading[i].backed = true,
                    // Those who came later wait as well, or a long prompt would never get its memory.
                    Ok(false) if i > 0 || others => break,
                    Ok(false) => {
                        let j = self.reading.remove(i);
                        self.fail(j, io::Error::new(io::ErrorKind::OutOfMemory, "no VRAM for the K/V of this prompt"));
                        continue;
                    }
                    Err(e) => {
                        let j = self.reading.remove(i);
                        self.fail(j, e);
                        continue;
                    }
                }
            }
            i += 1;
        }
        let mut now: Vec<_> = self.reading.drain(..i).collect();
        let Some(m) = self.model() else { return };
        let most = if others { m.beside().min(m.chunk()) } else { m.chunk() }.max(1);
        let known = |s: &Self, j: &Job<M, W>| s.slots[j.slot].model.toks().len();
        // A short prefix earns no checkpoint. Include it with the final row when
        // the entire remaining prompt fits in the first choice pass.
        let limit = if !others && now.len() == 1 { m.first_rows() } else { m.rows() };
        let wants: Vec<_> = now.iter_mut().map(|j| {
            let at = known(self, j);
            let prefix = j.place.saturating_sub(at);
            let remaining = j.r.prompt.len().saturating_sub(at);
            if prefix < super::text::WORTH && remaining <= most.min(limit) {
                j.place = at;
                0
            } else if at < j.opening && j.opening < j.place {
                j.opening - at
            } else {
                prefix
            }
        }).collect();
        let parts: Vec<_> = now.iter().zip(shares(&wants, most)).map(|(j, n)| known(self, j)..known(self, j) + n).collect();
        let mut on: Vec<_> = self.slots.iter_mut().map(|s| Some(&mut s.model)).collect();
        let mut pass = vec![];
        for (j, part) in now.iter().zip(&parts).filter(|(_, p)| !p.is_empty()) {
            pass.extend(on[j.slot].take().map(|model| Turn { model, ids: &j.r.prompt[part.clone()], choice: None, most: 0 }));
        }
        let read = if pass.is_empty() { Ok(vec![]) } else { M::pass(&mut pass) };
        drop(pass);
        if let Err(ref e) = read && e.kind() == io::ErrorKind::OutOfMemory && now.len() > 1 {
            // Multiple concurrent prompts exhausted VRAM: preempt the newest one and retry the rest next tick.
            let mut rest = now;
            rest.append(&mut self.reading);
            self.reading = rest;
            let keep_slot = self.reading[0].slot;
            if self.preempt(keep_slot) {
                return;
            }
            now = self.reading.drain(..i.min(self.reading.len())).collect();
        }
        if read.is_ok() {
            self.read.tokens += parts.iter().map(|p| p.len() as u64).sum::<u64>();
        }
        let mut rest = vec![];
        for (mut j, part) in now.drain(..).zip(parts) {
            let left = j.place.saturating_sub(part.end);
            if let (Err(e), false) = (&read, part.is_empty()) {
                self.fail(j, io::Error::new(e.kind(), e.to_string()));
            } else if left > 0 {
                // The last pass or two read the end again when only that differs. More marks would take memory from experts.
                let near = !j.early && left <= most + EARLY;
                if !part.is_empty() && (near || part.end == j.opening) {
                    if let Err(e) = self.slots[j.slot].model.early() {
                        self.fail(j, e);
                        continue;
                    }
                    j.early |= near;
                }
                rest.push(j);
            } else {
                // A short part is not worth a mark.
                if part.len() >= super::text::WORTH && let Err(e) = self.slots[j.slot].model.mark() {
                    self.fail(j, e);
                    continue;
                }
                j.next = j.r.prompt[part.end..].to_vec();
                self.active.push(j);
            }
        }
        rest.append(&mut self.reading);
        self.reading = rest;
    }

    /// Takes the memory of the request that came last, which starts again later. False if there is no other than `slot`.
    fn preempt(&mut self, slot: usize) -> bool {
        let last = |v: &[Job<M, W>]| v.iter().enumerate().filter(|(_, j)| j.backed).max_by_key(|(_, j)| j.order).map(|(i, j)| (i, j.order, j.slot));
        let (reads, writes) = (last(&self.reading), last(&self.active));
        let mut j = match (reads, writes) {
            (Some(r), w) if w.is_none_or(|w| r.1 > w.1) => self.reading.remove(r.0),
            (_, Some(w)) if w.2 != slot || self.active.len() > 1 => self.active.remove(w.0),
            _ => return false,
        };
        self.save(j.slot);
        let s = &mut self.slots[j.slot].model;
        if !j.next.is_empty() {
            // The reply so far becomes part of the prompt.
            j.r.prompt = [s.toks(), &j.next].concat();
        }
        s.reset();
        (j.place, j.backed, j.early, j.next) = (s.place(j.r.prompt.len()), false, false, vec![]);
        let at = self.reading.partition_point(|o| o.order < j.order);
        self.reading.insert(at, j);
        true
    }

    /// The next token of all replies.
    fn step(&mut self) {
        for i in (0..self.active.len()).rev() {
            if self.active[i].r.cancel.load(Relaxed) {
                let j = self.active.swap_remove(i);
                self.over(j, false);
            }
        }
        self.active.sort_by_key(|j| j.order);
        let mut i = 0;
        while let Some(j) = self.active.get(i) {
            let slot = j.slot;
            match self.room(slot, self.slots[slot].model.toks().len() + j.next.len()) {
                Ok(true) => i += 1,
                Ok(false) if self.preempt(slot) => {}
                other => {
                    let j = self.active.remove(i);
                    self.fail(j, other.err().unwrap_or_else(|| io::Error::new(io::ErrorKind::OutOfMemory, "no VRAM for the K/V of this reply")));
                }
            }
        }
        let rows = self.model().map_or(1, M::rows);
        let alone = self.active.len() == 1;
        let mut left = std::mem::take(&mut self.active).into_iter().peekable();
        while left.peek().is_some() {
            let (mut group, mut n) = (vec![], 0);
            while let Some(j) = left.next_if(|j| n == 0 || n + j.next.len() <= rows) {
                n += j.next.len();
                group.push(j);
            }
            // The rows that are left go to drafts. A single reply keeps nobody waiting, so its draft can be longer.
            self.decode(group, if alone { usize::MAX } else { rows.saturating_sub(n) });
        }
    }
    /// The most tokens that each may choose, with `spare` rows for drafts.
    fn most(&mut self, group: &[Job<M, W>], spare: usize) -> Vec<usize> {
        let want = |j: &Job<M, W>| {
            let m = &self.slots[j.slot].model;
            let left = m.ctx().saturating_sub(m.toks().len() + j.next.len());
            if !j.r.drafts {
                return 0;
            }
            m.ahead().min(j.r.max.saturating_sub(j.n + 1)).min(left)
        };
        let wants: Vec<_> = group.iter().map(want).collect();
        let mut most = shares(&wants, spare);
        for (j, n) in group.iter().zip(&mut most) {
            let m = &mut self.slots[j.slot].model;
            // A draft is not worth the memory of another text.
            if *n > 0 && !m.room(m.toks().len() + j.next.len() + *n).unwrap_or(false) {
                *n = 0;
            }
            *n += 1;
        }
        most
    }
    fn decode(&mut self, mut group: Vec<Job<M, W>>, spare: usize) {
        // Choosing the first token finishes prefill. Keep that work out of
        // decode timing when no ongoing reply shares this pass.
        let start = Instant::now();
        let most = self.most(&group, spare);
        let mut on: Vec<_> = self.slots.iter_mut().map(|s| Some(&mut s.model)).collect();
        let mut pass = vec![];
        for (j, most) in group.iter_mut().zip(most) {
            pass.extend(on[j.slot].take().map(|model| Turn { model, ids: &j.next, choice: Some(&mut j.r.choice), most }));
        }
        let out = M::pass(&mut pass);
        drop(pass);
        let prefill = group.iter().all(|j| j.n == 0)
            && out.as_ref().is_ok_and(|rows| rows.iter().all(|ids| ids.len() == 1));
        let out = out.and_then(|v| if v.len() == group.len() { Ok(v) } else { Err(io::Error::other("wrong number of batch results")) });
        match out {
            Ok(all) => {
                for (mut j, new) in group.into_iter().zip(all) {
                    let Some(&last) = new.last() else {
                        self.fail(j, io::Error::other("a pass chose no token"));
                        continue;
                    };
                    let m = &mut self.slots[j.slot].model;
                    // Each token is chosen after those before it are read, and the last one is not read.
                    let first = (m.toks().len() + 1).saturating_sub(new.len());
                    let mut over = None;
                    for (read, id) in (first..).zip(new) {
                        j.n += 1;
                        if prefill {
                            self.read.tokens += j.next.len() as u64;
                        } else {
                            self.written.tokens += 1;
                        }
                        let ends = m.ends(id);
                        let stopped = !j.r.writer.token(id, ends) || ends;
                        if stopped || j.n >= j.r.max || read >= m.ctx() {
                            over = Some((stopped, read));
                            break;
                        }
                    }
                    let Some((stopped, read)) = over else {
                        j.next = vec![last];
                        self.active.push(j);
                        continue;
                    };
                    // Tokens of a draft after the end of the reply are not part of the text.
                    let lost = read < m.toks().len() && m.rewind(read).is_err();
                    j.r.writer.end(Ok(End { tokens: j.n, stopped }));
                    self.release(j.slot, lost);
                }
            }
            // These sequences are lost. The queued requests and the prompts being read go on.
            Err(e) => group.into_iter().for_each(|j| self.fail(j, io::Error::new(e.kind(), e.to_string()))),
        }
        if prefill {
            self.read.time += start.elapsed();
        } else {
            self.written.time += start.elapsed();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::Cell, rc::Rc, sync::mpsc::{Receiver, Sender, channel}};

    #[test]
    fn the_owner_with_the_fewest_replies_goes_next() {
        let running = |o| [2, 0, 1][o as usize];
        assert_eq!(turn([0, 2, 1, 1].into_iter(), running), Some(2));
        assert_eq!(turn([0, 0].into_iter(), running), Some(0));
        assert_eq!(turn([].into_iter(), running), None);
    }
    #[test]
    fn pick_most_reuse_else_least_recent() {
        assert_eq!(pick(&[Some((Some(7), 2, 5)), Some((Some(7), 3, 1)), None], 7), Some(1));
        // The text of another owner is worth nothing: the oldest is replaced.
        assert_eq!(pick(&[Some((Some(7), 2, 5)), Some((Some(8), 3, 1))], 9), Some(1));
        assert_eq!(pick(&[Some((Some(7), 0, 5)), Some((None, 0, 0)), Some((Some(7), 0, 3))], 7), Some(1));
        assert_eq!(pick(&[None, None], 7), None);
    }
    #[test]
    fn short_prompts_get_all_they_want() {
        assert_eq!(shares(&[100, 3, 100], 23), [10, 3, 10]);
        assert_eq!(shares(&[5, 0, 6], 100), [5, 0, 6]);
        assert_eq!(shares(&[9, 9, 9], 2), [1, 1, 0]);
        assert!(shares(&[], 4).is_empty());
    }

    /// The next token is the sum of all so far, modulo 97. Token 90 cannot be read, and 95 ends a reply. All texts together
    /// have room for `free` more tokens.
    struct Sum {
        toks: Vec<u32>,
        held: usize,
        read: usize,
        free: Rc<Cell<usize>>,
        /// The most tokens of a draft. Those at places that 5 divides are wrong.
        ahead: usize,
        passes: usize,
        /// Where `early` was called.
        early: Vec<usize>,
    }
    impl Model for Sum {
        fn toks(&self) -> &[u32] {
            &self.toks
        }
        fn ctx(&self) -> usize {
            40
        }
        fn chunk(&self) -> usize {
            6
        }
        fn reset(&mut self) {
            self.toks.clear();
            self.free.set(self.free.get() + std::mem::take(&mut self.held));
        }
        fn rewind(&mut self, n: usize) -> Result<()> {
            self.toks.truncate(n);
            Ok(())
        }
        fn read(&mut self, _: &[u32]) -> Result<Vec<f32>> {
            unreachable!()
        }
        fn step(&mut self, _: u32) -> Result<Vec<f32>> {
            unreachable!()
        }
    }
    impl Batch for Sum {
        type Choice = ();
        type Extra = ();
        fn pass(on: &mut [Turn<Self>]) -> Result<Vec<Vec<u32>>> {
            let ahead = |t: &Turn<Self>| if t.choice.is_some() { t.most - 1 } else { 0 };
            let rows: usize = on.iter().map(|t| t.ids.len() + if on.len() == 1 { 0 } else { ahead(t) }).sum();
            assert!(on.iter().all(|t| !t.ids.is_empty() && t.choice.is_some() == on[0].choice.is_some()));
            assert!(rows <= if on[0].choice.is_some() && on.len() > 1 { 3 } else { 6 });
            if on.iter().any(|t| t.ids.contains(&90)) {
                return Err(io::Error::other("token 90"));
            }
            let each = |t: &mut Turn<Self>| {
                t.model.read += t.ids.len();
                t.model.passes += 1;
                t.model.toks.extend(t.ids);
                assert!(t.model.toks.len() + ahead(t) <= t.model.held);
                let mut out = vec![];
                while t.choice.is_some() {
                    out.push(t.model.toks.iter().sum::<u32>() % 97);
                    let (right, last) = (!t.model.toks.len().is_multiple_of(5), out[out.len() - 1]);
                    if out.len() == t.most || !right || last == 95 || last == 90 {
                        break;
                    }
                    t.model.toks.push(last);
                }
                out
            };
            Ok(on.iter_mut().map(each).collect())
        }
        fn ends(&self, token: u32) -> bool {
            token == 95
        }
        fn ahead(&self) -> usize {
            self.ahead
        }
        fn rows(&self) -> usize {
            3
        }
        fn first_rows(&self) -> usize {
            self.chunk()
        }
        fn room(&mut self, tokens: usize) -> Result<bool> {
            let more = tokens.saturating_sub(self.held);
            let fits = more <= self.free.get();
            if fits {
                self.free.set(self.free.get() - more);
                self.held += more;
            }
            Ok(fits)
        }
        fn opening(&mut self, n: usize) -> usize {
            n
        }
        fn early(&mut self) -> Result<()> {
            self.early.push(self.toks.len());
            Ok(())
        }
        fn save(&mut self) -> Result<Option<Saved>> {
            Ok(Some(crate::engine::shelf::tests::text(&self.toks, 10)))
        }
        fn load(&mut self, s: &Saved, tokens: usize) -> Result<()> {
            assert!(self.toks.is_empty() && tokens <= self.held);
            // Texts that begin with 49 are damaged.
            if s.state.text[0] == 49 {
                return Err(io::Error::other("damaged"));
            }
            self.toks = s.state.text[..tokens].to_vec();
            Ok(())
        }
    }

    enum Heard {
        Start(usize),
        Token(u32),
        End(Result<End>),
    }
    impl Writer for Sender<Heard> {
        fn start(&mut self, cached: usize) {
            let _ = self.send(Heard::Start(cached));
        }
        fn token(&mut self, id: u32, ends: bool) -> bool {
            ends || self.send(Heard::Token(id)).is_ok()
        }
        fn end(self, how: Result<End>) {
            let _ = self.send(Heard::End(how));
        }
    }
    type Server = Sched<Sum, Sender<Heard>>;
    fn server(slots: usize, free: usize) -> Server {
        let free = Rc::new(Cell::new(free));
        Sched::new((0..slots).map(|_| Sum { toks: vec![], held: 0, read: 0, free: free.clone(), ahead: 0, passes: 0, early: vec![] }).collect())
    }
    fn ask(s: &mut Server, owner: u64, prompt: &[u32], max: usize) -> (Receiver<Heard>, Arc<AtomicBool>) {
        let (writer, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        s.push(Request { owner, prompt: prompt.to_vec(), opening: 0, extra: Default::default(), max, drafts: true, cold: false, choice: (), writer, cancel: cancel.clone() });
        (rx, cancel)
    }
    fn finish(s: &mut Server) {
        for _ in 0..1000 {
            if s.is_idle() {
                return;
            }
            s.tick();
        }
        panic!("never idle");
    }
    /// The tokens, the prompt tokens saved, and how it ended.
    fn reply(rx: &Receiver<Heard>) -> (Vec<u32>, usize, std::result::Result<(usize, bool), String>) {
        let (mut toks, mut saved) = (vec![], 0);
        for e in rx.iter() {
            match e {
                Heard::Token(t) => toks.push(t),
                Heard::Start(n) => saved = n,
                Heard::End(e) => return (toks, saved, e.map(|e| (e.tokens, e.stopped)).map_err(|e| e.to_string())),
            }
        }
        panic!("the reply never ended")
    }
    /// What a request gets when it is the only one.
    fn alone(prompt: &[u32], max: usize) -> (Vec<u32>, usize, std::result::Result<(usize, bool), String>) {
        let mut all = prompt.to_vec();
        for n in 1..=max {
            match all.iter().sum::<u32>() % 97 {
                95 => return (all.split_off(prompt.len()), 0, Ok((n, true))),
                t => all.push(t),
            }
        }
        (all.split_off(prompt.len()), 0, Ok((max, false)))
    }

    #[test]
    fn short_prompt_and_first_choice_share_a_pass() {
        let mut s = server(1, 40);
        let (_rx, _) = ask(&mut s, 0, &[1, 2, 3], 1);
        finish(&mut s);
        assert_eq!(s.slots[0].model.passes, 1);
        assert_eq!(s.slots[0].model.toks, [1, 2, 3]);
        assert_eq!(s.work().map(|w| w.tokens), [3, 0]);
    }

    #[test]
    fn first_choice_respects_the_prompt_chunk_limit() {
        for (n, passes) in [(6, 1), (7, 2)] {
            let mut s = server(1, 40);
            let prompt = vec![2; n];
            let (rx, _) = ask(&mut s, 0, &prompt, 1);
            finish(&mut s);
            assert_eq!(s.slots[0].model.passes, passes);
            assert_eq!(s.slots[0].model.toks, prompt);
            assert_eq!(s.work().map(|w| w.tokens), [n as u64, 0]);
            drop(rx);
        }
    }

    #[test]
    fn long_prompts_get_marks_where_others_may_part() {
        // Chunks have 6 tokens. The opening ends a pass, and so does the place near the end.
        for (n, opening, marks) in [(30, 0, &[24][..]), (32, 0, &[24]), (30, 9, &[9, 21]), (5, 0, &[]), (30, 29, &[24])] {
            let mut s = server(1, 40);
            let (writer, rx) = channel();
            let prompt = vec![1; n];
            s.push(Request { owner: 1, prompt: prompt.clone(), opening, extra: (), max: 2, drafts: true, cold: false, choice: (), writer, cancel: Default::default() });
            finish(&mut s);
            assert_eq!(reply(&rx).0, alone(&prompt, 2).0);
            assert_eq!(s.slots[0].model.early, marks, "{n} {opening}");
        }
    }

    #[test]
    fn a_text_that_made_room_comes_back() {
        let on = || server(1, 40).keep_on(Shelf::new(crate::engine::shelf::Limits { ram: 1000, files: None }));
        for (first, back) in [(1, 11), (49, 11)] {
            let mut s = on();
            let mut long: Vec<u32> = (0..10).map(|i| first + i % 2).collect();
            let (rx, _) = ask(&mut s, 1, &long, 2);
            finish(&mut s);
            long.extend(reply(&rx).0);
            // Another conversation takes the only slot, and another user asks for the first one.
            for (owner, prompt) in [(1, vec![3; 12]), (2, long.clone())] {
                let (rx, _) = ask(&mut s, owner, &prompt, 1);
                finish(&mut s);
                assert_eq!(reply(&rx).1, 0);
            }
            let before = s.slots[0].model.read;
            let (rx, _) = ask(&mut s, 1, &long, 3);
            finish(&mut s);
            let got = reply(&rx);
            assert_eq!((&got.0, got.1), (&alone(&long, 3).0, back));
            // The last token of the prompt and two of the reply. A damaged text is read again.
            assert_eq!(s.slots[0].model.read - before, if first == 49 { 14 } else { 3 });
        }
    }
    #[test]
    fn requests_that_share_slots_get_the_replies_they_get_alone() {
        let prompts: Vec<Vec<u32>> = (1..=9u32).map(|i| (0..3 * i).map(|k| (k * i + 1) % 50).collect()).collect();
        // With little memory requests wait for each other, and some have to start again.
        for (slots, free, ram) in [(1, 40, 0), (4, 160, 0), (4, 44, 0), (9, 60, 0), (1, 40, 99), (4, 44, 30), (9, 60, 999)] {
            let mut s = server(slots, free).keep_on(Shelf::new(crate::engine::shelf::Limits { ram, files: None }));
            let all: Vec<_> = prompts.iter().enumerate().map(|(i, p)| ask(&mut s, i as u64 % 3, p, 12).0).collect();
            finish(&mut s);
            for (rx, p) in all.iter().zip(&prompts) {
                let got = reply(rx);
                assert_eq!((got.0, got.2), (alone(p, 12).0, alone(p, 12).2), "{slots} {free} {ram}");
            }
        }
    }
    #[test]
    fn drafts_change_only_the_number_of_passes() {
        let prompts: Vec<Vec<u32>> = (1..=6u32).map(|i| (0..2 * i).map(|k| (k * i + 1) % 50).collect()).collect();
        for (slots, free) in [(1, 40), (2, 80), (4, 60)] {
            let passes = [0, 1, 4].map(|ahead| {
                let mut s = server(slots, free);
                s.slots.iter_mut().for_each(|s| s.model.ahead = ahead);
                let all: Vec<_> = prompts.iter().enumerate().map(|(i, p)| ask(&mut s, i as u64, p, 9 + i).0).collect();
                finish(&mut s);
                for (i, (rx, p)) in all.iter().zip(&prompts).enumerate() {
                    let (got, want) = (reply(rx), alone(p, 9 + i));
                    assert_eq!((got.0, got.2), (want.0, want.2), "{slots} {free} {ahead}");
                }
                s.slots.iter().map(|s| s.model.passes).sum::<usize>()
            });
            assert!(passes[1] < passes[0] && passes[2] <= passes[1], "{passes:?}");
        }
    }
    /// The writer ends a reply inside a draft, as a stop string does. The next turn goes on from there.
    #[test]
    fn a_reply_that_ends_inside_a_draft_leaves_no_more_text() {
        struct Two(Sender<Heard>, usize);
        impl Writer for Two {
            fn token(&mut self, id: u32, _: bool) -> bool {
                self.1 += 1;
                self.0.send(Heard::Token(id)).is_ok() && self.1 < 2
            }
            fn end(self, how: Result<End>) {
                let _ = self.0.send(Heard::End(how));
            }
        }
        let free = Rc::new(Cell::new(40));
        let mut s = Sched::new(vec![Sum { toks: vec![], held: 0, read: 0, free, ahead: 4, passes: 0, early: vec![] }]);
        let (tx, rx) = channel();
        let prompt = vec![1, 2, 3, 4, 5, 6];
        s.push(Request { owner: 1, prompt: prompt.clone(), opening: 0, extra: (), max: 20, drafts: true, cold: false, choice: (), writer: Two(tx, 0), cancel: Default::default() });
        while !s.is_idle() {
            s.tick();
        }
        let got = reply(&rx);
        assert_eq!((&got.0, got.2), (&alone(&prompt, 2).0, Ok((2, true))));
        assert_eq!(s.model().unwrap().toks, [&prompt[..], &got.0[..1]].concat());
    }
    #[test]
    fn a_next_turn_reads_only_what_is_new_and_only_its_owner_may() {
        let mut s = server(1, 40);
        let (rx, _) = ask(&mut s, 1, &[1, 2, 3, 4], 3);
        finish(&mut s);
        let next = [&[1, 2, 3, 4], &reply(&rx).0[..], &[5]].concat();
        let (rx, _) = ask(&mut s, 1, &next, 2);
        finish(&mut s);
        // The last token of the reply was chosen but never read.
        assert_eq!(reply(&rx), (alone(&next, 2).0, 6, Ok((2, false))));
        assert_eq!(s.model().unwrap().read, 6 + 2 + 1);
        let (rx, _) = ask(&mut s, 2, &next, 2);
        finish(&mut s);
        assert_eq!(reply(&rx).1, 0);
        // The same prompt again still reads its last token.
        let (rx, _) = ask(&mut s, 2, &next, 2);
        finish(&mut s);
        assert_eq!(reply(&rx), (alone(&next, 2).0, next.len() - 1, Ok((2, false))));
    }
    #[test]
    fn failures_limits_and_cancels_stay_with_their_request() {
        let mut s = server(2, 80);
        let good = ask(&mut s, 1, &[1, 2, 3, 4, 5, 6, 7], 6).0;
        let (empty, long) = (ask(&mut s, 3, &[], 1).0, ask(&mut s, 3, &[1; 41], 1).0);
        let full = ask(&mut s, 4, &[1; 38], 100).0;
        let none = ask(&mut s, 5, &[1], 0).0;
        let ends = ask(&mut s, 6, &[48, 47], 9).0;
        let (gone, cancel) = ask(&mut s, 7, &[1; 30], 100);
        cancel.store(true, Relaxed);
        finish(&mut s);
        assert_eq!(reply(&good), alone(&[1, 2, 3, 4, 5, 6, 7], 6));
        assert!(reply(&empty).2.is_err() && reply(&long).2.is_err());
        assert_eq!(reply(&full).2, Ok((3, false)), "the context is full");
        assert_eq!(reply(&none), (vec![], 0, Ok((0, false))));
        assert_eq!(reply(&ends), (vec![], 0, Ok((1, true))));
        assert_eq!(reply(&gone).0, []);
        // A prompt that cannot be read takes those of its pass with it, and nothing else.
        let good = ask(&mut s, 1, &[1, 2, 3], 6).0;
        s.tick();
        let bad = ask(&mut s, 2, &[1, 2, 3, 90, 1], 6).0;
        finish(&mut s);
        assert_eq!(reply(&bad).2, Err("token 90".into()));
        assert_eq!(reply(&good), alone(&[1, 2, 3], 6));
        // Who no longer listens makes room.
        let (rx, _) = ask(&mut s, 1, &[1, 1], 38);
        drop(rx);
        s.tick();
        assert!(s.is_idle());
    }
}
