//! The model's side of the server: the thread that owns the models takes requests from the connections and runs them together.
use super::{
    metrics::{Metrics, Ticket},
    oecp::{Answer, Code, No, Op, Order, flag, no, tap},
};
use crate::{
    engine::{
        shelf::{Limits, Saved, Shelf},
        Model,
        compute::Decoder,
        rows::Area,
        sched::{Batch, End, Request, Sched, Turn, Writer},
        ngram::Drafts,
        session::{Counts, MOST, Said, Session},
        text::{Part, Text},
    },
    experts::relay,
    generation::{CausalModel, Finish, Pending},
    gpu::{Filters, Processor, Sampling, Spent, compute::Cuda},
    tokenizer::Tokenizer,
    vision::view::{Picture, Sight},
};
use std::{
    collections::HashMap,
    io::{self, Result},
    rc::Rc,
    sync::{Arc, atomic::AtomicBool, mpsc::{Receiver, Sender}},
    time::{Duration, Instant},
};

/// A model that can be served.
pub trait Host: Batch {
    /// How a reply with these settings chooses its tokens.
    fn choice(&self, sampling: Sampling, filters: &Filters) -> Result<Self::Choice>;
    /// The most tokens of a reply in a chat whose request does not say how many. Thoughts count too, so a small number
    /// can leave nothing for the answer.
    fn unasked(&self) -> usize {
        usize::MAX
    }
    /// For programs that drive a text themselves.
    fn session(&mut self) -> Option<&mut dyn Session> {
        None
    }
    /// All bytes of the GPU, and those that are free.
    fn memory(&self) -> Result<[u64; 2]> {
        Ok([0; 2])
    }
    /// What each GPU did since the last call, if they are timed.
    fn spent(&self) -> Result<Option<Vec<Vec<Spent>>>> {
        Ok(None)
    }
    fn embedding(&self, _: &[u32]) -> Result<Vec<f32>> {
        Err(io::Error::other("this model has no embeddings"))
    }
}

/// Reads images on the thread of the model, between two passes.
pub type See<M> = Box<dyn Fn(&M, &[Area], &[Sight]) -> Result<<M as Batch>::Extra>>;

pub(super) enum Call {
    Write(Box<Ask>),
    Embed(Vec<u32>, Sender<Result<Vec<f32>>>),
    Session(Order),
}
/// One reply to write.
pub(super) struct Ask {
    pub owner: u64,
    pub prompt: Vec<u32>,
    /// Tokens before the first message of the user, or 0.
    pub opening: usize,
    pub images: Vec<Sight>,
    /// Where they are in the prompt.
    pub areas: Vec<Area>,
    pub limit: usize,
    pub drafts: bool,
    pub cold: bool,
    pub sampling: Sampling,
    pub filters: Filters,
    pub writer: Speaker,
    pub cancel: Arc<AtomicBool>,
}
/// What a connection hears of its reply.
pub(super) enum Heard {
    /// Tokens of the prompt that were known already.
    Start(usize),
    Text(String),
    /// All tokens of the reply, if they are wanted.
    Ids(Vec<u32>),
    End(Result<Finish>),
}
/// Turns the tokens of a reply into text for its connection.
pub(super) struct Speaker {
    pub tokenizer: Arc<Tokenizer>,
    pub pending: Pending,
    pub prompt: usize,
    pub limit: usize,
    pub ticket: Ticket,
    /// The tokens so far, if they are wanted.
    pub ids: Option<Vec<u32>>,
    pub tx: Sender<Heard>,
}
impl Speaker {
    fn say(&mut self, bytes: &[u8], last: bool) -> Result<bool> {
        let gone = |_| io::Error::from(io::ErrorKind::BrokenPipe);
        self.pending.push(bytes, last, &mut |s| self.tx.send(Heard::Text(s.into())).map_err(gone))
    }
}
impl Writer for Speaker {
    fn start(&mut self, cached: usize) {
        self.ticket.start(cached);
        let _ = self.tx.send(Heard::Start(cached));
    }
    fn token(&mut self, id: u32, ends: bool) -> bool {
        self.ticket.token(self.prompt);
        self.ids.iter_mut().for_each(|ids| ids.push(id));
        if ends {
            return true;
        }
        let tokenizer = self.tokenizer.clone();
        // A client that is gone ends the reply, as a stop string does.
        tokenizer.piece(id).and_then(|p| self.say(p, false)).is_ok_and(|stop| !stop)
    }
    fn end(mut self, how: Result<End>) {
        let how = how.and_then(|e| self.say(&[], true).map(|_| e));
        let how = how.map(|End { tokens, stopped }| Finish { tokens: tokens as u32, stopped });
        // Before the reply is complete for the client, so that it counts in what the client reads next.
        if let Ok(f) = &how {
            self.ticket.finish(self.prompt, self.limit, f.stopped);
        }
        if let Some(ids) = self.ids {
            let _ = self.tx.send(Heard::Ids(ids));
        }
        let _ = self.tx.send(Heard::End(how));
    }
}

/// How long an idle model waits for requests that come with the first one, after each of them and in all.
const TOGETHER: [Duration; 2] = [Duration::from_millis(5), Duration::from_millis(30)];
/// What has arrived. With `idle`, it waits for something, and then a moment for more: requests that are sent at the same
/// time then share the first pass, and their replies begin together. The later ones would otherwise wait for a whole pass
/// of the first. No longer once all `slots` have work, or for one that is `urgent`. None when nobody can send any more.
pub(super) fn arrived<T>(inbox: &Receiver<T>, idle: bool, slots: usize, urgent: impl Fn(&T) -> bool) -> Option<Vec<T>> {
    let mut all = vec![];
    if idle {
        all.push(inbox.recv().ok()?);
        let start = Instant::now();
        while all.len() < slots && !all.last().is_some_and(&urgent) && start.elapsed() < TOGETHER[1] {
            match inbox.recv_timeout(TOGETHER[0]) {
                Ok(c) => all.push(c),
                Err(_) => break,
            }
        }
    }
    all.extend(inbox.try_iter());
    Some(all)
}

/// Runs requests until nobody can send any more.
pub(super) fn run<M: Host>(models: Vec<M>, inbox: Receiver<Call>, metrics: &Metrics, see: Option<See<M>>, limits: Limits) {
    let (slots, mut s) = (models.len(), Sched::new(models).keep_on(Shelf::new(limits)));
    let (mut guests, mut looked) = (HashMap::new(), None);
    loop {
        let idle = s.is_idle();
        if idle {
            metrics.filled(0.0);
        }
        if looked.is_none_or(|t: Instant| t.elapsed() > LOOK) {
            looked = Some(Instant::now());
            if let Some([all, free]) = s.model().and_then(|m| m.memory().ok()) {
                metrics.memory(all, free);
            }
        }
        let Some(calls) = arrived(&inbox, idle, slots, |c| matches!(c, Call::Session(_))) else { return };
        let clock = Instant::now();
        for call in calls {
            if let Call::Session(o) = call {
                let _ = o.tx.send(attend(&mut s, &mut guests, o.id, o.op));
                continue;
            }
            let Some(m) = s.model() else { return };
            match call {
                Call::Session(_) => {}
                Call::Embed(ids, tx) => {
                    let _ = tx.send(m.embedding(&ids));
                }
                Call::Write(a) => {
                    let Ask { owner, prompt, opening, images, areas, limit, drafts, cold, sampling, filters, writer, cancel } = *a;
                    let extra = match &see {
                        Some(see) if !images.is_empty() => see(m, &areas, &images),
                        _ => Ok(Default::default()),
                    };
                    match extra.and_then(|extra| Ok((m.choice(sampling, &filters)?, extra))) {
                        Ok((choice, extra)) => s.push(Request { owner, prompt, opening, extra, max: limit, drafts, cold, choice, writer, cancel }),
                        Err(e) => writer.end(Err(e)),
                    }
                }
            }
        }
        s.tick();
        metrics.filled(s.filled());
        // After every pass, so that a line of statistics and its profile are about the same ones.
        let spent = s.model().and_then(|m| m.spent().ok().flatten());
        metrics.worked(s.work(), s.counts(), spent.map(|each| (clock.elapsed(), each)));
    }
}

/// How often the free memory is looked up, at most.
const LOOK: Duration = Duration::from_secs(1);

/// A session of `oecp`, and the slot that it has.
struct Guest {
    slot: usize,
    context: usize,
    /// Whether its rounds may read more tokens at once than is exact.
    loose: bool,
    /// The most tokens at once that are exact.
    width: usize,
}
/// Does one operation of a session.
fn attend<M: Host, W: Writer>(s: &mut Sched<M, W>, guests: &mut HashMap<u32, Guest>, id: u32, op: Op) -> Answer<Vec<u8>> {
    let guest = match op {
        Op::Open { context, flags, width } => {
            let Some(slot) = s.lend() else { return no(Code::Busy, "no text is free. --parallel has one less than that for sessions") };
            guests.insert(id, Guest { slot, context: context as usize, loose: flags & flag::LOOSE != 0, width });
            return Ok(vec![]);
        }
        Op::Close => {
            if let Some(g) = guests.remove(&id) {
                s.give_back(g.slot);
            }
            return Ok(vec![]);
        }
        _ => guests.get(&id),
    };
    let Some(g) = guest else { return no(Code::Argument, "no such session") };
    let failed = |e: io::Error| No(Code::Internal, e.to_string());
    let more = match &op {
        Op::Feed { ids, .. } | Op::Check { ids, .. } => ids.len(),
        Op::Round { .. } => 1,
        _ => 0,
    };
    let now = s.lent(g.slot, 0).map_err(failed)?.map_or(0, |m| m.toks().len());
    if now + more > g.context {
        return no(Code::Capacity, format!("the context of the session has {} tokens", g.context));
    }
    let most = match op {
        Op::Round { most, flags, .. } if flags & flag::PLAIN == 0 => (most as usize).min(g.context - now - more).min(if g.loose { MOST - 1 } else { g.width - 1 }),
        _ => 0,
    };
    let Some(m) = s.lent(g.slot, now + more + most).map_err(failed)? else { return no(Code::Capacity, "too little memory") };
    let out = perform(m, op, most, g.width);
    // After a failed pass the state of a text is not known.
    if matches!(out, Err(No(Code::Internal, _))) {
        m.reset();
    }
    out
}
fn perform<M: Host>(m: &mut M, op: Op, most: usize, width: usize) -> Answer<Vec<u8>> {
    let clock = Instant::now();
    let failed = |e: io::Error| No(Code::Internal, e.to_string());
    let mut out = vec![];
    match op {
        Op::Open { .. } | Op::Close => {}
        Op::Reset => m.reset(),
        Op::Feed { at, .. } if at as usize != m.toks().len() => return no(Code::Argument, format!("the session has {} tokens, so that is where more go", m.toks().len())),
        Op::Feed { ids, metrics, .. } => {
            let t = guest(m)?;
            let said = t.feed(&ids).map_err(failed)?;
            let (time, bytes) = (clock.elapsed().as_micros(), t.bytes());
            out.extend(said.best.to_le_bytes());
            out.extend(u32::from(m.ends(said.best)).to_le_bytes());
            out.extend((time as u64).to_le_bytes());
            if metrics {
                out.extend(tap(&said, bytes, time));
            }
        }
        Op::Check { ids, flags } => {
            let width = if flags & flag::INEXACT != 0 { MOST } else { width };
            let t = guest(m)?;
            let said = t.check(&ids, width, flags & flag::PREFIX != 0).map_err(failed)?;
            let (time, bytes) = (clock.elapsed().as_micros(), t.bytes());
            out.extend((said.len() as u32).to_le_bytes());
            out.extend(ending(m, said.iter().map(|s| s.best)));
            out.extend((time as u64).to_le_bytes());
            out.extend(said.iter().flat_map(|s| s.best.to_le_bytes()));
            if flags & flag::METRICS != 0 {
                out.extend(said.iter().flat_map(|s: &Said| tap(s, bytes, time / said.len() as u128)));
            }
        }
        Op::Back { keep } => {
            if keep as usize > m.toks().len() {
                return no(Code::Argument, format!("the session has only {} tokens", m.toks().len()));
            }
            if !guest(m)?.back(keep as usize).map_err(failed)? {
                return no(Code::Rollback, "that place was not kept, and nothing has changed");
            }
        }
        Op::Round { anchor, flags, .. } => {
            let t = guest(m)?;
            let r = t.round(anchor, most).map_err(failed)?;
            let (time, bytes) = (clock.elapsed().as_micros(), t.bytes());
            let counts = [r.tokens.len() as u64, r.counts.offered, r.counts.accepted, r.counts.offered + 1];
            out.extend(counts.iter().flat_map(|&n| (n as u32).to_le_bytes()));
            out.extend(ending(m, r.tokens.iter().copied()));
            let check = if r.counts.rounds > 0 { r.counts.check.as_micros() } else { time };
            out.extend([r.counts.draft.as_micros(), check, r.counts.commit.as_micros()].iter().flat_map(|&t| (t as u64).to_le_bytes()));
            out.extend(r.tokens.iter().flat_map(|id| id.to_le_bytes()));
            if flags & flag::ROUND_METRICS != 0 {
                out.extend(tap(&r.last, bytes, time));
            }
        }
    }
    Ok(out)
}
fn guest<M: Host>(m: &mut M) -> Answer<&mut dyn Session> {
    m.session().ok_or_else(|| No(Code::Unsupported, "this model has no sessions".into()))
}
/// The place of the first token that ends a reply, from 1 on, or 0. Then two empty bytes.
fn ending<M: Host>(m: &M, ids: impl IntoIterator<Item = u32>) -> [u8; 4] {
    let at = ids.into_iter().position(|id| m.ends(id)).map_or(0, |i| i as u32 + 1);
    at.to_le_bytes()
}

/// Writes one reply on `text`, as the server would. `each` gets the tokens before the one that ends it, and can end it
/// too.
pub fn reply<M: Host>(text: M, prompt: Vec<u32>, extra: M::Extra, max: usize, (sampling, filters): (Sampling, &Filters), each: impl FnMut(u32) -> bool) -> Result<End> {
    struct Each<'a, F>(F, &'a mut Option<Result<End>>);
    impl<F: FnMut(u32) -> bool> Writer for Each<'_, F> {
        fn token(&mut self, id: u32, ends: bool) -> bool {
            ends || (self.0)(id)
        }
        fn end(self, how: Result<End>) {
            *self.1 = Some(how);
        }
    }
    let (choice, mut how) = (text.choice(sampling, filters)?, None);
    let mut s = Sched::new(vec![text]);
    s.push(Request { owner: 0, prompt, opening: 0, extra, max, drafts: true, cold: false, choice, writer: Each(each, &mut how), cancel: Default::default() });
    while !s.is_idle() {
        s.tick();
    }
    drop(s);
    how.unwrap_or_else(|| Err(io::Error::other("the reply never ended")))
}

/// The same draws whether or not others are in the pass.
fn advance(s: &mut Sampling) {
    s.seed = s.seed.wrapping_add(0x9e3779b9);
}

pub struct Choice {
    sampling: Sampling,
    filters: Option<Processor>,
}
impl<M: Decoder<Cuda>> Batch for Text<Cuda, M> {
    type Choice = Choice;
    type Extra = Vec<Picture>;
    fn pass(on: &mut [Turn<Self>]) -> Result<Vec<Vec<u32>>> {
        let Some(model) = on.first().map(|t| t.model.shared_model()) else {
            return Ok(vec![]);
        };
        let (texts, alone, clock) = (on.len(), on.len() == 1, Instant::now());
        let mut drafts = vec![];
        for t in on.iter_mut() {
            let mut draft = vec![];
            if let (Some(_), Some(&last), true) = (&t.choice, t.ids.last(), t.most > 1) {
                // The draft comes after all of `ids`, and nearly always there is only one.
                if t.ids.len() == 1 {
                    // Keep copies on the GPU routing path, including the input row.
                    let most = if alone && model.experts().is_some() {
                        (t.most - 1).min(relay::ROWS - 1)
                    } else { t.most - 1 };
                    draft = t.model.copied(last, most, texts);
                    if draft.is_empty() && alone {
                        draft = t.model.guess(last, t.most - 1)?;
                    }
                }
            }
            drafts.push(draft);
        }
        let drafted = clock.elapsed();
        let all: Vec<_> = on.iter().zip(&drafts).map(|(t, d)| [t.ids, d].concat()).collect();
        let wanted = |t: &Turn<Self>, d: &Vec<u32>| if t.choice.is_some() { 1 + d.len() } else { 0 };
        let parts = on.iter_mut().zip(&drafts).zip(&all);
        let mut parts: Vec<_> = parts.map(|((t, d), ids)| Part { scores: wanted(t, d), text: t.model, ids }).collect();
        let mut scores: Vec<_> = Text::read_together(&mut parts)?.into_iter().map(Vec::into_iter).collect();
        // The first token of each, then the second of those whose draft was right so far: every token is drawn as it
        // would be without drafts, after all those before it.
        let mut out = vec![vec![]; on.len()];
        loop {
            let (mut asked, mut who) = (vec![], vec![]);
            for (i, (t, scores)) in on.iter_mut().zip(&mut scores).enumerate() {
                let new: &Vec<u32> = &out[i];
                let right = new.last().is_none_or(|&id| drafts[i].get(new.len() - 1) == Some(&id) && !model.is_stop(id));
                if let (Some(c), true, Some(row)) = (&mut t.choice, right, scores.next()) {
                    let sampling = c.sampling;
                    advance(&mut c.sampling);
                    asked.push((&mut c.filters, row, sampling));
                    who.push(i);
                }
            }
            if who.is_empty() {
                break;
            }
            let tokens = model.compute().sample(&mut asked)?;
            who.into_iter().zip(tokens).for_each(|(i, id)| out[i].push(id));
        }
        let checked = clock.elapsed();
        // Texts of one pass share its time.
        let shared = drafts.iter().filter(|d| !d.is_empty()).count().max(1) as u32;
        for ((t, draft), new) in on.iter_mut().zip(&drafts).zip(&out).filter(|(_, new)| !new.is_empty()) {
            let (right, start) = (new.len() - 1, Instant::now());
            t.model.judged(draft.len(), right);
            if right < draft.len() {
                t.model.rewind(t.model.toks().len() - (draft.len() - right))?;
            }
            if !draft.is_empty() {
                let (offered, accepted) = (draft.len() as u64, right as u64);
                let (draft, check) = (drafted / shared, (checked - drafted) / shared);
                t.model.counts += Counts { rounds: 1, offered, accepted, rows: offered + 1, draft, check, commit: start.elapsed() };
            }
        }
        let (time, tokens) = (clock.elapsed(), out.iter().map(Vec::len).sum::<usize>() as f64 / texts as f64);
        let others = drafts.iter().filter(|d| !d.is_empty()).count();
        // A prompt tail can take much longer than a decode step. Including it
        // in the baseline makes unprofitable copies look fast.
        let decode = on.iter().all(|t| t.ids.len() == 1);
        for ((t, draft), _) in on.iter_mut().zip(&drafts).zip(&out).filter(|(_, new)| !new.is_empty()) {
            t.model.passed(texts, decode && others == usize::from(!draft.is_empty()), tokens, time);
        }
        Ok(out)
    }
    fn ahead(&self) -> usize {
        Text::ahead(self)
    }
    fn ends(&self, token: u32) -> bool {
        self.model().is_stop(token)
    }
    fn counts(&self) -> Counts {
        self.counts
    }
    fn known(&self, prompt: &[u32], images: &Vec<Picture>) -> usize {
        self.shared(prompt, images.iter().map(|p| &p.area))
    }
    fn look(&mut self, prompt: &[u32], images: &Vec<Picture>) -> Result<()> {
        self.show(prompt.len(), images)
    }
    fn rows(&self) -> usize {
        relay::ROWS
    }
    fn first_rows(&self) -> usize {
        // read_together can select the final row of a full prompt chunk.
        self.chunk()
    }
    fn beside(&self) -> usize {
        BESIDE
    }
    fn room(&mut self, tokens: usize) -> Result<bool> {
        Text::room(self, tokens)
    }
    fn place(&self, n: usize) -> usize {
        Text::place(self, n)
    }
    fn mark(&mut self) -> Result<()> {
        Text::mark(self)
    }
    fn opening(&mut self, n: usize) -> usize {
        self.open_at(n)
    }
    fn early(&mut self) -> Result<()> {
        self.mark_early()
    }
    fn size(&self) -> usize {
        self.saved_bytes(self.toks().len(), self.marked())
    }
    fn save(&mut self) -> Result<Option<Saved>> {
        Text::save(self)
    }
    fn saved(s: &Saved, prompt: &[u32], images: &Vec<Picture>) -> usize {
        s.shared(prompt, images.iter().map(|p| &p.area))
    }
    fn load(&mut self, s: &Saved, tokens: usize) -> Result<()> {
        Text::load(self, s, tokens)
    }
}
/// Tokens of prompts in one pass while replies wait for it: a longer pass is faster, but they stand still for longer.
const BESIDE: usize = 1024;
impl<M: Decoder<Cuda>> Host for Text<Cuda, M> {
    fn choice(&self, sampling: Sampling, filters: &Filters) -> Result<Choice> {
        Ok(Choice { sampling, filters: self.model().compute().processor(self.model().vocab(), filters)? })
    }
    fn session(&mut self) -> Option<&mut dyn Session> {
        Some(self)
    }
    fn memory(&self) -> Result<[u64; 2]> {
        let e = self.model().compute().engine();
        Ok([e.total_bytes()?, e.available_bytes()?])
    }
    fn spent(&self) -> Result<Option<Vec<Vec<Spent>>>> {
        let o = self.model().compute();
        if o.engine().is_timed() { o.team().timelines(true).map(Some) } else { Ok(None) }
    }
}

/// A model with a cache of its own, which serves one reply at a time and keeps nothing for the next.
pub struct Alone<M: CausalModel> {
    model: Rc<M>,
    context: usize,
    text: Vec<u32>,
    state: Option<M::Sequence>,
    embed: fn(&M, &[u32]) -> Result<Vec<f32>>,
}
impl<M: CausalModel> Alone<M> {
    pub fn new(model: Rc<M>, context: usize, embed: fn(&M, &[u32]) -> Result<Vec<f32>>) -> Self {
        Self { model, context, text: vec![], state: None, embed }
    }
}
impl<M: CausalModel> Model for Alone<M> {
    fn toks(&self) -> &[u32] {
        &self.text
    }
    fn ctx(&self) -> usize {
        self.context
    }
    fn reset(&mut self) {
        (self.text, self.state) = (vec![], None);
    }
    fn rewind(&mut self, n: usize) -> Result<()> {
        if n == self.text.len() { Ok(()) } else { Err(io::Error::other("this model cannot go back")) }
    }
    fn reusable(&self, _: &[u32]) -> usize {
        0
    }
    fn chunk(&self) -> usize {
        64
    }
    fn read(&mut self, _: &[u32]) -> Result<Vec<f32>> {
        Err(io::Error::other("this model chooses its tokens itself"))
    }
    fn step(&mut self, id: u32) -> Result<Vec<f32>> {
        self.read(&[id])
    }
}
impl<M: CausalModel> Batch for Alone<M> {
    /// The filters, until the sequence has them.
    type Choice = (Sampling, Option<Filters>);
    type Extra = ();
    fn pass(on: &mut [Turn<Self>]) -> Result<Vec<Vec<u32>>> {
        let one = |t: &mut Turn<Self>| {
            let state = t.model.state.as_mut().ok_or_else(|| io::Error::other("no sequence"))?;
            t.model.text.extend(t.ids);
            let Some((sampling, filters)) = &mut t.choice else {
                t.model.model.prefill(state, t.ids, &mut || {})?;
                return Ok(vec![]);
            };
            let (&last, before) = t.ids.split_last().ok_or_else(|| io::Error::other("nothing to read"))?;
            if let Some(f) = filters.take() {
                t.model.model.configure(state, &f)?;
            }
            t.model.model.prefill(state, before, &mut || {})?;
            let id = t.model.model.step(state, last, Some(*sampling))?;
            advance(sampling);
            Ok(id.into_iter().collect())
        };
        on.iter_mut().map(one).collect()
    }
    fn ends(&self, token: u32) -> bool {
        self.model.is_stop(token)
    }
    fn begin(&mut self, most: usize) -> Result<()> {
        self.state = Some(self.model.sequence(most as u32)?);
        Ok(())
    }
}
impl<M: CausalModel> Host for Alone<M> {
    fn choice(&self, sampling: Sampling, filters: &Filters) -> Result<Self::Choice> {
        Ok((sampling, Some(filters.clone())))
    }
    /// Its cache has room for the whole reply from the start.
    fn unasked(&self) -> usize {
        1024
    }
    fn embedding(&self, ids: &[u32]) -> Result<Vec<f32>> {
        (self.embed)(&self.model, ids)
    }
}
