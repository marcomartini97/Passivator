//! The routed experts in VRAM. Every free MiB beyond what a request needs holds experts, the most used ones by the
//! routing table (`Usage`) that also ranks the RAM tier and is saved between runs. Every few tokens the least used
//! experts make way for more used ones, and when K/V or scratch needs the room whole blocks of slots are given back.
//!
//! An expert that stays is in VRAM only: its RAM is freed after a reply once it has kept its slot for a while, and it is
//! copied back before it leaves the slot. One that leaves sooner costs no copy.
//!
//! This decides; a `Device` allocates and copies.
use super::{
    Id,
    usage::{Usage, beats},
};
use std::{collections::HashMap, io};

/// Slots allocated and freed together: how many at most, and about how many bytes.
const BLOCK: (usize, usize) = (16, 48 << 20);
/// Experts replaced at one re-ranking, every 8 decoded tokens, and after a prompt chunk: how many and how many bytes at
/// most.
const SWAPS: (usize, usize) = (64, 96 << 20);
const PROMPT_SWAPS: (usize, usize) = (192, 576 << 20);
/// Experts loaded into empty slots at one re-ranking. Nothing leaves for them, and a large card has thousands.
const FILLS: (usize, usize) = (256, 768 << 20);
/// The RAM of an expert in a slot is freed between replies, not during one: freeing it and copying it back cost NemoChonk
/// Nano a tenth of its speed. It has to have kept its slot for `PROVEN` re-rankings and be in the more used half, or have
/// kept it for `KEPT`.
const PROVEN: u32 = 8;
const KEPT: u32 = 64;
/// How many of them after one reply.
const FREED: usize = 128;

/// How many experts of `each` bytes a limit allows.
fn within(limit: (usize, usize), each: usize) -> usize {
    limit.0.min(limit.1 / each.max(1)).max(1)
}

/// The cards and the experts' bytes.
pub trait Device {
    /// Room for one expert on a card.
    type Slot: Copy;
    /// Bytes free on `card`.
    fn free(&self, card: usize) -> io::Result<usize>;
    /// `n` slots for experts of `shape`. None when the card has no room after all.
    fn add(&mut self, card: usize, shape: usize, n: usize) -> Option<Vec<Self::Slot>>;
    /// Frees slots, which are empty.
    fn remove(&mut self, card: usize, slots: &[Self::Slot]) -> io::Result<()>;
    /// Copies the whole expert into the slot, which is empty.
    fn load(&mut self, slot: Self::Slot, id: Id) -> io::Result<()>;
    /// The expert leaves the slot. `freed`: `free_ram` freed its bytes, which have to be read back from the slot.
    fn unload(&mut self, slot: Self::Slot, id: Id, freed: bool) -> io::Result<()>;
    /// Frees the RAM of an expert that VRAM serves. False when there is nothing to free.
    fn free_ram(&mut self, _slot: Self::Slot, _id: Id) -> bool {
        false
    }
    /// Hands freed blocks back to the driver, so that one large buffer fits as well.
    fn trim(&mut self, _card: usize) -> io::Result<()> {
        Ok(())
    }
}

/// Where an expert may go. Any expert of the same shape and card fits its slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub card: usize,
    pub shape: usize,
    pub bytes: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// VRAM kept free on each card for what a request allocates between two checks.
    pub reserve: usize,
    /// Bytes of state that the model still allocates on each card after the cache opened.
    pub promised: usize,
    /// Most bytes the slots of a card may take.
    pub card: usize,
}

struct Slot<S> {
    at: S,
    owner: Option<Id>,
    /// The re-ranking that filled it.
    since: u32,
    /// Whether the RAM of its owner was freed.
    freed: bool,
}

/// Experts of one shape on one card. A pack can have a width per expert.
struct Class<S> {
    shape: usize,
    bytes: usize,
    experts: Vec<Id>,
    block: usize,
    blocks: Vec<Vec<Slot<S>>>,
}
impl<S> Class<S> {
    fn slots(&self) -> usize {
        self.blocks.iter().map(Vec::len).sum()
    }
    fn next_block(&self) -> usize {
        self.block.min(self.experts.len().saturating_sub(self.slots()))
    }
}

struct Card<S> {
    card: usize,
    classes: Vec<Class<S>>,
    limit: usize,
    opened: usize,
}
impl<S> Card<S> {
    fn bytes(&self) -> usize {
        self.classes.iter().map(|c| c.slots() * c.bytes).sum()
    }
}

/// A slot by card, class, block and place in it.
type At = (usize, usize, usize, usize);

pub struct Vram<S> {
    cards: Vec<Card<S>>,
    table: HashMap<(usize, Id), S>,
    limits: Limits,
    /// Bytes of the largest slot.
    largest: usize,
    /// Images being encoded: no growth meanwhile.
    held: usize,
    round: u32,
    version: u64,
    swaps: usize,
}

/// The experts of `class` outside `card`'s VRAM that were used, or all with `unused`, most used first.
fn wanted<S>(
    class: &Class<S>,
    card: usize,
    table: &HashMap<(usize, Id), S>,
    usage: &Usage,
    limit: usize,
    unused: bool,
) -> Vec<(f32, Id)> {
    let mut v: Vec<(f32, Id)> = class
        .experts
        .iter()
        .filter(|&&id| !table.contains_key(&(card, id)))
        .map(|&id| (usage.score(id.0, id.1), id))
        .filter(|x| unused || x.0 > 0.0)
        .collect();
    let order = |a: &(f32, Id), b: &(f32, Id)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    if v.len() > limit {
        v.select_nth_unstable_by(limit, order);
        v.truncate(limit);
    }
    v.sort_unstable_by(order);
    v
}

impl<S: Copy> Vram<S> {
    /// Slots for `experts`, none of them allocated yet. None without experts.
    pub fn new(
        dev: &impl Device<Slot = S>,
        experts: impl IntoIterator<Item = (Id, Place)>,
        limits: Limits,
    ) -> io::Result<Option<Self>> {
        let mut cards: Vec<Card<S>> = Vec::new();
        let mut largest = 0;
        for (id, p) in experts {
            if p.bytes == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "an expert without bytes",
                ));
            }
            largest = largest.max(p.bytes);
            let c = match cards.iter().position(|c| c.card == p.card) {
                Some(i) => &mut cards[i],
                None => {
                    cards.push(Card {
                        card: p.card,
                        classes: vec![],
                        limit: 0,
                        opened: dev.free(p.card)?,
                    });
                    cards.last_mut().unwrap()
                }
            };
            c.limit = c.limit.saturating_add(p.bytes).min(limits.card);
            match c.classes.iter_mut().find(|c| c.shape == p.shape) {
                Some(c) if c.bytes == p.bytes => c.experts.push(id),
                Some(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "experts of one shape differ in size",
                    ));
                }
                None => c.classes.push(Class {
                    shape: p.shape,
                    bytes: p.bytes,
                    experts: vec![id],
                    block: within(BLOCK, p.bytes),
                    blocks: vec![],
                }),
            }
        }
        // A block never has more slots than there are experts for it.
        for c in cards.iter_mut().flat_map(|c| &mut c.classes) {
            c.block = c.block.min(c.experts.len());
        }
        Ok((largest > 0).then(|| Self {
            cards,
            table: HashMap::new(),
            limits,
            largest,
            held: 0,
            round: 0,
            version: 0,
            swaps: 0,
        }))
    }

    /// The slot of an expert that is in VRAM on `card`.
    pub fn get_on(&self, card: usize, id: Id) -> Option<S> {
        self.table.get(&(card, id)).copied()
    }
    /// The slot of an expert that is in VRAM on any card (preferring card 0).
    pub fn get(&self, id: Id) -> Option<S> {
        self.table.get(&(0, id)).copied().or_else(|| {
            self.cards.iter().find_map(|c| self.table.get(&(c.card, id)).copied())
        })
    }
    /// Changes with every expert that comes or goes.
    pub fn version(&self) -> u64 {
        self.version
    }
    /// Experts loaded so far.
    pub fn swaps(&self) -> usize {
        self.swaps
    }
    /// Experts in VRAM, and the bytes of all slots.
    pub fn usage(&self) -> (usize, usize) {
        (self.table.len(), self.cards.iter().map(Card::bytes).sum())
    }
    /// Bytes of slots on `card`, which other state may take back.
    pub fn bytes_on(&self, card: usize) -> usize {
        self.cards
            .iter()
            .filter(|c| c.card == card)
            .map(Card::bytes)
            .sum()
    }
    /// Experts to swap after a chunk of `n` tokens.
    pub fn swaps_after(&self, n: usize) -> usize {
        within(if n >= 32 { PROMPT_SWAPS } else { SWAPS }, self.largest)
    }
    /// Stops growth while something else, such as an image encoder, needs the VRAM. Every `true` needs its `false`.
    pub fn hold(&mut self, on: bool) {
        if on {
            self.held += 1;
        } else {
            self.held = self.held.saturating_sub(1);
        }
    }

    /// VRAM that growth leaves alone: the reserve, or what is still missing of the state the model promised.
    fn floor(&self, ci: usize, free: usize) -> usize {
        let c = &self.cards[ci];
        let state = c.opened.saturating_sub(free.saturating_add(c.bytes()));
        self.limits
            .reserve
            .max(self.limits.promised.saturating_sub(state))
    }

    /// The expert leaves its slot. First out of the table, so that nothing finds a slot that is being emptied.
    fn clear(&mut self, dev: &mut impl Device<Slot = S>, (ci, k, b, s): At) -> io::Result<()> {
        let card = self.cards[ci].card;
        let slot = &mut self.cards[ci].classes[k].blocks[b][s];
        let Some(id) = slot.owner else { return Ok(()) };
        dev.unload(slot.at, id, slot.freed)?;
        (slot.owner, slot.freed) = (None, false);
        self.table.remove(&(card, id));
        self.version += 1;
        Ok(())
    }

    /// Puts `new` in a slot. Its table entry appears only after a complete copy.
    fn fill(&mut self, dev: &mut impl Device<Slot = S>, at: At, new: Id) -> io::Result<()> {
        self.clear(dev, at)?;
        let card = self.cards[at.0].card;
        let slot = &mut self.cards[at.0].classes[at.1].blocks[at.2][at.3];
        dev.load(slot.at, new)?;
        (slot.owner, slot.since) = (Some(new), self.round);
        self.table.insert((card, new), slot.at);
        self.version += 1;
        self.swaps += 1;
        Ok(())
    }

    /// Frees the RAM of experts that are likely to stay in VRAM. At the `start` the experts have the counts of earlier
    /// runs.
    pub fn free_proven(&mut self, dev: &mut impl Device<Slot = S>, usage: &Usage, start: bool) {
        let mut left = if start { usize::MAX } else { FREED };
        let mirrored = |cards: &[Card<S>], id: Id| {
            cards.iter().filter(|c| c.classes.iter().any(|cl| cl.experts.contains(&id))).count() > 1
        };
        for ci in 0..self.cards.len() {
            for k in 0..self.cards[ci].classes.len() {
                let mut used: Vec<f32> = self.cards[ci].classes[k]
                    .blocks
                    .iter()
                    .flatten()
                    .filter_map(|s| s.owner)
                    .map(|(il, e)| usage.score(il, e))
                    .collect();
                if used.is_empty() {
                    continue;
                }
                let half = used.len() / 2;
                let middle = used.select_nth_unstable_by(half, f32::total_cmp).1.max(2.0);
                for b in 0..self.cards[ci].classes[k].blocks.len() {
                    for s in 0..self.cards[ci].classes[k].blocks[b].len() {
                        let slot = &self.cards[ci].classes[k].blocks[b][s];
                        let Some(id) = slot.owner.filter(|_| !slot.freed) else {
                            continue;
                        };
                        if mirrored(&self.cards, id) {
                            continue;
                        }
                        let age = self.round - slot.since;
                        if left == 0
                            || !(age >= KEPT
                                || (start || age >= PROVEN) && usage.score(id.0, id.1) >= middle)
                        {
                            continue;
                        }
                        let at = slot.at;
                        let freed = dev.free_ram(at, id);
                        let entry = &mut self.cards[ci].classes[k].blocks[b][s];
                        entry.freed = freed;
                        // Nothing to free: do not ask again soon.
                        if !freed {
                            entry.since = self.round;
                        }
                        left -= 1;
                    }
                }
            }
        }
    }

    /// Allocates a block for class `k`. False when the card has no room after all.
    fn grow(&mut self, dev: &mut impl Device<Slot = S>, ci: usize, k: usize) -> bool {
        let c = &mut self.cards[ci];
        let class = &mut c.classes[k];
        let add = class.next_block();
        if add == 0 {
            return false;
        }
        let Some(slots) = dev.add(c.card, class.shape, add) else {
            return false;
        };
        assert_eq!(slots.len(), add, "slots of a new block");
        class.blocks.push(
            slots
                .into_iter()
                .map(|at| Slot {
                    at,
                    owner: None,
                    since: 0,
                    freed: false,
                })
                .collect(),
        );
        true
    }

    fn drop_block(
        &mut self,
        dev: &mut impl Device<Slot = S>,
        ci: usize,
        k: usize,
        b: usize,
    ) -> io::Result<()> {
        let len = self.cards[ci].classes[k].blocks[b].len();
        for s in 0..len {
            self.clear(dev, (ci, k, b, s))?;
        }
        let block = self.cards[ci].classes[k].blocks.swap_remove(b);
        dev.remove(
            self.cards[ci].card,
            &block.iter().map(|s| s.at).collect::<Vec<_>>(),
        )
    }

    /// The block whose experts are used least per byte.
    fn coldest(&self, ci: usize, usage: &Usage) -> Option<(f32, usize, usize)> {
        self.cards[ci]
            .classes
            .iter()
            .enumerate()
            .flat_map(|(k, c)| {
                c.blocks.iter().enumerate().map(move |(b, x)| {
                    let used: f32 = x
                        .iter()
                        .filter_map(|s| s.owner)
                        .map(|(il, e)| usage.score(il, e))
                        .sum();
                    (used / c.bytes as f32, k, b)
                })
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }

    /// Frees blocks until `card` has `room` bytes left.
    pub fn shrink(&mut self, dev: &mut impl Device<Slot = S>, usage: &Usage, card: usize, room: usize) -> io::Result<()> {
        // A card without experts has nothing to give.
        let Some(ci) = self.cards.iter().position(|c| c.card == card) else { return Ok(()) };
        let start = self.cards[ci].bytes();
        while dev.free(card)? < room {
            let Some((_, k, b)) = self.coldest(ci, usage) else {
                break;
            };
            self.drop_block(dev, ci, k, b)?;
        }
        if self.cards[ci].bytes() < start {
            dev.trim(card)?;
        }
        Ok(())
    }

    /// After a `shrink` for something that is over: takes room for experts until there are `bytes` of slots again, and fills
    /// it with the most used ones.
    pub fn regrow(&mut self, dev: &mut impl Device<Slot = S>, usage: &Usage, bytes: usize) -> io::Result<()> {
        loop {
            let now = self.usage().1;
            if now >= bytes {
                return Ok(());
            }
            self.place(dev, usage, 0, 1, false)?;
            if self.usage().1 == now {
                return Ok(());
            }
        }
    }

    /// Before a chunk of `n` tokens: a prompt chunk grows K/V and scratch.
    pub fn make_room(
        &mut self,
        dev: &mut impl Device<Slot = S>,
        usage: &Usage,
        card: usize,
        n: usize,
    ) -> io::Result<()> {
        // A decoded token allocates next to nothing, so half the reserve will do.
        self.shrink(
            dev,
            usage,
            card,
            if n >= 32 {
                self.limits.reserve
            } else {
                self.limits.reserve / 2
            },
        )
    }

    /// The class that gains most per byte from another block: by its unserved uses, or before any use by its share of
    /// slots.
    fn hungriest(&self, ci: usize, usage: &Usage) -> Option<(f32, usize)> {
        let open = || {
            self.cards[ci]
                .classes
                .iter()
                .enumerate()
                .filter(|(_, k)| k.slots() < k.experts.len())
        };
        let card = self.cards[ci].card;
        let gain = |k: &Class<S>| {
            let empty = k
                .blocks
                .iter()
                .flatten()
                .filter(|s| s.owner.is_none())
                .count();
            let add = k.next_block();
            wanted(k, card, &self.table, usage, empty + add, false)
                .iter()
                .skip(empty)
                .map(|x| x.0)
                .sum::<f32>()
                / k.bytes as f32
        };
        let best = open()
            .map(|(i, k)| (gain(k), i))
            .max_by(|a, b| a.0.total_cmp(&b.0))?;
        if best.0 > 0.0 {
            return Some(best);
        }
        let share = |k: &Class<S>| (k.slots() + k.next_block()) as f32 / k.experts.len() as f32;
        open()
            .min_by(|(_, a), (_, b)| share(a).total_cmp(&share(b)))
            .map(|(i, _)| (0.0, i))
    }

    /// Follows the routing: grows into free VRAM by at most `grow` blocks a card, fills empty slots, and swaps up to
    /// `swaps` experts. With `unused`, slots that no used expert needs take any other one, for the start.
    pub fn place(
        &mut self,
        dev: &mut impl Device<Slot = S>,
        usage: &Usage,
        swaps: usize,
        grow: usize,
        unused: bool,
    ) -> io::Result<()> {
        let (mut left, mut fills) = (swaps, swaps.max(within(FILLS, self.largest)));
        self.round += 1;
        for ci in 0..self.cards.len() {
            let mut grown = 0;
            while self.held == 0 && grown < grow {
                let Some((_, k)) = self.hungriest(ci, usage) else {
                    break;
                };
                let need = self.cards[ci].classes[k].next_block() * self.cards[ci].classes[k].bytes;
                // One block of slack, or a chunk's scratch would make the next check drop what this one added.
                let free = dev.free(self.cards[ci].card)?;
                if free < self.floor(ci, free).saturating_add(2 * need)
                    || self.cards[ci].bytes() + need > self.cards[ci].limit
                    || !self.grow(dev, ci, k)
                {
                    break;
                }
                grown += 1;
            }
            // Layers of another shape may need the slots more. Moving a block costs up to as many copies as it has slots.
            if grown == 0
                && self.held == 0
                && let (Some((gain, k)), Some((loss, from, b))) =
                    (self.hungriest(ci, usage), self.coldest(ci, usage))
                && k != from
                && left >= self.cards[ci].classes[k].block
                && gain > 1.5 * loss
            {
                let size =
                    |k: usize| self.cards[ci].classes[k].block * self.cards[ci].classes[k].bytes;
                let free = dev.free(self.cards[ci].card)?;
                if size(k) <= size(from) + free.saturating_sub(self.floor(ci, free)) {
                    self.drop_block(dev, ci, from, b)?;
                    self.grow(dev, ci, k);
                }
            }
            let mut moves: Vec<(f32, At, Id)> = Vec::new();
            for (k, c) in self.cards[ci].classes.iter().enumerate() {
                let mut slots: Vec<(f32, usize, usize)> = c
                    .blocks
                    .iter()
                    .enumerate()
                    .flat_map(|(b, x)| {
                        x.iter().enumerate().map(move |(s, x)| {
                            (x.owner.map_or(-1.0, |(il, e)| usage.score(il, e)), b, s)
                        })
                    })
                    .collect();
                slots.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let empty = slots.iter().take_while(|x| x.0 < 0.0).count().min(fills);
                let new = wanted(
                    c,
                    self.cards[ci].card,
                    &self.table,
                    usage,
                    slots.len().min(left.saturating_add(empty)),
                    unused,
                );
                moves.extend(
                    new.into_iter()
                        .zip(slots)
                        .take_while(|((n, _), (o, ..))| *o < 0.0 || beats(*n, *o))
                        .map(|((n, id), (o, b, s))| (n - o.max(0.0), (ci, k, b, s), id)),
                );
            }
            moves.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (_, at, id) in moves {
                let swap = self.cards[ci].classes[at.1].blocks[at.2][at.3]
                    .owner
                    .is_some();
                let left = if swap { &mut left } else { &mut fills };
                if *left == 0 {
                    continue;
                }
                *left -= 1;
                self.fill(dev, at, id)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cards of `free` bytes. `ram` holds the experts whose bytes are in RAM, `slots` what each slot holds.
    struct Fake {
        free: Vec<usize>,
        sizes: Vec<usize>,
        slots: Vec<(usize, usize, Option<Id>)>,
        gone: Vec<Id>,
        broken: Option<Id>,
    }
    impl Device for Fake {
        type Slot = usize;
        fn free(&self, card: usize) -> io::Result<usize> {
            Ok(self.free[card])
        }
        fn add(&mut self, card: usize, shape: usize, n: usize) -> Option<Vec<usize>> {
            self.free[card] = self.free[card].checked_sub(n * self.sizes[shape])?;
            let at = self.slots.len();
            self.slots.extend(vec![(card, shape, None); n]);
            Some((at..at + n).collect())
        }
        fn remove(&mut self, card: usize, slots: &[usize]) -> io::Result<()> {
            for &s in slots {
                assert_eq!((self.slots[s].0, self.slots[s].2), (card, None));
                self.free[card] += self.sizes[self.slots[s].1];
            }
            Ok(())
        }
        fn load(&mut self, slot: usize, id: Id) -> io::Result<()> {
            assert!(self.slots[slot].2.is_none() && !self.gone.contains(&id));
            if self.broken == Some(id) {
                return Err(io::Error::other("no bytes"));
            }
            self.slots[slot].2 = Some(id);
            Ok(())
        }
        fn unload(&mut self, slot: usize, id: Id, freed: bool) -> io::Result<()> {
            assert_eq!(self.slots[slot].2.take(), Some(id));
            let was = self
                .gone
                .iter()
                .position(|x| *x == id)
                .map(|i| self.gone.remove(i));
            assert_eq!(was.is_some(), freed);
            Ok(())
        }
        fn free_ram(&mut self, slot: usize, id: Id) -> bool {
            assert_eq!(self.slots[slot].2, Some(id));
            self.gone.push(id);
            true
        }
    }

    const MIB: usize = 1 << 20;
    fn open(free: usize, layers: usize, n: usize) -> (Fake, Vram<usize>, Usage) {
        let sizes = vec![3 * MIB, 6 * MIB];
        let dev = Fake {
            free: vec![free],
            sizes: sizes.clone(),
            slots: vec![],
            gone: vec![],
            broken: None,
        };
        let all = (0..layers)
            .flat_map(|il| (0..n).map(move |e| (il, e)))
            .map(|id| {
                (
                    id,
                    Place {
                        card: 0,
                        shape: id.0 % 2,
                        bytes: sizes[id.0 % 2],
                    },
                )
            });
        let v = Vram::new(
            &dev,
            all,
            Limits {
                reserve: 10 * MIB,
                promised: 0,
                card: usize::MAX,
            },
        )
        .unwrap()
        .unwrap();
        (
            dev,
            v,
            Usage::new((0..layers).map(|il| sizes[il % 2]).collect(), n, 0, true),
        )
    }
    /// The table names exactly the slots that hold the experts.
    fn check(v: &Vram<usize>, dev: &Fake) {
        assert_eq!(
            v.table.len(),
            dev.slots.iter().filter(|s| s.2.is_some()).count()
        );
        assert!(
            v.table
                .iter()
                .all(|(&(_, id), &s)| dev.slots[s].2 == Some(id) && dev.slots[s].1 == id.0 % 2)
        );
    }

    #[test]
    fn slots_can_be_lent() {
        let (mut dev, mut v, mut u) = open(400 * MIB, 1, 128);
        for e in 0..128 {
            u.observe(0, 1 + (128 - e) / 16, e..e + 1);
        }
        v.place(&mut dev, &u, 64, usize::MAX, false).unwrap();
        let before = v.usage();
        for _ in 0..3 {
            v.hold(true);
            v.shrink(&mut dev, &u, 0, 200 * MIB).unwrap();
            check(&v, &dev);
            let during = v.usage();
            assert!(during.1 < before.1 && dev.free[0] >= 200 * MIB, "{during:?}");
            // The borrower has the memory. Nothing grows into what is left.
            dev.free[0] -= 150 * MIB;
            v.place(&mut dev, &u, 64, usize::MAX, false).unwrap();
            assert_eq!(v.usage().1, during.1);
            dev.free[0] += 150 * MIB;
            v.hold(false);
            v.regrow(&mut dev, &u, before.1).unwrap();
            check(&v, &dev);
            assert_eq!(v.usage(), before);
            assert!((0..16).all(|e| v.get((0, e)).is_some()), "the most used ones are back");
        }
    }

    #[test]
    fn the_most_used_experts_take_the_slots_and_give_way() {
        let (mut dev, mut v, mut u) = open(200 * MIB, 1, 64);
        for _ in 0..8 {
            u.observe(0, 1, 0..32);
        }
        v.place(&mut dev, &u, 64, usize::MAX, false).unwrap();
        check(&v, &dev);
        // Two blocks of 16 leave the reserve and the slack of one more.
        assert_eq!(v.usage(), (32, 96 * MIB));
        assert!((0..32).all(|e| v.get((0, e)).is_some()));
        let version = v.version();
        for _ in 0..40 {
            u.observe(0, 1, 40..44);
            u.fade();
        }
        v.place(&mut dev, &u, 2, 0, false).unwrap();
        check(&v, &dev);
        assert_eq!(
            (40..44).filter(|&e| v.get((0, e)).is_some()).count(),
            2,
            "two swaps were allowed"
        );
        assert!(v.version() > version);
        dev.free[0] = 0;
        v.make_room(&mut dev, &u, 0, 512).unwrap();
        check(&v, &dev);
        assert_eq!(v.usage().1, 48 * MIB);
        // Another card has no part in it.
        v.shrink(&mut dev, &u, 1, usize::MAX).unwrap();
        assert_eq!(v.usage().1, 48 * MIB);
        v.shrink(&mut dev, &u, 0, usize::MAX).unwrap();
        assert_eq!((v.usage(), dev.free[0]), ((0, 0), 96 * MIB));
    }

    #[test]
    fn freed_ram_comes_back_and_a_failed_copy_leaves_no_entry() {
        let (mut dev, mut v, mut u) = open(400 * MIB, 2, 16);
        for il in 0..2 {
            for _ in 0..8 {
                u.observe(il, 1, 0..16);
            }
        }
        dev.broken = Some((1, 3));
        assert!(v.place(&mut dev, &u, 64, usize::MAX, false).is_err());
        check(&v, &dev);
        assert!(v.get((1, 3)).is_none());
        dev.broken = None;
        v.place(&mut dev, &u, 64, usize::MAX, false).unwrap();
        check(&v, &dev);
        assert_eq!(v.usage().0, 32);
        v.free_proven(&mut dev, &u, false);
        assert!(dev.gone.is_empty(), "too new");
        v.free_proven(&mut dev, &u, true);
        assert_eq!(dev.gone.len(), 32);
        v.shrink(&mut dev, &u, 0, usize::MAX).unwrap();
        assert!(dev.gone.is_empty());
    }

    #[test]
    fn nothing_grows_while_held_or_into_promised_state() {
        let (mut dev, mut v, mut u) = open(200 * MIB, 1, 64);
        u.observe(0, 1, 0..64);
        v.hold(true);
        v.place(&mut dev, &u, 64, usize::MAX, true).unwrap();
        assert_eq!(v.usage(), (0, 0));
        v.hold(false);
        v.limits.promised = 150 * MIB;
        v.place(&mut dev, &u, 64, usize::MAX, true).unwrap();
        assert_eq!(v.usage(), (0, 0));
        // The model allocated what it promised.
        dev.free[0] = 110 * MIB;
        v.limits.promised = 90 * MIB;
        v.place(&mut dev, &u, 64, usize::MAX, true).unwrap();
        assert_eq!(v.usage(), (16, 48 * MIB));
    }

    #[test]
    fn hot_peer_experts_promote_to_lead_card() {
        // Card 0 has room for 1 block (16 experts); card 1 holds all 32 experts of layer 1.
        let mut dev = Fake { free: vec![160 * MIB, 400 * MIB], sizes: vec![3 * MIB], slots: vec![], gone: vec![], broken: None };
        let mut places = Vec::new();
        for e in 0..32 {
            places.push(((0, e), Place { card: 0, shape: 0, bytes: 3 * MIB }));
            places.push(((1, e), Place { card: 1, shape: 0, bytes: 3 * MIB }));
            // Mirror peer layer 1 onto lead card 0 so hot peer experts compete for card 0 slots.
            places.push(((1, e), Place { card: 0, shape: 0, bytes: 3 * MIB }));
        }
        let mut v = Vram::new(&dev, places, Limits { reserve: 16 * MIB, promised: 0, card: usize::MAX }).unwrap().unwrap();
        let mut u = Usage::new(vec![3 * MIB; 2], 32, usize::MAX, true);
        // Make layer 1's first 8 experts the hottest in the whole model.
        for _ in 0..20 {
            u.observe(1, 1, 0..8);
            u.observe(0, 1, 0..8);
        }
        v.place(&mut dev, &u, usize::MAX, usize::MAX, true).unwrap();
        // All 32 experts of layer 1 stay resident on peer card 1.
        assert!((0..32).all(|e| v.get_on(1, (1, e)).is_some()));
        // The hot experts of peer layer 1 are ALSO promoted onto lead card 0!
        assert!((0..8).all(|e| v.get_on(0, (1, e)).is_some()));
    }
}
