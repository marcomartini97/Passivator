//! Sequences whose K/V waits in RAM while others need the VRAM.
use std::io::Result;

/// The K/V of the slots that share a card.
pub trait Kv {
    /// Frees the K/V of a slot that no request uses. False when it had none.
    fn release(&mut self, slot: usize) -> Result<bool>;
    /// Moves the K/V of a slot to RAM. None, and nothing moved, when it takes more than `limit` bytes.
    fn suspend(&mut self, slot: usize, limit: usize) -> Result<Option<Vec<Vec<u8>>>>;
    fn resume(&mut self, slot: usize, kv: &[Vec<u8>]) -> Result<()>;
    /// Room for one more token in a slot. False when the card has none.
    fn grow(&mut self, slot: usize) -> Result<bool>;
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Use {
    Idle,
    Prompt(u64),
    Reply(u64),
}

struct Parked {
    slot: usize,
    since: u64,
    kv: Vec<Vec<u8>>,
}

pub struct Parking {
    uses: Vec<Use>,
    parked: Vec<Parked>,
    clock: u64,
    ram: usize,
}

impl Parking {
    /// For `slots` sequences, of which at most `ram` bytes wait in RAM.
    pub fn new(slots: usize, ram: usize) -> Self {
        Self {
            uses: vec![Use::Idle; slots],
            parked: vec![],
            clock: 0,
            ram,
        }
    }

    pub fn prompt(&mut self, slot: usize) {
        self.clock += 1;
        self.uses[slot] = Use::Prompt(self.clock);
        self.parked.retain(|p| p.slot != slot);
    }
    /// The prompt was read. The request keeps its age.
    pub fn reply(&mut self, slot: usize) {
        if let Use::Prompt(t) = self.uses[slot] {
            self.uses[slot] = Use::Reply(t);
        }
    }
    pub fn idle(&mut self, slot: usize) {
        self.uses[slot] = Use::Idle;
        self.parked.retain(|p| p.slot != slot);
    }
    pub fn is_parked(&self, slot: usize) -> bool {
        self.parked.iter().any(|p| p.slot == slot)
    }

    /// Frees VRAM for `slot`: the K/V of an idle slot, else of the reply that came last, which waits in RAM. A prompt
    /// that is being read keeps its K/V, as only a reply can wait between two tokens. False when nothing can go.
    pub fn make_room(&mut self, kv: &mut impl Kv, slot: usize) -> Result<bool> {
        for s in 0..self.uses.len() {
            if s != slot && self.uses[s] == Use::Idle && kv.release(s)? {
                return Ok(true);
            }
        }
        let used: usize = self.parked.iter().flat_map(|p| &p.kv).map(Vec::len).sum();
        let limit = self.ram.saturating_sub(used);
        if limit == 0 {
            return Ok(false);
        }
        let mut others: Vec<(u64, usize)> = self
            .uses
            .iter()
            .enumerate()
            .filter(|&(s, _)| s != slot && !self.is_parked(s))
            .filter_map(|(s, u)| {
                if let Use::Reply(t) = u {
                    Some((*t, s))
                } else {
                    None
                }
            })
            .collect();
        others.sort_unstable_by(|a, b| b.cmp(a));
        for (since, s) in others {
            if let Some(kv) = kv.suspend(s, limit)? {
                self.parked.push(Parked { slot: s, since, kv });
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Before a step of the replies in `slots`: those that can take part. When all of them wait, the oldest comes back
    /// from RAM. A slot whose K/V cannot grow has its error.
    pub fn ready(&mut self, kv: &mut impl Kv, slots: &[usize]) -> Result<Vec<(usize, Result<()>)>> {
        if !slots.is_empty() && slots.iter().all(|&s| self.is_parked(s)) {
            self.unpark(kv)?;
        }
        let mut out = Vec::new();
        for &s in slots {
            if self.is_parked(s) {
                continue;
            }
            let grown = loop {
                match kv.grow(s) {
                    Ok(true) => break Ok(()),
                    Ok(false) => {
                        if !self.make_room(kv, s)? {
                            break Err(std::io::Error::new(
                                std::io::ErrorKind::OutOfMemory,
                                "no VRAM for the next token",
                            ));
                        }
                    }
                    Err(e) => break Err(e),
                }
            };
            out.push((s, grown));
        }
        // Growing a later slot may have parked an earlier one.
        out.retain(|(s, _)| !self.is_parked(*s));
        Ok(out)
    }

    fn unpark(&mut self, kv: &mut impl Kv) -> Result<()> {
        let Some(i) = (0..self.parked.len()).min_by_key(|&i| self.parked[i].since) else {
            return Ok(());
        };
        for s in 0..self.uses.len() {
            if self.uses[s] == Use::Idle {
                kv.release(s)?;
            }
        }
        // It stays parked when this fails, with its bytes.
        kv.resume(self.parked[i].slot, &self.parked[i].kv)?;
        self.parked.remove(i);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A card with room for `room` tokens. Each token is one byte.
    struct Card {
        room: usize,
        kv: Vec<Vec<u8>>,
    }
    impl Card {
        fn used(&self) -> usize {
            self.kv.iter().map(Vec::len).sum()
        }
    }
    impl Kv for Card {
        fn release(&mut self, s: usize) -> Result<bool> {
            Ok(!std::mem::take(&mut self.kv[s]).is_empty())
        }
        fn suspend(&mut self, s: usize, limit: usize) -> Result<Option<Vec<Vec<u8>>>> {
            Ok((self.kv[s].len() <= limit).then(|| vec![std::mem::take(&mut self.kv[s])]))
        }
        fn resume(&mut self, s: usize, kv: &[Vec<u8>]) -> Result<()> {
            self.kv[s] = kv[0].clone();
            assert!(self.used() <= self.room);
            Ok(())
        }
        fn grow(&mut self, s: usize) -> Result<bool> {
            let ok = self.used() < self.room;
            if ok {
                let n = self.kv[s].len();
                self.kv[s].push((10 * s + n) as u8);
            }
            Ok(ok)
        }
    }

    #[test]
    fn the_youngest_reply_waits_and_comes_back_whole() {
        let mut card = Card {
            room: 10,
            kv: vec![vec![0, 1, 2], vec![10, 11, 12], vec![7]],
        };
        let mut p = Parking::new(3, 100);
        for s in 0..2 {
            p.prompt(s);
            p.reply(s);
        }
        let ran = |p: &mut Parking, c: &mut Card, s: &[usize]| {
            p.ready(c, s)
                .unwrap()
                .into_iter()
                .map(|(s, r)| {
                    r.unwrap();
                    s
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(ran(&mut p, &mut card, &[0, 1]), [0, 1]);
        // Slot 2 is idle and gives way first, then the younger reply.
        assert_eq!(ran(&mut p, &mut card, &[0, 1]), [0, 1]);
        assert!(card.kv[2].is_empty());
        assert_eq!(ran(&mut p, &mut card, &[0, 1]), [0]);
        assert!(p.is_parked(1) && card.kv[1].is_empty());
        p.idle(0);
        assert_eq!(ran(&mut p, &mut card, &[1]), [1]);
        assert_eq!(card.kv[1], [10, 11, 12, 13, 14, 15]);
    }

    #[test]
    fn without_ram_the_slot_fails_and_the_others_keep_theirs() {
        let mut card = Card {
            room: 2,
            kv: vec![vec![0], vec![10]],
        };
        let mut p = Parking::new(2, 0);
        for s in 0..2 {
            p.prompt(s);
            p.reply(s);
        }
        assert!(
            p.ready(&mut card, &[0, 1])
                .unwrap()
                .iter()
                .all(|r| r.1.is_err())
        );
        assert_eq!(card.used(), 2);
        // A prompt never waits.
        let mut p = Parking::new(2, 100);
        p.prompt(0);
        p.prompt(1);
        assert!(!p.make_room(&mut card, 0).unwrap());
    }
}
