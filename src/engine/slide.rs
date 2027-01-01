//! Caches of layers whose tokens read only the last few: they forget the older rows, so a long text takes no more memory
//! than a short one. The rows stay in order, and now and then the last ones move to the front. All that a cache computes counts
//! from its oldest row, and only this knows how many came before.
use std::io::{Error, Result};

/// Rows that such a cache has room for beside its window. Fewer would move more often. Tests see many moves.
const SPARE: u32 = if cfg!(test) { 16 } else { 1024 };

/// The most rows of a cache for a text of `tokens`.
pub fn held(window: u32, tokens: u32) -> u32 {
    tokens.min((window - 1).saturating_add(SPARE))
}
/// What a mark has to copy of it. A cache with all rows needs no copy, as the first ones do not change.
pub fn marked(window: u32) -> u32 {
    if window == u32::MAX { 0 } else { window - 1 }
}

#[derive(Clone, Copy, Debug)]
pub struct Slide {
    window: u32,
    /// Initial attention-sink tokens pinned at `[0..sink]` that never leave the cache.
    sink: u32,
    /// Rows that the cache should have memory for.
    pub limit: u32,
    /// Tokens dropped after the sink prefix.
    gone: u32,
    /// Tokens at the begin of the last pass, to which `undo` can go back.
    floor: u32,
}
/// How a cache gets room for more rows.
#[derive(Debug, PartialEq, Eq)]
pub enum Room {
    Enough,
    /// The rows after `sink + drop` move down to `sink`. They do not overlap.
    Shift { sink: u32, drop: u32 },
    /// They go to new memory for `capacity` rows, preserving `[0..sink]` and `[sink + drop..]`.
    Move { sink: u32, drop: u32, capacity: u32 },
}
impl Slide {
    /// `window` is `u32::MAX` for a cache that keeps everything.
    pub fn new(window: u32, tokens: u32) -> Self {
        Self::with_sink(window, 0, tokens)
    }
    /// Sliding cache that pins the first `sink` tokens at `[0..sink]` and slides the rest.
    pub fn with_sink(window: u32, sink: u32, tokens: u32) -> Self {
        let sink = if window == u32::MAX { 0 } else { sink.min(window.saturating_sub(1)) };
        Self { window, sink, limit: held(window, tokens), gone: 0, floor: 0 }
    }
    pub fn sink(&self) -> u32 {
        self.sink
    }
    /// The text may have `tokens`. The rows that this needs memory for, if they are more than before.
    pub fn grow(&mut self, tokens: u32) -> u32 {
        self.limit = self.limit.max(held(self.window, tokens));
        self.limit
    }
    /// A pass begins after the `rows` that are there.
    pub fn begin(&mut self, rows: u32) {
        self.floor = self.gone + rows;
    }
    /// For `more` rows after those that are there.
    pub fn room(&self, rows: u32, more: u32, capacity: u32) -> Result<Room> {
        let full = || Error::other("K/V cache full");
        if rows.checked_add(more).ok_or_else(full)? <= capacity {
            return Ok(Room::Enough);
        }
        if self.window == u32::MAX {
            return Err(full());
        }
        let slidable = rows.saturating_sub(self.sink);
        let drop = self.floor.saturating_sub(self.window - 1).saturating_sub(self.gone).min(slidable);
        let (rest, need) = (slidable - drop, rows - drop + more);
        Ok(if need <= capacity && rest <= drop {
            Room::Shift { sink: self.sink, drop }
        } else {
            let capacity = if need <= self.limit { self.limit } else { need.checked_next_power_of_two().ok_or_else(full)? };
            Room::Move { sink: self.sink, drop, capacity }
        })
    }
    /// The first `n` rows are no longer there.
    pub fn dropped(&mut self, n: u32) {
        self.gone += n;
    }
    /// The rows that are left when the text is cut to `tokens`.
    pub fn cut(&mut self, tokens: u32) -> Result<u32> {
        let rows = tokens.checked_sub(self.gone).filter(|&n| self.gone == 0 || n >= self.window - 1);
        self.floor = self.floor.min(tokens);
        rows.ok_or_else(|| Error::other("the cache has forgotten what this place needs"))
    }
    /// The state of a cache that was saved with so many tokens before its oldest row, and `rows` of them.
    pub fn found(&mut self, gone: u32, rows: u32) {
        (self.gone, self.floor) = (gone, gone + rows);
    }
    pub fn gone(&self) -> u32 {
        self.gone
    }
    /// For a copy with only what the next tokens read of `rows`: how many of them, and its own state. None if a mark needs no copy.
    pub fn copy(&self, rows: u32) -> Option<(u32, Self)> {
        (self.window != u32::MAX).then(|| {
            let last = rows.min(self.window - 1);
            let gone = self.gone + rows - last;
            (last, Self { gone, floor: gone + last, ..*self })
        })
    }
}

#[test]
fn rows_go_when_nothing_needs_them() {
    let mut s = Slide::new(5, 1000);
    assert_eq!((s.limit, held(5, 7), marked(5), marked(u32::MAX)), (20, 7, 4, 0));
    s.begin(18);
    assert_eq!(s.room(18, 2, 20).unwrap(), Room::Enough);
    // The pass can be undone, and its first token reads four older ones.
    assert_eq!(s.room(18, 3, 20).unwrap(), Room::Shift { sink: 0, drop: 14 });
    s.dropped(14);
    assert_eq!(s.room(7, 40, 20).unwrap(), Room::Move { sink: 0, drop: 0, capacity: 64 });
    assert_eq!(s.cut(18).unwrap(), 4);
    assert!(s.cut(17).is_err());
    let (last, copy) = s.copy(6).unwrap();
    assert_eq!((last, copy.gone, copy.floor), (4, 16, 20));
    // Attention sinks stay pinned at `[0..sink]` while middle rows drop.
    let mut sunk = Slide::with_sink(8, 2, 1000);
    sunk.begin(22);
    assert_eq!(sunk.room(22, 2, 23).unwrap(), Room::Shift { sink: 2, drop: 15 });
    sunk.dropped(15);
    assert_eq!(sunk.gone(), 15);
    // Everything stays without a window.
    let mut all = Slide::new(u32::MAX, 30);
    all.begin(30);
    assert!(all.room(30, 1, 30).is_err() && all.copy(30).is_none());
    assert_eq!(all.cut(3).unwrap(), 3);
}
