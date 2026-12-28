//! Texts that had to leave the memory of the GPU. Their state waits in RAM, or in a file if there is a folder for it, so that a
//! conversation that comes back is copied and not read again. Only the process that wrote such a file can read it: it has no
//! name any more once it is open, or on Windows is closed to others, and is gone with the process.
use super::rows::Area;
use std::{
    fs::File,
    io::{Error, Read, Result, Seek, SeekFrom, Write},
    path::PathBuf,
    rc::Rc,
    sync::atomic::{AtomicU64, Ordering::Relaxed},
};

/// A shorter text is read again as fast.
const WORTH: usize = if cfg!(test) { 6 } else { 64 };

pub enum Bytes {
    Ram(Vec<u8>),
    File { file: Rc<File>, at: u64, len: usize },
}
impl Bytes {
    pub fn len(&self) -> usize {
        match self {
            Self::Ram(b) => b.len(),
            Self::File { len, .. } => *len,
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The first `n`.
    pub fn reader(&self, n: usize) -> Result<Box<dyn Read + '_>> {
        if n > self.len() {
            return Err(Error::other("a saved text is too short"));
        }
        Ok(match self {
            Self::Ram(b) => Box::new(&b[..n]),
            Self::File { file, at, .. } => {
                let mut file = &**file;
                file.seek(SeekFrom::Start(*at))?;
                Box::new(file.take(n as u64))
            }
        })
    }
    pub fn first(&self, n: usize) -> Result<Vec<u8>> {
        let mut out = vec![0; n];
        self.reader(n)?.read_exact(&mut out)?;
        Ok(out)
    }
}
pub fn bytes(x: &[f32]) -> Bytes {
    Bytes::Ram(x.iter().flat_map(|v| v.to_le_bytes()).collect())
}
pub fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// The state of a layer, as the one that computes with it wants it.
pub struct Kept {
    pub numbers: Vec<u32>,
    pub parts: Vec<Bytes>,
}
/// Where the rows of a cache are in a text: `[rows, base, gone]`.
#[derive(Clone, Copy)]
pub struct Rows {
    pub rows: u32,
    /// From this row on, the parts of an index key are there.
    pub base: u32,
    /// Tokens before the first row.
    pub gone: u32,
}
impl Rows {
    pub fn numbers(self) -> Vec<u32> {
        vec![self.rows, self.base, self.gone]
    }
    /// What of `p` a text has that ends after `tokens`.
    pub fn until(p: &Kept, tokens: u32) -> Result<Self> {
        let bad = || Error::other("a saved text does not reach this place");
        let &[all, base, gone] = &p.numbers[..] else { return Err(bad()) };
        let rows = tokens.checked_sub(gone).filter(|&n| n <= all).ok_or_else(bad)?;
        // Inside of the text, the place is one where a key ends.
        Ok(Self { rows, base: if rows == all { base } else { rows }, gone })
    }
}

/// The layers of a sequence, or at a mark those that cannot be cut.
pub type Layers = Vec<Option<Kept>>;
/// Hidden rows that a draft network has not read yet.
pub type Known = Vec<(Vec<f32>, usize)>;
pub struct State {
    pub text: Vec<u32>,
    pub areas: Vec<Area>,
    pub layers: Layers,
}
/// A place inside a text that it can go back to.
pub struct Place {
    pub tokens: usize,
    pub layers: Layers,
    pub draft: Option<(usize, Layers, Known)>,
}
pub struct Saved {
    pub state: State,
    pub places: Vec<Place>,
    pub draft: Option<(State, Known)>,
}
impl Saved {
    fn parts(&mut self) -> impl Iterator<Item = &mut Bytes> {
        let (draft, places) = (self.draft.iter_mut().flat_map(|d| &mut d.0.layers), self.places.iter_mut());
        let places = places.flat_map(|p| p.layers.iter_mut().chain(p.draft.iter_mut().flat_map(|d| &mut d.1)));
        self.state.layers.iter_mut().chain(draft).chain(places).flatten().flat_map(|p| &mut p.parts)
    }
    /// How many tokens at the start of `ids`, a text with these images, it can give.
    pub fn shared<'a>(&self, ids: &[u32], areas: impl IntoIterator<Item = &'a Area>) -> usize {
        let s = &self.state;
        let same = same(&s.text, &s.areas, &ids[..ids.len().saturating_sub(1)], areas);
        if same == s.text.len() {
            return same;
        }
        self.places.iter().map(|p| p.tokens).filter(|&t| t <= same).max().unwrap_or(0)
    }
}
/// How many tokens two texts share that have these images.
pub fn same<'a>(text: &[u32], own: &[Area], ids: &[u32], areas: impl IntoIterator<Item = &'a Area>) -> usize {
    let same = text.iter().zip(ids).take_while(|(a, b)| a == b).count();
    let (mut own, mut others) = (own.iter(), areas.into_iter());
    loop {
        match (own.next(), others.next()) {
            (Some(a), Some(b)) if a == b => {}
            (None, None) => return same,
            (a, b) => return [a, b].into_iter().flatten().map(|a| a.at as usize).fold(same, usize::min),
        }
    }
}

struct Entry {
    owner: u64,
    saved: Saved,
    size: usize,
    filed: bool,
}
/// How much may wait where, in bytes.
#[derive(Clone, Debug, Default)]
pub struct Limits {
    pub ram: usize,
    /// A folder, and what it may hold.
    pub files: Option<(PathBuf, usize)>,
}
/// The saved texts, the latest last.
#[derive(Default)]
pub struct Shelf {
    limits: Limits,
    all: Vec<Entry>,
}
impl Shelf {
    pub fn new(limits: Limits) -> Self {
        Self { limits, all: vec![] }
    }
    /// Whether a text of so many tokens is worth saving, and has room when it takes about `size` bytes.
    pub fn wants(&self, tokens: usize, size: usize) -> bool {
        let most = self.limits.files.as_ref().map_or(0, |f| f.1).max(self.limits.ram);
        tokens >= WORTH && most > 0 && size <= most
    }
    fn used(&self, filed: bool) -> usize {
        self.all.iter().filter(|e| e.filed == filed).map(|e| e.size).sum()
    }
    pub fn put(&mut self, owner: u64, mut saved: Saved) {
        // A longer text can do what its beginning could.
        self.all.retain(|e| e.owner != owner || !saved.state.text.starts_with(&e.saved.state.text));
        let size = saved.parts().map(|b| b.len()).sum();
        self.all.push(Entry { owner, saved, size, filed: false });
        while self.used(false) > self.limits.ram {
            // One that is too large for RAM does not push out the others.
            let large = self.all.iter().position(|e| !e.filed && e.size > self.limits.ram);
            let Some(oldest) = large.or_else(|| self.all.iter().position(|e| !e.filed)) else { break };
            if let Err(e) = self.file(oldest) {
                self.all.remove(oldest);
                if let Some((dir, _)) = &self.limits.files {
                    eprintln!("A text could not be saved in {}: {e}", dir.display());
                }
            }
        }
    }
    /// Moves a text from RAM to a file.
    fn file(&mut self, i: usize) -> Result<()> {
        let full = || Error::other("it is larger than the limit");
        let (dir, most) = self.limits.files.clone().ok_or_else(full)?;
        let size = self.all[i].size;
        if size > most {
            return Err(full());
        }
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let path = dir.join(format!("passivator-{}-{}.text", std::process::id(), COUNT.fetch_add(1, Relaxed)));
        let mut options = File::options();
        options.read(true).write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        // To read, write and delete, for nobody else, and FILE_FLAG_DELETE_ON_CLOSE. The system closes it after a crash too.
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.access_mode(0xc001_0000).share_mode(0).custom_flags(0x0400_0000);
        }
        let file = Rc::new(options.open(&path)?);
        // An open file stays until it is closed.
        #[cfg(not(windows))]
        std::fs::remove_file(&path)?;
        let (mut out, mut at) = (&*file, 0);
        let mut new = vec![];
        for part in self.all[i].saved.parts() {
            if let Bytes::Ram(b) = part {
                out.write_all(b)?;
                new.push(Bytes::File { file: file.clone(), at, len: b.len() });
                at += b.len() as u64;
            }
        }
        let e = &mut self.all[i];
        e.saved.parts().zip(new).for_each(|(old, new)| *old = new);
        e.filed = true;
        while self.used(true) > most {
            let Some(oldest) = self.all.iter().position(|e| e.filed) else { break };
            self.all.remove(oldest);
        }
        Ok(())
    }
    /// The text of `owner` for which `shared` is the highest, and that number.
    fn find(&self, owner: u64, shared: impl Fn(&Saved) -> usize) -> Option<(usize, usize)> {
        self.all.iter().enumerate().filter(|(_, e)| e.owner == owner).map(|(i, e)| (shared(&e.saved), i)).max().map(|(n, i)| (i, n))
    }
    /// How many tokens `take` would give. The text gets younger, so that it is still there then.
    pub fn best(&mut self, owner: u64, shared: impl Fn(&Saved) -> usize) -> usize {
        self.find(owner, shared).filter(|&(_, n)| n > 0).map_or(0, |(i, n)| {
            let e = self.all.remove(i);
            self.all.push(e);
            n
        })
    }
    /// The text that gives more than `least` tokens, and how many.
    pub fn take(&mut self, owner: u64, least: usize, shared: impl Fn(&Saved) -> usize) -> Option<(Saved, usize)> {
        self.find(owner, shared).filter(|&(_, n)| n > least).map(|(i, n)| (self.all.remove(i).saved, n))
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::fs;

    /// A text without any layers but one of `size` bytes.
    pub fn text(text: &[u32], size: usize) -> Saved {
        let part = (0..size).map(|i| (i + text.len()) as u8).collect();
        let layers = vec![Some(Kept { numbers: vec![], parts: vec![Bytes::Ram(part), Bytes::Ram(vec![9; 3])] })];
        let places = vec![Place { tokens: 4, layers: vec![None], draft: None }];
        Saved { state: State { text: text.to_vec(), areas: vec![], layers }, places, draft: None }
    }
    /// The same text after a stay in a file.
    pub fn filed(saved: Saved) -> Saved {
        let ids = saved.state.text.clone();
        let mut s = Shelf::new(Limits { ram: 0, files: Some((std::env::temp_dir(), usize::MAX)) });
        s.put(1, saved);
        assert!(s.all[0].filed);
        s.take(1, 0, |_| ids.len()).unwrap().0
    }
    fn get(s: &mut Shelf, owner: u64, ids: &[u32]) -> Option<(Vec<u8>, usize)> {
        let (saved, n) = s.take(owner, 0, |s| s.shared(ids, &[]))?;
        let parts = &saved.state.layers[0].as_ref().unwrap().parts;
        assert_eq!(parts[1].first(3).unwrap(), [9; 3]);
        assert!(parts[1].reader(4).is_err());
        Some((parts[0].first(parts[0].len()).unwrap(), n))
    }

    #[test]
    fn the_oldest_text_goes_first() {
        let mut s = Shelf::new(Limits { ram: 250, files: None });
        assert!(s.wants(WORTH, 250) && !s.wants(WORTH - 1, 0) && !s.wants(WORTH, 251) && !Shelf::default().wants(1000, 0));
        let ids = |n: u32| [n, 2, 3, 4, 5, 6];
        s.put(1, text(&ids(10), 100));
        s.put(1, text(&ids(20), 100));
        // The first one is asked for, so the second is older.
        assert_eq!(s.best(1, |s| s.shared(&[10, 2, 3, 4, 7, 8], &[])), 4, "up to the mark");
        assert_eq!(s.best(2, |s| s.shared(&ids(10), &[])), 0, "another owner");
        s.put(1, text(&ids(30), 100));
        assert!(get(&mut s, 1, &[20, 2, 3, 4, 5, 6, 7]).is_none());
        assert_eq!(get(&mut s, 1, &[10, 2, 3, 4, 5, 6, 7]).unwrap().1, 6);
        assert!(get(&mut s, 1, &[10, 2, 3, 4, 5, 6, 7]).is_none(), "taken");
        // The same text, longer.
        s.put(1, text(&[30, 2, 3, 4, 5, 6, 7], 100));
        assert_eq!(s.all.len(), 1);
        s.put(1, text(&ids(40), 300));
        assert_eq!(s.all.len(), 1, "too large, and the other stays");
        assert_eq!(get(&mut s, 1, &[30, 2, 3, 4, 5, 6, 7, 8]).unwrap().1, 7);
    }

    #[test]
    fn files_have_no_name_and_the_same_bytes() {
        let dir = std::env::temp_dir().join(format!("passivator-shelf-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let mut s = Shelf::new(Limits { ram: 110, files: Some((dir.clone(), 210)) });
        for n in 0..4 {
            s.put(1, text(&[n, 2, 3, 4, 5, 6, 7 + n], 100));
        }
        assert_eq!(s.all.iter().map(|e| e.filed).collect::<Vec<_>>(), [true, true, false]);
        // Windows shows them until they are closed.
        assert_eq!(fs::read_dir(&dir).unwrap().count(), if cfg!(windows) { 2 } else { 0 });
        for n in [2, 1, 3] {
            let (bytes, tokens) = get(&mut s, 1, &[n, 2, 3, 4, 5, 6, 7 + n, 0]).unwrap();
            assert_eq!((bytes, tokens), ((0..100).map(|i| i + 7).collect(), 7));
        }
        fs::remove_dir(&dir).unwrap();
    }
}
