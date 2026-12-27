//! Where images go in a prompt, and the way from an image file to rows for the text model.
use super::{
    Image, bad,
    encoder::{Encoder, Eyes, Patches, Shape},
};
use crate::engine::{compute::Decoder, rows::Area};
use std::{
    cell::RefCell,
    collections::VecDeque,
    hash::{DefaultHasher, Hash, Hasher},
    io::Result,
    path::Path,
    rc::Rc,
    sync::{Arc, Mutex},
};

/// How a text model writes an image in its prompts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Marks {
    /// Stands for a row of the image.
    pub image: u32,
    /// Around all of them.
    pub around: Option<(u32, u32)>,
    /// After each line, and after the last one.
    pub lines: Option<(u32, u32)>,
    /// Whether the model counts the rows and columns of an image in its positions.
    pub grid: bool,
}
impl Marks {
    /// An image in a prompt that `lay` is still to go through.
    pub fn short(&self) -> impl Iterator<Item = u32> {
        let (a, b) = self.around.unzip();
        a.into_iter().chain([self.image]).chain(b)
    }
}
/// An image as the encoder takes it. Copies share the patches.
#[derive(Clone)]
pub struct Sight {
    /// Another number for another file.
    pub hash: u64,
    pub patches: Arc<Patches>,
}
/// An image at its place in a text.
#[derive(Clone)]
pub struct Picture {
    pub area: Area,
    pub rows: Rc<Vec<f32>>,
}

/// Gives each image the tokens that it needs, where `ids` has just one.
pub fn lay(marks: &Marks, ids: &[u32], images: &[Sight]) -> Result<(Vec<u32>, Vec<Area>)> {
    if ids.iter().filter(|&&id| id == marks.image).count() != images.len() {
        return Err(bad("the prompt has another number of images"));
    }
    let (mut out, mut areas, mut images) = (Vec::with_capacity(ids.len()), vec![], images.iter());
    for &id in ids {
        let Some(s) = (if id == marks.image { images.next() } else { None }) else {
            out.push(id);
            continue;
        };
        let (at, across, down) = (out.len() as u32, s.patches.across, s.patches.down);
        for line in 1..=down {
            out.extend(std::iter::repeat_n(marks.image, across));
            out.extend(marks.lines.map(|(next, end)| if line == down { end } else { next }));
        }
        let grid = marks.grid.then_some((down as u32, across as u32));
        areas.push(Area { at, tokens: out.len() as u32 - at, grid, hash: s.hash });
    }
    Ok((out, areas))
}

/// Images that stay encoded, and those that stay cut, for the next turn of a chat.
const KEPT: usize = 16;
const CUT: usize = 8;

pub type Cut = fn(&Image, usize) -> Result<Patches>;
#[derive(Clone)]
enum Layout { External(Shape), Embedded(Cut) }

/// Makes image files ready for the encoder, on any thread.
#[derive(Clone)]
pub struct Cutter {
    pub marks: Marks,
    shape: Layout,
    /// The most rows of an image.
    most: usize,
    known: Arc<Mutex<VecDeque<Sight>>>,
}
impl Cutter {
    pub fn cut(&self, file: &[u8]) -> Result<Sight> {
        let mut h = DefaultHasher::new();
        file.hash(&mut h);
        let hash = h.finish();
        let known = || self.known.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = known().iter().find(|s| s.hash == hash) {
            return Ok(s.clone());
        }
        let image = Image::decode(file)?;
        let patches = match &self.shape {
            Layout::External(shape) => shape.cut(&image, self.most)?,
            Layout::Embedded(cut) => cut(&image, self.most)?,
        };
        let new = Sight { hash, patches: Arc::new(patches) };
        let mut known = known();
        known.push_back(new.clone());
        let over = known.len().saturating_sub(CUT);
        known.drain(..over);
        Ok(new)
    }
}

/// Reads images for a text model.
pub struct Viewer<C: Eyes> {
    encoder: Option<Encoder<C>>,
    cutter: Cutter,
    /// Their rows, with those between the lines.
    known: RefCell<VecDeque<(u64, Rc<Vec<f32>>)>>,
}
impl<C: Eyes> Viewer<C> {
    /// `most`: tokens of an image, not counting the ends of its lines.
    pub fn open<M: Decoder<C>>(path: impl AsRef<Path>, model: &M, most: usize) -> Result<Self> {
        let encoder = Encoder::open(path, model.compute())?;
        let marks = model.chat().images.ok_or_else(|| bad("this model reads no images"))?;
        if model.embed(&[marks.image])?.len() != encoder.shape.out || marks.lines.is_some() != encoder.between.is_some() {
            return Err(bad("this projector file is for another model"));
        }
        let cutter = Cutter { marks, shape: Layout::External(encoder.shape.clone()), most, known: Arc::default() };
        Ok(Self { encoder: Some(encoder), cutter, known: RefCell::default() })
    }
    pub fn embedded<M: Decoder<C>>(model: &M, most: usize) -> Option<Self> {
        let cutter = Cutter { marks: model.chat().images?, shape: Layout::Embedded(model.image_cutter()?), most, known: Arc::default() };
        Some(Self { encoder: None, cutter, known: RefCell::default() })
    }
    pub fn cutter(&self) -> &Cutter {
        &self.cutter
    }
    /// The rows of images that `lay` gave their places. Experts make room for the encoder and come back after it.
    pub fn see<M: Decoder<C>>(&self, model: &M, areas: &[Area], images: &[Sight]) -> Result<Vec<Picture>> {
        let mut new: Vec<&Sight> = vec![];
        for s in images {
            if !self.known.borrow().iter().any(|k| k.0 == s.hash) && !new.iter().any(|n| n.hash == s.hash) {
                new.push(s);
            }
        }
        let mut seen = Vec::with_capacity(new.len());
        if let Some(rows) = new.iter().map(|s| s.patches.across * s.patches.down).max() {
            let o = model.compute();
            let mut work = || {
                for s in &new {
                    let values = match &self.encoder {
                        Some(encoder) => Self::rows(encoder, o, &s.patches)?,
                        None => o.within("image", || model.encode_image(&s.patches))?,
                    };
                    seen.push((s.hash, Rc::new(values)));
                }
                Ok(())
            };
            if let (Some(encoder), Some(experts)) = (&self.encoder, model.experts()) {
                o.lend(&experts.borrow(), encoder.room(o, rows), work)?;
            } else {
                work()?;
            }
        }
        let mut known = self.known.borrow_mut();
        let of = |a: &Area| {
            let rows = seen.iter().chain(known.iter()).find(|s| s.0 == a.hash).map(|s| s.1.clone());
            Ok(Picture { area: a.clone(), rows: rows.ok_or_else(|| bad("an image is missing"))? })
        };
        let all = areas.iter().map(of).collect::<Result<Vec<_>>>()?;
        known.extend(seen);
        let over = known.len().saturating_sub(KEPT);
        known.drain(..over);
        Ok(all)
    }
    fn rows(encoder: &Encoder<C>, o: &C, p: &Patches) -> Result<Vec<f32>> {
        let rows = o.within("image", || o.host(&encoder.encode(o, p)?))?;
        let Some(between) = &encoder.between else { return Ok(rows) };
        let lines: Vec<&[f32]> = rows.chunks_exact(p.across * encoder.shape.out).collect();
        Ok(lines.join(&between[..]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_get_their_tokens() {
        let of = |across, down, hash| Sight { hash, patches: Arc::new(Patches { across, down, values: vec![] }) };
        let plain = Marks { image: 9, around: Some((7, 8)), lines: None, grid: true };
        assert_eq!(plain.short().collect::<Vec<_>>(), [7, 9, 8]);
        let (ids, p) = lay(&plain, &[1, 7, 9, 8, 2, 7, 9, 8], &[of(3, 2, 5), of(1, 1, 6)]).unwrap();
        assert_eq!(ids, [1, 7, 9, 9, 9, 9, 9, 9, 8, 2, 7, 9, 8]);
        assert_eq!(p[0], Area { at: 2, tokens: 6, grid: Some((2, 3)), hash: 5 });
        assert_eq!(p[1], Area { at: 11, tokens: 1, grid: Some((1, 1)), hash: 6 });
        let lines = Marks { image: 9, around: None, lines: Some((3, 4)), grid: false };
        let (ids, p) = lay(&lines, &[1, 9, 2], &[of(2, 2, 5)]).unwrap();
        assert_eq!(ids, [1, 9, 9, 3, 9, 9, 4, 2]);
        assert_eq!(p[0], Area { at: 1, tokens: 6, grid: None, hash: 5 });
        assert!(lay(&lines, &[1, 2], &[of(2, 2, 5)]).is_err() && lay(&lines, &[9], &[]).is_err());
    }
}
