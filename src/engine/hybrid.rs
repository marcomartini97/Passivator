//! Chunk, cache and slot lifecycle for models with a device pass and a host fallback.
//! A pass may decline before updating state. Once it starts, errors propagate to the
//! sequence boundary, which resets every affected slot.
use super::{
    Model,
    forward::{self, Tail},
};
use std::{
    io::{self, Result},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

fn ensure(ok: bool, why: impl FnOnce() -> String) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(io::Error::new(io::ErrorKind::InvalidInput, why()))
    }
}

/// Whether a prompt with `places` image tokens can take these rows, each of which should have `width` values.
fn check_images(places: usize, width: usize, rows: &[Vec<f32>]) -> Result<()> {
    ensure(places == rows.len(), || {
        format!("the prompt has room for {places} image rows but came with {}", rows.len())
    })?;
    match rows.iter().position(|row| row.len() != width) {
        None => Ok(()),
        Some(i) => ensure(false, || {
            format!("image row {i} has {} values where the model needs {width}", rows[i].len())
        }),
    }
}

pub trait Hybrid: Model {
    /// The token that stands for a row of an image.
    const IMAGE: u32;
    /// Values of a hidden row, and of a row of logits.
    fn width(&self) -> usize;
    fn vocab(&self) -> usize;
    fn toks_mut(&mut self) -> &mut Vec<u32>;
    /// Held while the device runs: forks share its transient buffers.
    fn guard(&self) -> Arc<Mutex<()>>;
    fn embedding(&self, id: u32, dst: &mut [f32]);
    /// The hidden rows of `n` tokens, all or only the last. None, before any state changed, when the host has to run them.
    fn device_rows(
        slots: &mut [&mut Self],
        emb: &[f32],
        n: usize,
        first: bool,
        all: bool,
    ) -> Result<Option<Vec<f32>>>;
    fn host_rows(&mut self, emb: &[f32], n: usize, all: bool) -> Result<Vec<f32>>;
    /// Logits of hidden rows, the last of `tokens` or all of them.
    fn project(&self, hidden: &[f32], tokens: usize) -> Vec<f32>;
    fn needs_history(&self) -> bool {
        false
    }
    fn history(&mut self, _emb: &[f32], _hidden: &[f32]) {}
    /// Before and after a chunk of `n` tokens: room for its scratch, and experts where they are used.
    fn make_expert_room(&self, _n: usize) -> Result<()> {
        Ok(())
    }
    fn place_experts(&self, _n: usize) -> Result<()> {
        Ok(())
    }
    /// What a device pass over `rows` rows took.
    fn took(&self, _rows: usize, _first: bool, _time: Duration) {}

    fn read_images(&mut self, ids: &[u32], images: &[Vec<f32>]) -> Result<Vec<f32>> {
        check_images(ids.iter().filter(|id| **id == Self::IMAGE).count(), self.width(), images)?;
        if ids.is_empty() {
            return Ok(vec![]);
        }
        self.toks_mut().extend_from_slice(ids);
        let logits = self.forward(ids, images);
        if logits.is_err() {
            self.reset();
        }
        logits
    }

    fn step_inner(&mut self, id: u32) -> Result<Vec<f32>> {
        self.toks_mut().push(id);
        self.forward(&[id], &[])
    }

    /// The caller has appended the tokens. A replay after draft rejection can
    /// therefore use the same path without advancing the token list twice.
    fn forward(&mut self, ids: &[u32], images: &[Vec<f32>]) -> Result<Vec<f32>> {
        let width = self.width();
        let mut features = images.iter();
        let guard = self.guard();
        let all = self.needs_history();
        let last = forward::feed(
            ids,
            self.chunk().max(1),
            Tail::Inline,
            |chunk, part| -> Result<_> {
                let n = chunk.len();
                let mut emb = vec![0.; n * width];
                for (&id, dst) in chunk.iter().zip(emb.chunks_exact_mut(width)) {
                    if id != Self::IMAGE {
                        self.embedding(id, dst);
                        continue;
                    }
                    dst.copy_from_slice(features.next().ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidInput, "image token without a row")
                    })?);
                }
                // Forks share transient device buffers. Release them between chunks.
                let _lock = guard.lock().unwrap_or_else(|e| e.into_inner());
                self.make_expert_room(n)?;
                let first = part.first && self.toks().len() <= ids.len();
                let t = Instant::now();
                let hidden = match Self::device_rows(&mut [self], &emb, n, first, all)? {
                    Some(rows) => {
                        self.took(n, first, t.elapsed());
                        rows
                    }
                    None => self.host_rows(&emb, n, all)?,
                };
                ensure(hidden.len() == if all { n * width } else { width }, || {
                    "wrong number of hidden rows".into()
                })?;
                self.place_experts(n)?;
                if !all {
                    return Ok(hidden);
                }
                self.history(&emb, &hidden);
                Ok(hidden[hidden.len() - width..].to_vec())
            },
        )?;
        Ok(self.project(&last, ids.len()))
    }
}

/// Each row advances one slot by one token. Cache placement uses the sequence
/// length of one, while timing and the device pass use the full row count.
pub fn decode<M: Hybrid>(slots: &mut [&mut M], ids: &[u32]) -> Result<Vec<Vec<f32>>> {
    forward::batch(
        slots,
        ids,
        |slots, ids| {
            if slots.len() == 1 {
                return Ok(None);
            }
            let guard = slots[0].guard();
            let _lock = guard.lock().unwrap_or_else(|e| e.into_inner());
            slots[0].make_expert_room(1)?;
            let t = Instant::now();
            let (vocab, width) = (slots[0].vocab(), slots[0].width());
            let mut emb = vec![0.; ids.len() * width];
            for (&id, dst) in ids.iter().zip(emb.chunks_exact_mut(width)) {
                slots[0].embedding(id, dst);
            }
            let Some(hidden) = M::device_rows(slots, &emb, ids.len(), false, true)? else {
                return Ok(None);
            };
            slots[0].took(ids.len(), false, t.elapsed());
            let logits = slots[0].project(&hidden, ids.len());
            ensure(logits.len() == ids.len() * vocab, || {
                "wrong number of batch logits".into()
            })?;
            slots[0].place_experts(1)?;
            Ok(Some(
                logits.chunks_exact(vocab).map(<[f32]>::to_vec).collect(),
            ))
        },
        |s, &id| s.step_inner(id),
        |s, &id, _| s.toks_mut().push(id),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Tiny {
        toks: Vec<u32>,
        gpu: bool,
        fails: bool,
        lock: Arc<Mutex<()>>,
        history: Vec<f32>,
        chunks: Vec<(usize, bool)>,
    }
    impl Model for Tiny {
        fn toks(&self) -> &[u32] {
            &self.toks
        }
        fn ctx(&self) -> usize {
            8
        }
        fn reset(&mut self) {
            self.toks.clear();
            self.history.clear();
        }
        fn rewind(&mut self, n: usize) -> Result<()> {
            self.toks.truncate(n);
            self.history.truncate(n);
            Ok(())
        }
        fn chunk(&self) -> usize {
            2
        }
        fn read(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
            self.read_images(ids, &[])
        }
        fn step(&mut self, id: u32) -> Result<Vec<f32>> {
            self.step_inner(id)
        }
    }
    impl Hybrid for Tiny {
        const IMAGE: u32 = u32::MAX;
        fn width(&self) -> usize {
            1
        }
        fn vocab(&self) -> usize {
            2
        }
        fn toks_mut(&mut self) -> &mut Vec<u32> {
            &mut self.toks
        }
        fn guard(&self) -> Arc<Mutex<()>> {
            self.lock.clone()
        }
        fn embedding(&self, id: u32, dst: &mut [f32]) {
            dst[0] = id as f32;
        }
        fn needs_history(&self) -> bool {
            true
        }
        fn history(&mut self, _: &[f32], hidden: &[f32]) {
            self.history.extend_from_slice(hidden);
        }
        fn device_rows(
            slots: &mut [&mut Self],
            emb: &[f32],
            n: usize,
            first: bool,
            all: bool,
        ) -> Result<Option<Vec<f32>>> {
            assert!(slots[0].lock.try_lock().is_err());
            assert!(all);
            slots[0].chunks.push((n, first));
            if slots[0].fails {
                return Err(io::Error::other("device lost"));
            }
            Ok(slots[0].gpu.then(|| emb.to_vec()))
        }
        fn host_rows(&mut self, emb: &[f32], _: usize, _: bool) -> Result<Vec<f32>> {
            Ok(emb.to_vec())
        }
        fn project(&self, hidden: &[f32], _: usize) -> Vec<f32> {
            hidden.iter().flat_map(|&x| [x, -x]).collect()
        }
    }

    #[test]
    fn a_failure_empties_the_sequence() {
        let mut a = Tiny {
            fails: true,
            ..Default::default()
        };
        assert!(a.read(&[1, 2, 3]).is_err());
        assert!(a.toks().is_empty());
        let mut b = Tiny {
            toks: vec![7],
            ..Default::default()
        };
        a.toks.push(6);
        assert!(decode(&mut [&mut a, &mut b], &[1, 2]).is_err());
        assert!(a.toks().is_empty() && b.toks().is_empty());
    }

    #[test]
    fn host_and_device_advance_the_same_rows() {
        for gpu in [false, true] {
            let mut a = Tiny {
                gpu,
                ..Default::default()
            };
            assert!(a.read_images(&[Tiny::IMAGE], &[]).is_err());
            assert!(a.toks().is_empty());
            let got = a
                .read_images(&[1, Tiny::IMAGE, Tiny::IMAGE], &[vec![2.], vec![3.]])
                .unwrap();
            assert_eq!(got, [3., -3.]);
            assert_eq!(a.history, [1., 2., 3.]);
            assert_eq!(a.chunks, [(2, true), (1, false)]);
            let mut b = Tiny {
                gpu,
                lock: a.lock.clone(),
                ..Default::default()
            };
            let logits = decode(&mut [&mut a, &mut b], &[4, 5]).unwrap();
            assert_eq!(logits, [vec![4., -4.], vec![5., -5.]]);
            assert_eq!(a.toks(), [1, Tiny::IMAGE, Tiny::IMAGE, 4]);
            assert_eq!(b.toks(), [5]);
            assert_eq!(a.chunks.len(), if gpu { 3 } else { 4 });
        }
    }
}
