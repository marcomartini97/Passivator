//! The GPU's half of `experts::relay`: it chooses the experts of a few rows itself and runs those in VRAM, while the host
//! splits misses between CPU and staged GPU execution.
use super::{
    Block, Engine, Vector,
    driver::{Buffer, Device, Shared},
    exl3::{Choices, Piece},
    ops::{ONES, Op, Pending, tensor_cores},
    rows::{Parts, Unit},
};
use crate::experts::{relay::{ANSWERED, INPUT, MOST_EXPERTS, MOST_USED, Relay}, routed::Routing};
use std::{io, rc::Rc};

fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, why)
}

/// Where the experts of a layer are in VRAM.
pub(crate) struct Slots {
    pub(super) table: Buffer,
    /// The second matrices of EXL3 experts, whose first ones `table` has.
    pub(super) back: Option<Buffer>,
    exl3: Option<Choices>,
    /// The row of each pick.
    index: Rc<Buffer>,
    pub(super) partial: bool,
    blocks: Vec<Block>,
    kinds: [u32; 3],
    gated: bool,
    pub(super) experts: u32,
    pub(super) used: u32,
    pub(super) cols: u32,
    rows: u32,
}
/// A choice for `rows` rows, whose letters start at word `at`.
pub(crate) struct Choice<'a> {
    pub(super) table: &'a Slots,
    shared: &'a Shared,
    at: usize,
    pub(super) rows: u32,
    pub(super) number: u32,
    pub(super) bias: Option<&'a Buffer>,
    pub(super) gating: u32,
    pub(super) scale: f32,
}

pub(super) fn gating_code(gating: crate::experts::routed::Gating) -> u32 {
    match gating {
        crate::experts::routed::Gating::Sigmoid => 0,
        crate::experts::routed::Gating::Softmax => 1,
        crate::experts::routed::Gating::SqrtSoftplus => 2,
    }
}
/// Whether the kernel can choose `used` of so many experts.
pub(super) fn fits(experts: usize, used: u32) -> bool {
    experts <= MOST_EXPERTS && (1..=MOST_USED.min(experts)).contains(&(used as usize))
}

impl Choice<'_> {
    pub(super) fn check(&self, d: &Rc<Device>) -> io::Result<()> {
        let end = self.at + self.rows as usize * self.spacing() as usize;
        let t = self.table;
        let known = fits(t.experts as usize, t.used);
        if self.shared.belongs(d) && end <= self.shared.len() && known { Ok(()) } else { Err(bad("letters outside their memory")) }
    }
    pub(super) fn letters(&self) -> u64 {
        self.shared.ptr + 4 * self.at as u64
    }
    pub(super) fn spacing(&self) -> u32 {
        spacing(self.table.cols as usize) as u32
    }
}
/// Words of a letter.
fn spacing(width: usize) -> usize {
    crate::experts::relay::spacing(width)
}
/// The letters of `relay`, shared with the GPU.
pub(crate) struct Post(Shared);

impl Engine {
    pub(crate) fn post(&self, r: &Relay) -> io::Result<Post> {
        self.0.share(r.words()).map(Post)
    }
    /// The experts of each row of `scores`, best first, and their weights, on their way to the host. None when the kernel
    /// cannot choose like this.
    pub(crate) fn best(&self, scores: &Vector, bias: Option<&Vector>, r: &Routing) -> io::Result<Option<Pending>> {
        if !fits(r.per_layer, r.used as u32)
            || (r.gating == crate::experts::routed::Gating::Softmax && bias.is_some())
        {
            return Ok(None);
        }
        let rows = super::shape_rows(scores.elements(), r.per_layer)?;
        let out = self.output(2 * rows as usize * r.used)?;
        self.0.run(Op::Best {
            scores: &scores.0, bias: bias.map(|b| &*b.0), out: &out.0, rows,
            experts: r.per_layer as u32, used: r.used as u32, gating: gating_code(r.gating), scale: r.scale,
        })?;
        self.read_later(&out).map(Some)
    }
    /// `cols` to `rows` and back, for the experts that are here. None when no kernel of this path takes their types.
    pub(crate) fn slots(&self, at: &[Option<Unit>], (gate, up, down): (Option<u32>, u32, u32), cols: u32, rows: u32, used: u32) -> io::Result<Option<Slots>> {
        let kinds = [gate.unwrap_or(up), up, down];
        let shapes = [[cols, rows], [cols, rows], [rows, cols]];
        if !fits(at.len(), used) || !kinds.iter().zip(shapes).all(|(&k, s)| tensor_cores(k, s[0])) {
            return Ok(None);
        }
        let mut sizes = [0; 3];
        for ((size, kind), shape) in sizes.iter_mut().zip(kinds).zip(shapes) {
            *size = crate::quant::blocks::bytes(kind, &shape.map(u64::from))? as usize;
        }
        let mut bytes = Vec::with_capacity(32 * at.len());
        for u in at {
            for i in 0..3 {
                let p = match u {
                    None => 0,
                    Some(u) => u.block.address(self, u.at[i], sizes[i]).filter(|_| u.at[i].is_multiple_of(4)).ok_or_else(|| bad("expert outside its block"))?,
                };
                bytes.extend(p.to_ne_bytes());
            }
            bytes.extend(0u64.to_ne_bytes());
        }
        let index: Vec<u8> = (0..ONES * used).flat_map(|i| (i / used).to_ne_bytes()).collect();
        Ok(Some(Slots {
            partial: at.iter().any(Option::is_none),
            table: self.0.upload(&mut &bytes[..], bytes.len(), true)?,
            back: None,
            exl3: None,
            index: Rc::new(self.0.upload(&mut &index[..], index.len(), true)?),
            blocks: at.iter().flatten().map(|u| u.block.clone()).collect(),
            kinds, gated: gate.is_some(), experts: at.len() as u32, used, cols, rows,
        }))
    }
    /// The same for EXL3 experts.
    pub(crate) fn exl3_slots(&self, at: &[Option<(Piece, Piece)>], cols: u32, rows: u32, used: u32) -> io::Result<Option<Slots>> {
        if !fits(at.len(), used) {
            return Ok(None);
        }
        let ([table, back], exl3) = Choices::new(self, at, [cols as usize, rows as usize], ONES * used)?;
        let index: Vec<u8> = (0..ONES * used).flat_map(|i| (i / used).to_ne_bytes()).collect();
        Ok(Some(Slots {
            partial: at.iter().any(Option::is_none),
            table, back: Some(back), exl3: Some(exl3),
            index: Rc::new(self.0.upload(&mut &index[..], index.len(), true)?),
            blocks: vec![], kinds: [0; 3], gated: false, experts: at.len() as u32, used, cols, rows,
        }))
    }
    /// Queues the choice for the rows of `input` and the experts that are here. `sent` runs as soon as the GPU is sure to
    /// ask. Queue independent work before picking up any staging plan.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn relayed(
        &self, t: &Slots, post: &Post, (at, number): (usize, u32), bias: Option<&Vector>, (gating, scale, cap): (u32, f32, f32),
        scores: &Vector, input: &Vector, sent: impl FnOnce() -> io::Result<()>, stage: impl FnOnce() -> io::Result<Option<Vector>>, during: &mut dyn FnMut() -> io::Result<()>,
    ) -> io::Result<Vector> {
        let rows = super::shape_rows(input.elements(), t.cols as usize)?;
        let count = rows * t.used;
        let c = Choice { table: t, shared: &post.0, at, rows, number, bias: bias.map(|b| &*b.0), gating, scale };
        let (parts, pairs) = (self.0.allocate(32 * count as usize, true)?, self.0.allocate(8 * count as usize, true)?);
        let back = t.back.as_ref().map(|_| self.0.allocate(32 * count as usize, true)).transpose()?;
        self.0.run(Op::Choose { c: &c, scores: &scores.0, input: &input.0, parts: &parts, back: back.as_ref(), pairs: &pairs })?;
        // The thread that `sent` tells needs the letters soon.
        self.0.start()?;
        sent()?;
        if rows > ONES {
            return Err(bad("too many rows"));
        }
        let y = if let (Some(exl3), Some(back)) = (&t.exl3, back) {
            exl3.run(self, [parts, back], &t.index, [t.cols, t.rows], count, (input, rows), cap)?
        } else {
            let parts = Parts {
                parts: [Some((parts, count)), None, None],
                index: t.index.clone(),
                _blocks: t.blocks.clone(),
                count, cols: t.cols, rows: t.rows, kinds: t.kinds, reach: rows,
            };
            self.unit_products(&parts, t.gated, cap, input)?
        };
        during()?;
        let extra = stage()?;
        if t.partial {
            for r in 0..rows as usize {
                self.0.wait_for(&post.0, at + r * spacing(t.cols as usize) + ANSWERED, number)?;
            }
        }
        let out = self.output(input.elements())?;
        self.0.run(Op::Collect { c: &c, x: &y.0, pairs: &pairs, out: &out.0 })?;
        match extra { Some(extra) => self.add(&out, &extra), None => Ok(out) }
    }
}
const _: () = assert!(INPUT == 80);

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, atomic::{AtomicU32, Ordering}};

    #[test]
    fn picks_must_fit_the_real_experts_and_shared_memory() {
        assert!(fits(1, 1));
        assert!(fits(MOST_EXPERTS, MOST_USED as u32));
        assert!(!fits(0, 1));
        assert!(!fits(12, 0));
        assert!(!fits(12, 13));
        assert!(!fits(MOST_EXPERTS + 1, 1));
        assert!(!fits(64, MOST_USED as u32 + 1));
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn the_choice_matches_a_sort() {
        let e = Engine::new(0).unwrap();
        for (experts, used, rows, softmax) in [
            (256usize, 8usize, 1usize, true), (256, 8, 5, true), (512, 4, 3, false), (32, 32, 2, true),
            (1, 1, 1, true), (12, 12, 2, false), (33, 8, 3, true), (1023, 32, 2, true),
        ] {
            let (cols, width) = (256usize, 256usize);
            let size = 4 * cols * width;
            // Every other expert is here.
            let block = e.block(3 * size).unwrap();
            let here = |x: usize| x % 2 == 0;
            let units: Vec<_> = (0..experts).map(|x| here(x).then(|| Unit { block: block.clone(), at: [0, size, 2 * size] })).collect();
            let t = e.slots(&units, (Some(0), 0, 0), cols as u32, width as u32, used as u32).unwrap().unwrap();
            let scores: Vec<f32> = (0..rows * experts).map(|i| ((i * 7919 + 13) % 997) as f32 / 100.0 - 5.0).collect();
            let input: Vec<f32> = (0..rows * cols).map(|i| i as f32).collect();
            let words: Arc<[AtomicU32]> = (0..rows * spacing(cols)).map(|_| AtomicU32::new(0)).collect();
            let shared = e.0.share(&words).unwrap();
            let c = Choice { table: &t, shared: &shared, at: 0, rows: rows as u32, number: 3, bias: None, gating: u32::from(softmax), scale: 1.5 };
            let (parts, pairs) = (e.0.allocate(32 * rows * used, true).unwrap(), e.0.allocate(8 * rows * used, true).unwrap());
            let (s, x) = (e.upload(&scores).unwrap(), e.upload(&input).unwrap());
            e.0.run(Op::Choose { c: &c, scores: &s.0, input: &x.0, parts: &parts, back: None, pairs: &pairs }).unwrap();
            e.synchronize().unwrap();
            for r in 0..rows {
                let letter: Vec<u32> = words[r * spacing(cols)..][..spacing(cols)].iter().map(|w| w.load(Ordering::Acquire)).collect();
                let s = &scores[r * experts..][..experts];
                let mut best: Vec<usize> = (0..experts).collect();
                best.sort_by(|&a, &b| s[b].total_cmp(&s[a]).then(a.cmp(&b)));
                best.truncate(used);
                let share = |x: usize| if softmax { (s[x] - s[best[0]]).exp() } else { 1.0 / (1.0 + (-s[x]).exp()) };
                let total: f32 = best.iter().map(|&x| share(x)).sum();
                for (i, &x) in best.iter().enumerate() {
                    assert_eq!(letter[16 + i], 3 << 12 | u32::from(!here(x)) << 11 | x as u32, "{experts} experts, row {r}, rank {i}");
                    let (w, want) = (f32::from_bits(letter[48 + i]), 1.5 * share(x) / total);
                    assert!((w - want).abs() < 1e-5, "weight {w}, not {want}");
                }
                let asks = best.iter().any(|&x| !here(x));
                assert_eq!((letter[0] == 3, letter[1] == 3), (asks, !asks));
                if asks {
                    let got: Vec<f32> = letter[INPUT..][..cols].iter().map(|&w| f32::from_bits(w)).collect();
                    assert_eq!(got, input[r * cols..][..cols]);
                }
            }
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn the_choice_for_many_rows_matches_a_sort() {
        let e = Engine::new(0).unwrap();
        for (experts, used, rows, gating, biased) in [
            (256usize, 8usize, 4096usize, crate::experts::routed::Gating::Softmax, false),
            (512, 4, 300, crate::experts::routed::Gating::Sigmoid, true),
            (32, 32, 33, crate::experts::routed::Gating::Sigmoid, false),
            (384, 8, 64, crate::experts::routed::Gating::SqrtSoftplus, true),
            (64, 4, 16, crate::experts::routed::Gating::SqrtSoftplus, false),
        ] {
            let r = Routing { per_layer: experts, used, latent: 1, width: 1, scale: 1.5, gating, cap: 1.0 };
            // Some scores of a row are equal.
            let scores: Vec<f32> = (0..rows * experts).map(|i| ((i * 7919 + i / experts * 31) % 251) as f32 / 25.0 - 5.0).collect();
            let bias: Vec<f32> = (0..experts).map(|x| (x * 37 % 11) as f32 / 50.0).collect();
            let gains = biased.then(|| e.upload(&bias).unwrap());
            let got = e.best(&e.upload(&scores).unwrap(), gains.as_ref(), &r).unwrap().unwrap().wait().unwrap();
            assert_eq!(got.len(), 2 * rows * used);
            let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
            let sqrt_softplus = |x: f32| {
                let sp = if x > 20.0 { x } else if x < -20.0 { x.exp() } else { (1.0 + x.exp()).ln() };
                sp.sqrt()
            };
            for (row, got) in got.chunks_exact(2 * used).enumerate() {
                let s = &scores[row * experts..][..experts];
                let key = |x: usize| {
                    if !biased {
                        s[x]
                    } else if gating == crate::experts::routed::Gating::SqrtSoftplus {
                        sqrt_softplus(s[x]) + bias[x]
                    } else {
                        sigmoid(s[x]) + bias[x]
                    }
                };
                let mut best: Vec<usize> = (0..experts).collect();
                best.sort_by(|&a, &b| key(b).total_cmp(&key(a)).then(a.cmp(&b)));
                best.truncate(used);
                let share = |x: usize| match gating {
                    crate::experts::routed::Gating::Softmax => (s[x] - s[best[0]]).exp(),
                    crate::experts::routed::Gating::Sigmoid => sigmoid(s[x]),
                    crate::experts::routed::Gating::SqrtSoftplus => sqrt_softplus(s[x]),
                };
                let total: f32 = best.iter().map(|&x| share(x)).sum();
                for (i, &x) in best.iter().enumerate() {
                    let (id, w, want) = (got[2 * i].to_bits() as usize, got[2 * i + 1], 1.5 * share(x) / total);
                    // Keys with a bias are rounded, so nearly equal ones may change places.
                    assert!(id == x || biased && (key(id) - key(x)).abs() < 1e-5, "{experts} experts, row {row}, rank {i}: {id}, not {x}");
                    assert!((w - want).abs() < 1e-4, "row {row}, rank {i}: weight {w}, not {want}");
                }
            }
        }
        // The kernel has no softmax with a bias.
        let (r, one) = (Routing { per_layer: 32, used: 2, latent: 1, width: 1, scale: 1.0, gating: crate::experts::routed::Gating::Softmax, cap: 1.0 }, e.upload(&[0.0; 32]).unwrap());
        assert!(e.best(&one, Some(&one), &r).unwrap().is_none());
    }
}
