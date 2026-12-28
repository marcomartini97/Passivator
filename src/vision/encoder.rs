//! From an image to rows for a text model: a transformer over patches, whose neighbours are then merged. The two kinds of
//! projector files differ in `Shape` and in the names of their tensors; the rest is the same.
//!
//! The matrices stay outside of GPU memory. They come one group after the other, while the GPU works on the one before.
use super::{
    Image, bad,
    resize::{Cubic, cubic},
};
use crate::{
    engine::compute::{Compute, Raw},
    experts::routed::Experts,
    shards::Shards,
    sys::parallel,
};
use std::{io::Result, path::Path, sync::Arc};

/// What happens to a row between two matrices. The numbers are those of `kernels/src/image.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Bend {
    None,
    /// GELU by way of tanh.
    GeluTanh,
    Gelu,
    /// SiLU of the first half times the second one.
    Gated,
}

/// How attention sees the patches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Heads {
    pub count: usize,
    /// Values of a head.
    pub size: usize,
    /// Whether neighbours turn together, or values half a head apart.
    pub near: bool,
}

/// Makes the matrices of a group, `cols` a multiple of 64.
pub type Source = Arc<dyn Fn(usize) -> Result<Vec<Raw>> + Send + Sync>;
/// Columns, rows and GGUF type of a matrix.
pub type Plan = (usize, usize, u32);

/// What an encoder needs beside the operations of a text model. A row may be longer than the input of a matrix is; then the
/// rest is zero.
pub trait Eyes: Compute {
    /// Groups of matrices that wait outside of GPU memory.
    type Groups;
    type Sheet;

    /// Gets the matrices of all groups ready. It may go on in the background.
    fn groups(&self, plan: &[Vec<Plan>], source: Source) -> Result<Self::Groups>;
    /// Room that `encode` needs beside the rows it has, for this many patches.
    fn window(&self, all: &Self::Groups) -> usize;
    /// Runs `work` with the matrices of group `i`. The groups come in order.
    fn group(&self, all: &Self::Groups, i: usize, work: &mut dyn FnMut(&[Self::Sheet]) -> Result<Self::Row>) -> Result<Self::Row>;
    /// `base + m x + bias`
    fn project(&self, m: &Self::Sheet, x: &Self::Row, bias: Option<&Self::Row>, base: Option<&Self::Row>) -> Result<Self::Row>;
    /// `base + down how(up x + bias[0]) + bias[1]`, where a gated activation comes out `scale` times as large.
    fn unit(&self, m: [&Self::Sheet; 2], x: &Self::Row, bias: [Option<&Self::Row>; 2], how: Bend, scale: f32, base: Option<&Self::Row>) -> Result<Self::Row>;
    /// Runs `work` with so many bytes of GPU memory free that experts give up, and brings those back after it.
    fn lend<T>(&self, _: &Experts, _bytes: usize, work: impl FnOnce() -> Result<T>) -> Result<T> {
        work()
    }
    /// Attention of every patch to every other. `qkv` has all queries of a patch, then its keys, then its values.
    fn look(&self, h: Heads, qkv: &Self::Row, turns: &Self::Row) -> Result<Self::Row>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Learned positions beside the rotary ones, layer norms and biases.
    Qwen,
    /// Rotary positions only, RMS norms, gated units and no biases.
    Pixtral,
}
/// The sizes in a projector file.
#[derive(Clone, Debug)]
pub struct Shape {
    pub kind: Kind,
    pub patch: usize,
    /// Patches that become one row, along each side.
    pub merge: usize,
    pub width: usize,
    pub hidden: usize,
    pub heads: Heads,
    pub blocks: usize,
    pub eps: f32,
    /// Values of a row for the text model.
    pub out: usize,
    /// The longest side in pixels.
    pub side: usize,
    pub mean: [f32; 3],
    pub deviation: [f32; 3],
    pub base: f32,
}

/// The most and the fewest pixels that Qwen's image processor makes of an image.
const PIXELS: (usize, usize) = (65_536, 16_777_216);
/// Inside a gated unit the values are so much smaller. Those of NemoChonk's last block do not fit half floats otherwise.
const SMALL: f32 = 1. / 64.;

/// An image cut into patches, those of a merged row one after the other.
pub struct Patches {
    /// Merged rows, across and down.
    pub across: usize,
    pub down: usize,
    /// `[patch][colour][y][x]`, filled up with zeros to a multiple of 64 values.
    pub values: Vec<f32>,
}

impl Shape {
    fn read(s: &Shards) -> Result<Self> {
        let of = |k: &str| s.int(&format!("vision.{k}"));
        let kind = if s.has("v.position_embd.weight") && s.has("v.blk.0.attn_qkv.weight") {
            Kind::Qwen
        } else if s.has("mm.patch_merger.weight") && s.has("v.blk.0.ffn_gate.weight") {
            Kind::Pixtral
        } else {
            return Err(bad("unknown kind of image projector"));
        };
        if s.metadata.arrays.get("clip.vision.is_deepstack_layers").is_some_and(|v| v.iter().any(|&v| v != 0)) {
            return Err(bad("projectors that feed several layers of the text model are not supported"));
        }
        let colours = |k: &str| {
            let v = s.metadata.reals.get(&format!("clip.vision.{k}")).and_then(|v| v.first_chunk::<3>()).copied();
            v.ok_or_else(|| bad("projector file without colour statistics"))
        };
        let (width, count) = (of("embedding_length")?, of("attention.head_count")?);
        let x = Self {
            kind,
            patch: of("patch_size")?,
            merge: of("spatial_merge_size")?,
            width,
            hidden: of("feed_forward_length")?,
            heads: Heads { count, size: width / count.max(1), near: kind == Kind::Pixtral },
            blocks: of("block_count")?,
            eps: s.real("vision.attention.layer_norm_epsilon")?,
            out: of("projection_dim")?,
            side: of("image_size")?,
            mean: colours("image_mean")?,
            deviation: colours("image_std")?,
            base: s.real("rope.freq_base").unwrap_or(10_000.),
        };
        let small = |n: usize, most: usize| (1..=most).contains(&n);
        let fits = small(x.patch, 64)
            && small(x.merge, 4)
            && small(x.width, 1 << 14)
            && x.width.is_multiple_of(64)
            && small(x.hidden, 1 << 15)
            && small(x.blocks, 256)
            && small(x.out, 1 << 15)
            && small(x.side, 1 << 14)
            && x.heads.count * x.heads.size == x.width
            && x.heads.size.is_multiple_of(4)
            && small(x.heads.size, 128)
            && (x.width * x.merge * x.merge).is_multiple_of(64)
            && x.deviation.iter().all(|d| *d > 0.);
        if fits { Ok(x) } else { Err(bad("unsupported image projector")) }
    }
    /// Pixels along the side of a merged row.
    fn cell(&self) -> usize {
        self.patch * self.merge
    }
    /// The size in merged rows, across and down, that an image gets. At most `most` rows.
    pub fn grid(&self, width: usize, height: usize, most: usize) -> Result<(usize, usize)> {
        let cell = self.cell();
        let most = most.max(1);
        if width == 0 || height == 0 || width.max(height) / width.min(height) > 200 {
            return Err(bad("the image is too narrow"));
        }
        let (w, h) = (width as f64, height as f64);
        let shrunk = |pixels: usize| {
            let by = (w * h / pixels as f64).sqrt();
            let side = |x: f64| ((x / by / cell as f64).floor() as usize).max(1);
            (side(w), side(h))
        };
        let (x, y) = match self.kind {
            Kind::Qwen => {
                let near = |x: usize| ((x as f64 / cell as f64).round_ties_even() as usize).max(1);
                let (x, y) = (near(width), near(height));
                if x * y * cell * cell > PIXELS.1 {
                    shrunk(PIXELS.1)
                } else if x * y * cell * cell < PIXELS.0 {
                    let by = (PIXELS.0 as f64 / (w * h)).sqrt();
                    let side = |x: f64| (x * by / cell as f64).ceil() as usize;
                    (side(w), side(h))
                } else {
                    (x, y)
                }
            }
            Kind::Pixtral => {
                let by = (w.max(h) / self.side as f64).max(1.);
                let side = |x: f64| ((x / by).round_ties_even() as usize).max(1).div_ceil(cell);
                (side(w), side(h))
            }
        };
        let (x, y) = if x * y > most { shrunk(most * cell * cell) } else { (x, y) };
        // Of a very narrow image one side stays at a row while the other is still too long.
        Ok((x.min(most / y.min(most)), y.min(most)))
    }
    pub fn cut(&self, image: &Image, most: usize) -> Result<Patches> {
        let (across, down) = self.grid(image.width, image.height, most)?;
        let how = Cubic { slope: if self.kind == Kind::Qwen { -0.5 } else { -0.75 }, smooth: self.kind == Kind::Qwen };
        let (p, m, cell) = (self.patch, self.merge, self.cell());
        let x = cubic(image, across * cell, down * cell, how);
        let size = (3 * p * p).next_multiple_of(64);
        let mut values = vec![0.; across * down * m * m * size];
        parallel::chunks(&mut values, size, |i, out| {
            let (px, py) = self.place(i, across);
            for (i, line) in (0..p).map(|y| &x[3 * ((py * p + y) * across * cell + px * p)..][..3 * p]).enumerate() {
                for (j, v) in line.as_chunks::<3>().0.iter().enumerate() {
                    (0..3).for_each(|c| out[(c * p + i) * p + j] = (v[c] / 255. - self.mean[c]) / self.deviation[c]);
                }
            }
        });
        Ok(Patches { across, down, values })
    }
    /// Column and row of patch `i`.
    fn place(&self, i: usize, across: usize) -> (usize, usize) {
        let (m, cell) = (self.merge, i / (self.merge * self.merge));
        (cell % across * m + i % m, cell / across * m + i / m % m)
    }
    /// Cosine and sine of each pair of a head, for each patch. The first half of the pairs turns with the row.
    fn turns(&self, across: usize, down: usize) -> Vec<f32> {
        let (size, quarter) = (self.heads.size, self.heads.size / 4);
        let speed = |i: usize, late: usize| f64::from(self.base).powf(-((4 * i + late) as f64) / size as f64);
        // Pixtral's columns turn at the speeds between those of its rows.
        let late = if self.kind == Kind::Pixtral { 2 } else { 0 };
        let mut out = Vec::with_capacity(across * down * self.merge * self.merge * size);
        for i in 0..across * down * self.merge * self.merge {
            let (x, y) = self.place(i, across);
            let angles = (0..quarter).map(|i| y as f64 * speed(i, 0)).chain((0..quarter).map(|i| x as f64 * speed(i, late)));
            out.extend(angles.flat_map(|a| [a.cos() as f32, a.sin() as f32]));
        }
        out
    }
    /// The learned position of each patch: between the four nearest of a square whose corners are those of the image.
    fn positions(&self, table: &[f32], across: usize, down: usize) -> Vec<f32> {
        let (w, side) = (self.width, (table.len() / self.width).isqrt());
        let (cols, rows) = (across * self.merge, down * self.merge);
        let near = |i: usize, n: usize| {
            let at = if n > 1 { i as f32 * (side - 1) as f32 / (n - 1) as f32 } else { 0. };
            let first = (at as usize).min(side - 1);
            (first, (first + 1).min(side - 1), at - first as f32)
        };
        let mut out = vec![0.; cols * rows * w];
        parallel::chunks(&mut out, w, |i, out| {
            let (x, y) = self.place(i, across);
            let ((x0, x1, right), (y0, y1, low)) = (near(x, cols), near(y, rows));
            for (x, y, part) in [(x0, y0, (1. - right) * (1. - low)), (x1, y0, right * (1. - low)), (x0, y1, (1. - right) * low), (x1, y1, right * low)] {
                out.iter_mut().zip(&table[(y * side + x) * w..]).for_each(|(o, t)| *o += part * t);
            }
        });
        out
    }

    /// The matrices of all groups: that of the patches, those of each block, and those behind the last one.
    fn plan(&self, s: &Shards) -> Result<Vec<Vec<Named>>> {
        let (w, cells) = (self.width, self.merge * self.merge);
        let of = |names: &[&str], cols: usize, rows: usize| Named { names: names.iter().map(|n| format!("{n}.weight")).collect(), cols, rows, scale: 1., how: Join::Below, patch: 0 };
        let inside = |i: usize, names: &[&str], cols, rows| {
            let names: Vec<String> = names.iter().map(|n| format!("v.blk.{i}.{n}")).collect();
            of(&names.iter().map(String::as_str).collect::<Vec<_>>(), cols, rows)
        };
        let pixels = 3 * self.patch * self.patch;
        let mut first = Named { patch: self.patch, ..of(&["v.patch_embd"], pixels, w) };
        if s.has("v.patch_embd.weight.1") {
            // One for each frame of a video. Those of an image are the same.
            first.names.push("v.patch_embd.weight.1".into());
            first.how = Join::Sum;
        }
        let mut all = vec![vec![first]];
        for i in 0..self.blocks {
            all.push(match self.kind {
                Kind::Qwen => vec![
                    inside(i, &["attn_qkv"], w, 3 * w),
                    inside(i, &["attn_out"], w, w),
                    inside(i, &["ffn_up"], w, self.hidden),
                    inside(i, &["ffn_down"], self.hidden, w),
                ],
                Kind::Pixtral => vec![
                    inside(i, &["attn_q", "attn_k", "attn_v"], w, 3 * w),
                    inside(i, &["attn_out"], w, w),
                    inside(i, &["ffn_gate", "ffn_up"], w, 2 * self.hidden),
                    Named { scale: 1. / SMALL, ..inside(i, &["ffn_down"], self.hidden, w) },
                ],
            });
        }
        all.push(match self.kind {
            Kind::Qwen => vec![of(&["mm.0"], cells * w, cells * w), of(&["mm.2"], cells * w, self.out)],
            // Its input has the same value of all four patches together.
            Kind::Pixtral => vec![Named { how: Join::Mixed(cells), ..of(&["mm.patch_merger"], cells * w, w) }, of(&["mm.1"], w, self.out), of(&["mm.2"], self.out, self.out)],
        });
        Ok(all)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Join {
    /// The rows of one tensor after those of the other.
    Below,
    Sum,
    /// One tensor, whose columns count the patches of a cell first.
    Mixed(usize),
}
/// A matrix made of one or more tensors.
struct Named {
    names: Vec<String>,
    cols: usize,
    rows: usize,
    scale: f32,
    how: Join,
    /// The side of a patch, when the columns are pixels.
    patch: usize,
}
impl Named {
    /// The type it gets, which is that of the file.
    fn kind(&self, s: &Shards) -> Result<u32> {
        let kind = s.place_of(&self.names[0])?.1.kind;
        Ok(if self.how == Join::Sum || !matches!(kind, 0 | 1 | 30) { 0 } else { kind })
    }
    fn wide(&self) -> usize {
        self.cols.next_multiple_of(64)
    }
    fn make(&self, s: &Shards) -> Result<Raw> {
        let (kind, wide) = (self.kind(s)?, self.wide());
        let each = if self.how == Join::Sum { self.rows } else { self.rows / self.names.len() };
        let dims = if self.patch > 0 { vec![self.patch, self.patch, 3, each] } else { vec![self.cols, each] };
        let parts = self.names.iter().map(|n| s.raw(n, &dims)).collect::<Result<Vec<_>>>()?;
        let dims = vec![wide as u64, self.rows as u64];
        // Most matrices are this simple, and there are gigabytes of them.
        if self.how == Join::Below && (kind == 30 || kind == 1 && self.scale == 1.) {
            if self.scale == 1. && wide == self.cols {
                let mut parts = parts.into_iter().map(|p| p.data);
                let mut data = parts.next().unwrap_or_default();
                parts.for_each(|p| data.extend(p));
                return Ok(Raw { kind, dims, data });
            }
            let mut data = vec![0; 2 * wide * self.rows];
            parallel::chunks(&mut data, 2 * wide, |row, out| {
                let x = &parts[row / each].data[row % each * 2 * self.cols..][..2 * self.cols];
                if self.scale == 1. {
                    return out[..x.len()].copy_from_slice(x);
                }
                for (out, x) in out.as_chunks_mut::<2>().0.iter_mut().zip(x.as_chunks::<2>().0) {
                    // Exact, as the scale is a power of two.
                    let v = f32::from_bits(u32::from(u16::from_le_bytes(*x)) << 16) * self.scale;
                    *out = ((v.to_bits() >> 16) as u16).to_le_bytes();
                }
            });
            return Ok(Raw { kind, dims, data });
        }
        if self.how == Join::Below && self.scale == 1. && parts.iter().all(|p| p.kind == kind) && wide == self.cols {
            return Ok(Raw { kind, dims, data: parts.into_iter().flat_map(|p| p.data).collect() });
        }
        let mut x = parts[0].floats()?;
        for p in &parts[1..] {
            let more = p.floats()?;
            if self.how == Join::Sum {
                x.iter_mut().zip(&more).for_each(|(x, y)| *x += y);
            } else {
                x.extend(more);
            }
        }
        let bytes = if kind == 0 { 4 } else { 2 };
        let mut data = vec![0; wide * self.rows * bytes];
        parallel::chunks(&mut data, wide * bytes, |row, out| {
            let x = &x[row * self.cols..][..self.cols];
            for (i, out) in out.chunks_exact_mut(bytes).take(self.cols).enumerate() {
                let from = if let Join::Mixed(cells) = self.how { i % (self.cols / cells) * cells + i / (self.cols / cells) } else { i };
                let v = x[from] * self.scale;
                match kind {
                    0 => out.copy_from_slice(&v.to_le_bytes()),
                    1 => out.copy_from_slice(&crate::quant::half::from_f32(v).to_le_bytes()),
                    _ => out.copy_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes()),
                }
            }
        });
        Ok(Raw { kind, dims, data })
    }
}

/// Gain, and bias if the norm has one.
type Norm<R> = (R, Option<R>);
struct Block<R> {
    norms: [Norm<R>; 2],
    /// Of the four matrices.
    bias: [Option<R>; 4],
}
pub struct Encoder<C: Eyes> {
    pub shape: Shape,
    groups: C::Groups,
    first: Option<C::Row>,
    before: Option<Norm<C::Row>>,
    positions: Option<Vec<f32>>,
    blocks: Vec<Block<C::Row>>,
    after: Norm<C::Row>,
    last: [Option<C::Row>; 2],
    /// The row between two lines of an image, if the text model wants one.
    pub between: Option<Vec<f32>>,
}

impl<C: Eyes> Encoder<C> {
    pub fn open(path: impl AsRef<Path>, o: &C) -> Result<Self> {
        let s = Shards::open(path)?;
        Self::new(Shape::read(&s)?, s, o)
    }
    fn new(c: Shape, s: Shards, o: &C) -> Result<Self> {
        let s = Arc::new(s);
        let row = |name: &str, n: usize| o.row(&s.floats(name, &[n])?);
        let maybe = |name: String, n: usize| if s.has(&name) { row(&name, n).map(Some) } else { Ok(None) };
        let norm = |name: &str| Ok::<_, std::io::Error>((row(&format!("{name}.weight"), c.width)?, maybe(format!("{name}.bias"), c.width)?));
        let blocks = (0..c.blocks).map(|i| {
            let n = |what: &str| format!("v.blk.{i}.{what}");
            let bias = [("attn_qkv", 3 * c.width), ("attn_out", c.width), ("ffn_up", c.hidden), ("ffn_down", c.width)];
            let [a, b, d, e] = bias.map(|(name, size)| maybe(n(&format!("{name}.bias")), size));
            Ok(Block { norms: [norm(&n("ln1"))?, norm(&n("ln2"))?], bias: [a?, b?, d?, e?] })
        });
        let cells = c.merge * c.merge;
        let positions = if c.kind == Kind::Qwen {
            let x = s.raw("v.position_embd.weight", &s.place_of("v.position_embd.weight")?.1.dims.iter().map(|&d| d as usize).collect::<Vec<_>>())?;
            let n = x.dims.get(1).copied().unwrap_or(0) as usize;
            if x.dims[0] != c.width as u64 || n == 0 || n.isqrt().pow(2) != n {
                return Err(bad("the learned positions are no square"));
            }
            Some(x.floats()?)
        } else {
            None
        };
        let named = Arc::new(c.plan(&s)?);
        let plan = named.iter().map(|g| g.iter().map(|m| Ok((m.wide(), m.rows, m.kind(&s)?))).collect()).collect::<Result<Vec<_>>>()?;
        let between = if s.has("v.token_embd.img_break") { Some(s.floats("v.token_embd.img_break", &[c.out])?) } else { None };
        Ok(Self {
            first: maybe("v.patch_embd.bias".into(), c.width)?,
            before: if s.has("v.pre_ln.weight") { Some(norm("v.pre_ln")?) } else { None },
            positions,
            blocks: blocks.collect::<Result<_>>()?,
            after: norm(if c.kind == Kind::Qwen { "v.post_ln" } else { "mm.input_norm" })?,
            last: if c.kind == Kind::Qwen { [maybe("mm.0.bias".into(), cells * c.width)?, maybe("mm.2.bias".into(), c.out)?] } else { [None, None] },
            between,
            groups: {
                let (s, named) = (s.clone(), named.clone());
                o.groups(&plan, Arc::new(move |i| named[i].iter().map(|m| m.make(&s)).collect()))?
            },
            shape: c,
        })
    }
    /// GPU memory that `encode` takes for so many merged rows.
    pub fn room(&self, o: &C, rows: usize) -> usize {
        let (c, n) = (&self.shape, rows * self.shape.merge * self.shape.merge);
        // The rows, their normed copy, and `qkv` as floats and half floats, with some for the heads and the scores.
        o.window(&self.groups) + n * c.width * 4 * 9 + (192 << 20)
    }
    fn norm(&self, o: &C, x: &C::Row, (gain, bias): &Norm<C::Row>) -> Result<C::Row> {
        match bias {
            Some(b) => o.layer_norm(x, gain, b, self.shape.eps),
            None => o.rms_norm(x, gain, self.shape.eps),
        }
    }
    /// A row for each merged patch, line by line.
    pub fn encode(&self, o: &C, p: &Patches) -> Result<C::Row> {
        let c = &self.shape;
        let (x, turns) = (o.row(&p.values)?, o.row(&c.turns(p.across, p.down))?);
        let places = self.positions.as_ref().map(|t| o.row(&c.positions(t, p.across, p.down))).transpose()?;
        let mut x = o.group(&self.groups, 0, &mut |m| o.project(&m[0], &x, self.first.as_ref(), places.as_ref()))?;
        drop(places);
        if let Some(n) = &self.before {
            x = self.norm(o, &x, n)?;
        }
        let (how, scale) = if c.kind == Kind::Qwen { (Bend::GeluTanh, 1.) } else { (Bend::Gated, SMALL) };
        for (i, b) in self.blocks.iter().enumerate() {
            let [qkv, out, up, down] = b.bias.each_ref().map(Option::as_ref);
            x = o.group(&self.groups, 1 + i, &mut |m| {
                let all = o.project(&m[0], &self.norm(o, &x, &b.norms[0])?, qkv, None)?;
                let y = o.look(c.heads, &all, &turns)?;
                drop(all);
                let x = o.project(&m[1], &y, out, Some(&x))?;
                o.unit([&m[2], &m[3]], &self.norm(o, &x, &b.norms[1])?, [up, down], how, scale, Some(&x))
            })?;
        }
        let x = self.norm(o, &x, &self.after)?;
        let bias = self.last.each_ref().map(Option::as_ref);
        o.group(&self.groups, 1 + c.blocks, &mut |m| match c.kind {
            Kind::Qwen => o.unit([&m[0], &m[1]], &x, bias, Bend::Gelu, 1., None),
            Kind::Pixtral => o.unit([&m[1], &m[2]], &o.project(&m[0], &x, None, None)?, bias, Bend::Gelu, 1., None),
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{cpu::compute::Cpu, shards};

    pub(crate) fn shape(kind: Kind) -> Shape {
        let qwen = kind == Kind::Qwen;
        // As in the real files, some lengths are no multiple of 64.
        let (heads, size) = if qwen { (8, 24) } else { (3, 64) };
        Shape {
            kind,
            patch: if qwen { 8 } else { 6 },
            merge: 2,
            width: 192,
            hidden: if qwen { 268 } else { 320 },
            heads: Heads { count: heads, size, near: !qwen },
            blocks: 5,
            eps: 1e-5,
            out: 128,
            side: 120,
            mean: [0.5, 0.4, 0.3],
            deviation: [0.5, 0.3, 0.2],
            base: 10_000.,
        }
    }
    /// A projector file with random weights.
    pub(crate) fn file(c: &Shape, name: &str) -> std::path::PathBuf {
        let mut state = 1u64;
        let mut noise = |n: usize, by: f32, around: f32| -> Vec<f32> {
            let mut next = || {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (state >> 40) as f32 / (1 << 24) as f32 - 0.5
            };
            (0..n).map(|_| around + by * next()).collect()
        };
        let (w, qwen, cells) = (c.width, c.kind == Kind::Qwen, c.merge * c.merge);
        let mut all = Vec::new();
        let mut put = |name: String, dims: &[usize], half: bool, around: f32| {
            let by = if dims.len() > 1 { 3.4 / (dims[0] as f32).sqrt() } else { 0.4 };
            let x = noise(dims.iter().product(), by, around);
            let dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
            let data = x.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
            all.push((name, if half { Raw { kind: 30, dims, data } } else { Raw::of_floats(&x, dims) }));
        };
        let matrix = |put: &mut dyn FnMut(String, &[usize], bool, f32), name: String, cols: usize, rows: usize| {
            put(format!("{name}.weight"), &[cols, rows], true, 0.);
            if qwen {
                put(format!("{name}.bias"), &[rows], false, 0.);
            }
        };
        let norm = |put: &mut dyn FnMut(String, &[usize], bool, f32), name: String| {
            put(format!("{name}.weight"), &[w], false, 1.);
            if qwen {
                put(format!("{name}.bias"), &[w], false, 0.);
            }
        };
        put("v.patch_embd.weight".into(), &[c.patch, c.patch, 3, w], false, 0.);
        if qwen {
            put("v.patch_embd.weight.1".into(), &[c.patch, c.patch, 3, w], false, 0.);
            put("v.patch_embd.bias".into(), &[w], false, 0.);
            put("v.position_embd.weight".into(), &[w, 36], false, 0.);
        } else {
            norm(&mut put, "v.pre_ln".into());
            put("v.token_embd.img_break".into(), &[c.out], false, 0.);
        }
        for i in 0..c.blocks {
            let n = |what: &str| format!("v.blk.{i}.{what}");
            norm(&mut put, n("ln1"));
            norm(&mut put, n("ln2"));
            matrix(&mut put, n("attn_out"), w, w);
            matrix(&mut put, n("ffn_down"), c.hidden, w);
            matrix(&mut put, n("ffn_up"), w, c.hidden);
            let more = if qwen { vec![("attn_qkv", 3 * w)] } else { vec![("attn_q", w), ("attn_k", w), ("attn_v", w), ("ffn_gate", c.hidden)] };
            more.into_iter().for_each(|(name, rows)| matrix(&mut put, n(name), w, rows));
        }
        if qwen {
            norm(&mut put, "v.post_ln".into());
            matrix(&mut put, "mm.0".into(), cells * w, cells * w);
            matrix(&mut put, "mm.2".into(), cells * w, c.out);
        } else {
            norm(&mut put, "mm.input_norm".into());
            matrix(&mut put, "mm.patch_merger".into(), cells * w, w);
            matrix(&mut put, "mm.1".into(), w, c.out);
            matrix(&mut put, "mm.2".into(), c.out, c.out);
        }
        let path = std::env::temp_dir().join(format!("passivator-{name}-{:?}-{}.gguf", c.kind, std::process::id()));
        shards::write(&path, "clip", &[], &[], &[], &all);
        path
    }
    pub(crate) fn picture(width: usize, height: usize) -> Image {
        let rgb = (0..width * height).flat_map(|i| [i * 7 % 251, (i / width) * 5 % 256, (i % width) * (i / width) % 256].map(|v| v as u8)).collect();
        Image { width, height, rgb }
    }
    /// The rows of both kinds for images of several sizes, on `o` and on the CPU.
    #[cfg(any(backend = "cuda", backend = "vulkan"))]
    pub(crate) fn same_as_on_the_cpu<C: Eyes>(o: &C, most: f64) {
        for kind in [Kind::Qwen, Kind::Pixtral] {
            let c = shape(kind);
            let path = file(&c, "eyes");
            let open = || Shards::open(&path).unwrap();
            let (here, there) = (Encoder::new(c.clone(), open(), o).unwrap(), Encoder::new(c.clone(), open(), &Cpu).unwrap());
            // One merged row, a few, and more patches than half floats go in at once.
            for (w, h, rows) in [(10, 12, 1), (50, 90, 12), (300, 200, 70), (300, 200, 1000)] {
                let p = c.cut(&picture(w, h), rows).unwrap();
                let y = o.host(&here.encode(o, &p).unwrap()).unwrap();
                let want = there.encode(&Cpu, &p).unwrap();
                assert_eq!((y.len(), want.len()), (p.across * p.down * c.out, y.len()));
                let (off, size) = y.iter().zip(&want).fold((0., 0.), |(o, s), (a, b)| (o + f64::from(a - b).powi(2), s + f64::from(*b).powi(2)));
                assert!((off / size).sqrt() < most, "{kind:?} {}x{}: {}", p.across, p.down, (off / size).sqrt());
            }
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn sizes_follow_the_image_processors() {
        let mut q = Shape { patch: 16, side: 768, ..shape(Kind::Qwen) };
        assert_eq!(q.grid(640, 480, 9999).unwrap(), (20, 15));
        // 15.5 rows round to even, and small images grow.
        assert_eq!(q.grid(1024, 496, 9999).unwrap(), (32, 16));
        assert_eq!(q.grid(100, 50, 9999).unwrap(), (12, 6));
        assert_eq!(q.grid(8000, 6000, 99_999).unwrap(), (147, 110));
        assert!(q.grid(1000, 4, 9).is_err());
        q.kind = Kind::Pixtral;
        (q.patch, q.side) = (14, 1540);
        assert_eq!(q.grid(3080, 1540, 9999).unwrap(), (55, 28));
        assert_eq!(q.grid(29, 28, 9999).unwrap(), (2, 1));
        for kind in [Kind::Qwen, Kind::Pixtral] {
            q.kind = kind;
            for (w, h) in [(4000, 3000), (4000, 25), (30, 4000)] {
                let (x, y) = q.grid(w, h, 100).unwrap();
                assert!(x > 0 && y > 0 && x * y <= 100, "{x} {y}");
            }
        }
    }
    #[test]
    fn patches_of_a_cell_come_together() {
        let c = shape(Kind::Qwen);
        let places: Vec<_> = (0..12).map(|i| c.place(i, 2)).collect();
        assert_eq!(places, [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (3, 0), (2, 1), (3, 1), (0, 2), (1, 2), (0, 3), (1, 3)]);
        // A table that holds its own places: the corners of the image are those of the table.
        let table: Vec<f32> = (0..36).flat_map(|i| [(i % 6) as f32, (i / 6) as f32].into_iter().chain([0.; 190])).collect();
        let p = c.positions(&table, 2, 3);
        assert_eq!((&p[..2], &p[23 * 192..][..2]), (&[0., 0.][..], &[5., 5.][..]));
        assert!((p[192] - 5. / 3.).abs() < 1e-6);
    }
    #[test]
    fn a_patch_sees_the_whole_image() {
        // Another pixel in one corner changes the row of the other.
        for kind in [Kind::Qwen, Kind::Pixtral] {
            let c = shape(kind);
            let path = file(&c, "whole");
            let e = Encoder::new(c.clone(), Shards::open(&path).unwrap(), &Cpu).unwrap();
            let mut x = picture(96, 72);
            let a = e.encode(&Cpu, &c.cut(&x, 999).unwrap()).unwrap();
            x.rgb[..90].fill(0);
            let b = e.encode(&Cpu, &c.cut(&x, 999).unwrap()).unwrap();
            assert!(a[a.len() - c.out..].iter().zip(&b[b.len() - c.out..]).any(|(a, b)| a != b));
            assert_eq!(e.between.is_some(), kind == Kind::Pixtral);
            std::fs::remove_file(path).unwrap();
        }
    }
}
