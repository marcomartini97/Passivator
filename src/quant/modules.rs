//! Matrices whose weights are spread over several tensors: codes, scales, offsets and the like. What there is and how it is
//! called says which scheme it is. The schemes know nothing of files: a `Source` gives them tensors by name.
//!
//! Each comes out as one tensor of a type that has kernels, as near to the size it had as there is one.
use super::{
    blocks::{FP4_VALUES, FP8},
    exl3, half,
    mxfp8::{e4m3, power},
    pack::{self, Codes, Group, Table},
};
use crate::{engine::compute::Raw, json_pull::Json};
use std::{
    borrow::Cow,
    io::{Error, ErrorKind, Result},
};

fn bad(why: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, why.into())
}

/// Numbers as a tensor holds them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plain {
    F64,
    F32,
    F16,
    Bf16,
    E4M3,
    E5M2,
    I64,
    I32,
    U32,
    I16,
    U16,
    I8,
    U8,
}
impl Plain {
    /// By the name that safetensors files use.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "F64" => Self::F64,
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::Bf16,
            "F8_E4M3" => Self::E4M3,
            "F8_E5M2" => Self::E5M2,
            "I64" => Self::I64,
            "I32" => Self::I32,
            "U32" => Self::U32,
            "I16" => Self::I16,
            "U16" => Self::U16,
            "I8" => Self::I8,
            "U8" | "BOOL" => Self::U8,
            _ => return None,
        })
    }
    pub fn size(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::Bf16 | Self::I16 | Self::U16 => 2,
            Self::E4M3 | Self::E5M2 | Self::I8 | Self::U8 => 1,
        }
    }
    /// The same numbers as a type of `blocks`, for those that are weights on their own.
    pub fn kind(self) -> Option<u32> {
        Some(match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Bf16 => 30,
            Self::E4M3 => 43,
            Self::F64 => 28,
            _ => return None,
        })
    }
}

/// A tensor. The sizes go from the outermost to that of the values next to each other.
pub struct Part {
    pub plain: Plain,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}
impl Part {
    fn len(&self) -> usize {
        self.data.len() / self.plain.size()
    }
    fn whole(&self, i: usize) -> i64 {
        fn at<const N: usize>(d: &[u8], i: usize) -> [u8; N] {
            d.as_chunks().0[i]
        }
        let d = &self.data;
        match self.plain {
            Plain::I64 => i64::from_le_bytes(at(d, i)),
            Plain::I32 => i32::from_le_bytes(at(d, i)).into(),
            Plain::U32 => u32::from_le_bytes(at(d, i)).into(),
            Plain::I16 => i16::from_le_bytes(at(d, i)).into(),
            Plain::U16 => u16::from_le_bytes(at(d, i)).into(),
            Plain::I8 => d[i].cast_signed().into(),
            Plain::U8 => d[i].into(),
            _ => self.real(i) as i64,
        }
    }
    fn real(&self, i: usize) -> f32 {
        let d = &self.data;
        match self.plain {
            Plain::F64 => f64::from_le_bytes(d.as_chunks().0[i]) as f32,
            Plain::F32 => f32::from_le_bytes(d.as_chunks().0[i]),
            Plain::F16 => half::read(d, i),
            Plain::Bf16 => f32::from_bits(u32::from(u16::from_le_bytes(d.as_chunks().0[i])) << 16),
            Plain::E4M3 => e4m3(d[i]),
            Plain::E5M2 => half::to_f32(u16::from(d[i]) << 8),
            _ => self.whole(i) as f32,
        }
    }
    fn reals(&self) -> Vec<f32> {
        (0..self.len()).map(|i| self.real(i)).collect()
    }
    /// Scales. Bytes are exponents of two.
    fn scales(&self) -> Vec<f32> {
        if self.plain == Plain::U8 { self.data.iter().map(|&c| power(c)).collect() } else { self.reals() }
    }
    fn single(&self) -> Result<f32> {
        if self.len() == 1 { Ok(self.scales()[0]) } else { Err(bad("expected one number")) }
    }
}

/// Where the tensors of a model come from.
pub trait Source: Sync {
    /// The type and the shape of a tensor, if there is one of the name.
    fn shape(&self, name: &str) -> Option<(Plain, Vec<usize>)>;
    fn part(&self, name: &str) -> Result<Part>;
    /// A setting of the model's quantization, such as `quant_method`.
    fn setting(&self, _key: &str) -> Option<String> {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    /// GPTQ and AWQ share names, but not the order of their codes.
    Words,
    /// Codes of compressed-tensors, packed without gaps.
    Packed,
    /// Whole numbers or E4M3 in a tensor of their own, with a scale.
    Scaled,
    /// Several codes in a byte of `weight`, with a scale: ModelOpt and BitNet.
    Bytes,
    /// Four bits of bitsandbytes, with a table.
    Bnb4,
    /// Eight bits of bitsandbytes.
    Bnb8,
    Mlx,
    Hqq,
    Quanto,
    Aqlm,
    /// Blocks and scales of gpt-oss.
    Mxfp4,
    Exl3,
}

/// A name without what follows the module.
fn module(name: &str) -> &str {
    name.strip_suffix(".weight").unwrap_or(name)
}

/// The scheme of the matrix `name`. None when it is a tensor of its own, or not there at all.
pub fn find(s: &(impl Source + ?Sized), name: &str) -> Option<Scheme> {
    use Plain::{E4M3, E5M2, I8, U8, U32};
    let m = module(name);
    let has = |part: &str| s.shape(&format!("{m}.{part}")).is_some();
    let whole = s.shape(&format!("{m}.weight")).or_else(|| s.shape(name));
    Some(match whole.map(|w| w.0) {
        Some(U8) if has("weight.quant_map") => Scheme::Bnb4,
        Some(I8) if has("SCB") => Scheme::Bnb8,
        Some(U32) if has("scales") => Scheme::Mlx,
        Some(I8 | E4M3 | E5M2) if ["weight_scale", "weight_scale_inv", "scale_weight"].iter().any(|n| has(n)) => Scheme::Scaled,
        Some(U8) => Scheme::Bytes,
        Some(_) => return None,
        None if has("qweight") => Scheme::Words,
        None if has("weight_packed") => Scheme::Packed,
        None if has("weight._data") || has("weight._data._data") => Scheme::Quanto,
        None if has("W_q") => Scheme::Hqq,
        None if has("codes") && has("codebooks") => Scheme::Aqlm,
        None if has("blocks") && has("scales") => Scheme::Mxfp4,
        None if has("trellis") => Scheme::Exl3,
        None => return None,
    })
}

/// What to say of a matrix that is in a scheme without a decoder.
pub fn unknown(s: &(impl Source + ?Sized), name: &str) -> Option<String> {
    let m = module(name);
    let marks = [
        ("indices", "VPTQ"),
        ("row_offsets", "SpQR"),
        ("grid", "HIGGS"),
        ("q_weight", "EXL2"),
        ("weight_lut", "LUT"),
        ("SU", "QuIP#"),
    ];
    let method = marks.iter().find(|(part, _)| s.shape(&format!("{m}.{part}")).is_some()).map(|m| m.1.to_string());
    method.or_else(|| s.setting("quant_method")).map(|q| format!("{name} is quantized with {q} in a way that cannot be read"))
}

/// The matrix `name` as one tensor. `dims` begins with the values next to each other.
pub fn load(s: &(impl Source + ?Sized), name: &str, dims: &[usize]) -> Result<Raw> {
    let of = |e: Error| Error::new(e.kind(), format!("{name}: {e}"));
    let scheme = find(s, name).ok_or_else(|| bad(format!("{name} is not there")))?;
    let (&cols, rest) = dims.split_first().ok_or_else(|| bad("a matrix without a shape"))?;
    let rows: usize = rest.iter().product();
    if cols == 0 || rows == 0 {
        return Err(bad(format!("{name} is empty")));
    }
    let of_module = Module { s, m: module(name), cols, rows, stacked: dims.len() > 2 };
    let mut raw = match scheme {
        Scheme::Words => of_module.words(),
        Scheme::Packed => of_module.packed(),
        Scheme::Scaled => of_module.scaled(),
        Scheme::Bytes => of_module.bytes(),
        Scheme::Bnb4 => of_module.bnb4(),
        Scheme::Bnb8 => of_module.bnb8(),
        Scheme::Mlx => of_module.mlx(),
        Scheme::Hqq => of_module.hqq(),
        Scheme::Quanto => of_module.quanto(),
        Scheme::Aqlm => of_module.aqlm(),
        Scheme::Mxfp4 => of_module.mxfp4(),
        Scheme::Exl3 => of_module.exl3(),
    }
    .map_err(of)?;
    raw.dims = dims.iter().map(|&d| d as u64).collect();
    Ok(raw)
}

/// `bits` bits from bit `at` on, from the lowest up.
fn field(data: &[u8], at: usize, bits: usize) -> i32 {
    let (byte, shift) = (at / 8, at % 8);
    let two = u32::from(data[byte]) | data.get(byte + 1).map_or(0, |&b| u32::from(b) << 8);
    (two >> shift & ((1 << bits) - 1)) as i32
}

/// Scales or offsets for blocks of a matrix.
struct Grid<'a> {
    v: Cow<'a, [f32]>,
    /// Rows and columns with the same value, and how many values there are for a row.
    rows: usize,
    run: usize,
    wide: usize,
    /// The group of each column when they are not in order.
    index: Option<Vec<usize>>,
}
impl Grid<'_> {
    fn at(&self, row: usize, col: usize) -> f32 {
        self.v[row / self.rows * self.wide + self.index.as_ref().map_or(col / self.run, |g| g[col])]
    }
    /// Neighbours that are sure to share a value.
    fn run(&self) -> usize {
        if self.index.is_some() { 1 } else { self.run }
    }
}
/// The size of the blocks when `count` of them cover `n`. The last of `squares` may be cut off, and their size is a power of
/// two. Others fit exactly if they can.
fn block(n: usize, count: usize, squares: bool) -> Result<usize> {
    if count > 0 && n.is_multiple_of(count) && !(squares && count > 1) {
        return Ok(n / count);
    }
    let size = n.checked_div(count).unwrap_or(0).max(1).next_power_of_two();
    if n.div_ceil(size) == count { Ok(size) } else { Err(bad(format!("{count} scales for {n} weights"))) }
}

struct Module<'a, S: ?Sized> {
    s: &'a S,
    m: &'a str,
    cols: usize,
    rows: usize,
    stacked: bool,
}
impl<S: Source + ?Sized> Module<'_, S> {
    fn has(&self, part: &str) -> bool {
        self.s.shape(&format!("{}.{part}", self.m)).is_some()
    }
    fn part(&self, part: &str) -> Result<Part> {
        let p = self.s.part(&format!("{}.{part}", self.m))?;
        if p.shape.iter().product::<usize>() * p.plain.size() != p.data.len() {
            return Err(bad(format!("{part} is not all there")));
        }
        Ok(p)
    }
    fn shape_error(&self, p: &Part) -> Error {
        bad(format!("codes of shape {:?} for {} rows of {}", p.shape, self.rows, self.cols))
    }
    /// Checks how many values a tensor has.
    fn sized(&self, part: &str, n: usize) -> Result<Part> {
        let p = self.part(part)?;
        if p.len() == n { Ok(p) } else { Err(bad(format!("{part} has the shape {:?}", p.shape))) }
    }
    /// What a tensor of values for rows, or for blocks of them, says of each weight.
    fn grid(&self, v: Vec<f32>, shape: &[usize]) -> Result<Grid<'static>> {
        let last = shape.last().copied().unwrap_or(1);
        let lead = shape.split_last().map_or(1, |s| s.1.iter().product());
        let (high, wide) = if v.len() == 1 {
            (1, 1)
        } else if shape.len() > 1 && lead == self.rows {
            (lead, last)
        } else if v.len() == self.rows && (shape.len() == 1 || last == 1 || self.stacked) {
            (self.rows, 1)
        } else if shape.len() == 2 {
            (lead, last)
        } else {
            return Err(bad(format!("scales of shape {shape:?} for {} rows of {}", self.rows, self.cols)));
        };
        if v.len() != high * wide {
            return Err(bad("scales are not all there"));
        }
        let squares = high > 1 && high < self.rows;
        Ok(Grid { v: v.into(), rows: block(self.rows, high, squares)?, run: block(self.cols, wide, squares)?, wide, index: None })
    }
    /// The groups of the columns, which GPTQ may have picked in another order.
    fn order(&self, grid: &mut Grid, part: &str) -> Result<()> {
        if !self.has(part) {
            return Ok(());
        }
        let p = self.sized(part, self.cols)?;
        let index: Vec<_> = (0..self.cols).map(|i| p.whole(i)).collect();
        // Minus one everywhere: there is no order.
        if index.iter().all(|&g| g == -1) || index.iter().enumerate().all(|(i, &g)| g == (i / grid.run) as i64) {
            return Ok(());
        }
        let of = |&g: &i64| usize::try_from(g).ok().filter(|&g| g < grid.wide);
        grid.index = Some(index.iter().map(of).collect::<Option<_>>().ok_or_else(|| bad("a column in no group"))?);
        Ok(())
    }
    fn pack(&self, range: (i32, i32), scale: &Grid, zero: Option<&Grid>, row: impl Fn(usize, &mut [i32]) + Sync) -> Result<Raw> {
        let run = zero.map_or(scale.run(), |z| gcd(scale.run(), z.run()));
        let group = |r: usize, c: usize| {
            let step = scale.at(r, c);
            Group { step, zero: -step * zero.map_or(0., |z| z.at(r, c)) }
        };
        Codes { cols: self.cols, rows: self.rows, range, run, row: &row, group: &group }.pack()
    }

    /// `qweight`, `scales` and `qzeros`: words of codes that run along the inputs (GPTQ) or the outputs (AWQ). The other
    /// dimension is that of the matrix.
    fn words(&self) -> Result<Raw> {
        let (cols, rows) = (self.cols, self.rows);
        let q = self.part("qweight")?;
        let [high, wide] = q.shape[..] else { return Err(self.shape_error(&q)) };
        let bits = |words: usize, n: usize| (words * 32).is_multiple_of(n).then(|| words * 32 / n).filter(|b| (1..=8).contains(b));
        // Along the inputs.
        let gptq = (wide == rows && q.plain.size() == 4).then(|| bits(high, cols)).flatten();
        let awq = (high == cols && q.plain.size() == 4).then(|| bits(wide, rows)).flatten();
        // Square matrices do not say which it is.
        let named = |key: &str| self.s.setting(key).is_some_and(|v| v.contains("awq"));
        let is_awq = gptq.is_none() || awq.is_some() && (named("quant_method") || named("packing_format"));
        let bits = if is_awq { awq } else { gptq }.ok_or_else(|| self.shape_error(&q))?;
        // Outputs of a word of AWQ, by where their codes are.
        const TURNS: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];
        if is_awq && bits != 4 {
            return Err(bad(format!("AWQ of {bits} bits")));
        }
        let place = |out: usize| out / 8 * 32 + 4 * TURNS[out % 8];
        let scale = self.part("scales")?;
        if scale.len() == 0 || !scale.len().is_multiple_of(rows) {
            return Err(bad("scales do not fit the outputs"));
        }
        let groups = scale.len() / rows;
        // They have a row for each group.
        let turned = |v: &(dyn Fn(usize, usize) -> f32 + Sync)| -> Result<Grid<'static>> {
            let v = (0..rows * groups).map(|i| v(i % groups, i / groups)).collect::<Vec<_>>();
            Ok(Grid { v: v.into(), rows: 1, run: block(cols, groups, false)?, wide: groups, index: None })
        };
        let mut scales = turned(&|g, r| scale.real(g * rows + r))?;
        let mask = (1 << bits) - 1;
        let mut zeros = if self.has("qzeros") {
            let z = self.part("qzeros")?;
            let stride = z.data.len() / groups;
            if stride * 8 < rows * bits {
                return Err(bad("offsets do not fit the outputs"));
            }
            // The first version of GPTQ keeps them one too small.
            let second = ["checkpoint_format", "quant_method", "packing_format"].iter().any(|k| self.s.setting(k).is_some_and(|v| v.contains("gptq_v2")));
            let more = i32::from(!is_awq && !second);
            turned(&|g, r| {
                let at = if is_awq { place(r) } else { r * bits };
                ((field(&z.data[g * stride..][..stride], at, bits) + more) & mask) as f32
            })?
        } else {
            turned(&|_, _| (1 << (bits - 1)) as f32)?
        };
        if !is_awq {
            self.order(&mut scales, "g_idx")?;
            zeros.index.clone_from(&scales.index);
        }
        self.pack((0, mask), &scales, Some(&zeros), |r, out| {
            if is_awq {
                out.iter_mut().enumerate().for_each(|(c, o)| *o = field(&q.data[4 * c * wide..][..4 * wide], place(r), 4));
                return;
            }
            // A column of words, side by side.
            let words: Vec<u8> = (0..high).flat_map(|w| q.data[4 * (w * wide + r)..][..4].iter().copied()).collect();
            out.iter_mut().enumerate().for_each(|(c, o)| *o = field(&words, c * bits, bits));
        })
    }

    /// `weight_packed` of compressed-tensors.
    fn packed(&self) -> Result<Raw> {
        let q = self.part("weight_packed")?;
        let stride = q.data.len() / self.rows;
        if !q.data.len().is_multiple_of(self.rows) || q.shape.iter().rev().skip(1).product::<usize>() != self.rows {
            return Err(self.shape_error(&q));
        }
        let scale = self.part("weight_scale")?;
        if q.plain == Plain::U8 {
            if self.has("weight_zero_point") {
                return Err(bad("small floats with an offset"));
            }
            let by = if self.has("weight_global_scale") { self.part("weight_global_scale")?.single()?.recip() } else { 1. };
            let v = scale.scales().iter().map(|s| s * by).collect();
            let grid = self.grid(v, &scale.shape)?;
            return match stride * 8 {
                n if n == 4 * self.cols => self.small_floats(&q.data, &grid),
                n if n == 6 * self.cols => {
                    // Each value of E2M3 is one of E4M3.
                    let code = |c: i32| {
                        let v = if c & 24 == 0 { (c & 7) as f32 / 8. } else { (1. + (c & 7) as f32 / 8.) * [1., 2., 4.][(c >> 3 & 3) as usize - 1] };
                        let of = (0..127u8).find(|&e| e4m3(e) == v).expect("a value of E4M3");
                        of | ((c & 32) << 2) as u8
                    };
                    let table: Vec<u8> = (0..64).map(code).collect();
                    self.floats8(&grid, |r, out| {
                        let row = &q.data[r * stride..][..stride];
                        out.iter_mut().enumerate().for_each(|(c, o)| *o = table[field(row, 6 * c, 6) as usize]);
                    })
                }
                _ => Err(self.shape_error(&q)),
            };
        }
        // Rows end with a word. The setting is needed only if that leaves a doubt.
        let fits = |b: &usize| (self.cols * b).div_ceil(32) * 4 == stride;
        let said = |b: usize| self.s.setting("weights.num_bits").and_then(|v| v.parse().ok()).is_none_or(|n: usize| n == b);
        let all: Vec<usize> = (1..=8).filter(fits).collect();
        let bits = all.iter().copied().find(|&b| all.len() == 1 || said(b)).ok_or_else(|| self.shape_error(&q))?;
        let mut scales = self.grid(scale.reals(), &scale.shape)?;
        let middle = 1 << (bits - 1);
        let mut zeros = None;
        if self.has("weight_zero_point") {
            let z = self.part("weight_zero_point")?;
            let v = if z.plain == Plain::I32 && z.len() != scale.len() {
                // Packed down the rows.
                let (wide, high) = (scales.wide, self.rows / scales.rows);
                let words = z.len() / wide;
                if words * 32 < high * bits {
                    return Err(bad("offsets do not fit the scales"));
                }
                let columns: Vec<Vec<u8>> = (0..wide).map(|g| (0..words).flat_map(|w| z.data[4 * (w * wide + g)..][..4].iter().copied()).collect()).collect();
                (0..high * wide).map(|i| (field(&columns[i % wide], i / wide * bits, bits) - middle) as f32).collect()
            } else {
                z.reals()
            };
            zeros = Some(self.grid(v, &scale.shape)?);
        }
        self.order(&mut scales, "weight_g_idx")?;
        if let Some(z) = &mut zeros {
            z.index.clone_from(&scales.index);
        }
        self.pack((-middle, middle - 1), &scales, zeros.as_ref(), |r, out| {
            let row = &q.data[r * stride..][..stride];
            out.iter_mut().enumerate().for_each(|(c, o)| *o = field(row, c * bits, bits) - middle);
        })
    }

    /// E2M1 codes, the low half of a byte first.
    fn small_floats(&self, data: &[u8], scale: &Grid) -> Result<Raw> {
        let row = |r: usize, out: &mut [u8]| out.iter_mut().enumerate().for_each(|(c, o)| *o = field(data, 4 * (r * self.cols + c), 4) as u8);
        Table { cols: self.cols, rows: self.rows, values: FP4_VALUES.map(|v| v / 2.), run: scale.run(), row: &row, scale: &|r, c| scale.at(r, c) }.pack()
    }
    /// E4M3 codes.
    fn floats8(&self, scale: &Grid, row: impl Fn(usize, &mut [u8]) + Sync) -> Result<Raw> {
        let cols = self.cols;
        if !cols.is_multiple_of(32) || scale.run() < cols && !scale.run().is_multiple_of(32) {
            return Ok(pack::halves(cols, self.rows, |r, out| {
                let mut codes = vec![0; cols];
                row(r, &mut codes);
                out.iter_mut().zip(codes).enumerate().for_each(|(c, (o, code))| *o = e4m3(code) * scale.at(r, c));
            }));
        }
        let data = pack::rows(self.rows, cols / 32 * 36, |r, out| {
            let mut codes = vec![0; cols];
            row(r, &mut codes);
            for (i, c) in codes.chunks_exact(32).enumerate() {
                out.extend(scale.at(r, 32 * i).to_le_bytes());
                out.extend(c);
            }
        });
        Ok(Raw { kind: FP8, dims: vec![], data })
    }

    fn scaled(&self) -> Result<Raw> {
        let q = self.sized("weight", self.rows * self.cols)?;
        let name = ["weight_scale", "weight_scale_inv", "scale_weight"].into_iter().find(|n| self.has(n)).ok_or_else(|| bad("no scales"))?;
        let scale = self.part(name)?;
        let grid = self.grid(scale.scales(), &scale.shape)?;
        let cols = self.cols;
        let codes = |r: usize| &q.data[r * cols..][..cols];
        match q.plain {
            Plain::E4M3 => self.floats8(&grid, |r, out| out.copy_from_slice(codes(r))),
            Plain::E5M2 => Ok(pack::halves(cols, self.rows, |r, out| {
                out.iter_mut().zip(codes(r)).enumerate().for_each(|(c, (o, &code))| *o = half::to_f32(u16::from(code) << 8) * grid.at(r, c));
            })),
            _ => {
                let zero = if self.has("weight_zero_point") { Some(self.part("weight_zero_point")?) } else { None };
                let zero = zero.map(|z| self.grid(z.reals(), &z.shape)).transpose()?;
                self.pack((-128, 127), &grid, zero.as_ref(), |r, out| out.iter_mut().zip(codes(r)).for_each(|(o, &c)| *o = c.cast_signed().into()))
            }
        }
    }

    /// `weight` of bytes that hold two codes or four, which the shape says.
    fn bytes(&self) -> Result<Raw> {
        let (q, cols, rows) = (self.part("weight")?, self.cols, self.rows);
        let n = q.data.len();
        let wide = q.shape.last().copied().unwrap_or(0);
        let scale = if self.has("weight_scale") { Some(self.part("weight_scale")?) } else { None };
        match (wide, scale) {
            // NVFP4 of ModelOpt: neighbours share a byte.
            (w, Some(scale)) if 2 * w == cols && 2 * n == rows * cols => {
                let by = if self.has("weight_scale_2") { self.part("weight_scale_2")?.single()? } else { 1. };
                let v = scale.scales().iter().map(|s| s * by).collect();
                self.small_floats(&q.data, &self.grid(v, &scale.shape)?)
            }
            // Its whole numbers: two rows share one.
            (w, Some(scale)) if w == cols && 2 * n == rows * cols => {
                let grid = self.grid(scale.reals(), &scale.shape)?;
                self.pack((-8, 7), &grid, None, |r, out| {
                    let row = &q.data[r / 2 * cols..][..cols];
                    out.iter_mut().zip(row).for_each(|(o, &b)| *o = i32::from((b << (4 * (1 - r % 2))).cast_signed() >> 4));
                })
            }
            // Ternary weights of BitNet: a quarter of the rows is in the lowest bits, and so on.
            (w, scale) if w == cols && n == rows.div_ceil(4) * cols => {
                let of = scale.map_or(Ok(1.), |s| s.single())?;
                let times = self.s.setting("linear_class").is_some_and(|c| c == "autobitlinear");
                let grid = Grid { v: vec![if times { of } else { of.recip() }].into(), rows, run: cols, wide: 1, index: None };
                let high = rows.div_ceil(4);
                self.pack((-1, 2), &grid, None, |r, out| {
                    let row = &q.data[r % high * cols..][..cols];
                    out.iter_mut().zip(row).for_each(|(o, &b)| *o = i32::from(b >> (2 * (r / high)) & 3) - 1);
                })
            }
            _ => Err(self.shape_error(&q)),
        }
    }

    /// Codes of the whole matrix, the high half of a byte first, with the greatest value of every so many of them.
    fn bnb4(&self) -> Result<Raw> {
        let q = self.part("weight")?;
        if q.data.len() != (self.rows * self.cols).div_ceil(2) {
            return Err(self.shape_error(&q));
        }
        let state = ["nf4", "fp4"].into_iter().find(|k| self.has(&format!("weight.quant_state.bitsandbytes__{k}")));
        let state = self.part(&format!("weight.quant_state.bitsandbytes__{}", state.ok_or_else(|| bad("no quantization state"))?))?;
        let (mut size, mut inner, mut offset) = (64, 256, 0.);
        let mut j = Json::new(&state.data);
        j.object(|j, key| {
            match key.as_str() {
                "blocksize" => size = j.unsigned()? as usize,
                "nested_blocksize" => inner = j.unsigned()? as usize,
                "nested_offset" => offset = j.number()?.parse::<f32>().map_err(|_| bad("invalid offset"))?,
                _ => j.skip()?,
            }
            Ok(())
        })?;
        if size == 0 || inner == 0 {
            return Err(bad("empty blocks"));
        }
        let top = self.sized("weight.absmax", (self.rows * self.cols).div_ceil(size))?;
        let top = if self.has("weight.nested_absmax") {
            let (map, more) = (self.sized("weight.nested_quant_map", 256)?.reals(), self.sized("weight.nested_absmax", top.len().div_ceil(inner))?.reals());
            top.data.iter().enumerate().map(|(i, &c)| map[usize::from(c)] * more[i / inner] + offset).collect()
        } else {
            top.reals()
        };
        let values = self.sized("weight.quant_map", 16)?.reals();
        let row = |r: usize, out: &mut [u8]| {
            for (c, o) in out.iter_mut().enumerate() {
                let i = r * self.cols + c;
                *o = q.data[i / 2] >> (4 * (1 - i % 2)) & 15;
            }
        };
        let scale = |r: usize, c: usize| top[(r * self.cols + c) / size];
        Table { cols: self.cols, rows: self.rows, values: std::array::from_fn(|i| values[i]), run: gcd(size, self.cols), row: &row, scale: &scale }.pack()
    }
    fn bnb8(&self) -> Result<Raw> {
        let q = self.sized("weight", self.rows * self.cols)?;
        if self.has("weight_format") && self.part("weight_format")?.data != [0] {
            return Err(bad("rows in an order for a CPU"));
        }
        let top = self.sized("SCB", self.rows)?;
        let grid = self.grid(top.reals().iter().map(|s| s / 127.).collect(), &[self.rows])?;
        self.pack((-128, 127), &grid, None, |r, out| {
            out.iter_mut().zip(&q.data[r * self.cols..]).for_each(|(o, &c)| *o = c.cast_signed().into());
        })
    }

    fn mlx(&self) -> Result<Raw> {
        let q = self.part("weight")?;
        let stride = q.data.len() / self.rows;
        let bits = stride * 8 / self.cols;
        if stride * self.rows != q.data.len() || bits * self.cols != stride * 8 || !(1..=8).contains(&bits) {
            return Err(self.shape_error(&q));
        }
        let scale = self.part("scales")?;
        let grid = self.grid(scale.scales(), &scale.shape)?;
        if !self.has("biases") {
            // Small floats, in the order of NVFP4 and MXFP8.
            return match bits {
                4 => self.small_floats(&q.data, &grid),
                8 => self.floats8(&grid, |r, out| out.copy_from_slice(&q.data[r * stride..][..stride])),
                _ => Err(self.shape_error(&q)),
            };
        }
        let more = self.part("biases")?;
        let more = self.grid(more.reals(), &more.shape)?;
        let row = |r: usize, out: &mut [i32]| {
            let row = &q.data[r * stride..][..stride];
            out.iter_mut().enumerate().for_each(|(c, o)| *o = field(row, c * bits, bits));
        };
        let group = |r: usize, c: usize| Group { step: grid.at(r, c), zero: more.at(r, c) };
        let run = gcd(grid.run(), more.run());
        Codes { cols: self.cols, rows: self.rows, range: (0, (1 << bits) - 1), run, row: &row, group: &group }.pack()
    }

    /// Codes in lines that are groups of a row, or that go over groups of rows. Parts of the lines share bytes.
    fn lines(&self, q: &Part, top: bool, scale: &Part, zero: Option<&Part>) -> Result<Raw> {
        let n = self.rows * self.cols;
        let wide = q.shape.last().copied().unwrap_or(0);
        if q.shape.len() != 2 || wide == 0 || !n.is_multiple_of(wide) || q.len() == 0 {
            return Err(self.shape_error(q));
        }
        let (high, lines) = (q.shape[0], n / wide);
        // How many codes there are in a word, and the bits of one.
        let (each, bits) = match (q.plain, lines.div_ceil(high)) {
            (Plain::I32, 1..=10) => (10, 3),
            (Plain::U8 | Plain::I8, 1) => (1, 8),
            (Plain::U8, 2) => (2, 4),
            (Plain::U8, 3 | 4) => (4, 2),
            (Plain::U8, 5..=8) => (8, 1),
            _ => return Err(self.shape_error(q)),
        };
        let signed = q.plain == Plain::I8;
        let code = |i: usize| {
            let (line, c) = (i / wide, i % wide);
            let (word, slot) = (line % high * wide + c, line / high);
            let shift = bits * if top { each - 1 - slot } else { slot };
            if signed { q.whole(word) as i32 } else { (q.whole(word) >> shift & ((1 << bits) - 1)) as i32 }
        };
        // A scale for each line, for each place in one, or for all.
        let grid = |p: &Part| -> Result<(Vec<f32>, usize, usize)> {
            match p.len() {
                1 => Ok((p.reals(), 0, 0)),
                k if k == lines && p.shape.last() != Some(&wide) || k == lines && p.shape[0] == lines => Ok((p.reals(), 1, 0)),
                k if k == wide => Ok((p.reals(), 0, 1)),
                _ => Err(bad(format!("scales of shape {:?} for {lines} groups of {wide}", p.shape))),
            }
        };
        let (scale, zero) = (grid(scale)?, zero.map(grid).transpose()?);
        let get = |g: &(Vec<f32>, usize, usize), i: usize| g.0[i / wide * g.1 + i % wide * g.2];
        let turned = scale.2 == 1 || zero.as_ref().is_some_and(|z| z.2 == 1);
        let group = |r: usize, c: usize| {
            let i = r * self.cols + c;
            let step = get(&scale, i);
            Group { step, zero: -step * zero.as_ref().map_or(0., |z| get(z, i)) }
        };
        let row = |r: usize, out: &mut [i32]| out.iter_mut().enumerate().for_each(|(c, o)| *o = code(r * self.cols + c));
        let run = if turned { 1 } else { gcd(wide, self.cols) };
        let range = if signed { (-128, 127) } else { (0, (1 << bits) - 1) };
        Codes { cols: self.cols, rows: self.rows, range, run, row: &row, group: &group }.pack()
    }
    fn hqq(&self) -> Result<Raw> {
        if !self.has("scale") || !self.has("zero") {
            return Err(bad("scales that are quantized too"));
        }
        self.lines(&self.part("W_q")?, true, &self.part("scale")?, Some(&self.part("zero")?))
    }
    fn quanto(&self) -> Result<Raw> {
        let q = self.part(if self.has("weight._data") { "weight._data" } else { "weight._data._data" })?;
        let scale = self.part("weight._scale")?;
        if q.plain == Plain::E4M3 {
            return self.floats8(&self.grid(scale.reals(), &scale.shape)?, |r, out| out.copy_from_slice(&q.data[r * self.cols..][..self.cols]));
        }
        let zero = if self.has("weight._shift") { Some(self.part("weight._shift")?) } else { None };
        self.lines(&q, false, &scale, zero.as_ref())
    }

    /// Sums of vectors of several codebooks.
    fn aqlm(&self) -> Result<Raw> {
        let (q, books) = (self.part("codes")?, self.part("codebooks")?);
        let ([outs, ins, count], [many, size, high, wide]) = (&q.shape[..], &books.shape[..]) else { return Err(self.shape_error(&q)) };
        if count != many || outs * high != self.rows || ins * wide != self.cols || !size.is_power_of_two() {
            return Err(self.shape_error(&q));
        }
        let scales = if self.has("scales") { self.part("scales")?.reals() } else { vec![1.] };
        if scales.len() != 1 && scales.len() != *outs {
            return Err(bad("scales do not fit the outputs"));
        }
        let books = books.reals();
        Ok(pack::halves(self.cols, self.rows, |r, out| {
            let scale = scales[if scales.len() == 1 { 0 } else { r / high }];
            for (i, out) in out.chunks_exact_mut(*wide).enumerate() {
                for m in 0..*count {
                    // Codes from the middle on are stored as negative ones.
                    let code = q.whole((r / high * ins + i) * count + m) as usize & (size - 1);
                    let from = ((m * size + code) * high + r % high) * wide;
                    out.iter_mut().zip(&books[from..]).for_each(|(o, v)| *o += v);
                }
                out.iter_mut().for_each(|o| *o *= scale);
            }
        }))
    }

    fn mxfp4(&self) -> Result<Raw> {
        let (q, scale) = (self.part("blocks")?, self.part("scales")?);
        let n = self.rows * self.cols;
        if 2 * q.data.len() != n || q.shape.last() != Some(&16) || scale.data.len() * 32 != n || !self.cols.is_multiple_of(32) {
            return Err(self.shape_error(&q));
        }
        self.small_floats(&q.data, &Grid { v: scale.scales().into(), rows: 1, run: 32, wide: self.cols / 32, index: None })
    }

    /// The tiles of ExLlamaV3 go along the outputs first, and here along the inputs.
    fn exl3(&self) -> Result<Raw> {
        let (q, cols, rows) = (self.part("trellis")?, self.cols, self.rows);
        let [ins, outs, size] = q.shape[..] else { return Err(self.shape_error(&q)) };
        if !self.has("mul1") {
            return Err(bad("EXL3 with another codebook than mul1"));
        }
        let k2 = u8::try_from(size / 8).ok().filter(|&k| exl3::is_valid_k2(k) && size.is_multiple_of(8));
        let k2 = k2.filter(|_| ins * 16 == cols && outs * 16 == rows && q.plain.size() == 2).ok_or_else(|| self.shape_error(&q))?;
        let (input, output) = (self.sized("suh", cols)?, self.sized("svh", rows)?);
        if input.plain != Plain::F16 || output.plain != Plain::F16 {
            return Err(bad("EXL3 with signs of another type"));
        }
        let mut data = Vec::with_capacity(exl3::dense_bytes(cols, rows, k2));
        for out in 0..outs {
            (0..ins).for_each(|i| data.extend(&q.data[(i * outs + out) * 2 * size..][..2 * size]));
        }
        data.extend(input.data.iter().chain(&output.data));
        Ok(Raw { kind: exl3::EXL3_TYPE_BASE + u32::from(k2), dims: vec![], data })
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::quant::blocks;
    use std::collections::HashMap;

    #[derive(Default)]
    struct Parts(HashMap<String, (Plain, Vec<usize>, Vec<u8>)>, Vec<(&'static str, &'static str)>);
    impl Source for Parts {
        fn shape(&self, name: &str) -> Option<(Plain, Vec<usize>)> {
            self.0.get(name).map(|t| (t.0, t.1.clone()))
        }
        fn part(&self, name: &str) -> Result<Part> {
            let t = self.0.get(name).ok_or_else(|| bad("missing"))?;
            Ok(Part { plain: t.0, shape: t.1.clone(), data: t.2.clone() })
        }
        fn setting(&self, key: &str) -> Option<String> {
            self.1.iter().find(|s| s.0 == key).map(|s| s.1.into())
        }
    }
    impl Parts {
        fn put(&mut self, name: &str, plain: Plain, shape: &[usize], data: Vec<u8>) {
            assert_eq!(shape.iter().product::<usize>() * plain.size(), data.len(), "{name}");
            self.0.insert(format!("m.{name}"), (plain, shape.to_vec(), data));
        }
        fn reals(&mut self, name: &str, shape: &[usize], v: &[f32]) {
            self.put(name, Plain::F32, shape, v.iter().flat_map(|v| v.to_le_bytes()).collect());
        }
        /// Loads the matrix, and checks its type and its weights.
        fn check(&self, what: &str, kind: u32, rows: usize, want: impl Fn(usize, usize) -> f32) {
            let cols = 128;
            let raw = load(self, "m.weight", &[cols, rows]).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!((raw.kind, &raw.dims[..]), (kind, &[cols as u64, rows as u64][..]), "{what}");
            let got = raw.floats().unwrap();
            assert_eq!(got.len(), rows * cols, "{what}");
            for (i, v) in got.iter().enumerate() {
                let w = want(i / cols, i % cols);
                assert!((v - w).abs() <= 2e-3 * w.abs().max(if kind == 7 { 4. } else { 0.25 }), "{what}, row {}, column {}: {v} and {w}", i / cols, i % cols);
            }
        }
    }
    const COLS: usize = 128;
    /// Codes that show where each is from.
    fn code(r: usize, c: usize, bits: usize) -> u32 {
        ((r * 31 + c * 7 + r * c) as u32).wrapping_mul(0x9E37_79B1) >> (32 - bits)
    }
    fn dense(bits: usize, count: usize, code: impl Fn(usize) -> u32) -> Vec<u8> {
        let mut out = vec![0u8; (count * bits).div_ceil(32) * 4];
        for i in 0..count * bits {
            out[i / 8] |= ((code(i / bits) >> (i % bits) & 1) as u8) << (i % 8);
        }
        out
    }
    /// Words of a matrix `[a, b]` as one of `[b, a]`.
    fn turned(data: &[u8], a: usize) -> Vec<u8> {
        let b = data.len() / 4 / a;
        (0..a * b).flat_map(|i| data[4 * (i % a * b + i / a)..][..4].to_vec()).collect()
    }
    fn step(r: usize, g: usize) -> f32 {
        (1 + r % 5 + 3 * g) as f32 / 64.
    }
    fn steps(rows: usize, groups: usize) -> Vec<f32> {
        (0..rows * groups).map(|i| step(i / groups, i % groups)).collect()
    }

    #[test]
    fn gptq() {
        let rows = 40;
        for bits in [2, 3, 4, 5, 6, 8] {
            for (second, order) in [(false, false), (true, false), (false, true)] {
                let (mut p, mask) = (Parts::default(), (1 << bits) - 1);
                let columns: Vec<u8> = (0..rows).flat_map(|r| dense(bits, COLS, |c| code(r, c, bits))).collect();
                p.put("qweight", Plain::I32, &[4 * bits, rows], turned(&columns, rows));
                let zero = |r: usize, g: usize| (r as u32 * 3 + g as u32) & mask;
                let kept = |r, g| if second { zero(r, g) } else { zero(r, g).wrapping_sub(1) & mask };
                let zeros: Vec<u8> = (0..2).flat_map(|g| dense(bits, rows, |r| kept(r, g))).collect();
                p.put("qzeros", Plain::I32, &[2, zeros.len() / 8], zeros);
                p.reals("scales", &[2, rows], &(0..2 * rows).map(|i| step(i % rows, i / rows)).collect::<Vec<_>>());
                let group = move |c: usize| if order { c % 2 } else { c / 64 };
                p.put("g_idx", Plain::I32, &[COLS], (0..COLS).flat_map(|c| (group(c) as i32).to_le_bytes()).collect());
                p.1.push(("quant_method", if second { "gptq_v2" } else { "gptq" }));
                let kind = if order { 1 } else { [0, 0, 2, 2, 3, 7, 8, 0, blocks::AFFINE][bits] };
                p.check(&format!("{bits} bits, {second}, {order}"), kind, rows, |r, c| {
                    step(r, group(c)) * (code(r, c, bits) as f32 - zero(r, group(c)) as f32)
                });
            }
        }
        // Without offsets, the zero is in the middle.
        let mut p = Parts::default();
        let columns: Vec<u8> = (0..rows).flat_map(|r| dense(4, COLS, |c| code(r, c, 4))).collect();
        p.put("qweight", Plain::I32, &[16, rows], turned(&columns, rows));
        p.reals("scales", &[1, rows], &steps(rows, 1));
        p.check("symmetric", 2, rows, |r, c| step(r, 0) * (code(r, c, 4) as f32 - 8.));
    }

    #[test]
    fn awq() {
        let (rows, mut p) = (128, Parts::default());
        // Where a word of eight outputs has each.
        let packed = |v: &dyn Fn(usize) -> u32| (0..rows / 8).flat_map(|w| [0, 2, 4, 6, 1, 3, 5, 7].iter().enumerate().fold(0u32, |a, (i, &o)| a | v(8 * w + o) << (4 * i)).to_le_bytes()).collect::<Vec<u8>>();
        let zero = |r: usize, g: usize| (r + g) as u32 & 15;
        p.put("qweight", Plain::I32, &[COLS, rows / 8], (0..COLS).flat_map(|c| packed(&|r| code(r, c, 4))).collect());
        p.put("qzeros", Plain::I32, &[2, rows / 8], (0..2).flat_map(|g| packed(&|r| zero(r, g))).collect());
        p.reals("scales", &[2, rows], &(0..2 * rows).map(|i| step(i % rows, i / rows)).collect::<Vec<_>>());
        p.1.push(("quant_method", "awq"));
        // As square as GPTQ's words would be, so the setting decides.
        p.check("square", 3, rows, |r, c| step(r, c / 64) * (code(r, c, 4) as f32 - zero(r, c / 64) as f32));
    }

    #[test]
    fn compressed_tensors() {
        let rows = 40;
        for bits in 1..=8 {
            let (mut p, middle) = (Parts::default(), 1 << (bits - 1));
            p.put("weight_packed", Plain::I32, &[rows, 4 * bits], (0..rows).flat_map(|r| dense(bits, COLS, |c| code(r, c, bits))).collect());
            p.reals("weight_scale", &[rows, 2], &steps(rows, 2));
            let at = |r: usize, c: usize| code(r, c, bits) as f32 - middle as f32;
            p.check("symmetric", [0, 42, 2, 2, 2, 6, 8, 8, 8][bits], rows, |r, c| step(r, c / 64) * at(r, c));
            let zero = |r: usize, g: usize| (r + 5 * g) as u32 & ((1 << bits) - 1);
            let columns: Vec<u8> = (0..2).flat_map(|g| dense(bits, rows, |r| zero(r, g))).collect();
            let words = columns.len() / 8;
            p.put("weight_zero_point", Plain::I32, &[words, 2], turned(&columns, 2));
            let load = load(&p, "m.weight", &[COLS, rows]).unwrap().floats().unwrap();
            for (i, v) in load.iter().enumerate() {
                let (r, c) = (i / COLS, i % COLS);
                let want = step(r, c / 64) * (code(r, c, bits) as f32 - zero(r, c / 64) as f32);
                assert!((v - want).abs() < 2e-3 * want.abs().max(1.), "{bits} bits, {r} {c}: {v} {want}");
            }
        }
        let mut p = Parts::default();
        p.put("weight", Plain::I8, &[rows, COLS], (0..rows * COLS).map(|i| code(i / COLS, i % COLS, 8) as u8).collect());
        p.reals("weight_scale", &[rows, 1], &steps(rows, 1));
        let byte = |r, c| f32::from((code(r, c, 8) as u8).cast_signed());
        p.check("bytes", 8, rows, |r, c| step(r, 0) * byte(r, c));
        p.put("weight_zero_point", Plain::I8, &[rows, 1], vec![3; rows]);
        p.check("bytes with an offset", blocks::AFFINE, rows, |r, c| step(r, 0) * (byte(r, c) - 3.));
    }

    #[test]
    fn small_floats() {
        let rows = 40;
        let level = |c: u32| FP4_VALUES[c as usize] / 2.;
        let fours: Vec<u8> = (0..rows).flat_map(|r| dense(4, COLS, |c| code(r, c, 4))).collect();
        let eight = |r: usize, c: usize| (code(r, c, 8) as u8 & 0x80) | code(r, c, 8) as u8 % 0x7f;
        let mut p = Parts::default();
        p.put("weight_packed", Plain::U8, &[rows, 64], fours.clone());
        p.reals("weight_scale", &[rows, 8], &steps(rows, 8));
        p.reals("weight_global_scale", &[1], &[4.]);
        p.check("NVFP4", blocks::FP4, rows, |r, c| step(r, c / 16) / 4. * level(code(r, c, 4)));
        // Of ModelOpt, with a factor instead.
        let mut p = Parts::default();
        p.put("weight", Plain::U8, &[rows, 64], fours.clone());
        p.reals("weight_scale", &[rows, 8], &steps(rows, 8));
        p.reals("weight_scale_2", &[], &[0.25]);
        p.check("NVFP4 of ModelOpt", blocks::FP4, rows, |r, c| step(r, c / 16) / 4. * level(code(r, c, 4)));
        let mut p = Parts::default();
        p.put("weight_packed", Plain::U8, &[rows, 64], fours.clone());
        let power = |r: usize, g: usize| 120 + ((r + g) % 5) as u8;
        let powers: Vec<u8> = (0..4 * rows).map(|i| power(i / 4, i % 4)).collect();
        p.put("weight_scale", Plain::U8, &[rows, 4], powers.clone());
        let two = |r, g| 2f32.powi(i32::from(power(r, g)) - 127);
        p.check("MXFP4", blocks::FP4, rows, |r, c| two(r, c / 32) * level(code(r, c, 4)));
        p.put("weight_packed", Plain::U8, &[rows, 96], (0..rows).flat_map(|r| dense(6, COLS, |c| code(r, c, 6))).collect());
        let six = |c: u32| {
            let v = if c & 24 == 0 { (c & 7) as f32 / 8. } else { (1. + (c & 7) as f32 / 8.) * 2f32.powi((c >> 3 & 3) as i32 - 1) };
            if c & 32 == 0 { v } else { -v }
        };
        p.check("MXFP6", FP8, rows, |r, c| two(r, c / 32) * six(code(r, c, 6)));
        let mut p = Parts::default();
        p.0.insert("m.blocks".into(), (Plain::U8, vec![rows, 4, 16], fours));
        p.0.insert("m.scales".into(), (Plain::U8, vec![rows, 4], powers));
        let raw = load(&p, "m", &[COLS, rows]).unwrap();
        assert_eq!((raw.kind, raw.floats().unwrap()[COLS + 40]), (blocks::FP4, two(1, 1) * level(code(1, 40, 4))));

        let mut p = Parts::default();
        p.put("weight", Plain::E4M3, &[rows, COLS], (0..rows * COLS).map(|i| eight(i / COLS, i % COLS)).collect());
        // Squares of 32, the last of which are cut off.
        p.reals("weight_scale_inv", &[2, 4], &steps(2, 4));
        p.check("FP8 with squares", FP8, rows, |r, c| step(r / 32, c / 32) * e4m3(eight(r, c)));
        p.reals("weight_scale", &[], &[0.5]);
        p.check("FP8 with one scale", FP8, rows, |r, c| 0.5 * e4m3(eight(r, c)));
    }

    #[test]
    fn whole_numbers_in_bytes() {
        let rows = 40;
        let (mut p, at) = (Parts::default(), |r: usize, c: usize| code(r, c, 4) as i32 - 8);
        p.put("weight", Plain::U8, &[rows / 2, COLS], (0..rows / 2 * COLS).map(|i| (at(i / COLS * 2, i % COLS) & 15 | (at(i / COLS * 2 + 1, i % COLS) & 15) << 4) as u8).collect());
        p.reals("weight_scale", &[rows, 2], &steps(rows, 2));
        p.check("ModelOpt", 2, rows, |r, c| step(r, c / 64) * at(r, c) as f32);
        let (mut p, at) = (Parts::default(), |r: usize, c: usize| code(r, c, 8) % 3);
        p.put("weight", Plain::U8, &[rows / 4, COLS], (0..rows / 4 * COLS).map(|i| (0..4).fold(0, |a, q| a | (at(i / COLS + q * rows / 4, i % COLS) as u8) << (2 * q))).collect());
        p.reals("weight_scale", &[1], &[4.]);
        p.check("BitNet", 42, rows, |r, c| (at(r, c) as f32 - 1.) / 4.);
        p.1.push(("linear_class", "autobitlinear"));
        p.check("BitNet, online", 42, rows, |r, c| (at(r, c) as f32 - 1.) * 4.);
    }

    #[test]
    fn bitsandbytes() {
        let rows = 40;
        let mut p = Parts::default();
        let flat = |i: usize| code(i / COLS, i % COLS, 4) as u8;
        p.put("weight", Plain::U8, &[rows * COLS / 2, 1], (0..rows * COLS / 2).map(|i| flat(2 * i) << 4 | flat(2 * i + 1)).collect());
        p.reals("weight.absmax", &[2 * rows], &steps(rows, 2));
        p.reals("weight.quant_map", &[16], &super::super::grids::NORMAL);
        let state = |s: &str| (Plain::U8, vec![s.len()], s.as_bytes().to_vec());
        let name = "m.weight.quant_state.bitsandbytes__nf4";
        p.0.insert(name.into(), state(r#"{"quant_type":"nf4","blocksize":64,"dtype":"float16","shape":[40,128]}"#));
        let normal = |r, c| super::super::grids::NORMAL[code(r, c, 4) as usize];
        p.check("NF4", blocks::NF4, rows, |r, c| step(r, c / 64) * normal(r, c));
        // Scales in eight bits, 32 of them to a scale of their own.
        p.put("weight.absmax", Plain::U8, &[2 * rows], (0..2 * rows).map(|i| i as u8).collect());
        p.reals("weight.nested_quant_map", &[256], &(0..256).map(|i| i as f32 / 256.).collect::<Vec<_>>());
        p.reals("weight.nested_absmax", &[3], &[1., 2., 3.]);
        p.0.insert(name.into(), state(r#"{"blocksize":64,"nested_blocksize":32,"nested_offset":0.5,"shape":[40,128]}"#));
        p.check("nested", blocks::NF4, rows, |r, c| {
            let i = 2 * r + c / 64;
            (i as f32 / 256. * (1 + i / 32) as f32 + 0.5) * normal(r, c)
        });
        let mut p = Parts::default();
        p.put("weight", Plain::I8, &[rows, COLS], (0..rows * COLS).map(|i| code(i / COLS, i % COLS, 8) as u8).collect());
        p.reals("SCB", &[rows], &steps(rows, 1));
        p.check("eight bits", 8, rows, |r, c| step(r, 0) / 127. * f32::from((code(r, c, 8) as u8).cast_signed()));
    }

    #[test]
    fn mlx_hqq_and_quanto() {
        let rows = 40;
        for bits in [2, 3, 4, 5, 6, 8] {
            let mut p = Parts::default();
            p.put("weight", Plain::U32, &[rows, 4 * bits], (0..rows).flat_map(|r| dense(bits, COLS, |c| code(r, c, bits))).collect());
            p.reals("scales", &[rows, 2], &steps(rows, 2));
            p.reals("biases", &[rows, 2], &(0..2 * rows).map(|i| -(i as f32) / 7.).collect::<Vec<_>>());
            let kind = [0, 0, 3, 3, 3, 7, blocks::AFFINE, 0, blocks::AFFINE][bits];
            p.check(&format!("MLX, {bits} bits"), kind, rows, |r, c| step(r, c / 64) * code(r, c, bits) as f32 - (2 * r + c / 64) as f32 / 7.);
        }
        // Lines of 64, whose first part is in the highest bits for HQQ, and in the lowest for quanto.
        let lines = 2 * rows;
        for (each, bits) in [(2, 4), (4, 2), (8, 1)] {
            let high = lines / each;
            let packed = |top: bool| (0..high * 64).map(|i| (0..each).fold(0u8, |a, s| a | (code((s * high + i / 64) / 2, (s * high + i / 64) % 2 * 64 + i % 64, bits) as u8) << (bits * if top { each - 1 - s } else { s }))).collect::<Vec<_>>();
            let zeros = (0..lines).map(|i| (i % 3) as f32).collect::<Vec<_>>();
            let want = |r: usize, c: usize| step(r, c / 64) * (code(r, c, bits) as f32 - ((2 * r + c / 64) % 3) as f32);
            let loaded = |p: &Parts| load(p, "m.weight", &[COLS, rows]).unwrap().floats().unwrap();
            let mut p = Parts::default();
            p.put("W_q", Plain::U8, &[high, 64], packed(true));
            p.reals("scale", &[lines, 1], &steps(rows, 2));
            p.reals("zero", &[lines, 1], &zeros);
            let mut q = Parts::default();
            q.put("weight._data._data", Plain::U8, &[high, 64], packed(false));
            q.reals("weight._scale", &[lines, 1], &steps(rows, 2));
            q.put("weight._shift", Plain::I8, &[lines, 1], zeros.iter().map(|&z| z as u8).collect());
            for (what, v) in [("HQQ", loaded(&p)), ("quanto", loaded(&q))] {
                for (i, v) in v.iter().enumerate() {
                    let want = want(i / COLS, i % COLS);
                    assert!((v - want).abs() < 2e-3 * want.abs().max(0.25), "{what}, {bits} bits, {i}: {v} and {want}");
                }
            }
        }
        // Ten codes of three bits in a word, the first in the highest.
        let mut p = Parts::default();
        let words = (0..8 * 64).flat_map(|i| (0..10).fold(0u32, |a, s| a | code((s * 8 + i / 64) / 2, (s * 8 + i / 64) % 2 * 64 + i % 64, 3) << (27 - 3 * s)).to_le_bytes()).collect();
        p.put("W_q", Plain::I32, &[8, 64], words);
        p.reals("scale", &[lines, 1], &steps(rows, 2));
        p.reals("zero", &[lines, 1], &vec![4.; lines]);
        p.check("HQQ, 3 bits", 2, rows, |r, c| step(r, c / 64) * (code(r, c, 3) as f32 - 4.));
    }

    #[test]
    fn codebooks() {
        let (rows, mut p) = (40, Parts::default());
        // Two books of 256 vectors of eight, for one output.
        let at = |r: usize, i: usize, m: usize| code(r, 8 * i + m, 8) as usize;
        p.put("codes", Plain::I8, &[rows, 16, 2], (0..rows * 32).map(|i| at(i / 32, i % 32 / 2, i % 2) as u8).collect());
        let value = |m: usize, c: usize, j: usize| ((m * 5 + c * 3 + j) % 17) as f32 / 8. - 1.;
        p.reals("codebooks", &[2, 256, 1, 8], &(0..4096).map(|i| value(i / 2048, i / 8 % 256, i % 8)).collect::<Vec<_>>());
        p.reals("scales", &[rows, 1, 1, 1], &steps(rows, 1));
        p.check("AQLM", 1, rows, |r, c| step(r, 0) * (0..2).map(|m| value(m, at(r, c / 8, m), c % 8)).sum::<f32>());
    }

    #[test]
    fn exl3_tiles_are_turned() {
        let (rows, k2) = (256, 6usize);
        let tile = |o: usize, i: usize, b: usize| (o * 77 + i * 13 + b * 5) as u8;
        let mut p = Parts::default();
        let bytes = 16 * k2;
        p.put("trellis", Plain::I16, &[COLS / 16, rows / 16, bytes / 2], (0..COLS / 16 * rows / 16 * bytes).map(|n| tile(n / bytes % (rows / 16), n / bytes / (rows / 16), n % bytes)).collect());
        p.put("suh", Plain::F16, &[COLS], [0, 0x3c].repeat(COLS));
        p.put("svh", Plain::F16, &[rows], [0, 0x40].repeat(rows));
        assert!(load(&p, "m.weight", &[COLS, rows]).is_err(), "no codebook is named");
        p.put("mul1", Plain::I32, &[], vec![0; 4]);
        let raw = load(&p, "m.weight", &[COLS, rows]).unwrap();
        assert_eq!((raw.kind, raw.data.len()), (166, exl3::dense_bytes(COLS, rows, k2 as u8)));
        assert_eq!(raw.data[(3 * COLS / 16 + 2) * bytes + 7], tile(3, 2, 7));
    }

    #[test]
    fn what_cannot_be_read_says_so() {
        let mut p = Parts::default();
        assert!(find(&p, "m.weight").is_none() && unknown(&p, "m.weight").is_none());
        p.put("indices", Plain::U16, &[4], vec![0; 8]);
        assert!(unknown(&p, "m.weight").unwrap().contains("VPTQ"));
        // Sizes that do not fit give an error, whatever they are.
        for shape in [[1usize, 1], [16, 7], [3, 40]] {
            let mut p = Parts::default();
            p.put("qweight", Plain::I32, &shape, vec![0; 4 * shape[0] * shape[1]]);
            p.reals("scales", &[1, 40], &[1.; 40]);
            assert!(load(&p, "m.weight", &[COLS, 40]).is_err());
        }
    }
}
