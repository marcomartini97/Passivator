//! Strata model files (`.strata`): the header, the manifest, the expert index and the lookup shards.
//!
//! There is no published description. This layout was worked out from the bytes of published files, their manifests and
//! the original weights of the same models, not from Strata's source:
//!
//! - The magic `STRATA`, the bytes 0 and 1, four u16 (two versions, the kind of file, six sections). Files with 16 KiB
//!   pages have 16 zero bytes next.
//! - The manifest's offset, length and SHA-256: zstd-compressed JSON.
//! - Sections 0 to 4 in 64 bytes each: a u32 number, a u32, a u64 (0), offset, length and SHA-256. 0: tensors, by the
//!   manifest's offsets. 2: the expert index. 3: experts, or the rows of a lookup shard. 4: notes. A sixth entry holds
//!   the checksum of a lookup shard instead.
//! - An index entry has 32 bytes: a u16 expert, the types of its two matrices, a u32 (0), then from the start of
//!   section 3 a u64 offset, a u32 length and where in it the second matrix starts, and 8 zero bytes. Each layer lists
//!   all its experts, in an order of its own.
pub use crate::quant::strata as codec;

use crate::{
    experts::host::read_all,
    json_pull::Json,
    quant::half,
    sha256::{Sha256, sha256},
    zstd,
};
use codec::Kind;
use std::{
    collections::HashMap,
    fs::File,
    io::{self, Error, ErrorKind},
    path::Path,
};

const MAGIC: &[u8] = b"STRATA\0\x01";
const SECTIONS: usize = 6;
const ENTRY: usize = 32;
const EMPTY: [u8; 32] = [0; 32];
/// The most bytes of a manifest, which may hold a tokenizer.
const MANIFEST: usize = 1 << 30;
const LOOKUP_PAGE: u64 = 4096;

fn invalid(why: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, why.into())
}
fn ensure(ok: bool, why: &str) -> io::Result<()> {
    if ok { Ok(()) } else { Err(invalid(why)) }
}
fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(b[at..at + 2].try_into().unwrap())
}
fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Section {
    pub offset: u64,
    pub bytes: u64,
    pub sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    /// None for a type this module does not know, or a table without one.
    pub kind: Option<Kind>,
    pub shape: Vec<usize>,
    /// From the start of the file.
    pub offset: u64,
    pub bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Expert {
    pub gate_up: Kind,
    pub down: Kind,
    /// From the start of the file.
    pub offset: u64,
    pub bytes: usize,
    /// Where the down matrix starts in these bytes.
    pub down_at: usize,
}

/// The matrices of an expert, row by row: `down · (silu(gate · x) * (up · x))`.
#[derive(Debug, PartialEq)]
pub struct Weights {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

/// The rows of a lookup shard: a float and signed bytes, `per_page` to 4 KiB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lookup {
    offset: u64,
    pub dim: usize,
    pub rows: u64,
    per_page: u64,
}

#[derive(Debug)]
pub struct Strata {
    file: File,
    /// 0: a model. The published vision and lookup files have other numbers.
    pub kind: u16,
    /// By number. The last one is empty.
    pub sections: [Section; SECTIONS],
    /// The JSON as it is in the file, for what only one model needs.
    pub manifest: Vec<u8>,
    pub format: String,
    /// The whole numbers of the model's text configuration.
    pub config: HashMap<String, u64>,
    pub tensors: Vec<Tensor>,
    pub layers: usize,
    /// Layer by layer, each in the order of the experts.
    pub experts: Vec<Expert>,
    pub lookup: Option<Lookup>,
}

/// A tensor of the manifest: name, type, shape, offset and bytes.
type Listed = (String, Option<Kind>, Vec<usize>, u64, usize);

/// What the manifest says, before it is checked against the file.
#[derive(Default)]
struct Manifest {
    format: String,
    config: HashMap<String, u64>,
    tensors: Vec<Listed>,
    numbers: HashMap<String, u64>,
}

fn numbers(j: &mut Json, into: &mut HashMap<String, u64>) -> io::Result<()> {
    j.object(|j, key| whole(j, key, into))
}
/// Keeps a value that is a whole number.
fn whole(j: &mut Json, key: String, into: &mut HashMap<String, u64>) -> io::Result<()> {
    if !j.peek().is_ascii_digit() {
        return j.skip();
    }
    if let Ok(n) = j.number()?.parse() {
        into.insert(key, n);
    }
    Ok(())
}

impl Manifest {
    fn read(json: &[u8]) -> io::Result<Self> {
        let mut m = Self::default();
        let mut j = Json::new(json);
        j.object(|j, key| match key.as_str() {
            "format" => {
                m.format = j.string()?;
                Ok(())
            }
            "config" => {
                let (mut own, mut text) = (HashMap::new(), HashMap::new());
                j.object(|j, key| {
                    if key == "text_config" {
                        numbers(j, &mut text)
                    } else {
                        whole(j, key, &mut own)
                    }
                })?;
                own.extend(text);
                m.config = own;
                Ok(())
            }
            "tensors" | "trunk_tensors" | "dspark_tensors" | "lossless_plus_tables" => {
                j.array(|j| {
                    let (mut name, mut kind, mut shape, mut offset, mut bytes) =
                        (None, None, vec![], None, None);
                    j.object(|j, key| {
                        match key.as_str() {
                            "name" => name = Some(j.string()?),
                            "format" | "dtype" => kind = Kind::from_name(&j.string()?),
                            "shape" => j.array(|j| {
                                shape.push(
                                    usize::try_from(j.unsigned()?)
                                        .map_err(|_| invalid("a shape is too large"))?,
                                );
                                Ok(())
                            })?,
                            "offset" => offset = Some(j.unsigned()?),
                            "bytes" => bytes = usize::try_from(j.unsigned()?).ok(),
                            _ => j.skip()?,
                        }
                        Ok(())
                    })?;
                    let (Some(name), Some(offset), Some(bytes)) = (name, offset, bytes) else {
                        return Err(invalid("a tensor without name, offset or size"));
                    };
                    m.tensors.push((name, kind, shape, offset, bytes));
                    Ok(())
                })
            }
            _ => whole(j, key, &mut m.numbers),
        })?;
        j.finish()?;
        Ok(m)
    }

    fn number(&self, names: &[&str]) -> Option<u64> {
        names.iter().find_map(|n| self.numbers.get(*n).copied())
    }
}

impl Strata {
    /// Reads the directory. The manifest and the index are checked against their checksums, the weights are not.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        let read = |s: &Section| -> io::Result<Vec<u8>> {
            let mut b =
                vec![0; usize::try_from(s.bytes).map_err(|_| invalid("a section is too large"))?];
            let n = b.len();
            read_all(&file, &mut b, s.offset, n)?;
            ensure(
                s.sha256 == EMPTY || sha256(&b) == s.sha256,
                "a checksum does not match: the file is damaged",
            )?;
            Ok(b)
        };
        let mut head = [0; 0x50 + SECTIONS * 64];
        ensure(len >= head.len() as u64, "too short for a Strata file")?;
        let n = head.len();
        read_all(&file, &mut head, 0, n)?;
        ensure(head.starts_with(MAGIC), "not a Strata file")?;
        ensure(
            usize::from(u16_at(&head, 14)) == SECTIONS,
            "an unknown version of the Strata format",
        )?;
        let base = if head[16..32] == [0; 16] { 32 } else { 16 };
        let section = |at: usize| -> io::Result<Section> {
            let s = Section {
                offset: u64_at(&head, at),
                bytes: u64_at(&head, at + 8),
                sha256: head[at + 16..at + 48].try_into().unwrap(),
            };
            ensure(
                s.offset.checked_add(s.bytes).is_some_and(|end| end <= len),
                "a section runs past the end of the file",
            )?;
            Ok(s)
        };
        let packed = section(base)?;
        ensure(
            packed.bytes > 0 && packed.bytes < MANIFEST as u64,
            "the size of the manifest",
        )?;
        let mut sections = [Section::default(); SECTIONS];
        for (i, s) in sections[..SECTIONS - 1].iter_mut().enumerate() {
            let at = base + 48 + 64 * i;
            ensure(
                u32_at(&head, at) as usize == i,
                "the sections are out of order",
            )?;
            *s = section(at + 16)?;
        }
        let manifest = zstd::decompress_first_frame(&read(&packed)?, MANIFEST)?;
        let m = Manifest::read(&manifest)?;

        let mut names = std::collections::HashSet::new();
        let tensors = m
            .tensors
            .iter()
            .map(|(name, kind, shape, offset, bytes)| {
                let bad = |why: &str| invalid(format!("tensor {name}: {why}"));
                if !names.insert(name) {
                    return Err(bad("listed twice"));
                }
                if offset
                    .checked_add(*bytes as u64)
                    .is_none_or(|end| end > sections[0].bytes)
                {
                    return Err(bad("outside its section"));
                }
                if let Some(kind) = kind {
                    let cols = shape.last().copied().unwrap_or(1);
                    let rows = shape
                        .iter()
                        .rev()
                        .skip(1)
                        .try_fold(1usize, |a, &b| a.checked_mul(b));
                    if rows.and_then(|r| kind.bytes(r, cols)) != Some(*bytes) {
                        return Err(bad("its size does not match its shape"));
                    }
                }
                Ok(Tensor {
                    name: name.clone(),
                    kind: *kind,
                    shape: shape.clone(),
                    offset: sections[0].offset + offset,
                    bytes: *bytes,
                })
            })
            .collect::<io::Result<Vec<_>>>()?;

        let (mut layers, mut experts) = (0, vec![]);
        if sections[2].bytes > 0 {
            let count = |names: &[&str]| {
                m.number(names)
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&n| n > 0)
                    .ok_or_else(|| invalid("an expert index without its size"))
            };
            layers = count(&["n_moe_layers", "num_physical_layers"])?;
            let each = count(&["n_experts_per_layer", "num_experts_per_layer"])?;
            let index = read(&sections[2])?;
            let used = layers
                .checked_mul(each)
                .and_then(|n| n.checked_mul(ENTRY))
                .filter(|&n| n <= index.len());
            experts = read_index(
                &index[..used.ok_or_else(|| invalid("the expert index is too short"))?],
                each,
                &sections[3],
            )?;
        }
        let lookup = m
            .numbers
            .get("row_bytes")
            .map(|&row_bytes| {
                let get = |k: &str| {
                    m.numbers
                        .get(k)
                        .copied()
                        .ok_or_else(|| invalid(format!("a lookup shard without {k}")))
                };
                let l = Lookup {
                    offset: sections[3].offset,
                    dim: get("row_dim")? as usize,
                    rows: get("total_rows")?,
                    per_page: get("rows_per_4k_page")?,
                };
                // The length of the section is wrong in the published shard, so the file's has to do.
                let end = l
                    .rows
                    .checked_next_multiple_of(l.per_page.max(1))
                    .map(|n| n / l.per_page.max(1))
                    .and_then(|n| n.checked_mul(LOOKUP_PAGE))
                    .and_then(|n| n.checked_add(l.offset));
                ensure(
                    l.per_page > 0
                        && (l.dim as u64).checked_add(4) == Some(row_bytes)
                        && row_bytes
                            .checked_mul(l.per_page)
                            .is_some_and(|n| n <= LOOKUP_PAGE)
                        && end.is_some_and(|end| end <= len),
                    "the rows of the lookup shard",
                )?;
                Ok::<_, Error>(l)
            })
            .transpose()?;
        Ok(Self {
            file,
            kind: u16_at(&head, 12),
            sections,
            format: m.format,
            config: m.config,
            tensors,
            layers,
            experts,
            lookup,
            manifest,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn expert(&self, layer: usize, id: usize) -> Option<&Expert> {
        let each = self.experts.len().checked_div(self.layers)?;
        if id < each {
            self.experts.get(layer.checked_mul(each)? + id)
        } else {
            None
        }
    }

    /// Bytes of the file.
    pub fn read(&self, offset: u64, bytes: usize) -> io::Result<Vec<u8>> {
        let mut b = vec![0; bytes];
        read_all(&self.file, &mut b, offset, bytes)?;
        Ok(b)
    }

    pub fn load(&self, t: &Tensor) -> io::Result<Vec<f32>> {
        let kind = t
            .kind
            .ok_or_else(|| invalid(format!("tensor {}: unknown type", t.name)))?;
        let mut out = vec![0.0; t.shape.iter().product()];
        kind.decode(
            &self.read(t.offset, t.bytes)?,
            t.shape.last().copied().unwrap_or(1),
            1.0,
            &mut out,
        )?;
        Ok(out)
    }

    /// Values in and out of an expert, and its hidden units.
    pub fn expert_shape(&self) -> Option<(usize, usize)> {
        let get = |names: [&str; 2]| {
            names
                .iter()
                .find_map(|n| self.config.get(*n))
                .and_then(|&n| usize::try_from(n).ok())
        };
        Some((
            get(["routed_expert_hidden_size", "hidden_size"])?,
            get(["moe_intermediate_size", "intermediate_size"])?,
        ))
    }

    pub fn load_expert(&self, e: &Expert) -> io::Result<Weights> {
        let (width, ff) = self
            .expert_shape()
            .ok_or_else(|| invalid("the configuration has no expert size"))?;
        e.decode(&self.read(e.offset, e.bytes)?, width, ff)
    }

    /// Adds the row to `out`, which has `dim` values.
    pub fn lookup_row(&self, row: u64, out: &mut [f32]) -> io::Result<()> {
        let l = self.lookup.ok_or_else(|| invalid("not a lookup shard"))?;
        if row >= l.rows || out.len() != l.dim {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "no such row of the lookup shard",
            ));
        }
        let at = row / l.per_page * LOOKUP_PAGE + row % l.per_page * (l.dim as u64 + 4);
        let b = self.read(l.offset + at, l.dim + 4)?;
        let step = f32::from_le_bytes(b[..4].try_into().unwrap());
        for (o, &q) in out.iter_mut().zip(&b[4..]) {
            *o += f32::from(q as i8) * step;
        }
        Ok(())
    }

    /// Whether the bytes of a section are those that were published. None without a checksum, and for a lookup shard,
    /// whose section has no usable length.
    pub fn verify(&self, section: usize) -> io::Result<Option<bool>> {
        let s = self.sections[section];
        if s.sha256 == EMPTY || self.lookup.is_some() {
            return Ok(None);
        }
        let (mut hash, mut buf, mut at) = (Sha256::default(), vec![0; 4 << 20], 0);
        while at < s.bytes {
            let n = (s.bytes - at).min(buf.len() as u64) as usize;
            read_all(&self.file, &mut buf[..n], s.offset + at, n)?;
            hash.update(&buf[..n]);
            at += n as u64;
        }
        Ok(Some(hash.finish() == s.sha256))
    }
}

fn read_index(index: &[u8], each: usize, section: &Section) -> io::Result<Vec<Expert>> {
    let mut out = vec![None; index.len() / ENTRY];
    for (i, b) in index.as_chunks::<ENTRY>().0.iter().enumerate() {
        let id = usize::from(u16_at(b, 0));
        let kind = |code: u8| {
            Kind::from_code(code)
                .ok_or_else(|| invalid(format!("unknown type {code} of an expert")))
        };
        let (offset, bytes, down_at) = (u64_at(b, 8), u32_at(b, 16), u32_at(b, 20) as usize);
        ensure(
            down_at < bytes as usize
                && offset
                    .checked_add(bytes.into())
                    .is_some_and(|end| end <= section.bytes),
            "an expert lies outside its section",
        )?;
        ensure(id < each, "an expert has too high a number")?;
        let slot = &mut out[i / each * each + id];
        ensure(slot.is_none(), "an expert is listed twice")?;
        *slot = Some(Expert {
            gate_up: kind(b[2])?,
            down: kind(b[3])?,
            offset: section.offset + offset,
            bytes: bytes as usize,
            down_at,
        });
    }
    // Each layer has as many entries as experts, and none twice.
    Ok(out.into_iter().flatten().collect())
}

impl Expert {
    /// The matrices in `src`, for `width` values in and out and `ff` hidden units.
    ///
    /// Where a manifest names an `s_xform`, the experts read a rotated input. The matrix before them already has that
    /// rotation, so both fit together as they are.
    pub fn decode(&self, src: &[u8], width: usize, ff: usize) -> io::Result<Weights> {
        // A header comes first: two pairs of floats whose ratio scales the NVFP4 matrices, or a gain for each hidden
        // unit in half floats, which the `S*_K` down matrix was multiplied by.
        let head = match self.gate_up {
            Kind::Sf4 => 16,
            Kind::Mx8 => 0,
            _ => 2 * ff,
        };
        let size = |kind: Kind, rows, cols| {
            kind.bytes(rows, cols)
                .filter(|&n| n > 0)
                .ok_or_else(|| invalid("the shape of an expert"))
        };
        let (a, b) = (
            size(self.gate_up, 2 * ff, width)?,
            size(self.down, width, ff)?,
        );
        let same = matches!(self.gate_up, Kind::Sf4 | Kind::Mx8)
            || matches!(self.down, Kind::Sf4 | Kind::Mx8);
        ensure(
            !same || self.gate_up == self.down,
            "a mix of types in an expert",
        )?;
        ensure(
            head + a == self.down_at && src.len() >= self.down_at + b,
            "the size of an expert does not match its shape",
        )?;
        let float = |at: usize| f32::from_le_bytes(src[at..at + 4].try_into().unwrap());
        let scales = if self.gate_up == Kind::Sf4 {
            [float(0) / float(4), float(8) / float(12)]
        } else {
            [1.0; 2]
        };
        ensure(
            scales.iter().all(|s| s.is_finite()),
            "the scale of an expert",
        )?;
        let mut gate = vec![0.0; 2 * ff * width];
        self.gate_up
            .decode(&src[head..head + a], width, scales[0], &mut gate)?;
        let up = gate.split_off(ff * width);
        let mut down = vec![0.0; width * ff];
        self.down.decode(
            &src[self.down_at..self.down_at + b],
            ff,
            scales[1],
            &mut down,
        )?;
        if head == 2 * ff {
            let gain: Vec<f32> = (0..ff).map(|i| half::read(src, i)).collect();
            ensure(
                gain.iter().all(|g| g.is_finite() && *g > 0.0),
                "the gain of an expert",
            )?;
            for row in down.chunks_exact_mut(ff) {
                for (v, g) in row.iter_mut().zip(&gain) {
                    *v /= g;
                }
            }
        }
        Ok(Weights { gate, up, down })
    }
}

#[cfg(test)]
mod tests;
