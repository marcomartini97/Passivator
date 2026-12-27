//! Reader for `.basalt` v2 (one file) and v3 (several parts) model packs.
//!
//! Layout from the [Basalt documentation](https://github.com/jesdga95/basalt/blob/HEAD/docs/model-file.md):
//! a 64 KiB little-endian header holds a 64-byte file record, 128-byte section records and, in part 1, a 40-byte
//! record per further part. Sections used here are `meta` (JSON), `gguf` and `dense` (tensors), `dense.index`,
//! `experts` and `experts.layout`.
//!
//! Only the directory is read on open. Payloads stay packed on disk and are not converted. The section SHA-256
//! digests are exposed but not verified.
use crate::{
    gguf::{Metadata, Tensor},
    json_pull::Json,
};
use std::{
    collections::{BTreeMap, HashSet},
    fs::File,
    io::{self, Error, ErrorKind, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

pub const MAGIC: &[u8; 8] = b"BASALTMF";
pub const HEADER_BYTES: usize = 65_536;
pub const SECTION_ALIGN: u64 = 2 << 20;
pub const MAX_SECTIONS: u32 = 511;
/// A pack has at most 99 parts.
pub const MAX_EXTRA_PARTS: u8 = 98;
/// Basalt's MXFP8: four scales, then 128 codes, in 132 bytes.
pub const MXFP8: u32 = 46;
/// Bound on each directory section loaded into memory.
const MAX_DIRECTORY: u64 = 256 << 20;
const MAX_EXPERTS: usize = 1 << 20;

fn invalid(msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, msg.into())
}
fn check(ok: bool, msg: impl FnOnce() -> String) -> io::Result<()> {
    if ok { Ok(()) } else { Err(invalid(msg())) }
}
fn within(offset: u64, bytes: u64, end: u64) -> bool {
    offset.checked_add(bytes).is_some_and(|n| n <= end)
}

#[derive(Clone, Debug)]
pub struct Section {
    pub name: String,
    pub offset: u64,
    pub bytes: u64,
    pub sha256: [u8; 32],
    /// Zero-based index of the part holding this section.
    pub part: u8,
}

#[derive(Clone, Debug)]
pub struct Header {
    pub version: u32,
    pub file_bytes: u64,
    /// Zero-based index of this part.
    pub part: u8,
    pub extra_parts: u8,
    pub pack_id: [u8; 32],
    pub sections: Vec<Section>,
    /// Sizes of parts 2 and up. Only part 1 lists them.
    pub part_bytes: Vec<u64>,
}

/// Split `"dir/model-01.basalt"` into `("dir/model", 1)`. Single-file names give `None`.
pub fn part_info(name: &str) -> Option<(&str, u32)> {
    let (stem, index) = name.strip_suffix(".basalt")?.rsplit_once('-')?;
    if index.len() != 2 || !index.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let number = index.parse().ok()?;
    (1..=99).contains(&number).then_some((stem, number))
}

/// Path of a zero-based part, given the path of part 1.
pub fn part_path(first: &Path, index: usize) -> io::Result<PathBuf> {
    if index == 0 {
        return Ok(first.to_path_buf());
    }
    let stem = first
        .file_name()
        .and_then(|s| s.to_str())
        .and_then(|s| s.strip_suffix("-01.basalt"))
        .ok_or_else(|| invalid("part 1 of a multi-part pack must end in -01.basalt"))?;
    Ok(first.with_file_name(format!("{stem}-{:02}.basalt", index + 1)))
}

/// Parse a header and check it against the size of the file it came from.
pub fn parse_header(buf: &[u8], actual_bytes: u64) -> io::Result<Header> {
    check(buf.len() >= HEADER_BYTES, || {
        "truncated Basalt header".into()
    })?;
    let word = |at: usize| u32::from_le_bytes(buf[at..at + 4].try_into().unwrap());
    let long = |at: usize| u64::from_le_bytes(buf[at..at + 8].try_into().unwrap());
    let digest = |at: usize| -> [u8; 32] { buf[at..at + 32].try_into().unwrap() };

    check(&buf[..8] == MAGIC, || "not a Basalt file".into())?;
    let version = word(8);
    check(matches!(version, 2 | 3), || {
        format!("unsupported Basalt version {version}")
    })?;
    let count = word(12);
    check(count <= MAX_SECTIONS, || "too many Basalt sections".into())?;
    let file_bytes = long(16);
    check(file_bytes == actual_bytes, || {
        format!("Basalt header records {file_bytes} bytes, file has {actual_bytes}")
    })?;
    let (part, extra_parts) = (buf[24], buf[25]);
    check(
        extra_parts <= MAX_EXTRA_PARTS && part <= extra_parts,
        || "invalid Basalt part numbers".into(),
    )?;
    check(version == 3 || extra_parts == 0, || {
        "Basalt v2 packs have one part".into()
    })?;
    let pack_id = digest(32);

    let sections_end = 64 + count as usize * 128;
    let listed = if part == 0 { extra_parts as usize } else { 0 };
    check(sections_end + listed * 40 <= HEADER_BYTES, || {
        "Basalt tables exceed the header".into()
    })?;
    let mut part_bytes = Vec::with_capacity(listed);
    for i in 0..listed {
        let at = sections_end + i * 40;
        check(digest(at + 8) == pack_id, || {
            format!("part {} belongs to another pack", i + 2)
        })?;
        part_bytes.push(long(at));
    }

    let mut names = HashSet::new();
    let mut sections = Vec::with_capacity(count as usize);
    for i in 0..count as usize {
        let at = 64 + i * 128;
        let raw = &buf[at..at + 64];
        let name = std::str::from_utf8(raw.split(|&b| b == 0).next().unwrap_or_default())
            .map_err(|_| invalid("section name is not UTF-8"))?
            .to_string();
        let section = Section {
            offset: long(at + 64),
            bytes: long(at + 72),
            sha256: digest(at + 80),
            part: buf[at + 112],
            name,
        };
        let Section {
            name,
            offset,
            bytes,
            ..
        } = &section;
        check(!name.is_empty() && names.insert(name.clone()), || {
            format!("empty or duplicate section {name:?}")
        })?;
        check(section.part <= extra_parts, || {
            format!("section {name:?} is in a missing part")
        })?;
        check(
            *bytes == 0 || (*offset >= HEADER_BYTES as u64 && offset.is_multiple_of(SECTION_ALIGN)),
            || format!("misaligned section {name:?}"),
        )?;
        // Later parts do not record each other's sizes.
        if part == 0 {
            let end = match section.part {
                0 => file_bytes,
                n => part_bytes[n as usize - 1],
            };
            check(within(*offset, *bytes, end), || {
                format!("section {name:?} exceeds its part")
            })?;
        }
        sections.push(section);
    }
    Ok(Header {
        version,
        file_bytes,
        part,
        extra_parts,
        pack_id,
        sections,
        part_bytes,
    })
}

/// Rearrange Basalt MXFP8 blocks into four groups of one scale and its 32 codes. No value changes.
pub fn regroup_mxfp8(src: &[u8]) -> io::Result<Vec<u8>> {
    let (blocks, rest) = src.as_chunks::<132>();
    check(rest.is_empty(), || "partial MXFP8 block".into())?;
    let mut out = Vec::with_capacity(src.len());
    for block in blocks {
        let (scales, codes) = block.split_at(4);
        for (scale, codes) in scales.iter().zip(codes.as_chunks::<32>().0) {
            out.push(*scale);
            out.extend_from_slice(codes);
        }
    }
    Ok(out)
}

/// A scalar from the pack's GGUF metadata.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Bool(bool),
    /// Literal JSON text, so that integers above 2^53 stay exact.
    Number(String),
    Text(String),
}
impl Value {
    pub fn number<T: std::str::FromStr>(&self) -> Option<T> {
        match self {
            // Basalt writes non-finite floats as the strings "inf", "-inf" and "nan".
            Self::Number(s) | Self::Text(s) => s.parse().ok(),
            Self::Bool(_) => None,
        }
    }
    pub fn text(&self) -> Option<&str> {
        match self {
            Self::Text(s) => Some(s),
            _ => None,
        }
    }
}

/// A tensor whose offset is absolute within `part`.
#[derive(Debug)]
pub struct Entry {
    pub part: usize,
    pub tensor: Tensor,
}

/// One expert's packed matrices, at an absolute offset within `part`. Fields named `kind` hold type IDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Expert {
    pub layer: u32,
    pub expert: u32,
    /// `None` for experts without a gate.
    pub gate_kind: Option<u32>,
    pub up_kind: u32,
    pub down_kind: u32,
    pub part: usize,
    pub offset: u64,
    pub bytes: u64,
}

/// An open pack: the merged directory of all its parts.
#[derive(Debug)]
pub struct Pack {
    pub header: Header,
    pub architecture: Option<String>,
    /// Scalars only. Arrays, such as an inline vocabulary, are skipped.
    pub metadata: BTreeMap<String, Value>,
    /// In file order.
    pub tensors: Vec<Entry>,
    /// Ordered by layer, then expert.
    pub experts: Vec<Expert>,
    files: Vec<File>,
}

fn open_part(path: &Path) -> io::Result<(File, Header)> {
    let context = |e: Error| Error::new(e.kind(), format!("{}: {e}", path.display()));
    let mut file = File::open(path).map_err(context)?;
    let mut buf = vec![0; HEADER_BYTES];
    file.read_exact(&mut buf).map_err(context)?;
    let len = file.metadata()?.len();
    let header = parse_header(&buf, len).map_err(context)?;
    Ok((file, header))
}

impl Pack {
    /// Open a pack from the path of its only file or its first part. Every part must be present.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref();
        let (file, header) = open_part(path)?;
        check(header.part == 0, || {
            format!(
                "{}: open part 1, not part {}",
                path.display(),
                header.part + 1
            )
        })?;
        let mut files = vec![file];
        for (i, &bytes) in header.part_bytes.iter().enumerate() {
            let name = part_path(path, i + 1)?;
            let (file, part) = open_part(&name)?;
            check(
                part.part as usize == i + 1
                    && part.pack_id == header.pack_id
                    && part.file_bytes == bytes,
                || format!("{}: does not match part 1", name.display()),
            )?;
            files.push(file);
        }
        let mut pack = Self {
            header,
            architecture: None,
            metadata: BTreeMap::new(),
            tensors: vec![],
            experts: vec![],
            files,
        };
        pack.index()?;
        Ok(pack)
    }

    pub fn section(&self, name: &str) -> Option<&Section> {
        self.header.sections.iter().find(|s| s.name == name)
    }

    /// Read a whole section, such as `tokenizer/vocab.json`. Fails above `limit` bytes.
    pub fn read_section(&mut self, name: &str, limit: u64) -> io::Result<Option<Vec<u8>>> {
        let Some(s) = self.section(name) else {
            return Ok(None);
        };
        check(s.bytes <= limit, || {
            format!("section {name:?} exceeds {limit} bytes")
        })?;
        let (part, offset, bytes) = (s.part as usize, s.offset, s.bytes);
        self.read_at(part, offset, bytes).map(Some)
    }

    /// The vocabulary, which has sections of its own.
    pub fn vocabulary(&mut self) -> io::Result<Metadata> {
        const LIMIT: u64 = 128 << 20;
        let mut section = |name: &str| self.read_section(name, LIMIT)?.ok_or_else(|| invalid(format!("pack has no {name}")));
        let (names, merges, about) =
            (section("tokenizer/vocab.json")?, section("tokenizer/merges.txt")?, section("tokenizer/tokenizer.json")?);
        let mut out = Metadata::default();
        let mut json = Json::new(&about);
        json.object(|r, key| match key.as_str() {
            "pre" if r.peek() == b'"' => {
                out.split = r.string()?;
                Ok(())
            }
            _ => r.skip(),
        })?;
        let mut json = Json::new(&names);
        json.object(|r, name| {
            let id = r.unsigned()? as usize;
            check(id < 1 << 21, || "token outside the vocabulary".into())?;
            if out.tokens.len() <= id {
                out.tokens.resize(id + 1, String::new());
            }
            out.tokens[id] = name;
            Ok(())
        })?;
        json.finish()?;
        let merges = String::from_utf8(merges).map_err(|_| invalid("merges are not UTF-8"))?;
        out.merges = merges.lines().filter(|l| !l.is_empty()).map(String::from).collect();
        Ok(out)
    }

    /// The file of a zero-based part, for loaders that seek to a tensor's offset themselves.
    pub fn file(&mut self, part: usize) -> io::Result<&mut File> {
        self.files
            .get_mut(part)
            .ok_or_else(|| invalid("missing Basalt part"))
    }

    pub fn read_at(&mut self, part: usize, offset: u64, bytes: u64) -> io::Result<Vec<u8>> {
        let len = usize::try_from(bytes).map_err(|_| invalid("range too large"))?;
        let file = self.file(part)?;
        check(within(offset, bytes, file.metadata()?.len()), || {
            "range exceeds its part".into()
        })?;
        file.seek(SeekFrom::Start(offset))?;
        let mut data = vec![0; len];
        file.read_exact(&mut data)?;
        Ok(data)
    }

    fn index(&mut self) -> io::Result<()> {
        let meta = self
            .read_section("meta", MAX_DIRECTORY)?
            .ok_or_else(|| invalid("pack has no meta section"))?;
        self.read_meta(&meta)?;
        if self.section("dense").is_some()
            && let Some(raw) = self.read_section("dense.index", MAX_DIRECTORY)?
        {
            self.read_dense(&raw)?;
        }
        if self.section("experts").is_some()
            && let Some(raw) = self.read_section("experts.layout", MAX_DIRECTORY)?
        {
            self.read_experts(&raw)?;
        }
        self.tensors.sort_by_key(|e| (e.part, e.tensor.offset));
        Ok(())
    }

    fn read_meta(&mut self, raw: &[u8]) -> io::Result<()> {
        let mut fallback = None;
        let mut names = HashSet::new();
        let mut json = Json::new(raw);
        json.object(|r, key| match key.as_str() {
            "arch" if r.peek() == b'"' => {
                fallback = Some(r.string()?);
                Ok(())
            }
            "gguf_kv" => r.object(|r, key| {
                let value = match r.peek() {
                    b'"' => Value::Text(r.string()?),
                    b'-' | b'0'..=b'9' => Value::Number(r.number()?.to_string()),
                    b't' | b'f' => Value::Bool(r.literal()? == Some(true)),
                    _ => return r.skip(),
                };
                check(!self.metadata.contains_key(&key), || {
                    format!("duplicate metadata key {key:?}")
                })?;
                self.metadata.insert(key, value);
                Ok(())
            }),
            "tensors" => r.object(|r, name| {
                check(names.insert(name.clone()), || {
                    format!("duplicate tensor {name:?}")
                })?;
                let entry = self.read_tensor(r, name)?;
                self.tensors.push(entry);
                Ok(())
            }),
            _ => r.skip(),
        })?;
        json.finish()?;
        self.architecture = self
            .metadata
            .get("general.architecture")
            .and_then(Value::text)
            .map(str::to_string)
            .or(fallback);
        Ok(())
    }

    fn read_tensor(&self, r: &mut Json, name: String) -> io::Result<Entry> {
        let (mut kind, mut offset, mut bytes) = (None, None, None);
        let mut dims = vec![];
        let mut section = "gguf".to_string();
        r.object(|r, key| {
            match key.as_str() {
                "type_id" => kind = Some(r.unsigned()?),
                "offset" => offset = Some(r.unsigned()?),
                "bytes" => bytes = Some(r.unsigned()?),
                "section" if r.peek() == b'"' => section = r.string()?,
                "shape" => {
                    dims.clear();
                    r.array(|r| {
                        dims.push(r.unsigned()?);
                        Ok(())
                    })?
                }
                _ => r.skip()?,
            }
            Ok(())
        })?;
        let (Some(kind), Some(offset), Some(bytes)) = (kind, offset, bytes) else {
            return Err(invalid(format!(
                "tensor {name:?} lacks a type, offset or size"
            )));
        };
        let kind = kind
            .try_into()
            .map_err(|_| invalid(format!("tensor {name:?} has an invalid type")))?;
        self.entry(&section, name, dims, kind, offset, bytes)
    }

    fn entry(
        &self,
        section: &str,
        name: String,
        dims: Vec<u64>,
        kind: u32,
        offset: u64,
        bytes: u64,
    ) -> io::Result<Entry> {
        let s = self
            .section(section)
            .ok_or_else(|| invalid(format!("tensor {name:?} is in missing section {section:?}")))?;
        check(within(offset, bytes, s.bytes), || {
            format!("tensor {name:?} exceeds section {section:?}")
        })?;
        check(!dims.is_empty() && !dims.contains(&0), || {
            format!("tensor {name:?} has an invalid shape")
        })?;
        let expected = if kind == MXFP8 {
            dims.iter()
                .try_fold(1u64, |a, &b| a.checked_mul(b))
                .filter(|n| n.is_multiple_of(128))
                .and_then(|n| (n / 128).checked_mul(132))
        } else {
            // Types unknown to the GGUF reader, such as EXL3, keep their recorded size.
            Some(crate::quant::blocks::bytes(kind, &dims).unwrap_or(bytes))
        };
        check(expected == Some(bytes), || {
            format!("tensor {name:?} has {bytes} bytes, its shape needs {expected:?}")
        })?;
        Ok(Entry {
            part: s.part as usize,
            tensor: Tensor {
                name,
                dims,
                kind,
                offset: s.offset + offset,
                bytes,
            },
        })
    }

    /// Lines of `name _ kind offset bytes _ _ dims...`. Tensors already listed in `meta` win.
    fn read_dense(&mut self, raw: &[u8]) -> io::Result<()> {
        let text = std::str::from_utf8(raw).map_err(|_| invalid("dense.index is not UTF-8"))?;
        let mut names: HashSet<_> = self.tensors.iter().map(|e| e.tensor.name.clone()).collect();
        for line in text.lines().filter(|l| !l.starts_with('#')) {
            let cols: Vec<_> = line.split_whitespace().collect();
            let [name, _, kind, offset, bytes, _, _, dims @ ..] = cols.as_slice() else {
                check(cols.is_empty(), || {
                    format!("short dense.index line {line:?}")
                })?;
                continue;
            };
            let int = |s: &str| {
                s.parse::<u64>()
                    .map_err(|_| invalid(format!("invalid dense.index line {line:?}")))
            };
            let bytes = int(bytes)?;
            if bytes == 0 || !names.insert(name.to_string()) {
                continue;
            }
            // Basalt's dense kinds, as GGML type IDs.
            let kind = match int(kind)? {
                2 => 0,
                4 => 30,
                5 => 1,
                n => return Err(invalid(format!("unsupported dense kind {n} for {name:?}"))),
            };
            let dims = dims.iter().map(|d| int(d)).collect::<io::Result<_>>()?;
            let entry = self.entry("dense", name.to_string(), dims, kind, int(offset)?, bytes)?;
            self.tensors.push(entry);
        }
        Ok(())
    }

    /// Lines of `layer gate_up_kind down_kind offset blob_bytes [up_kind]`. Mixed-width layers add a line
    /// `e layer expert gate_up_kind down_kind up_kind blob_bytes` for each expert, stored in expert order.
    fn read_experts(&mut self, raw: &[u8]) -> io::Result<()> {
        struct Layer {
            offset: u64,
            shared: [u64; 4],
            each: BTreeMap<u64, [u64; 4]>,
        }
        let text = std::str::from_utf8(raw).map_err(|_| invalid("experts.layout is not UTF-8"))?;
        let mut count = None;
        let mut gated = true;
        let mut layers = BTreeMap::<u64, Layer>::new();
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let bad = || invalid(format!("invalid experts.layout line {line:?}"));
            if line.starts_with('#') {
                gated &= !["no gate", "gateless", "[up | down]"]
                    .iter()
                    .any(|s| line.contains(s));
                if let Some((_, rest)) = line.split_once("n_expert ") {
                    let end = rest
                        .find(|c: char| !c.is_ascii_digit())
                        .unwrap_or(rest.len());
                    count = rest[..end].parse().ok().or(count);
                }
                continue;
            }
            let each = line.strip_prefix("e ");
            let cols = each
                .unwrap_or(line)
                .split_whitespace()
                .map(|s| s.parse::<u64>().map_err(|_| bad()))
                .collect::<io::Result<Vec<_>>>()?;
            let fresh = match (each, cols.as_slice()) {
                (Some(_), &[layer, expert, gate, down, up, bytes]) => layers
                    .get_mut(&layer)
                    .ok_or_else(bad)?
                    .each
                    .insert(expert, [gate, up, down, bytes])
                    .is_none(),
                (None, &[layer, gate, down, offset, bytes, ref up @ ..]) if up.len() < 2 => {
                    let up = up.first().copied().unwrap_or(gate);
                    let layer_info = Layer {
                        offset,
                        shared: [gate, up, down, bytes],
                        each: BTreeMap::new(),
                    };
                    layers.insert(layer, layer_info).is_none()
                }
                _ => return Err(bad()),
            };
            check(fresh, || format!("repeated experts.layout line {line:?}"))?;
        }
        if layers.is_empty() {
            return Ok(());
        }
        let arch = self.architecture.as_deref().unwrap_or_default();
        let count: u64 = count
            .or_else(|| self.metadata.get(&format!("{arch}.expert_count"))?.number())
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("unknown expert count"))?;
        check(
            count
                .checked_mul(layers.len() as u64)
                .is_some_and(|n| n <= MAX_EXPERTS as u64),
            || "too many experts".into(),
        )?;
        let section = self
            .section("experts")
            .ok_or_else(|| invalid("missing experts section"))?;
        let kind = |n: u64| u32::try_from(n).map_err(|_| invalid("invalid expert type"));
        let mut experts = vec![];
        for (&layer, info) in &layers {
            // Keys are unique, so the right number of keys below the count covers every expert.
            let complete = info.each.len() as u64 == count
                && info.each.last_key_value().is_some_and(|(&k, _)| k < count);
            check(info.each.is_empty() || complete, || {
                format!("layer {layer} does not list each of its {count} experts")
            })?;
            let mut offset = info.offset;
            for expert in 0..count {
                let [gate, up, down, bytes] = *info.each.get(&expert).unwrap_or(&info.shared);
                check(bytes > 0 && within(offset, bytes, section.bytes), || {
                    format!("layer {layer} expert {expert} is empty or exceeds its section")
                })?;
                experts.push(Expert {
                    layer: kind(layer)?,
                    expert: kind(expert)?,
                    gate_kind: gated.then(|| kind(gate)).transpose()?,
                    up_kind: kind(up)?,
                    down_kind: kind(down)?,
                    part: section.part as usize,
                    offset: section.offset + offset,
                    bytes,
                });
                offset += bytes;
            }
        }
        self.experts = experts;
        Ok(())
    }
}

#[cfg(test)]
#[path = "basalt_checks.rs"]
pub(crate) mod tests;
