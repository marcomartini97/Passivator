//! Little-endian GGUF v3 directory reader. Payloads stay packed on disk.
use crate::quant::{blocks::bytes, trellis::{Kind, Rotation}};
use std::{
    collections::{HashMap, HashSet},
    io::{self, Error, ErrorKind, Read, Seek, SeekFrom},
    ops::Range,
};

fn invalid(msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, msg.into())
}
fn check(ok: bool, msg: &str) -> io::Result<()> {
    if ok { Ok(()) } else { Err(invalid(msg)) }
}

struct Reader<R> {
    input: R,
    end: u64,
    work: u64,
}
impl<R: Read + Seek> Reader<R> {
    fn word(&mut self) -> io::Result<u32> {
        let mut a = [0; 4];
        self.input.read_exact(&mut a)?;
        Ok(u32::from_le_bytes(a))
    }
    fn long(&mut self) -> io::Result<u64> {
        let mut a = [0; 8];
        self.input.read_exact(&mut a)?;
        Ok(u64::from_le_bytes(a))
    }
    fn string(&mut self, max: u64) -> io::Result<String> {
        let len = self.long()?;
        check(len <= max, "oversized name")?;
        let mut data = vec![0; len as usize];
        self.input.read_exact(&mut data)?;
        String::from_utf8(data).map_err(|_| invalid("invalid UTF-8"))
    }
    /// The strings of an array, `bytes` long together at most.
    fn strings(&mut self, tag: u32, count: u64, mut bytes: u64) -> io::Result<Vec<String>> {
        check(
            tag == 9 && self.word()? == 8,
            "expected an array of strings",
        )?;
        let n = self.long()?;
        check(n <= count, "string count limit exceeded")?;
        let mut out = Vec::new();
        for _ in 0..n {
            let s = self.string(bytes.min(1 << 20))?;
            bytes -= s.len() as u64;
            out.push(s);
        }
        Ok(out)
    }
    fn signed(&mut self, tag: u32) -> io::Result<Vec<i32>> {
        check(tag == 9 && self.word()? == 5, "expected an array of int32")?;
        let n = self.long()?;
        check(n <= 1 << 24, "integer count limit exceeded")?;
        (0..n).map(|_| Ok(self.word()? as i32)).collect()
    }
    /// A short array of a type that `i64` holds, or None without reading anything.
    fn integers(&mut self, tag: u32, n: u64, limit: u64) -> io::Result<Option<Vec<i64>>> {
        if n > limit || !matches!(tag, 0..=5 | 7 | 10 | 11) {
            return Ok(None);
        }
        let one = |r: &mut Self| {
            Ok(match tag {
                0 | 1 | 7 => {
                    let mut b = [0; 1];
                    r.input.read_exact(&mut b)?;
                    if tag == 1 { i64::from(b[0] as i8) } else { i64::from(b[0]) }
                }
                2 | 3 => {
                    let mut b = [0; 2];
                    r.input.read_exact(&mut b)?;
                    if tag == 3 { i64::from(i16::from_le_bytes(b)) } else { i64::from(u16::from_le_bytes(b)) }
                }
                4 => i64::from(r.word()?),
                5 => i64::from(r.word()? as i32),
                11 => r.long()? as i64,
                _ => i64::try_from(r.long()?).map_err(|_| invalid("integer out of range"))?,
            })
        };
        (0..n).map(|_| one(self)).collect::<io::Result<_>>().map(Some)
    }
    fn skip(&mut self, n: u64) -> io::Result<()> {
        // Token and merge arrays contain many short strings. Consume them
        // from the buffer without querying the file position for each one.
        if n <= 128 {
            return self.input.read_exact(&mut [0; 128][..n as usize]);
        }
        let pos = self.input.stream_position()?;
        check(pos <= self.end && n <= self.end - pos, "truncated metadata")?;
        self.input
            .seek_relative(n.try_into().map_err(|_| invalid("metadata too large"))?)
    }
    fn values(&mut self, tag: u32, n: u64, depth: u8) -> io::Result<()> {
        check(depth <= 16, "metadata nesting limit")?;
        let size = match tag {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 | 9 => {
                self.work = self
                    .work
                    .checked_sub(n)
                    .ok_or_else(|| invalid("metadata item limit"))?;
                for _ in 0..n {
                    if tag == 8 {
                        let bytes = self.long()?;
                        self.skip(bytes)?
                    } else {
                        let item = self.word()?;
                        let count = self.long()?;
                        self.values(item, count, depth + 1)?
                    }
                }
                return Ok(());
            }
            _ => return Err(invalid("unknown metadata type")),
        };
        self.skip(
            n.checked_mul(size)
                .ok_or_else(|| invalid("array overflow"))?,
        )
    }
}

#[derive(Debug)]
pub struct Tensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub kind: u32,
    pub offset: u64,
    pub bytes: u64,
}
#[derive(Debug)]
pub struct Model {
    pub architecture: Option<String>,
    pub tensors: Vec<Tensor>,
    pub rotations: Rotations,
}

/// Which tensors are stored in a rotated basis: their names, and the rotation of each width.
#[derive(Debug, Default)]
pub struct Rotations {
    names: HashSet<String>,
    widths: HashMap<u64, Rotation>,
}

/// The `prism.hadamard` keys of Gyro files, version 1 (section 8 of the format's specification).
#[derive(Default)]
struct Hadamard {
    version: u32,
    block: usize,
    mode: String,
    widths: Vec<i32>,
    signs: Vec<i32>,
    names: HashSet<String>,
}
impl Hadamard {
    fn read<R: Read + Seek>(&mut self, key: &str, tag: u32, r: &mut Reader<R>) -> io::Result<()> {
        match (key, tag) {
            ("version", 4) => self.version = r.word()?,
            ("block_size", 4) => self.block = r.word()? as usize,
            ("transform", 8) => check(
                r.string(64)? == "normalized-sylvester-walsh-hadamard",
                "unknown transform of rotated tensors",
            )?,
            ("axis", 8) => check(
                r.string(64)? == "input-last-dimension",
                "unknown axis of rotated tensors",
            )?,
            ("sign_mode", 8) => self.mode = r.string(64)?,
            ("sign_widths", 9) => self.widths = r.signed(tag)?,
            ("sign_values", 9) => self.signs = r.signed(tag)?,
            ("weight_names", 9) => {
                self.names = r.strings(tag, 1_000_000, 64 << 20)?.into_iter().collect()
            }
            _ => return Err(invalid(format!("unsupported key prism.hadamard.{key}"))),
        }
        Ok(())
    }

    /// The rotation of every width that a listed tensor has.
    fn rotations(self, tensors: &[Tensor]) -> io::Result<Rotations> {
        check(
            self.version == 1 && !self.names.is_empty(),
            "unsupported version or no names of rotated tensors",
        )?;
        let mut all = HashMap::new();
        let mut signs = &self.signs[..];
        for &width in &self.widths {
            let part = usize::try_from(width)
                .ok()
                .and_then(|n| signs.split_at_checked(n));
            let (own, rest) = part.ok_or_else(|| invalid("too few signs of rotated tensors"))?;
            let old = all.insert(width as u64, Rotation::new(self.block, own)?);
            check(old.is_none(), "a width of rotated tensors is repeated")?;
            signs = rest;
        }
        check(signs.is_empty(), "too many signs of rotated tensors")?;
        let identity = self.mode == "identity" && self.widths.is_empty();
        check(
            identity || self.mode == "explicit",
            "unknown signs of rotated tensors",
        )?;
        for t in tensors.iter().filter(|t| self.names.contains(&t.name)) {
            if identity && !all.contains_key(&t.dims[0]) {
                all.insert(
                    t.dims[0],
                    Rotation::new(self.block, &vec![1; t.dims[0] as usize])?,
                );
            }
            check(
                all.contains_key(&t.dims[0]),
                "a rotated tensor has no signs",
            )?;
        }
        Ok(Rotations {
            names: self.names,
            widths: all,
        })
    }
}

pub fn read<R: Read + Seek>(input: R) -> io::Result<Model> {
    read_directory(input, None)
}
#[derive(Default)]
pub struct Metadata {
    pub integers: std::collections::HashMap<String, u32>,
    pub floats: std::collections::HashMap<String, f32>,
    /// Short arrays of integers or booleans.
    pub arrays: std::collections::HashMap<String, Vec<i64>>,
    /// Short arrays of floats.
    pub reals: std::collections::HashMap<String, Vec<f32>>,
    pub tokens: Vec<String>,
    pub merges: Vec<String>,
    /// The name of the rule by which text is split before the merges.
    pub split: String,
    /// Whether a piece that is a token is taken as it is, even when no merges lead to it.
    pub whole: bool,
    /// Texts and lists of texts. Only model folders have them here.
    pub names: std::collections::HashMap<String, Vec<String>>,
}
pub fn read_with_metadata(input: impl Read + Seek) -> io::Result<(Model, Metadata)> {
    let mut info = Metadata::default();
    let model = read_directory(input, Some(&mut info))?;
    Ok((model, info))
}
fn read_directory<R: Read + Seek>(
    mut input: R,
    mut info: Option<&mut Metadata>,
) -> io::Result<Model> {
    let end = input.seek(SeekFrom::End(0))?;
    input.rewind()?;
    let mut r = Reader {
        input,
        end,
        work: 8_000_000,
    };
    check(
        r.word()? == u32::from_le_bytes(*b"GGUF") && r.word()? == 3,
        "expected little-endian GGUF v3",
    )?;
    let count = r.long()?;
    let metadata = r.long()?;
    check(
        count <= 1_000_000 && metadata <= 100_000,
        "directory limit exceeded",
    )?;
    let mut alignment = 32u64;
    let mut architecture = None;
    let mut hadamard = None;
    let mut state_bits = None;
    let mut keys = HashSet::new();
    let mut key_budget = 16_777_216;
    for _ in 0..metadata {
        let key = r.string(65535.min(key_budget))?;
        key_budget -= key.len() as u64;
        let tag = r.word()?;
        match key.as_str() {
            "general.alignment" => {
                check(tag == 4, "alignment must be uint32")?;
                alignment = r.word()? as u64;
                check(
                    alignment != 0 && alignment.is_multiple_of(8),
                    "invalid alignment",
                )?
            }
            "general.architecture" => {
                check(tag == 8, "architecture must be string")?;
                architecture = Some(r.string(65535)?)
            }
            "tokenizer.ggml.tokens" | "tokenizer.ggml.merges" if info.is_some() => {
                let tokens = r.strings(tag, 2_000_000, 128 << 20)?;
                if let Some(m) = info.as_deref_mut() {
                    if key.ends_with(".merges") {
                        m.merges = tokens;
                    } else {
                        m.tokens = tokens;
                    }
                }
            }
            "tokenizer.ggml.pre" if tag == 8 => {
                let name = r.string(256)?;
                if let Some(m) = info.as_deref_mut() {
                    m.split = name;
                }
            }
            "agention.trellis.state_bits" => {
                check(tag == 4, "trellis state bits must be uint32")?;
                state_bits = Some(r.word()?)
            }
            k if k.starts_with("prism.hadamard.") => {
                let k = &k["prism.hadamard.".len()..];
                hadamard
                    .get_or_insert_with(Hadamard::default)
                    .read(k, tag, &mut r)?
            }
            _ => match (tag, info.as_deref_mut()) {
                (4, Some(m)) => {
                    m.integers.insert(key.clone(), r.word()?);
                }
                (6, Some(m)) => {
                    m.floats.insert(key.clone(), f32::from_bits(r.word()?));
                }
                (9, Some(m)) => {
                    let (item, n) = (r.word()?, r.long()?);
                    if item == 6 && n <= 64 {
                        let v = (0..n).map(|_| r.word().map(f32::from_bits)).collect::<io::Result<_>>()?;
                        m.reals.insert(key.clone(), v);
                    } else {
                        match r.integers(item, n, if key == "hy_v4_flash.engram.token_map" { 131072 } else { 4096 })? {
                            Some(v) => drop(m.arrays.insert(key.clone(), v)),
                            None => r.values(item, n, 1)?,
                        }
                    }
                }
                _ => r.values(tag, 1, 0)?,
            },
        }
        check(
            !key.is_empty() && keys.insert(key),
            "empty or duplicate metadata key",
        )?;
    }
    let mut names = HashSet::new();
    let mut tensors = Vec::new();
    for _ in 0..count {
        let name = r.string(64)?;
        check(
            !name.is_empty() && names.insert(name.clone()),
            "empty or duplicate tensor name",
        )?;
        let rank = r.word()?;
        check((1..=4).contains(&rank), "unsupported rank")?;
        let dims = (0..rank)
            .map(|_| r.long())
            .collect::<io::Result<Vec<_>>>()?;
        let kind = r.word()?;
        let offset = r.long()?;
        check(offset.is_multiple_of(alignment), "misaligned tensor")?;
        let bytes = bytes(kind, &dims)?;
        tensors.push(Tensor {
            name,
            dims,
            kind,
            offset,
            bytes,
        });
    }
    let start = r
        .input
        .stream_position()?
        .checked_next_multiple_of(alignment)
        .ok_or_else(|| invalid("alignment overflow"))?;
    tensors.sort_unstable_by_key(|t| t.offset);
    let mut previous = start;
    for t in &mut tensors {
        t.offset = t
            .offset
            .checked_add(start)
            .ok_or_else(|| invalid("offset overflow"))?;
        check(
            t.offset >= previous && t.offset <= end && t.bytes <= end - t.offset,
            "overlapping or truncated tensor",
        )?;
        previous = t.offset + t.bytes;
    }
    check(
        state_bits == Some(15) || !tensors.iter().any(|t| Kind::from_gguf(t.kind).is_some()),
        "trellis tensors need agention.trellis.state_bits = 15",
    )?;
    let rotations = hadamard.map(|h| h.rotations(&tensors)).transpose()?;
    Ok(Model {
        architecture,
        tensors,
        rotations: rotations.unwrap_or_default(),
    })
}

impl Model {
    /// The rotation that a tensor is stored in. A product with its weights as they are needs an input that went through
    /// [`Rotation::rotate`].
    pub fn rotation(&self, t: &Tensor) -> Option<&Rotation> {
        self.rotations
            .names
            .contains(&t.name)
            .then(|| self.rotations.widths.get(&t.dims[0]))
            .flatten()
    }

    /// Rows of a trellis tensor in the plain basis. Expert `e` of a tensor has the rows `e * dims[1]..(e + 1) * dims[1]`.
    pub fn trellis_rows(
        &self,
        input: &mut (impl Read + Seek),
        t: &Tensor,
        rows: Range<u64>,
    ) -> io::Result<Vec<f32>> {
        let kind = Kind::from_gguf(t.kind).ok_or_else(|| invalid("not a trellis tensor"))?;
        let row = bytes(t.kind, &t.dims[..1])?;
        check(
            rows.start <= rows.end && rows.end <= t.bytes / row,
            "rows outside their tensor",
        )?;
        let size = |n: u64| usize::try_from(n).map_err(|_| invalid("tensor too large"));
        let count = rows.end - rows.start;
        let mut packed = vec![0; size(count * row)?];
        input.seek(SeekFrom::Start(t.offset + rows.start * row))?;
        input.read_exact(&mut packed)?;
        let mut out = vec![0.0; size(count * t.dims[0])?];
        kind.decode(&packed, &mut out)?;
        if let Some(r) = self.rotation(t) {
            r.undo(&mut out)?;
        }
        Ok(out)
    }

    /// Greedy largest-first selection. Result indices follow file order for streaming.
    pub fn resident(&self, mut budget: u64) -> Vec<usize> {
        let mut ids: Vec<_> = (0..self.tensors.len()).collect();
        ids.sort_by_key(|&i| std::cmp::Reverse(self.tensors[i].bytes));
        ids.retain(|&i| {
            let size = self.tensors[i].bytes;
            if size > budget {
                return false;
            }
            budget -= size;
            true
        });
        ids.sort_unstable();
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    #[test]
    fn skipped_strings_preserve_position_and_check_eof() {
        for n in [0u64, 1, 128, 129] {
            let mut bytes = n.to_le_bytes().to_vec();
            bytes.resize(8 + n as usize, 42);
            let mut r = Reader {
                end: bytes.len() as u64,
                input: Cursor::new(bytes),
                work: 1,
            };
            r.values(8, 1, 0).unwrap();
            assert_eq!(r.input.position(), r.end);
            assert!(r.skip(1).is_err());
            assert!(r.skip(129).is_err());
        }
    }
    fn sample() -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        for n in [1u64, 1, 17] {
            b.extend(n.to_le_bytes());
        }
        b.extend(b"general.alignment");
        b.extend(4u32.to_le_bytes());
        b.extend(64u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.push(b'w');
        b.extend(1u32.to_le_bytes());
        b.extend(32u64.to_le_bytes());
        b.extend(2u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.resize(128 + 18, 0);
        b
    }
    #[test]
    fn packed_tensor_fits_exactly() {
        let model = read(Cursor::new(sample())).unwrap();
        assert_eq!(model.tensors[0].offset, 128);
        assert!(model.resident(17).is_empty());
        assert_eq!(model.resident(18), [0]);
    }
    #[test]
    fn rejects_partial_files() {
        let b = sample();
        for i in 0..b.len() {
            assert!(read(Cursor::new(&b[..i])).is_err());
        }
    }
    #[test]
    fn invalid_shapes() {
        assert!(bytes(2, &[31]).is_err());
        assert!(bytes(0, &[u64::MAX, 2]).is_err());
    }

    fn text(s: &str) -> Vec<u8> {
        [&(s.len() as u64).to_le_bytes(), s.as_bytes()].concat()
    }
    fn key(name: &str, tag: u32, value: &[u8]) -> Vec<u8> {
        [&text(name)[..], &tag.to_le_bytes(), value].concat()
    }
    fn array(name: &str, item: u32, items: &[Vec<u8>]) -> Vec<u8> {
        let head = [&item.to_le_bytes()[..], &(items.len() as u64).to_le_bytes()].concat();
        key(name, 9, &[head, items.concat()].concat())
    }
    fn signs() -> Vec<i32> {
        (0..128)
            .map(|i| if i * i % 11 < 5 { 1 } else { -1 })
            .collect()
    }
    fn gyro_keys() -> Vec<Vec<u8>> {
        let ints = |v: &[i32]| {
            v.iter()
                .map(|x| x.to_le_bytes().to_vec())
                .collect::<Vec<_>>()
        };
        let h = |k: &str| format!("prism.hadamard.{k}");
        vec![
            key("agention.trellis.state_bits", 4, &15u32.to_le_bytes()),
            array(&h("sign_values"), 5, &ints(&signs())),
            key(&h("version"), 4, &1u32.to_le_bytes()),
            key(&h("block_size"), 4, &64u32.to_le_bytes()),
            key(
                &h("transform"),
                8,
                &text("normalized-sylvester-walsh-hadamard"),
            ),
            key(&h("axis"), 8, &text("input-last-dimension")),
            key(&h("sign_mode"), 8, &text("explicit")),
            array(&h("sign_widths"), 5, &ints(&[128])),
            array(
                &h("weight_names"),
                8,
                &[text("turned"), text("in another file")],
            ),
        ]
    }
    /// Two TQK4 tensors of two experts with three rows each, with the same bytes. One of them is rotated.
    fn gyro(keys: &[Vec<u8>]) -> (Vec<u8>, Vec<u8>) {
        let mut b = [&b"GGUF"[..], &3u32.to_le_bytes()].concat();
        b.extend(2u64.to_le_bytes());
        b.extend((keys.len() as u64).to_le_bytes());
        b.extend(keys.concat());
        for (name, at) in [("turned", 0u64), ("plain", 128)] {
            b.extend(text(name));
            b.extend(3u32.to_le_bytes());
            [128u64, 3, 2]
                .iter()
                .for_each(|d| b.extend(d.to_le_bytes()));
            b.extend(151u32.to_le_bytes());
            b.extend(at.to_le_bytes());
        }
        b.resize(b.len().next_multiple_of(32), 0);
        let packed: Vec<u8> = (0..6 * 18u32)
            .map(|i| {
                if i % 18 == 1 {
                    0x3c
                } else {
                    (i * 73 + 5) as u8
                }
            })
            .collect();
        b.extend(&packed);
        b.extend([0; 20]);
        b.extend(&packed);
        (b, packed)
    }

    #[test]
    fn trellis_tensors_come_back_in_the_plain_basis() {
        let (file, packed) = gyro(&gyro_keys());
        let model = read(Cursor::new(&file)).unwrap();
        let (turned, plain) = (&model.tensors[0], &model.tensors[1]);
        assert_eq!((turned.bytes, plain.bytes), (108, 108));
        assert!(model.rotation(turned).is_some() && model.rotation(plain).is_none());
        let mut stored = vec![0.0; 6 * 128];
        Kind::from_gguf(151)
            .unwrap()
            .decode(&packed, &mut stored)
            .unwrap();
        let mut input = Cursor::new(&file);
        assert_eq!(model.trellis_rows(&mut input, plain, 0..6).unwrap(), stored);
        let all = model.trellis_rows(&mut input, turned, 0..6).unwrap();
        assert_eq!(
            model.trellis_rows(&mut input, turned, 3..6).unwrap(),
            all[3 * 128..]
        );
        // The definition: T w = H (s * w), in runs of 64.
        let s = signs();
        let (w, _) = all.as_chunks::<64>();
        for (k, (w, stored)) in w.iter().zip(stored.as_chunks::<64>().0).enumerate() {
            let s = &s[k % 2 * 64..];
            for (r, stored) in stored.iter().enumerate() {
                let turn = |c: usize| 1.0 - 2.0 * ((r & c).count_ones() % 2) as f32;
                let sum: f32 = (0..64).map(|c| turn(c) * s[c] as f32 * w[c]).sum();
                assert!((sum / 8.0 - stored).abs() < 1e-4);
            }
        }
        assert!(model.trellis_rows(&mut input, plain, 5..7).is_err());
    }

    #[test]
    fn gyro_files_that_would_be_misread_are_refused() {
        let good = gyro_keys();
        let int = |k: &str, v: u32| key(k, 4, &v.to_le_bytes());
        let ints = |k: &str, v: &[i32]| {
            let v: Vec<_> = v.iter().map(|x| x.to_le_bytes().to_vec()).collect();
            array(&format!("prism.hadamard.{k}"), 5, &v)
        };
        let h = |k: &str, v: &str| key(&format!("prism.hadamard.{k}"), 8, &text(v));
        for (i, bad) in [
            (0, int("agention.trellis.state_bits", 16)),
            (0, int("something.else", 15)),
            (1, ints("sign_values", &[1; 127])),
            (1, ints("sign_values", &[1; 129])),
            (1, ints("sign_values", &[2; 128])),
            (2, int("prism.hadamard.version", 2)),
            (3, int("prism.hadamard.block_size", 48)),
            (4, h("transform", "dct")),
            (5, h("axis", "output")),
            (6, h("sign_mode", "identity")),
            (7, ints("sign_widths", &[64, 64])),
            (7, ints("sign_widths", &[-1])),
            (8, h("tied_output", "yes")),
        ] {
            let mut keys = good.clone();
            keys[i] = bad;
            assert!(read(Cursor::new(gyro(&keys).0)).is_err(), "key {i}");
        }
        // Without signs, every listed width has the bare transform.
        let mut keys = good;
        keys[6] = h("sign_mode", "identity");
        keys.remove(7);
        keys.remove(1);
        let model = read(Cursor::new(gyro(&keys).0)).unwrap();
        assert!(model.rotation(&model.tensors[0]).is_some());
    }
}
