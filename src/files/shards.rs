//! A model of GGUF files or a Hugging Face folder, and its tensors by name. Shapes are those of GGUF, with the values that
//! are next to each other first.
use crate::{
    engine::compute::{Raw, bad},
    experts::host::{Matrix, read_all},
    folder::{self, Odd},
    gguf::{self, Metadata, Tensor},
    quant::modules::{self, Part, Plain, Source},
    rows::RowTable,
};
use std::{
    collections::HashMap,
    fs::File,
    io::{self, BufReader, Result},
    path::{Path, PathBuf},
};

pub struct Shards {
    pub architecture: String,
    /// Of the first file, which has all that describes the model.
    pub metadata: Metadata,
    pub paths: Vec<PathBuf>,
    files: Vec<File>,
    at: HashMap<String, (usize, Tensor)>,
    /// Tensors that are no weights on their own, such as the codes of a matrix that is spread over several.
    odd: HashMap<String, Odd>,
}

/// What kind of model a GGUF file or a folder holds.
pub fn architecture(path: impl AsRef<Path>) -> Result<Option<String>> {
    let path = path.as_ref();
    if path.is_dir() {
        return Ok(Some(folder::config(path)?.0));
    }
    Ok(gguf::read(BufReader::new(File::open(path)?))?.architecture)
}

/// The files of a split model from the name of any of them: `name-00001-of-00003.gguf`.
fn parts(path: &Path) -> Result<Vec<PathBuf>> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let split = name.strip_suffix(".gguf").and_then(|n| {
        let (rest, count) = n.rsplit_once("-of-")?;
        let (stem, one) = rest.rsplit_once('-')?;
        let number = |s: &str| (s.len() == 5).then(|| s.parse::<usize>().ok()).flatten();
        number(one)?;
        Some((stem, number(count)?))
    });
    let Some((stem, count)) = split else {
        return Ok(vec![path.into()]);
    };
    if count == 0 || count > 1000 {
        return Err(bad("invalid number of model files"));
    }
    Ok((1..=count).map(|i| path.with_file_name(format!("{stem}-{i:05}-of-{count:05}.gguf"))).collect())
}

impl Shards {
    /// A folder with weights that has no vocabulary of its own.
    pub fn bare(dir: &Path) -> Result<Self> {
        let ((architecture, metadata), w) = (folder::config(dir)?, folder::weights(dir)?);
        Ok(Self { architecture, metadata, paths: w.paths, files: w.files, at: w.at, odd: w.odd })
    }
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if path.is_dir() {
            let ((architecture, mut metadata), w) = (folder::config(path)?, folder::weights(path)?);
            folder::vocabulary(path, &mut metadata)?;
            return Ok(Self { architecture, metadata, paths: w.paths, files: w.files, at: w.at, odd: w.odd });
        }
        let paths = parts(path)?;
        let (mut files, mut at, mut first) = (vec![], HashMap::new(), None);
        for (i, p) in paths.iter().enumerate() {
            let file = File::open(p).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", p.display())))?;
            let (model, info) = gguf::read_with_metadata(BufReader::new(&file))?;
            // The product with a rotated matrix needs a rotated input, which no model computes.
            if let Some(t) = model.tensors.iter().find(|t| model.rotation(t).is_some()) {
                return Err(bad(format!("rotated tensors such as {} are not supported", t.name)));
            }
            for t in model.tensors {
                if let Some((_, t)) = at.insert(t.name.clone(), (i, t)) {
                    return Err(bad(format!("{} is in two model files", t.name)));
                }
            }
            first.get_or_insert((model.architecture, info));
            files.push(file);
        }
        let (architecture, metadata) = first.ok_or_else(|| bad("no model file"))?;
        let architecture = architecture.ok_or_else(|| bad("model file names no architecture"))?;
        Ok(Self { architecture, metadata, paths, files, at, odd: HashMap::new() })
    }
    /// Attaches an auxiliary GGUF shard (e.g. a companion Engram table file) to this model.
    pub fn attach(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        let (model, _) = gguf::read_with_metadata(BufReader::new(&file))?;
        if let Some(t) = model.tensors.iter().find(|t| model.rotation(t).is_some()) {
            return Err(bad(format!("rotated tensors such as {} are not supported", t.name)));
        }
        let idx = self.files.len();
        for t in model.tensors {
            if let Some((_, t)) = self.at.insert(t.name.clone(), (idx, t)) {
                return Err(bad(format!("{} is in two model files", t.name)));
            }
        }
        self.paths.push(path.to_path_buf());
        self.files.push(file);
        Ok(())
    }
    /// A whole number of the metadata under the architecture's name.
    pub fn int(&self, key: &str) -> Result<usize> {
        let v = self.metadata.integers.get(&format!("{}.{key}", self.architecture));
        v.map(|&v| v as usize).ok_or_else(|| bad(format!("model file has no {key}")))
    }
    pub fn real(&self, key: &str) -> Result<f32> {
        let v = self.metadata.floats.get(&format!("{}.{key}", self.architecture));
        v.copied().filter(|v| v.is_finite()).ok_or_else(|| bad(format!("model file has no {key}")))
    }
    pub fn list(&self, key: &str) -> Result<&[i64]> {
        let v = self.metadata.arrays.get(&format!("{}.{key}", self.architecture));
        v.map(Vec::as_slice).ok_or_else(|| bad(format!("model file has no {key}")))
    }

    pub fn names(&self, key: &str) -> Result<&[String]> {
        let v = self.metadata.names.get(&format!("{}.{key}", self.architecture));
        v.map(Vec::as_slice).ok_or_else(|| bad(format!("model file has no {key}")))
    }

    /// The first block that holds a draft layer: the one with the matrix that joins a hidden row and the next token.
    pub fn draft_block(&self) -> Option<usize> {
        let parse = |name: &str| -> Option<usize> {
            let rest = name.strip_prefix("blk.")?;
            let (num, tail) = rest.split_once('.')?;
            let is_eh = tail == "nextn.eh_proj.weight"
                || tail == "mtp.eh_proj.weight"
                || tail.starts_with("nextn.eh_proj.")
                || tail.starts_with("mtp.eh_proj.");
            is_eh.then(|| num.parse().ok()).flatten()
        };
        self.at.keys().chain(self.odd.keys()).filter_map(|n| parse(n)).min()
    }
    /// The sub-prefix (`nextn` or `mtp`) used by the draft layer in `block`.
    pub fn draft_prefix(&self, block: usize) -> &'static str {
        if self.has(&format!("blk.{block}.nextn.eh_proj.weight")) {
            "nextn"
        } else if self.has(&format!("blk.{block}.mtp.eh_proj.weight")) {
            "mtp"
        } else {
            "nextn"
        }
    }
    /// Takes the draft layer of another file, a whole model or only that layer, as its own block `to`.
    pub fn graft(&mut self, path: impl AsRef<Path>, to: usize) -> Result<()> {
        let path = path.as_ref();
        let other = if path.is_dir() { Self::bare(path)? } else { Self::open(path)? };
        let (from, files) = (other.head_for(&self.architecture, path)?, self.files.len());
        let dst = format!("blk.{to}.");
        let src = format!("blk.{from}.");
        self.at.retain(|n, _| !n.starts_with(&dst));
        self.odd.retain(|n, _| !n.starts_with(&dst));
        for (name, (file, t)) in other.at {
            if let Some(what) = name.strip_prefix(&src) {
                let name = format!("{dst}{what}");
                self.at.insert(name.clone(), (files + file, Tensor { name, ..t }));
            }
        }
        for (name, mut odd) in other.odd {
            if let Some(what) = name.strip_prefix(&src) {
                odd.at.file += files;
                self.odd.insert(format!("{dst}{what}"), odd);
            }
        }
        self.paths.extend(other.paths);
        self.files.extend(other.files);
        Ok(())
    }
    /// `draft_block`, or why this file cannot help a model of this kind.
    pub fn head_for(&self, architecture: &str, path: &Path) -> Result<usize> {
        if self.architecture != architecture {
            return Err(bad(format!("{} is for {} models, and this one is {architecture}", path.display(), self.architecture)));
        }
        self.draft_block().ok_or_else(|| bad(format!("{} has no draft layer", path.display())))
    }

    pub fn has(&self, name: &str) -> bool {
        self.at.contains_key(name) || modules::find(self, name).is_some()
    }
    pub fn tensors(&self) -> impl Iterator<Item = &Tensor> {
        self.at.values().map(|(_, t)| t)
    }
    /// Bytes of all but the experts and the tables of tokens, which stay in RAM or are small. None without experts.
    /// Accounts for large F32/BF16 dense matrices (> 1 MiB) that loaders quantize to Q8_0 in VRAM.
    pub fn dense(&self) -> Option<u64> {
        let experts = |t: &&Tensor| t.name.contains("_exps.");
        self.tensors().any(|t| experts(&t)).then(|| {
            self.tensors().filter(|t| !experts(t) && !t.name.contains("token_embd")).map(|t| {
                if matches!(t.kind, 0 | 30) && t.bytes > 1 << 20 {
                    t.bytes / if t.kind == 0 { 64 } else { 32 } * 17
                } else {
                    t.bytes
                }
            }).sum()
        })
    }
    pub fn place_of(&self, name: &str) -> Result<(Matrix, &Tensor)> {
        if modules::find(self, name).is_some() {
            return Err(bad(format!("{name} is spread over several tensors, so it cannot be read in parts")));
        }
        let (file, t) = self.at.get(name).ok_or_else(|| {
            let odd = self.odd.get(name).map(|t| format!("{name} has the type {}, which cannot be read", t.dtype));
            bad(modules::unknown(self, name).or(odd).unwrap_or_else(|| format!("model file has no {name}")))
        })?;
        Ok((Matrix { file: *file, offset: t.offset, len: t.bytes as usize }, t))
    }
    /// Where a tensor of this shape is, and its type.
    pub fn place(&self, name: &str, dims: &[usize]) -> Result<(Matrix, u32)> {
        let (at, t) = self.place_of(name)?;
        // Some writers fill the shape up with ones.
        let n = t.dims.len().min(dims.len());
        let same = n == dims.len() && t.dims[..n].iter().map(|&d| d as usize).eq(dims.iter().copied());
        if !same || t.dims[n..].iter().any(|&d| d != 1) {
            return Err(bad(format!("{name} is {:?}, expected {dims:?}", t.dims)));
        }
        Ok((at, t.kind))
    }
    /// Where each matrix of a stack is, and their type. The last of `dims` is their number.
    pub fn stack(&self, name: &str, dims: [usize; 3]) -> Result<(Vec<Matrix>, u32)> {
        let (all, kind) = self.place(name, &dims)?;
        if dims[2] == 0 || !all.len.is_multiple_of(dims[2]) {
            return Err(bad(format!("cannot split {name}")));
        }
        let len = all.len / dims[2];
        Ok(((0..dims[2]).map(|i| Matrix { file: all.file, offset: all.offset + (i * len) as u64, len }).collect(), kind))
    }
    pub fn read(&self, m: Matrix) -> Result<Vec<u8>> {
        let mut data = vec![0; m.len];
        read_all(&self.files[m.file], &mut data, m.offset, m.len)?;
        Ok(data)
    }
    /// The tensor, however it is quantized, as a type that has kernels.
    pub fn raw(&self, name: &str, dims: &[usize]) -> Result<Raw> {
        if modules::find(self, name).is_some() {
            return modules::load(self, name, dims);
        }
        let (m, kind) = self.place(name, dims)?;
        Raw { kind, dims: dims.iter().map(|&d| d as u64).collect(), data: self.read(m)? }.native()
    }
    pub fn floats(&self, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
        self.raw(name, dims)?.floats()
    }
    /// A table whose rows are read when they are needed. It stays in the file if it is one tensor there.
    pub fn table(&self, name: &str, dims: [usize; 2]) -> Result<RowTable> {
        if modules::find(self, name).is_some() {
            return RowTable::held(modules::load(self, name, &dims)?);
        }
        let (at, kind) = self.place(name, &dims)?;
        RowTable::new(self.file(&at)?, at, kind, dims[0], dims[1] as u64)
    }
    /// The file that a tensor is in, for readers of their own.
    pub fn file(&self, m: &Matrix) -> Result<File> {
        self.files[m.file].try_clone()
    }
}

impl Source for Shards {
    fn shape(&self, name: &str) -> Option<(Plain, Vec<usize>)> {
        if let Some(t) = self.odd.get(name) {
            return Some((t.plain?, t.shape.clone()));
        }
        let (_, t) = self.at.get(name)?;
        let plain = [Plain::F64, Plain::F32, Plain::F16, Plain::Bf16, Plain::E4M3].into_iter().find(|p| p.kind() == Some(t.kind))?;
        Some((plain, t.dims.iter().rev().map(|&d| d as usize).collect()))
    }
    fn part(&self, name: &str) -> Result<Part> {
        let (plain, shape) = self.shape(name).ok_or_else(|| bad(format!("model file has no {name}")))?;
        let at = self.odd.get(name).map(|t| t.at);
        let at = at.unwrap_or_else(|| {
            let (file, t) = &self.at[name];
            Matrix { file: *file, offset: t.offset, len: t.bytes as usize }
        });
        Ok(Part { plain, shape, data: self.read(at)? })
    }
    /// From the part of `config.json` about quantization, at any depth, unless there are several values.
    fn setting(&self, key: &str) -> Option<String> {
        let (from, to) = (format!("{}.quantization", self.architecture), format!(".{key}"));
        let ours = |k: &str| k.starts_with(&from) && k.ends_with(&to);
        let names = self.metadata.names.iter().filter(|(k, _)| ours(k)).flat_map(|(_, v)| v.iter().cloned());
        let numbers = self.metadata.integers.iter().filter(|(k, _)| ours(k)).map(|(_, v)| v.to_string());
        let mut all: Vec<_> = names.chain(numbers).collect();
        all.sort_unstable();
        all.dedup();
        if all.len() == 1 { all.pop() } else { None }
    }
}

/// Writes a GGUF file of these tensors, for tests.
#[cfg(test)]
pub(crate) fn write(path: &Path, architecture: &str, integers: &[(&str, u32)], floats: &[(&str, f32)], lists: &[(&str, &[i64])], tensors: &[(String, Raw)]) {
    let mut b = b"GGUF".to_vec();
    let text = |b: &mut Vec<u8>, s: &str| {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    };
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((1 + integers.len() as u64 + floats.len() as u64 + lists.len() as u64).to_le_bytes());
    text(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    text(&mut b, architecture);
    for (k, v) in integers {
        text(&mut b, &format!("{architecture}.{k}"));
        b.extend(4u32.to_le_bytes());
        b.extend(v.to_le_bytes());
    }
    for (k, v) in floats {
        text(&mut b, &format!("{architecture}.{k}"));
        b.extend(6u32.to_le_bytes());
        b.extend(v.to_le_bytes());
    }
    for (k, v) in lists {
        text(&mut b, &format!("{architecture}.{k}"));
        b.extend(9u32.to_le_bytes());
        b.extend(11u32.to_le_bytes());
        b.extend((v.len() as u64).to_le_bytes());
        v.iter().for_each(|v| b.extend(v.to_le_bytes()));
    }
    let mut at = 0u64;
    for (name, t) in tensors {
        text(&mut b, name);
        b.extend((t.dims.len() as u32).to_le_bytes());
        t.dims.iter().for_each(|d| b.extend(d.to_le_bytes()));
        b.extend(t.kind.to_le_bytes());
        b.extend(at.to_le_bytes());
        at = (at + t.data.len() as u64).next_multiple_of(32);
    }
    for (_, t) in tensors {
        b.resize(b.len().next_multiple_of(32), 0);
        b.extend(&t.data);
    }
    std::fs::write(path, b).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_split_model_is_one_model() {
        let dir = std::env::temp_dir().join(format!("passivator-shards-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let of = |v: f32| Raw::of_floats(&[v; 6], vec![3, 2]);
        let name = |i: u32| dir.join(format!("m-{i:05}-of-00002.gguf"));
        write(&name(1), "x", &[("n", 7)], &[("e", 0.5)], &[("l", &[1, -2, 1 << 40])], &[("a".into(), of(1.0)), ("b".into(), of(2.0))]);
        write(&name(2), "x", &[], &[], &[], &[("c".into(), of(3.0))]);
        let s = Shards::open(name(2)).unwrap();
        assert_eq!((s.int("n").unwrap(), s.real("e").unwrap()), (7, 0.5));
        assert_eq!(s.list("l").unwrap(), [1, -2, 1 << 40]);
        assert_eq!(s.floats("c", &[3, 2]).unwrap(), [3.0; 6]);
        assert_eq!(s.floats("b", &[3, 2]).unwrap(), [2.0; 6]);
        assert!(s.floats("b", &[2, 3]).is_err() && !s.has("d") && s.int("m").is_err());
        drop(s); // Windows keeps open files.
        std::fs::remove_file(name(2)).unwrap();
        assert!(Shards::open(name(1)).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn dense_bytes_are_those_beside_experts() {
        let path = std::env::temp_dir().join(format!("passivator-dense-{}.gguf", std::process::id()));
        let of = |name: &str| (name.to_string(), Raw::of_floats(&[1.0; 6], vec![3, 2]));
        for (names, dense) in [
            (&["token_embd.weight", "output.weight"][..], None),
            (&["token_embd.weight", "output.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_up.weight"], Some(48)),
        ] {
            write(&path, "x", &[], &[], &[], &names.iter().map(|n| of(n)).collect::<Vec<_>>());
            assert_eq!(Shards::open(&path).unwrap().dense(), dense);
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn rotated_tensors_are_refused() {
        let text = |b: &mut Vec<u8>, s: &str| {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
        };
        let path = std::env::temp_dir().join(format!("passivator-rotated-{}.gguf", std::process::id()));
        for (named, fine) in [("a", false), ("in another file", true)] {
            write(&path, "x", &[], &[], &[], &[("a".into(), Raw::of_floats(&[1.0; 8], vec![4, 2]))]);
            let mut b = std::fs::read(&path).unwrap();
            // The keys of a rotation go in front of the others.
            let mut keys = vec![];
            for (key, value) in [("version", 1u32), ("block_size", 4)] {
                text(&mut keys, &format!("prism.hadamard.{key}"));
                keys.extend(4u32.to_le_bytes());
                keys.extend(value.to_le_bytes());
            }
            text(&mut keys, "prism.hadamard.sign_mode");
            keys.extend(8u32.to_le_bytes());
            text(&mut keys, "identity");
            text(&mut keys, "prism.hadamard.weight_names");
            keys.extend(9u32.to_le_bytes());
            keys.extend(8u32.to_le_bytes());
            keys.extend(1u64.to_le_bytes());
            text(&mut keys, named);
            // Keeps the data aligned.
            text(&mut keys, "pad");
            keys.extend(8u32.to_le_bytes());
            let pad = (keys.len() + 8).next_multiple_of(32) - keys.len() - 8;
            text(&mut keys, &" ".repeat(pad));
            b[16..24].copy_from_slice(&6u64.to_le_bytes());
            b.splice(24..24, keys);
            std::fs::write(&path, b).unwrap();
            match Shards::open(&path) {
                Ok(s) => assert!(fine && s.floats("a", &[4, 2]).unwrap() == [1.0; 8]),
                Err(e) => assert!(!fine && e.to_string().contains("rotated tensors such as a "), "{e}"),
            }
        }
        std::fs::remove_file(path).unwrap();
    }
}
