//! A model as Hugging Face keeps it: a folder with `config.json`, weights in safetensors files, and `tokenizer.json`.
//! What it says comes out as if it were the metadata of a GGUF file.
use crate::{
    experts::host::Matrix,
    quant::modules::Plain,
    gguf::{Metadata, Tensor},
    json_pull::Json,
    safetensors::{Shard, weight_map},
};
use std::{
    collections::{BTreeSet, HashMap},
    fs::{self, File},
    io::{self, Result},
    path::{Path, PathBuf},
};

fn bad(why: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why.into())
}
fn read(dir: &Path, name: &str) -> Result<Vec<u8>> {
    let path = dir.join(name);
    fs::read(&path).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))
}

pub(crate) struct Odd {
    /// None when the type is unknown.
    pub plain: Option<Plain>,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub at: Matrix,
}
pub(crate) struct Weights {
    pub paths: Vec<PathBuf>,
    pub files: Vec<File>,
    pub at: HashMap<String, (usize, Tensor)>,
    /// Tensors that are no weights on their own, such as codes.
    pub odd: HashMap<String, Odd>,
}

/// The files that hold the weights, and what is where.
pub(crate) fn weights(dir: &Path) -> Result<Weights> {
    let index = "model.safetensors.index.json";
    let map = if dir.join(index).exists() { weight_map(&read(dir, index)?)? } else { HashMap::new() };
    let mut names: BTreeSet<&str> = map.values().map(String::as_str).collect();
    if map.is_empty() {
        names.insert("model.safetensors");
    }
    let mut w = Weights { paths: vec![], files: vec![], at: HashMap::new(), odd: HashMap::new() };
    for name in names {
        let path = dir.join(name);
        let of = |e: io::Error| io::Error::new(e.kind(), format!("{}: {e}", path.display()));
        let file = File::open(&path).map_err(of)?;
        let (end, shard) = (file.metadata()?.len(), Shard::open(&file).map_err(of)?);
        for (name, e) in shard.entries {
            // Shapes in GGUF begin with the values next to each other.
            let plain = Plain::from_name(&e.dtype);
            let bytes = plain.map(|p| e.shape.iter().try_fold(p.size() as u64, |n, &d| n.checked_mul(d)));
            if bytes.is_some_and(|n| n != Some(e.bytes)) || e.offset.checked_add(e.bytes).is_none_or(|n| n > end) {
                return Err(bad(format!("{}: {name} is not all there", path.display())));
            }
            let Some(kind) = plain.and_then(Plain::kind) else {
                let at = Matrix { file: w.files.len(), offset: e.offset, len: e.bytes as usize };
                let odd = Odd { plain, dtype: e.dtype, shape: e.shape.iter().map(|&d| d as usize).collect(), at };
                if w.odd.insert(name, odd).is_some() {
                    return Err(bad(format!("{}: a tensor of another file", path.display())));
                }
                continue;
            };
            let dims = e.shape.iter().rev().copied().collect();
            let t = Tensor { name: name.clone(), dims, kind, offset: e.offset, bytes: e.bytes };
            if w.at.insert(name, (w.files.len(), t)).is_some() {
                return Err(bad(format!("{}: a tensor of another file", path.display())));
            }
        }
        w.files.push(file);
        w.paths.push(path);
    }
    match map.keys().find(|&n| !w.at.contains_key(n) && !w.odd.contains_key(n)) {
        Some(n) => Err(bad(format!("the files of the model have no {n}"))),
        None => Ok(w),
    }
}

/// The fields of an object, those of objects in it with both names and a dot between them.
fn fields(j: &mut Json, before: &str, depth: usize, m: &mut Metadata) -> Result<()> {
    j.object(|j, key| {
        let key = format!("{before}.{key}");
        match j.peek() {
            b'{' if depth < 8 => fields(j, &key, depth + 1, m)?,
            b'"' => {
                m.names.insert(key, vec![j.string()?]);
            }
            b'[' => {
                let (mut names, mut numbers) = (vec![], vec![]);
                j.array(|j| match j.peek() {
                    b'"' => j.string().map(|s| names.push(s)),
                    b'-' | b'0'..=b'9' => j.number().map(|n| numbers.extend(n.parse::<i64>().ok())),
                    _ => j.skip(),
                })?;
                m.names.insert(key.clone(), names);
                m.arrays.insert(key, numbers);
            }
            b't' | b'f' => {
                m.integers.insert(key, u32::from(j.literal()? == Some(true)));
            }
            b'-' | b'0'..=b'9' => {
                let n = j.number()?;
                if let Ok(n) = n.parse() {
                    m.integers.insert(key.clone(), n);
                }
                if let Ok(n) = n.parse() {
                    m.floats.insert(key, n);
                }
            }
            _ => j.skip()?,
        }
        Ok(())
    })
}
/// The model's type, and its settings under that name.
pub(crate) fn config(dir: &Path) -> Result<(String, Metadata)> {
    let data = read(dir, "config.json")?;
    let mut name = None;
    let mut j = Json::new(&data);
    j.object(|j, key| {
        if key == "model_type" {
            name = Some(j.string()?);
            return Ok(());
        }
        j.skip()
    })?;
    j.finish()?;
    let (name, mut m) = (name.ok_or_else(|| bad("config.json names no model_type"))?, Metadata::default());
    fields(&mut Json::new(&data), &name, 0, &mut m)?;
    Ok((name, m))
}

/// Every text of a value, with the name of its field.
fn texts(j: &mut Json, key: &str, depth: usize, out: &mut Vec<(String, String)>) -> Result<()> {
    match j.peek() {
        b'"' => out.push((key.into(), j.string()?)),
        b'{' if depth < 16 => j.object(|j, key| texts(j, &key, depth + 1, out))?,
        b'[' if depth < 16 => j.array(|j| texts(j, key, depth + 1, out))?,
        _ => j.skip()?,
    }
    Ok(())
}
/// Adds a byte-level BPE vocabulary to `m`.
pub(crate) fn vocabulary(dir: &Path, m: &mut Metadata) -> Result<()> {
    let data = read(dir, "tokenizer.json")?;
    let (mut splits, mut kind, mut changes) = (vec![], None, false);
    let put = |tokens: &mut Vec<String>, id: u64, text: String| {
        let id = usize::try_from(id).ok().filter(|&id| id < 1 << 21).ok_or_else(|| bad("token outside the vocabulary"))?;
        if tokens.len() <= id {
            tokens.resize(id + 1, String::new());
        }
        if !tokens[id].is_empty() && tokens[id] != text {
            return Err(bad(format!("two tokens have the ID {id}")));
        }
        tokens[id] = text;
        Ok(())
    };
    let mut j = Json::new(&data);
    j.object(|j, key| match key.as_str() {
        "added_tokens" => j.array(|j| {
            let (mut id, mut content) = (None, None);
            j.object(|j, key| {
                match key.as_str() {
                    "id" => id = Some(j.unsigned()?),
                    "content" => content = Some(j.string()?),
                    _ => j.skip()?,
                }
                Ok(())
            })?;
            let (id, content) = id.zip(content).ok_or_else(|| bad("an added token without ID or text"))?;
            put(&mut m.tokens, id, content)
        }),
        "normalizer" => {
            changes = j.peek() != b'n';
            j.skip()
        }
        "pre_tokenizer" => texts(j, "", 0, &mut splits),
        "model" => j.object(|j, key| {
            match key.as_str() {
                "type" => kind = Some(j.string()?),
                "ignore_merges" => m.whole = j.literal()? == Some(true),
                "vocab" => j.object(|j, text| {
                    let id = j.unsigned()?;
                    put(&mut m.tokens, id, text)
                })?,
                "merges" => j.array(|j| {
                    // "a b", or ["a", "b"]
                    let mut pair = vec![];
                    match j.peek() {
                        b'[' => j.array(|j| j.string().map(|s| pair.push(s)))?,
                        _ => pair.push(j.string()?),
                    }
                    m.merges.push(pair.join(" "));
                    Ok(())
                })?,
                _ => j.skip()?,
            }
            Ok(())
        }),
        _ => j.skip(),
    })?;
    j.finish()?;
    let has = |key: &str, text: &str| splits.iter().any(|(k, t)| k == key && t == text);
    if changes || !has("type", "ByteLevel") || kind.is_some_and(|k| k != "BPE") {
        return Err(bad("tokenizer.json is not for byte-level BPE"));
    }
    // The rules by which text is split, and what GGUF files call them.
    const THREES: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    let mut rules = splits.iter().filter(|s| s.0 == "Regex").map(|s| s.1.as_str());
    m.split = match (rules.next(), rules.next()) {
        (Some(rule), None) if rule == THREES => "llama-bpe",
        (Some(rule), None) if rule == THREES.replace("{1,3}", "") => "qwen2",
        _ => return Err(bad("tokenizer.json splits text by a rule that is not known here")),
    }
    .into();
    Ok(())
}

/// Writes one file of tensors, for tests.
#[cfg(test)]
pub(crate) fn tensors(path: &Path, tensors: &[(String, crate::engine::compute::Raw)]) {
    let (mut entries, mut data) = (vec![], vec![]);
    for (tensor, raw) in tensors {
        let kind = [(0, "F32"), (1, "F16"), (30, "BF16"), (24, "I8"), (26, "I32"), (43, "F8_E4M3")].iter().find(|k| k.0 == raw.kind).unwrap().1;
        let shape: Vec<_> = raw.dims.iter().rev().collect();
        entries.push(format!("\"{tensor}\":{{\"dtype\":\"{kind}\",\"shape\":{shape:?},\"data_offsets\":[{},{}]}}", data.len(), data.len() + raw.data.len()));
        data.extend(&raw.data);
    }
    let head = format!("{{{}}}", entries.join(","));
    let file = [&(head.len() as u64).to_le_bytes()[..], head.as_bytes(), &data].concat();
    fs::write(path, file).unwrap();
}
/// Writes a model of these tensors, for tests. Its vocabulary is the 256 bytes, a few longer pieces and `added`.
#[cfg(test)]
pub(crate) fn write(dir: &Path, config: &str, added: &[&str], parts: &[&[(String, crate::engine::compute::Raw)]]) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), config).unwrap();
    let quoted = |s: &str| format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""));
    let mut vocab: Vec<String> = crate::tokenizer::alphabet().iter().map(char::to_string).collect();
    vocab.extend(["12", "123", "ab", "abc"].map(String::from));
    let first = vocab.len();
    let vocab: Vec<_> = vocab.iter().enumerate().map(|(i, t)| format!("{}:{i}", quoted(t))).collect();
    let added: Vec<_> = added.iter().enumerate().map(|(i, t)| format!("{{\"id\":{},\"content\":{}}}", first + i, quoted(t))).collect();
    let rule = quoted(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+");
    let text = format!(
        "{{\"added_tokens\":[{}],\"normalizer\":null,\"pre_tokenizer\":{{\"type\":\"Sequence\",\"pretokenizers\":[{{\"type\":\"Split\",\"pattern\":{{\"Regex\":{rule}}}}},{{\"type\":\"ByteLevel\"}}]}},\"model\":{{\"type\":\"BPE\",\"ignore_merges\":true,\"vocab\":{{{}}},\"merges\":[[\"1\",\"2\"],\"a b\"]}}}}",
        added.join(","), vocab.join(",")
    );
    fs::write(dir.join("tokenizer.json"), text).unwrap();
    let mut map = vec![];
    for (i, tensors) in parts.iter().enumerate() {
        let name = if parts.len() == 1 { "model.safetensors".into() } else { format!("model-{i}.safetensors") };
        map.extend(tensors.iter().map(|(tensor, _)| format!("\"{tensor}\":\"{name}\"")));
        self::tensors(&dir.join(name), tensors);
    }
    if parts.len() > 1 {
        fs::write(dir.join("model.safetensors.index.json"), format!("{{\"weight_map\":{{{}}}}}", map.join(","))).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{engine::compute::Raw, shards::{Shards, architecture}, tokenizer::Tokenizer};

    #[test]
    fn a_folder_may_be_quantized() {
        let dir = std::env::temp_dir().join(format!("passivator-quantized-{}", std::process::id()));
        let of = |name: &str, kind: u32, dims: &[u64], data: Vec<u8>| (name.to_string(), Raw { kind, dims: dims.to_vec(), data });
        let halves = |v: &[u16]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        let config = r#"{"model_type":"x","quantization_config":{"quant_method":"gptq","bits":4}}"#;
        // Two outputs of 32 inputs. Every code is 3, and every zero 0, which is kept as 15.
        let codes = of("a.qweight", 26, &[2, 4], vec![0x33; 32]);
        let zeros = of("a.qzeros", 26, &[1, 1], vec![0xff; 4]);
        let scales = of("a.scales", 1, &[2, 1], halves(&[0x3c00, 0x4000]));
        let bytes = of("b.weight", 24, &[32, 2], [[2u8; 32], [0xfe; 32]].concat());
        let more = of("b.weight_scale", 0, &[1, 2], [1f32, 0.5].iter().flat_map(|v| v.to_le_bytes()).collect());
        write(&dir, config, &[], &[&[codes, zeros, scales, bytes, more, of("c.weight", 43, &[32, 1], vec![0x38; 32]), of("d.weight", 24, &[32, 1], vec![0; 32])]]);
        let s = Shards::open(&dir).unwrap();
        assert!(s.has("a.weight") && s.has("b.weight") && !s.has("e.weight"));
        assert_eq!(s.floats("a.weight", &[32, 2]).unwrap(), [[3f32; 32], [6.; 32]].concat());
        assert_eq!(s.floats("b.weight", &[32, 2]).unwrap(), [[2f32; 32], [-1.; 32]].concat());
        assert_eq!(s.floats("c.weight", &[32, 1]).unwrap(), [1f32; 32]);
        // As a table, by rows. Experts are read in parts, which only single tensors allow.
        assert_eq!(s.table("a.weight", [32, 2]).unwrap().read(&[1, 0, 1]).unwrap(), [[6f32; 32], [3.; 32], [6.; 32]].concat());
        assert!(s.place("a.weight", &[32, 2]).unwrap_err().to_string().contains("several tensors"));
        assert!(s.raw("d.weight", &[32, 1]).err().unwrap().to_string().contains("gptq"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_folder_is_a_model() {
        let dir = std::env::temp_dir().join(format!("passivator-folder-{}", std::process::id()));
        let of = |name: &str, v: f32| (name.to_string(), Raw::of_floats(&[v, 1.0, 2.0, 3.0, 4.0, 5.0], vec![3, 2]));
        let config = r#"{"model_type":"x","n":7,"tied":true,"rope":{"full":{"theta":10000}},"eps":1e-5,"kinds":["a","b"],"none":null}"#;
        write(&dir, config, &["<|end|>"], &[&[of("a", 9.0)], &[of("b", 8.0)]]);
        assert_eq!(architecture(&dir).unwrap().as_deref(), Some("x"));
        let s = Shards::open(&dir).unwrap();
        assert_eq!((s.int("n").unwrap(), s.int("tied").unwrap(), s.real("eps").unwrap(), s.real("rope.full.theta").unwrap()), (7, 1, 1e-5, 1e4));
        assert_eq!(s.names("kinds").unwrap(), ["a", "b"]);
        assert_eq!(s.floats("a", &[3, 2]).unwrap(), [9.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(s.floats("b", &[3, 2]).unwrap()[0], 8.0);
        assert!(s.floats("b", &[2, 3]).is_err() && s.int("none").is_err() && !s.has("c"));

        let t = Tokenizer::new(&s.metadata).unwrap();
        let id = |c: char| t.encode(&c.to_string()).unwrap()[0];
        // By three from the left. No merge makes "123" or "abc", but they are in the vocabulary as a whole.
        assert_eq!(t.encode("12312").unwrap(), [257, 256]);
        assert_eq!(t.encode("abc").unwrap(), [259]);
        assert_eq!(t.encode("abcd").unwrap(), [258, id('c'), id('d')]);
        assert_eq!(t.piece(260).unwrap(), b"<|end|>");

        // A file that ends too early, and one that is missing.
        let file = dir.join("model-1.safetensors");
        let data = fs::read(&file).unwrap();
        fs::write(&file, &data[..data.len() - 1]).unwrap();
        assert!(Shards::open(&dir).is_err());
        fs::remove_file(&file).unwrap();
        assert!(Shards::open(&dir).is_err());
        fs::remove_dir_all(dir).unwrap();
    }
}
