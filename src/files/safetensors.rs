//! Random access to individual weights in a safetensors shard.
use crate::{engine::compute::Raw, json_pull::Json};
use std::{
    collections::HashMap,
    io::{self, Read, Result, Seek, SeekFrom},
};

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid safetensors entry")
}

#[derive(Debug)]
pub struct Entry {
    pub dtype: String,
    pub shape: Vec<u64>,
    pub offset: u64,
    pub bytes: u64,
}

pub struct Shard<R> {
    reader: R,
    pub entries: HashMap<String, Entry>,
}

impl<R: Read + Seek> Shard<R> {
    pub fn open(mut reader: R) -> Result<Self> {
        reader.rewind()?;
        let mut len = [0; 8];
        reader.read_exact(&mut len)?;
        let n = u64::from_le_bytes(len);
        if n > 100_000_000 {
            return Err(invalid());
        }
        let mut buf = vec![0; n as usize];
        reader.read_exact(&mut buf)?;
        let mut j = Json::new(&buf);
        let mut entries = HashMap::new();
        j.object(|j, name| {
            if name == "__metadata__" {
                return j.skip();
            }
            let (mut dtype, mut shape, mut offsets) = (None, vec![], vec![]);
            j.object(|j, key| match key.as_str() {
                "dtype" => {
                    dtype = Some(j.string()?);
                    Ok(())
                }
                "shape" => j.array(|j| {
                    shape.push(j.unsigned()?);
                    Ok(())
                }),
                "data_offsets" => j.array(|j| {
                    offsets.push(j.unsigned()?);
                    Ok(())
                }),
                _ => j.skip(),
            })?;
            let [start, end] = offsets[..] else {
                return Err(invalid());
            };
            let offset = (8 + n).checked_add(start).ok_or_else(invalid)?;
            let bytes = end.checked_sub(start).ok_or_else(invalid)?;
            if entries
                .insert(
                    name,
                    Entry {
                        dtype: dtype.ok_or_else(invalid)?,
                        shape,
                        offset,
                        bytes,
                    },
                )
                .is_some()
            {
                return Err(invalid());
            }
            Ok(())
        })?;
        j.finish()?;
        Ok(Self { reader, entries })
    }

    pub fn raw(&mut self, name: &str, shape: &[u64]) -> Result<Raw> {
        self.slice(name, shape, None)
    }
    pub fn slice(&mut self, name: &str, shape: &[u64], index: Option<usize>) -> Result<Raw> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, name.to_owned()))?;
        let (kind, size) = match e.dtype.as_str() {
            "BF16" => (30, 2),
            "F16" => (1, 2),
            "F32" => (0, 4),
            _ => return Err(invalid()),
        };
        let (offset, bytes, dims) = e.range(shape, index, size)?;
        let data = self.read_at(offset, bytes)?;
        Ok(Raw {
            kind,
            dims: dims.iter().rev().copied().collect(),
            data,
        })
    }
    fn read_at(&mut self, offset: u64, bytes: u64) -> Result<Vec<u8>> {
        if offset.checked_add(bytes).ok_or_else(invalid)? > self.reader.seek(SeekFrom::End(0))? {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("missing bytes {offset}..{}", offset + bytes),
            ));
        }
        self.reader.seek(SeekFrom::Start(offset))?;
        let mut data = Vec::new();
        data.try_reserve_exact(usize::try_from(bytes).map_err(|_| invalid())?)
            .map_err(io::Error::other)?;
        self.reader.by_ref().take(bytes).read_to_end(&mut data)?;
        if data.len() as u64 != bytes {
            return Err(invalid());
        }
        Ok(data)
    }
}
impl Entry {
    fn range<'a>(
        &self,
        shape: &'a [u64],
        index: Option<usize>,
        size: u64,
    ) -> Result<(u64, u64, &'a [u64])> {
        if self.shape != shape
            || self.bytes == 0
            || shape.iter().try_fold(size, |n, &d| n.checked_mul(d)) != Some(self.bytes)
        {
            return Err(invalid());
        }
        if let Some(i) = index {
            let (&count, rest) = shape.split_first().ok_or_else(invalid)?;
            if i as u64 >= count {
                return Err(invalid());
            }
            let bytes = self.bytes / count;
            Ok((
                self.offset
                    .checked_add(bytes * i as u64)
                    .ok_or_else(invalid)?,
                bytes,
                rest,
            ))
        } else {
            Ok((self.offset, self.bytes, shape))
        }
    }
}

pub fn weight_map(bytes: &[u8]) -> Result<HashMap<String, String>> {
    let mut files = HashMap::new();
    let mut j = Json::new(bytes);
    j.object(|j, key| {
        if key != "weight_map" {
            return j.skip();
        }
        j.object(|j, name| {
            let file = j.string()?;
            if !file.ends_with(".safetensors")
                || file.contains(['/', '\\', ':', '\0'])
                || files.insert(name, file).is_some()
            {
                return Err(invalid());
            }
            Ok(())
        })
    })?;
    j.finish()?;
    if files.is_empty() {
        return Err(invalid());
    }
    Ok(files)
}

use std::{
    cell::RefCell,
    fs::{self, File},
    path::{Path, PathBuf},
};
/// Open only the shards touched by a pass.
pub struct Archive {
    root: PathBuf,
    map: HashMap<String, String>,
    open: RefCell<HashMap<String, Shard<File>>>,
}
impl Archive {
    pub fn open(root: &Path) -> Result<Self> {
        let map = weight_map(&fs::read(root.join("model.safetensors.index.json"))?)?;
        Ok(Self {
            root: root.into(),
            map,
            open: RefCell::default(),
        })
    }
    fn with<T>(&self, name: &str, f: impl FnOnce(&mut Shard<File>) -> Result<T>) -> Result<T> {
        let file = self
            .map
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, name.to_owned()))?;
        let mut open = self.open.borrow_mut();
        if !open.contains_key(file) {
            open.insert(
                file.clone(),
                Shard::open(File::open(self.root.join(file))?)?,
            );
        }
        f(open.get_mut(file).unwrap())
            .map_err(|e| io::Error::new(e.kind(), format!("{file} {name}: {e}")))
    }
    pub fn load(&self, name: &str, shape: &[u64], index: Option<usize>) -> Result<Raw> {
        self.with(name, |s| s.slice(name, shape, index))
    }
    pub fn integers(&self, name: &str, n: u64) -> Result<Vec<i32>> {
        self.with(name, |s| {
            let e = s.entries.get(name).ok_or_else(invalid)?;
            if e.dtype != "I32" {
                return Err(invalid());
            }
            let (a, b, _) = e.range(&[n], None, 4)?;
            Ok(s.read_at(a, b)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_le_bytes(*b))
                .collect())
        })
    }
}
#[test]
fn selected_weight() {
    let h = br#"{"w":{"dtype":"BF16","shape":[2,1],"data_offsets":[2,6]}}"#;
    let bytes = [
        &(h.len() as u64).to_le_bytes()[..],
        h,
        &[0, 0, 128, 63, 0, 192],
    ]
    .concat();
    let mut shard = Shard::open(io::Cursor::new(bytes)).unwrap();
    assert!(shard.raw("w", &[1, 2]).is_err());
    let w = shard.raw("w", &[2, 1]).unwrap();
    assert_eq!(w.dims, [1, 2]);
    assert_eq!(w.floats().unwrap(), [1., -2.]);
    assert_eq!(
        shard
            .slice("w", &[2, 1], Some(1))
            .unwrap()
            .floats()
            .unwrap(),
        [-2.]
    );
    assert!(shard.slice("w", &[2, 1], Some(2)).is_err());
}
#[test]
fn shard_names() {
    let m = weight_map(br#"{"metadata":{"total_size":4},"weight_map":{"a":"one.safetensors"}}"#)
        .unwrap();
    assert_eq!(m["a"], "one.safetensors");
    assert!(weight_map(br#"{"weight_map":{"a":"../one.safetensors"}}"#).is_err());
}
