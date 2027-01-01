//! Options shared by the GPU commands.
use passivator::{gpu::{BackendKind, DeviceSpec, Registry}, shards};
use std::{collections::HashMap, fs, io::{self, Result}, str::FromStr};

fn bad(why: impl Into<String>) -> io::Error {
    io::Error::other(why.into())
}

pub struct Flags(pub(crate) HashMap<String, String>);
impl Flags {
    /// The plain arguments, and the options.
    pub fn split(args: &[String]) -> Result<(Vec<&str>, Self)> {
        const KNOWN: &[&str] =
            &["kv", "kv-window", "kv-sink", "ctx", "chunk", "drafts", "draft-model", "draft-head", "draft-text", "copy", "ram-mib", "experts-mib", "tokens", "pp", "reps", "prompt-file", "prompt-ids", "warm", "profile", "flame", "mmproj", "image", "image-tokens", "parallel", "cpu", "gpus", "split", "api-key-file", "chats-mib", "chats-dir", "chats-disk-mib", "oecp-socket"];
        let (mut plain, mut flags, mut args) = (vec![], HashMap::new(), args.iter());
        while let Some(a) = args.next() {
            let Some(name) = a.strip_prefix("--") else {
                plain.push(a.as_str());
                continue;
            };
            if name == "backend" {
                return Err(bad("--backend is now part of --gpus, such as --gpus 0:cuda or --gpus 0:vulkan"));
            }
            if name == "tensor-split" {
                return Err(bad("--tensor-split is now part of --split, such as --split all:3,1 or --split matrices:3,1"));
            }
            if !KNOWN.contains(&name) {
                return Err(bad(format!("unknown option --{name}")));
            }
            if name == "cpu" {
                flags.insert(name.to_string(), String::new());
                continue;
            }
            let value = args.next().ok_or_else(|| bad(format!("--{name} needs a value")))?;
            flags.insert(name.to_string(), value.clone());
        }
        Ok((plain, Self(flags)))
    }
    pub fn get<T: FromStr>(&self, name: &str, or: T) -> Result<T> {
        match self.0.get(name) {
            Some(v) => v.parse().map_err(|_| bad(format!("invalid --{name}"))),
            None => Ok(or),
        }
    }
    #[cfg_attr(not(any(backend = "cuda", backend = "vulkan")), allow(dead_code))]
    /// Fails if there is an option that is not one of `names`.
    pub fn only(&self, names: &[&str]) -> Result<()> {
        self.0.keys().find(|k| !names.contains(&k.as_str())).map_or(Ok(()), |k| Err(bad(format!("--{k} does not work here"))))
    }
    /// The key that clients of a server must send. It is in a file, since all users of a computer can see arguments.
    pub fn key(&self) -> Result<Option<String>> {
        let read = |path: &String| fs::read_to_string(path).map_err(|e| io::Error::new(e.kind(), format!("{path}: {e}")));
        Ok(self.0.get("api-key-file").map(read).transpose()?.map(|key| key.trim_end_matches(['\r', '\n']).to_string()))
    }
    pub fn mib(&self, name: &str, or: u64) -> Result<usize> {
        let limit = match self.0.get(name) {
            Some(_) => self.get::<u64>(name, 0)?.checked_mul(1 << 20).ok_or_else(|| bad(format!("invalid --{name}")))?,
            None => or,
        };
        Ok(usize::try_from(limit).unwrap_or(usize::MAX))
    }

    /// The GPUs of `--gpus`, or else the first one.
    pub fn specs(&self) -> Result<Vec<DeviceSpec>> {
        self.0.get("gpus").map_or("0", String::as_str).split(',')
            .map(|s| s.parse().map_err(|e| bad(format!("invalid --gpus: {e}")))).collect()
    }
    /// Whether `--cpu` rules out all GPUs.
    pub fn cpu(&self) -> bool {
        self.0.contains_key("cpu")
    }
    #[cfg_attr(not(any(backend = "cuda", backend = "vulkan")), allow(dead_code))]
    /// The GPU of a command that uses only one.
    pub fn device(&self) -> Result<(BackendKind, i32)> {
        let [spec] = self.specs()?[..] else { return Err(bad("this command takes one GPU in --gpus")) };
        if spec.limit.is_some() {
            return Err(bad("this command takes no limit of VRAM in --gpus"));
        }
        Ok((Registry::discover().choose(&[spec])?, spec.ordinal))
    }
}

/// The name of its kind in the file.
pub fn architecture(path: &str) -> Result<String> {
    if path.ends_with(".basalt") { Ok("nemochonk".into()) } else { Ok(shards::architecture(path)?.unwrap_or_default()) }
}
