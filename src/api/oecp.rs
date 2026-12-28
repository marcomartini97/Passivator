//! OECP 1.0 (Open Engine Composition Protocol), levels 0 and 1: other programs find out what this server runs (HTTP), and drive
//! a text token by token (a Unix socket of the user). Levels 2 and 3 are refused by name.
//!
//! The standard names the operations of level 1 but not how their payloads look. Here they are the fields of its C structs in
//! order, without sizes and pointers, little-endian and with the lists last. `API.md` has the table.
use super::{
    J,
    json::obj,
    metrics::Metrics,
};
use crate::{engine::session::{Facts, MOST, Said}, sha256::sha256, tokenizer::Tokenizer};
use crate::gpu::profile::By;
use std::{io, net::SocketAddr, path::PathBuf, sync::mpsc::Sender};

const VERSION: &str = "1.0";
const PROBE: &str = "oecp tokenizer probe 0123456789 Αθήνα 東京 🚀\n\t";
/// Text on which the width of exact checks is measured, beside the probe.
const SAMPLE: &str = "The harbour was quiet when the first boats came back. Nobody had expected them before noon, and the market was still \
closed.\n\nfn total(items: &[Item]) -> u64 {\n    let mut sum = 0;\n    for item in items {\n        sum += item.price * item.count;\n    }\n    sum\n}\n\n\
1. Open the file.\n2. Read the first line, which has 3 numbers: 17, 42 and 256.\n3. Close it. Il file resta com'era.\n";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum Code {
    Unsupported = 1,
    Argument = 2,
    Vocabulary = 3,
    Rollback = 5,
    Integrity = 7,
    Capacity = 9,
    Busy = 10,
    Internal = 11,
}
impl Code {
    fn name(self) -> &'static str {
        match self {
            Self::Unsupported => "OECP_ERR_UNSUPPORTED",
            Self::Argument => "OECP_ERR_INVALID_ARG",
            Self::Vocabulary => "OECP_ERR_VOCAB_MISMATCH",
            Self::Rollback => "OECP_ERR_ROLLBACK_RANGE",
            Self::Integrity => "OECP_ERR_INTEGRITY",
            Self::Capacity => "OECP_ERR_CAPACITY",
            Self::Busy => "OECP_ERR_BUSY",
            Self::Internal => "OECP_ERR_INTERNAL",
        }
    }
}
#[derive(Debug)]
pub(super) struct No(pub Code, pub String);
pub(super) type Answer<T> = Result<T, No>;
pub(super) fn no<T>(code: Code, why: impl Into<String>) -> Answer<T> {
    Err(No(code, why.into()))
}

/// Flags of a request, in the header of its frame.
pub(super) mod flag {
    /// `verify_batch`.
    pub const PREFIX: u32 = 1;
    pub const SAMPLED: u32 = 2;
    pub const INEXACT: u32 = 4;
    pub const METRICS: u32 = 8;
    /// `managed_round`.
    pub const PLAIN: u32 = 1;
    pub const PENALTY: u32 = 2;
    pub const ROUND_METRICS: u32 = 4;
    /// `session_open`. The standard names the first two without numbers. The third lets managed rounds draft past the exact width.
    pub const COLD: u32 = 1;
    pub const TAP: u32 = 2;
    pub const LOOSE: u32 = 4;
}
/// What a session is asked to do.
#[derive(Debug, PartialEq)]
pub(super) enum Op {
    Open { context: u32, flags: u32, width: usize },
    Reset,
    Close,
    Feed { at: u32, ids: Vec<u32>, metrics: bool },
    Check { ids: Vec<u32>, flags: u32 },
    Back { keep: u32 },
    Round { anchor: u32, most: u32, flags: u32 },
}
/// An operation on session `id`, for the thread of the model.
pub(super) struct Order {
    pub id: u32,
    pub op: Op,
    pub tx: Sender<Answer<Vec<u8>>>,
}

/// What the capabilities say beside the facts of the model, and what the server prints.
#[derive(Clone, Debug, Default)]
pub struct About {
    pub architecture: String,
    /// Format of keys and values.
    pub kv: String,
    /// Where the socket for sessions is to be. None: level 0 only.
    pub socket: Option<PathBuf>,
    /// How the lines of statistics show where the time went, if the GPUs are timed (`Team::timelines`).
    pub profile: Option<By>,
    /// The backend that does the work. Empty: the CPU.
    pub accelerator: &'static str,
    /// The name of the GPU, if the backend knows it.
    pub device: Option<String>,
}
pub(super) struct Card {
    pub about: About,
    pub facts: Facts,
    pub name: String,
    pub context: usize,
    pub addr: SocketAddr,
    /// The widest check that is exact.
    pub width: usize,
    /// Token IDs of the probe.
    pub probe: Vec<u32>,
    pub print: u64,
}
/// The first 8 bytes of a hash over what makes two vocabularies the same.
pub(super) fn fingerprint(vocab: usize, ends: &[u32], probe: &[u32]) -> u64 {
    let mut ends = ends.to_vec();
    ends.sort_unstable();
    let all = [&[vocab as u32, ends.len() as u32][..], &ends, &[probe.len() as u32], probe].concat();
    let hash = sha256(&all.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    u64::from_le_bytes(std::array::from_fn(|i| hash[i]))
}
pub(super) fn probe(t: &Tokenizer) -> io::Result<Vec<u32>> {
    t.text(PROBE)
}
/// Tokens to calibrate with.
pub(super) fn sample(t: &Tokenizer) -> io::Result<Vec<u32>> {
    t.text(&format!("{SAMPLE}{PROBE}"))
}
/// The name of the only GPU in this computer, from the driver of NVIDIA.
fn gpu() -> Option<String> {
    let mut all = std::fs::read_dir("/proc/driver/nvidia/gpus").ok()?.flatten();
    let one = all.next().filter(|_| all.next().is_none())?;
    let text = std::fs::read_to_string(one.path().join("information")).ok()?;
    Some(text.lines().find_map(|l| l.strip_prefix("Model:"))?.trim().to_owned())
}
fn numbers(all: impl IntoIterator<Item = u32>) -> Vec<J> {
    all.into_iter().map(J::from).collect()
}
impl Card {
    pub fn json(&self, metrics: &Metrics) -> J {
        let (f, sessions) = (&self.facts, self.about.socket.is_some());
        let layers = |kinds: &[&str]| numbers((0..).zip(&f.layers).filter(|(_, k)| kinds.contains(k)).map(|(i, _)| i));
        let [kv, latent, recurrent] = [layers(&["attention"]), layers(&["latent"]), layers(&["recurrent", "convolution"])];
        let kind = match (kv.is_empty(), latent.is_empty(), recurrent.is_empty()) {
            (_, true, true) => "dense_kv",
            (true, false, true) => "mla_latent",
            _ => "hybrid",
        };
        let has = |yes: bool| if yes { "supported" } else { "absent" };
        let mut transports = obj!("http"=>obj!("base_url"=>format!("http://{}",self.addr)),"shm_spsc"=>obj!("supported"=>false),"bulk_state"=>Vec::<J>::new());
        if let Some(path) = &self.about.socket {
            transports.set("uds_bin", obj!("path"=>path.display().to_string(),"supported"=>true,"version"=>1u32));
        }
        let mut hardware = obj!("accelerator_kind"=>if self.about.accelerator.is_empty(){"cpu"}else{self.about.accelerator},"unified_memory"=>false);
        if let [all, free] = metrics.card() && all > 0 {
            hardware.set("memory_total_bytes", all);
            hardware.set("memory_available_bytes", free);
        }
        if let Some(name) = self.about.device.clone().or_else(|| (self.about.accelerator == "cuda").then(gpu)?) {
            hardware.set("device_name", name);
        }
        let mut exactness = obj!("reference_mode"=>!f.experts,"greedy_batched_exact_max_width"=>self.width,"rollback_exact"=>!f.experts,"kv_import_exact"=>false,"concurrency_exact"=>false,
            "rollback_strategy"=>if f.cuts{"native_truncate"}else{"checkpoint_replay"},"rollback_max_depth"=>if f.cuts{J::Number("-1".into())}else{MOST.into()});
        exactness.set("calibration", if self.width > 1 { "startup_self_test_passed" } else { "none" });
        let mut features = J::Object(vec![]);
        for name in ["prefill", "verify_batch", "verify_prefix_early_stop", "commit_rewind", "managed_round", "step_metrics_tap"] {
            features.set(name, has(sessions));
        }
        for name in ["verify_sampled", "checkpoint", "draft", "state_export", "state_import", "prefix_hash_dedup", "layer_span", "tap_layers"] {
            features.set(name, has(false));
        }
        features.set("native_drafters", f.drafters.iter().map(|&d| J::from(d)).collect::<Vec<_>>());
        features.set("sublayer_parts", Vec::<J>::new());
        features.set("carrier_layout", "none");
        let tokenizer = obj!("vocab_size"=>f.vocab,"eos_token_ids"=>numbers(f.ends.iter().copied()),"vocab_fingerprint"=>format!("0x{:016x}",self.print),"probe_version"=>1u32,"probe_token_ids"=>numbers(self.probe.iter().copied()));
        let mut model = obj!("model_id"=>self.name.as_str(),"max_context"=>self.context,"tokenizer"=>tokenizer,"exactness"=>exactness,"features"=>features);
        if !self.about.architecture.is_empty() {
            model.set("architecture", self.about.architecture.as_str());
        }
        // Unknown for models that are not on the shared path.
        if !f.layers.is_empty() {
            model.set("n_layers", f.layers.len());
            model.set("state_topology", obj!("kind"=>kind,"kv_layers"=>kv,"recurrent_layers"=>recurrent,"mla_layers"=>latent,"kv_dtype"=>self.about.kv.as_str()));
        }
        obj!("oecp_version"=>VERSION,"engine"=>obj!("name"=>"passivator","version"=>env!("CARGO_PKG_VERSION"),"pid"=>std::process::id()),
            "supported_levels"=>if sessions{numbers([0,1])}else{numbers([0])},"transports"=>transports,"hardware"=>hardware,"models"=>vec![model])
    }
    /// The answer to a GET of one of the paths of the standard, or how it is refused.
    pub fn get(&self, method: &str, path: &str, metrics: &Metrics) -> Option<(u16, J)> {
        let known = match path {
            "/.well-known/oecp" | "/v1/oecp/capabilities" => Some(true),
            "/v1/oecp/stats" => Some(false),
            _ if path.starts_with("/v1/oecp/") || path.starts_with("/.well-known/oecp") => None,
            _ => return None,
        };
        let No(code, why) = match known {
            Some(true) if method == "GET" => return Some((200, self.json(metrics))),
            Some(false) if method == "GET" => return Some((200, metrics.oecp(VERSION, !self.facts.drafters.is_empty()))),
            Some(_) => return Some((405, error(&No(Code::Argument, "expected GET".into())))),
            None => No(Code::Unsupported, "this server has no such operation over HTTP".into()),
        };
        Some((501, error(&No(code, why))))
    }
}
fn error(No(code, why): &No) -> J {
    obj!("error"=>obj!("code"=>*code as u32,"name"=>code.name(),"message"=>why.as_str()))
}

/// The 32 bytes of `oecp_step_metrics`.
pub(super) fn tap(s: &Said, bytes: usize, us: u128) -> Vec<u8> {
    let mut out: Vec<u8> = [s.margin, s.sure, s.entropy].iter().flat_map(|v| v.to_le_bytes()).collect();
    out.extend(7u32.to_le_bytes());
    out.extend((bytes as u64).to_le_bytes());
    out.extend(u32::try_from(us).unwrap_or(u32::MAX).to_le_bytes());
    out.extend([0; 4]);
    out
}

#[cfg(unix)]
pub(super) use socket::listen;
#[cfg(all(unix, test))]
pub(super) use socket::Client;
#[cfg(unix)]
mod socket {
    use super::*;
    use super::super::host::Call;
    use std::{
        fs,
        io::{Read, Write},
        os::unix::{
            fs::{DirBuilderExt, FileTypeExt, PermissionsExt},
            net::{UnixListener, UnixStream},
        },
        path::Path,
        sync::{Arc, atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed}, mpsc},
        thread,
        time::Duration,
    };

    const MAGIC: &[u8; 4] = b"OECP";
    const HEADER: usize = 24;
    /// The largest payload.
    const LARGEST: usize = 64 << 10;
    const CLIENTS: usize = 16;
    /// For the rest of a frame that has begun.
    const PATIENCE: Duration = Duration::from_secs(5);

    #[derive(Debug, PartialEq)]
    struct Head {
        op: u16,
        id: u64,
        flags: u32,
        len: usize,
    }
    fn head(b: &[u8; HEADER]) -> Answer<Head> {
        let word = |at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
        if &b[..4] != MAGIC || word(4) as u16 != 1 {
            return no(Code::Integrity, "no frame of OECP version 1");
        }
        let (id, len) = (u64::from(word(8)) | u64::from(word(12)) << 32, word(20) as usize);
        if len > LARGEST {
            return no(Code::Capacity, format!("a payload of {len} bytes, and {LARGEST} are the most"));
        }
        Ok(Head { op: (word(4) >> 16) as u16, id, flags: word(16), len })
    }
    fn frame(op: u16, id: u64, status: u32, payload: &[u8]) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend(1u16.to_le_bytes());
        out.extend(op.to_le_bytes());
        out.extend(id.to_le_bytes());
        out.extend(status.to_le_bytes());
        out.extend((payload.len() as u32).to_le_bytes());
        out.extend(payload);
        out
    }
    /// The numbers of a payload.
    fn words(b: &[u8]) -> Answer<Vec<u32>> {
        let (all, rest) = b.as_chunks::<4>();
        if rest.is_empty() { Ok(all.iter().map(|b| u32::from_le_bytes(*b)).collect()) } else { no(Code::Argument, "the payload ends inside a number") }
    }

    /// A socket that only this user can open, even while it is made.
    fn bind(path: &Path) -> io::Result<UnixListener> {
        let failed = |e: io::Error| io::Error::new(e.kind(), format!("{}: {e}", path.display()));
        if let Ok(old) = fs::symlink_metadata(path) {
            if !old.file_type().is_socket() {
                return Err(failed(io::Error::other("there is something else")));
            }
            if UnixStream::connect(path).is_ok() {
                return Err(failed(io::Error::other("another program listens there")));
            }
            // Left over from a server that is gone.
            fs::remove_file(path).map_err(failed)?;
        }
        // Nobody else can enter this folder, so the socket is out of reach until it is private.
        let dir = path.with_file_name(format!(".oecp-{}", std::process::id()));
        fs::DirBuilder::new().mode(0o700).create(&dir).map_err(failed)?;
        let new = dir.join("s");
        let made = UnixListener::bind(&new).and_then(|l| {
            fs::set_permissions(&new, fs::Permissions::from_mode(0o600))?;
            fs::rename(&new, path)?;
            Ok(l)
        });
        let _ = fs::remove_file(&new);
        let _ = fs::remove_dir(&dir);
        made.map_err(failed)
    }

    /// Serves sessions from other threads.
    pub fn listen(card: Arc<Card>, metrics: Metrics, calls: Sender<Call>) -> io::Result<()> {
        let Some(path) = &card.about.socket else { return Ok(()) };
        let listener = bind(path)?;
        eprintln!("OECP sessions at {}. Checks are exact for {} tokens at a time", path.display(), card.width);
        thread::spawn(move || {
            let active = Arc::new(AtomicUsize::new(0));
            for conn in listener.incoming() {
                let Ok(conn) = conn else { continue };
                if active.load(Relaxed) >= CLIENTS {
                    let _ = (&conn).write_all(&frame(0, 0, Code::Busy as u32, b"too many connections"));
                    continue;
                }
                active.fetch_add(1, Relaxed);
                let mut client = Client { card: card.clone(), metrics: metrics.clone(), calls: calls.clone(), mine: vec![] };
                let active = active.clone();
                thread::spawn(move || {
                    let _ = client.serve(&conn);
                    drop(client);
                    active.fetch_sub(1, Relaxed);
                });
            }
        });
        Ok(())
    }

    /// One connection. Its sessions end with it.
    pub struct Client {
        pub card: Arc<Card>,
        pub metrics: Metrics,
        pub calls: Sender<Call>,
        pub mine: Vec<u32>,
    }
    impl Drop for Client {
        fn drop(&mut self) {
            for id in std::mem::take(&mut self.mine) {
                let _ = self.order(id, Op::Close);
            }
        }
    }
    impl Client {
        pub fn serve(&mut self, mut conn: &UnixStream) -> io::Result<()> {
            loop {
                let mut b = [0; HEADER];
                conn.set_read_timeout(None)?;
                if conn.read(&mut b[..1])? == 0 {
                    return Ok(());
                }
                conn.set_read_timeout(Some(PATIENCE))?;
                conn.read_exact(&mut b[1..])?;
                let h = match head(&b) {
                    Ok(h) => h,
                    // What follows cannot be told from the start of a frame.
                    Err(No(code, why)) => return conn.write_all(&frame(0, 0, code as u32, why.as_bytes())),
                };
                let mut payload = vec![0; h.len];
                conn.read_exact(&mut payload)?;
                let (status, out) = match self.answer(&h, &payload) {
                    Ok(out) => (0, out),
                    Err(No(code, why)) => (code as u32, why.into_bytes()),
                };
                conn.write_all(&frame(h.op, h.id, status, &out))?;
            }
        }
        fn order(&self, id: u32, op: Op) -> Answer<Vec<u8>> {
            let (tx, rx) = mpsc::channel();
            let gone = |_| No(Code::Internal, "the model is gone".into());
            self.calls.send(Call::Session(Order { id, op, tx })).map_err(|_| gone(()))?;
            rx.recv().map_err(|_| gone(()))?
        }
        fn answer(&mut self, h: &Head, b: &[u8]) -> Answer<Vec<u8>> {
            match h.op {
                0 => return no(Code::Argument, "0 is no operation"),
                0x01 => return Ok(b.to_vec()),
                0x02 => return Ok(self.card.json(&self.metrics).to_string().into_bytes()),
                0x10 => return self.open(h.flags, b),
                0x11 | 0x12 | 0x20..=0x22 | 0x24 => {}
                op => return no(Code::Unsupported, format!("operation {op:#06x} is not supported")),
            }
            let all = words(b)?;
            let Some((&id, rest)) = all.split_first() else { return no(Code::Argument, "no session") };
            if !self.mine.contains(&id) {
                return no(Code::Argument, "this connection has no such session");
            }
            let known = |allowed: u32| if h.flags & !allowed == 0 { Ok(()) } else { no(Code::Unsupported, "a flag that is not supported") };
            let op = match (h.op, rest) {
                (0x11, []) => Op::Reset,
                (0x12, []) => Op::Close,
                (0x20, [at, ids @ ..]) => {
                    known(flag::METRICS)?;
                    Op::Feed { at: *at, ids: self.ids(ids)?, metrics: h.flags & flag::METRICS != 0 }
                }
                (0x21, [top, ids @ ..]) => {
                    known(flag::PREFIX | flag::INEXACT | flag::METRICS | flag::SAMPLED)?;
                    if *top > 0 || h.flags & flag::SAMPLED != 0 {
                        return no(Code::Unsupported, "only the best token of each place is told");
                    }
                    if ids.len() > MOST {
                        return no(Code::Capacity, format!("{} tokens to check, and {MOST} are the most", ids.len()));
                    }
                    Op::Check { ids: self.ids(ids)?, flags: h.flags }
                }
                (0x22, &[keep]) => Op::Back { keep },
                (0x24, &[anchor, most]) => {
                    known(flag::PLAIN | flag::ROUND_METRICS | flag::PENALTY)?;
                    if h.flags & flag::PENALTY != 0 {
                        return no(Code::Unsupported, "drafts have no penalty here");
                    }
                    Op::Round { anchor: self.ids(&[anchor])?[0], most, flags: h.flags }
                }
                _ => return no(Code::Argument, "the payload has the wrong length"),
            };
            let over = op == Op::Close;
            let out = self.order(id, op);
            if over {
                self.mine.retain(|m| *m != id);
            }
            out
        }
        fn ids(&self, ids: &[u32]) -> Answer<Vec<u32>> {
            let fits = !ids.is_empty() && ids.iter().all(|&id| (id as usize) < self.card.facts.vocab);
            if fits { Ok(ids.to_vec()) } else { no(Code::Argument, "no tokens, or one that the vocabulary does not have") }
        }
        fn open(&mut self, flags: u32, b: &[u8]) -> Answer<Vec<u8>> {
            static NEXT: AtomicU32 = AtomicU32::new(1);
            let Some((start, name)) = b.split_first_chunk::<12>() else { return no(Code::Argument, "the payload has the wrong length") };
            let n = words(start)?;
            if name != self.card.name.as_bytes() {
                return no(Code::Argument, "unknown model");
            }
            if u64::from(n[1]) | u64::from(n[2]) << 32 != self.card.print {
                return no(Code::Vocabulary, "the vocabulary of the model is another one");
            }
            if flags & !(flag::COLD | flag::TAP | flag::LOOSE) != 0 {
                return no(Code::Unsupported, "a flag that is not supported");
            }
            if n[0] == 0 || n[0] as usize > self.card.context {
                return no(Code::Capacity, format!("contexts have 1 to {} tokens", self.card.context));
            }
            let id = NEXT.fetch_add(1, Relaxed);
            self.order(id, Op::Open { context: n[0], flags, width: self.card.width })?;
            self.mine.push(id);
            Ok(id.to_le_bytes().to_vec())
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn frames() {
            let b = frame(0x24, 0x0123_4567_89ab_cdef, 7, &[1, 2, 3]);
            // The example of the header in the C tests of the standard has this layout.
            assert_eq!(b[..24], [b'O', b'E', b'C', b'P', 1, 0, 0x24, 0, 0xef, 0xcd, 0xab, 0x89, 0x67, 0x45, 0x23, 1, 7, 0, 0, 0, 3, 0, 0, 0]);
            let h: [u8; HEADER] = b[..24].try_into().unwrap();
            assert_eq!(head(&h).unwrap(), Head { op: 0x24, id: 0x0123_4567_89ab_cdef, flags: 7, len: 3 });
            for (at, value, code) in [(0, b'X', Code::Integrity), (4, 2, Code::Integrity), (22, 2, Code::Capacity)] {
                let mut bad = h;
                bad[at] = value;
                assert_eq!(head(&bad).unwrap_err().0, code);
            }
        }
        #[test]
        fn a_socket_is_private_and_replaces_only_a_dead_one() {
            let dir = std::env::temp_dir().join(format!("passivator-oecp-{}", std::process::id()));
            fs::create_dir(&dir).unwrap();
            let path = dir.join("a.sock");
            let first = bind(&path).unwrap();
            assert_eq!(fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
            assert!(bind(&path).is_err());
            drop(first);
            bind(&path).unwrap();
            fs::remove_file(&path).unwrap();
            fs::write(&path, "text").unwrap();
            assert!(bind(&path).is_err());
            assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
            fs::remove_dir_all(&dir).unwrap();
        }
    }
}
#[cfg(not(unix))]
pub(super) fn listen(card: std::sync::Arc<Card>, _: Metrics, _: Sender<super::host::Call>) -> io::Result<()> {
    if card.about.socket.is_some() { Err(io::Error::other("sessions need Unix sockets")) } else { Ok(()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_vocabulary_has_one_fingerprint() {
        // Computed with Python's hashlib from the text of the standard.
        assert_eq!(fingerprint(1000, &[7, 3], &[1, 2, 3]), FINGERPRINT);
        assert_eq!(fingerprint(1000, &[3, 7], &[1, 2, 3]), FINGERPRINT);
        assert_ne!(fingerprint(1001, &[3, 7], &[1, 2, 3]), FINGERPRINT);
    }
    const FINGERPRINT: u64 = 0x6d023e8ee8597b8d;
}
