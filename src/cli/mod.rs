//! Commands for models on the shared path (`engine::text`). They take their options as `--name value`.
pub mod flags;
use self::flags::{Flags, architecture};
use passivator::{
    cpu::compute::Cpu,
    flame::{Frame, Tone},
    api::{self, See},
    cpu::{kv, memory},
    engine::{Model, compute::{Decoder, highest as best}, flash, gpu::{Gpu, Split}, helper::Helper, ngram::{Passages, step_best}, shelf::Limits, text::{self, Part, Text}},
    gpu::{Filters, Registry, Sampling},
    profile::{self, By, Spent, Work},
    models::{deepseek41::DeepSeek41, hy41::{self, resident::Resident}, lfm3::Lfm3, open_directory, nemochonk::Nemo, qwen4::{self, Qwen4}},
    shards,
    tokenizer::{Message, PICTURE, Talk, Tokenizer},
    vision::view::{Picture, Viewer, lay},
};
use std::{cell::RefCell, fs, io::{self, Result, Write}, path::Path, rc::Rc, time::Instant};

pub const HELP: &str = "passivator run <model> <prompt>                 a reply to plain text
passivator serve <model> [address] [name]       an OpenAI-compatible server (default 127.0.0.1:8080)
passivator bench <model>                        speed of reading and writing
passivator generate <model> <new-tokens> <id,id,...> [temperature seed]   the same as run with token numbers
passivator devices                              the GPUs of this computer
passivator inspect <model.gguf>                 what is in a file
passivator advanced                             tools for tests and development
A model is a GGUF file, a Basalt pack or a folder with safetensors. All commands that run one take these options:
  --parallel <n>                most replies that are written at the same time (serve, default 4). For bench: how many
  --kv <format or keys,values>  f16, q8, q5, q4, q2, turbo4, turbo3, turbo2 (default f16)
  --ctx <tokens>                (default 4096)     --chunk <tokens per pass> (default 4096)
  --drafts <most tokens>        that a draft network guesses ahead, while that saves time: the model's own (default 0), or
  --draft-head <file>           a draft network for this model from another file, instead of its own (then default 2), or the
                                folder of a DFlash 2 network (then default 7), or
  --draft-model <model>         a smaller one with the same vocabulary, which guesses instead (then default 4)
  --copy <most tokens>          copied from earlier text as a guess, while that saves time (default 8, 0 for bench)
  --draft-text <file>           text that replies may quote, such as source code. It is copied from like earlier text
  --ram-mib, --experts-mib      most memory for experts in RAM and in the VRAM of each GPU
  --cpu                         runs all on the CPU, whatever --gpus says. The default if there is no GPU
  --gpus <gpu,gpu,...>          0:cuda or 0:vulkan, as `passivator devices` lists them (default 0). A number alone means CUDA if there is
                                such a card, otherwise Vulkan, and after the first GPU the same as that one. Several share the large
                                matrices and experts, also across backends (0:cuda,1:vulkan). 0,0 splits one GPU in two for tests.
                                0:cuda=6000 uses at most 6000 MiB of its VRAM, without what the driver itself takes. Two backends on
                                one card need that, such as 0:cuda=5000,0:vulkan=2300
  --split <what[:a,b,...]>      what those GPUs share: the rows of large matrices (matrices), the layers of experts (experts) or both
                                (all, the default). experts can be faster, but the first GPU then needs room for all matrices.
                                Numbers say how much of the matrices each gets, such as all:3,1
  --tokens <new tokens>         (default 128)      --pp <prompt tokens,...>, --reps <n>, --prompt-file <text>, --prompt-ids <file of id,id,...>, --warm <seconds to fill RAM first> (bench)
  --mmproj <file.gguf>          the image projector of the model, for images as input
  --image <file,file,...>       PNG or JPEG images before the prompt, which is then a question in a chat (run), or to measure (bench). A server gets them in its requests
  --image-tokens <n>            the most tokens of an image (default 4096, and for a server half of --ctx if that is less). NemoChonk uses up to 3025.
                                Fewer are faster, but hide small details
  --chats-mib <n>               most RAM for chats that have to leave the VRAM and may come back (serve, default: two of the longest,
                                at least 1024 and at most a sixteenth of the free RAM above that)
  --chats-dir <folder>          where they go when that is full. Their files have no names and are gone when the server ends
  --chats-disk-mib <n>          most space for them there (default 8192)
  --api-key-file <file>         holds a key that clients must send (serve). Without it, no key is asked for
  --oecp-socket <path>          where other programs can drive a text token by token (serve), as in API.md. Only this user can open it
  --profile <parts or kernels>  where the time goes, by component of the model or by kernel: below each line of statistics (serve), or after
                                reading and writing (run, bench). Measuring makes them slower.
  --flame <file.svg>            the same as a flame graph, for a browser (bench).";

fn bad(why: impl Into<String>) -> io::Error {
    io::Error::other(why.into())
}

impl Flags {
    fn profile(&self) -> Result<Option<By>> {
        self.0.get("profile").map(|p| p.parse().map_err(|()| bad("--profile takes parts or kernels"))).transpose()
    }
    /// Where chats wait that have to leave the VRAM. `chat`: the bytes of the longest one.
    fn shelf(&self, chat: usize) -> Result<Limits> {
        let files = match self.0.get("chats-dir") {
            Some(dir) if !Path::new(dir).is_dir() => return Err(bad(format!("--chats-dir: {dir} is no folder"))),
            Some(dir) => Some((dir.into(), self.mib("chats-disk-mib", 8 << 30)?)),
            None => None,
        };
        // Two of the longest chats, but not much of what experts leave to other programs.
        let free = memory::available_ram().unwrap_or(0) / 16;
        let ram = (2 * chat as u64).min(free).max(1 << 30);
        Ok(Limits { ram: self.mib("chats-mib", ram)?, files })
    }
}

fn gpus<C: Gpu>(path: &str, f: &Flags) -> Result<C::Team> {
    if C::HOST {
        return C::open(&[], &[]);
    }
    let specs = f.specs()?;
    if specs.len() == 1 && f.0.contains_key("split") {
        return Err(bad("--split needs several GPUs in --gpus, such as 0:cuda,1:cuda"));
    }
    let split = f.0.get("split").map_or(Ok(Split::default()), |s| s.parse())?;
    let mut team = C::open_specs(&specs, &split)?;
    // Calibrate matrix shares whenever splitting matrices with default shares, including
    // heavy models whose dense weights exceed the lead GPU's budget (so slow peers only
    // take the minimum offload needed instead of an uncalibrated 50/50 split).
    if split.matrices && split.experts && split.shares.is_empty() && specs.len() > 1
        && !f.0.contains_key("draft-model") && path.ends_with(".gguf")
        && let Some(dense) = shards::Shards::open(path)?.dense()
        && let Err(e) = C::tune_matrices(&mut team, Some(dense))
    {
        eprintln!("Matrix warm-up failed, using equal shares: {e}");
    }
    Ok(team)
}
/// The RAM for experts. Other programs keep an eighth of what is free, and on the CPU the dense weights and the texts need some too.
fn ram<C: Gpu>(f: &Flags) -> Result<usize> {
    let free = memory::available_ram().unwrap_or(0);
    f.mib("ram-mib", if C::HOST { free / 2 } else { free - free / 8 })
}
/// Says how long it took to open a model, and what is in VRAM.
fn opened<C: Gpu>(start: Instant, compute: &C, experts: bool) {
    let what = if C::HOST {
        ", all of it on the CPU".into()
    } else if experts {
        format!(", experts in VRAM (count, bytes) {:?}", compute.resident())
    } else {
        format!(", {} MiB in VRAM", compute.taken() >> 20)
    };
    eprintln!("opened in {:.1} s{what}", start.elapsed().as_secs_f64());
    show_gpus(compute);
}
/// What each of several GPUs has.
fn show_gpus<C: Gpu>(compute: &C) {
    let used = compute.used();
    if used.len() > 1 {
        let mib = |which: usize| used.iter().map(|b| b[which] >> 20).collect::<Vec<_>>();
        eprintln!("MiB in use on each GPU: {:?}, for experts {:?}", mib(0), mib(1));
    }
}
/// A model, and the most tokens that it reads.
struct Loaded<M> {
    model: Rc<M>,
    context: u32,
    aids: Aids,
}
/// What helps texts of any model to make drafts.
#[derive(Clone, Default)]
struct Aids {
    /// A small model, and how far it guesses.
    helper: Option<(Rc<RefCell<dyn Helper>>, usize)>,
    passages: Option<Rc<Passages>>,
}
impl<M> Loaded<M> {
    fn new(model: M, context: u32) -> Self {
        Self { model: Rc::new(model), context, aids: Aids::default() }
    }
    fn with(self, aids: &Aids) -> Self {
        Self { aids: aids.clone(), ..self }
    }
    fn aid<C: Gpu>(&self, mut text: Text<C, M>) -> Text<C, M>
    where
        M: Decoder<C>,
    {
        if let Some((helper, most)) = &self.aids.helper {
            text = text.helped(helper.clone(), *most);
        }
        if let Some(p) = &self.aids.passages {
            text = text.quoting(p.clone());
        }
        text
    }
}
/// The model of `--draft-model` and the text of `--draft-text`. To be opened before the model that they help, which then takes
/// what is left of the memory.
fn aids<C: Gpu>(f: &Flags, team: &C::Team, tokenizer: &dyn Fn() -> Result<Tokenizer>) -> Result<Aids> {
    let mut aids = Aids::default();
    if let Some(path) = f.0.get("draft-text") {
        let text = fs::read_to_string(path).map_err(|e| io::Error::new(e.kind(), format!("{path}: {e}")))?;
        aids.passages = Some(Rc::new(Passages::new(&tokenizer()?.encode(&text)?)));
    }
    let Some(path) = f.0.get("draft-model") else { return Ok(aids) };
    let most = f.get("drafts", 4usize)?;
    if !(1..=32).contains(&most) {
        return Err(bad("with a --draft-model, --drafts takes 1 to 32"));
    }
    // Every number has to mean the same token to both, when the draft model carries a vocabulary of its own.
    if !Path::new(path).is_dir() || Path::new(path).join("tokenizer.json").exists() {
        let (small, large) = (Tokenizer::open(path)?, tokenizer()?);
        let same = (0..small.len().min(large.len()) as u32).all(|id| small.piece(id).ok() == large.piece(id).ok());
        if !same || small.len().abs_diff(large.len()) > 1024 {
            return Err(bad(format!("{path} has another vocabulary, so it cannot make drafts for this model")));
        }
    }
    let mut own = Flags(f.0.iter().filter(|(k, _)| ["kv", "ctx", "chunk"].contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect());
    // If it has experts, most of the memory for them still goes to the larger model.
    own.0.insert("experts-mib".into(), (C::free(team)?[0] >> 22).to_string());
    own.0.insert("ram-mib".into(), (memory::available_ram().unwrap_or(0) >> 22).to_string());
    fn ready<C: Gpu, M: Decoder<C> + 'static>(m: Loaded<M>, f: &Flags) -> Result<Rc<RefCell<dyn Helper>>> {
        Ok(Rc::new(RefCell::new(text(&m, f, 1)?)))
    }
    eprintln!("draft model {path}:");
    let helper = match kind(path)? {
        Some(Kind::Lfm3) => ready(open_lfm3::<C>(path, team.clone(), &own)?, &own)?,
        Some(Kind::Nemo) => ready(open_nemochonk::<C>(path, team.clone(), &own)?, &own)?,
        Some(Kind::Qwen4) => ready(open::<C>(path, team.clone(), &own)?, &own)?,
        _ => return Err(bad(format!("{path} cannot be a draft model"))),
    };
    aids.helper = Some((helper, most));
    Ok(aids)
}
#[derive(Clone, Copy)]
enum Kind {
    Qwen4,
    Nemo,
    Lfm3,
    DeepSeek41,
    /// In a folder that `open_directory` reads.
    Folder,
}
/// The model in a file or a folder, if all commands for it are here.
fn kind(path: &str) -> Result<Option<Kind>> {
    if path.ends_with(".basalt") {
        return Ok(Some(Kind::Nemo));
    }
    let name = shards::architecture(path).map_err(|e| io::Error::new(e.kind(), format!("{path}: {e}")))?.unwrap_or_default();
    match (name.as_str(), Path::new(path).is_dir()) {
        ("lfm3", true) => Ok(Some(Kind::Lfm3)),
        ("hy_v4_flash", _) => Ok(Some(Kind::Folder)),
        (_, true) => Err(bad(format!("{path} holds a model of the type {name}. Folders of lfm3 and hy_v4_flash can be opened"))),
        ("qwen4exp", _) => Ok(Some(Kind::Qwen4)),
        ("nemochonk", _) => Ok(Some(Kind::Nemo)),
        ("deepseek41", _) => Ok(Some(Kind::DeepSeek41)),
        _ => Ok(None),
    }
}
fn formats(f: &Flags) -> Result<(kv::Format, kv::Format)> {
    kv::pair(f.0.get("kv").map_or("f16", String::as_str))
}
fn kv_window(f: &Flags) -> Result<Option<(u32, u32)>> {
    if !f.0.contains_key("kv-window") {
        return Ok(None);
    }
    let window = f.get::<u32>("kv-window", 0)?;
    if window < 16 {
        return Err(bad("--kv-window must be at least 16"));
    }
    let sink = f.get::<u32>("kv-sink", 4)?;
    if sink >= window {
        return Err(bad("--kv-sink must be smaller than --kv-window"));
    }
    eprintln!("KV cache window: {window} tokens ({sink} attention sinks)");
    Ok(Some((window, sink)))
}
fn open_lfm3<C: Gpu>(path: &str, team: C::Team, f: &Flags) -> Result<Loaded<Lfm3<C>>> {
    let start = Instant::now();
    let mut model = Lfm3::open(path, C::on(team, 0), formats(f)?)?;
    if let Some((window, sink)) = kv_window(f)? {
        for (shape, _) in model.config.layers.iter_mut().flatten() {
            *shape = shape.with_window(window, sink);
        }
    }
    model.compute.finish()?;
    opened(start, &model.compute, false);
    let context = model.config.context;
    Ok(Loaded::new(model, context))
}
fn open_nemochonk<C: Gpu>(path: &str, team: C::Team, f: &Flags) -> Result<Loaded<Nemo<C>>> {
    let start = Instant::now();
    let compute = C::on(team, f.mib("experts-mib", u64::MAX)?);
    let head = f.0.get("draft-head").map(Path::new);
    let mut model = Nemo::with_head(path, head, compute, ram::<C>(f)?, f.get("drafts", 0usize)? > 0, formats(f)?)?;
    if let Some((window, sink)) = kv_window(f)? {
        model.config.attention = model.config.attention.with_window(window, sink);
    }
    opened(start, &model.compute, true);
    let context = model.config.context;
    Ok(Loaded::new(model, context))
}
fn open<C: Gpu>(path: &str, team: C::Team, f: &Flags) -> Result<Loaded<Qwen4<C>>> {
    let start = Instant::now();
    let options = qwen4::Options {
        ram: ram::<C>(f)?,
        formats: formats(f)?,
        smaller: true,
        drafts: f.get("drafts", 0usize)? > 0,
        head: f.0.get("draft-head").map(Into::into),
    };
    let compute = C::on(team, f.mib("experts-mib", u64::MAX)?);
    let mut model = Qwen4::open(path, compute, options)?;
    if let Some((window, sink)) = kv_window(f)? {
        model.config.attention = model.config.attention.with_window(window, sink);
    }
    opened(start, model.compute(), true);
    let context = model.config.context;
    Ok(Loaded::new(model, context))
}
/// What passes need beside the dense weights and a text.
const SPARE: usize = 420 << 20;
fn open_hy41<C: Gpu>(path: &str, team: C::Team, f: &Flags) -> Result<Loaded<Resident<C>>> {
    let start = Instant::now();
    let compute = C::on(team, f.mib("experts-mib", u64::MAX)?);
    let model = Resident::open(path, compute, ram::<C>(f)?, formats(f)?)?;
    opened(start, model.compute(), true);
    Ok(Loaded::new(model, hy41::CONTEXT))
}
fn open_deepseek41<C: Gpu>(path: &str, team: C::Team, f: &Flags) -> Result<Loaded<DeepSeek41<C>>> {
    let start = Instant::now();
    let compute = C::on(team, f.mib("experts-mib", u64::MAX)?);
    let model = DeepSeek41::open(path, compute, ram::<C>(f)?, formats(f)?)?;
    opened(start, model.compute(), true);
    let context = model.config.context;
    Ok(Loaded::new(model, context))
}
fn text<C: Gpu, M: Decoder<C>>(m: &Loaded<M>, f: &Flags, least: usize) -> Result<Text<C, M>> {
    let context = f.get("ctx", 4096u32)?.max(least as u32).min(m.context);
    let options = text::Options { context, chunk: f.get("chunk", 4096)?, drafts: f.get("drafts", 0)?, copies: f.get("copy", 0)? };
    Ok(m.aid(Text::new(m.model.clone(), options)?))
}
/// Texts that share the memory for keys and values: at most half of what experts have in VRAM. Without experts, half of what
/// is free.
fn texts<C: Gpu, M: Decoder<C>>(m: &Loaded<M>, f: &Flags, least: usize, or: usize) -> Result<Vec<Text<C, M>>> {
    let n = f.get("parallel", or)?;
    if !(1..=64).contains(&n) {
        return Err(bad("--parallel takes 1 to 64"));
    }
    let context = f.get("ctx", 4096u32)?.max(least as u32).min(m.context);
    let options = text::Options { context, chunk: f.get("chunk", 4096)?, drafts: f.get("drafts", 0)?, copies: f.get("copy", 0)? };
    let none = m.model.experts().is_none();
    let free = || m.model.compute().space().map(|s| s[1] as usize);
    // On the CPU, experts will still fill their RAM, which leaves little of what is free now.
    // On GPU with experts, allow KV to dynamically grow by pruning coldest experts down to a
    // hard 512 MiB pass-scratch floor (RESERVE + LEFT + min prompt scratch), never less than half.
    const PASS_FLOOR: usize = 512 << 20;
    let lead_experts = m.model.compute().used().first().map_or_else(|| m.model.compute().resident().1, |u| u[1]);
    let limit = if none {
        free()? / 2
    } else if C::HOST {
        free()? / 8
    } else {
        lead_experts.saturating_sub(PASS_FLOOR).max(lead_experts / 2)
    };
    eprintln!("{n} replies at a time, contexts of {context} tokens, up to {} MiB of keys and values", limit >> 20);
    Ok(Text::group(m.model.clone(), options, n, limit)?.into_iter().map(|t| m.aid(t)).collect())
}

/// The files of `--image`, with commas between them.
fn images(f: &Flags) -> Result<Vec<Vec<u8>>> {
    f.0.get("image").map_or(Ok(vec![]), |all| all.split(',').map(fs::read).collect())
}
/// More tokens than the projector of NemoChonk makes of any image (3025), and as many as others give to Qwen's.
const IMAGE: usize = 4096;
/// `or`: the most tokens of an image, unless `--image-tokens` says so.
fn viewer<C: Gpu, M: Decoder<C>>(m: &Loaded<M>, f: &Flags, or: usize) -> Result<Option<Viewer<C>>> {
    let most = f.get("image-tokens", or)?;
    match f.0.get("mmproj") {
        Some(path) => Viewer::open(path, &*m.model, most).map(Some),
        None => Ok(Viewer::embedded(&*m.model, most)),
    }
}
/// `ids` with all the tokens of its images.
fn look<C: Gpu, M: Decoder<C>>(m: &Loaded<M>, viewer: Option<&Viewer<C>>, ids: &[u32], files: &[Vec<u8>]) -> Result<(Vec<u32>, Vec<Picture>)> {
    let (viewer, start) = (viewer.ok_or_else(|| bad("--image needs the projector file of the model: --mmproj FILE"))?, Instant::now());
    let cutter = viewer.cutter();
    let images = files.iter().map(|f| cutter.cut(f)).collect::<Result<Vec<_>>>()?;
    let (ids, areas) = lay(&cutter.marks, ids, &images)?;
    let pictures = viewer.see(&*m.model, &areas, &images)?;
    eprintln!("{} images as {:?} tokens in {:.3} s", areas.len(), areas.iter().map(|a| a.tokens).collect::<Vec<_>>(), start.elapsed().as_secs_f64());
    Ok((ids, pictures))
}

/// Writes up to `limit` tokens after `last`, the most likely one each time. The passes that it took.
fn reply<C: Gpu, M: Decoder<C>>(t: &mut Text<C, M>, last: u32, limit: usize, mut each: impl FnMut(u32) -> bool) -> Result<(usize, usize)> {
    let (mut last, mut count, mut passes) = (last, 0, 0);
    while count < limit {
        let (new, _) = step_best(t, last, |_| false)?;
        passes += 1;
        for &id in &new {
            count += 1;
            if !each(id) || count == limit {
                return Ok((count, passes));
            }
        }
        last = *new.last().ok_or_else(|| bad("no token"))?;
    }
    Ok((count, passes))
}

pub fn run(command: &str, args: &[String]) -> Result<()> {
    let (plain, f) = Flags::split(args)?;
    let specs = if f.cpu() { vec![] } else { f.specs()? };
    let (Some(&path), rest) = (plain.first(), plain.get(1..).unwrap_or_default()) else {
        return Err(bad(HELP));
    };
    let tokenizer = || Tokenizer::open(path);
    if let ("tokens", [file]) = (command, rest) {
        let ids = tokenizer()?.text(&fs::read_to_string(file)?)?;
        println!("{}", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(","));
        return Ok(());
    }
    let Some(kind) = kind(path)? else { return Err(bad(format!("{path} is no model for this command"))) };
    f.profile()?;
    if f.0.contains_key("draft-text") && f.0.get("copy").is_some_and(|n| n == "0") {
        return Err(bad("--draft-text needs --copy, which says how much is copied at once"));
    }
    if f.cpu() {
        return on::<Cpu>(command, path, rest, kind, f);
    }
    let gpus = Registry::discover();
    let discovered = gpus.devices();
    if discovered.is_empty() && !f.0.contains_key("gpus") {
        eprintln!("no GPU was found, so all runs on the CPU");
        return on::<Cpu>(command, path, rest, kind, f);
    }
    if !discovered.is_empty() {
        eprintln!("discovered {} GPU device(s):", discovered.len());
        for d in discovered {
            eprintln!("  {d}");
        }
    }
    match gpus.choose(&specs)? {
        #[cfg(backend = "cuda")]
        passivator::gpu::BackendKind::Cuda => on::<passivator::gpu::cuda::compute::Cuda>(command, path, rest, kind, f),
        #[cfg(backend = "vulkan")]
        passivator::gpu::BackendKind::Vulkan => on::<passivator::gpu::vulkan::compute::Vulkan>(command, path, rest, kind, f),
        other => Err(bad(format!("this program was built without {other}"))),
    }
}
fn on<C: Gpu>(command: &str, path: &str, rest: &[&str], kind: Kind, mut f: Flags) -> Result<()> {
    if !C::TIMED && (f.0.contains_key("profile") || f.0.contains_key("flame")) {
        return Err(bad(format!("--profile and --flame need a GPU that can time its work, and {} cannot", C::NAME)));
    }
    let tokenizer = || Tokenizer::open(path);
    if f.0.contains_key("draft-head") {
        if !matches!(kind, Kind::Nemo | Kind::Qwen4) {
            return Err(bad("models of this kind have no place for a --draft-head. NemoChonk and Qwen 4 do"));
        }
        if f.0.contains_key("draft-model") {
            return Err(bad("take either a --draft-head or a --draft-model"));
        }
        if f.get("drafts", 2usize)? == 0 {
            return Err(bad("--draft-head does nothing with --drafts 0"));
        }
        let block = flash::most(Path::new(&f.0["draft-head"]))?;
        if block.is_some() && !matches!(kind, Kind::Nemo) {
            return Err(bad("only NemoChonk can use a DFlash 2 network so far"));
        }
        f.0.entry("drafts".into()).or_insert_with(|| block.map_or(2, |n| n.min(flash::USUAL)).to_string());
    }
    let team = gpus::<C>(path, &f)?;
    let (aids, mut f) = (aids::<C>(&f, &team, &tokenizer)?, f);
    if aids.helper.is_some() {
        // The model's own network would only take memory.
        f.0.insert("drafts".into(), "0".into());
    }
    match kind {
        Kind::Lfm3 => with(command, path, rest, &open_lfm3::<C>(path, team, &f)?.with(&aids), &f, &tokenizer),
        Kind::Folder => {
            if Path::new(path).is_file() {
                let (context, format) = (f.get("ctx", 4096u32)?.min(hy41::CONTEXT), formats(&f)?.0);
                let left = (C::free(&team)?.iter().sum::<u64>() as usize).saturating_sub(hy41::resident::size(path)? + SPARE);
                if hy41::resident::kept(context, format) <= left {
                    return with(command, path, rest, &open_hy41::<C>(path, team, &f)?.with(&aids), &f, &tokenizer);
                }
                let most = |format| (1..=hy41::CONTEXT / 1024).take_while(|k| hy41::resident::kept(k * 1024, format) <= left).last().unwrap_or(0) * 1024;
                eprintln!("Too little free VRAM for the dense weights and a context of {context} tokens, so this runs many times slower than it could.");
                let (now, small) = (most(format), most(kv::pair("q4")?.0));
                if small > 0 {
                    eprintln!("The longest that fits is --ctx {now}, or --ctx {small} with --kv q4");
                }
            }
            let (ram, vram) = if Path::new(path).is_file() {
                (memory::available_ram().unwrap_or(0) / 4, C::free(&team)?[0].saturating_sub(1 << 30))
            } else {
                (0, 0)
            };
            let limit = f.mib("experts-mib", vram)?;
            let (model, context) = open_directory(Path::new(path), C::on(team, limit), f.mib("ram-mib", ram)?, limit, formats(&f)?)?;
            show_gpus(model.compute());
            with(command, path, rest, &Loaded::new(model, context).with(&aids), &f, &tokenizer)
        }
        Kind::Nemo => with(command, path, rest, &open_nemochonk::<C>(path, team, &f)?.with(&aids), &f, &tokenizer),
        Kind::Qwen4 => with(command, path, rest, &open::<C>(path, team, &f)?.with(&aids), &f, &tokenizer),
        Kind::DeepSeek41 => with(command, path, rest, &open_deepseek41::<C>(path, team, &f)?.with(&aids), &f, &tokenizer),
    }
}
/// Says where drafts come from, and whether the model has a layer for them.
fn show_drafts<C: Gpu, M: Decoder<C>>(m: &Loaded<M>, f: &Flags) -> Result<()> {
    let most = f.get("drafts", 0usize)?;
    match (&m.aids.helper, m.model.drafting().is_some(), m.model.has_draft_layer()) {
        (Some((_, most)), _, _) => eprintln!("drafts: on, up to {most} tokens from the --draft-model"),
        (_, true, _) if most > 0 => {
            let from = f.0.get("draft-head").map_or("the draft layer found inside the model".into(), |path| format!("the --draft-head {path}"));
            eprintln!("drafts: on, up to {most} tokens from {from}");
        }
        (_, false, _) if most > 0 => eprintln!("drafts: no draft layer found inside the model, so --drafts {most} does nothing"),
        (_, _, true) => eprintln!("drafts: off, but the model has a draft layer inside. --drafts 2 turns it on"),
        _ => {}
    }
    let copies = f.get("copy", 0usize)?;
    if copies > 0 {
        eprintln!("drafts: also up to {copies} tokens copied from earlier text (--copy 0 turns that off)");
    }
    Ok(())
}
fn with<C: Gpu, M: Decoder<C>>(command: &str, path: &str, rest: &[&str], m: &Loaded<M>, f: &Flags, tokenizer: &dyn Fn() -> Result<Tokenizer>) -> Result<()> {
    let limit = f.get("tokens", 128usize)?;
    let (mut f, quotes) = (Flags(f.0.clone()), f.0.contains_key("draft-text"));
    // A bench repeats its prompt, which would make copies look too good.
    // Explicitly passing `--drafts 0` without `--draft-model` or `--draft-text` disables copy drafts too.
    let no_drafts = m.aids.helper.is_none() && f.0.get("drafts").is_some_and(|v| v == "0");
    f.0.entry("copy".into()).or_insert_with(|| if (command == "bench" || no_drafts) && !quotes { "0" } else { "8" }.into());
    let f = &f;
    let drafting = match command {
        "run" | "serve" | "generate" => true,
        "bench" => !f.0.contains_key("image") && !f.0.contains_key("parallel"),
        _ => false,
    };
    if drafting {
        show_drafts(m, f)?;
    }
    match (command, rest) {
        ("run", [prompt]) => {
            let tokenizer = tokenizer()?;
            let files = images(f)?;
            let viewer = viewer(m, f, IMAGE)?;
            let mut ids = if files.is_empty() {
                tokenizer.text(prompt)?
            } else {
                {
                    let messages = [Message::new("user", format!("{}{prompt}", PICTURE.to_string().repeat(files.len())))];
                    tokenizer.chat(Talk { messages: &messages, ..Default::default() }, &m.model.chat())?
                }
            };
            let mut pictures = vec![];
            if !files.is_empty() {
                (ids, pictures) = look(m, viewer.as_ref(), &ids, &files)?;
            }
            let (t, mut out) = (text(m, f, ids.len() + limit)?, io::stdout().lock());
            let (o, timed, mut unused) = (m.model.compute(), f.profile()?.is_some(), Frame::new(""));
            o.timelines(timed)?;
            let (n, mut start, mut first, mut count, mut shown) = (ids.len(), Instant::now(), true, 0, Ok(()));
            let greedy = (Sampling::default(), &Filters::default());
            let (_, drafts) = api::reply(t, ids, pictures, limit, greedy, |id| {
                if std::mem::take(&mut first) {
                    let seconds = start.elapsed().as_secs_f64();
                    eprintln!("{n} tokens read in {seconds:.3} s ({:.1} tok/s)", n as f64 / seconds);
                    if timed {
                        shown = show(f, ("reading", ""), start, n, o, true, &mut unused);
                    }
                    start = Instant::now();
                } else {
                    count += 1;
                }
                tokenizer.piece(id).and_then(|p| out.write_all(p)).and_then(|()| out.flush()).is_ok()
            })?;
            writeln!(out)?;
            shown?;
            if count > 0 {
                let seconds = start.elapsed().as_secs_f64();
                eprintln!("{count} tokens after the first in {seconds:.3} s ({:.1} tok/s)", count as f64 / seconds);
            }
            if let Some(drafts) = drafts.since(&Default::default()) {
                eprintln!("{drafts}");
            }
            if timed && count > 0 {
                show(f, ("writing", ""), start, count, o, false, &mut unused)?;
            }
        }
        ("score", [ids]) => {
            let parsed = ids.split(',').map(|s| s.trim().parse().ok()).collect::<Option<Vec<u32>>>();
            let ids = parsed.map_or_else(|| tokenizer()?.text(ids), Ok)?;
            let mut t = text(m, f, ids.len())?;
            // The scores of all rows at once would not fit.
            let mut i = 0;
            for part in ids.chunks(f.get("chunk", 256)?.clamp(1, 256)) {
                for row in passivator::engine::ngram::Drafts::read_each(&mut t, part)? {
                    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let total = row.iter().map(|v| f64::from(v - top).exp()).sum::<f64>().ln();
                    let mut order: Vec<usize> = (0..row.len()).collect();
                    order.select_nth_unstable_by(5, |&a, &b| row[b].total_cmp(&row[a]));
                    order.truncate(5);
                    order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                    let show = |&j: &usize| format!("{j}:{:.4}", f64::from(row[j] - top) - total);
                    println!("{i} {} {}", ids[i], order.iter().map(show).collect::<Vec<_>>().join(" "));
                    i += 1;
                }
            }
        }
        ("serve", rest) if rest.len() <= 2 => {
            let at = rest.first().unwrap_or(&"127.0.0.1:8080").parse().map_err(|_| bad("invalid address"))?;
            let tokenizer = tokenizer()?;
            let chat = m.model.chat();
            let about = api::About {
                architecture: architecture(path)?,
                kv: f.0.get("kv").map_or("f16", String::as_str).to_owned(),
                socket: f.0.get("oecp-socket").map(Into::into),
                profile: f.profile()?,
                accelerator: C::NAME,
                device: m.model.compute().device(),
            };
            // Half of a context at most, so that there is room for the question and the reply.
            let eyes = viewer(m, f, IMAGE.min(f.get("ctx", 4096usize)? / 2))?.map(|v| {
                let see = |v: Viewer<C>| -> See<Text<C, M>> { Box::new(move |t, areas, images| v.see(t.model(), areas, images)) };
                (v.cutter().clone(), see(v))
            });
            let texts = texts(m, f, 1, 4)?;
            let shelf = f.shelf(texts.first().map_or(0, Text::most_saved))?;
            eprintln!("up to {} MiB of RAM for chats that leave the VRAM", shelf.ram >> 20);
            for line in m.model.compute().calibration() {
                eprintln!("{line}");
            }
            m.model.compute().timelines(about.profile.is_some())?;
            api::serve(texts, tokenizer, chat, rest.get(1).unwrap_or(&"passivator").to_string(), at, eyes, f.key()?, shelf, about)?;
        }
        ("generate", [limit, ids, options @ ..]) if options.is_empty() || options.len() == 2 => {
            let sampling = match options {
                [temperature, seed] => Sampling {
                    temperature: temperature.parse().map_err(|_| bad("invalid temperature"))?,
                    seed: seed.parse().map_err(|_| bad("invalid seed"))?,
                },
                _ => Sampling::default(),
            };
            let ids: Vec<u32> = ids.split(',').map(|s| s.trim().parse().map_err(|_| bad("invalid token ID"))).collect::<Result<_>>()?;
            let limit = limit.parse().map_err(|_| bad("invalid number of tokens"))?;
            let (t, mut new) = (text(m, f, ids.len() + limit)?, vec![]);
            api::reply(t, ids, vec![], limit, (sampling, &Filters::default()), |id| {
                new.push(id);
                true
            })?;
            println!("{}", new.iter().map(u32::to_string).collect::<Vec<_>>().join(","));
        }
        ("bench", []) if f.0.contains_key("image") => bench_images(m, f)?,
        ("bench", []) => bench(m, f, tokenizer, limit)?,
        _ => return Err(bad(HELP)),
    }
    Ok(())
}

/// Reads the images of `--image` again and again, each time as if they were new.
fn bench_images<C: Gpu, M: Decoder<C>>(m: &Loaded<M>, f: &Flags) -> Result<()> {
    let (files, viewer) = (images(f)?, viewer(m, f, IMAGE)?);
    let marks = m.model.chat().images.ok_or_else(|| bad("this model reads no images"))?;
    std::thread::sleep(std::time::Duration::from_secs(f.get("warm", 0)?));
    let mut t = text(m, f, 1)?;
    let o = m.model.compute();
    let mut flame = Frame::new("passivator bench");
    for turn in 0..f.get("reps", 3u8)? {
        for file in &files {
            // What comes after the end of an image file counts for its hash only.
            let file = [&file[..], &[turn]].concat();
            let ids: Vec<u32> = marks.short().collect();
            let (before, profile) = (o.resident(), f.0.contains_key("profile") || f.0.contains_key("flame"));
            o.timelines(profile)?;
            let start = Instant::now();
            let (ids, pictures) = look(m, viewer.as_ref(), &ids, &[file])?;
            let seen = start.elapsed().as_secs_f64();
            show(f, ("the image", "an image"), start, ids.len(), o, profile, &mut flame)?;
            let (during, start) = (o.resident(), Instant::now());
            t.reset();
            t.look(&ids, &pictures)?;
            o.finish()?;
            println!(
                "{} tokens: image {:.3} s, text model {:.3} s. Experts in VRAM: {} before, {} after the image, {} after the text",
                ids.len(), seen, start.elapsed().as_secs_f64(), before.0, during.0, o.resident().0
            );
        }
    }
    Ok(())
}

/// Adds what was measured to a flame graph.
fn stack(flame: &mut Frame, what: &str, all: f64, spent: &[Spent]) {
    let mut rest = all;
    // Copies beside the kernels take no time of their own.
    for s in spent.iter().filter(|s| s.kind != Work::Beside) {
        let tone = match s.kind {
            Work::Kernel => Tone::Work,
            Work::Copy | Work::Beside => Tone::Copy,
            Work::Wait => Tone::Wait,
            Work::Idle => Tone::Idle,
        };
        flame.add(&[what, if s.part.is_empty() { "other" } else { s.part }, s.name], tone, s.count, s.seconds);
        rest -= s.seconds;
    }
    flame.add(&[what, "before and after the GPU"], Tone::Idle, 0, rest);
}
fn show<C: Gpu>(f: &Flags, (what, place): (&str, &str), start: Instant, tokens: usize, o: &C, on: bool, flame: &mut Frame) -> Result<()> {
    let all = start.elapsed().as_secs_f64();
    let each = o.timelines(on)?;
    for (i, spent) in each.iter().enumerate() {
        // Several GPUs work side by side, so each has the whole time.
        let name = |s: &str| if each.len() > 1 { format!("GPU {} of the list, {s}", i + 1) } else { s.to_string() };
        let (what, place) = (&name(what), &name(place));
        if f.0.contains_key("flame") {
            stack(flame, place, all, spent);
        }
        if let Some(by) = f.profile()? {
            eprint!("{}", profile::full(by, what, all, tokens, spent));
        }
    }
    Ok(())
}

/// The speed of several replies in the same passes, for every number of them up to `--parallel`, doubling it.
fn together<C: Gpu, M: Decoder<C>>(m: &Loaded<M>, f: &Flags, ids: &[u32], sizes: &[usize], limit: usize) -> Result<()> {
    let mut all = texts(m, f, sizes.iter().max().copied().unwrap_or(0) + limit, 1)?;
    let most = all.len();
    for &size in sizes {
        let mut n = 1;
        loop {
            let on = &mut all[..n];
            on.iter_mut().for_each(Text::reset);
            // Each has a text of its own.
            let prompts: Vec<Vec<u32>> = (0..n).map(|i| ids.iter().copied().cycle().skip(i * 37).take(size).collect()).collect();
            let o = m.model.compute();
            let start = Instant::now();
            let pass = |on: &mut [Text<C, M>], ids: &[&[u32]]| -> Result<Vec<u32>> {
                for (t, ids) in on.iter_mut().zip(ids) {
                    if !t.room(t.toks().len() + ids.len())? {
                        return Err(bad("no room for so many texts"));
                    }
                }
                let mut parts: Vec<_> = on.iter_mut().zip(ids).map(|(text, ids)| Part { text, ids, scores: 1 }).collect();
                let scores = Text::read_together(&mut parts)?;
                scores.into_iter().flatten().map(|s| o.best(&s)).collect()
            };
            let mut last = vec![0; n];
            let each = (f.get("chunk", 4096)?.min(o.most()) / n).max(1);
            for at in (0..size).step_by(each) {
                let parts: Vec<_> = prompts.iter().map(|p| &p[at..size.min(at + each)]).collect();
                last = pass(on, &parts)?;
            }
            let read = (n * size) as f64 / start.elapsed().as_secs_f64();
            // What the prompt moved comes back first.
            let settle = limit / 4;
            let mut start = Instant::now();
            o.timelines(f.0.contains_key("profile"))?;
            for i in 0..limit {
                if i == settle {
                    start = Instant::now();
                    o.timelines(f.0.contains_key("profile"))?;
                }
                let parts: Vec<_> = last.iter().map(std::slice::from_ref).collect();
                last = pass(on, &parts)?;
            }
            let (count, time) = (n * (limit - settle), start.elapsed().as_secs_f64());
            println!("{n} x {size} tokens: read {read:.1} tok/s, write {:.1} tok/s, {:.1} each, VRAM {:?}", count as f64 / time, count as f64 / time / n as f64, o.resident());
            show(f, ("writing", ""), start, limit - settle, o, false, &mut Frame::new(""))?;
            if n == most {
                break;
            }
            n = (2 * n).min(most);
        }
    }
    Ok(())
}

fn bench<C: Gpu, M: Decoder<C>>(m: &Loaded<M>, f: &Flags, tokenizer: impl Fn() -> Result<Tokenizer>, limit: usize) -> Result<()> {
    let plain = "A river does not hurry, yet it reaches the sea. Along its banks people built mills, bridges and small \
        towns, and each of them kept a record of floods and dry summers. ";
    let prose = match f.0.get("prompt-file") {
        Some(p) => fs::read_to_string(p)?,
        None => plain.to_string(),
    };
    let ids = match f.0.get("prompt-ids") {
        Some(p) => fs::read_to_string(p)?.split(',').map(|s| s.trim().parse().map_err(|_| bad("invalid token ID"))).collect::<Result<Vec<u32>>>()?,
        None => tokenizer()?.text(&prose)?,
    };
    if ids.is_empty() {
        return Err(bad("empty prompt"));
    }
    if f.0.get("flame").is_some_and(|p| !p.ends_with(".svg")) {
        return Err(bad("--flame takes the name of an .svg file"));
    }
    let mut flame = Frame::new("passivator bench");
    let sizes = f.0.get("pp").map_or("512,4096", String::as_str).split(',');
    let sizes: Vec<usize> = sizes.map(|s| s.trim().parse().map_err(|_| bad("invalid --pp"))).collect::<Result<_>>()?;
    std::thread::sleep(std::time::Duration::from_secs(f.get("warm", 0)?));
    if f.0.contains_key("parallel") {
        return together(m, f, &ids, &sizes, limit);
    }
    let mut t = text(m, f, sizes.iter().max().copied().unwrap_or(0) + limit)?;
    for n in sizes {
        let prompt: Vec<u32> = ids.iter().copied().cycle().take(n).collect();
        let (mut reads, mut writes, mut per_pass) = (vec![], vec![], 0.0);
        for _ in 0..f.get("reps", 3usize)? {
            t.reset();
            let profile = f.0.contains_key("profile") || f.0.contains_key("flame");
            let o = m.model.compute();
            o.timelines(profile)?;
            let before = profile.then(|| m.model.expert_traffic()).flatten();
            let start = Instant::now();
            let first = best(&t.read(&prompt)?);
            reads.push(n as f64 / start.elapsed().as_secs_f64());
            show(f, ("reading", &format!("reading {n} tokens")), start, n, o, profile, &mut flame)?;
            let start = Instant::now();
            let (count, passes) = reply(&mut t, first, limit, |_| true)?;
            writes.push(count as f64 / start.elapsed().as_secs_f64());
            show(f, ("writing", &format!("writing after {n} tokens")), start, count, o, false, &mut flame)?;
            if let Some((a,b,c,_)) = before && let Some((bytes,hits,misses,direct)) = m.model.expert_traffic() {
                let mode = if direct { "direct" } else { "buffered" };
                eprintln!("expert cache: {:.1} MiB read ({mode}), {} matrix hits, {} misses", (bytes-a) as f64 / 1048576., hits-b, misses-c);
            }
            if profile && let Some(cpu) = m.model.compute().cpu_frac() {
                eprintln!("nonresident expert jobs since open: {:.1}% staged on GPU, {:.1}% on CPU", (1. - cpu) * 100., cpu * 100.);
            }
            per_pass = count as f64 / passes.max(1) as f64;
        }
        let mean = |v: &[f64]| {
            let (low, high) = v.iter().fold((f64::MAX, 0.0f64), |(l, h), &x| (l.min(x), h.max(x)));
            format!("{:.1} ({low:.1}-{high:.1})", v.iter().sum::<f64>() / v.len() as f64)
        };
        println!("{n} tokens: read {} tok/s, write {} tok/s, {per_pass:.2} tokens a pass, VRAM {:?}", mean(&reads), mean(&writes), m.model.compute().resident());
    }
    if let Some(path) = f.0.get("flame") {
        let runs = f.get("reps", 3usize)?;
        let note = format!("{:.1} ms, all {runs} runs of each length together. Measuring makes them slower. Copies beside the kernels are left out.", 1e3 * flame.seconds());
        fs::write(path, flame.svg(&note)).map_err(|e| bad(format!("cannot write {path}: {e}")))?;
        eprintln!("flame graph: {path}");
    }
    Ok(())
}
