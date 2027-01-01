//! Byte-level BPE. Only the chat renderer inserts control tokens.
use crate::{gguf::Metadata, vision::view::Marks};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    io,
};

#[derive(Clone)]
pub struct Tokenizer {
    ids: HashMap<String, u32>,
    bytes: Vec<Vec<u8>>,
    base: [Option<u32>; 256],
    rules: HashMap<(u32, u32), (usize, u32)>,
    split: Split,
    custom: Option<fn(&str,char)->usize>,
    whole: bool,
    /// The token before every text.
    bos: Option<u32>,
}
pub(crate) fn alphabet() -> [char; 256] {
    let mut escaped = 256;
    std::array::from_fn(|b| {
        if matches!(b,33..=126|161..=172|174..=255) {
            b as u8 as char
        } else {
            escaped += 1;
            char::from_u32(escaped - 1).unwrap()
        }
    })
}
/// How a model writes a chat. The tags in these texts, such as `<|im_end|>` and `[INST]`, are tokens. The same tags in
/// a message are plain text.
#[derive(Clone, Copy)]
pub struct Chat {
    /// Before all messages.
    pub start: &'static str,
    /// A message of the system before those of the request.
    pub opening: Option<&'static str>,
    /// Before and after a message of each role.
    pub system: (&'static str, &'static str),
    pub user: (&'static str, &'static str),
    pub assistant: (&'static str, &'static str),
    /// Around what functions returned: all results in a row, and each of them.
    pub results: (&'static str, &'static str),
    pub result: (&'static str, &'static str),
    pub tools: Tools,
    /// Before the reply to write.
    pub reply: &'static str,
    /// How much a model may think: the names, and what stands before the first message of the user. The first one is
    /// for requests that name none.
    pub efforts: &'static [(&'static str, &'static str)],
    /// Around the thoughts with which a reply can begin.
    pub thoughts: Option<(&'static str, &'static str)>,
    /// Whether every reply begins with thoughts, whose opening tag the prompt has already. Then earlier replies have the tags
    /// too, and keep their thoughts only after the last message of the user.
    pub thinks: bool,
    /// How its images look, each of them a `PICTURE` in the messages.
    pub images: Option<Marks>,
}
/// Stands for an image in a message. No text has this character: Unicode keeps it for uses like this one.
pub const PICTURE: char = '\u{fdd0}';
impl Chat {
    /// The format of the Qwen models, in which replies start after the thoughts. These stay empty.
    pub const IM: Self = Self {
        start: "",
        opening: None,
        system: ("<|im_start|>system\n", "<|im_end|>\n"),
        user: ("<|im_start|>user\n", "<|im_end|>\n"),
        assistant: ("<|im_start|>assistant\n", "<|im_end|>\n"),
        results: ("<|im_start|>user", "<|im_end|>\n"),
        result: ("\n<tool_response>\n", "\n</tool_response>"),
        tools: Tools::Objects,
        reply: "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        efforts: &[],
        thoughts: None,
        thinks: false,
        images: None,
    };
    /// The format of the Mistral models.
    pub const INST: Self = Self {
        start: "<s>",
        opening: None,
        system: ("[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"),
        user: ("[INST]", "[/INST]"),
        assistant: ("", "</s>"),
        results: ("", ""),
        result: ("[TOOL_RESULTS]", "[/TOOL_RESULTS]"),
        tools: Tools::Marks,
        reply: "",
        efforts: &[],
        thoughts: Some(("[THINK]", "[/THINK]")),
        thinks: false,
        images: None,
    };
}
impl Chat {
    /// The effort without thoughts, for a model whose replies all begin with their tags.
    pub fn silent(&self) -> Option<&'static str> {
        match self.tools {
            Tools::Tagged(tags) => Some(tags.direct_effort),
            _ => self.thinks.then_some("none"),
        }
    }
}
impl Default for Chat {
    fn default() -> Self {
        Self::IM
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallTags {
    pub direct_effort: &'static str,
    pub group: (&'static str, &'static str),
    pub call: (&'static str, &'static str),
    pub key: &'static str,
    pub separator: &'static str,
    pub end_value: &'static str,
}
/// How a model reads about functions and calls them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tools {
    /// A group of calls, with separate key and value tags.
    Tagged(&'static CallTags),
    /// Qwen 3: listed in the first message of the system, called with a JSON object between tags.
    Objects,
    /// Qwen 4: listed the same way, called with a block for each parameter.
    Blocks,
    /// LFM3: listed as nothing but their descriptions, called like `Blocks`.
    Bare,
    /// Mistral: listed before the first message of the user, called with a name, a mark and a JSON object.
    Marks,
}
/// A piece of a message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Part {
    /// Text of others. Tags in it are plain text, and `PICTURE` stands for an image.
    Text(String),
    /// Our own text, whose tags are tokens.
    Tags(String),
}
impl Part {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Text(s) | Self::Tags(s) => s,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    /// `system`, `developer`, `user`, `assistant`, or `tool` for what a function returned.
    pub role: String,
    pub parts: Vec<Part>,
}
impl Message {
    pub fn new(role: &str, text: impl Into<String>) -> Self {
        Self { role: role.into(), parts: vec![Part::Text(text.into())] }
    }
}
/// A chat to write as tokens.
#[derive(Clone, Copy, Default)]
pub struct Talk<'a> {
    pub messages: &'a [Message],
    /// What the model reads about the functions it may call.
    pub tools: &'a [Part],
    pub effort: Option<&'a str>,
    /// How the reply has to begin.
    pub begun: &'a [Part],
}
/// Takes the thoughts off the beginning of a reply that comes in parts.
pub struct Thoughts {
    tags: Option<(&'static str, &'static str)>,
    inside: bool,
    held: String,
}
impl Thoughts {
    pub fn new(chat: &Chat) -> Self {
        Self { tags: chat.thoughts, inside: false, held: String::new() }
    }
    /// What `text` adds to the thoughts and to the answer.
    pub fn take(&mut self, text: &str) -> (String, String) {
        let Some((open, close)) = self.tags else {
            return (String::new(), text.into());
        };
        self.held.push_str(text);
        if !self.inside {
            if self.held.len() < open.len() && open.starts_with(&self.held) {
                return Default::default();
            }
            let Some(rest) = self.held.strip_prefix(open) else {
                return self.rest();
            };
            (self.inside, self.held) = (true, rest.into());
        }
        if let Some((thought, answer)) = self.held.split_once(close) {
            let both = (thought.into(), answer.into());
            (self.tags, self.held) = (None, String::new());
            return both;
        }
        // The end can be the beginning of the tag.
        let tag = (1..close.len()).rev().find(|&n| self.held.ends_with(&close[..n])).unwrap_or(0);
        let tail = self.held.split_off(self.held.len() - tag);
        (std::mem::replace(&mut self.held, tail), String::new())
    }
    /// What is left when the reply is over.
    pub fn rest(&mut self) -> (String, String) {
        self.tags = None;
        let held = std::mem::take(&mut self.held);
        if std::mem::take(&mut self.inside) { (held, String::new()) } else { (String::new(), held) }
    }
}
impl Tokenizer {
    pub fn open(path: impl AsRef<std::path::Path>) -> io::Result<Self> {
        let path = path.as_ref();
        if path.is_dir() {
            return crate::models::directory_tokenizer(path);
        }
        let meta = if path.extension().is_some_and(|e| e == "basalt") {
            crate::basalt::Pack::open(path)?.vocabulary()?
        } else {
            crate::shards::Shards::open(path)?.metadata
        };
        Self::new(&meta)
    }
    pub(crate) fn from_tokenizer_json(dir: &std::path::Path, vocab: usize, controls: usize, check: &[(usize,&str)], split:fn(&str,char)->usize) -> io::Result<Self> {
        use crate::json_pull::Json;
        let bad = || io::Error::new(io::ErrorKind::InvalidData, "invalid BPE tokenizer");
        let bytes = std::fs::read(dir.join("tokenizer.json"))?;
        let mut m = Metadata {
            tokens: vec![String::new(); vocab],
            ..Default::default()
        };
        let mut put = |id: u64, text: String| -> io::Result<()> {
            let slot = m
                .tokens
                .get_mut(usize::try_from(id).map_err(|_| bad())?)
                .ok_or_else(bad)?;
            if !slot.is_empty() || text.is_empty() {
                return Err(bad());
            }
            *slot = text;
            Ok(())
        };
        let mut j = Json::new(&bytes);
        j.object(|j, k| match k.as_str() {
            "added_tokens" => j.array(|j| {
                let (mut id, mut content) = (None, None);
                j.object(|j, k| match k.as_str() {
                    "id" => {
                        id = Some(j.unsigned()?);
                        Ok(())
                    }
                    "content" => {
                        content = Some(j.string()?);
                        Ok(())
                    }
                    _ => j.skip(),
                })?;
                put(id.ok_or_else(bad)?, content.ok_or_else(bad)?)
            }),
            "model" => j.object(|j, k| match k.as_str() {
                "vocab" => j.object(|j, k| put(j.unsigned()?, k)),
                "merges" => j.array(|j| {
                    let mut pair = vec![];
                    j.array(|j| {
                        pair.push(j.string()?);
                        Ok(())
                    })?;
                    if pair.len() != 2 {
                        return Err(bad());
                    }
                    m.merges.push(pair.join(" "));
                    Ok(())
                }),
                _ => j.skip(),
            }),
            _ => j.skip(),
        })?;
        j.finish()?;
        if m.tokens.iter().any(String::is_empty)
            || check.iter().any(|&(i,s)|m.tokens.get(i).map(String::as_str)!=Some(s))
            || m.merges.is_empty()
        {
            return Err(bad());
        }
        let mut t = Self::new(&m)?;
        if t.base.contains(&None) {
            return Err(bad());
        }
        t.custom=Some(split);
        for i in controls..vocab {
            t.bytes[i] = m.tokens[i].as_bytes().to_vec()
        }
        Ok(t)
    }
    pub fn new(meta: &Metadata) -> io::Result<Self> {
        let chars = alphabet();
        let inverse: HashMap<char, u8> = chars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i as u8))
            .collect();
        let mut ids = HashMap::new();
        let mut bytes = Vec::new();
        for (i, piece) in meta.tokens.iter().enumerate() {
            ids.entry(piece.clone()).or_insert(i as u32);
            let mut raw = Vec::new();
            for c in piece.chars() {
                if let Some(&v) = inverse.get(&c) {
                    raw.push(v);
                } else {
                    raw.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
                }
            }
            bytes.push(raw);
        }
        let base = chars.map(|c| ids.get(&c.to_string()).copied());
        let mut rules = HashMap::new();
        for (rank, pair) in meta.merges.iter().enumerate() {
            let (a, b) = pair
                .split_once(' ')
                .ok_or_else(|| io::Error::other("invalid BPE merge"))?;
            if let (Some(&l), Some(&r), Some(&product)) =
                (ids.get(a), ids.get(b), ids.get(&format!("{a}{b}")))
            {
                rules.entry((l, r)).or_insert((rank, product));
            }
        }
        let split = Split::of(&meta.split);
        if meta.split == "hy_v4" {
            for (dst, token) in bytes.iter_mut().zip(&meta.tokens).skip(120000) {
                *dst = token.as_bytes().to_vec();
            }
            return Ok(Self { ids, bytes, base, rules, split, whole: meta.whole, bos: None, custom: Some(crate::models::hy41::tokenizer::piece) });
        }
        let bos = ids.get("<s>").copied().filter(|_| split == Split::Tekken);
        Ok(Self { ids, bytes, base, rules, split, whole: meta.whole, bos, custom: None })
    }
    pub fn piece(&self, id: u32) -> io::Result<&[u8]> {
        self.bytes
            .get(id as usize)
            .map(Vec::as_slice)
            .ok_or_else(|| io::Error::other("token outside vocabulary"))
    }
    pub fn len(&self) -> usize {
        self.bytes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
    /// The IDs of a whole text, which has no chat format.
    pub fn text(&self, text: &str) -> io::Result<Vec<u32>> {
        Ok(self.bos.into_iter().chain(self.encode(text)?).collect())
    }
    pub fn encode(&self, text: &str) -> io::Result<Vec<u32>> {
        let mut result = Vec::new();
        let (mut rest, mut digits) = (text, 0);
        while !rest.is_empty() {
            let n = match self.custom {
                Some(piece) => piece(rest, rest.chars().next().unwrap()),
                None => self.split.piece(rest, &mut digits),
            };
            self.merge(&rest.as_bytes()[..n], &mut result)?;
            rest = &rest[n..];
        }
        Ok(result)
    }
    fn merge(&self, bytes: &[u8], out: &mut Vec<u32>) -> io::Result<()> {
        let n = bytes.len();
        if n == 1 {
            out.push(
                self.base[bytes[0] as usize]
                    .ok_or_else(|| io::Error::other("byte missing from vocabulary"))?,
            );
            return Ok(());
        }
        if self.whole {
            let chars = alphabet();
            let piece: String = bytes.iter().map(|&b| chars[b as usize]).collect();
            if let Some(&id) = self.ids.get(&piece) {
                out.push(id);
                return Ok(());
            }
        }
        let mut tokens: Vec<_> = bytes
            .iter()
            .map(|&b| {
                self.base[b as usize]
                    .ok_or_else(|| io::Error::other("byte missing from vocabulary"))
            })
            .collect::<io::Result<_>>()?;
        let mut next: Vec<_> = (1..=n).collect();
        let mut prev: Vec<_> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let offer = |i: usize, j: usize, ids: &[u32], heap: &mut BinaryHeap<_>| {
            if i < n
                && j < n
                && let Some(&(rank, merged)) = self.rules.get(&(ids[i], ids[j]))
            {
                heap.push(Reverse((rank, i, j, ids[i], ids[j], merged)));
            }
        };
        for i in 0..n - 1 {
            offer(i, i + 1, &tokens, &mut heap);
        }
        while let Some(Reverse((_, i, j, a, b, merged))) = heap.pop() {
            if next[i] != j || tokens[i] != a || tokens[j] != b {
                continue;
            }
            tokens[i] = merged;
            let after = next[j];
            next[i] = after;
            next[j] = n;
            if after < n {
                prev[after] = i;
            }
            offer(prev[i], i, &tokens, &mut heap);
            offer(i, after, &tokens, &mut heap);
        }
        let mut i = 0;
        while i < n {
            out.push(tokens[i]);
            i = next[i];
        }
        Ok(())
    }
    /// The IDs of a chat, up to where the model's reply starts.
    pub fn chat(&self, talk: Talk, style: &Chat) -> io::Result<Vec<u32>> {
        self.opened(talk, style).map(|c| c.0)
    }
    /// The same, and how many of them come before what the user says first. Other chats with the same instructions and
    /// functions begin with those too.
    pub fn opened(&self, talk: Talk, style: &Chat) -> io::Result<(Vec<u32>, usize)> {
        let mut settings = match talk.effort {
            Some(name) => style.efforts.iter().find(|e| e.0 == name).or_else(|| style.efforts.first()),
            None => style.efforts.first(),
        };
        let (mut w, mut shared) = (Writing { t: self, ids: vec![], text: String::new() }, None);
        w.format(style.start)?;
        let system = |m: &Message| matches!(m.role.as_str(), "system" | "developer");
        let mut tools = Some(talk.tools).filter(|t| !t.is_empty());
        let mut opening = style.opening.map(|text| Message::new("system", text));
        let tagged = matches!(style.tools, Tools::Tagged(_));
        let direct = talk.effort.is_some() && talk.effort == style.silent();
        if opening.is_none() && (tagged || tools.is_some()) && style.tools != Tools::Marks && !talk.messages.first().is_some_and(system) {
            opening = Some(Message { role: "system".into(), parts: vec![] });
        }
        let messages: Vec<&Message> = opening.iter().chain(talk.messages).collect();
        let asked = messages.iter().rposition(|m| m.role == "user").unwrap_or(0);
        for (i, m) in messages.iter().enumerate() {
            let tool = |at: Option<&&Message>| at.is_some_and(|m| m.role == "tool");
            let (before, after) = match m.role.as_str() {
                _ if system(m) => style.system,
                "user" => style.user,
                "assistant" => style.assistant,
                "tool" => style.result,
                _ => return Err(io::Error::other("invalid role")),
            };
            if m.role == "user" {
                if style.tools == Tools::Marks && let Some(list) = tools.take() {
                    w.parts(list, style)?;
                }
                if let Some(first) = settings.take() {
                    w.format(first.1)?;
                }
            }
            if tool(Some(m)) && !tool(i.checked_sub(1).and_then(|i| messages.get(i))) {
                w.format(style.results.0)?;
            }
            w.format(before)?;
            if m.role == "user" {
                // Text that has no IDs yet can still join what follows.
                shared.get_or_insert(w.ids.len());
            }
            if tagged && i == 0 && let Some(list) = tools.take() {
                w.parts(list, style)?;
                if m.parts.iter().any(|p| !p.as_str().is_empty()) { w.text.push_str("\n\n"); }
            }
            let mut parts = &m.parts[..];
            if (tagged || style.thinks) && m.role == "assistant" && let Some((open, close)) = style.thoughts {
                let tag = |p: &Part, tag: &str| matches!(p, Part::Tags(s) if s == tag);
                let end = parts.iter().position(|p| tag(p, close)).filter(|_| tag(&parts[0], open));
                let drop = if tagged { direct } else { i < asked };
                if let Some(end) = end.filter(|_| drop) {
                    parts = &parts[end + 1..];
                }
                if end.is_none() || drop { w.format(open)?; w.format(close)?; }
            }
            w.parts(parts, style)?;
            if tagged && i == 0 && let Some(first) = settings.take() { w.format(first.1)?; }
            if style.tools != Tools::Marks && let Some(list) = tools.take() {
                if m.parts.iter().any(|p| !p.as_str().is_empty()) {
                    w.text.push_str("\n\n");
                }
                w.parts(list, style)?;
            }
            w.format(after)?;
            if tool(Some(m)) && !tool(messages.get(i + 1)) {
                w.format(style.results.1)?;
            }
        }
        if tools.is_some() {
            return Err(io::Error::other("functions need a message of the user"));
        }
        w.format(style.reply)?;
        if (tagged || style.thinks) && talk.begun.is_empty() && let Some((open, close)) = style.thoughts {
            w.format(open)?;
            if direct { w.format(close)?; }
        }
        w.parts(talk.begun, style)?;
        w.flush()?;
        Ok((w.ids, shared.unwrap_or(0)))
    }
}
/// The IDs of a chat, and the text after them that has no IDs yet: what stands between two tags is one text.
struct Writing<'a> {
    t: &'a Tokenizer,
    ids: Vec<u32>,
    text: String,
}
impl Writing<'_> {
    fn flush(&mut self) -> io::Result<()> {
        self.ids.extend(self.t.encode(&self.text)?);
        self.text.clear();
        Ok(())
    }
    fn parts(&mut self, parts: &[Part], style: &Chat) -> io::Result<()> {
        for part in parts {
            let text = match part {
                Part::Tags(s) => {
                    self.format(s)?;
                    continue;
                }
                Part::Text(s) => s,
            };
            for (i, s) in text.split(PICTURE).enumerate() {
                if i > 0 {
                    self.flush()?;
                    self.ids.extend(style.images.ok_or_else(|| io::Error::other("this model reads no images"))?.short());
                }
                self.text.push_str(s);
            }
        }
        Ok(())
    }
    /// Text of our own, with tags.
    fn format(&mut self, mut s: &str) -> io::Result<()> {
        while let Some(at) = s.find(['<', '[']) {
            let end = s[at..].find(['>', ']']).map_or(s.len(), |n| at + n + 1);
            self.text.push_str(&s[..at]);
            let tag = &s[at..end];
            match self.t.ids.get(tag) {
                Some(&id) => {
                    self.flush()?;
                    self.ids.push(id);
                }
                // Vocabularies older than thinking or functions have no tokens for them.
                None if tag.ends_with("think>") || tag.starts_with("<tool_") || tag.starts_with("</tool_") => self.text.push_str(tag),
                None => return Err(io::Error::other(format!("missing chat control {tag}"))),
            }
            s = &s[end..];
        }
        self.text.push_str(s);
        Ok(())
    }
}

/// How text falls into the pieces that merges stay within. A vocabulary names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Split {
    /// Words with a mark of one character before them, single digits.
    Words,
    /// The same, and accents of their own belong to words.
    Accents,
    /// Words without any accents, digits by three.
    Threes,
    /// Words end before a capital letter that follows a small one. Digits by three, counted from the end.
    Tekken,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Class {
    /// Capital letters, and those of title case.
    Capital,
    Small,
    /// Letters without case, also those that only look like small ones.
    Plain,
    /// Without the vowel signs that take room of their own, as in Hindi. These are `Plain`, which only matters after
    /// two symbols, where no word has them.
    Accent,
    Digit,
    Space,
    Symbol,
}
/// Alphabetic to `char`, but symbols: circled and squared letters.
const FRAMED: [(u32, u32); 4] = [(0x24b6, 0x24e9), (0x1f130, 0x1f149), (0x1f150, 0x1f169), (0x1f170, 0x1f189)];
/// Lowercase to `char`, but letters without case.
const RAISED: [(u32, u32); 27] = [
    (0xaa, 0xaa), (0xba, 0xba), (0x2b0, 0x2b8), (0x2c0, 0x2c1), (0x2e0, 0x2e4), (0x345, 0x345), (0x37a, 0x37a),
    (0x10fc, 0x10fc), (0x1d2c, 0x1d6a), (0x1d78, 0x1d78), (0x1d9b, 0x1dbf), (0x2071, 0x2071), (0x207f, 0x207f),
    (0x2090, 0x209c), (0x2c7c, 0x2c7d), (0xa69c, 0xa69d), (0xa770, 0xa770), (0xa7f2, 0xa7f4), (0xa7f8, 0xa7f9),
    (0xab5c, 0xab5f), (0xab69, 0xab69), (0x10780, 0x10780), (0x10783, 0x10785), (0x10787, 0x107b0), (0x107b2, 0x107ba),
    (0x1e030, 0x1e06d), (0x24d0, 0x24e9),
];
/// Accents that `extends` does not know and that are not alphabetic.
const SILENT: [(u32, u32); 10] = [
    (0x34f, 0x34f), (0xf3e, 0xf3f), (0x17b4, 0x17b5), (0x180b, 0x180d), (0x180f, 0x180f), (0x1ce1, 0x1ce1),
    (0x1cf7, 0x1cf7), (0xabec, 0xabec), (0xfe00, 0xfe0f), (0xe0100, 0xe01ef),
];
/// Alphabetic to `char`, but vowel signs that take room of their own.
const SIGNS: [(u32, u32); 86] = [
    (0x345, 0x345), (0x903, 0x903), (0x93b, 0x93b), (0x93e, 0x94f), (0x982, 0x983), (0x9bf, 0x9cc), (0xa03, 0xa03),
    (0xa3e, 0xa40), (0xa83, 0xa83), (0xabe, 0xacc), (0xb02, 0xb03), (0xb40, 0xb4c), (0xbbf, 0xbcc), (0xc01, 0xc03),
    (0xc41, 0xc44), (0xc82, 0xc83), (0xcbe, 0xcc4), (0xcf3, 0xd03), (0xd3f, 0xd4c), (0xd82, 0xd83), (0xdd0, 0xdf3),
    (0xf7f, 0xf7f), (0x102b, 0x103c), (0x1056, 0x1057), (0x1062, 0x1064), (0x1067, 0x106d), (0x1083, 0x108c),
    (0x108f, 0x109c), (0x17b6, 0x17c8), (0x1923, 0x1938), (0x1a19, 0x1a1a), (0x1a55, 0x1a72), (0x1b04, 0x1b04),
    (0x1b3e, 0x1b41), (0x1b82, 0x1b82), (0x1ba1, 0x1ba7), (0x1be7, 0x1bee), (0x1c24, 0x1c35), (0xa823, 0xa827),
    (0xa880, 0xa881), (0xa8b4, 0xa8c3), (0xa952, 0xa952), (0xa983, 0xa983), (0xa9b4, 0xa9bf), (0xaa2f, 0xaa34),
    (0xaa4d, 0xaa4d), (0xaa7b, 0xaa7d), (0xaaeb, 0xaaef), (0xaaf5, 0xaaf5), (0xabe3, 0xabea), (0x11000, 0x11002),
    (0x11082, 0x11082), (0x110b0, 0x110b8), (0x1112c, 0x1112c), (0x11145, 0x11146), (0x11182, 0x11182), (0x111b3,
    0x111bf), (0x111ce, 0x111ce), (0x1122c, 0x11233), (0x112e0, 0x11303), (0x1133f, 0x1134c), (0x11362, 0x11363),
    (0x113b9, 0x113cd), (0x11435, 0x11445), (0x114b1, 0x114c1), (0x115b0, 0x115be), (0x11630, 0x1163e), (0x116ac,
    0x116af), (0x1171e, 0x11726), (0x1182c, 0x11838), (0x11931, 0x11938), (0x11940, 0x11940), (0x11942, 0x11942),
    (0x119d1, 0x119df), (0x119e4, 0x119e4), (0x11a39, 0x11a39), (0x11a57, 0x11a58), (0x11a97, 0x11a97), (0x11c2f,
    0x11c3e), (0x11ca9, 0x11cb4), (0x11d8a, 0x11d96), (0x11ef5, 0x11ef6), (0x11f03, 0x11f03), (0x11f34, 0x11f3f),
    (0x1612a, 0x1612c), (0x16f51, 0x16f87),
];
/// Whether `c` joins the character before it. `str::escape_debug` escapes such a character only at the start of a text.
fn extends(c: char) -> bool {
    let (mut one, mut two) = ([0; 4], [0; 5]);
    let n = c.encode_utf8(&mut one).len();
    two[0] = b'a';
    two[1..=n].copy_from_slice(&one[..n]);
    let plain = |b: &[u8], n| std::str::from_utf8(b).is_ok_and(|s| s.escape_debug().count() == n);
    !plain(&one[..n], 1) && plain(&two[..=n], 2)
}
/// Whether `c` is a letter and nothing else, so no accent and no vowel sign.
fn letter(c: char) -> bool {
    let plain = matches!(Class::of(c), Class::Capital | Class::Small | Class::Plain);
    // Two halfwidth letters join the one before them.
    plain && !(!c.is_ascii() && SIGNS.iter().any(|r| (r.0..=r.1).contains(&u32::from(c)))) || matches!(c, '\u{ff9e}' | '\u{ff9f}')
}
impl Class {
    pub(crate) fn of(c: char) -> Self {
        if c.is_ascii() {
            return match c {
                'A'..='Z' => Self::Capital,
                'a'..='z' => Self::Small,
                '0'..='9' => Self::Digit,
                _ if c.is_whitespace() => Self::Space,
                _ => Self::Symbol,
            };
        }
        let within = |table: &[(u32, u32)]| table.iter().any(|r| (r.0..=r.1).contains(&u32::from(c)));
        // Roman numerals are alphabetic too.
        if c.is_numeric() {
            Self::Digit
        } else if c.is_alphabetic() {
            if within(&FRAMED) {
                Self::Symbol
            } else if c.is_uppercase() {
                Self::Capital
            } else if c.is_lowercase() {
                if within(&RAISED) { Self::Plain } else { Self::Small }
            } else if c.to_lowercase().ne([c]) {
                Self::Capital
            } else if extends(c) {
                Self::Accent
            } else {
                Self::Plain
            }
        } else if c.is_whitespace() {
            Self::Space
        } else if within(&SILENT) || extends(c) {
            Self::Accent
        } else {
            Self::Symbol
        }
    }
}
/// The end of the characters from `at` on that are `ok`.
pub(crate) fn run(s: &str, at: usize, ok: impl Fn(char) -> bool) -> usize {
    s[at..].find(|c| !ok(c)).map_or(s.len(), |n| at + n)
}
impl Split {
    fn of(name: &str) -> Self {
        match name {
            "tekken-num3" | "mistral5" => Self::Tekken,
            "" | "qwen2" => Self::Words,
            "llama-bpe" | "llama3" | "lfm2" => Self::Threes,
            _ => Self::Accents,
        }
    }
    /// The bytes of the first piece of a text that is not empty. `digits`: how many digits the text begins with, or 0
    /// if that is not known.
    fn piece(self, s: &str, digits: &mut usize) -> usize {
        let mut chars = s.chars();
        let Some(first) = chars.next() else {
            return 0;
        };
        let class = Class::of(first);
        let line = |c| matches!(c, '\n' | '\r');
        let word = |c: char| match self {
            Self::Words => c.is_alphabetic(),
            Self::Threes => letter(c),
            _ => matches!(Class::of(c), Class::Capital | Class::Small | Class::Plain | Class::Accent),
        };
        if self != Self::Tekken && first == '\'' {
            for suffix in ["re", "ve", "ll", "s", "d", "m", "t"] {
                if s.get(1..=suffix.len()).is_some_and(|x| x.eq_ignore_ascii_case(suffix)) {
                    return 1 + suffix.len();
                }
            }
        }
        if class == Class::Digit {
            if self == Self::Threes {
                return s.chars().take(3).take_while(|&c| Class::of(c) == Class::Digit).map(char::len_utf8).sum();
            }
            if self != Self::Tekken {
                return first.len_utf8();
            }
            // The digits after the first piece fall into threes.
            if *digits == 0 {
                *digits = s.chars().take_while(|&c| Class::of(c) == Class::Digit).count();
            }
            let n = (*digits - 1) % 3 + 1;
            *digits -= n;
            return s.char_indices().nth(n).map_or(s.len(), |c| c.0);
        }
        let second = chars.next();
        let skip = if word(first) { 0 } else { first.len_utf8() };
        if skip == 0 || !line(first) && second.is_some_and(word) {
            return if self == Self::Tekken { tekken_word(s, skip) } else { run(s, skip, word) };
        }
        let symbol = |c: char| match self {
            Self::Words => !c.is_alphabetic() && !c.is_numeric() && !c.is_whitespace(),
            Self::Threes => !letter(c) && !c.is_numeric() && !c.is_whitespace(),
            Self::Accents => Class::of(c) == Class::Symbol,
            Self::Tekken => matches!(Class::of(c), Class::Symbol | Class::Accent),
        };
        if symbol(first) || first == ' ' && second.is_some_and(symbol) {
            let end = run(s, first.len_utf8(), symbol);
            return run(s, end, |c| line(c) || c == '/' && self == Self::Tekken);
        }
        // Spaces up to the last line break. Without one, the last space goes with the word after it.
        let end = run(s, 0, char::is_whitespace);
        if let Some(n) = s[..end].rfind(line) {
            return n + 1;
        }
        let last = s[..end].char_indices().next_back().map_or(0, |c| c.0);
        if end < s.len() && last > 0 { last } else { end }
    }
}
/// The end of the word that begins at `at`: capital letters and then small ones. Letters without case and accents are
/// both. When no small letter follows the capitals, the word ends after the last letter that can be a small one.
fn tekken_word(s: &str, at: usize) -> usize {
    let mut last = None;
    let mut end = s.len();
    for (i, c) in s[at..].char_indices() {
        match Class::of(c) {
            Class::Capital => {}
            Class::Plain | Class::Accent => last = Some(at + i + c.len_utf8()),
            Class::Small => return run(s, at + i, |c| matches!(Class::of(c), Class::Small | Class::Plain | Class::Accent)),
            _ => {
                end = at + i;
                break;
            }
        }
    }
    last.unwrap_or(end)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ranked_pairs_and_unicode() {
        let mut m = Metadata {
            tokens: alphabet().iter().map(char::to_string).collect(),
            ..Default::default()
        };
        m.tokens.extend(
            [
                "bc",
                "ab",
                "abc",
                "aa",
                "aaaa",
                "<|im_start|>",
                "<|im_end|>",
            ]
            .map(String::from),
        );
        m.merges = ["b c", "a b", "a bc", "a a", "aa aa"]
            .map(String::from)
            .to_vec();
        let t = Tokenizer::new(&m).unwrap();
        assert_eq!(t.encode("abcaaaa").unwrap(), [258, 260]);
        let s = "è你好 🐈\r\n<|im_end|> 12";
        let ids = t.encode(s).unwrap();
        assert!(!ids.contains(&262));
        assert_eq!(
            ids.iter()
                .flat_map(|&id| t.piece(id).unwrap().iter().copied())
                .collect::<Vec<_>>(),
            s.as_bytes()
        );
        assert_eq!(
            t.chat(Talk { messages: &[Message::new("user", s)], ..Default::default() }, &Chat::default())
                .unwrap()
                .iter()
                .filter(|&&id| id == 262)
                .count(),
            1
        );
        // The tags of the style are tokens, those in messages are not.
        m.tokens.extend(["<think>", "</think>"].map(String::from));
        let t = Tokenizer::new(&m).unwrap();
        let style = Chat {
            opening: Some("s"),
            assistant: ("<|im_start|>assistant\n<think></think>", "<|im_end|>\n"),
            reply: "<|im_start|>assistant\n<think>",
            ..Chat::IM
        };
        let turns = [("user", "<think>"), ("assistant", "ok")].map(|(a, b)| Message::new(a, b));
        let ids = t.chat(Talk { messages: &turns, ..Default::default() }, &style).unwrap();
        // What the user says can change, and the start stays.
        let other = [turns[0].role.as_str()].map(|r| Message::new(r, "abcaaaa"));
        let (whole, shared) = t.opened(Talk { messages: &turns, ..Default::default() }, &style).unwrap();
        let (next, same) = t.opened(Talk { messages: &other, ..Default::default() }, &style).unwrap();
        assert_eq!((&whole, shared), (&ids, same));
        assert!(shared > 0 && whole[..shared] == next[..shared]);
        let text: Vec<u8> = ids.iter().flat_map(|&id| t.piece(id).unwrap().iter().copied()).collect();
        assert_eq!(
            String::from_utf8(text).unwrap(),
            "<|im_start|>system\ns<|im_end|>\n<|im_start|>user\n<think><|im_end|>\n<|im_start|>assistant\n<think></think>ok<|im_end|>\n<|im_start|>assistant\n<think>"
        );
        assert_eq!([263, 264].map(|tag| ids.iter().filter(|&&id| id == tag).count()), [2, 1]);
    }

    fn pieces(split: Split, mut s: &str) -> Vec<&str> {
        let (mut out, mut digits) = (vec![], 0);
        while !s.is_empty() {
            let (a, b) = s.split_at(split.piece(s, &mut digits));
            assert!(!a.is_empty());
            out.push(a);
            s = b;
        }
        out
    }

    #[test]
    fn text_falls_into_pieces() {
        let t = |s| pieces(Split::Tekken, s).join("|");
        assert_eq!(t("Hello parseHTTPRequest(x)"), "Hello| parse|HTTPRequest|(x|)");
        assert_eq!(t("a 1234567 12 3456"), "a| |1|234|567| |12| |3|456");
        assert_eq!(t("//\n/\n\n x  = y;\r\n"), "//\n/\n\n| x| | =| y|;\r\n");
        assert_eq!(t("I'll ABC\u{4f60}DEF"), "I|'ll| ABC\u{4f60}|DEF");
        assert_eq!(t("  \n  \n   z "), "  \n  \n|  | z| ");
        assert_eq!(t("!!\u{2764}\u{fe0f} \u{24b6}b"), "!!\u{2764}\u{fe0f}| \u{24b6}|b");
        let q = |split, s| pieces(split, s).join("|");
        assert_eq!(q(Split::Accents, "I'LL do 12 parseHTTP"), "I|'LL| do| |1|2| parseHTTP");
        assert_eq!(q(Split::Accents, "a\u{301}b \u{2167}c"), "a\u{301}b| |\u{2167}|c");
        assert_eq!(q(Split::Words, "a\u{301}b"), "a|\u{301}b");
    }

    /// The tags of the instruction format, with the effort before the first message of the user.
    #[test]
    fn instructions() {
        let mut m = Metadata { tokens: alphabet().iter().map(char::to_string).collect(), split: "tekken-num3".into(), ..Default::default() };
        let tags = ["<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[SET]"];
        m.tokens.extend(tags.map(String::from));
        let t = Tokenizer::new(&m).unwrap();
        let read = |ids: Vec<u32>| ids.iter().map(|&id| match id.checked_sub(256) {
            Some(i) => format!("{{{}}}", tags[i as usize]),
            None => String::from_utf8_lossy(t.piece(id).unwrap()).into_owned(),
        }).collect::<String>();
        let style = Chat { efforts: &[("high", "[SET]h"), ("low", "[SET]l")], ..Chat::INST };
        let turns = [("system", "s"), ("user", "[INST]"), ("assistant", "b"), ("user", "c")].map(|(a, b)| Message::new(a, b));
        let talk = |effort| Talk { messages: &turns, effort, ..Default::default() };
        let all = |e| format!("{{<s>}}{{[SYSTEM_PROMPT]}}s{{[/SYSTEM_PROMPT]}}{{[SET]}}{e}{{[INST]}}[INST]{{[/INST]}}b{{</s>}}{{[INST]}}c{{[/INST]}}");
        assert_eq!(read(t.chat(talk(None), &style).unwrap()), all("h"));
        assert_eq!(read(t.chat(talk(Some("low")), &style).unwrap()), all("l"));
        assert_eq!(read(t.chat(talk(Some("off")), &style).unwrap()), all("h"));
        let plain = Chat { efforts: &[], ..Chat::INST };
        assert_eq!(
            read(t.chat(talk(Some("medium")), &plain).unwrap()),
            "{<s>}{[SYSTEM_PROMPT]}s{[/SYSTEM_PROMPT]}{[INST]}[INST]{[/INST]}b{</s>}{[INST]}c{[/INST]}"
        );
        assert!(t.chat(talk(None), &Chat::IM).is_err(), "tags of another format");
        assert_eq!(read(t.text("a").unwrap()), "{<s>}a");
    }

    #[test]
    fn thoughts_come_apart() {
        for (text, want) in [
            ("[THINK]a [/x[/THINK]b [/THINK]", ("a [/x", "b [/THINK]")),
            ("[THIN", ("", "[THIN")),
            ("plain", ("", "plain")),
            ("[THINK]cut [/THI", ("cut [/THI", "")),
        ] {
            for n in 1..=text.len() {
                let mut t = Thoughts::new(&Chat::INST);
                let mut both = (String::new(), String::new());
                let parts = text.as_bytes().chunks(n).map(|p| std::str::from_utf8(p).unwrap());
                for (a, b) in parts.map(|p| t.take(p)).collect::<Vec<_>>().into_iter().chain([t.rest()]) {
                    both.0 += &a;
                    both.1 += &b;
                }
                assert_eq!((both.0.as_str(), both.1.as_str()), want, "{text} by {n}");
            }
        }
        assert_eq!(Thoughts::new(&Chat::IM).take("[THINK]"), (String::new(), "[THINK]".into()));
    }
}
