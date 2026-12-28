//! Text inference over a bounded HTTP/1.1 server. No external runtime or crates.
mod host;
mod json;
mod metrics;
#[cfg_attr(not(unix), allow(dead_code))] // Its sessions need Unix sockets.
mod oecp;
mod output;
mod tools;
mod wire;
use crate::{
    engine::{Model, session::Facts, shelf::Limits},
    generation::{Finish, Pending},
    gpu::Sampling,
    tokenizer::{Chat, Message, PICTURE, Part, Talk, Thoughts, Tokenizer},
    vision::view::{Cutter, lay},
};
pub use host::{Host, See, reply};
pub use oecp::About;
use host::{Ask, Call, Heard, Speaker};
use json::{J, obj};
use std::{
    hash::{DefaultHasher, Hash, Hasher},
    io,
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, RecvTimeoutError, Sender},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use wire::Reply;
/// Replies that may wait for a sequence.
const QUEUE: u64 = 128;
type Result<T> = std::result::Result<T, Fault>;
fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
#[derive(Debug)]
struct Fault {
    status: u16,
    message: String,
}
impl Fault {
    fn new(status: u16, message: &str) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
    fn closed() -> Self {
        Self::new(0, "disconnected")
    }
    fn bad(msg: &str) -> Self {
        Self::new(400, msg)
    }
    fn server(e: io::Error) -> Self {
        eprintln!("Inference error: {e}");
        Self::new(500, "inference failed")
    }
    fn json(&self) -> J {
        let (kind, code) = match self.status {
            401 => ("authentication_error", "invalid_api_key"),
            404 => ("invalid_request_error", "not_found"),
            429 => ("rate_limit_error", "rate_limit_exceeded"),
            500 => ("server_error", "internal_error"),
            502 => ("server_error", "invalid_model_output"),
            _ => ("invalid_request_error", "invalid_request"),
        };
        obj!("error"=>obj!("message"=>self.message.as_str(),"type"=>kind,"param"=>J::Null,"code"=>code))
    }
}
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Chat,
    Completion,
    Response,
}
/// What the threads that serve connections know: how to turn a request into replies, and where to ask for them.
struct Front {
    tokenizer: Arc<Tokenizer>,
    chat: Chat,
    /// Present if the model reads images.
    cutter: Option<Cutter>,
    context: usize,
    /// The most tokens of a reply in a chat, if the request does not say.
    unasked: usize,
    name: String,
    metrics: metrics::Metrics,
    calls: Sender<Call>,
}
/// Serves until the process ends. `eyes`: what a model needs to read images. Every one of `models` works on one reply at a time, all of them in the same passes. `key`: what clients must send, if anything. `limits`: for the texts that wait outside of VRAM. `about`: what else other programs may ask.
pub fn serve<M: Host>(mut models: Vec<M>, tokenizer: Tokenizer, chat: Chat, name: String, addr: SocketAddr, eyes: Option<(Cutter, See<M>)>, key: Option<String>, limits: Limits, about: About) -> io::Result<()> {
    if name.is_empty() || !name.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-/".contains(&c)) {
        return Err(io::Error::other("invalid model name"));
    }
    if tokenizer.is_empty() {
        return Err(io::Error::other("model lacks vocabulary"));
    }
    let context = models.first().map(Model::ctx).ok_or_else(|| io::Error::other("no sequence to serve with"))?;
    let unasked = models.first().map_or(0, Host::unasked);
    let profile = about.profile;
    let card = card(&mut models, &tokenizer, name.clone(), context, addr, about)?;
    let (calls, inbox) = mpsc::channel();
    let (cutter, see) = eyes.unzip();
    let front = Front { tokenizer: Arc::new(tokenizer), chat, cutter, context, unasked, name, metrics: Default::default(), calls };
    let metrics = front.metrics.clone();
    wire::listen(front, addr, key, card)?;
    metrics.clone().report(profile);
    host::run(models, inbox, &metrics, see, limits);
    Ok(())
}
/// What other programs get to know of the model.
fn card<M: Host>(models: &mut [M], tokenizer: &Tokenizer, name: String, context: usize, addr: SocketAddr, about: About) -> io::Result<oecp::Card> {
    let (texts, probe) = (models.len(), oecp::probe(tokenizer)?);
    let model = models.first_mut().ok_or_else(|| io::Error::other("no sequence to serve with"))?;
    let (mut width, mut facts) = (1, Facts::default());
    if let Some(s) = model.session() {
        facts = s.facts()?;
    } else {
        facts.vocab = tokenizer.len();
        facts.ends = (0..facts.vocab as u32).filter(|&id| model.ends(id)).collect();
        if about.socket.is_some() {
            return Err(io::Error::other("this model has no sessions, so --oecp-socket does not work"));
        }
    }
    if about.socket.is_some() {
        if texts < 2 {
            return Err(io::Error::other("--oecp-socket needs --parallel 2 or more: one text always stays for requests"));
        }
        let mut sample = oecp::sample(tokenizer)?;
        sample.truncate(context);
        if model.room(sample.len())? {
            width = model.session().map_or(Ok(1), |s| s.calibrate(&sample))?;
        }
    }
    let print = oecp::fingerprint(facts.vocab, &facts.ends, &probe);
    Ok(oecp::Card { about, facts, name, context, addr, width, probe, print })
}
fn boolean(j: &J) -> Result<bool> {
    match j {
        J::Null => Ok(false),
        J::Bool(v) => Ok(*v),
        _ => Err(Fault::bad("expected a boolean")),
    }
}
fn number<T: std::str::FromStr>(j: &J, default: T) -> Result<T> {
    if j.null() {
        Ok(default)
    } else {
        j.number()
            .ok_or_else(|| Fault::bad("invalid numeric parameter"))
    }
}
/// The bytes of base64 text. None if it is something else.
fn unbase64(text: &str) -> Option<Vec<u8>> {
    let text = text.trim_end_matches('=').as_bytes();
    let digit = |c: u8| Some(u32::from(match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' => 62,
        b'/' => 63,
        _ => return None,
    }));
    let mut out = Vec::with_capacity(text.len() / 4 * 3 + 2);
    for part in text.chunks(4) {
        let bits = part.iter().try_fold(0, |bits, &c| Some(bits << 6 | digit(c)?))? << (6 * (4 - part.len()));
        // One digit alone is no byte.
        out.extend_from_slice(&bits.to_be_bytes()[1..].get(..part.len() - 1).filter(|b| !b.is_empty())?);
    }
    Some(out)
}
/// Messages that a request may always have. No context has room for more of them than tokens.
const MESSAGES: usize = 1024;
/// The most images of a request.
const IMAGES: usize = 32;
/// The text of a message, where `PICTURE` stands for each image. Their files go to `images`.
fn content(j: &J, images: &mut Vec<Vec<u8>>) -> Result<String> {
    let plain = |s: &str| if s.contains(PICTURE) { Err(Fault::bad("text with a character that no text may have")) } else { Ok(s.to_owned()) };
    let parts = match j {
        J::Text(s) => return plain(s),
        J::Array(parts) => parts,
        _ => return Err(Fault::bad("expected text content")),
    };
    let mut out = String::new();
    for p in parts {
        let url = match p.get("type").text() {
            Some("text" | "input_text" | "output_text") => {
                out.push_str(&plain(p.get("text").text().ok_or_else(|| Fault::bad("missing text"))?)?);
                continue;
            }
            Some("image_url") => p.get("image_url").get("url"),
            Some("input_image") => p.get("image_url"),
            _ => return Err(Fault::bad("only text and images are supported")),
        };
        // The server gets nothing from other computers on behalf of a client.
        let data = url.text().and_then(|u| u.strip_prefix("data:")).and_then(|u| u.split_once(";base64,"));
        let file = data.and_then(|(_, data)| unbase64(data)).ok_or_else(|| Fault::bad("images must be data URLs in base64"))?;
        if images.len() == IMAGES {
            return Err(Fault::bad("too many images"));
        }
        images.push(file);
        out.push(PICTURE);
    }
    Ok(out)
}
/// The messages of a request as `chat` writes them, and the files of their images.
fn messages(j: &J, kind: Kind, chat: &Chat, most: usize) -> Result<(Vec<Message>, Vec<Vec<u8>>)> {
    let mut images = vec![];
    let mut out: Vec<Message> = vec![];
    let list = if kind == Kind::Response {
        if !j.get("instructions").null() {
            out.push(Message::new("system", content(j.get("instructions"), &mut images)?));
        }
        if j.get("input").text().is_some() {
            out.push(Message::new("user", content(j.get("input"), &mut images)?));
            return Ok((out, images));
        }
        j.get("input")
    } else {
        j.get("messages")
    };
    let J::Array(items) = list else {
        return Err(Fault::bad("expected a messages array"));
    };
    if items.is_empty() || items.len() > most {
        return Err(Fault::bad(&format!("expected 1 to {most} messages")));
    }
    // The IDs of the last calls, and the place among them of each result since.
    let (mut ids, mut order): (Vec<&str>, Vec<Option<usize>>) = (vec![], vec![]);
    for item in items {
        // Responses have calls and results as items of their own.
        let (role, body, id) = match item.get("type").text().filter(|_| kind == Kind::Response) {
            Some("function_call") => ("assistant", &J::Null, "call_id"),
            Some("function_call_output") => ("tool", item.get("output"), "call_id"),
            _ => (item.get("role").text().ok_or_else(|| Fault::bad("missing role"))?, item.get("content"), "tool_call_id"),
        };
        if role != "tool" {
            settle(&mut out, &mut order);
        }
        match role {
            "tool" => {
                out.push(Message::new(role, content(body, &mut images)?));
                order.push(item.get(id).text().and_then(|id| ids.iter().position(|x| *x == id)));
            }
            "assistant" if body.null() && kind == Kind::Response => {
                // What the model said before a call, and its other calls, are one message.
                if out.last().is_none_or(|m| m.role != role) {
                    out.push(Message { role: role.into(), parts: vec![] });
                    ids.clear();
                }
                let parts = out.last_mut().map(|m| &mut m.parts).ok_or_else(|| Fault::bad("invalid role"))?;
                parts.extend(tools::history(chat.tools, parts.iter().any(|p| !p.as_str().is_empty()), [item].into_iter())?);
                ids.extend(item.get(id).text());
            }
            "assistant" => {
                let calls = match item.get("tool_calls") {
                    J::Null => &[][..],
                    J::Array(calls) => calls,
                    _ => return Err(Fault::bad("invalid tool_calls")),
                };
                let mut m = Message { role: role.into(), parts: vec![] };
                if let (Some((open, close)), Some(thoughts)) = (chat.thoughts, item.get("reasoning_content").text().filter(|t| !t.is_empty())) {
                    m.parts.extend([Part::Tags(open.into()), Part::Text(thoughts.replace(PICTURE, "")), Part::Tags(close.into())]);
                }
                let text = if body.null() && !calls.is_empty() { String::new() } else { content(body, &mut images)? };
                let said = !text.is_empty();
                m.parts.push(Part::Text(text));
                m.parts.extend(tools::history(chat.tools, said, calls.iter().map(|c| c.get("function")))?);
                out.push(m);
                ids = calls.iter().filter_map(|c| c.get("id").text()).collect();
            }
            "user" | "developer" | "system" => out.push(Message::new(role, content(body, &mut images)?)),
            _ => return Err(Fault::bad("invalid role")),
        }
    }
    settle(&mut out, &mut order);
    Ok((out, images))
}
/// Puts the results at the end of `messages` in the order of their calls, since models read no IDs. They stay as they are
/// if a call is unknown, or if there are images, whose files have an order too.
fn settle(messages: &mut [Message], order: &mut Vec<Option<usize>>) {
    let order = std::mem::take(order);
    let at = messages.len() - order.len();
    let results = &mut messages[at..];
    let Some(order) = order.into_iter().collect::<Option<Vec<_>>>() else { return };
    if results.iter().flat_map(|m| &m.parts).any(|p| p.as_str().contains(PICTURE)) {
        return;
    }
    let mut sorted: Vec<_> = order.into_iter().zip(results.iter().cloned()).collect();
    sorted.sort_by_key(|r| r.0);
    for (to, (_, m)) in results.iter_mut().zip(sorted) {
        *to = m;
    }
}
fn stops(j: &J) -> Result<Vec<String>> {
    let list = match j {
        J::Null => return Ok(vec![]),
        J::Text(_) => std::slice::from_ref(j),
        J::Array(v) if v.len() <= 4 => v,
        _ => return Err(Fault::bad("expected up to four stop strings")),
    };
    list.iter()
        .map(|s| {
            s.text()
                .filter(|x| !x.is_empty() && x.len() <= 256)
                .map(String::from)
                .ok_or_else(|| Fault::bad("stop strings must be 1 to 256 bytes"))
        })
        .collect()
}
fn validate_fields(j: &J, allowed: &[&str]) -> Result<()> {
    if let J::Object(m) = j {
        for (k, v) in m {
            if !v.null()
                && !allowed.contains(&k.as_str())
                && !matches!(
                    k.as_str(),
                    "model" | "user" | "metadata" | "safety_identifier"
                )
            {
                return Err(Fault::bad(&format!("unsupported field: {k}")));
            }
        }
    }
    Ok(())
}

/// Tells the model, when a request is over for any reason, not to go on with it.
struct Cancel(Arc<AtomicBool>);
impl Drop for Cancel {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}
/// The next message of the model, unless the client goes away meanwhile.
fn hear<T>(rx: &mpsc::Receiver<T>, reply: &Reply) -> Result<T> {
    loop {
        match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(m) => return Ok(m),
            Err(RecvTimeoutError::Timeout) if reply.gone() => return Err(Fault::closed()),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Err(Fault::new(500, "inference failed")),
        }
    }
}

impl Front {
    fn raw(&self, j: &J) -> Result<Vec<u32>> {
        match j {
            J::Text(s) => self
                .tokenizer
                .text(s)
                .map_err(|e| Fault::bad(&e.to_string())),
            J::Array(v) => v
                .iter()
                .map(|t| {
                    t.number::<u32>()
                        .filter(|&id| (id as usize) < self.tokenizer.len())
                        .ok_or_else(|| Fault::bad("invalid token ID"))
                })
                .collect(),
            _ => Err(Fault::bad("expected text or token IDs")),
        }
    }
    fn embeddings(&self, j: &J, reply: &Reply) -> Result<()> {
        validate_fields(j, &["input", "encoding_format"])?;
        if !j.get("encoding_format").null()
            && !matches!(j.get("encoding_format").text(), Some("float" | "base64"))
        {
            return Err(Fault::bad("invalid embedding format"));
        }
        let input = j.get("input");
        let batch = match input {
            J::Array(v) if matches!(v.first(), Some(J::Text(_) | J::Array(_))) => v.as_slice(),
            _ => std::slice::from_ref(input),
        };
        if batch.len() > 64 {
            return Err(Fault::bad("embedding batch limit is 64"));
        }
        let mut count = 0usize;
        let mut data = vec![];
        for (i, p) in batch.iter().enumerate() {
            let ids = self.raw(p)?;
            count += ids.len();
            if ids.is_empty() || ids.len() > self.context || count > 65536 {
                return Err(Fault::bad("invalid embedding input length"));
            }
            let (tx, rx) = mpsc::channel();
            self.ask(Call::Embed(ids, tx))?;
            let values = hear(&rx, reply)?.map_err(|e| Fault::bad(&e.to_string()))?;
            if !values.iter().all(|v| v.is_finite()) {
                return Err(Fault::new(500, "non-finite embedding"));
            }
            let embedding = if j.get("encoding_format").text() == Some("base64") {
                J::Text(output::base64(&values))
            } else {
                J::Array(
                    values
                        .into_iter()
                        .map(|n| J::Number(n.to_string()))
                        .collect(),
                )
            };
            data.push(obj!("object"=>"embedding","index"=>i,"embedding"=>embedding));
        }
        reply.send(obj!("object"=>"list","model"=>self.name.as_str(),"data"=>data,"usage"=>obj!("prompt_tokens"=>count,"total_tokens"=>count)))
    }
    fn ask(&self, call: Call) -> Result<()> {
        self.calls.send(call).map_err(|_| Fault::new(500, "inference failed"))
    }
    fn run(&self, path: &str, j: &J, reply: &Reply) -> Result<()> {
        let model = j
            .get("model")
            .text()
            .ok_or_else(|| Fault::bad("model is required"))?;
        if model != self.name {
            return Err(Fault::new(404, "unknown model"));
        }
        let kind = match path {
            "/v1/embeddings" => return self.embeddings(j, reply),
            "/v1/completions" => Kind::Completion,
            "/v1/responses" => Kind::Response,
            _ => Kind::Chat,
        };
        validate_fields(
            j,
            &[
                "messages",
                "prompt",
                "input",
                "instructions",
                "max_tokens",
                "max_completion_tokens",
                "max_output_tokens",
                "n",
                "stream",
                "stream_options",
                "temperature",
                "top_p",
                "stop",
                "seed",
                "logit_bias",
                "frequency_penalty",
                "presence_penalty",
                "store",
                "logprobs",
                "response_format",
                "tools",
                "tool_choice",
                "text",
                "parallel_tool_calls",
                "background",
                "truncation",
                "reasoning",
                "reasoning_effort",
                "no_drafts",
                "cold_cache",
                "return_token_ids",
            ],
        )?;
        for field in ["store", "logprobs", "background"] {
            if boolean(j.get(field))? {
                return Err(Fault::bad(&format!("{field} is unsupported")));
            }
        }
        let contract = tools::Contract::parse(j, kind, &self.chat)?;
        if !j.get("truncation").null() && j.get("truncation").text() != Some("disabled") {
            return Err(Fault::bad("automatic truncation is unsupported"));
        }
        if let J::Object(fields) = j.get("reasoning")
            && fields.iter().any(|(k, _)| k != "effort")
        {
            return Err(Fault::bad("the only reasoning control is its effort"));
        }
        let mut filters = crate::gpu::Filters {
            top_p: number(j.get("top_p"), 1.)?,
            frequency: number(j.get("frequency_penalty"), 0.)?,
            presence: number(j.get("presence_penalty"), 0.)?,
            bias: vec![],
        };
        if let J::Object(map) = j.get("logit_bias") {
            for (id, value) in map {
                filters.bias.push((
                    id.parse().map_err(|_| Fault::bad("invalid token ID"))?,
                    value
                        .number()
                        .ok_or_else(|| Fault::bad("invalid logit bias"))?,
                ));
            }
        } else if !j.get("logit_bias").null() {
            return Err(Fault::bad("expected a logit_bias object"));
        }
        filters
            .validate(self.tokenizer.len())
            .map_err(|e| Fault::bad(&e.to_string()))?;
        let stream = boolean(j.get("stream"))?;
        let (drafts, cold, ids) = (!boolean(j.get("no_drafts"))?, boolean(j.get("cold_cache"))?, boolean(j.get("return_token_ids"))?);
        if ids && (stream || kind == Kind::Response) {
            return Err(Fault::bad("return_token_ids works only for completions without streaming"));
        }
        let stream_options = j.get("stream_options");
        if !stream_options.null() && (!stream || !matches!(stream_options, J::Object(_))) {
            return Err(Fault::bad(
                "stream_options requires streaming and an object",
            ));
        }
        let include = boolean(stream_options.get("include_usage"))?;
        let choices = number(j.get("n"), 1u32)?;
        if choices == 0 || choices > 8 || kind == Kind::Response && choices != 1 {
            return Err(Fault::bad("invalid choice count"));
        }
        let (mut images, mut areas, mut opening) = (vec![], vec![], 0);
        let prompts = if kind == Kind::Completion {
            let input = j.get("prompt");
            match input {
                J::Array(v) if matches!(v.first(), Some(J::Text(_) | J::Array(_))) => {
                    if v.len() * choices as usize > 32 {
                        return Err(Fault::bad("too many requested completions"));
                    }
                    v.iter().map(|p| self.raw(p)).collect::<Result<Vec<_>>>()?
                }
                _ => vec![self.raw(input)?],
            }
        } else {
            let (mut turns, files) = messages(j, kind, &self.chat, self.context.max(MESSAGES))?;
            if contract.object {
                turns.insert(0, Message::new("system", "Return only one valid JSON object, without Markdown."));
            }
            let effort = [j.get("reasoning_effort"), j.get("reasoning").get("effort")].into_iter().find(|e| !e.null());
            let effort = effort.map(|e| e.text().ok_or_else(|| Fault::bad("the reasoning effort must be a text"))).transpose()?;
            let ids;
            (ids, opening) = self.tokenizer.opened(Talk { messages: &turns, tools: &contract.list, effort, begun: &contract.begun }, &self.chat).map_err(|e| Fault::bad(&e.to_string()))?;
            match &self.cutter {
                None if !files.is_empty() => return Err(Fault::bad("this server reads no images")),
                Some(c) if !files.is_empty() => {
                    let laid = files.iter().map(|f| c.cut(f)).collect::<io::Result<Vec<_>>>().and_then(|all| Ok((lay(&c.marks, &ids, &all)?, all)));
                    let ((ids, places), all) = laid.map_err(|e| Fault::bad(&e.to_string()))?;
                    (images, areas) = (all, places);
                    vec![ids]
                }
                _ => vec![ids],
            }
        };
        let available = (self.context)
            .saturating_sub(prompts.iter().map(Vec::len).max().unwrap_or_default());
        let mut limits = ["max_tokens", "max_completion_tokens", "max_output_tokens"]
            .into_iter()
            .map(|k| j.get(k))
            .filter(|v| !v.null());
        // Raw text has no end that a model would know.
        let unasked = if kind == Kind::Completion { 256 } else { self.unasked };
        let limit = number(limits.next().unwrap_or(&J::Null), available.min(unasked) as u32)?;
        if limits.next().is_some()
            || prompts.iter().any(Vec::is_empty)
            || limit == 0
            || limit as usize > available
        {
            return Err(Fault::bad("check token limit and model context length"));
        }
        let stop = stops(j.get("stop"))?;
        let temperature = number(j.get("temperature"), 1f32)?;
        if !(0.0..=2.).contains(&temperature) {
            return Err(Fault::bad("temperature must be between 0 and 2"));
        }
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let seed = number(j.get("seed"), (now() ^ seq) as i64)? as u32;
        let mut out = output::Output::new(
            kind,
            reply,
            model,
            seq,
            prompts.iter().map(Vec::len).sum(),
            stream,
            include,
        );
        // Texts of one user are not continued for another.
        let user = ["safety_identifier", "user"].into_iter().find_map(|k| j.get(k).text());
        let mut owner = DefaultHasher::new();
        user.hash(&mut owner);
        let count = choices * prompts.len() as u32;
        let tickets = self.metrics.enqueue(count as usize, QUEUE).ok_or_else(|| Fault::new(429, "inference queue full"))?;
        let cancel = Cancel(Default::default());
        let mut replies = vec![];
        for (index, ticket) in (0..count).zip(tickets) {
            let (tx, rx) = mpsc::channel();
            let prompt = prompts[(index / choices) as usize].clone();
            let writer = Speaker {
                tokenizer: self.tokenizer.clone(),
                pending: Pending { bytes: vec![], stops: stop.clone() },
                prompt: prompt.len(),
                limit: limit as usize,
                ticket,
                ids: ids.then(Vec::new),
                tx,
            };
            let sampling = Sampling { temperature, seed: seed.wrapping_add(index) };
            let (filters, cancel) = (filters.clone(), cancel.0.clone());
            self.ask(Call::Write(Box::new(Ask { owner: owner.finish(), prompt, opening, images: images.clone(), areas: areas.clone(), limit: limit as usize, drafts, cold, sampling, filters, writer, cancel })))?;
            replies.push(rx);
        }
        // All of them are written at the same time, and sent in order.
        for (index, rx) in (0..count).zip(replies) {
            // Completions have no chat format, so nothing in them is set apart.
            let mut thoughts = Thoughts::new(if kind == Kind::Completion { &Chat::IM } else { &self.chat });
            let (mut filter, mut object) = (contract.filter(), String::new());
            if !contract.object {
                out.start(index)?;
            }
            let mut say = |out: &mut output::Output, (thought, answer): (String, String)| {
                // An object is judged as a whole, so until then nothing is sent.
                if contract.object {
                    object.push_str(&answer);
                    return Ok(());
                }
                if !thought.is_empty() {
                    out.think(&thought)?;
                }
                let answer = filter.take(&answer);
                if answer.is_empty() { Ok(()) } else { out.delta(&answer) }
            };
            for part in &contract.begun {
                say(&mut out, thoughts.take(part.as_str()))?;
            }
            let finish = loop {
                match hear(&rx, reply)? {
                    Heard::Start(cached) => out.cached += cached,
                    Heard::Text(s) => say(&mut out, thoughts.take(&s))?,
                    Heard::Ids(ids) => out.ids = Some(ids),
                    Heard::End(e) => break e.map_err(Fault::server)?,
                }
            };
            say(&mut out, thoughts.rest())?;
            let (mut rest, calls) = filter.rest();
            if contract.object {
                if !matches!(J::parse(object.as_bytes()), Some(J::Object(_))) {
                    return Err(Fault::new(502, "model did not produce a valid JSON object"));
                }
                out.start(index)?;
                rest = object;
            }
            if !rest.is_empty() {
                out.delta(&rest)?;
            }
            let calls = contract.calls(&calls, finish.stopped)?;
            out.end(finish, &calls)?;
        }
        out.finish()
    }
}

#[cfg(test)]
mod checks;
#[cfg(test)]
mod fixture;
