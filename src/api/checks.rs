use super::*;
use crate::{cpu::kv::Format, engine::{sched::{Batch, Turn}, text}, gpu::Filters, models::qwen4::{Options, Qwen4}, tokenizer};
use std::{cell::RefCell, rc::Rc, thread};
use wire::Frame;

/// A front without a model behind it, and what it asks for.
pub(super) fn front(name: &str) -> (Front, mpsc::Receiver<Call>) {
    let (_, meta) = crate::gguf::read_with_metadata(io::Cursor::new(fixture::bytes(tokenizer::alphabet()))).unwrap();
    let (calls, inbox) = mpsc::channel();
    let tokenizer = Arc::new(Tokenizer::new(&meta).unwrap());
    (Front { tokenizer, chat: Chat::default(), cutter: None, context: 512, unasked: usize::MAX, name: name.into(), metrics: Default::default(), calls }, inbox)
}
/// The answer to a request, as one text.
fn ask(front: &Front, path: &str, body: &str) -> Result<String> {
    let mut out = String::new();
    let mut write = |f| {
        match f {
            Frame::Json(_, j) => out.push_str(&j.to_string()),
            Frame::Event(s) => out.push_str(&s),
        }
        Ok(())
    };
    let reply = Reply { write: RefCell::new(&mut write), left: &|| false };
    front.run(path, &J::parse(body.as_bytes()).unwrap(), &reply)?;
    Ok(out)
}

/// Says the last letter of its prompt again and again. The passes that wrote more than one reply are counted.
struct Echo {
    text: Vec<u32>,
    together: Arc<AtomicU64>,
}
impl Model for Echo {
    fn toks(&self) -> &[u32] {
        &self.text
    }
    fn ctx(&self) -> usize {
        512
    }
    fn reset(&mut self) {
        self.text.clear();
    }
    fn rewind(&mut self, n: usize) -> io::Result<()> {
        self.text.truncate(n);
        Ok(())
    }
    fn read(&mut self, _: &[u32]) -> io::Result<Vec<f32>> {
        unreachable!()
    }
    fn step(&mut self, _: u32) -> io::Result<Vec<f32>> {
        unreachable!()
    }
}
impl Batch for Echo {
    type Choice = ();
    type Extra = ();
    fn pass(on: &mut [Turn<Self>]) -> io::Result<Vec<Vec<u32>>> {
        thread::sleep(Duration::from_millis(1));
        if on.len() > 1 && on[0].choice.is_some() {
            on[0].model.together.fetch_add(1, Ordering::Relaxed);
        }
        let each = |t: &mut Turn<Self>| {
            t.model.text.extend(t.ids);
            t.choice.iter().map(|_| t.ids[t.ids.len() - 1]).collect()
        };
        Ok(on.iter_mut().map(each).collect())
    }
    fn ends(&self, _: u32) -> bool {
        false
    }
}
impl Host for Echo {
    fn choice(&self, _: Sampling, _: &Filters) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn clients_are_served_together() {
    let (front, inbox) = front("test");
    let (metrics, together) = (front.metrics.clone(), Arc::new(AtomicU64::new(0)));
    let count = together.clone();
    let model = thread::spawn(move || {
        host::run((0..3).map(|_| Echo { text: vec![], together: count.clone() }).collect(), inbox, &metrics, None, Default::default());
    });
    thread::scope(|s| {
        for (i, letter) in "JKQVWXYZ".chars().enumerate() {
            let front = &front;
            s.spawn(move || {
                let stream = i % 2 == 0;
                let got = ask(front, "/v1/completions", &format!(r#"{{"model":"test","prompt":"a{letter}","max_tokens":50,"stream":{stream}}}"#)).unwrap();
                assert_eq!(got.matches(letter).count(), 50, "{got}");
            });
        }
    });
    assert!(together.load(Ordering::Relaxed) > 50);
    // Several prompts, each more than once, come back in order.
    let got = ask(&front, "/v1/completions", r#"{"model":"test","prompt":["xA","xB"],"n":2,"max_tokens":3}"#).unwrap();
    let at: Vec<_> = ["AAA", "BBB"].iter().flat_map(|s| got.match_indices(s).map(|m| m.0)).collect();
    assert!(at.len() == 4 && at.is_sorted());
    // The second turn knows the first.
    let body = r#"{"model":"test","input":"HELLO","max_output_tokens":3}"#;
    assert!(ask(&front, "/v1/responses", body).unwrap().contains(r#""cached_tokens":0"#));
    assert!(!ask(&front, "/v1/responses", body).unwrap().contains(r#""cached_tokens":0"#));
    let user = body.replace("\"input\"", "\"user\":\"else\",\"input\"");
    assert!(ask(&front, "/v1/responses", &user).unwrap().contains(r#""cached_tokens":0"#));
    // Without a limit a chat may use the whole context, or thoughts could take the place of the answer.
    let got = ask(&front, "/v1/chat/completions", r#"{"model":"test","messages":[{"role":"user","content":"HI"}]}"#).unwrap();
    assert!(got.contains(r#""total_tokens":512"#), "{got}");
    let got = ask(&front, "/v1/completions", r#"{"model":"test","prompt":"xA"}"#).unwrap();
    assert!(got.contains(r#""completion_tokens":256"#), "{got}");
    // A stop string ends only its own reply. A client that leaves does not disturb the others.
    let got = ask(&front, "/v1/completions", r#"{"model":"test","prompt":"xZ","max_tokens":99,"stop":"ZZZ"}"#).unwrap();
    assert!(got.contains(r#""text":"""#) && got.contains(r#""finish_reason":"stop""#));
    let mut broken = |_| Err(io::ErrorKind::BrokenPipe.into());
    let gone = Reply { write: RefCell::new(&mut broken), left: &|| true };
    let j = J::parse(br#"{"model":"test","prompt":"xQ","max_tokens":400,"stream":true}"#).unwrap();
    assert_eq!(front.run("/v1/completions", &j, &gone).unwrap_err().status, 0);
    // More than may wait.
    let many = format!(r#"{{"model":"test","prompt":[{}],"n":8,"max_tokens":60}}"#, ["\"x\""; 4].join(","));
    let codes: Vec<u16> = thread::scope(|s| {
        let all: Vec<_> = (0..6).map(|_| s.spawn(|| ask(&front, "/v1/completions", &many).map_or_else(|f| f.status, |_| 200))).collect();
        all.into_iter().map(|t| t.join().unwrap()).collect()
    });
    assert!(codes.contains(&429) && codes.contains(&200), "{codes:?}");
    let seen = front.metrics.render("test");
    assert!(seen.contains("num_requests_running{model_name=\"test\",engine=\"0\"} 0\n"));
    drop(front);
    model.join().unwrap();
}

#[test]
fn requests_on_the_cpu() {
    requests(|| crate::cpu::compute::Cpu);
}
#[cfg(any(backend = "cuda", backend = "vulkan"))]
#[test]
#[ignore = "requires GPU"]
fn requests_on_the_gpu() {
    requests(|| crate::gpu::DefaultCompute::new(&crate::gpu::Engine::new(0).unwrap(), usize::MAX));
}
fn requests<C: crate::engine::gpu::Gpu>(compute: impl FnOnce() -> C + Send + 'static) {
    let (front, inbox) = front("test");
    let stats = front.metrics.clone();
    let metrics = stats.clone();
    let model = thread::spawn(move || {
        let path = std::env::temp_dir().join(format!("passivator-api-check-{}-{}.gguf", C::NAME, std::process::id()));
        std::fs::write(&path, fixture::bytes(tokenizer::alphabet())).unwrap();
        let model = Rc::new(Qwen4::open(&path, compute(), Options { ram: 1 << 20, formats: (Format::F16, Format::F16), smaller: true, drafts: false, head: None }).unwrap());
        let _ = std::fs::remove_file(&path);
        let t = text::Text::new(model, text::Options { context: 512, chunk: 64, drafts: 0, copies: 0 }).unwrap();
        host::run(vec![t], inbox, &metrics, None, Default::default());
    });
    let call = |path: &str, s: &str| ask(&front, path, s).unwrap();
    let body = call(
        "/v1/chat/completions",
        r#"{"model":"test","messages":[{"role":"user","content":"Hi 😸"}],"temperature":0,"max_tokens":3}"#,
    );
    assert!(body.contains(r#""content":"BBB""#));
    assert!(body.contains(r#""completion_tokens":3"#));
    let stream = call(
        "/v1/chat/completions",
        r#"{"model":"test","messages":[{"role":"user","content":"Hi"}],"stream":true,"max_completion_tokens":3,"stop":"BB","stream_options":{"include_usage":true}}"#,
    );
    assert!(stream.contains(r#""finish_reason":"stop""#));
    let scrape = stats.render("test");
    assert!(scrape.contains("vllm:generation_tokens_total{model_name=\"test\",engine=\"0\"} 5\n"));
    assert!(
        scrape.contains(
            "vllm:inter_token_latency_seconds_count{model_name=\"test\",engine=\"0\"} 3\n"
        )
    );
    assert!(!stream.contains(r#""content":"B"#));
    assert!(stream.ends_with("data: [DONE]\n\n"));
    let response = call(
        "/v1/responses",
        r#"{"model":"test","input":"hello","stream":true,"max_output_tokens":2}"#,
    );
    assert!(response.contains("response.output_text.delta"));
    assert!(response.contains("response.incomplete"));
    let completions = call(
        "/v1/completions",
        r#"{"model":"test","prompt":"AB","n":2,"max_tokens":1}"#,
    );
    assert_eq!(completions.matches(r#""text":"B""#).count(), 2);
    let embeddings = call(
        "/v1/embeddings",
        r#"{"model":"test","input":["AB","CD"],"encoding_format":"base64"}"#,
    );
    assert_eq!(embeddings.matches(r#""object":"embedding""#).count(), 2);
    drop(front);
    model.join().unwrap();
}

#[test]
fn images_in_messages() {
    assert_eq!(unbase64("aGk="), Some(b"hi".to_vec()));
    assert_eq!(unbase64("aGkh"), Some(b"hi!".to_vec()));
    assert!(unbase64("aGkhA").is_none() && unbase64("a k=").is_none() && unbase64("") == Some(vec![]));
    let read = |kind, body: &str| messages(&J::parse(body.as_bytes()).unwrap(), kind, &Chat::IM, 1024);
    let (turns, files) = read(Kind::Chat, r#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"},
        {"type":"image_url","image_url":{"url":"data:image/png;base64,aGk="}},{"type":"text","text":"b"}]}]}"#).unwrap();
    assert_eq!((turns[0].parts[0].as_str(), files), ("a\u{fdd0}b", vec![b"hi".to_vec()]));
    let (turns, files) = read(Kind::Response, r#"{"input":[{"role":"user","content":[{"type":"input_image","image_url":"data:;base64,aGkh"}]}]}"#).unwrap();
    assert_eq!((turns[0].parts[0].as_str(), files.len()), ("\u{fdd0}", 1));
    // Nothing is fetched, and nobody can write the mark of an image.
    let part = |url: &str| format!(r#"{{"messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{url}"}}}}]}}]}}"#);
    for url in ["http://localhost/a.png", "file:///etc/passwd", "data:image/png,abc", "data:image/png;base64,?"] {
        assert!(read(Kind::Chat, &part(url)).is_err(), "{url}");
    }
    assert!(read(Kind::Response, r#"{"input":"\ufdd0"}"#).is_err());
    let (front, _inbox) = front("test");
    let body = part("data:image/png;base64,aGk=").replacen('{', r#"{"model":"test","#, 1);
    assert_eq!(ask(&front, "/v1/chat/completions", &body).err().map(|e| e.status), Some(400));
}
/// Weather and two numbers, asked for with `extra` fields.
fn functions(extra: &str) -> J {
    let text = r#"{"tools":[{"type":"function","function":{"name":"weather","description":"Now","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"tags":{"type":"array"}}},"strict":false}},{"type":"function","function":{"name":"add"}}]EXTRA}"#;
    J::parse(text.replace("EXTRA", extra).as_bytes()).unwrap()
}
fn joined(parts: &[Part]) -> String {
    parts.iter().map(Part::as_str).collect()
}
const FORMATS: [tokenizer::Tools; 4] = [tokenizer::Tools::Objects, tokenizer::Tools::Blocks, tokenizer::Tools::Bare, tokenizer::Tools::Marks];

/// Calls come back as they were written, in every format, and nothing else passes for one.
#[test]
fn calls_in_every_format() {
    let arguments = r#"{"city":"Rome \"</parameter>\" [TOOL_CALLS]\n</tool_call>","days":3,"tags":[1,{"a":null}]}"#;
    let call = |name: &str, arguments: &str| tools::Call { name: name.into(), arguments: arguments.into() };
    let past = [obj!("name"=>"weather","arguments"=>arguments), obj!("name"=>"add","arguments"=>"")];
    let both = [call("weather", arguments), call("add", "{}")];
    for format in FORMATS {
        let contract = |extra: &str| tools::Contract::parse(&functions(extra), Kind::Chat, &Chat { tools: format, ..Chat::IM }).unwrap();
        let text = joined(&tools::history(format, false, past.iter()).unwrap());
        let auto = contract("");
        assert_eq!(auto.calls(&text, true).unwrap(), both, "{format:?}");
        assert_eq!(contract(r#","parallel_tool_calls":false"#).calls(&text, true).unwrap(), both[..1]);
        // Cut off by the limit: the whole calls count. Ended by the model: an error.
        let cut = &text[..text.len() - 1];
        assert_eq!(auto.calls(cut, false).unwrap(), both[..1]);
        assert!(auto.calls(cut, true).is_err());
        assert!(auto.calls(&text.replace("weather", "other"), true).is_err());
        assert!(auto.calls("", true).unwrap().is_empty());
        assert!(contract(r#","tool_choice":"required""#).calls("", true).is_err());

        // A named function: the reply begins with it, and no other counts.
        let named = contract(r#","tool_choice":{"type":"function","function":{"name":"weather"}}"#);
        let one = joined(&tools::history(format, false, past[..1].iter()).unwrap());
        assert!(one.starts_with(joined(&named.begun).as_str()), "{format:?}");
        assert_eq!(named.calls(&one, true).unwrap(), both[..1]);
        assert!(named.calls(&text, true).is_err());
        assert_eq!(joined(&named.list), joined(&auto.list), "a chat begins the same");
        assert!(auto.begun.is_empty());
        let none = contract(r#","tool_choice":"none""#);
        assert!(none.list.is_empty());

        // In parts of any size, the text before the calls goes out and they do not.
        for (reply, answer) in [(format!("I look <tool [TOOL.\n\n{text}"), "I look <tool [TOOL."), ("a <tool_cal \n".into(), "a <tool_cal \n")] {
            for n in [1, 2, 7, 1000] {
                let (mut filter, mut said) = (auto.filter(), String::new());
                let letters: Vec<char> = reply.chars().collect();
                for part in letters.chunks(n) {
                    said += &filter.take(&part.iter().collect::<String>());
                }
                let (rest, calls) = filter.rest();
                assert_eq!(said + &rest, answer);
                assert_eq!(auto.calls(&calls, true).unwrap().len(), if reply.contains("weather") { 2 } else { 0 });
            }
        }
        assert_eq!(none.filter().take("<tool_call>[TOOL_CALLS]"), "<tool_call>[TOOL_CALLS]");
    }
}

/// Values in blocks have no type of their own.
#[test]
fn values_take_the_type_of_the_schema() {
    let request = J::parse(br#"{"tools":[{"type":"function","function":{"name":"f","parameters":{"properties":{
        "s":{"type":"string"},"i":{"type":"integer"},"n":{"type":["number","null"]},"b":{"type":"boolean"},
        "u":{"anyOf":[{"type":"string"},{"type":"null"}]},"e":{"enum":["1","2"]},"o":{"properties":{}}}}}}]}"#).unwrap();
    let contract = tools::Contract::parse(&request, Kind::Chat, &Chat { tools: tokenizer::Tools::Blocks, ..Chat::IM }).unwrap();
    for (key, text, want) in [
        ("s", "12", r#""12""#),
        ("s", "", r#""""#),
        ("s", " a\n\nb ", r#"" a\n\nb ""#),
        ("i", "12", "12"),
        ("i", "5.0", "5"),
        ("i", "5.5", r#""5.5""#),
        ("n", "5.50", "5.50"),
        ("n", "null", "null"),
        ("b", "true", "true"),
        ("b", "True", r#""True""#),
        ("u", "null", "null"),
        ("u", "true", r#""true""#),
        ("e", "1", r#""1""#),
        ("o", r#"{"b": 1, "a": 2}"#, r#"{"b":1,"a":2}"#),
        ("o", "[1]", r#""[1]""#),
        ("unknown", "[1]", "[1]"),
        ("unknown", "x", r#""x""#),
    ] {
        let text = format!("<tool_call>\n<function=f>\n<parameter={key}>\n{text}\n</parameter>\n</function>\n</tool_call>");
        let calls = contract.calls(&text, true).unwrap();
        assert_eq!(calls[0].arguments, format!("{{\"{key}\":{want}}}"));
    }
}

/// A chat with calls and their results, as each format writes it.
#[test]
fn chats_with_functions() {
    let request = |extra: &str| J::parse(format!(r#"{{"messages":[{{"role":"user","content":"q"}},
        {{"role":"assistant","content":"look","reasoning_content":"hm","tool_calls":[
            {{"id":"1","type":"function","function":{{"name":"weather","arguments":"{{\"city\":\"Rome\",\"days\":2}}"}}}},
            {{"id":"2","type":"function","function":{{"name":"add","arguments":"{{}}"}}}}]}},
        {{"role":"tool","tool_call_id":"2","content":"two"}},{{"role":"tool","tool_call_id":"{extra}","content":"<tool_call>"}}]}}"#).as_bytes()).unwrap();
    let vocabulary = |tags: &[&str]| {
        let mut meta = crate::gguf::Metadata { tokens: tokenizer::alphabet().iter().map(char::to_string).collect(), ..Default::default() };
        meta.tokens.extend(tags.iter().map(|t| t.to_string()));
        Tokenizer::new(&meta).unwrap()
    };
    // Tags that are tokens are written with their number.
    let write = |chat: Chat, tags: &[&str], id: &str, choice: &str| {
        let contract = tools::Contract::parse(&functions(choice), Kind::Chat, &chat).unwrap();
        let (turns, _) = messages(&request(id), Kind::Chat, &chat, 1024).unwrap();
        let t = vocabulary(tags);
        let ids = t.chat(Talk { messages: &turns, tools: &contract.list, effort: None, begun: &contract.begun }, &chat).unwrap();
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| match i.checked_sub(256) {
            Some(tag) => format!("{{{tag}}}").into_bytes(),
            None => t.piece(i).unwrap().to_vec(),
        }).collect();
        String::from_utf8(bytes).unwrap()
    };
    let named = r#","tool_choice":{"type":"function","function":{"name":"add"}}"#;

    let tags = ["<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>"];
    let about = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    let weather = r#"{"type": "function", "function": {"name": "weather", "description": "Now", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "tags": {"type": "array"}}}, "strict": false}}"#;
    let listed = format!("{about}{weather}\n{{\"type\": \"function\", \"function\": {{\"name\": \"add\"}}}}\n</tools>\n\n");
    let objects = format!("{{0}}system\n{listed}For each function call, return a json object with function name and arguments within {{2}}{{3}} XML tags:\n{{2}}\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n{{3}}{{1}}\n{{0}}user\nq{{1}}\n{{0}}assistant\nlook\n{{2}}\n{{\"name\": \"weather\", \"arguments\": {{\"city\": \"Rome\", \"days\": 2}}}}\n{{3}}\n{{2}}\n{{\"name\": \"add\", \"arguments\": {{}}}}\n{{3}}{{1}}\n{{0}}user\n<tool_response>\n<tool_call>\n</tool_response>\n<tool_response>\ntwo\n</tool_response>{{1}}\n{{0}}assistant\n<think>\n\n</think>\n\n");
    assert_eq!(write(Chat::IM, &tags, "1", ""), objects);
    assert_eq!(write(Chat::IM, &tags, "1", named), format!("{objects}{{2}}\n{{\"name\": \"add\", \"arguments\":"));

    let blocks = Chat { opening: Some("s"), results: ("", ""), result: ("<|im_start|>tool\n", "\n<|im_end|>\n"), tools: tokenizer::Tools::Blocks, reply: "", ..Chat::IM };
    let text = format!("{{0}}system\ns\n\n{listed}If you choose to call a function, use exactly this format:\n{{2}}\n<function={{function-name}}>\n<parameter={{parameter-name}}>\n{{parameter-value}}\n</parameter>\n</function>\n{{3}}{{1}}\n{{0}}user\nq{{1}}\n{{0}}assistant\nlook{{2}}\n<function=weather>\n<parameter=city>\nRome\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n{{3}}{{2}}\n<function=add>\n</function>\n{{3}}{{1}}\n{{0}}tool\n<tool_call>\n{{1}}\n{{0}}tool\ntwo\n{{1}}\n");
    assert_eq!(write(blocks, &tags, "1", ""), text);
    assert_eq!(write(blocks, &tags, "1", named), format!("{text}{{2}}\n<function=add>\n"));

    // Nothing but the descriptions, two lines between calls, and thoughts that the prompt begins.
    let bare = Chat { results: ("", ""), result: ("<|im_start|>tool\n", "<|im_end|>\n"), tools: tokenizer::Tools::Bare, reply: "<|im_start|>assistant\n", efforts: &[("high", ""), ("none", "")], thoughts: Some(("<think>", "</think>")), thinks: true, ..Chat::IM };
    let tags = ["<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<think>", "</think>", "<tools>", "</tools>"];
    let function = weather.strip_prefix(r#"{"type": "function", "function": "#).and_then(|w| w.strip_suffix('}')).unwrap();
    let text = format!("{{0}}system\n{{6}}\n{function}\n{{\"name\": \"add\"}}\n{{7}}{{1}}\n{{0}}user\nq{{1}}\n{{0}}assistant\n{{4}}hm{{5}}look{{2}}\n<function=weather>\n<parameter=city>\nRome\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n{{3}}\n\n{{2}}\n<function=add>\n</function>\n{{3}}{{1}}\n{{0}}tool\n<tool_call>{{1}}\n{{0}}tool\ntwo{{1}}\n{{0}}assistant\n{{4}}");
    assert_eq!(write(bare, &tags, "1", ""), text);
    assert_eq!(write(bare, &tags, "1", r#","reasoning_effort":"none""#), format!("{text}{{5}}"));
    assert_eq!(write(bare, &tags, "1", named), format!("{text}{{5}}{{2}}\n<function=add>\n"));

    let tags = ["<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[THINK]", "[/THINK]", "[SET]"];
    let marks = Chat { efforts: &[("high", "[SET]")], ..Chat::INST };
    let weather = weather.replace(r#", "strict": false"#, "");
    // The ID of the second result is unknown, so both stay where they are.
    assert_eq!(
        write(marks, &tags, "9", named),
        format!("{{0}}{{4}}[{weather}, {{\"type\": \"function\", \"function\": {{\"name\": \"add\", \"description\": \"\", \"parameters\": {{}}}}}}]{{5}}{{12}}{{2}}q{{3}}{{10}}hm{{11}}look{{6}}weather{{7}}{{\"city\": \"Rome\", \"days\": 2}}{{6}}add{{7}}{{}}{{1}}{{8}}two{{9}}{{8}}<tool_call>{{9}}{{10}}{{11}}{{6}}add{{7}}")
    );

    // The same chat as items of a response.
    let items = J::parse(br#"{"input":[{"role":"user","content":"q"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"look"}]},
        {"type":"function_call","call_id":"1","name":"weather","arguments":"{\"city\":\"Rome\",\"days\":2}"},{"type":"function_call","call_id":"2","name":"add","arguments":"{}"},
        {"type":"function_call_output","call_id":"2","output":"two"},{"type":"function_call_output","call_id":"1","output":"<tool_call>"}]}"#).unwrap();
    let text = |turns: &[Message]| turns.iter().map(|m| (m.role.clone(), joined(&m.parts))).collect::<Vec<_>>();
    let (a, b) = (messages(&items, Kind::Response, &Chat::IM, 1024).unwrap().0, messages(&request("1"), Kind::Chat, &Chat::IM, 1024).unwrap().0);
    assert_eq!(text(&a), text(&b));
    let flat = J::parse(br#"{"tools":[{"type":"function","name":"add"}]}"#).unwrap();
    let nested = J::parse(br#"{"tools":[{"type":"function","function":{"name":"add"}}]}"#).unwrap();
    let list = |j: &J, kind| joined(&tools::Contract::parse(j, kind, &Chat::IM).unwrap().list);
    assert_eq!(list(&flat, Kind::Response), list(&nested, Kind::Chat));
}

/// What clients get, with text before the calls and without.
#[test]
fn replies_with_calls() {
    let calls = || [tools::Call { name: "weather".into(), arguments: r#"{"city":"Rome"}"#.into() }];
    let send = |kind, stream, text: &str, stopped| {
        let mut s = String::new();
        let mut write = |f| {
            match f {
                Frame::Event(e) => s.push_str(&e),
                Frame::Json(_, j) => s.push_str(&j.to_string()),
            }
            Ok(())
        };
        let reply = Reply { write: RefCell::new(&mut write), left: &|| false };
        let mut out = output::Output::new(kind, &reply, "fixture", 0, 10, stream, false);
        out.start(0).unwrap();
        if !text.is_empty() {
            out.delta(text).unwrap();
        }
        out.end(Finish { tokens: 3, stopped }, &calls()).unwrap();
        out.finish().unwrap();
        s
    };
    for text in ["", "I look"] {
        let whole = J::parse(send(Kind::Chat, false, text, true).as_bytes()).unwrap();
        let J::Array(choices) = whole.get("choices") else { panic!() };
        assert_eq!(choices[0].get("finish_reason").text(), Some("tool_calls"));
        let message = choices[0].get("message");
        assert_eq!(message.get("content").text(), (!text.is_empty()).then_some(text));
        let J::Array(all) = message.get("tool_calls") else { panic!() };
        assert_eq!(all[0].get("function").get("arguments").text(), Some(r#"{"city":"Rome"}"#));

        let parts = send(Kind::Chat, true, text, true);
        assert!(parts.contains(r#""tool_calls":[{"id":"#) && parts.contains(r#""index":0}]"#), "{parts}");
        assert!(parts.contains(r#""finish_reason":"tool_calls""#) && parts.ends_with("data: [DONE]\n\n"));

        let whole = J::parse(send(Kind::Response, false, text, true).as_bytes()).unwrap();
        let J::Array(items) = whole.get("output") else { panic!() };
        let kinds: Vec<_> = items.iter().map(|i| i.get("type").text().unwrap()).collect();
        assert_eq!(kinds, if text.is_empty() { &["function_call"][..] } else { &["message", "function_call"] });
        // Every event names the item that it belongs to, and the last one has them all.
        let parts = send(Kind::Response, true, text, true);
        let events: Vec<J> = parts.lines().filter_map(|l| l.strip_prefix("data: ")).map(|l| J::parse(l.as_bytes()).unwrap()).collect();
        let (mut added, mut done) = (0, 0);
        for (i, e) in events.iter().enumerate() {
            assert_eq!(e.get("sequence_number").number(), Some(i));
            match e.get("type").text().unwrap() {
                "response.output_item.added" => {
                    assert_eq!(e.get("output_index").number(), Some(added));
                    added += 1;
                }
                "response.output_item.done" => {
                    assert_eq!(e.get("output_index").number(), Some(done));
                    done += 1;
                }
                "response.created" | "response.in_progress" | "response.completed" => {}
                _ => assert_eq!(e.get("output_index").number(), Some(added - 1)),
            }
        }
        assert_eq!((added, done), (kinds.len(), kinds.len()));
        let last = events.last().unwrap();
        assert_eq!(last.get("type").text(), Some("response.completed"));
        assert!(matches!(last.get("response").get("output"), J::Array(all) if all.len() == kinds.len()));
    }
    assert!(send(Kind::Chat, false, "", false).contains(r#""finish_reason":"length""#));
}
#[test]
fn json_mode_goes_without_functions() {
    let format = r#","response_format":{"type":"json_object"}"#;
    assert!(tools::Contract::parse(&functions(format), Kind::Chat, &Chat::INST).is_err());
    let alone = J::parse(format!("{{{}}}", &format[1..]).as_bytes()).unwrap();
    assert!(tools::Contract::parse(&alone, Kind::Chat, &Chat::INST).unwrap().object);
}

#[test]
fn tagged_calls_use_the_shared_contract_and_filter() {
    const TAGS: tokenizer::CallTags = tokenizer::CallTags {
        direct_effort: "off",
        group: ("<calls>", "</calls>"),
        call: ("<call>", "</call>"),
        key: "<key>",
        separator: "</key><value>",
        end_value: "</value>",
    };
    let chat = Chat { tools: tokenizer::Tools::Tagged(&TAGS), thoughts: Some(("<think>", "</think>")), ..Chat::IM };
    let past = [
        obj!("name"=>"weather","arguments"=>r#"{"city":"123","days":3}"#),
        obj!("name"=>"add","arguments"=>"{}"),
    ];
    let text = joined(&tools::history(chat.tools, false, past.iter()).unwrap());
    let c = tools::Contract::parse(&functions(""), Kind::Chat, &chat).unwrap();
    let mut filter = c.filter();
    for ch in text.chars() {
        assert!(filter.take(&ch.to_string()).is_empty());
    }
    let (answer, raw) = filter.rest();
    assert!(answer.is_empty());
    let calls = c.calls(&raw, true).unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].arguments, r#"{"city":"123","days":3}"#);
    assert!(c.calls(&raw.replace("weather", "unknown"), true).is_err());
    assert!(c.calls(&raw[..raw.len()-1], true).is_err());
    let forced = tools::Contract::parse(&functions(r#","tool_choice":{"type":"function","function":{"name":"weather"}}"#),Kind::Chat,&chat).unwrap();
    let one = joined(&tools::history(chat.tools,false,past[..1].iter()).unwrap());
    let mut thoughts = Thoughts::new(&chat);
    let (_, start) = thoughts.take(&joined(&forced.begun));
    assert!(one.starts_with(&start) && start.ends_with("weather"));
    assert_eq!(forced.calls(&one, true).unwrap(), calls[..1]);
    let mut thoughts = Thoughts::new(&chat);
    assert_eq!(thoughts.take(&joined(&c.begun)), Default::default());
    let close = chat.thoughts.unwrap().1;
    assert_eq!(thoughts.take(&format!("thinking{close}answer")), ("thinking".into(), "answer".into()));
}

#[test]
fn requests_sent_together_are_read_together() {
    let (tx, rx) = mpsc::channel();
    let sent = thread::spawn(move || {
        for i in 0..5 {
            tx.send(i).unwrap();
            thread::sleep(Duration::from_millis(1));
        }
        thread::sleep(Duration::from_millis(100));
        tx.send(5).unwrap();
    });
    // Enough for all slots: no more waiting.
    assert_eq!(host::arrived(&rx, true, 3, |c| *c == 9).unwrap()[..3], [0, 1, 2]);
    let mut rest = vec![];
    while rest.last() != Some(&4) {
        rest.extend(host::arrived(&rx, false, 3, |c| *c == 9).unwrap());
    }
    assert_eq!(host::arrived(&rx, false, 3, |c| *c == 9).unwrap(), []);
    // One that comes alone starts soon.
    assert_eq!(host::arrived(&rx, true, 3, |c| *c == 9).unwrap(), [5]);
    sent.join().unwrap();
    assert!(host::arrived(&rx, true, 3, |c| *c == 9).is_none());
}
/// The capabilities of a model without sessions.
pub(super) fn card() -> oecp::Card {
    let probe = vec![1, 2, 3];
    let facts = Facts { vocab: 258, ends: vec![257], ..Default::default() };
    let print = oecp::fingerprint(258, &[257], &probe);
    oecp::Card { about: Default::default(), facts, name: "test".into(), context: 512, addr: "127.0.0.1:80".parse().unwrap(), width: 1, probe, print }
}
#[cfg(unix)]
mod sessions {
    use super::*;
    use crate::engine::session::{Counts, Round, Said, Session};
    use std::{io::{Read, Write}, os::unix::net::UnixStream};

    /// Counts up: after token `n` comes `n + 1`. 9 ends a reply.
    #[derive(Default)]
    struct Next(Vec<u32>);
    impl Model for Next {
        fn toks(&self) -> &[u32] {
            &self.0
        }
        fn ctx(&self) -> usize {
            100
        }
        fn reset(&mut self) {
            self.0.clear();
        }
        fn rewind(&mut self, n: usize) -> io::Result<()> {
            self.0.truncate(n);
            Ok(())
        }
        fn read(&mut self, _: &[u32]) -> io::Result<Vec<f32>> {
            unreachable!()
        }
        fn step(&mut self, _: u32) -> io::Result<Vec<f32>> {
            unreachable!()
        }
    }
    impl Batch for Next {
        type Choice = ();
        type Extra = ();
        fn pass(on: &mut [Turn<Self>]) -> io::Result<Vec<Vec<u32>>> {
            let each = |t: &mut Turn<Self>| {
                t.model.0.extend(t.ids);
                t.choice.iter().map(|_| t.ids[t.ids.len() - 1] + 1).collect()
            };
            Ok(on.iter_mut().map(each).collect())
        }
        fn ends(&self, id: u32) -> bool {
            id == 9
        }
    }
    impl Host for Next {
        fn choice(&self, _: Sampling, _: &Filters) -> io::Result<()> {
            Ok(())
        }
        fn session(&mut self) -> Option<&mut dyn Session> {
            Some(self)
        }
    }
    fn said(id: u32) -> Said {
        Said { best: id + 1, margin: 1.0, sure: 0.5, entropy: 0.25 }
    }
    impl Session for Next {
        fn facts(&self) -> io::Result<Facts> {
            Ok(Facts { vocab: 258, ends: vec![9], layers: vec!["attention", "recurrent"], experts: false, cuts: false, drafters: vec!["ngram"] })
        }
        fn feed(&mut self, ids: &[u32]) -> io::Result<Said> {
            if ids.contains(&200) {
                return Err(io::Error::other("broken"));
            }
            self.0.extend(ids);
            Ok(said(ids[ids.len() - 1]))
        }
        fn check(&mut self, ids: &[u32], _: usize, _: bool) -> io::Result<Vec<Said>> {
            self.0.extend(ids);
            Ok(ids.iter().map(|&id| said(id)).collect())
        }
        fn back(&mut self, keep: usize) -> io::Result<bool> {
            if keep == 1 {
                return Ok(false);
            }
            self.0.truncate(keep);
            Ok(true)
        }
        fn round(&mut self, anchor: u32, most: usize) -> io::Result<Round> {
            let n = most as u32;
            self.0.extend(anchor..=anchor + n);
            let counts = Counts { rounds: 1, offered: n.into(), accepted: n.into(), rows: u64::from(n) + 1, ..Default::default() };
            Ok(Round { tokens: (anchor + 1..=anchor + n + 1).collect(), last: said(anchor + n), counts })
        }
        fn calibrate(&mut self, _: &[u32]) -> io::Result<usize> {
            Ok(4)
        }
        fn bytes(&self) -> usize {
            77
        }
    }
    fn frame(op: u16, flags: u32, payload: &[u8]) -> Vec<u8> {
        [&b"OECP\x01\0"[..], &op.to_le_bytes(), &5u64.to_le_bytes(), &flags.to_le_bytes(), &(payload.len() as u32).to_le_bytes(), payload].concat()
    }
    fn answer(s: &mut UnixStream) -> (u32, Vec<u8>) {
        let mut h = [0; 24];
        s.read_exact(&mut h).unwrap();
        let word = |at: usize| u32::from_le_bytes(h[at..at + 4].try_into().unwrap());
        let mut payload = vec![0; word(20) as usize];
        s.read_exact(&mut payload).unwrap();
        (word(16), payload)
    }
    fn send(s: &mut UnixStream, op: u16, flags: u32, words: &[u32]) -> (u32, Vec<u32>) {
        s.write_all(&frame(op, flags, &words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())).unwrap();
        let (status, out) = answer(s);
        // Messages of errors are text.
        (status, if status == 0 { out.chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect() } else { vec![] })
    }

    #[test]
    fn other_programs_drive_a_text() {
        let (front, inbox) = front("test");
        let mut models: Vec<Next> = (0..3).map(|_| Next::default()).collect();
        let about = About { socket: Some("unused".into()), kv: "f16".into(), architecture: "next".into(), ..Default::default() };
        let card = Arc::new(super::super::card(&mut models, &front.tokenizer, "test".into(), 100, "127.0.0.1:80".parse().unwrap(), about).unwrap());
        assert!(super::super::card(&mut models[..1], &front.tokenizer, "test".into(), 100, card.addr, card.about.clone()).is_err());
        let metrics = front.metrics.clone();
        let model = thread::spawn(move || host::run(models, inbox, &metrics, None, Default::default()));
        let connect = || {
            let (mine, theirs) = UnixStream::pair().unwrap();
            mine.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            let mut client = oecp::Client { card: card.clone(), metrics: front.metrics.clone(), calls: front.calls.clone(), mine: vec![] };
            (mine, thread::spawn(move || drop(client.serve(&theirs))))
        };
        let (mut a, first) = connect();
        a.write_all(&frame(1, 0, b"hello")).unwrap();
        assert_eq!(answer(&mut a), (0, b"hello".to_vec()));
        a.write_all(&frame(2, 0, b"")).unwrap();
        let j = J::parse(&answer(&mut a).1).unwrap();
        let J::Array(all) = j.get("models") else { panic!() };
        assert_eq!(all[0].get("exactness").get("greedy_batched_exact_max_width").number(), Some(4));
        assert_eq!(all[0].get("state_topology").get("kind").text(), Some("hybrid"));
        assert_eq!(all[0].get("features").get("verify_batch").text(), Some("supported"));
        assert_eq!(all[0].get("features").get("draft").text(), Some("absent"));
        let open = |s: &mut UnixStream, context: u32, print: u64, name: &str| {
            s.write_all(&frame(0x10, 0, &[&context.to_le_bytes()[..], &print.to_le_bytes(), name.as_bytes()].concat())).unwrap();
            let (status, out) = answer(s);
            if status == 0 { Ok(u32::from_le_bytes(out.try_into().unwrap())) } else { Err(status) }
        };
        assert_eq!((open(&mut a, 20, card.print + 1, "test"), open(&mut a, 101, card.print, "test"), open(&mut a, 20, card.print, "else")), (Err(3), Err(9), Err(2)));
        let id = open(&mut a, 20, card.print, "test").unwrap();
        // One text stays for requests, and a session belongs to its connection.
        let (mut b, second) = connect();
        assert_eq!(send(&mut b, 0x22, 0, &[id, 0]).0, 2);
        open(&mut b, 20, card.print, "test").unwrap();
        assert_eq!(open(&mut a, 20, card.print, "test"), Err(10));
        drop(b);
        second.join().unwrap();
        let other = open(&mut a, 20, card.print, "test").unwrap();
        assert_eq!(send(&mut a, 0x12, 0, &[other]), (0, vec![]));

        assert_eq!(send(&mut a, 0x20, 0, &[id, 1, 3]).0, 2);
        let (status, out) = send(&mut a, 0x20, 8, &[id, 0, 7, 8]);
        assert_eq!((status, &out[..2], out.len()), (0, &[9, 1][..], 12));
        assert_eq!(out[4..11], [1f32.to_bits(), 0.5f32.to_bits(), 0.25f32.to_bits(), 7, 77, 0, out[9 + 1]]);
        let (_, out) = send(&mut a, 0x21, 0, &[id, 0, 6, 7, 8]);
        assert_eq!((&out[..2], &out[4..]), (&[3, 3][..], &[7, 8, 9][..]));
        assert_eq!((send(&mut a, 0x21, 2, &[id, 0, 6]).0, send(&mut a, 0x21, 0, &[id, 5, 6]).0, send(&mut a, 0x21, 0, &[id, 0, 258]).0), (1, 1, 2));
        assert_eq!(send(&mut a, 0x21, 0, &[id; 70]).0, 1);
        assert_eq!(send(&mut a, 0x21, 0, &[&[id, 0][..], &[1; 65]].concat()).0, 9);
        assert_eq!((send(&mut a, 0x22, 0, &[id, 6]).0, send(&mut a, 0x22, 0, &[id, 1]).0, send(&mut a, 0x22, 0, &[id, 2]).0), (2, 5, 0));
        // Rounds stay in the width that is exact.
        let (_, out) = send(&mut a, 0x24, 0, &[id, 20, 50]);
        assert_eq!((&out[..5], &out[11..]), (&[4, 3, 3, 4, 0][..], &[21, 22, 23, 24][..]));
        let (_, out) = send(&mut a, 0x24, 1, &[id, 24, 50]);
        assert_eq!((&out[..4], &out[11..]), (&[1, 0, 0, 1][..], &[25][..]));
        assert_eq!(send(&mut a, 0x20, 0, &[&[id, 7][..], &[1; 14]].concat()).0, 9);
        // A failed pass leaves an empty text.
        assert_eq!((send(&mut a, 0x20, 0, &[id, 7, 200]).0, send(&mut a, 0x20, 0, &[id, 0, 5]).0), (11, 0));
        // Requests go on beside a session.
        let got = ask(&front, "/v1/completions", r#"{"model":"test","prompt":[1],"max_tokens":3,"return_token_ids":true}"#).unwrap();
        assert!(got.contains(r#""token_ids":[2,3,4]"#), "{got}");
        assert_eq!((send(&mut a, 0x11, 0, &[id]).0, send(&mut a, 0x20, 0, &[id, 0, 5]).0), (0, 0));
        assert_eq!([0, 0x23, 0x30, 0x31, 0x32, 0x77].map(|op| send(&mut a, op, 0, &[id]).0), [2, 1, 1, 1, 1, 1]);
        a.write_all(&frame(0x20, 0, &[1, 2, 3])).unwrap();
        assert_eq!(answer(&mut a).0, 2);
        a.write_all(&[b'x'; 24]).unwrap();
        assert_eq!((answer(&mut a).0, a.read(&mut [0]).unwrap()), (7, 0));
        first.join().unwrap();
        drop(front);
        model.join().unwrap();
    }
    #[test]
    fn a_cold_request_reads_everything() {
        let (front, inbox) = front("test");
        let metrics = front.metrics.clone();
        let model = thread::spawn(move || host::run(vec![Next::default()], inbox, &metrics, None, Default::default()));
        let body = |more: &str| format!(r#"{{"model":"test","prompt":[1,2,3,4],"max_tokens":2{more}}}"#);
        for (more, cached) in [("", 0), ("", 3), (r#","cold_cache":true,"no_drafts":true"#, 0), ("", 3)] {
            let got = ask(&front, "/v1/completions", &body(more)).unwrap();
            assert!(got.contains(&format!(r#""cached_tokens":{cached}"#)), "{more} {got}");
        }
        assert!(ask(&front, "/v1/completions", &body(r#","stream":true,"return_token_ids":true"#)).is_err());
        let j = front.metrics.oecp("1.0", false);
        assert_eq!((j.get("requests_total").number(), j.get("cache").get("prefix_tokens_reused").number()), (Some(4), Some(6)));
        drop(front);
        model.join().unwrap();
    }
}
