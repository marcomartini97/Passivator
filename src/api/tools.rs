//! Function calls in the formats of the models. Never executes anything.
//!
//! A model reads a list of functions and answers with calls as text. `Contract` holds what a request allows, `Filter`
//! takes the calls off a reply that comes in parts, and the methods of `Tools` know how each format looks.
use super::*;
use crate::tokenizer::{Part, Tools};

/// The most functions of a request, and calls of a reply.
const MOST: usize = 128;

pub(super) struct Contract {
    /// What the model reads about the functions.
    pub list: Vec<Part>,
    /// How the reply has to begin, so that it is a call.
    pub begun: Vec<Part>,
    /// Whether the reply has to be a JSON object.
    pub object: bool,
    format: Tools,
    /// The functions that may be called, with the schema of their parameters.
    functions: Vec<(String, J)>,
    required: bool,
    parallel: bool,
}
#[derive(Debug, PartialEq)]
pub(super) struct Call {
    pub name: String,
    /// A JSON object.
    pub arguments: String,
}
fn name(value: &J) -> Result<&str> {
    value
        .text()
        .filter(|s| {
            !s.is_empty()
                && s.len() <= 64
                && s.bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
        })
        .ok_or_else(|| Fault::bad("invalid function name"))
}
/// The calls of an earlier reply as the model wrote them, after `text`.
pub(super) fn history<'a>(format: Tools, text: bool, calls: impl Iterator<Item = &'a J>) -> Result<Vec<Part>> {
    let mut out = vec![];
    for f in calls {
        let arguments = match f.get("arguments").text() {
            Some(s) if s.trim().is_empty() => Some(J::Object(vec![])),
            Some(s) => J::parse(s.as_bytes()).filter(|j| matches!(j, J::Object(_))),
            None => None,
        };
        let arguments = arguments.ok_or_else(|| Fault::bad("function arguments must encode an object"))?;
        out.extend(format.call(text || !out.is_empty(), !out.is_empty(), name(f.get("name"))?, &arguments));
    }
    if let Tools::Tagged(tags) = format && !out.is_empty() {
        out.insert(0, Part::Tags(format.open().into()));
        out.push(Part::Tags(tags.group.1.into()));
    }
    Ok(out)
}

impl Tools {
    /// The tag that starts a call.
    fn open(self) -> &'static str {
        match self {
            Self::Tagged(tags) => tags.group.0,
            Self::Objects | Self::Blocks | Self::Bare => "<tool_call>",
            Self::Marks => "[TOOL_CALLS]",
        }
    }
    /// What the model reads about `functions`, each of them an object with `type` and `function`.
    fn list(self, functions: &[J]) -> Vec<Part> {
        if let Self::Tagged(tags) = self {
            let mut text = String::from("# Tools\n\nAvailable functions\n<tools>\n");
            for tool in functions {
                let mut spec = tool.get("function").clone();
                if let J::Object(fields) = &mut spec {
                    fields.retain(|(k, _)| k != "strict" && k != "defer_loading");
                }
                text.push_str(&spec.spaced());
                text.push('\n');
            }
            text.push_str("</tools>\n\nFor one or more calls, use ");
            let mut parts = vec![Part::Text(text), Part::Tags(self.open().into())];
            parts.extend(self.call(false, false, "{function-name}", &obj!("{argument-name}"=>"{argument-value}")));
            parts.push(Part::Tags(tags.group.1.into()));
            return parts;
        }
        if self == Self::Marks {
            // Only these fields, and the first ones always.
            let functions = functions.iter().map(|tool| {
                let f = tool.get("function");
                let or = |key, other: J| if f.get(key).null() { other } else { f.get(key).clone() };
                obj!("type"=>"function","function"=>obj!("name"=>f.get("name").clone(),"description"=>or("description", "".into()),"parameters"=>or("parameters", J::Object(vec![]))))
            });
            let text = J::Array(functions.collect()).spaced();
            return vec![Part::Tags("[AVAILABLE_TOOLS]".into()), Part::Text(text), Part::Tags("[/AVAILABLE_TOOLS]".into())];
        }
        if self == Self::Bare {
            let lines: Vec<String> = functions.iter().map(|tool| tool.get("function").spaced()).collect();
            return vec![Part::Tags("<tools>".into()), Part::Text(format!("\n{}\n", lines.join("\n"))), Part::Tags("</tools>".into())];
        }
        // The words that the Qwen models were trained with.
        let mut text = String::from(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for f in functions {
            text.push_str(&f.spaced());
            text.push('\n');
        }
        let (how, example) = if self == Self::Objects {
            (
                "</tools>\n\nFor each function call, return a json object with function name and arguments within ",
                "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n",
            )
        } else {
            (
                "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
                "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
            )
        };
        text.push_str(how);
        let mut out = vec![Part::Text(text)];
        if self == Self::Objects {
            out.extend([Part::Tags("<tool_call></tool_call>".into()), Part::Text(" XML tags:\n".into())]);
        }
        out.extend([Part::Tags("<tool_call>\n".into()), Part::Text(example.into()), Part::Tags("</tool_call>".into())]);
        out
    }
    /// One call. `later`: there is something before it in the message. `again`: another call.
    fn call(self, later: bool, again: bool, name: &str, arguments: &J) -> Vec<Part> {
        let body = match self {
            Self::Tagged(tags) => {
                let mut out = vec![Part::Tags(tags.call.0.into()), Part::Text(name.into())];
                if let J::Object(fields) = arguments {
                    for (k, v) in fields {
                        out.extend([Part::Tags(tags.key.into()), Part::Text(k.clone()),
                            Part::Tags(tags.separator.into()),
                            Part::Text(v.text().map_or_else(|| v.spaced(), String::from)),
                            Part::Tags(tags.end_value.into())]);
                    }
                }
                out.push(Part::Tags(tags.call.1.into()));
                return out;
            }
            Self::Marks => {
                return vec![
                    Part::Tags("[TOOL_CALLS]".into()),
                    Part::Text(name.into()),
                    Part::Tags("[ARGS]".into()),
                    Part::Text(arguments.spaced()),
                ];
            }
            Self::Objects => format!("{}\n", obj!("name"=>name,"arguments"=>arguments.clone()).spaced()),
            Self::Blocks | Self::Bare => {
                let mut body = format!("<function={name}>\n");
                if let J::Object(fields) = arguments {
                    for (key, value) in fields {
                        let value = value.text().map_or_else(|| value.spaced(), String::from);
                        body.push_str(&format!("<parameter={key}>\n{value}\n</parameter>\n"));
                    }
                }
                body + "</function>\n"
            }
        };
        let gap = match self {
            Self::Objects if later => "\n",
            Self::Bare if again => "\n\n",
            _ => "",
        };
        vec![Part::Tags(format!("{gap}<tool_call>\n")), Part::Text(body), Part::Tags("</tool_call>".into())]
    }
    /// The beginning of a call of any function, or of `name`.
    fn begin(self, name: Option<&str>) -> Vec<Part> {
        let (name, given) = (name.unwrap_or_default(), name.is_some());
        let mut out = vec![Part::Tags(match self {
            Self::Tagged(tags) => [tags.group.0, tags.call.0].concat(),
            Self::Marks => "[TOOL_CALLS]".into(),
            _ => "<tool_call>\n".into(),
        })];
        match self {
            _ if !given => {}
            Self::Tagged(_) => out.push(Part::Text(name.into())),
            Self::Marks => out.extend([Part::Text(name.into()), Part::Tags("[ARGS]".into())]),
            Self::Objects => out.push(Part::Text(format!("{{\"name\": \"{name}\", \"arguments\":"))),
            Self::Blocks | Self::Bare => out.push(Part::Text(format!("<function={name}>\n"))),
        }
        out
    }
    /// The call at the beginning of `s`, and what follows it. None if there is none, or not all of it.
    fn read<'a>(self, s: &'a str, functions: &[(String, J)]) -> Option<(String, J, &'a str)> {
        if let Self::Tagged(tags) = self {
            let s = s.strip_prefix(tags.call.0)?;
            let (name, mut rest) = s.split_at(s.find('<')?);
            let schema = functions.iter().find(|f| f.0 == name)?.1.get("properties");
            let mut fields: Vec<(String, J)> = vec![];
            while let Some(s) = rest.strip_prefix(tags.key) {
                let (key, s) = s.split_once(tags.separator)?;
                let (value, next) = s.split_once(tags.end_value)?;
                if fields.iter().any(|(k, _)| k == key) { return None; }
                fields.push((key.into(), typed(value, schema.get(key))));
                rest = next;
            }
            return Some((name.into(), J::Object(fields), rest.strip_prefix(tags.call.1)?));
        }
        let s = s.strip_prefix(self.open())?;
        match self {
            Self::Tagged(_) => None,
            Self::Objects => {
                let (call, n) = J::lead(s.as_bytes())?;
                let rest = s[n..].strip_prefix("</tool_call>")?;
                Some((call.get("name").text()?.into(), call.get("arguments").clone(), rest))
            }
            Self::Marks => {
                let (head, s) = s.split_once("[ARGS]")?;
                // Older versions of the format have an ID after the name.
                let name = head.split_once("[CALL_ID]").map_or(head, |h| h.0);
                let (arguments, n) = J::lead(s.as_bytes())?;
                Some((name.trim().into(), arguments, &s[n..]))
            }
            Self::Blocks | Self::Bare => {
                let (name, mut s) = s.trim_start().strip_prefix("<function=")?.split_once('>')?;
                let name = name.trim();
                let schema = functions.iter().find(|f| f.0 == name).map_or(&J::Null, |f| f.1.get("properties"));
                let mut fields: Vec<(String, J)> = vec![];
                loop {
                    s = s.trim_start();
                    if let Some(rest) = s.strip_prefix("</function>") {
                        let rest = rest.trim_start().strip_prefix("</tool_call>")?;
                        return Some((name.into(), J::Object(fields), rest));
                    }
                    let (key, rest) = s.strip_prefix("<parameter=")?.split_once('>')?;
                    let rest = rest.strip_prefix('\n').unwrap_or(rest);
                    let (value, rest) = block(rest)?;
                    if fields.iter().any(|f| f.0 == key) {
                        return None;
                    }
                    fields.push((key.into(), typed(value, schema.get(key))));
                    s = rest;
                }
            }
        }
    }
}
/// The value up to the tag that closes it, and what follows. The same tag inside a value, as in code about this format,
/// is not followed by another parameter or by the end of the function.
fn block(s: &str) -> Option<(&str, &str)> {
    const CLOSE: &str = "</parameter>";
    s.match_indices(CLOSE).find_map(|(at, _)| {
        let rest = &s[at + CLOSE.len()..];
        let next = rest.trim_start();
        let ends = next.starts_with("<parameter=") || next.starts_with("</function>");
        ends.then(|| (s[..at].strip_suffix('\n').unwrap_or(&s[..at]), rest))
    })
}
use super::json::typed;
/// Takes the calls off a reply that comes in parts, so that the text before them can be sent at once.
pub(super) struct Filter {
    /// None if the reply can have no calls.
    open: Option<&'static str>,
    /// Text that may still belong to a tag, or the calls once there is one.
    held: String,
    found: bool,
}
impl Filter {
    /// What `text` adds to the answer.
    pub fn take(&mut self, text: &str) -> String {
        let Some(open) = self.open else {
            return text.into();
        };
        self.held.push_str(text);
        if self.found {
            return String::new();
        }
        let end = match self.held.find(open) {
            Some(at) => {
                self.found = true;
                let calls = self.held.split_off(at);
                let text = std::mem::replace(&mut self.held, calls);
                return text.trim_end().into();
            }
            None => (1..open.len()).rev().find(|&n| self.held.ends_with(&open[..n])).map_or(self.held.len(), |n| self.held.len() - n),
        };
        // Space before a call belongs to nobody.
        let end = self.held[..end].trim_end().len();
        let tail = self.held.split_off(end);
        std::mem::replace(&mut self.held, tail)
    }
    /// What is left of the answer when the reply is over, and the calls as text.
    pub fn rest(self) -> (String, String) {
        if self.found { (String::new(), self.held) } else { (self.held, String::new()) }
    }
}

impl Contract {
    pub fn parse(j: &J, kind: Kind, chat: &Chat) -> Result<Self> {
        let format = chat.tools;
        let output = if kind == Kind::Response {
            j.get("text").get("format")
        } else {
            j.get("response_format")
        };
        let object = match output.get("type").text() {
            None if output.null() => false,
            Some("text") => false,
            Some("json_object") => true,
            _ => {
                return Err(Fault::bad(
                    "supported output formats are text and json_object",
                ));
            }
        };
        let tools = match j.get("tools") {
            J::Null => &[][..],
            J::Array(t) if t.len() <= MOST => t,
            _ => return Err(Fault::bad("invalid tools array")),
        };
        let choice = j.get("tool_choice");
        let (mut none, mut required, mut selected) = (false, false, None);
        match choice {
            J::Null => {}
            J::Text(s) if s == "none" => none = true,
            J::Text(s) if s == "auto" => {}
            J::Text(s) if s == "required" => required = true,
            J::Object(_) if choice.get("type").text() == Some("function") => {
                required = true;
                selected = Some(name(if kind == Kind::Chat {
                    choice.get("function").get("name")
                } else {
                    choice.get("name")
                })?);
            }
            _ => return Err(Fault::bad("unsupported tool_choice")),
        }
        let (mut functions, mut listed) = (vec![], vec![]);
        for tool in tools {
            if tool.get("type").text() != Some("function") {
                return Err(Fault::bad("only function tools are supported"));
            }
            let tool = match tool {
                // Responses have the fields of the function beside its type.
                J::Object(fields) if kind == Kind::Response => {
                    let fields = fields.iter().filter(|f| f.0 != "type").cloned().collect();
                    obj!("type"=>"function","function"=>J::Object(fields))
                }
                tool => tool.clone(),
            };
            let spec = tool.get("function");
            if boolean(spec.get("strict"))? {
                return Err(Fault::bad("strict schema enforcement is unsupported"));
            }
            let key = name(spec.get("name"))?;
            if selected.is_none_or(|target| target == key) {
                functions.push((key.to_owned(), spec.get("parameters").clone()));
            }
            // The model reads about all of them, so that a chat begins the same whatever is chosen.
            listed.push(tool);
        }
        if none {
            functions.clear();
            listed.clear();
        }
        if required && functions.is_empty() {
            return Err(Fault::bad("no matching function declared"));
        }
        if (object && !functions.is_empty())
            || (kind == Kind::Completion && (object || !functions.is_empty()))
        {
            return Err(Fault::bad("incompatible tool or output format"));
        }
        let mut begun = if required { format.begin(selected) } else { vec![] };
        if let Some((open, close)) = chat.thoughts.filter(|_| required) {
            // A model that thinks first would otherwise write its thoughts where the name belongs.
            begun.insert(0, Part::Tags(format!("{open}{close}")));
        }
        if let (Some(silent), Some((open, close))) = (chat.silent(), chat.thoughts) && !required && kind != Kind::Completion {
            let direct = [j.get("reasoning_effort"), j.get("reasoning").get("effort")].iter().any(|e| e.text() == Some(silent));
            begun.push(Part::Tags(if direct { format!("{open}{close}") } else { open.into() }));
        }
        let parallel = j.get("parallel_tool_calls").null() || boolean(j.get("parallel_tool_calls"))?;
        Ok(Self {
            list: if listed.is_empty() { vec![] } else { format.list(&listed) },
            begun,
            object,
            format,
            functions,
            required,
            parallel,
        })
    }
    pub fn filter(&self) -> Filter {
        Filter { open: (!self.functions.is_empty()).then(|| self.format.open()), held: String::new(), found: false }
    }
    /// The calls in what a `Filter` kept. `whole`: the model ended the reply itself. Otherwise the last call may be cut
    /// off, and only those before it count.
    pub fn calls(&self, text: &str, whole: bool) -> Result<Vec<Call>> {
        let (mut rest, mut calls) = (text, vec![]);
        let (marker, end) = if let Tools::Tagged(tags) = self.format && !rest.is_empty() {
            rest = rest.strip_prefix(tags.group.0).ok_or_else(|| Fault::new(502, "missing calls opener"))?;
            (tags.call.0, Some(tags.group.1))
        } else { (self.format.open(), None) };
        while rest.starts_with(marker) {
            let Some((name, arguments, next)) = self.format.read(rest, &self.functions) else {
                if whole {
                    return Err(Fault::new(502, "malformed model tool call"));
                }
                break;
            };
            if !self.functions.iter().any(|f| f.0 == name) || !matches!(arguments, J::Object(_)) {
                return Err(Fault::new(502, "unexpected function name or argument type"));
            }
            calls.push(Call { name, arguments: arguments.to_string() });
            // Text after a call has no place in a reply.
            rest = next.trim_start();
        }
        if let Some(end) = end && whole && (rest.trim() != end || calls.is_empty()) {
            return Err(Fault::new(502, "malformed tool call group"));
        }
        if !self.parallel {
            calls.truncate(1);
        }
        if whole && self.required && calls.is_empty() || calls.len() > MOST {
            return Err(Fault::new(502, "model did not satisfy the requested tool choice"));
        }
        Ok(calls)
    }
}
