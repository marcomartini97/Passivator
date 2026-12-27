use super::*;
pub(super) fn base64(v: &[f32]) -> String {
    let table = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let bytes: Vec<_> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let n = (chunk[0] as usize) << 16
            | (chunk.get(1).copied().unwrap_or(0) as usize) << 8
            | chunk.get(2).copied().unwrap_or(0) as usize;
        for (i, shift) in [18, 12, 6, 0].into_iter().enumerate() {
            out.push(if i > chunk.len() {
                '='
            } else {
                table[(n >> shift) & 63] as char
            });
        }
    }
    out
}
pub(super) struct Output<'a, 'r> {
    kind: Kind,
    reply: &'a Reply<'r>,
    model: &'a str,
    id: String,
    item: String,
    created: u64,
    prompt: usize,
    /// Tokens of the prompts that did not have to be read again.
    pub cached: usize,
    generated: usize,
    stream: bool,
    include: bool,
    index: u32,
    sequence: u32,
    choices: Vec<J>,
    /// The tokens of the current reply, if they are wanted.
    pub ids: Option<Vec<u32>>,
    text: String,
    thoughts: String,
    stopped: bool,
    /// Whether the message item of a response has begun.
    open: bool,
    /// The finished items of a response.
    items: Vec<J>,
}
impl<'a, 'r> Output<'a, 'r> {
    pub fn new(
        kind: Kind,
        reply: &'a Reply<'r>,
        model: &'a str,
        seq: u64,
        prompt: usize,
        stream: bool,
        include: bool,
    ) -> Self {
        let created = now();
        let tag = match kind {
            Kind::Chat => "chatcmpl-",
            Kind::Completion => "cmpl-",
            Kind::Response => "resp_",
        };
        Self {
            kind,
            reply,
            model,
            id: format!("{tag}{created:x}{seq:08x}"),
            item: format!("msg_{created:x}{seq:08x}"),
            created,
            prompt,
            cached: 0,
            generated: 0,
            stream,
            include,
            index: 0,
            sequence: 0,
            choices: vec![],
            ids: None,
            text: String::new(),
            thoughts: String::new(),
            stopped: false,
            open: false,
            items: vec![],
        }
    }
    fn usage(&self) -> J {
        let total = self.prompt + self.generated;
        if self.kind == Kind::Response {
            obj!("input_tokens"=>self.prompt,"input_tokens_details"=>obj!("cached_tokens"=>self.cached),"output_tokens"=>self.generated,"output_tokens_details"=>obj!("reasoning_tokens"=>0),"total_tokens"=>total)
        } else {
            obj!("prompt_tokens"=>self.prompt,"prompt_tokens_details"=>obj!("cached_tokens"=>self.cached),"completion_tokens"=>self.generated,"total_tokens"=>total)
        }
    }
    fn envelope(&self, choices: J, usage: bool) -> J {
        let object = match (self.kind, self.stream) {
            (Kind::Chat, true) => "chat.completion.chunk",
            (Kind::Chat, false) => "chat.completion",
            _ => "text_completion",
        };
        let mut j = obj!("id"=>self.id.as_str(),"model"=>self.model,"object"=>object,"created"=>self.created,"choices"=>choices);
        if usage {
            j.set("usage", self.usage());
        } else if self.include {
            j.set("usage", J::Null);
        }
        j
    }
    fn choice(&self, text: J, role: bool, reason: J) -> J {
        let mut j = obj!("index"=>self.index,"finish_reason"=>reason,"logprobs"=>J::Null);
        if self.kind == Kind::Chat {
            let mut msg = obj!("content"=>text);
            if role {
                msg.set("role", "assistant");
            }
            if !self.stream && !self.thoughts.is_empty() {
                msg.set("reasoning_content", self.thoughts.as_str());
            }
            if self.stream && !j.get("finish_reason").null() {
                msg = J::Object(Default::default());
            }
            j.set(if self.stream { "delta" } else { "message" }, msg);
        } else {
            j.set("text", text);
        }
        j
    }
    fn chunk(&self, choice: J) -> Result<()> {
        self.reply.event(
            None,
            &self.envelope(J::Array(vec![choice]), false).to_string(),
        )
    }
    fn part(&self, done: bool) -> J {
        obj!("type"=>"output_text","text"=>if done{self.text.as_str()}else{""},"annotations"=>Vec::<J>::new(),"logprobs"=>Vec::<J>::new())
    }
    fn item(&self, done: bool) -> J {
        obj!("id"=>self.item.as_str(),"type"=>"message","role"=>"assistant","status"=>if !done{"in_progress"}else if self.stopped{"completed"}else{"incomplete"},"content"=>if done{vec![self.part(true)]}else{vec![]})
    }
    fn response(&self, done: bool) -> J {
        let status = if !done {
            "in_progress"
        } else if self.stopped {
            "completed"
        } else {
            "incomplete"
        };
        obj!("id"=>self.id.as_str(),"object"=>"response","model"=>self.model,"created_at"=>self.created,"status"=>status,"error"=>J::Null,
 "incomplete_details"=>if done&&!self.stopped{obj!("reason"=>"max_output_tokens")}else{J::Null},
 "output"=>self.items.clone(),"usage"=>if done{self.usage()}else{J::Null},
 "parallel_tool_calls"=>false,"tool_choice"=>"none","tools"=>Vec::<J>::new(),"metadata"=>J::Object(Default::default()),"store"=>false,"text"=>obj!("format"=>obj!("type"=>"text")))
    }
    /// Tells what happens in a response, if it is a stream.
    fn event(&mut self, kind: &str, mut j: J) -> Result<()> {
        if !self.stream {
            return Ok(());
        }
        j.set("type", kind);
        j.set("sequence_number", self.sequence);
        self.sequence += 1;
        self.reply.event(Some(kind), &j.to_string())
    }
    pub fn start(&mut self, index: u32) -> Result<()> {
        self.index = index;
        self.text.clear();
        self.thoughts.clear();
        if self.stream {
            match self.kind {
                Kind::Chat => self.chunk(self.choice("".into(), true, J::Null))?,
                Kind::Response => {
                    self.event("response.created", obj!("response"=>self.response(false)))?;
                    self.event(
                        "response.in_progress",
                        obj!("response"=>self.response(false)),
                    )?;
                }
                Kind::Completion => {}
            }
        }
        Ok(())
    }
    /// Thoughts before the answer. Responses have no place for them.
    pub fn think(&mut self, text: &str) -> Result<()> {
        if self.kind != Kind::Chat {
            return Ok(());
        }
        if self.stream {
            return self.chunk(obj!("index"=>self.index,"finish_reason"=>J::Null,"logprobs"=>J::Null,"delta"=>obj!("reasoning_content"=>text)));
        }
        self.thoughts.push_str(text);
        Ok(())
    }
    /// Begins the message item of a response.
    fn open(&mut self) -> Result<()> {
        if self.open {
            return Ok(());
        }
        self.open = true;
        let at = self.items.len();
        self.event("response.output_item.added", obj!("output_index"=>at,"item"=>self.item(false)))?;
        self.event("response.content_part.added", obj!("item_id"=>self.item.as_str(),"output_index"=>at,"content_index"=>0,"part"=>self.part(false)))
    }
    fn close(&mut self) -> Result<()> {
        self.open = false;
        let at = self.items.len();
        self.event("response.output_text.done", obj!("item_id"=>self.item.as_str(),"output_index"=>at,"content_index"=>0,"text"=>self.text.as_str(),"logprobs"=>Vec::<J>::new()))?;
        self.event("response.content_part.done", obj!("item_id"=>self.item.as_str(),"output_index"=>at,"content_index"=>0,"part"=>self.part(true)))?;
        let item = self.item(true);
        self.items.push(item.clone());
        self.event("response.output_item.done", obj!("output_index"=>at,"item"=>item))
    }
    pub fn delta(&mut self, text: &str) -> Result<()> {
        if self.kind == Kind::Response {
            self.open()?;
            self.text.push_str(text);
            return self.event("response.output_text.delta", obj!("item_id"=>self.item.as_str(),"output_index"=>self.items.len(),"content_index"=>0,"delta"=>text,"logprobs"=>Vec::<J>::new()));
        }
        self.text.push_str(text);
        if self.stream { self.chunk(self.choice(text.into(), false, J::Null)) } else { Ok(()) }
    }
    /// Ends a reply with the functions that it calls.
    pub fn end(&mut self, finish: Finish, calls: &[tools::Call]) -> Result<()> {
        self.generated += finish.tokens as usize;
        self.stopped = finish.stopped;
        if self.kind == Kind::Response {
            // A response without any item would be no answer.
            if self.open || calls.is_empty() {
                self.open()?;
                self.close()?;
            }
            return calls.iter().enumerate().try_for_each(|(i, c)| self.call(i, c));
        }
        let calls: Vec<J> = calls.iter().enumerate().map(|(i, c)| {
            let mut call = obj!("id"=>format!("call_{}_{}_{i}",self.item,self.index),"type"=>"function","function"=>obj!("name"=>c.name.as_str(),"arguments"=>c.arguments.as_str()));
            if self.stream {
                call.set("index", i);
            }
            call
        }).collect();
        let reason = J::from(match (finish.stopped, calls.is_empty()) {
            (false, _) => "length",
            (true, true) => "stop",
            (true, false) => "tool_calls",
        });
        if self.stream {
            if !calls.is_empty() {
                self.chunk(obj!("index"=>self.index,"finish_reason"=>J::Null,"logprobs"=>J::Null,"delta"=>obj!("tool_calls"=>calls)))?;
            }
            return self.chunk(self.choice("".into(), false, reason));
        }
        let text = if self.text.is_empty() && !calls.is_empty() { J::Null } else { self.text.as_str().into() };
        let mut choice = self.choice(text, true, reason);
        if !calls.is_empty() {
            let mut message = choice.get("message").clone();
            message.set("tool_calls", calls);
            choice.set("message", message);
        }
        if let Some(ids) = self.ids.take() {
            choice.set("token_ids", ids.into_iter().map(J::from).collect::<Vec<_>>());
        }
        self.choices.push(choice);
        Ok(())
    }
    /// The item of a call in a response.
    fn call(&mut self, i: usize, c: &tools::Call) -> Result<()> {
        let (at, id) = (self.items.len(), format!("fc_{}_{i}", self.item));
        let mut item = obj!("type"=>"function_call","id"=>id.as_str(),"call_id"=>format!("call_{}_{i}",self.item),"name"=>c.name.as_str(),"arguments"=>"","status"=>"in_progress");
        self.event("response.output_item.added", obj!("output_index"=>at,"item"=>item.clone()))?;
        self.event("response.function_call_arguments.delta", obj!("output_index"=>at,"item_id"=>id.as_str(),"delta"=>c.arguments.as_str()))?;
        self.event("response.function_call_arguments.done", obj!("output_index"=>at,"item_id"=>id.as_str(),"name"=>c.name.as_str(),"arguments"=>c.arguments.as_str()))?;
        item.set("arguments", c.arguments.as_str());
        item.set("status", "completed");
        self.items.push(item.clone());
        self.event("response.output_item.done", obj!("output_index"=>at,"item"=>item))
    }
    pub fn finish(mut self) -> Result<()> {
        if self.kind == Kind::Response {
            if !self.stream {
                return self.reply.send(self.response(true));
            }
            let kind = if self.stopped { "response.completed" } else { "response.incomplete" };
            self.event(kind, obj!("response"=>self.response(true)))
        } else if self.stream {
            if self.include {
                self.reply
                    .event(None, &self.envelope(J::Array(vec![]), true).to_string())?;
            }
            self.reply.event(None, "[DONE]")
        } else {
            let choices = std::mem::take(&mut self.choices);
            self.reply.send(self.envelope(J::Array(choices), true))
        }
    }
}
