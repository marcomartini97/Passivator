# Local text generation and OpenAI-compatible HTTP API

Build and start a local CUDA server with a single GGUF file.

```sh
cargo build --offline --release
target/release/passivator serve model.gguf 127.0.0.1:8080 passivator
```

The bind address and model name shown above are the defaults. Point a compatible client at `http://127.0.0.1:8080/v1` and send the configured model name. With no key configured the server accepts all requests without authentication, on any address. A client requiring an API key can use a placeholder in this mode. To require bearer authentication, put the key in a file, start the server with `--api-key-file <file>` and send the matching `Authorization: Bearer …` header. External binds without a key work, with a warning at the start: anyone who can reach the port can then use the server. The server provides plain HTTP only. Keep it on loopback or use a trusted TLS reverse proxy and appropriate access controls.

For plain prompt completion without the server, run `target/release/passivator text model.gguf 64 "Hello"`. This uses greedy sampling and prints the continuation. The existing `generate` command still accepts token IDs.

## Example request

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"passivator","messages":[{"role":"user","content":"Explain GPU memory in two sentences."}],"temperature":0.6,"top_p":0.9,"max_completion_tokens":80,"stream":true,"stream_options":{"include_usage":true}}'
```

## Endpoint coverage

| Method and route | Behavior |
|---|---|
| GET /health | Public liveness probe |
| GET /v1/models | Lists the loaded model |
| GET /v1/models/{id} | Retrieves the configured model |
| POST /v1/chat/completions | System, developer, user, assistant and tool messages, text and image content parts, multiple choices and streaming |
| POST /v1/responses | Stateless text or message input, instructions, function items, typed SSE events and usage |
| POST /v1/completions | Legacy text or token-ID prompts, including batches |
| GET /.well-known/oecp, GET /v1/oecp/capabilities, GET /v1/oecp/stats | What the server and its model can do, and counters, as in OECP 1.0 below |
| POST /v1/embeddings | Last-token final normalized hidden state for text or IDs, batches up to 64, float or little-endian base64 output |

Embeddings are decoder features. Their quality for retrieval has not been evaluated. The server does not implement a separate trained embedding model.

Temperature zero is greedy. Positive temperatures use Gumbel-max sampling. The server supports top_p, seed, logit_bias, frequency_penalty, presence_penalty and up to four stop strings. Penalties apply to generated tokens. Up to `--parallel` requests are read and written at the same time, and the others wait. Drafts (`--copy`, on by default, `--drafts`, `--draft-head`, `--draft-model` and `--draft-text`) change the speed but not how tokens are chosen. Only rounding can differ, as it does between passes of other sizes. Without a limit in the request, a chat or a response may use the rest of the context (1024 tokens for qwen3 and qwen3moe), and a legacy completion 256 tokens. Specify one of max_tokens, max_completion_tokens or max_output_tokens. Chat and legacy completions allow n from 1 to 8. Responses produces a single output. Normal chat and completion streams end in [DONE]. Responses uses named events and a completed or incomplete event. Usage includes sampled stop tokens.

Models that think before they answer send their thoughts as `reasoning_content` in chat messages and stream deltas. Responses leave them out, and completions have them in the text. `reasoning_effort`, or `reasoning.effort` in responses, takes the levels that the model knows: `high`, `low` and `max` for NemoChonk, `high` or `no_think` for Hy4.1 Flash, and none for the Qwen models. LFM3 only thinks or does not: `none` turns its thoughts off, and `low`, `medium` and `high` are all the same. An unknown level is an error that lists them. `max_tokens` includes the thoughts.

Images need a server started with `--mmproj`. They are `image_url` parts in chat messages and `input_image` parts in responses, PNG or JPEG, as data URLs in base64 (`data:image/png;base64,...`), up to 32 in a request of up to 64 MiB. Other URLs are refused, since the server fetches nothing for a client. The `detail` field is ignored: `--image-tokens` sets the most tokens of each, by default 4096 or half of `--ctx`. NemoChonk makes up to 3025 of a large image, and fewer hide small text.

Function tools may use auto, none, required or a named choice. Passivator never executes them: clients check the arguments, run the functions they allow and send the results in a new request with the history. Each model reads and writes calls in the format it was trained with:

| Models | List of functions | A call | A result |
|---|---|---|---|
| Qwen 3 | in the first system message | a JSON object in `<tool_call>` | `<tool_response>` in a user turn |
| Qwen 4 | in the first system message | `<function=...>` with a block for each parameter | a turn of the `tool` role |
| NemoChonk | `[AVAILABLE_TOOLS]` before the first user message | `[TOOL_CALLS]name[ARGS]{...}` | `[TOOL_RESULTS]` |

Clients see none of this, only the usual `tool_calls` or `function_call` items. In streams, thoughts and the text before a call arrive as they are written, and the calls at the end of the reply. Text after a call is dropped. Qwen 4 writes values without a type, so they get the type in the schema, and what does not fit stays text. Schemas are not enforced otherwise, and `strict` is refused. With `required` or a named function, the server writes the beginning of the call itself, and NemoChonk does not think first. `parallel_tool_calls: false` keeps the first call. Results may come in any order if they have the IDs of their calls. Send `reasoning_content` back with a message that has calls, and NemoChonk reads its thoughts again. A malformed call, or one of an undeclared function, is an error with status 502, or an `error` event in a stream. If the token limit cuts a call off, only the whole calls before it are sent, with the finish reason `length`.

JSON object mode checks the text at the end, so it arrives all at once. Strict JSON Schema, constrained decoding, built-in hosted tools, log probabilities, stored responses, previous_response_id, audio and image generation are unsupported. This is a local inference API subset.

## Other programs that work with the engine (OECP 1.0)

The server follows levels 0 and 1 of the [Open Engine Composition Protocol](https://github.com/joshuaswarren/neuralsplice/blob/main/docs/standard/SPEC.md). Levels 2 (moving the state of a text) and 3 (single layers) are not implemented: they are reported as absent and refused with `OECP_ERR_UNSUPPORTED`.

Level 0 is always on, behind the API key if there is one. `GET /.well-known/oecp` describes the loaded model, `GET /v1/oecp/stats` counts tokens and drafts. Requests for text take three more fields, for replies that can be compared: `no_drafts`, `cold_cache` (reads the whole prompt again) and, without streaming and not in responses, `return_token_ids` (adds `token_ids` to each choice, with the token that ended it). With `temperature` 0 they give the same text each time if `exactness.reference_mode` is true. It is false for models with experts: which of them the CPU computes depends on measured times, and it rounds in another way than the GPU.

Level 1 needs `--oecp-socket <path>` and `--parallel` 2 or more. Another program then reads a prompt, checks candidates for the next tokens, goes back, or lets the engine write with its own drafts, over a Unix socket that only the same user can open. The API key does not apply there. A session takes one of the parallel texts until it is closed or its connection ends, and one text always stays for requests.

Every frame has the 24 bytes of the standard: `OECP`, version 1 (u16), operation (u16), request (u64), flags of the request or status of the reply (u32), length of the payload (u32, at most 65,536). An error has its message as the payload. All numbers are little-endian. **The standard does not say how the payloads look, so these layouts are Passivator's own.** Other programs need to be written for them:

| Operation | Request | Reply |
|---|---|---|
| 0x01 ping | anything | the same |
| 0x02 capabilities | empty | the JSON of level 0 |
| 0x10 open | context u32, vocabulary fingerprint u64, model name | session u32 |
| 0x11 reset, 0x12 close | session u32 | empty |
| 0x20 prefill | session u32, tokens so far u32, tokens u32... | next token u32, whether it ends the reply u32, microseconds u64, metrics if asked |
| 0x21 verify_batch | session u32, 0 u32, up to 64 tokens u32... | rows u32, place of the first token that ends a reply u16 (from 1, 0: none), 0 u16, microseconds u64, best next token after each row u32..., metrics of each row if asked |
| 0x22 commit_rewind | session u32, tokens to keep u32 | empty |
| 0x24 managed_round | session u32, last token u32, most drafts u32 | new tokens u32, offered u32, accepted u32, rows u32, place of the end u16, 0 u16, microseconds for drafts, check and going back u64 each, tokens u32..., metrics of the last if asked |

- Flags of open: 1 cold cache and 2 metrics are accepted, but change nothing: sessions always start empty, and metrics come with each request that asks. 4 lets managed rounds draft past the exact width.
- Flags of verify_batch: 1 stops after a wrong candidate, 4 reads all at once even if that is not exact, 8 metrics. Of managed_round: 1 no drafts, 4 metrics. Of prefill: 8 metrics. Others are refused.
- Metrics are the 32 bytes of `oecp_step_metrics`.
- `greedy_batched_exact_max_width` is measured when the server starts, on a short sample: the most tokens in a pass (up to 8) that gave the same best tokens as one at a time. Wider checks are split. It is 1 for models with experts, so their managed rounds have no drafts without flag 4 of open.
- Going back is possible to any place in dense models. The others keep copies of their state and read on from there. The last 64 tokens after the prompt can always be reached, unless memory for the copies runs short. Otherwise the answer is `OECP_ERR_ROLLBACK_RANGE`, and nothing has changed.

## Limits and model support

The active Cargo package has no third-party crates. The tokenizer uses GGUF vocabulary and ranked merges, Rust character classification and the chat layouts of Qwen (without thinking) and Mistral (with it). It does not interpret arbitrary chat templates or implement a full Unicode normalization library. Results can differ from a reference tokenizer. Current tests use synthetic models exclusively.

One thread keeps a CUDA engine and the model resident. The network side admits 256 connections and queues up to 128 replies. HTTP/1.1 uses one request per connection. Request headers are limited to 16 KiB, and JSON to 64 nesting levels. Three limits grow with `--ctx`: a body has at most 1 MiB or 16 bytes for each token of the context, whichever is more, and 64 MiB on top if the model reads images. It has at most 100,000 values or 2 for each token, and 1,024 messages or 1 for each token. The server accepts Content-Length and simple chunked bodies. A socket write failure stops the stream when the next output is delivered. The service has no TLS or persistent conversation database.

Qwen 4 and NemoChonk write several replies at the same time, up to `--parallel` (1 to 64, default 4). Dense qwen3 and qwen3moe write one at a time. Each GPU pass has one token of every running reply, and a request that arrives joins at the next pass. A new prompt is read in parts between the passes of the others, so that they go on writing. Requests wait in line when all places are taken. A new request goes to the place whose text begins most like it, and reads only the rest. Models that cannot go back to any place keep up to four places of a text to go on from: the end of the last prompts, one near the end of a long prompt, for the same documents with another question, and the end of the instructions and functions, for new chats that begin with the same ones.

The replies share the memory for keys and values: at most half of what the experts have in VRAM. It grows with the texts, and each may reach `--ctx`. When it runs out, idle texts leave the VRAM first. They stay in RAM (`--chats-mib`, default: two chats of the full context, but at least 1024 and otherwise at most a sixteenth of the free RAM) and then in files (`--chats-dir`), the oldest are dropped when both are full, and a request that goes on from one of them reads only what is new. A text is only used again for requests with the same `safety_identifier` or `user` field, or with none if it had none. None of them outlives the server. Then the newest reply waits and is read again later, without a gap or a repetition in what its client gets. The same greedy request can give different text when others run beside it, because an expert computes with other rounding on the CPU than on the GPU.

Dense qwen3 and qwen3moe with separate stacked gate, up and down expert tensors are supported. The CLI defaults to reserving the smaller of 512 MiB and one quarter of free VRAM for non-weight use. Give an explicit weight budget with `--weights-mib` to leave more room for KV state. When experts exceed this budget, GPU routing returns a compact selection plan to the host. A shared least-recently-used cache loads missing packed expert slices from the GGUF file. GPU kernels perform the projections, activation and weighted sum. Paging requires room for all common weights and at least one expert. The budget counts tensor payloads and does not guarantee that a given context fits. Keep the model file unchanged while serving.

## Verification

Run `cargo test --offline -- --include-ignored --test-threads=1` on a host with CUDA, Oxide and loopback access. The synthetic fixtures exercise routing, eviction, endpoints, authentication, UTF-8 streaming, split stop strings and function-call translation. No real model files are required for these tests.

## Lines in the terminal

`serve` prints a line every 5 seconds while requests run or wait, and one after the last of them:

    2 running, 0 waiting, 7 done | reading 1020.5 tok/s | writing 43.1 tok/s | first token after 0.42 s | context 12% full

`done` counts since the start. The rest is about the last 5 seconds: the speeds are tokens by the time of the passes that read prompts or write replies, for all requests together, so time without work does not lower them. A pass counts when it is complete. The end of a prompt is read together with the reply, and `reading` leaves it out.

## Prometheus and vLLM dashboards

Scrape `GET /metrics` on the same port as the API. It serves Prometheus text format 0.0.4 directly from a snapshot, even during generation. Add this job to your Prometheus configuration.

```yaml
scrape_configs:
  - job_name: vllm
    scrape_interval: 15s
    metrics_path: /metrics
    static_configs:
      - targets: ["127.0.0.1:8080"]
    # Enable when the server has --api-key-file.
    # authorization:
    #   type: Bearer
    #   credentials_file: /etc/prometheus/passivator.key
```

With authentication enabled, put the raw key in the credentials file on the Prometheus host. The example assumes both processes share the loopback interface.

The [vLLM metrics](https://docs.vllm.ai/en/stable/usage/metrics/) subset uses the served `model_name` and `engine="0"`. Counters reset on process restart. For generated tokens per second and p95 time to first token in seconds, use these PromQL queries.

```promql
sum by (model_name) (rate(vllm:generation_tokens_total[5m]))
```

```promql
histogram_quantile(0.95, sum by (le, model_name) (rate(vllm:time_to_first_token_seconds_bucket[5m])))
```

- Running and waiting gauges count HTTP jobs, including embeddings. Admission rejections count failed inference queue submissions. Embeddings produce no generation statistics.
- Every choice counts as a sequence of its own. Prompt counters include repeated prefill. Generation counters include sampled stop tokens and work performed before cancellation. Success counts completed sequences by `finished_reason` (stop or length).
- Queue time ends at worker dispatch. First-token and end-to-end timings start at enqueue and end at the first and last samples respectively, including earlier choices in the same job. Inference timing starts at each sequence. Inter-token latency measures consecutive samples, including time blocked on streaming output. Histogram buckets are local to Passivator.
- `vllm:kv_cache_usage_perc` is the fraction of the token slots of all texts that is filled. Passivator has no shared vLLM block pool. Dashboards for prefix caching, preemption, or distributed execution have no corresponding series.
