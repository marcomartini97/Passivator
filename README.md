# Passivator

Passivator is a lean LLM inference engine written in Rust. It uses only the standard library, and its GPU kernels are Rust too, compiled for NVIDIA cards with Oxide. There are no dependency crates and no external runtime: only the CUDA driver.

It is made to run mixture-of-experts models that are larger than the VRAM of one consumer card, and serves them through an OpenAI-compatible HTTP API.

## Features

### Expert cache with a lookup table

Dense weights stay in VRAM, and the most used experts fill the space that is left. The others wait in RAM or in the model file.

- **Lookup table:** each layer has a table (LUT) in VRAM with the address of every expert, or zero if it is not there. The GPU chooses the experts and looks them up itself, so a layer whose experts are all in VRAM does not wait for the CPU.
- **Misses:** experts that are not in VRAM run on the CPU or are copied to the GPU, whichever measures faster.
- **Swapping:** the engine counts how often each expert is used. Every few tokens, more used experts take the slots of less used ones, and the table is updated. When a longer text needs memory, experts give it back.

### Sliding window for context

Layers with sliding-window attention keep only the latest tokens of their window and some spare room. Older keys and values are dropped, so in those layers a longer context stops taking more memory. Layers with full attention still keep the whole text. The model decides which layers have a window: LFM3 and Hy4.1 Flash have both kinds.

### Drafts copied from the text

Replies often repeat what is already there, such as code that is being edited. When the latest tokens have come up before, the engine copies what followed them as a draft, and the model checks the whole draft in one pass. It keeps only the tokens that it would have chosen itself.

- **No draft model:** the copies need no second network and no VRAM for one. `--copy <n>` sets the most tokens copied at once (default 8, 0 turns it off).
- **Only while it helps:** the engine measures passes with and without drafts, and pauses copying when it does not save time.
- **Other sources:** `--draft-text <file>` adds a text that replies may quote, such as source code.

### Chats that wait outside VRAM

When the server runs out of VRAM for keys and values, idle chats move out instead of being lost. A chat that comes back is copied to the GPU again, and only its new tokens are read.

- **RAM first:** up to `--chats-mib`. The default has room for two chats of the full context, but is at least 1024 and otherwise at most a sixteenth of the free RAM.
- **Then files:** `--chats-dir <folder>` adds space on a drive, up to `--chats-disk-mib` (default 8192). Without a folder, or when that is full too, the oldest chats are dropped.
- **Temporary:** the files have no names while the server uses them, and are gone when it ends. Chats do not survive a restart.

### OECP 1.0

The server implements levels 0 and 1 of the [Open Engine Composition Protocol](https://github.com/joshuaswarren/neuralsplice/blob/main/docs/standard/SPEC.md):

- **Level 0:** other programs can ask over HTTP what the engine and its model can do.
- **Level 1:** they can drive a text token by token over a Unix socket: read a prompt, check candidate tokens, go back, or let the engine write.

Levels 2 and 3 are not implemented. The standard does not define the level 1 payloads, so their layout is Passivator's own. [API.md](API.md) describes it.

### Also included

- Chat, completions, responses and embeddings endpoints, with streaming and function calls
- Several replies at the same time
- Speculative decoding with a draft layer or a draft model
- Quantized keys and values
- Quantized weights in GGUF, safetensors and Basalt (EXL3) files
- PNG and JPEG images for models with a vision encoder

## Models

Qwen 3 (dense and MoE), Qwen 4, NemoChonk (Mistral 5 Nano), Hy4.1 Flash and LFM3. Not every feature works with every model.

## Cards

The program holds kernels for several generations of cards and takes the ones for yours when it starts. It also divides work by the number of cores of the card.

| Cards | Difference |
|---|---|
| All | FP4 weights (MXFP4, NVFP4) go through the products of signed bytes when a prompt is read. The input is rounded to eight bits, as it is for single tokens. |
| RTX 30 and later | Those products take 16 rows at a time. |
| RTX 40 and later | FP8 weights go through the products of E4M3, with the input rounded to E4M3. |
| A100, H100, B200 | Products of half floats take 16 columns at a time. |

FP4 and FP8 go this way for more than 32 tokens at a time and matrices of at least 1,024 rows, but not yet for the experts of a mixture. Only the RTX 20 kernels have been timed. The others were checked on such a card with equivalent instructions.

## Installation

You need:

- x86-64 Linux
- an NVIDIA card of the RTX 20 or GTX 16 series or newer, with driver 580 or newer (`libcuda.so`)
- `git` and [rustup](https://rustup.rs)

**1. Install Rust 1.99.1** with the parts that Oxide needs:

```sh
rustup toolchain install 1.99.1
rustup component add rust-src rustc-dev llvm-tools --toolchain 1.99.1
```

**2. Build the Oxide compiler.** Passivator is developed with this commit of [cuda-rust](https://github.com/NVIDIA/cuda-rust):

```sh
git clone https://github.com/NVIDIA/cuda-rust.git
cd cuda-rust
git checkout 92b68869333f8dc16146657942d95db292932b78
cd cuda-oxide
cargo oxide setup
```

This puts `librustc_codegen_cuda.so` in `~/.cargo/cuda-oxide`, where the build looks for it. The build warns if it is of another commit, and compiles the kernels again when it changes. If it fails, `cargo oxide doctor` says what is missing. The [Oxide installation guide](https://github.com/NVIDIA/cuda-rust/blob/main/cuda-oxide/cuda-oxide-book/getting-started/installation.md) covers its other requirements, such as the CUDA Toolkit and Clang.

**3. Build Passivator** in its own folder:

```sh
cargo +1.99.1 build --release --offline
```

The program is `target/release/passivator`. If the build warns that it was "built without the cuda backend", the driver or Oxide was not found, and the program can only inspect files and count tokens. `--features cpu` makes that smaller build on purpose.

## Running

Give it a GGUF file (the first one if it is split), a Basalt pack, or the folder of an LFM3 or Hy4.1 Flash model from Hugging Face.

Continue a text:

```sh
target/release/passivator run model.gguf "The capital of Italy is" --tokens 64
```

Start the server, then ask it something:

```sh
target/release/passivator serve model.gguf 127.0.0.1:8080 passivator --ctx 32768 --kv q8

curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"passivator","messages":[{"role":"user","content":"Hello"}]}'
```

Any OpenAI-compatible client works with `http://127.0.0.1:8080/v1` as its address. There is no authentication unless you add `--api-key-file <file>`.

| Option | Meaning |
|---|---|
| `--ctx <tokens>` | longest text (default 4096) |
| `--kv <format>` | format of keys and values, such as `f16` (default), `q8` or `q4` |
| `--parallel <n>` | replies written at the same time (default 4) |
| `--experts-mib <n>`, `--ram-mib <n>` | most VRAM and RAM for experts |
| `--copy <n>` | most tokens copied at once as a draft (default 8) |
| `--chats-dir <folder>` | where idle chats go when their RAM is full |
| `--mmproj <file>` | image projector, for models that read images |
| `--oecp-socket <path>` | socket for OECP level 1 |

Qwen 3 files take none of these options, and use `text` in place of `run`:

```sh
target/release/passivator text qwen3.gguf 64 "The capital of Italy is"
target/release/passivator serve qwen3.gguf 127.0.0.1:8080
```

The first replies of a large model are slower, until its experts have been read from the drive. `passivator --help` lists all commands and options, and [API.md](API.md) describes the server.

### Comparing a prompt with the benchmark

`run` reports the time from the start of inference to the first token, then the rate for the remaining tokens. For short prompts, compare time to first token. The default benchmark repeats a paragraph to reach 512 and 4096 tokens. To measure a specific prompt at its original length, use the same token IDs and copy limit for each run.

```sh
printf %s 'Create a singleton in C++' > prompt.txt
passivator bench "$model" --prompt-file prompt.txt --pp 7 --copy 8 --reps 3 --tokens 128
```

Set `model` to the model path first. The example uses seven tokens with the NemoChonk tokenizer. For another prompt or tokenizer, set `--pp` to the count printed by `run`. The repetitions share the expert cache. For repeated requests, keep `serve` running so they share that cache too.

## License

[Apache-2.0](LICENSE). Parts that come from other projects keep their own licenses, listed in [THIRD_PARTY.md](THIRD_PARTY.md).
