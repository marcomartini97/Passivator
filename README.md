# Passivator

Passivator is a lean LLM inference engine written in Rust. It uses only the standard library, and its GPU kernels are Rust too, compiled for NVIDIA cards with Oxide. A second backend runs the same models on other cards through Vulkan compute. One program holds both, `--gpus` chooses, and one model can [run on both at once](#cuda-and-vulkan-together). Without a card, or with `--cpu`, everything runs on the CPU. There are no dependency crates and no external runtime: only the CUDA or Vulkan driver.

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

Qwen 4, NemoChonk (Mistral 5 Nano), Hy4.1 Flash and LFM3. Not every feature works with every model.

## Cards

The program holds kernels for several generations of cards and takes the ones for yours when it starts. It also divides work by the number of cores of the card.

| Cards | Difference |
|---|---|
| All | FP4 weights (MXFP4, NVFP4) go through the products of signed bytes when a prompt is read. The input is rounded to eight bits, as it is for single tokens. |
| RTX 30 and later | Those products take 16 rows at a time. |
| RTX 40 and later | FP8 weights go through the products of E4M3, with the input rounded to E4M3. |
| A100, H100, B200 | Products of half floats take 16 columns at a time. |

FP4 and FP8 go this way for more than 32 tokens at a time and matrices of at least 1,024 rows, but not yet for the experts of a mixture. Only the RTX 20 kernels have been timed. The others were checked on such a card with equivalent instructions.

### Vulkan

The differences to CUDA:

- `--gpus` and `--split` distribute large matrices and expert layers. Transfers between devices pass through host memory. Small, head-specific and EXL3 dense matrices stay on the first device.
- `--profile` and `--flame` use GPU timestamps. On queues without timestamps they measure elapsed time with a wait around each dispatch.
- The GPU chooses experts. Layers with all experts resident in a common layout run entirely on that device. Other layers return the choices and input rows to the CPU once. In a prompt, some of the misses in supported formats are copied to the GPU and the CPU runs the others, split so that both should finish together. When a single token is computed, misses run on the CPU.
- Matrices in formats without a Vulkan kernel become half floats, or floats if their values are too large, and take more memory.
- Vulkan uses the driver's current memory budget with `VK_EXT_memory_budget`. On Windows, where that promises more than fits, it leaves 640 MiB of it free, and gives memory back when Windows moves some of it to RAM, as when a game starts. A limit such as `--gpus 0:vulkan=5000` turns both off. On drivers without it, the estimate excludes other programs. For a shared card, set `--experts-mib`.

### CUDA and Vulkan together

One model can share GPUs of both backends, such as an NVIDIA card with CUDA and an AMD or Intel card with Vulkan:

```sh
target/release/passivator run model.gguf "The capital of Italy is" --gpus 0:cuda,1:vulkan
```

`passivator devices` lists the numbers. The first GPU leads: it runs all that is not shared. The others share the large matrices and the experts, as `--split` says:

- `all` shares both. It makes room for models that are too large for one card, but reading and writing can be several times slower, as every shared product is waited for. `all:3,1` gives the first GPU three times as much of the matrices.
- `experts` gives each GPU the experts of some layers. It is faster, but the first GPU needs room for all the matrices.

Without `--split`, multiple GPUs use `all`. Use `--split experts` to keep the dense matrices on the first GPU.

For a GGUF mixture of experts on different backends, `all` measures matrix throughput and transfer latency at startup when the dense weights fit in two thirds of the first GPU's free memory and there is no separate draft model. It divides large matrices in proportion to measured speed and keeps smaller products local when the round trip would take longer. Explicit ratios such as `--split all:1,1` skip this calibration and use the standard 4 MiB threshold.

When experts exceed the combined VRAM budget, startup times a resident expert layer on each GPU for one token and 512 prompt rows. Slower GPUs get fewer layers. With different backends, both GPUs can work on different rows of a long prompt within a shared layer. When the expert weights also fit in RAM, the warm-up checks whether short passes would finish faster using the first GPU and CPU. The startup log reports timings and layer counts. If the GPUs cannot run the same formats or hold a complete trial layer, placement uses memory capacity.

Rows pass between the backends through host memory, once there and once back for each shared matrix or layer of experts. Experts that fit in no VRAM run in RAM or are copied to the GPU of their layer, as on a single card.

Each GPU may have a limit of VRAM in MiB. Both backends can then also share one card, which is useful for tests:

```sh
target/release/passivator run model.gguf "The capital of Italy is" --gpus 0:cuda=5200,0:vulkan=2000 --split experts
```

The limit covers weights, experts, caches and the memory of passes, but not the few hundred MiB that the driver needs itself. Without limits, two backends on one card take memory from each other until one of them runs out.

This was tested with both backends on one RTX 2080 SUPER, in both orders, but not yet with two different cards.

## Installation

You need:

- x86-64 Linux, or Windows 10 or newer ([its own steps](#windows))
- an NVIDIA card of the RTX 20 or GTX 16 series or newer, with driver 580 or newer (`libcuda.so`), or another card with a Vulkan driver, or none for the CPU alone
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

The program is `target/release/passivator`. The build adds each backend that this machine has the parts for, and warns about one that it leaves out:

| Backend | Needs |
|---|---|
| CUDA | `libcuda.so` of the NVIDIA driver, and Oxide from step 2 |
| Vulkan | `libvulkan.so` of the Vulkan loader. Some distributions have it in a package for development, such as `libvulkan-dev` |

For Vulkan alone, step 2 and the additional parts of step 1 are not needed. The finished program needs the libraries of all backends that it was built with. Without any of them, the program runs everything on the CPU, and needs only Rust.

### Windows

Install [rustup](https://rustup.rs) with the C++ build tools that it asks for, and [Git for Windows](https://gitforwindows.org), whose shell starts the compiler of the kernels. For CUDA, also follow the [Windows guide of Oxide](https://github.com/NVIDIA/cuda-rust/blob/main/cuda-oxide/cuda-oxide-book/getting-started/windows.md) for the CUDA Toolkit, LLVM and `libffi`, then do steps 1 and 2 above in a developer PowerShell with the variables of that guide. Step 2 then puts `rustc_codegen_cuda.dll` in `%USERPROFILE%\.cargo\cuda-oxide`. After that, any terminal can build Passivator in its own folder:

```sh
rustup toolchain install 1.99.1
cargo +1.99.1 build --release --offline
```

The program is `target\release\passivator.exe`. The build looks for the drivers in `C:\Windows\System32`:

| Backend | Needs |
|---|---|
| CUDA | `nvcuda.dll` of the NVIDIA driver, and Oxide from step 2. Without Oxide, the kernels of a build on another machine do as well: copy its folder `target/oxide` to the same place. They must be from the same source, and are the same for both systems |
| Vulkan | `vulkan-1.dll`, which comes with the graphics driver |

Linux can also build it, with MinGW-w64 and `rustup target add x86_64-pc-windows-gnu --toolchain 1.99.1`:

```sh
cargo +1.99.1 build --release --offline --target x86_64-pc-windows-gnu
```

Such a program has the backends of the machine that built it, and does not start on one without their DLLs.

What differs on Windows:

- Sessions over Unix sockets are not available.
- With the usual NVIDIA driver (WDDM), CUDA does not let the GPU wait for experts that the CPU runs. The CPU then waits for them before it queues the next work of the layer, which can be a little slower if they do not all fit in VRAM.
- That driver never refuses VRAM, but moves what does not fit to RAM, which is many times slower. So CUDA takes at most what is free when the program starts, unless `--gpus` sets a limit. Close programs that use much VRAM before.
- CUDA and Vulkan passed the tests on Windows 11 with one RTX 2080 SUPER. The CPU and Vulkan were also tested with Wine.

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
| `--gpus <0:cuda or 0:vulkan>` | which GPU, as `passivator devices` lists them. `0` alone, the default, means CUDA if there is such a card, otherwise Vulkan. Several, such as `0:cuda,1:vulkan`, share the model, also [across backends](#cuda-and-vulkan-together). `0:cuda=6000` uses at most 6000 MiB of its VRAM |
| `--cpu` | runs all on the CPU, whatever `--gpus` says. The default if there is no card. It is slower, and `--profile` does not work there |
| `--split <all, matrices or experts>` | what several GPUs share: rows of large matrices, layers of experts or both. The default is `all`. `all:3,1` gives the first three times as much of the matrices |
| `--ctx <tokens>` | longest text (default 4096) |
| `--kv <format>` | format of keys and values, such as `f16` (default), `q8` or `q4` |
| `--parallel <n>` | replies written at the same time (default 4) |
| `--experts-mib <n>`, `--ram-mib <n>` | most VRAM and RAM for experts |
| `--copy <n>` | most tokens copied at once as a draft (default 8) |
| `--drafts <n>` | most tokens guessed at once by the draft layer of the model, if its file has one (default 0). The start of the program says whether one was found, and the server's status line how many drafted tokens were accepted |
| `--chats-dir <folder>` | where idle chats go when their RAM is full |
| `--mmproj <file>` | image projector, for models that read images |
| `--oecp-socket <path>` | socket for OECP level 1 |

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
