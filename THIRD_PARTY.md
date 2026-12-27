# Third-party code

Parts of Passivator come from other projects and keep their licenses. Crates from crates.io are listed in `Cargo.lock`
and carry their own license files.

| Project | License | Where |
|---|---|---|
| [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) | MIT | `src/quant/`, `src/cpu/`, `kernels/src/` (weight formats); `src/quant/grids.rs` (the number tables of the IQ types, repacked) |
| [Gyro](https://gitlab.com/agentionai-group/agention-gyro) by AgentionAI (Laurent Zuijdwijk), building on QTIP (Tseng et al., 2024) | Apache-2.0 | `src/quant/gyro/codebook.bin` (their codebook, converted from a C array to binary; `LICENSE` and `NOTICE` are beside it), `src/quant/trellis.rs` (written from the format's specification) |
| [ExLlamaV3](https://github.com/turboderp-org/exllamav3) | MIT | `src/quant/exl3.rs` (EXL3 weight format) |
| [Basalt](https://github.com/jesdga95/basalt) | MIT | `src/files/basalt.rs` (model file format), `src/quant/exl3.rs` (tile order, bit positions and codebook table, adapted from `tools/convert/exl3.py`) |
| [Strata](https://github.com/Niko1221/Strata) | MIT | `src/files/strata_fmt/`, `src/quant/strata.rs` (the file format; the reader is an independent implementation) |

## MIT License

llama.cpp: Copyright (c) 2023-2026 The ggml authors

ExLlamaV3: Copyright (c) 2025 Turboderp

Basalt: Copyright (c) 2026 Jesús Gulfo

Strata: Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
