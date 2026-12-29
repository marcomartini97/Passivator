//! Vulkan scheduling and bindings for checked GPU commands. Binding 0 is always the output.
//! Workgroup indices may start above zero for dispatches wider than one Vulkan grid.
use super::{
    Buffer, Dispatch,
    kernels::Shader,
    blocks::{self, Grid}, math, nucleus::{self, Phase}, portable, selection,
    spirv::{BINDINGS, Float, Index, LANES, Module, PARAMS},
    standard::{Command, Map, Pointwise},
};
use std::io;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Epilogue {
    Plain,
    Capped,
    Scale,
}

/// `max(0, cap * tanh(y / cap))^2`
pub(super) fn capped<'a>(m: &'a Module, y: Float<'a>, cap: Float<'a>) -> Float<'a> {
    let (zero, v) = (m.f(0.), cap * (y / cap).tanh());
    let v = v.gt(zero).pick(v, zero);
    v * v
}

pub(super) fn apply_epilogue<'a>(m: &'a Module, epilogue: Epilogue, dst: Index<'a>, y: Float<'a>) {
    match epilogue {
        Epilogue::Plain => m.store(dst, y),
        Epilogue::Capped => {
            m.store(dst, capped(m, y, m.param(5).as_float()));
        }
        Epilogue::Scale => m.store(dst, m.param(5).as_float() * y),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Kernel {
    Select { finish: bool, noise: bool },
    Route,
    Expert { kind: u32, down: bool },
    Combine,
    Adjust,
    Nucleus { phase: Phase, reduce: bool },
    Add,
    SwiGlu,
    Rope { split: bool },
    RmsNorm,
    LayerNorm,
    Activate { logistic: bool },
    Multiply,
    Gated { residual: bool },
    BlockProduct { kind: u32, tokens: u32, epilogue: Epilogue },
    Round,
    DotProduct { kind: u32, rows_per_group: u32, epilogue: Epilogue },
    /// The same step of all experts that a token chose, each with its matrix at an address: `chosen_plan`.
    Chosen { kind: u32, down: bool, dot: bool, epilogue: Epilogue },
    /// Rows of floats, or of a matrix, as half floats in panels.
    InputPanels { listed: bool },
    WeightPanels(u32),
    /// So many panels of tokens in a tile.
    PanelProduct { wide: u32, to: To },
    Embedding(u32),
    Attention { cached: bool, chunks: u32 },
    /// Operations of `Compute` beyond those of `standard`.
    More(Shader),
}

pub(super) struct Plan<'a> {
    pub kernel: Kernel,
    pub buffers: [&'a Buffer; BINDINGS],
    pub groups: u32,
    pub params: [u32; PARAMS],
}

impl<'a> Plan<'a> {
    pub fn new(dispatch: Dispatch<'a>) -> io::Result<Self> {
        let (command, out) = dispatch.parts();
        let overflow = || io::Error::other("Vulkan kernel index exceeds 32 bits");
        let (kernel, inputs, groups, params) = match command {
            Command::LayerNorm { x, gain, bias, width, rows, eps } => {
                (Kernel::LayerNorm, [x, gain, bias], rows, [0, width, eps.to_bits(), 0, 0, 0])
            }
            Command::Pointwise { x, n, op } => {
                let (kernel, inputs, a, b) = match op {
                    Pointwise::Activate(a) => (Kernel::Activate { logistic: a.sigmoid }, [x; 3], a.share.to_bits(), a.scale.to_bits()),
                    Pointwise::Multiply(y) => (Kernel::Multiply, [x, y, x], 0, 0),
                    Pointwise::Gated { gate, each, base } => {
                        (Kernel::Gated { residual: base.is_some() }, [x, gate, base.unwrap_or(x)], each, 0)
                    }
                };
                (kernel, inputs, n.div_ceil(LANES), [0, n, a, b, 0, 0])
            }
            Command::Select { x, count, stripes, options } => {
                let kernel = Kernel::Select { finish: stripes == 0, noise: stripes != 0 && options.temperature > 0. };
                (kernel, [x; 3], stripes.max(1), [0, count, stripes, options.temperature.to_bits(), options.seed, 0])
            }
            Command::Route { scores, count, used } => {
                (Kernel::Route, [scores; 3], 1, [0, count, used, 0, 0, 0])
            }
            Command::Expert { bank, x, plan, used, down } => {
                let (cols, rows, experts) = (bank.dims[0] as u32, bank.dims[1] as u32, bank.dims[2] as u32);
                cols.checked_mul(rows).and_then(|n| n.checked_mul(experts)).ok_or_else(overflow)?;
                let kernel = Kernel::Expert { kind: bank.kind, down };
                (kernel, [&*bank.buffer, x, plan], used * rows, [0, cols, rows, experts, 0, 0])
            }
            Command::Combine { x, plan, width, used } => {
                (Kernel::Combine, [x, plan, x], width.div_ceil(LANES), [0, width, used, 0, 0, 0])
            }
            Command::Adjust { state, n, last, frequency, presence } => {
                (Kernel::Adjust, [state; 3], n.div_ceil(LANES), [0, n, last, frequency.to_bits(), presence.to_bits(), 0])
            }
            Command::Nucleus { work, n, groups, shift, reduce, temperature, p } => {
                let phase = Phase::at(shift);
                let params = [0, n, groups, shift, temperature.to_bits(), p.to_bits()];
                (Kernel::Nucleus { phase, reduce }, [work; 3], if reduce { 1 } else { groups }, params)
            }
            Command::Map { x, other, width, rows, op } => {
                let (kernel, groups, n, factor) = match op {
                    Map::RmsNorm { epsilon } => (Kernel::RmsNorm, rows, width, epsilon),
                    Map::Rope { split, position } => (Kernel::Rope { split }, rows, width, position),
                    Map::SwiGlu { cap } => (Kernel::SwiGlu, (rows * width).div_ceil(LANES), rows * width, cap),
                    Map::Add => (Kernel::Add, (rows * width).div_ceil(LANES), rows * width, 0.),
                };
                (kernel, [x, other, x], groups, [0, n, factor.to_bits(), 0, 0, 0])
            }
            Command::Product { w, x, cols, rows, batch } => {
                cols.checked_mul(rows).ok_or_else(overflow)?;
                let (kernel, groups) = product_grid(w.kind, cols, rows, batch, Epilogue::Plain)?;
                (kernel, [&*w.buffer, x, x], groups, [0, cols, rows, 0, batch, 0])
            }
            Command::Embedding { w, token, width } => {
                width.checked_mul(token + 1).ok_or_else(overflow)?;
                let table = &*w.buffer;
                (Kernel::Embedding(w.kind), [table; 3], width.div_ceil(LANES), [0, width, token, 0, 0, 0])
            }
            Command::Attention { q, k, v, heads, width, tokens, kv_heads } => {
                let group = if kv_heads == 0 { 1 } else { heads / kv_heads };
                let kernel = Kernel::Attention { cached: kv_heads != 0, chunks: width.div_ceil(LANES) };
                (kernel, [q, k, v], heads, [0, width, tokens, kv_heads, group, 0])
            }
        };
        let [a, b, c] = inputs;
        let mut all = [0; PARAMS];
        all[..params.len()].copy_from_slice(&params);
        Ok(Self { kernel, buffers: [out, a, b, c], groups, params: all })
    }
}

/// Whether kernels read a type in eights by a grid (`src/quant/iq.rs` has the layouts).
pub(super) fn grid(kind: u32) -> bool {
    matches!(kind, 16..=18) || blocks::in_grid(kind)
}
/// Whether its grid is too large for the code, so that it lies before the matrices.
pub(super) fn tabled(kind: u32) -> bool {
    grid(kind) && kind != 23
}
/// Words where the later grids start, with two entries each. Then all words.
const TWO_1024: u32 = 256 + 2 * (256 + 512);
const THREE_512: u32 = TWO_1024 + 1024 / 2;
const ONE_2048: u32 = THREE_512 + 512 / 2;
pub(super) const GRID_WORDS: u32 = ONE_2048 + 2048 / 2;

/// The matrix from a word of binding 1 on.
#[derive(Clone, Copy)]
struct Bound<'a>(Index<'a>);
impl<'a> Bound<'a> {
    fn from(self, at: Index<'a>) -> Index<'a> {
        let m = at.module();
        m.word(1, self.0 + at / m.u(4)) >> (at % m.u(4) * m.u(8))
    }
}
impl<'a> blocks::Load<Index<'a>> for Bound<'a> {
    fn byte(self, at: Index<'a>) -> Index<'a> { self.from(at) & at.module().u(255) }
    fn short(self, at: Index<'a>) -> Index<'a> { self.from(at) & at.module().u(0xffff) }
    fn word(self, at: Index<'a>) -> Index<'a> {
        let m = at.module();
        m.word(1, self.0 + at / m.u(4))
    }
    fn half(self, bits: Index<'a>) -> Float<'a> { bits.low_half() }
    fn entry(self, grid: Grid, i: Index<'a>) -> Index<'a> {
        let m = i.module();
        let u = |n| m.u(n);
        let first = match grid {
            Grid::TwoS => TWO_1024,
            Grid::ThreeS => THREE_512,
            Grid::OneM => ONE_2048,
            Grid::FourXs => {
                // Small enough for the code.
                let [a, b, c, d] = std::array::from_fn(|w| {
                    u(u32::from_le_bytes(std::array::from_fn(|n| crate::quant::grids::FOUR[4 * w + n].cast_unsigned())))
                });
                let word = i.lt(u(8)).index(i.lt(u(4)).index(a, b), i.lt(u(12)).index(c, d));
                return (word >> (i % u(4) * u(8))) & u(255);
            }
        };
        (m.word(1, u(first) + i / u(2)) >> (i % u(2) * u(16))) & u(0xffff)
    }
}
/// Bytes of a block of 256 weights of a type with a grid.
fn grid_bytes(kind: u32) -> u32 {
    crate::quant::iq::Kind::from_gguf(kind).map_or(0, |k| k.bytes() as u32)
}

/// Storage buffers use words. A packed half may occupy either half of a word.
/// The transfer path pads the last word, including for a single 34-byte Q8_0 block.
fn weight<'a>(m: &'a Module, kind: u32, i: Index<'a>) -> Float<'a> {
    packed(m, kind, m.u(0), i)
}

/// Weight `i` of a matrix that starts at a word of binding 1.
pub(super) fn packed<'a>(m: &'a Module, kind: u32, base: Index<'a>, i: Index<'a>) -> Float<'a> {
    let u = |n| m.u(n);
    let at = |byte: Index<'a>| m.word(1, base + byte / u(4)) >> ((byte % u(4)) * u(8));
    let byte = |i| at(i) & u(255);
    let half = |i| at(i).low_half();
    match kind {
        0 => m.load(1, base + i),
        1 => at(i * u(2)).low_half(),
        30 => (at(i * u(2)) << u(16)).as_float(),
        2 | 3 | 6..=8 => blocks::small(kind, i, byte, half),
        10..=14 => blocks::k_quant(kind, i, byte, half),
        // IQ expert blocks start with tables of four and eight magnitudes per entry.
        16 | 17 => {
            let block = i / u(256) * u(if kind == 16 { 66 } else { 74 });
            let j = i % u(256);
            let group = block + u(2) + j / u(32) * u(8);
            let pair = j / u(8) % u(4);
            let (code, seven, scale) = if kind == 16 {
                let signs = byte(group + u(4)) | (byte(group + u(5)) << u(8))
                    | (byte(group + u(6)) << u(16)) | (byte(group + u(7)) << u(24));
                (byte(group + pair), (signs >> (pair * u(7))) & u(127), signs >> u(28))
            } else {
                let at = group + pair * u(2);
                let both = byte(at) | (byte(at + u(1)) << u(8));
                let scales = byte(block + u(66) + j / u(32));
                (u(256) + (both & u(511)), both >> u(9), (scales >> (j / u(16) % u(2) * u(4))) & u(15))
            };
            let sizes = m.word(1, u(256) + code * u(2) + j / u(4) % u(2));
            let size = (sizes >> (j % u(4) * u(8))) & u(255);
            let sign = ((seven | (seven.parity() << u(7))) >> (j % u(8))) & u(1);
            let value = half(block) * m.f(0.125) * (scale * u(2) + u(1)).float() * size.float();
            sign.eq(u(0)).pick(value, -value)
        }
        39 => {
            let block = i / u(32) * u(17);
            let packed = byte(block + u(1) + i % u(16));
            let code = (packed >> (i / u(16) % u(2) * u(4))) & u(15);
            let size = (u(0xc8643210) >> ((code & u(7)) * u(4))) & u(15);
            let value = (byte(block) << u(23)).as_float() * m.f(0.5) * size.float();
            code.lt(u(8)).pick(value, -value)
        }
        18 => {
            let block = i / u(256) * u(98);
            let j = i % u(256);
            let code = byte(block + u(2) + j / u(4));
            let size = (m.word(1, code) >> (j % u(4) * u(8))) & u(255);
            let at = block + u(66) + j / u(32) * u(4);
            let bits = byte(at) | (byte(at + u(1)) << u(8)) | (byte(at + u(2)) << u(16)) | (byte(at + u(3)) << u(24));
            let seven = (bits >> (j / u(8) % u(4) * u(7))) & u(127);
            let sign = ((seven | (seven.parity() << u(7))) >> (j % u(8))) & u(1);
            let scale = ((bits >> u(28)) * u(2) + u(1)).float() * m.f(0.25);
            let value = half(block) * scale * size.float();
            sign.eq(u(0)).pick(value, -value)
        }
        _ if blocks::in_grid(kind) => blocks::grid_weight(kind, grid_bytes(kind) as usize, i, Bound(base)),
        _ => unreachable!("checked by readable"),
    }
}

impl Kernel {
    pub fn compile(self, shuffle: bool, dot4: bool) -> Vec<u32> {
        let needs_dot4 = matches!(self, Self::DotProduct { .. } | Self::Chosen { dot: true, .. });
        let needs_coop = matches!(self, Self::PanelProduct { .. });
        let m = Module::with_caps(shuffle, dot4 && needs_dot4, needs_coop);
        if let Self::More(shader) = self {
            shader.emit(&m);
            return m.finish();
        }
        let (lane, row, n) = (m.lane(), m.group(), m.param(1));
        let zero = m.f(0.);
        match self {
            Self::More(_) => unreachable!("compiled above"),
            Self::Select { finish, noise } => selection::select(
                &m, n, (!finish).then(|| m.param(2)), noise.then(|| m.param(3).as_float()),
                |i| m.load(1, i),
                |i| math::gumbel(math::noise_bits(m.param(4), i, |n| m.u(n)).float()),
                |i, v| m.store(i, v),
            ),
            Self::Route => selection::route(
                &m, n, m.param(2), |i| m.load(1, i), |i| m.load(0, i), |i, v| m.store(i, v),
            ),
            Self::Nucleus { phase, reduce } => {
                let pass = nucleus::Pass {
                    phase, reduce, count: n, groups: m.param(2), shift: m.param(3),
                    temperature: m.param(4).as_float(), p: m.param(5).as_float(),
                };
                nucleus::run(
                    &m, pass, |i| m.load(0, i), |i, v| m.store(i, v),
                    |i| m.load(1, i), |i, v| m.store_at(1, i, v),
                );
            }
            Self::Adjust => portable::pointwise(&m, n, |i| {
                let count = m.load(1, n + i) + i.eq(m.param(2)).pick(m.f(1.), zero);
                m.store_at(1, n + i, count);
                let frequency = m.param(3).as_float();
                let presence = count.gt(zero).pick(m.param(4).as_float(), zero);
                m.store(i, m.load(0, i) + (m.load(1, i) - frequency * count - presence));
            }),
            Self::Expert { kind, down } => {
                let rows = m.param(2);
                let slot = row / rows;
                let expert = m.load(3, slot * m.u(2)).uint().min(m.param(3) - m.u(1));
                let w = (expert * rows + row % rows) * n;
                let x = if down { slot * n } else { m.u(0) };
                portable::product(
                    &m, n, |i| weight(&m, kind, w + i), |i| m.load(2, x + i), |value| m.store(row, value),
                );
            }
            Self::Combine => selection::combine(
                &m, n, m.param(2), |i| m.load(1, i), |i| m.load(2, i), |i, v| m.store(i, v),
            ),
            Self::Add => portable::pointwise(&m, n, |i| m.store(i, m.load(1, i) + m.load(2, i))),
            Self::Multiply => portable::pointwise(&m, n, |i| m.store(i, m.load(1, i) * m.load(2, i))),
            Self::SwiGlu => portable::pointwise(&m, n, |i| {
                m.store(i, math::swiglu(m.load(1, i), m.load(2, i), m.param(2).as_float()));
            }),
            Self::Activate { logistic } => portable::pointwise(&m, n, |i| {
                let v = math::activate(m.load(1, i), logistic, m.param(2).as_float(), m.param(3).as_float());
                m.store(i, v);
            }),
            Self::Gated { residual } => portable::pointwise(&m, n, |i| {
                let prior = residual.then(|| m.load(3, i));
                m.store(i, math::gated(m.load(1, i), m.load(2, i / m.param(2)), prior));
            }),
            Self::Rope { split } => portable::rotate(
                &m, n, split, m.param(2).as_float(), |i| m.load(1, i), |i| m.load(2, i), |i, v| m.store(i, v),
            ),
            Self::RmsNorm | Self::LayerNorm => {
                let start = row * n;
                if shuffle {
                    let u = |v| m.u(v);
                    let sum128 = |v: Float<'_>| {
                        let wsum = m.sum(v);
                        m.when_less(lane % u(LANES), u(1), || m.share(lane / u(LANES), wsum));
                        m.barrier();
                        let total = m.shared(u(0)) + m.shared(u(1)) + m.shared(u(2)) + m.shared(u(3));
                        m.barrier();
                        total
                    };
                    let mean = (self == Self::LayerNorm).then(|| {
                        let [part] = m.fold(lane, n, 128, [zero], |i, [s]| [s + m.load(1, start + i)]);
                        sum128(part) / n.float()
                    });
                    let [squares] = m.fold(lane, n, 128, [zero], |i, [sum]| {
                        let x = m.load(1, start + i);
                        let v = mean.map_or(x, |avg| x - avg);
                        [sum + v * v]
                    });
                    let scale = math::rms_scale(sum128(squares), n.float(), m.param(2).as_float());
                    m.fold(lane, n, 128, [], |i, []| {
                        let (x, gain) = (m.load(1, start + i), m.load(2, i));
                        let v = match mean {
                            Some(avg) => math::layer_norm(x, avg, scale, gain, m.load(3, i)),
                            None => math::normalize(x, scale, gain),
                        };
                        m.store(start + i, v);
                        []
                    });
                    return m.finish_group(128, 4);
                }
                let mean = (self == Self::LayerNorm).then(|| {
                    let [part] = m.fold(lane, n, LANES, [zero], |i, [s]| [s + m.load(1, start + i)]);
                    m.sum(part) / n.float()
                });
                let [squares] = m.fold(lane, n, LANES, [zero], |i, [sum]| {
                    let x = m.load(1, start + i);
                    let v = mean.map_or(x, |avg| x - avg);
                    [sum + v * v]
                });
                let scale = math::rms_scale(m.sum(squares), n.float(), m.param(2).as_float());
                m.fold(lane, n, LANES, [], |i, []| {
                    let (x, gain) = (m.load(1, start + i), m.load(2, i));
                    let v = match mean {
                        Some(avg) => math::layer_norm(x, avg, scale, gain, m.load(3, i)),
                        None => math::normalize(x, scale, gain),
                    };
                    m.store(start + i, v);
                    []
                });
            }
            Self::BlockProduct { kind, tokens, epilogue } => {
                match tokens {
                    1 => vector_rows::<1>(&m, kind, true, epilogue, None),
                    2 => vector_rows::<1>(&m, kind, false, epilogue, None),
                    3 => vector_rows::<2>(&m, kind, true, epilogue, None),
                    4 => vector_rows::<4>(&m, kind, matches!(kind, 12..=14) || grid(kind), epilogue, None),
                    _ => {
                        block_product(&m, kind, tokens, epilogue);
                        return m.finish_group(128, 16 * (64 + tokens + 2));
                    }
                }
            }
            Self::Round => round_q8(&m),
            Self::DotProduct { kind, rows_per_group, epilogue } => {
                if rows_per_group == 2 {
                    dot_rows::<2>(&m, kind, epilogue, None);
                } else {
                    dot_rows::<4>(&m, kind, epilogue, None);
                }
                return m.finish_group(128, 1);
            }
            Self::Chosen { kind, down, dot: true, epilogue } => {
                dot_rows::<2>(&m, kind, epilogue, Some(down));
                return m.finish_group(128, 1);
            }
            Self::Chosen { kind, down, dot: false, epilogue } => {
                if grid(kind) {
                    vector_rows::<2>(&m, kind, true, epilogue, Some(down));
                } else {
                    vector_rows::<4>(&m, kind, matches!(kind, 12..=14), epilogue, Some(down));
                }
            }
            Self::InputPanels { listed } => {
                input_panels(&m, listed);
                return m.finish_group(128, 1);
            }
            Self::WeightPanels(kind) => {
                weight_panels(&m, kind);
                return m.finish_group(128, 1);
            }
            Self::PanelProduct { wide, to } => {
                match wide {
                    1 => panel_product::<1>(&m, to),
                    2 => panel_product::<2>(&m, to),
                    _ => panel_product::<4>(&m, to),
                }
                return m.finish_coop(32, 256, 1);
            }
            Self::Embedding(kind) => portable::pointwise(&m, n, |index| {
                m.store(index, weight(&m, kind, m.param(2) * n + index));
            }),
            Self::Attention { cached, chunks } => {
                let cache = cached.then(|| (m.param(3), m.param(4)));
                portable::attention(
                    &m, n, m.param(2), cache, chunks as usize,
                    |i| m.load(1, i), |i| m.load(2, i), |i| m.load(3, i), |i, v| m.store(i, v),
                );
            }
        }
        m.finish()
    }
}

impl Kernel {
    /// The format and the epilogue of a product of a packed matrix with rows of floats, whose parameters are those of `product_grid`.
    pub(super) fn product(self) -> Option<(u32, Epilogue)> {
        match self {
            Self::BlockProduct { kind, epilogue, .. } | Self::More(Shader::Product(kind, epilogue)) => Some((kind, epilogue)),
            _ => None,
        }
    }
    pub(super) fn writes_binding1(self) -> bool {
        matches!(
            self,
            Self::Nucleus { .. } | Self::Adjust | Self::More(Shader::Delta | Shader::Delta128 { .. })
        )
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Select { .. } => "Select",
            Self::Route => "Route",
            Self::Expert { .. } => "Expert",
            Self::Combine => "Combine",
            Self::Adjust => "Adjust",
            Self::Nucleus { .. } => "Nucleus",
            Self::Add => "Add",
            Self::SwiGlu => "SwiGlu",
            Self::Rope { .. } => "Rope",
            Self::RmsNorm => "RmsNorm",
            Self::LayerNorm => "LayerNorm",
            Self::Activate { .. } => "Activate",
            Self::Multiply => "Multiply",
            Self::Gated { .. } => "Gated",
            Self::BlockProduct { tokens: 1..=4, .. } | Self::DotProduct { .. } => "Vector product",
            Self::Chosen { .. } => "Chosen product",
            Self::BlockProduct { .. } => "Block product",
            Self::InputPanels { .. } => "Input panels",
            Self::WeightPanels(..) => "Weight panels",
            Self::PanelProduct { .. } => "Panel product",
            Self::Round => "Round",
            Self::Embedding(..) => "Embedding",
            Self::Attention { .. } => "Attention",
            Self::More(shader) => shader.name(),
        }
    }
}


/// Matrices of both dense and routed layers use the same layouts. Parameter
/// three is the offset in words of the packed matrix within its buffer.
pub(super) fn product_grid(kind: u32, cols: u32, rows: u32, batch: u32, epilogue: Epilogue) -> io::Result<(Kernel, u32)> {
    let count = rows.checked_mul(batch).ok_or_else(|| io::Error::other("product too large"))?;
    if batch >= 8 && cols.is_multiple_of(16) && rows.is_multiple_of(64) {
        let tokens = if batch <= 16 || !cols.is_multiple_of(32) {
            16
        } else if batch <= 32 || kind == 0 {
            32
        } else {
            64
        };
        Ok((Kernel::BlockProduct { kind, tokens, epilogue }, rows / 64 * batch.div_ceil(tokens)))
    } else if batch == 1 && grid(kind) && rows.is_multiple_of(2) && cols.is_multiple_of(256) {
        Ok((Kernel::BlockProduct { kind, tokens: 3, epilogue }, rows / 2))
    } else if batch == 1
        && rows.is_multiple_of(4)
        && cols.is_multiple_of(if matches!(kind, 10..=14) || grid(kind) { 256 } else { 128 })
    {
        Ok((Kernel::BlockProduct { kind, tokens: 4, epilogue }, rows / 4))
    } else if cols.is_multiple_of(256) {
        Ok((Kernel::BlockProduct { kind, tokens: 1, epilogue }, count))
    } else if !grid(kind) && cols.is_multiple_of(128) {
        Ok((Kernel::BlockProduct { kind, tokens: 2, epilogue }, count))
    } else {
        Ok((Kernel::More(Shader::Product(kind, epilogue)), count))
    }
}

/// Whether products with a single row take a few rows of a matrix at once.
pub(super) fn by_rows(kind: u32, cols: u32, rows: u32) -> bool {
    matches!(product_grid(kind, cols, rows, 1, Epilogue::Plain), Ok((Kernel::BlockProduct { tokens: 3 | 4, .. }, _)))
}
/// Whether these read a rounded row where the device has integer products.
pub(super) fn rounds(kind: u32, cols: u32) -> bool {
    (matches!(kind, 2 | 3 | 6..=8 | 10..=14) || grid(kind)) && cols >= 768 && cols.is_multiple_of(256)
}

/// Unpacks eight consecutive weights starting at an 8-aligned element index `at`,
/// decoding shared block headers, scales, sign masks and lookup words once.
pub(super) fn packed8<'a>(m: &'a Module, kind: u32, base: Index<'a>, at: Index<'a>) -> [Float<'a>; 8] {
    let u = |n| m.u(n);
    let byte = |b: Index<'a>| (m.word(1, base + b / u(4)) >> ((b % u(4)) * u(8))) & u(255);
    // For even byte offsets (0 or 2 mod 4), a 16-bit value never crosses a word boundary.
    let u16_even = |b: Index<'a>| (m.word(1, base + b / u(4)) >> ((b % u(4)) * u(8))) & u(0xFFFF);
    let half_even = |b: Index<'a>| (m.word(1, base + b / u(4)) >> ((b % u(4)) * u(8))).low_half();
    // Four bytes at an even offset span at most two words.
    let u32_even = |b: Index<'a>| {
        let w = base + b / u(4);
        let lo = m.word(1, w);
        let hi = m.word(1, w + u(1));
        (b % u(4)).eq(u(0)).index(lo, (lo >> u(16)) | (hi << u(16)))
    };
    // Eight bytes at an even offset span at most three words.
    let u64_even = |b: Index<'a>| {
        let w = base + b / u(4);
        let w0 = m.word(1, w);
        let w1 = m.word(1, w + u(1));
        let w2 = m.word(1, w + u(2));
        let aligned = (b % u(4)).eq(u(0));
        (
            aligned.index(w0, (w0 >> u(16)) | (w1 << u(16))),
            aligned.index(w1, (w1 >> u(16)) | (w2 << u(16))),
        )
    };
    match kind {
        0 => std::array::from_fn(|i| m.load(1, base + at + u(i as u32))),
        1 => {
            let w = base + at / u(2);
            let (a0, a1) = m.word(1, w).unpack_halves();
            let (a2, a3) = m.word(1, w + u(1)).unpack_halves();
            let (a4, a5) = m.word(1, w + u(2)).unpack_halves();
            let (a6, a7) = m.word(1, w + u(3)).unpack_halves();
            [a0, a1, a2, a3, a4, a5, a6, a7]
        }
        30 => {
            let w = base + at / u(2);
            let mut out = [m.f(0.); 8];
            for i in 0..4 {
                let word = m.word(1, w + u(i as u32));
                out[2 * i] = (word << u(16)).as_float();
                out[2 * i + 1] = (word & u(0xFFFF_0000)).as_float();
            }
            out
        }
        2 => {
            let (b, j0) = (at / u(32), at % u(32));
            let block = b * u(18);
            let d = half_even(block);
            let bias = d * m.f(-8.);
            let nib = (j0 / u(16)) * u(4);
            let (v0, v1) = u64_even(block + u(2) + (j0 % u(16)));
            std::array::from_fn(|i| {
                let word = if i < 4 { v0 } else { v1 };
                let q = ((word >> u((i % 4) as u32 * 8)) >> nib) & u(15);
                d * q.float() + bias
            })
        }
        8 => {
            let (b, j0) = (at / u(32), at % u(32));
            let block = b * u(34);
            let scale = half_even(block);
            let (v0, v1) = u64_even(block + u(2) + j0);
            std::array::from_fn(|i| {
                let word = if i < 4 { v0 } else { v1 };
                let byte = (word >> u((i % 4) as u32 * 8)) & u(255);
                scale * ((byte ^ u(128)).float() - m.f(128.))
            })
        }
        12 | 13 => {
            let five = kind == 13;
            let (b, j0) = (at / u(256), at % u(256));
            let (plane, lane0) = (j0 / u(32), j0 % u(32));
            let p = base + b * u(if five { 44 } else { 36 });
            let (d, dmin) = m.word(1, p).unpack_halves();
            let s0 = m.word(1, p + u(1));
            let s1 = m.word(1, p + u(2));
            let s2 = m.word(1, p + u(3));
            let sh = (plane & u(3)) * u(8);
            let b_sc = (s0 >> sh) & u(255);
            let b_mn = (s1 >> sh) & u(255);
            let b_hi = (s2 >> sh) & u(255);
            let low4 = plane.lt(u(4));
            let sc = low4.index(b_sc & u(63), (b_hi & u(15)) | ((b_sc >> u(6)) << u(4))).float();
            let mn = low4.index(b_mn & u(63), (b_hi >> u(4)) | ((b_mn >> u(6)) << u(4))).float();
            let (scale, offset) = (d * sc, dmin * mn);
            let qs_base = p + u(if five { 12 } else { 4 }) + (plane / u(2)) * u(8) + lane0 / u(4);
            let (q0, q1) = (m.word(1, qs_base), m.word(1, qs_base + u(1)));
            let nib = (plane % u(2)) * u(4);
            let qh = five.then(|| {
                let qh_base = p + u(4) + lane0 / u(4);
                (m.word(1, qh_base), m.word(1, qh_base + u(1)))
            });
            std::array::from_fn(|i| {
                let qword = if i < 4 { q0 } else { q1 };
                let mut q = ((qword >> u((i % 4) as u32 * 8)) >> nib) & u(15);
                if let Some((h0, h1)) = qh {
                    let hword = if i < 4 { h0 } else { h1 };
                    let hi = ((hword >> u((i % 4) as u32 * 8)) >> plane) & u(1);
                    q = q | (hi << u(4));
                }
                scale * q.float() - offset
            })
        }
        14 => {
            let (b, j0) = (at / u(256), at % u(256));
            let (plane, group, lane0) = (j0 / u(32), j0 / u(16), j0 % u(32));
            let p = b * u(210);
            let d = half_even(p + u(208));
            let sc = ((byte(p + u(192) + group) ^ u(128)).float() - m.f(128.)) * d;
            let half_off = j0 / u(128);
            let (ql0, ql1) = u64_even(p + half_off * u(64) + (plane % u(2)) * u(32) + lane0);
            let (qh0, qh1) = u64_even(p + u(128) + half_off * u(32) + lane0);
            let ql_sh = (plane % u(4) / u(2)) * u(4);
            let qh_sh = (plane % u(4)) * u(2);
            std::array::from_fn(|i| {
                let lword = if i < 4 { ql0 } else { ql1 };
                let hword = if i < 4 { qh0 } else { qh1 };
                let low = ((lword >> u((i % 4) as u32 * 8)) >> ql_sh) & u(15);
                let high = ((hword >> u((i % 4) as u32 * 8)) >> qh_sh) & u(3);
                sc * ((low | (high << u(4))).float() - m.f(32.))
            })
        }
        16 => {
            let (b, j0) = (at / u(256), at % u(256));
            let block = b * u(66);
            let group = block + u(2) + (j0 / u(32)) * u(8);
            let pair = (j0 / u(8)) % u(4);
            let signs = u32_even(group + u(4));
            let code = byte(group + pair);
            let seven = (signs >> (pair * u(7))) & u(127);
            let sign_mask = seven | (seven.parity() << u(7));
            let scale = half_even(block) * m.f(0.125) * ((signs >> u(28)) * u(2) + u(1)).float();
            let s0 = m.word(1, u(256) + code * u(2));
            let s1 = m.word(1, u(256) + code * u(2) + u(1));
            std::array::from_fn(|i| {
                let size = ((if i < 4 { s0 } else { s1 }) >> u((i % 4) as u32 * 8)) & u(255);
                let val = scale * size.float();
                ((sign_mask >> u(i as u32)) & u(1)).eq(u(0)).pick(val, -val)
            })
        }
        17 => {
            let (b, j0) = (at / u(256), at % u(256));
            let block = b * u(74);
            let group = block + u(2) + (j0 / u(32)) * u(8);
            let pair = (j0 / u(8)) % u(4);
            let both = u16_even(group + pair * u(2));
            let code = u(256) + (both & u(511));
            let seven = both >> u(9);
            let sign_mask = seven | (seven.parity() << u(7));
            let scales = byte(block + u(66) + j0 / u(32));
            let sc = (scales >> ((j0 / u(16)) % u(2) * u(4))) & u(15);
            let scale = half_even(block) * m.f(0.125) * (sc * u(2) + u(1)).float();
            let s0 = m.word(1, u(256) + code * u(2));
            let s1 = m.word(1, u(256) + code * u(2) + u(1));
            std::array::from_fn(|i| {
                let size = ((if i < 4 { s0 } else { s1 }) >> u((i % 4) as u32 * 8)) & u(255);
                let val = scale * size.float();
                ((sign_mask >> u(i as u32)) & u(1)).eq(u(0)).pick(val, -val)
            })
        }
        18 => {
            let (b, j0) = (at / u(256), at % u(256));
            let block = b * u(98);
            let bits = u32_even(block + u(66) + (j0 / u(32)) * u(4));
            let seven = (bits >> ((j0 / u(8)) % u(4) * u(7))) & u(127);
            let sign_mask = seven | (seven.parity() << u(7));
            let scale = half_even(block) * ((bits >> u(28)) * u(2) + u(1)).float() * m.f(0.25);
            let codes = u16_even(block + u(2) + j0 / u(4));
            let s0 = m.word(1, codes & u(255));
            let s1 = m.word(1, codes >> u(8));
            std::array::from_fn(|i| {
                let size = ((if i < 4 { s0 } else { s1 }) >> u((i % 4) as u32 * 8)) & u(255);
                let val = scale * size.float();
                ((sign_mask >> u(i as u32)) & u(1)).eq(u(0)).pick(val, -val)
            })
        }
        _ if blocks::in_grid(kind) => {
            let block = at / u(256) * u(grid_bytes(kind));
            let (scale, words, shift) = blocks::grid(kind, block, at % u(256), [u(0), u(1)], Bound(base));
            std::array::from_fn(|i| {
                let code = (words[i / 4] >> u(i as u32 % 4 * 8)) & u(255);
                let code = (code ^ u(128)).float() - m.f(128.);
                scale * shift.map_or(code, |s| code + s)
            })
        }
        39 => {
            // MXFP4: 32 weights = 17 bytes (1 shared E8M0 exponent + 16 packed 4-bit codes).
            let (b, j0) = (at / u(32), at % u(32));
            let block = b * u(17);
            let scale = (byte(block) << u(23)).as_float() * m.f(0.5);
            let nib = (j0 / u(16)) * u(4);
            let base_off = block + u(1) + (j0 % u(16));
            std::array::from_fn(|i| {
                let code = (byte(base_off + u(i as u32)) >> nib) & u(15);
                let size = (u(0xc8643210) >> ((code & u(7)) * u(4))) & u(15);
                let value = scale * size.float();
                code.lt(u(8)).pick(value, -value)
            })
        }
        _ => std::array::from_fn(|i| packed(m, kind, base, at + u(i as u32))),
    }
}

/// One row dot product using `packed8` when `cols` is a multiple of 256.
pub(super) fn dot_row<'a>(
    m: &'a Module, kind: u32, base: Index<'a>, w: Index<'a>, x: Index<'a>, n: Index<'a>, out: Index<'a>,
) {
    let u = |n| m.u(n);
    let [partial] = m.fold(m.lane() * u(8), n, 256, [m.f(0.)], |k, [sum]| {
        let weights = packed8(m, kind, base, w + k);
        let acc = (0..8).fold(sum, |s, i| s + weights[i] * m.load(2, x + k + u(i as u32)));
        [acc]
    });
    let y = m.sum(partial);
    m.when_less(m.lane(), u(1), || m.store(out, y));
}

/// The part of a product that a workgroup has: its number within the matrix, and where matrix, input and output start.
struct Part<'a> {
    group: Index<'a>,
    base: Index<'a>,
    x: Index<'a>,
    out: Index<'a>,
}

/// `work` on the matrix of the parameters. Or, with `chosen`, on that of an expert, which `down` says the input of: a row of
/// its own or the one that all share. `each` rows are the work of a group. Experts that are not on the device are left out.
fn part<'a>(m: &'a Module, each: u32, chosen: Option<bool>, work: impl FnOnce(Part<'a>)) {
    let u = |n| m.u(n);
    let (n, rows, base, group) = (m.param(1), m.param(2), m.param(3), m.group());
    let Some(down) = chosen else { return work(Part { group, base, x: u(0), out: u(0) }) };
    // The plan of `Picks` holds the block, word offset, weight and ID of each choice. The table has three words for each
    // expert of the layer, and then the address of its block.
    let groups = (rows + u(each - 1)) / u(each);
    let slot = group / groups;
    let choice = slot * u(4);
    m.when_less(m.word(3, choice), u(u32::MAX), || {
        let at = m.param(4) * u(3) + m.load(3, choice + u(3)).uint() * u(2);
        let (low, high) = (m.word(1, at), m.word(1, at + u(1)));
        m.reach(low, high);
        let base = m.word(3, choice + u(1)) + base;
        work(Part { group: group % groups, base, x: if down { slot * n } else { u(0) }, out: slot * rows });
    });
}

/// One step of all experts that a token chose. Buffers: output, table with addresses, input (rounded for `dot`), plan. The matrix
/// starts `run` words after its expert. None if a kernel would have to read single rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn chosen_plan<'a>(kind: u32, [cols, rows]: [u32; 2], down: bool, dot: bool, epilogue: Epilogue, buffers: [&'a Buffer; BINDINGS], run: u32, [layer, used]: [u32; 2], arg: f32) -> io::Result<Plan<'a>> {
    let each = if dot { 8 } else if grid(kind) { 2 } else { 4 };
    let groups = rows.div_ceil(each).checked_mul(used).ok_or_else(|| io::Error::other("product too large"))?;
    let mut params = [0; PARAMS];
    params[1..6].copy_from_slice(&[cols, rows, run, layer, arg.to_bits()]);
    Ok(Plan { kernel: Kernel::Chosen { kind, down, dot, epilogue }, buffers, groups, params })
}

/// Coalesced single- or multi-row matrix-vector product.

/// `R = 4` computes four consecutive output rows per 32-lane workgroup for `batch == 1`,
/// sharing input vector loads across all four rows.
fn vector_rows<const R: usize>(m: &Module, kind: u32, wide: bool, epilogue: Epilogue, chosen: Option<bool>) {
    part(m, R as u32, chosen, |p| vector_part::<R>(m, kind, wide, epilogue, p));
}
fn vector_part<'a, const R: usize>(m: &'a Module, kind: u32, wide: bool, epilogue: Epilogue, p: Part<'a>) {
    let u = |n| m.u(n);
    let (n, rows, group, base) = (m.param(1), m.param(2), p.group, p.base);
    let (lane, zero) = (m.lane(), m.f(0.));
    let (row0, x) = if R == 1 {
        (group % rows, group / rows * n)
    } else {
        (group * u(R as u32), p.x)
    };
    let byte = |b: Index<'a>| (m.word(1, base + b / u(4)) >> ((b % u(4)) * u(8))) & u(255);
    let sums = if grid(kind) {
        m.fold(lane * u(8), n, 256, [zero; R], |k, mut sums| {
            let xs: [_; 8] = std::array::from_fn(|i| m.load(2, x + k + u(i as u32)));
            let ws_all: [_; R] = std::array::from_fn(|r| packed8(m, kind, base, (row0 + u(r as u32)) * n + k));
            for r in 0..R {
                sums[r] = (0..8).fold(sums[r], |s, i| s + ws_all[r][i] * xs[i]);
            }
            sums
        })
    } else if kind == 8 {
        // 32 lanes cover 4 Q8_0 blocks (128 weights = 34 words): 8 lanes per block, 4 bytes per lane.
        let blk = lane / u(8);
        let sub = lane % u(8);
        let scale_off = (blk * u(34)) / u(4);
        let scale_shift = (blk % u(2)) * u(16);
        let data_off = (blk * u(34) + u(2)) / u(4) + sub;
        let aligned = (blk % u(2)).eq(u(1));
        let row_words = (n / u(128)) * u(34);
        let row_bases: [_; R] = std::array::from_fn(|r| base + (row0 + u(r as u32)) * row_words);
        let x_lane = x + lane * u(4);
        m.fold(u(0), n, 128, [zero; R], |k, mut sums| {
            let xs: [_; 4] = std::array::from_fn(|i| m.load(2, x_lane + k + u(i as u32)));
            let step_words = (k / u(128)) * u(34);
            // Issue all R rows' global loads before unpacking so latency overlaps.
            let loaded: [_; R] = std::array::from_fn(|r| {
                let start = row_bases[r] + step_words;
                (
                    m.word(1, start + scale_off),
                    m.word(1, start + data_off),
                    m.word(1, start + data_off + u(1)),
                )
            });
            for r in 0..R {
                let (sw, w0, w1) = loaded[r];
                let scale = (sw >> scale_shift).low_half();
                let packed4 = aligned.index(w0, (w0 >> u(16)) | (w1 << u(16)));
                let dot4 = (0..4u32).fold(zero, |s, i| {
                    let b = (packed4 >> u(i * 8)) & u(255);
                    s + ((b ^ u(128)).float() - m.f(128.)) * xs[i as usize]
                });
                sums[r] = sums[r] + scale * dot4;
            }
            sums
        })
    } else if wide && matches!(kind, 12 | 13) {
        let five = kind == 13;
        let stride = u(if five { 44 } else { 36 });
        let qs_off = if five { 12 } else { 4 };
        let lword = lane / u(4);
        let lshift = (lane % u(4)) * u(8);
        let row_words = (n / u(256)) * stride;
        let row_bases: [_; R] = std::array::from_fn(|r| base + (row0 + u(r as u32)) * row_words);
        m.fold(u(0), n, 256, [zero; R], |k, mut sums| {
            let xs: [_; 8] = std::array::from_fn(|p| m.load(2, x + k + lane + u(p as u32 * LANES)));
            let step_words = (k / u(256)) * stride;
            for r in 0..R {
                let p = row_bases[r] + step_words;
                let (d, dmin) = m.word(1, p).unpack_halves();
                let (s0, s1, s2) = (m.word(1, p + u(1)), m.word(1, p + u(2)), m.word(1, p + u(3)));
                let qh = five.then(|| (m.word(1, p + u(4) + lword) >> lshift) & u(255));
                for pair in 0..4u32 {
                    let qb = (m.word(1, p + u(qs_off + pair * 8) + lword) >> lshift) & u(255);
                    for half in 0..2u32 {
                        let plane = pair * 2 + half;
                        let sh = u((plane & 3) * 8);
                        let b_sc = (s0 >> sh) & u(255);
                        let b_mn = (s1 >> sh) & u(255);
                        let (sc, mn) = if plane < 4 {
                            ((b_sc & u(63)).float(), (b_mn & u(63)).float())
                        } else {
                            let b_hi = (s2 >> sh) & u(255);
                            (
                                ((b_hi & u(15)) | ((b_sc >> u(6)) << u(4))).float(),
                                ((b_hi >> u(4)) | ((b_mn >> u(6)) << u(4))).float(),
                            )
                        };
                        let mut q = (qb >> u(half * 4)) & u(15);
                        if let Some(h) = qh {
                            q = q | (((h >> u(plane)) & u(1)) << u(4));
                        }
                        sums[r] = sums[r] + (d * sc * q.float() - dmin * mn) * xs[plane as usize];
                    }
                }
            }
            sums
        })
    } else if wide && kind == 14 {
        let row_bytes = (n / u(256)) * u(210);
        let row_bases: [_; R] = std::array::from_fn(|r| (row0 + u(r as u32)) * row_bytes);
        let sc_lane = lane / u(16);
        m.fold(u(0), n, 256, [zero; R], |k, mut sums| {
            let xs: [_; 8] = std::array::from_fn(|p| m.load(2, x + k + lane + u(p as u32 * LANES)));
            let step_bytes = (k / u(256)) * u(210);
            for r in 0..R {
                let p = row_bases[r] + step_bytes;
                let sc_w = base + (p + u(192)) / u(4);
                let aligned = (p % u(4)).eq(u(0));
                // Load all 16 scale bytes + d (18 bytes) in 5 consecutive word loads instead of 9.
                let sw0 = m.word(1, sc_w);
                let sw1 = m.word(1, sc_w + u(1));
                let sw2 = m.word(1, sc_w + u(2));
                let sw3 = m.word(1, sc_w + u(3));
                let sw4 = m.word(1, sc_w + u(4));
                let d = aligned.index(sw4, sw4 >> u(16)).low_half();
                let sc_words = [
                    aligned.index(sw0, (sw0 >> u(16)) | (sw1 << u(16))),
                    aligned.index(sw1, (sw1 >> u(16)) | (sw2 << u(16))),
                    aligned.index(sw2, (sw2 >> u(16)) | (sw3 << u(16))),
                    aligned.index(sw3, (sw3 >> u(16)) | (sw4 << u(16))),
                ];
                for h in 0..2u32 {
                    let qh = byte(p + u(128 + h * 32) + lane);
                    let ql0 = byte(p + u(h * 64) + lane);
                    let ql1 = byte(p + u(h * 64 + 32) + lane);
                    for q in 0..4u32 {
                        let sc_idx = h * 8 + q * 2;
                        let sw = sc_words[(sc_idx / 4) as usize];
                        let sc_b = (sw >> ((u(sc_idx % 4) + sc_lane) * u(8))) & u(255);
                        let scale = d * ((sc_b ^ u(128)).float() - m.f(128.));
                        let low = ((if q % 2 == 0 { ql0 } else { ql1 }) >> u((q / 2) * 4)) & u(15);
                        let high = (qh >> u(q * 2)) & u(3);
                        sums[r] = sums[r]
                            + scale * ((low | (high << u(4))).float() - m.f(32.)) * xs[(h * 4 + q) as usize];
                    }
                }
            }
            sums
        })
    } else {
        m.fold(lane, n, 128, [zero; R], |k, mut sums| {
            for j in 0..4u32 {
                let at = k + u(j * LANES);
                let xv = m.load(2, x + at);
                for r in 0..R {
                    sums[r] = sums[r] + packed(m, kind, base, (row0 + u(r as u32)) * n + at) * xv;
                }
            }
            sums
        })
    };
    let ys = sums.map(|s| m.sum(s));
    m.when_less(lane, u(1), || {
        for (r, y) in ys.into_iter().enumerate() {
            apply_epilogue(m, epilogue, if R == 1 { group } else { p.out + row0 + u(r as u32) }, y);
        }
    });
}

/// 128 lanes compute 64 output channels for 16 or 32 input vectors.
/// Each lane accumulates four channels for a stripe of tokens. The workgroup
/// transposes both inputs in shared memory, with padding to avoid bank conflicts.
fn block_product(m: &Module, kind: u32, tokens: u32, epilogue: Epilogue) {
    match tokens {
        16 => tile::<8>(m, kind, epilogue),
        32 => tile::<16>(m, kind, epilogue),
        64 => tile::<32>(m, kind, epilogue),
        _ => unreachable!(),
    }
}

fn tile<const N: usize>(m: &Module, kind: u32, epilogue: Epilogue) {
    let tokens = N as u32 * 2;
    let u = |n| m.u(n);
    let (cols, rows, base, batch) = (m.param(1), m.param(2), m.param(3), m.param(4));
    let (group, lane) = (m.group(), m.lane());
    let channel = group % (rows / u(64)) * u(64);
    let token = group / (rows / u(64)) * u(tokens);
    let (column, line) = (lane % u(16), lane / u(16));
    let warp = lane / u(32);
    let w_row = (warp / u(2)) * u(32) + (lane % u(32));
    let w_first = (warp % u(2)) * u(8);
    let q8_row = lane / u(2);
    let q8_first = (lane % u(2)) * u(8);
    let values = u(16 * 65);
    let sums = m.fold(u(0), cols, 16, [m.f(0.); N], |k, mut sums| {
        let col = k + column;
        if grid(kind) {
            let ws = packed8(m, kind, base, (channel + w_row) * cols + k + w_first);
            for (i, w) in ws.into_iter().enumerate() {
                m.share((w_first + u(i as u32)) * u(65) + w_row, w);
            }
        } else if kind == 8 {
            // 2 lanes per row, 8 weights per lane: 4 global loads and 1 half-unpack per lane.
            let ws = packed8(m, 8, base, (channel + q8_row) * cols + k + q8_first);
            for (i, w) in ws.into_iter().enumerate() {
                m.share((q8_first + u(i as u32)) * u(65) + q8_row, w);
            }
        } else {
            for i in (0..64).step_by(8) {
                let r = line + u(i);
                let weight = packed(m, kind, base, (channel + r) * cols + col);
                m.share(column * u(65) + r, weight);
            }
        }
        for i in (0..tokens).step_by(8) {
            let r = line + u(i);
            let t = (token + r).min(batch - u(1));
            m.share(values + column * u(tokens + 1) + r, m.load(2, t * cols + col));
        }
        m.barrier();
        for j in 0..16 {
            let weights: [_; 4] = std::array::from_fn(|i| m.shared(u(j * 65 + i as u32 * 16) + column));
            for (i, acc) in sums.chunks_exact_mut(4).enumerate() {
                let x = m.shared(values + u(j * (tokens + 1) + i as u32 * 8) + line);
                for (sum, w) in acc.iter_mut().zip(weights) {
                    *sum = *sum + w * x;
                }
            }
        }
        m.barrier();
        sums
    });
    for (i, acc) in sums.chunks_exact(4).enumerate() {
        let t = token + line + u(i as u32 * 8);
        m.when_less(t, batch, || {
            for (j, &y) in acc.iter().enumerate() {
                apply_epilogue(m, epilogue, t * rows + channel + column + u(j as u32 * 16), y);
            }
        });
    }
}

/// Rows of a panel, and columns of it that lie together. These are the operands of one product of the tensor cores.
pub(super) const HIGH: u32 = 16;
/// Words of so many rows and columns.
const PIECE: u32 = HIGH * HIGH / 2;

/// Rows from which on it pays to make panels of a matrix for one product.
pub(super) const PANELS_FROM: u32 = 8;

/// Where a product of panels leaves its sums.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum To {
    /// Rows of floats.
    Rows(Epilogue),
    /// Panels for the next product: the sums, their capped activation, or that of a gate (binding 3) and them.
    Panels,
    Capped,
    Gated,
}
/// Words where the operands and the output start, the first row of an output of floats, and the argument of the epilogue.
#[derive(Clone, Copy, Default)]
pub(super) struct PanelPlaces {
    pub w: u32,
    pub x: u32,
    pub out: u32,
    pub gate: u32,
    pub arg: u32,
    /// Rows of floats from one token to the next, where 0 is as good as 1.
    pub step: u32,
}

/// Words of a matrix in panels.
pub(super) fn panel_words(rows: u32, cols: u32) -> u32 {
    rows.next_multiple_of(HIGH) * (cols / 2)
}
/// `rows` rows of `x`, or those that `list` names for each row of the output.
pub(super) fn input_panels_plan<'a>([out, x]: [&'a Buffer; 2], list: Option<&'a Buffer>, [cols, rows]: [u32; 2]) -> Plan<'a> {
    let words = panel_words(rows, cols);
    let mut params = [0; PARAMS];
    params[1..4].copy_from_slice(&[words, rows, cols]);
    let kernel = Kernel::InputPanels { listed: list.is_some() };
    Plan { kernel, buffers: [out, x, list.unwrap_or(x), x], groups: words.div_ceil(128), params }
}
/// A packed matrix from word `base` on, to panels from word `to` on.
pub(super) fn weight_panels_plan<'a>(kind: u32, [out, w]: [&'a Buffer; 2], [cols, rows]: [u32; 2], base: u32, to: u32) -> Plan<'a> {
    let eights = panel_words(rows, cols) / 4;
    let mut params = [0; PARAMS];
    params[1..6].copy_from_slice(&[eights, cols, base, rows, to]);
    Plan { kernel: Kernel::WeightPanels(kind), buffers: [out, w, w, w], groups: eights.div_ceil(128), params }
}
/// The product of a matrix and `batch` rows. Buffers: output, matrix, rows, gate.
pub(super) fn panel_plan<'a>(to: To, buffers: [&'a Buffer; BINDINGS], [cols, rows, batch]: [u32; 3], at: PanelPlaces) -> Plan<'a> {
    // Four panels wide would need more registers than there are. What spills then makes some passes ten times as slow on NVIDIA.
    let wide = if batch <= HIGH { 1 } else { 2 };
    let mut params = [0; PARAMS];
    params[1..10].copy_from_slice(&[cols, rows, at.w, batch, at.arg, at.x, at.out, at.gate, at.step.max(1)]);
    let groups = rows.div_ceil(TILE as u32 * HIGH) * batch.div_ceil(wide * HIGH);
    Plan { kernel: Kernel::PanelProduct { wide, to }, buffers, groups, params }
}

/// Rows of floats as half floats in panels: groups of 16 rows, and of these 16 columns after the other. The tensor cores take
/// such a piece from memory at once. Zeros fill the last panel. [words, rows, cols]
fn input_panels(m: &Module, listed: bool) {
    let u = |n| m.u(n);
    let (words, rows, cols) = (m.param(1), m.param(2), m.param(3));
    let i = m.group() * u(128) + m.lane();
    m.when_less(i, words, || {
        let (piece, line, pair) = (i / u(PIECE), i % u(PIECE) / u(HIGH / 2), i % u(HIGH / 2));
        let across = cols / u(HIGH);
        let (row, col) = (piece / across * u(HIGH) + line, piece % across * u(HIGH) + pair * u(2));
        let there = row.lt(rows);
        let row = row.min(rows - u(1));
        // A list has the largest number for rows that are not there.
        let from = if listed { m.word(2, row) } else { row };
        let there = if listed { there & from.lt(u(u32::MAX)) } else { there };
        let at = there.index(from, u(0)) * cols + col;
        let zero = m.f(0.);
        let value = |at| there.pick(m.load(1, at), zero);
        m.store_word(0, i, value(at).halves(value(at + u(1))));
    });
}

/// The same for a packed matrix. [eights of weights, cols, words before the matrix, rows, words before the panels]
fn weight_panels(m: &Module, kind: u32) {
    let u = |n| m.u(n);
    let (eights, cols, base, rows, to) = (m.param(1), m.param(2), m.param(3), m.param(4), m.param(5));
    let i = m.group() * u(128) + m.lane();
    m.when_less(i, eights, || {
        let (piece, line, half) = (i / u(PIECE / 4), i % u(PIECE / 4) / u(2), i % u(2));
        let across = cols / u(HIGH);
        let (row, col) = (piece / across * u(HIGH) + line, piece % across * u(HIGH) + half * u(8));
        let w = packed8(m, kind, base, row.min(rows - u(1)) * cols + col);
        for j in 0..4 {
            let both = w[2 * j].halves(w[2 * j + 1]);
            m.store_word(0, to + i * u(4) + u(j as u32), row.lt(rows).index(both, u(0)));
        }
    });
}

/// Panels of the matrix in a tile, which one subgroup makes.
const TILE: usize = 4;

/// The product of a matrix with many rows, both in panels. No shared memory and no barrier until the sums are there.
/// [cols, rows, words before the matrix, batch, argument of the epilogue, words before the rows, before the output, the gate, step]
///
/// The groups take all tokens for some rows before they go on, so that those come from memory once.
fn panel_product<'a, const WIDE: usize>(m: &'a Module, to: To) {
    let u = |n| m.u(n);
    let (cols, rows, batch) = (m.param(1), m.param(2), m.param(4));
    let across = cols / u(HIGH);
    let (high, wide) = (u(TILE as u32), u(WIDE as u32));
    // In units of panels.
    let up = |x: Index<'a>, by: Index<'a>| (x + by - u(1)) / by;
    let (downs, tokens) = (up(rows, u(HIGH)), up(batch, u(HIGH)));
    let tiles = up(tokens, wide);
    let (left, top) = (m.group() / tiles * high, m.group() % tiles * wide);
    // Those past the end read the last one again, for nothing.
    let first = |panel: Index<'a>, i: usize, end: Index<'a>| (panel + u(i as u32)).min(end - u(1)) * across;
    let w: [_; TILE] = std::array::from_fn(|i| first(left, i, downs));
    let x: [_; WIDE] = std::array::from_fn(|i| first(top, i, tokens));
    let (w_base, x_base) = (m.param(3), m.param(6));
    let mut sums = [m.coop_zero(); 16];
    let run = |k: Index<'a>, sums: &mut [super::spirv::Coop<'a>]| {
        let w = w.map(|w| m.coop_panel(1, w_base + (w + k) * u(PIECE), u(HIGH / 2), false));
        let x = x.map(|x| m.coop_panel(2, x_base + (x + k) * u(PIECE), u(HIGH / 2), true));
        for (i, sum) in sums.iter_mut().enumerate() {
            *sum = m.coop_mma(w[i / WIDE], x[i % WIDE], *sum);
        }
    };
    macro_rules! fold {
        ($n:literal) => {
            m.fold_coop(u(0), across, 1, [m.coop_zero(); $n], |k, mut s| { run(k, &mut s); s }).into_iter().zip(&mut sums).for_each(|(s, to)| *to = s)
        };
    }
    match WIDE { 1 => fold!(4), 2 => fold!(8), _ => fold!(16) }
    let (arg, out, step) = (m.param(5), m.param(7), m.param(9));
    for (i, &sum) in sums[..TILE * WIDE].iter().enumerate() {
        let (down, along) = (left + u((i / WIDE) as u32), top + u((i % WIDE) as u32));
        let (row, token) = (down * u(HIGH), along * u(HIGH));
        let share = || {
            m.coop_store_c(u(0), sum, u(HIGH));
            m.barrier();
        };
        let floats = |epilogue| {
            share();
            for j in 0..8 {
                let at = m.lane() + u(32 * j);
                let (r, t) = (row + at / u(HIGH), token + at % u(HIGH));
                let value = m.shared(at);
                m.when_less(t, batch, || m.when_less(r, rows, || apply_epilogue(m, epilogue, (out + t * step) * rows + r, value)));
            }
            m.barrier();
        };
        match to {
            To::Rows(Epilogue::Plain) => {
                // Rows and tokens past the end have no place in the output.
                let whole = m.whole(row + u(HIGH), rows) * m.whole(token + u(HIGH), batch);
                m.when_less(u(0), whole, || m.coop_store_columns((out + token * step) * rows + row, sum, rows * step));
                m.when_less(whole, u(1), || floats(Epilogue::Plain));
            }
            To::Rows(epilogue) => floats(epilogue),
            _ => m.when_less(down, downs, || m.when_less(along, tokens, || {
                share();
                let piece = (along * downs + down) * u(PIECE);
                for j in 0..4 {
                    let at = m.lane() + u(32 * j);
                    let (t, r) = (at / u(HIGH / 2), at % u(HIGH / 2) * u(2 * HIGH));
                    let pair = [m.shared(r + t), m.shared(r + u(HIGH) + t)];
                    let [a, b] = match to {
                        To::Capped => pair.map(|y| capped(m, y, arg.as_float())),
                        To::Gated => {
                            let gate = m.word(3, m.param(8) + piece + at).unpack_halves();
                            [math::swiglu(gate.0, pair[0], arg.as_float()), math::swiglu(gate.1, pair[1], arg.as_float())]
                        }
                        _ => pair,
                    };
                    m.store_word(0, out + piece + at, a.halves(b));
                }
                m.barrier();
            })),
        }
    }
}

/// Quantizes `n` floats (32 per workgroup) into Q8_1 blocks of 8 int8x4 words + 1 f32 scale.
fn round_q8(m: &Module) {
    let u = |n| m.u(n);
    let (group, lane, zero) = (m.group(), m.lane(), m.f(0.));
    let v = m.load(1, group * u(LANES) + lane);
    let peak = m.reduce([v.abs()], |[a], [b]| [b.gt(a).pick(b, a)])[0];
    let scale = peak / m.f(127.);
    let inv = peak.gt(zero).pick(m.f(127.) / peak, zero);
    let s = v * inv;
    let mag = (s.abs() + m.f(0.5)).floor().uint().min(u(127));
    let q_byte = zero.gt(s).index((u(0) - mag) & u(255), mag);
    let b1 = m.shuffle_xor_u32(q_byte, 1);
    let b2 = m.shuffle_xor_u32(q_byte, 2);
    let b3 = m.shuffle_xor_u32(q_byte, 3);
    let word = q_byte | (b1 << u(8)) | (b2 << u(16)) | (b3 << u(24));
    let out = group * u(9);
    m.when_less(lane % u(4), u(1), || m.store_word(0, out + lane / u(4), word));
    m.when_less(lane, u(1), || m.store(out + u(8), scale));
}

/// Hardware `OpSDot` (`dp4a`) 4-warp (128-lane) matrix-vector product against Q8_1-quantized inputs.
/// Each 32-lane warp independently computes `R` output rows with subgroup shuffles (zero shared memory).
fn dot_rows<const R: usize>(m: &Module, kind: u32, epilogue: Epilogue, chosen: Option<bool>) {
    assert!(chosen != Some(true), "rounded rows of their own");
    part(m, 4 * R as u32, chosen, |p| dot_part::<R>(m, kind, epilogue, p));
}
fn dot_part<'a, const R: usize>(m: &'a Module, kind: u32, epilogue: Epilogue, p: Part<'a>) {
    let u = |n| m.u(n);
    let (n, rows, group, base) = (m.param(1), m.param(2), p.group, p.base);
    let (local, zero) = (m.lane(), m.f(0.));
    let warp = local / u(LANES);
    let lane = local % u(LANES);
    let row0 = (group * u(4) + warp) * u(R as u32);
    m.when_less(row0, rows, || {
        let byte = |b: Index<'a>| (m.word(1, base + b / u(4)) >> ((b % u(4)) * u(8))) & u(255);
        let u16_even = |b: Index<'a>| (m.word(1, base + b / u(4)) >> ((b % u(4)) * u(8))) & u(0xFFFF);
        let half_even = |b: Index<'a>| (m.word(1, base + b / u(4)) >> ((b % u(4)) * u(8))).low_half();
        let u32_even = |b: Index<'a>| {
            let w = base + b / u(4);
            let lo = m.word(1, w);
            let hi = m.word(1, w + u(1));
            (b % u(4)).eq(u(0)).index(lo, (lo >> u(16)) | (hi << u(16)))
        };
        let u64_even = |b: Index<'a>| {
            let w = base + b / u(4);
            let w0 = m.word(1, w);
            let w1 = m.word(1, w + u(1));
            let w2 = m.word(1, w + u(2));
            let aligned = (b % u(4)).eq(u(0));
            (
                aligned.index(w0, (w0 >> u(16)) | (w1 << u(16))),
                aligned.index(w1, (w1 >> u(16)) | (w2 << u(16))),
            )
        };
        let sums = if matches!(kind, 2 | 3 | 6 | 7) {
            // Q4_0 (18B), Q4_1 (20B), Q5_0 (22B), Q5_1 (24B): 4 blocks (128 weights) per iter.
            let five = kind >= 6;
            let has_min = kind % 2 == 1;
            let header = if has_min { 4u32 } else { 2u32 };
            let codes = header + if five { 4 } else { 0 };
            let bsize = codes + 16;
            let blk = lane / u(8);
            let sub = lane % u(8);
            let sub_lo = sub % u(4);
            let nib_sh = (sub / u(4)) * u(4);
            let row_bytes = (n / u(32)) * u(bsize);
            let row_bases: [_; R] = std::array::from_fn(|r| (row0 + u(r as u32)) * row_bytes);
            m.fold(u(0), n, 128, [zero; R], |k, mut sums| {
                let x_blk = (k / u(32) + blk) * u(9);
                let x4 = m.word(2, x_blk + sub);
                let x_scale = m.load(2, x_blk + u(8));
                let xsum4 = m.sdot(u(0x0101_0101), x4);
                let step_bytes = (k / u(32) + blk) * u(bsize);
                for r in 0..R {
                    let block = row_bases[r] + step_bytes;
                    let d = half_even(block);
                    let bias = if has_min {
                        half_even(block + u(2))
                    } else {
                        d * m.f(if five { -16. } else { -8. })
                    };
                    let q_word = u32_even(block + u(codes) + sub_lo * u(4));
                    let mut w = (q_word >> nib_sh) & u(0x0F0F_0F0F);
                    if five {
                        let qh = u32_even(block + u(header));
                        let h4 = (qh >> (sub * u(4))) & u(15);
                        w = w | (((h4 * u(0x0020_4081)) & u(0x0101_0101)) << u(4));
                    }
                    sums[r] = sums[r] + x_scale * (d * m.sdot(w, x4) + bias * xsum4);
                }
                sums
            })
        } else if kind == 8 {
            let blk = lane / u(8);
            let sub = lane % u(8);
            let scale_off = (blk * u(34)) / u(4);
            let scale_shift = (blk % u(2)) * u(16);
            let data_off = (blk * u(34) + u(2)) / u(4) + sub;
            let aligned = (blk % u(2)).eq(u(1));
            let row_words = (n / u(128)) * u(34);
            let row_bases: [_; R] = std::array::from_fn(|r| base + (row0 + u(r as u32)) * row_words);
            let next_lane = (lane + u(1)) & u(31);
            let is_last = sub.eq(u(7));
            // Unroll 2x along k (256 weights = 68 words per iter) to double memory-level parallelism.
            m.fold(u(0), n, 256, [zero; R], |k, mut sums| {
                let x_blk0 = (k / u(32) + blk) * u(9);
                let x_blk1 = x_blk0 + u(4 * 9);
                let x4_0 = m.word(2, x_blk0 + sub);
                let xs_0 = m.load(2, x_blk0 + u(8));
                let x4_1 = m.word(2, x_blk1 + sub);
                let xs_1 = m.load(2, x_blk1 + u(8));
                let step0 = (k / u(128)) * u(34);
                let step1 = step0 + u(34);
                let load0: [_; R] = std::array::from_fn(|r| {
                    let start = row_bases[r] + step0;
                    (m.word(1, start + scale_off), m.word(1, start + data_off))
                });
                let load1: [_; R] = std::array::from_fn(|r| {
                    let start = row_bases[r] + step1;
                    (m.word(1, start + scale_off), m.word(1, start + data_off))
                });
                for r in 0..R {
                    let (sw, w0) = load0[r];
                    let scale = (sw >> scale_shift).low_half();
                    let w1 = is_last.index(m.shuffle_u32(sw, next_lane), m.shuffle_u32(w0, next_lane));
                    let packed4 = aligned.index(w0, (w0 >> u(16)) | (w1 << u(16)));
                    sums[r] = sums[r] + (scale * xs_0) * m.sdot(packed4, x4_0);
                }
                for r in 0..R {
                    let (sw, w0) = load1[r];
                    let scale = (sw >> scale_shift).low_half();
                    let w1 = is_last.index(m.shuffle_u32(sw, next_lane), m.shuffle_u32(w0, next_lane));
                    let packed4 = aligned.index(w0, (w0 >> u(16)) | (w1 << u(16)));
                    sums[r] = sums[r] + (scale * xs_1) * m.sdot(packed4, x4_1);
                }
                sums
            })
        } else if kind == 10 {
            // Q2_K: 256 weights = 84 bytes = 21 aligned words.
            let row_words = (n / u(256)) * u(21);
            let row_bases: [_; R] = std::array::from_fn(|r| base + (row0 + u(r as u32)) * row_words);
            let plane = lane / u(4);
            let group_s = lane / u(2);
            let sub = lane % u(4);
            let x_sub = sub * u(2);
            let qs_rel = u(4) + (plane / u(4)) * u(8) + sub * u(2);
            let sh = (plane % u(4)) * u(2);
            let sc_word_off = group_s / u(4);
            let sc_shift = (group_s % u(4)) * u(8);
            m.fold(u(0), n, 256, [zero; R], |k, mut sums| {
                let x_blk = (k / u(32) + plane) * u(9);
                let x0 = m.word(2, x_blk + x_sub);
                let x1 = m.word(2, x_blk + x_sub + u(1));
                let x_scale = m.load(2, x_blk + u(8));
                let xsum8 = (m.sdot_i32(u(0x0101_0101), x0) + m.sdot_i32(u(0x0101_0101), x1)).signed_float();
                let step_words = (k / u(256)) * u(21);
                for r in 0..R {
                    let p = row_bases[r] + step_words;
                    let (d, dmin) = m.word(1, p + u(20)).unpack_halves();
                    let s = (m.word(1, p + sc_word_off) >> sc_shift) & u(255);
                    let sc = (s & u(15)).float();
                    let mn = (s >> u(4)).float();
                    let q0 = m.word(1, p + qs_rel);
                    let q1 = m.word(1, p + qs_rel + u(1));
                    let w0 = (q0 >> sh) & u(0x0303_0303);
                    let w1 = (q1 >> sh) & u(0x0303_0303);
                    let dot = (m.sdot_i32(w0, x0) + m.sdot_i32(w1, x1)).signed_float();
                    sums[r] = sums[r] + x_scale * (d * sc * dot - dmin * mn * xsum8);
                }
                sums
            })
        } else if kind == 11 {
            // Q3_K: 256 weights = 110 bytes.
            let row_bytes = (n / u(256)) * u(110);
            let row_bases: [_; R] = std::array::from_fn(|r| (row0 + u(r as u32)) * row_bytes);
            let plane = lane / u(4);
            let group_s = lane / u(2);
            let sub = lane % u(4);
            let x_sub = sub * u(2);
            let qs_rel = u(32) + (plane / u(4)) * u(32) + sub * u(8);
            let qh_rel = sub * u(8);
            let sh = (plane % u(4)) * u(2);
            let sc_low_off = u(96) + group_s % u(8);
            let sc_low_sh = (group_s / u(8)) * u(4);
            let sc_hi_off = u(104) + group_s % u(4);
            let sc_hi_sh = (group_s / u(4)) * u(2);
            m.fold(u(0), n, 256, [zero; R], |k, mut sums| {
                let x_blk = (k / u(32) + plane) * u(9);
                let x0 = m.word(2, x_blk + x_sub);
                let x1 = m.word(2, x_blk + x_sub + u(1));
                let x_scale = m.load(2, x_blk + u(8));
                let xsum8 = (m.sdot_i32(u(0x0101_0101), x0) + m.sdot_i32(u(0x0101_0101), x1)).signed_float();
                let step_bytes = (k / u(256)) * u(110);
                for r in 0..R {
                    let p = row_bases[r] + step_bytes;
                    let d = half_even(p + u(108));
                    let low = (byte(p + sc_low_off) >> sc_low_sh) & u(15);
                    let high = (byte(p + sc_hi_off) >> sc_hi_sh) & u(3);
                    let sc = d * ((low | (high << u(4))).float() - m.f(32.));
                    let (q0, q1) = u64_even(p + qs_rel);
                    let (h0, h1) = u64_even(p + qh_rel);
                    let w0 = ((q0 >> sh) & u(0x0303_0303)) | (((h0 >> plane) & u(0x0101_0101)) << u(2));
                    let w1 = ((q1 >> sh) & u(0x0303_0303)) | (((h1 >> plane) & u(0x0101_0101)) << u(2));
                    let dot = (m.sdot_i32(w0, x0) + m.sdot_i32(w1, x1)).signed_float();
                    sums[r] = sums[r] + sc * x_scale * (dot - m.f(4.) * xsum8);
                }
                sums
            })
        } else if matches!(kind, 12 | 13) {
            // Q4_K (36 aligned words) and Q5_K (44 aligned words).
            let five = kind == 13;
            let stride = u(if five { 44 } else { 36 });
            let row_words = (n / u(256)) * stride;
            let row_bases: [_; R] = std::array::from_fn(|r| base + (row0 + u(r as u32)) * row_words);
            let plane = lane / u(4);
            let sub = lane % u(4);
            let x_sub = sub * u(2);
            let qs_rel = u(if five { 12 } else { 4 }) + (plane / u(2)) * u(8) + sub * u(2);
            let qh_rel = u(4) + sub * u(2);
            let nib_sh = (plane % u(2)) * u(4);
            let sc_sh = (plane & u(3)) * u(8);
            let low4 = plane.lt(u(4));
            m.fold(u(0), n, 256, [zero; R], |k, mut sums| {
                let x_blk = (k / u(32) + plane) * u(9);
                let x0 = m.word(2, x_blk + x_sub);
                let x1 = m.word(2, x_blk + x_sub + u(1));
                let x_scale = m.load(2, x_blk + u(8));
                let xsum8 = (m.sdot_i32(u(0x0101_0101), x0) + m.sdot_i32(u(0x0101_0101), x1)).signed_float();
                let step_words = (k / u(256)) * stride;
                for r in 0..R {
                    let p = row_bases[r] + step_words;
                    let (d, dmin) = m.word(1, p).unpack_halves();
                    let s0 = m.word(1, p + u(1));
                    let s1 = m.word(1, p + u(2));
                    let s2 = m.word(1, p + u(3));
                    let b_sc = (s0 >> sc_sh) & u(255);
                    let b_mn = (s1 >> sc_sh) & u(255);
                    let b_hi = (s2 >> sc_sh) & u(255);
                    let sc = low4.index(b_sc & u(63), (b_hi & u(15)) | ((b_sc >> u(6)) << u(4))).float();
                    let mn = low4.index(b_mn & u(63), (b_hi >> u(4)) | ((b_mn >> u(6)) << u(4))).float();
                    let q0 = m.word(1, p + qs_rel);
                    let q1 = m.word(1, p + qs_rel + u(1));
                    let mut w0 = (q0 >> nib_sh) & u(0x0F0F_0F0F);
                    let mut w1 = (q1 >> nib_sh) & u(0x0F0F_0F0F);
                    if five {
                        let h0 = m.word(1, p + qh_rel);
                        let h1 = m.word(1, p + qh_rel + u(1));
                        w0 = w0 | (((h0 >> plane) & u(0x0101_0101)) << u(4));
                        w1 = w1 | (((h1 >> plane) & u(0x0101_0101)) << u(4));
                    }
                    let dot = (m.sdot_i32(w0, x0) + m.sdot_i32(w1, x1)).signed_float();
                    sums[r] = sums[r] + x_scale * (d * sc * dot - dmin * mn * xsum8);
                }
                sums
            })
        } else if kind == 14 {
            let row_bytes = (n / u(256)) * u(210);
            let row_bases: [_; R] = std::array::from_fn(|r| (row0 + u(r as u32)) * row_bytes);
            let plane = lane / u(4);
            let group_s = lane / u(2);
            let lane0 = (lane % u(4)) * u(8);
            let half_off = lane / u(16);
            let ql_rel = half_off * u(64) + (plane % u(2)) * u(32) + lane0;
            let qh_rel = u(128) + half_off * u(32) + lane0;
            let ql_sh = (plane % u(4) / u(2)) * u(4);
            let qh_sh = (plane % u(4)) * u(2);
            let x_sub = (lane % u(4)) * u(2);
            let to_i8 = |ql: Index<'a>, qh: Index<'a>| {
                let q6 = ((ql >> ql_sh) & u(0x0F0F_0F0F)) | (((qh >> qh_sh) & u(0x0303_0303)) << u(4));
                let neg = ((q6 & u(0x2020_2020)) ^ u(0x2020_2020)) >> u(5);
                (q6 & u(0x1F1F_1F1F)) | (neg * u(0xE0))
            };
            m.fold(u(0), n, 256, [zero; R], |k, mut sums| {
                let x_blk = (k / u(32) + lane / u(4)) * u(9);
                let x0 = m.word(2, x_blk + x_sub);
                let x1 = m.word(2, x_blk + x_sub + u(1));
                let x_scale = m.load(2, x_blk + u(8));
                let step_bytes = (k / u(256)) * u(210);
                for r in 0..R {
                    let p = row_bases[r] + step_bytes;
                    let d = half_even(p + u(208));
                    let sc = d * ((byte(p + u(192) + group_s) ^ u(128)).float() - m.f(128.));
                    let (ql0, ql1) = u64_even(p + ql_rel);
                    let (qh0, qh1) = u64_even(p + qh_rel);
                    let dot = (m.sdot_i32(to_i8(ql0, qh0), x0) + m.sdot_i32(to_i8(ql1, qh1), x1)).signed_float();
                    sums[r] = sums[r] + (sc * x_scale) * dot;
                }
                sums
            })
        } else if blocks::in_grid(kind) {
            let bytes = u(grid_bytes(kind));
            let row_blocks = n / u(256);
            m.fold(u(0), n, 256, [zero; R], |k, mut sums| {
                let x_blk = (k / u(32) + lane / u(4)) * u(9);
                let x_at = x_blk + (lane % u(4)) * u(2);
                let (x0, x1) = (m.word(2, x_at), m.word(2, x_at + u(1)));
                let x_scale = m.load(2, x_blk + u(8));
                for r in 0..R {
                    let block = ((row0 + u(r as u32)) * row_blocks + k / u(256)) * bytes;
                    let (scale, [w0, w1], shift) = blocks::grid(kind, block, lane * u(8), [u(0), u(1)], Bound(base));
                    let mut dot = (m.sdot_i32(w0, x0) + m.sdot_i32(w1, x1)).signed_float();
                    if let Some(s) = shift {
                        let ones = u(0x0101_0101);
                        dot = dot + s * (m.sdot_i32(ones, x0) + m.sdot_i32(ones, x1)).signed_float();
                    }
                    sums[r] = sums[r] + scale * x_scale * dot;
                }
                sums
            })
        } else {
            // IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18)
            let bsize = match kind { 16 => 66, 17 => 74, _ => 98 };
            let row_bytes = (n / u(256)) * u(bsize);
            let row_bases: [_; R] = std::array::from_fn(|r| (row0 + u(r as u32)) * row_bytes);
            let x_sub = (lane % u(4)) * u(2);
            let pair = lane % u(4);
            let sub32 = lane / u(4);
            let apply_sign4 = |s: Index<'a>, mask4: Index<'a>| {
                let raw_m = ((mask4 * u(0x0020_4081)) & u(0x0101_0101)) * u(0xFF);
                if kind == 18 {
                    (s ^ raw_m) + (raw_m & u(0x0101_0101))
                } else {
                    let nz = ((s + u(0x7F7F_7F7F)) & u(0x8080_8080)) >> u(7);
                    let msk = raw_m & (nz * u(0xFF));
                    (s ^ msk) + (msk & u(0x0101_0101))
                }
            };
            m.fold(u(0), n, 256, [zero; R], |k, mut sums| {
                let x_blk = (k / u(32) + sub32) * u(9);
                let x0 = m.word(2, x_blk + x_sub);
                let x1 = m.word(2, x_blk + x_sub + u(1));
                let x_scale = m.load(2, x_blk + u(8));
                let step_bytes = (k / u(256)) * u(bsize);
                for r in 0..R {
                    let block = row_bases[r] + step_bytes;
                    let (scale, s0, s1, sign_mask) = match kind {
                        16 => {
                            let grp = block + u(2) + sub32 * u(8);
                            let signs = u32_even(grp + u(4));
                            let code = byte(grp + pair);
                            let seven = (signs >> (pair * u(7))) & u(127);
                            let sign_mask = seven | (seven.parity() << u(7));
                            let scale = half_even(block) * m.f(0.125) * ((signs >> u(28)) * u(2) + u(1)).float();
                            (scale, m.word(1, u(256) + code * u(2)), m.word(1, u(256) + code * u(2) + u(1)), sign_mask)
                        }
                        17 => {
                            let grp = block + u(2) + sub32 * u(8);
                            let both = u16_even(grp + pair * u(2));
                            let code = u(256) + (both & u(511));
                            let seven = both >> u(9);
                            let sign_mask = seven | (seven.parity() << u(7));
                            let scales = byte(block + u(66) + sub32);
                            let sc = (scales >> ((lane / u(2)) % u(2) * u(4))) & u(15);
                            let scale = half_even(block) * m.f(0.125) * (sc * u(2) + u(1)).float();
                            (scale, m.word(1, u(256) + code * u(2)), m.word(1, u(256) + code * u(2) + u(1)), sign_mask)
                        }
                        _ => {
                            let bits = u32_even(block + u(66) + sub32 * u(4));
                            let seven = (bits >> (pair * u(7))) & u(127);
                            let sign_mask = seven | (seven.parity() << u(7));
                            let scale = half_even(block) * ((bits >> u(28)) * u(2) + u(1)).float() * m.f(0.25);
                            let codes = u16_even(block + u(2) + lane * u(2));
                            (scale, m.word(1, codes & u(255)), m.word(1, codes >> u(8)), sign_mask)
                        }
                    };
                    let w0 = apply_sign4(s0, sign_mask & u(15));
                    let w1 = apply_sign4(s1, sign_mask >> u(4));
                    let dot = (m.sdot_i32(w0, x0) + m.sdot_i32(w1, x1)).signed_float();
                    sums[r] = sums[r] + (scale * x_scale) * dot;
                }
                sums
            })
        };
        let ys = sums.map(|s| m.sum(s));
        m.when_less(lane, u(1), || {
            for (r, y) in ys.into_iter().enumerate() {
                apply_epilogue(m, epilogue, p.out + row0 + u(r as u32), y);
            }
        });
    });
}
