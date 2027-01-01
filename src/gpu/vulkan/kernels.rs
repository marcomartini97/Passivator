//! The kernels of `Compute` that the shared engine lacks. Binding 0 is the output, and parameter 0 the first workgroup.
//! Each function of `rows` lists its other bindings and its parameters.
use super::{
    math::{self, Real},
    nucleus::Search,
    portable,
    shader::{Epilogue, apply_epilogue, dot_row, packed, packed8},
    spirv::{Float, Index, LANES, Module},
};
use crate::cpu::kv::{Format, levels};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Shader {
    /// `[stream][row value]` by a factor a stream.
    Read,
    Write,
    /// `[a][b][width]` to `[b][a][width]`.
    Swap,
    /// Some columns of rows to some columns of other rows, whose other values stay.
    Columns,
    /// The columns of three inputs next to each other.
    Beside,
    Norm { gain: bool },
    Mean,
    Weigh,
    Strengthen,
    Matched,
    Factors,
    SinkhornFactors,
    SinkhornApply,
    Turn { near: bool },
    Heads { kind: u32, tokens: u32 },
    Transposed(u32),
    Capped,
    /// A matrix of EXL3 at so many half bits a weight, between its transforms.
    Exl3(u32),
    Hadamard(Side),
    ExpertHadamard(Side),
    ExpertExl3(u32),
    Convolve { silu: bool },
    Units,
    Decays,
    Delta,
    /// For keys of 128. `wide`: four columns of the values at a time, with subgroup shuffles.
    Delta128 { wide: bool },
    /// Rows of a cache. The number is that of the codes that are packed together.
    Encode(Format, u32),
    /// `spread`: each lane has a key of its own, for few vectors.
    Scores { format: Format, listed: bool, spread: bool },
    /// Attention with the tensor cores: queries, and stored rows or their columns, in panels for each head. Shares of all rows
    /// that some token may read, which are 0 but for its own. These in panels.
    Queries,
    StoredPanels { format: Format, columns: bool },
    Attend { sink: bool, listed: bool },
    SharePanels,
    Zero,
    Softmax { sink: bool, listed: bool },
    Sum { format: Format, listed: bool },
    /// The key of a group of rows.
    Pool { gated: bool },
    Rank { weighed: bool },
    Best,
    Bend(u32),
    /// The rows that an expert reads, its products, and its share of their results.
    Picks { gating: crate::experts::routed::Gating, biased: bool },
    Routed { kind: u32, down: bool, wide: bool },
    Mix,
    /// The rows of experts that a token uses, by a table of rows and weights.
    Shares,
    Gather,
    Product(u32, Epilogue),
    Scatter,
}

/// Which values a Hadamard transform scales before or after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Side {
    /// By half floats in binding 2.
    Before,
    After,
    /// By the signs of `cpu::kv`.
    SignsBefore,
    SignsAfter,
}

/// Parameters of the three passes of attention.
#[derive(Clone, Copy, Default)]
pub(super) struct Reach {
    /// Values of the output, or vectors of scores for the softmax.
    pub n: u32,
    pub heads: u32,
    /// The most rows that a token reads.
    pub most: u32,
    /// Values of a stored row, such rows for each token, query heads that share one, and its words.
    pub unit: u32,
    pub units: u32,
    pub group: u32,
    pub words: u32,
    /// Rows of the cache that the first token reads from: up to itself.
    pub end: u32,
    pub window: u32,
    pub ratio: u32,
    /// Words of a list, or 0 if all tokens use the same, and where the first starts.
    pub list: u32,
    pub lists: u32,
    pub width: u32,
    pub scale: f32,
    /// The first row of the queries or of the output.
    pub row: u32,
    /// Rows that each token reads more than the one before.
    pub step: u32,
}
impl Reach {
    pub fn params(self) -> [u32; 16] {
        [
            self.n, self.heads, self.most, self.unit, self.units, self.group, self.words, self.end, self.window, self.ratio, self.list,
            self.lists, self.width, self.scale.to_bits(), self.row, self.step,
        ]
    }
}

type I<'a> = Index<'a>;
type F<'a> = Float<'a>;

/// The words of a stored row.
pub(super) fn words(format: Format, width: usize) -> usize {
    format.bytes(width).div_ceil(4)
}

/// Code `j` of so many bits from word `at` on. It may go on in the next word.
fn code<'a>(m: &'a Module, binding: usize, at: I<'a>, j: I<'a>, bits: u32) -> I<'a> {
    super::blocks::kv_code(j, bits, |word| m.word(binding, at + word))
}
/// The level of a code of TurboQuant.
fn level<'a>(m: &'a Module, code: I<'a>, bits: u32) -> F<'a> {
    let mut all: Vec<F> = levels(bits).iter().map(|&l| m.f(l)).collect();
    for b in 0..bits {
        let low = ((code >> m.u(b)) & m.u(1)).eq(m.u(0));
        all = all.chunks_exact(2).map(|p| low.pick(p[0], p[1])).collect();
    }
    all[0]
}
/// Value `i` of the stored row at a word.
fn stored<'a>(m: &'a Module, format: Format, binding: usize, at: I<'a>, i: I<'a>) -> F<'a> {
    let u = |n| m.u(n);
    match format {
        Format::F32 => m.load(binding, at + i),
        Format::F16 => (m.word(binding, at + i / u(2)) >> ((i % u(2)) * u(16))).low_half(),
        Format::Uniform(bits) => {
            let at = at + i / u(32) * u(1 + bits);
            let top = m.f(((1u32 << (bits - 1)) - 1) as f32);
            (code(m, binding, at + u(1), i % u(32), bits).float() - top) * m.load(binding, at)
        }
        Format::Turbo(bits) => level(m, code(m, binding, at + u(1), i, bits), bits) * m.load(binding, at),
    }
}
/// Writes codes of so many bits from word `at` on.
fn pack<'a>(m: &'a Module, at: I<'a>, codes: &[I<'a>], bits: u32) {
    for w in 0..(codes.len() as u32 * bits).div_ceil(32) {
        let mut word = m.u(0);
        for (j, &c) in codes.iter().enumerate() {
            let bit = j as u32 * bits;
            if bit < (w + 1) * 32 && bit + bits > w * 32 {
                word = word | if bit >= w * 32 { c << m.u(bit - w * 32) } else { c >> m.u(w * 32 - bit) };
            }
        }
        m.store_word(0, at + m.u(w), word);
    }
}

fn largest<'a>(m: &'a Module, x: F<'a>) -> F<'a> {
    m.reduce([x], |[a], [b]| [b.gt(a).pick(b, a)])[0]
}

/// The matrix, the row and the first of the two columns of word `i` of matrices in panels, one after the other.
fn panel_place<'a>(m: &'a Module, i: I<'a>, rows: I<'a>, cols: I<'a>) -> (I<'a>, I<'a>, I<'a>) {
    let u = |n| m.u(n);
    let each = rows.round_up(16) * (cols / u(2));
    let (matrix, i) = (i / each, i % each);
    let (piece, line, pair) = (i / u(128), i % u(128) / u(8), i % u(8));
    let across = cols / u(16);
    (matrix, piece / across * u(16) + line, piece % across * u(16) + pair * u(2))
}

/// The rows that a token of attention reads: those of its keys, then all from one on up to itself.
struct Seen<'a> {
    /// Where its list starts, and the rows of that.
    list: Option<(I<'a>, I<'a>)>,
    rest: I<'a>,
    len: I<'a>,
}
impl<'a> Seen<'a> {
    fn of(m: &'a Module, token: I<'a>, listed: bool) -> Self {
        let end = m.param(8) + token * m.param(16);
        if !listed {
            let window = m.param(9);
            let rest = end.lt(window).index(m.u(0), end - window);
            return Self { list: None, rest, len: end - rest };
        }
        let list = m.param(12) + token * m.param(11);
        let (rows, rest) = (m.word(2, list) * m.param(10), m.word(2, list + m.u(1)));
        Self { list: Some((list + m.u(2), rows)), rest, len: rows + (end - rest) }
    }
    fn row(&self, m: &'a Module, j: I<'a>) -> I<'a> {
        let Some((list, rows)) = self.list else { return self.rest + j };
        let ratio = m.param(10);
        // A row behind the list reads an entry of it for nothing.
        let own = m.word(2, list + j / ratio) * ratio + j % ratio;
        j.lt(rows).index(own, self.rest + (j - rows))
    }
}

impl Shader {
    pub fn emit<'a>(self, m: &'a Module) {
        let (u, p, n) = (|n| m.u(n), |n| m.param(n), m.param(1));
        let real = |i| m.param(i).as_float();
        let (lane, group, zero) = (m.lane(), m.group(), m.f(0.));
        match self {
            // x, factors. [n, streams]
            Self::Read => portable::pointwise(m, n, |i| {
                m.store(i, portable::read_streams(m, p(2), n, i, |j| m.load(1, j), |s| m.load(2, s)));
            }),
            // x, weights, update. One invocation per update value. [n, streams, optional row width]
            Self::Write | Self::Strengthen => portable::pointwise(m, n, |i| {
                let row = (self == Self::Strengthen).then(|| i / p(3));
                portable::write_streams(
                    m, p(2), n, i, row, m.load(3, i),
                    |j| m.load(1, j), |s| m.load(2, s), |j, v| m.store(j, v),
                );
            }),
            // x. [n, a, b, width]
            Self::Swap => portable::pointwise(m, n, |i| {
                let (row, column) = (i / p(4), i % p(4));
                m.store(i, m.load(1, portable::swapped(m, row, column, p(2), p(3), p(4))));
            }),
            // x. [n, width, width of a source row, first value there, the same two of the output]
            Self::Columns => portable::pointwise(m, n, |i| {
                let (row, column) = (i / p(2), i % p(2));
                m.store(row * p(5) + p(6) + column, m.load(1, row * p(3) + p(4) + column));
            }),
            // a, b, c. [n, values of a row, those of a and of b, first row of the inputs, of the output]
            Self::Beside => portable::pointwise(m, n, |i| {
                let (row, column) = (p(5) + i / p(2), i % p(2));
                let (a, b) = (p(3), p(4));
                let (j, to) = (column - a, p(6) * p(2) + i);
                let c = p(2) - a - b;
                // Only one of the three is read.
                let choose = |x: I<'_>| m.store_word(0, to, x);
                m.when_less(column, a, || choose(m.word(1, row * a + column)));
                // In front of the second one `j` wraps around, which is as large.
                m.when_less(j, b, || choose(m.word(2, row * b + j)));
                m.when_less(j - b, c, || choose(m.word(3, row * c + (j - b))));
            }),
            // x, gains. [width, eps, rows of gains, values of a row, factor without gains]. The values after the width stay.
            Self::Norm { gain } => {
                let start = group * p(4);
                portable::norm::<_, 1>(
                    m, n, portable::LANES, real(2), |v| m.sum(v), |i| m.load(1, start + i),
                    |i| if gain { m.load(2, (group % p(3)) * n + i) } else { real(5) },
                    false, |_| zero, |i, v| m.store(start + i, v),
                );
                m.fold(n + lane, p(4), LANES, [], |i, []| {
                    m.store(start + i, m.load(1, start + i));
                    []
                });
            }
            // x, gates. [n, streams, width]
            Self::Mean => portable::pointwise(m, n, |i| {
                let start = i + (i / p(3)) * ((p(2) - u(1)) * p(3));
                let y = portable::gated_mean(m, p(2), p(3), start, |at| (m.load(1, at), m.load(2, at)));
                m.store(i, y);
            }),
            // x, factors. [n, streams, width, factors of a row]
            Self::Weigh => portable::pointwise(m, n, |i| {
                let (row, column) = (i / p(3), i % p(3));
                let start = row * p(2) * p(3) + column;
                let y = portable::read_streams(m, p(2), p(3), start, |j| m.load(1, j), |s| m.load(2, row * p(4) + s));
                m.store(i, y);
            }),
            // q, k, value. [width, streams]
            Self::Matched => portable::matched(
                m, n, p(2), |i| m.load(1, i), |i| m.load(2, i), |i| m.load(3, i),
                |i, v| m.store(i, v), Float::sqrt,
            ),
            // products, scales, base. [n, factors of a row, magnitude, floor]
            Self::Factors => portable::pointwise(m, n, |i| {
                let f = i % p(2);
                let y = math::sigmoid(m.load(1, i) * m.load(2, f / u(4)) + m.load(3, f));
                m.store(i, y * f.lt(u(4)).pick(m.f(1.), real(3)) + real(4));
            }),
            // raw[rows][24], base[24], scale[3]. [iters, sinkhorn_eps_bits]
            Self::SinkhornFactors => {
                let row_off = group * u(24);
                let iters = p(1);
                let sink_eps = real(2);
                m.when_less(lane, u(4), || {
                    let v = math::sigmoid(m.load(1, row_off + lane) * m.load(3, u(0)) + m.load(2, lane));
                    m.store(row_off + lane, v);
                });
                m.when_less(lane, u(8), || {
                    m.when_less(u(3), lane, || {
                        let v = m.f(2.) * math::sigmoid(m.load(1, row_off + lane) * m.load(3, u(1)) + m.load(2, lane));
                        m.store(row_off + lane, v);
                    });
                });
                m.when_less(lane, u(16), || {
                    let logit = m.load(1, row_off + u(8) + lane) * m.load(3, u(2)) + m.load(2, u(8) + lane);
                    m.share(lane, logit);
                });
                m.barrier();
                let r0 = (lane / u(4)) * u(4);
                let c0 = lane % u(4);
                let exp_val = m.guarded(lane, u(16), || {
                    let a = m.shared(r0);
                    let b = m.shared(r0 + u(1));
                    let c = m.shared(r0 + u(2));
                    let d = m.shared(r0 + u(3));
                    let m0 = a.gt(b).pick(a, b);
                    let m1 = c.gt(d).pick(c, d);
                    let rmax = m0.gt(m1).pick(m0, m1);
                    math::exp(m.shared(lane) - rmax)
                });
                m.barrier();
                m.when_less(lane, u(16), || m.share(lane, exp_val));
                m.barrier();
                m.fold(u(0), iters, 1, [zero], |_, acc| {
                    let row_val = m.guarded(lane, u(16), || {
                        let s = m.shared(r0) + m.shared(r0 + u(1)) + m.shared(r0 + u(2)) + m.shared(r0 + u(3)) + sink_eps;
                        m.shared(lane) / s
                    });
                    m.barrier();
                    m.when_less(lane, u(16), || m.share(lane, row_val));
                    m.barrier();
                    let col_val = m.guarded(lane, u(16), || {
                        let s = m.shared(c0) + m.shared(c0 + u(4)) + m.shared(c0 + u(8)) + m.shared(c0 + u(12)) + sink_eps;
                        m.shared(lane) / s
                    });
                    m.barrier();
                    m.when_less(lane, u(16), || m.share(lane, col_val));
                    m.barrier();
                    acc
                });
                m.when_less(lane, u(16), || {
                    m.store(row_off + u(8) + lane, m.shared(lane));
                });
            }
            // old_x[4][rows][width], factors[rows][24], y[rows][width]. [n = rows*width, width]
            Self::SinkhornApply => portable::pointwise(m, n, |i| {
                let row = i / p(2);
                let f = row * u(24);
                let x0 = m.load(1, i);
                let x1 = m.load(1, n + i);
                let x2 = m.load(1, n * u(2) + i);
                let x3 = m.load(1, n * u(3) + i);
                let yi = m.load(3, i);
                for s in 0..4u32 {
                    let hr = f + u(8 + s * 4);
                    let v = m.load(2, hr) * x0
                        + m.load(2, hr + u(1)) * x1
                        + m.load(2, hr + u(2)) * x2
                        + m.load(2, hr + u(3)) * x3
                        + m.load(2, f + u(4 + s)) * yi;
                    m.store(n * u(s) + i, v);
                }
            }),
            // x, cosines and sines. [width, vectors per row, unchanged prefix, rotated values]
            Self::Turn { near } => portable::turn(
                m, n, p(2), p(3), p(4), !near, |i| m.load(1, i), |i| m.load(2, i), |i, v| m.store(i, v),
            ),
            // matrices, x. [columns, rows of a matrix, heads, values of a vector, tokens]
            Self::Heads { kind, tokens } => match tokens {
                1 => heads_tiled::<1, 4>(m, kind),
                8 => heads_tiled::<8, 32>(m, kind),
                _ => {
                    let (row, vector) = (group % p(2), group / p(2));
                    let w = ((vector % p(3)) * p(2) + row) * n;
                    portable::product(m, n, |i| packed(m, kind, u(0), w + i), |i| m.load(2, vector * p(4) + i), |y| m.store(group, y));
                }
            },
            // blocks of 32 outputs, x. [inputs]
            Self::Transposed(kind) => {
                let first = group * n;
                let [y] = m.fold(u(0), n, 1, [zero], |j, [y]| {
                    [y + m.load(2, j) * packed(m, kind, u(0), (first + j) * u(LANES) + lane)]
                });
                m.store(group * u(LANES) + lane, y);
            }
            // x. [n, cap]
            Self::Capped => portable::pointwise(m, n, |i| {
                m.store(i, math::capped_square(m.load(1, i), real(2), Float::tanh));
            }),
            Self::Exl3(half_bits) => exl3(m, half_bits, p(3)),
            Self::ExpertExl3(bits) => {
                let slot = group / p(2) * u(4);
                m.when_less(m.word(3, slot) ^ p(4), u(1), || {
                    exl3(m, bits, p(3) + m.word(3, slot + u(1)));
                });
            }
            // x, factors. [n, width, scale, words before the factors, factors]
            Self::Hadamard(side) | Self::ExpertHadamard(side) => portable::pointwise(m, n, |i| {
                let transform = |base, input| {
                    let own = i % p(2);
                    let half = |i| packed_half(m, base, i);
                    let sign = |j| flip(m, signs(j), m.f(1.));
                    let [y] = m.fold(u(0), p(2), 1, [zero], |j, [y]| {
                        let x = m.load(1, input + j);
                        let x = match side {
                            Side::Before => x * half((input + j) % p(5)),
                            Side::SignsBefore => x * sign(j),
                            _ => x,
                        };
                        [y + flip(m, (own & j).parity(), x)]
                    });
                    let y = y * real(3);
                    m.store(i, match side {
                        Side::After => y * half(i % p(5)),
                        Side::SignsAfter => y * sign(own),
                        _ => y,
                    });
                };
                let start = i / p(2) * p(2);
                if matches!(self, Self::ExpertHadamard(_)) {
                    let slot = i / p(5);
                    m.when_less(m.word(3, slot * u(4)) ^ p(6), u(1), || {
                        let input = slot / p(7) * p(5) + start % p(5);
                        transform(p(4) + m.word(3, slot * u(4) + u(1)), input);
                    });
                } else {
                    transform(p(4), start);
                }
            }),
            // old rows and those of x, factors by tap. [n, channels, old rows, taps, tokens between them]
            Self::Convolve { silu } => portable::pointwise(m, n, |i| {
                let (row, channel) = (i / p(2), i % p(2));
                let first = p(3) + row - (p(4) - u(1)) * p(5);
                let y = portable::convolve(
                    m, p(4), p(5), silu, |delta| m.load(1, (first + delta) * p(2) + channel),
                    |j| m.load(2, j * p(2) + channel),
                );
                m.store(i, y);
            }),
            // Gives the first vectors of each row of the output their lengths. [width, vectors, queries, values of a row]
            Self::Units => {
                let (row, vector) = (group / p(2), group % p(2));
                let start = row * p(4) + vector * n;
                let unit = portable::inverse_length(m, lane, n, |i| m.load(0, start + i));
                let to = vector.lt(p(3)).pick(n.float().rsqrt(), m.f(1.));
                let scale = unit * to;
                m.fold(lane, n, LANES, [], |i, []| {
                    m.store(start + i, m.load(0, start + i) * scale);
                    []
                });
            }
            // decays then betas, the factors and offsets of the decays. [n, values of a row, heads]
            Self::Decays => portable::pointwise(m, n, |i| {
                let (x, j) = (m.load(1, i), i % p(2));
                // The betas have no factors. One of the last head is there to read.
                let h = j.min(p(3) - u(1));
                let y = x + m.load(2, p(3) + h);
                m.store(i, j.lt(p(3)).pick(math::decay(y, m.load(2, h)), math::sigmoid(x)));
            }),
            Self::Delta => delta(m),
            Self::Delta128 { wide: false } => delta128::<1, 4>(m),
            Self::Delta128 { wide: true } => delta128::<4, 16>(m),
            Self::Encode(format, codes) => encode(m, format, codes),
            // q, lists, cache. One warp (32 lanes) per (token, head) for coalesced K loads.
            Self::Scores { format, listed, spread: false } => {
                let (token, head) = (group / p(2), group % p(2));
                let seen = Seen::of(m, token, listed);
                let q_base = ((p(15) + token) * p(2) + head) * p(13);
                let (kv_head, out_base) = (head / p(6), group * p(3));
                m.fold(u(0), seen.len, 1, [], |j, []| {
                    let at = seen.row(m, j) * p(5) + kv_head;
                    let [dot] = m.fold(lane, p(13), LANES, [zero], |c, [y]| {
                        let row = (at + c / p(4)) * p(7);
                        [y + m.load(1, q_base + c) * stored(m, format, 3, row, c % p(4))]
                    });
                    let score = m.sum(dot) * real(14);
                    m.when_less(lane, u(1), || m.store(out_base + j, score));
                    []
                });
            }
            // q. [words, rows, width, heads, first row, scale]
            Self::Queries => {
                let i = group * u(LANES) + lane;
                m.when_less(i, n, || {
                    let (head, row, col) = panel_place(m, i, p(2), p(3));
                    let there = row.lt(p(2));
                    let at = ((p(5) + row.min(p(2) - u(1))) * p(4) + head) * p(3) + col;
                    let x = |c| there.pick(m.load(1, at + c) * real(6), zero);
                    m.store_word(0, i, x(u(0)).halves(x(u(1))));
                });
            }
            // cache. [words, rows of the cache, width, first of them, unit, units, words of a unit]
            Self::StoredPanels { format, columns } => {
                let i = group * u(LANES) + lane;
                m.when_less(i, n, || {
                    let (high, wide) = if columns { (p(3), p(2).round_up(16)) } else { (p(2), p(3)) };
                    let (head, row, col) = panel_place(m, i, high, wide);
                    let x = |k| {
                        let (r, c) = if columns { (col + k, row) } else { (row, col + k) };
                        let at = ((p(4) + r.min(p(2) - u(1))) * p(6) + head + c / p(5)) * p(7);
                        r.lt(p(2)).pick(stored(m, format, 3, at, c % p(5)), zero)
                    };
                    m.store_word(0, i, x(u(0)).halves(x(u(1))));
                });
            }
            // scores of nothing by head, lists, scores of all rows. Then [rows of the cache, the first of them]. The output is 0.
            Self::Attend { sink, listed } => {
                let start = group * p(17);
                let seen = Seen::of(m, group / p(2), listed);
                let sink = sink.then(|| m.load(1, group % p(2)));
                let at = |j| start + seen.row(m, j) - p(18);
                let [top] = m.fold(lane, seen.len, LANES, [sink.unwrap_or(m.f(f32::MIN))], |j, [top]| {
                    let x = m.load(3, at(j));
                    [x.gt(top).pick(x, top)]
                });
                let top = largest(m, top);
                let [all] = m.fold(lane, seen.len, LANES, [zero], |j, [all]| [all + math::exp(m.load(3, at(j)) - top)]);
                let all = m.sum(all) + sink.map_or(zero, |s| math::exp(s - top));
                m.fold(lane, seen.len, LANES, [], |j, []| {
                    let at = at(j);
                    m.store(at, math::exp(m.load(3, at) - top) / all);
                    []
                });
            }
            Self::Zero => portable::pointwise(m, n, |i| m.store(i, zero)),
            // shares. [words, tokens, rows of the cache, heads]
            Self::SharePanels => {
                let i = group * u(LANES) + lane;
                m.when_less(i, n, || {
                    let (head, row, col) = panel_place(m, i, p(2), p(3));
                    let at = (row.min(p(2) - u(1)) * p(4) + head) * p(3) + col;
                    let x = |c| row.lt(p(2)).pick(m.load(1, at + c), zero);
                    m.store_word(0, i, x(u(0)).halves(x(u(1))));
                });
            }
            Self::Scores { format, listed, spread: true } => {
                // Every lane has a key of its own, so that the keys of a vector spread over many groups.
                let parts = (p(3) + u(LANES - 1)) / u(LANES);
                let (vector, j) = (group / parts, group % parts * u(LANES) + lane);
                let (token, head) = (vector / p(2), vector % p(2));
                let seen = Seen::of(m, token, listed);
                m.when_less(j, seen.len, || {
                    let q_base = ((p(15) + token) * p(2) + head) * p(13);
                    let at = seen.row(m, j) * p(5) + head / p(6);
                    let [dot] = m.fold(u(0), p(13) / p(4), 1, [zero], |piece, sum| {
                        let (q, row) = (q_base + piece * p(4), (at + piece) * p(7));
                        let term = |c: I<'a>| m.load(1, q + c) * stored(m, format, 3, row, c);
                        // Four values at a time wait for memory once.
                        let whole = p(4) / u(4) * u(4);
                        let sum = m.fold(u(0), whole, 4, sum, |c, [y]| [(0..4).fold(y, |y, i| y + term(c + u(i)))]);
                        m.fold(whole, p(4), 1, sum, |c, [y]| [y + term(c)])
                    });
                    m.store(vector * p(3) + j, dot * real(14));
                });
            }
            // scores of nothing by head, lists. In place.
            Self::Softmax { sink, listed } => {
                let start = group * p(3);
                let seen = Seen::of(m, group / p(2), listed);
                let sink = sink.then(|| m.load(1, group % p(2)));
                let first = sink.unwrap_or(m.f(f32::MIN));
                let [top] = m.fold(lane, seen.len, LANES, [first], |j, [top]| {
                    let x = m.load(0, start + j);
                    [x.gt(top).pick(x, top)]
                });
                let top = largest(m, top);
                let [all] = m.fold(lane, seen.len, LANES, [zero], |j, [all]| {
                    let y = math::exp(m.load(0, start + j) - top);
                    m.store(start + j, y);
                    [all + y]
                });
                let all = m.sum(all) + sink.map_or(zero, |s| math::exp(s - top));
                m.fold(lane, seen.len, LANES, [], |j, []| {
                    m.store(start + j, m.load(0, start + j) / all);
                    []
                });
            }
            // shares, lists, cache.
            Self::Sum { format, listed } => portable::pointwise(m, n, |i| {
                let (vector, c) = (i / p(13), i % p(13));
                let (token, head) = (vector / p(2), vector % p(2));
                let seen = Seen::of(m, token, listed);
                let piece = head / p(6) + c / p(4);
                let term = |j: I<'a>| {
                    let row = (seen.row(m, j) * p(5) + piece) * p(7);
                    m.load(1, vector * p(3) + j) * stored(m, format, 3, row, c % p(4))
                };
                let whole = seen.len / u(8) * u(8);
                let y = m.fold(u(0), whole, 8, [zero], |j, [y]| [(0..8).fold(y, |y, i| y + term(j + u(i)))]);
                let [y] = m.fold(whole, seen.len, 1, y, |j, [y]| [y + term(j)]);
                m.store(p(15) * p(2) * p(13) + i, y);
            }),
            // rows, gates, bias. [n, width, rows of a group, first row]
            Self::Pool { gated } => portable::pointwise(m, n, |i| {
                let (first, column) = (p(4) + i / p(2) * p(3), i % p(2));
                let at = |r| (first + r) * p(2) + column;
                let y = portable::pool(
                    m, p(3), gated, |r| m.load(1, at(r)),
                    |r| m.load(2, at(r)) + m.load(3, r * p(2) + column),
                );
                m.store(i, y);
            }),
            // q, weights, keys. [n, keys of a row, heads, width, first row]
            Self::Rank { weighed } => portable::pointwise(m, n, |i| {
                let (row, key) = (p(5) + i / p(2), i % p(2));
                let y = portable::rank(
                    m, p(3), p(4), false, |i| m.load(1, row * p(3) * p(4) + i),
                    |i| m.load(3, key * p(4) + i),
                    |h| if weighed { m.load(2, row * p(3) + h) } else { m.f(1.) },
                );
                m.store(i, y);
            }),
            Self::Best => best(m),
            // x, rows with their weights. [n, width, first of the rows]
            // The plan holds the block, word offset, normalized weight and ID of each choice.
            Self::Picks { gating, biased } => {
                use crate::experts::routed::Gating;
                let softmax = gating == Gating::Softmax;
                let (used, base) = (p(2), group * p(2) * u(4));
                let score = |i| m.load(1, group * n + i);
                // Bias changes ranking only. Softmax must normalize across all
                // experts before applying it, even for experts outside top-k.
                let norm = (softmax && biased).then(|| {
                    fn max<'a>(a: F<'a>, b: F<'a>) -> F<'a> { a.gt(b).pick(a, b) }
                    let local = m.fold(lane, n, LANES, [m.f(f32::NEG_INFINITY)], |i, [a]| [max(a, score(i))]);
                    let [peak] = m.reduce(local, |[a], [b]| [max(a, b)]);
                    let local = m.fold(lane, n, LANES, [zero], |i, [sum]| [sum + math::exp(score(i) - peak)]);
                    let [sum] = m.reduce(local, |[a], [b]| [a + b]);
                    (peak, sum)
                });
                let probability = |i| match (gating, norm) {
                    (Gating::Softmax, Some((peak, sum))) => math::exp(score(i) - peak) / sum,
                    (Gating::SqrtSoftplus, _) => {
                        let x = score(i);
                        let sp = x.gt(m.f(20.)).pick(x, (m.f(1.) + math::exp(x)).ln());
                        sp.sqrt()
                    }
                    _ => math::sigmoid(score(i)),
                };
                let initial = [m.f(f32::INFINITY), m.f(-1.), zero, zero];
                let state = m.fold(u(0), used, 1, initial, |rank, [previous, last, peak, total]| {
                    let none = [m.f(f32::NEG_INFINITY), n.float()];
                    let part = m.fold(lane, n, LANES, none, |i, acc| {
                        let key = if biased { probability(i) + m.load(2, i * u(3) + u(2)) } else { score(i) };
                        let eligible = previous.gt(key) | (key.eq(previous) & i.float().gt(last));
                        super::selection::best(m, acc, [eligible.pick(key, none[0]), eligible.pick(i.float(), none[1])])
                    });
                    let [key, id] = m.reduce(part, |a, b| super::selection::best(m, a, b));
                    let i = id.uint().min(n - u(1));
                    let peak = rank.eq(u(0)).pick(key, peak);
                    let weight = if softmax && !biased { math::exp(key - peak) } else { probability(i) };
                    m.when_less(lane, u(1), || {
                        let at = base + rank * u(4);
                        m.store_word(0, at, m.word(2, i * u(3)));
                        m.store_word(0, at + u(1), m.word(2, i * u(3) + u(1)));
                        m.store(at + u(2), weight);
                        m.store(at + u(3), i.float());
                    });
                    [key, id, peak, total + weight]
                });
                m.when_less(lane, u(1), || {
                    m.fold(u(0), used, 1, [], |i, []| {
                        let at = base + i * u(4) + u(2);
                        m.store(at, real(3) * m.load(0, at) / state[3]);
                        []
                    });
                });
            }
            // Only the block holding this choice writes its output row.
            Self::Routed { kind, down, wide } => {
                let slot = group / p(2);
                m.when_less(m.word(3, slot * u(4)) ^ p(4), u(1), || {
                    let base = m.word(3, slot * u(4) + u(1)) + p(3);
                    let w = group % p(2) * n;
                    let x = if down { slot } else { slot / p(5) } * n;
                    if wide {
                        dot_row(m, kind, base, w, x, n, group);
                    } else {
                        portable::product(m, n, |i| packed(m, kind, base, w + i), |i| m.load(2, x + i), |y| m.store(group, y));
                    }
                });
            }
            // Mix uses four-word slots with values in slot order. Shares
            // uses (row, weight) pairs with values in source order.
            Self::Mix | Self::Shares => portable::pointwise(m, n, |i| {
                let mix = self == Self::Mix;
                let stride = u(if mix { 4 } else { 2 });
                let column = i % p(2);
                let sum = super::selection::gather(
                    m, i / p(2), p(3), zero, |s| m.word(2, s * stride),
                    |s| m.load(2, s * stride + u(if mix { 2 } else { 1 })),
                    |s, id| m.load(1, (if mix { s } else { id }) * p(2) + column),
                );
                m.store(i, sum);
            }),
            Self::Gather => portable::pointwise(m, n, |i| {
                m.store(i, m.load(1, m.word(2, (p(3) + i / p(2)) * u(2)) * p(2) + i % p(2)));
            }),
            // matrix, x. [columns, rows, words before the matrix, batch, epilogue arg]
            Self::Product(kind, epilogue) => {
                let (w, x) = (group % p(2) * n, group / p(2) * n);
                portable::product(m, n, |i| packed(m, kind, p(3), w + i), |i| m.load(2, x + i), |y| {
                    apply_epilogue(m, epilogue, group, y);
                });
            }
            // x, rows with their weights. [n, width, first of the rows]. A row is there once.
            Self::Scatter => portable::pointwise(m, n, |i| {
                let at = (p(3) + i / p(2)) * u(2);
                let to = m.word(2, at) * p(2) + i % p(2);
                m.store(to, m.load(0, to) + m.load(2, at + u(1)) * m.load(1, i));
            }),
            // x and what multiplies it, bias, base. [n, width, values, how, scale, whether there is a bias, a base]
            Self::Bend(how) => portable::pointwise(m, n, |i| {
                let (row, column) = (i / p(2), i % p(2));
                let inside = column.lt(p(3));
                let at = row * p(3) * u(if how == 3 { 2 } else { 1 }) + column;
                let x = m.load(1, at) + p(6).eq(u(0)).pick(zero, m.load(2, column.min(p(3) - u(1))));
                let y = math::bend(x, how, || m.load(1, at + p(3)), real(5));
                let base = p(7).eq(u(0)).pick(zero, m.load(3, i));
                m.store(i, inside.pick(y, zero) + base);
            }),
        }
    }
}

fn packed_half<'a>(m: &'a Module, base: I<'a>, i: I<'a>) -> F<'a> {
    (m.word(2, base + i / m.u(2)) >> ((i % m.u(2)) * m.u(16))).low_half()
}

/// Tiled head projection: 4 output rows × up to `T` tokens per workgroup, decoding 8 weights at once
/// and reusing each weight read across all `T` tokens. Params: `[cols, height, heads, apart, rows]`.
fn heads_tiled<const T: usize, const N: usize>(m: &Module, kind: u32) {
    debug_assert_eq!(N, 4 * T);
    let (u, group, lane, zero) = (|n| m.u(n), m.group(), m.lane(), m.f(0.));
    let (cols, height, heads, apart, rows) = (m.param(1), m.param(2), m.param(3), m.param(4), m.param(5));
    let each = height / u(4);
    let (tile, first) = (group / each, (group % each) * u(4));
    let (row0, head) = ((tile / heads) * u(T as u32), tile % heads);
    let w_head = (head * height + first) * cols;
    let last_row = rows - u(1);
    let acc = m.fold(lane * u(8), cols, LANES * 8, [zero; N], |i, mut acc| {
        let w: [[F; 8]; 4] = std::array::from_fn(|r| packed8(m, kind, u(0), w_head + u(r as u32) * cols + i));
        for t in 0..T {
            let tok = if T == 1 { row0 } else { (row0 + u(t as u32)).min(last_row) };
            let x_at = (tok * heads + head) * apart + i;
            let x: [F; 8] = std::array::from_fn(|k| m.load(2, x_at + u(k as u32)));
            for r in 0..4 {
                let d = ((x[0] * w[r][0] + x[1] * w[r][1]) + (x[2] * w[r][2] + x[3] * w[r][3]))
                    + ((x[4] * w[r][4] + x[5] * w[r][5]) + (x[6] * w[r][6] + x[7] * w[r][7]));
                acc[t * 4 + r] = acc[t * 4 + r] + d;
            }
        }
        acc
    });
    for t in 0..T {
        let tok = row0 + u(t as u32);
        m.when_less(tok, rows, || {
            let out_base = (tok * heads + head) * height + first;
            for r in 0..4 {
                let s = m.sum(acc[t * 4 + r]);
                m.when_less(lane, u(1), || m.store(out_base + u(r as u32), s));
            }
        });
    }
}
/// `x`, or `-x` if `odd` is one.
fn flip<'a>(m: &'a Module, odd: I<'a>, x: F<'a>) -> F<'a> {
    (x.bits() ^ (odd << m.u(31))).as_float()
}
/// One where `cpu::kv` changes the sign.
fn signs(i: I<'_>) -> I<'_> {
    super::blocks::sign_bits(i).parity()
}

/// One output of an EXL3 matrix, without the transforms: matrix, x. [columns, rows, words before the matrix]
fn exl3<'a>(m: &'a Module, half_bits: u32, base: I<'a>) {
    let (u, n, rows) = (|n| m.u(n), m.param(1), m.param(2));
    let (row, x) = (m.group() % rows, m.group() / rows * n);
    let words = 4 * half_bits;
    let weight = |i: I<'a>| {
        // The place in the trellis of output `c` and input `r` of a tile, as `quant::exl3` lays them out.
        let (c, r) = (row % u(16), i % u(16));
        let t = ((c % u(8)) * u(4) + (r >> u(1)) % u(4)) * u(8) + ((r & u(1)) | ((r >> u(3)) << u(1)) | ((c >> u(3)) << u(2)));
        let end = if half_bits.is_multiple_of(2) {
            (t + u(1)) * u(half_bits / 2)
        } else {
            (t + u(1)) / u(2) * u(half_bits) + (u(1) - t % u(2)) * u(half_bits / 2)
        };
        let word = (end - u(1)) / u(32);
        let shift = (word + u(1)) * u(32) - end;
        let tile = base + ((row / u(16)) * (n / u(16)) + i / u(16)) * u(words);
        let before = m.word(1, tile + (word + u(words - 1)) % u(words));
        let state = (m.word(1, tile + word) >> shift) | ((before << (u(31) - shift)) << u(1));
        let y = (state & u(0xFFFF)) * u(0x83DC_D12D);
        let sum = (0..4).fold(u(1024), |s, b| s + ((y >> u(8 * b)) & u(255)));
        sum.float() * m.f(0.006_767_273) - m.f(10.382_812_5)
    };
    portable::product(m, n, weight, |i| m.load(2, x + i), |y| m.store(m.group(), y));
}

/// The tokens of a pass on one column of values of one head: state, which it changes, what tokens bring, decays and betas.
/// [heads, keys, values, steps, key heads, tokens, values of a token, first token of the decays, first of the output]
///
/// A workgroup goes through all steps of its column. Its lanes share the keys.
fn delta(m: &Module) {
    let (u, p, zero) = (|n| m.u(n), |n| m.param(n), m.f(0.));
    let (heads, keys, values, steps, key_heads) = (p(1), p(2), p(3), p(4), p(5));
    let (head, column, lane) = (m.group() / values, m.group() % values, m.lane());
    let key_head = head % key_heads;
    let decays = heads * (steps + u(1));
    let state = |key| (head * keys + key) * values + column;
    m.fold(u(0), p(6), 1, [], |token, []| {
        let (row, own) = (token * p(7), (p(8) + token) * decays);
        let q = row + key_head * keys;
        m.fold(u(0), steps, 1, [], |step, []| {
            let k = row + (key_heads + key_head * steps + step) * keys;
            let v = row + ((key_heads + key_heads * steps) * keys) + (head * steps + step) * values + column;
            let keep = step.eq(u(0)).pick(m.load(3, own + head), m.f(1.));
            let [seen] = m.fold(lane, keys, LANES, [zero], |i, [seen]| {
                [seen + m.load(1, state(i)) * keep * m.load(2, k + i)]
            });
            let change = m.load(3, own + heads + head * steps + step) * (m.load(2, v) - m.sum(seen));
            let [y] = m.fold(lane, keys, LANES, [zero], |i, [y]| {
                let new = m.load(1, state(i)) * keep + m.load(2, k + i) * change;
                m.store_at(1, state(i), new);
                [y + new * m.load(2, q + i)]
            });
            // Later steps write over what the earlier ones of a token read.
            let y = m.sum(y);
            m.when_less(lane, u(1), || m.store(((p(9) + token) * heads + head) * values + column, y));
            []
        });
        []
    });
}

/// Rows on their way into a cache: x. [n, width, words of a row, first row, first value of x]. `n` counts the lanes: words, groups
/// of 32 values or rows, whatever stands alone in the format.
fn encode<'a>(m: &'a Module, format: Format, codes: u32) {
    let (u, p, zero) = (|n| m.u(n), |n| m.param(n), m.f(0.));
    let (width, words) = (p(2), p(3));
    portable::pointwise(m, p(1), |i| {
        match format {
            Format::F32 => m.store(p(4) * words + i, m.load(1, p(5) + i)),
            Format::F16 => {
                let (row, word) = (i / words, i % words);
                let at = p(5) + row * width + word * u(2);
                let high = (word * u(2) + u(1)).lt(width).pick(m.load(1, at + u(1)), zero);
                m.store_word(0, p(4) * words + i, m.load(1, at).halves(high));
            }
            Format::Uniform(bits) => {
                let at = p(5) + i * u(32);
                let top = m.f(((1u32 << (bits - 1)) - 1) as f32);
                let all: Vec<F> = (0..32).map(|j| m.load(1, at + u(j))).collect();
                let size = all.iter().fold(zero, |s, x| x.abs().gt(s).pick(x.abs(), s));
                let step = size / top;
                let by = step.gt(zero).pick(m.f(1.) / step, zero);
                let all: Vec<I> = all.iter().map(|&x| {
                    // Away from zero in the middle, as on the CPU.
                    let x = x * by;
                    let near = (x.abs() + m.f(0.5)).floor();
                    (zero.gt(x).pick(-near, near) + top).uint()
                }).collect();
                let to = p(4) * words + i * u(1 + bits);
                m.store(to, step);
                pack(m, to + u(1), &all, bits);
            }
            Format::Turbo(bits) => {
                let (from, to) = (p(5) + i * width, (p(4) + i) * words);
                let l = levels(bits);
                let [square] = m.fold(u(0), width, 1, [zero], |j, [s]| {
                    let x = m.load(1, from + j);
                    [s + x * x]
                });
                let by = square.gt(zero).pick((width.float() / square).sqrt(), zero);
                let code = |x: F<'a>| {
                    let x = x * by;
                    l.windows(2).fold(u(0), |c, w| c + x.gt(m.f((w[0] + w[1]) / 2.)).index(u(1), u(0)))
                };
                let [own] = m.fold(u(0), width, 1, [zero], |j, [s]| {
                    let x = m.load(1, from + j);
                    [s + x * level(m, code(x), bits)]
                });
                m.store(to, own.gt(zero).pick(square / own, zero));
                m.fold(u(0), width, codes, [], |j, []| {
                    let all: Vec<I> = (0..codes).map(|c| code(m.load(1, from + j + u(c)))).collect();
                    pack(m, to + u(1) + j * u(bits) / u(32), &all, bits);
                    []
                });
            }
        }
    });
}

/// A list for each token (`Seen`): scores. [keys of a row, the most keys, rows of a key, rows up to the first token, what of the
/// last row does not count]
///
/// The highest keys, the first ones of equal ones, in the order of the text. The lowest score that counts is found bit by bit.
fn best<'a>(m: &'a Module) {
    let (u, p, zero, one) = (|n| m.u(n), |n| m.param(n), m.f(0.), m.f(1.));
    let (group, lane, top) = (m.group(), m.lane(), p(2));
    let start = group * p(1);
    let to = group * (top + u(2));
    let count = (p(4) + group - p(5)) / p(3);
    let score = |i: I<'a>| Search::ordered(m, m.load(1, start + i));
    let least = |x: I<'a>| {
        let [some] = m.fold(lane, count, LANES, [zero], |i, [s]| [s + score(i).lt(x).pick(zero, one)]);
        m.sum(some).uint()
    };
    let [cut] = m.fold_words(u(0), u(32), 1, [u(0)], |b, [cut]| {
        let with = cut | (u(1 << 31) >> b);
        [least(with).lt(top).index(cut, with)]
    });
    let above = m.fold(lane, count, LANES, [zero], |i, [s]| [s + cut.lt(score(i)).pick(one, zero)]);
    let ties = top.float() - m.sum(above[0]);
    m.fold(u(0), count, LANES, [zero, zero], |from, [done, same]| {
        let i = from + lane;
        let inside = i.lt(count);
        let own = score(i);
        let tie = (inside & own.eq(cut)).pick(one, zero);
        let (before, ties_here) = m.prefix(tie);
        let first = ties.gt(same + before);
        let takes = (inside & cut.lt(own)).pick(one, first.pick(tie, zero));
        let (before, taken) = m.prefix(takes);
        m.when_less(u(0), takes.uint(), || m.store_word(0, to + u(2) + (done + before).uint(), i));
        [done + taken, same + ties_here]
    });
    m.when_less(lane, u(1), || {
        let all = top.lt(count);
        m.store_word(0, to, all.index(top, u(0)));
        m.store_word(0, to + u(1), all.index(count * p(3), u(0)));
    });
}

impl Shader {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Read => "Read",
            Self::Write => "Write",
            Self::Swap => "Swap",
            Self::Columns => "Columns",
            Self::Beside => "Beside",
            Self::Norm { .. } => "Norm",
            Self::Mean => "Mean",
            Self::Weigh => "Weigh",
            Self::Strengthen => "Strengthen",
            Self::Matched => "Matched",
            Self::Factors => "Factors",
            Self::SinkhornFactors => "Sinkhorn factors",
            Self::SinkhornApply => "Sinkhorn apply",
            Self::Turn { .. } => "Turn",
            Self::Heads { .. } => "Heads",
            Self::Transposed(..) => "Transposed",
            Self::Capped => "Capped",
            Self::Exl3(..) => "Exl3",
            Self::Hadamard(..) | Self::ExpertHadamard(..) => "Hadamard",
            Self::ExpertExl3(..) => "Expert EXL3",
            Self::Convolve { .. } => "Convolve",
            Self::Units => "Units",
            Self::Decays => "Decays",
            Self::Delta | Self::Delta128 { .. } => "Delta",
            Self::Encode(..) => "Encode",
            Self::Scores { .. } => "Scores",
            Self::Softmax { .. } | Self::Attend { .. } => "Softmax",
            Self::Zero => "Zero",
            Self::Queries | Self::StoredPanels { .. } | Self::SharePanels => "Input panels",
            Self::Sum { .. } => "Sum",
            Self::Pool { .. } => "Pool",
            Self::Rank { .. } => "Rank",
            Self::Best => "Best",
            Self::Bend(..) => "Bend",
            Self::Picks { .. } => "Route",
            Self::Routed { .. } => "Routed product",
            Self::Mix => "Mix",
            Self::Shares => "Shares",
            Self::Gather => "Gather",
            Self::Product(..) => "Product",
            Self::Scatter => "Scatter",
        }
    }
}


/// Each lane owns four keys of `C` value columns, 1 or 4. Keep these across steps
/// and tokens, saving the final state once at the pass boundary.
fn delta128<'a, const C: usize, const N: usize>(m: &'a Module) {
    let (u, p, zero) = (|n| m.u(n), |n| m.param(n), m.f(0.));
    let (heads, values, steps, key_heads) = (p(1), p(3), p(4), p(5));
    let across = values / u(C as u32);
    let (head, left, lane) = (m.group() / across, m.group() % across * u(C as u32), m.lane());
    let key_head = head % key_heads;
    let decays = heads * (steps + u(1));
    let keys = u(128);
    // Of four columns, a lane gets the sum of the one with the number of its low two bits.
    let own = if C == 1 { u(0) } else { lane % u(4) };
    let (odd, high) = ((lane % u(2)).eq(u(1)), (lane / u(2) % u(2)).eq(u(1)));
    let swap = |x: Float<'a>, apart| m.shuffle_xor_u32(x.bits(), apart).as_float();
    // Lanes trade halves, so that each value goes through few shuffles.
    let dot = |s: &[Float<'a>; N], x: &[Float<'a>; 4]| {
        let part = |c: usize| (0..4).fold(zero, |sum, i| sum + s[i * C + c] * x[i]);
        if C == 1 {
            return m.sum(part(0));
        }
        let d: [_; 4] = std::array::from_fn(part);
        let two: [_; 2] = std::array::from_fn(|i| high.pick(d[2 + i], d[i]) + swap(high.pick(d[i], d[2 + i]), 2));
        let one = odd.pick(two[1], two[0]) + swap(odd.pick(two[0], two[1]), 1);
        [4, 8, 16].into_iter().fold(one, |sum, apart| sum + swap(sum, apart))
    };
    // The way back: the value of each column for all lanes.
    let spread = |v: Float<'a>| -> [_; C] {
        if C == 1 {
            return std::array::from_fn(|_| v);
        }
        let other = swap(v, 1);
        let two = [odd.pick(other, v), odd.pick(v, other)];
        let far = two.map(|v| swap(v, 2));
        std::array::from_fn(|c| if c < 2 { high.pick(far[c], two[c]) } else { high.pick(two[c - 2], far[c - 2]) })
    };
    let at = |i: usize| lane + u(i as u32 * LANES);
    let state = |i: usize| (head * keys + at(i / C)) * values + left + u((i % C) as u32);
    let start = std::array::from_fn::<_, N, _>(|i| m.load(1, state(i)));
    let last = m.fold(u(0), p(6), 1, start, |token, prev| {
        let (row, first) = (token * p(7), (p(8) + token) * decays);
        let keep = m.load(3, first + head);
        let prev = prev.map(|v| v * keep);
        let updated = m.fold(u(0), steps, 1, prev, |step, prev| {
            let k = row + (key_heads + key_head * steps + step) * keys;
            let v = row + ((key_heads + key_heads * steps) * keys) + (head * steps + step) * values + left + own;
            let weights: [_; 4] = std::array::from_fn(|i| m.load(2, k + at(i)));
            let change = spread(m.load(3, first + heads + head * steps + step) * (m.load(2, v) - dot(&prev, &weights)));
            std::array::from_fn(|i| prev[i] + weights[i / C] * change[i % C])
        });
        let q = row + key_head * keys;
        let y = dot(&updated, &std::array::from_fn(|i| m.load(2, q + at(i))));
        m.when_less(lane, u(C as u32), || m.store(((p(9) + token) * heads + head) * values + left + own, y));
        updated
    });
    for (i, v) in last.into_iter().enumerate() {
        m.store_at(1, state(i), v);
    }
}
