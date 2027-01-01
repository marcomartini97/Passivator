//! Lane programs compiled twice. Oxide runs the control flow directly on CUDA.
//! Vulkan runs it once on symbolic values to construct a compute pipeline.
//! Callers supply the loads and stores so device pointers never enter the interface.
use super::math::{self, Real};
use core::ops::{Add, Div, Mul, Sub};

pub(crate) trait Device: Copy {
    type I: Copy + Add<Output = Self::I> + Sub<Output = Self::I> + Mul<Output = Self::I> + Div<Output = Self::I>;
    type F: Real;
    fn index(self, n: usize) -> Self::I;
    fn float(self, i: Self::I) -> Self::F;
    fn number(self, x: f32) -> Self::F;
    fn lane(self) -> Self::I;
    fn group(self) -> Self::I;
    fn sum(self, x: Self::F) -> Self::F;
    /// Each register of this lane and its column. The last stripe may have
    /// inactive lanes. Only loads may repeat a column in those lanes.
    fn stripes(self, width: Self::I, chunks: usize, load: bool, f: impl FnMut(usize, Self::I));
    fn when_less(self, i: Self::I, n: Self::I, f: impl FnOnce());
    /// Read only when the index is in range, otherwise return zero.
    fn read_or_zero(self, i: Self::I, end: Self::I, read: impl FnOnce() -> Self::F) -> Self::F;
    #[inline(always)]
    fn fold<const N: usize>(
        self, first: Self::I, end: Self::I, step: usize, init: [Self::F; N],
        f: impl FnMut(Self::I, [Self::F; N]) -> [Self::F; N],
    ) -> [Self::F; N] {
        self.fold_by(first, end, self.index(step), init, f)
    }
    fn fold_by<const N: usize>(
        self, first: Self::I, end: Self::I, step: Self::I, init: [Self::F; N],
        f: impl FnMut(Self::I, [Self::F; N]) -> [Self::F; N],
    ) -> [Self::F; N];
}

/// The logical workgroup of the single-row kernels, independent of hardware subgroup size.
pub(crate) const LANES: usize = 32;

/// One lane per value, with a possible partial final group.
#[inline(always)]
pub(crate) fn pointwise<D: Device>(d: D, n: D::I, f: impl FnOnce(D::I)) {
    let i = d.group() * d.index(LANES) + d.lane();
    d.when_less(i, n, || f(i));
}

#[inline(always)]
pub(crate) fn rotate<D: Device>(
    d: D, n: D::I, split: bool, position: D::F, x: impl Fn(D::I) -> D::F,
    frequency: impl Fn(D::I) -> D::F, store: impl Fn(D::I, D::F),
) {
    rotate_pairs(d, d.group() * n, n, split, x, |i| (frequency(i) * position).cos_sin(), store);
}

/// Precomputed rotary pairs with an optional unchanged prefix and suffix.
#[inline(always)]
pub(crate) fn turn<D: Device>(
    d: D, width: D::I, each: D::I, prefix: D::I, dims: D::I, split: bool,
    x: impl Fn(D::I) -> D::F, angle: impl Fn(D::I) -> D::F, store: impl Fn(D::I, D::F),
) {
    let start = d.group() * width;
    let base = d.group() / each * dims;
    let copy = |i, _: [D::F; 0]| {
        store(start + i, x(start + i));
        []
    };
    d.fold(d.lane(), prefix, LANES, [], copy);
    d.fold(prefix + dims + d.lane(), width, LANES, [], copy);
    rotate_pairs(d, start + prefix, dims, split, x, |i| {
        let at = base + d.index(2) * i;
        (angle(at), angle(at + d.index(1)))
    }, store);
}

#[inline(always)]
fn rotate_pairs<D: Device>(
    d: D, start: D::I, n: D::I, split: bool, x: impl Fn(D::I) -> D::F,
    rotation: impl Fn(D::I) -> (D::F, D::F), store: impl Fn(D::I, D::F),
) {
    let half = n / d.index(2);
    d.fold(d.lane(), half, LANES, [], |i, []| {
        let at = start + if split { i } else { d.index(2) * i };
        let other = at + if split { half } else { d.index(1) };
        let (left, right) = math::rotate(rotation(i), x(at), x(other));
        store(at, left);
        store(other, right);
        []
    });
}

/// Each lane accumulates a strided share before the workgroup reduction.
#[inline(always)]
pub(crate) fn dot<D: Device>(d: D, n: D::I, a: impl Fn(D::I) -> D::F, b: impl Fn(D::I) -> D::F) -> D::F {
    let [partial] = d.fold(d.lane(), n, LANES, [d.number(0.)], |i, [sum]| [sum + a(i) * b(i)]);
    d.sum(partial)
}

/// One workgroup per output. The caller chooses a matrix row and input vector.
#[inline(always)]
pub(crate) fn product<D: Device>(
    d: D, n: D::I, weight: impl Fn(D::I) -> D::F, x: impl Fn(D::I) -> D::F, store: impl FnOnce(D::F),
) {
    let value = dot(d, n, weight, x);
    d.when_less(d.lane(), d.index(1), || store(value));
}

/// One query head, up to 256 channels. The layout is head-major for plain arrays
/// or token-major for cached keys and values shared by a group of query heads.
#[inline(always)]
pub(crate) fn attention<D: Device>(
    d: D, width: D::I, tokens: D::I, cache: Option<(D::I, D::I)>, chunks: usize,
    q: impl Fn(D::I) -> D::F, k: impl Fn(D::I) -> D::F, v: impl Fn(D::I) -> D::F,
    store: impl Fn(D::I, D::F),
) {
    let head = d.group();
    let base = head * width;
    let scale = d.float(width).rsqrt();
    // Running peak and total, followed by up to eight channels of weighted values.
    let mut init = [d.number(0.); 10];
    init[0] = d.number(-f32::MAX);
    let (first, stride) = match cache {
        Some((heads, group)) => (head / group, heads),
        None => (head * tokens, d.index(1)),
    };
    let state = d.fold(d.index(0), tokens, 1, init, |t, mut acc| {
        let offset = (first + t * stride) * width;
        let dot = dot(d, width, |i| q(base + i), |i| k(offset + i));
        let (peak, total, old, new) = math::online(dot * scale, acc[0], acc[1]);
        acc[0] = peak;
        acc[1] = total;
        d.stripes(width, chunks, true, |j, i| {
            acc[2 + j] = acc[2 + j] * old + new * v(offset + i);
        });
        acc
    });
    d.stripes(width, chunks, false, |j, i| store(base + i, state[2 + j] / state[1]));
}

/// One lane per output column. Issue four independent pairs of loads together,
/// then accumulate in stream order, including any remaining streams.
#[inline(always)]
pub(crate) fn gated_mean<D: Device>(
    d: D, streams: D::I, width: D::I, start: D::I,
    load: impl Fn(D::I) -> (D::F, D::F),
) -> D::F {
    let four = d.index(4);
    let end = streams / four * four;
    let pair = |s| load(start + s * width);
    let add = |sum: D::F, (x, gate)| sum + math::sigmoid(gate) * x;
    let [total] = d.fold(d.index(0), end, 4, [d.number(0.)], |s, [sum]| {
        let a = pair(s);
        let b = pair(s + d.index(1));
        let c = pair(s + d.index(2));
        let last = pair(s + d.index(3));
        let sum = add(add(sum, a), b);
        [add(add(sum, c), last)]
    });
    let [total] = d.fold(end, streams, 1, [total], |s, [sum]| [add(sum, pair(s))]);
    total / d.float(streams)
}

/// A signed square root of the scaled query/key score gates the shared value row.
#[inline(always)]
pub(crate) fn matched<D: Device>(
    d: D, width: D::I, streams: D::I, q: impl Fn(D::I) -> D::F, k: impl Fn(D::I) -> D::F,
    value: impl Fn(D::I) -> D::F, store: impl Fn(D::I, D::F), sqrt: impl FnOnce(D::F) -> D::F,
) {
    let start = d.group() * width;
    let zero = d.number(0.);
    // Keep four query/key pairs in flight while preserving the lane's addition order.
    let stripe = d.index(4 * LANES);
    let end = width / stripe * stripe;
    let product = |i| q(start + i) * k(start + i);
    let [partial] = d.fold(d.lane(), end, 4 * LANES, [zero], |i, [sum]| {
        let a = product(i);
        let b = product(i + d.index(LANES));
        let c = product(i + d.index(2 * LANES));
        let last = product(i + d.index(3 * LANES));
        [sum + a + b + c + last]
    });
    let [partial] = d.fold(end + d.lane(), width, LANES, [partial], |i, [sum]| [sum + product(i)]);
    let score = d.sum(partial) * d.float(width).rsqrt();
    let size = zero.greater(score, -score, score);
    let floor = d.number(1e-6);
    let root = sqrt(size.greater(floor, size, floor));
    let gate = math::sigmoid(zero.greater(score, -root, root));
    let base = d.group() / streams * width;
    let write = |i| store(start + i, gate * value(base + i));
    d.fold(d.lane(), end, 4 * LANES, [], |i, []| {
        write(i);
        write(i + d.index(LANES));
        write(i + d.index(2 * LANES));
        write(i + d.index(3 * LANES));
        []
    });
    d.fold(end + d.lane(), width, LANES, [], |i, []| {
        write(i);
        []
    });
}

/// Sum one column of stream-major data, with one weight per stream.
#[inline(always)]
pub(crate) fn read_streams<D: Device>(
    d: D, streams: D::I, stride: D::I, column: D::I,
    x: impl Fn(D::I) -> D::F, weight: impl Fn(D::I) -> D::F,
) -> D::F {
    let [total] = d.fold(d.index(0), streams, 1, [d.number(0.)], |s, [sum]| {
        [sum + weight(s) * x(s * stride + column)]
    });
    total
}

/// Reuse the update across streams. Global weights hold gains followed by
/// retention factors. Row-specific strengths always retain the old value.
#[inline(always)]
pub(crate) fn write_streams<D: Device>(
    d: D, streams: D::I, stride: D::I, column: D::I, row: Option<D::I>, update: D::F,
    x: impl Fn(D::I) -> D::F, weight: impl Fn(D::I) -> D::F, store: impl Fn(D::I, D::F),
) {
    d.fold(d.index(0), streams, 1, [], |s, []| {
        let at = s * stride + column;
        let old = x(at);
        let (keep, gain) = match row {
            Some(r) => (old, weight(r * streams + s)),
            None => (weight(streams + s) * old, weight(s)),
        };
        store(at, keep + gain * update);
        []
    });
}

/// Convert a row-major stream index to its stream-major offset.
#[inline(always)]
pub(crate) fn swapped<D: Device>(_: D, vector: D::I, column: D::I, streams: D::I, rows: D::I, width: D::I) -> D::I {
    let row = vector / streams;
    ((vector - row * streams) * rows + row) * width + column
}

/// Causal convolution of one channel. The caller maps history and tap layouts.
#[inline(always)]
pub(crate) fn convolve<D: Device>(
    d: D, taps: D::I, apart: D::I, silu: bool,
    input: impl Fn(D::I) -> D::F, weight: impl Fn(D::I) -> D::F,
) -> D::F {
    let [y] = d.fold(d.index(0), taps, 1, [d.number(0.)], |j, [sum]| {
        [sum + weight(j) * input(j * apart)]
    });
    if silu { y / (d.number(1.) + math::exp(-y)) } else { y }
}

/// Pool one column, optionally using the online softmax of the gate plus bias.
#[inline(always)]
pub(crate) fn pool<D: Device>(
    d: D, rows: D::I, gated: bool, input: impl Fn(D::I) -> D::F, score: impl Fn(D::I) -> D::F,
) -> D::F {
    let zero = d.number(0.);
    if !gated {
        let [sum] = d.fold(d.index(0), rows, 1, [zero], |r, [sum]| [sum + input(r)]);
        return sum / d.float(rows);
    }
    let init = [d.number(f32::MIN), zero, zero];
    let [_, all, y] = d.fold(d.index(0), rows, 1, init, |r, [peak, all, y]| {
        let (peak, all, old, new) = math::online(score(r), peak, all);
        [peak, all, y * old + input(r) * new]
    });
    y / all
}

/// Layer normalization when a bias is present, RMS normalization otherwise.
/// The backend supplies its workgroup reduction and any fused output packing.
/// BATCH is the number of independent loads per lane in the reduction.
#[inline(always)]
pub(crate) fn norm<D: Device, const BATCH: usize>(
    d: D, width: D::I, lanes: usize, eps: D::F, sum: impl Fn(D::F) -> D::F,
    x: impl Fn(D::I) -> D::F, gain: impl Fn(D::I) -> D::F, layer: bool, bias: impl Fn(D::I) -> D::F,
    store: impl Fn(D::I, D::F),
) {
    let zero = d.number(0.);
    let reduce = |center: Option<D::F>, square: bool| {
        let term = |v: D::F| {
            if let Some(mean) = center {
                (v - mean) * (v - mean)
            } else if square {
                v * v
            } else {
                v
            }
        };
        let mut first = d.lane();
        let mut partial = [zero];
        if BATCH == 8 {
            let stride = d.index(lanes * 8);
            let end = width / stride * stride;
            partial = d.fold(first, end, lanes * 8, partial, |i, [s]| {
                let v0 = x(i);
                let v1 = x(i + d.index(lanes));
                let v2 = x(i + d.index(lanes * 2));
                let v3 = x(i + d.index(lanes * 3));
                let v4 = x(i + d.index(lanes * 4));
                let v5 = x(i + d.index(lanes * 5));
                let v6 = x(i + d.index(lanes * 6));
                let v7 = x(i + d.index(lanes * 7));
                [s + term(v0) + term(v1) + term(v2) + term(v3) + term(v4) + term(v5) + term(v6) + term(v7)]
            });
            first = first + end;
        } else if BATCH == 4 {
            let stride = d.index(lanes * 4);
            let end = width / stride * stride;
            partial = d.fold(first, end, lanes * 4, partial, |i, [s]| {
                let v0 = x(i);
                let v1 = x(i + d.index(lanes));
                let v2 = x(i + d.index(lanes * 2));
                let v3 = x(i + d.index(lanes * 3));
                [s + term(v0) + term(v1) + term(v2) + term(v3)]
            });
            first = first + end;
        } else if BATCH > 1 {
            let stride = d.index(lanes * BATCH);
            let end = width / stride * stride;
            partial = d.fold(first, end, lanes * BATCH, partial, |i, [s]| {
                let mut total = s;
                let mut j = 0;
                while j < BATCH {
                    total = total + term(x(i + d.index(lanes * j)));
                    j += 1;
                }
                [total]
            });
            first = first + end;
        }
        let [part] = d.fold(first, width, lanes, partial, |i, [s]| [s + term(x(i))]);
        sum(part)
    };
    let mean = if layer { reduce(None, false) / d.float(width) } else { zero };
    let scale = math::rms_scale(reduce(layer.then_some(mean), true), d.float(width), eps);
    let write = |i| {
        let y = if layer {
            math::layer_norm(x(i), mean, scale, gain(i), bias(i))
        } else {
            math::normalize(x(i), scale, gain(i))
        };
        store(i, y);
    };
    let mut first = d.lane();
    if BATCH > 1 {
        let stride = d.index(lanes * 4);
        let end = width / stride * stride;
        d.fold(first, end, lanes * 4, [], |i, []| {
            let (i0, i1, i2, i3) = (i, i + d.index(lanes), i + d.index(lanes * 2), i + d.index(lanes * 3));
            let (v0, v1, v2, v3) = (x(i0), x(i1), x(i2), x(i3));
            let (g0, g1, g2, g3) = (gain(i0), gain(i1), gain(i2), gain(i3));
            if layer {
                let (b0, b1, b2, b3) = (bias(i0), bias(i1), bias(i2), bias(i3));
                store(i0, math::layer_norm(v0, mean, scale, g0, b0));
                store(i1, math::layer_norm(v1, mean, scale, g1, b1));
                store(i2, math::layer_norm(v2, mean, scale, g2, b2));
                store(i3, math::layer_norm(v3, mean, scale, g3, b3));
            } else {
                store(i0, math::normalize(v0, scale, g0));
                store(i1, math::normalize(v1, scale, g1));
                store(i2, math::normalize(v2, scale, g2));
                store(i3, math::normalize(v3, scale, g3));
            }
            []
        });
        first = first + end;
    }
    d.fold(first, width, lanes, [], |i, []| { write(i); [] });
}

/// Query/key normalization. A block can contain several independent warps.
#[inline(always)]
pub(crate) fn inverse_length<D: Device>(d: D, lane: D::I, width: D::I, x: impl Fn(D::I) -> D::F) -> D::F {
    let [partial] = d.fold(lane, width, LANES, [d.number(0.)], |i, [sum]| {
        let v = x(i);
        [sum + v * v]
    });
    (d.sum(partial) + d.number(1e-24)).rsqrt()
}

/// Index score before masking and scaling. The caller chooses whether a
/// whole workgroup cooperates on one key or each lane scores its own key.
#[inline(always)]
pub(crate) fn rank<D: Device>(
    d: D, heads: D::I, width: D::I, together: bool, q: impl Fn(D::I) -> D::F,
    k: impl Fn(D::I) -> D::F, weight: impl Fn(D::I) -> D::F,
) -> D::F {
    let zero = d.number(0.);
    let [score] = d.fold(d.index(0), heads, 1, [zero], |h, [score]| {
        let query = |i| q(h * width + i);
        let value = if together {
            dot(d, width, query, &k)
        } else {
            d.fold(d.index(0), width, 1, [zero], |i, [sum]| [sum + query(i) * k(i)])[0]
        };
        [score + value.greater(zero, value, zero) * weight(h)]
    });
    score
}
