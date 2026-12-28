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
    let half = n / d.index(2);
    let start = d.group() * n;
    d.fold(d.lane(), half, LANES, [], |i, []| {
        let at = start + if split { i } else { d.index(2) * i };
        let other = at + if split { half } else { d.index(1) };
        let rotation = (frequency(i) * position).cos_sin();
        let (left, right) = math::rotate(rotation, x(at), x(other));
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
