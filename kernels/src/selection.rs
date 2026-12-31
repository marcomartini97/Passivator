//! Candidate selection and mixture-of-experts routing. Each comparison operates
//! on a native boolean or a symbolic predicate. Only the reduction needs a
//! device-specific implementation.
use super::{math, portable::{self, Device, LANES}};
use core::ops::{BitAnd, BitOr};

pub(crate) trait Rank: Device {
    type Test: Copy + BitAnd<Output = Self::Test> + BitOr<Output = Self::Test>;
    fn eq(self, a: Self::I, b: Self::I) -> Self::Test;
    fn same(self, a: Self::F, b: Self::F) -> Self::Test;
    fn gt(self, a: Self::F, b: Self::F) -> Self::Test;
    fn pick(self, test: Self::Test, yes: Self::F, no: Self::F) -> Self::F;
    /// Return the best pair to lane zero or to every lane for another round.
    fn winner(self, pair: [Self::F; 2], broadcast: bool) -> [Self::F; 2];
}

/// Higher score first, then lower ID. All IDs fit exactly in a float.
#[inline(always)]
pub(crate) fn best<D: Rank>(d: D, [a, i]: [D::F; 2], [b, j]: [D::F; 2]) -> [D::F; 2] {
    let win = d.gt(b, a) | (d.same(a, b) & d.gt(i, j));
    [d.pick(win, b, a), d.pick(win, j, i)]
}

/// The first pass reduces stripes of scores. The final pass reads the resulting
/// pairs, adding no more noise, and writes just the winning token.
#[inline(always)]
pub(crate) fn select<D: Rank>(
    d: D, count: D::I, stripes: Option<D::I>, temperature: Option<D::F>,
    input: impl Fn(D::I) -> D::F, noise: impl Fn(D::I) -> D::F, store: impl Fn(D::I, D::F),
) {
    let (lane, group, lanes) = (d.lane(), d.group(), d.index(LANES));
    let stride = if let Some(n) = stripes { n * lanes } else { lanes };
    let floor = d.number(f32::NEG_INFINITY);
    let initial = [floor, d.number(f32::INFINITY)];
    let partial = d.fold_by(group * lanes + lane, count, stride, initial, |i, acc| {
        let pair = if stripes.is_none() {
            let at = i * d.index(2);
            [input(at), input(at + d.index(1))]
        } else {
            let mut s = input(i);
            if let Some(t) = temperature {
                s = s + t * noise(i);
            }
            [s, d.float(i)]
        };
        best(d, acc, pair)
    });
    let [score, id] = d.winner(partial, false);
    d.when_less(lane, d.index(1), || {
        if stripes.is_none() {
            store(d.index(0), d.pick(d.gt(score, floor), id, d.number(-1.)));
        } else {
            store(group * d.index(2), score);
            store(group * d.index(2) + d.index(1), id);
        }
    });
}

/// Each round begins strictly after the previous winner. The plan interleaves
/// expert IDs and their probabilities, normalized across the selected set.
#[inline(always)]
pub(crate) fn route<D: Rank>(
    d: D, count: D::I, used: D::I, score: impl Fn(D::I) -> D::F,
    plan: impl Fn(D::I) -> D::F, store: impl Fn(D::I, D::F),
) {
    let (lane, zero, one) = (d.lane(), d.index(0), d.index(1));
    let initial = [d.number(f32::INFINITY), d.number(-1.), d.number(0.), d.number(0.)];
    let state = d.fold(zero, used, 1, initial, |rank, [previous, last, peak, total]| {
        let none = [d.number(f32::NEG_INFINITY), d.float(count)];
        let part = d.fold(lane, count, LANES, none, |i, acc| {
            let (s, id) = (score(i), d.float(i));
            let eligible = d.gt(previous, s) | (d.same(s, previous) & d.gt(id, last));
            best(d, acc, [d.pick(eligible, s, none[0]), d.pick(eligible, id, none[1])])
        });
        let [score, id] = d.winner(part, true);
        let peak = d.pick(d.eq(rank, zero), score, peak);
        let weight = math::exp(score - peak);
        d.when_less(lane, one, || {
            // Even non-finite logits must never select an out-of-range slice.
            store(rank * d.index(2), d.pick(d.gt(d.float(count), id), id, d.number(0.)));
            store(rank * d.index(2) + one, weight);
        });
        [score, id, peak, total + weight]
    });
    d.when_less(lane, one, || {
        d.fold(zero, used, 1, [], |i, []| {
            let at = i * d.index(2) + one;
            store(at, plan(at) / state[3]);
            []
        });
    });
}

#[inline(always)]
pub(crate) fn combine<D: Device>(
    d: D, width: D::I, used: D::I, values: impl Fn(D::I) -> D::F,
    plan: impl Fn(D::I) -> D::F, store: impl Fn(D::I, D::F),
) {
    portable::pointwise(d, width, |i| {
        let [total] = d.fold(d.index(0), used, 1, [d.number(0.)], |slot, [sum]| {
            [sum + values(slot * width + i) * plan(slot * d.index(2) + d.index(1))]
        });
        store(i, total);
    });
}

/// Advance the token histogram and apply the bias and repetition penalties.
#[inline(always)]
pub(crate) fn adjust<D: Rank>(
    d: D, n: D::I, last: D::I, frequency: D::F, presence: D::F,
    state: impl Fn(D::I) -> D::F, count: impl Fn(D::I, D::F), add: impl Fn(D::I, D::F),
) {
    portable::pointwise(d, n, |i| {
        let zero = d.number(0.);
        let seen = state(n + i) + d.pick(d.eq(i, last), d.number(1.), zero);
        count(n + i, seen);
        add(i, state(i) - frequency * seen - d.pick(d.gt(seen, zero), presence, zero));
    });
}

/// Gather a weighted column from the selected rows. A missing expert has
/// ID u32::MAX and must never be used to address the values buffer.
#[inline(always)]
pub(crate) fn gather<D: Device>(
    d: D, row: D::I, used: D::I, base: D::F, source: impl Fn(D::I) -> D::I,
    weight: impl Fn(D::I) -> D::F, value: impl Fn(D::I, D::I) -> D::F,
) -> D::F {
    let first = row * used;
    let [total] = d.fold(first, first + used, 1, [base], |slot, [sum]| {
        let id = source(slot);
        let term = d.read_or_zero(id, d.index(u32::MAX as usize), || weight(slot) * value(slot, id));
        [sum + term]
    });
    total
}
