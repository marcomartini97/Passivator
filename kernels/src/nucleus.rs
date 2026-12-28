//! Top-p selection on the GPU. The four header words are the maximum, target
//! mass, cut key and number of ties to take. Four planes of partial results
//! follow. Each threshold pass determines two more bits of the cut key.
use super::{math::{self, Real}, portable::{Device, LANES}, selection::Rank};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Phase { Peak, Threshold, Ties, Mask }

impl Phase {
    #[inline(always)]
    pub(crate) fn at(shift: u32) -> Self {
        match shift {
            32 => Self::Peak,
            33 => Self::Ties,
            34 => Self::Mask,
            _ => Self::Threshold,
        }
    }
}

pub(crate) struct Pass<D: Device> {
    pub phase: Phase,
    pub reduce: bool,
    pub count: D::I,
    pub groups: D::I,
    pub shift: D::I,
    pub temperature: D::F,
    pub p: D::F,
}

pub(crate) trait Search: Rank {
    fn lt(self, a: Self::I, b: Self::I) -> Self::Test;
    fn choose(self, test: Self::Test, yes: Self::I, no: Self::I) -> Self::I;
    /// Monotone key with a single representation for both zeros.
    fn ordered(self, score: Self::F) -> Self::I;
    fn digit(self, cut: Self::I, value: Self::I, shift: Self::I) -> Self::I;
    fn bits(self, value: Self::F) -> Self::I;
    fn from_bits(self, value: Self::I) -> Self::F;
    fn peak(self, value: Self::F) -> Self::F;
    /// Count preceding this lane and total count in the group.
    fn prefix(self, value: Self::F) -> (Self::F, Self::F);
    /// A spare lane must not touch an address that another lane may overwrite.
    fn read_or_zero(self, i: Self::I, end: Self::I, read: impl FnOnce() -> Self::F) -> Self::F;
}

#[inline(always)]
fn four<T>(f: impl Fn(usize) -> T) -> [T; 4] {
    [f(0), f(1), f(2), f(3)]
}

#[inline(always)]
pub(crate) fn run<D: Search>(
    d: D, pass: Pass<D>, score: impl Fn(D::I) -> D::F, write_score: impl Fn(D::I, D::F),
    work: impl Fn(D::I) -> D::F, write: impl Fn(D::I, D::F),
) {
    let Pass { phase, reduce, count, groups, shift, temperature, p } = pass;
    let (lane, group) = (d.lane(), d.group());
    let (zero, one, lanes) = (d.index(0), d.index(1), d.index(LANES));
    let (z, unit, floor) = (d.number(0.), d.number(1.), d.number(f32::NEG_INFINITY));
    let span = ((count + groups * lanes - one) / (groups * lanes)) * lanes;
    let (start, stop) = (group * span, (group + one) * span);
    let end = d.choose(d.lt(count, stop), count, stop);
    let partial = |j| d.index(4) + groups * d.index(j);
    let plane = |j| partial(j) + group;
    if phase == Phase::Peak {
        let (first, last) = if reduce { (lane, groups) } else { (start + lane, end) };
        let [v] = d.fold(first, last, LANES, [floor], |i, [peak]| {
            let value = if reduce { work(partial(0) + i) } else { score(i) };
            [value.greater(peak, value, peak)]
        });
        let peak = d.peak(v);
        d.when_less(lane, one, || {
            if reduce {
                write(zero, peak);
                write(one, z);
                write(d.index(2), z);
            } else {
                write(plane(0), peak);
            }
        });
        return;
    }
    let cut = || d.bits(work(d.index(2)));
    if phase == Phase::Mask {
        let cut = cut();
        let take = work(d.index(3));
        d.fold(start, end, LANES, [work(plane(3))], |base, [before]| {
            let i = base + lane;
            let value = d.read_or_zero(i, end, || score(i));
            let key = d.ordered(value);
            let tie = d.eq(key, cut) & d.lt(i, end);
            let (prefix, total) = d.prefix(d.pick(tie, unit, z));
            let earlier = before + prefix;
            let remove = d.lt(key, cut) | (tie & (d.gt(earlier, take) | d.same(earlier, take)));
            d.when_less(i, end, || write_score(i, d.pick(remove, floor, value)));
            [before + total]
        });
        return;
    }
    let ties = phase == Phase::Ties;
    if !reduce {
        let (cut, peak) = (cut(), work(zero));
        let masses = d.fold(start + lane, end, LANES, [z; 4], |i, acc| {
            let value = score(i);
            let key = d.ordered(value);
            let mass = d.pick(d.same(value, peak), unit, math::exp((value - peak) / temperature));
            if ties {
                let equal = d.eq(key, cut);
                [acc[0] + d.pick(d.lt(cut, key), mass, z), acc[1] + d.pick(equal, mass, z),
                 acc[2] + d.pick(equal, unit, z), z]
            } else {
                four(|j| {
                    let threshold = d.digit(cut, d.index(j), shift);
                    acc[j] + d.pick(d.lt(key, threshold), z, mass)
                })
            }
        });
        four(|j| {
            let total = d.sum(masses[j]);
            d.when_less(lane, one, || write(plane(j), total));
        });
        return;
    }

    let sums = d.fold(lane, groups, LANES, [z; 4], |i, acc| four(|j| acc[j] + work(partial(j) + i)));
    let masses = four(|j| d.sum(sums[j]));
    d.when_less(lane, one, || {
        let target = d.pick(d.eq(shift, d.index(30)), masses[0] * p, work(one));
        if ties {
            let weight = masses[1] / masses[2];
            let take = (target - masses[0]) / weight;
            write(d.index(3), take.greater(unit, take, unit));
        } else {
            let digit = |j: usize, fallback| {
                let v = masses[j];
                d.choose(d.gt(v, target) | d.same(v, target), d.index(j), fallback)
            };
            let next = d.digit(cut(), digit(3, digit(2, digit(1, zero))), shift);
            write(one, target);
            write(d.index(2), d.from_bits(next));
        }
    });
    if ties {
        // Count ties in preceding groups. The mask pass then counts ties in
        // earlier stripes and in preceding lanes of the current stripe.
        d.fold(zero, groups, LANES, [z], |base, [before]| {
            let i = base + lane;
            let count = d.read_or_zero(i, groups, || work(partial(2) + i));
            let (prefix, total) = d.prefix(count);
            d.when_less(i, groups, || write(partial(3) + i, before + prefix));
            [before + total]
        });
    }
}
