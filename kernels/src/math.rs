//! Arithmetic shared by native device code and the SPIR-V builder. A value is either a
//! register (Oxide) or the ID of an instruction (Vulkan). The caller schedules memory
//! accesses and reductions to suit the device.
use core::ops::{Add, Div, Mul, Neg, Sub};

pub(crate) trait Real:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> + Neg<Output = Self>
{
    fn number(self, value: f32) -> Self;
    fn exp2(self) -> Self;
    fn log2(self) -> Self;
    fn rsqrt(self) -> Self;
    fn cos_sin(self) -> (Self, Self);
    fn greater(self, other: Self, yes: Self, no: Self) -> Self;
}

#[inline(always)]
pub(crate) fn exp<F: Real>(x: F) -> F {
    (x * x.number(core::f32::consts::LOG2_E)).exp2()
}

#[inline(always)]
pub(crate) fn sigmoid<F: Real>(x: F) -> F {
    let one = x.number(1.);
    one / (one + exp(-x))
}

#[inline(always)]
pub(crate) fn activate<F: Real>(x: F, logistic: bool, share: F, scale: F) -> F {
    let v = share * x;
    let factor = scale * sigmoid(v);
    if logistic { factor } else { factor * v }
}

#[inline(always)]
pub(crate) fn gated<F: Real>(x: F, gate: F, base: Option<F>) -> F {
    let y = x * sigmoid(gate);
    if let Some(b) = base { y + b } else { y }
}

#[inline(always)]
pub(crate) fn swiglu<F: Real>(gate: F, up: F, cap: F) -> F {
    let zero = cap.number(0.);
    let gate = cap.greater(zero, gate.greater(cap, cap, gate), gate);
    let up = cap.greater(zero, up.greater(cap, cap, (-cap).greater(up, -cap, up)), up);
    gate / (gate.number(1.) + exp(-gate)) * up
}

#[inline(always)]
pub(crate) fn rotate<F: Real>((c, s): (F, F), u: F, v: F) -> (F, F) {
    (c * u - s * v, s * u + c * v)
}

#[inline(always)]
pub(crate) fn rms_scale<F: Real>(squares: F, width: F, epsilon: F) -> F {
    (squares / width + epsilon).rsqrt()
}

#[inline(always)]
pub(crate) fn normalize<F: Real>(x: F, scale: F, gain: F) -> F {
    x * (scale * gain)
}

#[inline(always)]
pub(crate) fn layer_norm<F: Real>(x: F, mean: F, scale: F, gain: F, bias: F) -> F {
    (x - mean) * scale * gain + bias
}

/// Rescale the accumulated sum to the new peak before adding this token.
/// The same two multipliers update every channel of the weighted value.
#[inline(always)]
pub(crate) fn online<F: Real>(score: F, peak: F, total: F) -> (F, F, F, F) {
    let next = score.greater(peak, score, peak);
    let old = exp(peak - next);
    let new = exp(score - next);
    (next, total * old + new, old, new)
}

/// Deterministic 32-bit variate for one token. All products wrap at 32 bits.
#[inline(always)]
pub(crate) fn noise_bits<U>(seed: U, i: U, word: impl Fn(u32) -> U) -> U
where U: Copy + Mul<Output = U> + core::ops::BitXor<Output = U> + core::ops::Shr<usize, Output = U> {
    let mut v = i * word(0x9e3779b1) ^ seed * word(0x7f4a7c15);
    v = (v ^ (v >> 16)) * word(0x85ebca77);
    v = (v ^ (v >> 13)) * word(0xc2b2ae3d);
    v ^ (v >> 16)
}

/// High noise is what lets an unlikely token win, and there are hundreds of thousands of those. It comes from the low `bits`,
/// where floats are precise. The fast logarithms of GPUs are not, close to one: with them tokens that should come up
/// twice in a thousand draws did so nine times.
#[inline(always)]
pub(crate) fn gumbel<F: Real>(bits: F) -> F {
    let (one, ln2) = (bits.number(1.), bits.number(core::f32::consts::LN_2));
    // A little less than 2^-32, so that the highest bits stay below one.
    let u = (bits + bits.number(0.5)) * bits.number(f32::from_bits(0x2f7f_ffff));
    // -ln(1 - u), for low `u` as a series.
    let term = |n: f32, rest: F| one / bits.number(n) + u * rest;
    let near = u * (one + u * term(2., term(3., term(4., term(5., one / bits.number(6.))))));
    let wait = u.greater(bits.number(0.0625), -(one - u).log2() * ln2, near);
    -wait.log2() * ln2
}

/// Abramowitz and Stegun 7.1.26, maximum absolute error about 1.5e-7.
#[inline(always)]
fn erf<F: Real>(x: F) -> F {
    let (zero, one) = (x.number(0.), x.number(1.));
    let z = zero.greater(x, -x, x);
    let t = one / (one + x.number(0.327_591_1) * z);
    let p = x.number(1.061_405_4) * t - x.number(1.453_152);
    let p = (p * t + x.number(1.421_413_7)) * t - x.number(0.284_496_74);
    let p = (p * t + x.number(0.254_829_6)) * t;
    let y = one - p * exp(-z * z);
    zero.greater(x, -y, y)
}

/// Image projection activation. Only the gated variant reads the second half.
#[inline(always)]
pub(crate) fn bend<F: Real>(x: F, how: u32, up: impl FnOnce() -> F, scale: F) -> F {
    let one = x.number(1.);
    match how {
        1 => {
            let z = x.number(0.797_884_6) * (x + x.number(0.044_715) * x * x * x);
            x / (one + exp(x.number(-2.) * z))
        }
        2 => x * x.number(0.5) * (one + erf(x * x.number(core::f32::consts::FRAC_1_SQRT_2))),
        3 => x * sigmoid(x) * up() * scale,
        _ => x,
    }
}

/// Exponential decay using a softplus whose exponential cannot overflow.
#[inline(always)]
pub(crate) fn decay<F: Real>(pace: F, rate: F) -> F {
    let zero = pace.number(0.);
    let magnitude = zero.greater(pace, -pace, pace);
    let soft = pace.greater(zero, pace, zero)
        + (pace.number(1.) + exp(-magnitude)).log2() * pace.number(core::f32::consts::LN_2);
    exp(-rate * soft)
}

/// Squared ReLU with a smooth cap. Only nonnegative values reach tanh.
#[inline(always)]
pub(crate) fn capped_square<F: Real>(x: F, cap: F, tanh: impl FnOnce(F) -> F) -> F {
    let zero = x.number(0.);
    let value = cap * tanh(x.greater(zero, x, zero) / cap);
    value * value
}
