//! Scalar GGUF weight access. Both backends index bytes from the start of the
//! tensor. Word packing and the actual memory loads belong to the device.
use super::math::Real;
use core::ops::{Add, BitAnd, BitOr, Div, Mul, Rem};

pub(crate) trait Bits: Copy + Add<Output = Self> + Mul<Output = Self> + Div<Output = Self>
    + Rem<Output = Self> + BitAnd<Output = Self> + BitOr<Output = Self>
{
    type F: Real;
    fn constant(self, n: usize) -> Self;
    fn right(self, shift: Self) -> Self;
    fn left(self, shift: Self) -> Self;
    fn unsigned(self) -> Self::F;
    fn signed_byte(self) -> Self::F;
    fn less(self, end: Self, yes: Self, no: Self) -> Self;
}

/// The low six bits encode the first four scales and minima. The high two
/// extend the last four nibbles. Both byte indices stay inside the 12-byte table.
#[inline(always)]
pub(crate) fn coefficient<I: Bits>(byte: impl Fn(I) -> I, group: I, minimum: usize) -> I::F {
    let c = |n| group.constant(n);
    let at = group & c(3);
    let b = byte(at + c(4 * minimum));
    let nibble = byte(at + c(8)).right(c(4 * minimum)) & c(15);
    group.less(c(4), b & c(63), nibble | b.right(c(6)).left(c(4))).unsigned()
}

/// Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0. The nibble streams are sixteen columns apart.
#[inline(always)]
pub(crate) fn small<I: Bits>(kind: u32, i: I, byte: impl Fn(I) -> I, half: impl Fn(I) -> I::F) -> I::F {
    let c = |n| i.constant(n);
    let (b, j) = (i / c(32), i % c(32));
    if kind == 8 {
        let p = b * c(34);
        return half(p) * byte(p + c(2) + j).signed_byte();
    }
    let five = kind >= 6;
    let header = if kind % 2 == 0 { 2 } else { 4 };
    let codes = header + if five { 4 } else { 0 };
    let p = b * c(codes + 16);
    let mut q = byte(p + c(codes) + j % c(16)).right(j / c(16) * c(4)) & c(15);
    if five {
        let high = byte(p + c(header) + j / c(8)).right(j % c(8)) & c(1);
        q = q | high.left(c(4));
    }
    let d = half(p);
    let bias = if kind % 2 == 1 { half(p + c(2)) } else { d * d.number(if five { -16. } else { -8. }) };
    d * q.unsigned() + bias
}

/// Q2_K through Q6_K. Each 256-value block has separate planes for its codes and scales.
#[inline(always)]
pub(crate) fn k_quant<I: Bits>(kind: u32, i: I, byte: impl Fn(I) -> I, half: impl Fn(I) -> I::F) -> I::F {
    let c = |n| i.constant(n);
    let (b, j) = (i / c(256), i % c(256));
    let lane = j % c(32);
    let plane = j / c(32);
    let group = j / c(16);
    let shift = plane % c(4) * c(2);
    if kind == 10 || kind == 11 {
        let at = j / c(128) * c(32) + lane;
        if kind == 10 {
            let p = b * c(84);
            let s = byte(p + group);
            let q = byte(p + c(16) + at).right(shift) & c(3);
            return half(p + c(80)) * (s & c(15)).unsigned() * q.unsigned()
                - half(p + c(82)) * s.right(c(4)).unsigned();
        }
        let p = b * c(110);
        let low = byte(p + c(96) + group % c(8)).right(group / c(8) * c(4)) & c(15);
        let high = byte(p + c(104) + group % c(4)).right(group / c(4) * c(2)) & c(3);
        let q = byte(p + c(32) + at).right(shift) & c(3);
        let plus = byte(p + lane).right(plane) & c(1);
        let d = half(p + c(108));
        return d * ((low | high.left(c(4))).unsigned() - d.number(32.))
            * ((q | plus.left(c(2))).unsigned() - d.number(4.));
    }
    if kind == 14 {
        let p = b * c(210);
        let at = j / c(128) * c(64) + plane % c(2) * c(32) + lane;
        let low = byte(p + at).right(plane % c(4) / c(2) * c(4)) & c(15);
        let high = byte(p + c(128) + j / c(128) * c(32) + lane).right(shift) & c(3);
        let scale = byte(p + c(192) + group).signed_byte();
        let d = half(p + c(208));
        return d * scale * ((low | high.left(c(4))).unsigned() - d.number(32.));
    }
    let extra = if kind == 13 { 32 } else { 0 };
    let p = b * c(144 + extra);
    let at = p + c(16 + extra) + plane / c(2) * c(32) + lane;
    let mut q = byte(at).right(plane % c(2) * c(4)) & c(15);
    if kind == 13 {
        let high = byte(p + c(16) + lane).right(plane) & c(1);
        q = q | high.left(c(4));
    }
    let table = |k| byte(p + c(4) + k);
    let scale = half(p) * coefficient(table, plane, 0);
    let offset = half(p + c(2)) * coefficient(table, plane, 1);
    scale * q.unsigned() - offset
}
