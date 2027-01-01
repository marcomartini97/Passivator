//! Scalar GGUF weight access. Both backends index bytes from the start of the
//! tensor. Word packing and the actual memory loads belong to the device.
use super::math::Real;
use core::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Rem};

pub(crate) trait Bits: Copy + Add<Output = Self> + Mul<Output = Self> + Div<Output = Self>
    + Rem<Output = Self> + BitAnd<Output = Self> + BitOr<Output = Self> + BitXor<Output = Self>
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

/// The tables of `src/quant/grids.rs` that the types below need. Each device keeps them where it reads them best.
#[derive(Clone, Copy)]
pub(crate) enum Grid {
    TwoS,
    ThreeS,
    OneM,
    /// The levels of IQ4_XS, as bytes.
    FourXs,
}
/// How a device reads a matrix in blocks with a grid, by the byte.
pub(crate) trait Load<I: Bits>: Copy {
    fn byte(self, at: I) -> I;
    /// Two bytes from an even one on.
    fn short(self, at: I) -> I;
    /// Four bytes, for types whose blocks are whole words.
    fn word(self, at: I) -> I;
    /// Sixteen bits as a half float.
    fn half(self, bits: I) -> I::F;
    fn entry(self, grid: Grid, i: I) -> I;
}
/// Whether `grid` reads a type.
pub(crate) const fn in_grid(kind: u32) -> bool {
    matches!(kind, 19 | 21..=23 | 29)
}

/// IQ3_S (21), IQ2_S (22), IQ4_XS (23) and IQ1_M (29); `src/quant/iq.rs` has the layouts. Of the eight weights from the `j`th
/// of a block on, a multiple of eight, those of each half in `halves`, the first or second four, as a word of signed bytes.
/// Before them their scale, and after them what is added to each byte before it.
#[inline(always)]
pub(crate) fn grid<I: Bits, const N: usize>(kind: u32, block: I, j: I, halves: [I; N], load: impl Load<I>) -> (I::F, [I; N], Option<I::F>) {
    let c = |n| j.constant(n);
    let (group, at) = (j / c(32), j / c(8));
    // Negates the bytes with a one among the four bits. None of them is zero.
    let signed = |sizes: I, four: I| {
        let ones = (four & c(15)) * c(0x0020_4081) & c(0x0101_0101);
        (sizes ^ ones * c(255)) + ones
    };
    // Four codes of two bits as bytes.
    let twos = |x: I| (x | x.left(c(6)) | x.left(c(12)) | x.left(c(18))) & c(0x0303_0303);
    let odd = |s: I| (s * c(2) + c(1)).unsigned();
    match kind {
        21 => {
            let codes = load.short(block + c(2) + at * c(2));
            let high = load.byte(block + c(66) + group).right(at % c(4) * c(2));
            let signs = load.byte(block + c(74) + at);
            let scale = load.byte(block + c(106) + group / c(2)).right(group % c(2) * c(4)) & c(15);
            let words = halves.map(|h| {
                let entry = codes.right(h * c(8)) & c(255) | (high.right(h) & c(1)).left(c(8));
                let x = load.entry(Grid::ThreeS, entry);
                let x = (x | x.left(c(10))) & c(0x003f_003f);
                let x = (x | x.left(c(5))) & c(0x0707_0707);
                signed(x * c(2) + c(0x0101_0101), signs.right(h * c(4)))
            });
            (load.half(load.short(block)) * odd(scale), words, None)
        }
        22 => {
            let high = load.byte(block + c(66) + group).right(at % c(4) * c(2)) & c(3);
            let entry = load.entry(Grid::TwoS, load.byte(block + c(2) + at) | high.left(c(8)));
            let signs = load.byte(block + c(34) + at);
            let scale = load.byte(block + c(74) + group).right(j / c(16) % c(2) * c(4)) & c(15);
            let words = halves.map(|h| {
                // 8, 25 or 43.
                let x = twos(entry.right(h * c(8)) & c(255));
                signed(x * c(17) + c(0x0808_0808) + (x.right(c(1)) & c(0x0101_0101)), signs.right(h * c(4)))
            });
            let d = load.half(load.short(block));
            (d * d.number(0.125) * odd(scale), words, None)
        }
        23 => {
            let head = load.word(block);
            let low = load.word(block + c(4)).right(group * c(4)) & c(15);
            let scale = low | (head.right(group * c(2) + c(16)) & c(3)).left(c(4));
            let (codes, nibble) = (block + c(8) + group * c(16) + j % c(16), j / c(16) % c(2) * c(4));
            let words = halves.map(|h| {
                let four = load.word(codes + h * c(4)).right(nibble);
                let level = |n: usize| load.entry(Grid::FourXs, four.right(c(8 * n)) & c(15)).left(c(8 * n));
                level(0) | level(1) | level(2) | level(3)
            });
            let d = load.half(head & c(0xffff));
            (d * (scale.unsigned() - d.number(32.)), words, None)
        }
        19 => {
            let bits = load.short(block + c(34) + group * c(2));
            let high = bits.right((at % c(4)) * c(3)) & c(7);
            let entry = load.entry(Grid::OneM, load.byte(block + c(2) + at) | high.left(c(8)));
            let words = halves.map(|h| twos(entry.right(h * c(8)) & c(255)) * c(8));
            let d = load.half(load.short(block));
            let scale = bits.right(c(12)) & c(7);
            let shift = d.number(-7.) - (bits.right(c(15)) & c(1)).unsigned() * d.number(2.);
            (d * d.number(0.125) * odd(scale), words, Some(shift))
        }
        _ => {
            let (a, b) = (load.word(block + c(48)), load.word(block + c(52)));
            // The scale of the block is in the top bits of four shorts.
            let unit = a.right(c(12)) & c(15) | a.right(c(24)) & c(0xf0) | b.right(c(4)) & c(0xf00) | b.right(c(16)) & c(0xf000);
            let scales = j.less(c(128), a, b).right(j / c(64) % c(2) * c(16));
            let scale = scales.right(j % c(64) / c(16) * c(3)) & c(7);
            let high = load.byte(block + c(32) + at / c(2)).right(at % c(2) * c(4));
            let entry = load.entry(Grid::OneM, load.byte(block + at) | (high & c(7)).left(c(8)));
            // In eighths.
            let words = halves.map(|h| twos(entry.right(h * c(8)) & c(255)) * c(8));
            let d = load.half(unit);
            let shift = d.number(-7.) - (high.right(c(3)) & c(1)).unsigned() * d.number(2.);
            (d * d.number(0.125) * odd(scale), words, Some(shift))
        }
    }
}
/// Weight `i` of a matrix of such a type, whose blocks have so many `bytes`.
#[inline(always)]
pub(crate) fn grid_weight<I: Bits>(kind: u32, bytes: usize, i: I, load: impl Load<I>) -> I::F {
    let c = |n| i.constant(n);
    let j = i % c(256);
    let (scale, [word], shift) = grid(kind, i / c(256) * c(bytes), j / c(8) * c(8), [j / c(4) % c(2)], load);
    let code = (word.right(j % c(4) * c(8)) & c(255)).signed_byte();
    scale * match shift { Some(s) => code + s, None => code }
}

/// Block sizes of IQ2_XXS, IQ2_XS and IQ3_XXS.
pub(crate) const fn iq_bytes(kind: u32) -> usize {
    match kind { 16 => 66, 17 => 74, _ => 98 }
}

/// Eight weights share a scale and seven explicit signs. The eighth sign
/// gives even parity. IQ3 stores two four-value grid indices in one short.
#[inline(always)]
pub(crate) fn iq_group<I: Bits>(
    kind: u32, block: I, group: I, byte: impl Fn(I) -> I, short: impl Fn(I) -> I,
    half: impl Fn(I) -> I::F, parity: impl Fn(I) -> I,
) -> (I, I::F, I) {
    let c = |n| block.constant(n);
    let stripe = group / c(4);
    let data = block + c(2);
    let (codes, seven, scale) = if kind == 17 {
        let both = short(data + group * c(2));
        let shift = group / c(2) % c(2) * c(4);
        (both & c(511), both.right(c(9)), byte(block + c(66) + stripe).right(shift) & c(15))
    } else {
        let (codes, at) = if kind == 16 {
            let at = data + stripe * c(8);
            (byte(at + group % c(4)), at + c(4))
        } else {
            (short(data + group * c(2)), block + c(66) + stripe * c(4))
        };
        let bits = short(at) | short(at + c(2)).left(c(16));
        (codes, bits.right(group % c(4) * c(7)) & c(127), bits.right(c(28)))
    };
    let signs = seven | parity(seven).left(c(7));
    let d = half(block);
    let d = d * d.number(if kind == 18 { 0.25 } else { 0.125 });
    (codes, d * (scale * c(2) + c(1)).unsigned(), signs)
}

/// MXFP4 E2M1 nibbles, with magnitudes in half units.
#[inline(always)]
pub(crate) fn mxfp4<I: Bits>(packed: I, shift: I, scale: I::F) -> I::F {
    let c = |n| packed.constant(n);
    let code = packed.right(shift) & c(15);
    let size = c(0xc8643210).right((code & c(7)) * c(4)) & c(15);
    let value = scale * size.unsigned();
    (code & c(8)).unsigned().greater(value.number(0.), -value, value)
}

/// KV codes are contiguous, low bits first. Read the word containing the
/// last bit, which can be the first word again, never beyond the row.
/// Splitting the left shift in two avoids a shift by 32 on aligned codes.
#[inline(always)]
pub(crate) fn kv_code<I: Bits>(index: I, bits: u32, word: impl Fn(I) -> I) -> I {
    let c = |n| index.constant(n);
    let at = index * c(bits as usize);
    let shift = at & c(31);
    let low = word(at / c(32)).right(shift);
    let mask = c((1 << bits) - 1);
    if bits.is_power_of_two() {
        return low & mask;
    }
    let high = word((at + c(bits as usize - 1)) / c(32));
    (low | high.left(shift ^ c(31)).left(c(1))) & mask
}

/// The 32-bit pattern whose parity determines the TurboQuant basis sign.
#[inline(always)]
pub(crate) fn sign_bits<I: Bits>(i: I) -> I {
    let x = ((i + i.constant(1)) * i.constant(0x9E37_79B9)) & i.constant(0xffff_ffff);
    x ^ x.right(i.constant(15))
}
