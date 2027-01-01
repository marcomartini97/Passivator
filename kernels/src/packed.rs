//! The weights of each packed type, eight at a time.
use crate::{common::*, grids};

#[inline(always)]
unsafe fn nibble(p: *const u8, i: usize) -> f32 {
    ((*p.add(i / 2) >> (4 * (i % 2))) & 15) as f32
}
/// A weight type, by its GGUF number.
pub(crate) struct Type<const KIND: u32>;
pub(crate) trait Packed {
    /// Where the eight columns of part `w` of a block of 256 start: four from each place.
    #[inline(always)]
    fn places(w: usize) -> [usize; 2] {
        [8 * w, 8 * w + 4]
    }
    /// The eight weights of part `w` of block `b` of a row, in the order of `places`.
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8];
}

impl Packed for Type<0> {
    #[inline(always)]
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
        let p = (row as *const f32).add(256 * b + 8 * w);
        let mut v = [0.; 8];
        each!(I < 8, { v[I] = *p.add(I); });
        v
    }
}
impl Packed for Type<1> {
    #[inline(always)]
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
        let p = (row as *const u32).add(128 * b + 4 * w);
        let mut v = [0.; 8];
        each!(I < 4, {
            let two = *p.add(I);
            (v[2 * I], v[2 * I + 1]) = (float(two), float(two >> 16));
        });
        v
    }
}
impl Packed for Type<30> {
    #[inline(always)]
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
        let p = (row as *const u32).add(128 * b + 4 * w);
        let mut v = [0.; 8];
        each!(I < 4, {
            let two = *p.add(I);
            (v[2 * I], v[2 * I + 1]) = (f32::from_bits(two << 16), f32::from_bits(two & 0xffff0000));
        });
        v
    }
}
impl Packed for Type<8> {
    #[inline(always)]
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
        let p = row.add((8 * b + w / 4) * 34);
        let d = half(p);
        let c = [word(p.add(2 + w % 4 * 8)), word(p.add(6 + w % 4 * 8))];
        let mut v = [0.; 8];
        each!(I < 8, { v[I] = d * ((c[I / 4] >> (8 * (I % 4))) as u8 as i8 as f32); });
        v
    }
}

/// Four bits of each weight in words, and maybe a fifth, whose bytes are for eight groups of 32 each.
#[inline(always)]
fn halves(w: usize) -> [usize; 2] {
    let a = w / 8 * 64 + w % 8 * 4;
    [a, a + 32]
}
#[inline(always)]
unsafe fn scaled(p: *const u8, w: usize, c: u32, high: u32) -> [f32; 8] {
    let mut v = [0.; 8];
    each!(H < 2, {
        let g = w / 8 * 2 + H;
        let read = |device::Offset(i)| device::Offset(*p.add(4 + i) as usize);
        let coef = |min| blocks::coefficient(read, device::Offset(g), min);
        let (d, m) = (half(p) * coef(0), half(p.add(2)) * coef(1));
        let (c, high) = (c >> (4 * H), high >> g);
        each!(I < 4, { v[4 * H + I] = d * (((c >> (8 * I)) & 15) | ((high >> (8 * I)) & 1) << 4) as f32 - m; });
    });
    v
}
impl Packed for Type<12> {
    #[inline(always)]
    fn places(w: usize) -> [usize; 2] {
        halves(w)
    }
    #[inline(always)]
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
        let p = row.add(b * 144);
        scaled(p, w, *(p.add(16 + 4 * w) as *const u32), 0)
    }
}
impl Packed for Type<13> {
    #[inline(always)]
    fn places(w: usize) -> [usize; 2] {
        halves(w)
    }
    #[inline(always)]
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
        let p = row.add(b * 176);
        scaled(p, w, *(p.add(48 + 4 * w) as *const u32), *(p.add(16 + w % 8 * 4) as *const u32))
    }
}
/// Where four bytes of a plane of two-bit codes are, how far to shift them for the first of two runs of 32 weights, and the
/// group of 16 of the first weight. The second run starts two groups later.
#[inline(always)]
fn plane(w: usize) -> (usize, usize, usize) {
    (w / 16 * 32 + w % 8 * 4, w / 8 % 2 * 4, w / 16 * 8 + w / 8 % 2 * 4 + w % 8 / 4)
}
impl Packed for Type<10> {
    #[inline(always)]
    fn places(w: usize) -> [usize; 2] {
        halves(w)
    }
    #[inline(always)]
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
        let (p, (at, shift, g)) = (row.add(b * 84), plane(w));
        let (c, d, m) = (word(p.add(16 + at)) >> shift, half(p.add(80)), half(p.add(82)));
        let mut v = [0.; 8];
        each!(H < 2, {
            let s = *p.add(g + 2 * H);
            let (d, m) = (d * (s & 15) as f32, m * (s >> 4) as f32);
            each!(I < 4, { v[4 * H + I] = d * ((c >> (8 * I + 2 * H)) & 3) as f32 - m; });
        });
        v
    }
}
impl Packed for Type<11> {
    #[inline(always)]
    fn places(w: usize) -> [usize; 2] {
        halves(w)
    }
    #[inline(always)]
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
        let (p, (at, shift, g)) = (row.add(b * 110), plane(w));
        // A clear bit of the first plane makes a code negative.
        let (c, high, d) = (word(p.add(32 + at)) >> shift, word(p.add(at % 32)) >> (w / 8 * 2), half(p.add(108)));
        let mut v = [0.; 8];
        each!(H < 2, {
            let g = g + 2 * H;
            let (lo, hi) = ((*p.add(96 + g % 8) >> (4 * (g / 8))) & 15, (*p.add(104 + g % 4) >> (2 * (g / 4))) & 3);
            let d = d * ((lo | hi << 4) as f32 - 32.);
            each!(I < 4, {
                let code = (c >> (8 * I + 2 * H)) & 3 | ((high >> (8 * I + H)) & 1) << 2;
                v[4 * H + I] = d * (code as f32 - 4.);
            });
        });
        v
    }
}
impl Packed for Type<23> {
    #[inline(always)]
    fn places(w: usize) -> [usize; 2] {
        let a = w / 4 * 32 + w % 4 * 4;
        [a, a + 16]
    }
    #[inline(always)]
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
        let p = row.add(b * 136);
        let part = w / 4;
        let top = (*(p.add(2) as *const u16) >> (2 * part)) & 3;
        let d = half(p) * (nibble(p.add(4), part) + top as f32 * 16. - 32.);
        let c = *(p.add(8 + 4 * w) as *const u32);
        let mut v = [0.; 8];
        each!(H < 2, {
            each!(I < 4, { v[4 * H + I] = d * grids::FOUR[((c >> (8 * I + 4 * H)) & 15) as usize] as f32; });
        });
        v
    }
}

// The types with a table (`src/quant/iq.rs` has their layouts).

// SAFETY: IQ callers provide a full block of 256 weights. The shared decoder
// reads shorts only at even offsets and returns indices in the format's grid.
/// `d * level(code)` for eight codes of `BITS` bits, with signs.
#[inline(always)]
fn signed<const BITS: usize>(codes: u32, d: f32, signs: u32, level: impl Fn(u32) -> u32) -> [f32; 8] {
    let mut v = [0.; 8];
    each!(I < 8, {
        let x = level((codes >> (BITS * I)) & ((1 << BITS) - 1));
        v[I] = f32::from_bits((d * x as f32).to_bits() ^ ((signs >> I) & 1) << 31);
    });
    v
}
/// 8, 25 or 43.
#[inline(always)]
fn three_levels(c: u32) -> u32 {
    8 + 17 * c + (c >> 1)
}
impl Type<16> {
    /// The table's entry for eight weights, their scale and their signs.
    #[inline(always)]
    unsafe fn entry(row: *const u8, b: usize, w: usize) -> (u32, f32, u32) {
        let (code, d, signs) = device::iq_group(16, b, w, |i| *row.add(i), |i| *(row.add(i) as *const u16));
        (grids::TWO_256[code] as u32, d, signs)
    }
}
impl Packed for Type<16> {
    #[inline(always)]
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
        let (codes, d, signs) = Self::entry(row, b, w);
        signed::<2>(codes, d, signs, three_levels)
    }
}
impl Type<17> {
    /// The table's entry for eight weights, their scale and their signs.
    #[inline(always)]
    unsafe fn entry(row: *const u8, b: usize, w: usize) -> (u32, f32, u32) {
        let (code, d, signs) = device::iq_group(17, b, w, |i| *row.add(i), |i| *(row.add(i) as *const u16));
        (grids::TWO_512[code] as u32, d, signs)
    }
}
impl Packed for Type<17> {
    #[inline(always)]
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
        let (codes, d, signs) = Self::entry(row, b, w);
        signed::<2>(codes, d, signs, three_levels)
    }
}
impl Type<22> {
    /// The table's entry for eight weights, their scale and their signs.
    #[inline(always)]
    unsafe fn entry(row: *const u8, b: usize, w: usize) -> (u32, f32, u32) {
        let p = row.add(b * 82);
        let high = (*p.add(66 + w / 4) >> (2 * (w % 4))) & 3;
        let d = half(p) * 0.125 * (2. * nibble(p.add(74), w / 2) + 1.);
        let codes = grids::TWO_1024[*p.add(2 + w) as usize | (high as usize) << 8];
        (codes as u32, d, *p.add(34 + w) as u32)
    }
}
impl Packed for Type<22> {
    #[inline(always)]
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
        let (codes, d, signs) = Self::entry(row, b, w);
        signed::<2>(codes, d, signs, three_levels)
    }
}
impl Type<18> {
    /// The table's entry for eight weights, their scale and their signs.
    #[inline(always)]
    unsafe fn entry(row: *const u8, b: usize, w: usize) -> (u32, f32, u32) {
        let (code, d, signs) = device::iq_group(18, b, w, |i| *row.add(i), |i| *(row.add(i) as *const u16));
        let (l, h) = (grids::THREE_256[code & 255], grids::THREE_256[code >> 8]);
        (l as u32 | (h as u32) << 12, d, signs)
    }
}
/// Its levels are 4 to 52 in steps of 8, then 62.
impl Packed for Type<18> {
    #[inline(always)]
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
        let (codes, d, signs) = Self::entry(row, b, w);
        signed::<3>(codes, d, signs, |c| 4 + 8 * c + ((c + 1) >> 3 << 1))
    }
}
impl Type<21> {
    /// The table's entry for eight weights, their scale and their signs.
    #[inline(always)]
    unsafe fn entry(row: *const u8, b: usize, w: usize) -> (u32, f32, u32) {
        let p = row.add(b * 110);
        let high = (*p.add(66 + w / 4) >> (2 * (w % 4))) as usize;
        let l = grids::THREE_512[*p.add(2 + 2 * w) as usize | (high & 1) << 8];
        let h = grids::THREE_512[*p.add(3 + 2 * w) as usize | (high >> 1 & 1) << 8];
        let d = half(p) * (2. * nibble(p.add(106), w / 4) + 1.);
        (l as u32 | (h as u32) << 12, d, *p.add(74 + w) as u32)
    }
}
impl Packed for Type<21> {
    #[inline(always)]
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
        let (codes, d, signs) = Self::entry(row, b, w);
        signed::<3>(codes, d, signs, |c| 2 * c + 1)
    }
}
/// The table's entry for eight weights of a block of type 19 (`IQ1_S`) at `p`, their scale, and what to add to each code.
#[inline(always)]
unsafe fn ones_s(p: *const u8, w: usize) -> (usize, f32, f32) {
    let (g, k) = (w / 4, w % 4);
    let bits = *(p.add(34 + 2 * g) as *const u16) as usize;
    let entry = *p.add(2 + w) as usize | ((bits >> (3 * k)) & 7) << 8;
    let d = float(*(p as *const u16) as u32) * (2 * ((bits >> 12) & 7) + 1) as f32;
    (entry, d, if bits >> 15 == 0 { -0.875 } else { -1.125 })
}
impl Packed for Type<19> {
    #[inline(always)]
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
        let (entry, d, shift) = ones_s(row.add(b * 50), w);
        let codes = grids::ONE_2048[entry] as u32;
        let mut v = [0.; 8];
        each!(I < 8, { v[I] = d * (((codes >> (2 * I)) & 3) as f32 + shift); });
        v
    }
}
/// The table's entry for eight weights of a block of type 29 at `p`, their scale, and what to add to each code.
#[inline(always)]
unsafe fn ones(p: *const u8, w: usize) -> (usize, f32, f32) {
    let s = p.add(48) as *const u16;
    let bits = *s >> 12 | *s.add(1) >> 12 << 4 | *s.add(2) >> 12 << 8 | *s.add(3) >> 12 << 12;
    let high = *p.add(32 + w / 2) >> (4 * (w % 2));
    let d = float(bits as u32) * (2 * ((*s.add(w / 8) >> (3 * (w / 2 % 4))) & 7) + 1) as f32;
    (*p.add(w) as usize | ((high & 7) as usize) << 8, d, if high & 8 == 0 { -0.875 } else { -1.125 })
}
impl Packed for Type<29> {
    #[inline(always)]
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
        let (entry, d, shift) = ones(row.add(b * 56), w);
        let codes = grids::ONE_2048[entry] as u32;
        let mut v = [0.; 8];
        each!(I < 8, { v[I] = d * (((codes >> (2 * I)) & 3) as f32 + shift); });
        v
    }
}

impl Type<39> {
    /// A block of 32: a scale byte, which is the exponent of a float, and sixteen bytes with two codes each.
    #[inline(always)]
    unsafe fn block(row: *const u8, b: usize, g: usize) -> (*const u8, f32) {
        let p = row.add((8 * b + g) * 17);
        (p.add(1), f32::from_bits((*p as u32) << 23) * 0.5)
    }
    /// Twice the value of a code: 0, 1, 2, 3, 4, 6, 8 or 12, and the sign.
    #[inline(always)]
    fn level(c: u32) -> i32 {
        let v = ((0xc8643210u32 >> (4 * (c & 7))) & 15) as i32;
        if c & 8 == 0 { v } else { -v }
    }
}
impl Packed for Type<39> {
    #[inline(always)]
    fn places(w: usize) -> [usize; 2] {
        let a = w / 4 * 32 + w % 4 * 4;
        [a, a + 16]
    }
    #[inline(always)]
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
        let (p, d) = Self::block(row, b, w / 4);
        let mut v = [0.; 8];
        each!(I < 4, {
            let c = *p.add(w % 4 * 4 + I) as u32;
            v[I] = d * Self::level(c) as f32;
            v[4 + I] = d * Self::level(c >> 4) as f32;
        });
        v
    }
}

/// Eight neighbouring weights as signed bytes: each is `scale * byte - min`.
#[derive(Clone, Copy)]
pub(crate) struct Bytes {
    pub codes: [u32; 2],
    pub scale: f32,
    pub min: f32,
}
pub(crate) trait Coded {
    /// Whether `min` can be anything but zero.
    const MIN: bool = false;
    /// What its codes stand for, up to 4096 bytes. `bytes` may read a copy, as shared memory keeps one that the cache would
    /// lose to the weights.
    const TABLE: usize = 0;
    #[inline(always)]
    fn table() -> *const u8 {
        core::ptr::null()
    }
    /// Weights `8 * l` to `8 * l + 7` of block `b` of a row.
    unsafe fn bytes(row: *const u8, b: usize, l: usize, table: *const u8) -> Bytes;
}
/// 32 neighbouring weights with a scale of their own, as signed bytes: each is `scale * byte - min`.
#[derive(Clone, Copy)]
pub(crate) struct Group {
    pub codes: [u32; 8],
    pub scale: f32,
    pub min: f32,
}
/// Types that give each 32 weights a scale. A lane that takes all of them reads it once.
pub(crate) trait Grouped: Coded {
    /// Weights `32 * g` to `32 * g + 31` of block `b` of a row.
    unsafe fn group(row: *const u8, b: usize, g: usize, table: *const u8) -> Group;
}
/// Four words, read at once.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(crate) struct Quad(pub [u32; 4]);
#[inline(always)]
pub(crate) unsafe fn eight_words(p: *const u8) -> [u32; 8] {
    let ([a, b, c, d], [e, f, g, h]) = ((*(p as *const Quad)).0, (*(p as *const Quad).add(1)).0);
    [a, b, c, d, e, f, g, h]
}
/// Bytes from 1 to 127, negative where a bit of `signs` is set.
#[inline(always)]
fn signed_bytes(v: u32, signs: u32) -> u32 {
    let ones = (signs & 15).wrapping_mul(0x00204081) & 0x01010101;
    (v ^ ones * 255) + ones
}
/// Four codes of `bits` bits from bit `from` of an entry on, as the bytes of a word: `a * code + b`, and one level more for
/// codes of at least `last`.
const fn levels(entry: u16, from: u32, bits: u32, (a, b, last, more): (u32, u32, u32, u32)) -> u32 {
    let (mut v, mut i) = (0, 0);
    while i < 4 {
        let c = (entry as u32 >> (from + i * bits)) & ((1 << bits) - 1);
        v |= (a * c + b + if c >= last { more } else { 0 }) << (8 * i);
        i += 1;
    }
    v
}
/// Entry `i` of a table of eight weights with two bits each, in bytes. For large tables, which stay as they are.
#[inline(always)]
unsafe fn two_bits(table: *const u8, i: usize) -> Pair {
    let x = *(table as *const u16).add(i) as u32;
    let apart = |x: u32| {
        let x = (x | x << 12) & 0x000f000f;
        (x | x << 6) & 0x03030303
    };
    [apart(x & 255), apart(x >> 8)]
}
/// The same for the levels 8, 25 and 43.
#[inline(always)]
unsafe fn three_level_bytes(table: *const u8, i: usize) -> Pair {
    let [a, b] = two_bits(table, i);
    let level = |c: u32| c * 17 + 0x08080808 + ((c >> 1) & 0x01010101);
    [level(a), level(b)]
}
/// The tables of eight weights with two bits each.
const fn eights<const N: usize>(from: &[u16; N], by: (u32, u32, u32, u32)) -> [Aligned; N] {
    let (mut t, mut i) = ([Aligned([0; 2]); N], 0);
    while i < N {
        t[i] = Aligned([levels(from[i], 0, 2, by), levels(from[i], 8, 2, by)]);
        i += 1;
    }
    t
}
/// Those of four weights with three bits each.
const fn fours<const N: usize>(from: &[u16; N], by: (u32, u32, u32, u32)) -> [u32; N] {
    let (mut t, mut i) = ([0; N], 0);
    while i < N {
        t[i] = levels(from[i], 0, 3, by);
        i += 1;
    }
    t
}
/// 8, 25 or 43.
const THREE_LEVELS: (u32, u32, u32, u32) = (17, 8, 2, 1);
static WIDE_16: Whole<[Aligned; 256]> = Whole(eights(&grids::TWO_256, THREE_LEVELS));
static WIDE_17: Whole<[Aligned; 512]> = Whole(eights(&grids::TWO_512, THREE_LEVELS));
static WIDE_18: Whole<[u32; 256]> = Whole(fours(&grids::THREE_256, (8, 4, 7, 2)));
static WIDE_21: Whole<[u32; 512]> = Whole(fours(&grids::THREE_512, (2, 1, 8, 0)));
static TWO_22: Whole<[u16; 1024]> = Whole(grids::TWO_1024);
static TWO_29: Whole<[u16; 2048]> = Whole(grids::ONE_2048);
/// Sixteen bytes of it can be read at once.
#[repr(align(16))]
struct Whole<T>(T);
#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct Aligned(Pair);

#[inline(always)]
fn with_signs([a, b]: Pair, signs: u32, scale: f32) -> Bytes {
    Bytes { codes: [signed_bytes(a, signs), signed_bytes(b, signs >> 4)], scale, min: 0. }
}
// In each of these the place in a block comes before the block, so that a lane adds it once for a whole row.
impl Coded for Type<16> {
    const TABLE: usize = size_of_val(&WIDE_16);
    #[inline(always)]
    fn table() -> *const u8 {
        (&raw const WIDE_16).cast()
    }
    #[inline(always)]
    unsafe fn bytes(row: *const u8, b: usize, l: usize, table: *const u8) -> Bytes {
        let (code, d, signs) = device::iq_group(16, b, l, |i| *row.add(i), |i| *(row.add(i) as *const u16));
        with_signs(tight(table.add(8 * code)), signs, d)
    }
}
impl Coded for Type<17> {
    const TABLE: usize = size_of_val(&WIDE_17);
    #[inline(always)]
    fn table() -> *const u8 {
        (&raw const WIDE_17).cast()
    }
    #[inline(always)]
    unsafe fn bytes(row: *const u8, b: usize, l: usize, table: *const u8) -> Bytes {
        let (code, d, signs) = device::iq_group(17, b, l, |i| *row.add(i), |i| *(row.add(i) as *const u16));
        with_signs(tight(table.add(8 * code)), signs, d)
    }
}
impl Coded for Type<22> {
    const TABLE: usize = size_of_val(&TWO_22);
    #[inline(always)]
    fn table() -> *const u8 {
        (&raw const TWO_22).cast()
    }
    #[inline(always)]
    unsafe fn bytes(row: *const u8, b: usize, l: usize, table: *const u8) -> Bytes {
        let high = *row.add(66 + l / 4).add(b * 82) as usize >> (2 * (l % 4)) & 3;
        let s = *row.add(74 + l / 4).add(b * 82) as u32 >> (l / 2 % 2 * 4) & 15;
        let (code, signs) = (*row.add(2 + l).add(b * 82) as usize | high << 8, *row.add(34 + l).add(b * 82) as u32);
        with_signs(three_level_bytes(table, code), signs, half(row.add(b * 82)) * 0.125 * (2 * s + 1) as f32)
    }
}
impl Coded for Type<18> {
    const TABLE: usize = size_of_val(&WIDE_18);
    #[inline(always)]
    fn table() -> *const u8 {
        (&raw const WIDE_18).cast()
    }
    #[inline(always)]
    unsafe fn bytes(row: *const u8, b: usize, l: usize, table: *const u8) -> Bytes {
        let table = table as *const u32;
        let (code, d, signs) = device::iq_group(18, b, l, |i| *row.add(i), |i| *(row.add(i) as *const u16));
        let four = [*table.add(code & 255), *table.add(code >> 8)];
        with_signs(four, signs, d)
    }
}
impl Coded for Type<21> {
    const TABLE: usize = size_of_val(&WIDE_21);
    #[inline(always)]
    fn table() -> *const u8 {
        (&raw const WIDE_21).cast()
    }
    #[inline(always)]
    unsafe fn bytes(row: *const u8, b: usize, l: usize, table: *const u8) -> Bytes {
        let table = table as *const u32;
        let high = *row.add(66 + l / 4).add(b * 110) as u32 >> (2 * (l as u32 % 4));
        let two = *(row.add(2 + 2 * l).add(b * 110) as *const u16) as u32;
        let four = [*table.add((two & 255 | (high & 1) << 8) as usize), *table.add((two >> 8 | (high & 2) << 7) as usize)];
        let s = *row.add(106 + l / 8).add(b * 110) as u32 >> (l / 4 % 2 * 4) & 15;
        with_signs(four, *row.add(74 + l).add(b * 110) as u32, half(row.add(b * 110)) * (2 * s + 1) as f32)
    }
}
impl Coded for Type<8> {
    #[inline(always)]
    unsafe fn bytes(row: *const u8, b: usize, l: usize, _: *const u8) -> Bytes {
        let p = row.add((8 * b + l / 4) * 34);
        Bytes { codes: [word(p.add(2 + l % 4 * 8)), word(p.add(6 + l % 4 * 8))], scale: half(p), min: 0. }
    }
}
/// Type 8 as the GPU has it in dense matrices: the scales of eight blocks, then their codes.
impl Coded for Type<108> {
    #[inline(always)]
    unsafe fn bytes(row: *const u8, b: usize, l: usize, _: *const u8) -> Bytes {
        Bytes { codes: tight(row.add(16 + 8 * l).add(b * 272)), scale: half(row.add(l / 4 * 2).add(b * 272)), min: 0. }
    }
}
impl Packed for Type<108> {
    #[inline(always)]
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
        let Bytes { codes: c, scale: d, .. } = <Self as Coded>::bytes(row, b, w, core::ptr::null());
        let mut v = [0.; 8];
        each!(I < 8, { v[I] = d * ((c[I / 4] >> (8 * (I % 4))) as u8 as i8 as f32); });
        v
    }
}
/// The half float in the low bits, using the hardware `cvt.f32.f16` intrinsic (no scalar `f16` IR).
#[inline(always)]
fn float(bits: u32) -> f32 {
    crate::common::device::f16_to_f32(bits & 0xffff)
}
/// `coefficient` from words that are already here: the ones of the first four groups with the top bits of the last four,
/// and the rest of those.
#[inline(always)]
fn scale(first: u32, rest: u32, g: usize, minimum: u32) -> f32 {
    let b = first >> (8 * (g % 4)) & 255;
    // Without a branch, which would part the lanes of a warp.
    let late = 0u32.wrapping_sub(g as u32 / 4);
    let more = rest >> (8 * (g as u32 % 4) + 4 * minimum) & 15 | b >> 6 << 4;
    (b & 63 & !late | more & late) as f32
}
/// Eight weights of the types whose bytes hold four bits of two weights, 32 apart.
#[inline(always)]
unsafe fn nibbles(p: *const u8, codes: *const u8, high: impl Fn(usize) -> u32, l: usize) -> Bytes {
    let g = l / 4;
    let ([first, low], [more, high_bits]) = (tight(p), tight(p.add(8)));
    let [a, b] = tight(codes.add(g / 2 * 32 + l % 4 * 8));
    let part = |i: usize, w: u32| (w >> (4 * (g % 2))) & 0x0f0f0f0f | ((high(i) >> g) & 0x01010101) << 4;
    Bytes {
        codes: [part(0, a), part(1, b)],
        scale: float(first) * scale(low, high_bits, g, 0),
        min: float(first >> 16) * scale(more, high_bits, g, 1),
    }
}
type Pair = [u32; 2];
// Eight adjacent weights share a scale. Read two words of the two-bit
// plane and leave each code in the byte that DP4A consumes.
impl Coded for Type<10> {
    const MIN: bool = true;
    #[inline(always)]
    unsafe fn bytes(row: *const u8, b: usize, l: usize, _: *const u8) -> Bytes {
        // SAFETY: the packed product validates whole 84-byte blocks. l is
        // a warp lane, so the two aligned word reads end before byte 80.
        let p = row.add(b * 84);
        let s = *p.add(l / 2);
        let q = p.add(16 + l / 16 * 32 + l % 4 * 8);
        let plane = |v: u32| (v >> (2 * (l / 4 % 4))) & 0x03030303u32;
        Bytes {
            codes: [plane(word(q)), plane(word(q.add(4)))],
            scale: half(p.add(80)) * (s & 15) as f32,
            min: half(p.add(82)) * (s >> 4) as f32,
        }
    }
}
impl Coded for Type<11> {
    #[inline(always)]
    unsafe fn bytes(row: *const u8, b: usize, l: usize, _: *const u8) -> Bytes {
        // SAFETY: the product validates 110 bytes per block and l < 32.
        // word uses two u16 reads since alternate blocks start at 2 mod 4.
        let p = row.add(b * 110);
        let g = l / 2;
        let lo = (*p.add(96 + g % 8) >> (4 * (g / 8))) & 15;
        let hi = (*p.add(104 + g % 4) >> (2 * (g / 4))) & 3;
        let mask = p.add(l % 4 * 8);
        let q = mask.add(32 + l / 16 * 32);
        let plane = |v: u32, sign: u32| {
            let low = (v >> (2 * (l / 4 % 4))) & 0x03030303;
            // A clear sign flag represents -4..-1. Sign-extend within each byte.
            low | (((!sign >> (l / 4)) & 0x01010101) * 252)
        };
        Bytes {
            codes: [plane(word(q), word(mask)), plane(word(q.add(4)), word(mask.add(4)))],
            scale: half(p.add(108)) * ((lo | hi << 4) as f32 - 32.),
            min: 0.,
        }
    }
}
impl Coded for Type<12> {
    const MIN: bool = true;
    #[inline(always)]
    unsafe fn bytes(row: *const u8, b: usize, l: usize, _: *const u8) -> Bytes {
        let p = row.add(b * 144);
        nibbles(p, p.add(16), |_| 0, l)
    }
}
impl Coded for Type<13> {
    const MIN: bool = true;
    #[inline(always)]
    unsafe fn bytes(row: *const u8, b: usize, l: usize, _: *const u8) -> Bytes {
        let p = row.add(b * 176);
        let high = tight(row.add(16 + l % 4 * 8).add(b * 176));
        nibbles(p, p.add(48), |i| high[i], l)
    }
}
/// A group of the types that `nibbles` reads.
#[inline(always)]
unsafe fn wide_nibbles(p: *const u8, codes: *const u8, high: impl Fn(usize) -> u32, g: usize) -> Group {
    let ([first, low, more, high_bits], w) = ((*(p as *const Quad)).0, eight_words(codes.add(g / 2 * 32)));
    let mut v = [0; 8];
    unrolled!(i < 8, { v[i] = (w[i] >> (4 * (g % 2))) & 0x0f0f0f0f | high(i); });
    Group { codes: v, scale: float(first) * scale(low, high_bits, g, 0), min: float(first >> 16) * scale(more, high_bits, g, 1) }
}
impl Grouped for Type<12> {
    #[inline(always)]
    unsafe fn group(row: *const u8, b: usize, g: usize, _: *const u8) -> Group {
        let p = row.add(b * 144);
        wide_nibbles(p, p.add(16), |_| 0, g)
    }
}
impl Grouped for Type<13> {
    #[inline(always)]
    unsafe fn group(row: *const u8, b: usize, g: usize, _: *const u8) -> Group {
        let p = row.add(b * 176);
        let high = eight_words(p.add(16));
        wide_nibbles(p, p.add(48), |i| ((high[i] >> g) & 0x01010101) << 4, g)
    }
}
/// Six bits a weight: as files have them, and as the GPU has dense matrices, with blocks that start at multiples of eight.
macro_rules! six {
    ($($kind:literal $size:literal $two:ident;)*) => {$(
        impl Packed for Type<$kind> {
            #[inline(always)]
            fn places(w: usize) -> [usize; 2] {
                let a = w / 16 * 128 + w / 8 % 2 * 32 + w % 8 * 4;
                [a, a + 64]
            }
            #[inline(always)]
            unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
                let p = row.add(b * $size);
                let (side, part, l) = (w / 16, w / 8 % 2, w % 8 * 4);
                let c = word(p.add(side * 64 + part * 32 + l));
                let high = word(p.add(128 + side * 32 + l));
                let d = half(p.add(208));
                let mut v = [0.; 8];
                each!(H < 2, {
                    let quarter = part + 2 * H;
                    let d = d * *(p.add(192 + side * 8 + quarter * 2 + l / 16) as *const i8) as f32;
                    let (c, high) = (c >> (4 * H), high >> (2 * quarter));
                    each!(I < 4, { v[4 * H + I] = d * ((((c >> (8 * I)) & 15) | ((high >> (8 * I)) & 3) << 4) as i32 - 32) as f32; });
                });
                v
            }
        }
        impl Coded for Type<$kind> {
            const MIN: bool = true;
            #[inline(always)]
            unsafe fn bytes(row: *const u8, b: usize, l: usize, _: *const u8) -> Bytes {
                let p = row.add(b * $size);
                let (side, quarter, at) = (l / 16, l % 16 / 4, l % 4 * 8);
                let low = p.add(side * 64 + quarter % 2 * 32 + at);
                let high = p.add(128 + side * 32 + at);
                let (low, high) = ($two(low), $two(high));
                let part = |i: usize| (low[i] >> (quarter / 2 * 4)) & 0x0f0f0f0f | ((high[i] >> (2 * quarter)) & 0x03030303) << 4;
                let scale = half(p.add(208)) * *(p.add(192 + l / 2) as *const i8) as f32;
                Bytes { codes: [part(0), part(1)], scale, min: 32. * scale }
            }
        }
    )*};
}
six! { 14 210 loose; 114 216 tight; }
#[inline(always)]
unsafe fn loose(p: *const u8) -> Pair {
    [word(p), word(p.add(4))]
}
#[inline(always)]
unsafe fn tight(p: *const u8) -> Pair {
    (*(p as *const Aligned)).0
}
/// `grids::FOUR` for two codes at once.
static PAIRS: Whole<[u16; 256]> = {
    let (mut t, mut i) = ([0; 256], 0);
    while i < 256 {
        t[i] = grids::FOUR[i % 16] as u8 as u16 | (grids::FOUR[i / 16] as u8 as u16) << 8;
        i += 1;
    }
    Whole(t)
};
impl Coded for Type<23> {
    const TABLE: usize = size_of_val(&PAIRS);
    #[inline(always)]
    fn table() -> *const u8 {
        (&raw const PAIRS).cast()
    }
    #[inline(always)]
    unsafe fn bytes(row: *const u8, b: usize, l: usize, table: *const u8) -> Bytes {
        let p = row.add(b * 136);
        let g = l / 4;
        let [first, scales] = tight(p);
        let (top, low) = (first >> (16 + 2 * g) & 3, scales >> (4 * g) & 15);
        // A byte has weights that are 16 apart.
        let c = tight(row.add(8 + 16 * g + l % 2 * 8).add(b * 136));
        let mut codes = [0; 2];
        unrolled!(i < 2, {
            let four = c[i] >> (l % 4 / 2 * 4) & 0x0f0f0f0f;
            let two = four | four >> 4;
            codes[i] = *(table as *const u16).add((two & 255) as usize) as u32 | (*(table as *const u16).add((two >> 16 & 255) as usize) as u32) << 16;
        });
        Bytes { codes, scale: float(first) * ((low | top << 4) as i32 - 32) as f32, min: 0. }
    }
}
impl Grouped for Type<23> {
    #[inline(always)]
    unsafe fn group(row: *const u8, b: usize, g: usize, table: *const u8) -> Group {
        let p = row.add(b * 136);
        let [first, scales] = tight(p);
        let (top, low) = (first >> (16 + 2 * g) & 3, scales >> (4 * g) & 15);
        let ([a, b], [c, d]) = (tight(p.add(8 + 16 * g)), tight(p.add(16 + 16 * g)));
        let w = [a, b, c, d];
        let mut codes = [0; 8];
        unrolled!(i < 8, {
            // A byte has weights that are 16 apart.
            let four = w[i % 4] >> (i / 4 * 4) & 0x0f0f0f0f;
            let two = four | four >> 4;
            codes[i] = *(table as *const u16).add((two & 255) as usize) as u32 | (*(table as *const u16).add((two >> 16 & 255) as usize) as u32) << 16;
        });
        Group { codes, scale: float(first) * ((low | top << 4) as i32 - 32) as f32, min: 0. }
    }
}
/// Twice the 4-bit floats in the low halves of four bytes: 0 to 4, 6, 8 and 12, with signs.
#[inline(always)]
fn four_floats(v: u32) -> u32 {
    const ONE: u32 = 0x0101_0101;
    let (first, second, large) = (v & ONE, v >> 1 & ONE, v >> 2 & ONE);
    // Below 4 the bits are the value. Above, the first adds a half and the second doubles.
    let mut size = 4 * large + 2 * (first & large);
    size += size & second * 255;
    size |= (first | 2 * second) & !(large * 255);
    // Not for a zero, which would carry into the next byte.
    let ones = v >> 3 & (first | second | large);
    (size ^ ones * 255) + ones
}
impl Coded for Type<39> {
    #[inline(always)]
    unsafe fn bytes(row: *const u8, b: usize, l: usize, _: *const u8) -> Bytes {
        let (p, scale) = Self::block(row, b, l / 4);
        // The eight bytes from any address: the whole words that have one of them.
        let (p, half) = (p.add(l % 2 * 8) as usize, l % 4 / 2 * 4);
        let of = |at: usize| *((at & !3) as *const u32) as u64;
        let (a, b, c, by) = (of(p), of(p + 4), of(p + 7), p % 4 * 8);
        let two = [((a | b << 32) >> by) as u32, ((b | c << 32) >> by) as u32];
        Bytes { codes: [four_floats(two[0] >> half), four_floats(two[1] >> half)], scale, min: 0. }
    }
}
impl Coded for Type<19> {
    const TABLE: usize = size_of_val(&TWO_29);
    #[inline(always)]
    fn table() -> *const u8 {
        (&raw const TWO_29).cast()
    }
    const MIN: bool = true;
    #[inline(always)]
    unsafe fn bytes(row: *const u8, b: usize, l: usize, table: *const u8) -> Bytes {
        let (entry, d, shift) = ones_s(row.add(b * 50), l);
        Bytes { codes: two_bits(table, entry), scale: d, min: -shift * d }
    }
}
impl Coded for Type<29> {
    const TABLE: usize = size_of_val(&TWO_29);
    #[inline(always)]
    fn table() -> *const u8 {
        (&raw const TWO_29).cast()
    }
    const MIN: bool = true;
    #[inline(always)]
    unsafe fn bytes(row: *const u8, b: usize, l: usize, table: *const u8) -> Bytes {
        let (entry, d, shift) = ones(row.add(b * 56), l);
        Bytes { codes: two_bits(table, entry), scale: d, min: -shift * d }
    }
}

/// Eight bytes with their top bits set, less `n` each, and the top bits turned: the codes less `n`, with signs.
#[inline(always)]
fn less(c: [u32; 2], n: u32) -> [u32; 2] {
    let of = |c: u32| (c | 0x80808080).wrapping_sub(n * 0x01010101) ^ 0x80808080;
    [of(c[0]), of(c[1])]
}
/// Eight codes of the sixteen bytes at `p`, which have those of 32 weights: the low halves first, then the high ones.
#[inline(always)]
unsafe fn pairs(p: *const u8, q: usize) -> [u32; 2] {
    let (p, by) = (p.add(q % 2 * 8), q / 2 * 4);
    [word(p) >> by & 0x0f0f0f0f, word(p.add(4)) >> by & 0x0f0f0f0f]
}
/// The same with a fifth bit from byte `q` at `high`.
#[inline(always)]
unsafe fn fives(p: *const u8, high: *const u8, q: usize) -> [u32; 2] {
    let ([a, b], h) = (pairs(p, q), *high.add(q) as u32);
    let of = |h: u32| (h & 15).wrapping_mul(0x00204081) & 0x01010101;
    [a | of(h) << 4, b | of(h >> 4) << 4]
}
/// Types whose blocks have fewer than 256 weights: the weights of a block, its bytes, and from its address and the group of
/// eight in it `Bytes`.
macro_rules! small {
    ($($kind:literal $weights:literal $size:literal $min:literal |$p:ident, $q:ident| $bytes:expr;)*) => {$(
        impl Coded for Type<$kind> {
            const MIN: bool = $min;
            #[inline(always)]
            unsafe fn bytes(row: *const u8, b: usize, l: usize, _: *const u8) -> Bytes {
                let ($p, $q) = (row.add((256 / $weights * b + l / ($weights / 8)) * $size), l % ($weights / 8));
                $bytes
            }
        }
        impl Packed for Type<$kind> {
            #[inline(always)]
            unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
                let Bytes { codes: c, scale: d, min } = <Self as Coded>::bytes(row, b, w, core::ptr::null());
                let mut v = [0.; 8];
                each!(I < 8, { v[I] = d * ((c[I / 4] >> (8 * (I % 4))) as u8 as i8 as f32) - min; });
                v
            }
        }
    )*};
}
small! {
    2 32 18 false |p, q| Bytes { codes: less(pairs(p.add(2), q), 8), scale: half(p), min: 0. };
    3 32 20 true |p, q| Bytes { codes: pairs(p.add(4), q), scale: half(p), min: -half(p.add(2)) };
    6 32 22 false |p, q| Bytes { codes: less(fives(p.add(6), p.add(2), q), 16), scale: half(p), min: 0. };
    7 32 24 true |p, q| Bytes { codes: fives(p.add(8), p.add(4), q), scale: half(p), min: -half(p.add(2)) };
    41 128 18 false |p, q| {
        let c = *p.add(2 + q) as u32;
        let of = |b: u32| (b & 15).wrapping_mul(0x00204081) & 0x01010101;
        Bytes { codes: less([of(c) << 1, of(c >> 4) << 1], 1), scale: half(p), min: 0. }
    };
    42 64 18 false |p, q| {
        let c = *(p.add(2 + 2 * q) as *const u16) as u32;
        let of = |c: u32| {
            let c = (c | c << 12) & 0x000f000f;
            (c | c << 6) & 0x03030303
        };
        Bytes { codes: less([of(c & 255), of(c >> 8)], 1), scale: half(p), min: 0. }
    };
    130 32 40 true |p, q| Bytes { codes: tight(p.add(8 + 8 * q)), scale: *(p as *const f32), min: -*(p.add(4) as *const f32) };
}
/// E4M3 codes, 32 after a float that scales them.
impl Packed for Type<131> {
    #[inline(always)]
    unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
        let p = row.add((8 * b + w / 4) * 36);
        let (d, c) = (*(p as *const f32) * 256., p.add(4 + w % 4 * 8) as *const u32);
        let c = [*c, *c.add(1)];
        let mut v = [0.; 8];
        each!(I < 8, {
            let c = c[I / 4] >> (8 * (I % 4));
            v[I] = d * float((c & 0x80) << 8 | (c & 0x7f) << 7);
        });
        v
    }
}
/// Codes of four bits for the values of a table, 32 after two scales.
macro_rules! tables {
    ($($kind:literal |$c:ident| $value:expr;)*) => {$(
        impl Packed for Type<$kind> {
            #[inline(always)]
            unsafe fn eight(row: *const u8, b: usize, w: usize) -> [f32; 8] {
                let p = row.add((8 * b + w / 4) * 20);
                let (d, codes) = (half(p.add(w % 4 / 2 * 2)), *(p.add(4 + w % 4 * 4) as *const u32));
                let mut v = [0.; 8];
                each!(I < 8, {
                    let $c = codes >> (4 * I) & 15;
                    v[I] = d * $value;
                });
                v
            }
        }
    )*};
}
tables! {
    132 |c| grids::NORMAL[c as usize];
    133 |c| Type::<39>::level(c) as f32;
    134 |c| grids::FOUR[c as usize] as f32;
}
