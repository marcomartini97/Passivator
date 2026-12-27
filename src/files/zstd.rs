//! Zstandard frames (RFC 8878), for compressed manifests. Decompression only, without dictionaries.
use std::io;

const BLOCK: usize = 128 << 10;

fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("zstd: {why}"))
}

/// Bytes read from the front.
struct Bytes<'a>(&'a [u8]);
impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let (a, b) = self.0.split_at_checked(n).ok_or_else(|| bad("truncated"))?;
        self.0 = b;
        Ok(a)
    }
    /// A little-endian number of up to eight bytes.
    fn number(&mut self, n: usize) -> io::Result<u64> {
        Ok(self
            .take(n)?
            .iter()
            .rev()
            .fold(0, |v, &b| v << 8 | u64::from(b)))
    }
}

/// Up to 56 bits of `b` from bit `at` on, zeros past the end.
fn bits_at(b: &[u8], at: usize, n: usize) -> u64 {
    let mut word = [0; 8];
    let from = b.get(at / 8..).unwrap_or(&[]);
    let len = from.len().min(8);
    word[..len].copy_from_slice(&from[..len]);
    u64::from_le_bytes(word) >> (at % 8) & ((1 << n) - 1)
}

/// Bits read from the end of a stream to its start. Past the start come zeros, and `left` turns negative.
struct Back<'a> {
    b: &'a [u8],
    left: isize,
}
impl<'a> Back<'a> {
    fn new(b: &'a [u8]) -> io::Result<Self> {
        // The highest bit set in the last byte marks the end.
        let last = b
            .last()
            .filter(|&&l| l != 0)
            .ok_or_else(|| bad("bit stream without an end"))?;
        Ok(Self {
            b,
            left: (8 * b.len()) as isize - 1 - last.leading_zeros() as isize,
        })
    }
    fn peek(&self, n: usize) -> u64 {
        let at = self.left - n as isize;
        if at >= 0 {
            return bits_at(self.b, at as usize, n);
        }
        let short = at.unsigned_abs();
        if short >= n {
            0
        } else {
            bits_at(self.b, 0, n - short) << short
        }
    }
    fn read(&mut self, n: usize) -> u64 {
        let v = self.peek(n);
        self.left -= n as isize;
        v
    }
    fn end(&self) -> io::Result<()> {
        if self.left == 0 {
            Ok(())
        } else {
            Err(bad("bit stream of another length"))
        }
    }
}

/// A finite state entropy table: by state the symbol, the bits to read and what to add for the next state.
#[derive(Clone)]
struct Fse {
    log: usize,
    states: Vec<(u8, u8, u16)>,
}
impl Fse {
    fn constant(symbol: u8) -> Self {
        Self {
            log: 0,
            states: vec![(symbol, 0, 0)],
        }
    }

    /// The table of a description, for symbols up to `max`.
    fn read(b: &mut Bytes, max_log: usize, max: usize) -> io::Result<Self> {
        let log = bits_at(b.0, 0, 4) as usize + 5;
        if log > max_log {
            return Err(bad("table too large"));
        }
        let (mut at, mut left, mut counts) = (4, 1i32 << log, Vec::new());
        while left > 0 {
            if counts.len() > max {
                return Err(bad("too many symbols"));
            }
            let n = (left + 1).ilog2() as usize + 1;
            let (v, low) = (bits_at(b.0, at, n) as i32, (1 << (n - 1)) - 1);
            // The smallest values take a bit less.
            let short = (1 << n) - 2 - left;
            at += n;
            let v = if v & low < short {
                at -= 1;
                v & low
            } else if v > low {
                v - short
            } else {
                v
            };
            counts.push(v - 1);
            left -= (v - 1).abs();
            if v == 1 {
                loop {
                    let zeros = bits_at(b.0, at, 2) as usize;
                    at += 2;
                    counts.resize(counts.len() + zeros, 0);
                    if zeros < 3 {
                        break;
                    }
                    if counts.len() > max + 1 {
                        return Err(bad("too many symbols"));
                    }
                }
            }
        }
        if left != 0 || counts.len() > max + 1 {
            return Err(bad("symbol counts"));
        }
        b.take(at.div_ceil(8))?;
        Self::build(log, &counts)
    }

    /// From how many states each symbol has; -1 is less than one.
    fn build(log: usize, counts: &[i32]) -> io::Result<Self> {
        let size = 1usize << log;
        let (mut symbols, mut high) = (vec![0u8; size], size);
        for (s, _) in counts.iter().enumerate().filter(|(_, c)| **c == -1) {
            high -= 1;
            symbols[high] = s as u8;
        }
        let (step, mut at) = ((size >> 1) + (size >> 3) + 3, 0);
        for (s, &c) in counts.iter().enumerate() {
            for _ in 0..c.max(0) {
                symbols[at] = s as u8;
                loop {
                    at = (at + step) & (size - 1);
                    if at < high {
                        break;
                    }
                }
            }
        }
        if at != 0 {
            return Err(bad("symbol counts"));
        }
        let mut next: Vec<u32> = counts.iter().map(|c| c.unsigned_abs()).collect();
        let states = symbols
            .into_iter()
            .map(|s| {
                let x = next[s as usize];
                next[s as usize] += 1;
                let n = log as u32 - x.ilog2();
                (s, n as u8, ((x << n) - size as u32) as u16)
            })
            .collect();
        Ok(Self { log, states })
    }

    fn start(&self, b: &mut Back) -> usize {
        b.read(self.log) as usize
    }
    fn symbol(&self, state: usize) -> u8 {
        self.states[state].0
    }
    fn next(&self, state: usize, b: &mut Back) -> usize {
        let (_, n, base) = self.states[state];
        base as usize + b.read(n.into()) as usize
    }
}

/// A Huffman table: by the next `log` bits the symbol and its length.
struct Huffman {
    log: usize,
    codes: Vec<(u8, u8)>,
}
impl Huffman {
    fn read(b: &mut Bytes) -> io::Result<Self> {
        let head = b.number(1)? as usize;
        let mut weights = Vec::new();
        if head >= 128 {
            let n = head - 127;
            weights.extend(
                b.take(n.div_ceil(2))?
                    .iter()
                    .flat_map(|v| [v >> 4, v & 15])
                    .take(n),
            );
        } else {
            let mut b = Bytes(b.take(head)?);
            let table = Fse::read(&mut b, 6, 255)?;
            let mut bits = Back::new(b.0)?;
            let (mut a, mut c) = (table.start(&mut bits), table.start(&mut bits));
            loop {
                weights.push(table.symbol(a));
                a = table.next(a, &mut bits);
                if bits.left < 0 {
                    weights.push(table.symbol(c));
                    break;
                }
                // Two states take turns.
                std::mem::swap(&mut a, &mut c);
                if weights.len() > 255 {
                    return Err(bad("too many Huffman weights"));
                }
            }
        }
        let sum: u32 = weights
            .iter()
            .map(|&w| 1u32.checked_shl(w.into()).unwrap_or(0) >> 1)
            .sum();
        if sum == 0 || weights.len() > 255 || weights.iter().any(|&w| w > 11) {
            return Err(bad("Huffman weights"));
        }
        // The last weight fills up a power of two.
        let log = sum.ilog2() as usize + 1;
        let rest = (1u32 << log) - sum;
        if log > 11 || !rest.is_power_of_two() {
            return Err(bad("Huffman weights"));
        }
        weights.push(rest.ilog2() as u8 + 1);
        let mut codes = Vec::with_capacity(1 << log);
        for w in 1..=log as u8 {
            for (s, _) in weights.iter().enumerate().filter(|(_, x)| **x == w) {
                codes.resize(codes.len() + (1 << (w - 1)), (s as u8, log as u8 + 1 - w));
            }
        }
        if codes.len() != 1 << log {
            return Err(bad("Huffman weights"));
        }
        Ok(Self { log, codes })
    }
    fn decode(&self, b: &[u8], n: usize, out: &mut Vec<u8>) -> io::Result<()> {
        let mut b = Back::new(b)?;
        for _ in 0..n {
            let (s, len) = self.codes[b.peek(self.log) as usize];
            b.left -= isize::from(len);
            out.push(s);
        }
        b.end()
    }
}

const LL_COUNTS: [i32; 36] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
    -1, -1, -1, -1,
];
const OF_COUNTS: [i32; 29] = [
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
];
const ML_COUNTS: [i32; 53] = {
    let mut c = [1; 53];
    (c[1], c[2]) = (4, 3);
    let mut i = 3;
    while i < 9 {
        c[i] = 2;
        i += 1;
    }
    i = 46;
    while i < 53 {
        c[i] = -1;
        i += 1;
    }
    c
};
/// Bits after the codes for lengths, from literal code 16 and match code 32 on.
const LL_BITS: [u8; 20] = [
    1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];
const ML_BITS: [u8; 21] = [
    1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];

/// The length of `code`: the first `plain` codes stand for themselves, and the others follow on without gaps, but for
/// one before the literal and the match codes of six and seven bits.
fn length(code: usize, plain: usize, extra: &[u8], b: &mut Back) -> usize {
    if code < plain {
        return code;
    }
    let k = code - plain;
    // From 64 on both kinds of code start at powers of two.
    let base = if extra[k] >= 6 {
        1 << extra[k]
    } else {
        plain + extra[..k].iter().map(|n| 1usize << n).sum::<usize>()
    };
    base + b.read(extra[k].into()) as usize
}

#[derive(Default)]
struct Decoder {
    out: Vec<u8>,
    huffman: Option<Huffman>,
    tables: [Option<Fse>; 3],
    limit: usize,
}

impl Decoder {
    fn room(&self, n: usize) -> io::Result<()> {
        if n > self.limit - self.out.len() {
            Err(bad("content over the size limit"))
        } else {
            Ok(())
        }
    }

    fn literals(&mut self, b: &mut Bytes) -> io::Result<Vec<u8>> {
        let head = *b.0.first().ok_or_else(|| bad("truncated"))?;
        let (kind, format) = (head & 3, head >> 2 & 3);
        if kind < 2 {
            let n = match format {
                0 | 2 => b.number(1)? >> 3,
                1 => b.number(2)? >> 4,
                _ => b.number(3)? >> 4,
            } as usize;
            if n > BLOCK {
                return Err(bad("literals over the block size"));
            }
            return Ok(if kind == 0 {
                b.take(n)?.to_vec()
            } else {
                vec![b.take(1)?[0]; n]
            });
        }
        let (bytes, bits) = [(3, 10), (3, 10), (4, 14), (5, 18)][format as usize];
        let v = b.number(bytes)? >> 4;
        let (n, packed) = ((v & ((1 << bits) - 1)) as usize, (v >> bits) as usize);
        if n > BLOCK {
            return Err(bad("literals over the block size"));
        }
        let mut b = Bytes(b.take(packed)?);
        if kind == 2 {
            self.huffman = Some(Huffman::read(&mut b)?);
        }
        let table = self
            .huffman
            .as_ref()
            .ok_or_else(|| bad("no Huffman table yet"))?;
        let mut out = Vec::with_capacity(n);
        if format == 0 {
            table.decode(b.0, n, &mut out)?;
        } else {
            let sizes = [b.number(2)?, b.number(2)?, b.number(2)?];
            let each = n.div_ceil(4);
            for size in sizes {
                table.decode(b.take(size as usize)?, each, &mut out)?;
            }
            table.decode(
                b.0,
                n.checked_sub(3 * each)
                    .ok_or_else(|| bad("literal streams"))?,
                &mut out,
            )?;
        }
        Ok(out)
    }

    fn block(&mut self, b: &[u8], repeat: &mut [usize; 3]) -> io::Result<()> {
        let mut b = Bytes(b);
        let literals = self.literals(&mut b)?;
        let mut literals = Bytes(&literals);
        let count = match b.number(1)? as usize {
            n @ 0..128 => n,
            255 => b.number(2)? as usize + 0x7F00,
            n => ((n - 128) << 8) + b.number(1)? as usize,
        };
        if count > 0 {
            let modes = b.number(1)?;
            if modes & 3 != 0 {
                return Err(bad("reserved sequence mode"));
            }
            let kinds: [(&[i32], usize, usize, usize); 3] = [
                (&LL_COUNTS, 6, 9, 35),
                (&OF_COUNTS, 5, 8, 31),
                (&ML_COUNTS, 6, 9, 52),
            ];
            for (i, (counts, log, max_log, max)) in kinds.into_iter().enumerate() {
                let table = match modes >> (6 - 2 * i) & 3 {
                    0 => Fse::build(log, counts)?,
                    1 => {
                        let s = b.take(1)?[0];
                        if usize::from(s) > max {
                            return Err(bad("sequence code"));
                        }
                        Fse::constant(s)
                    }
                    2 => Fse::read(&mut b, max_log, max)?,
                    _ => continue,
                };
                self.tables[i] = Some(table);
            }
            let [Some(ll), Some(of), Some(ml)] = &self.tables else {
                return Err(bad("no sequence table yet"));
            };
            let mut bits = Back::new(b.0)?;
            let (mut l, mut o, mut m) = (
                ll.start(&mut bits),
                of.start(&mut bits),
                ml.start(&mut bits),
            );
            let begin = self.out.len();
            for i in 0..count {
                let code = of.symbol(o);
                let value = (1usize << code) + bits.read(code.into()) as usize;
                let matched = 3 + length(ml.symbol(m).into(), 32, &ML_BITS, &mut bits);
                let run = length(ll.symbol(l).into(), 16, &LL_BITS, &mut bits);
                if i + 1 < count {
                    l = ll.next(l, &mut bits);
                    m = ml.next(m, &mut bits);
                    o = of.next(o, &mut bits);
                }
                if bits.left < 0 {
                    return Err(bad("sequences past their stream"));
                }
                // The last three offsets have short names, which move by one after no literals.
                let at = if value > 3 {
                    3
                } else {
                    value - 1 + usize::from(run == 0)
                };
                let offset = if value > 3 {
                    value - 3
                } else if at == 3 {
                    repeat[0] - 1
                } else {
                    repeat[at]
                };
                if at > 0 {
                    repeat.copy_within(0..at.min(2), 1);
                }
                repeat[0] = offset;
                self.room(run + matched)?;
                self.out.extend_from_slice(literals.take(run)?);
                let from = self
                    .out
                    .len()
                    .checked_sub(offset)
                    .filter(|_| offset > 0)
                    .ok_or_else(|| bad("match before the start"))?;
                if self.out.len() - begin + matched > BLOCK {
                    return Err(bad("block over its size"));
                }
                // A match can run into what it writes.
                let mut left = matched;
                while left > 0 {
                    let n = left.min(self.out.len() - from);
                    self.out.extend_from_within(from..from + n);
                    left -= n;
                }
            }
            bits.end()?;
        } else if !b.0.is_empty() {
            return Err(bad("bytes after the block"));
        }
        self.room(literals.0.len())?;
        self.out.extend_from_slice(literals.0);
        Ok(())
    }
}

/// The content of the first frame in `src`, at most `limit` bytes. Skippable frames before it, and anything after it,
/// are ignored. The checksum is verified when there is one.
pub fn decompress_first_frame(src: &[u8], limit: usize) -> io::Result<Vec<u8>> {
    let mut b = Bytes(src);
    loop {
        match b.number(4)? {
            0xFD2F_B528 => break,
            0x184D_2A50..=0x184D_2A5F => {
                let n = b.number(4)? as usize;
                b.take(n)?;
            }
            _ => return Err(bad("not a frame")),
        }
    }
    let head = b.number(1)? as usize;
    let (single, checked) = (head & 32 != 0, head & 4 != 0);
    if head & 8 != 0 {
        return Err(bad("reserved header bit"));
    }
    if !single {
        b.take(1)?;
    } // the window: all of the content stays in memory
    if b.number([0, 1, 2, 4][head & 3])? != 0 {
        return Err(bad("the frame needs a dictionary"));
    }
    let size = match (head >> 6, single) {
        (0, false) => None,
        (0, true) => Some(b.number(1)?),
        (1, _) => Some(b.number(2)? + 256),
        (n, _) => Some(b.number(1 << n)?),
    };
    if size.is_some_and(|n| n > limit as u64) {
        return Err(bad("content over the size limit"));
    }
    let mut d = Decoder {
        limit,
        ..Default::default()
    };
    // The size is only a claim until the blocks bear it out.
    d.out.reserve(size.unwrap_or(0).min(1 << 20) as usize);
    let mut repeat = [1, 4, 8];
    loop {
        let head = b.number(3)? as usize;
        let n = head >> 3;
        if n > BLOCK {
            return Err(bad("block over its size"));
        }
        match head >> 1 & 3 {
            0 => {
                d.room(n)?;
                d.out.extend_from_slice(b.take(n)?);
            }
            1 => {
                d.room(n)?;
                let v = b.take(1)?[0];
                d.out.resize(d.out.len() + n, v);
            }
            2 => d.block(b.take(n)?, &mut repeat)?,
            _ => return Err(bad("reserved block type")),
        }
        if head & 1 == 1 {
            break;
        }
    }
    if size.is_some_and(|n| n != d.out.len() as u64) {
        return Err(bad("content of another size"));
    }
    if checked && b.number(4)? != xxh64(&d.out) & 0xFFFF_FFFF {
        return Err(bad("checksum"));
    }
    Ok(d.out)
}

/// XXH64 with seed 0.
fn xxh64(data: &[u8]) -> u64 {
    const P: [u64; 5] = [
        0x9E37_79B1_85EB_CA87,
        0xC2B2_AE3D_27D4_EB4F,
        0x1656_67B1_9E37_79F9,
        0x85EB_CA77_C2B2_AE63,
        0x27D4_EB2F_1656_67C5,
    ];
    let round = |acc: u64, v: u64| {
        acc.wrapping_add(v.wrapping_mul(P[1]))
            .rotate_left(31)
            .wrapping_mul(P[0])
    };
    let (stripes, rest) = data.as_chunks::<32>();
    let mut h = P[4];
    if !stripes.is_empty() {
        let mut acc = [P[0].wrapping_add(P[1]), P[1], 0, P[0].wrapping_neg()];
        for s in stripes {
            for (a, v) in acc.iter_mut().zip(s.as_chunks::<8>().0) {
                *a = round(*a, u64::from_le_bytes(*v));
            }
        }
        h = acc
            .iter()
            .zip([1, 7, 12, 18])
            .fold(0u64, |h, (a, r)| h.wrapping_add(a.rotate_left(r)));
        for a in acc {
            h = (h ^ round(0, a)).wrapping_mul(P[0]).wrapping_add(P[3]);
        }
    }
    h = h.wrapping_add(data.len() as u64);
    let (words, rest) = rest.as_chunks::<8>();
    for v in words {
        h = (h ^ round(0, u64::from_le_bytes(*v)))
            .rotate_left(27)
            .wrapping_mul(P[0])
            .wrapping_add(P[3]);
    }
    let (halves, rest) = rest.as_chunks::<4>();
    for v in halves {
        h = (h ^ u64::from(u32::from_le_bytes(*v)).wrapping_mul(P[0]))
            .rotate_left(23)
            .wrapping_mul(P[1])
            .wrapping_add(P[2]);
    }
    for &v in rest {
        h = (h ^ u64::from(v).wrapping_mul(P[4]))
            .rotate_left(11)
            .wrapping_mul(P[0]);
    }
    h = (h ^ h >> 33).wrapping_mul(P[1]);
    h = (h ^ h >> 29).wrapping_mul(P[2]);
    h ^ h >> 32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Text with repeats, and enough of it for Huffman codes and sequences.
    fn text(n: usize) -> Vec<u8> {
        let mut s = 7u32;
        let mut out = Vec::new();
        while out.len() < n {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            out.extend(
                format!(
                    "layer {} expert {} offset {}; ",
                    s >> 27,
                    s >> 20 & 63,
                    s >> 12 & 255
                )
                .bytes(),
            );
        }
        out.truncate(n);
        out
    }

    /// `text(300)` by `zstd -19 --check`, made for this test. The decoder also matched that program on nine inputs
    /// at six levels when it was written.
    const FRAME: &[u8] = &[
        0x28, 0xB5, 0x2F, 0xFD, 0x04, 0x68, 0x35, 0x03, 0x00, 0x02, 0x84, 0x0D, 0x12, 0xA0, 0xBB,
        0x01, 0x46, 0x9B, 0x29, 0x07, 0xEA, 0xDF, 0x49, 0xC2, 0xE5, 0xC8, 0x67, 0xE2, 0xFE, 0xBB,
        0x09, 0xE5, 0xFA, 0xC0, 0xE4, 0x21, 0xF5, 0xD7, 0x1C, 0xCB, 0x62, 0x55, 0x84, 0x83, 0xC1,
        0xCF, 0x5C, 0x3E, 0x1F, 0x4B, 0x26, 0xB6, 0x66, 0xE7, 0x24, 0x24, 0x89, 0x6D, 0xB5, 0x72,
        0x8D, 0x8B, 0xAB, 0x9F, 0x41, 0x01, 0x18, 0xA8, 0x50, 0x1C, 0xBB, 0xFF, 0x1B, 0x00, 0x2B,
        0xDC, 0x03, 0x10, 0x14, 0x01, 0xF5, 0xDA, 0x2A, 0x0E, 0x62, 0xD9, 0x41, 0x3D, 0x8C, 0xD5,
        0x93, 0x1C, 0xD9, 0xD2, 0x7C, 0x68, 0xFD, 0x8D, 0x60, 0x5E, 0x09, 0xA6, 0xC0, 0x5A, 0x45,
        0x58, 0x38, 0xF8, 0x00, 0xB0, 0x29, 0x22, 0x26, 0x9C, 0x0D,
    ];

    #[test]
    fn a_frame_between_skippable_ones() {
        let skip = [&[0x50, 0x2A, 0x4D, 0x18, 3, 0, 0, 0][..], &[9; 3]].concat();
        let all = [&skip, FRAME, &skip].concat();
        assert!(decompress_first_frame(&all, 300).unwrap() == text(300));
        assert!(
            decompress_first_frame(FRAME, 299).is_err(),
            "over the limit"
        );
        assert!((0..FRAME.len()).all(|n| decompress_first_frame(&FRAME[..n], 300).is_err()));
    }

    #[test]
    fn damage_is_an_error() {
        for i in 0..FRAME.len() * 8 {
            let mut b = FRAME.to_vec();
            b[i / 8] ^= 1 << (i % 8);
            // Only the unused window size and header bits may pass, and then the content is right.
            if let Ok(out) = decompress_first_frame(&b, 1 << 20) {
                assert!(out == text(300), "bit {i}");
            }
        }
    }
}
