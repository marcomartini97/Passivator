//! Deflate (RFC 1951) in a zlib frame (RFC 1950).
use super::bad;
use std::io::Result;

struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    held: u64,
    n: u32,
}
impl Bits<'_> {
    fn fill(&mut self) {
        while self.n <= 56 && self.at < self.data.len() {
            self.held |= u64::from(self.data[self.at]) << self.n;
            self.at += 1;
            self.n += 8;
        }
    }
    fn skip(&mut self, n: u32) -> Result<()> {
        if n > self.n {
            return Err(bad("compressed data ends early"));
        }
        self.held >>= n;
        self.n -= n;
        Ok(())
    }
    fn take(&mut self, n: u32) -> Result<usize> {
        self.fill();
        let x = self.held & ((1 << n) - 1);
        self.skip(n)?;
        Ok(x as usize)
    }
}

/// Symbol and length of the code that each 15 bits begin with. Length zero: none.
struct Codes(Vec<(u16, u8)>);
impl Codes {
    fn new(lengths: &[u8]) -> Result<Self> {
        let mut table = vec![(0, 0); 1 << 15];
        let mut code = 0usize;
        for len in 1..=15u8 {
            for (symbol, _) in lengths.iter().enumerate().filter(|l| *l.1 == len) {
                if code >= 1 << len {
                    return Err(bad("too many codes"));
                }
                // The first bit of a code is the lowest of the stream.
                let first = (code as u16).reverse_bits() as usize >> (16 - len);
                for slot in table[first..].iter_mut().step_by(1 << len) {
                    *slot = (symbol as u16, len);
                }
                code += 1;
            }
            code <<= 1;
        }
        Ok(Self(table))
    }
    fn next(&self, b: &mut Bits) -> Result<usize> {
        b.fill();
        let (symbol, len) = self.0[(b.held & 0x7fff) as usize];
        if len == 0 {
            return Err(bad("unknown code"));
        }
        b.skip(u32::from(len))?;
        Ok(usize::from(symbol))
    }
}

/// Base and extra bits of the `i`-th length, from symbol 257 on.
fn length(i: usize) -> Option<(usize, u32)> {
    match i {
        0..8 => Some((3 + i, 0)),
        8..28 => {
            let extra = i / 4 - 1;
            Some((3 + ((4 + i % 4) << extra), extra as u32))
        }
        28 => Some((258, 0)),
        _ => None,
    }
}
fn distance(i: usize) -> Option<(usize, u32)> {
    match i {
        0..4 => Some((1 + i, 0)),
        4..30 => {
            let extra = i / 2 - 1;
            Some((1 + ((2 + i % 2) << extra), extra as u32))
        }
        _ => None,
    }
}

fn own_codes(b: &mut Bits) -> Result<(Codes, Codes)> {
    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    let (literals, distances, own) = (b.take(5)? + 257, b.take(5)? + 1, b.take(4)? + 4);
    let mut lengths = [0; 19];
    for &i in &ORDER[..own] {
        lengths[i] = b.take(3)? as u8;
    }
    let codes = Codes::new(&lengths)?;
    let (mut all, whole) = (Vec::new(), literals + distances);
    while all.len() < whole {
        let (value, n) = match codes.next(b)? {
            16 => (*all.last().ok_or_else(|| bad("nothing to repeat"))?, 3 + b.take(2)?),
            17 => (0, 3 + b.take(3)?),
            18 => (0, 11 + b.take(7)?),
            v => (v as u8, 1),
        };
        all.resize(all.len() + n, value);
    }
    if all.len() > whole {
        return Err(bad("too many code lengths"));
    }
    Ok((Codes::new(&all[..literals])?, Codes::new(&all[literals..])?))
}

/// What a zlib stream holds, which must be `size` bytes.
pub fn zlib(data: &[u8], size: usize) -> Result<Vec<u8>> {
    let head = data.get(..2).ok_or_else(|| bad("empty zlib stream"))?;
    if head[0] & 15 != 8 || head[1] & 32 != 0 || u16::from_be_bytes([head[0], head[1]]) % 31 != 0 {
        return Err(bad("not a zlib stream"));
    }
    let mut b = Bits { data: &data[2..], at: 0, held: 0, n: 0 };
    let mut out: Vec<u8> = Vec::with_capacity(size);
    loop {
        let last = b.take(1)? == 1;
        let (literals, distances) = match b.take(2)? {
            0 => {
                b.skip(b.n % 8)?;
                let (n, not) = (b.take(16)?, b.take(16)?);
                if n ^ not != 0xffff || out.len() + n > size {
                    return Err(bad("invalid stored block"));
                }
                // Back to the first byte that is not used.
                let at = b.at - b.n as usize / 8;
                out.extend_from_slice(b.data.get(at..at + n).ok_or_else(|| bad("compressed data ends early"))?);
                (b.at, b.held, b.n) = (at + n, 0, 0);
                if last {
                    break;
                }
                continue;
            }
            1 => {
                let mut lengths = [8; 288];
                lengths[144..256].fill(9);
                lengths[256..280].fill(7);
                (Codes::new(&lengths)?, Codes::new(&[5; 30])?)
            }
            2 => own_codes(&mut b)?,
            _ => return Err(bad("unknown block type")),
        };
        loop {
            let symbol = literals.next(&mut b)?;
            if symbol == 256 {
                break;
            }
            if let Ok(v) = u8::try_from(symbol) {
                if out.len() == size {
                    return Err(bad("more data than expected"));
                }
                out.push(v);
                continue;
            }
            let (base, extra) = length(symbol - 257).ok_or_else(|| bad("invalid length"))?;
            let n = base + b.take(extra)?;
            let (base, extra) = distance(distances.next(&mut b)?).ok_or_else(|| bad("invalid distance"))?;
            let back = base + b.take(extra)?;
            if back > out.len() || out.len() + n > size {
                return Err(bad("copy outside the data"));
            }
            let from = out.len() - back;
            if back >= n {
                out.extend_from_within(from..from + n);
            } else {
                (from..from + n).for_each(|i| out.push(out[i]));
            }
        }
        if last {
            break;
        }
    }
    b.skip(b.n % 8)?;
    let sum = [b.take(8)?, b.take(8)?, b.take(8)?, b.take(8)?].iter().fold(0, |s, &v| s << 8 | v as u32);
    if out.len() != size || sum != adler(&out) {
        return Err(bad("damaged zlib stream"));
    }
    Ok(out)
}
pub(super) fn adler(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    // So many sums fit before a remainder is needed.
    for part in data.chunks(5552) {
        for &v in part {
            a += u32::from(v);
            b += a;
        }
        (a, b) = (a % 65521, b % 65521);
    }
    b << 16 | a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lengths_and_distances_follow_the_standard() {
        assert_eq!([0, 7, 8, 12, 27, 28].map(|i| length(i).unwrap()), [(3, 0), (10, 0), (11, 1), (19, 2), (227, 5), (258, 0)]);
        assert_eq!([0, 3, 4, 7, 29].map(|i| distance(i).unwrap()), [(1, 0), (4, 0), (5, 1), (13, 2), (24577, 13)]);
        assert!(length(29).is_none() && distance(30).is_none());
    }
    /// Bits of a stream, lowest first. Codes go in from their highest bit.
    #[derive(Default)]
    struct Writer(Vec<bool>);
    impl Writer {
        fn number(&mut self, x: usize, n: usize) {
            self.0.extend((0..n).map(|i| x >> i & 1 == 1));
        }
        fn code(&mut self, x: usize, n: usize) {
            self.0.extend((0..n).rev().map(|i| x >> i & 1 == 1));
        }
        fn framed(&self, content: &[u8]) -> Vec<u8> {
            let mut z = vec![0x78, 0x01];
            z.extend(self.0.chunks(8).map(|b| b.iter().enumerate().fold(0, |v, (i, &b)| v | u8::from(b) << i)));
            z.extend(adler(content).to_be_bytes());
            z
        }
    }
    #[test]
    fn fixed_codes_and_copies_that_overlap() {
        // "ab", then ten bytes from two back.
        let mut w = Writer::default();
        w.number(1, 1);
        w.number(1, 2);
        w.code(0x30 + 97, 8);
        w.code(0x30 + 98, 8);
        w.code(264 - 256, 7);
        w.code(1, 5);
        w.code(0, 7);
        let z = w.framed(b"abababababab");
        assert_eq!(zlib(&z, 12).unwrap(), b"abababababab");
        assert!(zlib(&z, 11).is_err() && zlib(&z, 13).is_err() && zlib(&z[..5], 12).is_err());
        let mut wrong = z.clone();
        *wrong.last_mut().unwrap() ^= 1;
        assert!(zlib(&wrong, 12).is_err());
    }
}
