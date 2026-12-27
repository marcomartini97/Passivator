//! JPEG (ITU-T T.81) with Huffman codes and eight bits a sample, baseline or progressive.
use super::{Image, bad, room};
use crate::sys::parallel;
use std::{f32::consts::PI, io::Result};

/// Place in a block of the `i`-th coefficient of the file: along the diagonals, up and down in turn.
const fn zigzag() -> [u8; 64] {
    let (mut out, mut i, mut d) = ([0; 64], 0, 0);
    while d < 15 {
        let mut k = 0;
        while k <= d {
            let (row, col) = if d % 2 == 0 { (d - k, k) } else { (k, d - k) };
            if row < 8 && col < 8 {
                out[i] = (row * 8 + col) as u8;
                i += 1;
            }
            k += 1;
        }
        d += 1;
    }
    out
}
const ZIGZAG: [u8; 64] = zigzag();

/// Length and symbol of the code that each 16 bits begin with. Length zero: none.
struct Codes(Vec<(u8, u8)>);
impl Codes {
    /// `counts`: codes of each length from one bit on.
    fn new(counts: &[u8], symbols: &[u8]) -> Result<Self> {
        let mut table = Vec::with_capacity(1 << 16);
        let mut symbols = symbols.iter();
        for (len, &n) in (1u8..).zip(counts) {
            for &s in symbols.by_ref().take(usize::from(n)) {
                table.resize(table.len() + (1 << (16 - len)), (len, s));
            }
        }
        if table.len() > 1 << 16 {
            return Err(bad("too many JPEG codes"));
        }
        table.resize(1 << 16, (0, 0));
        Ok(Self(table))
    }
}

/// The bits between two markers. After the end come zeros, so a file that was cut gives the part it has.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    held: u64,
    n: u32,
}
impl Bits<'_> {
    fn fill(&mut self) {
        while self.n <= 48 {
            let byte = match self.data[self.at.min(self.data.len())..] {
                [0xff, 0, ..] => {
                    self.at += 2;
                    0xff
                }
                [0xff, ..] | [] => 0,
                [b, ..] => {
                    self.at += 1;
                    b
                }
            };
            self.held = self.held << 8 | u64::from(byte);
            self.n += 8;
        }
    }
    fn take(&mut self, n: u32) -> i32 {
        self.fill();
        self.n -= n;
        (self.held >> self.n & ((1 << n) - 1)) as i32
    }
    fn symbol(&mut self, c: &Codes) -> Result<u8> {
        self.fill();
        let (len, symbol) = c.0[(self.held >> (self.n - 16) & 0xffff) as usize];
        if len == 0 {
            return Err(bad("unknown JPEG code"));
        }
        self.n -= u32::from(len);
        Ok(symbol)
    }
    /// A number of `n` bits. Those that begin with zero are negative.
    fn number(&mut self, n: u32) -> i32 {
        let x = self.take(n);
        if n > 0 && x < 1 << (n - 1) { x - (1 << n) + 1 } else { x }
    }
    /// Goes behind the next restart marker.
    fn restart(&mut self) {
        let mut at = self.at;
        while let Some(pair) = self.data.get(at..at + 2) {
            if pair[0] == 0xff && (0xd0..0xd8).contains(&pair[1]) {
                self.at = at + 2;
                break;
            }
            at += 1;
        }
        (self.held, self.n) = (0, 0);
    }
}

struct Component {
    id: u8,
    /// Blocks of one unit of an interleaved scan, across and down.
    across: usize,
    down: usize,
    table: usize,
    /// Blocks that the image needs, and that there are.
    used: (usize, usize),
    held: (usize, usize),
    blocks: Vec<[i16; 64]>,
}

/// Which coefficients a scan brings, and which bits of them.
#[derive(Clone, Copy)]
struct Band {
    from: usize,
    to: usize,
    /// Whether earlier scans brought the higher bits.
    later: bool,
    shift: u32,
}
impl Band {
    fn block(&self, b: &mut Bits, dc: Option<&Codes>, ac: Option<&Codes>, before: &mut i32, skip: &mut u32, x: &mut [i16; 64]) -> Result<()> {
        let none = || bad("JPEG scan without its codes");
        let mut k = self.from;
        if k == 0 {
            if self.later {
                x[0] |= (b.take(1) << self.shift) as i16;
            } else {
                let n = u32::from(b.symbol(dc.ok_or_else(none)?)?);
                if n > 15 {
                    return Err(bad("invalid JPEG coefficient"));
                }
                *before = before.wrapping_add(b.number(n));
                x[0] = (*before << self.shift) as i16;
            }
            k = 1;
        }
        if k > self.to {
            return Ok(());
        }
        if self.later {
            return self.refine(b, ac.ok_or_else(none)?, skip, x);
        }
        if *skip > 0 {
            *skip -= 1;
            return Ok(());
        }
        let ac = ac.ok_or_else(none)?;
        while k <= self.to {
            let s = b.symbol(ac)?;
            let (run, n) = (usize::from(s >> 4), u32::from(s & 15));
            if n == 0 && run < 15 {
                // This block is over, and so many more.
                *skip = (1 << run) - 1 + b.take(run as u32) as u32;
                break;
            }
            k += run;
            if n > 0 {
                let at = ZIGZAG.get(k).ok_or_else(|| bad("too many JPEG coefficients"))?;
                x[usize::from(*at)] = (b.number(n) << self.shift) as i16;
            }
            k += 1;
        }
        Ok(())
    }
    /// One more bit of the coefficients that are not zero, and those that become so.
    fn refine(&self, b: &mut Bits, ac: &Codes, skip: &mut u32, x: &mut [i16; 64]) -> Result<()> {
        let one = 1i16 << self.shift;
        let more = |b: &mut Bits, v: &mut i16| {
            if b.take(1) == 1 && v.unsigned_abs() & one as u16 == 0 {
                *v += one * v.signum();
            }
        };
        let mut k = self.from.max(1);
        while k <= self.to && *skip == 0 {
            let s = b.symbol(ac)?;
            let mut zeros = s >> 4;
            let new = match s & 15 {
                0 if zeros < 15 => {
                    *skip = (1 << zeros) + b.take(u32::from(zeros)) as u32;
                    break;
                }
                0 => 0,
                _ if b.take(1) == 1 => one,
                _ => -one,
            };
            while k <= self.to {
                let v = &mut x[usize::from(ZIGZAG[k])];
                k += 1;
                if *v != 0 {
                    more(b, v);
                } else if zeros == 0 {
                    *v = new;
                    break;
                } else {
                    zeros -= 1;
                }
            }
        }
        if *skip > 0 {
            for &at in &ZIGZAG[k..=self.to.max(k - 1)] {
                let v = &mut x[usize::from(at)];
                if *v != 0 {
                    more(b, v);
                }
            }
            *skip -= 1;
        }
        Ok(())
    }
}

struct Frame {
    width: usize,
    height: usize,
    progressive: bool,
    /// The most blocks that a component has in a unit.
    most: (usize, usize),
    parts: Vec<Component>,
}
impl Frame {
    fn new(body: &[u8], progressive: bool) -> Result<Self> {
        let short = || bad("invalid JPEG frame");
        let &[depth, h1, h0, w1, w0, count, ref rest @ ..] = body else { return Err(short()) };
        let (width, height) = (usize::from(u16::from_be_bytes([w1, w0])), usize::from(u16::from_be_bytes([h1, h0])));
        room(width, height)?;
        if depth != 8 || !matches!(count, 1 | 3 | 4) || rest.len() < 3 * usize::from(count) {
            return Err(bad("unsupported JPEG format"));
        }
        let of: Vec<[u8; 3]> = rest.as_chunks().0[..usize::from(count)].to_vec();
        let sizes = of.iter().map(|c| (usize::from(c[1] >> 4), usize::from(c[1] & 15)));
        if sizes.clone().any(|(a, b)| !(1..=4).contains(&a) || !(1..=4).contains(&b)) || of.iter().any(|c| c[2] > 3) {
            return Err(short());
        }
        let most = sizes.clone().fold((1, 1), |m, s| (m.0.max(s.0), m.1.max(s.1)));
        let units = (width.div_ceil(8 * most.0), height.div_ceil(8 * most.1));
        let parts = of.iter().zip(sizes).map(|(c, (across, down))| {
            let held = (units.0 * across, units.1 * down);
            let used = ((width * across).div_ceil(8 * most.0), (height * down).div_ceil(8 * most.1));
            Component { id: c[0], across, down, table: usize::from(c[2]), used, held, blocks: vec![[0; 64]; held.0 * held.1] }
        });
        Ok(Self { width, height, progressive, most, parts: parts.collect() })
    }
    /// Reads a scan. The bytes of its codes.
    fn scan(&mut self, head: &[u8], data: &[u8], codes: &[[Option<Codes>; 4]; 2], every: usize) -> Result<usize> {
        let wrong = || bad("invalid JPEG scan");
        let n = usize::from(*head.first().ok_or_else(wrong)?);
        if !(1..=4).contains(&n) || head.len() != 4 + 2 * n {
            return Err(wrong());
        }
        let mut on = Vec::new();
        for c in head[1..1 + 2 * n].as_chunks::<2>().0 {
            let i = self.parts.iter().position(|p| p.id == c[0]).ok_or_else(wrong)?;
            let of = |kind: usize, k: u8| codes[kind].get(usize::from(k)).and_then(|c| c.as_ref());
            on.push((i, of(0, c[1] >> 4), of(1, c[1] & 15)));
        }
        let [from, to, bits] = [head[1 + 2 * n], head[2 + 2 * n], head[3 + 2 * n]];
        let band = if self.progressive {
            Band { from: usize::from(from), to: usize::from(to), later: bits >> 4 != 0, shift: u32::from(bits & 15) }
        } else {
            Band { from: 0, to: 63, later: false, shift: 0 }
        };
        if band.from > band.to || band.to > 63 || band.shift > 13 || self.progressive && band.from == 0 && band.to > 0 || band.from > 0 && n > 1 {
            return Err(wrong());
        }
        // A scan of one component has only the blocks that the image needs.
        let units = if n == 1 { self.parts[on[0].0].used } else { (self.parts[0].held.0 / self.parts[0].across, self.parts[0].held.1 / self.parts[0].down) };
        let mut b = Bits { data, at: 0, held: 0, n: 0 };
        let (mut before, mut skip) = ([0; 4], 0);
        for unit in 0..units.0 * units.1 {
            if every > 0 && unit > 0 && unit % every == 0 {
                b.restart();
                (before, skip) = ([0; 4], 0);
            }
            let (x, y) = (unit % units.0, unit / units.0);
            for (&(i, dc, ac), before) in on.iter().zip(&mut before) {
                let p = &mut self.parts[i];
                let (across, down) = if n == 1 { (1, 1) } else { (p.across, p.down) };
                for j in 0..across * down {
                    let at = (y * down + j / across) * p.held.0 + x * across + j % across;
                    band.block(&mut b, dc, ac, before, &mut skip, &mut p.blocks[at])?;
                }
            }
        }
        Ok(b.at)
    }
}

/// The samples of a component, `held.0 * 8` a row.
fn samples(p: &Component, table: &[f32; 64]) -> Vec<u8> {
    // wave[x][u]: what frequency `u` gives at place `x`.
    let wave: [[f32; 8]; 8] = std::array::from_fn(|x| {
        std::array::from_fn(|u| if u == 0 { 0.125f32.sqrt() } else { 0.5 * ((2 * x + 1) as f32 * u as f32 * PI / 16.).cos() })
    });
    let width = p.held.0 * 8;
    let mut out = vec![0; width * p.held.1 * 8];
    parallel::chunks(&mut out, width * 8, |row, out| {
        for (i, block) in p.blocks[row * p.held.0..][..p.held.0].iter().enumerate() {
            let byte = |v: f32| (v + 128.5) as u8;
            if block[1..].iter().all(|&c| c == 0) {
                let v = byte(f32::from(block[0]) * table[0] / 8.);
                (0..8).for_each(|y| out[y * width + 8 * i..][..8].fill(v));
                continue;
            }
            // Down the columns, then along the rows.
            let mut half = [[0f32; 8]; 8];
            for v in 0..8 {
                let line: [f32; 8] = std::array::from_fn(|u| f32::from(block[8 * v + u]) * table[8 * v + u]);
                if line == [0.; 8] {
                    continue;
                }
                for (y, half) in half.iter_mut().enumerate() {
                    half.iter_mut().zip(&line).for_each(|(h, l)| *h += wave[y][v] * l);
                }
            }
            for (y, half) in half.iter().enumerate() {
                for (x, o) in out[y * width + 8 * i..][..8].iter_mut().enumerate() {
                    *o = byte(half.iter().zip(&wave[x]).map(|(a, b)| a * b).sum());
                }
            }
        }
    });
    out
}
/// Where sample `i` of the full size lies among `n` samples that are `times` as wide: the first of two, and the weight of the
/// second in parts of `2 * times`.
fn between(i: usize, times: usize, n: usize) -> (usize, usize) {
    let at = (2 * i + 1).saturating_sub(times);
    let (first, part) = (at / (2 * times), at % (2 * times));
    if first + 1 < n { (first, part) } else { (n - 1, 0) }
}

fn image(f: &Frame, tables: &[[f32; 64]; 4], transform: Option<u8>) -> Image {
    let planes: Vec<Vec<u8>> = f.parts.iter().map(|p| samples(p, &tables[p.table])).collect();
    let mut rgb = vec![0; 3 * f.width * f.height];
    let named: Vec<u8> = f.parts.iter().map(|p| p.id).collect();
    let luma = match transform {
        Some(t) => t != 0,
        None => named != *b"RGB" && named.len() == 3,
    };
    // For each component, the two columns of every pixel.
    let sizes: Vec<(usize, usize)> = f.parts.iter().map(|p| ((f.width * p.across).div_ceil(f.most.0), (f.height * p.down).div_ceil(f.most.1))).collect();
    let whole = |a: usize, most: usize| most.is_multiple_of(a).then_some(most / a);
    let columns: Vec<Vec<(usize, usize)>> = f
        .parts
        .iter()
        .zip(&sizes)
        .map(|(p, s)| (0..f.width).map(|x| whole(p.across, f.most.0).map_or((x * p.across / f.most.0, 0), |t| between(x, t, s.0))).collect())
        .collect();
    parallel::chunks(&mut rgb, 3 * f.width, |y, out| {
        let mut lines = vec![vec![0u8; f.width]; planes.len()];
        for (i, line) in lines.iter_mut().enumerate() {
            let (p, stride) = (&f.parts[i], f.parts[i].held.0 * 8);
            let times = (whole(p.across, f.most.0).unwrap_or(1), whole(p.down, f.most.1).unwrap_or(1));
            let (row, low) = whole(p.down, f.most.1).map_or((y * p.down / f.most.1, 0), |t| between(y, t, sizes[i].1));
            let (a, b) = (&planes[i][row * stride..], &planes[i][(row + usize::from(low > 0)) * stride..]);
            if times == (1, 1) && low == 0 && p.across == f.most.0 {
                line.copy_from_slice(&a[..f.width]);
                continue;
            }
            let (tx, ty) = (2 * times.0, 2 * times.1);
            for (o, &(x, part)) in line.iter_mut().zip(&columns[i]) {
                let mix = |x: usize| usize::from(a[x]) * (ty - low) + usize::from(b[x]) * low;
                let next = x + usize::from(part > 0);
                *o = ((mix(x) * (tx - part) + mix(next) * part + tx * ty / 2) / (tx * ty)) as u8;
            }
        }
        for (x, out) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let v = |i: usize| f32::from(lines[i][x]);
            let mut c = match lines.len() {
                1 => [lines[0][x]; 3],
                _ if luma => {
                    let (y, b, r) = (v(0) + 0.5, v(1) - 128., v(2) - 128.);
                    [(y + 1.402 * r) as u8, (y - 0.344_136_3 * b - 0.714_136_3 * r) as u8, (y + 1.772 * b) as u8]
                }
                _ => [lines[0][x], lines[1][x], lines[2][x]],
            };
            if let Some(black) = lines.get(3) {
                // Inks are stored as what they leave of the light. With a transform, the colours are that way already.
                let k = u32::from(black[x]);
                c = c.map(|c| (u32::from(if luma { 255 - c } else { c }) * k / 255) as u8);
            }
            *out = c;
        }
    });
    Image { width: f.width, height: f.height, rgb }
}

/// The orientation in an EXIF segment.
fn orientation(body: &[u8]) -> Option<u16> {
    let t = body.strip_prefix(b"Exif\0\0")?;
    let big = t.starts_with(b"MM");
    let short = |at: usize| t.get(at..at + 2).map(|b| if big { u16::from_be_bytes([b[0], b[1]]) } else { u16::from_le_bytes([b[0], b[1]]) });
    let (a, b) = (usize::from(short(4)?), usize::from(short(6)?));
    let first = if big { a << 16 | b } else { b << 16 | a };
    let mut entries = (0..usize::from(short(first)?)).map(|i| first + 2 + 12 * i);
    entries.find(|&e| short(e) == Some(0x112)).and_then(|e| short(e + 8))
}

pub fn decode(file: &[u8]) -> Result<Image> {
    let early = || bad("JPEG file ends early");
    let mut tables = [[1f32; 64]; 4];
    let mut codes: [[Option<Codes>; 4]; 2] = Default::default();
    let (mut frame, mut every, mut turned, mut transform) = (None::<Frame>, 0, 1, None);
    let (mut at, mut scans) = (2, 0);
    loop {
        // A file that was cut after a scan still shows something.
        let Some(next) = file.get(at..).and_then(|f| f.windows(2).position(|w| w[0] == 0xff && !matches!(w[1], 0 | 0xff | 0xd0..=0xd7))) else {
            break;
        };
        at += next + 2;
        let kind = file[at - 1];
        if kind == 0xd9 {
            break;
        }
        let len = file.get(at..at + 2).map(|n| usize::from(u16::from_be_bytes([n[0], n[1]]))).ok_or_else(early)?;
        let body = file.get(at + 2..at + len).ok_or_else(early)?;
        at += len;
        match kind {
            0xc0..=0xc2 if frame.is_none() => frame = Some(Frame::new(body, kind == 0xc2)?),
            0xc4 => {
                let mut rest = body;
                while let [which, more @ ..] = rest {
                    let counts = more.get(..16).ok_or_else(early)?;
                    let n = counts.iter().map(|&n| usize::from(n)).sum::<usize>();
                    let symbols = more.get(16..16 + n).ok_or_else(early)?;
                    let place = codes.get_mut(usize::from(which >> 4)).and_then(|c| c.get_mut(usize::from(which & 15)));
                    *place.ok_or_else(|| bad("invalid JPEG codes"))? = Some(Codes::new(counts, symbols)?);
                    rest = &more[16 + n..];
                }
            }
            0xdb => {
                let mut rest = body;
                while let [which, more @ ..] = rest {
                    let each = 1 + usize::from(which >> 4 != 0);
                    let values = more.get(..64 * each).ok_or_else(early)?;
                    let table = tables.get_mut(usize::from(which & 15)).ok_or_else(|| bad("invalid JPEG table"))?;
                    for (v, &to) in values.chunks(each).zip(&ZIGZAG) {
                        table[usize::from(to)] = v.iter().fold(0., |x, &b| x * 256. + f32::from(b));
                    }
                    rest = &more[64 * each..];
                }
            }
            0xdd => every = body.first_chunk().map_or(0, |n| usize::from(u16::from_be_bytes(*n))),
            0xe1 => turned = orientation(body).unwrap_or(turned),
            0xee if body.starts_with(b"Adobe") => transform = body.get(11).copied(),
            0xda => {
                scans += 1;
                // Real files have a dozen. Each costs a pass over the image, however short it is.
                if scans > 100 {
                    return Err(bad("too many JPEG scans"));
                }
                let f = frame.as_mut().ok_or_else(|| bad("JPEG scan without a frame"))?;
                at += f.scan(body, &file[at..], &codes, every)?;
            }
            0xc0..=0xcf => return Err(bad("unsupported kind of JPEG")),
            _ => {}
        }
    }
    let f = frame.filter(|_| scans > 0).ok_or_else(|| bad("JPEG file without an image"))?;
    Ok(image(&f, &tables, transform).upright(turned))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coefficients_go_along_the_diagonals() {
        assert_eq!(ZIGZAG[..10], [0, 1, 8, 16, 9, 2, 3, 10, 17, 24]);
        assert_eq!(ZIGZAG[60..], [47, 55, 62, 63]);
        let mut all = ZIGZAG;
        all.sort_unstable();
        assert!(all.iter().enumerate().all(|(i, &v)| i == usize::from(v)));
    }
    fn segment(kind: u8, body: &[u8]) -> Vec<u8> {
        [&[0xff, kind][..], &(body.len() as u16 + 2).to_be_bytes(), body].concat()
    }
    /// A grey image of one block. Codes: one bit for "a number of `n` bits" and for "the rest is zero".
    fn grey(n: u8, bits: &[u8], more: &[u8]) -> Vec<u8> {
        let mut one = [0; 17];
        one[0] = 1;
        let codes = |which: u8, symbol: u8| segment(0xc4, &[&[which][..], &one[..16], &[symbol]].concat());
        let mut table = vec![0];
        table.extend([8; 64]);
        let parts = [&[0xff, 0xd8][..], more, &segment(0xdb, &table), &segment(0xc0, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0])];
        let mut f = parts.concat();
        f.extend([codes(0, n), codes(0x10, 0), segment(0xda, &[1, 1, 0, 0, 63, 0])].concat());
        f.extend(bits);
        f.extend([0xff, 0xd9]);
        f
    }
    #[test]
    fn a_flat_block() {
        // "0" for five bits, then 10100 = 20, then "0" for the end.
        let f = grey(5, &[0b0101_0001], &[]);
        let x = decode(&f).unwrap();
        assert_eq!((x.width, x.height), (8, 8));
        assert!(x.rgb.iter().all(|&v| v == 148));
        // The number 01011 = -20.
        assert!(decode(&grey(5, &[0b0010_1101], &[])).unwrap().rgb.iter().all(|&v| v == 108));
        for n in 0..f.len() - 4 {
            let _ = decode(&f[..n]);
        }
    }
    #[test]
    fn upsampling_keeps_the_centres() {
        // Two samples for four pixels: 3/4 and 1/4 between them, and the edges as they are.
        assert_eq!([0, 1, 2, 3].map(|x| between(x, 2, 2)), [(0, 0), (0, 1), (0, 3), (1, 0)]);
        assert_eq!([0, 1, 2].map(|x| between(x, 1, 3)), [(0, 0), (1, 0), (2, 0)]);
    }
    #[test]
    fn exif_in_both_byte_orders() {
        let little = b"Exif\0\0II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0";
        let big = b"Exif\0\0MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x08\0\0";
        assert_eq!((orientation(little), orientation(big), orientation(b"Exif\0\0II")), (Some(6), Some(8), None));
    }
}
