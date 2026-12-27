//! PNG (ISO/IEC 15948): all colour types and depths, interlaced or not. Transparent pixels are laid on white.
use super::{Image, bad, inflate, room};
use std::io::Result;

/// Start and step of the columns and rows of each interlace pass.
const PASSES: [[usize; 4]; 7] = [[0, 8, 0, 8], [4, 8, 0, 8], [0, 4, 4, 8], [2, 4, 0, 4], [0, 2, 2, 4], [1, 2, 0, 2], [0, 1, 1, 2]];

/// Undoes the filter of a row. `before` is the row above, `back` the bytes of a pixel.
fn unfilter(kind: u8, row: &mut [u8], before: &[u8], back: usize) -> Result<()> {
    if kind > 4 {
        return Err(bad("unknown PNG filter"));
    }
    for i in 0..row.len() {
        let (left, corner) = if i < back { (0, 0) } else { (row[i - back], before[i - back]) };
        let up = before[i];
        let guess = match kind {
            0 => return Ok(()),
            1 => left,
            2 => up,
            3 => ((u16::from(left) + u16::from(up)) / 2) as u8,
            _ => {
                let (a, b, c) = (i16::from(left), i16::from(up), i16::from(corner));
                let (from_a, from_b, from_c) = ((b - c).abs(), (a - c).abs(), (a + b - 2 * c).abs());
                if from_a <= from_b && from_a <= from_c {
                    left
                } else if from_b <= from_c {
                    up
                } else {
                    corner
                }
            }
        };
        row[i] = row[i].wrapping_add(guess);
    }
    Ok(())
}

pub fn decode(file: &[u8]) -> Result<Image> {
    let mut rest = file.strip_prefix(b"\x89PNG\r\n\x1a\n").ok_or_else(|| bad("not a PNG file"))?;
    let (mut head, mut palette, mut clear, mut data) = (None, &[][..], None, Vec::new());
    loop {
        let len = rest.first_chunk::<4>().map(|n| u32::from_be_bytes(*n) as usize);
        let chunk = len.and_then(|n| rest.get(4..n.checked_add(12)?)).ok_or_else(|| bad("PNG file ends early"))?;
        let (name, body) = (&chunk[..4], &chunk[4..chunk.len() - 4]);
        match name {
            b"IHDR" => head = body.first_chunk::<13>(),
            b"PLTE" => palette = body,
            b"tRNS" => clear = Some(body),
            b"IDAT" => data.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
        rest = &rest[chunk.len() + 4..];
    }
    let h = head.ok_or_else(|| bad("PNG file without a header"))?;
    let size = |at: usize| u32::from_be_bytes([h[at], h[at + 1], h[at + 2], h[at + 3]]) as usize;
    let (width, height, depth, kind, laced) = (size(0), size(4), usize::from(h[8]), h[9], h[12]);
    let bytes = room(width, height)?;
    let (parts, depths): (usize, &[usize]) = match kind {
        0 => (1, &[1, 2, 4, 8, 16]),
        2 => (3, &[8, 16]),
        3 => (1, &[1, 2, 4, 8]),
        4 => (2, &[8, 16]),
        6 => (4, &[8, 16]),
        _ => return Err(bad("unknown PNG colour type")),
    };
    if !depths.contains(&depth) || h[10] != 0 || h[11] != 0 || laced > 1 {
        return Err(bad("unsupported PNG format"));
    }
    let passes: &[[usize; 4]] = if laced == 1 { &PASSES } else { &[[0, 1, 0, 1]] };
    // Columns, rows and bytes of a row in each pass.
    let shapes: Vec<_> = passes
        .iter()
        .map(|&[x, dx, y, dy]| (width.saturating_sub(x).div_ceil(dx), height.saturating_sub(y).div_ceil(dy)))
        .map(|(w, h)| (w, if w == 0 { 0 } else { h }, (w * parts * depth).div_ceil(8)))
        .collect();
    let mut data = inflate::zlib(&data, shapes.iter().map(|s| s.1 * (1 + s.2)).sum())?;

    let mut rgb = vec![0; bytes];
    let back = (parts * depth).div_ceil(8);
    let most = (1u32 << depth.min(8)) - 1;
    // The one colour that is transparent.
    let key: Option<Vec<u16>> = clear.filter(|c| kind != 3 && c.len() == 2 * parts).map(|c| c.chunks(2).map(|v| u16::from_be_bytes([v[0], v[1]])).collect());
    let mut left = &mut data[..];
    for (&[x0, dx, y0, dy], &(w, h, len)) in passes.iter().zip(&shapes) {
        let mut before = vec![0; len];
        for y in 0..h {
            let (row, more) = std::mem::take(&mut left).split_at_mut(1 + len);
            left = more;
            let (filter, row) = row.split_at_mut(1);
            unfilter(filter[0], row, &before, back)?;
            before.copy_from_slice(row);
            let full = |i: usize| match depth {
                16 => u16::from_be_bytes([row[2 * i], row[2 * i + 1]]),
                8 => u16::from(row[i]),
                _ => u16::from(row[i * depth / 8] >> (8 - depth - i * depth % 8)) & most as u16,
            };
            // Eight bits of a sample.
            let sample = |i: usize| match depth {
                16 => row[2 * i],
                8 => row[i],
                _ => (u32::from(full(i)) * 255 / most) as u8,
            };
            for x in 0..w {
                let at = x * parts;
                let (colour, solid) = match kind {
                    0 => ([sample(at); 3], 255),
                    2 => ([sample(at), sample(at + 1), sample(at + 2)], 255),
                    3 => {
                        let i = usize::from(full(at));
                        let c = palette.get(3 * i..3 * i + 3).ok_or_else(|| bad("colour outside the palette"))?;
                        ([c[0], c[1], c[2]], clear.and_then(|a| a.get(i)).copied().unwrap_or(255))
                    }
                    4 => ([sample(at); 3], sample(at + 1)),
                    _ => ([sample(at), sample(at + 1), sample(at + 2)], sample(at + 3)),
                };
                let solid = if key.as_ref().is_some_and(|k| k.iter().enumerate().all(|(i, &k)| k == full(at + i))) { 0 } else { solid };
                let to = 3 * ((y0 + y * dy) * width + x0 + x * dx);
                let on_white = |c: u8| ((u32::from(c) * u32::from(solid) + 255 * (255 - u32::from(solid)) + 127) / 255) as u8;
                rgb[to..to + 3].copy_from_slice(&if solid == 255 { colour } else { colour.map(on_white) });
            }
        }
    }
    Ok(Image { width, height, rgb })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A PNG file whose data are stored, not compressed. `rows`: each with its filter byte.
    pub(crate) fn file(width: u32, height: u32, depth: u8, kind: u8, laced: u8, more: &[(&[u8; 4], &[u8])], rows: &[u8]) -> Vec<u8> {
        let mut z = vec![0x78, 0x01];
        let mut blocks = rows.chunks(0xffff).peekable();
        while let Some(b) = blocks.next() {
            z.push(u8::from(blocks.peek().is_none()));
            z.extend((b.len() as u16).to_le_bytes());
            z.extend((!(b.len() as u16)).to_le_bytes());
            z.extend(b);
        }
        z.extend(inflate::adler(rows).to_be_bytes());
        let mut head = [width.to_be_bytes(), height.to_be_bytes()].concat();
        head.extend([depth, kind, 0, 0, laced]);
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut put = |name: &[u8], body: &[u8]| {
            out.extend((body.len() as u32).to_be_bytes());
            out.extend(name);
            out.extend(body);
            out.extend([0; 4]);
        };
        put(b"IHDR", &head);
        more.iter().for_each(|(n, b)| put(*n, b));
        put(b"IDAT", &z);
        put(b"IEND", &[]);
        out
    }

    #[test]
    fn filters_come_undone() {
        // 10 20 / 13 26, a byte a pixel, with each filter in the second row.
        for (kind, row) in [(0, [13, 26]), (1, [13, 13]), (2, [3, 6]), (3, [8, 10]), (4, [3, 6])] {
            let f = file(2, 2, 8, 0, 0, &[], &[0, 10, 20, kind, row[0], row[1]]);
            assert_eq!(decode(&f).unwrap().rgb, [10, 10, 10, 20, 20, 20, 13, 13, 13, 26, 26, 26], "filter {kind}");
        }
        assert!(decode(&file(1, 1, 8, 0, 0, &[], &[5, 0])).is_err());
    }
    #[test]
    fn palettes_depths_and_transparency() {
        let p: (&[u8; 4], &[u8]) = (b"PLTE", &[1, 2, 3, 40, 50, 60]);
        assert_eq!(decode(&file(3, 1, 1, 3, 0, &[p], &[0, 0b0100_0000])).unwrap().rgb, [1, 2, 3, 40, 50, 60, 1, 2, 3]);
        assert!(decode(&file(1, 1, 2, 3, 0, &[p], &[0, 0b1100_0000])).is_err());
        assert_eq!(decode(&file(2, 1, 8, 4, 0, &[], &[0, 0, 0, 9, 255])).unwrap().rgb, [255, 255, 255, 9, 9, 9]);
        assert_eq!(decode(&file(1, 1, 16, 2, 0, &[], &[0, 1, 99, 2, 99, 3, 99])).unwrap().rgb, [1, 2, 3]);
        assert_eq!(decode(&file(2, 1, 4, 0, 0, &[(b"tRNS", &[0, 15])], &[0, 0xf1])).unwrap().rgb, [255, 255, 255, 17, 17, 17]);
    }
    #[test]
    fn interlaced_pixels_find_their_places() {
        let (w, h) = (5usize, 6usize);
        let mut rows = Vec::new();
        for [x, dx, y, dy] in PASSES {
            for y in (y..h).step_by(dy) {
                if x < w {
                    rows.push(0);
                    rows.extend((x..w).step_by(dx).map(|x| (y * w + x) as u8));
                }
            }
        }
        let want: Vec<u8> = (0..30).flat_map(|v| [v; 3]).collect();
        assert_eq!(decode(&file(5, 6, 8, 0, 1, &[], &rows)).unwrap().rgb, want);
    }
    #[test]
    fn broken_files_give_errors() {
        let f = file(2, 2, 8, 2, 0, &[], &[0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6]);
        assert!(decode(&f).is_ok());
        for n in 0..f.len() - 12 {
            assert!(decode(&f[..n]).is_err());
        }
        assert!(decode(&file(1 << 30, 1 << 30, 8, 2, 0, &[], &[])).is_err());
    }
}
