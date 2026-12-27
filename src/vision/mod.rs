//! Images as input: files to pixels here, pixels to rows of a text model in the encoder.
pub mod encoder;
pub mod inflate;
pub mod jpeg;
pub mod png;
pub mod resize;
pub mod view;

use std::io::{self, Result};

fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}
/// Pixels of the largest image that is decoded.
const MOST: usize = 1 << 27;

/// Rows of red, green and blue bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}
impl Image {
    /// A PNG or JPEG file.
    pub fn decode(file: &[u8]) -> Result<Self> {
        match file {
            [0x89, b'P', b'N', b'G', ..] => png::decode(file),
            [0xff, 0xd8, ..] => jpeg::decode(file),
            _ => Err(bad("not a PNG or JPEG image")),
        }
    }
    /// The pixels in the order that `from` gives: the place in this image of each one of the new image.
    fn moved(&self, width: usize, height: usize, from: impl Fn(usize, usize) -> (usize, usize)) -> Self {
        let mut rgb = Vec::with_capacity(self.rgb.len());
        for y in 0..height {
            for x in 0..width {
                let (x, y) = from(x, y);
                rgb.extend_from_slice(&self.rgb[3 * (y * self.width + x)..][..3]);
            }
        }
        Self { width, height, rgb }
    }
    /// Upright, given the orientation that a camera noted (1 to 8 in EXIF).
    fn upright(self, orientation: u16) -> Self {
        let (w, h) = (self.width, self.height);
        match orientation {
            2 => self.moved(w, h, |x, y| (w - 1 - x, y)),
            3 => self.moved(w, h, |x, y| (w - 1 - x, h - 1 - y)),
            4 => self.moved(w, h, |x, y| (x, h - 1 - y)),
            5 => self.moved(h, w, |x, y| (y, x)),
            6 => self.moved(h, w, |x, y| (y, h - 1 - x)),
            7 => self.moved(h, w, |x, y| (w - 1 - y, h - 1 - x)),
            8 => self.moved(h, w, |x, y| (w - 1 - y, x)),
            _ => self,
        }
    }
}
/// The bytes of three values a pixel, if so many pixels are allowed.
fn room(width: usize, height: usize) -> Result<usize> {
    let n = width.checked_mul(height).filter(|&n| n > 0 && n <= MOST);
    n.map(|n| 3 * n).ok_or_else(|| bad("empty or too large image"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cameras_can_be_held_in_eight_ways() {
        // Two columns, three rows, numbered from the top left.
        let of = |width, height, n: &[u8]| Image { width, height, rgb: n.iter().flat_map(|&v| [v; 3]).collect() };
        let x = of(2, 3, &[0, 1, 2, 3, 4, 5]);
        let turned = |o| x.clone().upright(o);
        assert_eq!(turned(1), x);
        assert_eq!(turned(2), of(2, 3, &[1, 0, 3, 2, 5, 4]));
        assert_eq!(turned(3), of(2, 3, &[5, 4, 3, 2, 1, 0]));
        assert_eq!(turned(4), of(2, 3, &[4, 5, 2, 3, 0, 1]));
        assert_eq!(turned(5), of(3, 2, &[0, 2, 4, 1, 3, 5]));
        assert_eq!(turned(6), of(3, 2, &[4, 2, 0, 5, 3, 1]));
        assert_eq!(turned(7), of(3, 2, &[5, 3, 1, 4, 2, 0]));
        assert_eq!(turned(8), of(3, 2, &[1, 3, 5, 0, 2, 4]));
    }
}
pub(crate) mod patches;
