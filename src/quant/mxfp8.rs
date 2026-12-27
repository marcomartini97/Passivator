//! MXFP8 as Basalt packs it: four power-of-two scales (UE8M0), then 128 E4M3 codes, 32 for each scale.

/// The value of an E4M3 code.
pub fn e4m3(code: u8) -> f32 {
    let (e, m) = ((code >> 3) & 15, f32::from(code & 7));
    let v = match (e, code & 7) {
        (15, 7) => f32::NAN,
        (0, _) => m / 512.0,
        _ => (1.0 + m / 8.0) * 2f32.powi(i32::from(e) - 7),
    };
    if code & 0x80 == 0 { v } else { -v }
}

/// The scale of a UE8M0 code.
pub fn power(code: u8) -> f32 {
    if code == 255 { f32::NAN } else { 2f64.powi(i32::from(code) - 127) as f32 }
}

/// The values of whole blocks of 132 bytes. A partial block at the end is left out.
pub fn decode(src: &[u8]) -> Vec<f32> {
    let blocks = src.as_chunks::<132>().0;
    let mut out = Vec::with_capacity(128 * blocks.len());
    for b in blocks {
        for (scale, codes) in b[..4].iter().zip(b[4..].as_chunks::<32>().0) {
            let s = power(*scale);
            out.extend(codes.iter().map(|&c| e4m3(c) * s));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_codes_and_scales() {
        assert_eq!(e4m3(0x38), 1.0);
        assert_eq!(e4m3(0x7e), 448.0);
        assert_eq!(e4m3(0x81), -1.0 / 512.0);
        assert!(e4m3(0x7f).is_nan());
        let mut b = vec![127, 128, 126, 127];
        b.extend([0x38u8; 128]);
        let v = decode(&b);
        assert_eq!((v.len(), v[0], v[32], v[64], v[127]), (128, 1.0, 2.0, 0.5, 1.0));
        // Every finite code is exact in BF16.
        for c in (0..=255u8).filter(|c| c & 0x7f != 0x7f) {
            assert_eq!(e4m3(c).to_bits() & 0xffff, 0);
        }
    }
}
