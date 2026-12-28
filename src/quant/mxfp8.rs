//! MXFP8 as Basalt packs it: four power-of-two scales (UE8M0), then 128 E4M3 codes, 32 for each scale.

/// The value of an E4M3 code.
#[inline(always)]
pub fn e4m3(code: u8) -> f32 {
    let (sign, rest) = (u32::from(code & 0x80) << 24, u32::from(code & 0x7f));
    // Its exponent and digits are those of a float that is 2^120 times smaller, also where the exponent is 0. Without
    // branches, a loop over codes becomes vector instructions.
    let v = f32::from_bits(rest << 20) * f32::from_bits((120 + 127) << 23);
    f32::from_bits((if rest == 0x7f { f32::NAN } else { v }).to_bits() | sign)
}

/// The scale of a UE8M0 code.
#[inline(always)]
pub fn power(code: u8) -> f32 {
    // The exponent of a float, but for the smallest, which is below the normal numbers.
    f32::from_bits(match code {
        0 => 1 << 22,
        255 => 0x7fc0_0000,
        _ => u32::from(code) << 23,
    })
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
    fn every_code_has_its_value() {
        for c in 0..=255u8 {
            let (e, m) = (i32::from(c >> 3 & 15), f64::from(c & 7));
            let v = if e == 0 { m / 512.0 } else { (1.0 + m / 8.0) * 2f64.powi(e - 7) };
            let v = if c & 0x7f == 0x7f { f64::NAN } else if c < 128 { v } else { -v };
            assert!(f64::from(e4m3(c)) == v && e4m3(c).is_sign_negative() == (c > 127) || v.is_nan() && e4m3(c).is_nan(), "{c:#x}");
        }
    }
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
