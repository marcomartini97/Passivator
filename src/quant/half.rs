//! IEEE 754 binary16.
pub use crate::cpu::quant::f16_to_f32 as to_f32;

/// The nearest half, ties to even.
pub fn from_f64(v: f64) -> u16 {
    let sign = ((v.to_bits() >> 48) & 0x8000) as u16;
    let a = v.abs();
    if a.is_nan() {
        return sign | 0x7e00;
    }
    // Halfway between the largest half and the next power of two.
    if a >= 65520.0 {
        return sign | 0x7c00;
    }
    const TINY: f64 = 1.0 / 16384.0;
    // A mantissa rounded up to the next power of two carries into the exponent, also from the subnormals.
    if a < TINY {
        return sign | (a * 16_777_216.0).round_ties_even() as u16;
    }
    let e = (a.to_bits() >> 52) as i32 - 1023;
    let m = (a * 2f64.powi(10 - e)).round_ties_even() as u16;
    sign | ((((e + 15) as u16) << 10) + (m - 1024))
}

/// The nearest half, ties to even. A double holds every float, so nothing is rounded twice.
pub fn from_f32(v: f32) -> u16 {
    from_f64(v.into())
}

/// Half `i` of little-endian `bytes`.
#[inline]
pub fn read(bytes: &[u8], i: usize) -> f32 {
    to_f32(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_half_survives_and_midpoints_go_to_even() {
        for h in 0..=u16::MAX {
            let v = to_f32(h);
            if v.is_nan() {
                assert!(to_f32(from_f32(v)).is_nan());
                continue;
            }
            assert_eq!(from_f32(v), h);
            if h & 0x7fff < 0x7bff {
                let mid = (f64::from(v) + f64::from(to_f32(h + 1))) / 2.0;
                assert_eq!(from_f64(mid), h + (h & 1), "above {h:04x}");
                assert_eq!(from_f64(mid * (1.0 + 1e-15)), h + 1);
                assert_eq!(from_f64(mid * (1.0 - 1e-15)), h);
            }
        }
        assert_eq!(
            [65519.9, 65520.0, -1e300].map(from_f64),
            [0x7bff, 0x7c00, 0xfc00]
        );
    }
}
