//! Encoder of Q8_0, for weights made smaller at load.
use super::half;

/// Q8_0: blocks of 32 with one scale, codes -127..=127.
pub fn q8_0(x: &[f32], out: &mut [u8]) {
    assert!(x.len().is_multiple_of(32) && out.len() == x.len() / 32 * 34);
    for (x, b) in x
        .as_chunks::<32>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<34>().0)
    {
        let d = x.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        b[..2].copy_from_slice(&half::from_f32(d).to_le_bytes());
        for (b, v) in b[2..].iter_mut().zip(x) {
            *b = (v * inv).round() as i8 as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::quant::dequantize_q8_0_block;

    #[test]
    fn encoded_values_decode_within_half_a_step() {
        let mut x = [0f32; 96];
        for (i, v) in x[32..].iter_mut().enumerate() {
            *v = (i as f32 * 0.7).sin() * (1 + i / 32) as f32;
        }
        let mut b = [0u8; 3 * 34];
        q8_0(&x, &mut b);
        for (x, b) in x.as_chunks::<32>().0.iter().zip(b.as_chunks::<34>().0) {
            let mut y = [0f32; 32];
            dequantize_q8_0_block(b, &mut y);
            let step = x.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
            for (x, y) in x.iter().zip(&y) {
                // The stored scale is rounded to 11 bits, which moves a code of 127 by up to 1/16 step.
                assert!((x - y).abs() <= 0.57 * step, "{x} became {y}, step {step}");
            }
        }
    }
}
