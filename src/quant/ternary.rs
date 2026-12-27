//! The ternary GGUF types TQ1_0, TQ2_0 and PTQ1_0: 256 weights a block, or 128 in the last, each -1, 0 or 1 times one half-float step.
use super::half;

pub const BLOCK: usize = 256;
pub const TQ1_BYTES: usize = 54;
pub const TQ2_BYTES: usize = 66;

/// The digits of a byte that holds five of them as a fraction of 256 in base three, the first one leading.
const DIGITS: [[i8; 5]; 256] = {
    let (mut table, mut byte) = ([[0; 5]; 256], 0);
    while byte < 256 {
        let (mut rest, mut k) = (byte, 0);
        while k < 5 {
            table[byte][k] = (rest * 3 / 256) as i8 - 1;
            rest = rest * 3 % 256;
            k += 1;
        }
        byte += 1;
    }
    table
};

/// The byte, digit and place of weight `i` of a TQ1_0 block. Runs of 32, 32 and 16 bytes hold neighbouring weights in
/// the same digit; the last four bytes hold 16 weights in four digits.
const fn place(i: usize) -> (usize, usize) {
    match i {
        0..160 => (i % 32, i / 32),
        160..240 => (32 + (i - 160) % 16, (i - 160) / 16),
        _ => (48 + (i - 240) % 4, (i - 240) / 4),
    }
}

pub fn tq1_0(src: &[u8; TQ1_BYTES], out: &mut [f32; BLOCK]) {
    let step = half::read(&src[52..], 0);
    for (i, o) in out.iter_mut().enumerate() {
        let (byte, digit) = place(i);
        *o = f32::from(DIGITS[usize::from(src[byte])][digit]) * step;
    }
}

/// 24 bytes with five digits each, in runs of 16 and 8 bytes, then two with four.
pub fn ptq1_0(src: &[u8; 28], out: &mut [f32; 128]) {
    let step = half::read(&src[26..], 0);
    for (i, o) in out.iter_mut().enumerate() {
        let (byte, digit) = match i {
            0..80 => (i % 16, i / 16),
            80..120 => (16 + i % 8, (i - 80) / 8),
            _ => (24 + i % 2, (i - 120) / 2),
        };
        *o = f32::from(DIGITS[usize::from(src[byte])][digit]) * step;
    }
}

pub fn tq2_0(src: &[u8; TQ2_BYTES], out: &mut [f32; BLOCK]) {
    let step = half::read(&src[64..], 0);
    for (i, o) in out.iter_mut().enumerate() {
        let code = src[i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4)) & 3;
        *o = (f32::from(code) - 1.0) * step;
    }
}

/// The step of a block, and its weights as 0, 1 and 2.
fn digits(x: &[f32; BLOCK]) -> (f32, [u8; BLOCK]) {
    let step = x.iter().fold(0f32, |a, v| a.max(v.abs()));
    (
        step,
        x.map(|v| {
            if step > 0.0 {
                ((v / step).round() + 1.0) as u8
            } else {
                1
            }
        }),
    )
}

pub fn to_tq1_0(x: &[f32; BLOCK]) -> [u8; TQ1_BYTES] {
    let (step, q) = digits(x);
    let mut sums = [0u32; 52];
    for (i, q) in q.iter().enumerate() {
        let (byte, digit) = place(i);
        sums[byte] += u32::from(*q) * 3u32.pow(4 - digit as u32);
    }
    let mut out = [0; TQ1_BYTES];
    // Rounded up, so that no digit falls short.
    for (o, s) in out.iter_mut().zip(sums) {
        *o = (s * 256).div_ceil(243) as u8;
    }
    out[52..].copy_from_slice(&half::from_f32(step).to_le_bytes());
    out
}

pub fn to_tq2_0(x: &[f32; BLOCK]) -> [u8; TQ2_BYTES] {
    let (step, q) = digits(x);
    let mut out = [0; TQ2_BYTES];
    for (i, q) in q.iter().enumerate() {
        out[i / 128 * 32 + i % 32] |= q << (2 * (i / 32 % 4));
    }
    out[64..].copy_from_slice(&half::from_f32(step).to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ternary_blocks_come_back_exactly() {
        for seed in 0..50usize {
            let x: [f32; BLOCK] = std::array::from_fn(|i| {
                ((i * i * 31 + i * seed + seed * seed) % 3) as f32 * 0.75 - 0.75
            });
            let mut y = [9.0; BLOCK];
            tq1_0(&to_tq1_0(&x), &mut y);
            assert_eq!(x, y);
            tq2_0(&to_tq2_0(&x), &mut y);
            assert_eq!(x, y);
        }
        let mut y = [9.0; BLOCK];
        tq1_0(&to_tq1_0(&[0.0; BLOCK]), &mut y);
        assert_eq!(y, [0.0; BLOCK]);
        // Weights between the levels go to the nearest one.
        let mut x = [0.2; BLOCK];
        x[7] = -1.0;
        x[200] = 0.6;
        tq2_0(&to_tq2_0(&x), &mut y);
        assert!(y.iter().enumerate().all(|(i, &v)| v
            == match i {
                7 => -1.0,
                200 => 1.0,
                _ => 0.0,
            }));
    }
}
