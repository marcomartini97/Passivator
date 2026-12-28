//! Independent `std`-only quantized activation encoding (`Q8_K`) and GGML
//! block dequantization / dot products (`F32`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`).
//!
//! Uses `x86_64` AVX2 or VNNI integer dot-product kernels, chosen at run time, when
//! available, with portable scalar fallbacks on all targets.

use crate::cpu::ops;
use super::{low_bits::Encoding, rows::best};
use crate::quant::iq;
#[cfg(target_arch = "x86_64")]
use crate::sys::cpu;

/// Number of weights in a `Q8_0` block.
pub const QK8_0: usize = 32;
/// Number of weights in a K-quant super-block (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`).
pub const QK_K: usize = 256;

/// Encoded byte sizes per block for supported GGML tensor kinds.
pub const Q8_0_BYTES: usize = 34;
pub const Q4_K_BYTES: usize = 144;
pub const Q5_K_BYTES: usize = 176;
pub const Q6_K_BYTES: usize = 210;

/// Supported weight encodings for the CPU fast path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightKind {
    F32,
    F16,
    BF16,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    /// Groups from a table.
    Grid(iq::Kind),
    Low(Encoding),
}

impl WeightKind {
    /// Maps a GGUF/GGML tensor type ID to a supported `WeightKind`.
    pub const fn from_gguf(kind: u32) -> Option<Self> {
        match kind {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            30 => Some(Self::BF16),
            8 => Some(Self::Q8_0),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            _ => match (iq::Kind::from_gguf(kind), Encoding::of(kind)) {
                (Some(k), _) => Some(Self::Grid(k)),
                (_, Some(k)) => Some(Self::Low(k)),
                _ => None,
            },
        }
    }

    /// Number of elements per encoded block.
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q8_0 => QK8_0,
            Self::Low(k) => k.layout().1,
            Self::Q4K | Self::Q5K | Self::Q6K | Self::Grid(_) => QK_K,
        }
    }

    /// Encoded byte length of a single block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q8_0 => Q8_0_BYTES,
            Self::Q4K => Q4_K_BYTES,
            Self::Q5K => Q5_K_BYTES,
            Self::Q6K => Q6_K_BYTES,
            Self::Grid(k) => k.bytes(),
            Self::Low(k) => k.layout().0,
        }
    }

    /// Whether products read inputs in `BlockQ8K`, and not as they are.
    pub const fn coded(self) -> bool {
        !matches!(self, Self::F32 | Self::F16 | Self::BF16 | Self::Low(_) | Self::Grid(iq::Kind::OneM))
    }

    /// Byte length of one matrix row with `cols` elements, or `None` if `cols`
    /// is not a multiple of the block width or overflows.
    pub const fn row_bytes(self, cols: usize) -> Option<usize> {
        let elems = self.block_elems();
        if !cols.is_multiple_of(elems) {
            return None;
        }
        (cols / elems).checked_mul(self.block_bytes())
    }
}

/// Quantized activation super-block of 256 elements paired with 16-element sums.
///
/// Values in `qs` are clamped to `[-127, 127]` so signed magnitude products with
/// `i8` weights never overflow 16-bit lane accumulators.
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; QK_K],
    pub bsums: [i16; 16],
}

impl BlockQ8K {
    pub const ZERO: Self = Self {
        d: 0.0,
        qs: [0; QK_K],
        bsums: [0; 16],
    };
}

/// Converts an IEEE 754 binary16 bit pattern to `f32`.
#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    let (sign, rest) = (u32::from(bits & 0x8000) << 16, u32::from(bits & 0x7fff) << 13);
    // The same digits with an exponent that is 112 too small, also below the normal numbers. The largest stands for no number.
    let v = (f32::from_bits(rest) * f32::from_bits((112 + 127) << 23)).to_bits();
    f32::from_bits(sign | if rest >= 0x1f << 23 { rest | 0x7f80_0000 } else { v })
}

/// The `N` bytes of a block from `at` on.
#[inline]
pub(super) fn part<const N: usize>(block: &[u8], at: usize) -> &[u8; N] {
    block[at..].first_chunk().expect("a field inside its block")
}

#[inline]
pub(super) fn read_f16(bytes: &[u8], offset: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[offset], bytes[offset + 1]]))
}

/// Quantizes `input` (length must be a multiple of 256) into `out`, reusing its
/// allocation.
///
/// # Panics
/// Panics if `input.len() % QK_K != 0`.
pub fn quantize_q8_k(input: &[f32], out: &mut Vec<BlockQ8K>) {
    assert_eq!(
        input.len() % QK_K,
        0,
        "quantize_q8_k input length must be a multiple of {QK_K}"
    );
    out.clear();
    out.reserve(input.len() / QK_K);
    #[cfg(target_arch = "x86_64")]
    if cpu::fma() {
        return avx2::quantize(input, out);
    }
    encode_q8_k(input, out);
}

/// Inlined into a function compiled for AVX2, the rounding is one instruction for eight values; a call each otherwise.
#[inline(always)]
fn encode_q8_k(input: &[f32], out: &mut Vec<BlockQ8K>) {
    for chunk in input.chunks_exact(QK_K) {
        let mut max_abs = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs == 0.0 {
            out.push(BlockQ8K::ZERO);
            continue;
        }
        let d = max_abs / 127.0;
        let inv_d = 127.0 / max_abs;
        let mut block = BlockQ8K {
            d,
            qs: [0; QK_K],
            bsums: [0; 16],
        };
        for g in 0..16 {
            let base = g * 16;
            let mut sum = 0i16;
            for j in 0..16 {
                let q = (chunk[base + j] * inv_d).round().clamp(-127.0, 127.0) as i8;
                block.qs[base + j] = q;
                sum += q as i16;
            }
            block.bsums[g] = sum;
        }
        out.push(block);
    }
}

/// Convenience wrapper that allocates a new `Vec<BlockQ8K>`.
pub fn quantize_q8_k_vec(input: &[f32]) -> Vec<BlockQ8K> {
    let mut out = Vec::with_capacity(input.len() / QK_K);
    quantize_q8_k(input, &mut out);
    out
}

#[inline]
pub(super) fn decode_q4k_q5k_scales(scales: &[u8]) -> ([u8; 8], [u8; 8]) {
    let mut sc = [0u8; 8];
    let mut mn = [0u8; 8];
    for j in 0..4 {
        sc[j] = scales[j] & 63;
        mn[j] = scales[j + 4] & 63;
    }
    for j in 4..8 {
        sc[j] = (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4);
        mn[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
    (sc, mn)
}

/// Dequantizes a single `Q8_0` block (34 bytes -> 32 `f32` values).
pub fn dequantize_q8_0_block(block: &[u8], out: &mut [f32; QK8_0]) {
    assert_eq!(block.len(), Q8_0_BYTES);
    let d = read_f16(block, 0);
    for i in 0..QK8_0 {
        out[i] = d * (block[2 + i] as i8 as f32);
    }
}

/// Dequantizes a single `Q4_K` super-block (144 bytes -> 256 `f32` values).
pub fn dequantize_q4_k_block(block: &[u8], out: &mut [f32; QK_K]) {
    assert_eq!(block.len(), Q4_K_BYTES);
    let d = read_f16(block, 0);
    let dmin = read_f16(block, 2);
    let (sc, mn) = decode_q4k_q5k_scales(&block[4..16]);
    let qs = &block[16..144];

    for g in 0..4 {
        let d1 = d * sc[2 * g] as f32;
        let m1 = dmin * mn[2 * g] as f32;
        let d2 = d * sc[2 * g + 1] as f32;
        let m2 = dmin * mn[2 * g + 1] as f32;
        let qg = &qs[g * 32..(g + 1) * 32];
        let base = g * 64;
        for l in 0..32 {
            out[base + l] = d1 * (qg[l] & 0x0f) as f32 - m1;
            out[base + 32 + l] = d2 * (qg[l] >> 4) as f32 - m2;
        }
    }
}

/// Dequantizes a single `Q5_K` super-block (176 bytes -> 256 `f32` values).
pub fn dequantize_q5_k_block(block: &[u8], out: &mut [f32; QK_K]) {
    assert_eq!(block.len(), Q5_K_BYTES);
    let d = read_f16(block, 0);
    let dmin = read_f16(block, 2);
    let (sc, mn) = decode_q4k_q5k_scales(&block[4..16]);
    let qh = &block[16..48];
    let qs = &block[48..176];

    for g in 0..4 {
        let d1 = d * sc[2 * g] as f32;
        let m1 = dmin * mn[2 * g] as f32;
        let d2 = d * sc[2 * g + 1] as f32;
        let m2 = dmin * mn[2 * g + 1] as f32;
        let qg = &qs[g * 32..(g + 1) * 32];
        let shift1 = 2 * g;
        let shift2 = 2 * g + 1;
        let base = g * 64;
        for l in 0..32 {
            let h1 = ((qh[l] >> shift1) & 1) << 4;
            let h2 = ((qh[l] >> shift2) & 1) << 4;
            out[base + l] = d1 * ((qg[l] & 0x0f) | h1) as f32 - m1;
            out[base + 32 + l] = d2 * ((qg[l] >> 4) | h2) as f32 - m2;
        }
    }
}

/// Dequantizes a single `Q6_K` super-block (210 bytes -> 256 `f32` values).
pub fn dequantize_q6_k_block(block: &[u8], out: &mut [f32; QK_K]) {
    assert_eq!(block.len(), Q6_K_BYTES);
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = read_f16(block, 208);

    for h in 0..2 {
        let ql_h = &ql[h * 64..(h + 1) * 64];
        let qh_h = &qh[h * 32..(h + 1) * 32];
        let sc_h = &scales[h * 8..(h + 1) * 8];
        let base = h * 128;

        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql_h[l] & 0x0f) | ((qh_h[l] & 0x03) << 4)) as i8 - 32;
            let q2 = ((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 0x03) << 4)) as i8 - 32;
            let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i8 - 32;
            let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i8 - 32;

            out[base + l] = d * (sc_h[is] as i8 as f32) * (q1 as f32);
            out[base + 32 + l] = d * (sc_h[is + 2] as i8 as f32) * (q2 as f32);
            out[base + 64 + l] = d * (sc_h[is + 4] as i8 as f32) * (q3 as f32);
            out[base + 96 + l] = d * (sc_h[is + 6] as i8 as f32) * (q4 as f32);
        }
    }
}

/// Dispatches a quantized or `F32` row dot product against `x_q8k` / `x_f32`.
///
/// For `F32`, `x_f32` is used directly. For `Q8_0`, `Q4K`, `Q5K`, `Q6K`,
/// `x_q8k` is used when `x_f32.len()` is a multiple of 256 (and `dot_q8_0_f32`
/// is used for `Q8_0` if `x_q8k` is empty).
pub fn dot_row_q8_k(kind: WeightKind, row: &[u8], x_q8k: &[BlockQ8K], x_f32: &[f32]) -> f32 {
    match kind {
        WeightKind::F32 => dot_f32_bytes(row, x_f32),
        WeightKind::F16 => ops::dot_plain(row.as_chunks::<2>().0, x_f32, |b| f16_to_f32(u16::from_le_bytes(b))),
        WeightKind::BF16 => ops::dot_plain(row.as_chunks::<2>().0, x_f32, |b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16)),
        WeightKind::Low(_) => unreachable!("decoded for the kernel of floats"),
        WeightKind::Q8_0 => {
            if !x_q8k.is_empty() && row.len() == x_q8k.len() * 8 * Q8_0_BYTES {
                dot_q8_0_q8_k(row, x_q8k)
            } else {
                dot_q8_0_f32(row, x_f32)
            }
        }
        WeightKind::Q4K => dot_q4_k_q8_k(row, x_q8k),
        WeightKind::Q5K => dot_q5_k_q8_k(row, x_q8k),
        WeightKind::Q6K => dot_q6_k_q8_k(row, x_q8k),
        WeightKind::Grid(k) => {
            let mut out = [0.0];
            dots_grid(k, row, &[x_q8k], |_, v| out[0] = v);
            out[0]
        }
    }
}

/// The products of a row of a type with a table and several vectors, so that the row is read once.
pub fn dots_grid(kind: iq::Kind, row: &[u8], xs: &[&[BlockQ8K]], mut out: impl FnMut(usize, f32)) {
    assert!(xs.iter().all(|x| x.len() * kind.bytes() == row.len()), "dots_grid length mismatch");
    // Most rows fit a few blocks at a time in the first cache.
    let mut sums = vec![0.0; xs.len()];
    let mut codes = iq::Codes::default();
    for (i, block) in row.chunks_exact(kind.bytes()).enumerate() {
        #[cfg(target_arch = "x86_64")]
        if cpu::fma() {
            avx2::grid(kind, block, &mut codes, i, xs, &mut sums);
            continue;
        }
        iq::read(kind, block, &mut codes);
        for (sum, x) in sums.iter_mut().zip(xs) {
            let of = |g: usize| (0..16).map(|j| i32::from(codes.codes[16 * g + j]) * i32::from(x[i].qs[16 * g + j])).sum::<i32>();
            let total: i32 = (0..16).map(|g| i32::from(codes.scales[g]) * of(g)).sum();
            *sum += codes.unit * x[i].d * total as f32;
        }
    }
    sums.into_iter().enumerate().for_each(|(i, s)| out(i, s));
}

/// Dot product of a little-endian `f32` byte slice and an `&[f32]` vector.
pub fn dot_f32_bytes(row: &[u8], x: &[f32]) -> f32 {
    assert_eq!(row.len(), x.len() * 4, "dot_f32_bytes length mismatch");
    #[cfg(target_arch = "x86_64")]
    if cpu::fma() {
        return avx2::dot_bytes(row, x);
    }
    ops::dot_plain(row.as_chunks::<4>().0, x, |b| f32::from_le_bytes(b))
}

/// Dot product of a `Q8_0` row against an `f32` vector (any multiple of 32).
pub fn dot_q8_0_f32(row: &[u8], x: &[f32]) -> f32 {
    assert_eq!(x.len() % QK8_0, 0, "dot_q8_0_f32 width must be a multiple of 32");
    let n_blocks = x.len() / QK8_0;
    assert_eq!(row.len(), n_blocks * Q8_0_BYTES, "dot_q8_0_f32 row length mismatch");

    let mut total = 0.0f32;
    for (blk, xc) in row.chunks_exact(Q8_0_BYTES).zip(x.chunks_exact(QK8_0)) {
        let d = read_f16(blk, 0);
        let mut acc = 0.0f32;
        for i in 0..QK8_0 {
            acc += (blk[2 + i] as i8 as f32) * xc[i];
        }
        total += d * acc;
    }
    total
}

/// Dot product of a `Q8_0` row (8 blocks per 256 weights) against `Q8_K`.
pub fn dot_q8_0_q8_k(row: &[u8], x: &[BlockQ8K]) -> f32 {
    assert_eq!(
        row.len(),
        x.len() * 8 * Q8_0_BYTES,
        "dot_q8_0_q8_k row length mismatch"
    );
    best!(dot_q8_0(row, x));
    dot_q8_0_q8_k_scalar(row, x)
}

fn dot_q8_0_q8_k_scalar(row: &[u8], x: &[BlockQ8K]) -> f32 {
    let mut total = 0.0f32;
    for (group, xb) in row.chunks_exact(8 * Q8_0_BYTES).zip(x.iter()) {
        let dx = xb.d;
        for (sub, blk) in group.chunks_exact(Q8_0_BYTES).enumerate() {
            let dw = read_f16(blk, 0);
            let xs = &xb.qs[sub * 32..(sub + 1) * 32];
            let mut sum = 0i32;
            for i in 0..32 {
                sum += (blk[2 + i] as i8 as i32) * (xs[i] as i32);
            }
            total += dw * dx * (sum as f32);
        }
    }
    total
}

/// Dot product of a `Q4_K` row against `Q8_K`.
pub fn dot_q4_k_q8_k(row: &[u8], x: &[BlockQ8K]) -> f32 {
    assert_eq!(
        row.len(),
        x.len() * Q4_K_BYTES,
        "dot_q4_k_q8_k row length mismatch"
    );
    best!(dot_q4_k(row, x));
    dot_q4_k_q8_k_scalar(row, x)
}

fn dot_q4_k_q8_k_scalar(row: &[u8], x: &[BlockQ8K]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row.chunks_exact(Q4_K_BYTES).zip(x.iter()) {
        let d = read_f16(blk, 0) * xb.d;
        let dmin = read_f16(blk, 2) * xb.d;
        let (sc, mn) = decode_q4k_q5k_scales(&blk[4..16]);
        let qs = &blk[16..144];

        let mut min_sum = 0i32;
        for j in 0..8 {
            min_sum += (mn[j] as i32) * (xb.bsums[2 * j] as i32 + xb.bsums[2 * j + 1] as i32);
        }

        let mut dot_sum = 0i32;
        for g in 0..4 {
            let qg = &qs[g * 32..(g + 1) * 32];
            let x1 = &xb.qs[g * 64..g * 64 + 32];
            let x2 = &xb.qs[g * 64 + 32..(g + 1) * 64];
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for l in 0..32 {
                s1 += ((qg[l] & 0x0f) as i32) * (x1[l] as i32);
                s2 += ((qg[l] >> 4) as i32) * (x2[l] as i32);
            }
            dot_sum += (sc[2 * g] as i32) * s1 + (sc[2 * g + 1] as i32) * s2;
        }
        total += d * (dot_sum as f32) - dmin * (min_sum as f32);
    }
    total
}

/// Dot product of a `Q5_K` row against `Q8_K`.
pub fn dot_q5_k_q8_k(row: &[u8], x: &[BlockQ8K]) -> f32 {
    assert_eq!(
        row.len(),
        x.len() * Q5_K_BYTES,
        "dot_q5_k_q8_k row length mismatch"
    );
    best!(dot_q5_k(row, x));
    dot_q5_k_q8_k_scalar(row, x)
}

fn dot_q5_k_q8_k_scalar(row: &[u8], x: &[BlockQ8K]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row.chunks_exact(Q5_K_BYTES).zip(x.iter()) {
        let d = read_f16(blk, 0) * xb.d;
        let dmin = read_f16(blk, 2) * xb.d;
        let (sc, mn) = decode_q4k_q5k_scales(&blk[4..16]);
        let qh = &blk[16..48];
        let qs = &blk[48..176];

        let mut min_sum = 0i32;
        for j in 0..8 {
            min_sum += (mn[j] as i32) * (xb.bsums[2 * j] as i32 + xb.bsums[2 * j + 1] as i32);
        }

        let mut dot_sum = 0i32;
        for g in 0..4 {
            let qg = &qs[g * 32..(g + 1) * 32];
            let x1 = &xb.qs[g * 64..g * 64 + 32];
            let x2 = &xb.qs[g * 64 + 32..(g + 1) * 64];
            let shift1 = 2 * g;
            let shift2 = 2 * g + 1;
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for l in 0..32 {
                let q1 = (qg[l] & 0x0f) | (((qh[l] >> shift1) & 1) << 4);
                let q2 = (qg[l] >> 4) | (((qh[l] >> shift2) & 1) << 4);
                s1 += (q1 as i32) * (x1[l] as i32);
                s2 += (q2 as i32) * (x2[l] as i32);
            }
            dot_sum += (sc[2 * g] as i32) * s1 + (sc[2 * g + 1] as i32) * s2;
        }
        total += d * (dot_sum as f32) - dmin * (min_sum as f32);
    }
    total
}

/// Dot product of a `Q6_K` row against `Q8_K`.
pub fn dot_q6_k_q8_k(row: &[u8], x: &[BlockQ8K]) -> f32 {
    assert_eq!(
        row.len(),
        x.len() * Q6_K_BYTES,
        "dot_q6_k_q8_k row length mismatch"
    );
    best!(dot_q6_k(row, x));
    dot_q6_k_q8_k_scalar(row, x)
}

fn dot_q6_k_q8_k_scalar(row: &[u8], x: &[BlockQ8K]) -> f32 {
    let mut total = 0.0f32;
    for (blk, xb) in row.chunks_exact(Q6_K_BYTES).zip(x.iter()) {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = read_f16(blk, 208) * xb.d;

        let mut block_sum = 0i32;
        for h in 0..2 {
            let ql_h = &ql[h * 64..(h + 1) * 64];
            let qh_h = &qh[h * 32..(h + 1) * 32];
            let sc_h = &scales[h * 8..(h + 1) * 8];
            let x_h = &xb.qs[h * 128..(h + 1) * 128];

            for is in 0..2 {
                // Four weights share a byte of high bits: lane `j` takes bits 2j and 2j+1. Its low
                // nibble is in byte `l` or `l + 32`, the lower half for lanes 0 and 1.
                let mut sums = [0i32; 4];
                for l in (is * 16)..(is * 16 + 16) {
                    for (lane, sum) in sums.iter_mut().enumerate() {
                        let low = (ql_h[l + 32 * (lane % 2)] >> (4 * (lane / 2))) & 0x0f;
                        let high = (qh_h[l] >> (2 * lane)) & 0x03;
                        *sum += (i32::from(low | high << 4) - 32) * (x_h[l + 32 * lane] as i32);
                    }
                }
                for (lane, sum) in sums.into_iter().enumerate() {
                    block_sum += (sc_h[is + 2 * lane] as i8 as i32) * sum;
                }
            }
        }
        total += d * (block_sum as f32);
    }
    total
}

/// The row products for AVX2, on the block kernels in `rows`.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use crate::cpu::rows;

    crate::sys::cpu::on_cpu! { fma =>
        pub(super) fn dot_bytes(row: &[u8], x: &[f32]) -> f32 {
            ops::dot_fused(row.as_chunks::<4>().0, x, |b| f32::from_le_bytes(b))
        }

        pub(super) fn quantize(input: &[f32], out: &mut Vec<BlockQ8K>) {
            encode_q8_k(input, out)
        }

        /// Block `i` of a row with that of each vector.
        pub(super) fn grid(kind: iq::Kind, block: &[u8], codes: &mut iq::Codes, i: usize, xs: &[&[BlockQ8K]], sums: &mut [f32]) {
            iq::read(kind, block, codes);
            for (sum, x) in sums.iter_mut().zip(xs) {
                let x = &x[i];
                *sum += codes.unit * x.d * rows::sum(rows::scaled(&codes.codes, &codes.scales, &x.qs)) as f32;
            }
        }
    }
}

/// The row products for each level of `rows`.
#[cfg(target_arch = "x86_64")]
macro_rules! dots { ($($level:ident)*) => { $( mod $level {
    use super::*;
    use crate::{cpu::rows::{self, $level as kernels}, sys::simd::total};
    use std::arch::x86_64::*;

    crate::sys::cpu::on_cpu! { $level =>
        pub(super) fn dot_q8_0(row: &[u8], x: &[BlockQ8K]) -> f32 {
            // Two sums in turn, so that an addition does not wait for the one before it.
            let mut sums = [_mm256_setzero_ps(); 2];
            for (blocks, x) in row.as_chunks::<Q8_0_BYTES>().0.as_chunks::<8>().0.iter().zip(x) {
                for (i, (block, x8)) in blocks.iter().zip(x.qs.as_chunks::<32>().0).enumerate() {
                    let weights = std::array::from_fn(|i| block[2 + i].cast_signed());
                    let d = _mm256_set1_ps(read_f16(block, 0) * x.d);
                    sums[i % 2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(kernels::q8(&weights, x8)), d, sums[i % 2]);
                }
            }
            total(_mm256_add_ps(sums[0], sums[1]))
        }

        pub(super) fn dot_q4_k(row: &[u8], x: &[BlockQ8K]) -> f32 {
            let mut total = 0.0f32;
            for (block, x) in row.as_chunks::<Q4_K_BYTES>().0.iter().zip(x) {
                let (scales, minima) = decode_q4k_q5k_scales(&block[4..16]);
                let codes = rows::sum(kernels::q4(part(block, 16), None, &scales, x));
                let offset = rows::sum(rows::minima(&minima, x));
                total += read_f16(block, 0) * x.d * codes as f32 - read_f16(block, 2) * x.d * offset as f32;
            }
            total
        }

        pub(super) fn dot_q5_k(row: &[u8], x: &[BlockQ8K]) -> f32 {
            let mut total = 0.0f32;
            for (block, x) in row.as_chunks::<Q5_K_BYTES>().0.iter().zip(x) {
                let (scales, minima) = decode_q4k_q5k_scales(&block[4..16]);
                let codes = rows::sum(kernels::q4(part(block, 48), Some(part(block, 16)), &scales, x));
                let offset = rows::sum(rows::minima(&minima, x));
                total += read_f16(block, 0) * x.d * codes as f32 - read_f16(block, 2) * x.d * offset as f32;
            }
            total
        }

        pub(super) fn dot_q6_k(row: &[u8], x: &[BlockQ8K]) -> f32 {
            let mut total = 0.0f32;
            for (block, x) in row.as_chunks::<Q6_K_BYTES>().0.iter().zip(x) {
                let scales = part::<16>(block, 192).map(u8::cast_signed);
                let codes = rows::sum(kernels::q6(part(block, 0), part(block, 128), &scales, x));
                total += read_f16(block, 208) * x.d * codes as f32;
            }
            total
        }
    }
} )* } }
#[cfg(target_arch = "x86_64")]
dots!(fma avx_vnni vnni);

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let frac = bits & 0x007f_ffff;
        if exp <= 0 {
            return sign;
        }
        if exp >= 31 {
            return sign | 0x7c00;
        }
        sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
    }

    fn make_input(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| ((i as f32) * 0.17).sin() * 2.5 - ((i as f32) * 0.07).cos())
            .collect()
    }

    fn make_q8_0_row(n_super: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n_super * 8 * Q8_0_BYTES);
        for b in 0..(n_super * 8) {
            let d = f32_to_f16(0.03 + (b % 5) as f32 * 0.01);
            out.extend_from_slice(&d.to_le_bytes());
            for i in 0..QK8_0 {
                let q = (((b * 13 + i * 7) % 255) as i32 - 128) as i8;
                out.push(q as u8);
            }
        }
        out
    }

    fn make_q4_k_row(n_super: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n_super * Q4_K_BYTES);
        for b in 0..n_super {
            out.extend_from_slice(&f32_to_f16(0.05 + b as f32 * 0.01).to_le_bytes());
            out.extend_from_slice(&f32_to_f16(0.02 + b as f32 * 0.005).to_le_bytes());
            for j in 0..12 {
                out.push(((b * 19 + j * 11 + 7) & 0xff) as u8);
            }
            for j in 0..128 {
                out.push(((b * 31 + j * 17 + 3) & 0xff) as u8);
            }
        }
        out
    }

    fn make_q5_k_row(n_super: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n_super * Q5_K_BYTES);
        for b in 0..n_super {
            out.extend_from_slice(&f32_to_f16(0.04 + b as f32 * 0.01).to_le_bytes());
            out.extend_from_slice(&f32_to_f16(0.015 + b as f32 * 0.005).to_le_bytes());
            for j in 0..12 {
                out.push(((b * 23 + j * 13 + 5) & 0xff) as u8);
            }
            for j in 0..32 {
                out.push(((b * 29 + j * 41 + 9) & 0xff) as u8);
            }
            for j in 0..128 {
                out.push(((b * 37 + j * 19 + 1) & 0xff) as u8);
            }
        }
        out
    }

    fn make_q6_k_row(n_super: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n_super * Q6_K_BYTES);
        for b in 0..n_super {
            for j in 0..128 {
                out.push(((b * 43 + j * 13 + 2) & 0xff) as u8);
            }
            for j in 0..64 {
                out.push(((b * 17 + j * 29 + 5) & 0xff) as u8);
            }
            for j in 0..16 {
                let s = (((b * 7 + j * 11) % 61) as i32 - 30) as i8;
                out.push(s as u8);
            }
            out.extend_from_slice(&f32_to_f16(0.02 + b as f32 * 0.008).to_le_bytes());
        }
        out
    }

    #[test]
    fn f16_decoding_handles_special_and_normal_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x8000).is_sign_negative());
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
        // Smallest positive subnormal: 2^-24
        assert!((f16_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-12);
    }

    #[test]
    fn q8_k_quantization_reconstructs_and_matches_bsums() {
        let x = make_input(512);
        let blocks = quantize_q8_k_vec(&x);
        assert_eq!(blocks.len(), 2);
        for (bi, blk) in blocks.iter().enumerate() {
            for g in 0..16 {
                let sum: i16 = blk.qs[g * 16..(g + 1) * 16]
                    .iter()
                    .map(|&v| v as i16)
                    .sum();
                assert_eq!(sum, blk.bsums[g]);
            }
            for i in 0..QK_K {
                let approx = blk.d * (blk.qs[i] as f32);
                assert!((approx - x[bi * QK_K + i]).abs() <= blk.d * 0.51);
            }
        }
    }

    fn dequantize_q8_k(blocks: &[BlockQ8K]) -> Vec<f32> {
        let mut out = Vec::with_capacity(blocks.len() * QK_K);
        for blk in blocks {
            for &q in &blk.qs {
                out.push(blk.d * (q as f32));
            }
        }
        out
    }

    fn assert_quant_dot_accurate(dispatched: f32, scalar: f32, deq_w: &[f32], xq: &[BlockQ8K], x: &[f32]) {
        assert!(
            (scalar - dispatched).abs() < 1e-3,
            "AVX2/scalar mismatch: scalar={scalar} dispatched={dispatched}"
        );
        let deq_x = dequantize_q8_k(xq);
        let exact_q8k = ops::dot_f32(deq_w, &deq_x);
        assert!(
            (dispatched - exact_q8k).abs() <= 1e-3 * exact_q8k.abs().max(1.0),
            "Q8_K algebra mismatch: dispatched={dispatched} exact_q8k={exact_q8k}"
        );
        let ref_f32 = ops::dot_f32(deq_w, x);
        let w_norm = ops::dot_f32(deq_w, deq_w).sqrt();
        let err_norm: f32 = x
            .iter()
            .zip(deq_x.iter())
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        assert!(
            (dispatched - ref_f32).abs() <= w_norm * err_norm + 1e-3,
            "quant error exceeded Cauchy-Schwarz bound: dispatched={dispatched} ref={ref_f32}"
        );
    }

    #[test]
    fn q8_0_avx2_matches_scalar_and_dequant() {
        let x = make_input(512);
        let xq = quantize_q8_k_vec(&x);
        let row = make_q8_0_row(2);

        let scalar = dot_q8_0_q8_k_scalar(&row, &xq);
        let dispatched = dot_q8_0_q8_k(&row, &xq);

        let mut deq = Vec::with_capacity(512);
        for blk in row.chunks_exact(Q8_0_BYTES) {
            let mut buf = [0.0f32; QK8_0];
            dequantize_q8_0_block(blk, &mut buf);
            deq.extend_from_slice(&buf);
        }
        let ref_f32 = ops::dot_f32(&deq, &x);
        let direct_f32 = dot_q8_0_f32(&row, &x);
        assert!((ref_f32 - direct_f32).abs() < 1e-3);
        assert_quant_dot_accurate(dispatched, scalar, &deq, &xq, &x);
    }

    #[test]
    fn q4_k_avx2_matches_scalar_and_dequant() {
        let x = make_input(512);
        let xq = quantize_q8_k_vec(&x);
        let row = make_q4_k_row(2);

        let scalar = dot_q4_k_q8_k_scalar(&row, &xq);
        let dispatched = dot_q4_k_q8_k(&row, &xq);

        let mut deq = Vec::with_capacity(512);
        for blk in row.chunks_exact(Q4_K_BYTES) {
            let mut buf = [0.0f32; QK_K];
            dequantize_q4_k_block(blk, &mut buf);
            deq.extend_from_slice(&buf);
        }
        assert_quant_dot_accurate(dispatched, scalar, &deq, &xq, &x);
    }

    #[test]
    fn q5_k_avx2_matches_scalar_and_dequant() {
        let x = make_input(512);
        let xq = quantize_q8_k_vec(&x);
        let row = make_q5_k_row(2);

        let scalar = dot_q5_k_q8_k_scalar(&row, &xq);
        let dispatched = dot_q5_k_q8_k(&row, &xq);

        let mut deq = Vec::with_capacity(512);
        for blk in row.chunks_exact(Q5_K_BYTES) {
            let mut buf = [0.0f32; QK_K];
            dequantize_q5_k_block(blk, &mut buf);
            deq.extend_from_slice(&buf);
        }
        assert_quant_dot_accurate(dispatched, scalar, &deq, &xq, &x);
    }

    #[test]
    fn q6_k_avx2_matches_scalar_and_dequant() {
        let x = make_input(512);
        let xq = quantize_q8_k_vec(&x);
        let row = make_q6_k_row(2);

        let scalar = dot_q6_k_q8_k_scalar(&row, &xq);
        let dispatched = dot_q6_k_q8_k(&row, &xq);

        let mut deq = Vec::with_capacity(512);
        for blk in row.chunks_exact(Q6_K_BYTES) {
            let mut buf = [0.0f32; QK_K];
            dequantize_q6_k_block(blk, &mut buf);
            deq.extend_from_slice(&buf);
        }
        assert_quant_dot_accurate(dispatched, scalar, &deq, &xq, &x);
    }

    #[test]
    fn dot_row_q8_k_dispatches_f32_and_quantized() {
        let x = make_input(256);
        let xq = quantize_q8_k_vec(&x);
        let f32_row: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let expected_f32 = ops::dot_f32(&x, &x);
        assert!((dot_row_q8_k(WeightKind::F32, &f32_row, &xq, &x) - expected_f32).abs() < 1e-4);

        let q4_row = make_q4_k_row(1);
        assert_eq!(
            dot_row_q8_k(WeightKind::Q4K, &q4_row, &xq, &x),
            dot_q4_k_q8_k(&q4_row, &xq)
        );
    }
}
