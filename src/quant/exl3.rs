//! EXL3 (`mul1` trellis + 128-wide Sylvester-Hadamard) decoder and zero-copy matvec/matmul.
//!
//! Format reference (MIT, `abliter8-ai/basalt` `tools/convert/exl3.py`, `tests/kernels/exl3_reference.hpp`):
//! - Type IDs: `EXL3_TYPE_BASE + k2` (`160 + k2`), where `k2` is bitrate in half-bit units:
//!   valid `k2 ∈ {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16}` (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0 bpw).
//! - A matrix of `n_in` (`cols`) inputs and `n_out` (`rows`) outputs (`n_in % 128 == 0`, `n_out % 128 == 0`)
//!   is stored in Basalt packs output-tile-major as:
//!   - `trellis`: `[n_out / 16, n_in / 16, 4 * k2]` little-endian `u32` words (`16 * k2` bytes per 16×16 tile).
//!   - `suh`: `f16[n_in]` input sign-and-scale vector.
//!   - `svh`: `f16[n_out]` output sign-and-scale vector.
//! - Exact linear operator: `y = svh * H_128(inner_rm @ H_128(suh * x))`, where `inner_rm` is `[n_out, n_in]`.
#![allow(
    clippy::chunks_exact_to_as_chunks,
    clippy::excessive_precision,
    clippy::needless_range_loop,
    clippy::too_many_arguments
)]

use super::half;
use crate::sys::parallel;
use std::{io, sync::LazyLock};

macro_rules! ensure {
    ($ok:expr, $($why:tt)+) => { if !$ok { return Err(io::Error::new(io::ErrorKind::InvalidData, format!($($why)+))); } };
}

pub const EXL3_TYPE_BASE: u32 = 160;
pub const HAD: usize = 128;
const MUL1_MULT: u32 = 0x83DC_D12D;

/// Check whether `k2` (bitrate in half-bit units) is a valid EXL3 rate.
pub const fn is_valid_k2(k2: u8) -> bool {
    matches!(k2, 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 12 | 14 | 16)
}

/// Convert a Basalt `type_id` (`162..=176`) into its EXL3 half-bit rate `k2`, if valid.
pub const fn k2_from_type_id(ty: u32) -> Option<u8> {
    if ty <= EXL3_TYPE_BASE || ty > EXL3_TYPE_BASE + 16 {
        return None;
    }
    let k2 = (ty - EXL3_TYPE_BASE) as u8;
    if is_valid_k2(k2) { Some(k2) } else { None }
}

/// Trellis byte size for an `[n_out, n_in]` matrix at half-bit rate `k2`.
pub const fn trellis_bytes(n_in: usize, n_out: usize, k2: u8) -> usize {
    (n_in / 16) * (n_out / 16) * 16 * (k2 as usize)
}

/// Total dense EXL3 tensor byte size (`trellis + suh + svh`).
pub const fn dense_bytes(n_in: usize, n_out: usize, k2: u8) -> usize {
    trellis_bytes(n_in, n_out, k2) + 2 * (n_in + n_out)
}

/// Descriptor for one zero-copy EXL3 matrix slice embedded inside a larger mmapped blob.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exl3Slice {
    pub k2: u8,
    /// Offset of `trellis` relative to the start of the `Mat::data` slice (always 0 for direct slices).
    pub trellis_off: usize,
    pub trellis_len: usize,
    /// Offset of `suh` (`n_in` f16 values) relative to the start of `Mat::data`.
    pub suh_off: usize,
    /// Offset of `svh` (`n_out` f16 values) relative to the start of `Mat::data`.
    pub svh_off: usize,
    /// `[h, g]`: the rows are stored as (h, g, inner) groups and wanted as (g, h, inner), `inner` = n_out / (h * g).
    /// `[1, 1]`: as stored. A Hadamard band can hold rows of several groups, so the bytes cannot be reordered instead.
    pub groups: [u32; 2],
}

impl Exl3Slice {
    /// A whole dense matrix `[trellis | suh | svh]` of `len` bytes; the length gives the rate.
    pub fn dense(cols: usize, rows: usize, len: usize, groups: [u32; 2]) -> io::Result<Self> {
        ensure!(
            cols > 0 && rows > 0 && cols.is_multiple_of(HAD) && rows.is_multiple_of(HAD),
            "EXL3 dense matrix dims {rows}x{cols} must be multiples of {HAD}"
        );
        let k2 = (2..=16)
            .find(|&k| is_valid_k2(k) && dense_bytes(cols, rows, k) == len)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("EXL3 dense matrix {rows}x{cols}: no rate takes {len} bytes"),
                )
            })?;
        let [h, g] = groups.map(|v| v as usize);
        ensure!(
            h > 0 && g > 0 && rows.is_multiple_of(2 * h * g),
            "EXL3 dense matrix of {rows} rows in {h}x{g} groups"
        );
        let n = trellis_bytes(cols, rows, k2);
        Ok(Self {
            k2,
            trellis_off: 0,
            trellis_len: n,
            suh_off: n,
            svh_off: n + 2 * cols,
            groups,
        })
    }

    /// Moves the rows of a product from the stored order to the wanted one.
    fn place(&self, y: &mut [f32]) {
        let [h, g] = self.groups.map(|v| v as usize);
        if g <= 1 {
            return;
        }
        let (inner, src) = (y.len() / (h * g), y.to_vec());
        for (b, s) in src.chunks_exact(inner).enumerate() {
            let d = (b % g * h + b / g) * inner;
            y[d..d + inner].copy_from_slice(s);
        }
    }
}

/// Per-expert EXL3 layout entry stored for a 3-D expert tensor (`[cols, rows, n_expert]`).
#[derive(Clone, Copy, Debug)]
pub struct Exl3ExpertSlot {
    /// Byte range `[slice_start .. slice_end)` relative to the 3-D tensor's `data` base pointer.
    pub slice_start: usize,
    pub slice_end: usize,
    pub spec: Exl3Slice,
}

/// Exact 65536-entry `mul1` codebook matching `exl3.py::mul1_table()`.
static MUL1_TABLE: LazyLock<Box<[f32; 65536]>> = LazyLock::new(|| {
    let k_inv = f64::from(half::to_f32(0x1EEE));
    let k_bias = f64::from(half::to_f32(0xC931));
    let mut tbl = vec![0.0f32; 65536].into_boxed_slice();
    for (s, dst) in tbl.iter_mut().enumerate() {
        let x = (s as u32).wrapping_mul(MUL1_MULT);
        let bsum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF);
        let v = (1024.0 + bsum as f64) * k_inv + k_bias;
        *dst = half::to_f32(half::from_f64(v));
    }
    tbl.try_into().unwrap()
});

/// Precomputed per-tile bit-extraction plan for one `k2` rate, already indexed by tile output-major
/// `(c * 16 + r)` where `c` is output row within tile (0..16) and `r` is input col within tile (0..16).
struct TilePlan {
    nw: usize,
    /// Word index of high bits for element `c * 16 + r`.
    hi: [u8; 256],
    /// Right shift for high word.
    sh: [u8; 256],
    /// Word index of low bits when `sh > 16` (else 0xFF).
    lo: [u8; 256],
    /// Left shift (`32 - sh`) when `sh > 16`.
    sh2: [u8; 256],
}

fn build_perm() -> [usize; 256] {
    let mut p = [0usize; 256];
    for t in 0..32 {
        let r0 = (t % 4) * 2;
        let c0 = t / 4;
        let coords = [
            (r0, c0),
            (r0 + 1, c0),
            (r0 + 8, c0),
            (r0 + 9, c0),
            (r0, c0 + 8),
            (r0 + 1, c0 + 8),
            (r0 + 8, c0 + 8),
            (r0 + 9, c0 + 8),
        ];
        for (j, (r, c)) in coords.into_iter().enumerate() {
            p[t * 8 + j] = r * 16 + c;
        }
    }
    p
}

fn build_tile_plan(k2: usize) -> TilePlan {
    let perm = build_perm();
    let nw = 4 * k2;
    let mut hi = [0u8; 256];
    let mut sh = [0u8; 256];
    let mut lo = [0xFFu8; 256];
    let mut sh2 = [0u8; 256];

    for t in 0..256 {
        let e = if k2.is_multiple_of(2) {
            (t + 1) * (k2 / 2)
        } else {
            let ka = k2 / 2;
            t.div_ceil(2) * k2 + if t.is_multiple_of(2) { ka } else { 0 }
        };
        let h_idx = (e - 1) / 32;
        let s = (h_idx + 1) * 32 - e;
        // perm[t] = r * 16 + c (r = input 0..16, c = output 0..16).
        // Store indexed by output-major `c * 16 + r` so row-major inner_rm[c][r] reads linearly!
        let prc = perm[t];
        let r = prc / 16;
        let c = prc % 16;
        let dst = c * 16 + r;
        hi[dst] = h_idx as u8;
        sh[dst] = s as u8;
        if s > 16 {
            lo[dst] = ((h_idx + nw - 1) % nw) as u8;
            sh2[dst] = (32 - s) as u8;
        }
    }

    TilePlan {
        nw,
        hi,
        sh,
        lo,
        sh2,
    }
}

static PLANS: LazyLock<[Option<TilePlan>; 17]> =
    LazyLock::new(|| std::array::from_fn(|k2| is_valid_k2(k2 as u8).then(|| build_tile_plan(k2))));

#[inline]
fn plan_for(k2: u8) -> &'static TilePlan {
    PLANS[k2 as usize].as_ref().expect("validated EXL3 k2 rate")
}

/// Unpack one 16×16 EXL3 tile (`4 * k2` little-endian `u32` words) into `out[c * 16 + r]`
/// (`c` = output row 0..16, `r` = input col 0..16).
#[inline]
pub fn unpack_tile(tile_bytes: &[u8], k2: u8, out: &mut [f32; 256]) {
    #[cfg(target_arch = "x86_64")]
    if crate::sys::cpu::fma_f16c() {
        return vector_decode::decode(tile_bytes, plan_for(k2), out);
    }
    unpack_tile_scalar(tile_bytes, k2, out)
}

#[cfg(target_arch = "x86_64")]
mod vector_decode;

#[inline]
fn unpack_tile_scalar(tile_bytes: &[u8], k2: u8, out: &mut [f32; 256]) {
    let plan = plan_for(k2);
    let tbl = &*MUL1_TABLE;
    let mut w = [0u32; 64]; // max nw = 4 * 16 = 64
    for i in 0..plan.nw {
        let o = i * 4;
        w[i] = u32::from_le_bytes([
            tile_bytes[o],
            tile_bytes[o + 1],
            tile_bytes[o + 2],
            tile_bytes[o + 3],
        ]);
    }
    for i in 0..256 {
        let mut st = w[plan.hi[i] as usize] >> plan.sh[i];
        let lo_idx = plan.lo[i];
        if lo_idx != 0xFF {
            st |= w[lo_idx as usize] << plan.sh2[i];
        }
        out[i] = tbl[(st & 0xFFFF) as usize];
    }
}

/// Normalized 128-wide Sylvester-Hadamard transform in-place (`H_128 / sqrt(128)` per 128-element block).
#[inline]
pub fn fwht128_inplace(x: &mut [f32]) {
    debug_assert_eq!(x.len() % HAD, 0);
    let inv_sqrt = (1.0f32 / (HAD as f32)).sqrt();
    for blk in x.chunks_exact_mut(HAD) {
        let mut len = 1usize;
        while len < HAD {
            let step = len << 1;
            let mut i = 0;
            while i < HAD {
                for j in i..i + len {
                    let a = blk[j];
                    let b = blk[j + len];
                    blk[j] = a + b;
                    blk[j + len] = a - b;
                }
                i += step;
            }
            len = step;
        }
        for v in blk.iter_mut() {
            *v *= inv_sqrt;
        }
    }
}

/// The product on int16 (AVX-512 VNNI and VBMI2), for any number of activations: a tile is decoded once for all.
///
/// A weight is `STEP * (b - 512) + BASE` for the byte sum b of its state's codebook product, before the codebook's
/// rounding to fp16 (at most half an fp16 step, as Basalt's CPU kernels). The transformed activations get one scale a
/// 128-block and 16 bits, so a block's sum of 128 products of at most 512 * 32767 fits an i32 exactly.
#[cfg(target_arch = "x86_64")]
mod simd {
    use super::*;
    use crate::sys::{cpu::on_cpu, simd::*};
    use std::arch::x86_64::*;

    const STEP: f32 = 0.00676727294921875;
    const BASE: f32 = 1536.0 * STEP - 10.3828125;

    /// For inputs (2p, 2p + 1) of a tile, the weights of its 16 outputs in `vpdpwssd` order: which 16-bit words hold
    /// the end of each state and the bits before it, and the shift between them.
    struct Pair {
        last: [u16; 32],
        prev: [u16; 32],
        shift: [u16; 32],
        /// Lanes whose word is past the first 64, for tiles of more than 128 bytes.
        last_far: u32,
        prev_far: u32,
    }

    static PAIRS: LazyLock<[Option<[Pair; 8]>; 17]> = LazyLock::new(|| {
        std::array::from_fn(|k2| {
            PLANS[k2].as_ref().map(|p| {
                std::array::from_fn(|pair| {
                    let words = 2 * p.nw;
                    let mut o = Pair {
                        last: [0; 32],
                        prev: [0; 32],
                        shift: [0; 32],
                        last_far: 0,
                        prev_far: 0,
                    };
                    for lane in 0..32 {
                        let (c, r) = (lane / 2, 2 * pair + lane % 2);
                        // The trellis runs from the high bit of each u32 down: its 16-bit word m is the m ^ 1st in memory.
                        let end = (p.hi[c * 16 + r] as usize + 1) * 32 - p.sh[c * 16 + r] as usize;
                        let m = (end - 1) / 16;
                        let (last, prev) = (m ^ 1, ((m + words - 1) % words) ^ 1);
                        (o.last[lane], o.prev[lane], o.shift[lane]) =
                            (last as u16, prev as u16, ((m + 1) * 16 - end) as u16);
                        o.last_far |= ((last >= 64) as u32) << lane;
                        o.prev_far |= ((prev >= 64) as u32) << lane;
                    }
                    o
                })
            })
        })
    });

    pub(super) fn available() -> bool {
        #[cfg(test)]
        if super::EXACT.load(std::sync::atomic::Ordering::Relaxed) {
            return false;
        }
        crate::sys::cpu::vbmi2()
    }

    #[repr(align(64))]
    struct Block([[i16; 32]; 64]);

    /// Eight tiles (128 inputs by 16 outputs) as int16 pairs. REGS: registers a tile fills, 1, 2 or 4.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx512vbmi2")]
    fn decode<const REGS: usize>(tiles: &[u8], plan: &[Pair; 8], out: &mut Block) {
        let (lo, hi) = (
            _mm512_set1_epi16(0xD12Du16 as i16),
            _mm512_set1_epi16(0x83DCu16 as i16),
        );
        let (ones, mid) = (_mm512_set1_epi8(1), _mm512_set1_epi16(512));
        for (tile, out) in tiles
            .chunks_exact(tiles.len() / 8)
            .zip(out.0.as_chunks_mut::<8>().0)
        {
            let mut w = [_mm512_setzero_si512(); 4];
            for (w, part) in w[..REGS].iter_mut().zip(tile.chunks(64)) {
                *w = load_start(part);
            }
            for (pair, out) in plan.iter().zip(out) {
                let pick = |idx: &[u16; 32], far: u32| {
                    let i = load_u16x32(idx);
                    match REGS {
                        1 => _mm512_permutexvar_epi16(i, w[0]),
                        2 => _mm512_permutex2var_epi16(w[0], i, w[1]),
                        _ => _mm512_mask_blend_epi16(
                            far,
                            _mm512_permutex2var_epi16(w[0], i, w[1]),
                            _mm512_permutex2var_epi16(w[2], i, w[3]),
                        ),
                    }
                };
                let state = _mm512_shrdv_epi16(
                    pick(&pair.last, pair.last_far),
                    pick(&pair.prev, pair.prev_far),
                    load_u16x32(&pair.shift),
                );
                // The two halves of state * MUL1_MULT mod 2^32, then the sum of its four bytes.
                let a = _mm512_mullo_epi16(state, lo);
                let b =
                    _mm512_add_epi16(_mm512_mulhi_epu16(state, lo), _mm512_mullo_epi16(state, hi));
                let sum =
                    _mm512_add_epi16(_mm512_maddubs_epi16(a, ones), _mm512_maddubs_epi16(b, ones));
                store_i16x32(out, _mm512_sub_epi16(sum, mid));
            }
        }
    }

    fn pair_bytes([a, b]: [i16; 2]) -> [u8; 4] {
        let (a, b) = (a.to_ne_bytes(), b.to_ne_bytes());
        [a[0], a[1], b[0], b[1]]
    }

    /// acc[t] = block * x[t] for T activations of 128 int16 values, `stride` apart.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    fn dot<const T: usize>(w: &Block, x: &[i16], stride: usize) -> [__m512i; T] {
        let x: [&[[i16; 2]; 64]; T] =
            std::array::from_fn(|t| x[t * stride..].as_chunks().0.first_chunk().unwrap());
        let mut acc = [_mm512_setzero_si512(); T];
        for (p, w) in w.0.iter().enumerate() {
            let w = load_i16x32(w);
            for (a, x) in acc.iter_mut().zip(x) {
                *a = _mm512_dpwssd_epi32(
                    *a,
                    w,
                    _mm512_set1_epi32(i32::from_ne_bytes(pair_bytes(x[p]))),
                );
            }
        }
        acc
    }

    /// The transformed activations as int16, with each 128-block's scale and offset (`BASE` times its sum).
    pub(super) struct Input {
        x: Vec<i16>,
        scale: Vec<[f32; 2]>,
        cols: usize,
    }

    on_cpu! { vbmi2 =>
        /// `suh` holds `cols` halves.
        pub(super) fn input(suh: &[u8], x: &[f32], cols: usize) -> Input {
            let n = x.len() / cols;
            let mut o = Input { x: vec![0; x.len()], scale: vec![[0.0; 2]; n * cols / HAD], cols };
            for ((b, src), dst) in x.chunks_exact(HAD).enumerate().zip(o.x.chunks_exact_mut(HAD)) {
                let s = suh[2 * (b * HAD % cols)..][..2 * HAD].as_chunks::<32>().0;
                let parts = src.as_chunks::<16>().0;
                let mut v: [__m512; 8] = std::array::from_fn(|i| {
                    _mm512_mul_ps(load_f32x16(&parts[i]), _mm512_cvtph_ps(load_u8x32(&s[i])))
                });
                fwht(&mut v);
                let max = v.iter().fold(0f32, |m, v| m.max(_mm512_reduce_max_ps(_mm512_abs_ps(*v))));
                if !(max > 0.0 && max.is_finite()) {
                    // Zeros stay zeros; an infinite or NaN activation makes the product NaN, as in floats.
                    if max != 0.0 || src.iter().any(|v| v.is_nan()) { o.scale[b] = [f32::NAN; 2]; }
                    continue;
                }
                let q = _mm512_set1_ps(32767.0 / max);
                let mut sum = 0;
                for (v, dst) in v.iter().zip(dst.as_chunks_mut::<16>().0) {
                    let w = _mm512_cvtps_epi32(_mm512_mul_ps(*v, q));
                    sum += _mm512_reduce_add_epi32(w);
                    store_i16x16(dst, _mm512_cvtsepi32_epi16(w));
                }
                let d = max / 32767.0;
                o.scale[b] = [STEP * d, BASE * d * sum as f32];
            }
            o
        }
    }

    /// `fwht128_inplace` of one block.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn fwht(v: &mut [__m512; 8]) {
        let swap = [
            _mm512_setr_epi32(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14),
            _mm512_setr_epi32(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13),
            _mm512_setr_epi32(4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11),
            _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7),
        ];
        let norm = _mm512_set1_ps((1.0f32 / HAD as f32).sqrt());
        for v in v.iter_mut() {
            for (idx, odd) in swap.iter().zip([0xAAAAu16, 0xCCCC, 0xF0F0, 0xFF00]) {
                let o = _mm512_permutexvar_ps(*idx, *v);
                *v = _mm512_mask_sub_ps(_mm512_add_ps(*v, o), odd, o, *v);
            }
            *v = _mm512_mul_ps(*v, norm);
        }
        for s in [1, 2, 4] {
            for i in (0..8).filter(|i| i & s == 0) {
                (v[i], v[i + s]) = (_mm512_add_ps(v[i], v[i + s]), _mm512_sub_ps(v[i], v[i + s]));
            }
        }
    }

    on_cpu! { vbmi2 =>
        /// One 128-row band of the product: `out[t]` for every activation. `trellis` and `svh` are the band's.
        pub(super) fn band(trellis: &[u8], svh: &[u8], k2: u8, x: &Input, scale: f32, out: &mut [f32]) {
            const T: usize = 12;
            let (k, cols, n) = (k2 as usize, x.cols, out.len() / HAD);
            let (plan, blocks) = (PAIRS[k].as_ref().unwrap(), cols / HAD);
            assert!(trellis.len() == HAD * cols / 16 * k && svh.len() == 2 * HAD && x.x.len() == n * cols && x.scale.len() == n * blocks);
            let mut w = Block([[0; 32]; 64]);
            out.fill(0.0);
            for (row, tiles) in trellis.chunks_exact(cols * k).enumerate() {
                for (b, tiles) in tiles.chunks_exact(HAD * k).enumerate() {
                    match k { ..=4 => decode::<1>(tiles, plan, &mut w), 5..=8 => decode::<2>(tiles, plan, &mut w), _ => decode::<4>(tiles, plan, &mut w) }
                    let mut put = |t: usize, acc: &[__m512i]| for (i, a) in acc.iter().enumerate() {
                        let [s, o] = x.scale[(t + i) * blocks + b];
                        let y = out[(t + i) * HAD + row * 16..].first_chunk_mut().unwrap();
                        let v = _mm512_fmadd_ps(_mm512_cvtepi32_ps(*a), _mm512_set1_ps(s), _mm512_set1_ps(o));
                        let sum = _mm512_add_ps(load_f32x16(y), v);
                        store_f32x16(y, sum);
                    };
                    let src = |t: usize| &x.x[t * cols + b * HAD..];
                    let mut t = 0;
                    while t + T <= n { put(t, &dot::<T>(&w, src(t), cols)); t += T; }
                    while t + 4 <= n { put(t, &dot::<4>(&w, src(t), cols)); t += 4; }
                    while t < n { put(t, &dot::<1>(&w, src(t), cols)); t += 1; }
                }
            }
            let sc = _mm512_set1_ps(scale);
            for y in out.chunks_exact_mut(HAD) {
                let y = y.as_chunks_mut::<16>().0;
                let mut v: [__m512; 8] = std::array::from_fn(|i| load_f32x16(&y[i]));
                fwht(&mut v);
                for ((v, y), s) in v.iter().zip(y).zip(svh.as_chunks::<32>().0) {
                    let s = _mm512_mul_ps(_mm512_cvtph_ps(load_u8x32(s)), sc);
                    store_f32x16(y, _mm512_mul_ps(*v, s));
                }
            }
        }
    }
}

/// Zero-copy EXL3 matrix-vector product directly from mmapped `trellis` + `suh` + `svh`:
/// `y = scale * svh * H_128(inner_rm @ H_128(suh * x))`.
pub fn matvec(
    spec: Exl3Slice,
    data: &[u8],
    cols: usize,
    rows: usize,
    x: &[f32],
    y: &mut [f32],
    scale: f32,
) {
    matmul(spec, data, cols, rows, x, 1, y, scale)
}

/// Zero-copy batched EXL3 matrix-matrix product (`n_tokens` tokens, decoding each tile once across all tokens).
pub fn matmul(
    spec: Exl3Slice,
    data: &[u8],
    cols: usize,
    rows: usize,
    x: &[f32],
    n_tokens: usize,
    out: &mut [f32],
    scale: f32,
) {
    #[cfg(target_arch = "x86_64")]
    if n_tokens > 0 && simd::available() {
        assert!(
            x.len() == n_tokens * cols
                && out.len() == n_tokens * rows
                && cols.is_multiple_of(HAD)
                && rows.is_multiple_of(HAD)
        );
        let trellis = &data[spec.trellis_off..spec.trellis_off + spec.trellis_len];
        let suh = &data[spec.suh_off..spec.suh_off + 2 * cols];
        let svh = &data[spec.svh_off..spec.svh_off + 2 * rows];
        let input = simd::input(suh, x, cols);
        let bytes = trellis.len() / (rows / HAD);
        let product = |out: &mut [f32]| {
            parallel::chunks(out, n_tokens * HAD, |i, y| {
                simd::band(
                    &trellis[i * bytes..][..bytes],
                    &svh[i * 2 * HAD..][..2 * HAD],
                    spec.k2,
                    &input,
                    scale,
                    y,
                );
            })
        };
        if n_tokens == 1 {
            product(out);
            return spec.place(out);
        }
        let mut bands = vec![0.0f32; n_tokens * rows];
        product(&mut bands);
        for (t, dst) in out.chunks_exact_mut(rows).enumerate() {
            for (band, dst) in dst.chunks_exact_mut(HAD).enumerate() {
                dst.copy_from_slice(&bands[(band * n_tokens + t) * HAD..][..HAD]);
            }
            spec.place(dst);
        }
        return;
    }
    matmul_scalar(spec, data, cols, rows, x, n_tokens, out, scale, |_| {})
}

/// Makes the CPU use `matmul_scalar`, as the reference of a test that runs alone.
#[cfg(test)]
pub(crate) static EXACT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Buffers of `expert`, one per thread.
#[derive(Default)]
pub struct ExpertScratch {
    x: Vec<f32>,
    mid: Vec<f32>,
    band: Vec<f32>,
}

/// One expert on one thread: `out = down @ act(up @ x)` for the activations `xs`, a row each, with the bits of two
/// `matmul`s. The intermediate rows never leave the thread's cache. False when this CPU has no SIMD kernel, or a matrix
/// has another row order than its own: nothing is written then.
#[allow(clippy::too_many_arguments)]
pub fn expert(
    (up, up_data, up_scale): (Exl3Slice, &[u8], f32),
    (down, down_data, down_scale): (Exl3Slice, &[u8], f32),
    latent: usize,
    ff: usize,
    xs: &[&[f32]],
    act: impl Fn(&mut [f32]),
    s: &mut ExpertScratch,
    out: &mut [f32],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if simd::available()
        && up.groups == [1, 1]
        && down.groups == [1, 1]
        && latent.is_multiple_of(HAD)
        && ff.is_multiple_of(HAD)
    {
        let n = xs.len();
        assert!(xs.iter().all(|x| x.len() == latent) && out.len() == n * latent);
        let product = |spec: Exl3Slice,
                       data: &[u8],
                       scale: f32,
                       x: &[f32],
                       cols: usize,
                       y: &mut [f32],
                       band: &mut Vec<f32>| {
            let rows = y.len() / n;
            let trellis = &data[spec.trellis_off..spec.trellis_off + spec.trellis_len];
            let svh = &data[spec.svh_off..spec.svh_off + 2 * rows];
            band.resize(n * HAD, 0.0);
            let input = simd::input(&data[spec.suh_off..spec.suh_off + 2 * cols], x, cols);
            for (b, (tr, sv)) in trellis
                .chunks_exact(trellis.len() / (rows / HAD))
                .zip(svh.chunks_exact(2 * HAD))
                .enumerate()
            {
                simd::band(tr, sv, spec.k2, &input, scale, band);
                for (y, src) in y.chunks_exact_mut(rows).zip(band.chunks_exact(HAD)) {
                    y[b * HAD..][..HAD].copy_from_slice(src);
                }
            }
        };
        s.x.clear();
        for x in xs {
            s.x.extend_from_slice(x);
        }
        s.mid.resize(n * ff, 0.0);
        product(up, up_data, up_scale, &s.x, latent, &mut s.mid, &mut s.band);
        s.mid.chunks_exact_mut(ff).for_each(act);
        product(down, down_data, down_scale, &s.mid, ff, out, &mut s.band);
        return true;
    }
    let _ = (
        up, up_data, up_scale, down, down_data, down_scale, latent, ff, xs, act, s, out,
    );
    false
}

/// A product of one matrix whose blocks of 128 outputs can go to different threads.
pub struct Banded<'a> {
    trellis: &'a [u8],
    svh: &'a [u8],
    k2: u8,
    rows: usize,
    n: usize,
    #[cfg(target_arch = "x86_64")]
    input: simd::Input,
}
impl<'a> Banded<'a> {
    /// For the activations `x`, one row after the other. None when this CPU has no SIMD kernel, or the matrix has
    /// another row order than its own.
    pub fn new(spec: Exl3Slice, data: &'a [u8], cols: usize, rows: usize, x: &[f32]) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if simd::available() && spec.groups == [1, 1] && cols.is_multiple_of(HAD) && rows.is_multiple_of(HAD) {
            assert!(cols > 0 && x.len().is_multiple_of(cols));
            return Some(Self {
                trellis: &data[spec.trellis_off..][..spec.trellis_len],
                svh: &data[spec.svh_off..][..2 * rows],
                k2: spec.k2,
                rows,
                n: x.len() / cols,
                input: simd::input(&data[spec.suh_off..][..2 * cols], x, cols),
            });
        }
        let _ = (spec, data, cols, rows, x);
        None
    }
    pub fn bands(&self) -> usize {
        self.rows / HAD
    }
    /// Outputs `128 * b` to `128 * b + 127` of each activation.
    pub fn band(&self, b: usize) -> Vec<f32> {
        let mut out = vec![0.0; self.n * HAD];
        #[cfg(target_arch = "x86_64")]
        {
            let len = self.trellis.len() / self.bands();
            simd::band(&self.trellis[b * len..][..len], &self.svh[b * 2 * HAD..][..2 * HAD], self.k2, &self.input, 1.0, &mut out);
        }
        out
    }
}

/// Several matrices at once, each split over the threads: `act(matrix @ x)` for each, a row per activation.
pub fn banded(products: &[Banded], act: impl Fn(&mut [f32]) + Sync) -> Vec<Vec<f32>> {
    let parts: Vec<(usize, usize)> = products.iter().enumerate().flat_map(|(i, p)| (0..p.bands()).map(move |b| (i, b))).collect();
    let done = parallel::map(parts.len(), |k| {
        let mut y = products[parts[k].0].band(parts[k].1);
        act(&mut y);
        y
    });
    let mut out: Vec<Vec<f32>> = products.iter().map(|p| vec![0.0; p.n * p.rows]).collect();
    for (&(i, b), y) in parts.iter().zip(&done) {
        for (row, y) in out[i].chunks_exact_mut(products[i].rows).zip(y.chunks_exact(HAD)) {
            row[b * HAD..][..HAD].copy_from_slice(y);
        }
    }
    out
}

/// The product in f32 with the codebook as EXL3 defines it: the reference, and the path of CPUs without AVX-512 VBMI2.
/// `adjust` sees every decoded tile.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_scalar(
    spec: Exl3Slice,
    data: &[u8],
    cols: usize,
    rows: usize,
    x: &[f32],
    n_tokens: usize,
    out: &mut [f32],
    scale: f32,
    adjust: impl Fn(&mut [f32; 256]) + Sync,
) {
    if n_tokens == 0 {
        return;
    }
    debug_assert_eq!(x.len(), n_tokens * cols);
    debug_assert_eq!(out.len(), n_tokens * rows);

    let trellis = &data[spec.trellis_off..spec.trellis_off + spec.trellis_len];
    let suh = &data[spec.suh_off..spec.suh_off + 2 * cols];
    let svh = &data[spec.svh_off..spec.svh_off + 2 * rows];

    let mut xr = vec![0.0f32; n_tokens * cols];
    for t in 0..n_tokens {
        let src = &x[t * cols..(t + 1) * cols];
        let dst = &mut xr[t * cols..(t + 1) * cols];
        for i in 0..cols {
            dst[i] = src[i] * half::read(suh, i);
        }
        fwht128_inplace(dst);
    }

    let kt = cols / 16;
    let tile_b = 16 * (spec.k2 as usize);
    let row_tile_bytes = kt * tile_b;
    let k2 = spec.k2;
    let n_bands = rows / HAD;

    let mut band_outs = vec![0.0f32; n_bands * n_tokens * HAD];
    parallel::chunks(&mut band_outs, n_tokens * HAD, |band, b_out| {
        let mut tile = [0.0f32; 256];
        for sub_ot in 0..8 {
            let ot = band * 8 + sub_ot;
            let row_tiles = &trellis[ot * row_tile_bytes..(ot + 1) * row_tile_bytes];
            for it in 0..kt {
                unpack_tile(&row_tiles[it * tile_b..(it + 1) * tile_b], k2, &mut tile);
                adjust(&mut tile);
                #[cfg(target_arch = "x86_64")]
                if crate::sys::cpu::fma_f16c() {
                    vector_decode::add_products(&tile, &xr, cols, it, b_out, sub_ot);
                    continue;
                }
                for t in 0..n_tokens {
                    let x_sub = &xr[t * cols + it * 16..t * cols + (it + 1) * 16];
                    let y_sub = &mut b_out[t * HAD + sub_ot * 16..t * HAD + (sub_ot + 1) * 16];
                    for c in 0..16 {
                        let row = &tile[c * 16..(c + 1) * 16];
                        let mut s = 0.0f32;
                        for r in 0..16 {
                            s += row[r] * x_sub[r];
                        }
                        y_sub[c] += s;
                    }
                }
            }
        }
        let r0 = band * HAD;
        for t in 0..n_tokens {
            let y_band = &mut b_out[t * HAD..(t + 1) * HAD];
            fwht128_inplace(y_band);
            for i in 0..HAD {
                y_band[i] *= half::read(svh, r0 + i) * scale;
            }
        }
    });

    for t in 0..n_tokens {
        let dst = &mut out[t * rows..(t + 1) * rows];
        for band in 0..n_bands {
            let src = &band_outs[(band * n_tokens + t) * HAD..(band * n_tokens + t + 1) * HAD];
            dst[band * HAD..(band + 1) * HAD].copy_from_slice(src);
        }
        spec.place(dst);
    }
}

/// Unpack one 128-row band (`band * 128 .. (band + 1) * 128`) of a dense EXL3 matrix into `[128, cols]` f32 weights:
/// `W_rm = diag(svh) @ H_128_out @ inner_rm @ H_128_in @ diag(suh)`.
fn unpack_band_f32(
    trellis: &[u8],
    suh: &[u8],
    svh: &[u8],
    k2: u8,
    cols: usize,
    band: usize,
    slab: &mut [f32],
) {
    debug_assert_eq!(slab.len(), HAD * cols);
    let kt = cols / 16;
    let tile_b = 16 * (k2 as usize);
    let row_tile_bytes = kt * tile_b;
    let mut tile = [0.0f32; 256];

    // 1. Decode 8 × kt tiles into slab[r * cols + c] (r in 0..128, c in 0..cols).
    for sub_ot in 0..8 {
        let ot = band * 8 + sub_ot;
        let row_tiles = &trellis[ot * row_tile_bytes..(ot + 1) * row_tile_bytes];
        for it in 0..kt {
            unpack_tile(&row_tiles[it * tile_b..(it + 1) * tile_b], k2, &mut tile);
            for c in 0..16 {
                let dst = &mut slab[(sub_ot * 16 + c) * cols + it * 16..][..16];
                dst.copy_from_slice(&tile[c * 16..(c + 1) * 16]);
            }
        }
    }

    // 2. Apply H_128 along input axis (`cols`) and scale columns by `suh`.
    let suh_f: Vec<f32> = (0..cols).map(|i| half::read(suh, i)).collect();
    for r in 0..HAD {
        let row = &mut slab[r * cols..(r + 1) * cols];
        fwht128_inplace(row);
        for (v, &s) in row.iter_mut().zip(&suh_f) {
            *v *= s;
        }
    }

    // 3. Apply H_128 along output axis (`128` rows of this band) and scale rows by `svh`.
    let r0 = band * HAD;
    let svh_f: [f32; HAD] = std::array::from_fn(|i| half::read(svh, r0 + i));
    let mut col_buf = [0.0f32; HAD];
    for c in 0..cols {
        for r in 0..HAD {
            col_buf[r] = slab[r * cols + c];
        }
        fwht128_inplace(&mut col_buf);
        for r in 0..HAD {
            slab[r * cols + c] = col_buf[r] * svh_f[r];
        }
    }
}

/// Unpack a full dense EXL3 matrix (`[trellis | suh | svh]`) in parallel 128-row bands directly into `Q8_0`
/// (34 bytes per 32 values), keeping peak temporary RAM to ~1.5 MB per thread.
pub fn unpack_dense_to_q8_0(src: &[u8], k2: u8, cols: usize, rows: usize) -> io::Result<Vec<u8>> {
    ensure!(
        rows.is_multiple_of(HAD),
        "EXL3 dense matrix of {rows} rows: not a multiple of {HAD}"
    );
    unpack_bands_to_q8_0(src, k2, cols, rows, 0..rows / HAD)
}

/// `unpack_dense_to_q8_0` for some of the 128-row bands.
pub fn unpack_bands_to_q8_0(
    src: &[u8],
    k2: u8,
    cols: usize,
    rows: usize,
    bands: std::ops::Range<usize>,
) -> io::Result<Vec<u8>> {
    ensure!(
        bands.start <= bands.end && bands.end <= rows / HAD,
        "EXL3 bands {bands:?} of {rows} rows"
    );
    ensure!(is_valid_k2(k2), "unsupported EXL3 k2={k2}");
    ensure!(
        cols.is_multiple_of(HAD) && rows.is_multiple_of(HAD),
        "EXL3 dense matrix dims {rows}x{cols} must be multiples of {HAD}"
    );
    let tr_len = trellis_bytes(cols, rows, k2);
    let need = tr_len + 2 * (cols + rows);
    ensure!(
        src.len() >= need,
        "EXL3 dense tensor truncated ({} < {need})",
        src.len()
    );

    let trellis = &src[..tr_len];
    let suh = &src[tr_len..tr_len + 2 * cols];
    let svh = &src[tr_len + 2 * cols..need];

    let row_q8_bytes = (cols / 32) * 34;
    let band_q8_bytes = HAD * row_q8_bytes;
    let mut out = vec![0u8; bands.len() * band_q8_bytes];

    ensure!(cols > 0, "EXL3 matrix without columns");
    parallel::chunks_with(
        &mut out,
        band_q8_bytes,
        || vec![0.0f32; HAD * cols],
        |slab, band, dst_band| {
            unpack_band_f32(trellis, suh, svh, k2, cols, bands.start + band, slab);
            super::kquant::q8_0(slab, dst_band);
        },
    );

    Ok(out)
}

/// Unpack a full dense EXL3 matrix into row-major `f32[rows * cols]` (for testing / small matrices).
pub fn unpack_dense_to_f32(src: &[u8], k2: u8, cols: usize, rows: usize) -> io::Result<Vec<f32>> {
    ensure!(is_valid_k2(k2), "unsupported EXL3 k2={k2}");
    ensure!(
        cols.is_multiple_of(HAD) && rows.is_multiple_of(HAD),
        "EXL3 dims {rows}x{cols} must be multiples of {HAD}"
    );
    let tr_len = trellis_bytes(cols, rows, k2);
    let need = tr_len + 2 * (cols + rows);
    ensure!(
        src.len() >= need,
        "EXL3 tensor truncated ({} < {need})",
        src.len()
    );
    let trellis = &src[..tr_len];
    let suh = &src[tr_len..tr_len + 2 * cols];
    let svh = &src[tr_len + 2 * cols..need];

    let mut out = vec![0.0f32; rows * cols];
    ensure!(cols > 0, "EXL3 matrix without columns");
    parallel::chunks(&mut out, HAD * cols, |band, dst| {
        unpack_band_f32(trellis, suh, svh, k2, cols, band, dst);
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_q8_0(b: &[u8], y: &mut [f32]) {
        for (b, y) in b.chunks_exact(34).zip(y.as_chunks_mut::<32>().0) {
            crate::cpu::quant::dequantize_q8_0_block(b, y);
        }
    }

    fn lcg(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 32) as u32
    }

    #[test]
    fn fwht128_is_self_inverse() {
        let orig: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.137).sin()).collect();
        let mut x = orig.clone();
        fwht128_inplace(&mut x);
        fwht128_inplace(&mut x);
        for (a, b) in orig.iter().zip(&x) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
    }

    #[test]
    fn mul1_table_matches_exact_formula() {
        let tbl = &*MUL1_TABLE;
        // State 0 -> x = 0 -> bsum = 0 -> f16(1024 * f16(0x1EEE) + f16(0xC931))
        let k_inv = f64::from(half::to_f32(0x1EEE));
        let k_bias = f64::from(half::to_f32(0xC931));
        assert_eq!(
            tbl[0],
            half::to_f32(half::from_f64(1024.0 * k_inv + k_bias))
        );
        // Spot check state 1: 0x83DCD12D -> bytes 0x2D + 0xD1 + 0xDC + 0x83 = 45 + 209 + 220 + 131 = 605
        assert_eq!(
            tbl[1],
            half::to_f32(half::from_f64((1024.0 + 605.0) * k_inv + k_bias))
        );
    }

    /// The int16 kernels leave out the codebook's rounding to fp16 and nothing else: beside the product with an unrounded
    /// codebook only the activations' 16 bits are left. Every rate, and batches that use every tile width.
    #[test]
    fn simd_products_differ_from_scalar_by_the_codebook_rounding() {
        const STEP: f32 = 0.00676727294921875;
        let (cols, rows, seed) = (384usize, 256usize, &mut 0x51DEu64);
        let rms = |a: &[f32], b: &[f32]| {
            (a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f32>()
                / b.iter().map(|b| b * b).sum::<f32>())
            .sqrt()
        };
        let (mut unrounded, mut rounded) = (0f32, 0f32);
        for k2 in [2u8, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16] {
            let tr = trellis_bytes(cols, rows, k2);
            let mut b: Vec<u8> = (0..tr).map(|_| (lcg(seed) >> 7) as u8).collect();
            for _ in 0..cols + rows {
                b.extend(half::from_f32(((lcg(seed) % 200) as f32 - 99.5) / 100.0).to_le_bytes());
            }
            let spec = Exl3Slice::dense(cols, rows, b.len(), [1, 1]).unwrap();
            for n in [1usize, 3, 4, 13, 30] {
                let mut x: Vec<f32> = (0..n * cols)
                    .map(|_| (lcg(seed) % 4001) as f32 / 1000.0 - 2.0)
                    .collect();
                x[..HAD].fill(0.0);
                let (mut y, mut exact, mut plain) = (
                    vec![0f32; n * rows],
                    vec![0f32; n * rows],
                    vec![0f32; n * rows],
                );
                matmul(spec, &b, cols, rows, &x, n, &mut y, 1.5);
                matmul_scalar(spec, &b, cols, rows, &x, n, &mut exact, 1.5, |_| {});
                // Half an fp16 step is less than half a codebook step, so rounding back finds the exact entry.
                matmul_scalar(spec, &b, cols, rows, &x, n, &mut plain, 1.5, |t| {
                    for v in t {
                        *v = ((*v + 10.3828125) / STEP).round() * STEP - 10.3828125;
                    }
                });
                for ((y, e), p) in y
                    .chunks(rows)
                    .zip(exact.chunks(rows))
                    .zip(plain.chunks(rows))
                {
                    (unrounded, rounded) = (unrounded.max(rms(y, p)), rounded.max(rms(y, e)));
                }
            }
        }
        println!(
            "relative error {unrounded:e} without the codebook's rounding, {rounded:e} with it"
        );
        assert!(
            unrounded < 5e-5 && rounded < 1e-3,
            "relative error {unrounded:e}, {rounded:e}"
        );
    }

    #[test]
    fn a_fused_expert_has_the_bits_of_two_products() {
        let (latent, ff, seed) = (256usize, 640usize, &mut 99u64);
        let act = |v: &mut [f32]| {
            for v in v {
                *v = v.max(0.0);
            }
        };
        for (ku, kd) in [(4u8, 5u8), (12, 8)] {
            let mut blob = |cols, rows, k2| {
                let mut b: Vec<u8> = (0..trellis_bytes(cols, rows, k2))
                    .map(|_| (lcg(seed) >> 7) as u8)
                    .collect();
                for _ in 0..cols + rows {
                    b.extend(
                        half::from_f32(((lcg(seed) % 200) as f32 - 99.5) / 100.0).to_le_bytes(),
                    );
                }
                let spec = Exl3Slice::dense(cols, rows, b.len(), [1, 1]).unwrap();
                (spec, b)
            };
            let ((u, ub), (d, db)) = (blob(latent, ff, ku), blob(ff, latent, kd));
            for n in [1usize, 5, 48] {
                let x: Vec<f32> = (0..n * latent).map(|i| (i as f32 * 0.7).sin()).collect();
                let (mut mid, mut want, mut y) = (
                    vec![0f32; n * ff],
                    vec![0f32; n * latent],
                    vec![0f32; n * latent],
                );
                matmul(u, &ub, latent, ff, &x, n, &mut mid, 1.5);
                act(&mut mid);
                matmul(d, &db, ff, latent, &mid, n, &mut want, 0.5);
                let xs: Vec<&[f32]> = x.chunks(latent).collect();
                if expert(
                    (u, &ub, 1.5),
                    (d, &db, 0.5),
                    latent,
                    ff,
                    &xs,
                    act,
                    &mut ExpertScratch::default(),
                    &mut y,
                ) {
                    assert!(
                        y.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "K {ku}/{kd} n {n}"
                    );
                }
                // The same bits again when the blocks of outputs go to different threads.
                if let Some(up) = Banded::new(u, &ub, latent, ff, &x) {
                    let mid = banded(&[up], |_| ());
                    let mut plain = vec![0f32; n * ff];
                    matmul(u, &ub, latent, ff, &x, n, &mut plain, 1.0);
                    assert!(mid[0].iter().zip(&plain).all(|(a, b)| a.to_bits() == b.to_bits()), "K {ku} n {n}");
                }
            }
        }
    }

    #[test]
    fn a_nan_activation_reaches_the_product() {
        let b = vec![0x5Au8; dense_bytes(256, 128, 4)];
        let spec = Exl3Slice::dense(256, 128, b.len(), [1, 1]).unwrap();
        for bad in [f32::NAN, f32::INFINITY] {
            let (mut x, mut y) = (vec![1f32; 256], vec![0f32; 128]);
            x[200] = bad;
            matvec(spec, &b, 256, 128, &x, &mut y, 1.0);
            assert!(y.iter().all(|v| !v.is_finite()));
        }
    }

    #[test]
    fn matvec_matmul_and_q8_unpack_match_reference_across_all_rates() {
        let (cols, rows) = (256usize, 128usize);
        let mut seed = 0xCAFE_BABEu64;
        for &k2 in &[2u8, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16] {
            let tr_len = trellis_bytes(cols, rows, k2);
            let mut blob = vec![0u8; tr_len + 2 * (cols + rows)];
            for b in &mut blob[..tr_len] {
                *b = (lcg(&mut seed) & 0xFF) as u8;
            }
            for i in 0..cols {
                let s = ((lcg(&mut seed) % 200) as f32 / 100.0 - 1.0) * 0.05;
                blob[tr_len + 2 * i..tr_len + 2 * i + 2]
                    .copy_from_slice(&half::from_f32(s).to_le_bytes());
            }
            for i in 0..rows {
                let s = 0.5 + (lcg(&mut seed) % 100) as f32 / 100.0;
                let off = tr_len + 2 * cols + 2 * i;
                blob[off..off + 2].copy_from_slice(&half::from_f32(s).to_le_bytes());
            }

            let w_ref = unpack_dense_to_f32(&blob, k2, cols, rows).unwrap();
            let x: Vec<f32> = (0..3 * cols).map(|i| ((i as f32) * 0.31).cos()).collect();

            // Reference matmul y_ref = W_ref @ x
            let mut y_ref = vec![0.0f32; 3 * rows];
            for t in 0..3 {
                for r in 0..rows {
                    let mut s = 0.0f32;
                    for c in 0..cols {
                        s += w_ref[r * cols + c] * x[t * cols + c];
                    }
                    y_ref[t * rows + r] = s;
                }
            }

            let spec = Exl3Slice {
                k2,
                trellis_off: 0,
                trellis_len: tr_len,
                suh_off: tr_len,
                svh_off: tr_len + 2 * cols,
                groups: [1, 1],
            };

            let peak = y_ref.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            // 1. On-the-fly single-token matvec
            let mut y_mv = vec![0.0f32; rows];
            matvec(spec, &blob, cols, rows, &x[..cols], &mut y_mv, 1.0);
            let max_err_mv = y_mv
                .iter()
                .zip(&y_ref[..rows])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err_mv < 1e-3 * peak,
                "k2={k2}: matvec max_err={max_err_mv}"
            );

            // 2. On-the-fly batched matmul
            let mut y_mm = vec![0.0f32; 3 * rows];
            matmul(spec, &blob, cols, rows, &x, 3, &mut y_mm, 1.0);
            let max_err_mm = y_mm
                .iter()
                .zip(&y_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err_mm < 1e-3 * peak,
                "k2={k2}: matmul max_err={max_err_mm}"
            );

            // 3. Dense Q8_0 unpack accuracy
            let q8 = unpack_dense_to_q8_0(&blob, k2, cols, rows).unwrap();
            let mut row_f = vec![0.0f32; cols];
            let rb = (cols / 32) * 34;
            let mut max_q8_err = 0.0f32;
            for r in 0..rows {
                decode_q8_0(&q8[r * rb..(r + 1) * rb], &mut row_f);
                let dot: f32 = row_f.iter().zip(&x[..cols]).map(|(a, b)| a * b).sum();
                max_q8_err = max_q8_err.max((dot - y_ref[r]).abs());
            }
            assert!(max_q8_err < 2e-2, "k2={k2}: q8 max_err={max_q8_err}");
        }
    }
}
