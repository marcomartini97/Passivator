//! Matrices times a few rows, one by one. The lanes of a warp share a block of 256 weights, eight neighbours each, so that
//! every load of the warp is for few lines of the cache. For packed weights the input is rounded to bytes first (`round`),
//! once for all matrices that read it: four products then take one instruction.
#![no_std]
#![feature(f16)]
#![allow(unsafe_op_in_unsafe_fn, clippy::too_many_arguments)]
use common::*;
use crate::common::device::{dotprod::dp4a_s32, shared::SharedArray, local_id, group_id, barrier, subgroup};
use packed::*;
mod common;
#[path = "../../src/quant/grids.rs"]
mod grids;
mod packed;

/// The product of a row of `cols` weights and `x`.
#[inline(always)]
unsafe fn vector<T: Packed>(row: *const u8, x: *const f32, cols: usize, lane: usize) -> f32 {
    let at = T::places(lane);
    let mut sums = [0f32; 4];
    // `n` blocks, whose loads are on their way together.
    macro_rules! blocks {
        ($n:literal, $b:expr) => {{
            let (mut v, mut c) = ([[0f32; 8]; $n], [[[0f32; 4]; 2]; $n]);
            unrolled!(j < $n, {
                v[j] = T::eight(row, $b + j, lane);
                unrolled!(h < 2, { c[j][h] = (*(x.add(256 * ($b + j) + at[h]) as *const Four)).0; });
            });
            unrolled!(j < $n, { unrolled!(i < 8, { sums[i % 4] += v[j][i] * c[j][i / 4][i % 4]; }); });
        }};
    }
    let (count, mut b) = (cols / 256, 0);
    while b + 4 <= count {
        blocks!(4, b);
        b += 4;
    }
    while b < count {
        blocks!(1, b);
        b += 1;
    }
    // Only types without blocks of 256 have rows that end within one.
    if cols % 256 > 8 * lane {
        blocks!(1, count);
    }
    sum((sums[0] + sums[1]) + (sums[2] + sums[3]))
}

/// As `vector`, for up to eight rows of `x`, which are `cols` values apart. The weights are read once. Every product has the
/// bits that `vector` gives it.
#[inline(always)]
unsafe fn vector_rows<T: Packed>(row: *const u8, x: *const f32, cols: usize, rows: usize, lane: usize) -> [f32; 8] {
    let at = T::places(lane);
    let mut sums = [[0f32; 4]; 8];
    let (count, mut b) = (cols / 256, 0);
    // The last block may end within the columns.
    while b < count + (cols % 256 > 8 * lane) as usize {
        let v = T::eight(row, b, lane);
        unrolled!(r < 8, {
            if r < rows {
                unrolled!(h < 2, {
                    let c = (*(x.add(r * cols + 256 * b + at[h]) as *const Four)).0;
                    unrolled!(i < 4, { sums[r][i] += v[4 * h + i] * c[i]; });
                });
            }
        });
        b += 1;
    }
    let mut out = [0f32; 8];
    unrolled!(r < 8, {
        if r < rows {
            out[r] = sum((sums[r][0] + sums[r][1]) + (sums[r][2] + sums[r][3]));
        }
    });
    out
}

/// The product of a row of packed weights and rounded input.
#[inline(always)]
unsafe fn coded<T: Coded>(table: *const u8, row: *const u8, x: *const u8, scales: *const f32, cols: usize, lane: usize) -> f32 {
    let mut total = 0.;
    // `n` blocks, whose loads are on their way together.
    macro_rules! blocks {
        ($n:literal, $b:expr) => {{
            let (mut w, mut c, mut d) = ([Bytes { codes: [0; 2], scale: 0., min: 0. }; $n], [[0u32; 2]; $n], [0f32; $n]);
            unrolled!(j < $n, {
                w[j] = T::bytes(row, $b + j, lane, table);
                c[j] = (*(x.add(256 * ($b + j) + 8 * lane) as *const Two)).0;
                d[j] = *scales.add(8 * ($b + j) + lane / 4);
            });
            unrolled!(j < $n, {
                let mut part = w[j].scale * dp4a_s32(w[j].codes[1], c[j][1], dp4a_s32(w[j].codes[0], c[j][0], 0)) as f32;
                if T::MIN {
                    part -= w[j].min * dp4a_s32(0x01010101, c[j][1], dp4a_s32(0x01010101, c[j][0], 0)) as f32;
                }
                total += d[j] * part;
            });
        }};
    }
    let (count, mut b) = (cols / 256, 0);
    while b + 4 <= count {
        blocks!(4, b);
        b += 4;
    }
    // Short rows have most of their blocks here.
    if b + 3 == count {
        blocks!(3, b);
        b += 3;
    }
    while b < count {
        blocks!(1, b);
        b += 1;
    }
    // Only type 8 has rows that end within a block.
    if cols % 256 > 8 * lane {
        blocks!(1, count);
    }
    sum(total)
}
#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct Two([u32; 2]);

/// `n` words of the host's memory.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_fetch(from: *const u32, to: *mut u32, n: u32) {
    let at = (group_id() * 256 + local_id()) as usize;
    if at < n as usize {
        *to.add(at) = *from.add(at);
    }
}
/// `n` values, a multiple of four, as the half floats that `tiles.rs` reads.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_half_rows(x: *const f32, out: *mut u64, n: u32) {
    let at = (group_id() * 256 + local_id()) as usize;
    if at < n as usize / 4 {
        let v = (*(x.add(4 * at) as *const Four)).0;
        let mut bits = 0;
        unrolled!(i < 4, { bits |= ((v[i] as f16).to_bits() as u64) << (16 * i); });
        *out.add(at) = bits;
    }
}
/// `n` values as signed bytes, for matrices whose input no other kernel rounded.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_round_rows(x: *const f32, out: *mut u8, n: u32) {
    let at = (group_id() * 32 + local_id()) as usize;
    round(*x.add(at), at, n as usize, out);
}

static mut TABLE: SharedArray<Four, 256, 16> = SharedArray::UNINIT;

/// The table of a type, if it has one, where all lanes of the block of `warps` find it.
#[inline(always)]
unsafe fn shared_table(kind: u32, warps: u32) -> *const u8 {
    let table = (*(&raw mut TABLE)).as_mut_ptr();
    macro_rules! tables {
        ($($kind:literal)*) => {
            match kind {
                $($kind => (<Type<$kind> as Coded>::table(), <Type<$kind> as Coded>::TABLE),)*
                _ => (core::ptr::null(), 0),
            }
        };
    }
    let (from, bytes) = tables!(16 17 18 19 21 22 23 29);
    let (mut own, threads) = (local_id() as usize, 32 * warps as usize);
    while 16 * own < bytes {
        *table.add(own) = *(from as *const Four).add(own);
        own += threads;
    }
    barrier();
    table as *const u8
}

/// Up to six matrices times the same rows of `x`. A matrix is four words: its address, its result's, its height and the bytes
/// of a row, its type and `which`. With `parts`, every part has a matrix `which` in place of an address, and reads the row in
/// `index`, or the one with its own number. `rounded`: the `n` values of `x` from `round`. `each`: rows of a matrix that a
/// warp makes, four unless `SMALL`. `warps`: those of a block. Matrices whose type has a table have the same type.
/// `SMALL`: only for types 0 and 108. Its code is a tenth as long, which counts for products of a few microseconds.
#[inline(always)]
unsafe fn products<const SMALL: bool>(
    parts: *const Part, index: *const u32, x: *const f32, rounded: *const u8, n: u32, cols: u32, rows: u32, each: u32, warps: u32,
    a0: u64, b0: u64, c0: u64, d0: u64,
    a1: u64, b1: u64, c1: u64, d1: u64,
    a2: u64, b2: u64, c2: u64, d2: u64,
    a3: u64, b3: u64, c3: u64, d3: u64,
    a4: u64, b4: u64, c4: u64, d4: u64,
    a5: u64, b5: u64, c5: u64, d5: u64,
) {
    let jobs = [[a0, b0, c0, d0], [a1, b1, c1, d1], [a2, b2, c2, d2], [a3, b3, c3, d3], [a4, b4, c4, d4], [a5, b5, c5, d5]];
    let mut table = core::ptr::null();
    if !parts.is_null() {
        // A block of parts that are not here has nothing to do, not even for the table.
        let of = |warp: u32| (warp / (c0 as u32).div_ceil(each)) % rows;
        let first = group_id() * warps;
        let (a, b) = (of(first), of(first + warps - 1));
        if a == b && (*parts.add(a as usize)).count == 0 {
            return;
        }
    }
    if !SMALL {
        table = shared_table(d0 as u32, warps);
    }
    // The matrix that this warp works on.
    // Every warp for itself. Those of a block have rows next to each other.
    let mut block = group_id() * warps + local_id() / 32;
    let (mut job, mut found) = (jobs[0], false);
    let mut tiles = 1;
    unrolled!(j < 6, {
        let these = (jobs[j][2] as u32).div_ceil(each);
        if !found {
            if block < these * rows {
                (job, tiles, found) = (jobs[j], these, true);
            } else {
                block -= these * rows;
            }
        }
    });
    if !found {
        return;
    }
    let (part, tile, height, stride) = ((block / tiles) as usize, block % tiles, job[2] as u32, (job[2] >> 32) as usize);
    let (kind, which) = (job[3] as u32, (job[3] >> 32) as u32);
    let (w, first) = if parts.is_null() {
        (job[0] as *const u8, part)
    } else {
        let p = &*parts.add(part);
        if p.count == 0 {
            return;
        }
        (p.matrix(which), p.first as usize)
    };
    // The way back reads the rows that the way in made, in order.
    let on = if index.is_null() { first } else { *index.add(first) as usize };
    let (y, cols) = ((job[1] as *mut f32).add(first * height as usize), cols as usize);
    let (scales, rounded, x) = ((rounded.add(n as usize) as *const f32).add(on * (cols / 32)), rounded.add(on * cols), x.add(on * cols));
    let sums = scales.wrapping_add(n as usize / 32);
    let lane = local_id() as usize % 32;
    macro_rules! rows {
        ($product:expr) => {{
            let mut r = tile * each;
            while r < ((tile + 1) * each).min(height) {
                let result = $product(w.add(r as usize * stride));
                if lane == 0 {
                    *y.add(r as usize) = result;
                }
                r += 1;
            }
        }};
    }
    macro_rules! kinds {
        ($($plain:literal)*; $($packed:literal $four:expr),*) => {
            match kind {
                $($plain => rows!(|row| vector::<Type<$plain>>(row, x, cols, lane)),)*
                $($packed if SMALL => rows!(|row| coded::<Type<$packed>>(table, row, rounded, scales, cols, lane)),)*
                $($packed => {
                    // Rows past the last are read as the last one, and not stored.
                    let row = |r: u32| w.add((tile * 4 + r).min(height - 1) as usize * stride);
                    let v = $four([row(0), row(1), row(2), row(3)]);
                    let r = tile * 4 + (lane / 16 * 2 + lane / 8 % 2) as u32;
                    if lane % 8 == 0 && r < height {
                        *y.add(r as usize) = v;
                    }
                })*
                _ => {}
            }
        };
    }
    if SMALL {
        kinds!(0; 108 |_: [*const u8; 4]| 0.);
    } else {
        kinds!(0 1 30 131 132 133 134;
            2 |w| coded_four::<Type<2>>(table, w, rounded, scales, cols, lane),
            3 |w| coded_four::<Type<3>>(table, w, rounded, scales, cols, lane),
            6 |w| coded_four::<Type<6>>(table, w, rounded, scales, cols, lane),
            7 |w| coded_four::<Type<7>>(table, w, rounded, scales, cols, lane),
            41 |w| coded_four::<Type<41>>(table, w, rounded, scales, cols, lane),
            42 |w| coded_four::<Type<42>>(table, w, rounded, scales, cols, lane),
            130 |w| coded_four::<Type<130>>(table, w, rounded, scales, cols, lane),
            8 |w| coded_four::<Type<8>>(table, w, rounded, scales, cols, lane),
            10 |w| coded_four::<Type<10>>(table, w, rounded, scales, cols, lane),
            11 |w| coded_four::<Type<11>>(table, w, rounded, scales, cols, lane),
            12 |w| grouped_four::<Type<12>>(table, w, rounded, scales, sums, cols, lane),
            13 |w| grouped_four::<Type<13>>(table, w, rounded, scales, sums, cols, lane),
            14 |w| coded_four::<Type<14>>(table, w, rounded, scales, cols, lane),
            16 |w| coded_four::<Type<16>>(table, w, rounded, scales, cols, lane),
            17 |w| coded_four::<Type<17>>(table, w, rounded, scales, cols, lane),
            18 |w| coded_four::<Type<18>>(table, w, rounded, scales, cols, lane),
            21 |w| coded_four::<Type<21>>(table, w, rounded, scales, cols, lane),
            22 |w| coded_four::<Type<22>>(table, w, rounded, scales, cols, lane),
            23 |w| grouped_four::<Type<23>>(table, w, rounded, scales, sums, cols, lane),
            19 |w| coded_four::<Type<19>>(table, w, rounded, scales, cols, lane),
            29 |w| coded_four::<Type<29>>(table, w, rounded, scales, cols, lane),
            39 |w| coded_four::<Type<39>>(table, w, rounded, scales, cols, lane),
            108 |w| coded_four::<Type<108>>(table, w, rounded, scales, cols, lane),
            114 |w| coded_four::<Type<114>>(table, w, rounded, scales, cols, lane));
    }
}
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_product_one(
    parts: *const Part, index: *const u32, x: *const f32, rounded: *const u8, n: u32, cols: u32, rows: u32, each: u32, warps: u32,
    a0: u64, b0: u64, c0: u64, d0: u64,
    a1: u64, b1: u64, c1: u64, d1: u64,
    a2: u64, b2: u64, c2: u64, d2: u64,
    a3: u64, b3: u64, c3: u64, d3: u64,
    a4: u64, b4: u64, c4: u64, d4: u64,
    a5: u64, b5: u64, c5: u64, d5: u64,
) {
    products::<false>(parts, index, x, rounded, n, cols, rows, each, warps, a0, b0, c0, d0, a1, b1, c1, d1, a2, b2, c2, d2, a3, b3, c3, d3, a4, b4, c4, d4, a5, b5, c5, d5)
}
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_product_small(
    parts: *const Part, index: *const u32, x: *const f32, rounded: *const u8, n: u32, cols: u32, rows: u32, each: u32, warps: u32,
    a0: u64, b0: u64, c0: u64, d0: u64,
    a1: u64, b1: u64, c1: u64, d1: u64,
    a2: u64, b2: u64, c2: u64, d2: u64,
    a3: u64, b3: u64, c3: u64, d3: u64,
    a4: u64, b4: u64, c4: u64, d4: u64,
    a5: u64, b5: u64, c5: u64, d5: u64,
) {
    products::<true>(parts, index, x, rounded, n, cols, rows, each, warps, a0, b0, c0, d0, a1, b1, c1, d1, a2, b2, c2, d2, a3, b3, c3, d3, a4, b4, c4, d4, a5, b5, c5, d5)
}

/// The products of four rows of packed weights, `stride` bytes apart, and a row of rounded input, which is read once. The
/// loads of all four are on their way together, and so are their sums. A lane gets the product of the row in its highest
/// bits. Every product has the bits that `coded` gives it.
#[inline(always)]
unsafe fn coded_four<T: Coded>(table: *const u8, rows: [*const u8; 4], x: *const u8, scales: *const f32, cols: usize, lane: usize) -> f32 {
    let mut total = [0f32; 4];
    macro_rules! blocks {
        ($n:literal, $b:expr) => {{
            let mut w = [[Bytes { codes: [0; 2], scale: 0., min: 0. }; 4]; $n];
            let (mut c, mut d) = ([[0u32; 2]; $n], [0f32; $n]);
            unrolled!(j < $n, {
                unrolled!(r < 4, { w[j][r] = T::bytes(rows[r], $b + j, lane, table); });
                c[j] = (*(x.add(256 * ($b + j) + 8 * lane) as *const Two)).0;
                d[j] = *scales.add(8 * ($b + j) + lane / 4);
            });
            unrolled!(j < $n, {
                let mut all = 0.;
                if T::MIN {
                    all = dp4a_s32(0x01010101, c[j][1], dp4a_s32(0x01010101, c[j][0], 0)) as f32;
                }
                unrolled!(r < 4, {
                    let w = &w[j][r];
                    let mut part = w.scale * dp4a_s32(w.codes[1], c[j][1], dp4a_s32(w.codes[0], c[j][0], 0)) as f32;
                    if T::MIN {
                        part -= w.min * all;
                    }
                    total[r] += d[j] * part;
                });
            });
        }};
    }
    let (count, mut b) = (cols / 256, 0);
    while b + 2 <= count {
        blocks!(2, b);
        b += 2;
    }
    // At most once. As an `if`, the compiler makes the loads above wait for each other in some types.
    while b < count {
        blocks!(1, b);
        b += 1;
    }
    // Only type 8 has rows that end within a block.
    if cols % 256 > 8 * lane {
        blocks!(1, count);
    }
    sums_of(total, lane)
}
/// The products of a row of packed weights and up to `R` rows of rounded input, whose weights are read once. A lane gets that of
/// the row in its highest bits. Every product has the bits that `coded` gives it.
#[inline(always)]
unsafe fn coded_rows<T: Coded, const R: usize>(table: *const u8, row: *const u8, x: *const u8, scales: *const f32, cols: usize, rows: usize, lane: usize) -> f32 {
    let mut total = [0f32; R];
    macro_rules! blocks {
        ($n:literal, $b:expr) => {{
            let mut w = [Bytes { codes: [0; 2], scale: 0., min: 0. }; $n];
            let (mut c, mut d) = ([[[0u32; 2]; R]; $n], [[0f32; R]; $n]);
            unrolled!(j < $n, {
                w[j] = T::bytes(row, $b + j, lane, table);
                unrolled!(r < R, {
                    // Rows that are not there repeat the last one.
                    let on = if r < rows { r } else { rows - 1 };
                    c[j][r] = (*(x.add(on * cols + 256 * ($b + j) + 8 * lane) as *const Two)).0;
                    d[j][r] = *scales.add(on * (cols / 32) + 8 * ($b + j) + lane / 4);
                });
            });
            unrolled!(j < $n, {
                unrolled!(r < R, {
                    let mut part = w[j].scale * dp4a_s32(w[j].codes[1], c[j][r][1], dp4a_s32(w[j].codes[0], c[j][r][0], 0)) as f32;
                    if T::MIN {
                        part -= w[j].min * dp4a_s32(0x01010101, c[j][r][1], dp4a_s32(0x01010101, c[j][r][0], 0)) as f32;
                    }
                    total[r] += d[j][r] * part;
                });
            });
        }};
    }
    let (count, mut b) = (cols / 256, 0);
    while b + 2 <= count {
        blocks!(2, b);
        b += 2;
    }
    if b < count {
        blocks!(1, b);
    }
    if cols % 256 > 8 * lane {
        blocks!(1, count);
    }
    sums_of(total, lane)
}
/// The sums over all lanes of `R` values. A lane gets that of the value in its highest bits.
#[inline(always)]
fn sums_of<const R: usize>(mut total: [f32; R], lane: usize) -> f32 {
    // As `sum` does it, but the lanes divide the rows between them: each step leaves a lane half as many.
    let swap = |v: f32, apart: usize| subgroup::shuffle(v, (lane ^ apart) as u32);
    if R == 8 {
        let up = lane & 16 != 0;
        unrolled!(i < 4, {
            let (a, b) = (total[i % R], total[(i + 4) % R]);
            total[i % R] = if up { b } else { a } + swap(if up { a } else { b }, 16);
        });
    }
    let (first, second) = if R == 8 { (8, 4) } else { (16, 8) };
    let up = lane & first != 0;
    unrolled!(i < 2, {
        let (a, b) = (total[i], total[i + 2]);
        total[i] = if up { b } else { a } + swap(if up { a } else { b }, first);
    });
    let up = lane & second != 0;
    let mut v = if up { total[1] } else { total[0] } + swap(if up { total[0] } else { total[1] }, second);
    if R == 4 {
        v += swap(v, 4);
    }
    v += swap(v, 2);
    v + swap(v, 1)
}
/// As `coded_four`, for types whose groups of 32 weights have a scale each. A lane takes whole groups, and the warp four blocks.
/// `sums`: those of each 32 bytes of the input.
#[inline(always)]
unsafe fn grouped_four<T: Grouped>(table: *const u8, rows: [*const u8; 4], x: *const u8, scales: *const f32, sums: *const f32, cols: usize, lane: usize) -> f32 {
    let mut total = [0f32; 4];
    let (count, g, mut b) = (cols / 256, lane % 8, lane / 8);
    while b < count {
        let mut w = [Group { codes: [0; 8], scale: 0., min: 0. }; 4];
        unrolled!(r < 4, { w[r] = T::group(rows[r], b, g, table); });
        let (c, d) = (eight_words(x.add(256 * b + 32 * g)), *scales.add(8 * b + g));
        let all = if T::MIN { *sums.add(8 * b + g) } else { 0. };
        unrolled!(r < 4, {
            let mut dot = 0;
            unrolled!(i < 8, { dot = dp4a_s32(w[r].codes[i], c[i], dot); });
            let mut part = w[r].scale * dot as f32;
            if T::MIN {
                part -= w[r].min * all;
            }
            total[r] += d * part;
        });
        b += 4;
    }
    sums_of(total, lane)
}
/// As `coded_rows`, for the types and in the way of `grouped_four`, which gives the same bits.
#[inline(always)]
unsafe fn grouped_rows<T: Grouped, const R: usize>(table: *const u8, row: *const u8, x: *const u8, scales: *const f32, sums: *const f32, cols: usize, rows: usize, lane: usize) -> f32 {
    let mut total = [0f32; R];
    let (count, g, mut b) = (cols / 256, lane % 8, lane / 8);
    while b < count {
        let w = T::group(row, b, g, table);
        let (mut c, mut d, mut all) = ([[0u32; 8]; R], [0f32; R], [0f32; R]);
        unrolled!(r < R, {
            // Rows that are not there repeat the last one.
            let on = if r < rows { r } else { rows - 1 };
            c[r] = eight_words(x.add(on * cols + 256 * b + 32 * g));
            d[r] = *scales.add(on * (cols / 32) + 8 * b + g);
            if T::MIN {
                all[r] = *sums.add(on * (cols / 32) + 8 * b + g);
            }
        });
        unrolled!(r < R, {
            let mut dot = 0;
            unrolled!(i < 8, { dot = dp4a_s32(w.codes[i], c[r][i], dot); });
            let mut part = w.scale * dot as f32;
            if T::MIN {
                part -= w.min * all[r];
            }
            total[r] += d[r] * part;
        });
        b += 4;
    }
    sums_of(total, lane)
}
/// As `products`, for packed weights only, with 2 to `R` rows of input that every matrix reads at once.
#[inline(always)]
unsafe fn products_of_rows<const R: usize>(rounded: *const u8, n: u32, cols: u32, rows: u32, each: u32, warps: u32, jobs: [[u64; 4]; 6]) {
    let table = shared_table(jobs[0][3] as u32, warps);
    let mut tile = group_id() * warps + local_id() / 32;
    let (mut job, mut found) = (jobs[0], false);
    unrolled!(j < 6, {
        let these = (jobs[j][2] as u32).div_ceil(each);
        if !found {
            if tile < these {
                (job, found) = (jobs[j], true);
            } else {
                tile -= these;
            }
        }
    });
    if !found {
        return;
    }
    let (w, y, height, stride) = (job[0] as *const u8, job[1] as *mut f32, job[2] as u32, (job[2] >> 32) as usize);
    let (scales, lane) = (rounded.add(n as usize) as *const f32, local_id() as usize % 32);
    let sums = scales.wrapping_add(n as usize / 32);
    // The row of input whose sum ends up here, once in every lane with these bits.
    let (own, once) = if R == 8 { ((lane >> 4 & 1) * 4 + (lane >> 3 & 1) * 2 + (lane >> 2 & 1), lane % 4 == 0) } else { ((lane >> 4 & 1) * 2 + (lane >> 3 & 1), lane % 8 == 0) };
    macro_rules! kinds {
        ($($packed:literal $product:expr),*) => {
            match job[3] as u32 {
                $($packed => {
                    let mut r = tile * each;
                    while r < ((tile + 1) * each).min(height) {
                        let v = $product(w.add(r as usize * stride));
                        if once && own < rows as usize {
                            *y.add(own * height as usize + r as usize) = v;
                        }
                        r += 1;
                    }
                })*
                _ => {}
            }
        };
    }
    kinds!(
        2 |w| coded_rows::<Type<2>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        3 |w| coded_rows::<Type<3>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        6 |w| coded_rows::<Type<6>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        7 |w| coded_rows::<Type<7>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        41 |w| coded_rows::<Type<41>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        42 |w| coded_rows::<Type<42>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        130 |w| coded_rows::<Type<130>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        8 |w| coded_rows::<Type<8>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        10 |w| coded_rows::<Type<10>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        11 |w| coded_rows::<Type<11>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        12 |w| grouped_rows::<Type<12>, R>(table, w, rounded, scales, sums, cols as usize, rows as usize, lane),
        13 |w| grouped_rows::<Type<13>, R>(table, w, rounded, scales, sums, cols as usize, rows as usize, lane),
        14 |w| coded_rows::<Type<14>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        16 |w| coded_rows::<Type<16>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        17 |w| coded_rows::<Type<17>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        18 |w| coded_rows::<Type<18>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        21 |w| coded_rows::<Type<21>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        22 |w| coded_rows::<Type<22>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        23 |w| grouped_rows::<Type<23>, R>(table, w, rounded, scales, sums, cols as usize, rows as usize, lane),
        19 |w| coded_rows::<Type<19>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        29 |w| coded_rows::<Type<29>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        39 |w| coded_rows::<Type<39>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        108 |w| coded_rows::<Type<108>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane),
        114 |w| coded_rows::<Type<114>, R>(table, w, rounded, scales, cols as usize, rows as usize, lane));
}
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_product_four(
    rounded: *const u8, n: u32, cols: u32, rows: u32, each: u32, warps: u32,
    a0: u64, b0: u64, c0: u64, d0: u64,
    a1: u64, b1: u64, c1: u64, d1: u64,
    a2: u64, b2: u64, c2: u64, d2: u64,
    a3: u64, b3: u64, c3: u64, d3: u64,
    a4: u64, b4: u64, c4: u64, d4: u64,
    a5: u64, b5: u64, c5: u64, d5: u64,
) {
    products_of_rows::<4>(rounded, n, cols, rows, each, warps, [[a0, b0, c0, d0], [a1, b1, c1, d1], [a2, b2, c2, d2], [a3, b3, c3, d3], [a4, b4, c4, d4], [a5, b5, c5, d5]])
}
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_product_eight(
    rounded: *const u8, n: u32, cols: u32, rows: u32, each: u32, warps: u32,
    a0: u64, b0: u64, c0: u64, d0: u64,
    a1: u64, b1: u64, c1: u64, d1: u64,
    a2: u64, b2: u64, c2: u64, d2: u64,
    a3: u64, b3: u64, c3: u64, d3: u64,
    a4: u64, b4: u64, c4: u64, d4: u64,
    a5: u64, b5: u64, c5: u64, d5: u64,
) {
    products_of_rows::<8>(rounded, n, cols, rows, each, warps, [[a0, b0, c0, d0], [a1, b1, c1, d1], [a2, b2, c2, d2], [a3, b3, c3, d3], [a4, b4, c4, d4], [a5, b5, c5, d5]])
}

/// Up to six F32 matrices times two to eight rows of `x`, which every matrix reads at once. A matrix is four words as in
/// `products`, and a warp makes `each` of its rows.
// SAFETY: `Op::Products` checks that `x` has `rows` times `cols` values, that each matrix has its height times `cols` weights
// and that each output has `rows` times that height. A warp stops at the height of its matrix.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_float_rows(
    x: *const f32, cols: u32, rows: u32, each: u32, warps: u32,
    a0: u64, b0: u64, c0: u64, d0: u64,
    a1: u64, b1: u64, c1: u64, d1: u64,
    a2: u64, b2: u64, c2: u64, d2: u64,
    a3: u64, b3: u64, c3: u64, d3: u64,
    a4: u64, b4: u64, c4: u64, d4: u64,
    a5: u64, b5: u64, c5: u64, d5: u64,
) {
    let jobs = [[a0, b0, c0, d0], [a1, b1, c1, d1], [a2, b2, c2, d2], [a3, b3, c3, d3], [a4, b4, c4, d4], [a5, b5, c5, d5]];
    let mut tile = group_id() * warps + local_id() / 32;
    let (mut job, mut found) = (jobs[0], false);
    unrolled!(j < 6, {
        let these = (jobs[j][2] as u32).div_ceil(each);
        if !found {
            if tile < these {
                (job, found) = (jobs[j], true);
            } else {
                tile -= these;
            }
        }
    });
    if !found {
        return;
    }
    let (w, y, height, stride) = (job[0] as *const u8, job[1] as *mut f32, job[2] as u32, (job[2] >> 32) as usize);
    let (lane, rows) = (local_id() as usize % 32, rows as usize);
    let mut r = tile * each;
    while r < ((tile + 1) * each).min(height) {
        let v = vector_rows::<Type<0>>(w.add(r as usize * stride), x, cols as usize, rows, lane);
        if lane == 0 {
            unrolled!(t < 8, {
                if t < rows {
                    *y.add(t * height as usize + r as usize) = v[t];
                }
            });
        }
        r += 1;
    }
}

/// Values of a tile of `plain_rows`: 16 rows of the matrix times 8 of input.
const TILE: usize = 128;
static mut SUMS: SharedArray<f32, { 8 * TILE }> = SharedArray::UNINIT;

/// Up to six matrices of floats of up to 16 bits times up to eight rows of `x`, on the tensor cores. The weights are read once for all
/// rows. These cores take half floats, so an input goes in as two of them, the second for what the first leaves: together
/// they have about 22 bits. A matrix is four words as in `products`. A block makes 16 values for every row, and its `warps`
/// divide the columns between them. What a row gives does not depend on the others.
#[unsafe(no_mangle)]
pub unsafe fn cuda_oxide_codegen_v1_cuda_oxide_kernel_246e25db_plain_rows(
    x: *const f32, cols: u32, rows: u32, warps: u32,
    a0: u64, b0: u64, c0: u64, d0: u64,
    a1: u64, b1: u64, c1: u64, d1: u64,
    a2: u64, b2: u64, c2: u64, d2: u64,
    a3: u64, b3: u64, c3: u64, d3: u64,
    a4: u64, b4: u64, c4: u64, d4: u64,
    a5: u64, b5: u64, c5: u64, d5: u64,
) {
    let jobs = [[a0, b0, c0, d0], [a1, b1, c1, d1], [a2, b2, c2, d2], [a3, b3, c3, d3], [a4, b4, c4, d4], [a5, b5, c5, d5]];
    let mut tile = group_id();
    let (mut job, mut found) = (jobs[0], false);
    unrolled!(j < 6, {
        let these = (jobs[j][2] as u32).div_ceil(16);
        if !found {
            if tile < these {
                (job, found) = (jobs[j], true);
            } else {
                tile -= these;
            }
        }
    });
    if !found {
        return;
    }
    let (w, y, height, stride) = (job[0] as *const u8, job[1] as *mut f32, job[2] as u32 as usize, (job[2] >> 32) as usize);
    let (id, first, cols, rows) = (local_id() as usize, tile as usize * 16, cols as usize, rows as usize);
    let (warp, lane) = (id / 32, id % 32);
    let (g, l) = (lane / 4, lane % 4);
    // Rows that are not there repeat the last one. A product takes all lanes of the warp at once.
    let w = [w.add((first + g).min(height - 1) * stride), w.add((first + g + 8).min(height - 1) * stride)];
    let x = x.add(g.min(rows - 1) * cols);
    // The warps of a block read neighbouring columns at the same time, so that memory gives long runs of every row.
    let (steps, warps, mut step) = (cols / 32, warps as usize, warp);
    let mut acc = [0f32; 4];
    macro_rules! run {
        ($($kind:literal)*) => {
            match job[3] as u32 {
                $($kind => {
                    while step < steps {
                        let mut v = [[0f32; 8]; 2];
                        unrolled!(h < 2, { v[h] = <Type<$kind> as Packed>::eight(w[h], step / 8, step % 8 * 4 + l); });
                        let x = x.add(32 * step + 8 * l) as *const Four;
                        let c = [(*x).0, (*x.add(1)).0];
                        unrolled!(i < 4, {
                            let w = [two(v[0][2 * i], v[0][2 * i + 1]), two(v[1][2 * i], v[1][2 * i + 1])];
                            let (a, b) = (c[i / 2][2 * (i % 2)], c[i / 2][2 * (i % 2) + 1]);
                            let (high, low) = (a as f16 as f32, b as f16 as f32);
                            acc = mma_two(acc, [w, w], [two(a, b), two(a - high, b - low)]);
                        });
                        step += warps;
                    }
                })*
                _ => {}
            }
        };
    }
    run!(1 30 131 132 133 134);
    let sums = (*(&raw mut SUMS)).as_mut_ptr();
    unrolled!(k < 4, { *sums.add(TILE * warp + 4 * lane + k) = acc[k]; });
    barrier();
    if warp == 0 {
        unrolled!(k < 4, {
            let (mut total, mut part) = (0., 0);
            while part < warps {
                total += *sums.add(TILE * part + 4 * lane + k);
                part += 1;
            }
            let (r, t) = (first + 8 * (k / 2) + g, 2 * l + k % 2);
            if t < rows && r < height {
                *y.add(t * height + r) = total;
            }
        });
    }
}
/// Two half floats.
#[inline(always)]
fn two(a: f32, b: f32) -> u32 {
    (a as f16).to_bits() as u32 | ((b as f16).to_bits() as u32) << 16
}
