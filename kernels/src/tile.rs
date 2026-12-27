//! Tiles of a matrix product: 64 rows of the input by 64 of the matrix, both in panels, for the warps of `panels.rs` and
//! `small.rs`.
use crate::common::*;
use cuda_device::{shared::SharedArray, thread};

/// Rows of a panel.
pub(crate) const HIGH: usize = 16;
/// 16 bytes, read at once.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(crate) struct Words(pub [u32; 4]);

/// Rows and output values of a warp, in units of 16 and of 8.
pub(crate) const A: usize = 4;
pub(crate) const B: usize = 8;

/// The sums of a tile of 64 rows of `x` by 64 of the matrix.
pub(crate) type Sums = [[[f32; 4]; B]; A];
/// Warps of a block that divide the columns of a tile.
pub(crate) const SPLIT: usize = 4;
static mut PARTS: SharedArray<f32, { SPLIT * B * 128 }, 16> = SharedArray::UNINIT;

/// Tile `block`. The blocks take all rows of `x` for some rows of the matrix before they go on to the next, so that those come
/// from memory once.
#[inline(always)]
pub(crate) fn corner(block: u32, rows: u32) -> [usize; 2] {
    let long = rows.div_ceil(64);
    [(block % long * 64) as usize, (block / long * 64) as usize]
}
/// Writes the sums of the 16 rows `i` of a tile.
#[inline(always)]
pub(crate) unsafe fn put(sums: &[[f32; 4]; B], i: usize, y: *mut f32, [top, left]: [usize; 2], [height, rows, pitch]: [u32; 3], lane: usize) {
    let (g, l) = (lane / 4, lane % 4);
    unrolled!(j < B, {
        unrolled!(k < 4, {
            let (t, r) = (top + 16 * i + 8 * (k / 2) + g, left + 8 * j + 2 * l + k % 2);
            if t < rows as usize && r < height as usize {
                *y.add(t * pitch as usize + r) = sums[j][k];
            }
        });
    });
}
/// Writes the sums of a tile that `SPLIT` warps have shares of.
#[inline(always)]
pub(crate) unsafe fn together(mut sums: Sums, y: *mut f32, at: [usize; 2], sizes: [u32; 3], warp: usize, lane: usize) {
    let parts = (*(&raw mut PARTS)).as_mut_ptr();
    let own = parts.add(warp * B * 128 + lane * 4);
    unrolled!(i < A, {
        unrolled!(j < B, { *(own.add(j * 128) as *mut Four) = Four(sums[i][j]); });
        thread::sync_threads();
        if warp == 0 {
            unrolled!(j < B, {
                unrolled!(other < SPLIT, {
                    if other > 0 {
                        let v = (*(parts.add((other * B + j) * 128 + lane * 4) as *const Four)).0;
                        unrolled!(k < 4, { sums[i][j][k] += v[k]; });
                    }
                });
            });
            put(&sums[i], i, y, at, sizes, lane);
        }
        thread::sync_threads();
    });
}
