#![no_std]
#![allow(non_snake_case)]
pub mod thread {
    #[inline(never)]
    pub fn threadIdx_x() -> u32 {
        panic!()
    }
    #[inline(never)]
    pub fn blockIdx_x() -> u32 {
        panic!()
    }
    /// In a loop: write its body out this many times, or completely for 0.
    #[inline(never)]
    pub fn __unroll_config(_: u32) {
        panic!()
    }
    /// All lanes of the block have to come here.
    #[inline(never)]
    pub fn sync_threads() {
        panic!()
    }
}
/// Memory that the lanes of a block share, for a `static mut`.
pub mod shared {
    use core::{cell::UnsafeCell, marker::PhantomData};
    #[repr(transparent)]
    #[derive(Copy, Clone)]
    pub struct SharedArray<T, const N: usize, const ALIGN: usize = 0>(PhantomData<UnsafeCell<[T; N]>>);
    impl<T, const N: usize, const ALIGN: usize> SharedArray<T, N, ALIGN> {
        pub const UNINIT: Self = Self(PhantomData);
        #[inline(never)]
        pub fn as_mut_ptr(&mut self) -> *mut T {
            panic!()
        }
    }
}
pub mod warp {
    #[inline(never)]
    pub fn shuffle_f32_sync(_: u32, _: f32, _: u32) -> f32 {
        panic!()
    }
    #[inline(never)]
    pub fn shuffle_down_f32_sync(_: u32, _: f32, _: u32) -> f32 {
        panic!()
    }
}
pub mod float {
    macro_rules! op { ($($f:ident),*)=>{$(#[inline(never)] pub fn $f(_:f32)->f32{panic!()})*}; }
    op!(
        rsqrt_approx_f32,
        ex2_approx_f32,
        lg2_approx_f32,
        cos_approx_f32,
        sin_approx_f32
    );
}
pub mod fence {
    /// The writes of this lane before it reach the host before those after it.
    #[inline(never)]
    pub fn threadfence_system() {
        panic!()
    }
}
/// `c` plus the dot product of four bytes with four bytes.
pub mod dotprod {
    #[inline(never)]
    pub fn dp4a_u32(_: u32, _: u32, _: u32) -> u32 {
        panic!()
    }
    /// The same for signed bytes.
    #[inline(never)]
    pub fn dp4a_s32(_: u32, _: u32, _: i32) -> i32 {
        panic!()
    }
}
/// Two half floats in one word.
pub mod f16x2 {
    #[inline(never)]
    pub fn fma_f16x2(_: u32, _: u32, _: u32) -> u32 {
        panic!()
    }
}
/// Tensor cores: `c + a * b` for matrices of 16x8 and 8x8 half floats, spread over a warp. With `g = lane / 4` and
/// `t = lane % 4`, `a` has columns 2t and 2t + 1 of row g, then of row g + 8; `b` has rows 2t and 2t + 1 of column g; `c` is
/// spread like `a`. (PTX manual, "Matrix Fragments for mma.m16n8k8".)
pub mod wmma {
    #[inline(never)]
    pub unsafe fn mma_m16n8k8_f32_f16(_: [f32; 4], _: [u32; 2], _: u32) -> [f32; 4] {
        panic!()
    }
    /// The same for 16 columns, from compute capability 8.0 on. `a` and `b` are those of two products of eight, one after the
    /// other. ("Matrix Fragments for mma.m16n8k16 with floating point type".)
    #[inline(never)]
    pub unsafe fn mma_m16n8k16_f32_f16(_: [f32; 4], _: [u32; 4], _: [u32; 2]) -> [f32; 4] {
        panic!()
    }
    /// Signed bytes, eight rows of `a` and 16 columns: `a` has columns 4t to 4t + 3 of row g, `b` has rows 4t to 4t + 3 of
    /// column g, and `c` has columns 2t and 2t + 1 of row g. ("Matrix Fragments for mma.m8n8k16".)
    #[inline(never)]
    pub unsafe fn mma_m8n8k16_s32_s8(_: [i32; 2], _: u32, _: u32) -> [i32; 2] {
        panic!()
    }
    /// The same with rows g + 8 too, after the others, from compute capability 8.0 on. ("Matrix Fragments for mma.m16n8k16 with
    /// integer type".)
    #[inline(never)]
    pub unsafe fn mma_m16n8k16_s32_s8(_: [i32; 4], _: [u32; 2], _: u32) -> [i32; 4] {
        panic!()
    }
    /// The same with E4M3 and 32 columns, of which 16 on follow in `a` and `b`, from compute capability 8.9 on. ("Matrix Fragments
    /// for mma.m16n8k32".)
    #[inline(never)]
    pub unsafe fn mma_m16n8k32_fp8_f32_e4m3_e4m3(_: [f32; 4], _: [u32; 4], _: [u32; 2]) -> [f32; 4] {
        panic!()
    }
}
