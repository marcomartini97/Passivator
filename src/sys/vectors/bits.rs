//! Numbers and vectors as their bytes, in the order of the machine.
use std::simd::{Simd, ToBytes};

/// A value that converts to and from an array of its bytes.
pub trait Bits: Copy {
    type Bytes: Copy + AsRef<[u8]> + AsMut<[u8]>;
    const ZEROS: Self::Bytes;
    fn to_bytes(self) -> Self::Bytes;
    fn from_bytes(bytes: Self::Bytes) -> Self;
}

macro_rules! numbers { ($($t:ident)*) => { $(
    impl Bits for $t {
        type Bytes = [u8; size_of::<$t>()];
        const ZEROS: Self::Bytes = [0; size_of::<$t>()];
        #[inline(always)]
        fn to_bytes(self) -> Self::Bytes { self.to_ne_bytes() }
        #[inline(always)]
        fn from_bytes(bytes: Self::Bytes) -> Self { Self::from_ne_bytes(bytes) }
    }
)* } }
numbers!(u8 i8 u16 i16 u32 i32 u64 i64 f32 f64);

macro_rules! vectors { ($($t:ident: $($lanes:literal)*;)*) => { $($(
    impl Bits for Simd<$t, $lanes> {
        type Bytes = [u8; $lanes * size_of::<$t>()];
        const ZEROS: Self::Bytes = [0; $lanes * size_of::<$t>()];
        #[inline(always)]
        fn to_bytes(self) -> Self::Bytes { self.to_ne_bytes().to_array() }
        #[inline(always)]
        fn from_bytes(bytes: Self::Bytes) -> Self { Self::from_ne_bytes(Simd::from_array(bytes)) }
    }
)*)* } }
// Up to 64 bytes, the widest register.
vectors! {
    u8: 1 2 4 8 16 32 64; i8: 1 2 4 8 16 32 64;
    u16: 1 2 4 8 16 32; i16: 1 2 4 8 16 32;
    u32: 1 2 4 8 16; i32: 1 2 4 8 16; f32: 1 2 4 8 16;
    u64: 1 2 4 8; i64: 1 2 4 8; f64: 1 2 4 8;
}
