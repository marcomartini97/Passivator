//! How weights are stored, whatever kind of file they come from. `blocks` has the types whose blocks lie in one tensor, `modules`
//! the schemes that spread a matrix over several tensors, and `pack` puts these into blocks.
pub mod blocks;
pub mod modules;
pub mod pack;
pub mod strata;
pub mod exl3;
pub mod half;
pub mod kquant;
pub mod mxfp8;
pub mod ternary;
pub mod trellis;
pub mod grids;
pub mod iq;
