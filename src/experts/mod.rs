//! Where the routed experts of a large model live: in VRAM (`vram`), in RAM (`host`) or in the file, by how much each
//! is used (`usage`).
pub mod host;
/// The most rows of a pass whose experts the GPU may choose itself (`relay`).
pub(crate) const ROWS: usize = 8;
#[cfg(backend = "cuda")]
pub(crate) mod relay;
pub mod routed;
#[allow(unsafe_code)] // Its test maps a file. Unused.
pub mod pages;
#[cfg(any(backend = "cuda", backend = "vulkan"))]
pub(crate) mod split;
#[cfg(any(backend = "cuda", backend = "vulkan"))]
pub mod stores;
pub mod usage;
pub mod vram;

/// An expert: its layer and its number there.
pub type Id = (usize, usize);
