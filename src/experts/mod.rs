//! Where the routed experts of a large model live: in VRAM (`vram`), in RAM (`host`) or in the file, by how much each
//! is used (`usage`).
pub mod host;
#[cfg(backend = "cuda")]
pub(crate) mod relay;
pub mod routed;
#[allow(unsafe_code)] // Its test maps a file. Unused.
pub mod pages;
pub mod usage;
pub mod vram;

/// An expert: its layer and its number there.
pub type Id = (usize, usize);
