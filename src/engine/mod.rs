//! What runs the models: the order of a forward pass (`forward`), its device and host halves (`hybrid`), several
//! sequences on the same weights (`slots`, `parking`) and the requests that share them (`sched`).
pub mod forward;
#[cfg_attr(not(any(backend = "cuda", backend = "vulkan")), allow(dead_code))] // How to divide a model among GPUs.
pub mod gpu;
pub mod helper;
pub mod hybrid;
pub mod ngram;
pub(crate) mod streamed;
pub(crate) mod source;
pub mod parking;
pub mod compute;
pub mod engram;
pub mod flash;
pub mod lastkv;
pub mod latent;
pub mod rows;
pub mod sched;
pub mod session;
pub mod shelf;
pub mod slide;
pub mod slots;
#[cfg(test)]
pub(crate) mod testing;
pub mod text;
pub mod worker;

use std::io::Result;

/// One token sequence and the state a model keeps for it.
pub trait Model {
    /// The tokens that were read.
    fn toks(&self) -> &[u32];
    /// The most tokens it can hold.
    fn ctx(&self) -> usize;
    /// Forgets all of them.
    fn reset(&mut self);
    /// Goes back to the first `n` tokens.
    fn rewind(&mut self, n: usize) -> Result<()>;
    /// The most tokens to read in one go.
    fn chunk(&self) -> usize {
        usize::MAX
    }
    /// Reads `ids`, one or more, after the tokens so far. The logits after the last one.
    fn read(&mut self, ids: &[u32]) -> Result<Vec<f32>>;
    /// Reads one token of a reply.
    fn step(&mut self, id: u32) -> Result<Vec<f32>>;
    /// How many tokens at the start of the prompt `ids` it can keep. At least one is always left to read.
    fn reusable(&self, ids: &[u32]) -> usize {
        self.toks()
            .iter()
            .zip(&ids[..ids.len().saturating_sub(1)])
            .take_while(|(a, b)| a == b)
            .count()
    }
}
