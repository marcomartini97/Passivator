//! Reusable, single-threaded GPU inference over a shared [`Device`] abstraction
//! for CUDA and Vulkan. Only explicit downloads return activations to the host.
pub mod options;
pub mod profile;
pub mod registry;

pub use options::{Filters, Sampling};
pub use profile::{Spent, Work};
pub use registry::{BackendDriver, BackendKind, Capabilities, DeviceInfo, DeviceSpec, Registry, ShardDevice, ShardWeight, enumerate};

/// Leaves these items out of a program without a GPU backend.
macro_rules! with_a_backend { ($($item:item)*) => { $(#[cfg(any(backend = "cuda", backend = "vulkan"))] $item)* } }

with_a_backend! {
pub mod device;
pub(crate) mod arena;
mod standard;
mod filter;
mod cache;
mod moe;
mod layers;
mod image;
mod latent;
mod state;
pub mod peer;
mod team;

#[cfg(backend = "cuda")]
pub mod cuda;
#[cfg(backend = "vulkan")]
pub mod vulkan;

pub use cache::RotaryLayout;
pub use device::{Buffer, Device};
pub use peer::{PeerLink, PeerMode};
pub use standard::{
    Layer, Residual, Stats, Transform, attention, attention_on, feed_forward, feed_forward_on,
    multiply, multiply_on, stage, stage_on, transform, transform_on,
};

#[cfg(backend = "cuda")]
pub type DefaultDevice = cuda::Device;
#[cfg(all(not(backend = "cuda"), backend = "vulkan"))]
pub type DefaultDevice = vulkan::Device;

#[cfg(backend = "cuda")]
pub type DefaultCompute = cuda::compute::Cuda;
#[cfg(all(not(backend = "cuda"), backend = "vulkan"))]
pub type DefaultCompute = vulkan::compute::Vulkan;

pub type Engine = standard::Engine<DefaultDevice>;
pub type Vector = standard::Vector<DefaultDevice>;
pub type Weight = standard::Weight<DefaultDevice>;
pub type Weights = standard::Weights<DefaultDevice>;
pub type FeedForward = standard::FeedForward<DefaultDevice>;
pub type RmsNorm = standard::RmsNorm<DefaultDevice>;
pub type Linear = layers::Linear<DefaultDevice>;
pub type Team = team::Team<DefaultDevice>;
pub type Processor = filter::Processor<DefaultDevice>;
pub type KvCache = cache::KvCache<DefaultDevice>;
pub type SelfAttention = cache::SelfAttention<DefaultDevice>;
pub type QueryKeyNorm = cache::QueryKeyNorm<DefaultDevice>;
pub type AttentionOptions<'a> = cache::AttentionOptions<'a, DefaultDevice>;
pub type DecoderBlock<F = FeedForward> = cache::DecoderBlock<F, DefaultDevice>;
pub type Experts = moe::Experts<DefaultDevice>;

/// The name of the default backend in options and reports.
pub const NAME: &str = <DefaultDevice as Device>::NAME;

#[cfg(backend = "cuda")]
pub use cuda::{compute, rows};
#[cfg(all(not(backend = "cuda"), backend = "vulkan"))]
pub use vulkan::compute;

/// A sequence on any GPU backend with its sampling filters.
pub struct GpuSequence<C: crate::engine::gpu::Gpu> {
    pub text: crate::engine::compute::Sequence<C>,
    processor: Option<C::Processor>,
}

const CAUSAL_CHUNK: usize = 4096;

macro_rules! impl_causal_model {
    ($backend:ty) => {
        impl<M: crate::engine::compute::Decoder<$backend>> crate::generation::CausalModel for M {
            type Sequence = GpuSequence<$backend>;
            fn sequence(&self, capacity: u32) -> std::io::Result<GpuSequence<$backend>> {
                self.room(self.sequence_bytes(capacity))?;
                Ok(GpuSequence {
                    text: crate::engine::compute::Decoder::sequence(self, capacity)?,
                    processor: None,
                })
            }
            fn prefill(
                &self,
                state: &mut GpuSequence<$backend>,
                tokens: &[u32],
                observe: &mut dyn FnMut(),
            ) -> std::io::Result<()> {
                for part in tokens.chunks(CAUSAL_CHUNK) {
                    self.read(&mut [(&mut state.text, part)])?;
                    part.iter().for_each(|_| observe());
                }
                Ok(())
            }
            fn step(
                &self,
                state: &mut GpuSequence<$backend>,
                token: u32,
                sampling: Option<Sampling>,
            ) -> std::io::Result<Option<u32>> {
                use crate::engine::gpu::Gpu;
                let hidden = self.read(&mut [(&mut state.text, &[token])])?;
                let Some(sampling) = sampling else {
                    return Ok(None);
                };
                let scores = self.logits(&hidden, 0)?;
                Ok(self.compute().sample(&mut [(&mut state.processor, scores, sampling)])?.pop())
            }
            fn configure(
                &self,
                state: &mut GpuSequence<$backend>,
                options: &Filters,
            ) -> std::io::Result<()> {
                use crate::engine::gpu::Gpu;
                state.processor = self.compute().processor(self.vocab(), options)?;
                Ok(())
            }
            fn is_stop(&self, token: u32) -> bool {
                crate::engine::compute::Decoder::is_stop(self, token)
            }
        }
    };
}

impl_causal_model!(DefaultCompute);
}

#[cfg(all(test, any(backend = "cuda", backend = "vulkan")))]
mod checks;
