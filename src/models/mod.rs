//! Parts of model families that need no GPU. The dense Qwen3 adapter is `crate::qwen3`.
pub mod hy41;
pub mod lfm3;
pub mod nemochonk;
pub mod qwen;
pub mod qwen4;

use crate::{
    cpu::kv::Format, engine::compute::Decoder, tokenizer::Tokenizer, vision::encoder::Eyes,
};
use std::{io::Result, path::Path};

/// The model reader checks the architecture and tensor layout in the directory.
pub fn open_directory<C: Eyes>(
    root: &Path,
    device: C,
    ram: usize,
    budget: usize,
    formats: (Format, Format),
) -> Result<(impl Decoder<C>, u32)> {
    let model = hy41::Hy41::open(root, device, ram, budget, formats)?;
    Ok((model, hy41::CONTEXT))
}

pub(crate) fn directory_tokenizer(root: &Path) -> Result<Tokenizer> {
    match crate::shards::architecture(root)?.as_deref() {
        Some("hy_v4_flash") => hy41::tokenizer::open(root),
        _ => Tokenizer::new(&crate::shards::Shards::open(root)?.metadata),
    }
}
