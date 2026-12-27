//! Model-independent decoding over token IDs. Prompt tokens only populate KV state.
use crate::gpu::{Filters, Sampling};
use std::io;

pub trait CausalModel {
    type Sequence;
    fn sequence(&self, capacity: u32) -> io::Result<Self::Sequence>;
    /// Consume one token. Only project and sample when requested.
    fn step(
        &self,
        state: &mut Self::Sequence,
        token: u32,
        sampling: Option<Sampling>,
    ) -> io::Result<Option<u32>>;
    /// Reads prompt tokens whose scores nobody needs. `observe` runs once for each.
    fn prefill(
        &self,
        state: &mut Self::Sequence,
        tokens: &[u32],
        observe: &mut dyn FnMut(),
    ) -> io::Result<()> {
        for &token in tokens {
            self.step(state, token, None)?;
            observe();
        }
        Ok(())
    }
    fn configure(&self, _: &mut Self::Sequence, options: &Filters) -> io::Result<()> {
        if options != &Filters::default() {
            return Err(io::Error::other("sampling filters unsupported"));
        }
        Ok(())
    }
    fn is_stop(&self, token: u32) -> bool;
}

pub fn generate(
    model: &impl CausalModel,
    prompt: &[u32],
    limit: u32,
    sampling: Sampling,
) -> io::Result<Vec<u32>> {
    let mut tokens = Vec::new();
    decode(
        model,
        prompt,
        limit,
        sampling,
        &Filters::default(),
        |id| {
            tokens.push(id);
            Ok(false)
        },
    )?;
    Ok(tokens)
}
fn decode(
    model: &impl CausalModel,
    prompt: &[u32],
    limit: u32,
    mut sampling: Sampling,
    filters: &Filters,
    mut emit: impl FnMut(u32) -> io::Result<bool>,
) -> io::Result<Finish> {
    let (&last, prefix) = prompt
        .split_last()
        .ok_or_else(|| io::Error::other("empty prompt"))?;
    if limit == 0 {
        return Ok(Finish {
            tokens: 0,
            stopped: false,
        });
    }
    if !sampling.temperature.is_finite() || sampling.temperature < 0. {
        return Err(io::Error::other("invalid temperature"));
    }
    let capacity = u32::try_from(prefix.len())
        .ok()
        .and_then(|n| n.checked_add(limit))
        .ok_or_else(|| io::Error::other("context length overflow"))?;
    let mut state = model.sequence(capacity)?;
    model.configure(&mut state, filters)?;
    model.prefill(&mut state, prefix, &mut || {})?;
    let mut input = last;
    for tokens in 1..=limit {
        input = model
            .step(&mut state, input, Some(sampling))?
            .ok_or_else(|| io::Error::other("missing sampled token"))?;
        if model.is_stop(input) || emit(input)? {
            return Ok(Finish {
                tokens,
                stopped: true,
            });
        }
        sampling.seed = sampling.seed.wrapping_add(0x9e3779b9);
    }
    Ok(Finish {
        tokens: limit,
        stopped: false,
    })
}

/// Safe text boundaries for streaming. Retain incomplete UTF-8 and any
/// suffix that could start a stop string in a later token.
#[derive(Default)]
pub(crate) struct Pending {
    pub bytes: Vec<u8>,
    pub stops: Vec<String>,
}
impl Pending {
    pub fn push(
        &mut self,
        part: &[u8],
        last: bool,
        emit: &mut impl FnMut(&str) -> io::Result<()>,
    ) -> io::Result<bool> {
        self.bytes.extend_from_slice(part);
        let mut end = self.bytes.len();
        let mut stopped = false;
        for stop in &self.stops {
            let s = stop.as_bytes();
            if s.is_empty() {
                continue;
            }
            if let Some(pos) = self.bytes.windows(s.len()).position(|v| v == s) {
                end = end.min(pos);
                stopped = true;
            }
        }
        if !last && !stopped {
            for s in &self.stops {
                for len in (1..=self.bytes.len().min(s.len().saturating_sub(1))).rev() {
                    if self.bytes.ends_with(&s.as_bytes()[..len]) {
                        end = end.min(self.bytes.len() - len);
                        break;
                    }
                }
            }
            let mut pos = 0;
            while let Err(e) = std::str::from_utf8(&self.bytes[pos..end]) {
                pos += e.valid_up_to();
                match e.error_len() {
                    None => {
                        end = pos;
                        break;
                    }
                    Some(n) => pos += n,
                }
            }
        }
        if end > 0 {
            emit(&String::from_utf8_lossy(&self.bytes[..end]))?;
            self.bytes.drain(..end);
        }
        if stopped {
            self.bytes.clear();
        }
        Ok(stopped)
    }
}
pub struct TextOptions<'a> {
    pub limit: u32,
    pub sampling: Sampling,
    pub filters: &'a Filters,
    pub stops: &'a [String],
}
pub struct Finish {
    pub tokens: u32,
    pub stopped: bool,
}
pub fn stream_text(
    model: &impl CausalModel,
    tokenizer: &crate::tokenizer::Tokenizer,
    prompt: &[u32],
    options: TextOptions<'_>,
    mut emit: impl FnMut(&str) -> io::Result<()>,
) -> io::Result<Finish> {
    let mut pending = Pending {
        bytes: vec![],
        stops: options.stops.to_vec(),
    };
    let finish = decode(
        model,
        prompt,
        options.limit,
        options.sampling,
        options.filters,
        |id| pending.push(tokenizer.piece(id)?, false, &mut emit),
    )?;
    pending.push(&[], true, &mut emit)?;
    Ok(finish)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cross_token_stops_and_utf8() {
        let mut p = Pending {
            bytes: vec![],
            stops: vec!["END".into()],
        };
        let mut s = String::new();
        let mut add = |part: &str| {
            s.push_str(part);
            Ok(())
        };
        assert!(!p.push(&[0xc3], false, &mut add).unwrap());
        assert!(!p.push(&[0xa9, b'E'], false, &mut add).unwrap());
        assert!(p.push(b"ND hidden", false, &mut add).unwrap());
        assert_eq!(s, "é");
    }
}
