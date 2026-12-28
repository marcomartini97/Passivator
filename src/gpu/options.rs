//! Sampling settings are independent of the compute device.
use std::io;

#[derive(Clone, Debug, PartialEq)]
pub struct Filters {
    pub top_p: f32,
    pub presence: f32,
    pub frequency: f32,
    pub bias: Vec<(u32, f32)>,
}
impl Default for Filters {
    fn default() -> Self {
        Self {
            top_p: 1.,
            presence: 0.,
            frequency: 0.,
            bias: vec![],
        }
    }
}
impl Filters {
    pub fn validate(&self, n: usize) -> io::Result<()> {
        if !(self.top_p > 0. && self.top_p <= 1.)
            || !(-2.0..=2.).contains(&self.presence)
            || !(-2.0..=2.).contains(&self.frequency)
            || self
                .bias
                .iter()
                .any(|&(i, v)| i as usize >= n || !(-100.0..=100.).contains(&v))
        {
            return Err(io::Error::other("invalid top_p, penalty or logit_bias"));
        }
        Ok(())
    }
}

/// Zero temperature selects the lowest ID among tied maxima.
/// Positive temperatures draw from the full categorical distribution.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sampling {
    pub temperature: f32,
    pub seed: u32,
}
