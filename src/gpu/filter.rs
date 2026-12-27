use super::*;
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
pub(crate) struct Processor {
    settings: Filters,
    table: Option<Vector>,
    last: u32,
}
impl Processor {
    pub(crate) fn new(e: &Engine, n: usize, settings: &Filters) -> io::Result<Self> {
        settings.validate(n)?;
        let table =
            if settings.presence != 0. || settings.frequency != 0. || !settings.bias.is_empty() {
                let mut state = vec![0.; n * 2];
                for &(id, b) in &settings.bias {
                    state[id as usize] = b;
                }
                Some(e.upload(&state)?)
            } else {
                None
            };
        Ok(Self {
            settings: settings.clone(),
            table,
            last: u32::MAX,
        })
    }
    /// Changes the scores of the next token.
    pub(crate) fn apply(&self, e: &Engine, scores: &mut Vector, mode: Sampling) -> io::Result<()> {
        e.check(&scores.0)?;
        let n = u32::try_from(scores.elements()).map_err(io::Error::other)?;
        // Nobody else sees the scores change.
        let own = &*Rc::get_mut(&mut scores.0).ok_or_else(|| io::Error::other("shared logits"))?;
        let Filters { top_p: p, presence, frequency, .. } = self.settings;
        if let Some(state) = &self.table {
            if state.elements() != n as usize * 2 {
                return Err(io::Error::other("vocabulary size changed"));
            }
            e.0.run(Op::Adjust { scores: own, state: &state.0, n, last: self.last, frequency, presence })?;
        }
        let temperature = mode.temperature;
        if temperature > 0. && p < 1. {
            e.0.run(Op::Nucleus { scores: own, n, temperature, p })?;
        }
        Ok(())
    }
    pub(crate) fn chosen(&mut self, token: u32) {
        self.last = token;
    }
    pub(crate) fn sample(&mut self, e: &Engine, mut scores: Vector, mode: Sampling) -> io::Result<u32> {
        self.apply(e, &mut scores, mode)?;
        let token = e.sample(&scores, mode)?;
        self.chosen(token);
        Ok(token)
    }
}
