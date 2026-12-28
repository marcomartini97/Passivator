use super::{
    DefaultDevice,
    device::Device,
    options::{Filters, Sampling},
    standard::{Command, Dispatch, Engine, Vector},
};
use std::{io, rc::Rc};

pub struct Processor<D: Device = DefaultDevice> {
    settings: Filters,
    table: Option<Vector<D>>,
    last: u32,
}
impl<D: Device> Processor<D> {
    pub(crate) fn new(e: &Engine<D>, n: usize, settings: &Filters) -> io::Result<Self> {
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
    pub(crate) fn apply(&self, e: &Engine<D>, scores: &mut Vector<D>, mode: Sampling) -> io::Result<()> {
        e.check(&scores.0)?;
        let n = u32::try_from(scores.elements()).map_err(io::Error::other)?;
        if n == 0 || n > 1 << 24 || !mode.temperature.is_finite() || mode.temperature < 0. {
            return Err(io::Error::other("invalid vocabulary size or temperature"));
        }
        // Nobody else sees the scores change.
        let own = &*Rc::get_mut(&mut scores.0).ok_or_else(|| io::Error::other("shared logits"))?;
        let Filters { top_p: p, presence, frequency, .. } = self.settings;
        if let Some(state) = &self.table {
            if state.elements() != n as usize * 2 {
                return Err(io::Error::other("vocabulary size changed"));
            }
            e.check(&state.0)?;
            e.0.dispatch(Dispatch(Command::Adjust { state: &state.0, n, last: self.last, frequency, presence }, own))?;
        }
        let temperature = mode.temperature;
        if temperature > 0. && p < 1. {
            let groups = n.div_ceil(256).min(2048);
            // Four header words and four planes of partials. Each pass reads
            // only earlier results on this queue, from peak through the final mask.
            let work = e.output(4 + 4 * groups as usize)?;
            let pass = |shift, reduce| e.0.dispatch(Dispatch(Command::Nucleus {
                work: &work.0, n, groups, shift, reduce, temperature, p,
            }, own));
            for shift in (0..=32).rev().step_by(2).chain([33]) {
                pass(shift, false)?;
                pass(shift, true)?;
            }
            pass(34, false)?;
        }
        Ok(())
    }
    pub(crate) fn chosen(&mut self, token: u32) {
        self.last = token;
    }
    #[cfg(test)]
    pub(crate) fn sample(&mut self, e: &Engine<D>, mut scores: Vector<D>, mode: Sampling) -> io::Result<u32> {
        self.apply(e, &mut scores, mode)?;
        let token = e.sample(&scores, mode)?;
        self.chosen(token);
        Ok(token)
    }
}

impl<D: Device> Engine<D> {
    /// What `sample_filtered` needs for these filters. Nothing if they change nothing.
    pub(crate) fn processor(&self, vocab: usize, options: &Filters) -> io::Result<Option<Processor<D>>> {
        options.validate(vocab)?;
        (options != &Filters::default()).then(|| Processor::new(self, vocab, options)).transpose()
    }
    /// The next token of each reply, from its scores and with its filters.
    pub(crate) fn sample_filtered(&self, on: &mut [(&mut Option<Processor<D>>, Vector<D>, Sampling)]) -> io::Result<Vec<u32>> {
        for (filters, scores, sampling) in on.iter_mut() {
            if let Some(p) = filters {
                p.apply(self, scores, *sampling)?;
            }
        }
        let all: Vec<_> = on.iter().map(|(_, scores, sampling)| (scores, *sampling)).collect();
        let tokens = self.sample_each(&all)?;
        for ((filters, ..), &token) in on.iter_mut().zip(&tokens) {
            if let Some(p) = filters {
                p.chosen(token);
            }
        }
        Ok(tokens)
    }
}
