//! The model-independent decoding loop, driven by a counting model. Needs no GPU.
#![cfg(backend = "cuda")]
use passivator::generation::{CausalModel, generate};
use passivator::gpu::Sampling;
use std::{cell::RefCell, io};

const STOP: u32 = 9;
const GREEDY: Sampling = Sampling {
    temperature: 0.0,
    seed: 1,
};

/// Predicts the token after the one it read, and logs what each sequence was given.
#[derive(Default)]
struct Counter {
    capacities: RefCell<Vec<u32>>,
    read: RefCell<Vec<(u32, bool)>>,
}

impl CausalModel for Counter {
    type Sequence = ();
    fn sequence(&self, capacity: u32) -> io::Result<()> {
        self.capacities.borrow_mut().push(capacity);
        Ok(())
    }
    fn step(&self, _: &mut (), token: u32, sampling: Option<Sampling>) -> io::Result<Option<u32>> {
        self.read.borrow_mut().push((token, sampling.is_some()));
        Ok(sampling.map(|_| token + 1))
    }
    fn is_stop(&self, token: u32) -> bool {
        token == STOP
    }
}

#[test]
fn only_the_last_prompt_token_and_replies_are_sampled() {
    let model = Counter::default();
    assert_eq!(generate(&model, &[1, 2, 3], 3, GREEDY).unwrap(), [4, 5, 6]);
    assert_eq!(*model.capacities.borrow(), [5]);
    assert_eq!(
        *model.read.borrow(),
        [(1, false), (2, false), (3, true), (4, true), (5, true)]
    );
}

#[test]
fn a_stop_token_ends_the_reply_and_is_left_out() {
    let model = Counter::default();
    assert_eq!(generate(&model, &[7], 10, GREEDY).unwrap(), [8]);
}

#[test]
fn bad_requests_never_reach_the_model() {
    let model = Counter::default();
    assert!(generate(&model, &[], 1, GREEDY).is_err());
    for temperature in [-1.0, f32::NAN] {
        let sampling = Sampling {
            temperature,
            seed: 1,
        };
        assert!(generate(&model, &[1], 1, sampling).is_err());
    }
    assert!(generate(&model, &[1], 0, GREEDY).unwrap().is_empty());
    assert!(model.capacities.borrow().is_empty());
}
