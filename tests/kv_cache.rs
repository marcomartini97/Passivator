//! A sequence's K/V cache through the public CPU attention API. Inputs are synthetic.
use passivator::cpu::attention::{KvCache, prefill_gqa};

const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const DIM: usize = 8;
const CAPACITY: usize = 16;

/// Repeatable values in [-1, 1) for one token, different for each `stream`.
fn values(token: usize, stream: usize, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((token * 131 + stream * 71 + i * 29) % 64) as f32 / 32.0 - 1.0)
        .collect()
}

fn push(cache: &mut KvCache, token: usize) {
    let len = KV_HEADS * DIM;
    cache.push_token(&values(token, 1, len), &values(token, 2, len));
}

fn attend(cache: &KvCache, token: usize) -> Vec<f32> {
    let mut out = vec![0.0; HEADS * DIM];
    cache.decode(&values(token, 3, HEADS * DIM), HEADS, &mut out);
    out
}

fn filled(tokens: impl IntoIterator<Item = usize>) -> KvCache {
    let mut cache = KvCache::new(KV_HEADS, DIM, CAPACITY);
    tokens.into_iter().for_each(|t| push(&mut cache, t));
    cache
}

fn close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() < 1e-5, "value {i}: {g} != {w}");
    }
}

#[test]
fn decode_is_the_softmax_weighted_sum_of_values() {
    let tokens = 5;
    let got = attend(&filled(0..tokens), 9);
    let query = values(9, 3, HEADS * DIM);
    let mut want = vec![0.0f32; HEADS * DIM];
    for head in 0..HEADS {
        let at = head / (HEADS / KV_HEADS) * DIM;
        let scores: Vec<f64> = (0..tokens)
            .map(|t| {
                let key = values(t, 1, KV_HEADS * DIM);
                let dot: f64 = (0..DIM)
                    .map(|i| f64::from(query[head * DIM + i]) * f64::from(key[at + i]))
                    .sum();
                (dot / (DIM as f64).sqrt()).exp()
            })
            .collect();
        let total: f64 = scores.iter().sum();
        for (t, score) in scores.iter().enumerate() {
            let value = values(t, 2, KV_HEADS * DIM);
            for i in 0..DIM {
                want[head * DIM + i] += (score / total) as f32 * value[at + i];
            }
        }
    }
    close(&got, &want);
}

#[test]
fn rewinding_matches_a_fresh_sequence() {
    let mut cache = filled(0..6);
    cache.truncate(3);
    [10, 11].into_iter().for_each(|t| push(&mut cache, t));
    let fresh = filled([0, 1, 2, 10, 11]);
    assert_eq!(cache.len(), fresh.len());
    assert_eq!(attend(&cache, 12), attend(&fresh, 12));
    cache.clear();
    assert!(cache.is_empty());
    push(&mut cache, 4);
    assert_eq!(attend(&cache, 5), attend(&filled([4]), 5));
}

#[test]
fn another_sequence_leaves_this_one_alone() {
    let first = filled(0..4);
    let before = attend(&first, 7);
    let mut second = filled(20..24);
    push(&mut second, 24);
    assert_eq!(attend(&first, 7), before);
    assert_ne!(attend(&second, 7), before);
}

#[test]
fn prefill_matches_decoding_one_token_at_a_time() {
    let (cached, chunk) = (3, 5);
    let cache = filled(0..cached + chunk);
    let query: Vec<f32> = (cached..cached + chunk)
        .flat_map(|t| values(t, 3, HEADS * DIM))
        .collect();
    let mut got = vec![0.0; query.len()];
    prefill_gqa(
        &query,
        cache.k_data(),
        cache.v_data(),
        chunk,
        cached,
        HEADS,
        KV_HEADS,
        DIM,
        cache.capacity(),
        1.0 / (DIM as f32).sqrt(),
        &mut got,
    );
    let mut growing = filled(0..cached);
    let want: Vec<f32> = (cached..cached + chunk)
        .flat_map(|t| {
            push(&mut growing, t);
            attend(&growing, t)
        })
        .collect();
    close(&got, &want);
}
