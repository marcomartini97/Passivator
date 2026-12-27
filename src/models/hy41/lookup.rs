//! Reproducible n-gram addressing for checkpoints that specify a SeedSequence/PCG64 seed.
fn generator(seed: u32) -> impl FnMut() -> u64 {
    fn fold(x: u32) -> u32 {
        x ^ (x >> 16)
    }
    let mut key = 0x43b0d7e5u32;
    let mut scramble = |x: u32| {
        let v = x ^ key;
        key = key.wrapping_mul(0x931e8875);
        fold(v.wrapping_mul(key))
    };
    let mut state = [seed, 0, 0, 0].map(&mut scramble);
    for i in 0..4 {
        for j in 0..4 {
            if j != i {
                let a = state[j].wrapping_mul(0xca01f9dd);
                let b = scramble(state[i]).wrapping_mul(0x4973f715);
                state[j] = fold(a.wrapping_sub(b));
            }
        }
    }
    let mut k = 0x8b51f9ddu32;
    let words: [u32; 8] = std::array::from_fn(|i| {
        let v = state[i % 4] ^ k;
        k = k.wrapping_mul(0x58f38ded);
        fold(v.wrapping_mul(k))
    });
    let pair = |i: usize| words[i] as u128 | ((words[i + 1] as u128) << 32);
    let inc = ((pair(4) << 64 | pair(6)) << 1) | 1;
    let advance = move |x: u128| {
        x.wrapping_mul(47026247687942121848144207491837523525)
            .wrapping_add(inc)
    };
    let mut s = advance(inc.wrapping_add(pair(0) << 64 | pair(2)));
    move || {
        s = advance(s);
        ((s >> 64) as u64 ^ s as u64).rotate_right((s >> 122) as u32)
    }
}

pub(crate) fn addresses(seed: u32, vocab: u64, ids: [u64; 3], sizes: &[u64; 16]) -> [usize; 16] {
    let mut next = generator(seed);
    let bound = (i64::MAX as u64 / vocab / 2).max(1);
    let terms = ids.map(|id| {
        loop {
            let p = next() as u128 * bound as u128;
            if p as u64 >= bound.wrapping_neg() % bound {
                break id * (2 * ((p >> 64) as u64) + 1);
            }
        }
    });
    rows(terms, sizes)
}
pub(super) fn rows(terms: [u64; 3], sizes: &[u64; 16]) -> [usize; 16] {
    let mut offset = 0;
    std::array::from_fn(|i| {
        let bits = terms[0] ^ terms[1] ^ if i >= 8 { terms[2] } else { 0 };
        let row = offset + bits % sizes[i];
        offset += sizes[i];
        row as usize
    })
}
#[test]
fn pcg_sequence() {
    let mut next = generator(42);
    assert_eq!(next(), 14276969152011380360);
    assert_eq!(next(), 8095878257575067585);
}
/// Against numpy 2.5: `default_rng(20014).integers(0, (2**63 - 1) // 50021 // 2, 3)`.
#[test]
fn odd_factors_of_a_layer() {
    let factors = [75780953904687u64, 36745524072660, 22432325713024].map(|f| 2 * f + 1);
    let sizes = std::array::from_fn(|i| 1009 + 2 * i as u64);
    assert_eq!(addresses(20014, 50021, [3, 5, 7], &sizes), rows([3 * factors[0], 5 * factors[1], 7 * factors[2]], &sizes));
}
