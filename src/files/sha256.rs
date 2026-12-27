//! SHA-256 (FIPS 180-4), for the checksums in model files.

/// The first 32 bits of the fractional parts of the `N`th roots of the first primes.
const fn fractions<const N: usize>(cube: bool) -> [u32; N] {
    let (mut out, mut n, mut p) = ([0; N], 0, 2u128);
    while n < N {
        let mut d = 2;
        while d * d <= p && !p.is_multiple_of(d) {
            d += 1;
        }
        if d * d > p {
            // The largest r with r^k <= p * 2^(32 k), whose low 32 bits are the fraction.
            let (mut lo, mut hi) = (0u128, 1u128 << 37);
            while hi - lo > 1 {
                let r = (lo + hi) / 2;
                let fits = if cube {
                    r * r * r <= p << 96
                } else {
                    r * r <= p << 64
                };
                if fits { lo = r } else { hi = r }
            }
            out[n] = lo as u32;
            n += 1;
        }
        p += 1;
    }
    out
}

const K: [u32; 64] = fractions(true);

pub struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        const START: [u32; 8] = fractions(false);
        Self {
            state: START,
            block: [0; 64],
            len: 0,
        }
    }
}

impl Sha256 {
    pub fn update(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            let at = (self.len % 64) as usize;
            let n = data.len().min(64 - at);
            self.block[at..at + n].copy_from_slice(&data[..n]);
            self.len += n as u64;
            data = &data[n..];
            if at + n == 64 {
                self.compress();
            }
        }
    }

    pub fn finish(mut self) -> [u8; 32] {
        let bits = self.len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.len % 64 != 56 {
            self.update(&[0]);
        }
        self.update(&bits.to_be_bytes());
        let mut out = [0; 32];
        for (o, s) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            *o = s.to_be_bytes();
        }
        out
    }

    fn compress(&mut self) {
        let mut w = [0u32; 64];
        for (w, b) in w.iter_mut().zip(self.block.as_chunks::<4>().0) {
            *w = u32::from_be_bytes(*b);
        }
        for i in 16..64 {
            let (a, b) = (w[i - 15], w[i - 2]);
            let s0 = a.rotate_right(7) ^ a.rotate_right(18) ^ (a >> 3);
            let s1 = b.rotate_right(17) ^ b.rotate_right(19) ^ (b >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for (k, w) in K.iter().zip(w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add((e & f) ^ (!e & g))
                .wrapping_add(*k)
                .wrapping_add(w);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let t2 = s0.wrapping_add((a & b) ^ (a & c) ^ (b & c));
            (h, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
        }
        for (s, x) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(x);
        }
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::default();
    h.update(data);
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(data: &[u8]) -> String {
        sha256(data).iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn standard_vectors() {
        assert_eq!(
            hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(&[b'a'; 1_000_000]),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
        let mut parts = Sha256::default();
        for part in [b'a'; 1000].chunks(37) {
            parts.update(part);
        }
        assert_eq!(parts.finish(), sha256(&[b'a'; 1000]));
    }
}
