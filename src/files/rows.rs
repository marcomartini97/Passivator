//! Tables that stay on disk because a pass reads only a few of their rows: token embeddings, and memories that a hash
//! of the last tokens addresses.
use crate::{
    quant::blocks::floats,
    engine::{compute::Raw, worker::Worker},
    experts::host::{Matrix, read_all},
    sys::parallel,
};
use std::{
    fs::File,
    io::{self, Result},
    sync::Arc,
};

fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}

enum Bytes {
    File(File, Matrix),
    Held(Vec<u8>),
}
pub struct RowTable {
    bytes: Bytes,
    /// Bytes of a row.
    stride: usize,
    kind: u32,
    rows: u64,
    width: usize,
}
impl RowTable {
    /// A table of `rows` rows at `at` in `file`.
    pub fn new(file: File, at: Matrix, kind: u32, width: usize, rows: u64) -> Result<Self> {
        if rows == 0 || width == 0 || !(at.len as u64).is_multiple_of(rows) {
            return Err(bad("table has the wrong size"));
        }
        Self { stride: (at.len as u64 / rows) as usize, bytes: Bytes::File(file, at), kind, rows, width }.checked()
    }
    /// A matrix that is in memory.
    pub fn held(raw: Raw) -> Result<Self> {
        let [width, rows] = raw.dims[..] else { return Err(bad("expected a table")) };
        if rows == 0 || width == 0 || !(raw.data.len() as u64).is_multiple_of(rows) {
            return Err(bad("table has the wrong size"));
        }
        let stride = (raw.data.len() as u64 / rows) as usize;
        Self { stride, bytes: Bytes::Held(raw.data), kind: raw.kind, rows, width: width as usize }.checked()
    }
    fn checked(self) -> Result<Self> {
        // The type has a decoder, and rows end where its blocks do.
        if floats(self.kind, &vec![0; self.stride])?.len() != self.width {
            return Err(bad("rows of a table do not end with a block"));
        }
        Ok(self)
    }
    pub fn width(&self) -> usize {
        self.width
    }
    /// The rows of these tokens.
    pub fn tokens(&self, ids: &[u32]) -> Result<Vec<f32>> {
        self.read(&ids.iter().map(|&id| u64::from(id)).collect::<Vec<_>>())
    }
    /// The values of these rows, one after the other. Each is read once.
    pub fn read(&self, ids: &[u64]) -> Result<Vec<f32>> {
        let mut unique = ids.to_vec();
        unique.sort_unstable();
        unique.dedup();
        if unique.last().is_some_and(|&id| id >= self.rows) {
            return Err(bad("row outside its table"));
        }
        let one = |i: usize| -> Result<Vec<f32>> {
            let at = unique[i] * self.stride as u64;
            match &self.bytes {
                Bytes::Held(all) => floats(self.kind, &all[at as usize..][..self.stride]),
                Bytes::File(file, m) => {
                    let mut data = vec![0; self.stride];
                    read_all(file, &mut data, m.offset + at, self.stride)?;
                    floats(self.kind, &data)
                }
            }
        };
        let rows = parallel::map(unique.len(), one).into_iter().collect::<Result<Vec<_>>>()?;
        let mut out = vec![0.0; ids.len() * self.width];
        // Fewer pieces than rows, as a row alone is not worth a thread.
        const ROWS: usize = 64;
        parallel::chunks(&mut out, ROWS * self.width, |i, out| {
            for (to, id) in out.chunks_exact_mut(self.width).zip(&ids[i * ROWS..]) {
                to.copy_from_slice(&rows[unique.binary_search(id).expect("every id is in the list")]);
            }
        });
        Ok(out)
    }
}

/// A table read by a thread of its own, while the layers before the one that needs the rows run.
pub struct Ahead(Worker<Vec<u64>, Result<Vec<f32>>>);
impl Ahead {
    pub fn new(table: Arc<RowTable>) -> Result<Self> {
        Worker::new("passivator-rows", move |ids: Vec<u64>| table.read(&ids)).map(Self)
    }
    pub fn start(&mut self, ids: Vec<u64>) {
        self.0.start(ids);
    }
    pub fn finish(&mut self) -> Result<Vec<f32>> {
        self.0.finish().unwrap_or_else(|| Err(bad("no rows were asked for")))
    }
}

/// Addresses of a table by the last tokens. For each length from two up to the number of factors, some heads: the
/// tokens times a factor each, joined by XOR, and the remainder of a size of the head's own.
#[derive(Clone, Debug)]
pub struct TokenHash {
    /// The newest token's factor first.
    pub factors: Vec<u64>,
    pub sizes: Vec<u64>,
    pub offsets: Vec<u64>,
    /// Stands for the tokens before the text.
    pub before: u32,
}
impl TokenHash {
    pub fn new(factors: &[i64], sizes: &[i64], offsets: &[i64], before: u32, rows: u64) -> Result<Self> {
        let all = |v: &[i64]| v.iter().map(|&v| u64::try_from(v).ok()).collect::<Option<Vec<_>>>();
        let (Some(factors), Some(sizes), Some(offsets)) = (all(factors), all(sizes), all(offsets)) else {
            return Err(bad("negative numbers in a token hash"));
        };
        let fits = factors.len() >= 2
            && !sizes.is_empty()
            && sizes.len().is_multiple_of(factors.len() - 1)
            && offsets.len() == sizes.len()
            && sizes.iter().zip(&offsets).all(|(&s, &o)| s > 0 && o.checked_add(s).is_some_and(|end| end <= rows));
        if !fits {
            return Err(bad("token hash does not fit its table"));
        }
        Ok(Self { factors, sizes, offsets, before })
    }
    /// The rows of each of the tokens `new`, which come after `text`.
    pub fn rows(&self, text: &[u32], new: &[u32]) -> Vec<u64> {
        let heads = self.sizes.len() / (self.factors.len() - 1);
        let token = |i: usize, back: usize| {
            let at = (text.len() + i).checked_sub(back);
            let id = at.map(|at| if at < text.len() { text[at] } else { new[at - text.len()] });
            u64::from(id.unwrap_or(self.before))
        };
        let mut out = Vec::with_capacity(new.len() * self.sizes.len());
        for i in 0..new.len() {
            let mut mixed = token(i, 0).wrapping_mul(self.factors[0]);
            for (back, f) in self.factors.iter().enumerate().skip(1) {
                mixed ^= token(i, back).wrapping_mul(*f);
                let own = (back - 1) * heads..back * heads;
                out.extend(self.sizes[own.clone()].iter().zip(&self.offsets[own]).map(|(s, o)| mixed % s + o));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_come_in_the_order_asked_for() {
        let path = std::env::temp_dir().join(format!("passivator-rows-{}", std::process::id()));
        let half = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
        let mut data = vec![7u8; 10];
        data.extend((0..40).flat_map(|i| half(i as f32)));
        std::fs::write(&path, data).unwrap();
        let open = |len| RowTable::new(File::open(&path).unwrap(), Matrix { file: 0, offset: 10, len }, 30, 4, 10);
        let t = Arc::new(open(80).unwrap());
        assert_eq!(t.read(&[9, 0, 9]).unwrap(), [36., 37., 38., 39., 0., 1., 2., 3., 36., 37., 38., 39.]);
        assert!(t.read(&[10]).is_err() && open(70).is_err() && open(160).is_err());
        let mut a = Ahead::new(t).unwrap();
        a.start(vec![1]);
        assert_eq!(a.finish().unwrap(), [4., 5., 6., 7.]);
        assert!(a.finish().is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn addresses_match_a_published_example() {
        // The tokens 361, 26003, 29 of Qwen4-35B-A3B, whose rows ArXivSignals No. 7 lists.
        let sizes = [
            10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247,
            10000253, 10000261, 10000271, 10000303, 10000339,
        ];
        let offsets: Vec<i64> = sizes.iter().scan(0, |sum, s| Some(std::mem::replace(sum, *sum + s))).collect();
        let factors = [23703573157769, 20109073645365, 8052911324071];
        let h = TokenHash::new(&factors, &sizes, &offsets, 0, 160003584).unwrap();
        let want = [
            9431530, 15701307, 26762362, 31515484, 49660791, 57441957, 60773794, 76750471, 85697076, 93405006, 108796963,
            118017163, 120898606, 137945896, 149553021, 151714261,
        ];
        assert_eq!(h.rows(&[361, 26003], &[29]), want);
        assert_eq!(h.rows(&[], &[361, 26003, 29])[32..], want);
        assert_eq!(h.rows(&[], &[5]), h.rows(&[0, 0], &[5]));
        assert!(TokenHash::new(&factors, &sizes, &offsets, 0, 160000000).is_err());
    }
}
