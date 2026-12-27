//! Memories that the last tokens address, on several residual streams (Engram, arXiv 2601.07372). The rows of a large table that a
//! hash picks make a value and a key for each stream. A stream gets the value as far as its query meets its key, and a fixed share of
//! it besides.
use super::compute::{Compute, Raw, bad};
use crate::rows::TokenHash;
use std::io::Result;

/// Rows whose keys are there at a time.
const PART: usize = 128;

pub struct Engram<C: Compute> {
    pub hash: TokenHash,
    streams: usize,
    width: usize,
    /// Of the values of each head of the table.
    lookup: C::Row,
    heads: usize,
    each: usize,
    /// To the keys of all streams, and to the value.
    parts: [C::Mat; 2],
    bias: [(Vec<f32>, C::Row); 2],
    query: C::Row,
    key: C::Row,
    value: C::Row,
    /// The gain of the value times the share of each stream.
    share: C::Row,
    eps: f32,
}
/// What the file has of it.
pub struct EngramParts {
    pub hash: TokenHash,
    /// `[head][value]`
    pub lookup: Vec<f32>,
    /// Rows for the keys of the streams, then for the value, and a bias for each.
    pub project: Raw,
    pub bias: Vec<f32>,
    /// Gains, `[stream][value]`.
    pub query: Vec<f32>,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    /// `[stream][value]`
    pub share: Vec<f32>,
    pub eps: f32,
}
impl<C: Compute> Engram<C> {
    pub fn new(o: &C, p: EngramParts) -> Result<Self> {
        let (width, heads) = (p.value.len(), p.hash.sizes.len());
        let streams = p.query.len() / width.max(1);
        let wide = streams * width;
        let fits = wide > 0 && [&p.query, &p.key, &p.share].iter().all(|x| x.len() == wide) && p.bias.len() == wide + width;
        if !fits || !p.lookup.len().is_multiple_of(heads) || p.project.dims != [p.lookup.len() as u64, (wide + width) as u64] {
            return Err(bad("an n-gram memory whose parts do not fit each other"));
        }
        let share: Vec<f32> = p.share.iter().enumerate().map(|(i, s)| s * p.value[i % width]).collect();
        let bias = |x: &[f32]| Ok::<_, std::io::Error>((x.to_vec(), o.row(x)?));
        Ok(Self {
            streams, width, heads,
            each: p.lookup.len() / heads,
            lookup: o.row(&p.lookup)?,
            parts: [o.mat(p.project.rows(0, wide)?)?, o.mat(p.project.rows(wide, width)?)?],
            bias: [bias(&p.bias[..wide])?, bias(&p.bias[wide..])?],
            query: o.row(&p.query)?,
            key: o.row(&p.key)?,
            value: o.row(&p.value)?,
            share: o.row(&share)?,
            hash: p.hash,
            eps: p.eps,
        })
    }
    /// Adds to the streams what the rows `found` of the table say, unless a token is to be left out.
    pub fn recall(&self, o: &C, x: &mut C::Streams, found: &[f32], keep: &[bool]) -> Result<()> {
        let (n, row, wide) = (keep.len(), self.heads * self.each, self.streams * self.width);
        if found.len() != n * row {
            return Err(bad("n-gram rows are missing"));
        }
        if !keep.contains(&true) {
            return Ok(());
        }
        // What each part finds takes the place of its queries, as rows of all streams are large.
        let mut all = o.norm_streams(x, &self.query, self.eps)?;
        for (from, keep) in (0..n).step_by(PART).zip(keep.chunks(PART)) {
            let rows = keep.len();
            let found = o.from_rows(&o.row(&found[from * row..][..rows * row])?, self.heads, self.each)?;
            let e = o.norm_streams(&found, &self.lookup, self.eps)?;
            let y = o.mul_each([&self.parts[0], &self.parts[1]], &e)?;
            let plus = |y: &C::Row, (host, one): &(Vec<f32>, C::Row)| if rows == 1 { o.add(y, one) } else { o.add(y, &o.row(&host.repeat(rows))?) };
            let (k, v) = (plus(&y[0], &self.bias[0])?, plus(&y[1], &self.bias[1])?);
            let k = o.norm_streams(&o.from_rows(&k, self.streams, self.width)?, &self.key, self.eps)?;
            let share = o.norm_streams(&o.streams(&v, self.streams)?, &self.share, self.eps)?;
            let v = o.rms_norm(&v, &self.value, self.eps)?;
            let q = if rows == n { all.clone() } else { o.part(&all, from * wide, rows * wide)? };
            let y = o.add(&o.matched(&q, &k, &v, self.streams, self.width)?, &share)?;
            let y = if keep.contains(&false) {
                let mask: Vec<f32> = keep.iter().flat_map(|&k| std::iter::repeat_n(f32::from(u8::from(k)), wide)).collect();
                o.times(&y, &o.row(&mask)?)?
            } else {
                y
            };
            if rows == n {
                return o.write_all(x, &y, self.width);
            }
            o.put(&mut all, from * wide, &y)?;
        }
        o.write_all(x, &all, self.width)
    }
}
