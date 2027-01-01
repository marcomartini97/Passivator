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
    /// Of the values of each head of the table, if lookup rows are normed per head.
    lookup: Option<C::Row>,
    heads: usize,
    each: usize,
    /// To the keys of all streams, and to the value.
    parts: [C::Mat; 2],
    bias: Option<[(Vec<f32>, C::Row); 2]>,
    query: C::Row,
    key: C::Row,
    value: Option<C::Row>,
    /// The gain of the value times the share of each stream.
    share: Option<C::Row>,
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
        let (in_dim, out_dim) = (p.project.dims[0] as usize, p.project.dims[1] as usize);
        let heads = p.hash.sizes.len();
        let width = if p.value.is_empty() {
            out_dim.checked_sub(p.query.len()).unwrap_or(0)
        } else {
            p.value.len()
        };
        let streams = p.query.len() / width.max(1);
        let wide = streams * width;
        let fits = wide > 0
            && p.query.len() == wide
            && p.key.len() == wide
            && (p.share.is_empty() || p.share.len() == wide)
            && (p.bias.is_empty() || p.bias.len() == wide + width)
            && (p.lookup.is_empty() || p.lookup.len() == in_dim);
        if !fits || !in_dim.is_multiple_of(heads) || p.project.dims != [in_dim as u64, (wide + width) as u64] {
            return Err(bad("an n-gram memory whose parts do not fit each other"));
        }
        let share = if p.share.is_empty() {
            None
        } else {
            let s: Vec<f32> = p.share.iter().enumerate().map(|(i, s)| s * p.value.get(i % width).copied().unwrap_or(1.0)).collect();
            Some(o.row(&s)?)
        };
        let bias = if p.bias.is_empty() {
            None
        } else {
            let mk = |x: &[f32]| Ok::<_, std::io::Error>((x.to_vec(), o.row(x)?));
            Some([mk(&p.bias[..wide])?, mk(&p.bias[wide..])?])
        };
        Ok(Self {
            streams, width, heads,
            each: in_dim / heads,
            lookup: (!p.lookup.is_empty()).then(|| o.row(&p.lookup)).transpose()?,
            parts: [o.mat(p.project.rows(0, wide)?)?, o.mat(p.project.rows(wide, width)?)?],
            bias,
            query: o.row(&p.query)?,
            key: o.row(&p.key)?,
            value: (!p.value.is_empty()).then(|| o.row(&p.value)).transpose()?,
            share,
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
            let raw_e = o.row(&found[from * row..][..rows * row])?;
            let e = match &self.lookup {
                Some(gain) => o.norm_streams(&o.from_rows(&raw_e, self.heads, self.each)?, gain, self.eps)?,
                None => raw_e,
            };
            let y = o.mul_each([&self.parts[0], &self.parts[1]], &e)?;
            let (k, v) = match &self.bias {
                Some([b0, b1]) => {
                    let plus = |y: &C::Row, (host, one): &(Vec<f32>, C::Row)| if rows == 1 { o.add(y, one) } else { o.add(y, &o.row(&host.repeat(rows))?) };
                    (plus(&y[0], b0)?, plus(&y[1], b1)?)
                }
                None => (y[0].clone(), y[1].clone()),
            };
            let k = o.norm_streams(&o.from_rows(&k, self.streams, self.width)?, &self.key, self.eps)?;
            let share = self.share.as_ref().map(|sh| o.norm_streams(&o.streams(&v, self.streams)?, sh, self.eps)).transpose()?;
            let v = match &self.value {
                Some(gain) => o.rms_norm(&v, gain, self.eps)?,
                None => v,
            };
            let q = if rows == n { all.clone() } else { o.part(&all, from * wide, rows * wide)? };
            let m = o.matched(&q, &k, &v, self.streams, self.width)?;
            let y = match &share {
                Some(sh) => o.add(&m, sh)?,
                None => m,
            };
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
