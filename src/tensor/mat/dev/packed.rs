//! The distinct rows that the queries of a chunk read, for kernels that expand packed rows.

/// Each query starts with the same sink. Preserve the order (and padding)
/// within each query while avoiding repeated expansions across the chunk.
///
/// The rows, and `idx` as places among them. None when a query has no rows, too many, or another first one.
pub fn compact(idx: &[u32], cnt: &[i32]) -> Option<(Vec<u32>, Vec<u32>)> {
    let width = idx.len().checked_div(cnt.len())?;
    if width == 0 || !idx.len().is_multiple_of(cnt.len()) {
        return None;
    }
    if cnt.len() == 1 {
        let n = usize::try_from(cnt[0]).ok()?;
        return Some((idx.get(..n)?.to_vec(), (0..width as u32).collect()));
    }
    let mut ids = Vec::with_capacity(width);
    let mut map = std::collections::HashMap::with_capacity(width);
    let mut local = vec![0; idx.len()];
    for ((src, dst), &n) in idx
        .chunks_exact(width)
        .zip(local.chunks_exact_mut(width))
        .zip(cnt)
    {
        if n <= 0 || src[0] != idx[0] {
            return None;
        }
        for (&id, slot) in src.get(..n as usize)?.iter().zip(dst) {
            *slot = *map.entry(id).or_insert_with(|| {
                let i = ids.len();
                ids.push(id);
                i as u32
            });
        }
    }
    Some((ids, local))
}

#[cfg(test)]
#[test]
fn sink_once_then_only_visible_rows() {
    let (ids, local) = compact(&[2, 8, 4, 0, 2, 4, 6, 8], &[3, 4]).unwrap();
    assert_eq!(ids, [2, 8, 4, 6]);
    assert_eq!(local, [0, 1, 2, 0, 0, 2, 3, 1]);
    assert!(compact(&[1, 2], &[3]).is_none());
    assert!(compact(&[1, 2, 3, 4], &[2, 2]).is_none());
    assert_eq!(
        compact(&[7, 9, 2], &[3]).unwrap(),
        (vec![7, 9, 2], vec![0, 1, 2])
    );
}
