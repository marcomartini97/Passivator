//! What a sequence of the Qwen family keeps beside its K/V: the positions of an image prompt, and how much of a reply
//! the next turn repeats.

/// An image, or a frame of a video, in a prompt: `width * height` rows from token `start` on. The frames of a video
/// share its hash.
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    pub start: usize,
    pub width: usize,
    pub height: usize,
    pub hash: u64,
}

/// The M-RoPE positions of the `len` rows of a prompt (time, height, width and none), and the first one after them.
/// Text moves all of them on by one a token, an image by its longer side. None when the grids overlap or run past the
/// prompt.
pub fn positions(len: usize, grids: &[Grid]) -> Option<(Vec<[i32; 4]>, i32)> {
    let (mut out, mut at) = (Vec::with_capacity(len), 0i32);
    let text = |out: &mut Vec<[i32; 4]>, to: usize, at: &mut i32| {
        while out.len() < to {
            out.push([*at; 4]);
            *at += 1;
        }
    };
    for g in grids {
        let rows = g.width.checked_mul(g.height).filter(|&n| n > 0)?;
        if g.start < out.len() || g.start.checked_add(rows)? > len {
            return None;
        }
        text(&mut out, g.start, &mut at);
        out.extend(
            (0..rows).map(|k| [at, at + (k / g.width) as i32, at + (k % g.width) as i32, 0]),
        );
        at += g.width.max(g.height) as i32;
    }
    text(&mut out, len, &mut at);
    Some((out, at))
}

/// By grid, the hash that a prefix cache knows it by: the frames of a video differ by their place in it.
pub fn frame_hashes(grids: &[Grid]) -> Vec<u64> {
    grids
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let first = grids[..i]
                .iter()
                .rposition(|x| x.hash != g.hash)
                .map_or(0, |k| k + 1);
            g.hash
                .wrapping_add(((i - first) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        })
        .collect()
}

/// How many of the tokens `fed` of a reply the next turn's history repeats: `n` and the end token when the model ended
/// it, else without trailing whitespace, which templates trim. `text` decodes tokens.
pub fn kept(fed: &[u32], n: usize, ended: bool, text: impl Fn(&[u32]) -> Option<String>) -> usize {
    if ended {
        return (n + 1).min(fed.len());
    }
    let mut k = n.min(fed.len());
    while k > 0 && text(&fed[..k]).is_some_and(|s| s.ends_with(char::is_whitespace)) {
        k -= 1;
    }
    k
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_advance_by_their_longer_side() {
        let g = |start, width, height, hash| Grid {
            start,
            width,
            height,
            hash,
        };
        let (p, next) = positions(10, &[g(2, 3, 2, 7)]).unwrap();
        assert_eq!(p[..2], [[0; 4], [1; 4]]);
        assert_eq!(
            p[2..8],
            [
                [2, 2, 2, 0],
                [2, 2, 3, 0],
                [2, 2, 4, 0],
                [2, 3, 2, 0],
                [2, 3, 3, 0],
                [2, 3, 4, 0]
            ]
        );
        assert_eq!((p[8], p[9], next), ([5; 4], [6; 4], 7));
        assert_eq!(
            positions(3, &[]).unwrap(),
            (vec![[0; 4], [1; 4], [2; 4]], 3)
        );
        for bad in [
            vec![g(5, 3, 2, 7)],
            vec![g(0, 2, 2, 1), g(3, 1, 1, 2)],
            vec![g(0, 0, 1, 1)],
            vec![g(1, usize::MAX, 2, 1)],
        ] {
            assert!(positions(10, &bad).is_none());
        }
        let h = frame_hashes(&[g(0, 1, 1, 7), g(1, 1, 1, 7), g(2, 1, 1, 9)]);
        assert!(h[0] == 7 && h[1] != 7 && h[2] == 9);
    }

    #[test]
    fn trailing_whitespace_is_not_kept() {
        let text = |t: &[u32]| Some(t.iter().map(|&c| char::from_u32(c).unwrap()).collect());
        let fed: Vec<u32> = "ab \n!".chars().map(u32::from).collect();
        assert_eq!(kept(&fed, 4, false, text), 2);
        assert_eq!(kept(&fed, 5, false, text), 5);
        assert_eq!(kept(&fed, 4, true, text), 5);
        assert_eq!(kept(&[32, 32], 2, false, text), 0);
    }
}
