//! Shared vision encoder helpers over [`Device`]: projection + bias/residual,
//! chunked MLP unit, and full-patch attention.
use super::{
    device::Device,
    standard::{Engine, Vector, rows},
};
use crate::vision::encoder::{Bend, Heads};
use std::io::Result;

/// Patches that go through the wide middle of a unit together.
pub(crate) const ROWS: usize = 1024;

/// Adds optional bias and residual to `y` (rows of `width` values).
pub(crate) fn plus<D: Device>(
    e: &Engine<D>,
    y: Vector<D>,
    width: usize,
    bias: Option<&Vector<D>>,
    base: Option<&Vector<D>>,
) -> Result<Vector<D>> {
    if bias.is_some() || base.is_some() {
        D::image_unit(e, &y, width, width, Bend::None, 1., bias, base)
    } else {
        Ok(y)
    }
}

/// Chunked feed-forward unit over `ROWS` patches at a time.
#[allow(clippy::too_many_arguments)]
pub(crate) fn unit<D: Device>(
    e: &Engine<D>,
    cols: usize,
    middle: usize,
    wide: usize,
    height: usize,
    x: &Vector<D>,
    bias: [Option<&Vector<D>>; 2],
    how: Bend,
    scale: f32,
    base: Option<&Vector<D>>,
    mul_up: impl Fn(&Vector<D>) -> Result<Vector<D>>,
    mul_down: impl Fn(&Vector<D>) -> Result<Vector<D>>,
) -> Result<Vector<D>> {
    let n_rows = rows(x.elements(), cols)? as usize;
    let size = if how == Bend::Gated { middle / 2 } else { middle };
    let part = |x: &Vector<D>| -> Result<Vector<D>> {
        let mid = mul_up(x)?;
        let bent = D::image_unit(e, &mid, size, wide, how, scale, bias[0], None)?;
        drop(mid);
        mul_down(&bent)
    };
    let y = if n_rows <= ROWS {
        part(x)?
    } else {
        let out = e.output(n_rows * height)?;
        for first in (0..n_rows).step_by(ROWS) {
            let n = ROWS.min(n_rows - first);
            let y = part(&e.part(x, first * cols, n * cols)?)?;
            e.0.copy_part(&out.0, 4 * first * height, &y.0, 0, 4 * n * height)?;
        }
        out
    };
    plus(e, y, height, bias[1], base)
}

/// Full-patch self-attention over `qkv` and rotary `turns`.
pub(crate) fn look<D: Device>(
    e: &Engine<D>,
    h: Heads,
    qkv: &Vector<D>,
    turns: &Vector<D>,
) -> Result<Vector<D>> {
    D::image_look(e, h, qkv, turns)
}
