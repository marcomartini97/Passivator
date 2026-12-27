//! Images in another size, by cubic interpolation.
use super::Image;
use crate::sys::parallel;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cubic {
    /// The slope of the curve at one: -0.5 (Catmull-Rom) or -0.75.
    pub slope: f32,
    /// Whether a smaller image takes the mean over all pixels, rather than those around each point alone.
    pub smooth: bool,
}

/// For each new place, the first old one and the weights from there on.
fn weights(from: usize, to: usize, c: Cubic) -> Vec<(usize, Vec<f32>)> {
    let step = from as f64 / to as f64;
    let wide = if c.smooth { step.max(1.) } else { 1. };
    let a = f64::from(c.slope);
    let curve = |x: f64| match x.abs() {
        x if x < 1. => ((a + 2.) * x - (a + 3.)) * x * x + 1.,
        x if x < 2. => (((x - 5.) * x + 8.) * x - 4.) * a,
        _ => 0.,
    };
    let of = |i: usize| {
        let centre = (i as f64 + 0.5) * step - 0.5;
        let (low, high) = (
            (centre - 2. * wide).ceil() as i64,
            (centre + 2. * wide).floor() as i64,
        );
        let last = from as i64 - 1;
        let (first, end) = (low.clamp(0, last), high.clamp(0, last));
        let mut w = vec![0.; (end - first + 1) as usize];
        for at in low..=high {
            // Outside there is nothing, or the pixel at the edge again.
            if (0..=last).contains(&at) || !c.smooth {
                w[(at.clamp(0, last) - first) as usize] += curve((at as f64 - centre) / wide);
            }
        }
        let sum: f64 = w.iter().sum();
        (first as usize, w.iter().map(|w| (w / sum) as f32).collect())
    };
    (0..to).map(of).collect()
}

/// Rows of red, green and blue from 0 to 255. Smooth ones are whole bytes, as Pillow makes them. The others keep what the
/// curve adds beyond black and white at sharp edges, as OpenCV does with floats: models that learned from those need it.
pub fn cubic(x: &Image, width: usize, height: usize, c: Cubic) -> Vec<f32> {
    let mut rgb = sample(x, width, height, c);
    if c.smooth {
        parallel::chunks(&mut rgb, 3 * width, |_, line| line.iter_mut().for_each(|v| *v = v.round().clamp(0., 255.)));
    }
    rgb
}
fn sample(x: &Image, width: usize, height: usize, c: Cubic) -> Vec<f32> {
    assert!(width > 0 && height > 0, "an image without pixels");
    if (width, height) == (x.width, x.height) {
        return x.rgb.iter().map(|&v| f32::from(v)).collect();
    }
    let (columns, rows) = (
        weights(x.width, width, c),
        weights(x.height, height, c),
    );
    let mut lines = vec![0f32; 3 * width * x.height];
    parallel::chunks(&mut lines, 3 * width, |y, out| {
        let from = x.rgb[3 * y * x.width..][..3 * x.width].as_chunks::<3>().0;
        for (o, (first, w)) in out.as_chunks_mut::<3>().0.iter_mut().zip(&columns) {
            for (p, w) in from[*first..].iter().zip(w) {
                o.iter_mut()
                    .zip(p)
                    .for_each(|(o, &p)| *o += w * f32::from(p));
            }
        }
    });
    let mut rgb = vec![0f32; 3 * width * height];
    parallel::chunks(&mut rgb, 3 * width, |y, sum| {
        let (first, w) = &rows[y];
        for (line, w) in lines.chunks_exact(3 * width).skip(*first).zip(w) {
            sum.iter_mut().zip(line).for_each(|(s, l)| *s += w * l);
        }
    });
    rgb
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_images_stay_flat_and_ramps_stay_ramps() {
        for smooth in [false, true] {
            let c = Cubic {
                slope: -0.5,
                smooth,
            };
            let flat = Image {
                width: 7,
                height: 5,
                rgb: vec![77; 105],
            };
            for (w, h) in [(3, 2), (20, 11), (7, 1)] {
                assert!(cubic(&flat, w, h, c).iter().all(|&v| (v - 77.).abs() < 1e-4));
            }
            let ramp = Image {
                width: 64,
                height: 1,
                rgb: (0..64).flat_map(|v| [4 * v; 3]).collect(),
            };
            let y = cubic(&ramp, 32, 1, c);
            // Away from the edges, a pixel is the mean of the two it stands for.
            assert!((4..28).all(|i| (y[3 * i] - (8 * i + 2) as f32).abs() <= 1.));
        }
    }
    #[test]
    fn only_smooth_images_end_at_black_and_white() {
        // An edge from black to white, twice as large. The numbers are those of cv2.resize with INTER_CUBIC on floats.
        let edge = Image {
            width: 4,
            height: 1,
            rgb: [0, 0, 255, 255].iter().flat_map(|&v| [v; 3]).collect(),
        };
        let of = |slope, smooth| cubic(&edge, 8, 1, Cubic { slope, smooth });
        let y: Vec<f32> = of(-0.75, false).iter().step_by(3).copied().collect();
        let want = [0.0, -8.96484375, -26.89453125, 57.7734375, 197.2265625, 281.89453125, 263.96484375, 255.0];
        assert!(y.iter().zip(want).all(|(y, w)| (y - w).abs() < 1e-3), "{y:?}");
        assert!(of(-0.5, true).iter().all(|v| (0. ..=255.).contains(v) && v.fract() == 0.));
    }
}
