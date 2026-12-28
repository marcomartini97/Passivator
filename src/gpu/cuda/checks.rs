use super::*;
#[test]
#[ignore = "requires NVIDIA GPU"]
fn rows_of_mixed_matrices_have_the_bits_of_single_rows() {
    let e = Engine::new(0).unwrap();
    // Whole blocks of 256 columns, and a part of one.
    for (cols, height) in [(256usize, 512usize), (320, 7), (3072, 513)] {
        let noise = |n: usize, by: usize| (0..n).map(|i| ((i * by + 11) % 1009) as f32 / 504.5 - 1.).collect::<Vec<_>>();
        let floats = noise(cols * height, 773).iter().flat_map(|v| v.to_le_bytes()).collect();
        // Blocks of 32 bytes with a half float before each.
        let packed = (0..cols * height / 32).flat_map(|b| {
            let codes = (0..32).map(move |i| ((b * 31 + i * 7) % 255) as u8);
            0x1c00u16.to_le_bytes().into_iter().chain(codes)
        }).collect();
        let dims = || vec![cols as u64, height as u64];
        let a = super::Linear::new(e.matrix(0, dims(), floats).unwrap()).unwrap();
        let b = super::Linear::new(e.matrix(8, dims(), packed).unwrap()).unwrap();
        for rows in 1..=9 {
            let x = noise(cols * rows, 331);
            let all = super::Linear::forward_each(&[&a, &b], &e, &e.upload(&x).unwrap()).unwrap();
            let all: Vec<_> = all.iter().map(|y| e.download(y).unwrap()).collect();
            for (r, x) in x.chunks_exact(cols).enumerate().take(if rows > 8 { 0 } else { rows }) {
                let one = super::Linear::forward_each(&[&a, &b], &e, &e.upload(x).unwrap()).unwrap();
                for (all, one) in all.iter().zip(&one) {
                    let one = e.download(one).unwrap();
                    assert!(all[r * height..][..height].iter().zip(&one).all(|(a, b)| a.to_bits() == b.to_bits()), "{cols} x {height}, row {r} of {rows}");
                    assert!(one.iter().any(|v| *v != 0.));
                }
            }
        }
    }
}

/// What stays after a pass must not lie in the block that passes get when little VRAM is left, as nothing else could have that
/// memory then.
#[test]
#[ignore = "requires NVIDIA GPU"]
fn what_outlives_a_pass_lets_its_memory_go() {
    use crate::{cpu::kv::Format, engine::compute::AttentionShape};
    let e = Engine::new(0).unwrap();
    e.0.reserve(512 << 20).unwrap();
    assert!(e.0.reserved());
    let of_a_pass = e.output(4 << 20).unwrap();
    let shape = AttentionShape::dense(4, 4, 64, 256, (Format::Turbo(4), Format::Turbo(4)));
    let _cache = rows::RowCache::new(&e, &shape, 256).unwrap();
    let _kept = e.keep(&vec![1.0; 1 << 20]).unwrap();
    let _hidden = e.upload(&[1.0; 4096]).unwrap();
    e.0.trim().unwrap();
    assert!(e.0.reserved(), "a pass still uses it");
    drop(of_a_pass);
    e.0.trim().unwrap();
    assert!(!e.0.reserved(), "small buffers hold the whole block");
}
