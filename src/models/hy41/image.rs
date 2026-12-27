use super::*;
use crate::vision::{
    Image,
    encoder::{Eyes, Heads},
    patches,
};

pub(super) fn cut(img: &Image, most: usize) -> Result<Patches> {
    let img = patches::resize(img, 32, 4096, most.clamp(4, 4096) * 1024)?;
    Ok(Patches {
        across: img.width / 32 + 1,
        down: img.height / 32,
        values: patches::patches(&img, 16),
    })
}
impl<C: Eyes> Hy41<C> {
    pub(super) fn project(&self, p: &Patches, blocks: usize) -> Result<Vec<f32>> {
        let a = &self.w;
        let d = &a.device;
        let (w, h) = (
            p.across.saturating_sub(1).saturating_mul(2),
            p.down.saturating_mul(2),
        );
        let n = w
            .checked_mul(h)
            .filter(|&n| n > 0 && n <= 16384 && p.values.len() == n * 768)
            .ok_or_else(bad)?;
        let pixels = d.row(&p.values)?;
        let patch = a.affine(
            "vit.embeddings.patch_embedding",
            &pixels,
            &[1152, 3, 16, 16],
            n,
        )?;
        let grid = a.values("vit.embeddings.position_embedding.weight", &[16385, 1152])?;
        let mut x = d.add(
            &patch,
            &d.row(&patches::positions(&grid[1152..], 128, 1152, w, h))?,
        )?;
        for i in 0..blocks {
            let p = format!("vit.layers.{i}");
            let z = a.layer(&format!("{p}.input_layernorm"), &x, 1152, EPS)?;
            let z = a.full_attention(
                [
                    &format!("{p}.self_attn.q_proj"),
                    &format!("{p}.self_attn.k_proj"),
                    &format!("{p}.self_attn.v_proj"),
                ],
                &z,
                n,
                Heads {
                    count: 16,
                    size: 72,
                    near: true,
                },
            )?;
            x = d.add(
                &x,
                &a.affine(&format!("{p}.self_attn.o_proj"), &z, &[1152, 1152], n)?,
            )?;
            let z = a.layer(&format!("{p}.post_attention_layernorm"), &x, 1152, EPS)?;
            let z = a.affine(&format!("{p}.mlp.dense_h_to_4h"), &z, &[4304, 1152], n)?;
            x = d.add(
                &x,
                &a.affine(
                    &format!("{p}.mlp.dense_4h_to_h"),
                    &a.gelu(&z)?,
                    &[1152, 4304],
                    n,
                )?,
            )?;
        }
        let x = d.rms_norm(
            &x,
            &d.row(&a.vector("vit.perceive.norm.weight", 1152)?)?,
            EPS,
        )?;
        let x = d.row(&patches::merge(&d.host(&x)?, w, h, 1152, 2))?;
        let x = a.affine("vit.perceive.proj.0", &x, &[4608, 1152, 2, 2], n / 4)?;
        let x = a.affine(
            "vit.perceive.proj.2",
            &a.gelu(&x)?,
            &[3072, 4608, 1, 1],
            n / 4,
        )?;
        let newline = a.vector("vit.perceive.image_newline", D)?;
        let mut rows = Vec::with_capacity((w / 2 + 1) * (h / 2) * D);
        for line in d.host(&x)?.chunks_exact(w / 2 * D) {
            rows.extend_from_slice(line);
            rows.extend_from_slice(&newline)
        }
        Ok(rows)
    }
}
