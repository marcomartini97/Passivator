//! `Compute` on Vulkan. Rows, weights, caches and recurrent state stay on the device.
use super::{
    Engine, Filters, LatentCache, Layer, Linear, Processor, Sampling, Team, Vector, Weight,
    attention::{Cache, Read},
    driver::Buffer,
    experts::Resident,
    kernels::{Shader, Side},
    readable,
    recurrent::{DeltaLayer, History, Memory, Taps},
    shader::{Epilogue, Kernel, Plan},
    spirv::{LANES, PARAMS},
};
use crate::{
    basalt::MXFP8,
    engine::{
        gpu::Gpu,
        compute::{Activation, Attention, AttentionShape, Compute, DeltaWeights, Raw, Rope, State, bad},
        latent::{LatentShape, Latents, Mixing},
        rows::{Places, Span},
        shelf::Kept,
    },
    experts::{routed::Experts, stores::ExpertStore},
    quant::{exl3::{Exl3Slice, HAD, k2_from_type_id}, half},
};
use std::{io::{self, Result}, rc::Rc};

pub struct Vulkan {
    team: Team,
    e: Engine,
    pub(super) resident: Resident,
    /// Cosines and sines of the last few sets of positions, which the layers of a pass share.
    angles: crate::gpu::state::AngleCache<super::Device>,
}
/// `[stream][row][value]`
pub struct Streams {
    x: Vector,
    n: usize,
}

pub(super) fn small(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| bad("too many values for a kernel"))
}

impl Engine {
    /// Runs a kernel on so many workgroups. Accesses outside of a buffer, which only a mistake here could cause, stay without
    /// effect on others, as the device checks them.
    pub(super) fn run(&self, shader: Shader, out: &Buffer, inputs: [&Buffer; 3], groups: u32, params: &[u32]) -> Result<()> {
        let mut all = [0; PARAMS];
        all[1..=params.len()].copy_from_slice(params);
        let [a, b, c] = inputs;
        let (kernel, groups) = if let Shader::Product(kind, epilogue) = shader {
            all[4] = groups / all[2];
            super::shader::product_grid(kind, all[1], all[2], all[4], epilogue)?
        } else {
            (Kernel::More(shader), groups)
        };
        self.0.run(Plan { kernel, buffers: [out, a, b, c], groups, params: all })
    }
    /// A kernel that computes each of `n` values on its own, where `n` is its first parameter.
    pub(super) fn each(&self, shader: Shader, n: usize, inputs: [&Vector; 3], params: &[u32]) -> Result<Vector> {
        let out = self.output(n)?;
        self.each_into(shader, &out.0, n, inputs.map(|v| &*v.0), params)?;
        Ok(out)
    }
    pub(super) fn each_into(&self, shader: Shader, out: &Buffer, n: usize, inputs: [&Buffer; 3], params: &[u32]) -> Result<()> {
        let n = small(n)?;
        self.run(shader, out, inputs, n.div_ceil(LANES), &[&[n], params].concat())
    }
    /// `width` columns of rows of `per` values.
    pub(super) fn columns(&self, x: &Vector, per: usize, from: usize, width: usize) -> Result<Vector> {
        let n = x.elements() / per * width;
        self.each(Shader::Columns, n, [x; 3], &[width, per, from, width, 0].map(|v| v as u32))
    }
    pub(super) fn put_columns(&self, to: &Vector, per: usize, at: usize, x: &Vector, width: usize) -> Result<()> {
        self.each_into(Shader::Columns, &to.0, x.elements(), [&x.0; 3], &[width, width, 0, per, at].map(|v| v as u32))
    }
    /// Norms with the gains of `gain`, which repeat after as many rows as it has, or else times `by`. Only the first `width` of
    /// `per` values take part.
    pub(super) fn norm(&self, x: &Vector, gain: Option<&Vector>, by: f32, eps: f32, width: usize, per: usize) -> Result<Vector> {
        let gains = gain.map_or(1, |g| g.elements() / width);
        if gain.is_some_and(|g| g.elements() != gains * width || gains == 0) || width > per {
            return Err(bad("gains do not fit the norm"));
        }
        let (out, rows) = (self.output(x.elements())?, super::standard::rows(x.elements(), per)?);
        let params = [small(width)?, eps.to_bits(), small(gains)?, small(per)?, by.to_bits()];
        self.run(Shader::Norm { gain: gain.is_some() }, &out.0, [&x.0, &gain.unwrap_or(x).0, &x.0], rows, &params)?;
        Ok(out)
    }
    /// Turns some values of vectors of `width`. `angles` has a row for each of the rows that the vectors belong to.
    pub(super) fn turn(&self, x: &Vector, angles: &Vector, rows: usize, near: bool, width: usize, still: usize, dims: u32) -> Result<Vector> {
        let n = x.elements();
        if rows == 0 || width == 0 || !n.is_multiple_of(rows * width) || still + dims as usize > width || angles.elements() != rows * dims as usize {
            return Err(bad("vectors do not fit their positions"));
        }
        if !dims.is_multiple_of(2) {
            return Err(bad("rotary dimensions must form pairs"));
        }
        small(n)?;
        let out = self.output(n)?;
        let params = [small(width)?, small(n / rows / width)?, small(still)?, dims];
        self.run(Shader::Turn { near }, &out.0, [&x.0, &angles.0, &x.0], small(n / width)?, &params)?;
        Ok(out)
    }
    /// The basis of rows in a TurboQuant format, or back from it.
    pub(super) fn spread(&self, x: &Vector, width: usize, back: bool) -> Result<Vector> {
        let side = if back { Side::SignsAfter } else { Side::SignsBefore };
        self.each(Shader::Hadamard(side), x.elements(), [x; 3], &[small(width)?, (width as f32).sqrt().recip().to_bits()])
    }
    /// The product of rows of `cols` values with an EXL3 matrix that starts at a byte of `w`.
    pub(super) fn exl3(&self, w: &Buffer, at: usize, s: &Exl3Slice, cols: usize, height: usize, x: &Vector) -> Result<Vector> {
        let rows = super::standard::rows(x.elements(), cols)?;
        let word = |byte: usize| if (at + byte).is_multiple_of(4) { small((at + byte) / 4) } else { Err(bad("an EXL3 matrix between words")) };
        let scale = (HAD as f32).sqrt().recip().to_bits();
        let had = |side, x: &Vector, from, n| {
            let out = self.output(x.elements())?;
            self.each_into(Shader::Hadamard(side), &out.0, x.elements(), [&x.0, w, &x.0], &[HAD as u32, scale, word(from)?, small(n)?])?;
            Ok::<_, io::Error>(out)
        };
        let x = had(Side::Before, x, s.suh_off, cols)?;
        let y = self.output(rows as usize * height)?;
        let params = [small(cols)?, small(height)?, word(s.trellis_off)?];
        self.run(Shader::Exl3(u32::from(s.k2)), &y.0, [w, &x.0, &x.0], small(y.elements())?, &params)?;
        had(Side::After, &y, s.svh_off, height)
    }
    pub(super) fn matrix(&self, raw: Raw) -> Result<Weight> {
        let buffer = Rc::new(self.0.upload(&mut &raw.data[..], raw.data.len(), false)?);
        Ok(Weight { buffer, dims: raw.dims, kind: raw.kind })
    }
    /// `max(0, cap * tanh(x / cap))^2`
    pub(super) fn capped(&self, x: &Vector, cap: f32) -> Result<Vector> {
        self.each(Shader::Capped, x.elements(), [x; 3], &[cap.to_bits()])
    }
    pub(super) fn gated_sum(&self, gate: &Vector, up: &Vector, cap: f32) -> Result<Vector> {
        self.transform(gate, up, gate.elements(), super::standard::Map::SwiGlu { cap })
    }
}

impl Vulkan {
    /// `limit`: the most bytes of experts on the device.
    pub fn new(e: &Engine, limit: usize) -> Self {
        Self::with_team(Team::from(e.clone()), limit)
    }
    fn with_team(team: Team, limit: usize) -> Self {
        Self { e: team.engine(0).clone(), resident: Resident::new(limit, team.clone()), team, angles: Default::default() }
    }
    pub fn engine(&self) -> &Engine {
        &self.e
    }
    /// Experts on the device, and the slots for them.
    pub fn resident(&self) -> (usize, usize) {
        self.resident.beside.usage(&self.resident)
    }
    /// Bytes of the slots for experts.
    pub fn slots(&self) -> usize {
        self.resident().1
    }
    /// A row of angles for each position.
    pub(super) fn angles(&self, rope: Rope, positions: Vec<[u32; 3]>) -> Result<Vector> {
        self.angles.get(&self.e, rope, positions)
    }
    fn write_streams(&self, s: &mut Streams, weights: &Vector, update: &Vector, width: Option<usize>) -> Result<()> {
        // Each invocation writes one column of every stream.
        small(s.x.elements())?;
        let out = self.e.output(s.x.elements())?;
        let shader = if width.is_some() { Shader::Strengthen } else { Shader::Write };
        let params = [small(s.n)?, small(width.unwrap_or(0))?];
        self.e.each_into(shader, &out.0, update.elements(), [&s.x.0, &weights.0, &update.0], &params)?;
        s.x = out;
        Ok(())
    }
    /// `[a][b][width]` as `[b][a][width]`
    fn swap(&self, x: &Vector, a: usize, width: usize) -> Result<Vector> {
        let n = x.elements();
        if a == 0 || width == 0 || !n.is_multiple_of(a * width) {
            return Err(bad("rows do not fit the streams"));
        }
        self.e.each(Shader::Swap, n, [x; 3], &[small(a)?, small(n / a / width)?, small(width)?])
    }
}

impl Gpu for Vulkan {
    const NAME: &'static str = super::NAME;
    const TIMED: bool = true;
    type Team = Team;
    type Processor = Processor;

    fn open(gpus: &[i32], shares: &[f64]) -> Result<Team> {
        Team::open(gpus, shares)
    }
    fn open_specs(specs: &[crate::gpu::DeviceSpec], split: &crate::engine::gpu::Split) -> Result<Team> {
        Team::open_specs(crate::gpu::BackendKind::Vulkan, specs, split)
    }
    fn tune_matrices(team: &mut Team, dense: Option<u64>) -> Result<()> {
        team.tune_matrices(dense)
    }
    fn free(team: &Team) -> Result<Vec<u64>> {
        (0..team.count()).map(|i| team.free(i, false).map(|n| n as u64)).collect()
    }
    fn on(team: Team, limit: usize) -> Self {
        Self::with_team(team, limit)
    }
    fn device(&self) -> Option<String> {
        Some(self.e.device_name().into())
    }
    fn space(&self) -> Result<[u64; 2]> {
        Ok([self.e.total_bytes()?, self.e.available_bytes()?])
    }
    fn used(&self) -> Vec<[usize; 2]> {
        self.team.used_with(self.resident.slots(), &self.resident.beside)
    }
    fn resident(&self) -> (usize, usize) {
        self.resident()
    }
    fn cpu_frac(&self) -> Option<f64> {
        self.resident.beside.cpu_frac(&self.resident)
    }
    fn calibration(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if let Some(line) = self.team.calibration() {
            lines.push(line);
        }
        lines.extend(self.resident.beside.calibration());
        lines
    }
    fn finish(&self) -> Result<()> {
        self.team.finish()
    }
    fn timelines(&self, on: bool) -> Result<Vec<Vec<crate::profile::Spent>>> {
        self.team.timelines(on)
    }
    fn is_timed(&self) -> bool {
        self.e.0.timed.get()
    }
    fn processor(&self, vocab: usize, options: &Filters) -> Result<Option<Processor>> {
        self.e.processor(vocab, options)
    }
    fn sample(&self, on: &mut [(&mut Option<Processor>, Vector, Sampling)]) -> Result<Vec<u32>> {
        self.e.sample_filtered(on)
    }
}

/// `x`, or a copy if somebody else has it too.
pub(super) fn own(e: &Engine, x: &mut Vector) -> Result<()> {
    if Rc::get_mut(&mut x.0).is_none() {
        let new = e.output(x.elements())?;
        e.0.copy(&new.0, 0, &x.0)?;
        *x = new;
    }
    Ok(())
}

impl Compute for Vulkan {
    type Row = Vector;
    type Mat = Linear;
    type Gate = Vector;
    type Streams = Streams;
    type Delta = Rc<DeltaLayer>;
    type Memory = Memory;
    type Cache = Cache;
    type Latents = LatentCache;
    type Taps = Rc<Taps>;
    type History = History;

    fn component(&self, name: &'static str) -> &'static str {
        let previous = self.e.0.part.get();
        for i in 0..self.team.count() {
            self.team.engine(i).0.part.set(name);
        }
        previous
    }
    fn resident_bytes(&self, raw: &Raw) -> usize {
        if readable(raw.kind) { raw.data.len() } else { raw.data.len().saturating_mul(2) }
    }
    fn mat(&self, raw: Raw) -> Result<Linear> {
        let &[_, _] = &raw.dims[..] else { return Err(bad("expected a matrix")) };
        if k2_from_type_id(raw.kind).is_some() {
            return Linear::new(self.e.matrix(raw)?);
        }
        let brain = |x: Vec<f32>| x.into_iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let raw = if readable(raw.kind) {
            raw
        } else if raw.kind == MXFP8 {
            // Exact: BF16 has more bits for both the exponent and the fraction.
            Raw { kind: 30, data: brain(raw.floats()?), dims: raw.dims }
        } else {
            let raw = raw.native()?;
            if readable(raw.kind) {
                raw
            } else {
                // Types without a kernel here take more memory, as half floats.
                let x = raw.floats()?;
                if x.iter().any(|v| v.abs() >= 65504.) {
                    Raw::of_floats(&x, raw.dims)
                } else {
                    Raw { kind: 1, data: x.iter().flat_map(|&v| half::from_f32(v).to_le_bytes()).collect(), dims: raw.dims }
                }
            }
        };
        if raw.data.len() as u64 != super::bytes(raw.kind, &raw.dims)? {
            return Err(bad("matrix has the wrong size"));
        }
        self.team.matrix(raw)
    }
    fn head_mat(&self, raw: Raw, heads: usize) -> Result<Linear> {
        if raw.kind != 8 || raw.dims.len() != 2 || heads == 0 || !raw.dims[1].is_multiple_of(heads as u64) {
            return Err(bad("expected Q8_0 matrices of heads"));
        }
        if raw.data.len() as u64 != super::bytes(raw.kind, &raw.dims)? {
            return Err(bad("matrix has the wrong size"));
        }
        Linear::new(self.e.matrix(raw)?)
    }
    fn mul_heads(&self, m: &Linear, x: &Vector, heads: usize, apart: usize) -> Result<Vector> {
        let Some(w) = m.plain() else { return Err(bad("expected plain matrices of heads")) };
        let (cols, all) = (m.input_width(), m.output_width());
        if heads == 0 || !all.is_multiple_of(heads) || cols > apart || !x.elements().is_multiple_of(heads * apart) {
            return Err(bad("vectors do not fit their heads"));
        }
        let rows = x.elements() / (heads * apart);
        let height = all / heads;
        let out = self.e.output(rows * all)?;
        let params = [cols, height, heads, apart, rows].map(|v| v as u32);
        if cols.is_multiple_of(8) && height.is_multiple_of(4) {
            let tokens = if rows >= 4 { 8 } else { 1 };
            let groups = rows.div_ceil(tokens) * heads * (height / 4);
            self.e.run(Shader::Heads { kind: w.kind, tokens: tokens as u32 }, &out.0, [&w.buffer, &x.0, &x.0], small(groups)?, &params)?;
        } else {
            self.e.run(Shader::Heads { kind: w.kind, tokens: 0 }, &out.0, [&w.buffer, &x.0, &x.0], small(out.elements())?, &params)?;
        }
        Ok(out)
    }
    fn row(&self, x: &[f32]) -> Result<Vector> {
        self.e.upload(x)
    }
    fn packed_row(&self, raw: Raw) -> Result<Vector> {
        if !matches!(raw.dims[..], [_, 1]) || !readable(raw.kind) {
            return self.row(&raw.floats()?);
        }
        self.e.embedding(&self.e.matrix(raw)?, 0)
    }
    fn host(&self, x: &Vector) -> Result<Vec<f32>> {
        self.e.download(x)
    }
    fn best(&self, x: &Vector) -> Result<u32> {
        self.e.sample(x, Sampling::default())
    }
    fn best_rows(&self, x: &Vector, n: usize) -> Result<Vec<u32>> {
        if n == 0 {
            return Ok(vec![]);
        }
        let width = x.elements() / n;
        let parts: Vec<Vector> = (0..n).map(|i| self.e.part(x, i * width, width)).collect::<Result<_>>()?;
        let reqs: Vec<_> = parts.iter().map(|p| (p, Sampling::default())).collect();
        self.e.sample_each(&reqs)
    }
    fn size(&self, x: &Vector) -> usize {
        x.elements()
    }
    fn part(&self, x: &Vector, from: usize, n: usize) -> Result<Vector> {
        self.e.part(x, from, n)
    }
    fn join(&self, parts: &[Vector]) -> Result<Vector> {
        self.e.join(parts)
    }
    fn put(&self, to: &mut Vector, at: usize, x: &Vector) -> Result<()> {
        own(&self.e, to)?;
        self.e.0.copy(&to.0, 4 * at, &x.0)
    }
    fn mul(&self, m: &Linear, x: &Vector) -> Result<Vector> {
        m.forward(&self.e, x)
    }
    fn mul_each<const N: usize>(&self, ms: [&Linear; N], x: &Vector) -> Result<[Vector; N]> {
        let all = Linear::forward_each(&ms, &self.e, x)?;
        all.try_into().map_err(|_| bad("wrong number of products"))
    }
    fn mul_transposed_q8(&self, m: &Linear, x: &Vector) -> Result<Vector> {
        let (Some(w), (32, rows)) = (m.plain(), (m.input_width(), m.output_width())) else { return Err(bad("expected Q8_0 blocks")) };
        let n = x.elements();
        if n == 0 || !rows.is_multiple_of(n) {
            return Err(bad("invalid transposed projection"));
        }
        let out = self.e.output(rows / n * 32)?;
        self.e.run(Shader::Transposed(w.kind), &out.0, [&w.buffer, &x.0, &x.0], small(rows / n)?, &[small(n)?])?;
        Ok(out)
    }
    fn mul_capped(&self, m: &Linear, x: &Vector, cap: f32) -> Result<Vector> {
        if let Some(w) = m.plain() {
            let (cols, rows) = (m.input_width(), m.output_width());
            let batch = super::standard::rows(x.elements(), cols)?;
            let y = self.e.output(batch as usize * rows)?;
            let params = [small(cols)?, small(rows)?, 0, batch, cap.to_bits()];
            self.e.run(Shader::Product(w.kind, Epilogue::Capped), &y.0, [&w.buffer, &x.0, &x.0], small(y.elements())?, &params)?;
            return Ok(y);
        }
        m.forward_capped(&self.e, x, cap)
    }
    fn rms_norm(&self, x: &Vector, gain: &Vector, eps: f32) -> Result<Vector> {
        self.e.rms_norm(x, gain, eps)
    }
    fn layer_norm(&self, x: &Vector, gain: &Vector, bias: &Vector, eps: f32) -> Result<Vector> {
        self.e.layer_norm(x, gain, bias, eps)
    }
    fn add(&self, a: &Vector, b: &Vector) -> Result<Vector> {
        self.e.add(a, b)
    }
    fn times(&self, a: &Vector, b: &Vector) -> Result<Vector> {
        self.e.hadamard(a, b)
    }
    fn swiglu(&self, gate: &Vector, up: &Vector) -> Result<Vector> {
        self.e.swiglu(gate, up)
    }

    fn gate(&self, factors: &[f32]) -> Result<Vector> {
        self.e.upload(factors)
    }
    fn streams(&self, x: &Vector, n: usize) -> Result<Streams> {
        Ok(Streams { x: self.e.join(&vec![x.clone(); n])?, n })
    }
    fn read(&self, s: &Streams, g: &Vector) -> Result<Vector> {
        if g.elements() != s.n {
            return Err(bad("factors do not fit the streams"));
        }
        self.e.each(Shader::Read, s.x.elements() / s.n, [&s.x, g, g], &[small(s.n)?])
    }
    fn write(&self, s: &mut Streams, g: &Vector, update: &Vector) -> Result<()> {
        if g.elements() != 2 * s.n || s.x.elements() != s.n * update.elements() {
            return Err(bad("update does not fit the streams"));
        }
        self.write_streams(s, g, update, None)
    }
    fn norm_streams(&self, s: &Streams, gain: &Vector, eps: f32) -> Result<Vector> {
        let width = gain.elements() / s.n;
        self.e.norm(&self.stream_rows(s, width)?, Some(gain), 1., eps, width, width)
    }
    fn stream_rows(&self, s: &Streams, width: usize) -> Result<Vector> {
        self.swap(&s.x, s.n, width)
    }
    fn from_rows(&self, x: &Vector, n: usize, width: usize) -> Result<Streams> {
        if n == 0 || width == 0 || !x.elements().is_multiple_of(n * width) {
            return Err(bad("rows do not fit the streams"));
        }
        Ok(Streams { x: self.swap(x, x.elements() / n / width, width)?, n })
    }
    fn gated_mean(&self, x: &Vector, gates: &Vector, n: usize, width: usize) -> Result<Vector> {
        if gates.elements() != x.elements() || !x.elements().is_multiple_of(n * width) {
            return Err(bad("gates do not fit the streams"));
        }
        self.e.each(Shader::Mean, x.elements() / n, [x, gates, x], &[small(n)?, small(width)?])
    }
    fn write_each(&self, s: &mut Streams, strengths: &Vector, how: Activation, update: &Vector) -> Result<()> {
        self.write_plain(s, &self.activate(strengths, how)?, update)
    }
    fn mixed_read(&self, s: &mut Streams, m: &Mixing<Vector>) -> Result<(Vector, Option<Vector>)> {
        let (w, kinds) = (m.gain.elements(), m.scales.elements());
        if s.n != 4 || kinds == 0 || w == 0 || !s.x.elements().is_multiple_of(4 * w) || m.base.elements() != 4 * kinds || m.matrix.elements() != 16 * kinds * w {
            return Err(bad("streams do not fit their mixing"));
        }
        let all = self.stream_rows(s, w)?;
        let normed = self.e.norm(&all, None, 1., m.eps, 4 * w, 4 * w)?;
        let matrix = Weight { buffer: m.matrix.0.clone(), dims: vec![4 * w as u64, 4 * kinds as u64], kind: 0 };
        let y = self.e.product(&matrix, &normed)?;
        let params = [small(4 * kinds)?, m.magnitude.to_bits(), m.floor.to_bits()];
        let factors = self.e.each(Shader::Factors, y.elements(), [&y, &m.scales, &m.base], &params)?;
        let sum = self.e.each(Shader::Weigh, all.elements() / 4, [&all, &factors, &all], &[4, small(w)?, small(4 * kinds)?])?;
        let strengths = (kinds > 1).then(|| self.e.columns(&factors, 4 * kinds, 4, 4 * (kinds - 1))).transpose()?;
        Ok((self.e.rms_norm(&sum, &m.gain, m.eps)?, strengths))
    }
    fn write_plain(&self, s: &mut Streams, strengths: &Vector, update: &Vector) -> Result<()> {
        let rows = strengths.elements() / s.n;
        if rows == 0 || s.x.elements() != s.n * update.elements() || !update.elements().is_multiple_of(rows) {
            return Err(bad("update does not fit the streams"));
        }
        self.write_streams(s, strengths, update, Some(update.elements() / rows))
    }
    fn write_all(&self, s: &mut Streams, update: &Vector, width: usize) -> Result<()> {
        s.x = self.e.add(&s.x, &self.from_rows(update, s.n, width)?.x)?;
        Ok(())
    }
    fn sinkhorn_prepare(
        &self,
        s: &Streams,
        raw: &Vector,
        base: &Vector,
        scale: &Vector,
        gain: &Vector,
        iters: usize,
        eps: f32,
        sinkhorn_eps: f32,
    ) -> Result<(Vector, Vector)> {
        let w = gain.elements();
        if s.n != 4 || w == 0 || !s.x.elements().is_multiple_of(4 * w) || base.elements() != 24 || scale.elements() != 3 {
            return Err(bad("streams do not fit Sinkhorn mixing"));
        }
        let rows = s.x.elements() / (4 * w);
        if raw.elements() != rows * 24 {
            return Err(bad("Sinkhorn logits do not fit rows"));
        }
        let factors = self.e.output(rows * 24)?;
        self.e.run(
            Shader::SinkhornFactors,
            &factors.0,
            [&raw.0, &base.0, &scale.0],
            small(rows)?,
            &[small(iters)?, sinkhorn_eps.to_bits()],
        )?;
        let all = self.stream_rows(s, w)?;
        let sum = self.e.each(Shader::Weigh, rows * w, [&all, &factors, &all], &[4, small(w)?, 24])?;
        Ok((self.e.rms_norm(&sum, gain, eps)?, factors))
    }
    fn sinkhorn_apply(&self, s: &mut Streams, factors: &Vector, y: &Vector) -> Result<()> {
        if s.n != 4 || s.x.elements() != 4 * y.elements() || !factors.elements().is_multiple_of(24) {
            return Err(bad("update does not fit Sinkhorn streams"));
        }
        let rows = factors.elements() / 24;
        if rows == 0 || !y.elements().is_multiple_of(rows) {
            return Err(bad("update does not fit Sinkhorn rows"));
        }
        let w = y.elements() / rows;
        let out = self.e.output(s.x.elements())?;
        self.e.run(
            Shader::SinkhornApply,
            &out.0,
            [&s.x.0, &factors.0, &y.0],
            small(y.elements().div_ceil(super::spirv::LANES as usize))?,
            &[small(y.elements())?, small(w)?],
        )?;
        s.x = out;
        Ok(())
    }
    fn matched(&self, q: &Vector, k: &Vector, value: &Vector, n: usize, width: usize) -> Result<Vector> {
        if q.elements() != k.elements() || q.elements() != n * value.elements() {
            return Err(bad("queries, keys and values do not fit each other"));
        }
        let out = self.e.output(q.elements())?;
        let vectors = super::standard::rows(q.elements(), width)?;
        self.e.run(Shader::Matched, &out.0, [&q.0, &k.0, &value.0], vectors, &[small(width)?, small(n)?])?;
        Ok(out)
    }

    fn activate(&self, x: &Vector, a: Activation) -> Result<Vector> {
        self.e.activate(x, a)
    }
    fn gated(&self, x: &Vector, gate: &Vector, _: usize) -> Result<Vector> {
        self.e.gated(None, x, gate)
    }
    fn add_gated(&self, base: &Vector, x: &Vector, gate: &Vector, _: usize) -> Result<Vector> {
        self.e.gated(Some(base), x, gate)
    }
    fn rotate(&self, x: &Vector, width: usize, rope: Rope, at: &[[u32; 3]]) -> Result<Vector> {
        self.e.turn(x, &self.angles(rope, at.to_vec())?, at.len(), false, width, 0, rope.dims)
    }
    fn norm_turn(&self, x: &Vector, gain: Option<(&Vector, f32)>, width: usize, still: usize, rope: Rope, at: &[[u32; 3]]) -> Result<Vector> {
        let normed = gain.map(|(gain, eps)| self.e.norm(x, Some(gain), 1., eps, still, width)).transpose()?;
        let angles = self.angles(rope, at.to_vec())?;
        self.e.turn(normed.as_ref().unwrap_or(x), &angles, at.len(), true, width, still, rope.dims)
    }

    fn latents(&self, s: &LatentShape, capacity: u32) -> Result<LatentCache> {
        LatentCache::new(&self.e, s, capacity)
    }
    fn grow_latents(&self, c: &mut LatentCache, capacity: u32) -> Result<()> {
        c.grow(&self.e, capacity)
    }
    fn copy_latents(&self, c: &LatentCache) -> Result<Option<LatentCache>> {
        c.copy(&self.e)
    }
    fn copy_cache(&self, c: &Cache) -> Result<Option<Cache>> {
        c.copy(&self.e)
    }
    fn attend_latents(&self, s: &LatentShape, x: Latents<Vector>, at: &[[u32; 3]], on: &mut [(Span, Places, &mut LatentCache)]) -> Result<Vector> {
        let (e, per, head, turned) = (&self.e, s.width() as usize, s.head as usize, s.turned as usize);
        let vectors = at.len() * s.heads as usize;
        if x.q.elements() != vectors * s.latent as usize || x.near.elements() != vectors * head || x.sinks.elements() != s.heads as usize {
            return Err(bad("queries do not fit the latents"));
        }
        let near = e.columns(&x.near, head, head - turned, turned)?;
        let near = e.turn(&near, &self.angles(x.rope, at.to_vec())?, at.len(), true, turned, 0, x.rope.dims)?;
        let q = e.output(vectors * per)?;
        e.put_columns(&q, per, 0, &x.q, s.latent as usize)?;
        e.put_columns(&q, per, s.latent as usize, &near, turned)?;
        let out = e.output(vectors * s.latent as usize)?;
        let (ratio, rope) = (s.index.map_or(1, |i| i.ratio), x.index.as_ref().map(|i| i.pool.rope));
        for (span, places, c) in on.iter_mut() {
            let angles = |first: u32, n: u32| {
                let rope = rope.ok_or_else(|| bad("index keys without positions"))?;
                self.angles(rope, (first..first + n).map(|k| places.of(k * ratio)).collect())
            };
            c.attend(&self.e, *span, &x, &q, &angles, &out)?;
        }
        Ok(out)
    }

    fn taps(&self, w: &[f32], count: usize, apart: usize, silu: bool) -> Result<Rc<Taps>> {
        Taps::new(&self.e, w, count, apart, silu).map(Rc::new)
    }
    fn history(&self, w: &Rc<Taps>) -> Result<History> {
        w.history(&self.e)
    }
    fn convolve(&self, w: &Rc<Taps>, x: &Vector, on: &mut [(Span, &mut History)]) -> Result<Vector> {
        let rows: usize = on.iter().map(|(s, _)| s.rows as usize).sum();
        let (per, out) = (x.elements() / rows.max(1), self.e.output(x.elements())?);
        for (span, h) in on {
            let (at, n) = (span.at as usize * per, span.rows as usize * per);
            self.e.0.copy(&out.0, 4 * at, &h.convolve(&self.e, w, &self.e.part(x, at, n)?)?.0)?;
        }
        Ok(out)
    }

    fn delta(&self, w: DeltaWeights) -> Result<Rc<DeltaLayer>> {
        DeltaLayer::new(&self.e, w).map(Rc::new)
    }
    fn memory(&self, w: &Rc<DeltaLayer>) -> Result<Memory> {
        w.memory(&self.e)
    }
    fn delta_product(&self, w: &Rc<DeltaLayer>, x: [Vector; 5], n: u32, on: &mut [(Span, &mut Memory)]) -> Result<Vector> {
        w.product(&self.e, x, n as usize, on)
    }

    fn begin(&self, m: State<Self>, undoable: bool) -> Result<()> {
        match m {
            State::Delta(m) => m.begin(&self.e, undoable),
            State::Attention(c) => c.begin(&self.e),
            State::Latent(c) => c.begin(&self.e),
            State::History(h) => h.begin(&self.e, undoable),
        }
    }
    fn undo(&self, m: State<Self>, tokens: usize, keep: usize) -> Result<()> {
        match m {
            State::Delta(m) => m.undo(&self.e, keep),
            State::Attention(c) => c.truncate(&self.e, tokens),
            State::Latent(c) => c.truncate(small(tokens)?),
            State::History(h) => h.undo(&self.e, keep),
        }
    }
    fn copy_memory(&self, m: &Memory) -> Result<Memory> {
        m.copy(&self.e)
    }
    fn copy_history(&self, m: &History) -> Result<History> {
        // Its rows never change. A pass makes new ones.
        Ok(m.clone())
    }
    fn save(&self, m: State<Self>) -> Result<Kept> {
        match m {
            State::Delta(m) => m.save(&self.e),
            State::Attention(c) => c.save(&self.e),
            State::Latent(c) => c.save(&self.e),
            State::History(h) => h.save(&self.e),
        }
    }
    fn load(&self, m: State<Self>, p: &Kept, tokens: u32) -> Result<()> {
        match m {
            State::Delta(m) => m.load(&self.e, p),
            State::Attention(c) => c.load(&self.e, p, tokens),
            State::Latent(c) => c.load(&self.e, p, tokens),
            State::History(h) => h.load(&self.e, p),
        }
    }
    fn hold(&self, c: &mut Cache, on: bool) {
        c.hold(on);
    }

    fn cache(&self, s: &AttentionShape, capacity: u32) -> Result<Cache> {
        Cache::new(&self.e, s, capacity)
    }
    fn grow(&self, c: &mut Cache, capacity: u32) -> Result<()> {
        c.grow(&self.e, capacity)
    }
    fn attend(&self, s: &AttentionShape, x: Attention<Vector>, on: &mut [(Span, u32, Places, &mut Cache)]) -> Result<Vector> {
        let out = self.e.output(x.q.elements())?;
        let read = Read::new(&self.e, s, x)?;
        for (span, _, places, c) in on.iter_mut() {
            c.attend(self, s, &read, *span, places, &out)?;
        }
        read.finish(&self.e, s, out)
    }

    fn experts(&self, all: &mut Experts, layer: usize, bias: &[f32], scores: &Vector, latent: &Vector, during: &mut dyn FnMut() -> Result<()>) -> Result<Vector> {
        self.resident.route(&self.e, all, layer, bias, scores, latent, during)
    }
    fn room(&self, all: &Experts, bytes: usize) -> Result<()> {
        self.resident.room(all, bytes)
    }
    fn short(&self) -> bool {
        self.resident.beside.short(&self.resident)
    }
    fn most(&self) -> usize {
        self.resident.beside.most(&self.resident)
    }
    fn taken(&self) -> usize {
        self.e.stats().live_bytes
    }
    fn make_room(&self, all: &mut Experts, n: usize) -> Result<()> {
        self.resident.beside.make_room(&self.resident, all, n)
    }
    fn place_streamed(&self, all: &mut Experts, budget: usize) -> Result<usize> {
        self.resident.open_beside(all, budget)
    }
    fn place(&self, all: &mut Experts, n: usize) -> Result<()> {
        self.resident.place(all, n)
    }
}
