//! A small random model in a folder, against the equations in `f64`.
use super::*;
use crate::{
    cpu::{compute::Cpu, kv},
    engine::{
        Model,
        compute::Raw,
        text::{Options, Text},
    },
    engine::testing::{Random, dot, norm, sig},
    folder,
    tokenizer::{Message, Part, Talk, Tokenizer},
};
use std::{collections::HashMap, rc::Rc, sync::atomic::{AtomicU32, Ordering}};

const W: usize = 64;
const FFN: usize = 96;
const VOCAB: usize = 280;
const HEADS: usize = 4;
const KV: usize = 2;
const HEAD: usize = 32;
const TAPS: usize = 4;
const WINDOW: usize = 5;
const KINDS: [&str; 5] = ["conv", "full_attention", "conv", "sliding_attention", "conv"];
const ADDED: [&str; 11] = [
    "<|startoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tools>", "</tools>", "<tool_call>", "</tool_call>",
    "<tool_response>", "</tool_response>",
];

struct Folder {
    dir: std::path::PathBuf,
    tensors: HashMap<String, Vec<f64>>,
}
impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}
fn folder() -> Folder {
    static COUNT: AtomicU32 = AtomicU32::new(0);
    let dir = std::env::temp_dir().join(format!("passivator-lfm3-{}-{}", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed)));
    let (mut random, mut tensors, mut raws) = (Random(7), HashMap::new(), vec![]);
    let mut add = |name: String, dims: &[usize], scale: f32, base: f32| {
        // Halves of what a float holds, so that all formats have the same numbers.
        let half = |v: f32| f32::from_bits(v.to_bits() & 0xffff_0000);
        let mut one = || half(base + scale * random.unit());
        let x: Vec<f32> = (0..dims.iter().product()).map(|_| one()).collect();
        let data = x.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        tensors.insert(name.clone(), x.into_iter().map(f64::from).collect());
        raws.push((name, Raw { kind: 30, dims: dims.iter().rev().map(|&d| d as u64).collect(), data }));
    };
    add("model.embed_tokens.weight".into(), &[VOCAB, W], 1.0, 0.0);
    add("model.embedding_norm.weight".into(), &[W], 0.3, 1.0);
    for (i, kind) in KINDS.iter().enumerate() {
        let mut add = |name: &str, dims: &[usize], scale, base| add(format!("model.layers.{i}.{name}.weight"), dims, scale, base);
        ["operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"].iter().for_each(|n| add(n, &[W], 0.3, 1.0));
        [("w1", [FFN, W]), ("w3", [FFN, W]), ("w2", [W, FFN])].iter().for_each(|(n, d)| add(&format!("feed_forward.{n}"), d, 0.4, 0.0));
        if *kind == "conv" {
            add("conv.in_proj", &[3 * W, W], 0.4, 0.0);
            add("conv.out_proj", &[W, W], 0.4, 0.0);
            add("conv.conv", &[W, 1, TAPS], 0.7, 0.0);
        } else {
            for (n, rows) in [("q_proj", HEADS * HEAD), ("k_proj", KV * HEAD), ("v_proj", KV * HEAD), ("gate_proj", HEADS)] {
                add(&format!("self_attn.{n}"), &[rows, W], 0.4, 0.0);
            }
            add("self_attn.o_proj", &[W, HEADS * HEAD], 0.4, 0.0);
            ["q_norm", "k_norm"].iter().for_each(|n| add(&format!("self_attn.{n}"), &[HEAD], 0.3, 1.0));
        }
    }
    let config = format!(
        r#"{{"model_type":"lfm3","hidden_size":{W},"intermediate_size":{FFN},"vocab_size":{VOCAB},"max_position_embeddings":4096,"norm_eps":1e-5,
        "eos_token_id":262,"conv_L_cache":{TAPS},"conv_bias":false,"use_sandwich_norm":true,"tie_word_embeddings":true,"head_dim":{HEAD},
        "num_attention_heads":{HEADS},"num_key_value_heads":{KV},"num_hidden_layers":{},"sliding_window":{WINDOW},"layer_types":{KINDS:?},
        "rope_parameters":{{"full_attention":{{"rope_type":"default","rope_theta":1000000.0,"partial_rotary_factor":0.5}},
        "sliding_attention":{{"rope_type":"default","rope_theta":10000}}}}}}"#,
        KINDS.len()
    );
    let (a, b) = raws.split_at(raws.len() / 2);
    folder::write(&dir, &config, &ADDED, &[a, b]);
    Folder { dir, tensors }
}

impl Folder {
    fn mul(&self, name: &str, x: &[f64]) -> Vec<f64> {
        self.tensors[&format!("{name}.weight")].chunks_exact(x.len()).map(|w| dot(w, x)).collect()
    }
    fn normed(&self, name: &str, x: &[f64]) -> Vec<f64> {
        let gain = &self.tensors[&format!("{name}.weight")];
        x.chunks_exact(gain.len()).flat_map(|x| norm(x, gain, 1e-5)).collect()
    }
    fn convolution(&self, b: &str, xs: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let parts: Vec<_> = xs.iter().map(|x| self.mul(&format!("{b}.conv.in_proj"), x)).collect();
        let taps = &self.tensors[&format!("{b}.conv.conv.weight")];
        let input = |t: usize, c: usize| parts[t][c] * parts[t][2 * W + c];
        let one = |t: usize, c: usize| (0..TAPS.min(t + 1)).map(|back| taps[c * TAPS + TAPS - 1 - back] * input(t - back, c)).sum::<f64>();
        let out = |t: usize| (0..W).map(|c| parts[t][W + c] * one(t, c)).collect::<Vec<_>>();
        (0..xs.len()).map(|t| self.mul(&format!("{b}.conv.out_proj"), &out(t))).collect()
    }
    fn attention(&self, b: &str, xs: &[Vec<f64>], sliding: bool) -> Vec<Vec<f64>> {
        let of = |n: &str| xs.iter().map(|x| self.mul(&format!("{b}.self_attn.{n}_proj"), x)).collect::<Vec<_>>();
        let (base, turning) = if sliding { (1e4f64, HEAD / 2) } else { (1e6, HEAD / 4) };
        let turned = |n: &str| {
            let mut all = of(n);
            for (t, x) in all.iter_mut().enumerate() {
                *x = self.normed(&format!("{b}.self_attn.{n}_norm"), x);
                for head in x.chunks_exact_mut(HEAD) {
                    for i in 0..turning {
                        let (sin, cos) = (t as f64 * base.powf(-2.0 * i as f64 / HEAD as f64)).sin_cos();
                        (head[i], head[i + HEAD / 2]) = (head[i] * cos - head[i + HEAD / 2] * sin, head[i] * sin + head[i + HEAD / 2] * cos);
                    }
                }
            }
            all
        };
        let (q, k, v, gate) = (turned("q"), turned("k"), of("v"), of("gate"));
        let one = |t: usize| {
            let from = if sliding { (t + 1).saturating_sub(WINDOW) } else { 0 };
            let mut out = vec![];
            for h in 0..HEADS {
                let own = h / (HEADS / KV) * HEAD..(h / (HEADS / KV) + 1) * HEAD;
                let p: Vec<f64> = (from..=t).map(|s| (dot(&q[t][h * HEAD..][..HEAD], &k[s][own.clone()]) / (HEAD as f64).sqrt()).exp()).collect();
                let sum: f64 = p.iter().sum();
                let g = sig(gate[t][h]);
                out.extend(own.map(|c| g * (from..=t).map(|s| p[s - from] / sum * v[s][c]).sum::<f64>()));
            }
            self.mul(&format!("{b}.self_attn.o_proj"), &out)
        };
        (0..xs.len()).map(one).collect()
    }
    /// The scores after each token.
    fn scores(&self, ids: &[u32]) -> Vec<Vec<f64>> {
        let mut xs: Vec<Vec<f64>> = ids.iter().map(|&id| self.tensors["model.embed_tokens.weight"][id as usize * W..][..W].to_vec()).collect();
        let plus = |xs: &mut [Vec<f64>], ys: &[Vec<f64>], name: String| {
            xs.iter_mut().zip(ys).for_each(|(x, y)| x.iter_mut().zip(self.normed(&name, y)).for_each(|(x, y)| *x += y));
        };
        for (i, kind) in KINDS.iter().enumerate() {
            let b = format!("model.layers.{i}");
            let input: Vec<_> = xs.iter().map(|x| self.normed(&format!("{b}.operator_norm"), x)).collect();
            let y = if *kind == "conv" { self.convolution(&b, &input) } else { self.attention(&b, &input, *kind != "full_attention") };
            plus(&mut xs, &y, format!("{b}.post_operator_norm"));
            let unit = |x: &Vec<f64>| {
                let x = self.normed(&format!("{b}.ffn_norm"), x);
                let (gate, up) = (self.mul(&format!("{b}.feed_forward.w1"), &x), self.mul(&format!("{b}.feed_forward.w3"), &x));
                self.mul(&format!("{b}.feed_forward.w2"), &gate.iter().zip(up).map(|(g, u)| g * sig(*g) * u).collect::<Vec<_>>())
            };
            let y: Vec<_> = xs.iter().map(unit).collect();
            plus(&mut xs, &y, format!("{b}.post_ffn_norm"));
        }
        xs.iter().map(|x| self.mul("model.embed_tokens", &self.normed("model.embedding_norm", x))).collect()
    }
}

fn ids(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * i * 31 + i * 7 + seed * 13) % VOCAB as u32).collect()
}
fn open<C: Compute>(f: &Folder, c: C, formats: &str) -> Rc<Lfm3<C>> {
    Rc::new(Lfm3::open(&f.dir, c, kv::pair(formats).unwrap()).unwrap())
}
fn close(got: &[f32], want: &[f64], limit: f64, what: &str) {
    let size = (dot(want, want) / want.len() as f64).sqrt();
    let off = got.iter().zip(want).map(|(a, b)| (f64::from(*a) - b).powi(2)).sum::<f64>() / want.len() as f64;
    assert!(got.len() == want.len() && off.sqrt() < limit * size, "{what}: off by {} of {size}", off.sqrt());
}
/// Reads parts of a text one after the other.
fn read<C: Compute>(m: &Lfm3<C>, s: &mut Sequence<C>, ids: &[u32], parts: &[usize]) -> Vec<Vec<f32>> {
    let (mut at, mut out) = (0, vec![]);
    for &n in parts {
        let hidden = m.read(&mut [(&mut *s, &ids[at..at + n])]).unwrap();
        out.extend(m.each_logits(&hidden, n).unwrap());
        at += n;
    }
    out
}

fn any_parts_match_the_equations<C: Compute>(c: C, limit: f64) {
    let f = folder();
    let m = open(&f, c, "f32");
    let ids = ids(150, 1);
    let want = f.scores(&ids);
    // Whole, in parts of all the sizes that have kernels of their own, and token by token.
    for parts in [&[150][..], &[3, 1, 20, 2, 9, 100, 15], &[1; 24], &[90, 1, 1, 7, 1, 50]] {
        let mut s = m.sequence(8).unwrap();
        s.grows_to(200);
        let mut got = vec![];
        for (i, &n) in parts.iter().enumerate() {
            let at: usize = parts[..i].iter().sum();
            s.reserve(m.compute(), (at + n) as u32).unwrap();
            got.extend(read(&m, &mut s, &ids[at..], &[n]));
        }
        for (t, got) in got.iter().enumerate() {
            close(got, &want[t], limit, &format!("{parts:?}, token {t}"));
        }
    }
}
fn going_back_leaves_no_trace<C: Compute>(c: C, limit: f64) {
    let f = folder();
    let m = open(&f, c, "f32");
    let (ids, wrong) = (ids(60, 2), ids(9, 5));
    let want = f.scores(&ids);
    let mut s = m.sequence(100).unwrap();
    read(&m, &mut s, &ids, &[30]);
    let mark = s.mark(m.compute()).unwrap();
    s.tentative = true;
    read(&m, &mut s, &[&ids[30..32], &wrong[..]].concat(), &[11]);
    s.undo(m.compute(), 32).unwrap();
    close(&read(&m, &mut s, &ids[32..], &[1, 20])[20], &want[52], limit, "after a wrong draft");
    s.restore(m.compute(), &mark).unwrap();
    close(&read(&m, &mut s, &ids[30..], &[1, 29])[29], &want[59], limit, "after a mark");
}
fn texts_in_one_pass_do_not_mix<C: Compute>(c: C, limit: f64) {
    let f = folder();
    let m = open(&f, c, "f32");
    let texts = [ids(40, 1), ids(33, 2), ids(4, 3)];
    let want: Vec<_> = texts.iter().map(|t| f.scores(t)).collect();
    let mut all: Vec<_> = (0..3).map(|_| m.sequence(64).unwrap()).collect();
    // The last tokens of each: one at a time, then two and one.
    let begun = texts.each_ref().map(|t| t.len() - 3);
    for (s, (t, n)) in all.iter_mut().zip(texts.iter().zip(begun)) {
        read(&m, s, t, &[n]);
    }
    let mut at = begun;
    for sizes in [[1, 1, 1], [2, 1, 1]] {
        let mut on: Vec<_> = all.iter_mut().zip(&texts).zip(at.iter().zip(sizes)).map(|((s, t), (&at, n))| (s, &t[at..at + n])).collect();
        let hidden = m.read(&mut on).unwrap();
        let got = m.each_logits(&hidden, sizes.iter().sum()).unwrap();
        let mut rows = got.iter();
        for (i, n) in sizes.into_iter().enumerate() {
            for t in at[i]..at[i] + n {
                close(rows.next().unwrap(), &want[i][t], limit, &format!("text {i}, token {t}"));
            }
            at[i] += n;
        }
    }
}
fn smaller_caches_come_close<C: Compute>(c: C, _: f64) {
    let f = folder();
    let m = open(&f, c, "q8,turbo4");
    let ids = ids(50, 4);
    let got = read(&m, &mut m.sequence(50).unwrap(), &ids, &[30, 1, 19]);
    close(&got[49], &f.scores(&ids)[49], 0.2, "small caches");
}
/// A text that leaves the memory of the model and comes back says the same as one that stayed.
fn a_saved_text_goes_on<C: Compute>(c: C, limit: f64) {
    let f = folder();
    let m = open(&f, c, "f16");
    let options = Options { context: 300, chunk: 32, drafts: 0, copies: 4 };
    let ids = ids(90, 6);
    let mut texts = Text::group(m, options, 2, usize::MAX).unwrap();
    let [one, two] = &mut texts[..] else { panic!() };
    one.read(&ids[..50]).unwrap();
    // The mark is at 49.
    let want = one.read(&ids[50..70]).unwrap();
    let want = [want, one.step(ids[70]).unwrap()];
    let saved = crate::engine::shelf::tests::filed(one.save().unwrap().unwrap());
    let other = [&ids[..60], &[1, 2, 3]].concat();
    assert_eq!((saved.shared(&ids, &[]), saved.shared(&other, &[]), saved.shared(&[5; 9], &[])), (71, 49, 0));
    two.load(&saved, 71).unwrap();
    let ahead = [one.step(ids[71]).unwrap(), one.read(&ids[72..]).unwrap()];
    close(&two.step(ids[71]).unwrap(), &ahead[0].iter().map(|&x| x.into()).collect::<Vec<_>>(), limit, "after all of it");
    close(&two.read(&ids[72..]).unwrap(), &ahead[1].iter().map(|&x| x.into()).collect::<Vec<_>>(), limit, "later");
    two.reset();
    two.load(&saved, 49).unwrap();
    close(&two.read(&ids[49..70]).unwrap(), &want[0].iter().map(|&x| x.into()).collect::<Vec<_>>(), limit, "after a mark");
    // The place is a mark again.
    assert_eq!(two.reusable(&other), 49);
    assert!(two.load(&saved, 71).is_err(), "not empty");
    assert!(two.toks().is_empty());
}
fn others_can_drive_it<C: Compute>(c: C, _: f64) {
    let f = folder();
    let m = open(&f, c, "f16");
    let text = || Text::new(m.clone(), Options { context: 300, chunk: 32, drafts: 0, copies: 4 }).unwrap();
    crate::engine::testing::drive(text(), text(), &ids(60, 6));
}
fn texts_have_embeddings<C: Compute>(c: C, limit: f64) {
    let f = folder();
    let text = Text::new(open(&f, c, "f16"), Options { context: 300, chunk: 32, drafts: 0, copies: 0 }).unwrap();
    crate::engine::testing::embeds(text, &ids(75, 6), 10.0 * limit as f32, |m, x| {
        let o = &m.compute;
        o.host(&o.mul(&m.head, &o.row(x).unwrap()).unwrap()).unwrap()
    });
}
fn a_small_model_helps<C: Compute + 'static>(c: C, _: f64) {
    let f = folder();
    let m = open(&f, c, "f16");
    let options = Options { context: 300, chunk: 32, drafts: 0, copies: 0 };
    crate::engine::helper::tests::helps(&|| Text::new(m.clone(), options).unwrap(), &ids(60, 6), 30);
}
fn texts_share_memory<C: Compute>(c: C, limit: f64) {
    let f = folder();
    let m = open(&f, c, "f32");
    let options = Options { context: 300, chunk: 32, drafts: 0, copies: 4 };
    let ids = ids(70, 6);
    let want = f.scores(&ids);
    let mut texts = Text::group(m, options, 2, 0).unwrap();
    use crate::engine::session::Session;
    let sample = self::ids(270, 7);
    assert!(texts[0].room(sample.len()).unwrap());
    assert!(texts[0].calibrate(&sample).unwrap() >= 1);
    for t in &mut texts {
        close(&t.read(&ids).unwrap(), &want[69], limit, "a text of a group");
    }
}

/// A model for whose passes of more than `most` tokens the memory ends after they have moved all states.
struct Tight<C: Compute> {
    model: Rc<Lfm3<C>>,
    most: usize,
    failed: std::cell::Cell<usize>,
    /// Whether experts have all the memory, until they are asked for `room`.
    full: std::cell::Cell<bool>,
}
impl<C: Compute> Decoder<C> for Tight<C> {
    fn compute(&self) -> &C { self.model.compute() }
    fn vocab(&self) -> usize { self.model.vocab() }
    fn is_stop(&self, id: u32) -> bool { self.model.is_stop(id) }
    fn sequence_bytes(&self, capacity: u32) -> usize { self.model.sequence_bytes(capacity) }
    fn sequence(&self, capacity: u32) -> std::io::Result<Sequence<C>> {
        if self.full.get() { Err(std::io::ErrorKind::OutOfMemory.into()) } else { self.model.sequence(capacity) }
    }
    fn room(&self, _: usize) -> std::io::Result<()> {
        self.full.set(false);
        Ok(())
    }
    fn embed(&self, ids: &[u32]) -> std::io::Result<Vec<f32>> { self.model.embed(ids) }
    fn scores(&self, x: &C::Row, row: usize, n: usize) -> std::io::Result<C::Row> { self.model.scores(x, row, n) }
    fn pass(&self, on: &mut Batch<C>, spans: &[Span], x: &[f32], experts: Option<&mut Experts>) -> std::io::Result<C::Row> {
        let out = self.model.pass(on, spans, x, experts)?;
        if spans.iter().map(|s| s.rows as usize).sum::<usize>() <= self.most {
            return Ok(out);
        }
        self.failed.set(self.failed.get() + 1);
        Err(std::io::ErrorKind::OutOfMemory.into())
    }
}
fn experts_give_way_to_the_first_text<C: Compute>(o: C, _: f64) {
    let f = folder();
    let full = Tight { model: open(&f, o, "f16"), most: usize::MAX, failed: Default::default(), full: true.into() };
    let options = Options { context: 300, chunk: 32, drafts: 0, copies: 0 };
    assert_eq!(Text::group(Rc::new(full), options, 2, usize::MAX).unwrap().len(), 2);
}
fn too_little_memory_splits_a_pass<C: Compute>(o: C, limit: f64) {
    let f = folder();
    let tight = Tight { model: open(&f, o, "f16"), most: 40, failed: Default::default(), full: Default::default() };
    let ids = |n: u32, by: u32| (0..n).map(|i| (i * by + 3) % 32).collect::<Vec<_>>();
    let (start, long, other) = (ids(5, 3), ids(101, 7), ids(35, 5));
    fn run<C: Compute>(m: &impl Decoder<C>, [start, long, other]: [&[u32]; 3]) -> Vec<f32> {
        let (mut a, mut b) = (m.sequence(160).unwrap(), m.sequence(160).unwrap());
        m.read(&mut [(&mut a, start)]).unwrap();
        let one = m.read(&mut [(&mut a, long)]).unwrap();
        let two = m.read(&mut [(&mut a, other), (&mut b, other)]).unwrap();
        let after = m.read(&mut [(&mut a, &start[..1]), (&mut b, &start[..1])]).unwrap();
        assert_eq!((a.tokens(), b.tokens()), (142, 36));
        [one, two, after].map(|x| m.compute().host(&x).unwrap()).concat()
    }
    let on = [&start[..], &long, &other];
    let (want, got) = (run(&*tight.model, on), run(&tight, on));
    assert_eq!(tight.failed.get(), 4);
    assert_eq!(want.len(), got.len());
    for (a, b) in want.iter().zip(&got) {
        assert!(f64::from((a - b).abs()) < 10. * limit, "{a} and {b}");
    }
    // It ends when a few tokens do not fit either.
    let tight = Tight { most: 0, ..tight };
    let mut s = tight.sequence(160).unwrap();
    assert_eq!(tight.read(&mut [(&mut s, &long)]).err().unwrap().kind(), std::io::ErrorKind::OutOfMemory);
}

/// A model on the GPUs of a list, with small matrices split too.
#[cfg(backend = "vulkan")]
fn pair<C: crate::engine::gpu::Gpu>(gpus: &str, small: impl Fn(C::Team) -> C::Team) -> C {
    let specs: Vec<_> = gpus.split(',').map(|s| s.parse().unwrap()).collect();
    C::on(small(C::open_specs(&specs, &Default::default()).unwrap()), 0)
}

macro_rules! check { ($($name:ident)*) => { mod cpu { $(#[test] fn $name() { super::$name(super::Cpu, 1e-4) })* } #[cfg(backend = "cuda")] mod gpu {
    fn cuda() -> crate::gpu::compute::Cuda { crate::gpu::compute::Cuda::new(&crate::gpu::Engine::new(0).unwrap(), 0) }
    $(#[test] #[ignore = "requires NVIDIA GPU"] fn $name() { super::$name(cuda(), 1e-2) })*
    /// One GPU as two, with rows of the matrices on both.
    mod split {
        use crate::gpu::{Team, compute::Cuda};
        fn two() -> Cuda { Cuda::on(Team::open(&[0, 0], &[]).unwrap().least(1), 0) }
        #[test] #[ignore = "requires NVIDIA GPU"] fn both_have_weights() {
            let used = super::super::open(&super::super::folder(), two(), "f16").compute.team().used();
            assert!(used.len() == 2 && used[1] > 0, "{used:?}");
        }
        $(#[test] #[ignore = "requires NVIDIA GPU"] fn $name() { super::super::$name(two(), 1e-2) })*
    }
} #[cfg(backend = "vulkan")] mod vulkan {
    fn card() -> crate::gpu::vulkan::compute::Vulkan { crate::gpu::vulkan::compute::Vulkan::new(&crate::gpu::vulkan::Engine::new(0).unwrap(), 0) }
    $(#[test] #[ignore = "requires Vulkan"] fn $name() { super::$name(card(), 1e-2) })*
    /// One GPU as two, both with Vulkan.
    mod split {
        fn two() -> crate::gpu::vulkan::compute::Vulkan { super::super::pair("vulkan:0,vulkan:0", |t: crate::gpu::vulkan::Team| t.least(1)) }
        $(#[test] #[ignore = "requires Vulkan"] fn $name() { super::super::$name(two(), 1e-2) })*
    }
}
/// One GPU as two, where each backend has a part of the matrices.
#[cfg(all(backend = "cuda", backend = "vulkan"))] mod mixed {
    mod vulkan_beside_cuda {
        fn two() -> crate::gpu::compute::Cuda { super::super::pair("cuda:0,vulkan:0", |t: crate::gpu::cuda::Team| t.least(1)) }
        $(#[test] #[ignore = "requires NVIDIA GPU and Vulkan"] fn $name() { super::super::$name(two(), 1e-2) })*
    }
    mod cuda_beside_vulkan {
        fn two() -> crate::gpu::vulkan::compute::Vulkan { super::super::pair("vulkan:0,cuda:0", |t: crate::gpu::vulkan::Team| t.least(1)) }
        $(#[test] #[ignore = "requires NVIDIA GPU and Vulkan"] fn $name() { super::super::$name(two(), 1e-2) })*
    }
} }; }
check! {
    any_parts_match_the_equations
    going_back_leaves_no_trace
    texts_in_one_pass_do_not_mix
    smaller_caches_come_close
    texts_share_memory
    a_saved_text_goes_on
    others_can_drive_it
    texts_have_embeddings
    a_small_model_helps
    too_little_memory_splits_a_pass
}

#[test]
fn chats_begin_with_thoughts() {
    let f = folder();
    let m = open(&f, Cpu, "f16");
    let t = Tokenizer::new(&Shards::open(&f.dir).unwrap().metadata).unwrap();
    let thought = |s: &str| [Part::Tags("<think>".into()), Part::Text(s.into()), Part::Tags("</think>".into())];
    let said = |parts: Vec<Part>| Message { role: "assistant".into(), parts };
    let call = || [&thought("why")[..], &[Part::Text("ok".into())]].concat();
    let messages = [
        Message::new("system", "Be brief."), Message::new("user", "Hi"), said(call()), Message::new("user", "More"), said(call()),
        Message::new("tool", "1"), Message::new("tool", "2"),
    ];
    let ids = t.chat(Talk { messages: &messages, tools: &[Part::Text("T".into())], effort: None, begun: &[] }, &m.chat()).unwrap();
    let text: Vec<u8> = ids.iter().flat_map(|&id| t.piece(id).unwrap().to_vec()).collect();
    let want = "<|startoftext|><|im_start|>system\nBe brief.\n\nT<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>ok<|im_end|>\n\
        <|im_start|>user\nMore<|im_end|>\n<|im_start|>assistant\n<think>why</think>ok<|im_end|>\n<|im_start|>tool\n<tool_response>\n1\n</tool_response><|im_end|>\n\
        <|im_start|>tool\n<tool_response>\n2\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>";
    assert_eq!(String::from_utf8(text).unwrap(), want);
}
