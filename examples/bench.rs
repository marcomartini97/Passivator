//! Speed of a NemoChonk model: `bench <model> <new tokens> <drafts> <chunk> <warm> <file of token ids>...`. Prints the
//! replies' token IDs. `drafts` is the most tokens to guess at once, `chunk` the tokens of a prompt in one pass, and `warm` the
//! seconds to wait after loading, so that RAM fills first. `passivator bench --profile parts` shows where the time goes.
#[cfg(backend = "cuda")]
use passivator::{
    engine::{
        Model,
        compute::highest as best,
        ngram::step_best,
        text::{Options, Text},
    },
    gpu::{Engine, compute::Cuda},
    models::nemochonk::Nemo,
};
#[cfg(backend = "cuda")]
use std::{io, rc::Rc, time::Instant};

#[cfg(backend = "cuda")]
fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [path, limit, drafts, chunk, warm, prompts @ ..] = args.as_slice() else {
        return Err(io::Error::other("usage: bench <model> <new tokens> <drafts> <chunk> <warm> <file of token ids>..."));
    };
    let number = |s: &String| s.parse::<usize>().map_err(io::Error::other);
    let (limit, drafts, chunk, warm) = (number(limit)?, number(drafts)?, number(chunk)?, number(warm)?);
    let start = Instant::now();
    let ram = passivator::cpu::memory::available_ram().unwrap_or(0);
    let engine = Engine::new(0)?;
    let model = Rc::new(Nemo::open(path, Cuda::new(&engine, usize::MAX), (ram - ram / 8) as usize, drafts > 0, passivator::cpu::kv::pair("f16")?)?);
    eprintln!("open {:.1} s, experts and bytes in VRAM {:?}", start.elapsed().as_secs_f64(), model.compute.resident());
    std::thread::sleep(std::time::Duration::from_secs(warm as u64));
    for file in prompts {
        let parse = |s: &str| s.trim().parse::<u32>().map_err(io::Error::other);
        let ids = std::fs::read_to_string(file)?.split(',').map(parse).collect::<io::Result<Vec<_>>>()?;
        let options = Options { context: (ids.len() + limit + drafts + 1) as u32, chunk, drafts, copies: drafts };
        let mut text = Text::new(model.clone(), options)?;
        let start = Instant::now();
        let mut last = best(&text.read(&ids)?);
        let read = start.elapsed().as_secs_f64();
        let (mut out, mut times, mut over) = (vec![last], Vec::new(), last == model.config.stop);
        while out.len() < limit && !over {
            let start = Instant::now();
            let (new, end) = step_best(&mut text, last, |t| t == model.config.stop)?;
            let each = start.elapsed().as_secs_f64() / new.len().max(1) as f64;
            times.extend(std::iter::repeat_n(each, new.len()));
            over = end;
            out.extend(&new);
            last = out[out.len() - 1];
        }
        let speed = |t: &[f64]| t.len() as f64 / t.iter().sum::<f64>();
        eprintln!(
            "{file}: prompt {} at {:.0} tok/s; reply {} at {:.1} tok/s, second half {:.1}; VRAM {:?}",
            ids.len(), ids.len() as f64 / read, times.len(), speed(&times), speed(&times[times.len() / 2..]), model.compute.resident()
        );
        println!("{}", out.iter().map(u32::to_string).collect::<Vec<_>>().join(","));
    }
    Ok(())
}
#[cfg(not(backend = "cuda"))]
fn main() {
    eprintln!("this example needs the cuda backend");
}
