use passivator::gguf;
#[cfg(backend = "cuda")]
use passivator::gpu;
#[cfg(backend = "cuda")]
mod cli;
use std::{
    fs::File,
    io::{self, BufReader},
    process::ExitCode,
};
const HELP: &str = "passivator inspect <model.gguf>
passivator advanced                             tools for tests and development
With the cuda backend:
passivator serve <model> [bind-address] [model-name]
passivator text <model> <new-tokens> <prompt>
passivator generate <model> <new-tokens> <id,id,...> [temperature seed]";
const ADVANCED: &str = "passivator advanced plan <weights-MiB> <free-MiB> <reserve-MiB>
passivator advanced tokens <model> <text file>
With the cuda backend:
passivator advanced score <model> <text or id,id,...>    the five best next tokens after each token, with the options of run
passivator advanced stage <model.gguf> <reserve-MiB>
passivator advanced matvec <model.gguf> <tensor> <input-f32le> <output-f32le>
passivator advanced ffn <model.gguf> <gate> <up> <down> <input-f32le> <output-f32le>";
#[cfg(not(backend = "cuda"))]
const NO_CUDA: &str = "this program was built without the cuda backend. `cargo build --release` adds it where libcuda.so and the Oxide compiler are installed";
fn bytes(s: &str) -> io::Result<u64> {
    s.parse::<u64>()
        .ok()
        .and_then(|v| v.checked_mul(1 << 20))
        .ok_or_else(|| io::Error::other("invalid MiB value"))
}
#[cfg(backend = "cuda")]
fn open_model(path: &str, flags: &cli::Flags) -> io::Result<passivator::qwen3::Qwen3> {
    let engine = gpu::Engine::new(0)?;
    let free = engine.available_bytes()?;
    let budget = flags.mib("weights-mib", free.saturating_sub((512 << 20).min(free / 4)))? as u64;
    passivator::qwen3::Qwen3::open(&engine, path, budget)
}
fn run() -> io::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args.as_slice(), [a] if a == "--help" || a == "-h") {
        println!("{HELP}");
        #[cfg(backend = "cuda")]
        println!("\n{}", cli::HELP);
        return Ok(());
    }
    match args.as_slice() {
        [a, rest @ ..] if a == "advanced" => advanced(rest)?,
        [a, ..] if ["plan", "tokens", "score", "stage", "matvec", "ffn"].contains(&a.as_str()) => {
            return Err(io::Error::other(format!("this command is now: passivator advanced {a}")));
        }
        [a, path] if a == "inspect" => {
            let m = gguf::read(BufReader::new(File::open(path)?))?;
            println!(
                "Architecture {:?}, {} tensors",
                m.architecture,
                m.tensors.len()
            );
            for t in m.tensors {
                println!(
                    "{:?} {:?} type={} bytes={} offset={}",
                    t.name, t.dims, t.kind, t.bytes, t.offset
                );
            }
        }
        #[cfg(backend = "cuda")]
        [a, rest @ ..] if ["run", "bench"].contains(&a.as_str()) => {
            cli::run(a, rest)?
        }
        #[cfg(backend = "cuda")]
        [a, path, ..]
            if ["serve", "text", "generate"].contains(&a.as_str()) && (cli::shared(path)?) =>
        {
            cli::run(a, &args[1..])?
        }
        #[cfg(backend = "cuda")]
        [a, ..] if ["serve", "text", "generate"].contains(&a.as_str()) => qwen3(&args)?,
        #[cfg(not(backend = "cuda"))]
        [a, ..] if ["serve", "text", "generate", "run", "bench"].contains(&a.as_str()) => return Err(io::Error::other(NO_CUDA)),
        _ => return Err(io::Error::other(HELP)),
    }
    Ok(())
}
/// The commands for qwen3 and qwen3moe files.
#[cfg(backend = "cuda")]
fn qwen3(args: &[String]) -> io::Result<()> {
    let (plain, flags) = cli::Flags::split(args)?;
    flags.only(if args[0] == "serve" { &["weights-mib", "api-key-file"] } else { &["weights-mib"] })?;
    match plain.as_slice() {
        [a, path, rest @ ..] if *a == "serve" && rest.len() <= 2 => {
            let addr = rest
                .first()
                .unwrap_or(&"127.0.0.1:8080")
                .parse()
                .map_err(io::Error::other)?;
            let name = rest.get(1).unwrap_or(&"passivator").to_string();
            let model = std::rc::Rc::new(open_model(path, &flags)?);
            let (tokenizer, context) = (model.tokenizer()?, model.context() as usize);
            let one =
                passivator::api::Alone::new(model, context, passivator::qwen3::Qwen3::embedding);
            passivator::api::serve(vec![one], tokenizer, Default::default(), name, addr, None, flags.key()?, Default::default(), passivator::api::About { architecture: cli::architecture(path)?, ..Default::default() })?;
        }
        [a, path, limit, prompt] if *a == "text" => {
            use passivator::generation::{TextOptions, stream_text};
            use std::io::Write;
            let model = open_model(path, &flags)?;
            let tokenizer = model.tokenizer()?;
            let ids = tokenizer.encode(prompt)?;
            let mut stdout = io::stdout().lock();
            stream_text(
                &model,
                &tokenizer,
                &ids,
                TextOptions {
                    limit: limit.parse().map_err(io::Error::other)?,
                    sampling: gpu::Sampling::default(),
                    filters: &gpu::Filters::default(),
                    stops: &[],
                },
                |s| {
                    stdout.write_all(s.as_bytes())?;
                    stdout.flush()
                },
            )?;
            writeln!(stdout)?;
        }
        [a, path, limit, prompt, options @ ..] if *a == "generate" => {
            use passivator::generation::generate;
            let sampling = match options {
                [] => gpu::Sampling::default(),
                [temp, seed] => gpu::Sampling {
                    temperature: temp.parse().map_err(io::Error::other)?,
                    seed: seed.parse().map_err(io::Error::other)?,
                },
                _ => return Err(io::Error::other(HELP)),
            };
            let prompt = prompt
                .split(',')
                .map(|s| s.trim().parse::<u32>().map_err(io::Error::other))
                .collect::<io::Result<Vec<_>>>()?;
            let limit = limit.parse::<u32>().map_err(io::Error::other)?;
            let model = open_model(path, &flags)?;
            let tokens = generate(&model, &prompt, limit, sampling)?;
            let text = model.decode(&tokens);
            println!(
                "{}",
                tokens
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            );
            if let Some(text) = text {
                eprintln!("Decoded: {text:?}");
            }
        }
        _ => return Err(io::Error::other(HELP)),
    }
    Ok(())
}
/// The commands of `passivator advanced`.
fn advanced(args: &[String]) -> io::Result<()> {
    match args {
        [] => println!("{ADVANCED}"),
        [a] if a == "--help" || a == "-h" => println!("{ADVANCED}"),
        #[cfg(backend = "cuda")]
        [a, rest @ ..] if ["tokens", "score"].contains(&a.as_str()) => cli::run(a, rest)?,
        #[cfg(not(backend = "cuda"))]
        [a, path, file] if a == "tokens" => {
            let ids = passivator::tokenizer::Tokenizer::open(path)?
                .text(&std::fs::read_to_string(file)?)?;
            println!(
                "{}",
                ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
            );
        }
        [a, b, c, d] if a == "plan" => {
            let p = passivator::plan_weights(bytes(b)?, bytes(c)?, bytes(d)?)
                .ok_or_else(|| io::Error::other("reserve exceeds free VRAM"))?;
            println!(
                "GPU weights: {} MiB\nHost weights: {} MiB",
                p.device_bytes >> 20,
                p.host_bytes >> 20
            );
        }
        #[cfg(backend = "cuda")]
        [a, path, r] if a == "stage" => {
            let mut f = BufReader::new(File::open(path)?);
            let m = gguf::read(&mut f)?;
            gpu::stage(&mut f, &m, bytes(r)?)?;
        }
        #[cfg(backend = "cuda")]
        [a, path, names @ .., x, y]
            if (a == "matvec" && names.len() == 1) || (a == "ffn" && names.len() == 3) =>
        {
            use std::io::Write;
            let mut f = BufReader::new(File::open(path)?);
            let m = gguf::read(&mut f)?;
            let tensor = |i: usize| {
                m.tensors
                    .iter()
                    .find(|t| t.name == names[i])
                    .ok_or_else(|| io::Error::other(format!("unknown tensor {}", names[i])))
            };
            let data = std::fs::read(x)?;
            if !data.len().is_multiple_of(4) {
                return Err(io::Error::other("partial float"));
            }
            let vector: Vec<_> = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let out = if a == "ffn" {
                gpu::feed_forward(&mut f, tensor(0)?, tensor(1)?, tensor(2)?, &vector)?
            } else {
                gpu::multiply(&mut f, tensor(0)?, &vector)?
            };
            let mut writer = io::BufWriter::new(File::create_new(y)?);
            for value in out {
                writer.write_all(&value.to_le_bytes())?;
            }
            writer.flush()?;
        }
        #[cfg(not(backend = "cuda"))]
        [a, ..] if ["score", "stage", "matvec", "ffn"].contains(&a.as_str()) => return Err(io::Error::other(NO_CUDA)),
        _ => return Err(io::Error::other(ADVANCED)),
    }
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(all(test, backend = "cuda"))]
#[test]
#[ignore = "requires NVIDIA GPU"]
fn warp_handles_partial_tail() {
    let t = gguf::Tensor {
        name: "w".into(),
        dims: vec![65, 3],
        offset: 0,
        bytes: 780,
        kind: 0,
    };
    let bytes: Vec<_> = (0..195).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let out = gpu::multiply(&mut io::Cursor::new(bytes), &t, &[1.; 65]).unwrap();
    assert_eq!(out, [2080., 6305., 10530.]);
}
