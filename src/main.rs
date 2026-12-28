use passivator::gguf;
mod cli;
#[cfg(any(backend = "cuda", backend = "vulkan"))]
use cli::flags;
#[cfg(any(backend = "cuda", backend = "vulkan"))]
use passivator::gpu::BackendKind;
use std::{
    fs::File,
    io::{self, BufReader},
    process::ExitCode,
};
const ADVANCED: &str = "passivator advanced plan <weights-MiB> <free-MiB> <reserve-MiB>
passivator advanced tokens <model> <text file>
On a GPU, optionally --gpus 0:cuda or 0:vulkan
passivator advanced score <model> <text or id,id,...>    the five best next tokens after each token, with the options of run
passivator advanced stage <model.gguf> <reserve-MiB>
passivator advanced matvec <model.gguf> <tensor> <input-f32le> <output-f32le>
passivator advanced ffn <model.gguf> <gate> <up> <down> <input-f32le> <output-f32le>";
fn bytes(s: &str) -> io::Result<u64> {
    s.parse::<u64>()
        .ok()
        .and_then(|v| v.checked_mul(1 << 20))
        .ok_or_else(|| io::Error::other("invalid MiB value"))
}
#[cfg(not(any(backend = "cuda", backend = "vulkan")))]
const NO_GPU: &str = "this command needs a GPU, and the program was built without GPU backends";
fn run() -> io::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args.as_slice(), [a] if a == "--help" || a == "-h") {
        println!("{}", cli::HELP);
        return Ok(());
    }
    match args.as_slice() {
        [a, rest @ ..] if a == "advanced" => advanced(rest)?,
        [a, ..] if ["plan", "tokens", "score", "stage", "matvec", "ffn"].contains(&a.as_str()) => {
            return Err(io::Error::other(format!("this command is now: passivator advanced {a}")));
        }
        [a, ..] if a == "text" => return Err(io::Error::other("this command is now: passivator run <model> <prompt> --tokens <new-tokens>")),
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
        [a] if a == "devices" => {
            let devices = passivator::gpu::enumerate();
            if devices.is_empty() {
                println!("no GPU devices found. All models can run on the CPU");
            } else {
                for d in devices {
                    println!("{d}");
                }
            }
        }
        [a, rest @ ..] if ["run", "bench", "serve", "generate"].contains(&a.as_str()) => {
            cli::run(a, rest)?
        }
        _ => return Err(io::Error::other(cli::HELP)),
    }
    Ok(())
}
/// Compile each command against the selected backend's concrete engine and
/// weights. The only runtime choice is here, before opening a device.
#[cfg(any(backend = "cuda", backend = "vulkan"))]
macro_rules! on_gpu {
    ($backend:expr, |$dev:ident| $body:block) => {
        match $backend {
            #[cfg(backend = "cuda")]
            BackendKind::Cuda => {
                type $dev = passivator::gpu::cuda::Device;
                $body
            }
            #[cfg(backend = "vulkan")]
            BackendKind::Vulkan => {
                type $dev = passivator::gpu::vulkan::Device;
                $body
            }
            other => Err(io::Error::other(format!("this program was built without {other}"))),
        }
    };
}

#[cfg(any(backend = "cuda", backend = "vulkan"))]
fn tensor_command(args: &[String]) -> io::Result<()> {
    let (plain, flags) = flags::Flags::split(args)?;
    flags.only(&["gpus"])?;
    let (backend, ordinal) = flags.device()?;
    on_gpu!(backend, |Dev| {
        match plain.as_slice() {
            [a, path, r] if *a == "stage" => {
                let mut f = BufReader::new(File::open(path)?);
                let m = gguf::read(&mut f)?;
                passivator::gpu::stage_on::<Dev>(ordinal, &mut f, &m, bytes(r)?)?;
            }
            [a, path, names @ .., x, y]
                if (*a == "matvec" && names.len() == 1) || (*a == "ffn" && names.len() == 3) =>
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
                let out = if *a == "ffn" {
                    passivator::gpu::feed_forward_on::<Dev>(ordinal, &mut f, tensor(0)?, tensor(1)?, tensor(2)?, &vector)?
                } else {
                    passivator::gpu::multiply_on::<Dev>(ordinal, &mut f, tensor(0)?, &vector)?
                };
                let mut writer = io::BufWriter::new(File::create_new(y)?);
                for value in out {
                    writer.write_all(&value.to_le_bytes())?;
                }
                writer.flush()?;
            }
            _ => return Err(io::Error::other(ADVANCED)),
        }
        Ok(())
    })
}

/// The commands of `passivator advanced`.
fn advanced(args: &[String]) -> io::Result<()> {
    match args {
        [] => println!("{ADVANCED}"),
        [a] if a == "--help" || a == "-h" => println!("{ADVANCED}"),
        [a, rest @ ..] if ["tokens", "score"].contains(&a.as_str()) => cli::run(a, rest)?,
        [a, b, c, d] if a == "plan" => {
            let p = passivator::plan_weights(bytes(b)?, bytes(c)?, bytes(d)?)
                .ok_or_else(|| io::Error::other("reserve exceeds free VRAM"))?;
            println!(
                "GPU weights: {} MiB\nHost weights: {} MiB",
                p.device_bytes >> 20,
                p.host_bytes >> 20
            );
        }
        #[cfg(any(backend = "cuda", backend = "vulkan"))]
        [a, ..] if ["stage", "matvec", "ffn"].contains(&a.as_str()) => tensor_command(args)?,
        #[cfg(not(any(backend = "cuda", backend = "vulkan")))]
        [a, ..] if ["stage", "matvec", "ffn"].contains(&a.as_str()) => return Err(io::Error::other(NO_GPU)),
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

#[cfg(all(test, any(backend = "cuda", backend = "vulkan")))]
#[test]
#[ignore = "requires GPU"]
fn warp_handles_partial_tail() {
    let t = gguf::Tensor {
        name: "w".into(),
        dims: vec![65, 3],
        offset: 0,
        bytes: 780,
        kind: 0,
    };
    let bytes: Vec<_> = (0..195).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let out = passivator::gpu::multiply(&mut io::Cursor::new(bytes), &t, &[1.; 65]).unwrap();
    assert_eq!(out, [2080., 6305., 10530.]);
}
