//! Run a synthetic routed model through the public library and CLI.
#[path = "../src/api/fixture.rs"]
mod fixture;
use std::{
    fs, io::{BufRead, BufReader, Read, Write}, net::TcpStream, path::PathBuf, process::{Command, Stdio},
    time::{SystemTime, UNIX_EPOCH},
};

struct Files(PathBuf);
impl Files {
    fn new() -> Self {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("passivator-test-{}-{stamp}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let files = Self(dir);
        // The usual vocabulary of bytes: those that cannot be printed have the characters from 256 on.
        let mut others = 256..;
        let model = fixture::bytes(std::array::from_fn(|i| match i {
            33..=126 | 161..=172 | 174..=255 => char::from(i as u8),
            _ => others.next().and_then(char::from_u32).unwrap(),
        }));
        fs::write(files.0.join("tiny.gguf"), model).unwrap();
        files
    }
}
impl Drop for Files {
    fn drop(&mut self) {
        for name in ["tiny.gguf", "row", "result", "ffn"] {
            let _ = fs::remove_file(self.0.join(name));
        }
        let _ = fs::remove_dir(&self.0);
    }
}

#[cfg(any(backend = "cuda", backend = "vulkan"))]
#[test]
#[ignore = "requires GPU"]
fn expert_budget_changes_transfers_without_changing_tokens() {
    use passivator::{
        api::reply,
        cpu::kv::Format,
        engine::{gpu::Gpu, text::{self, Text}},
        gguf,
        gpu::{DefaultCompute, Filters, Sampling},
        models::qwen4::{Options, Qwen4},
    };
    use std::{io::Cursor, rc::Rc};
    let files = Files::new();
    let path = files.0.join("tiny.gguf");
    let dir = gguf::read(Cursor::new(fs::read(&path).unwrap())).unwrap();
    let expert = dir.tensors.iter().filter(|t| t.name.ends_with("_exps.weight")).map(|t| t.bytes / 3).sum::<u64>();
    let team = DefaultCompute::open(&[0], &[]).unwrap();
    for slots in [1u64, 2, 3] {
        let compute = DefaultCompute::on(team.clone(), (slots * expert) as usize);
        let model = Rc::new(Qwen4::open(&path, compute, Options { ram: 1 << 20, formats: (Format::F16, Format::F16), smaller: true, drafts: false, head: None }).unwrap());
        for _ in 0..2 {
            let t = Text::new(model.clone(), text::Options { context: 16, chunk: 16, drafts: 0, copies: 0 }).unwrap();
            let mut out = Vec::new();
            reply(t, vec![65], vec![], 3, (Sampling::default(), &Filters::default()), |id| {
                out.push(id);
                true
            }).unwrap();
            assert_eq!(out, [66; 3]);
        }
    }
}

#[cfg(any(backend = "cuda", backend = "vulkan"))]
fn command_suite(backend: &str) {
    let files = Files::new();
    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_passivator"))
            .args(args).args(["--gpus", &format!("0:{backend}")])
            .current_dir(&files.0).output().unwrap();
        assert!(out.status.success(), "{args:?} {backend} failed\n{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    assert_eq!(run(&["generate", "tiny.gguf", "3", "65"]), "66,66,66\n");
    assert_eq!(run(&["run", "tiny.gguf", "A", "--tokens", "2"]), "BB\n");
    assert!(run(&["advanced", "stage", "tiny.gguf", "0"]).contains("Uploaded 29/29 tensors"));
    let row: Vec<u8> = [2f32, 1., 0., -1.].repeat(fixture::W / 4).into_iter().flat_map(f32::to_le_bytes).collect();
    fs::write(files.0.join("row"), row).unwrap();
    run(&["advanced", "matvec", "tiny.gguf", "output.weight", "row", "result"]);
    let mut scores = vec![0u8; 4 * 258];
    scores[4 * 66..4 * 67].copy_from_slice(&80f32.to_le_bytes());
    assert_eq!(fs::read(files.0.join("result")).unwrap(), scores);
    run(&["advanced", "ffn", "tiny.gguf", "blk.0.ffn_gate_shexp.weight", "blk.0.ffn_up_shexp.weight",
        "blk.0.ffn_down_shexp.weight", "row", "ffn"]);
    assert_eq!(fs::read(files.0.join("ffn")).unwrap(), [0; 4 * fixture::W]);
}

/// The commands and the server without any GPU.
#[test]
fn cpu_commands() {
    let files = Files::new();
    // `--cpu` goes before any choice of GPUs, even of one that is not there.
    let command = |args: &[&str]| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_passivator"));
        c.args(args).args(["--cpu", "--gpus", "99:vulkan"]).current_dir(&files.0);
        c
    };
    let run = |args: &[&str]| {
        let out = command(args).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success() && err.contains("on the CPU") && !err.contains("GPU device"), "{args:?}: {err}");
        String::from_utf8(out.stdout).unwrap()
    };
    assert_eq!(run(&["generate", "tiny.gguf", "3", "65"]), "66,66,66\n");
    assert_eq!(run(&["generate", "tiny.gguf", "3", "65", "0.5", "7"]), "66,66,66\n");
    assert_eq!(run(&["run", "tiny.gguf", "A", "--tokens", "2"]), "BB\n");
    let out = command(&["bench", "tiny.gguf", "--profile", "parts"]).output().unwrap();
    assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("--profile"));

    /// Ends the server also when a check fails.
    struct Server(std::process::Child);
    impl Drop for Server {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let at = format!("127.0.0.1:{port}");
    let mut server = Server(command(&["serve", "tiny.gguf", &at, "tiny", "--ctx", "64"]).stderr(Stdio::piped()).stdout(Stdio::null()).spawn().unwrap());
    let mut said = BufReader::new(server.0.stderr.take().unwrap());
    let mut stream = loop {
        if let Ok(s) = TcpStream::connect(&at) {
            break s;
        }
        if server.0.try_wait().unwrap().is_some() {
            let mut why = String::new();
            said.read_to_string(&mut why).unwrap();
            panic!("the server ended: {why}");
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    let body = r#"{"model":"tiny","prompt":"A","max_tokens":3,"temperature":0.7,"top_p":0.9,"seed":3}"#;
    write!(stream, "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    let answer: String = BufReader::new(stream).lines().map_while(Result::ok).collect();
    assert!(answer.contains("200 OK") && answer.contains(r#""text":"BBB""#), "{answer}");
}

#[cfg(backend = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn cuda_commands() {
    command_suite("cuda");
}

#[cfg(backend = "vulkan")]
#[test]
#[ignore = "requires Vulkan"]
fn vulkan_commands() {
    command_suite("vulkan");
}

#[cfg(any(backend = "cuda", backend = "vulkan"))]
#[test]
fn rejects_bad_options_before_opening_a_device() {
    for (option, value, message) in [("--backend", "cuda", "--gpus 0:cuda"), ("--gpus", "0:other", "unknown GPU backend"), ("--gpus", "0,1", "one GPU")] {
        let out = Command::new(env!("CARGO_BIN_EXE_passivator"))
            .args(["advanced", "stage", "unused.gguf", "0", option, value]).output().unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains(message));
    }
}
