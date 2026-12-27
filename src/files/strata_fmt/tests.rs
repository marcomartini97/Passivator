use super::*;
use std::path::PathBuf;

const LAYERS: usize = 2;
const EACH: usize = 3;
/// Values and hidden units of the experts.
const SIZE: usize = 256;

/// A zstd frame of raw blocks.
fn frame(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x28, 0xb5, 0x2f, 0xfd, 0xa0];
    out.extend((data.len() as u32).to_le_bytes());
    let parts: Vec<_> = data.chunks(100_000).collect();
    for (i, p) in parts.iter().enumerate() {
        out.extend(&(((p.len() as u32) << 3) | u32::from(i + 1 == parts.len())).to_le_bytes()[..3]);
        out.extend(*p);
    }
    out
}

/// A matrix whose codes are all the same.
fn matrix(kind: Kind, rows: usize, cols: usize) -> Vec<u8> {
    match kind {
        Kind::Sf4 => [vec![0x22; rows * cols / 2], vec![0x38; rows * cols / 16]].concat(),
        Kind::Mx8 => [vec![0x38; rows * cols], vec![127; rows * cols / 32]].concat(),
        Kind::S3 => {
            let block = [
                &half::from_f32(2.0).to_le_bytes()[..],
                &[255; 4],
                &[0; 64],
                &[255; 32],
            ]
            .concat();
            block.repeat(rows * cols / 256)
        }
        _ => unreachable!(),
    }
}

fn expert(code: u8) -> (Vec<u8>, usize) {
    let kind = Kind::from_code(code).unwrap();
    let mut b = match kind {
        Kind::Sf4 => [3.0f32, 2.0, 1.0, 4.0]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect(),
        Kind::S3 => (0..SIZE)
            .flat_map(|i| half::from_f32([1.0, 4.0][i % 2]).to_le_bytes())
            .collect(),
        _ => vec![],
    };
    b.extend(matrix(kind, 2 * SIZE, SIZE));
    let at = b.len();
    b.extend(matrix(kind, SIZE, SIZE));
    b.resize(b.len().next_multiple_of(4096), 0);
    (b, at)
}

struct Parts {
    wide: bool,
    manifest: String,
    sections: [Vec<u8>; 5],
}

impl Parts {
    fn model(wide: bool) -> Self {
        let tensors = [
            vec![1u8; 0],
            [1.5f32, -2.0]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect(),
            vec![0; 56],
            vec![0x80, 0x3f],
        ]
        .concat();
        let (mut index, mut experts) = (vec![], vec![]);
        for i in 0..LAYERS * EACH {
            let code = [3u8, 15, 16][i % 3];
            let (b, down) = expert(code);
            index.extend((((i + 1) % EACH) as u16).to_le_bytes());
            index.extend([code, code, 0, 0, 0, 0]);
            index.extend((experts.len() as u64).to_le_bytes());
            index.extend((b.len() as u32).to_le_bytes());
            index.extend((down as u32).to_le_bytes());
            index.extend([0; 8]);
            experts.extend(b);
        }
        // An order of all experts may follow the entries.
        index.extend([0; 2 * LAYERS * EACH]);
        let manifest = format!(
            r#"{{"format":"strata/1.0","config":{{"hidden_size":1,"text_config":{{"hidden_size":{SIZE},"intermediate_size":{SIZE},"eps":1e-6}}}},
            "trunk_tensors":[{{"name":"a","format":"F32","shape":[2],"offset":0,"bytes":8}},{{"name":"b","format":"BF16","shape":[1,1],"offset":64,"bytes":2}}],
            "lossless_plus_tables":[{{"name":"t","offset":8,"bytes":3,"shape":[3]}}],
            "n_moe_layers":{LAYERS},"n_experts_per_layer":{EACH}}}"#
        );
        Self {
            wide,
            manifest,
            sections: [tensors, vec![], index, experts, b"notes".to_vec()],
        }
    }

    fn write(&self, name: &str) -> PathBuf {
        let base = if self.wide { 32 } else { 16 };
        let mut file = vec![0u8; 4096];
        file[..8].copy_from_slice(MAGIC);
        file[14] = SECTIONS as u8;
        let put = |file: &mut Vec<u8>, at: usize, data: &[u8]| {
            file.resize(file.len().next_multiple_of(4096), 0);
            let start = if data.is_empty() {
                0
            } else {
                file.len() as u64
            };
            file[at..at + 8].copy_from_slice(&start.to_le_bytes());
            file[at + 8..at + 16].copy_from_slice(&(data.len() as u64).to_le_bytes());
            file[at + 16..at + 48].copy_from_slice(&sha256(data));
            file.extend(data);
        };
        put(&mut file, base, &frame(self.manifest.as_bytes()));
        for (i, s) in self.sections.iter().enumerate() {
            let at = base + 48 + 64 * i;
            file[at] = i as u8;
            put(&mut file, at + 16, s);
        }
        // The sixth entry is no section.
        file[base + 48 + 64 * 5] = 5;
        file[base + 48 + 64 * 5 + 16..][..32].fill(0xab);
        let path =
            std::env::temp_dir().join(format!("passivator-strata-{}-{name}", std::process::id()));
        std::fs::write(&path, file).unwrap();
        path
    }

    fn open(&self, name: &str) -> io::Result<Strata> {
        let path = self.write(name);
        let s = Strata::open(&path);
        std::fs::remove_file(path).unwrap();
        s
    }
}

#[test]
fn reads_both_headers_tensors_and_experts() {
    for wide in [false, true] {
        let s = Parts::model(wide)
            .open(if wide { "wide" } else { "narrow" })
            .unwrap();
        assert_eq!(
            (
                s.format.as_str(),
                s.layers,
                s.experts.len(),
                s.expert_shape()
            ),
            ("strata/1.0", LAYERS, LAYERS * EACH, Some((SIZE, SIZE)))
        );
        assert_eq!(s.load(s.tensor("a").unwrap()).unwrap(), [1.5, -2.0]);
        assert_eq!(s.load(s.tensor("b").unwrap()).unwrap(), [1.0]);
        let t = s.tensor("t").unwrap();
        assert!(t.kind.is_none() && s.load(t).is_err());
        assert_eq!(s.read(t.offset, t.bytes).unwrap(), [0; 3]);
        for layer in 0..LAYERS {
            // Entry i of a layer is expert i + 1: S3_K is 1, NVFP4 is 2, MXFP8 is 0.
            let w = s.load_expert(s.expert(layer, 1).unwrap()).unwrap();
            assert!(w.gate.iter().chain(&w.up).all(|&x| x == 1.0));
            assert!(
                w.down
                    .iter()
                    .enumerate()
                    .all(|(i, &x)| x == [1.0, 0.25][i % 2]),
                "the gain is taken out"
            );
            let w = s.load_expert(s.expert(layer, 2).unwrap()).unwrap();
            assert!(
                w.gate.iter().chain(&w.up).all(|&x| x == 1.5) && w.down.iter().all(|&x| x == 0.25)
            );
            let w = s.load_expert(s.expert(layer, 0).unwrap()).unwrap();
            assert!(w.gate.iter().chain(&w.up).chain(&w.down).all(|&x| x == 1.0));
            assert_eq!((w.gate.len(), w.down.len()), (SIZE * SIZE, SIZE * SIZE));
        }
        assert!(s.expert(0, EACH).is_none() && s.expert(LAYERS, 0).is_none());
        for i in 0..5 {
            assert_eq!(s.verify(i).unwrap(), Some(true));
        }
        assert_eq!(s.verify(5).unwrap(), None);
        let e = s.expert(0, 1).unwrap();
        assert!(
            e.decode(&s.read(e.offset, e.bytes).unwrap(), SIZE, 2 * SIZE)
                .is_err()
        );
    }
}

#[test]
fn damaged_files_are_refused() {
    let edit = |name: &str, f: &dyn Fn(&mut Parts)| {
        let mut p = Parts::model(false);
        f(&mut p);
        p.open(name)
            .err()
            .unwrap_or_else(|| panic!("{name}"))
            .to_string()
    };
    let swap = |a: &'static str, b: &'static str| {
        move |p: &mut Parts| {
            assert!(p.manifest.contains(a));
            p.manifest = p.manifest.replacen(a, b, 1);
        }
    };
    assert!(edit("shape", &swap("[2]", "[3]")).contains("shape"));
    assert!(edit("outside", &swap("\"offset\":64", "\"offset\":65")).contains("outside"));
    assert!(edit("twice", &swap("\"b\"", "\"a\"")).contains("twice"));
    assert!(edit("count", &swap("n_moe_layers", "n_layers")).contains("index"));
    assert!(
        edit(
            "short",
            &swap("\"n_experts_per_layer\":3", "\"n_experts_per_layer\":400")
        )
        .contains("short")
    );
    assert!(edit("again", &|p| p.sections[2][0] = 2).contains("twice"));
    assert!(edit("number", &|p| p.sections[2][0] = 9).contains("number"));
    assert!(edit("type", &|p| p.sections[2][2] = 99).contains("type"));
    assert!(edit("end", &|p| p.sections[2][15] = 1).contains("section"));
    let path = Parts::model(false).write("flip");
    let good = std::fs::read(&path).unwrap();
    // The index, the manifest, the magic and the table of sections.
    let index = u64_at(&good, 64 + 2 * 64 + 16) as usize;
    let manifest = u64_at(&good, 16) as usize;
    for at in [index + 9, manifest + 40, 3, 14, 64 + 64, 23] {
        let mut bad = good.clone();
        bad[at] ^= 0x40;
        std::fs::write(&path, bad).unwrap();
        assert!(Strata::open(&path).is_err(), "byte {at}");
    }
    for len in [0, 100, 4096, good.len() - 4096] {
        std::fs::write(&path, &good[..len]).unwrap();
        assert!(Strata::open(&path).is_err(), "{len} bytes");
    }
    // Damaged weights are only found when asked for.
    let mut bad = good.clone();
    let experts = u64_at(&good, 64 + 3 * 64 + 16) as usize;
    bad[experts + 5000] ^= 1;
    std::fs::write(&path, bad).unwrap();
    let s = Strata::open(&path).unwrap();
    assert_eq!(
        (s.verify(0).unwrap(), s.verify(3).unwrap()),
        (Some(true), Some(false))
    );
    std::fs::remove_file(path).unwrap();
}

#[test]
fn lookup_rows() {
    let mut rows = vec![];
    for page in 0..2u8 {
        for r in 0..2u8 {
            rows.extend(0.5f32.to_le_bytes());
            rows.extend([page, r, 255]);
        }
        rows.resize(rows.len().next_multiple_of(4096), 0);
    }
    let manifest = r#"{"row_dim":3,"row_bytes":7,"rows_per_4k_page":2,"total_rows":3}"#;
    let p = |manifest: String| Parts {
        wide: false,
        manifest,
        sections: [vec![], vec![], vec![], rows.clone(), vec![]],
    };
    let s = p(manifest.into()).open("lookup").unwrap();
    let mut out = [1.0; 3];
    s.lookup_row(2, &mut out).unwrap();
    assert_eq!(out, [1.5, 1.0, 0.5]);
    s.lookup_row(1, &mut out).unwrap();
    assert_eq!(out, [1.5, 1.5, 0.0]);
    assert!(s.lookup_row(3, &mut out).is_err());
    for (a, b) in [
        ("\"total_rows\":3", "\"total_rows\":5"),
        ("page\":2", "page\":0"),
        ("bytes\":7", "bytes\":8"),
    ] {
        assert!(p(manifest.replace(a, b)).open("lookup-bad").is_err(), "{b}");
    }
}
