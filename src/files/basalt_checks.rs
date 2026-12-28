//! Synthetic packs only.
use super::*;
use std::{
    io::Write,
    sync::atomic::{AtomicU32, Ordering},
};

pub(crate) struct Scratch(PathBuf);
impl Scratch {
    pub(crate) fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("basalt-check-{}-{id}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    pub(crate) fn path(&self) -> &std::path::Path {
        &self.0
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(crate) type Input<'a> = (&'a str, u8, &'a [u8]);

/// Write a pack with sparse padding and return the path of part 1.
pub(crate) fn write(dir: &Scratch, sections: &[Input], parts: u8) -> PathBuf {
    let first = dir.0.join("demo-01.basalt");
    let mut sizes = vec![HEADER_BYTES as u64; parts as usize];
    let mut table = vec![];
    for (name, part, data) in sections {
        let size = &mut sizes[*part as usize];
        let offset = size.next_multiple_of(SECTION_ALIGN);
        *size = offset + data.len() as u64;
        let mut record = [0; 128];
        record[..name.len()].copy_from_slice(name.as_bytes());
        record[64..72].copy_from_slice(&offset.to_le_bytes());
        record[72..80].copy_from_slice(&(data.len() as u64).to_le_bytes());
        record[112] = *part;
        table.push((offset, record));
    }
    for index in 0..parts {
        let mut head = MAGIC.to_vec();
        head.extend(if parts == 1 { 2u32 } else { 3 }.to_le_bytes());
        head.extend((sections.len() as u32).to_le_bytes());
        head.extend(sizes[index as usize].to_le_bytes());
        head.extend([index, parts - 1, 0, 0, 0, 0, 0, 0]);
        head.extend([7; 32]);
        head.extend(table.iter().flat_map(|t| t.1));
        if index == 0 {
            for size in &sizes[1..] {
                head.extend(size.to_le_bytes());
                head.extend([7; 32]);
            }
        }
        let mut file = File::create(part_path(&first, index as usize).unwrap()).unwrap();
        file.write_all(&head).unwrap();
        file.set_len(sizes[index as usize]).unwrap();
        for ((_, part, data), (offset, _)) in sections.iter().zip(&table) {
            if *part == index {
                file.seek(SeekFrom::Start(*offset)).unwrap();
                file.write_all(data).unwrap();
            }
        }
    }
    first
}

fn failure(sections: &[Input]) -> String {
    let dir = Scratch::new();
    Pack::open(write(&dir, sections, 1))
        .unwrap_err()
        .to_string()
}

const META: &[u8] = br#"{"arch":"other","extra":{"a":[1,{}]},"gguf_kv":{"general.architecture":"tiny",
"tiny.expert_count":2,"tiny.scale":"-inf","tiny.flag":true,"tiny.big":18446744073709551615,"list":[1,2]},
"tensors":{"b":{"type_id":0,"shape":[2],"offset":4,"bytes":8,"how":"f32"},
"a":{"type_id":172,"shape":[64,64],"offset":0,"bytes":4}}}"#;

#[test]
fn reads_tensors_across_parts() {
    let dir = Scratch::new();
    let data = [0u8, 0, 0, 0, 0, 0, 224, 64, 0, 0, 64, 192];
    let path = write(&dir, &[("meta", 0, META), ("gguf", 1, &data)], 2);
    let mut pack = Pack::open(&path).unwrap();
    assert_eq!(pack.architecture.as_deref(), Some("tiny"));
    assert_eq!(
        pack.metadata["tiny.scale"].number(),
        Some(f32::NEG_INFINITY)
    );
    assert_eq!(pack.metadata["tiny.flag"], Value::Bool(true));
    assert_eq!(pack.metadata["tiny.big"].number(), Some(u64::MAX));
    assert!(!pack.metadata.contains_key("list"));

    let names: Vec<_> = pack
        .tensors
        .iter()
        .map(|e| e.tensor.name.as_str())
        .collect();
    assert_eq!(names, ["a", "b"]);
    let (part, t) = (pack.tensors[1].part, &pack.tensors[1].tensor);
    let (offset, bytes) = (t.offset, t.bytes);
    assert_eq!((part, offset), (1, SECTION_ALIGN + 4));
    let raw = pack.read_at(part, offset, bytes).unwrap();
    let values: Vec<_> = raw
        .as_chunks()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(values, [7., -3.]);

    let second = part_path(&path, 1).unwrap();
    assert!(
        Pack::open(&second)
            .unwrap_err()
            .to_string()
            .contains("open part 1")
    );
    drop(pack); // Windows keeps open files.
    std::fs::remove_file(second).unwrap();
    assert!(Pack::open(&path).is_err());
}

#[test]
fn indexes_uniform_and_mixed_experts() {
    let dir = Scratch::new();
    let layout = b"# gateless (n_expert 2, total 60)\n0 8 9 0 10\n1 160 161 20 0 162\n\
        e 1 1 4 5 6 25\ne 1 0 1 2 3 15\n";
    let sections: &[Input] = &[
        ("meta", 0, br#"{"arch":"x"}"#),
        ("experts", 0, &[0; 60]),
        ("experts.layout", 0, layout),
    ];
    let pack = Pack::open(write(&dir, sections, 1)).unwrap();
    assert_eq!(pack.architecture.as_deref(), Some("x"));
    let base = pack.section("experts").unwrap().offset;
    let found: Vec<_> = pack
        .experts
        .iter()
        .map(|e| {
            (
                e.layer,
                e.expert,
                e.up_kind,
                e.down_kind,
                e.offset - base,
                e.bytes,
            )
        })
        .collect();
    assert_eq!(
        found,
        [
            (0, 0, 8, 9, 0, 10),
            (0, 1, 8, 9, 10, 10),
            (1, 0, 3, 2, 20, 15),
            (1, 1, 6, 5, 35, 25)
        ]
    );
    assert!(pack.experts.iter().all(|e| e.gate_kind.is_none()));
}

#[test]
fn rejects_bad_expert_layouts() {
    let open = |layout: &str| {
        failure(&[
            ("meta", 0, br#"{"arch":"x","gguf_kv":{"x.expert_count":2}}"#),
            ("experts", 0, &[0; 20]),
            ("experts.layout", 0, layout.as_bytes()),
        ])
    };
    assert!(open("0 8 8 0 11").contains("exceeds"));
    assert!(open("0 8 8 18446744073709551615 1").contains("exceeds"));
    assert!(open("0 8 8 0 10\ne 0 0 8 8 8 10").contains("does not list"));
    assert!(open("0 8 8 0 10\ne 0 0 8 8 8 10\ne 0 2 8 8 8 10").contains("does not list"));
    assert!(open("e 0 0 8 8 8 10").contains("invalid"));
    assert!(open("0 8 8 0 10\n0 8 8 0 10").contains("repeated"));
}

#[test]
fn merges_the_dense_index() {
    let dir = Scratch::new();
    let index = b"# comment\nb - 2 0 8 - - 2\nc - 4 8 4 - - 2\nempty - 9 0 0 - - 2\n";
    let sections: &[Input] = &[
        ("meta", 0, META),
        ("gguf", 0, &[0; 12]),
        ("dense", 0, &[0; 12]),
        ("dense.index", 0, index),
    ];
    let pack = Pack::open(write(&dir, sections, 1)).unwrap();
    let dense = pack.section("dense").unwrap().offset;
    let last = &pack.tensors[2].tensor;
    assert_eq!(pack.tensors.len(), 3);
    assert_eq!(
        (last.name.as_str(), last.kind, last.offset),
        ("c", 30, dense + 8)
    );
}

#[test]
fn rejects_bad_tensors_and_metadata() {
    let open = |meta: &str| failure(&[("meta", 0, meta.as_bytes()), ("gguf", 0, &[0; 8])]);
    let tensor = |fields: &str| open(&format!(r#"{{"tensors":{{"w":{{{fields}}}}}}}"#));
    assert!(tensor(r#""type_id":0,"shape":[2],"offset":4,"bytes":8"#).contains("exceeds"));
    assert!(tensor(r#""type_id":0,"shape":[1],"offset":0,"bytes":8"#).contains("needs"));
    assert!(tensor(r#""type_id":46,"shape":[2],"offset":0,"bytes":8"#).contains("needs"));
    assert!(tensor(r#""type_id":0,"shape":[],"offset":0,"bytes":0"#).contains("shape"));
    assert!(tensor(r#""type_id":0,"shape":[2]"#).contains("lacks"));
    assert!(open("{} x").contains("trailing"));
    assert!(failure(&[("gguf", 0, &[0; 8])]).contains("no meta"));
}

#[test]
fn rejects_bad_headers() {
    let dir = Scratch::new();
    let path = write(&dir, &[("meta", 0, b"{}"), ("gguf", 0, &[0; 8])], 1);
    let len = std::fs::metadata(&path).unwrap().len();
    let mut head = vec![0; HEADER_BYTES];
    File::open(&path).unwrap().read_exact(&mut head).unwrap();
    assert!(parse_header(&head, len).is_ok());
    assert!(parse_header(&head, len + 1).is_err());
    assert!(parse_header(&head[1..], len).is_err());
    // Version, section count, part, extra parts, name, offset, size, section part.
    for (at, value) in [
        (8, 4),
        (13, 2),
        (24, 1),
        (25, 1),
        (64, 0),
        (128, 1),
        (141, 1),
        (176, 1),
    ] {
        let mut bad = head.clone();
        bad[at] = value;
        assert!(parse_header(&bad, len).is_err(), "byte {at}");
    }
}

#[test]
fn part_names() {
    assert_eq!(part_info("dir/m-01.basalt"), Some(("dir/m", 1)));
    assert_eq!(part_info("m-99.basalt"), Some(("m", 99)));
    for name in ["m.basalt", "m-00.basalt", "m-1.basalt", "m-01.gguf"] {
        assert_eq!(part_info(name), None);
    }
    assert!(part_path(Path::new("m.basalt"), 1).is_err());
}

#[test]
fn regroups_mxfp8_without_changing_values() {
    let src: Vec<u8> = (0..=131).collect();
    let out = regroup_mxfp8(&src).unwrap();
    for g in 0..4 {
        assert_eq!(out[g * 33], g as u8);
        assert_eq!(out[g * 33 + 1..][..32], src[4 + g * 32..][..32]);
    }
    assert!(regroup_mxfp8(&src[1..]).is_err());
}
