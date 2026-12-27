//! List a Strata file's directory: `cargo run --example strata_inspect -- model.strata [--verify]`
use passivator::strata::Strata;

fn main() -> std::io::Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let path = args
        .first()
        .ok_or_else(|| std::io::Error::other("usage: strata_inspect <model.strata> [--verify]"))?;
    let s = Strata::open(path.as_ref())?;
    println!(
        "Strata {:?}, kind {}, {} tensors, {} experts in {} layers",
        s.format,
        s.kind,
        s.tensors.len(),
        s.experts.len(),
        s.layers
    );
    if let Some(l) = s.lookup {
        println!("lookup shard: {} rows of {}", l.rows, l.dim);
    }
    for t in &s.tensors {
        println!(
            "{:?} {:?} {:?} bytes={} offset={}",
            t.name, t.shape, t.kind, t.bytes, t.offset
        );
    }
    if args.iter().any(|a| a == "--verify") {
        for i in 0..s.sections.len() {
            println!("section {i}: checksum {:?}", s.verify(i)?);
        }
    }
    Ok(())
}
