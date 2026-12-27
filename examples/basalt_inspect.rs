//! List a Basalt pack's directory: `cargo run --example basalt_inspect -- model.basalt`
use passivator::basalt::Pack;

fn main() -> std::io::Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or_else(|| std::io::Error::other("usage: basalt_inspect <model.basalt>"))?;
    let pack = Pack::open(path)?;
    println!(
        "Basalt v{}, architecture {:?}, {} metadata scalars, {} tensors, {} experts",
        pack.header.version,
        pack.architecture,
        pack.metadata.len(),
        pack.tensors.len(),
        pack.experts.len()
    );
    for s in &pack.header.sections {
        println!(
            "section {:?} part={} offset={} bytes={}",
            s.name,
            s.part + 1,
            s.offset,
            s.bytes
        );
    }
    for e in &pack.tensors {
        let t = &e.tensor;
        println!(
            "{:?} {:?} type={} bytes={} part={} offset={}",
            t.name,
            t.dims,
            t.kind,
            t.bytes,
            e.part + 1,
            t.offset
        );
    }
    Ok(())
}
