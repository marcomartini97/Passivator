//! Where the time of a profile went, as text: by component of the model, or by kernel.
use std::{fmt::Write, time::Duration};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Work {
    Kernel,
    Copy,
    /// A copy while kernels run.
    Beside,
    /// The GPU waits for the CPU's answer, or for copies.
    Wait,
    /// Nothing was queued.
    Idle,
}
/// All the work of one kind and name in one component of the model.
#[derive(Clone, Copy, Debug)]
pub struct Spent {
    pub part: &'static str,
    pub name: &'static str,
    pub kind: Work,
    pub count: u64,
    pub seconds: f64,
    pub bytes: usize,
}

impl Spent {
    pub(crate) fn record(self, all: &mut Vec<Self>) {
        match all.iter_mut().find(|a| (a.kind, a.name, a.part) == (self.kind, self.name, self.part)) {
            Some(a) => {
                a.count += self.count;
                a.seconds += self.seconds;
                a.bytes += self.bytes;
            }
            None => all.push(self),
        }
    }
}

/// What the lines of a profile stand for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum By {
    Parts,
    Kernels,
}
impl std::str::FromStr for By {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, ()> {
        match s {
            "parts" => Ok(Self::Parts),
            "kernels" => Ok(Self::Kernels),
            _ => Err(()),
        }
    }
}

/// Copies beside the kernels take no time of their own.
fn sum(spent: &[Spent], on: impl Fn(&Spent) -> bool) -> f64 {
    // The sum of nothing is -0.0, which would show its sign.
    spent.iter().filter(|s| s.kind != Work::Beside && on(s)).map(|s| s.seconds).fold(0., |a, b| a + b)
}
fn named(part: &str) -> &str {
    if part.is_empty() { "other" } else { part }
}
/// The components and their seconds, most first.
fn by_part(spent: &[Spent]) -> Vec<(&'static str, f64)> {
    let mut names: Vec<_> = spent.iter().map(|s| s.part).collect();
    names.sort_unstable();
    names.dedup();
    let mut parts: Vec<_> = names.into_iter().map(|p| (p, sum(spent, |s| s.part == p))).collect();
    parts.sort_by(|a, b| b.1.total_cmp(&a.1));
    parts
}
/// The kernels, how often they ran and their seconds, most first.
fn by_kernel(spent: &[Spent]) -> Vec<(&'static str, u64, f64)> {
    let mut kernels: Vec<(&str, u64, f64)> = vec![];
    for s in spent.iter().filter(|s| s.kind == Work::Kernel) {
        match kernels.iter_mut().find(|k| k.0 == s.name) {
            Some(k) => (k.1, k.2) = (k.1 + s.count, k.2 + s.seconds),
            None => kernels.push((s.name, s.count, s.seconds)),
        }
    }
    kernels.sort_by(|a, b| b.2.total_cmp(&a.2));
    kernels
}

/// All about `what`, which took `all` seconds for `tokens`. Each line ends with a line break.
pub fn full(by: By, what: &str, all: f64, tokens: usize, spent: &[Spent]) -> String {
    let mut out = String::new();
    // Writing to a string cannot fail.
    let _ = match by {
        By::Parts => parts(&mut out, what, all, tokens, spent),
        By::Kernels => kernels(&mut out, what, all, spent),
    };
    out
}
/// What each component of the model did on the GPU.
fn parts(out: &mut String, what: &str, all: f64, tokens: usize, spent: &[Spent]) -> std::fmt::Result {
    let of = |kind: Work| 1e3 * sum(spent, |s| s.kind == kind);
    writeln!(
        out,
        "{what}: {:.1} ms for {tokens} tokens. The GPU: {:.1} ms in kernels, {:.1} copies, {:.1} waits, {:.1} idle",
        1e3 * all, of(Work::Kernel), of(Work::Copy), of(Work::Wait), of(Work::Idle)
    )?;
    for s in spent.iter().filter(|s| s.kind == Work::Beside) {
        writeln!(out, "  beside the kernels, {}: {:.1} MB in {:.1} ms at {:.1} GB/s", s.part, s.bytes as f64 / 1e6, 1e3 * s.seconds, s.bytes as f64 / 1e9 / s.seconds)?;
    }
    for (part, time) in by_part(spent) {
        writeln!(out, "  {:32} {:9.1} ms {:5.1}% {:9.3} ms a token", named(part), 1e3 * time, 100.0 * time / all, 1e3 * time / tokens as f64)?;
        let mut inside: Vec<_> = spent.iter().filter(|s| s.part == part && s.kind != Work::Beside && s.seconds > 0.0).collect();
        inside.sort_by(|a, b| b.seconds.total_cmp(&a.seconds));
        for s in inside {
            let rate = if s.bytes > 0 { format!(", {:.1} MB at {:.1} GB/s", s.bytes as f64 / 1e6, s.bytes as f64 / 1e9 / s.seconds) } else { String::new() };
            writeln!(out, "    {:16} {:6} x {:8.1} us = {:8.1} ms{rate}", s.name, s.count, 1e6 * s.seconds / s.count as f64, 1e3 * s.seconds)?;
        }
    }
    Ok(())
}
/// The rest is the CPU, copies and waiting.
fn kernels(out: &mut String, what: &str, all: f64, spent: &[Spent]) -> std::fmt::Result {
    let kernels = by_kernel(spent);
    writeln!(out, "{what}: {:.1} ms, {:.1} ms of it in kernels", 1e3 * all, 1e3 * kernels.iter().map(|k| k.2).sum::<f64>())?;
    for (name, count, time) in kernels {
        writeln!(out, "  {name:14} {count:6} x {:8.1} us = {:8.1} ms", 1e6 * time / count as f64, 1e3 * time)?;
    }
    Ok(())
}

/// What many passes took together.
#[derive(Clone, Debug, Default)]
pub struct Tally {
    time: Duration,
    /// Of each GPU.
    spent: Vec<Vec<Spent>>,
}
impl Tally {
    /// Adds what took `time`, and what each GPU did in it.
    pub fn add(&mut self, time: Duration, spent: Vec<Vec<Spent>>) {
        self.time += time;
        self.spent.resize_with(self.spent.len().max(spent.len()), Vec::new);
        for (all, new) in self.spent.iter_mut().zip(spent) {
            for s in new {
                s.record(all);
            }
        }
    }
    /// A few lines for each GPU, with the share of all time that everything had. Empty if nothing was measured.
    pub fn brief(&self, by: By) -> String {
        let (mut out, all) = (String::new(), self.time.as_secs_f64());
        if all > 0. {
            for (i, spent) in self.spent.iter().enumerate() {
                let _ = self.gpu(&mut out, by, i, all, spent);
            }
        }
        out
    }
    fn gpu(&self, out: &mut String, by: By, i: usize, all: f64, spent: &[Spent]) -> std::fmt::Result {
        let share = |s: f64| 100. * s / all;
        let of = |kind: Work| share(sum(spent, |s| s.kind == kind));
        // Several GPUs work side by side, so each has the whole time.
        let name = if self.spent.len() > 1 { format!("GPU {} of the list, ", i + 1) } else { String::new() };
        // Clocks of the CPU and the GPU may disagree a little.
        let rest = share(all - sum(spent, |_| true)).max(0.);
        writeln!(
            out,
            "  {name}{:.1} ms: {:.1}% kernels, {:.1}% copies, {:.1}% waits, {:.1}% idle, {rest:.1}% before and after the GPU",
            1e3 * all, of(Work::Kernel), of(Work::Copy), of(Work::Wait), of(Work::Idle)
        )?;
        let lines: Vec<_> = match by {
            By::Parts => by_part(spent).into_iter().map(|(p, s)| (named(p), s)).collect(),
            By::Kernels => by_kernel(spent).into_iter().map(|(k, _, s)| (k, s)).collect(),
        };
        for (name, seconds) in lines.into_iter().filter(|l| l.1 > 0.) {
            writeln!(out, "    {name:32} {:9.1} ms {:5.1}%", 1e3 * seconds, share(seconds))?;
        }
        Ok(())
    }
}

#[test]
fn passes_add_up() {
    let of = |part, name, kind, seconds| Spent { part, name, kind, count: 1, seconds, bytes: 0 };
    let mut t = Tally::default();
    assert_eq!(t.brief(By::Parts), "");
    let pass = || vec![vec![
        of("", "copy", Work::Copy, 0.05),
        of("experts", "product", Work::Kernel, 0.2),
        of("output", "product", Work::Kernel, 0.1),
        of("experts", "upload", Work::Beside, 9.),
        of("experts", "nothing queued", Work::Idle, 0.05),
    ]];
    t.add(Duration::from_millis(500), pass());
    t.add(Duration::from_millis(500), pass());
    let head = "  1000.0 ms: 60.0% kernels, 10.0% copies, 0.0% waits, 10.0% idle, 20.0% before and after the GPU\n";
    let line = |name: &str, ms: f64| format!("    {name:32} {ms:9.1} ms {:5.1}%\n", ms / 10.);
    assert_eq!(t.brief(By::Parts), [head.into(), line("experts", 500.), line("output", 200.), line("other", 100.)].concat());
    assert_eq!(t.brief(By::Kernels), [head.into(), line("product", 600.)].concat());
    t.add(Duration::ZERO, vec![vec![], vec![of("experts", "product", Work::Kernel, 0.5)]]);
    assert!(t.brief(By::Parts).contains("  GPU 2 of the list, 1000.0 ms: 50.0% kernels"));
}
