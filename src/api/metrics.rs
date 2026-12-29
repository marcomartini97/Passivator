//! Statistics of the server. Scrapes format a snapshot outside the lock.
use super::json::{J, obj};
use crate::{
    engine::{sched::Work, session::Counts},
    gpu::{Spent, profile::{By, Tally}},
};
use std::{
    fmt::Write,
    io,
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};

/// Time between two lines of `report`.
const EVERY: Duration = Duration::from_secs(5);

#[derive(Default, Clone)]
pub(super) struct Metrics(Arc<Mutex<State>>);
#[derive(Default, Clone)]
struct State {
    waiting: u64,
    running: u64,
    rejected: u64,
    /// Replies that were asked for and got a place in the queue.
    asked: u64,
    /// Those that began with known tokens, and these tokens.
    known: [u64; 2],
    drafts: Counts,
    /// All bytes of the GPU, and the free ones.
    card: [u64; 2],
    prompt: u64,
    generated: u64,
    success: [u64; 2],
    kv: f64,
    /// Of the passes for prompts and of those for replies.
    work: [Work; 2],
    /// Where the time went since the last line.
    spent: Tally,
    ttft: Histogram,
    gap: Histogram,
    queue: Histogram,
    inference: Histogram,
    prefill: Histogram,
    decode: Histogram,
    e2e: Histogram,
    per_token: Histogram,
    inputs: Histogram,
    outputs: Histogram,
    limits: Histogram,
}
const SECONDS: &[f64] = &[
    0.001, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1., 1.5, 2.,
    2.5, 3., 4., 5., 7.5, 10., 15., 20., 30., 40., 50., 60., 90., 120., 300., 600.,
];
const TOKENS: &[f64] = &[
    1., 2., 4., 8., 16., 32., 64., 128., 256., 512., 1024., 2048., 4096., 8192., 16384., 32768.,
    65536., 131072.,
];
#[derive(Clone)]
struct Histogram {
    bins: [u64; SECONDS.len() + 1],
    sum: f64,
}
impl Default for Histogram {
    fn default() -> Self {
        Self {
            bins: [0; SECONDS.len() + 1],
            sum: 0.,
        }
    }
}
impl Histogram {
    fn add(&mut self, value: f64, bounds: &[f64]) {
        self.bins[bounds.partition_point(|&b| b < value)] += 1;
        self.sum += value;
    }
    fn count(&self) -> u64 {
        self.bins.iter().sum()
    }
    fn duration(&mut self, end: Instant, start: Instant) {
        self.add((end - start).as_secs_f64(), SECONDS)
    }
    fn render(&self, out: &mut String, name: &str, labels: &str, bounds: &[f64]) {
        writeln!(out, "# TYPE vllm:{name} histogram").unwrap();
        let mut count = 0;
        for (bound, n) in bounds
            .iter()
            .map(ToString::to_string)
            .chain(std::iter::once("+Inf".into()))
            .zip(self.bins.iter())
        {
            count += n;
            writeln!(out, "vllm:{name}_bucket{{{labels},le=\"{bound}\"}} {count}").unwrap();
        }
        writeln!(
            out,
            "vllm:{name}_sum{{{labels}}} {}\nvllm:{name}_count{{{labels}}} {count}",
            self.sum
        )
        .unwrap();
    }
}
impl State {
    /// What happened since `old`, in a line. None if nothing did and nothing runs.
    fn line(&self, old: &Self) -> Option<String> {
        let done = |s: &Self| s.success.iter().sum::<u64>();
        let idle = self.running + self.waiting == 0;
        if idle && (old.running + old.waiting, self.work, self.rejected, done(self)) == (0, old.work, old.rejected, done(old)) {
            return None;
        }
        let mut out = format!("{} running, {} waiting, {} done", self.running, self.waiting, done(self));
        for (name, new, old) in [("reading", self.work[0], old.work[0]), ("writing", self.work[1], old.work[1])] {
            let (tokens, time) = (new.tokens - old.tokens, (new.time - old.time).as_secs_f64());
            if tokens > 0 && time > 0. {
                write!(out, " | {name} {:.1} tok/s", tokens as f64 / time).unwrap();
            }
        }
        if let Some(drafts) = self.drafts.since(&old.drafts) {
            write!(out, " | {drafts}").unwrap();
        }
        let first = self.ttft.count() - old.ttft.count();
        if first > 0 {
            write!(out, " | first token after {:.2} s", (self.ttft.sum - old.ttft.sum) / first as f64).unwrap();
        }
        if !idle {
            write!(out, " | context {:.0}% full", 100. * self.kv).unwrap();
        }
        if self.rejected > old.rejected {
            write!(out, " | {} rejected", self.rejected - old.rejected).unwrap();
        }
        Some(out)
    }
}
impl Metrics {
    /// Prints a line every few seconds from another thread, except while nothing happens. With `profile`, where
    /// the time went stands below it.
    pub fn report(self, profile: Option<By>) {
        thread::spawn(move || {
            let mut old = State::default();
            loop {
                thread::sleep(EVERY);
                let (new, spent) = {
                    let mut s = self.0.lock().unwrap();
                    let spent = std::mem::take(&mut s.spent);
                    (s.clone(), spent)
                };
                if let Some(line) = new.line(&old)
                    && io::Write::write_all(&mut io::stderr(), format!("{line}\n{}", profile.map_or(String::new(), |by| spent.brief(by))).as_bytes()).is_err()
                {
                    return;
                }
                old = new;
            }
        });
    }
    /// What the passes have done so far. `spent`: how long the latest one took, and what each GPU did in it.
    pub fn worked(&self, work: [Work; 2], drafts: Counts, spent: Option<(Duration, Vec<Vec<Spent>>)>) {
        let mut s = self.0.lock().unwrap();
        (s.work, s.drafts) = (work, drafts);
        if let Some((time, each)) = spent {
            s.spent.add(time, each);
        }
    }
    pub fn memory(&self, all: u64, free: u64) {
        self.0.lock().unwrap().card = [all, free];
    }
    pub fn card(&self) -> [u64; 2] {
        self.0.lock().unwrap().card
    }
    /// The counters that OECP names.
    pub fn oecp(&self, version: &str, drafts: bool) -> J {
        let s = self.0.lock().unwrap().clone();
        let us = |t: Duration| t.as_micros() as u64;
        let d = s.drafts;
        obj!("oecp_version"=>version,"mode"=>"native","spec_decode_active"=>drafts,"requests_total"=>s.asked,"prefill_tokens_total"=>s.work[0].tokens,"decode_tokens_total"=>s.generated,
            "spec"=>obj!("rounds"=>d.rounds,"offered"=>d.offered,"accepted"=>d.accepted,"verify_rows"=>d.rows,"draft_us_total"=>us(d.draft),"verify_us_total"=>us(d.check),"commit_us_total"=>us(d.commit)),
            "cache"=>obj!("prefix_hits"=>s.known[0],"prefix_tokens_reused"=>s.known[1],"state_exports"=>0u32,"state_imports"=>0u32))
    }
    /// A place in the queue for each of `n` replies. None when more than `most` would wait.
    pub fn enqueue(&self, n: usize, most: u64) -> Option<Vec<Ticket>> {
        let mut s = self.0.lock().unwrap();
        if s.waiting + n as u64 > most {
            s.rejected += 1;
            return None;
        }
        s.waiting += n as u64;
        s.asked += n as u64;
        let arrival = Instant::now();
        let one = |_| Ticket { metrics: self.clone(), arrival, started: None, first: None, last: arrival, tokens: 0 };
        Some((0..n).map(one).collect())
    }
    /// How full the memory for texts is, from 0 to 1.
    pub fn filled(&self, part: f64) {
        self.0.lock().unwrap().kv = part;
    }
    pub fn render(&self, model: &str) -> String {
        let s = self.0.lock().unwrap().clone();
        let model = model
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n");
        let labels = format!("model_name=\"{model}\",engine=\"0\"");
        let mut out = String::new();
        for (name, kind, value) in [
            ("num_requests_running", "gauge", s.running.to_string()),
            ("num_requests_waiting", "gauge", s.waiting.to_string()),
            ("kv_cache_usage_perc", "gauge", s.kv.to_string()),
            ("prompt_tokens_total", "counter", s.prompt.to_string()),
            (
                "generation_tokens_total",
                "counter",
                s.generated.to_string(),
            ),
            (
                "admission_rejections_total",
                "counter",
                s.rejected.to_string(),
            ),
        ] {
            writeln!(
                out,
                "# TYPE vllm:{name} {kind}\nvllm:{name}{{{labels}}} {value}"
            )
            .unwrap();
        }
        out.push_str("# TYPE vllm:request_success_total counter\n");
        for (reason, n) in ["length", "stop"].into_iter().zip(s.success) {
            writeln!(
                out,
                "vllm:request_success_total{{{labels},finished_reason=\"{reason}\"}} {n}"
            )
            .unwrap();
        }
        for (name, h) in [
            ("time_to_first_token_seconds", s.ttft),
            ("inter_token_latency_seconds", s.gap),
            ("request_queue_time_seconds", s.queue),
            ("request_inference_time_seconds", s.inference),
            ("request_prefill_time_seconds", s.prefill),
            ("request_decode_time_seconds", s.decode),
            ("e2e_request_latency_seconds", s.e2e),
            ("request_time_per_output_token_seconds", s.per_token),
        ] {
            h.render(&mut out, name, &labels, SECONDS);
        }
        for (name, h) in [
            ("request_prompt_tokens", s.inputs),
            ("request_generation_tokens", s.outputs),
            ("request_params_max_tokens", s.limits),
        ] {
            h.render(&mut out, name, &labels, TOKENS);
        }
        out
    }
}
/// One reply, from its arrival on.
pub(super) struct Ticket {
    metrics: Metrics,
    arrival: Instant,
    started: Option<Instant>,
    first: Option<Instant>,
    last: Instant,
    tokens: usize,
}
impl Ticket {
    /// `known`: tokens of the prompt that need not be read.
    pub fn start(&mut self, known: usize) {
        let mut s = self.metrics.0.lock().unwrap();
        s.waiting -= 1;
        s.running += 1;
        s.known[0] += u64::from(known > 0);
        s.known[1] += known as u64;
        self.started = Some(Instant::now());
    }
    /// A token of the reply to a prompt of `prompt` tokens.
    pub fn token(&mut self, prompt: usize) {
        let now = Instant::now();
        let mut s = self.metrics.0.lock().unwrap();
        s.generated += 1;
        self.tokens += 1;
        if self.first.is_none() {
            self.first = Some(now);
            s.prompt += prompt as u64;
            s.ttft.duration(now, self.arrival);
        } else {
            s.gap.duration(now, self.last);
        }
        self.last = now;
    }
    /// The reply is complete, with at most `limit` tokens.
    pub fn finish(self, prompt: usize, limit: usize, stopped: bool) {
        let (Some(start), Some(first)) = (self.started, self.first) else { return };
        let mut s = self.metrics.0.lock().unwrap();
        s.success[stopped as usize] += 1;
        s.inputs.add(prompt as f64, TOKENS);
        s.outputs.add(self.tokens as f64, TOKENS);
        s.limits.add(limit as f64, TOKENS);
        s.queue.duration(start, self.arrival);
        s.e2e.duration(self.last, self.arrival);
        s.inference.duration(self.last, start);
        s.prefill.duration(first, start);
        s.decode.duration(self.last, first);
        if self.tokens > 1 {
            s.per_token.add((self.last - first).as_secs_f64() / (self.tokens - 1) as f64, SECONDS);
        }
    }
}
impl Drop for Ticket {
    fn drop(&mut self) {
        let mut s = self.metrics.0.lock().unwrap();
        if self.started.is_some() {
            s.running -= 1;
        } else {
            s.waiting -= 1;
        }
    }
}

#[test]
fn live_and_abandoned_work() {
    let m = Metrics::default();
    let mut jobs = m.enqueue(2, 2).unwrap();
    assert!(m.enqueue(1, 2).is_none());
    let mut job = jobs.pop().unwrap();
    job.start(0);
    let count = || {
        let s = m.0.lock().unwrap();
        (s.running, s.waiting, s.rejected)
    };
    assert_eq!(count(), (1, 1, 1));
    drop(jobs);
    job.token(5);
    job.token(5);
    let tokens = {
        let s = m.0.lock().unwrap();
        (s.prompt, s.generated)
    };
    assert_eq!(tokens, (5, 2));
    drop(job);
    assert_eq!(count(), (0, 0, 1));
    assert_eq!(m.0.lock().unwrap().success, [0, 0]);
}
#[test]
fn lines_tell_what_is_new() {
    let m = Metrics::default();
    let now = || m.0.lock().unwrap().clone();
    let start = now();
    assert_eq!(start.line(&start), None);
    let mut job = m.enqueue(1, 1).unwrap().remove(0);
    assert_eq!(now().line(&start).unwrap(), "0 running, 1 waiting, 0 done | context 0% full");
    job.start(0);
    m.filled(0.25);
    let of = |tokens, ms| Work { tokens, time: Duration::from_millis(ms) };
    m.worked([of(300, 2000), of(0, 0)], Default::default(), None);
    let reading = now();
    assert_eq!(reading.line(&start).unwrap(), "1 running, 0 waiting, 0 done | reading 150.0 tok/s | context 25% full");
    job.token(300);
    m.worked([of(300, 2000), of(1, 100)], Counts { offered: 8, accepted: 6, ..Default::default() }, None);
    job.finish(300, 1, false);
    let end = now();
    let line = end.line(&reading).unwrap();
    assert!(line.starts_with("0 running, 0 waiting, 1 done | writing 10.0 tok/s | drafts 75% accepted (6 of 8 tokens) | first token after 0.0"), "{line}");
    assert_eq!(end.line(&end), None);
}
#[test]
fn cumulative_and_escaped() {
    let m = Metrics::default();
    let mut job = m.enqueue(1, 1).unwrap().remove(0);
    job.start(0);
    job.token(1);
    job.token(1);
    job.finish(1, 2, false);
    let body = m.render("a\"\\\n");
    assert!(body.contains(r#"model_name="a\"\\\n""#));
    let buckets: Vec<_> = body
        .lines()
        .filter(|l| l.starts_with("vllm:request_generation_tokens_bucket"))
        .map(|l| l.split_whitespace().last().unwrap())
        .collect();
    assert_eq!(buckets.len(), TOKENS.len() + 1);
    assert_eq!(buckets[0], "0");
    assert!(buckets[1..].iter().all(|n| *n == "1"));
}
