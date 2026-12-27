//! One layer's work on several devices.

/// Runs each group on its device, all at once, and returns in device order, independent of completion order. One
/// device takes the direct path. Threads of their own, not `sys::parallel`'s: a driver call may block for long, and the
/// host's half of the layer needs those.
pub fn on_parts<P: Send, T: Sync, R: Send>(
    parts: &mut [P],
    groups: &std::collections::BTreeMap<usize, T>,
    run: impl Fn(&P, &T) -> R + Sync,
) -> Vec<R> {
    let run = &run;
    std::thread::scope(|s| {
        let mut jobs = parts
            .iter_mut()
            .enumerate()
            .filter_map(|(i, part)| Some((part, groups.get(&i)?)));
        let first = jobs.next();
        let rest: Vec<_> = jobs.map(|(p, g)| s.spawn(move || run(p, g))).collect();
        first
            .map(|(p, g)| run(p, g))
            .into_iter()
            .chain(
                rest.into_iter()
                    .map(|t| t.join().unwrap_or_else(|e| std::panic::resume_unwind(e))),
            )
            .collect()
    })
}

#[cfg(test)]
#[test]
fn split_devices_overlap_and_return_in_device_order() {
    use std::{
        collections::BTreeMap,
        sync::{Condvar, Mutex},
        time::Duration,
    };
    // A worker cannot return until the other has entered. Avoid depending on
    // wall-clock speed or the number of threads in the CPU matmul pool.
    let mut parts = [10, 20, 30];
    let jobs = BTreeMap::from([(2, 1), (0, 7)]);
    let entered = Mutex::new(0);
    let cv = Condvar::new();
    let out = on_parts(&mut parts, &jobs, |p, j| {
        let mut n = entered.lock().unwrap();
        *n += 1;
        cv.notify_all();
        let (n, _) = cv
            .wait_timeout_while(n, Duration::from_secs(3), |n| *n < 2)
            .unwrap();
        assert_eq!(*n, 2, "both cards should run at once");
        p + j
    });
    assert_eq!(out, [17, 31]);
    let one = BTreeMap::from([(1, 2)]);
    assert_eq!(on_parts(&mut parts, &one, |p, j| p * j), [40]);
}
