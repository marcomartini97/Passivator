//! Host RAM availability helpers for sizing CPU weight caches.

/// Returns an estimate of currently available host RAM in bytes, if supported
/// by the platform.
pub fn available_ram() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        parse_meminfo_available(&text)
    }
    #[cfg(windows)]
    {
        windows::status().map(|s| s.free)
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        None
    }
}

#[cfg(windows)]
#[allow(unsafe_code)] // One call of the system.
mod windows {
    /// `MEMORYSTATUSEX`
    #[repr(C)]
    #[derive(Default)]
    pub struct Status {
        size: u32,
        load: u32,
        pub total: u64,
        pub free: u64,
        rest: [u64; 5],
    }
    #[link(name = "kernel32", kind = "raw-dylib")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: &mut Status) -> i32;
    }
    /// RAM as the system sees it. The standard library has no way to ask.
    pub fn status() -> Option<Status> {
        let mut s = Status { size: size_of::<Status>() as u32, ..Default::default() };
        // SAFETY: `s` has the layout and the size that the call expects, and it only writes there.
        let done = unsafe { GlobalMemoryStatusEx(&mut s) } != 0;
        done.then_some(s)
    }
}

/// All RAM of the computer in bytes, if the platform says it.
pub fn total_ram() -> Option<u64> {
    #[cfg(windows)]
    return windows::status().map(|s| s.total);
    #[cfg(not(windows))]
    std::fs::read_to_string("/proc/meminfo").ok()?.lines().find_map(|line| line.strip_prefix("MemTotal:")).and_then(parse_kib_field)
}

/// Default memory budget for packed dense CPU weights: one quarter of
/// available host RAM (or 0 if unavailable).
pub fn default_pack_budget() -> usize {
    let avail = available_ram().unwrap_or(0);
    (avail / 4).min(usize::MAX as u64) as usize
}

/// Parses `MemAvailable` (falling back to `MemFree`) from `/proc/meminfo` text.
pub fn parse_meminfo_available(content: &str) -> Option<u64> {
    let mut mem_free: Option<u64> = None;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            return parse_kib_field(rest);
        }
        if let Some(rest) = line.strip_prefix("MemFree:") {
            mem_free = parse_kib_field(rest);
        }
    }
    mem_free
}

fn parse_kib_field(rest: &str) -> Option<u64> {
    let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
    kib.checked_mul(1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_memavailable_preferring_it_over_memfree() {
        let sample = "\
MemTotal:       32768000 kB
MemFree:         2000000 kB
MemAvailable:   16000000 kB
";
        assert_eq!(parse_meminfo_available(sample), Some(16_000_000 * 1024));
    }

    #[test]
    fn falls_back_to_memfree_when_memavailable_missing() {
        let sample = "\
MemTotal:       8000000 kB
MemFree:        1234567 kB
";
        assert_eq!(parse_meminfo_available(sample), Some(1_234_567 * 1024));
    }

    #[test]
    fn returns_none_on_invalid_input() {
        assert_eq!(parse_meminfo_available("unrelated: 123\n"), None);
    }

    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn the_system_says_how_much_ram_there_is() {
        let (free, all) = (available_ram().unwrap(), total_ram().unwrap());
        assert!(free > 0 && free <= all && all > 1 << 28, "{free} of {all}");
    }
}
