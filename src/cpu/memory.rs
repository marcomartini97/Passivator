//! Host RAM availability helpers for sizing CPU weight caches.

/// Returns an estimate of currently available host RAM in bytes, if supported
/// by the platform.
pub fn available_ram() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        parse_meminfo_available(&text)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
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

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_available_ram_is_nonzero() {
        assert!(available_ram().is_some_and(|b| b > 0));
    }
}
