//! Where the program keeps its own files, and taking over what an installation under the old name left.
use std::path::{Path, PathBuf};
use std::sync::Once;

const NAME: &str = "passivator";
const OLD_NAME: &str = "rusting_strata";
/// Larger files (models) are linked, not copied: both names then share the one file.
const LINK_ABOVE: u64 = 64 << 20;

/// The first of `vars` that is set and not empty (`%LOCALAPPDATA%` on Windows), else `fallback` in the home folder.
fn root(var: &str, fallback: &str) -> PathBuf {
    let env = |k| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    env(var)
        .or_else(|| env("LOCALAPPDATA"))
        .unwrap_or_else(|| env("HOME").unwrap_or_default().join(fallback))
}

/// Expert profiles and prompt n-grams.
pub fn cache() -> PathBuf {
    static ONCE: Once = Once::new();
    ours(root("XDG_CACHE_HOME", ".cache"), &ONCE)
}

/// The default models folder and the usage totals.
pub fn data() -> PathBuf {
    static ONCE: Once = Once::new();
    ours(root("XDG_DATA_HOME", ".local/share"), &ONCE)
}

/// The learned expert usage.
pub fn state() -> PathBuf {
    static ONCE: Once = Once::new();
    ours(root("XDG_STATE_HOME", ".local/state"), &ONCE)
}

fn ours(root: PathBuf, once: &Once) -> PathBuf {
    let new = root.join(NAME);
    once.call_once(|| match adopt(&root.join(OLD_NAME), &new) {
        Ok(true) => eprintln!(
            "copied the files of {} to {}",
            root.join(OLD_NAME).display(),
            new.display()
        ),
        Ok(false) => {}
        Err(e) => eprintln!(
            "could not copy the files of {}: {e}",
            root.join(OLD_NAME).display()
        ),
    });
    new
}

/// Fills `new` from `old` when only `old` exists. `old` stays as it is. Compiled kernels are left behind, as they
/// belong to the old kernels, and so are the files of the chat page, which is gone.
fn adopt(old: &Path, new: &Path) -> std::io::Result<bool> {
    if new.exists() || !old.is_dir() {
        return Ok(false);
    }
    let part = new.with_file_name(format!("{NAME}.part-{}", std::process::id()));
    let done = copy(old, &part, true).and_then(|_| std::fs::rename(&part, new));
    if done.is_err() {
        let _ = std::fs::remove_dir_all(&part);
        // Another process may have been faster.
        if new.exists() {
            return Ok(false);
        }
    }
    done.map(|_| true)
}

fn copy(from: &Path, to: &Path, top: bool) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        let name = e.file_name().to_string_lossy().into_owned();
        let (path, meta) = (e.path(), std::fs::metadata(e.path())?);
        if top
            && matches!(
                name.as_str(),
                "chats" | "projects" | "workspaces" | "mcp.json"
            )
            || name.ends_with(".cubin")
            || name.ends_with(".lock")
        {
            continue;
        }
        let new = to.join(
            name.strip_prefix("strata-")
                .map_or_else(|| name.clone(), |rest| format!("{NAME}-{rest}")),
        );
        if meta.is_dir() {
            copy(&path, &new, false)?;
        } else if meta.len() > LINK_ABOVE {
            std::fs::hard_link(&path, &new)?;
        } else {
            std::fs::copy(&path, &new)?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn old_files_are_taken_over_once() {
    let d = std::env::temp_dir().join(format!("passivator-dirs-{}", std::process::id()));
    let (old, new) = (d.join(OLD_NAME), d.join(NAME));
    std::fs::create_dir_all(old.join("models/a")).unwrap();
    std::fs::create_dir_all(old.join("chats")).unwrap();
    for f in [
        "strata-Q-8B.json",
        "profile.f32",
        "k.cubin",
        "models/a/m.gguf",
        "chats/1.json",
    ] {
        std::fs::write(old.join(f), f).unwrap();
    }
    assert!(adopt(&old, &new).unwrap());
    assert_eq!(
        std::fs::read_to_string(new.join("passivator-Q-8B.json")).unwrap(),
        "strata-Q-8B.json"
    );
    assert!(new.join("profile.f32").is_file() && new.join("models/a/m.gguf").is_file());
    assert!(!new.join("k.cubin").exists() && !new.join("chats").exists());
    // The old folder is untouched, and a second start copies nothing over newer files.
    assert!(old.join("strata-Q-8B.json").is_file() && old.join("k.cubin").is_file());
    std::fs::write(new.join("profile.f32"), "newer").unwrap();
    assert!(!adopt(&old, &new).unwrap());
    assert_eq!(
        std::fs::read_to_string(new.join("profile.f32")).unwrap(),
        "newer"
    );
    std::fs::remove_dir_all(&d).unwrap();
}
