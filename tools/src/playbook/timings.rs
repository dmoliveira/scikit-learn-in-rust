//! Bind the raw timing downloads and the three layouts to one local manifest.
use super::{Browser, check_published_digest, sha256};
use anyhow::{Context, Result, ensure};
use std::{collections::BTreeSet, fs, path::Path};

#[derive(serde::Deserialize)]
struct Source {
    file: String,
    sha256: String,
}

fn sources(dir: &Path, manifest: &[u8]) -> Result<Vec<Source>> {
    let mut logs = BTreeSet::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("timing-") && name.ends_with(".txt") {
            logs.insert(name.into_owned());
        }
    }
    let sources: Vec<Source> = serde_json::from_slice(manifest).context("reading timings.json")?;
    ensure!(!sources.is_empty(), "empty timing archive");
    for Source { file, sha256: hash } in &sources {
        // Require each name exactly once, including logs omitted by a stale
        // manifest. Only read files from this directory.
        ensure!(
            logs.remove(file),
            "missing or repeated timing source: {file}"
        );
        let bytes = fs::read(dir.join(file)).with_context(|| format!("reading {file}"))?;
        ensure!(
            sha256(&bytes) == *hash,
            "stale SHA-256 for {file} in timings.json"
        );
    }
    ensure!(logs.is_empty(), "unlisted timing sources: {logs:?}");
    Ok(sources)
}

pub(super) fn check(browser: &mut Browser, dir: &Path) -> Result<String> {
    let manifest = fs::read(dir.join("timings.json"))?;
    let sources = sources(dir, &manifest)?;
    for source in &sources {
        check_published_digest(browser, &format!("streams/{}", source.file), &source.sha256)?;
    }
    println!(
        "Verified {} raw timing downloads against timings.json",
        sources.len()
    );
    Ok(sha256(&manifest))
}

#[test]
fn manifest_must_cover_every_raw_log_exactly_once() -> Result<()> {
    use serde_json::json;
    let archive = tempfile::tempdir()?;
    let dir = archive.path();
    let a = json!({"file":"timing-a.txt", "sha256":sha256(b"a")});
    let b = json!({"file":"timing-b.txt", "sha256":sha256(b"b")});
    fs::write(dir.join("timing-a.txt"), b"a")?;
    fs::write(dir.join("timing-b.txt"), b"b")?;
    let check = |data: serde_json::Value| sources(dir, &serde_json::to_vec(&data)?);
    check(json!([b, a]))?;
    assert!(check(json!([a])).is_err());
    assert!(check(json!([a, a, b])).is_err());
    fs::write(dir.join("timing-a.txt"), b"changed")?;
    assert!(check(json!([a, b])).is_err());
    fs::remove_file(dir.join("timing-a.txt"))?;
    assert!(check(json!([a, b])).is_err());
    Ok(())
}
