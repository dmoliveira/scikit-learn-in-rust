//! A shared Cargo target can supply another checkout's executable when
//! source mtimes predate its build. Compare contents, not paths or dates.
use sha2::{Digest, Sha256};
use std::{fs, io, path::Path};

pub fn digest(tools: &Path) -> io::Result<[u8; 32]> {
    let mut hash = Sha256::new();
    hash.update(Sha256::digest(fs::read(tools.join("Cargo.toml"))?));
    add_sources(&mut hash, tools, Path::new("src"))?;
    Ok(hash.finalize().into())
}

fn add_sources(hash: &mut Sha256, tools: &Path, dir: &Path) -> io::Result<()> {
    let mut entries = fs::read_dir(tools.join(dir))?.collect::<io::Result<Vec<_>>>()?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = dir.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            add_sources(hash, tools, &path)?;
        } else if matches!(
            path.extension().and_then(|s| s.to_str()),
            Some("rs" | "html")
        ) {
            // Include the relative name and file boundaries, even for empty files.
            hash.update(path.as_os_str().as_encoded_bytes());
            hash.update([0]);
            hash.update(Sha256::digest(fs::read(entry.path())?));
        }
    }
    Ok(())
}
