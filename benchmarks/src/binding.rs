//! Import an isolated package with either a frozen wrapper or a frozen
//! extension. Hash the files shared by the two sides of the comparison.
use crate::{builds::hex, packages};
use anyhow::{Result, ensure};
use pyo3::prelude::*;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
};

// A library-sized allocation can be reused by fit and change the RSS
// baseline of a later operation. Hash exactly the bytes being installed
// with the same bounded buffer for both sides of the comparison.
fn install(extension: &Path, package: &Path, hash: &mut Sha256) -> Result<()> {
    let mut input = File::open(extension)?;
    let mut output = File::create_new(package.join(if cfg!(windows) {
        "_native.pyd"
    } else {
        "_native.so"
    }))?;
    let mut buffer = [0; 64 * 1024];
    loop {
        let n = input.read(&mut buffer)?;
        if n == 0 {
            return Ok(());
        }
        hash.update(&buffer[..n]);
        output.write_all(&buffer[..n])?;
    }
}

pub fn with_module<T>(
    extension: &Path,
    module: &str,
    wrapper: &[u8],
    run: impl FnOnce(Python<'_>, Bound<'_, PyModule>, String) -> Result<T>,
) -> Result<T> {
    with_package(extension, Some((module, wrapper)), None, run)
}

pub fn with_extension<T>(
    extension: &Path,
    expected_sha256: &str,
    run: impl FnOnce(Python<'_>, Bound<'_, PyModule>, String) -> Result<T>,
) -> Result<T> {
    with_package(extension, None, Some(expected_sha256), run)
}

/// When the private extension signature changes, the matching wrapper
/// must come from the same wheel. Keep all other modules shared.
pub fn with_sibling_module<T>(
    extension: &Path,
    expected_sha256: &str,
    module: &str,
    run: impl FnOnce(Python<'_>, Bound<'_, PyModule>, String, String) -> Result<T>,
) -> Result<T> {
    let wrapper = fs::read(extension.with_file_name(module))?;
    let wrapper_sha256 = hex(Sha256::new().chain_update(&wrapper));
    with_package(
        extension,
        Some((module, &wrapper)),
        Some(expected_sha256),
        |py, lib, shared| run(py, lib, shared, wrapper_sha256),
    )
}

fn with_package<T>(
    extension: &Path,
    replacement: Option<(&str, &[u8])>,
    expected_sha256: Option<&str>,
    run: impl FnOnce(Python<'_>, Bound<'_, PyModule>, String) -> Result<T>,
) -> Result<T> {
    let root = tempfile::tempdir_in("target")?;
    let package = root.path().canonicalize()?.join("sklearn_rust");
    fs::create_dir(&package)?;
    let mut shared = Sha256::new();
    let mut sources = fs::read_dir("python/sklearn_rust")?.collect::<std::io::Result<Vec<_>>>()?;
    sources.sort_by_key(|s| s.file_name());
    for source in sources {
        let name = source.file_name();
        if !source.path().extension().is_some_and(|ext| ext == "py")
            || replacement.is_some_and(|(module, _)| name == module)
        {
            continue;
        }
        let bytes = fs::read(source.path())?;
        shared.update(name.as_encoded_bytes());
        shared.update(&bytes);
        fs::write(package.join(name), bytes)?;
    }
    if let Some((module, wrapper)) = replacement {
        fs::write(package.join(module), wrapper)?;
    }
    if let Some(expected) = expected_sha256 {
        let mut library = Sha256::new();
        install(extension, &package, &mut library)?;
        ensure!(hex(library) == expected, "extension changed before import");
    } else {
        install(extension, &package, &mut shared)?;
    }
    Python::initialize();
    Python::attach(|py| {
        let path = py.import("sys")?.getattr("path")?;
        for dir in [packages(), root.path().to_owned()] {
            path.call_method1("insert", (0, dir.canonicalize()?.to_string_lossy()))?;
        }
        let lib = py.import("sklearn_rust")?;
        ensure!(
            lib.getattr("__file__")?
                .extract::<PathBuf>()?
                .starts_with(&package)
        );
        run(py, lib, hex(shared))
    })
}
