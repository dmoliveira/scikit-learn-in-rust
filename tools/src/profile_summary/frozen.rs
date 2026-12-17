//! Export immutable checkouts, build in separate directories and run two
//! schedules against the same pair of frozen native workers.
use super::{fingerprint::hex, worker_hashes};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

fn git(args: &[&str]) -> Result<Vec<u8>> {
    let output = Command::new("git")
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_EDITOR", "true")
        .env("GIT_NO_LAZY_FETCH", "1")
        .env("GIT_NO_REPLACE_OBJECTS", "1")
        .arg("--no-pager")
        .args(args)
        .output()?;
    ensure!(
        output.status.success(),
        "need local history for {args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(output.stdout)
}

fn freeze(dir: &Path, example: &str, name: &str, revision: &str) -> Result<PathBuf> {
    let worker = dir.join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
    let tree = tempfile::Builder::new().prefix(name).tempdir_in(dir)?;
    let source = git(&[
        "archive",
        "--format=tar",
        revision,
        "--",
        "Cargo.toml",
        "Cargo.lock",
        "src",
        "benchmarks/Cargo.toml",
        "benchmarks/src",
        "benchmarks/examples",
        "benchmarks/fixtures",
        "bindings",
        "cli",
        "docs/svm.md",
        "examples",
        "notebooks/Cargo.toml",
        "notebooks/src",
        "tools",
    ])?;
    tar::Archive::new(source.as_slice()).unpack(tree.path())?;
    // The original MinMaxScaler study predates the example. Its replay
    // checks the injected source digest as well as all measured answers.
    let path = "benchmarks/examples/extrema.rs";
    if example == "extrema" && !tree.path().join(path).exists() {
        fs::copy(path, tree.path().join(path))?;
    }
    let target = tree.path().join("target");
    eprintln!("Freezing {name} at {revision}");
    crate::run(
        crate::cargo()
            .current_dir(tree.path())
            .env("CARGO_INCREMENTAL", "0")
            .env("CARGO_TARGET_DIR", &target)
            .env("CARGO_BUILD_BUILD_DIR", target.join("build"))
            .args([
                "run",
                "--offline",
                "--quiet",
                "--release",
                "--locked",
                "-p",
                "sklearn-bench",
                "--example",
                example,
                "--",
                "--save-worker",
            ])
            .arg(&worker),
    )?;
    Ok(worker)
}

pub(super) struct Recordings {
    pub hashes: [String; 2],
    pub files: [Vec<u8>; 2],
}

/// Archived pairs have a pinned file digest. For a fresh pair, compare
/// both logs against hashes taken independently before the first launch.
pub(super) fn pair(
    prefix: &str,
    [a, b]: [&[u8]; 2],
    [first, second]: [u32; 2],
    frozen: Option<[&str; 2]>,
    render: impl Fn(&Value) -> Result<String>,
) -> Result<String> {
    let a: Value = serde_json::from_slice(a)?;
    let b: Value = serde_json::from_slice(b)?;
    let hashes = worker_hashes(&a)?;
    ensure!(
        a["order_seed"] == first
            && b["order_seed"] == second
            && a["host"] == b["host"]
            && frozen.is_none_or(|workers| workers == hashes)
            && worker_hashes(&b)? == hashes,
        "expected seeds {first} and {second} on the same host and frozen binaries"
    );
    Ok(format!(
        "## {prefix}-{first}.json\n\n{}\n## {prefix}-{second}.json\n\n{}\n",
        render(&a)?,
        render(&b)?
    ))
}

pub(super) fn archive(
    prefix: &str,
    seeds: [u32; 2],
    digest: &str,
    render: impl Fn(&Value) -> Result<String>,
) -> Result<String> {
    let root = crate::root()?.join("docs/profiles");
    let [a, b] = seeds.map(|seed| fs::read(root.join(format!("{prefix}-{seed}.json"))));
    let (a, b) = (a?, b?);
    ensure!(
        hex(Sha256::new().chain_update(&a).chain_update(&b)) == digest,
        "changed {prefix} recordings"
    );
    pair(prefix, [&a, &b], seeds, None, render)
}

pub(super) fn record(
    output: &str,
    example: &str,
    [before, after]: [&str; 2],
    expected: &[u8],
    seeds: [u32; 2],
) -> Result<Recordings> {
    let changes = git(&[
        "diff",
        "--no-ext-diff",
        "--name-only",
        before,
        after,
        "--",
        "Cargo.toml",
        "Cargo.lock",
        "src",
        "benchmarks/Cargo.toml",
        "benchmarks/src",
        "benchmarks/examples",
    ])?;
    ensure!(
        changes == expected,
        "unexpected estimator or measurement changes"
    );
    fs::create_dir(output).context("choose a new directory for both workers and the reports")?;
    let dir = Path::new(output).canonicalize()?;
    let baseline = freeze(&dir, example, "baseline", before)?;
    let current = freeze(&dir, example, "current", after)?;
    let digest =
        |path: &Path| -> Result<String> { Ok(hex(Sha256::new().chain_update(fs::read(path)?))) };
    let hashes = [digest(&baseline)?, digest(&current)?];
    let paths = seeds.map(|seed| dir.join(format!("{example}-{seed}.json")));
    for ((seed, rounds), path) in seeds.into_iter().zip(["10", "12"]).zip(&paths) {
        eprintln!("{rounds} rounds, seed {seed}");
        crate::run(
            Command::new(&current)
                .arg("--baseline")
                .arg(&baseline)
                .args([
                    "--threads",
                    "1",
                    "--order-seed",
                    &seed.to_string(),
                    "--rounds",
                    rounds,
                    "--repeats",
                    "7",
                    "--output",
                ])
                .arg(path)
                .stdout(Stdio::null()),
        )?;
    }
    Ok(Recordings {
        hashes,
        files: [fs::read(&paths[0])?, fs::read(&paths[1])?],
    })
}
