//! Export immutable source trees without switching the caller's checkout.
//! Every revision uses the same example, paired runner and clock.
use super::{hex, render, worker_hashes};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const EXAMPLE: &str = "benchmarks/examples/extrema.rs";
const AFFINE: &str = "baa874659231b50f3d2f73e828dd5df1c4c547899d2adb43bed79b80887ccb2d";

pub(super) struct Study {
    pub label: &'static str,
    pub revisions: [&'static str; 2],
    pub scalers: [&'static str; 2],
    changes: &'static [u8],
}

pub(super) const LAYOUT: Study = Study {
    label: "MinMaxScaler layouts",
    revisions: [
        "7947be428c621926291adf25a0a84bc769539bfe",
        "c1db66d764d7c43c3a1217ee80d71d83ed93a7cd",
    ],
    scalers: [
        "b9f7f8bf8d26c69fd8b88818aa4853a73a8982c1cf10048bc29f7baeccf9cc7b",
        AFFINE,
    ],
    changes: b"src/preprocessing/scaling.rs\nsrc/preprocessing/scaling/checkpoint.rs\n",
};

pub(super) const PACKED: Study = Study {
    label: "MinMaxScaler packed row clipping",
    revisions: [
        "b0720b1afdc14a4b7d343fdb69a41fa6c3595946",
        "9f7941d9a504f4d069e253b6c836d46f716265f7",
    ],
    scalers: [
        AFFINE,
        "ca42283c77d1e356366e289ee98eb6fc77f5564606f92d0dc6d05eb288ecc90b",
    ],
    changes: b"src/preprocessing/scaling.rs\n",
};

const RECORDINGS: &[(&Study, &str, &str)] = &[
    (
        &LAYOUT,
        "linux",
        "3180438dc9796db0f2fd40100409a2dd5db638f5b34cf7896d58b61ec617f2d6",
    ),
    (
        &LAYOUT,
        "macos",
        "79d1c1703d4357addf5f9453e100d2132c6a130d168dcea14fb0501fb43bd478",
    ),
    (
        &LAYOUT,
        "m5",
        "d5a935dcc65920cac0f173cc837501138f2cc658df0c4f9676d63a79641aadc4",
    ),
    (
        &PACKED,
        "packed-linux",
        "3adefb018c344d83b44f99f64d0ae95cb04e8d17e310bb1389b0da852c0cbdd8",
    ),
    (
        &PACKED,
        "packed-macos",
        "73daf2b5713e5cb79c16b6e89aa5707ef756a641ad059a7870695b75f93d596b",
    ),
    (
        &PACKED,
        "packed-m5",
        "dabacfeb8f9dd0e421e03b958ab5dc23535dcfa3bca73f4ab2fe72e9bf4e5bb8",
    ),
];

// The archived pair pins all samples and executables in seed order.
// A fresh pair can change both binaries but must keep them across seeds.
fn pair(
    study: &Study,
    prefix: &str,
    files: [&[u8]; 2],
    frozen: Option<[&str; 2]>,
) -> Result<String> {
    let [a, b]: [Value; 2] = [
        serde_json::from_slice(files[0])?,
        serde_json::from_slice(files[1])?,
    ];
    let hashes = worker_hashes(&a)?;
    ensure!(
        a["order_seed"] == 497
            && b["order_seed"] == 167
            && a["host"] == b["host"]
            && frozen.is_none_or(|workers| workers == hashes)
            && worker_hashes(&b)? == hashes,
        "expected seeds 497 and 167 on the same host and frozen binaries"
    );
    Ok(format!(
        "## {prefix}-497.json\n\n{}\n## {prefix}-167.json\n\n{}\n",
        render(&a, study)?,
        render(&b, study)?
    ))
}

fn recorded(study: &Study, host: &str, digest: &str) -> Result<String> {
    let root = crate::root()?.join("docs/profiles");
    let read = |seed| fs::read(root.join(format!("extrema-{host}-{seed}.json")));
    let (a, b) = (read(497)?, read(167)?);
    ensure!(
        hex(Sha256::new().chain_update(&a).chain_update(&b)) == digest,
        "changed {host} recordings"
    );
    pair(study, &format!("extrema-{host}"), [&a, &b], None)
}

pub fn archive() -> Result<String> {
    let mut results = String::new();
    for &(study, host, digest) in RECORDINGS {
        results.push_str(&recorded(study, host, digest)?);
    }
    Ok(results)
}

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

fn freeze(dir: &Path, name: &str, revision: &str) -> Result<PathBuf> {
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
    if !tree.path().join(EXAMPLE).exists() {
        fs::copy(EXAMPLE, tree.path().join(EXAMPLE))?;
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
                "extrema",
                "--",
                "--save-worker",
            ])
            .arg(&worker),
    )?;
    Ok(worker)
}

pub fn run(output: &str, packed: bool) -> Result<()> {
    let study = if packed { &PACKED } else { &LAYOUT };
    let [before, after] = study.revisions;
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
        changes == study.changes,
        "unexpected estimator or measurement changes"
    );
    fs::create_dir(output).context("choose a new directory for both workers and the reports")?;
    let dir = Path::new(output).canonicalize()?;
    let baseline = freeze(&dir, "baseline", before)?;
    let current = freeze(&dir, "current", after)?;
    let digest =
        |path: &Path| -> Result<String> { Ok(hex(Sha256::new().chain_update(fs::read(path)?))) };
    let hashes = [digest(&baseline)?, digest(&current)?];
    for (seed, rounds) in [("497", "10"), ("167", "12")] {
        let path = dir.join(format!("extrema-{seed}.json"));
        eprintln!("{rounds} rounds, seed {seed}");
        crate::run(
            Command::new(&current)
                .arg("--baseline")
                .arg(&baseline)
                .args([
                    "--threads",
                    "1",
                    "--order-seed",
                    seed,
                    "--rounds",
                    rounds,
                    "--repeats",
                    "7",
                    "--output",
                ])
                .arg(&path)
                .stdout(Stdio::null()),
        )?;
    }
    let (a, b) = (
        fs::read(dir.join("extrema-497.json"))?,
        fs::read(dir.join("extrema-167.json"))?,
    );
    println!(
        "{}",
        pair(
            study,
            "extrema",
            [&a, &b],
            Some(hashes.each_ref().map(String::as_str))
        )?
    );
    Ok(())
}
