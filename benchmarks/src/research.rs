//! Opt-in reference runs. Keep the user's installed extension out of the
//! experiment, including when Cargo builds outside the checkout's target/.
use crate::{limit_threads, prepare, reference_env, run};
use anyhow::{Result, ensure};
use clap::Parser;
use sha2::{Digest, Sha256};
use sklearn_bench::{builds::hex, cache, interpreter};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

mod intervals;
mod masked;
mod resume;
mod rotations;
pub use intervals::intervals;
pub use masked::masked_nmf;
pub use resume::resume;
pub use rotations::rotations;

fn worker(mode: &str) -> Result<Command> {
    let needs_digits = matches!(mode, "rotations" | "check-rotations");
    let mut cmd = Command::new(prepare(needs_digits)?);
    reference_env(&mut cmd)?;
    limit_threads(&mut cmd, 1);
    cmd.env("PYTHONDONTWRITEBYTECODE", "1")
        .args(["__research", mode]);
    Ok(cmd)
}

#[derive(Parser)]
#[command(
    bin_name = "cargo xtask notebook-check",
    about = "Check staged charts against independent calculations. Run `cargo xtask notebooks` first."
)]
struct Notebooks {
    /// Notebook ID, e.g. ridge-cv. Omit to check every notebook.
    book: Option<String>,
    /// Replace the complete reference archive after committing the fixtures and checker.
    #[arg(long, conflicts_with = "book")]
    record: bool,
}

pub fn notebooks() -> Result<()> {
    let args = Notebooks::parse_from(env::args().skip(1));
    let staged = Path::new("target/notebooks");
    ensure!(staged.is_dir(), "run `cargo xtask notebooks` first");
    if let Some(id) = &args.book {
        ensure!(
            id.bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
                && staged.join(format!("{id}.json")).is_file(),
            "unknown or unstaged notebook: {id}"
        );
    }
    let mut cmd = worker("notebook-check")?;
    if let Some(id) = args.book {
        cmd.args(["--book", &id]);
    } else if args.record {
        cmd.arg("--record");
    }
    run(&mut cmd)
}

#[derive(Parser)]
#[command(
    bin_name = "cargo xtask permutation",
    about = "Measure the cost of shuffling age, its copy and a noise feature. Requires the verified Adult cache."
)]
struct Permutation {
    /// Save a new study to FILE instead of standard output.
    #[arg(long, value_name = "FILE")]
    output: Option<PathBuf>,
    /// Refit and check the historical control and each supplied report.
    #[arg(long, num_args = 1.., value_name = "FILE", conflicts_with = "output")]
    check: Vec<PathBuf>,
}

fn new_report(path: &Path) -> Result<()> {
    ensure!(
        !path.try_exists()?,
        "choose a new report file: {}",
        path.display()
    );
    Ok(())
}

pub fn permutation() -> Result<()> {
    let args = Permutation::parse_from(env::args().skip(1));
    if let Some(path) = &args.output {
        new_report(path)?;
    }
    for path in &args.check {
        ensure!(path.is_file(), "missing study: {}", path.display());
    }
    cache::ADULT.verify()?;
    if !args.check.is_empty() {
        return run(native_worker("check-permutation")?.args(args.check));
    }
    let mut cmd = native_worker("permutation")?;
    // The experiment verifies the cached files again just before loading them.
    cmd.env("SKLEARN_BENCH", env::current_exe()?);
    if let Some(path) = args.output {
        cmd.arg("--output").arg(path);
    }
    run(&mut cmd)
}

fn native_worker(mode: &str) -> Result<Command> {
    let mut cmd = worker(mode)?;
    // This library is loaded only by our embedded interpreter. Link it to
    // that same Python instead of switching PyO3 into wheel-building mode:
    // toggling that flag invalidates the other worker on every invocation.
    let mut cargo = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    cargo
        .env("PYO3_PYTHON", env::current_dir()?.join(interpreter()))
        .args([
            "build",
            "--quiet",
            "--release",
            "--locked",
            "-p",
            "sklearn-rust-python",
            "--lib",
        ]);
    run(&mut cargo)?;

    // Both release artifacts use the active Cargo target directory.
    let lib = env::current_exe()?.with_file_name(format!(
        "{}_native{}",
        env::consts::DLL_PREFIX,
        env::consts::DLL_SUFFIX
    ));
    let digest = hex(Sha256::new().chain_update(fs::read(&lib)?));
    cmd.arg(lib).arg(digest);
    Ok(cmd)
}
