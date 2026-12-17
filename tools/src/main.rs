//! Native project commands. The library does not depend on this workspace member.
use anyhow::{Context, Result, bail, ensure};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::LazyLock,
};

mod catalog;
mod chrome;
mod notebooks;
mod playbook;
mod profile_summary;
mod release_notes;
mod reliability;
mod site;
mod source;
mod terrain;

const HELP: &str = "\
Usage: cargo xtask <command>

  catalog [--write]                 Compile imports and check or refresh the inventory
  api-gaps [FAMILY]                 Summarize pinned Python parameter and output-name gaps
  ci-openblas                       Install OpenBLAS from the Ubuntu runner's signed archive
  site                              Stage Rust documentation and the Three.js playbook
  serve [PORT]                      Preview target/site on loopback (default 8000)
  lessons                           Run Rust lessons and check the interactive viewer
  notebooks [--write]               Run Rust notebooks and check or refresh saved charts
  live                              Compare the published playbook with this checkout
  figures [--write] [ID ...]        Export PNGs and WebP previews from the staged lab
  cover [--write]                   Render the README banner from the staged playbook
  terrain [--write]                 Check or render the initial wireframe SVG
  reliability [--write]             Check or refresh learner evidence dashboard
  release-notes                     Prepare GitHub release notes for the workspace version
  proofs                            Build Lean proofs, check the dashboard and priority map
  dataset list                      Show opt-in benchmark datasets and integrity pins
  dataset fetch|verify NAME         Download a dataset or check local files offline
  dataset import NAME ARCHIVE       Verify and cache a local single-file dataset
  movie-ranking [OPTIONS]           Rank future likes against the full cached MovieLens catalogue
  permutation [OPTIONS]             Measure or check grouped shuffles on cached Adult data
  masked-nmf [OPTIONS]              Check or rerun the missing-rating study on cached MovieLens
  rotations [OPTIONS]               Replay axis and oblique tree cuts before and after a rotation
  intervals [OPTIONS]               Check 90% coverage by group and replay delayed answers
  resume [OPTIONS]                  Interrupt a search, restart it or verify the saved scores
  notebook-check [BOOK]             Independently replay one or all staged notebook tables
  reference [TEST]                  Check Rust predictions against pinned scikit-learn
  profile-summary FILE...           Check matched worker reports and print timing and RSS tables
  weight-repeat PAIRS WORKER OUT    Repeat a matched weight schedule with one frozen executable
  weight-repeat --check PAIRS AA BB Compare both saved controls with their source schedule
  impute-repeat PAIRS WORKER OUT    Repeat six imputation layouts with one frozen executable
  impute-repeat --check             Check both archived runners, both schedules and the decision
  impute-repeat --check PAIRS AA BB Compare a fresh schedule against both controls
  query-repeat PAIRS DRIVER LIB OUT Replay dense queries with one installed extension
  query-repeat --check              Verify the mixed and all-absent query archives
  query-repeat --check PAIRS AA BB  Check both extension controls against the original run
  dictionary-repeat PAIRS DRIVER LIB OUT  Replay dictionary fits and queries on one wheel
  dictionary-repeat --check               Verify archived dictionary fits and queries
  dictionary-repeat --check PAIRS AA BB   Compare both dictionary controls and the original
  curve-summary [--rss] FILE...     Replay matched workloads and show when prediction repays fit
  impute-summary [FILE...]          Check sparse imputation buffers, timings and memory offline
  dbscan-summary [--gap] [FILE...]  Replay signed graphs; --gap checks the two-host follow-up
  centroid-summary [FILE...]        Rebuild document means and check fit vs prediction costs
  centroid-summary --grid [--details] [FILE|DIR ...]
                                   Check sparse predictions, fallbacks and same-build controls
  forest-replay [QUERY]             Check the archived housing forests and trace a test row
  profile-hdbscan [OPTIONS]          Compare HDBSCAN on five blobs and outliers; --scaling for 1–4k rows
  profile-histogram [OPTIONS]        Compare histogram fits and predictions on cached Adult and Bike
  profile-neighbors                 Time exact distance, selection and voting on digits and MNIST
  profile-mlp [OPTIONS]              Compare ordered MLP training on cached MNIST or Fashion-MNIST
  profile-pca [OPTIONS]              Measure centered CSR PCA on the cached Reuters RCV1 split
  profile-extrema --check            Replay the archived MinMaxScaler layout comparisons
  profile-extrema [--packed] NEW_DIR Measure the layout change or its packed clipping follow-up
  profile-robust --check             Replay RobustScaler fits and independent query controls
  profile-robust [--packed] NEW_DIR  Compare shared ranks or one-pass packed queries
  profile-scaling [OPTIONS]          Check held-out sensor reconstruction with new or reused storage
  profile-stacking [OPTIONS]         Measure native stacking on the cached YearPredictionMSD split
  streams bench                     Compare short offline sensor and drift trials
  streams decisions [--rehearsal]   Replay a forecast pilot or a synthetic 36-day study
  streams --help                    Capture public feeds or inspect longer experiments
  benchmark [--rows N] [--repeats N]  Time native scaling, ridge and Gaussian KDE
  benchmark all [OPTIONS]           Compare native Rust with Python scikit-learn
  benchmark CASE [OPTIONS]          Run a single comparison (see benchmark --help)";

fn cargo() -> Command {
    Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
}

// Cargo can reuse the same executable across worktrees. A path captured
// at compile time may still exist and silently check the wrong revision.
fn root() -> Result<&'static Path> {
    static ROOT: LazyLock<Result<PathBuf>> = LazyLock::new(|| {
        // Honor Cargo's runtime selection, including --manifest-path from
        // another checkout. A directly invoked binary starts at the caller.
        let start = env::var_os("CARGO_MANIFEST_DIR")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute() && p.ends_with("tools"))
            .map(Ok)
            .unwrap_or_else(env::current_dir)?;
        let root = start
            .ancestors()
            .find(|p| p.join("Cargo.toml").is_file() && p.join("tools/Cargo.toml").is_file())
            .context("run xtask from a project checkout")?
            .canonicalize()?;
        // The Rust test harness bypasses main(). Check once here so that a
        // reused test binary cannot silently inspect another revision's data.
        ensure!(
            source::digest(&root.join("tools")).context("reading xtask sources")?
                == *include_bytes!(concat!(env!("OUT_DIR"), "/source.sha256")),
            "xtask was built from different sources. Rebuild with a fresh CARGO_TARGET_DIR \
             and a separate CARGO_BUILD_BUILD_DIR if configured."
        );
        Ok(root)
    });
    ROOT.as_deref().map_err(anyhow::Error::msg)
}

fn run(command: &mut Command) -> Result<()> {
    let status = command
        .status()
        .with_context(|| format!("starting {command:?}"))?;
    ensure!(status.success(), "{command:?} failed: {status}");
    Ok(())
}

// The hosted Ubuntu image also adds unrelated vendor package feeds. Use
// the distribution's own mirrors and keyring for both APT operations.
fn ci_openblas() -> Result<()> {
    let sources = "/etc/apt/sources.list.d/ubuntu.sources";
    ensure!(Path::new(sources).is_file(), "missing {sources}");
    let apt = || {
        let mut cmd = Command::new("sudo");
        cmd.args(["-n", "apt-get"])
            .args(["-o", &format!("Dir::Etc::sourcelist={sources}")])
            .args(["-o", "Dir::Etc::sourceparts=-"])
            .args(["-o", "APT::Get::List-Cleanup=false"])
            .args(["-o", "Acquire::Retries=3"])
            .args(["-o", "Acquire::http::Timeout=20"])
            .args(["-o", "Acquire::https::Timeout=20"]);
        cmd
    };
    run(apt().args(["update", "--error-on=any", "-qq"]))?;
    run(apt().args([
        "install",
        "-y",
        "--no-install-recommends",
        "libopenblas-dev",
    ]))
}

fn project(name: &str, dependency: &str) -> Result<tempfile::TempDir> {
    let dir = tempfile::Builder::new()
        .prefix("xtask-")
        .tempdir_in("target")?;
    fs::write(
        dir.path().join("Cargo.toml"),
        format!(
            r#"[workspace]
[package]
name="{name}"
version="0.0.0"
edition="2024"
[dependencies]
{dependency}
"#
        ),
    )?;
    fs::copy("Cargo.lock", dir.path().join("Cargo.lock"))?;
    fs::create_dir(dir.path().join("src"))?;
    Ok(dir)
}

// Compile as a downstream crate: a private item or an accidental dependency
// on the bindings will fail here even if the main workspace compiles.
fn external(source: &str, full: bool, test: bool) -> Result<()> {
    let features = if full { "[\"full\"]" } else { "[]" };
    let dir = project(
        "playbook_check",
        &format!(r#"scikit-learn-in-rust={{path="../..",features={features}}}"#),
    )?;
    fs::write(dir.path().join("src/lib.rs"), source)?;
    let mut cmd = cargo();
    cmd.current_dir(dir.path()).args([
        if test { "test" } else { "check" },
        "--quiet",
        "--lib",
        "--offline",
        "--target-dir",
        "..",
    ]);
    run(&mut cmd)
}

fn main() -> Result<()> {
    env::set_current_dir(root()?)?;
    fs::create_dir_all("target")?;
    let args: Vec<_> = env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        [] | ["help" | "--help" | "-h"] => {
            println!("{HELP}");
            Ok(())
        }
        ["ci-openblas"] => ci_openblas(),
        ["catalog"] => catalog::check(false),
        ["catalog", "--write"] => catalog::check(true),
        ["api-gaps"] => catalog::gaps(None),
        ["api-gaps", family] => catalog::gaps(Some(family)),
        ["terrain"] | ["terrain", "--write"] => terrain::render(args.len() == 2),
        ["reliability"] | ["reliability", "--write"] => reliability::check(args.len() == 2),
        ["release-notes"] => release_notes::write(),
        ["proofs"] => {
            run(Command::new("lake").arg("build"))?;
            reliability::check(false)
        }
        ["lessons"] => playbook::lessons(),
        ["notebooks"] | ["notebooks", "--write"] => {
            // Cache core dependencies before running the offline cell project.
            run(cargo().args(["check", "--quiet", "--locked", "-p", "sklearn_notebooks"]))?;
            notebooks::build(Path::new("target/notebooks"), args.len() == 2)
        }
        ["live"] => playbook::live(),
        ["cover"] | ["cover", "--write"] => playbook::cover(args.len() == 2),
        ["figures", "--write", ids @ ..] => playbook::figures(ids, true),
        ["figures", ids @ ..] => playbook::figures(ids, false),
        ["site"] => site::stage(),
        ["profile-extrema", "--check"] => {
            print!("{}", profile_summary::extrema::archive()?);
            Ok(())
        }
        ["profile-extrema", dir] if !dir.starts_with('-') => {
            profile_summary::extrema::run(dir, false)
        }
        ["profile-extrema", "--packed", dir] if !dir.starts_with('-') => {
            profile_summary::extrema::run(dir, true)
        }
        ["profile-robust", "--check"] => {
            print!("{}", profile_summary::robust::archive()?);
            Ok(())
        }
        ["profile-robust", dir] if !dir.starts_with('-') => {
            profile_summary::robust::run(dir, false)
        }
        ["profile-robust", "--packed", dir] if !dir.starts_with('-') => {
            profile_summary::robust::run(dir, true)
        }
        ["profile-summary", paths @ ..] => profile_summary::show(paths),
        ["weight-repeat", args @ ..] => profile_summary::Study::Weights.run(args),
        ["impute-repeat", args @ ..] => profile_summary::Study::Impute.run(args),
        ["query-repeat", args @ ..] => profile_summary::Study::Query.run(args),
        ["dictionary-repeat", args @ ..] => profile_summary::Study::Dictionary.run(args),
        ["curve-summary", paths @ ..] => profile_summary::curves::show(paths),
        ["impute-summary", paths @ ..] => profile_summary::impute::show(paths),
        ["dbscan-summary", paths @ ..] => profile_summary::dbscan::show(paths),
        ["centroid-summary", paths @ ..] => profile_summary::centroid::show(paths),
        ["serve"] | ["serve", _] => {
            let port = args.get(1).map_or(Ok(8000), |s| s.parse::<u16>())?;
            println!("Preview: {}", site::serve(port)?);
            loop {
                std::thread::park();
            }
        }
        [
            "profile-stacking" | "profile-scaling" | "profile-mlp" | "profile-pca"
            | "profile-histogram" | "profile-hdbscan",
            ..,
        ]
        | [
            "dataset" | "streams" | "movie-ranking" | "permutation" | "notebook-check"
            | "masked-nmf" | "rotations" | "intervals" | "resume",
            ..,
        ]
        | ["reference"]
        | ["reference", _]
        | ["profile-neighbors" | "forest-replay"]
        | ["forest-replay", _] => paired(&args),
        ["benchmark", "all", flags @ ..] => paired(flags),
        ["benchmark", mode, ..] if !mode.starts_with('-') || matches!(*mode, "--help" | "-h") => {
            paired(&args[1..])
        }
        ["benchmark", flags @ ..] => run(cargo()
            .args([
                "run",
                "--release",
                "--quiet",
                "--locked",
                "--example",
                "benchmark",
                "--",
            ])
            .args(flags)),
        _ => bail!("invalid arguments\n{HELP}"),
    }
}

fn paired(flags: &[&str]) -> Result<()> {
    run(cargo()
        .args([
            "run",
            "--quiet",
            "--release",
            "--locked",
            "--package",
            "sklearn-bench",
            "--bin",
            "sklearn-bench",
            "--",
        ])
        .args(flags))
}
