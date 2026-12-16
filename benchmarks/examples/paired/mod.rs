//! Native matched-build experiments. Each measurement is made by a fresh
//! process; by default case order and build order reverse on alternate rounds.
use anyhow::{Result, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
pub use sklearn_bench::builds::hex;
use sklearn_bench::builds::{Builds, hashes};
use std::{
    env,
    fs::File,
    io::{self, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

#[derive(clap::Args)]
pub struct Options {
    /// Rayon threads per worker.
    #[arg(long, default_value = "4")]
    threads: NonZeroUsize,
    /// Timed calls after a separate memory pass.
    #[arg(long, default_value = "7")]
    pub repeats: NonZeroUsize,
    /// Number of independent worker rounds.
    #[arg(long, default_value = "2")]
    rounds: NonZeroUsize,
    /// Shuffle cases per round and randomize which build starts each pair of rounds.
    #[arg(long)]
    order_seed: Option<u32>,
    #[command(flatten)]
    builds: Builds,
    /// Compare two native libraries using a single fixed worker executable.
    #[arg(skip)]
    pub extension: Option<PathBuf>,
}

pub fn worker<J: DeserializeOwned, T: Serialize>(run: fn(J) -> Result<T>) -> Result<bool> {
    if env::args().nth(1).as_deref() != Some("__worker") {
        return Ok(false);
    }
    let job = serde_json::from_reader(io::stdin().lock())?;
    serde_json::to_writer(io::stdout().lock(), &run(job)?)?;
    Ok(true)
}

fn trial<T: DeserializeOwned>(
    path: &Path,
    threads: NonZeroUsize,
    job: &impl Serialize,
) -> Result<T> {
    let mut child = Command::new(path)
        .arg("__worker")
        .env("RAYON_NUM_THREADS", threads.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    serde_json::to_writer(child.stdin.take().unwrap(), job)?;
    let out = child.wait_with_output()?;
    ensure!(out.status.success(), "{}: {}", path.display(), out.status);
    Ok(serde_json::from_slice(&out.stdout)?)
}

impl Options {
    pub fn run<J: Serialize, T: Serialize + DeserializeOwned>(
        &self,
        jobs: &[J],
        mut report: Value,
        mut check: impl FnMut(&str, usize, &J, &T) -> Result<()>,
    ) -> Result<()> {
        let runner = env::current_exe()?;
        let current = self.extension.as_ref().unwrap_or(&runner);
        let Some(builds) = self.builds.prepare_artifact(current.canonicalize()?)? else {
            return Ok(());
        };
        let runner_hash = || hashes(&[("runner", runner.clone())]);
        if self.extension.is_some() {
            report["runner_sha256"] = runner_hash()?[0]["sha256"].clone();
            report["artifact"] = json!("extension");
        }
        let before = hashes(&builds)?;
        if let [baseline, current] = before.as_slice() {
            ensure!(
                baseline["sha256"] != current["sha256"],
                "identical workers; rebuild one checkout or omit --baseline for repeatability"
            );
        }
        let mut runs = Vec::new();
        let mut cases: Vec<_> = jobs.iter().collect();
        let mut order: Vec<_> = builds.iter().zip(&before).collect();
        let mut rng = self.order_seed.map(|seed| {
            report["order_seed"] = json!(seed);
            StdRng::seed_from_u64(seed.into())
        });
        for round in 1..=self.rounds.get() {
            if let Some(rng) = &mut rng {
                cases.shuffle(rng);
                // Reverse in the second round of each pair so neither build
                // can always run first on a particular workload.
                if round % 2 == 1 && rng.random() {
                    order.reverse();
                }
            }
            for &job in &cases {
                for ((build, path), identity) in &order {
                    let result = if self.extension.is_some() {
                        trial(&runner, self.threads, &(path, &identity["sha256"], job))?
                    } else {
                        trial(path, self.threads, job)?
                    };
                    check(build, round, job, &result)?;
                    runs.push(json!({"round":round, "build":build, "job":job, "result":result}));
                }
            }
            if rng.is_none() {
                cases.reverse();
            }
            order.reverse();
        }
        ensure!(
            before == hashes(&builds)?,
            "a measured build changed during the run"
        );
        if self.extension.is_some() {
            ensure!(
                report["runner_sha256"] == runner_hash()?[0]["sha256"],
                "runner changed"
            );
        }
        if let Some(path) = &self.builds.output {
            report["builds"] = json!(before);
            report["threads"] = json!(self.threads);
            report["runs"] = Value::Array(runs);
            let mut out = File::create_new(path)?;
            serde_json::to_writer_pretty(&mut out, &report)?;
            writeln!(out)?;
        }
        Ok(())
    }
}
