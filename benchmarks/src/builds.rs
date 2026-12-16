//! Freeze and identify native workers for matched-build experiments.
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::{self, File},
    io,
    path::PathBuf,
    process::Command,
    thread,
};
use sysinfo::{CpuRefreshKind, System};

pub type Build = (&'static str, PathBuf);

/// The coordinator records the host before any timed workers start.
pub fn system() -> Result<String> {
    let rustc = Command::new("rustc").arg("--version").output()?;
    ensure!(rustc.status.success(), "could not query rustc");
    let mut host = System::new();
    host.refresh_cpu_list(CpuRefreshKind::default());
    host.refresh_memory();
    Ok(format!(
        "{} {} · {} · {} available CPUs · {:.1} GiB RAM · {} · {}",
        System::long_os_version()
            .as_deref()
            .unwrap_or(env::consts::OS)
            .trim(),
        env::consts::ARCH,
        host.cpus()
            .first()
            .map_or("unknown CPU", |cpu| cpu.brand())
            .trim(),
        thread::available_parallelism()?,
        host.total_memory() as f64 / 1073741824.,
        String::from_utf8(rustc.stdout)?.trim(),
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    ))
}

#[derive(clap::Args)]
pub struct Builds {
    /// Earlier executable (or extension for extension comparisons).
    #[arg(long)]
    baseline: Option<PathBuf>,
    /// Copy this build to a new file for a future --baseline, then exit.
    #[arg(long, conflicts_with_all = ["baseline", "output"])]
    save_worker: Option<PathBuf>,
    /// Save all measurements to a new JSON file.
    #[arg(long)]
    pub output: Option<PathBuf>,
}

impl Builds {
    /// `None` means the caller requested a snapshot instead of a run.
    pub fn prepare(&self) -> Result<Option<Vec<Build>>> {
        self.prepare_artifact(env::current_exe()?)
    }

    pub fn prepare_artifact(&self, current: PathBuf) -> Result<Option<Vec<Build>>> {
        if let Some(path) = &self.save_worker {
            let mut src = File::open(current)?;
            let mut dst = File::create_new(path)?;
            io::copy(&mut src, &mut dst)?;
            dst.set_permissions(src.metadata()?.permissions())?;
            return Ok(None);
        }
        if let Some(path) = &self.output {
            ensure!(
                !path.try_exists()?,
                "choose a new report file: {}",
                path.display()
            );
        }
        let mut builds = Vec::new();
        if let Some(path) = &self.baseline {
            builds.push(("baseline", path.canonicalize()?));
        }
        builds.push(("current", current));
        Ok(Some(builds))
    }
}

pub fn hex(digest: Sha256) -> String {
    digest
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Hash floating point results in iteration order, including signed zeros.
pub fn hash_values(values: impl IntoIterator<Item = f64>) -> String {
    let mut h = Sha256::new();
    for v in values {
        h.update(v.to_le_bytes());
    }
    hex(h)
}

pub fn hashes(builds: &[Build]) -> Result<Vec<Value>> {
    builds
        .iter()
        .map(|(build, path)| {
            let sha = hex(Sha256::new().chain_update(fs::read(path)?));
            Ok(json!({"build": build, "sha256": sha}))
        })
        .collect()
}
