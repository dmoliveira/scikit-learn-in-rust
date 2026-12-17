//! Pin the individual files so a modified wheel log or pool list is
//! detectable even when the timing file itself still matches.
use super::{Report, sha256, study};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{collections::BTreeMap, fs, path::Path};

pub(super) const ROOT: &str = "docs/research/centroid-grid-c71316e3";

pub(super) struct Host {
    folder: &'static str,
    report: &'static str,
    builds: &'static str,
    logs: Option<Logs>,
}

struct Logs {
    target: &'static str,
    compiler: &'static str,
    pools: &'static str,
}

pub(super) const LINUX: Host = Host {
    folder: "x86_64",
    report: "2c280116794009174e14553ebc976f28f9c7e6f1afd26d919666f2f945af313a",
    builds: "2046bda5c789c9a8a321130dd95e0540886f1a7a0d9883d14e166e4b3606b8e9",
    logs: Some(Logs {
        target: "x86_64-unknown-linux-gnu",
        compiler: "fe42589528a60ccc76afa988855ba06100ffea2da4b0ca92661d100f42268b1d",
        pools: "eff569b4fc01d63e95bb17b91d6457555fd4250e5b731927dd7db41a7fd72f38",
    }),
};
pub(super) const MACOS: Host = Host {
    folder: "arm64",
    report: "4606c756711dcb008a2e9f37e14e1b462bdd46624f50f62234648040373394ac",
    builds: "721f82f910761a4de9bbd04fc807bd9e8f130256fa4b14e98d50a4bb6c8020c0",
    logs: Some(Logs {
        target: "aarch64-apple-darwin",
        compiler: "560a443562bbd60f8588d0bb45d84b3285d5220af16662132598475837c88c1d",
        pools: "869042bb69c5fdc6beba2a7aa2d3e98c150f3126400b8c8bb45a65889c3f09da",
    }),
};
pub(super) const M5: Host = Host {
    folder: "m5",
    report: "e9d69c43722ad82267777c08cb6f08ae2e347ff7868236aa21926247d89440df",
    builds: "7ab84391a522acbf72f5b20efad8ff12ac3719cde7dfccef90fe754d37287116",
    logs: None,
};

impl Host {
    pub(super) fn load(&self, dir: &Path, original: &super::super::Report) -> Result<Report> {
        let dir = dir.join(self.folder);
        let read = |name: &str, digest| study::pinned(&dir.join(name), digest);
        let report: Report = serde_json::from_slice(&read("centroid-grid.json", self.report)?)?;
        builds(&report, &read("builds.jsonl", self.builds)?)?;
        let run = &report.results;
        ensure!(
            report.revision == "c71316e369020dc22d575d6cf1628f4a1c7d8593"
                && run.treatment == "8796afd1d62d045a202b5e1761853ccebaa04e09"
                && run.baseline.revision == "8b1845d5d7c8888a80cfe6926ce8ad9001879102"
                && run.baseline.neighbors_sha256 == original.files["src/neighbors.rs"],
            "expected the original direct scan and guarded treatment"
        );
        // Independently map the original seed-42 experiment to the five
        // new slots, including the two same-library repeat workers.
        let slots = ["direct_repeat", "grid_repeat", "grid", "direct", "sklearn"];
        for (old, new) in original
            .results
            .orders
            .iter()
            .flatten()
            .zip(run.orders.iter().flatten())
        {
            let i = super::super::ENGINES
                .iter()
                .position(|s| s == old)
                .context("unknown original launch slot")?;
            ensure!(new == slots[i], "different follow-up launch order");
        }
        if let Some(logs) = &self.logs {
            let compiler = String::from_utf8(read("toolchain.txt", logs.compiler)?)?;
            let target = format!("host: {}", logs.target);
            ensure!(
                report.platform.contains(self.folder)
                    && compiler.lines().next() == Some(&run.rustc)
                    && compiler.lines().any(|line| line == target),
                "inconsistent compiler or target for {}",
                self.folder
            );
            let pools: Vec<study::Pool> =
                serde_json::from_slice(&read("libraries.json", logs.pools)?)?;
            let mut actual: Vec<_> = report.pools.iter().collect();
            let mut expected: Vec<_> = pools.iter().collect();
            actual.sort_unstable();
            expected.sort_unstable();
            ensure!(actual == expected, "different library pools");
        }
        Ok(report)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Build {
    side: String,
    wheel: Value,
    library: Value,
}

pub(super) fn builds(report: &Report, bytes: &[u8]) -> Result<()> {
    let rows = std::str::from_utf8(bytes)?
        .lines()
        .map(serde_json::from_str::<Build>)
        .collect::<Result<Vec<_>, _>>()?;
    let run = &report.results;
    ensure!(rows.len() == 2, "expected two release builds");
    for (build, (side, library)) in rows
        .iter()
        .zip([("before", &run.baseline.library), ("study", &run.library)])
    {
        ensure!(
            build.side == side && build.library == *library,
            "wrong {side} extension"
        );
        ensure!(
            !sha256(&build.wheel)?
                .bytes()
                .any(|c| c.is_ascii_uppercase()),
            "invalid wheel digest"
        );
    }
    ensure!(
        rows[0].wheel != rows[1].wheel,
        "expected distinct release wheels"
    );
    Ok(())
}

pub(super) fn input(path: &Path, root: &Path, original: &super::super::Report) -> Result<Report> {
    // An explicit archive path still has to pass its published checksums.
    let canonical = path
        .canonicalize()
        .with_context(|| format!("opening {}", path.display()))?;
    let base = root.canonicalize()?;
    for host in [LINUX, MACOS, M5] {
        let dir = base.join(host.folder);
        if canonical == dir || canonical == dir.join("centroid-grid.json") {
            return host.load(root, original);
        }
    }
    fresh(path)
}

pub(super) fn fresh(path: &Path) -> Result<Report> {
    let read = |path: &Path| fs::read(path).with_context(|| format!("reading {}", path.display()));
    if path.is_dir() {
        let report = serde_json::from_slice(&read(&path.join("centroid-grid.json"))?)?;
        builds(&report, &read(&path.join("builds.jsonl"))?)?;
        Ok(report)
    } else {
        Ok(serde_json::from_slice(&read(path)?)?)
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Thermal {
    Message(String),
    Sensors(BTreeMap<String, Vec<f64>>),
}

#[derive(Deserialize)]
pub(super) struct Conditions {
    pub utc: String,
    pub load: [f64; 3],
    thermal: Thermal,
}

impl Conditions {
    // datetime.now(timezone.utc).isoformat() omits the fraction for
    // exact seconds. Compare fixed-width fields after checking the date.
    pub(super) fn time(&self) -> Result<(&str, &str, u32)> {
        let thermal = match &self.thermal {
            Thermal::Message(s) => !s.trim().is_empty(),
            Thermal::Sensors(sensors) => sensors.values().any(|s| !s.is_empty()),
        };
        ensure!(
            thermal && self.load.iter().all(|v| v.is_finite() && *v >= 0.),
            "missing host conditions"
        );
        let (date, time) = self
            .utc
            .strip_suffix("+00:00")
            .and_then(|s| s.split_once('T'))
            .context("expected a UTC timestamp")?;
        let (clock, fraction) = time.split_once('.').unwrap_or((time, "000000"));
        let digits = |s: &str| s.bytes().all(|b| b.is_ascii_digit());
        ensure!(
            crate::reliability::valid_date(date)
                && clock
                    .split(':')
                    .map(|s| s.len() == 2 && digits(s))
                    .eq([true; 3])
                && &clock[..2] < "24"
                && &clock[3..5] < "60"
                && &clock[6..] < "60"
                && fraction.len() == 6
                && digits(fraction),
            "invalid UTC timestamp"
        );
        Ok((date, clock, fraction.parse()?))
    }
}
