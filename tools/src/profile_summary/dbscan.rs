//! Replay the unique-coordinate DBSCAN study without loading either wheel.
//! Verify the graph and what was returned before considering any timings.
use super::{fingerprint::hex, ratios, sha256};
use anyhow::{Context, Result, ensure};
use graph::{Buffers, GRAPHS, GROUPS, ROWS, WIDTH};
use serde::{Deserialize, Deserializer, de};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fmt::Write, fs};

mod gap;
mod graph;
mod trials;

const ARCHIVE: &str = "docs/research/dbscan-c7c81a3d.json";
const SHA256: &str = "7d776f4c35431a3c7fdbbff4491665d7bc9e80ee0b26a596663db05370d9488c";
const ENGINES: [&str; 5] = [
    "old_dense",
    "new_dense",
    "old_csr",
    "new_csr",
    "sklearn_csr",
];

// The runner writes object members in execution order. Reading via
// serde_json::Value would sort the keys and silently fold duplicates.
struct Recorded<T>(Vec<(String, T)>);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Recorded<T> {
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        struct Entries<T>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>> de::Visitor<'de> for Entries<T> {
            type Value = Recorded<T>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a map in measurement order")
            }

            fn visit_map<M: de::MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut entries = Vec::new();
                while let Some(entry) = map.next_entry()? {
                    entries.push(entry);
                }
                Ok(Recorded(entries))
            }
        }
        input.deserialize_map(Entries(std::marker::PhantomData))
    }
}

#[derive(Deserialize, PartialEq)]
struct Pool {
    internal_api: String,
    num_threads: usize,
    version: Option<String>,
    architecture: Option<String>,
}

#[derive(Deserialize)]
struct Report {
    revision: String,
    files: BTreeMap<String, String>,
    threads: usize,
    pools: Vec<Pool>,
    platform: String,
    python: String,
    numpy: String,
    scipy: String,
    sklearn: String,
    results: Study,
}

#[derive(Deserialize)]
struct Baseline {
    revision: String,
    density_sha256: String,
    library: Value,
}

#[derive(Deserialize)]
struct Study {
    groups: usize,
    shape: [usize; 2],
    nnz: usize,
    eps: usize,
    min_samples: usize,
    partition: String,
    clusters: usize,
    core: usize,
    noise: usize,
    orders: [[String; 5]; 10],
    cases: Recorded<Case>,
    baseline: Baseline,
    library: Value,
    cpu: String,
    rustc: String,
    psutil: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    source: String,
    buffers: Buffers,
    trials: [Recorded<trials::Worker>; 10],
    ratios: trials::Comparisons,
}

#[derive(Debug)]
struct Summary {
    text: String,
    boundary_lower: f64,
}

impl Report {
    fn check(&self, archive: &Self) -> Result<()> {
        let run = &self.results;
        let pinned = &archive.results;
        ensure!(
            self.revision == archive.revision
                && self.files == archive.files
                && run.baseline.revision == pinned.baseline.revision
                && run.baseline.density_sha256 == pinned.baseline.density_sha256,
            "different study revisions or sources"
        );
        ensure!(
            self.python.starts_with("3.12.")
                && self.numpy == archive.numpy
                && self.scipy == archive.scipy
                && self.sklearn == archive.sklearn
                && run.psutil == pinned.psutil,
            "different reference environment"
        );
        ensure!(
            self.threads == 1
                && !self.pools.is_empty()
                && self.pools.iter().all(|p| p.num_threads == 1),
            "expected one thread per pool"
        );
        ensure!(
            run.baseline.library != run.library
                && [&run.baseline.library, &run.library].into_iter().all(|id| {
                    sha256(id).is_ok_and(|s| !s.bytes().any(|b| b.is_ascii_uppercase()))
                }),
            "expected distinct extension SHA-256 digests"
        );
        ensure!(
            (run.groups, run.shape, run.nnz, run.eps, run.min_samples)
                == (GROUPS, [ROWS, WIDTH], 3 * ROWS, 1, 3),
            "different input shape, storage, radius or minimum mass"
        );
        ratios::check_orders(&run.orders, ENGINES, true)?;
        ensure!(run.orders == pinned.orders, "different seed-42 schedule");
        // Every forward round is a distinct rotation of the first one.
        // With the reversals this places each engine twice in each slot.
        let mut first = run.orders[0].clone();
        for _ in 0..ENGINES.len() {
            ensure!(
                run.orders.iter().step_by(2).any(|order| *order == first),
                "incomplete set of launch rotations"
            );
            first.rotate_left(1);
        }
        let gap = self.revision == gap::REVISION;
        ensure!(
            run.cases.0.len() == if gap { 4 } else { 3 },
            "wrong layout count"
        );
        for ((name, case), (layout, graph)) in run.cases.0.iter().zip(graph::layouts(gap)) {
            ensure!(name == layout, "expected {layout} in measurement order");
            ensure!(
                graph.edges == 2496 && graph.masses.as_chunks::<5>().0 == [[3, 3, 2, 0, 3]; GROUPS],
                "{name}: wrong integer neighborhoods"
            );
            ensure!(
                run.partition == graph.partition
                    && (run.clusters, run.core, run.noise)
                        == (graph.clusters, graph.core, graph.noise),
                "{name}: different labels or core rows"
            );
            ensure!(
                case.source == graph.source,
                "{name}: different input or weights"
            );
            ensure!(
                case.buffers == graph.buffers,
                "{name}: different component buffers"
            );
        }
        Ok(())
    }

    fn summary(&self, archive: &Self) -> Result<Summary> {
        self.check(archive)?;
        let run = &self.results;
        let mut times = String::new();
        let mut ratios = String::new();
        let mut boundary_lower = None;
        for (name, case) in &run.cases.0 {
            let lower = case
                .summarize(name, &run.orders, &mut times, &mut ratios)
                .with_context(|| format!("checking {name}"))?;
            if name == "boundary" {
                boundary_lower = Some(lower);
            }
        }
        let layouts = run.cases.0.len();
        let Buffers { dense, csr } = &GRAPHS[0].buffers;
        let mut out = format!(
            "{} · 1 thread · `{}` → `{}`\n\n\
             Extension SHA-256 prefixes: `{}` → `{}`\n\n",
            run.cpu,
            run.baseline.revision,
            self.revision,
            &sha256(&run.baseline.library)?[..12],
            &sha256(&run.library)?[..12]
        );
        write!(
            out,
            "### {layouts} signed radius graphs · {ROWS} × {WIDTH}, 2,880 stored entries each\n\n\
             Each has 2,496 directed edges including self, {} clusters, {} core rows and {} noise rows.\n\
             Input → core buffers: {} → {} bytes dense; {} → {} bytes CSR.\n\n\
             ### Median fits · {} workers, five timed calls each, separate RSS pass (MiB)\n\n\
             | Layout | Engine | Wall ms | CPU ms | Start | Peak | Growth |\n\
             |---|---|---:|---:|---:|---:|---:|\n{times}\n\
             ### Within-round wall ratios · above 1 favors the denominator\n\n\
             | Layout | Numerator / denominator | Denominator faster / equal / slower | Ratio [block range] | Earlier / later launch |\n\
             |---|---|---:|---:|---:|\n{ratios}\n\
             Checked {} timed fits and {} endpoints over 3,125 resamples of reversed pairs.\n",
            run.clusters,
            run.core,
            run.noise,
            dense.input_bytes,
            dense.output_bytes,
            csr.input_bytes,
            csr.output_bytes,
            layouts * 50,
            layouts * 250,
            layouts * 8
        )?;
        Ok(Summary {
            text: out,
            boundary_lower: boundary_lower.context("missing boundary comparison")?,
        })
    }
}

fn parse_archive(bytes: &[u8]) -> Result<Report> {
    ensure!(
        hex(Sha256::new().chain_update(bytes)) == SHA256,
        "changed DBSCAN archive"
    );
    Ok(serde_json::from_slice(bytes)?)
}

pub fn show(paths: &[&str]) -> Result<()> {
    let archive = parse_archive(&fs::read(ARCHIVE)?)?;
    if let ["--gap", repeats @ ..] = paths {
        return gap::show(&archive, repeats);
    }
    if paths.is_empty() {
        print!("{}", archive.summary(&archive)?.text);
    }
    show_repeats(&archive, paths)
}

fn show_repeats(archive: &Report, paths: &[&str]) -> Result<()> {
    for path in paths {
        let bytes = fs::read(path).with_context(|| format!("reading {path}"))?;
        let report: Report =
            serde_json::from_slice(&bytes).with_context(|| format!("parsing {path}"))?;
        let summary = report
            .summary(archive)
            .with_context(|| format!("checking {path}"))?;
        println!("## {path}\n\n{}", summary.text);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
