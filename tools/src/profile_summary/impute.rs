//! Offline replay of the three-engine imputation study. Verify values and
//! storage first: a faster operation which dropped stored zeros is different.
use super::{fingerprint::hex, measurement, median_in_place, ratios, sha256};
use anyhow::{Context, Result, ensure};
use buffers::{Fixture, Layout, ROWS, WIDTH};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    fs,
};

mod buffers;

const ARCHIVE: &str = "docs/research/impute-213963e0.json";
const SHA256: &str = "2fd94e03f833b5bb2b99aaccb69d8e52974934ab0dbcd620756ef00d8dffbd26";
const ENGINES: [&str; 3] = ["binding_dense", "binding_csr", "sklearn_csr"];

#[derive(Deserialize)]
struct Report {
    revision: String,
    files: BTreeMap<String, Value>,
    threads: usize,
    pools: Vec<Value>,
    python: String,
    numpy: String,
    scipy: String,
    sklearn: String,
    results: Results,
}

#[derive(Deserialize)]
struct Results {
    rows: usize,
    width: usize,
    source: String,
    library: Value,
    cpu: String,
    psutil: String,
    orders: [[String; 3]; 6],
    cases: Cases,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cases {
    mean: Case,
    median: Case,
    flags: Case,
}

impl Cases {
    fn values(&self) -> [&Case; 3] {
        [&self.mean, &self.median, &self.flags]
    }
}

#[derive(Deserialize)]
struct Case {
    buffers: Engines<Layout>,
    trials: [Engines<Value>; 6],
    time_over_binding_csr_95: Intervals,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Engines<T> {
    binding_dense: T,
    binding_csr: T,
    sklearn_csr: T,
}

impl<T> Engines<T> {
    fn values(&self) -> [&T; 3] {
        [&self.binding_dense, &self.binding_csr, &self.sklearn_csr]
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Intervals {
    binding_dense: [f64; 2],
    sklearn_csr: [f64; 2],
}

impl Report {
    fn check(&self, archive: &Self) -> Result<&'static Fixture> {
        ensure!(
            self.revision.len() == 40 && self.revision.bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid revision"
        );
        ensure!(
            self.threads == 1 && self.pools.iter().all(|p| p["num_threads"] == 1),
            "expected one thread"
        );
        ensure!(
            self.python.starts_with("3.12.")
                && self.sklearn == archive.sklearn
                && self.numpy == archive.numpy
                && self.scipy == archive.scipy
                && self.results.psutil == archive.results.psutil,
            "different reference environment"
        );
        // A new library is allowed; keep the fixture, timing code and
        // reference requirements fixed, and report each build separately.
        ensure!(
            self.files.keys().eq(archive.files.keys()),
            "different source list"
        );
        for (path, hash) in &self.files {
            sha256(hash)?;
            if path.starts_with("benchmarks/") {
                ensure!(
                    archive.files[path] == *hash,
                    "different study source: {path}"
                );
            }
        }
        let r = &self.results;
        sha256(&r.library)?;
        // Select the expected calculation from the source, never by
        // trying output hashes until one happens to fit.
        let original = self.files["src/impute.rs"] == archive.files["src/impute.rs"];
        ensure!(
            original || (self.revision != archive.revision && r.library != archive.results.library),
            "changed dense source for the published revision or library"
        );
        let fixture = Fixture::for_source(original);
        ensure!(
            (r.rows, r.width) == (ROWS, WIDTH) && r.source == fixture.source,
            "different CSR input"
        );
        ratios::check_orders(&r.orders, ENGINES, true)?;
        ensure!(
            r.orders.iter().collect::<BTreeSet<_>>().len() == 6,
            "expected all six launch permutations"
        );
        for ((name, [dense, sparse]), case) in fixture.outputs.iter().zip(r.cases.values()) {
            for ((engine, actual), expected) in ENGINES
                .into_iter()
                .zip(case.buffers.values())
                .zip([dense, sparse, sparse])
            {
                ensure!(
                    actual == expected,
                    "{name} {engine}: different shape, bytes or output hash"
                );
            }
        }
        Ok(fixture)
    }

    fn summary(&self, archive: &Self) -> Result<String> {
        let fixture = self.check(archive)?;
        let r = &self.results;
        let mut out = format!(
            "{} · {} · library `{}` · 1 thread\n\n\
             ### Buffer check · {ROWS} × {WIDTH} input, nine outputs matched\n\n\
             | Data | Columns | Dense bytes | Compressed bytes |\n\
             |---|---:|---:|---:|\n",
            r.cpu,
            self.revision,
            &sha256(&r.library)?[..12]
        );
        let [dense, sparse] = &fixture.outputs[0].1;
        writeln!(
            out,
            "| input (CSR) | {WIDTH} | {} | {} |",
            dense.input_bytes, sparse.input_bytes
        )?;
        let mut times = String::new();
        let mut comparisons = String::new();
        for ((name, [dense, sparse]), case) in fixture.outputs.iter().zip(r.cases.values()) {
            writeln!(
                out,
                "| {name} (CSC) | {} | {} | {} |",
                dense.shape[1], dense.output_bytes, sparse.output_bytes
            )?;
            case.summarize(name, &mut times, &mut comparisons)
                .with_context(|| format!("checking {name}"))?;
        }
        if fixture.dense_mean == 2. {
            writeln!(out, "\nColumn 0 mean: dense and CSR both fill with 2.")?;
        } else {
            writeln!(
                out,
                "\nColumn 0 mean: dense {}, CSR 2. The difference is below 1e-12 but changes the output hash.",
                fixture.dense_mean
            )?;
        }
        write!(
            out,
            "\n### Median fit_transform · five timed calls per worker, separate RSS pass (MiB)\n\n\
             | Operation | Engine | ms | Start | Peak | Growth |\n\
             |---|---|---:|---:|---:|---:|\n{times}\n\
             ### Within-round comparisons · above 1 favors Rust on CSR\n\n\
             | Operation | Other | Rust CSR faster / equal / slower | Other ÷ Rust CSR [block range] |\n\
             |---|---|---:|---:|\n{comparisons}\n\
             Ranges: 2.5th–97.5th percentiles over all 27 resamples of three reversed pairs.\n"
        )?;
        Ok(out)
    }
}

impl Case {
    fn summarize(&self, name: &str, times: &mut String, comparisons: &mut String) -> Result<()> {
        let mut ms = [[0.; 6]; 3];
        for (i, engine) in ENGINES.into_iter().enumerate() {
            let mut workers = [[0.; 4]; 6];
            for (round, trial) in self.trials.iter().enumerate() {
                let data = trial.values()[i];
                ensure!(
                    data["trials_ms"].as_array().is_some_and(|t| t.len() == 5),
                    "{engine}: expected five calls"
                );
                workers[round] =
                    measurement(data).with_context(|| format!("{engine}, round {}", round + 1))?;
            }
            ms[i] = workers.map(|m| m[0]);
            let [time, start, peak, growth] =
                [0, 1, 2, 3].map(|k| median_in_place(&mut workers.map(|m| m[k])));
            writeln!(
                times,
                "| {name} | {engine} | {time:.3} | {start:.3} | {peak:.3} | {growth:.3} |"
            )?;
        }
        let bounds = &self.time_over_binding_csr_95;
        for (i, recorded) in [(0, bounds.binding_dense), (2, bounds.sklearn_csr)] {
            let mut paired: [f64; 6] = std::array::from_fn(|j| ms[i][j] / ms[1][j]);
            ensure!(
                paired.iter().all(|r| r.is_finite() && *r > 0.),
                "invalid time ratio"
            );
            let (lo, hi) = ratios::interval(&paired);
            for (actual, expected) in recorded.into_iter().zip([lo, hi]) {
                ensure!(
                    (actual - expected).abs() <= 1e-12 * expected,
                    "inconsistent block range"
                );
            }
            let wins = paired.iter().filter(|&&r| r > 1.).count();
            let losses = paired.iter().filter(|&&r| r < 1.).count();
            let middle = median_in_place(&mut paired);
            writeln!(
                comparisons,
                "| {name} | {} | {wins} / {} / {losses} | {middle:.2} [{lo:.2}, {hi:.2}] |",
                ENGINES[i],
                6 - wins - losses
            )?;
        }
        Ok(())
    }
}

fn parse_archive(bytes: &[u8]) -> Result<Report> {
    ensure!(
        hex(Sha256::new().chain_update(bytes)) == SHA256,
        "changed imputation archive"
    );
    Ok(serde_json::from_slice(bytes)?)
}

pub fn show(paths: &[&str]) -> Result<()> {
    let archive = parse_archive(&fs::read(ARCHIVE)?)?;
    if paths.is_empty() {
        print!("{}", archive.summary(&archive)?);
    }
    for path in paths {
        let bytes = fs::read(path).with_context(|| format!("reading {path}"))?;
        let report: Report =
            serde_json::from_slice(&bytes).with_context(|| format!("parsing {path}"))?;
        let text = report
            .summary(&archive)
            .with_context(|| format!("checking {path}"))?;
        println!("## {path}\n\n{text}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const BYTES: &[u8] = include_bytes!("../../../docs/research/impute-213963e0.json");

    #[test]
    fn flags_cost_more_space_and_lose_five_pairs_even_though_the_two_imputers_win() -> Result<()> {
        let archive = parse_archive(BYTES)?;
        let text = archive.summary(&archive)?;
        assert!(text.contains("dense 1.9999999999999742, CSR 2"));
        assert!(text.contains("flags (CSC) | 3 | 98304 | 225296"));
        assert!(text.contains("flags | sklearn_csr | 1 / 0 / 5 | 0.88 [0.85, 0.88]"));
        assert!(text.contains("mean | sklearn_csr | 6 / 0 / 0 | 8.99"));
        assert!(text.contains("median | sklearn_csr | 6 / 0 / 0 | 7.17"));
        assert!(text.contains("mean | binding_csr | 1.852 | 129.266 | 136.445 | 6.969"));
        Ok(())
    }

    #[test]
    fn original_and_compensated_dense_hashes_are_not_interchangeable() -> Result<()> {
        let archive = parse_archive(BYTES)?;
        let mut changed = parse_archive(BYTES)?;
        // Independently hashed with common.fingerprint on a release binding
        // that filled the 8,192 gaps with exactly 2.
        changed
            .results
            .cases
            .mean
            .buffers
            .binding_dense
            .output_sha256 =
            "9ecaec13a1590f92ff67d01ec61d4604f6029e9d5d67f31008da22f80289788d".into();
        assert!(changed.check(&archive).is_err());
        changed
            .files
            .insert("src/impute.rs".into(), Value::from("1".repeat(64)));
        assert!(changed.check(&archive).is_err());
        changed.results.library = Value::from("2".repeat(64));
        changed.revision = "3".repeat(40);
        assert!(changed.summary(&archive)?.contains("both fill with 2"));
        changed
            .results
            .cases
            .mean
            .buffers
            .binding_dense
            .output_sha256 = archive
            .results
            .cases
            .mean
            .buffers
            .binding_dense
            .output_sha256
            .clone();
        assert!(changed.check(&archive).is_err());
        Ok(())
    }

    #[test]
    fn a_balanced_subset_or_a_reordered_schedule_cannot_justify_the_range() -> Result<()> {
        let archive = parse_archive(BYTES)?;
        let mut altered = parse_archive(BYTES)?;
        altered.results.orders.swap(1, 2);
        assert!(altered.check(&archive).is_err());
        altered.results.orders = archive.results.orders.clone();
        altered.results.orders[2..4].clone_from_slice(&archive.results.orders[..2]);
        assert!(altered.check(&archive).is_err());
        Ok(())
    }

    #[test]
    fn agreement_between_two_sparse_engines_is_not_an_oracle() -> Result<()> {
        let archive = parse_archive(BYTES)?;
        let mut altered = parse_archive(BYTES)?;
        let mean = &mut altered.results.cases.mean.buffers;
        mean.binding_csr.output_bytes -= 12;
        mean.sklearn_csr.output_bytes -= 12;
        assert!(altered.check(&archive).is_err());
        let mut altered = parse_archive(BYTES)?;
        altered
            .results
            .cases
            .median
            .time_over_binding_csr_95
            .sklearn_csr[0] *= 0.9;
        assert!(altered.summary(&archive).is_err());
        let mut altered = parse_archive(BYTES)?;
        altered.results.cases.flags.trials[2].binding_dense["extra_mib"] = Value::from(0.);
        assert!(altered.summary(&archive).is_err());
        Ok(())
    }
}
