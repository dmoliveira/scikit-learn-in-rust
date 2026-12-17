//! Verify the document experiment before projecting the cost of new batches.
//! Keep all ten crossovers: a ratio of medians can hide a very noisy cutoff.
use super::{
    fingerprint::hex,
    median_in_place, ratios, sha256,
    study::{self, Comparison, Orders, Recorded, Table, Worker},
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fmt::Write, fs};

mod fixture;
mod grid;
#[cfg(test)]
mod tests;

const ARCHIVE: &str = "docs/research/centroid-a78092bc.json";
const SHA256: &str = "0762badeccbd14783825eb26bce35c718ccb6a121588a9c8221efa491a574658";
const ENGINES: [&str; 5] = [
    "old_dense",
    "new_dense",
    "new_csr",
    "sklearn_dense",
    "sklearn_csr",
];
type Report = study::Report<Study>;

#[derive(Deserialize)]
struct Baseline {
    revision: String,
    #[serde(deserialize_with = "study::sources")]
    files: BTreeMap<String, String>,
    library: Value,
}

#[derive(Deserialize)]
struct Study {
    orders: Orders,
    cases: Recorded<Case>,
    baseline: Baseline,
    treatment: String,
    library: Value,
    cpu: String,
    psutil: String,
    rustc: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    source: String,
    nnz: [usize; 2],
    decisions: String,
    exact_centers: String,
    checks: Recorded<Buffers>,
    trials: [Recorded<Stages<Worker>>; 10],
    ratios: Stages<Comparisons>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Buffers {
    input_bytes: usize,
    centers: String,
    max_error: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Stages<T> {
    fit: T,
    predict: T,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Comparisons {
    old_dense_over_new_dense: Comparison,
    new_dense_over_new_csr: Comparison,
    sklearn_dense_over_new_dense: Comparison,
    sklearn_csr_over_new_csr: Comparison,
}

impl Case {
    fn verify(&self, expected: &fixture::Fixture, order: &[String; 5]) -> Result<()> {
        ensure!(
            self.source == expected.batch.source
                && self.nnz == [expected.train_nnz, expected.batch.nnz],
            "different documents or labels"
        );
        ensure!(
            self.decisions == expected.batch.decisions,
            "wrong classes or predictions"
        );
        ensure!(
            self.exact_centers == expected.exact,
            "wrong integer-derived means"
        );
        ensure!(
            self.checks.0.iter().map(|(name, _)| name).eq(order),
            "wrong first-round engines"
        );
        for (name, buffers) in &self.checks.0 {
            let bytes = if name.ends_with("_csr") {
                expected.sparse_bytes
            } else {
                expected.dense_bytes
            };
            let (centers, error) = if name == "old_dense" {
                (&expected.previous, expected.error)
            } else {
                (&expected.exact, 0.)
            };
            ensure!(buffers.input_bytes == bytes, "{name}: wrong input bytes");
            ensure!(
                &buffers.centers == centers && buffers.max_error == error,
                "{name}: different fitted means"
            );
        }
        Ok(())
    }
}

// Divide in integer nanoseconds. An exact tie costs one more batch.
fn first_cheaper(fit: [u64; 2], predict: [u64; 2]) -> Option<u64> {
    // Each pair is [Rust CSR, scikit-learn CSR].
    if fit[1] < fit[0] {
        Some(0)
    } else if predict[0] > predict[1] {
        Some((fit[1] - fit[0]) / (predict[0] - predict[1]) + 1)
    } else {
        None
    }
}

fn switches(fit: &Table, predict: &Table, rust: usize, reference: usize) -> String {
    let [rf, sf] = [rust, reference].map(|i| fit.wall_ns(i));
    let [rp, sp] = [rust, reference].map(|i| predict.wall_ns(i));
    (0..10)
        .map(|i| {
            first_cheaper([rf[i], sf[i]], [rp[i], sp[i]])
                .map_or_else(|| "never".to_owned(), |n| n.to_string())
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn projections(fit: &Table, predict: &Table) -> String {
    let (dense, csr) = (fit.growth(1), fit.growth(2));
    let mut saved: [f64; 10] = std::array::from_fn(|i| dense[i] - csr[i]);
    let (lo, hi) = ratios::interval(&saved);
    let wins = saved.iter().filter(|&&d| d > 0.).count();
    format!(
        "{:.3} [{lo:.3}, {hi:.3}] | {wins}/10 | {}",
        median_in_place(&mut saved),
        switches(fit, predict, 2, 4)
    )
}

impl Report {
    fn check(&self, archive: &Self) -> Result<()> {
        let run = &self.results;
        let pinned = &archive.results;
        self.check_environment(archive, &run.baseline.library, &run.library)?;
        ensure!(run.psutil == pinned.psutil, "different RSS sampler");
        ensure!(
            run.baseline.revision == pinned.baseline.revision
                && run.baseline.files == pinned.baseline.files
                && run.treatment == pinned.treatment,
            "different binding revisions or sources"
        );
        study::rotations(&run.orders, &pinned.orders, ENGINES)?;
        ensure!(
            run.cases.0.len() == fixture::FIXTURES.len(),
            "expected both widths"
        );
        for ((width, case), rebuilt) in run.cases.0.iter().zip(fixture::FIXTURES.iter()) {
            let expected = rebuilt.as_ref().map_err(|e| anyhow::anyhow!("{e:#}"))?;
            ensure!(
                *width == expected.width.to_string(),
                "wrong width or measurement order"
            );
            case.verify(expected, &run.orders[0])
                .with_context(|| format!("checking width {width}"))?;
        }
        Ok(())
    }

    fn summary(&self, archive: &Self) -> Result<String> {
        self.check(archive)?;
        let run = &self.results;
        let mut costs = String::new();
        let mut ratios = String::new();
        let mut switches = String::new();
        let mut checks = String::new();
        for (width, case) in &run.cases.0 {
            let fit = Table::collect(ENGINES, &case.trials, &run.orders, |stage| &stage.fit)
                .with_context(|| format!("{width} · fit"))?;
            let predict =
                Table::collect(ENGINES, &case.trials, &run.orders, |stage| &stage.predict)
                    .with_context(|| format!("{width} · predict"))?;
            let slow: usize = case
                .trials
                .iter()
                .flat_map(|t| &t.0)
                .map(|(_, stage)| stage.predict.wall_over_twice_cpu())
                .sum();
            let buffers = |engine: &str| {
                case.checks
                    .0
                    .iter()
                    .find(|(name, _)| name == engine)
                    .map(|(_, row)| row)
                    .context("missing engine")
            };
            writeln!(
                checks,
                "| {width} | {} | {} | {:e} | {slow}/250 |",
                buffers("new_dense")?.input_bytes,
                buffers("new_csr")?.input_bytes,
                buffers("old_dense")?.max_error
            )?;
            for (phase, table, saved) in [
                ("fit", &fit, &case.ratios.fit),
                ("predict", &predict, &case.ratios.predict),
            ] {
                let name = format!("{width} · {phase}");
                table.times(&name, &mut costs)?;
                for (a, b, recorded) in [
                    (0, 1, &saved.old_dense_over_new_dense),
                    (1, 2, &saved.new_dense_over_new_csr),
                    (3, 1, &saved.sklearn_dense_over_new_dense),
                    (4, 2, &saved.sklearn_csr_over_new_csr),
                ] {
                    table
                        .compare(&name, a, b, recorded, &mut ratios)
                        .with_context(|| format!("checking {name}"))?;
                }
            }
            writeln!(switches, "| {width} | {} |", projections(&fit, &predict))?;
        }
        Ok(format!(
            "{} · {} · {} · 1 thread\n\n\
             Binding `{}` → `{}` · extension digests `{}…` → `{}…`\n\n\
             4,096 training documents and 512 queries per width. All five engines agreed on labels,\n\
             including 32 blank documents where all eight classes tied and label 7 won.\n\
             Only the previous dense means differed from the integer calculation.\n\n\
             | Columns | Dense input bytes | CSR input bytes | Previous max error | Predictions with wall > 2 × CPU |\n\
             |---:|---:|---:|---:|---:|\n{checks}\n\
             ### When does the cheaper fit lose?\n\n\
             Fit growth saved = new dense − new CSR, in MiB within rounds.\n\
             First cheaper scikit-learn CSR batch by round: compare fit + batches × predict.\n\
             Projected from worker medians; 0 means cheaper at fit, never means no strict win.\n\n\
             | Columns | Fit growth saved [range] | CSR lower | First cheaper batch (512 queries each) |\n\
             |---:|---:|---:|---|\n{switches}\n\
             ### Worker medians · wall and process CPU in ms, separate RSS pass in MiB\n\n\
             | Columns · stage | Engine | Wall | CPU | Start | Peak | Growth |\n\
             |---|---|---:|---:|---:|---:|---:|\n{costs}\n\
             ### Within-round wall ratios · above 1 favors the denominator\n\n\
             | Columns · stage | Numerator / denominator | Denominator faster / equal / slower | Ratio [block range] | Earlier / later launch |\n\
             |---|---|---:|---:|---:|\n{ratios}\n\
             100 workers · 500 timed fits and 500 timed predictions · 32 recorded ratio endpoints checked.\n\
             Ranges: 2.5th and 97.5th percentiles over all 3,125 draws of reversed pairs on this host.\n",
            run.cpu,
            self.platform,
            run.rustc,
            run.baseline.revision,
            run.treatment,
            &sha256(&run.baseline.library)?[..12],
            &sha256(&run.library)?[..12],
        ))
    }
}

fn parse_archive(bytes: &[u8]) -> Result<Report> {
    ensure!(
        hex(Sha256::new().chain_update(bytes)) == SHA256,
        "changed centroid archive"
    );
    Ok(serde_json::from_slice(bytes)?)
}

pub fn show(paths: &[&str]) -> Result<()> {
    let archive = parse_archive(&fs::read(ARCHIVE)?)?;
    if let ["--grid", paths @ ..] = paths {
        return grid::show(&archive, paths);
    }
    if paths.is_empty() {
        print!("{}", archive.summary(&archive)?);
    }
    for path in paths {
        let bytes = fs::read(path).with_context(|| format!("reading {path}"))?;
        let report: Report =
            serde_json::from_slice(&bytes).with_context(|| format!("parsing {path}"))?;
        let summary = report
            .summary(&archive)
            .with_context(|| format!("checking {path}"))?;
        println!("## {path}\n\n{summary}");
    }
    Ok(())
}
