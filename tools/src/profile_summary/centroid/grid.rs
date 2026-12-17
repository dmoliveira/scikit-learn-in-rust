//! The sparse follow-up reuses the documents and launch slots, but not the
//! measured revisions. Only the two hosted count batches enter the decision.
use super::{
    Comparison, Orders, Recorded, Table, Worker, fixture, median_in_place, sha256, study, switches,
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{fmt::Write, path::Path};

mod archive;
#[cfg(test)]
mod tests;

const ENGINES: [&str; 5] = ["direct", "grid", "sklearn", "direct_repeat", "grid_repeat"];
const STAGES: [&str; 4] = ["fit", "batch", "off_grid", "single"];
type Report = study::Report<Study>;

#[derive(Deserialize)]
struct Study {
    orders: Orders,
    cases: Recorded<Case>,
    treatment: String,
    library: Value,
    baseline: Baseline,
    cpu: String,
    rustc: String,
    psutil: String,
    before: archive::Conditions,
    after: archive::Conditions,
}

#[derive(Deserialize)]
struct Baseline {
    revision: String,
    neighbors_sha256: String,
    library: Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    checks: Recorded<fixture::Query>,
    centers: String,
    trials: [Recorded<Stages<Worker>>; 10],
    ratios: Stages<Comparisons>,
}

// The one-row call always follows both full batches. A reordering can
// change retained allocations and the interpretation of the RSS baseline.
#[derive(Deserialize)]
#[serde(try_from = "Recorded<T>", bound(deserialize = "T: Deserialize<'de>"))]
struct Stages<T>([T; 4]);

impl<T> TryFrom<Recorded<T>> for Stages<T> {
    type Error = &'static str;

    fn try_from(recorded: Recorded<T>) -> Result<Self, Self::Error> {
        let entries: [(String, T); 4] = recorded
            .0
            .try_into()
            .map_err(|_| "expected four measurement stages")?;
        if !entries.iter().map(|(name, _)| name.as_str()).eq(STAGES) {
            return Err("wrong measurement order");
        }
        Ok(Self(entries.map(|(_, value)| value)))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Comparisons {
    direct_over_grid: Comparison,
    sklearn_over_grid: Comparison,
    sklearn_over_direct: Comparison,
    direct_repeat_over_direct: Comparison,
    grid_repeat_over_grid: Comparison,
}

impl Report {
    fn check(&self, pinned: &Self) -> Result<()> {
        let run = &self.results;
        let expected = &pinned.results;
        self.check_environment(pinned, &run.baseline.library, &run.library)?;
        ensure!(
            run.treatment == expected.treatment
                && run.baseline.revision == expected.baseline.revision
                && run.baseline.neighbors_sha256 == expected.baseline.neighbors_sha256,
            "different binding revisions or direct scan"
        );
        ensure!(
            run.psutil == "7.2.2"
                && run.rustc.starts_with("rustc 1.100.1 ")
                && !run.cpu.trim().is_empty()
                && !self.platform.trim().is_empty(),
            "unexpected sampler, compiler or host"
        );
        ensure!(
            run.before.time()? < run.after.time()?,
            "invalid recording interval"
        );
        study::rotations(&run.orders, &expected.orders, ENGINES)?;
        ensure!(
            run.cases.0.len() == fixture::FIXTURES.len(),
            "expected both widths"
        );
        for ((width, case), fixture) in run.cases.0.iter().zip(fixture::FIXTURES.iter()) {
            let docs = fixture.as_ref().map_err(|e| anyhow::anyhow!("{e:#}"))?;
            ensure!(
                *width == docs.width.to_string(),
                "wrong width or measurement order"
            );
            ensure!(case.centers == docs.exact, "{width}: wrong class means");
            ensure!(
                case.checks
                    .0
                    .iter()
                    .map(|(name, _)| name.as_str())
                    .eq(STAGES[1..].iter().copied()),
                "{width}: expected the three query controls in order"
            );
            for ((name, actual), expected) in
                case.checks
                    .0
                    .iter()
                    .zip([&docs.batch, &docs.off_grid, &docs.single])
            {
                ensure!(
                    actual == expected,
                    "{width} · {name}: wrong CSR buffers, classes or predictions"
                );
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct Summary {
    wide: String,
    costs: String,
    ratios: String,
    crossovers: String,
    controls: String,
    lower: f64,
}

impl Summary {
    fn collect(report: &Report, pinned: &Report) -> Result<Self> {
        report.check(pinned)?;
        let mut summary = Self::default();
        let run = &report.results;
        for (width, case) in &run.cases.0 {
            let mut fit = None;
            for (i, stage) in STAGES.iter().enumerate() {
                let name = format!("{width} · {stage}");
                let table =
                    Table::collect(ENGINES, &case.trials, &run.orders, |worker| &worker.0[i])
                        .with_context(|| name.clone())?;
                table.times(&name, &mut summary.costs)?;
                let saved = &case.ratios.0[i];
                let mut compare = |a, b, comparison| {
                    table
                        .compare(&name, a, b, comparison, &mut summary.ratios)
                        .with_context(|| format!("checking {name}"))
                };
                let direct = compare(0, 1, &saved.direct_over_grid)?;
                let reference = compare(2, 1, &saved.sklearn_over_grid)?;
                compare(2, 0, &saved.sklearn_over_direct)?;
                compare(3, 0, &saved.direct_repeat_over_direct)?;
                compare(4, 1, &saved.grid_repeat_over_grid)?;
                if width == "2048" {
                    if *stage == "batch" {
                        summary.lower = direct.lower;
                    }
                    writeln!(
                        summary.wide,
                        "| {} | {stage} | {direct} | {}/10 | {reference} | {}/10 |",
                        run.cpu, direct.wins, reference.wins
                    )?;
                }
                let slow: usize = case
                    .trials
                    .iter()
                    .flat_map(|trial| &trial.0)
                    .filter(|(engine, _)| engine == "grid")
                    .map(|(_, worker)| worker.0[i].wall_over_twice_cpu())
                    .sum();
                summary.control(&name, slow, fit.as_ref(), &table)?;
                if i == 0 {
                    fit = Some(table);
                }
            }
        }
        Ok(summary)
    }

    fn control(
        &mut self,
        name: &str,
        slow: usize,
        fit: Option<&Table>,
        stage: &Table,
    ) -> Result<()> {
        let [a, b, _, repeat_a, repeat_b] = std::array::from_fn(|i| stage.wall_ns(i));
        let delta = |x: [u64; 10], y: [u64; 10]| {
            let mut diffs: [f64; 10] = std::array::from_fn(|i| (y[i] as i64 - x[i] as i64) as f64);
            median_in_place(&mut diffs) / 1_000.
        };
        let mut repeats: [f64; 10] =
            std::array::from_fn(|i| repeat_a[i] as f64 / repeat_b[i] as f64);
        let wins = if let Some(fit) = fit {
            for (i, engine) in ENGINES[..2].iter().enumerate() {
                writeln!(
                    self.crossovers,
                    "| {name} | {engine} | {} |",
                    switches(fit, stage, i, 2)
                )?;
            }
            let [fa, fb] = [0, 1].map(|i| fit.wall_ns(i));
            (0..10).filter(|&i| fb[i] + b[i] < fa[i] + a[i]).count()
        } else {
            (0..10).filter(|&i| b[i] < a[i]).count()
        };
        writeln!(
            self.controls,
            "| {name} | {:+.3} | {:+.3} | {:.3} | {wins}/10 | {slow}/50 |",
            delta(a, b),
            delta(repeat_a, repeat_b),
            median_in_place(&mut repeats)
        )?;
        Ok(())
    }

    fn render(&self, report: &Report) -> Result<String> {
        let run = &report.results;
        Ok(format!(
            "## {} · {} · one thread\n\n\
             {} · direct `{}` → grid `{}` · extensions `{}…` → `{}…`\n\n\
             ### Cost of changing the build\n\n\
             Paired median change in µs. Positive costs more. Repeat workers use the same two binaries.\n\
             Wins compare fit alone, then fit plus one batch of the stated kind. Slow calls had wall > 2 × CPU.\n\n\
             | Columns · stage | Grid − direct | Repeat change | Repeat direct / grid | Grid wins incl. fit | Slow grid calls |\n\
             |---|---:|---:|---:|---:|---:|\n{}\n\
             ### First cheaper scikit-learn batch, by round\n\n\
             Project fit + batches × predict from integer worker medians. A tie needs one more batch.\n\
             0 means cheaper at fit; never means no strict win at these rates.\n\n\
             | Columns · stage | Rust build | First cheaper batch |\n\
             |---|---|---|\n{}\n\
             ### Within-round wall ratios · above 1 favors the denominator\n\n\
             Repeat / original compares a binary with itself. Ranges use all 3,125 reversed-pair resamples.\n\n\
             | Columns · stage | Numerator / denominator | Denominator faster / equal / slower | Ratio [block range] | Earlier / later launch |\n\
             |---|---|---:|---:|---:|\n{}\n\
             ### Worker medians · wall and CPU in ms, separate RSS pass in MiB\n\n\
             | Columns · stage | Engine | Wall | CPU | Start | Peak | Growth |\n\
             |---|---|---:|---:|---:|---:|---:|\n{}\n\
             100 workers · 2,000 timed calls · 80 recorded ratio endpoints checked.\n",
            run.cpu,
            report.platform,
            run.rustc,
            run.baseline.revision,
            run.treatment,
            &sha256(&run.baseline.library)?[..12],
            &sha256(&run.library)?[..12],
            self.controls,
            self.crossovers,
            self.ratios,
            self.costs,
        ))
    }
}

const INTRO: &str = "4,096 training documents per width. All five worker slots agree on centers and labels.\n\
    Batch: 512 queries, 32 blank ties won by 7. Off-grid: change 480 shared context counts to 1/3;\n\
    same decisions, direct scan. Single: the first query alone, too short to reuse norms.\n";

const HEADER: &str = "### 2,048 columns · paired wall ratios [95% block range]\n\n\
    Above 1 favors grid. Wins count rounds where grid was faster. Each host is separate.\n\n\
    | CPU | Stage | Direct / grid | Wins | scikit-learn / grid | Wins |\n\
    |---|---|---:|---:|---:|---:|";

fn decision(linux: f64, macos: f64) -> &'static str {
    if linux > 1. && macos > 1. {
        "pass"
    } else {
        "not met"
    }
}

pub(super) fn show(original: &super::Report, paths: &[&str]) -> Result<()> {
    let (details, paths) = match paths {
        ["--details", paths @ ..] => (true, paths),
        _ => (false, paths),
    };
    ensure!(
        paths.iter().all(|p| !p.starts_with("--")),
        "usage: cargo xtask centroid-summary --grid [--details] [FILE|DIR ...]"
    );
    let dir = Path::new(archive::ROOT);
    let linux = archive::LINUX.load(dir, original)?;
    if !paths.is_empty() {
        let mut summaries = String::new();
        for path in paths {
            let report = archive::input(Path::new(path), dir, original)?;
            let summary =
                Summary::collect(&report, &linux).with_context(|| format!("checking {path}"))?;
            writeln!(summaries, "\nReport: {path}\n\n{HEADER}\n{}", summary.wide)?;
            if details {
                writeln!(summaries, "{}", summary.render(&report)?)?;
            }
        }
        print!("{INTRO}\nSupplied reports are separate from the hosted decision.\n{summaries}");
    } else {
        let mac = archive::MACOS.load(dir, original)?;
        let extra = archive::M5.load(dir, original)?;
        let x86 = Summary::collect(&linux, &linux)?;
        let arm = Summary::collect(&mac, &linux)?;
        let m5 = Summary::collect(&extra, &linux)?;
        println!(
            "{INTRO}\n**Hosted 2,048-column count batch: {}.** Both direct / grid lower bounds must exceed 1.\n\
             Linux {:.4}, macOS {:.4}. The M5 and repeat slots are supplementary.\n\n\
             {HEADER}\n{}{}{}\n\
             Checked 10 files, 300 workers, 6,000 calls, 240 range endpoints and 36 crossover sequences.",
            decision(x86.lower, arm.lower),
            x86.lower,
            arm.lower,
            x86.wide,
            arm.wide,
            m5.wide,
        );
        if details {
            for (summary, report) in [(&x86, &linux), (&arm, &mac), (&m5, &extra)] {
                println!("\n{}", summary.render(report)?);
            }
        }
    }
    if !details {
        println!(
            "\nUse --grid --details for both widths, first cheaper batches, same-build controls, CPU and RSS."
        );
    }
    Ok(())
}
