//! Count the fits saved by a restart separately from startup and checkpoint costs.
use super::{native_worker, new_report, run};
use anyhow::{Context, Result, ensure};
use clap::{ArgGroup, Parser};
use serde::Deserialize;
use std::{env, fmt::Write, fs, path::PathBuf, process::Stdio};

const PUBLISHED: &str = "docs/research/resume-53c90568.json";

#[derive(Parser)]
#[command(
    bin_name = "cargo xtask resume",
    about = "Verify the interrupted search, including a lost writer and all 40 validation scores.",
    group(ArgGroup::new("action").args(["output", "check", "checkpoint", "uninterrupted"]))
)]
struct Options {
    /// Generate a fresh paired study, using a new file.
    #[arg(long, value_name = "FILE")]
    output: Option<PathBuf>,
    /// Check a different report alongside the two historical controls.
    #[arg(long, value_name = "FILE")]
    check: Option<PathBuf>,
    /// Start or resume the search, recording each completed fit in FILE.
    #[arg(long, value_name = "FILE")]
    checkpoint: Option<PathBuf>,
    /// Stop after N completed fits in total, counting any already saved.
    #[arg(long, requires = "checkpoint", value_name = "N", value_parser = clap::value_parser!(u8).range(1..=40))]
    stop_after: Option<u8>,
    /// Run all 40 fits once without writing checkpoints.
    #[arg(long)]
    uninterrupted: bool,
}

pub fn resume() -> Result<()> {
    let options = Options::parse_from(env::args().skip(1));
    if options.uninterrupted || options.checkpoint.is_some() {
        return search(options);
    }
    let path = if let Some(path) = options.output {
        new_report(&path)?;
        run(native_worker("resume")?.arg("--output").arg(&path))?;
        path
    } else {
        let path = options.check.unwrap_or_else(|| PUBLISHED.into());
        ensure!(path.is_file(), "missing study: {}", path.display());
        run(native_worker("check-resume")?.arg("--").arg(&path))?;
        path
    };
    let report: Report = serde_json::from_slice(&fs::read(path)?)?;
    print!("{}", report.results.summary()?);
    Ok(())
}

fn search(options: Options) -> Result<()> {
    let mut args = Vec::new();
    if let Some(path) = options.checkpoint {
        ensure!(
            !path.try_exists()? || path.is_file(),
            "expected a checkpoint file: {}",
            path.display()
        );
        args.extend(["--checkpoint".into(), path.into_os_string()]);
        if let Some(limit) = options.stop_after {
            args.extend(["--stop-after".into(), limit.to_string().into()]);
        }
    } else {
        args.push("--uninterrupted".into());
    }
    let output = native_worker("resume")?
        .args(args)
        .stderr(Stdio::inherit())
        .output()?;
    ensure!(output.status.success(), "search failed: {}", output.status);
    let job: Search = serde_json::from_slice(&output.stdout)?;
    let done = job.fits + job.skipped;
    println!(
        "Completed {done}/40 · {} new fits · {} already saved",
        job.fits, job.skipped
    );
    if let (Some(best), Some(means)) = (job.best, job.means) {
        println!(
            "Winner: candidate {best} · mean validation RMSE {:.6}",
            means.get(best).context("invalid winning candidate")?
        );
    } else {
        println!(
            "Next: candidate {}, fold {} (zero-based)",
            done / 5,
            done % 5
        );
    }
    println!(
        "History SHA-256: {}\nState SHA-256:   {}",
        job.history_sha256, job.state_sha256
    );
    Ok(())
}

#[derive(Deserialize)]
struct Search {
    fits: usize,
    skipped: usize,
    best: Option<usize>,
    means: Option<[f64; 8]>,
    history_sha256: String,
    state_sha256: String,
}

#[derive(Deserialize)]
struct Report {
    results: Results,
}

#[derive(Deserialize)]
struct Results {
    pairs: [Pair; 4],
    enough_work_saved: bool,
    writer: Writer,
}

#[derive(Deserialize)]
struct Writer {
    pairs: [WritePair; 10],
}

#[derive(Deserialize)]
struct WritePair {
    seconds: WriteTimes,
}

#[derive(Deserialize)]
struct WriteTimes {
    stream: f64,
    buffer: f64,
}

#[derive(Deserialize)]
struct Pair {
    interrupted: Timed,
    full: Timed,
    resumed: Timed,
}

#[derive(Deserialize)]
struct Timed {
    #[serde(flatten)]
    search: Search,
    elapsed_s: f64,
    process_s: f64,
}

fn median<const N: usize>(mut values: [f64; N]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    values[(N - 1) / 2].midpoint(values[N / 2])
}

impl Results {
    fn summary(&self) -> Result<String> {
        let first = &self.pairs[0].full.search;
        let saved = self.pairs[0].interrupted.search.fits;
        for pair in &self.pairs {
            let (full, resumed) = (&pair.full.search, &pair.resumed.search);
            ensure!(
                pair.interrupted.search.fits == saved
                    && pair.interrupted.search.skipped == 0
                    && full.fits == 40
                    && full.skipped == 0
                    && saved == 17
                    && resumed.skipped == saved
                    && resumed.fits == full.fits - saved
                    && full.state_sha256 == first.state_sha256
                    && resumed.state_sha256 == full.state_sha256
                    && resumed.history_sha256 == full.history_sha256
                    && resumed.best == full.best
                    && resumed.means == full.means,
                "restarted search does not match the uninterrupted search"
            );
        }
        let pass = 3 * saved >= first.fits;
        ensure!(pass == self.enough_work_saved, "wrong saved-work decision");
        let mut text = format!(
            "Saved {saved}/{} fits ({:.1}%) · one-third work threshold: {}\n\
             Paired changes are resume minus restart from scratch. Both totals include the first {saved} fits.\n",
            first.fits,
            100. * saved as f64 / first.fits as f64,
            if pass { "pass" } else { "fail" }
        );
        self.timing(&mut text, "Search", |job| job.elapsed_s)?;
        self.timing(&mut text, "Whole process", |job| job.process_s)?;
        let ratios = self
            .writer
            .pairs
            .each_ref()
            .map(|p| p.seconds.stream / p.seconds.buffer);
        ensure!(
            ratios.iter().all(|r| r.is_finite() && *r > 0.),
            "invalid writer ratio"
        );
        writeln!(
            text,
            "Same 23 checkpoints: buffered writes faster in {}/10 pairs · median stream / buffer {:.4}",
            ratios.iter().filter(|&&r| r > 1.).count(),
            median(ratios)
        )?;
        Ok(text)
    }

    fn timing(&self, text: &mut String, name: &str, clock: fn(&Timed) -> f64) -> Result<()> {
        let pairs = self.pairs.each_ref();
        let changes = pairs.map(|p| (clock(&p.resumed) - clock(&p.full)) * 1000.);
        let faster = changes.iter().filter(|&&change| change < 0.).count();
        // The prefix was paid either way. Add it inside each pair before
        // taking the median; the difference of column medians need not
        // equal the median of the four differences.
        let full = median(pairs.map(|p| clock(&p.interrupted) + clock(&p.full))) * 1000.;
        let resumed = median(pairs.map(|p| clock(&p.interrupted) + clock(&p.resumed))) * 1000.;
        writeln!(
            text,
            "{name}: resume faster in {faster}/4 pairs · median paired change {:+.3} ms",
            median(changes)
        )?;
        writeln!(
            text,
            "  Median total: restart {full:.3} ms · resume {resumed:.3} ms"
        )?;
        Ok(())
    }
}

#[test]
fn saving_fits_can_still_cost_more_process_time() -> Result<()> {
    let mut report: Report =
        serde_json::from_str(include_str!("../../../docs/research/resume-53c90568.json"))?;
    let text = report.results.summary()?;
    assert!(text.contains("17/40 fits (42.5%)"));
    assert!(text.contains("4/4 pairs · median paired change -10.111 ms"));
    assert!(text.contains("2/4 pairs · median paired change +602.669 ms"));
    assert!(text.contains("restart 4495.106 ms · resume 5002.444 ms"));
    assert!(text.contains("buffered writes faster in 10/10 pairs"));
    report.results.pairs[2].resumed.search.fits += 1;
    assert!(report.results.summary().is_err());
    Ok(())
}
