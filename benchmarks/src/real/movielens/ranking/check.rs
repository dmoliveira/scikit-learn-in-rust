//! Offline checks for the two four-pair MovieLens studies. Compare answers
//! with the stable sort before using any of the recorded measurements.
use anyhow::{Context, Result, ensure};
use chrono::DateTime;
use serde_json::Value;
use sha2::{Digest, Sha256};
use sklearn_bench::builds::hex;
use std::{cmp::Ordering, collections::BTreeMap, fmt::Write, fs, path::PathBuf};

const ORACLE: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../docs/research/movie-ranking-f3888929-oracle.json"
));
// This worker predates separate query totals and warm/fallback timings.
const EARLY: &str = "4527321173eb3d93e3eddd9902656a6d53d0706e";
type Measurements = BTreeMap<String, f64>;

pub(super) fn archives(paths: &[PathBuf], replay: bool) -> Result<()> {
    ensure!(
        hex(Sha256::new().chain_update(ORACLE))
            == "a855333e7a1e2fa8a89ecb74cd0c6bffe7022b2e5fda6b25695f18fc6523ff1c",
        "the published full-sort reference changed"
    );
    let oracle: Value = serde_json::from_slice(ORACLE)?;
    for path in paths {
        let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let study: Value = serde_json::from_slice(&bytes)?;
        if replay && study.get("rounds").is_none() {
            // Standalone runs, including the historical pre-fingerprint
            // report, are checked against the reconstructed user scores.
            continue;
        }
        let summary =
            summarize(&study, &oracle).with_context(|| format!("checking {}", path.display()))?;
        println!("## {}\n\n{summary}", path.display());
    }
    Ok(())
}

fn identity<'a>(report: &'a Value, field: &str, len: usize) -> Result<&'a str> {
    report[field]
        .as_str()
        .filter(|s| {
            s.len() == len
                && s.bytes()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        })
        .with_context(|| format!("invalid {field}"))
}

fn measure(report: &Value, oracle: &Value, early: bool) -> Result<Measurements> {
    for key in [
        "dataset",
        "split",
        "bootstrap",
        "metrics",
        "candidates",
        "relevance_stars",
        "k",
        "rank",
        "epochs",
        "seed",
    ] {
        ensure!(report[key] == oracle[key], "different {key}");
    }
    ensure!(
        report.get("full_sort").map_or(early, |v| v == false),
        "expected a timed top-ten run"
    );
    let number = |v: &Value, key: &str| {
        v[key]
            .as_f64()
            .filter(|&x| x > 0.)
            .with_context(|| format!("invalid {key}"))
    };
    let rss = &report["rss_mib"];
    let start = number(rss, "baseline")?;
    let peak = number(rss, "peak")?;
    ensure!(
        peak >= start && rss["growth"].as_f64() == Some(peak - start),
        "invalid RSS"
    );
    let elapsed = number(report, "elapsed_s")?;
    let mut measured = number(report, "factor_fit_s")?;
    let mut values = Measurements::from([
        ("Elapsed (s)".into(), elapsed),
        ("Fit factors (s)".into(), measured),
        ("RSS start (MiB)".into(), start),
        ("RSS peak (MiB)".into(), peak),
        ("RSS extra (MiB)".into(), peak - start),
    ]);
    if !early {
        let popularity = number(report, "popularity_fit_s")?;
        measured += popularity;
        values.insert("Fit popularity (s)".into(), popularity);
    }
    for method in ["popularity", "item_cosine", "pairwise"] {
        let row = &report[method];
        let reference = &oracle[method];
        for (key, expected) in reference.as_object().context("missing oracle method")? {
            if !key.contains("query_") {
                ensure!(row.get(key) == Some(expected), "{method}: different {key}");
            }
        }
        let total = if early {
            elapsed
        } else {
            let seconds = number(row, "query_total_s")?;
            values.insert(format!("{method} queries (s)"), seconds);
            measured += seconds;
            seconds
        };
        for (prefix, cohort) in [
            ("", "all"),
            ("warm_", "warm"),
            ("no_past_likes_", "fallback"),
        ] {
            if early && !prefix.is_empty() {
                continue;
            }
            let [p50, p95]: [f64; 2] =
                serde_json::from_value(row[format!("{prefix}query_ms_p50_p95")].clone())
                    .with_context(|| format!("{method} {cohort}: expected p50 and p95"))?;
            ensure!(
                p50 > 0. && p50 <= p95 && p95 <= total * 1000.,
                "{method} {cohort}: invalid query times"
            );
            values.insert(format!("{method} {cohort} p50 (ms)"), p50);
            values.insert(format!("{method} {cohort} p95 (ms)"), p95);
        }
    }
    ensure!(measured <= elapsed, "measured phases exceed elapsed time");
    Ok(values)
}

fn summarize(study: &Value, oracle: &Value) -> Result<String> {
    let runs = study["rounds"]
        .as_array()
        .context("expected a paired archive")?;
    ensure!(
        runs.len() == 8 && study["threads"] == 1,
        "expected four one-thread pairs"
    );
    let host = runs[0]["report"]["system"]
        .as_str()
        .filter(|v| !v.is_empty())
        .context("missing system")?;
    let mut ids = [None; 2];
    let mut samples = [Vec::new(), Vec::new()];
    let mut previous = None;
    let mut order = String::new();
    for (i, run) in runs.iter().enumerate() {
        let worker = run["worker"].as_str().context("missing worker")?;
        ensure!(
            run["order"] == i && matches!(worker, "base" | "new"),
            "invalid run {i}"
        );
        let time =
            DateTime::parse_from_rfc3339(run["start_utc"].as_str().context("missing start")?)?;
        ensure!(
            previous.is_none_or(|t| time > t),
            "launch times out of order at {i}"
        );
        previous = Some(time);
        let side = usize::from(worker == "new");
        ensure!(
            samples[side].len() == i / 2,
            "repeated worker in pair {}",
            i / 2 + 1
        );
        order.push(['A', 'B'][side]);
        let report = &run["report"];
        let id = (
            identity(report, "revision", 40)?,
            identity(report, "worker_sha256", 64)?,
        );
        ensure!(
            *ids[side].get_or_insert(id) == id && report["system"] == host,
            "worker or host changed at {i}"
        );
        samples[side]
            .push(measure(report, oracle, id.0 == EARLY).with_context(|| format!("run {i}"))?);
    }
    ensure!(
        order
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .all(|[first, _, second, _]| first != second),
        "expected reversed pairs"
    );
    let [(a, left), (b, right)] = ids.map(Option::unwrap);
    ensure!(
        left != right,
        "identical worker digests measure repeatability, not two builds"
    );
    ensure!(a != b, "expected two revisions");

    let mut out = format!(
        "{host} · {order}\n\n- A `{a}` · SHA-256 `{left}`\n- B `{b}` · SHA-256 `{right}`\n\n\
         All eight runs match the published full sort. Medians across four pairs. \
         Time ratio = median(A/B within each pair); above one favors B.\n\n"
    );
    if a == EARLY || b == EARLY {
        out.push_str("Worker `45273211` lacks cohort timings, query totals and popularity fit time. Only shared measurements follow.\n\n");
    }
    table(&mut out, samples)?;
    Ok(out)
}

fn table(out: &mut String, samples: [Vec<Measurements>; 2]) -> Result<()> {
    out.push_str("| Measurement | A | B | B lower / equal / higher | Time ratio |\n|---|---:|---:|---:|---:|\n");
    let median = |mut data: Vec<f64>| {
        data.sort_unstable_by(f64::total_cmp);
        data[1].midpoint(data[2])
    };
    for key in samples[0][0]
        .keys()
        .filter(|k| samples[1][0].contains_key(*k))
    {
        let column = |side: usize| samples[side].iter().map(|s| s[key]).collect::<Vec<_>>();
        let (x, y) = (column(0), column(1));
        let (mut lo, mut eq, mut hi) = (0, 0, 0);
        let mut ratios = Vec::new();
        for (&a, &b) in x.iter().zip(&y) {
            match b.total_cmp(&a) {
                Ordering::Less => lo += 1,
                Ordering::Equal => eq += 1,
                Ordering::Greater => hi += 1,
            }
            if !key.ends_with("(MiB)") {
                ensure!(
                    (a / b).is_finite() && a / b > 0.,
                    "invalid time ratio for {key}"
                );
                ratios.push(a / b);
            }
        }
        let ratio = if ratios.is_empty() {
            "—".to_string()
        } else {
            format!("{:.4}", median(ratios))
        };
        writeln!(
            out,
            "| {key} | {:.6} | {:.6} | {lo} / {eq} / {hi} | {ratio} |",
            median(x),
            median(y)
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn read(file: &str) -> Value {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../docs/research")
            .join(file);
        serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
    }

    #[test]
    fn published_pairs_show_regressions_and_omit_unmeasured_cohorts() -> Result<()> {
        let oracle = serde_json::from_slice(ORACLE)?;
        let early = summarize(&read("movie-ranking-f3888929-pairs.json"), &oracle)?;
        assert!(early.contains("0 / 0 / 4 | 0.4795"));
        assert!(!early.contains("warm p95"));
        let later = summarize(&read("movie-ranking-4413fc16-pairs.json"), &oracle)?;
        assert!(later.contains("3 / 0 / 1 | 1.3003"));
        assert!(
            later.contains("pairwise warm p95 (ms) | 1.380771 | 0.218271 | 4 / 0 / 0 | 5.9576")
        );
        Ok(())
    }

    #[test]
    fn a_second_revision_label_does_not_identify_a_second_executable() {
        let oracle = serde_json::from_slice(ORACLE).unwrap();
        let mut study = read("movie-ranking-4413fc16-pairs.json");
        let digest = study["rounds"][0]["report"]["worker_sha256"].clone();
        for run in study["rounds"].as_array_mut().unwrap() {
            run["report"]["worker_sha256"] = digest.clone();
        }
        assert!(
            summarize(&study, &oracle)
                .unwrap_err()
                .to_string()
                .contains("repeatability")
        );
    }

    #[test]
    fn reject_unpaired_or_corrupt_evidence() {
        let oracle = serde_json::from_slice(ORACLE).unwrap();
        let valid = read("movie-ranking-4413fc16-pairs.json");
        for (path, bad) in [
            ("/worker", json!("base")),
            ("/order", json!(3)),
            ("/report/system", json!("another machine")),
            ("/report/elapsed_s", json!(0.001)),
            ("/report/rss_mib/growth", json!(0.)),
            ("/report/pairwise/query_ms_p50_p95", json!([2., 1.])),
            ("/report/item_cosine/warm_query_ms_p50_p95", Value::Null),
            ("/report/popularity/ordered_sha256", json!("0".repeat(64))),
            ("/report/item_cosine/user_ci95/2/1", json!(0.)),
            ("/report/split/eligible", json!(1)),
        ] {
            let mut study = valid.clone();
            *study["rounds"][0].pointer_mut(path).unwrap() = bad;
            assert!(summarize(&study, &oracle).is_err(), "{path}");
        }
    }
}
