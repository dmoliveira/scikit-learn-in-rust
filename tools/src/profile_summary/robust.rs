//! Each RobustScaler worker measures three phases on the same fitted
//! model. Check the sorted oracle, query streams and launches before ratios.
use super::{fingerprint::hex, measurement, paired, repeat::check_rate, side, worker_hashes};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};
mod run;
pub use run::{archive, run};

const TRAIN: u64 = 65_538;
const HELD: u64 = 4_097;
const TASKS: [&str; 3] = ["fit", "transform", "inverse"];
const PATTERNS: [&str; 3] = ["Shuffled", "Ties", "Ordered"];
pub(super) const RUNNER: &str = "06ede91d9a2cd17122955588b4cfecaab6dc13aa0723bfea35f3665bfcc8decd";
// The original sort worker also checks every statistic by direct weighted
// interpolation and every held-out cell by scalar arithmetic. Pin its
// input and output bytes separately, including signed zeros and NaNs.
const GRID: [(&str, &str); 3] = [
    (
        "b9aa9f0fca5f3229a8b58733066c5f7031d94f4ce0c62ae84f4fed82d1c0833e",
        "ded31c43495b46d2bd17bd84f5c754104d99343443584a7bdba818d0a2a8efda",
    ),
    (
        "4bf8f73f6afedda5db0e7904ff60eb3d5b7312a42e7da30a488c469f5956dd91",
        "e8b7f2a84f1e01393b32af430c8104f44c6667ab05ae3e3bdc428bc679eca81e",
    ),
    (
        "eb5bc6b61f8a4090e64b1d1e17917e2b8ba3bac1395ba6e6762a16526b4c0a9b",
        "f0366a65f162719ac001751341de431bac67567257443521b1dd9aa675540c4b",
    ),
];

pub(super) fn summarize(report: &Value) -> Result<String> {
    let [a, b] = worker_hashes(report)?.map(|h| &h[..12]);
    let host = report["host"].as_str().context("missing host")?;
    ensure!(
        report["study"] == "robust-v1"
            && report["rows"] == TRAIN
            && report["holdout"] == HELD
            && report["features"] == 17
            && report["threads"] == 1
            && host.ends_with(" · release")
            && report.get("repeat").is_none()
            && report.get("artifact").is_none(),
        "expected the one-thread release RobustScaler study"
    );
    let seed = report["order_seed"].as_u64().context("missing seed")?;
    let (rounds, expected) = match seed {
        167 => (
            10,
            "94fe1f1b274f2fe3cb557636099a244dcc57517fedc3f282320c8cdf55fe56f9",
        ),
        731 => (
            12,
            "cb9af431f9c48862e89b5888d397e136a221cb66735c00794d108170313d380d",
        ),
        _ => anyhow::bail!("expected order seed 167 or 731"),
    };
    let runs = report["runs"].as_array().context("missing worker log")?;
    ensure!(
        runs.len() == 2 * rounds * PATTERNS.len(),
        "wrong worker count"
    );
    let mut cases: [paired::Case; TASKS.len() * PATTERNS.len()] = Default::default();
    let mut schedule = Sha256::new();
    for (i, [left, right]) in runs.as_chunks::<2>().0.iter().enumerate() {
        let round = i / PATTERNS.len() + 1;
        let job = &left["job"];
        let index = PATTERNS
            .iter()
            .position(|s| job["pattern"] == *s)
            .context("unknown pattern")?;
        let first = side(left)?;
        schedule.update([index as u8, first as u8]);
        ensure!(
            left["round"] == round
                && right["round"] == round
                && *job == right["job"]
                && job["repeats"] == 7
                && job.as_object().is_some_and(|o| o.len() == 2)
                && first != side(right)?
                && cases[index].rounds() + 1 == round,
            "unmatched or duplicate pair at worker {}",
            2 * i + 1
        );
        let (input, output) = GRID[index];
        let mut phases = [[[0.; 4]; 2]; TASKS.len()];
        for (build, result) in [(first, &left["result"]), (1 - first, &right["result"])] {
            ensure!(
                result.as_object().is_some_and(|o| o.len() == 6)
                    && result["runner_sources_sha256"] == RUNNER
                    && result["inputs_sha256"] == input
                    && result["outputs_sha256"] == output,
                "wrong measurement source, inputs or answers in round {round} for {job}"
            );
            for (task, pair) in TASKS.iter().zip(&mut phases) {
                let phase = &result[*task];
                ensure!(
                    phase["trials_ms"].as_array().is_some_and(|t| t.len() == 7),
                    "expected seven trials"
                );
                check_rate(phase, if *task == "fit" { TRAIN } else { HELD })?;
                let data =
                    measurement(phase).with_context(|| format!("{job}, {task}, round {round}"))?;
                ensure!(data[1] > 0. && data[3] >= 0., "invalid RSS");
                pair[build] = data;
            }
        }
        for (task, pair) in phases.into_iter().enumerate() {
            cases[task * PATTERNS.len() + index].push(pair, first);
        }
    }
    ensure!(
        hex(schedule) == expected,
        "different seed-{seed} launch schedule"
    );
    let tables = paired::tables("Training", &cases, &TASKS, &PATTERNS)?;
    Ok(format!(
        "**RobustScaler** · {host}\n\n\
        {} fresh workers · 7 calls per phase · seed {seed} · baseline `{a}` → current `{b}`\n\n\
        Checked 65,538 training rows, 17 features and two independent sets of 4,097 queries. \
        Ties include missing readings. The inverse uses its own scores.\n\n{tables}",
        runs.len()
    ))
}

#[cfg(test)]
mod tests {
    use super::super::frozen;
    use super::*;
    use run::SEEDS;
    use serde_json::json;
    use std::fs;

    #[test]
    fn catch_a_balanced_reshuffle_and_shared_wrong_answers() -> Result<()> {
        let path = crate::root()?.join("docs/profiles/robust-separate-167.json");
        let report: Value = serde_json::from_slice(&fs::read(path)?)?;
        let mut changed = report.clone();
        changed["runs"].as_array_mut().unwrap()[..4].rotate_left(2);
        assert!(
            summarize(&changed)
                .unwrap_err()
                .to_string()
                .contains("launch schedule")
        );
        for field in ["inputs_sha256", "outputs_sha256", "runner_sources_sha256"] {
            let mut changed = report.clone();
            for run in changed["runs"].as_array_mut().unwrap() {
                run["result"][field] = json!("a".repeat(64));
            }
            assert!(super::super::summarize(&changed).is_err(), "{field}");
        }
        for task in TASKS {
            let mut changed = report.clone();
            changed["runs"][59]["result"][task]["rows_per_second"] = json!(1.);
            assert!(summarize(&changed).is_err(), "{task}");
        }
        Ok(())
    }

    #[test]
    fn retain_the_ordered_and_tied_losses_alongside_the_shuffled_wins() -> Result<()> {
        let pilots = archive()?;
        assert_eq!(pilots.matches(" fresh workers · ").count(), 19);
        assert!(pilots.contains("12/12 | 3.6270 [3.6051, 3.6311]"));
        assert!(pilots.contains("3/12 | 0.9972 [0.9966, 0.9977]"));
        assert!(pilots.contains("2/10 | 0.9287 [0.8809, 0.9964]"));
        assert!(pilots.contains("7/12 | 1.0400 [0.9503, 1.1516]"));
        assert!(pilots.contains("12/12 | 2.8310 [2.6895, 2.9353]"));
        assert!(pilots.contains("3/10 | 0.9401 [0.8842, 0.9919]"));
        assert!(pilots.contains("0.547 → 0.656 (+0.109)"));
        assert!(pilots.contains("0/10 | 0.3233 [0.3120, 0.3297]"));
        assert!(pilots.contains("0/10 | 0.6681 [0.6648, 0.7012]"));
        assert!(pilots.contains("10/10 | 3.0557 [2.9389, 3.1439]"));
        assert!(pilots.contains("12/12 | 1.3048 [1.2810, 1.3483]"));
        assert!(pilots.contains("0/12 | 0.8062 [0.7989, 0.8399]"));
        assert!(pilots.contains("0/10 | 0.8407 [0.8290, 0.8885]"));
        assert!(pilots.contains("2/10 | 0.9709 [0.9419, 0.9890]"));
        assert!(pilots.contains("11/12 | 1.2883 [1.2867, 1.2962]"));
        assert!(pilots.contains("10/10 | 1.5683 [1.5576, 1.6043]"));
        assert!(pilots.contains("12/12 | 1.7179 [1.7086, 1.7328]"));
        assert!(pilots.contains("4/10 | 0.9429 [0.9411, 0.9950]"));
        assert!(pilots.contains("7/12 | 1.0851 [0.8726, 1.1816] | 1.1583 | 0.6767"));
        assert!(pilots.contains("11/12 | 1.1445 [1.0759, 1.1920]"));
        Ok(())
    }

    #[test]
    fn the_second_schedule_must_match_both_executables() -> Result<()> {
        let root = crate::root()?.join("docs/profiles");
        let first = fs::read(root.join("robust-m5-167.json"))?;
        let copy = fs::read(root.join("robust-copy-731.json"))?;
        // Same host, seed, final worker and all numerical results. The
        // earlier pilot compared against the partition build, not sorting.
        let err = frozen::pair("robust", [&first, &copy], SEEDS, None, summarize).unwrap_err();
        assert!(err.to_string().contains("frozen binaries"));
        // Conversely, the fit pilots have the same baseline as the packed
        // study. Accidentally pairing a rejected candidate must also fail.
        let first = fs::read(root.join("robust-packed-m5-167.json"))?;
        let pilot = fs::read(root.join("robust-first-m5-731.json"))?;
        let err = frozen::pair("robust", [&first, &pilot], SEEDS, None, summarize).unwrap_err();
        assert!(err.to_string().contains("frozen binaries"));
        Ok(())
    }
}
