//! A wheel comparison changes an extension and its adjacent wrapper. Check
//! both identities even in controls, where the launch slot is not the build.
use super::{check_rate, ratios, sha256, side, worker_hashes};
use crate::profile_summary::{measurement, median};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::fs;

pub(super) fn triplet(stem: &str) -> Result<[Vec<u8>; 3]> {
    let root = crate::root()?.join("docs/profiles");
    let read = |slot: &str| fs::read(root.join(format!("{stem}-{slot}.json")));
    Ok([read("ab")?, read("aa")?, read("bb")?])
}

pub(super) struct Wheels<'a> {
    builds: [&'a str; 2],
    fixed: Option<usize>,
    wrappers: [Option<&'a str>; 2],
    common: Option<(&'a str, &'a str)>,
}

impl<'a> Wheels<'a> {
    pub(super) fn new(report: &'a Value) -> Result<Self> {
        let repeat = report.get("repeat");
        let host = if let Some(repeat) = repeat {
            ensure!(
                report.get("host").is_none() && repeat["study"] == report["study"],
                "ambiguous control host or study"
            );
            &repeat["source_host"]
        } else {
            &report["host"]
        };
        ensure!(
            report["artifact"] == "extension"
                && report["threads"] == 1
                && host.as_str().is_some_and(|s| s.ends_with(" · release")),
            "expected a single-threaded release wheel study"
        );
        sha256(&report["runner_sha256"])?;
        sha256(&report["runner_sources_sha256"])?;
        Ok(Self {
            builds: worker_hashes(repeat.unwrap_or(report))?,
            fixed: repeat.map(side).transpose()?,
            wrappers: [None; 2],
            common: None,
        })
    }

    pub(super) fn check(&mut self, row: &'a Value, modules: &str) -> Result<usize> {
        let slot = side(row)?;
        let build = self.fixed.unwrap_or(slot);
        let result = &row["result"];
        let wrapper = sha256(&result["wrapper_sha256"])?;
        let env = (
            sha256(&result[modules])?,
            result["versions"]
                .as_str()
                .filter(|s| !s.is_empty())
                .context("missing versions")?,
        );
        ensure!(
            result["extension_sha256"] == self.builds[build]
                && *self.wrappers[build].get_or_insert(wrapper) == wrapper
                && *self.common.get_or_insert(env) == env,
            "extension, wrapper or environment changed"
        );
        Ok(slot)
    }
}

pub(super) fn phase(phase: &Value, rows: u64) -> Result<()> {
    ensure!(
        phase.as_object().is_some_and(|m| m.len() == 6)
            && phase["trials_ms"].as_array().is_some_and(|a| a.len() == 7),
        "expected seven timed calls and a memory pass"
    );
    check_rate(phase, rows)?;
    let [time, start, _, _] = measurement(phase)?;
    ensure!(
        start > 0. && phase["median_ms"].as_f64() == Some(time),
        "expected a measured RSS baseline and the exact middle trial"
    );
    Ok(())
}

// Compare unrounded endpoints. Even a range entirely above one may
// overlap a same-build range on a noisy schedule.
pub(super) fn comparison(times: [Vec<f64>; 3]) -> String {
    let [ab, aa, bb] = times.each_ref().map(|v| ratios::interval(v));
    let verdict = if ab.0 > 1. && ab.0 > aa.1 && ab.0 > bb.1 {
        "faster"
    } else if ab.1 < 1. && ab.1 < aa.0 && ab.1 < bb.0 {
        "slower"
    } else {
        "unclear"
    };
    let [main, before, after] = times.map(median);
    let show = |m: f64, (lo, hi): (f64, f64)| format!("{m:.4} [{lo:.4}, {hi:.4}]");
    format!(
        "{} | {} | {} | {verdict}",
        show(main, ab),
        show(before, aa),
        show(after, bb)
    )
}

#[test]
fn a_clear_change_must_pass_one_and_both_controls_before_rounding() {
    let verdict = |ab, aa, bb| comparison([vec![ab; 10], vec![aa; 10], vec![bb; 10]]);
    assert!(verdict(1.00000001, 1., 1.).ends_with("faster"));
    assert!(verdict(0.99999999, 1., 1.).ends_with("slower"));
    assert!(verdict(1.01, 1.01, 1.).ends_with("unclear"));
    assert!(verdict(0.99, 1., 0.98).ends_with("unclear"));
    assert!(verdict(1., 0.99, 0.99).ends_with("unclear"));
}
