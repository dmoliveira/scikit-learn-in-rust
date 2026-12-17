use super::*;
use std::{fs, path::PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn original() -> Result<super::super::Report> {
    super::super::parse_archive(&fs::read(root().join(super::super::ARCHIVE))?)
}

#[test]
fn both_hosted_bounds_must_clear_one_before_rounding() -> Result<()> {
    let original = original()?;
    let dir = root().join(archive::ROOT);
    let linux = archive::LINUX.load(&dir, &original)?;
    let mac = archive::MACOS.load(&dir, &original)?;
    let local = archive::M5.load(&dir, &original)?;
    let x86 = Summary::collect(&linux, &linux)?;
    let arm = Summary::collect(&mac, &linux)?;
    let m5 = Summary::collect(&local, &linux)?;
    assert_eq!(decision(x86.lower, arm.lower), "pass");
    assert_eq!(decision(1., arm.lower), "not met");
    assert_eq!(decision(x86.lower, 1_f64.next_down()), "not met");
    assert_eq!(decision(x86.lower, 1_f64.next_up()), "pass");
    assert!(x86.wide.contains("42.158 [41.885, 43.503] | 10/10"));
    assert!(x86.controls.contains("2048 · fit | +44.123 | +35.968"));
    assert!(arm.wide.contains("0.825 [0.353, 1.215] | 5/10"));
    assert!(arm.controls.contains("9/10 | 23/50"));
    assert!(
        arm.crossovers
            .contains("never, 16, 5, never, 217, 5, never, 24, never, never")
    );
    assert!(
        m5.controls
            .contains("2048 · off_grid | +1485.187 | -612.021 | 1.089")
    );
    assert!(m5.ratios.contains("0.825 [0.749, 0.886]"));
    for summary in [x86, arm, m5] {
        assert_eq!(summary.costs.lines().count(), 40);
        assert_eq!(summary.ratios.lines().count(), 40);
        assert_eq!(summary.crossovers.lines().count(), 12);
    }
    Ok(())
}

#[test]
fn identical_decisions_are_not_proof_of_the_off_grid_input() -> Result<()> {
    let dir = root().join(archive::ROOT);
    let pinned = archive::LINUX.load(&dir, &original()?)?;
    let mut fresh = archive::fresh(&dir.join("arm64"))?;
    fresh.check(&pinned)?;
    let checks = &mut fresh.results.cases.0[1].1.checks.0;
    assert_eq!(checks[0].1.decisions, checks[1].1.decisions);
    assert_ne!(checks[0].1.source, checks[1].1.source);
    checks[1].1.source = checks[0].1.source.clone();
    assert!(
        fresh
            .check(&pinned)
            .unwrap_err()
            .to_string()
            .contains("off_grid")
    );
    let mut fresh = archive::fresh(&dir.join("arm64"))?;
    fresh.results.cases.0[0].1.checks.0[2].1.nnz = 2880;
    assert!(
        fresh
            .check(&pinned)
            .unwrap_err()
            .to_string()
            .contains("single")
    );
    Ok(())
}

#[test]
fn reject_mixed_builds_and_a_second_copy_of_a_release() -> Result<()> {
    let dir = root().join(archive::ROOT);
    let linux = archive::LINUX.load(&dir, &original()?)?;
    let log = fs::read_to_string(dir.join("x86_64/builds.jsonl"))?;
    let mac = fs::read(dir.join("arm64/builds.jsonl"))?;
    assert!(archive::builds(&linux, &mac).is_err());
    let mut rows = log
        .lines()
        .map(serde_json::from_str::<Value>)
        .collect::<Result<Vec<_>, _>>()?;
    rows[1]["wheel"] = rows[0]["wheel"].clone();
    let duplicate = format!("{}\n{}", rows[0], rows[1]);
    assert!(
        archive::builds(&linux, duplicate.as_bytes())
            .unwrap_err()
            .to_string()
            .contains("distinct")
    );
    let temp = tempfile::tempdir()?;
    let folder = temp.path().join("x86_64");
    fs::create_dir(&folder)?;
    fs::copy(
        dir.join("x86_64/centroid-grid.json"),
        folder.join("centroid-grid.json"),
    )?;
    fs::write(folder.join("builds.jsonl"), format!("{log}\n"))?;
    let error = archive::input(
        &folder.join("centroid-grid.json"),
        temp.path(),
        &original()?,
    )
    .err()
    .context("expected changed build log")?;
    assert!(error.to_string().contains("changed archive"));
    Ok(())
}

#[test]
fn check_launch_slots_host_conditions_and_actual_recording_order() -> Result<()> {
    let dir = root().join(archive::ROOT);
    let pinned = archive::LINUX.load(&dir, &original()?)?;
    let mut fresh = archive::fresh(&dir.join("m5"))?;
    fresh.results.orders.rotate_left(2);
    assert!(fresh.check(&pinned).is_err());
    fresh.results.orders.rotate_right(2);
    fresh.results.cases.0[0].1.trials[0].0.swap(1, 3);
    let err = Summary::collect(&fresh, &pinned)
        .err()
        .context("expected reordered repeat")?;
    assert!(format!("{err:#}").contains("wrong worker order"));
    fresh.results.after.utc = fresh.results.before.utc.clone();
    assert!(fresh.check(&pinned).is_err());
    fresh.results.after.utc = "2027-02-29T00:00:00+00:00".into();
    assert!(fresh.check(&pinned).is_err());
    fresh.results.after.utc = "2027-03-01T00:00:00+00:00".into();
    fresh.check(&pinned)?;
    fresh.results.after.load[1] = -1.;
    assert!(fresh.check(&pinned).is_err());
    let swapped = r#"{"fit":0,"batch":1,"single":3,"off_grid":2}"#;
    let duplicate = r#"{"fit":0,"batch":1,"off_grid":2,"off_grid":3}"#;
    for invalid in [swapped, duplicate] {
        assert!(serde_json::from_str::<Stages<usize>>(invalid).is_err());
    }
    Ok(())
}

#[test]
fn a_valid_count_batch_cannot_excuse_damaged_controls() -> Result<()> {
    let dir = root().join(archive::ROOT);
    let linux = archive::LINUX.load(&dir, &original()?)?;
    let raw = fs::read_to_string(dir.join("x86_64/centroid-grid.json"))?;
    for (value, reason) in [
        ("0.678072", "wall time"),
        ("0.674719", "process CPU time"),
        ("0.00390625", "inconsistent RSS"),
        (
            "0.9925968829974918",
            "wrong block range for grid_repeat/grid",
        ),
    ] {
        let damaged: Report = serde_json::from_str(&raw.replacen(value, "-1.0", 1))?;
        let err = Summary::collect(&damaged, &linux)
            .err()
            .context("expected invalid control")?;
        assert!(format!("{err:#}").contains(reason), "{err:#}");
    }
    Ok(())
}
