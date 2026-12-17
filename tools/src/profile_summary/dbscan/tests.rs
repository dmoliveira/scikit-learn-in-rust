use super::*;

const PUBLISHED: &str = include_str!("../../../../docs/research/dbscan-c7c81a3d.json");

#[test]
fn the_same_partition_has_opposite_timing_results() -> Result<()> {
    let report = parse_archive(PUBLISHED.as_bytes())?;
    let text = report.summary(&report)?.text;
    assert!(text.contains("384 clusters, 576 core rows and 192 noise rows"));
    assert!(text.contains("1482240 → 889344 bytes dense; 38404 → 23044 bytes CSR"));
    assert!(text.contains("one_hot | new_csr | 0.156 | 0.166 | 133.844 | 134.742 | 0.898"));
    assert!(text.contains("one_hot | old_csr / new_csr | 10 / 0 / 0 | 51.883 [36.724, 63.114]"));
    assert!(text.contains("boundary | old_csr / new_csr | 4 / 0 / 6 | 0.962 [0.870, 1.073]"));
    assert!(text.contains("boundary | sklearn_csr / new_csr | 0 / 0 / 10 | 0.471"));
    Ok(())
}

#[test]
fn a_repeat_may_rebuild_both_wheels_but_must_use_the_measured_sources() -> Result<()> {
    let archive = parse_archive(PUBLISHED.as_bytes())?;
    let mut repeat: Report = serde_json::from_str(PUBLISHED)?;
    repeat.results.library = Value::from("f".repeat(64));
    repeat.results.baseline.library = Value::from("e".repeat(64));
    repeat.check(&archive)?;
    repeat.results.baseline.library = repeat.results.library.clone();
    assert!(repeat.check(&archive).is_err());
    repeat.results.baseline.library = archive.results.baseline.library.clone();
    repeat.results.baseline.density_sha256 = repeat.files["src/cluster/density.rs"].clone();
    assert!(repeat.check(&archive).is_err());
    repeat.results.baseline.density_sha256 = archive.results.baseline.density_sha256.clone();
    repeat.files.remove("benchmarks/studies/dbscan.py");
    assert!(repeat.check(&archive).is_err());
    assert!(parse_archive(PUBLISHED.trim().as_bytes()).is_err());
    Ok(())
}

#[test]
fn matching_clusters_alone_cannot_identify_the_stored_rows() -> Result<()> {
    let archive = parse_archive(PUBLISHED.as_bytes())?;
    let mut changed: Report = serde_json::from_str(PUBLISHED)?;
    let cases = &mut changed.results.cases.0;
    cases[1].1.buffers.csr.components = cases[2].1.buffers.csr.components.clone();
    assert!(changed.check(&archive).is_err());
    let mut changed: Report = serde_json::from_str(PUBLISHED)?;
    changed.results.cases.0[0].1.source = GRAPHS[1].source.clone();
    assert!(changed.check(&archive).is_err());
    let mut changed: Report = serde_json::from_str(PUBLISHED)?;
    changed.results.partition = "0".repeat(64);
    assert!(changed.check(&archive).is_err());
    Ok(())
}

#[test]
fn neither_a_balanced_reorder_nor_swapped_workers_can_replay_seed_42() -> Result<()> {
    let archive = parse_archive(PUBLISHED.as_bytes())?;
    let mut changed: Report = serde_json::from_str(PUBLISHED)?;
    changed.results.orders.rotate_left(2);
    assert!(changed.check(&archive).is_err());
    changed.results.orders.rotate_right(2);
    changed.results.cases.0[0].1.trials[1].0.swap(0, 1);
    let err = changed.summary(&archive).unwrap_err();
    assert!(format!("{err:#}").contains("wrong worker order in round 2"));
    Ok(())
}

#[test]
fn damaged_samples_or_a_wrong_paired_range_invalidate_the_report() -> Result<()> {
    let archive = parse_archive(PUBLISHED.as_bytes())?;
    // Edit the raw bytes to keep the original object member order intact.
    for (before, after, reason) in [
        ("4.196458,", "", "invalid length"),
        ("4.196458", "0.0", "invalid wall time"),
        ("4.205,", "-4.205,", "invalid process CPU time"),
        ("4.205,", "4,", "finite floating point"),
        (
            "\"median_ms\": 3.960709",
            "\"median_ms\": 3.9",
            "wall median",
        ),
        (
            "\"extra_mib\": 7.9375",
            "\"extra_mib\": 7.0",
            "inconsistent RSS",
        ),
        ("1.1108014226358023", "1.111", "wrong median"),
        ("0.4199183110940884", "0.42", "wrong block range"),
    ] {
        let altered = PUBLISHED.replacen(before, after, 1);
        let err = serde_json::from_str::<Report>(&altered)
            .map_err(anyhow::Error::from)
            .and_then(|report| report.summary(&archive))
            .unwrap_err();
        assert!(format!("{err:#}").contains(reason), "{before}: {err:#}");
    }
    Ok(())
}
