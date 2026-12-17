use super::*;

#[test]
fn query_archives_retain_all_trials_and_the_original_controls() -> Result<()> {
    for &(revision, fixture, hash) in ARCHIVES {
        let mut files = triplet(revision, fixture)?;
        assert_eq!(digest(&files.concat()), hash);
        let checked = check::read(Study::Query, &files)?;
        assert!(checked.text.contains("3,125 block resamples"));
        files.swap(1, 2);
        assert!(check::read(Study::Query, &files).is_err());
    }
    Ok(())
}

#[test]
fn a_shared_baseline_is_not_a_shared_control() -> Result<()> {
    // Both runs use the very same baseline wheel, driver, schedule and
    // answers. The first A/A is still not evidence for the second A/B.
    let [_, early, _] = triplet("d731c24", "mixed")?;
    let [pairs, _, current] = triplet("c31f5c0", "mixed")?;
    let err = check::read(Study::Query, &[pairs, early, current]).unwrap_err();
    assert!(err.to_string().contains("exact A/B report"));
    Ok(())
}

#[test]
fn an_order_balanced_schedule_may_still_be_a_different_experiment() -> Result<()> {
    let [ab, ..] = triplet("d731c24", "mixed")?;
    let report: Value = serde_json::from_slice(&ab)?;
    let mut shuffled = report.clone();
    let rows = shuffled["runs"].as_array_mut().unwrap();
    rows.swap(0, 2);
    rows.swap(1, 3);
    assert!(schedule(&shuffled).is_err());
    for key in [
        "inputs_sha256",
        "vocabulary_sha256",
        "query_sha256",
        "csr_sha256",
    ] {
        let mut changed = report.clone();
        for row in changed["runs"].as_array_mut().unwrap() {
            row["result"][key] = json!("a".repeat(64));
        }
        assert!(schedule(&changed).is_err(), "{key}");
    }
    Ok(())
}

#[test]
fn a_replay_needs_the_right_wrapper_and_unrounded_trials() -> Result<()> {
    let mut files = triplet("d731c24", "absent")?;
    let mut report: Value = serde_json::from_slice(&files[2])?;
    let path = "/runs/0/result/transform/median_ms";
    let median = report.pointer(path).unwrap().as_f64().unwrap();
    for (path, change) in [
        (path, json!(median.next_up())),
        ("/runs/0/result/transform/extra_mib", json!(91.)),
        ("/runs/0/result/transform/trials_ms/1", json!(-1.)),
        ("/runs/1/result/extension_sha256", json!("f".repeat(64))),
        ("/runs/2/result/wrapper_sha256", json!("a".repeat(64))),
        ("/runs/3/result/max_abs_error", json!(0.25)),
    ] {
        let mut bad = report.clone();
        *bad.pointer_mut(path).unwrap() = change;
        assert!(schedule(&bad).is_err(), "{path}");
    }
    // A consistent wrapper in every worker can still belong to another wheel.
    for row in report["runs"].as_array_mut().unwrap() {
        row["result"]["wrapper_sha256"] = json!("b".repeat(64));
    }
    schedule(&report)?;
    files[2] = serde_json::to_vec(&report)?;
    let err = check::read(Study::Query, &files).unwrap_err();
    assert!(err.to_string().contains("wrapper"));
    Ok(())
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
