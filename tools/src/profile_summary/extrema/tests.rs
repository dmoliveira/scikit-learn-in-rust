use super::*;

fn fixture() -> Result<Value> {
    let path = crate::root()?.join("docs/profiles/extrema-m5-497.json");
    Ok(serde_json::from_slice(&std::fs::read(path)?)?)
}

#[test]
fn replay_keeps_the_slowdown_and_the_uncertain_fit() -> Result<()> {
    let results = archive()?;
    // The same row-major clip won on Linux, split on the virtual M1
    // and lost on the local M5. Do not pool machines or launch orders.
    assert!(results.contains("11/12 | 1.0875 [1.0740, 1.1084]"));
    assert!(results.contains("6/10 | 1.0833 [0.9828, 1.1341] | 1.1913 | 0.8482"));
    assert!(results.contains("3/12 | 0.9760 [0.8583, 0.9943]"));
    assert!(results.contains("7/10 | 1.0024 [0.9999, 1.0121]"));
    assert!(results.contains("0/10 | 0.7290 [0.7207, 0.7752] | 0.7291 | 0.7290"));
    assert!(results.contains("0/12 | 0.7386 [0.7082, 0.7544]"));
    assert!(results.contains("12/12 | 10.4922 [10.2106, 11.1049]"));
    assert!(results.contains("47.625 → 47.594 (-0.031) | 16.547 → 16.547 (+0.000)"));
    // Keep the faster packed clips next to the slower Linux inverse
    // and the extra memory in the second virtual M1 recording.
    assert!(results.contains("10/10 | 1.2126 [1.1565, 1.2446] | 1.2329 | 1.1924"));
    assert!(results.contains("3/12 | 0.9979 [0.9912, 0.9988]"));
    assert!(results.contains("12/12 | 1.5113 [1.5017, 1.7872] | 1.5221 | 1.5108"));
    assert!(results.contains("44.594 → 44.531 (-0.062) | 16.547 → 16.594 (+0.047)"));
    assert!(results.contains("10/10 | 2.1411 [2.1313, 2.1762]"));
    assert!(results.contains("7/12 | 1.0044 [0.9539, 1.0486]"));
    Ok(())
}

#[test]
fn identical_grids_and_orders_do_not_make_the_two_studies_interchangeable() -> Result<()> {
    let layout = fixture()?;
    let path = crate::root()?.join("docs/profiles/extrema-packed-m5-497.json");
    let mut packed: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    assert!(summarize(&layout)?.starts_with("**MinMaxScaler layouts**"));
    assert!(summarize(&packed)?.starts_with("**MinMaxScaler packed row clipping**"));
    // The old candidate is now the baseline. Substituting even a whole
    // pair keeps both numerical answers and the launch order intact.
    for i in [158, 159] {
        assert_eq!(layout["runs"][i]["job"], packed["runs"][i]["job"]);
        packed["runs"][i] = layout["runs"][i].clone();
    }
    assert!(summarize(&packed).is_err());
    Ok(())
}

#[test]
fn equal_answers_cannot_excuse_unmatched_inverse_strides_or_shared_wrong_inputs() -> Result<()> {
    let mut report = fixture()?;
    let inverse = report["runs"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|r| r["job"]["operation"] == "Inverse" && r["job"]["layout"] == "Columns")
        .unwrap();
    inverse["result"]["input_strides"] = json!([WIDTH, 1]);
    assert!(summarize(&report).is_err());
    let mut report = fixture()?;
    // Feeding the clipped output to both inverses is consistent between
    // workers but no longer tests extrapolation, even with matching hashes.
    for row in report["runs"].as_array_mut().unwrap() {
        if row["job"]["operation"] == "Inverse" {
            row["result"]["input_sha256"] = json!(grid::GRID.clipped);
        }
    }
    assert!(summarize(&report).is_err());
    Ok(())
}

#[test]
fn balanced_reordering_and_relabelled_builds_do_not_replay_the_seed() -> Result<()> {
    let mut report = fixture()?;
    report["runs"].as_array_mut().unwrap()[..4].rotate_left(2);
    assert!(
        summarize(&report)
            .unwrap_err()
            .to_string()
            .contains("launch schedule")
    );
    let mut report = fixture()?;
    report["runs"][0]["result"]["scaler_sha256"] =
        report["runs"][1]["result"]["scaler_sha256"].clone();
    assert!(summarize(&report).is_err());
    Ok(())
}

#[test]
fn catch_broken_clocks_and_memory_even_in_the_last_pair() -> Result<()> {
    let original = fixture()?;
    for field in [
        "median_ms",
        "rows_per_second",
        "baseline_mib",
        "peak_mib",
        "extra_mib",
    ] {
        let mut changed = original.clone();
        changed["runs"][159]["result"]["operation"][field] = json!(999_999.);
        assert!(summarize(&changed).is_err(), "{field}");
    }
    Ok(())
}
