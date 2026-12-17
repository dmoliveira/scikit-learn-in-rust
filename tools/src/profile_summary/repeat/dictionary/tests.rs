use super::*;

#[test]
fn both_phases_need_the_original_rows_and_unrounded_trials() -> Result<()> {
    let [ab, ..] = triplet()?;
    let report: Value = serde_json::from_slice(&ab)?;
    let result = &report["runs"][0]["result"];
    let mut reordered = report.clone();
    // Exchange the two complete jobs. The launch slots still reverse
    // within each block, but it is no longer the registered schedule.
    let rows = reordered["runs"].as_array_mut().unwrap();
    rows.swap(0, 2);
    rows.swap(1, 3);
    assert!(schedule(&reordered).is_err());
    for (path, value) in [
        ("/job/rows", json!(QUERY)),
        ("/result/known_entries", json!(61_683)),
        ("/result/inputs_and_values_sha256", json!("f".repeat(64))),
        ("/result/vocabulary_sha256", json!("e".repeat(64))),
        ("/result/fit/trials_ms/5", json!(0.)),
        ("/result/fit/extra_mib", json!(1000.)),
        (
            "/result/fit/rows_per_second",
            result["transform"]["rows_per_second"].clone(),
        ),
        (
            "/result/transform/median_ms",
            json!(result["transform"]["median_ms"].as_f64().unwrap().next_up()),
        ),
        (
            "/result/transform/rows_per_second",
            result["fit"]["rows_per_second"].clone(),
        ),
    ] {
        let mut bad = report.clone();
        *bad["runs"][0].pointer_mut(path).unwrap() = value;
        assert!(schedule(&bad).is_err(), "{path}");
    }
    Ok(())
}

#[test]
fn a_dictionary_control_uses_one_matched_extension_and_wrapper_in_both_slots() -> Result<()> {
    let mut files = triplet()?;
    let checked = check::read(Study::Dictionary, &files)?;
    assert!(checked.text.contains("Dense, 16 | fit"));
    assert!(checked.text.contains("CSR, 4,096 | transform"));
    files.swap(1, 2);
    assert!(check::read(Study::Dictionary, &files).is_err());
    files.swap(1, 2);
    let aa: Value = serde_json::from_slice(&files[1])?;
    let bb: Value = serde_json::from_slice(&files[2])?;
    for key in ["extension_sha256", "wrapper_sha256"] {
        let mut wrong = aa.clone();
        for row in wrong["runs"].as_array_mut().unwrap() {
            row["result"][key] = bb["runs"][0]["result"][key].clone();
        }
        files[1] = serde_json::to_vec(&wrong)?;
        assert!(check::read(Study::Dictionary, &files).is_err(), "{key}");
    }
    Ok(())
}
