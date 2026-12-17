use super::*;

const PUBLISHED: &str = include_str!("../../../../docs/research/centroid-a78092bc.json");

#[test]
fn a_stable_wide_crossover_does_not_generalize_to_narrow_documents() -> Result<()> {
    let archive = parse_archive(PUBLISHED.as_bytes())?;
    let out = archive.summary(&archive)?;
    assert!(
        out.contains("128 | 3.953 [3.945, 3.961] | 10/10 | 5, 112, 28, 55, 6, 18, 12, 1, 17, 6")
    );
    assert!(out.contains("2048 | 63.922 [63.898, 63.938] | 10/10 | 2, 2, 2, 2, 2, 2, 2, 2, 2, 2"));
    assert!(out.contains("2048 · fit | new_csr | 0.290 | 0.287 | 151.938 | 152.641 | 0.711"));
    assert!(
        out.contains("2048 · predict | sklearn_csr / new_csr | 0 / 0 / 10 | 0.035 [0.030, 0.045]")
    );
    Ok(())
}

#[test]
fn a_tied_total_is_not_a_win() {
    assert_eq!(first_cheaper([90, 110], [13, 3]), Some(3));
    assert_eq!(first_cheaper([90, 110], [3, 3]), None);
    assert_eq!(first_cheaper([90, 90], [2, 4]), None);
    assert_eq!(first_cheaper([90, 90], [4, 2]), Some(1));
    assert_eq!(first_cheaper([91, 90], [2, 4]), Some(0));
}

#[test]
fn both_extension_identities_and_the_previous_rounding_are_required() -> Result<()> {
    let archive = parse_archive(PUBLISHED.as_bytes())?;
    let mut copy: Report = serde_json::from_str(PUBLISHED)?;
    copy.results.library = Value::from("a".repeat(64));
    copy.results.baseline.library = Value::from("b".repeat(64));
    copy.check(&archive)?;
    copy.results.baseline.library = copy.results.library.clone();
    assert!(copy.check(&archive).is_err());
    copy.results.baseline.library = archive.results.baseline.library.clone();
    copy.results.baseline.files.remove("src/neighbors.rs");
    assert!(copy.check(&archive).is_err());
    let duplicated = PUBLISHED.replacen(
        "\"src/neighbors.rs\":",
        "\"src/neighbors.rs\":\"other\", \"src/neighbors.rs\":",
        1,
    );
    assert!(serde_json::from_str::<Report>(&duplicated).is_err());
    let mut copy: Report = serde_json::from_str(PUBLISHED)?;
    let case = &mut copy.results.cases.0[0].1;
    let old = &mut case
        .checks
        .0
        .iter_mut()
        .find(|(name, _)| name == "old_dense")
        .unwrap()
        .1;
    old.centers = case.exact_centers.clone();
    old.max_error = 0.;
    assert!(copy.check(&archive).is_err());
    assert!(parse_archive(PUBLISHED.trim().as_bytes()).is_err());
    Ok(())
}

#[test]
fn do_not_pair_a_reordered_or_incomplete_run() -> Result<()> {
    let archive = parse_archive(PUBLISHED.as_bytes())?;
    let mut copy: Report = serde_json::from_str(PUBLISHED)?;
    copy.results.orders.rotate_left(2);
    assert!(copy.check(&archive).is_err());
    copy.results.orders.rotate_right(2);
    copy.results.cases.0.swap(0, 1);
    assert!(copy.check(&archive).is_err());
    copy.results.cases.0.swap(0, 1);
    copy.results.cases.0[1].1.trials[2].0.swap(1, 2);
    assert!(
        format!("{:#}", copy.summary(&archive).unwrap_err())
            .contains("wrong worker order in round 3")
    );
    Ok(())
}

#[test]
fn a_valid_fit_does_not_excuse_a_damaged_prediction() -> Result<()> {
    let archive = parse_archive(PUBLISHED.as_bytes())?;
    for (before, after, reason) in [
        ("df66460488f7d87f", "d066460488f7d87f", "predictions"),
        (
            "\"input_bytes\": 380680",
            "\"input_bytes\": 380679",
            "input bytes",
        ),
        ("0.799,", "-0.799,", "process CPU time"),
        ("0.799,", "0.7990001,", "process CPU time"),
        ("0.856542,", "0.8565425,", "wall time"),
        (
            "\"median_ms\": 0.337625",
            "\"median_ms\": 0.3",
            "wall median",
        ),
        (
            "\"extra_mib\": 0.171875",
            "\"extra_mib\": 0.0",
            "inconsistent RSS",
        ),
        ("0.4960305330664503", "0.49", "wrong block range"),
    ] {
        let altered: Report = serde_json::from_str(&PUBLISHED.replacen(before, after, 1))?;
        let err = altered.summary(&archive).unwrap_err();
        assert!(format!("{err:#}").contains(reason), "{before}: {err:#}");
    }
    Ok(())
}
