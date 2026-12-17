use super::*;

#[test]
fn changed_query_below_a_swapped_branch_and_tampered_cut_count() -> Result<()> {
    let root = Path::new("..").join(ROOT);
    let data = Housing::load(&root)?;
    let traces = root.join("traces");
    let hosts = archive::captures(&traces, &data.y)?;
    let pair = compare(&data, &hosts, 1081)?;
    let mut saved: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(traces.join("comparison.json"))?)?;
    report::check(&hosts, &pair, saved.clone())?;
    let switched: Vec<_> = pair
        .changed
        .iter()
        .filter(|c| c.switched.contains(&1081))
        .collect();
    assert_eq!(switched.len(), 1);
    let cut = switched[0];
    assert!(cut.nested && cut.reversed_children);
    assert_eq!(cut.tree, 9);
    assert_eq!(cut.paths, ["RLRRLLL", "RLRRLLR"]);
    let [a, b] = &pair.predictions;
    assert!((a[1081] - b[1081] - 7.04314).abs() < 1e-5);
    saved["seed42"]["changed_cuts"][0]["exact"]["optima"] = 1.into();
    assert!(report::check(&hosts, &pair, saved).is_err());
    Ok(())
}

#[test]
fn check_mean_even_for_a_leaf_no_query_visits() -> Result<()> {
    let data = Housing {
        x: vec![[0.; 8], [1.; 8]],
        y: vec![1., 3.],
        q: vec![[0.; 8]],
        truth: vec![1.],
    };
    let leaf = |value| Node {
        split: None,
        children: [0, 0],
        value,
    };
    let mut nodes = [
        Node {
            split: Some((0, 0.5)),
            children: [1, 2],
            value: 2.5,
        },
        leaf(1.),
        leaf(3.),
    ];
    assert_eq!(replay(&nodes, &[1, 3], &data)?.votes, [1.]);
    nodes[2].value = 2.;
    assert!(replay(&nodes, &[1, 3], &data).is_err());
    Ok(())
}
