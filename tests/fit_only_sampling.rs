use sklearn_rust::{
    Result, array,
    compose::sampling::Rows,
    dummy::DummyClassifier,
    metrics::{accuracy_score, accuracy_score_with_sample_weight},
    model_selection::{SelectRows, Split},
};

fn data() -> (Rows, Split) {
    let rows = Rows {
        x: array![[1.], [1000.], [3.], [2000.], [2.], [6.]],
        y: array![0, 1, 0, 1, 1, 0],
        ids: vec![12, 15, 16, 17, 18, 20],
        groups: vec![2, 7, 2, 4, 3, 5],
        weights: array![1., 3., 1., 1., 2., 1.],
    };
    let split = Split {
        train: vec![0, 3, 2],
        test: vec![5, 1],
    };
    (rows, split)
}

fn inliers(rows: &Rows) -> Result<Vec<usize>> {
    Ok(rows
        .ids
        .iter()
        .zip(rows.x.column(0))
        .filter_map(|(&id, &x)| (x < 10.).then_some(id))
        .collect())
}

#[test]
fn a_perfect_score_can_come_from_removing_the_hard_validation_row() -> Result<()> {
    let (rows, split) = data();
    let (training, validation) = rows.fit_resample(&split, inliers)?;
    assert_eq!(training.ids, [12, 16]);
    assert_eq!(validation.ids, [20, 15]);
    assert_eq!(validation.groups, [5, 7]);
    assert_eq!(validation.weights, array![1., 3.]);
    let model = DummyClassifier::fit(&training.x, &training.y)?;
    let predicted = model.predict(&validation.x)?;
    assert_eq!(accuracy_score(&validation.y, &predicted)?, 0.5);
    assert_eq!(
        accuracy_score_with_sample_weight(&validation.y, &predicted, &validation.weights,)?,
        0.25
    );

    // Counterexample: filtering before the split keeps just validation ID 20.
    let leaked = inliers(&rows)?;
    let kept: Vec<_> = validation
        .ids
        .iter()
        .enumerate()
        .filter_map(|(i, id)| leaked.contains(id).then_some(i))
        .collect();
    assert_eq!(kept, [0]);
    assert_eq!(
        accuracy_score(
            &validation.y.select_rows(&kept)?,
            &predicted.select_rows(&kept)?
        )?,
        1.
    );
    assert!(rows.fit_resample(&split, |_| Ok(leaked)).is_err());
    Ok(())
}

#[test]
fn validate_provenance_before_exposing_any_rows_to_the_sampler() {
    let (mut rows, split) = data();
    for ids in [vec![], vec![18], vec![0], vec![12, 15]] {
        assert!(rows.fit_resample(&split, |_| Ok(ids)).is_err());
    }
    for test in [vec![], vec![1, 1], vec![6], vec![3]] {
        let invalid = Split {
            train: split.train.clone(),
            test,
        };
        assert!(rows.fit_resample(&invalid, |_| unreachable!()).is_err());
    }
    rows.ids[1] = rows.ids[0]; // Oversampling the source before splitting.
    assert!(rows.fit_resample(&split, |_| unreachable!()).is_err());
    rows.ids[1] = 15;
    rows.groups.pop();
    assert!(rows.fit_resample(&split, |_| unreachable!()).is_err());
}
