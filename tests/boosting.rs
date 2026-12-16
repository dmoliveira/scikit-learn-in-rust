use sklearn_rust::{ensemble::*, *};

#[test]
fn shrinkage_halves_the_residual_at_every_stage() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let y = array![1., 1., 3., 3.];
    let fit = GradientBoostingRegressor::new()
        .with_max_depth(Some(1))
        .with_learning_rate(0.5)
        .with_n_estimators(3)
        .fit(&x, &y)?;
    let stages: Vec<_> = fit.staged_predict(x.clone())?.collect();
    assert_eq!(stages[0], array![1.5, 1.5, 2.5, 2.5]);
    assert_eq!(stages[2], fit.predict(&x)?);
    assert_eq!(fit.train_score, array![0.25, 0.0625, 0.015625]);
    assert_eq!(fit.apply(&x)?.dim(), (4, 3));
    Ok(())
}

#[test]
fn newton_updates_use_the_same_pre_stage_probabilities() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [4.], [5.]];
    let cfg = GradientBoostingClassifier::new()
        .with_learning_rate(0.5)
        .with_n_estimators(1);
    let binary = cfg.fit(&x, &array![5, 5, 5, 8, 8, 8])?;
    assert_eq!(
        binary.decision_function(&x)?.column(0),
        array![-1., -1., -1., 1., 1., 1.]
    );
    let y = array![11, 11, 22, 22, 33, 33];
    let multi = cfg.fit(&x, &y)?;
    for ((i, j), &score) in multi.decision_function(&x)?.indexed_iter() {
        let expected = if i / 2 == j { 1. } else { -0.5 };
        assert!((score - expected).abs() < 1e-13);
    }
    assert_eq!(multi.predict(&x)?, y);
    assert_eq!(
        multi.staged_predict_proba(x.clone())?.last().unwrap(),
        multi.predict_proba(&x)?
    );
    assert!(
        cfg.fit_with_sample_weight(&x, &y, &array![1., 1., 0., 0., 0., 0.])
            .is_err()
    );
    Ok(())
}

#[test]
fn confident_mistakes_still_contribute_curvature() -> Result<()> {
    // At x=0 one of the two rows has the rare label. Fitting the first
    // tree from a 1% prior sends its probability almost all the way to 1.
    // Both rows have the same curvature, even if one gradient rounds to 1.
    for k in [2, 3, 4] {
        for rare in [0, k - 1] {
            let x = Matrix::from_shape_fn((k + 1, 1), |(i, _)| f64::from(i >= 2));
            let y = Labels::from_iter(
                [rare, (rare + 1) % k]
                    .into_iter()
                    .chain((0..k).filter(|&j| j != rare)),
            );
            let weights =
                Vector::from_shape_fn(k + 1, |i| if i < 2 { 1. } else { 98. / (k - 1) as f64 });
            let classic = GradientBoostingClassifier::new()
                .with_max_depth(Some(1))
                .with_learning_rate(1.)
                .with_n_estimators(2)
                .fit_with_sample_weight(&x, &y, &weights)?;
            // Scale above the histogram's minimum child curvature. For
            // binary data either row alone would fall below the cutoff.
            let unit = if k == 2 { 2e16 } else { 4e16 };
            let hist = HistGradientBoostingClassifier::new()
                .with_min_samples_leaf(1)
                .with_max_depth(Some(1))
                .with_learning_rate(1.)
                .with_max_iter(2)
                .fit_with_sample_weight(&x, &y, &(weights * unit))?;
            let factor = if k == 2 { 1. } else { 1. - 1. / k as f64 };
            let query = array![[0.]];
            let a: Vec<_> = classic.staged_raw_predict(query.clone())?.collect();
            let b: Vec<_> = hist.staged_raw_predict(query)?.collect();
            for (stages, scale) in [(a, factor), (b, 1.)] {
                let j = if k == 2 { 0 } else { rare };
                let z = stages[0][[0, j]];
                // Odds against the rare class, without subtracting a
                // rounded unit probability. The Newton step for a 50:50
                // leaf is (odds - 1/odds)/2 in that class's score.
                let odds = if k == 2 {
                    (-z.abs()).exp()
                } else {
                    (0..k)
                        .filter(|&c| c != j)
                        .map(|c| (stages[0][[0, c]] - z).exp())
                        .sum()
                };
                assert!(odds < 1e-11);
                let expected = z - scale * (odds.recip() - odds).copysign(z) / 2.;
                let actual = stages[1][[0, j]];
                assert!(
                    (actual / expected - 1.).abs() < 1e-12,
                    "{actual} != {expected}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn subsampling_reproducibly_holds_out_rows_and_tracks_loss() -> Result<()> {
    let x = Matrix::from_shape_fn((80, 1), |(i, _)| i as f64);
    let y = x.column(0).mapv(|v| (v / 10.).sin());
    let cfg = GradientBoostingRegressor::new()
        .with_random_state(7)
        .with_n_estimators(15)
        .with_subsample(0.65);
    let model = cfg.fit(&x, &y)?;
    let (history, delta) = model.oob.as_ref().unwrap();
    assert_eq!(model.oob, cfg.fit(&x, &y)?.oob);
    assert!(history[14] < history[0]);
    for i in 1..history.len() {
        assert_eq!(history[i - 1] - history[i], delta[i]);
    }
    assert!(cfg.with_learning_rate(0.).fit(&x, &y).is_err());
    assert!(cfg.with_subsample(1.2).fit(&x, &y).is_err());
    Ok(())
}
