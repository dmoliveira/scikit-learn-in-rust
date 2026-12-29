use sklearn_rust::{
    Matrix, Result, array,
    csr::CsrMatrix,
    impute::{
        ImputationOrder, IterativeImputer, KNNImputer, MissingIndicator, SimpleImputer, Strategy,
    },
    metrics::pairwise::nan_euclidean_distances,
    neighbors::Weights,
};
const NA: f64 = f64::NAN;

#[test]
fn median_preserves_tiny_readings_and_avoids_overflow() -> Result<()> {
    let t = f64::from_bits(1);
    let normal = f64::MIN_POSITIVE.next_up();
    let m = f64::MAX;
    let x = array![
        [t, -t, normal, -normal, t, t, 0., m, m, -m],
        [t, -t, normal, -normal, 5. * t, 3. * t, 2. * t, m, -m, -m],
        [NA, NA, NA, NA, NA, 9. * t, NA, NA, NA, NA],
    ];
    let expected = array![t, -t, normal, -normal, 3. * t, 3. * t, t, m, 0., -m];
    let q = Matrix::from_elem((1, x.ncols()), NA);
    let strided = x.t().as_standard_layout().into_owned().reversed_axes();
    let rule = SimpleImputer::new(Strategy::Median);
    let mut offsets = vec![0];
    let mut columns = Vec::new();
    let mut data = Vec::new();
    for row in x.rows() {
        for (j, &v) in row.iter().enumerate() {
            if v != 0. {
                columns.push(j);
                data.push(v);
            }
        }
        offsets.push(data.len());
    }
    let sparse = CsrMatrix::with_missing(x.dim(), offsets, columns, data)?;
    for fit in [
        rule.fit(&x)?,
        rule.fit(&strided)?,
        rule.fit_sparse(&sparse)?,
    ] {
        assert_eq!(fit.statistics(), &expected);
        assert_eq!(fit.transform(&q)?.row(0), expected);
    }
    let chain = IterativeImputer {
        initial_strategy: Strategy::Median,
        max_iter: 0,
        ..Default::default()
    }
    .fit(&x)?;
    assert_eq!(chain.initial_statistics(), &expected);
    assert_eq!(chain.transform(&q)?.row(0), expected);
    Ok(())
}

#[test]
fn chained_initial_fills_use_original_gaps_and_keep_observed_queries() -> Result<()> {
    let train = array![[2., -9., 4.], [2., -9., 3.], [3., -9., -9.]];
    let query = array![[-9., -9., -9.], [3., 8., 4.]];
    for (initial_strategy, expected) in [
        (Strategy::MostFrequent, [2., 0., 3.]),
        (Strategy::Constant(-1.5), [-1.5; 3]),
        (Strategy::Constant(-9.), [-9.; 3]),
    ] {
        let cfg = IterativeImputer {
            initial_strategy,
            max_iter: 0,
            keep_empty_features: true,
            add_indicator: true,
            ..Default::default()
        };
        let (model, filled) = cfg.fit_transform_with_marker(&train, -9.)?;
        assert_eq!(model.initial_statistics().as_slice().unwrap(), expected);
        assert_eq!(model.transform(&train)?, filled);
        assert_eq!(model.indicator_features(), [1, 2]);
        let [a, b, c] = expected;
        assert_eq!(
            model.transform(&query)?,
            array![[a, b, c, 1., 1.], [3., 8., 4., 0., 0.]]
        );
    }
    Ok(())
}

#[test]
fn simple_flags_refer_to_input_columns_before_dropping_values() -> Result<()> {
    let x = array![[1., NA, NA], [3., NA, 7.]];
    let q = array![[NA, 8., NA], [5., NA, 4.]];
    for strategy in [Strategy::Mean, Strategy::Median] {
        let cfg = SimpleImputer::new(strategy);
        assert!(cfg.fit(&x)?.indicator().is_none());
        let fit = cfg.fit_with_options(&x, true)?;
        assert_eq!(fit.retained_features(), [0, 2]);
        let flags = fit.indicator().unwrap();
        assert_eq!(flags.features(), [1, 2]);
        assert_eq!(flags.transform(&q)?, array![[0., 1.], [1., 0.]]);
        assert_eq!(
            fit.transform(&q)?,
            array![[2., 7., 0., 1.], [5., 4., 1., 0.]]
        );
        assert!(fit.transform(&array![[1., 2.]]).is_err());
    }
    Ok(())
}

#[test]
fn empty_queries_replay_the_same_chain_in_any_batch() -> Result<()> {
    // The two retained columns are orthogonal after centering. Their
    // regressions predict the means [1, 0], while both medians are zero.
    let train = array![[0., NA, -1.], [0., NA, 0.], [0., NA, 1.], [4., NA, 0.]];
    for (max_iter, skip_complete, steps) in [(0, false, 0), (1, true, 0), (1, false, 2)] {
        let fit = IterativeImputer {
            initial_strategy: Strategy::Median,
            add_indicator: true,
            max_iter,
            skip_complete,
            ..Default::default()
        }
        .fit(&train)?;
        assert_eq!(fit.sequence().len(), steps);
        assert_eq!(fit.retained_features(), [0, 2]);
        assert_eq!(fit.indicator_features(), [1]);
        let empty = array![NA, NA, NA];
        let observed = array![4., 8., 0.];
        for ids in [&[0][..], &[0, 0], &[0, 1], &[1, 0]] {
            let query = Matrix::from_shape_fn((ids.len(), 3), |(i, j)| {
                if ids[i] == 0 { empty[j] } else { observed[j] }
            });
            let values = fit.transform(&query)?;
            for (&id, row) in ids.iter().zip(values.rows()) {
                if id == 0 {
                    assert!((row[0] - f64::from(steps > 0)).abs() < 1e-12);
                    assert!(row[1].abs() < 1e-12);
                    assert_eq!(row[2], 1.);
                } else {
                    assert_eq!(row, array![4., 0., 0.]);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn chained_models_replay_updates_without_using_query_targets() -> Result<()> {
    let x = array![
        [0., 1., NA],
        [1., 3., NA],
        [2., 5., NA],
        [3., NA, NA],
        [4., 9., NA]
    ];
    let cfg = IterativeImputer {
        add_indicator: true,
        ..Default::default()
    };
    let (fit, filled) = cfg.fit_transform(&x)?;
    assert!(fit.converged);
    assert!(fit.n_iter >= 2);
    assert_eq!(fit.retained_features(), [0, 1]);
    assert_eq!(fit.indicator_features(), [1, 2]);
    assert_eq!(fit.transform(&x)?, filled);
    assert!((filled[[3, 1]] - 7.).abs() < 1e-4);
    let test = array![[NA, 13., 8.], [5., NA, NA]];
    let z = fit.transform(&test)?;
    assert!((z[[0, 0]] - 6.).abs() < 1e-4);
    assert!((z[[1, 1]] - 11.).abs() < 1e-4);
    assert_eq!(z.column(2), array![0., 1.]);
    assert_eq!(z.column(3), array![0., 1.]);
    let skipped = IterativeImputer {
        skip_complete: true,
        max_value: 6.,
        ..cfg
    }
    .fit(&x)?;
    let z = skipped.transform(&test)?;
    assert_eq!(z.row(0), array![2., 13., 0., 0.]);
    assert_eq!(z[[1, 1]], 6.);
    Ok(())
}

#[test]
fn sampled_chains_keep_distinct_predictors_and_custom_linear_fits() -> Result<()> {
    let x = array![
        [0., 1., NA, 3.],
        [1., NA, 8., 9.],
        [NA, 4., 4., 6.],
        [2., 5., 1., NA],
        [1., 4., 2., 3.]
    ];
    let cfg = IterativeImputer {
        order: ImputationOrder::Random,
        n_nearest_features: Some(2),
        seed: 8,
        max_iter: 4,
        tol: 0.,
        ..Default::default()
    };
    let (fit, z) = cfg.fit_with_linear(&x, |a, b| {
        sklearn_rust::linear_model::Ridge::new(1.).fit(a, b)
    })?;
    assert!(fit.indicator_features().is_empty());
    assert_eq!(fit.n_iter, 4);
    assert_eq!(fit.sequence().len(), 16);
    for step in fit.sequence() {
        assert_ne!(step.predictors[0], step.predictors[1]);
        assert!(!step.predictors.contains(&step.feature));
    }
    assert_eq!(fit.transform(&x)?, z);
    assert!(z.iter().all(|v| v.is_finite()));
    assert!(
        cfg.fit_with_linear(&x, |_, _| Err("estimator failed"))
            .is_err()
    );
    Ok(())
}

#[test]
fn jointly_observed_distance_rescales_and_tolerates_extreme_differences() -> Result<()> {
    let a = array![[0., 0., NA], [NA, NA, NA]];
    let b = array![
        [3., 4., 90.],
        [4., NA, 0.],
        [1e-240, NA, NA],
        [1e180, NA, NA]
    ];
    let d = nan_euclidean_distances(&a, &b)?;
    for (i, expected) in [
        5. * 1.5f64.sqrt(),
        4. * 3f64.sqrt(),
        1e-240 * 3f64.sqrt(),
        1e180 * 3f64.sqrt(),
    ]
    .into_iter()
    .enumerate()
    {
        assert!((d[[0, i]] / expected - 1.).abs() < 1e-14);
    }
    assert!(d.row(1).iter().all(|v| v.is_nan()));
    assert!(nan_euclidean_distances(&a, &array![[0., 0.]]).is_err());
    Ok(())
}

#[test]
fn neighbor_means_agree_with_the_fallback_for_the_same_donors() -> Result<()> {
    let a = 2f64.powi(60);
    let tiny = f64::from_bits(1);
    let x = array![[0., a, tiny], [0., 3., tiny], [0., -a, tiny]];
    let q = array![[0., NA, NA], [NA, NA, NA]];
    for weights in [Weights::Uniform, Weights::Distance] {
        let rule = KNNImputer {
            weights,
            ..KNNImputer::new(11)
        };
        assert_eq!(
            rule.fit(&x)?.transform(&q)?,
            array![[0., 1., tiny], [0., 1., tiny]]
        );
        let mut constant = Matrix::from_elem((11, 2), f64::MAX);
        constant.column_mut(0).fill(0.);
        assert_eq!(
            rule.fit(&constant)?.transform(&array![[0., NA]])?[[0, 1]],
            f64::MAX
        );
    }
    let rule = KNNImputer {
        weights: Weights::Distance,
        ..KNNImputer::new(3)
    };
    let weighted = array![[1., a], [2., 3.5], [4., -4. * a]];
    assert_eq!(
        rule.fit(&weighted)?.transform(&array![[0., NA]])?,
        array![[0., 1.]]
    );
    Ok(())
}

#[test]
fn neighbor_distances_and_donor_selection_ignore_the_marker() -> Result<()> {
    for gap in [-9., 0., 1e300] {
        // The first row has the same first coordinate as the query but
        // cannot supply column 2. Only the first coordinate is shared
        // with the second row; it is the exact match.
        let x = array![[1., 8., gap, gap], [1., gap, 3., gap], [2., 8., 9., gap]];
        let q = array![[1., 8., gap, 4.], [gap, gap, gap, gap]];
        let cfg = KNNImputer {
            weights: Weights::Distance,
            add_indicator: true,
            ..KNNImputer::new(3)
        };
        let fit = cfg.fit_with_marker(&x, gap)?;
        assert_eq!(fit.missing_value(), gap);
        assert_eq!(fit.indicator().unwrap().missing_value(), gap);
        assert_eq!(fit.indicator_features(), [1, 2, 3]);
        assert_eq!(
            fit.transform(&q)?,
            array![[1., 8., 3., 0., 1., 0.], [4. / 3., 8., 6., 1., 1., 1.]]
        );
        assert!(fit.transform(&array![[NA, 1., 2., gap]]).is_err());
        let retained = KNNImputer {
            keep_empty_features: true,
            ..cfg
        }
        .fit_owned_with_marker(x, gap)?;
        assert_eq!(retained.transform(&q)?.column(3), array![0., 0.]);
    }
    let x = array![[1., NA], [2., 3.]];
    assert!(KNNImputer::new(1).fit_with_marker(&x, 0.).is_err());
    assert!(
        KNNImputer::new(1)
            .fit_with_marker(&x, f64::INFINITY)
            .is_err()
    );
    Ok(())
}

#[test]
fn a_marker_preserves_cancellation_in_both_donor_and_fallback_means() -> Result<()> {
    let a = 2f64.powi(200);
    let b = 2f64.powi(60);
    let x = array![[1., a], [1., b], [1., 5.], [1., -b], [1., -a], [1., -99.]];
    let fit = KNNImputer::new(6).fit_with_marker(&x, -99.)?;
    assert_eq!(
        fit.transform(&array![[1., -99.], [-99., -99.]])?,
        array![[1., 1.], [1., 1.]]
    );
    Ok(())
}

#[test]
fn finite_markers_replay_singleton_queries_and_keep_subnormal_medians() -> Result<()> {
    let t = f64::from_bits(1);
    let x = array![[0., -1., t], [0., 0., t], [0., 1., t], [4., 0., t]];
    for gap in [-9., 1e300] {
        let init = IterativeImputer {
            initial_strategy: Strategy::Median,
            max_iter: 0,
            ..Default::default()
        };
        let q = array![[gap, gap, gap]];
        let fill = init.fit_with_marker(&x, gap)?;
        assert_eq!(fill.transform(&q)?, array![[0., 0., t]]);
        let replay = IterativeImputer {
            max_iter: 1,
            ..init
        }
        .fit_with_marker(&x, gap)?;
        let solo = replay.transform(&q)?;
        let mixed = replay.transform(&array![[4., 0., t], [gap, gap, gap]])?;
        assert_eq!(solo.row(0), mixed.row(1));
        assert!((solo[[0, 0]] - 1.).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn chained_markers_control_target_selection_and_do_not_set_the_tolerance() -> Result<()> {
    let x = array![[1., NA, 3.], [2., NA, 5.], [3., NA, NA], [4., NA, 9.]];
    let q = array![[5., 0., NA], [NA, NA, 13.]];
    let cfg = IterativeImputer {
        add_indicator: true,
        skip_complete: true,
        ..Default::default()
    };
    let (base, filled) = cfg.fit_transform(&x)?;
    assert!(base.converged && base.n_iter >= 2);
    assert!((filled[[2, 1]] - 7.).abs() < 1e-4);
    for gap in [-9., 0., 1e300] {
        let encode = |v: f64| if v.is_nan() { gap } else { v };
        let train = x.mapv(encode);
        let query = q.mapv(encode);
        let (chain, z) = cfg.fit_transform_with_marker(&train, gap)?;
        assert_eq!(chain.missing_value(), gap);
        assert_eq!(chain.indicator().unwrap().missing_value(), gap);
        assert_eq!(chain.n_iter, base.n_iter);
        assert_eq!(chain.sequence().len(), base.n_iter);
        assert_eq!(z, filled);
        assert_eq!(chain.transform(&train)?, z);
        let held = chain.transform(&query)?;
        assert!((held[[0, 1]] - 11.).abs() < 1e-4);
        assert_eq!(held.row(1), array![2.5, 13., 1., 0.]);
        assert!(chain.transform(&q).is_err());
        let (_, custom) = cfg.fit_with_linear_and_marker(&train, gap, |a, b| {
            assert_eq!(b, &array![3., 5., 9.]);
            sklearn_rust::linear_model::Ridge::new(1.).fit(a, b)
        })?;
        assert_eq!(custom.column(3), filled.column(3));
    }
    assert!(cfg.fit_with_marker(&x, -9.).is_err());
    assert!(cfg.fit_with_marker(&x, f64::NEG_INFINITY).is_err());
    Ok(())
}

#[test]
fn each_feature_has_its_own_donors_and_imputed_values_never_affect_distance() -> Result<()> {
    let x = array![[0., 100., NA], [1., NA, 10.], [2., 102., 40.], [4., 0., 5.]];
    let q = array![[0., NA, NA], [NA, NA, NA]];
    let fit = KNNImputer::new(1).fit(&x)?;
    assert_eq!(
        fit.transform(&q)?,
        array![[0., 100., 10.], [1.75, 202. / 3., 55. / 3.]]
    );
    let fit = KNNImputer {
        weights: Weights::Distance,
        ..KNNImputer::new(2)
    }
    .fit(&x)?;
    assert_eq!(fit.transform(&q)?.row(0), array![0., 100., 20.]);
    let train = array![[0., 1.], [0., 3.], [1., 500.]];
    let fit = KNNImputer {
        weights: Weights::Distance,
        ..KNNImputer::new(15)
    }
    .fit(&train)?;
    assert_eq!(fit.transform(&array![[0., NA]])?, array![[0., 2.]]);
    Ok(())
}

#[test]
fn no_overlap_falls_back_to_column_means_and_flags_use_training_schema() -> Result<()> {
    let x = array![[0., NA, NA], [NA, 30., NA], [NA, 10., NA]];
    let q = array![[1., NA, 9.], [NA, 2., NA]];
    let plain = KNNImputer::default().fit(&x)?;
    assert_eq!(plain.transform(&q)?, array![[1., 20.], [0., 2.]]);
    let with_flags = KNNImputer {
        keep_empty_features: true,
        add_indicator: true,
        ..Default::default()
    }
    .fit(&x)?;
    assert_eq!(
        with_flags.transform(&q)?,
        array![[1., 20., 0., 0., 1., 0.], [0., 2., 0., 1., 0., 1.]]
    );
    assert_eq!(
        KNNImputer::default()
            .fit(&array![[NA]])?
            .transform(&array![[5.]])?
            .dim(),
        (1, 0)
    );
    assert!(KNNImputer::new(0).fit(&x).is_err());
    let flags = MissingIndicator::fit_with_options(&array![[NA, 0.]], false, false)?;
    assert_eq!(flags.transform(&array![[5., NA]])?, array![[0.]]);
    Ok(())
}
