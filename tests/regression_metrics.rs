use sklearn_rust::{
    Axis, Matrix, Result, Vector, array,
    metrics::native::{
        RegressionMetric::*, RegressionStats, mean_absolute_percentage_error, r2_score,
    },
};

#[test]
fn a_light_first_row_cannot_hide_variation_within_the_heavier_rows() -> Result<()> {
    let large = 2f64.powi(56);
    let w = 2f64.powi(-120);
    // Combine the singleton with two unit-weight targets of mean 1.5.
    let scatter = 0.5 + w * (2. / (2. + w)) * (large - 1.5).powi(2);
    let expected = [
        (R2, 1. - 1. / scatter),
        (ExplainedVariance, 1. - (1. - 1. / (2. + w)) / scatter),
    ];
    let a = (large, large, w);
    let b = (1., 1., 1.);
    let c = (2., 1., 1.);
    for [first, second, last] in [
        [a, b, c],
        [a, c, b],
        [b, a, c],
        [b, c, a],
        [c, a, b],
        [c, b, a],
    ] {
        let rows = [first, second, last, (f64::MAX, -f64::MAX, 0.)];
        let y = Vector::from(rows.map(|r| r.0).to_vec()).insert_axis(Axis(1));
        let p = Vector::from(rows.map(|r| r.1).to_vec()).insert_axis(Axis(1));
        let weights = Vector::from(rows.map(|r| r.2).to_vec());
        let batch = RegressionStats::from_weighted(&y, &p, &weights)?;
        let mut online = RegressionStats::default();
        for (v, pred, weight) in rows {
            online.partial_fit_with_sample_weight(
                &array![[v]],
                &array![[pred]],
                &array![weight],
            )?;
        }
        let one = RegressionStats::from_weighted(
            &array![[first.0]],
            &array![[first.1]],
            &array![first.2],
        )?;
        let two = RegressionStats::from_weighted(
            &array![[second.0], [last.0]],
            &array![[second.1], [last.1]],
            &array![second.2, last.2],
        )?;
        let (mut left, mut right) = (one.clone(), two.clone());
        left.merge(&two)?;
        right.merge(&one)?;
        for stats in [batch, online, left, right] {
            for (metric, value) in expected {
                for force in [false, true] {
                    assert!((stats.average(metric, force, None)? - value).abs() < 2e-13);
                }
            }
        }
    }
    let constant =
        RegressionStats::from_weighted(&array![[1.], [1.]], &array![[0.], [1.]], &array![w, 1.])?;
    for metric in [R2, ExplainedVariance] {
        assert_eq!(constant.score(metric)?, 0.);
        assert_eq!(constant.average(metric, false, None)?, f64::NEG_INFINITY);
    }
    Ok(())
}

#[test]
fn large_constant_predictions_still_leave_the_target_variance() -> Result<()> {
    for bias in [-2f64.powi(56), 2f64.powi(56)] {
        for [a, b] in [[1., 2.], [2., 1.]] {
            let batch = RegressionStats::from_vectors(&array![a, b], &array![bias, bias])?;
            let mut online = RegressionStats::default();
            online.partial_fit_one(a, bias)?;
            let mut merged = online.clone();
            #[cfg(feature = "serde")]
            {
                merged = serde_json::from_slice(&serde_json::to_vec(&merged).unwrap()).unwrap();
            }
            online.partial_fit_one(b, bias)?;
            merged.merge(&RegressionStats::from_vectors(&array![b], &array![bias])?)?;
            for stats in [batch, online, merged] {
                for force in [false, true] {
                    assert!(stats.average(ExplainedVariance, force, None)?.abs() < 1e-14);
                }
            }
        }
        let same = RegressionStats::from_vectors(&array![1., 1.], &array![bias, bias])?;
        assert_eq!(same.score(ExplainedVariance)?, 1.);
        assert!(same.average(ExplainedVariance, false, None)?.is_nan());
        // Here both the subtraction remainder and its scatter need care.
        let s = 2f64.powi(-600);
        let tiny = array![[s], [2. * s]];
        let fixed = Matrix::from_elem((2, 1), bias);
        for weights in [array![1., 1.], array![2., 3.]] {
            let stats = RegressionStats::from_weighted(&tiny, &fixed, &weights)?;
            assert!(stats.score(ExplainedVariance)?.abs() < 1e-14);
        }
    }
    Ok(())
}

#[test]
fn tiny_positive_mass_cancels_before_rounding_absolute_errors() -> Result<()> {
    let y = f64::EPSILON;
    for w in [
        1.,
        f64::MIN_POSITIVE * 4.,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
    ] {
        let one = |p| RegressionStats::from_weighted(&array![[y]], &array![[p]], &array![w]);
        let low = one(y / 2.)?;
        let high = one(y * 1.5)?;
        assert_eq!(low.score(Pinball(0.25))?, y / 8.);
        assert_eq!(high.score(Pinball(0.25))?, 3. * y / 8.);
        #[cfg(feature = "serde")]
        let low: RegressionStats =
            serde_json::from_slice(&serde_json::to_vec(&low).unwrap()).unwrap();
        let mut merged = low.clone();
        merged.merge(&high)?;
        let batch = RegressionStats::from_weighted(
            &array![[y], [y], [0.]],
            &array![[y / 2.], [y * 1.5], [1.]],
            &array![w, w, 0.],
        )?;
        for stats in [low, high, merged, batch] {
            assert_eq!(stats.score(Mae)?, y / 2.);
            assert_eq!(stats.score(Pinball(0.5))?, y / 4.);
            assert_eq!(stats.score(Mape)?, 0.5);
            assert_eq!(stats.score(Rmse)?, y / 2.);
        }
    }
    Ok(())
}

#[test]
fn repeated_output_scores_keep_their_finite_value_at_both_extremes() -> Result<()> {
    for n in [2, 3] {
        let zeros = Matrix::zeros((1, n));
        for residual in [1.5 * 2f64.powi(511), 2f64.powi(-537)] {
            let data = RegressionStats::from_batch(&zeros, &Matrix::from_elem((1, n), residual))?;
            let mse = residual * residual;
            assert_eq!(data.raw_values(Mse, true)?, Vector::from_elem(n, mse));
            assert_eq!(data.score(Mse)?, mse);
            assert_eq!(data.average(Mse, true, Some(&Vector::ones(n)))?, mse);
        }
    }
    let y = array![[0., 0.], [2., 2.]];
    let stats = RegressionStats::from_batch(&y, &array![[0., 2.], [2., 0.]])?;
    assert_eq!(stats.raw_values(R2, true)?, array![1., -3.]);
    assert_eq!(stats.score(R2)?, -1.);
    let zeros = Matrix::zeros((2, 2));
    let constant = RegressionStats::from_batch(&zeros, &zeros)?;
    assert!(
        RegressionStats::from_batch(&zeros, &y)?
            .average(R2, false, None)?
            .is_infinite()
    );
    assert!(constant.average(R2, false, None)?.is_nan());
    Ok(())
}

#[test]
fn reversed_targets_keep_their_units_across_updates_and_merges() -> Result<()> {
    for k in [0, -500, -537, -540, -600, -1000] {
        let s = 2f64.powi(k);
        let y = array![-s, s, -s, s];
        let mut left = RegressionStats::default();
        left.partial_fit_one(-s, s)?;
        let rest = array![s, -s, s];
        let mut right = RegressionStats::from_vectors(&rest, &(-&rest))?;
        let first = left.clone();
        left.merge(&right)?;
        right.merge(&first)?;
        for stats in [RegressionStats::from_vectors(&y, &(-&y))?, left, right] {
            assert_eq!(stats.score(Rmse)? / s, 2.);
            assert_eq!(stats.score(Mse)?, 4. * s * s);
            for m in [R2, ExplainedVariance] {
                // Residuals are 2y, hence four times the centered sum of squares.
                assert!((stats.score(m)? + 3.).abs() < 2e-14);
                assert!((stats.raw_values(m, false)?[0] + 3.).abs() < 2e-14);
            }
        }
    }
    Ok(())
}

#[test]
fn subnormal_means_survive_single_rows_weights_and_shard_boundaries() -> Result<()> {
    for s in [f64::from_bits(1), f64::from_bits(1024), f64::MIN_POSITIVE] {
        let y = array![-s, s, -s, s];
        let mut online = RegressionStats::default();
        for &v in &y {
            online.partial_fit_one(v, -v)?;
        }
        let first = array![-s, s, -s];
        let mut left = RegressionStats::from_vectors(&first, &(-&first))?;
        #[cfg(feature = "serde")]
        {
            left = serde_json::from_slice(&serde_json::to_vec(&left).unwrap()).unwrap();
        }
        let last = RegressionStats::from_vectors(&array![s], &array![-s])?;
        let mut reversed = last.clone();
        reversed.merge(&left)?;
        left.merge(&last)?;
        let weighted = RegressionStats::from_weighted(
            &array![[-s], [s], [-s]],
            &array![[s], [-s], [s]],
            &array![1., 2., 1.],
        )?;
        for stats in [online, left, reversed, weighted] {
            assert_eq!(stats.score(Rmse)?, 2. * s);
            for metric in [R2, ExplainedVariance] {
                assert!((stats.score(metric)? + 3.).abs() < 2e-14);
            }
        }
    }
    Ok(())
}

#[test]
fn tiny_columns_match_unit_weights_and_keep_a_constant_bias() -> Result<()> {
    // The smallest representable unit still has a meaningful root and
    // variance ratio. The other outputs exercise ordinary and constant data.
    for s in [f64::from_bits(1), 2f64.powi(-600), 2f64.powi(-452)] {
        let y = array![[-s, 1., 0.], [s, 2., 0.], [-s, 3., 0.], [s, 4., 0.]];
        let p = array![[s, 1.5, 0.], [-s, 2.5, 0.], [s, 3.5, 0.], [-s, 4.5, 0.]];
        let a = RegressionStats::from_batch(&y, &p)?;
        assert_eq!(a.raw_values(Rmse, true)?, array![2. * s, 0.5, 0.]);
        for metric in [R2, ExplainedVariance] {
            assert!((a.raw_values(metric, true)?[0] + 3.).abs() < 1e-14);
        }
        assert_eq!(a.raw_values(ExplainedVariance, true)?[1], 1.);
        let b = RegressionStats::from_weighted(&y, &p, &Vector::ones(4))?;
        for metric in [R2, ExplainedVariance, Rmse] {
            assert_eq!(a.raw_values(metric, true)?, b.raw_values(metric, true)?);
        }
    }
    Ok(())
}

#[test]
fn normalization_precedes_rounding_weighted_squares() -> Result<()> {
    let s = 2f64.powi(-400);
    let y = array![[-s, -2. * s], [s, 2. * s], [1., 1.]];
    let p = array![[s, -2. * s], [-s, 2. * s], [0., 0.]];
    for w in [1., 2f64.powi(-300)] {
        let stats = RegressionStats::from_weighted(&y, &p, &array![w, w, 0.])?;
        assert_eq!(stats.raw_values(Mse, true)?[0], 2f64.powi(-798));
        for m in [R2, ExplainedVariance] {
            // Raw scores -3 and 1, variances in ratio 1:4.
            assert!((stats.variance_weighted(m, false)? - 0.2).abs() < 2e-14);
        }
    }
    let tiny = 2f64.powi(-600);
    let r = RegressionStats::from_vectors(&array![1., 0.], &array![1., tiny])?;
    assert!((r.score(Rmse)? / tiny - 0.5f64.sqrt()).abs() < 2e-14);
    let constant = RegressionStats::from_vectors(&array![0., 0.], &array![-tiny, tiny])?;
    assert_eq!(constant.score(R2)?, 0.);
    assert_eq!(constant.raw_values(R2, false)?[0], f64::NEG_INFINITY);
    Ok(())
}

#[test]
fn centered_correction_can_be_smaller_than_the_smallest_weight() -> Result<()> {
    let w = f64::from_bits(1);
    let y = array![[-1.], [1.]];
    let stats = RegressionStats::from_weighted(&y, &(-&y), &array![w, w])?;
    assert_eq!(stats.score(R2)?, -3.);
    assert_eq!(stats.score(ExplainedVariance)?, -3.);
    assert_eq!(stats.score(Rmse)?, 2.);
    // A small-to-large weight ratio can itself underflow. Its contribution
    // to the centered sum is still nonzero and the constant fallback is wrong.
    let y = array![[0.], [1.]];
    let stats = RegressionStats::from_weighted(&y, &(-&y), &array![1e100, 1e-300])?;
    assert!((stats.score(R2)? + 3.).abs() < 2e-14);
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn resume_tiny_squares_and_reject_bad_exponents() -> Result<()> {
    let s = 2f64.powi(-900);
    let mut state = RegressionStats::from_vectors(&array![-s, s], &array![s, -s])?;
    let bytes = serde_json::to_vec(&state).unwrap();
    assert!(state.partial_fit_one(1e200, 0.).is_err());
    assert_eq!(serde_json::to_vec(&state).unwrap(), bytes);
    let mut loaded: RegressionStats = serde_json::from_slice(&bytes).unwrap();
    loaded.merge(&state)?;
    assert_eq!(loaded.score(Rmse)?, 2. * s);
    assert_eq!(loaded.score(R2)?, -3.);
    let mut bad = serde_json::to_value(&state).unwrap();
    bad["outputs"][0]["squared"]["shift"] = (-4000).into();
    assert!(serde_json::from_value::<RegressionStats>(bad).is_err());
    let mut bad = serde_json::to_value(&state).unwrap();
    bad["outputs"][0]["truth"]["offset"] = serde_json::json!({"value": -0.5, "shift": -4000});
    assert!(serde_json::from_value::<RegressionStats>(bad).is_err());
    Ok(())
}

#[test]
fn weighted_shards_match_repeated_rows_with_large_offsets() -> Result<()> {
    let y = Matrix::from_shape_fn((127, 3), |(i, j)| 1e14 + ((i * (j + 5)) % 29) as f64 / 16.);
    let pred = Matrix::from_shape_fn(y.dim(), |(i, j)| {
        y[[i, j]] + ((i + j) % 7) as f64 / 8. - 0.25
    });
    let w = Vector::from_shape_fn(y.nrows(), |i| (i % 6) as f64);
    let mut stats = RegressionStats::default();
    for start in (0..127).step_by(9) {
        let rows: Vec<_> = (start..(start + 9).min(127)).collect();
        stats.partial_fit_with_sample_weight(
            &y.select(Axis(0), &rows),
            &pred.select(Axis(0), &rows),
            &w.select(Axis(0), &rows),
        )?;
    }
    let ids: Vec<_> = w
        .iter()
        .enumerate()
        .flat_map(|(i, &v)| std::iter::repeat_n(i, v as usize))
        .collect();
    let y = y.select(Axis(0), &ids);
    let pred = pred.select(Axis(0), &ids);
    assert_eq!(stats.count(), 127);
    assert_eq!(stats.weight_sum(), ids.len() as f64);
    let repeated = RegressionStats::from_batch(&y, &pred)?;
    for metric in [Mae, Pinball(0.93), Mse, Rmse, Mape, R2, ExplainedVariance] {
        let a = stats.raw_values(metric, true)?;
        let b = repeated.raw_values(metric, true)?;
        assert!((&a - &b).mapv(f64::abs).sum() < 1e-13 * b.mapv(f64::abs).sum());
    }
    // Compute the denominator independently, after removing the shared offset.
    let y0 = &y - 1e14;
    let centered = &y0 - &y0.mean_axis(Axis(0)).unwrap();
    let expected = 1. - (&y - &pred).mapv(|v| v * v).sum() / centered.mapv(|v| v * v).sum();
    assert!((stats.variance_weighted(R2, true)? - expected).abs() < 1e-14);
    Ok(())
}

#[test]
fn strided_one_target_keeps_the_same_weighted_history_as_a_column() -> Result<()> {
    use ndarray::s;
    let n = 1027;
    let y = Matrix::from_shape_fn((n, 2), |(i, j)| 1e14 + ((i + j) % 17) as f64 / 8.);
    let p = Matrix::from_shape_fn(y.dim(), |(i, j)| y[[i, j]] + ((3 * i + j) % 7) as f64 / 16.);
    let w = Vector::from_shape_fn(2 * n - 1, |i| match i % 2 {
        0 => ((i / 2) % 9) as f64 / 3.,
        _ => f64::NAN,
    })
    .slice_move(s![..;-2]);
    let both = RegressionStats::from_weighted(&y, &p, &w)?;
    let one = y.slice_move(s![.., 1..]);
    let predicted = p.slice_move(s![.., 1..]).as_standard_layout().into_owned();
    assert_eq!(w[n - 1], 0.);
    for mut target in [one.as_standard_layout().into_owned(), one] {
        let single = RegressionStats::from_weighted(&target, &predicted, &w)?;
        assert_eq!(single.weight_sum(), both.weight_sum());
        for metric in [Mae, Pinball(0.93), Mse, Rmse, Mape, R2, ExplainedVariance] {
            assert_eq!(single.score(metric)?, both.raw_values(metric, true)?[1]);
        }
        target[[n - 1, 0]] = f64::NAN;
        assert!(RegressionStats::from_weighted(&target, &predicted, &w).is_err());
    }
    Ok(())
}

#[test]
fn one_at_a_time_scores_can_continue_weighted_summaries() -> Result<()> {
    let mut stats = RegressionStats::from_weighted(&array![[3.]], &array![[1.]], &array![2.])?;
    stats.partial_fit_one(4., 5.)?;
    assert!(stats.partial_fit_one(f64::NAN, 1.).is_err());
    assert!(stats.partial_fit_one(8., f64::INFINITY).is_err());
    stats.partial_fit_one(6., 6.)?;
    assert_eq!(stats.count(), 3);
    assert_eq!(stats.weight_sum(), 4.);
    let batch = RegressionStats::from_vectors(&array![3., 3., 4., 6.], &array![1., 1., 5., 6.])?;
    for metric in [Mae, Pinball(0.9), Mse, Rmse, Mape, R2, ExplainedVariance] {
        assert!((stats.score(metric)? - batch.score(metric)?).abs() < 1e-14);
    }
    let mut multi = RegressionStats::from_batch(&array![[1., 2.]], &array![[1., 1.]])?;
    assert!(multi.partial_fit_one(3., 0.).is_err());
    assert_eq!(multi.count(), 1);
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn scalar_updates_match_one_row_batches_at_every_checkpoint() -> Result<()> {
    let snapshot = |s: &RegressionStats| serde_json::to_vec(s).unwrap();
    let one = |scalar: &mut RegressionStats, batch: &mut RegressionStats, y, p| -> Result<()> {
        scalar.partial_fit_one(y, p)?;
        batch.partial_fit(&array![[y]], &array![[p]])?;
        assert_eq!(snapshot(scalar), snapshot(batch));
        Ok(())
    };
    let mut scalar = RegressionStats::default();
    let mut batch = RegressionStats::default();
    let y = array![[f64::MAX], [1e14 + 0.25], [1e14 - 0.125]];
    let p = array![[-f64::MAX], [1e14], [1e14 + 0.125]];
    for w in [array![0., 0., 0.], array![0., 0.25, 1.5]] {
        scalar.partial_fit_with_sample_weight(&y, &p, &w)?;
        batch.merge(&RegressionStats::from_weighted(&y, &p, &w)?)?;
        assert_eq!(snapshot(&scalar), snapshot(&batch));
        one(&mut scalar, &mut batch, 1e14, 1e14 - 0.25)?;
        one(&mut scalar, &mut batch, 1e14 - 0.125, 1e14 + 0.375)?;
    }

    let y = array![[-0.], [3.]];
    let p = array![[1.], [2.]];
    scalar.merge(&RegressionStats::from_batch(&y, &p)?)?;
    batch.partial_fit(&y, &p)?;
    assert_eq!(snapshot(&scalar), snapshot(&batch));
    scalar = serde_json::from_slice(&snapshot(&scalar)).unwrap();

    one(&mut scalar, &mut batch, 1e154, 0.)?;
    for (y, p) in [
        (f64::NAN, 0.),
        (0., f64::INFINITY),
        (f64::MAX, -f64::MAX),
        (1e154, 0.),      // sum of squares
        (-1e154, -1e154), // target scatter
    ] {
        assert!(scalar.partial_fit_one(y, p).is_err());
        assert_eq!(snapshot(&scalar), snapshot(&batch));
    }
    one(&mut scalar, &mut batch, 1e154, 1e154)?;
    one(&mut scalar, &mut batch, -0., f64::MIN_POSITIVE)
}

#[cfg(feature = "serde")]
#[test]
fn scalar_count_overflow_preserves_a_resumed_summary() -> Result<()> {
    let mut stats = RegressionStats::from_vectors(&array![2.], &array![3.])?;
    let mut saved = serde_json::to_value(&stats).unwrap();
    saved["rows"] = usize::MAX.into();
    stats = serde_json::from_value(saved).unwrap();
    let before = serde_json::to_vec(&stats).unwrap();
    assert_eq!(stats.partial_fit_one(4., 1.), Err("sample count overflow"));
    assert_eq!(serde_json::to_vec(&stats).unwrap(), before);
    Ok(())
}

#[test]
fn finite_inputs_can_overflow_stored_regression_totals() {
    let err = RegressionStats::from_vectors(&array![1e200], &array![0.]).unwrap_err();
    assert!(err.contains("overflow"));
    // Even perfect predictions can overflow the target scatter.
    let y = array![[1., 0.], [2., 1e200]];
    assert!(RegressionStats::from_batch(&y, &y).is_err());
    // Only the relative error overflows when dividing by epsilon.
    assert!(RegressionStats::from_weighted(&array![[0.]], &array![[1.]], &array![1e300]).is_err());
    let zeros = array![[0.], [0.]];
    assert!(RegressionStats::from_weighted(&zeros, &zeros, &array![f64::MAX, f64::MAX]).is_err());
}

#[test]
fn scalar_overflow_preserves_the_last_good_summary() -> Result<()> {
    let mut stats = RegressionStats::default();
    assert!(stats.partial_fit_one(1e200, 0.).is_err());
    assert_eq!((stats.count(), stats.weight_sum()), (0, 0.));

    stats.partial_fit_one(1e154, 0.)?;
    // Both new observations are valid alone. The first overflows the sum
    // of squares, the second the scatter between the two targets.
    assert!(stats.partial_fit_one(1e154, 0.).is_err());
    assert!(stats.partial_fit_one(-1e154, -1e154).is_err());
    assert_eq!((stats.count(), stats.weight_sum()), (1, 1.));
    stats.partial_fit_one(1e154, 1e154)?;
    assert_eq!(stats.score(Mse)?, 1e154 * 1e154 / 2.);
    assert_eq!(stats.score(Mape)?, 0.5);
    Ok(())
}

#[test]
fn late_target_overflow_rolls_back_every_column() -> Result<()> {
    let mut stats = RegressionStats::from_batch(&array![[1., 0.]], &array![[0., 0.]])?;
    let y = array![[3., 1e200]];
    let p = array![[0., 1e200]];
    let shard = RegressionStats::from_batch(&y, &p)?;
    assert!(stats.merge(&shard).is_err());
    assert!(stats.partial_fit(&y, &p).is_err());
    assert!(
        stats
            .partial_fit_with_sample_weight(&y, &p, &array![2.])
            .is_err()
    );
    assert_eq!((stats.count(), stats.weight_sum()), (1, 1.));
    assert_eq!(stats.raw_values(Mse, true)?, array![1., 0.]);

    let next = array![[3., 2.]];
    stats.partial_fit(&next, &next)?;
    assert_eq!(stats.raw_values(R2, true)?, array![0.5, 1.]);
    assert_eq!(stats.raw_values(ExplainedVariance, true)?, array![0.75, 1.]);
    Ok(())
}

#[test]
fn zero_and_small_weights_can_keep_extreme_observations_finite() -> Result<()> {
    let y = array![[f64::MAX], [1e200]];
    let p = array![[-f64::MAX], [0.]];
    let mut stats = RegressionStats::from_weighted(&y, &p, &array![0., 0.])?;
    assert!(stats.partial_fit_one(1e200, 0.).is_err());
    stats.partial_fit_with_sample_weight(&y, &p, &array![0., 1e-200])?;
    assert_eq!((stats.count(), stats.weight_sum()), (4, 1e-200));
    assert_eq!(stats.score(Mape)?, 1.);
    Ok(())
}

#[test]
fn price_each_direction_after_merging() -> Result<()> {
    let mut stats = RegressionStats::from_vectors(&array![1e18], &array![0.])?;
    stats.merge(&RegressionStats::from_vectors(&array![0.], &array![2.])?)?;
    assert_eq!(stats.score(Pinball(0.))?, 1.);
    assert_eq!(stats.score(Pinball(1.))?, 5e17);
    assert_eq!(stats.score(Pinball(0.5))?, stats.score(Mae)? / 2.);
    assert!(stats.score(Pinball(f64::NAN)).is_err());
    Ok(())
}

#[test]
fn additive_bias_changes_r2_but_not_explained_variance() -> Result<()> {
    let y = array![[0., 3.], [2., 3.], [4., 3.]];
    let pred = &y + &array![1., -3.];
    let stats = RegressionStats::from_batch(&y, &pred)?;
    assert_eq!(stats.raw_values(ExplainedVariance, true)?, array![1., 1.]);
    assert_eq!(stats.raw_values(R2, true)?, array![0.625, 0.]);
    assert_eq!(stats.raw_values(R2, false)?[1], f64::NEG_INFINITY);
    assert!(stats.raw_values(ExplainedVariance, false)?[1].is_nan());
    assert_eq!(stats.variance_weighted(R2, true)?, 0.625);
    assert_eq!(stats.score(Rmse)?, 2.);
    assert_eq!(stats.score(Mse)?, 5.);
    assert_eq!(stats.average(Rmse, true, Some(&array![1., 3.]))?, 2.5);
    assert_eq!(
        mean_absolute_percentage_error(&array![0., -1.], &array![1., -2.])?,
        (1. / f64::EPSILON + 1.) / 2.
    );
    assert!(r2_score(&array![1.], &array![1.])?.is_nan());
    Ok(())
}

#[test]
fn zero_weight_shards_and_rejected_updates_preserve_state() -> Result<()> {
    let y = array![[2., 3.], [3., 6.]];
    let mut stats = RegressionStats::from_weighted(&y, &(-&y), &array![0., 0.])?;
    assert!(stats.score(Mae).is_err());
    stats.partial_fit(&y, &y)?;
    assert!(
        stats
            .partial_fit_with_sample_weight(&y, &y, &array![-1., 1.])
            .is_err()
    );
    assert!(
        stats
            .partial_fit(&y.t().to_owned(), &(&y * f64::NAN))
            .is_err()
    );
    assert!(
        stats
            .merge(&RegressionStats::from_vectors(&array![1.], &array![1.])?)
            .is_err()
    );
    assert_eq!(stats.count(), 4);
    assert_eq!(stats.weight_sum(), 2.);
    assert_eq!(stats.score(R2)?, 1.);
    assert_eq!(stats.score(Mae)?, 0.);
    assert!(stats.average(R2, true, Some(&array![1.])).is_err());
    Ok(())
}
