use sklearn_rust::{Result, Vector, array, isotonic::*};

#[test]
fn hard_label_plateaus_divide_counts_only_after_pooling() -> Result<()> {
    let x = array![0., 1., 2., 3., 4., 5.];
    let y = array![1., 1., 0., 1., 0., 0.];
    let unit = array![1., 1., 1., 1., 1., 1.];
    // Every proper prefix has more ones than zeroes. The final plateau
    // has exactly three of each, even after merging a two-thirds block.
    for weights in [None, Some(&unit)] {
        assert_eq!(isotonic_regression(&y, weights, true)?, &unit * 0.5);
        assert_eq!(
            isotonic_regression(&(1. - &y), weights, false)?,
            &unit * 0.5
        );
    }
    for scores in [x, array![1., 1., 1., 1., 1., 1.]] {
        let fit = IsotonicRegression::default().fit(&scores, &y)?;
        assert_eq!(fit.predict(&scores)?, &unit * 0.5);
    }
    Ok(())
}

#[test]
fn mixed_binary_and_weighted_blocks_match_the_interval_formula() -> Result<()> {
    // Test the transition from unit counts to general weighted levels.
    // For row i, maximize over starts and minimize over ends of intervals
    // containing i. No stack or choice of plateau boundaries is needed.
    let w = array![1., 1., 1., 2., 1., 1.];
    for mut code in 0..3_usize.pow(w.len() as u32) {
        let y = Vector::from_shape_simple_fn(w.len(), || {
            let v = [0., 1., -2.][code % 3];
            code /= 3;
            v
        });
        let z = isotonic_regression(&y, Some(&w), true)?;
        for i in 0..w.len() {
            let mut expected = f64::NEG_INFINITY;
            for start in 0..=i {
                let mut lowest = f64::INFINITY;
                for end in i..w.len() {
                    let mass = (start..=end).map(|j| w[j]).sum::<f64>();
                    let sum = (start..=end).map(|j| y[j] * w[j]).sum::<f64>();
                    lowest = lowest.min(sum / mass);
                }
                expected = expected.max(lowest);
            }
            assert!((z[i] - expected).abs() < 1e-15, "{y:?} at {i}");
        }
    }
    Ok(())
}

#[test]
fn tiny_weighted_blocks_can_move_or_cancel_the_whole_plateau() -> Result<()> {
    let m = f64::MAX;
    for (y, w, height) in [
        (array![m, 1.], array![1., m], 2.),
        (array![m, -1.], array![1., m], 0.),
        (array![m, 0.], array![1., m], 1.),
        (array![0., -m], array![m, 1.], -1.),
        // The smaller *share* underflows even though the answer is normal.
        (
            array![2f64.powi(900), 0.],
            array![2f64.powi(-700), 2f64.powi(700)],
            2f64.powi(-500),
        ),
    ] {
        for sign in [1., -1.] {
            let cfg = IsotonicRegression {
                increasing: Some(sign > 0.),
                ..Default::default()
            };
            let targets = &y * sign;
            let want = Vector::from_elem(2, sign * height);
            assert_eq!(isotonic_regression(&targets, Some(&w), sign > 0.)?, want);
            for x in [array![0., 1.], array![1., 1.]] {
                let model = cfg.fit_with_sample_weight(&x, &targets, &w)?;
                assert_eq!(model.predict(&x)?, want);
            }
        }
    }
    Ok(())
}

#[test]
fn a_binary_plateau_at_one_quarter_stays_on_the_bin_edge() -> Result<()> {
    // Ordered calibration rows 138..146 in the held-out digits exercise.
    // Merging the means of the first three and last five gives 0.25.next_up().
    let x = array![0., 1., 2., 3., 4., 5., 6., 7.];
    let y = array![1., 0., 0., 1., 0., 0., 0., 0.];
    let expected = y.mapv(|_| 0.25);
    assert_eq!(isotonic_regression(&y, None, true)?, expected);
    let model = IsotonicRegression::default().fit(&x, &y)?;
    assert_eq!(*model.y_thresholds(), array![0.25, 0.25]);
    assert_eq!(
        model.predict(&array![0., 5.5, 7.])?,
        array![0.25, 0.25, 0.25]
    );
    // The same calculation also applies to tied locations and unit weights.
    let loc = array![0., 0., 0., 1., 1., 1., 1., 1.];
    let model = IsotonicRegression::default().fit_with_sample_weight(&loc, &y, &y.mapv(|_| 1.))?;
    assert_eq!(model.predict(&array![0.5])?[0], 0.25);
    // A discarded row must not switch the other rows to rounded means.
    let with_zero = IsotonicRegression::default().fit_with_sample_weight(
        &array![0., 1., 2., 3., 4., 5., 6., 7., 3.5],
        &array![1., 0., 0., 1., 0., 0., 0., 0., 42.],
        &array![1., 1., 1., 1., 1., 1., 1., 1., 0.],
    )?;
    assert_eq!(with_zero.predict(&x)?, expected);
    Ok(())
}

#[test]
fn tied_x_pools_before_ordering_and_clips_after_fitting() -> Result<()> {
    let x = array![4., 2., 2., 0., 1., 3., 1.5];
    let y = array![9., 5., 1., 0., 6., 3., 500.];
    let w = array![1., 1., 3., 1., 1., 1., 0.];
    let cfg = IsotonicRegression {
        y_max: Some(7.),
        out_of_bounds: OutOfBounds::Clip,
        ..Default::default()
    };
    let fit = cfg.fit_with_sample_weight(&x, &y, &w)?;
    // The tied group at 2 has weight four and mean 2. It pools with 6 at 1.
    assert_eq!(*fit.x_thresholds(), array![0., 1., 2., 3., 4.]);
    let p = fit.predict(&array![-1., 0.5, 1.5, 2.5, 4., 8.])?;
    assert!(
        (&p - &array![0., 1.4, 2.8, 2.9, 7., 7.])
            .iter()
            .all(|v| v.abs() < 1e-12)
    );
    Ok(())
}

#[test]
fn decreasing_and_constant_plateaus_keep_only_endpoints() -> Result<()> {
    let x = array![3., 5., 2., 1., 4.];
    let y = array![3., 1., 2., 8., 4.];
    let fit = IsotonicRegression {
        increasing: None,
        ..Default::default()
    }
    .fit(&x, &y)?;
    assert!(!fit.increasing);
    assert_eq!(*fit.x_thresholds(), array![1., 2., 4., 5.]);
    assert_eq!(*fit.y_thresholds(), array![8., 3., 3., 1.]);
    assert!(fit.predict(&array![0.])?[0].is_nan());
    let cfg = IsotonicRegression {
        out_of_bounds: OutOfBounds::Raise,
        ..Default::default()
    };
    assert!(cfg.fit(&x, &y)?.predict(&array![6.]).is_err());
    assert_eq!(
        cfg.fit(&array![2., 2.], &array![1., 3.])?.predict(&x)?,
        array![2., 2., 2., 2., 2.]
    );
    Ok(())
}

#[test]
fn interpolation_keeps_offsets_smaller_than_a_rounded_fraction() -> Result<()> {
    let m = f64::MAX;
    let tiny = f64::from_bits(1);
    for (lo, hi) in [(-m, m), (-m, 0.), (0., m), (-1., 1.)] {
        let x = array![lo, hi];
        let q = array![lo, -1., -tiny, 0., tiny, 1., hi].mapv(|v| v.clamp(lo, hi));
        for sign in [1., -1.] {
            let model = IsotonicRegression {
                increasing: Some(sign > 0.),
                ..Default::default()
            }
            .fit(&x, &(&x * sign))?;
            assert_eq!(model.predict(&q)?, &q * sign);
        }
    }
    Ok(())
}

#[test]
fn adjacent_queries_on_a_sloping_segment_cannot_reverse_order() -> Result<()> {
    let x = array![-1.3630363107784427, 2.730201140635753];
    let y = array![-9.82503352163943, 1.0492672406120507];
    let q = 1.4106727339294451_f64;
    let fitted = IsotonicRegression::default().fit(&x, &y)?;
    let predictions = fitted.predict(&array![q.next_down(), q, q.next_up()])?;
    assert!(predictions.iter().is_sorted());
    Ok(())
}

#[test]
fn projection_satisfies_weighted_first_order_conditions() -> Result<()> {
    let y = array![3., 1., 7., 2., 6., -4., 5., 2., 8.];
    let w = array![1., 2., 1., 1., 3., 1., 5., 3., 1.];
    let z = isotonic_regression(&y, Some(&w), true)?;
    let mut dual = 0.;
    for i in 0..z.len() {
        dual += w[i] * (y[i] - z[i]);
        assert!(dual >= -1e-12);
        if i + 1 < z.len() {
            assert!(z[i] <= z[i + 1]);
        }
        if i + 1 == z.len() || z[i] < z[i + 1] {
            assert!(dual.abs() < 1e-12);
        }
    }
    assert!(isotonic_regression(&y, Some(&(-w)), true).is_err());
    Ok(())
}
