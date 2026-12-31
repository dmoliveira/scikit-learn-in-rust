use sklearn_rust::{
    Matrix, Result, array,
    csr::{CsrMatrix, Features},
    neighbors::{CentroidPriors::*, DistanceMetric::*, NearestCentroid as Fit},
};

#[test]
fn small_classes_move_farther_toward_the_overall_mean() -> Result<()> {
    let x = array![[0.], [2.], [6.], [8.], [7.], [7.]];
    let y = array![2, 2, 7, 7, 7, 7];
    let csr = Features::from(&x).to_csr()?;
    let q = array![[3.9], [4.], [4.1]];
    let sparse = Features::from(&q).to_csr()?;
    for rows in [Features::from(&x), (&csr).into()] {
        for metric in [Euclidean, Manhattan] {
            let default = Fit::fit_with_metric(rows, &y, metric)?;
            assert_eq!(default.class_prior(), [0.5, 0.5]);
            assert_eq!(default.predict(&q)?, array![2, 2, 7]);
            let more = Fit::fit_with_options(rows, &y, metric, None, Empirical)?;
            assert_eq!(more.class_prior(), [1. / 3., 2. / 3.]);
            assert_eq!(more.predict_sparse(&sparse)?, array![7, 7, 7]);
            // The pooled standard deviation and its median are both 1.
            // At threshold 1/2, the steps are sqrt(1/3) and sqrt(1/12).
            let shrunk = Fit::fit_with_options(rows, &y, metric, Some(0.5), Explicit(&[1., 2.]))?;
            let expected = array![[1. + (1_f64 / 3.).sqrt()], [7. - (1_f64 / 12.).sqrt()]];
            assert!((shrunk.centroids() - expected).mapv(f64::abs).sum() < 2e-15);
            assert_eq!(shrunk.predict(&q)?, array![2, 2, 7]);
            assert_eq!(shrunk.predict_sparse(&sparse)?, shrunk.predict(&q)?);
            let pooled = Fit::fit_with_options(rows, &y, metric, Some(4.), Uniform)?;
            assert_eq!(pooled.centroids(), &array![[5.], [5.]]);
            assert_eq!(pooled.predict(&q)?, array![2, 2, 2]);
        }
    }
    Ok(())
}

#[test]
fn nonuniform_priors_change_the_distance_units_and_keep_implicit_zeros() -> Result<()> {
    let x = array![
        [0., 0.],
        [2., 50.],
        [1., 0.],
        [4., 41.],
        [4., 61.],
        [6., 81.],
        [5., 71.],
        [4., 0.]
    ];
    let y = array![2, 2, 2, 7, 7, 7, 7, 7];
    let q = array![[0., 55.], [4., 0.], [5., 50.], [0., 0.], [2., 47.]];
    let csr = Features::from(&x).to_csr()?;
    let sparse = Features::from(&q).to_csr()?;
    for (metric, last) in [(Euclidean, 2), (Manhattan, 7)] {
        let near = [0.499999999, 0.500000001];
        let flat = Fit::fit_with_options(&x, &y, metric, None, Explicit(&near))?;
        assert_eq!(flat.class_prior(), near);
        assert_eq!(flat.predict(&q)?, array![7, 2, 7, 2, 7]);
        for rows in [Features::from(&x), (&csr).into()] {
            let fit = Fit::fit_with_options(rows, &y, metric, None, Empirical)?;
            assert_eq!(fit.class_prior(), [0.375, 0.625]);
            assert_eq!(fit.centroids(), flat.centroids());
            assert_eq!(fit.predict(&q)?, array![2, 7, 7, 2, last]);
            assert_eq!(fit.predict_sparse(&sparse)?, fit.predict(&q)?);
            assert!(fit.predict(&Matrix::zeros((1, 3))).is_err());
            assert!(fit.predict(&array![[0., f64::NAN]]).is_err());
            assert!(
                fit.predict_sparse(&CsrMatrix::new((1, 1), vec![0, 0], vec![], vec![])?)
                    .is_err()
            );
        }
    }
    Ok(())
}

#[test]
fn zero_spreads_zero_priors_and_large_distances_have_defined_decisions() -> Result<()> {
    let x = array![[-1.], [1.]];
    let y = array![0, usize::MAX];
    let prior = Explicit(&[f64::MAX / 2., f64::MAX]);
    let fit = Fit::fit_with_options(&x, &y, Euclidean, Some(2.), prior)?;
    assert_eq!(fit.centroids(), &x);
    assert_eq!(fit.class_prior(), [1. / 3., 2. / 3.]);
    assert_eq!(
        fit.predict(&array![[-1.], [0.], [1.]])?,
        array![0, usize::MAX, usize::MAX]
    );
    let only = Fit::fit_with_options(&x, &y, Manhattan, None, Explicit(&[0., 1.]))?;
    assert_eq!(only.predict(&array![[-1.]])?, array![usize::MAX]);
    let same = Matrix::zeros((2, 1));
    let tie = Fit::fit_with_options(&same, &y, Euclidean, None, prior)?;
    assert_eq!(tie.predict(&array![[1e300]])?, array![usize::MAX]);
    Ok(())
}

#[test]
fn the_pooled_spread_need_not_fit_when_squared() -> Result<()> {
    let y = array![7, 7, 99, 99, 99, 99];
    let x = array![[0.], [2.], [6.], [8.], [7.], [7.]];
    let q = array![[3.9], [4.], [4.1]];
    let base = Fit::fit_with_options(&x, &y, Euclidean, Some(0.5), Empirical)?;
    for scale in [1e-250, 1e250] {
        let scaled = Features::from(&(&x * scale)).to_csr()?;
        let fit = Fit::fit_with_options(&scaled, &y, Euclidean, Some(0.5), Empirical)?;
        assert!(
            (fit.centroids() / scale - base.centroids())
                .mapv(f64::abs)
                .sum()
                < 5e-15
        );
        assert_eq!(fit.predict(&(&q * scale))?, base.predict(&q)?);
    }
    Ok(())
}

#[test]
fn a_tiny_threshold_can_move_a_center_by_a_normal_step() -> Result<()> {
    let y = array![2, 2, 7, 7];
    let threshold = f64::from_bits(1);
    for a in [2f64.powi(1000), 2f64.powi(1023)] {
        let x = array![[-a], [a], [a], [a]];
        let csr = Features::from(&x).to_csr()?;
        // Spread and median are both a. The class factor 1/2 cancels
        // the 2 in their sum, even if 2a itself overflows.
        for rows in [Features::from(&x), (&csr).into()] {
            for metric in [Euclidean, Manhattan] {
                let fit = Fit::fit_with_options(rows, &y, metric, Some(threshold), Uniform)?;
                assert_eq!(fit.centroids(), &array![[a * threshold], [a]]);
            }
        }
    }
    Ok(())
}

#[test]
fn reject_bad_thresholds_and_priors() {
    let x = Matrix::eye(2);
    let y = array![2, 7];
    for threshold in [0., -1., f64::INFINITY, f64::NAN] {
        assert!(Fit::fit_with_options(&x, &y, Euclidean, Some(threshold), Uniform).is_err());
    }
    for v in [
        vec![],
        vec![1.],
        vec![1., 2., 3.],
        vec![0., 0.],
        vec![-1., 2.],
        vec![1., f64::NAN],
        vec![f64::INFINITY, 0.],
        vec![f64::from_bits(1), f64::MAX],
    ] {
        assert!(Fit::fit_with_options(&x, &y, Manhattan, None, Explicit(&v)).is_err());
    }
}

#[cfg(feature = "serde")]
#[test]
fn checkpoints_retain_the_fitted_prior_and_validate_scale_dimensions()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    use serde_json::{from_value, json, to_value};
    let x = array![[0.], [2.], [6.], [8.], [7.], [7.]];
    let y = array![2, 2, 7, 7, 7, 7];
    let old = to_value(Fit::fit(&x, &y)?)?;
    assert!(old.get("discriminant").is_none());
    assert_eq!(from_value::<Fit>(old)?.class_prior(), [0.5, 0.5]);
    let fitted = Fit::fit_with_options(&x, &y, Manhattan, Some(0.5), Empirical)?;
    let state = to_value(&fitted)?;
    let saved = from_value::<Fit>(state.clone())?;
    assert_eq!(saved.class_prior(), fitted.class_prior());
    assert_eq!(saved.predict(&array![[4.1]])?, array![7]);
    for (key, value) in [
        ("spread", json!([])),
        ("spread", json!([-1.])),
        ("spread", json!([1., 1.])),
        ("prior", json!([1.])),
        ("prior", json!([0.2, 0.3])),
        ("prior", json!([-0.1, 1.1])),
        ("prior", json!([0.5, 0.5])),
        ("typo", json!(true)),
    ] {
        let mut bad = state.clone();
        bad["discriminant"][key] = value;
        assert!(from_value::<Fit>(bad).is_err());
    }
    Ok(())
}
