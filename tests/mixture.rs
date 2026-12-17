use sklearn_rust::{
    Matrix, Result, array,
    mixture::{BayesianGaussianMixture, GaussianMixture, WeightPrior},
};
use statrs::consts::EULER_MASCHERONI;
use std::f64::consts::{LN_2, TAU};

#[test]
fn full_covariance_density_survives_a_large_offset() -> Result<()> {
    // Population covariance [[1,1],[1,2]] has determinant one.
    let x = array![[-1., -2.], [-1., 0.], [1., 0.], [1., 2.]] + 1e12;
    let fit = GaussianMixture {
        reg_covar: 0.,
        ..Default::default()
    }
    .fit(&x)?;
    assert_eq!(fit.covariances()[0], array![[1., 1.], [1., 2.]]);
    assert!(fit.converged);
    assert_eq!(fit.n_iter(), 2);
    let query = array![[0., 0.], [1., 2.], [1., -2.]] + 1e12;
    for (logp, half_distance) in fit.score_samples(&query)?.iter().zip([0., 1., 5.]) {
        assert!((logp + TAU.ln() + half_distance).abs() < 1e-12);
    }
    // The exact mean lies halfway between adjacent representable values.
    let adjacent = array![[1e16], [1e16 + 2.]];
    let model = GaussianMixture::default().fit(&adjacent)?;
    assert!((model.score(&adjacent)? - model.lower_bound()).abs() < 1e-12);
    Ok(())
}

#[test]
fn variational_scores_include_precision_mean_and_stick_uncertainty() -> Result<()> {
    let x = array![[-1.], [0.], [1.]];
    let cfg = BayesianGaussianMixture {
        reg_covar: 0.,
        ..Default::default()
    };
    let finite = BayesianGaussianMixture {
        weight_concentration_prior_type: WeightPrior::DirichletDistribution,
        ..cfg
    }
    .fit(&x)?;
    let stick = cfg.fit(&x)?;
    // nu = beta = 4, inverse scale = 3, psi(2) = 1 - Euler's constant.
    let expected = 0.5 * (1. - EULER_MASCHERONI - LN_2 - 0.25 - (TAU * 0.75).ln());
    assert_eq!(finite.covariances()[0], array![[0.75]]);
    let query = array![[0.], [1.]];
    let scores = finite.score_samples(&query)?;
    assert!((scores[0] - expected).abs() < 1e-12);
    assert!((scores[1] - expected + 2. / 3.).abs() < 1e-12);
    // A single truncated Beta(4,1) stick has normalized weight one but
    // E[log v] = -1/4, unlike the one-element Dirichlet.
    assert_eq!(stick.weights(), &array![1.]);
    assert!((stick.score(&query)? - finite.score(&query)? + 0.25).abs() < 1e-12);
    Ok(())
}

#[test]
fn posteriors_are_normalized_in_the_tails_and_follow_component_order() -> Result<()> {
    let x = array![[-5.], [-4.], [-3.], [3.], [4.], [5.]];
    let query = array![[-1e6], [0.], [1e6]];
    let cfg = GaussianMixture {
        seed: 42,
        ..GaussianMixture::new(2)
    };
    let fit = cfg.fit(&x)?;
    let left = usize::from(fit.means()[[0, 0]] > 0.);
    let posterior = fit.predict_proba(&query)?;
    let labels = fit.predict(&query)?;
    assert_eq!((labels[0], labels[2]), (left, 1 - left));
    for (row, expected) in posterior.rows().into_iter().zip([1., 0.5, 0.]) {
        assert!((row[left] - expected).abs() < 1e-12);
        assert!((row.sum() - 1.).abs() < 1e-12);
    }
    assert!(fit.score_samples(&query)?[0].is_finite());
    assert!(fit.lower_bounds().windows(2).all(|w| w[1] >= w[0] - 1e-12));
    assert!((fit.score(&x)? - fit.lower_bound()).abs() < 1e-12);
    Ok(())
}

#[test]
fn equal_scales_distinguish_both_tails_and_both_sides_of_zero() -> Result<()> {
    let x = Matrix::from_shape_fn((128, 1), |(i, _)| if i < 64 { -1. } else { 1. });
    let em = GaussianMixture {
        reg_covar: 1. / 1024.,
        ..GaussianMixture::new(2)
    };
    let vb = BayesianGaussianMixture {
        reg_covar: em.reg_covar,
        weight_concentration_prior_type: WeightPrior::DirichletDistribution,
        ..BayesianGaussianMixture::new(2)
    };
    for fit in [em.fit(&x)?, vb.fit(&x)?] {
        let right = usize::from(fit.means()[[0, 0]] < 0.);
        let left = 1 - right;
        // The log odds are 2 * mean * reading / variance. In the tails
        // subtracting either center rounds to the same displacement.
        let far = 2_f64.powi(80);
        let tiny = far.recip();
        let q = array![[-far], [-tiny], [0.], [tiny], [far]];
        let p = fit.predict_proba(&q)?;
        assert_eq!(p.column(right), array![0., 0.5, 0.5, 0.5, 1.]);
        // The two nonzero central readings have distinct winners even
        // though their responsibilities round to the same pair of halves.
        assert_eq!(fit.predict(&q)?, array![left, left, 0, right, right]);
        let score = fit.score_samples(&q)?;
        let penalty = 0.5 * far * far / fit.covariances()[0][[0, 0]];
        assert!((score[0] / penalty + 1.).abs() < 1e-14);
        assert_eq!(score[0], score[4]);
        assert!(fit.predict(&array![[f64::MAX]]).is_err());
    }
    Ok(())
}

#[test]
fn changing_units_preserves_the_inner_and_outer_winners() -> Result<()> {
    // Multiplying the reading by the separation in the original units
    // would underflow in one fit and overflow in the other.
    let far = 2_f64.powi(400);
    for unit in [2_f64.powi(-500), 2_f64.powi(500)] {
        let x = Matrix::from_shape_fn((64, 1), |(i, _)| unit * [-3., -1., 1., 3.][i % 4]);
        let fit = GaussianMixture {
            reg_covar: (unit / 32.).powi(2),
            ..GaussianMixture::new(4)
        }
        .fit(&x)?;
        let q = array![[-far], [-far.recip()], [far.recip()], [far]] * unit;
        let labels = fit.predict(&q)?;
        assert_eq!(
            labels.mapv(|i| fit.means()[[i, 0]] / unit),
            array![-3., -1., 1., 3.]
        );
    }
    Ok(())
}

#[test]
fn the_full_distance_can_overflow_before_its_half_does() -> Result<()> {
    let fit = GaussianMixture {
        reg_covar: 1.,
        ..GaussianMixture::new(2)
    }
    .fit(&array![[-32., 0.], [-32., 0.], [32., 0.], [32., 0.]])?;
    let right = usize::from(fit.means()[[0, 0]] < 0.);
    // Each squared residual is about 1e308. Their sum overflows, but
    // the Gaussian penalty is half that sum and is representable.
    let q = array![[1e154, 1e154], [-1e154, 1e154]];
    assert_eq!(fit.predict(&q)?, array![right, 1 - right]);
    assert_eq!(fit.predict_proba(&q)?.column(right), array![1., 0.]);
    for score in fit.score_samples(&q)? {
        assert!((score / 1e308 + 1.).abs() < 1e-14);
    }
    assert!(fit.score_samples(&array![[2e154, 1e154]]).is_err());
    Ok(())
}

#[test]
fn equal_scales_keep_the_weight_when_opposite_readings_cancel() -> Result<()> {
    // The center at two has three times the mass. At [z, 3+x, -z]
    // the log odds are ln(3) + 2*x/variance, even if z - 1 rounds to z.
    let x = Matrix::from_shape_fn((32, 3), |(i, _)| if i < 8 { 0. } else { 2. });
    let variance = 1. / 1024.;
    let fit = GaussianMixture {
        reg_covar: variance,
        ..GaussianMixture::new(2)
    }
    .fit(&x)?;
    let right = usize::from(fit.means()[[0, 0]] == 0.);
    assert_eq!(fit.covariances()[0], fit.covariances()[1]);
    let z = 1e30;
    let q = array![[z, 3., -z], [-z, 3. - variance, z], [z, 3. + variance, -z]];
    let p = fit.predict_proba(&q)?;
    for (i, step) in [0., -2., 2.].into_iter().enumerate() {
        let odds = 3_f64.ln() + step;
        assert!((p[[i, right]] - 1. / (1. + (-odds).exp())).abs() < 1e-13);
    }
    assert_eq!(fit.predict(&q)?, array![right, 1 - right, right]);
    Ok(())
}

#[test]
fn a_rounded_product_cannot_decide_a_tied_projection() -> Result<()> {
    let x = Matrix::from_shape_fn((64, 4), |(i, j)| {
        let mean = [3., 1., 1., 1.][j];
        if i < 32 { -mean } else { mean }
    });
    let variance = 1. / 1024.;
    let fit = GaussianMixture {
        reg_covar: variance,
        ..GaussianMixture::new(2)
    }
    .fit(&x)?;
    let right = usize::from(fit.means()[[0, 0]] < 0.);
    // The projection is 3*z - 2*z - z + t = t. Even the rounding error
    // of the first product alone is much larger than t.
    let z = 1e25;
    let q = array![
        [z, -2. * z, -z, -variance],
        [z, -2. * z, -z, 0.],
        [z, -2. * z, -z, variance]
    ];
    assert_eq!(fit.predict(&q)?, array![1 - right, 0, right]);
    let p = fit.predict_proba(&q)?;
    assert_eq!(p[[1, right]], 0.5);
    assert!((p[[2, right]] - 1. / (1. + (-2_f64).exp())).abs() < 1e-13);
    Ok(())
}

#[test]
fn a_distant_shared_sensor_changes_density_but_not_component_odds() -> Result<()> {
    let x = Matrix::from_shape_fn((128, 2), |(i, j)| match (j, i < 64) {
        (0, true) => -1.,
        (0, false) => 1.,
        _ => 0.,
    });
    let em = GaussianMixture {
        reg_covar: 1. / 1024.,
        ..GaussianMixture::new(2)
    };
    let vb = BayesianGaussianMixture {
        reg_covar: em.reg_covar,
        weight_concentration_prior_type: WeightPrior::DirichletDistribution,
        ..BayesianGaussianMixture::new(2)
    };
    for fit in [em.fit(&x)?, vb.fit(&x)?] {
        let right = usize::from(fit.means()[[0, 0]] < 0.);
        // Equal masses and diagonal covariances. On the first sensor the
        // log odds are 2 * mean * reading / variance; the second cancels.
        let cov = &fit.covariances()[right];
        let t = cov[[0, 0]] / fit.means()[[right, 0]];
        let far = 1e12;
        let q = array![[t, 0.], [t, far], [-t, -far], [-t, 0.], [0., far]];
        let p = fit.predict_proba(&q)?;
        // Centering each signed reading can round differently. Changing
        // only the shared reading must leave both probabilities identical.
        let expected = 1. / (1. + (-2_f64).exp());
        assert!((p[[1, right]] - expected).abs() < 1e-13);
        assert!((p[[2, 1 - right]] - expected).abs() < 1e-13);
        assert_eq!(p.row(0), p.row(1));
        assert_eq!(p.row(2), p.row(3));
        assert_eq!(
            fit.predict(&q)?,
            array![right, right, 1 - right, 1 - right, 0]
        );
        let scores = fit.score_samples(&q)?;
        let penalty = 0.5 * far * far / cov[[1, 1]];
        assert!(((scores[0] - scores[1]) / penalty - 1.).abs() < 1e-14);
        assert!(fit.predict_proba(&array![[t, f64::MAX]]).is_err());
    }
    Ok(())
}

#[test]
fn equal_marginals_can_still_depend_on_a_distinguishing_sensor() -> Result<()> {
    // Both components have covariance [[1,1],[1,2]], so the second
    // whitened residual is y - (x - mean). It still distinguishes them.
    let block = array![[-1., -2.], [-1., 0.], [1., 0.], [1., 2.]];
    // A third, independent sensor does cancel.
    let mut x = Matrix::zeros((8, 3));
    for (i, mut row) in x.rows_mut().into_iter().enumerate() {
        row[0] = block[[i % 4, 0]] + if i < 4 { -32. } else { 32. };
        row[1] = block[[i % 4, 1]];
        row[2] = if i % 4 == 1 || i % 4 == 2 { -1. } else { 1. };
    }
    let fit = GaussianMixture {
        reg_covar: 0.,
        ..GaussianMixture::new(2)
    }
    .fit(&x)?;
    let left = usize::from(fit.means()[[0, 0]] > 0.);
    let q = array![[0., 1. / 32., 1e12], [0., -1. / 32., 1e12]];
    assert_eq!(fit.predict(&q)?, array![left, 1 - left]);
    assert!((fit.predict_proba(&q)?[[0, left]] - 1. / (1. + (-2_f64).exp())).abs() < 1e-13);
    Ok(())
}

#[test]
fn correlated_tails_follow_the_conditional_direction_in_either_order() -> Result<()> {
    // The two centers are (±32, 0) and the covariance is [[1,1],[1,2]].
    // The log odds in favor of +32 are 64 * (2*x - y), including when
    // the sensor with the same mean in both components is observed first.
    let block = array![[-1., -2.], [-1., 0.], [1., 0.], [1., 2.]];
    let z = 1e25;
    let t = 2_f64.powi(-80);
    let readings = array![
        [-z, 0.],
        [z, 0.],
        [z, 2. * z],
        [0., t],
        [0., -t],
        [0., 1. / 32.]
    ];
    for (x, y) in [(0, 1), (1, 0)] {
        let train = Matrix::from_shape_fn((8, 2), |(i, j)| {
            if j == x {
                block[[i % 4, 0]] + if i < 4 { -32. } else { 32. }
            } else {
                block[[i % 4, 1]]
            }
        });
        let fit = GaussianMixture {
            reg_covar: 0.,
            ..GaussianMixture::new(2)
        }
        .fit(&train)?;
        assert_eq!(fit.covariances()[0], fit.covariances()[1]);
        let left = usize::from(fit.means()[[0, x]] > 0.);
        let right = 1 - left;
        let q = readings.select(ndarray::Axis(1), &[x, y]);
        assert_eq!(fit.predict(&q)?, array![left, right, 0, left, right, left]);
        let p = fit.predict_proba(&q)?;
        for (i, row) in readings.rows().into_iter().enumerate() {
            let odds = 64. * (2. * row[0] - row[1]);
            assert!((p[[i, right]] - 1. / (1. + (-odds).exp())).abs() < 1e-14);
        }
        // Both squared whitened residuals round to z² on each tail row.
        for score in fit.score_samples(&q)?.iter().take(3) {
            assert!((score / (z * z) + 1.).abs() < 1e-14);
        }
    }
    Ok(())
}

#[test]
fn opposing_readings_keep_the_prior_across_changes_of_units() -> Result<()> {
    // The centers are ±(32, 16), the variances are 1 and 4, and the
    // positive center has three times the mass. The log odds are
    // ln(3) + 64*x + 8*y. A determinant in raw units would not fit.
    let z = 1e25;
    for unit in [2_f64.powi(-480), 2_f64.powi(480)] {
        let train = Matrix::from_shape_fn((16, 2), |(i, j)| {
            let center = if i < 4 { -1. } else { 1. };
            let noise = if (i >> j) & 1 == 0 { -1. } else { 1. };
            unit * (center * [32., 16.][j] + noise * [1., 2.][j])
        });
        let fit = GaussianMixture {
            reg_covar: 0.,
            ..GaussianMixture::new(2)
        }
        .fit(&train)?;
        let right = usize::from(fit.means()[[0, 0]] < 0.);
        let q = array![[z, -8. * z], [-z, 8. * z], [0., -0.25]] * unit;
        let p = fit.predict_proba(&q)?;
        assert_eq!(fit.predict(&q)?, array![right, right, 1 - right]);
        for i in 0..2 {
            assert!((p[[i, right]] - 0.75).abs() < 1e-13);
        }
        assert!((p[[2, right]] - 3. / (3. + 2_f64.exp())).abs() < 1e-13);
    }
    Ok(())
}

#[test]
fn equal_variational_components_keep_the_diagonal_bisector() -> Result<()> {
    let x = Matrix::from_shape_fn((128, 2), |(i, _)| if i < 64 { -1. } else { 1. });
    let fit = BayesianGaussianMixture {
        reg_covar: 1. / 1024.,
        weight_concentration_prior_type: WeightPrior::DirichletDistribution,
        ..BayesianGaussianMixture::new(2)
    }
    .fit(&x)?;
    let cov = &fit.covariances()[0];
    assert_eq!(cov, &fit.covariances()[1]);
    assert_eq!(cov[[0, 0]], cov[[1, 1]]);
    assert!(cov[[0, 1]] > 0.);
    let right = usize::from(fit.means()[[0, 0]] < 0.);
    // [1,1] is an eigenvector. Its variance is the row sum, so a
    // displacement of this size on either sensor gives log odds of two.
    let step = (cov[[0, 0]] + cov[[0, 1]]) / fit.means()[[right, 0]];
    let tiny = 2_f64.powi(-80);
    let q = array![
        [tiny, 0.],
        [0., -tiny],
        [1e25, -1e25],
        [step, 0.],
        [0., step]
    ];
    assert_eq!(fit.predict(&q)?, array![right, 1 - right, 0, right, right]);
    let p = fit.predict_proba(&q)?;
    for i in 0..3 {
        assert_eq!(p[[i, right]], 0.5);
    }
    for i in 3..5 {
        assert!((p[[i, right]] - 1. / (1. + (-2_f64).exp())).abs() < 1e-14);
    }
    Ok(())
}

#[test]
fn seeded_soft_updates_are_reproducible_and_report_iteration_limits() -> Result<()> {
    let x = array![[-3.], [-2.], [-1.], [0.], [0.5], [2.], [2.5]];
    let cfg = BayesianGaussianMixture {
        seed: 17,
        max_iter: 5,
        tol: 0.,
        ..BayesianGaussianMixture::new(3)
    };
    let a = cfg.fit(&x)?;
    let b = cfg.fit(&x)?;
    assert_eq!(a.lower_bounds(), b.lower_bounds());
    assert!(a.lower_bounds().windows(2).all(|w| w[1] > w[0]));
    assert_eq!(a.predict_proba(&x)?, b.predict_proba(&x)?);
    assert_eq!(a.n_iter(), 5);
    assert!(!a.converged);
    assert!((a.weights().sum() - 1.).abs() < 1e-12);
    let first = GaussianMixture {
        max_iter: 1,
        ..GaussianMixture::new(2)
    }
    .fit(&x)?;
    assert!(!first.converged);
    assert!(first.score(&x)? > first.lower_bound());
    Ok(())
}

#[test]
fn singular_data_needs_regularization_and_bad_inputs_are_rejected() -> Result<()> {
    let x = Matrix::from_elem((4, 2), 3.);
    let cfg = GaussianMixture::new(2);
    assert!(
        GaussianMixture {
            reg_covar: 0.,
            ..cfg
        }
        .fit(&x)
        .is_err()
    );
    for fit in [cfg.fit(&x)?, BayesianGaussianMixture::new(2).fit(&x)?] {
        assert!(fit.score(&x)?.is_finite());
        assert!(fit.predict_proba(&array![[1.]]).is_err());
        assert!(fit.score_samples(&array![[f64::NAN, 1.]]).is_err());
        assert!(fit.predict(&Matrix::zeros((0, 2))).is_err());
    }
    for invalid in [
        GaussianMixture::new(0),
        GaussianMixture::new(5),
        GaussianMixture {
            tol: f64::INFINITY,
            ..cfg
        },
        GaussianMixture {
            reg_covar: -1.,
            ..cfg
        },
        GaussianMixture { max_iter: 0, ..cfg },
    ] {
        assert!(invalid.fit(&x).is_err());
    }
    assert!(cfg.fit(&array![[0.], [f64::NAN]]).is_err());
    assert!(GaussianMixture::default().fit(&array![[1.]]).is_err());
    assert!(
        BayesianGaussianMixture {
            weight_concentration_prior: Some(0.),
            ..Default::default()
        }
        .fit(&x)
        .is_err()
    );
    Ok(())
}
