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
fn variational_prior_regularizes_dependent_columns_once() -> Result<()> {
    for kind in [
        WeightPrior::DirichletProcess,
        WeightPrior::DirichletDistribution,
    ] {
        let cfg = BayesianGaussianMixture {
            reg_covar: 1.,
            weight_concentration_prior_type: kind,
            ..Default::default()
        };
        for (n, amplitude) in [(3, 1.), (5, 2.)] {
            let mut x = Matrix::zeros((n, 2));
            x.row_mut(0).fill(-amplitude);
            x.row_mut(n - 1).fill(amplitude);
            let m = cfg.fit(&x)?;
            let scatter = 2. * amplitude * amplitude;
            let common = scatter + scatter / (n - 1) as f64;
            let nu = (n + 2) as f64;
            let cov = &m.covariances()[0];
            for ((i, j), &value) in cov.indexed_iter() {
                let expected = common + if i == j { n as f64 + 1. } else { 0. };
                assert!((value - expected / nu).abs() < 1e-12);
            }
            assert!((cov[[0, 0]] - cov[[0, 1]] - (n + 1) as f64 / nu).abs() < 1e-12);
            assert!(
                BayesianGaussianMixture {
                    reg_covar: 0.,
                    ..cfg
                }
                .fit(&x)
                .is_err()
            );
        }
        // Independent directions still receive only per-component regularization,
        // even with a large difference in units.
        for b in [1., 1e-12] {
            let x = array![[-2., 0.], [2., 0.], [0., -b], [0., b], [0., 0.]];
            let m = cfg.fit(&x)?;
            let cov = &m.covariances()[0];
            assert!((cov[[0, 0]] - 15. / 7.).abs() < 1e-12);
            assert!((cov[[1, 1]] - (5. + 2.5 * b * b) / 7.).abs() < 1e-12);
            assert_eq!(cov[[0, 1]], 0.);
        }
        // The last Cholesky pivot is close to roundoff, but the third
        // and fourth rows distinguish the two centered columns.
        let full = array![[-2., -2.], [2., 2.], [0., -5e-8], [0., 5e-8], [0., 0.]];
        let m = cfg.fit(&full)?;
        let cov = &m.covariances()[0];
        assert!((cov[[0, 0]] - cov[[0, 1]] - 5. / 7.).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn prior_regularization_is_independent_of_elimination_order() -> Result<()> {
    // Column 1 = 2 * (column 0 - column 2). Eliminating the first two
    // columns can magnify the rounding error in the final pivot.
    let rows = array![
        [0., -0.25, 0.125],
        [0., 0.25, -0.125],
        [1., 2., 0.],
        [-1., -2., 0.],
        [0., 0., 0.],
        [0., 0., 0.],
        [0., 0., 0.]
    ];
    for order in [[0, 1, 2], [1, 2, 0], [2, 0, 1]] {
        let x = Matrix::from_shape_fn(rows.dim(), |(i, j)| rows[[i, order[j]]]);
        let cfg = BayesianGaussianMixture {
            reg_covar: 1.,
            ..Default::default()
        };
        let fit = cfg.fit(&x)?;
        for j in 0..3 {
            let scatter = x.column(j).dot(&x.column(j));
            let expected = (scatter + scatter / 6. + 8.) / 10.;
            assert!((fit.covariances()[0][[j, j]] - expected).abs() < 1e-12);
        }
        assert!(
            BayesianGaussianMixture {
                reg_covar: 0.,
                ..cfg
            }
            .fit(&x)
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn tail_posteriors_preserve_relative_weights_and_separation() -> Result<()> {
    let x = array![[-1., 0.], [1., 0.], [1., 0.], [1., 0.]];
    let model = GaussianMixture {
        seed: 5,
        reg_covar: 1e-12,
        ..GaussianMixture::new(2)
    }
    .fit(&x)?;
    assert_eq!(model.weights(), &array![0.25, 0.75]);
    let q = array![
        [0., 0.],
        [0., 1000.],
        [0., -1000.],
        [0., 1e100],
        [0., -1e100]
    ];
    let posterior = model.predict_proba(&q)?;
    for row in posterior.rows() {
        for (&actual, &expected) in row.iter().zip(model.weights()) {
            assert!((actual - expected).abs() < 1e-10);
        }
    }
    assert_eq!(model.predict(&q)?, array![1, 1, 1, 1, 1]);
    assert!(model.score_samples(&q)?.iter().all(|v| v.is_finite()));
    // A shared orthogonal cost must also preserve an unequal first-axis cost.
    let side = array![[-1., 0.], [1., 0.], [-1., 1e100], [1., -1e100]];
    assert_eq!(model.predict(&side)?, array![0, 1, 0, 1]);
    Ok(())
}

#[test]
fn two_shared_axes_do_not_mask_a_smaller_log_odds_difference() -> Result<()> {
    // Two nearby centers and one distant center. The last two axes have
    // the same distribution in every component and cancel from the odds.
    let mut x = Matrix::zeros((8, 3));
    x.column_mut(0)
        .assign(&array![-1., -1., 65536., 1., 1., 1., 1., 1.]);
    let reg = 2_f64.powi(-40);
    let query = array![
        [-reg, 0., 0.],
        [-reg, 1e80, 1e30],
        [0., -1e30, 1e80],
        [reg, -1e80, 1e30]
    ];
    for seed in 0..6 {
        let fit = GaussianMixture {
            seed,
            reg_covar: reg,
            ..GaussianMixture::new(3)
        }
        .fit(&x)?;
        let right = fit.means().column(0).iter().position(|&v| v == 1.).unwrap();
        let post = fit.predict_proba(&query)?;
        let labels = fit.predict(&query)?;
        for (i, &q) in query.column(0).iter().enumerate() {
            let expected = 1. / (1. + 0.4 * (-2. * q / reg).exp());
            assert!((post[[i, right]] - expected).abs() < 1e-10);
            assert_eq!(labels[i] == right, expected > 0.5);
        }
        assert!(fit.score_samples(&array![[f64::MAX, 0., 0.]]).is_err());
    }
    let fit = GaussianMixture {
        reg_covar: 1.,
        ..Default::default()
    }
    .fit(&array![[0.], [0.]])?;
    // Half the squared norm still fits, even though the square overflows.
    let score = fit.score_samples(&array![[1.6e154]])?[0];
    assert!((score / -1.28e308 - 1.).abs() < 1e-14);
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
