use sklearn_rust::{
    Axis, Matrix, Result, Vector, array,
    csr::{CsrMatrix, Features},
    linear_model::{Ridge, RidgeCV, RidgeClassifier, RidgeClassifierCV},
    model_selection::Split,
};

#[test]
fn weighted_ridge_obeys_normal_equations_on_both_designs() -> Result<()> {
    let x = Matrix::from_shape_fn((43, 6), |(i, j)| match j {
        0 | 1 => (i % 5) as f64,
        2 => 1.,
        _ => ((i * j) as f64).cos(),
    });
    let y = Matrix::from_shape_fn((43, 3), |(i, j)| (i as f64 + 2. * j as f64).sin() + 4.);
    let w = Vector::from_shape_fn(43, |i| (i % 7) as f64);
    let csr = Features::from(&x).to_csr()?;
    for intercept in [false, true] {
        for a in [0.1, 3., 500.] {
            let cfg = Ridge::new(a);
            let dense = cfg.solve(&x, y.view(), Some(&w), intercept)?;
            let sparse = cfg.solve(&csr, y.view(), Some(&w), intercept)?;
            assert!((&dense.coef - &sparse.coef).mapv(f64::abs).sum() < 1e-8);
            let residual = (dense.predict(&x)? - &y) * w.view().insert_axis(Axis(1));
            let gradient = residual.t().dot(&x) + a * dense.coef;
            assert!(gradient.mapv(f64::abs).sum() < 1e-9);
            if intercept {
                assert!(residual.sum_axis(Axis(0)).mapv(f64::abs).sum() < 1e-10);
            }
        }
    }
    Ok(())
}

#[test]
fn ridge_margins_handle_noncontiguous_labels_and_binary_ties() -> Result<()> {
    let x = array![[-2., 0.], [-1., 0.], [1., 0.], [2., 0.]];
    let y = array![8, 8, 99, 99];
    let fit = RidgeClassifier::default().fit(&x, &y)?;
    assert_eq!(fit.model.coef.dim(), (1, 2));
    assert_eq!(fit.predict(&array![[0., 0.], [0.01, 0.]])?, array![8, 99]);
    let x = array![[-1., -1.], [1., -1.], [0., 2.], [0., 2.], [0., 2.]];
    let csr = Features::from(&x).to_csr()?;
    let y = array![97, 41, 3, 3, 3];
    let cfg = RidgeClassifier {
        balanced: true,
        ..Default::default()
    };
    let fit = cfg.fit(&csr, &y)?;
    assert_eq!(fit.classes, [3, 41, 97]);
    assert_eq!(fit.predict(&x)?, y);
    let w = array![5. / 3., 5. / 3., 5. / 9., 5. / 9., 5. / 9.];
    let other = RidgeClassifier::default().fit_with_sample_weight(&x, &y, &w)?;
    assert!((&fit.model.coef - &other.model.coef).mapv(f64::abs).sum() < 1e-10);
    assert!(cfg.fit(&x, &array![1, 1, 1, 1, 1]).is_err());
    Ok(())
}

#[test]
fn tied_signed_slopes_keep_the_first_class_and_first_penalty() -> Result<()> {
    let x = array![[-1.], [0.], [-1.], [1.], [2.], [1.], [-1.]];
    let y = array![3, 41, 97, 41, 3, 3, 97];
    let csr = Features::from(&x).to_csr()?;
    for design in [Features::from(&x), Features::from(&csr)] {
        for train in [vec![0, 1, 2, 3, 4], vec![4, 1, 3, 0, 2]] {
            // X'Y = [1, 1, -3], X'X = 7. Test at +1 and -1: the
            // smaller tied label wins the first row for every penalty.
            let split = Split {
                train,
                test: vec![5, 6],
            };
            let cv = RidgeClassifierCV {
                fit_intercept: false,
                ..RidgeClassifierCV::new([1., 2., 0.])
            };
            let fit = cv.fit_with_splits(design, &y, &[split], None)?;
            assert_eq!(fit.scores, array![[1.], [1.], [1.]]);
            assert_eq!(fit.alpha, array![1.]);
            // Both test rows now contribute to the refit.
            let refit = fit.model;
            assert_eq!(refit.model.coef, array![[0.3], [0.1], [-0.5]]);
        }
    }
    Ok(())
}

#[test]
fn weighted_signed_slopes_keep_zero_and_distinguish_a_small_lead() -> Result<()> {
    let x = array![[-2.], [7.], [-1.], [-4.], [-7.], [3.], [5.], [-3.]];
    let w = array![5., 1., 5., 5., 6., 5., 5., 0.];
    let y = array![41, 3, 3, 41, 3, 3, 3, 97];
    let csr = Features::from(&x).to_csr()?;
    let query = array![[1.], [-1.], [0.]];
    let fixed = RidgeClassifier {
        fit_intercept: false,
        ..RidgeClassifier::new(3.)
    };
    let deleted = RidgeClassifierCV {
        fit_intercept: false,
        ..RidgeClassifierCV::new([3.])
    };
    for design in [Features::from(&x), Features::from(&csr)] {
        let fit = fixed.fit_with_sample_weight(design, &y, &w)?;
        let selected = deleted.fit_with_sample_weight(design, &y, &w)?;
        for model in [&fit, &selected.model] {
            // The zero-weight class is still a candidate. The two
            // positive signed sums are both 30 and the denominator 621.
            assert_eq!(model.predict(&query)?, array![3, 41, 3]);
            assert_eq!(model.model.coef.column(0), array![30., -30., 30.] / 621.);
        }
    }
    let x = array![[1.], [1.]];
    let csr = Features::from(&x).to_csr()?;
    let mass = (1_u64 << 51) as f64;
    for design in [Features::from(&x), Features::from(&csr)] {
        for (extra, expected) in [(0., 3), (1., 41)] {
            let weights = array![mass, mass + extra];
            let fit = fixed.fit_with_sample_weight(design, &array![3, 41], &weights)?;
            assert_eq!(fit.predict(&query)?, array![expected, 3, 3]);
            assert_eq!(fit.model.coef[[0, 0]], extra / (2. * mass + extra + 3.));
        }
    }
    Ok(())
}

#[test]
fn signed_slopes_still_require_valid_weights_penalties_and_scales() -> Result<()> {
    let y = array![3, 41];
    for scale in [2_f64.powi(520), 2_f64.powi(-540)] {
        // The slope is finite even when its naive denominator is ∞ or 0.
        let x = array![[-scale], [scale]];
        let csr = Features::from(&x).to_csr()?;
        for design in [Features::from(&x), Features::from(&csr)] {
            let fit = RidgeClassifier {
                fit_intercept: false,
                ..RidgeClassifier::new(0.)
            }
            .fit(design, &y)?;
            assert!((fit.model.coef[[0, 0]] * scale - 1.).abs() < 1e-12);
        }
    }
    for alpha in [-1., f64::NAN, f64::INFINITY] {
        let cfg = RidgeClassifier {
            fit_intercept: false,
            ..RidgeClassifier::new(alpha)
        };
        assert!(cfg.fit(&array![[-1.], [1.]], &y).is_err());
    }
    let cv = RidgeClassifierCV {
        fit_intercept: false,
        ..RidgeClassifierCV::default()
    };
    let split = Split {
        train: vec![0, 1],
        test: vec![2],
    };
    let x = array![[1.], [-1.], [2.]];
    let w = array![0., 0., 1.];
    assert!(
        cv.fit_with_splits(&x, &array![3, 41, 3], &[split], Some(&w))
            .is_err()
    );
    Ok(())
}

#[test]
fn sparse_penalty_never_materializes_the_identity() -> Result<()> {
    let (n, p) = (20_000, 100_000);
    let x = CsrMatrix::new(
        (n, p),
        (0..=n).collect(),
        vec![p - 1; n],
        (0..n).map(|i| if i % 2 == 0 { 1. } else { -1. }).collect(),
    )?;
    let y = Vector::from_shape_fn(n, |i| if i % 2 == 0 { 7. } else { 1. });
    let model = Ridge::new(n as f64).fit(&x, &y)?;
    assert!((model.coef[p - 1] - 1.5).abs() < 1e-10);
    assert!((model.intercept - 4.).abs() < 1e-10);
    Ok(())
}

#[test]
fn press_matches_refitting_every_deleted_row_including_zero_weights() -> Result<()> {
    for (n, p) in [(19, 5), (8, 13), (6, 6)] {
        let x = Matrix::from_shape_fn((n, p), |(i, j)| {
            if j == 0 || (i + 3 * j) % 4 == 0 {
                0.
            } else {
                ((i * 7 + j * j) as f64).cos()
            }
        });
        let y = Matrix::from_shape_fn((n, 2), |(i, t)| {
            if t == 0 {
                2. * x[[i, 1]] + x[[i, 2]] + 4.
            } else {
                (i as f64).sin()
            }
        });
        let w = Vector::from_shape_fn(n, |i| (i % 5) as f64);
        let csr = Features::from(&x).to_csr()?;
        for fit_intercept in [true, false] {
            let cfg = RidgeCV {
                fit_intercept,
                alpha_per_target: true,
                store_cv_results: true,
                ..RidgeCV::new([0.02, 0.4, 21.])
            };
            let dense = cfg.solve(&x, y.view(), Some(&w))?;
            let sparse = cfg.solve(&csr, y.view(), Some(&w))?;
            assert_eq!(dense.alpha, sparse.alpha);
            assert!((&dense.coef - &sparse.coef).mapv(f64::abs).sum() < 1e-9);
            for (a, &alpha) in cfg.alphas.iter().enumerate() {
                let ridge = Ridge::new(alpha);
                for i in 0..n {
                    let train: Vec<_> = (0..n).filter(|&j| j != i).collect();
                    let model = ridge.solve(
                        &x.select(Axis(0), &train),
                        y.select(Axis(0), &train).view(),
                        Some(&w.select(Axis(0), &train)),
                        fit_intercept,
                    )?;
                    let pred = model.predict(&x.select(Axis(0), &[i]))?;
                    for t in 0..2 {
                        let expected = w[i] * (pred[[0, t]] - y[[i, t]]).powi(2);
                        for model in [&dense, &sparse] {
                            let got = model.cv_results.as_ref().unwrap()[[i, t, a]];
                            assert!(
                                (got - expected).abs() < 1e-8,
                                "row {i} response {t}: {got} vs {expected}"
                            );
                        }
                    }
                }
            }
            for t in 0..2 {
                let expected =
                    Ridge::new(dense.alpha[t]).solve(&x, y.view(), Some(&w), fit_intercept)?;
                assert!(
                    (&dense.coef.row(t) - &expected.coef.row(t))
                        .mapv(f64::abs)
                        .sum()
                        < 1e-9
                );
                assert!((dense.intercept[t] - expected.intercept[t]).abs() < 1e-9);
            }
        }
    }
    Ok(())
}

#[test]
fn press_keeps_the_shared_and_per_target_winners_when_only_totals_overflow() -> Result<()> {
    // The first response follows x, the second is orthogonal to x.
    // Deleting any active row leaves |residual| / scale equal to
    // a/(3+a) and (4+a)/(3+a) respectively. Row five has zero weight.
    let scale = 8e153;
    let x = array![[1.], [1.], [-1.], [-1.], [1.]];
    let y = array![[1., 1.], [1., -1.], [-1., 1.], [-1., -1.], [0., 0.]] * scale;
    let weights = array![1., 1., 1., 1., 0.];
    for alpha_per_target in [false, true] {
        let cfg = RidgeCV {
            alpha_per_target,
            fit_intercept: false,
            store_cv_results: true,
            ..RidgeCV::new([16., 4., 1.])
        };
        let fit = cfg.solve(&x, y.view(), Some(&weights))?;
        let errors = fit.cv_results.as_ref().unwrap();
        assert!(errors.iter().all(|v| v.is_finite()));
        assert!(errors.index_axis(Axis(0), 4).iter().all(|&v| v == 0.));
        for (a, &alpha) in cfg.alphas.iter().enumerate() {
            let loss = |v: f64| (v / (3. + alpha)).powi(2) * 4. / 5.;
            let first = loss(alpha);
            let second = loss(4. + alpha);
            let expected = if alpha_per_target {
                array![first, second]
            } else {
                array![(first + second) / 2.]
            };
            let actual = fit.scores.row(a).mapv(|v| -v / scale / scale);
            assert!((actual - expected).mapv(f64::abs).sum() < 1e-14);
        }
        if alpha_per_target {
            assert_eq!(fit.alpha, array![1., 16.]);
        } else {
            assert_eq!(fit.alpha, array![1.]);
        }
    }
    Ok(())
}

#[test]
fn a_shared_press_winner_can_differ_from_every_independent_winner() -> Result<()> {
    let x = array![[1.], [1.], [-1.], [-1.], [1.], [1.], [-1.], [-1.]];
    let cfg = RidgeCV {
        fit_intercept: false,
        ..RidgeCV::new([16., 4., 1.])
    };
    for (amplitude, shared) in [(1.5, 4.), (0., 1.)] {
        let targets = Matrix::from_shape_fn((8, 2), |(i, t)| {
            if t == 0 {
                x[[i, 0]]
            } else {
                [amplitude, -amplitude][i % 2]
            }
        });
        let joint = cfg.fit_multiple(&x, &targets)?;
        let separate = RidgeCV {
            alpha_per_target: true,
            ..cfg.clone()
        }
        .fit_multiple(&x, &targets)?;
        assert_eq!(joint.alpha, array![shared]);
        assert_eq!(separate.alpha, array![1., 16.]);
        // With a constant zero second target, every penalty minimizes its
        // loss. First-index selection differs but the optimum cost agrees.
        let gain = separate.best_score.mean().unwrap() - joint.best_score[0];
        assert_eq!(gain > 0., amplitude > 0.);
        assert!(gain >= 0.);
    }
    Ok(())
}

#[test]
fn stratified_folds_keep_class_blocks_and_ties_use_first_penalty() -> Result<()> {
    let y = array![19, 19, 19, 19, 19, 19, 1, 1, 1, 1, 1, 1, 7, 7, 7, 7, 7, 7];
    let x = Matrix::from_shape_fn((y.len(), 3), |(i, j)| f64::from(i / 6 == j));
    let cfg = RidgeClassifierCV {
        cv: Some(3),
        ..RidgeClassifierCV::new([5., 0., 1.])
    };
    let fit = cfg.fit(&x, &y)?;
    assert_eq!(fit.predict(&x)?, y);
    assert_eq!(fit.best_score, array![1.]);
    assert_eq!(fit.alpha, array![5.]);
    assert!(fit.cv_results.is_none());
    let target = Vector::from_elem(18, 7.);
    assert!(RidgeCV::new([0.]).fit(&x, &target).is_err());
    let cv = RidgeCV {
        cv: Some(4),
        ..RidgeCV::new([0., 1.])
    };
    assert_eq!(cv.fit(&x, &target)?.best_score, array![1.]);
    assert!(
        RidgeCV {
            alpha_per_target: true,
            ..cv
        }
        .fit(&x, &target)
        .is_err()
    );
    Ok(())
}
