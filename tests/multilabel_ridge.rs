use sklearn_rust::{
    Array2, Axis, Matrix, Result, Vector, array,
    csr::Features,
    linear_model::{Ridge, RidgeClassifier, RidgeClassifierCV},
    model_selection::k_fold,
};

#[test]
fn exact_zero_is_negative_and_no_label_has_to_win() -> Result<()> {
    let x = array![[-1.], [1.]];
    let y = array![[0, 1, 1], [1, 0, 1]];
    let cfg = RidgeClassifier {
        fit_intercept: false,
        ..RidgeClassifier::new(2.)
    };
    let m = cfg.fit_multilabel(&x, &y, None)?;
    // Each slope is the signed sum divided by two squares plus alpha.
    assert_eq!(m.model.coef, array![[0.5], [-0.5], [0.]]);
    let q = array![[-1.], [0.], [1.]];
    let rows = Features::from(&q).to_csr()?;
    assert_eq!(
        m.decision_function(&rows)?,
        array![[-0.5, 0.5, 0.], [0., 0., 0.], [0.5, -0.5, 0.]]
    );
    assert_eq!(m.predict(&q)?, array![[0, 1, 0], [0, 0, 0], [1, 0, 0]]);
    assert_eq!(m.score(&x, &y)?, 0.);
    let fit = RidgeClassifier::new(2.).fit_multilabel(&x, &y, None)?;
    assert_eq!(fit.predict(&x)?, y);
    assert_eq!(fit.score(&x, &y)?, 1.);
    Ok(())
}

#[test]
fn balancing_multiplies_factors_and_constant_columns_are_neutral() -> Result<()> {
    let x = array![[0., 1.], [2., 2.], [4., 0.], [5., 0.], [0., 0.], [1., 4.]];
    let y = array![
        [1, 0, 1],
        [1, 1, 1],
        [0, 0, 1],
        [0, 1, 1],
        [1, 0, 1],
        [1, 0, 1]
    ];
    let rows = Features::from(&x).to_csr()?;
    let w = array![1., 2., 3., 4., 5., 6.];
    // First two columns each have class frequencies 4/6 and 2/6.
    let weights = &w * &array![0.5625, 1.125, 1.125, 2.25, 0.5625, 0.5625];
    let signed = y.mapv(|v| 2. * v as f64 - 1.);
    let oracle = Ridge::new(1.).solve(&x, signed.view(), Some(&weights), true)?;
    for input in [Features::from(&x), Features::from(&rows)] {
        let cfg = RidgeClassifier {
            balanced: true,
            ..Default::default()
        };
        let fit = cfg.fit_multilabel(input, &y, Some(&w))?;
        assert!((&fit.model.coef - &oracle.coef).mapv(f64::abs).sum() < 1e-11);
        assert!(
            (fit.decision_function(&rows)? - oracle.predict(&x)?)
                .mapv(f64::abs)
                .sum()
                < 1e-10
        );
        assert_eq!(fit.predict(&x)?.column(2), array![1, 1, 1, 1, 1, 1]);
    }
    Ok(())
}

fn table() -> (Matrix, Array2<usize>, Vector) {
    let x = Matrix::from_shape_fn((19, 4), |(i, j)| {
        if (i + j) % 3 == 0 {
            0.
        } else {
            ((i * 17 + j * 7 + i * j) % 23) as f64 - 9.
        }
    });
    let y = Array2::from_shape_fn((19, 3), |(i, j)| usize::from(x[[i, j]] + x[[i, 3]] > 2.));
    let weights = Vector::from_shape_fn(19, |i| (i % 5 + 1) as f64);
    (x, y, weights)
}

#[test]
fn explicit_and_contiguous_folds_maximize_weighted_whole_row_hits() -> Result<()> {
    let (x, y, w) = table();
    let rows = Features::from(&x).to_csr()?;
    let cfg = RidgeClassifierCV {
        cv: Some(4),
        ..RidgeClassifierCV::new([0.1, 8., 120.])
    };
    let folds = k_fold(x.nrows(), 4)?.collect::<Vec<_>>();
    let fit = cfg.fit_multilabel(&rows, &y, Some(&w))?;
    let custom = cfg.fit_multilabel_with_splits(&x, &y, &folds, Some(&w))?;
    assert_eq!(fit.alpha, custom.alpha);
    assert_eq!(fit.scores, custom.scores);
    for (j, &a) in cfg.alphas.iter().enumerate() {
        let mut mean = 0.;
        for f in &folds {
            let m = RidgeClassifier::new(a).fit_multilabel(
                &x.select(Axis(0), &f.train),
                &y.select(Axis(0), &f.train),
                Some(&w.select(Axis(0), &f.train)),
            )?;
            let p = m.predict(&x)?;
            let correct = f
                .test
                .iter()
                .filter(|&&i| y.row(i) == p.row(i))
                .map(|&i| w[i])
                .sum::<f64>();
            mean += correct / w.select(Axis(0), &f.test).sum() / folds.len() as f64;
        }
        assert_eq!(fit.scores[[j, 0]], mean);
    }
    let tied = RidgeClassifierCV {
        cv: Some(19),
        ..RidgeClassifierCV::new([5., 1.])
    };
    let model = tied.fit_multilabel(&x, &Array2::ones((19, 2)), None)?;
    assert_eq!(model.alpha, array![5.]);
    // Accumulating nineteen 1/19 terms rounds by a few ulps.
    assert!((model.best_score[0] - 1.).abs() < 1e-15);
    Ok(())
}

#[test]
fn deleted_errors_match_each_signed_refit() -> Result<()> {
    let (x, y, mut w) = table();
    w[1] = 0.;
    let cfg = RidgeClassifierCV {
        store_cv_results: true,
        ..Default::default()
    };
    let fit = cfg.fit_multilabel(&x, &y, Some(&w))?;
    let errors = fit.cv_results.as_ref().unwrap();
    assert_eq!(errors.dim(), (19, 3, 3));
    for (j, &a) in cfg.alphas.iter().enumerate() {
        let mut loss = 0.;
        for i in 0..x.nrows() {
            let train = (0..x.nrows()).filter(|&r| r != i).collect::<Vec<_>>();
            let model = RidgeClassifier::new(a).fit_multilabel(
                &x.select(Axis(0), &train),
                &y.select(Axis(0), &train),
                Some(&w.select(Axis(0), &train)),
            )?;
            let margins = model.decision_function(&x.select(Axis(0), &[i]))?;
            for t in 0..3 {
                let e = w[i] * (2. * y[[i, t]] as f64 - 1. - margins[[0, t]]).powi(2);
                assert!((errors[[i, t, j]] - e).abs() < 1e-9);
                loss += e;
            }
        }
        assert!((fit.scores[[j, 0]] + loss / y.len() as f64).abs() < 1e-10);
    }
    Ok(())
}

#[test]
fn reject_bad_indicators_and_invalid_weights() -> Result<()> {
    let x = array![[-1.], [1.]];
    let cfg = RidgeClassifier::new(1.);
    let cv = RidgeClassifierCV::default();
    for y in [
        Array2::zeros((2, 0)),
        array![[1, 0]],
        array![[0, 1], [0, 2]],
    ] {
        assert!(cfg.fit_multilabel(&x, &y, None).is_err());
        assert!(cv.fit_multilabel(&x, &y, None).is_err());
    }
    let y = array![[0, 1], [1, 0]];
    for w in [
        array![0., 0.],
        array![-1., 1.],
        array![1.],
        array![1., f64::NAN],
    ] {
        assert!(cfg.fit_multilabel(&x, &y, Some(&w)).is_err());
    }
    let model = cfg.fit_multilabel(&x, &y, None)?;
    assert!(model.score(&x, &array![[0, 1], [2, 1]]).is_err());
    assert!(model.predict(&array![[1., 0.]]).is_err());
    assert!(model.score(&x, &array![[1], [0]]).is_err());
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn checked_indicator_model_reload_keeps_two_margins_for_two_columns() -> Result<()> {
    use sklearn_rust::linear_model::MultilabelRidgeDecision;
    let x = array![[-1.], [1.]];
    let fit = RidgeClassifier::new(1.).fit_multilabel(&x, &array![[0, 1], [1, 0]], None)?;
    let mut saved = serde_json::to_value(&fit).unwrap();
    let loaded: MultilabelRidgeDecision = serde_json::from_value(saved.clone()).unwrap();
    assert_eq!(loaded.predict(&x)?, fit.predict(&x)?);
    saved["model"]["intercept"]["data"] = serde_json::json!([0.]);
    saved["model"]["intercept"]["dim"] = serde_json::json!([1]);
    assert!(serde_json::from_value::<MultilabelRidgeDecision>(saved).is_err());
    Ok(())
}
