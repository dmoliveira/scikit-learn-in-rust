use sklearn_rust::{
    Axis, Matrix, Result, Vector, array,
    csr::{CsrMatrix, Features},
    linear_model::{
        LinearModel, LinearRegression, MultiLinearModel, RANSACRegressor, Ridge, RidgeCV,
        RidgeClassifier, RidgeClassifierCV,
    },
};

#[test]
fn oversized_csr_width_returns_a_fit_error_before_centering() -> Result<()> {
    let y = array![0., 1., 0., 1.];
    let labels = array![0, 1, 0, 1];
    let targets = y.view().insert_axis(Axis(1));
    let ridge = Ridge::new(1.);
    let ransac = RANSACRegressor::new().with_min_samples(2);
    for width in [usize::MAX, isize::MAX as usize / size_of::<f64>() + 1] {
        let x = CsrMatrix::new((4, width), vec![0; 5], vec![], vec![])?;
        for result in [
            LinearRegression.fit(&x, &y).map(drop),
            ridge.fit(&x, &y).map(drop),
            ridge
                .solve_lsqr(&x, targets, None, false, 1e-9, 2)
                .map(drop),
            RidgeCV::default().fit(&x, &y).map(drop),
            RidgeClassifier::new(1.).fit(&x, &labels).map(drop),
            RidgeClassifierCV::default().fit(&x, &labels).map(drop),
            ransac.fit(&x, &y).map(drop),
        ] {
            assert_eq!(result, Err("too many features for least squares"));
        }
    }
    // The same empty rows are valid when the full model fits.
    let x = CsrMatrix::new((4, 1024), vec![0; 5], vec![], vec![])?;
    let fit = ridge.fit(&x, &y)?;
    assert_eq!(fit.coef, Vector::zeros(1024));
    assert_eq!(fit.intercept, 0.5);
    Ok(())
}

#[test]
fn overflowing_products_cancel_before_rounding_the_prediction() -> Result<()> {
    let model = LinearModel {
        coef: array![2., -2., 1.],
        intercept: 1.,
    };
    let multi = MultiLinearModel {
        coef: array![[2., -2., 1.], [0., 0., -1.]],
        intercept: array![1., 0.],
    };
    let mut x = array![[10., 10., 3.], [1e308, 1e308, 3.], [2., 0., 0.]];
    let csr = Features::from(&x).to_csr()?;
    let strided = x.t().as_standard_layout().to_owned().reversed_axes();
    for i in 0..2 {
        assert_eq!(model.predict_one(strided.row(i))?, 4.);
    }
    for data in [Features::from(&x), (&csr).into(), (&strided).into()] {
        assert_eq!(model.predict(data)?, array![4., 4., 5.]);
        assert_eq!(multi.predict(data)?, array![[4., -3.], [4., -3.], [5., 0.]]);
    }
    x[[1, 1]] = 0.;
    let csr = Features::from(&x).to_csr()?;
    let overflow = "prediction overflow; rescale features";
    assert_eq!(model.predict_one(x.row(1)), Err(overflow));
    for data in [Features::from(&x), (&csr).into()] {
        assert_eq!(model.predict(data), Err(overflow));
        assert_eq!(multi.predict(data), Err(overflow));
    }
    x[[1, 1]] = f64::NAN;
    assert_eq!(model.predict_one(x.row(1)), Err("X must be finite"));
    let invalid = model.predict(&x).unwrap_err();
    assert!(invalid.contains("NaN"));
    assert_eq!(multi.predict(&x), Err(invalid));
    // The intercept itself can bring an overflowing product back into range.
    let single = LinearModel {
        coef: array![2.],
        intercept: -f64::MAX,
    };
    assert_eq!(single.predict_one(&[f64::MAX])?, f64::MAX);
    // Keep the final rounding, including ties in the subnormal range.
    for (v, bits) in [(1, 0), (3, 2), (5, 2)] {
        let tiny = LinearModel {
            coef: array![2., -2., 0.5],
            intercept: 0.,
        };
        assert_eq!(
            tiny.predict_one(&[1e308, 1e308, f64::from_bits(v)])?
                .to_bits(),
            bits
        );
    }
    Ok(())
}

#[test]
fn dependent_columns_keep_the_minimum_norm_stationary_solution() -> Result<()> {
    // Third feature = first + second. A small training error is not enough:
    // check stationarity and the component along the exact null direction.
    let x = array![[1., 3., 4.], [2., 1., 3.], [-2., 2., 0.], [2., -2., 0.]];
    let y = array![[0., 1.], [2., 3.], [4., 5.], [6., 0.]];
    for alpha in [0., 1e-12, 1., 100.] {
        let model = if alpha == 0. {
            LinearRegression.fit_multiple(&x, &y)?
        } else {
            Ridge::new(alpha).fit_multiple(&x, &y)?
        };
        let residual = model.predict(&x)? - &y;
        let gradient = residual.t().dot(&x) + alpha * &model.coef;
        assert!(gradient.iter().all(|v| v.abs() < 1e-11), "{gradient}");
        assert!(residual.sum_axis(Axis(0)).iter().all(|v| v.abs() < 1e-11));
        let null = model.coef.dot(&array![1., 1., -1.]);
        assert!(null.iter().all(|v| v.abs() < 1e-11));
    }
    // A small, nonzero singular direction can still carry a real signal.
    let x = array![[1., 0.], [0., 1e-16]];
    let y = array![[0.], [1.]];
    let fit = Ridge::new(1e-32).solve(&x, y.view(), None, false)?;
    assert!((fit.predict(&x)?[[1, 0]] - 0.5).abs() < 1e-12);
    Ok(())
}

#[test]
fn weighted_lsqr_and_svd_agree_on_singular_multiple_responses() -> Result<()> {
    let mut x = Matrix::from_shape_fn((94, 11), |(i, j)| {
        if (i * 2 + j * 7) % 5 < 3 {
            0.
        } else {
            ((i + 1) as f64 * (j + 1) as f64 * 0.079).cos()
        }
    });
    for mut row in x.rows_mut() {
        row[3] = row[0] * 2.;
        row[8] = 1.;
    }
    let y = Matrix::from_shape_fn((94, 3), |(i, j)| {
        1.5 * x[[i, j + 4]] - x[[i, 0]] + 2. + 0.3 * ((i + 7 * j) as f64).sin()
    });
    let w = Vector::from_shape_fn(y.nrows(), |i| (i % 4) as f64);
    let sparse = Features::from(&x).to_csr()?;
    let ids: Vec<_> = (0..y.nrows())
        .flat_map(|i| std::iter::repeat_n(i, w[i] as usize))
        .collect();
    for intercept in [false, true] {
        let dense = LinearRegression.solve(&x, y.view(), Some(&w), intercept, 1e-12)?;
        let matrix_free = LinearRegression.solve(&sparse, y.view(), Some(&w), intercept, 1e-12)?;
        let repeated = LinearRegression.solve(
            &x.select(Axis(0), &ids),
            y.select(Axis(0), &ids).view(),
            None,
            intercept,
            1e-12,
        )?;
        for other in [dense, repeated] {
            assert!((&other.coef - &matrix_free.coef).mapv(f64::abs).sum() < 1e-8);
            assert!(
                (&other.intercept - &matrix_free.intercept)
                    .mapv(f64::abs)
                    .sum()
                    < 1e-8
            );
        }
        let mut r = matrix_free.predict(&sparse)? - &y;
        for (mut row, &a) in r.rows_mut().into_iter().zip(&w) {
            row *= a;
        }
        assert!(x.t().dot(&r).mapv(f64::abs).sum() < 1e-7);
        if intercept {
            assert!(r.sum_axis(Axis(0)).mapv(f64::abs).sum() < 1e-7);
        }
    }
    Ok(())
}

#[test]
fn nonnegative_fit_drops_an_initially_useful_column_and_reuses_the_weighted_center() -> Result<()> {
    // The largest initial correlation belongs to the first column. The
    // unconstrained solution on both columns is (-1, 4); after dropping
    // the first column, the second coefficient must be solved again.
    let x = array![[3., 1.], [1., 0.], [1e180, -1e180]];
    let y = array![[1., -1., 1e180], [-1., -1., -1e180]];
    let weights = array![1., 1., 0.];
    let model = LinearRegression.solve_positive(&x, y.t(), Some(&weights), false)?;
    assert!(
        (&model.coef - array![[0., 1.], [0., 0.]])
            .mapv(f64::abs)
            .sum()
            < 1e-12
    );
    let constant = LinearRegression.solve_positive(&x, y.t(), Some(&array![0., 1., 0.]), true)?;
    assert_eq!(constant.coef, Matrix::zeros((2, 2)));
    assert_eq!(constant.intercept, array![-1., -1.]);
    Ok(())
}

#[test]
fn nonnegative_fit_handles_extreme_units_before_and_after_solving() -> Result<()> {
    let x = array![[1e-220, 0.], [0., 1.], [0., 0.]];
    let y = array![[1e-90, 1e-180], [1e150, 0.], [0., 1e200]];
    let model = LinearRegression.solve_positive(&x, y.view(), None, false)?;
    assert!((model.coef[[0, 0]] / 1e130 - 1.).abs() < 1e-14);
    assert_eq!(model.coef[[0, 1]], 1e150);
    assert!((model.coef[[1, 0]] / 1e40 - 1.).abs() < 1e-14);
    assert_eq!(model.coef[[1, 1]], 0.);
    Ok(())
}

#[test]
fn sparse_wide_fit_does_not_expand_or_form_the_gram_matrix() -> Result<()> {
    // A dense copy would take 16 GB; only two features occur.
    let (n, p) = (20_000, 100_000);
    let x = CsrMatrix::new(
        (n, p),
        (0..=n).collect(),
        (0..n).map(|i| if i % 2 == 0 { 0 } else { p - 1 }).collect(),
        (0..n).map(|i| if i % 4 < 2 { 1. } else { -1. }).collect(),
    )?;
    let y = Vector::from_shape_fn(n, |i| [7., 3., 1., 5.][i % 4]);
    let fit = LinearRegression.fit(&x, &y)?;
    assert!((fit.intercept - 4.).abs() < 1e-10);
    assert!((fit.coef[0] - 3.).abs() < 1e-10 && (fit.coef[p - 1] + 1.).abs() < 1e-10);
    assert_eq!(fit.coef.iter().filter(|&&v| v != 0.).count(), 2);
    Ok(())
}

#[test]
fn zero_weights_constant_targets_and_strided_responses() -> Result<()> {
    let x = array![[0., 0.], [1., 0.], [2., 0.], [1e180, -1e180]];
    let y = array![[1., 3., 5., -1e160], [9., 9., 9., -1e160]];
    let w = array![1., 2., 1., 0.];
    let sparse = Features::from(&x).to_csr()?;
    for features in [Features::from(&x), Features::from(&sparse)] {
        let model = LinearRegression.solve(features, y.t(), Some(&w), true, 1e-10)?;
        assert!(
            (&model.coef - array![[2., 0.], [0., 0.]])
                .mapv(f64::abs)
                .sum()
                < 1e-12
        );
        assert!((&model.intercept - array![1., 9.]).mapv(f64::abs).sum() < 1e-12);
        assert!(
            LinearRegression
                .solve(features, y.t(), Some(&(-&w)), true, 1e-10)
                .is_err()
        );
        assert!(
            LinearRegression
                .solve(features, y.t(), None, true, f64::NAN)
                .is_err()
        );
    }
    Ok(())
}
