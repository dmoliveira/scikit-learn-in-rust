use sklearn_rust::{
    Result, Vector, array,
    csr::CsrMatrix,
    linear_model::{IndicatorCodes, LinearModel, Ridge},
};

fn explicit(codes: &[u16], starts: &[usize]) -> Result<CsrMatrix> {
    let fields = starts.len() - 1;
    let n = codes.len() / fields;
    let indices = codes
        .iter()
        .enumerate()
        .map(|(i, &code)| starts[i % fields] + usize::from(code))
        .collect();
    CsrMatrix::new(
        (n, starts[fields]),
        (0..=n).map(|i| i * fields).collect(),
        indices,
        vec![1.; codes.len()],
    )
}

#[test]
fn compact_indicator_ridge_matches_csr_for_small_designs_and_unknown_levels() -> Result<()> {
    let starts = [0, 2, 6, 7];
    let rows = [0_u16, 1, 0, 1, 2, 0, 0, 0, 0, 1, 1, 0, 0, 2, 0];
    let next = [1_u16, 3, 0, 0, 0, 0, 1, 2, 0];
    let y = array![3., 0., 4., 1., 5.];
    let design = IndicatorCodes::new(&rows, &starts)?;
    let query = IndicatorCodes::new(&next, &starts)?;
    let csr = explicit(&rows, &starts)?;
    let queries = explicit(&next, &starts)?;
    assert_eq!(design.shape(), (5, 7));
    for alpha in [0., 1e-12, 0.25, 10.] {
        let ridge = Ridge::new(alpha);
        let compact = ridge.fit_indicator_codes(&design, &y)?;
        let reference = ridge.fit(&csr, &y)?;
        assert!(
            (&compact.coef - &reference.coef)
                .iter()
                .all(|v| v.abs() < 5e-10)
        );
        assert!((compact.intercept - reference.intercept).abs() < 5e-10);
        assert_eq!(compact.coef[5], 0.);
        assert_eq!(compact.coef[6], 0.);
        let predictions = compact.predict_indicator_codes(&query)?;
        assert!(
            (predictions - reference.predict(&queries)?)
                .iter()
                .all(|v| v.abs() < 5e-10)
        );
    }
    Ok(())
}

#[test]
fn tall_balanced_codes_fit_the_expected_shrunk_contrasts() -> Result<()> {
    const ROWS: usize = 49 * 1024;
    const FIELDS: usize = 8;
    const LEVELS: usize = 7;
    let mut codes = Vec::with_capacity(ROWS * FIELDS);
    let mut y = Vector::zeros(ROWS);
    for (i, value) in y.iter_mut().enumerate() {
        let (a, b) = (i % LEVELS, (i / LEVELS) % LEVELS);
        *value = 9.;
        for field in 0..FIELDS {
            let code = if field == LEVELS {
                b
            } else {
                (a + field * b) % LEVELS
            };
            codes.push(code as u16);
            *value += (field + 1) as f64 * (code as f64 - 3.) / 16.;
        }
    }
    let starts: Vec<_> = (0..=FIELDS).map(|i| i * LEVELS).collect();
    let design = IndicatorCodes::new(&codes, &starts)?;
    let ridge = Ridge::new((ROWS / LEVELS) as f64);
    let fit = ridge.fit_indicator_codes(&design, &y)?;
    assert!((fit.intercept - 9.).abs() < 1e-10);
    for (j, &coef) in fit.coef.iter().enumerate() {
        let expected = (j / LEVELS + 1) as f64 * ((j % LEVELS) as f64 - 3.) / 32.;
        assert!((coef - expected).abs() < 1e-10);
    }
    let predictions = fit.predict_indicator_codes(&design)?;
    let reference = ridge.fit(&explicit(&codes, &starts)?, &y)?;
    assert_eq!(fit.coef, reference.coef);
    assert_eq!(fit.intercept, reference.intercept);
    for (&got, &target) in predictions.iter().zip(&y) {
        assert!((got - (9. + 0.5 * (target - 9.))).abs() < 1e-10);
    }
    Ok(())
}

#[test]
fn indicator_codes_check_shapes_penalties_and_prediction_bounds_separately() -> Result<()> {
    for starts in [&[][..], &[0], &[1, 3], &[0, 2, 2], &[0, 3, 2]] {
        assert!(IndicatorCodes::new(&[], starts).is_err());
    }
    assert!(IndicatorCodes::new(&[0, 0, 0], &[0, 2, 4]).is_err());
    assert!(IndicatorCodes::new(&[2, 0], &[0, 2, 4]).is_err());
    let view = IndicatorCodes::new(&[0], &[0, usize::MAX])?;
    assert!(
        Ridge::new(1.)
            .fit_indicator_codes(&view, &array![0.])
            .is_err()
    );

    let rows = [u16::MAX, 0];
    let starts = [0, usize::from(u16::MAX) + 1];
    let view = IndicatorCodes::new(&rows, &starts)?;
    let y = array![3., 0.];
    let ridge = Ridge::new(1.);
    let sparse = explicit(&rows, &starts)?;
    let fit = ridge.fit_indicator_codes(&view, &y)?;
    let expected = ridge.fit(&sparse, &y)?;
    assert_eq!(fit.coef, expected.coef);
    assert_eq!(
        fit.predict_indicator_codes(&view)?,
        expected.predict(&sparse)?
    );
    let empty = IndicatorCodes::new(&[], &starts)?;
    assert!(
        ridge
            .fit_indicator_codes(&empty, &Vector::zeros(0))
            .is_err()
    );
    assert!(fit.predict_indicator_codes(&empty)?.is_empty());
    assert!(
        fit.predict_indicator_codes(&IndicatorCodes::new(&[0], &[0, 1])?)
            .is_err()
    );
    assert!(
        ridge
            .fit_indicator_codes(&view, &array![0., f64::NAN])
            .is_err()
    );
    assert!(ridge.fit_indicator_codes(&view, &array![0.]).is_err());
    for alpha in [-1., f64::INFINITY, f64::NAN] {
        assert!(Ridge::new(alpha).fit_indicator_codes(&view, &y).is_err());
    }
    Ok(())
}

#[test]
fn indicator_prediction_recovers_large_cancellation_and_reports_true_overflow() -> Result<()> {
    let rows = [0, 0, 0];
    let starts = [0, 1, 2, 3];
    let view = IndicatorCodes::new(&rows, &starts)?;
    let fit = LinearModel {
        coef: array![f64::MAX, f64::MAX, -f64::MAX / 2.],
        intercept: -f64::MAX,
    };
    let expected = array![f64::MAX / 2.];
    assert_eq!(fit.predict_indicator_codes(&view)?, expected);
    assert_eq!(fit.predict(&explicit(&rows, &starts)?)?, expected);
    let out_of_range = LinearModel {
        intercept: 0.,
        ..fit
    };
    assert!(out_of_range.predict_indicator_codes(&view).is_err());
    Ok(())
}
