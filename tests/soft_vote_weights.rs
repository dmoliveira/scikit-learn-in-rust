use sklearn_rust::{Axis, Matrix, Result, Vector, array, ensemble::SoftVotingWeights};

fn near(a: &Vector, b: &Vector, tol: f64) {
    assert_eq!(a.len(), b.len());
    for (&x, &y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tol, "{x} != {y}");
    }
}

#[test]
fn analytic_weights_and_the_inactive_boundary() -> Result<()> {
    let p = array![[0.25, 0.75], [0.75, 0.25]];
    let y = array![0, 1];
    let fit = SoftVotingWeights::fit(&p, &y, 0.375)?;
    near(fit.weights(), &array![0.75, 0.25], 1e-14);
    near(&fit.predict_proba(&p)?, &array![0.375, 0.625], 1e-14);
    assert!((fit.objective() - 0.1875).abs() < 1e-14);
    for (penalty, loss) in [(0.125, 0.125), (0.01, 0.0675)] {
        let fit = SoftVotingWeights::fit(&p, &y, penalty)?;
        assert_eq!(fit.weights(), &array![1., 0.]);
        assert!((fit.objective() - loss).abs() < 1e-14);
        assert_eq!(fit.predict_proba(&p)?, array![0.25, 0.75]);
    }
    let penalty = 0.125 + 1e-6;
    let kept = SoftVotingWeights::fit(&p, &y, penalty)?;
    let expected = (0.75 + 2. * penalty) / (0.5 + 4. * penalty);
    near(kept.weights(), &array![expected, 1. - expected], 1e-14);
    assert!(kept.weights()[1] > 0.);
    Ok(())
}

#[test]
fn duplicate_members_share_weights_even_with_a_dominated_member() -> Result<()> {
    let y = array![0, 1];
    let identical = Matrix::from_shape_fn((2, 8), |(i, _)| [0.1, 0.9][i]);
    for penalty in [f64::from_bits(1), 1e-8, 0.125, f64::MAX] {
        let equal = SoftVotingWeights::fit(&identical, &y, penalty)?;
        assert_eq!(equal.weights(), &Vector::from_elem(8, 0.125));
        assert_eq!(equal.kkt_residual(), 0.);
    }
    let p = array![[0.25, 0.25, 0.75], [0.75, 0.75, 0.25]];
    let fit = SoftVotingWeights::fit(&p, &y, 0.01)?;
    near(fit.weights(), &array![0.5, 0.5, 0.], 1e-13);
    assert_eq!(fit.weights()[2], 0.);
    let one = SoftVotingWeights::fit(&p.select(Axis(1), &[0]), &y, 0.01)?;
    assert_eq!(one.weights(), &array![1.]);
    let strong = SoftVotingWeights::fit(&p, &y, f64::MAX)?;
    assert_eq!(strong.weights(), &Vector::from_elem(3, 1. / 3.));
    assert!(strong.objective() < 1.);
    Ok(())
}

#[test]
fn duplicating_a_forecast_changes_the_blend_but_duplicating_every_row_does_not() -> Result<()> {
    let p = array![[0.1, 0.5], [0.5, 0.1], [0.9, 0.5], [0.5, 0.9]];
    let y = array![0, 0, 1, 1];
    let query = array![[0.8, 0.1]];
    let repeated = &[0, 1, 2, 3, 0, 1, 2, 3];
    for (columns, weights, brier, probability) in [
        (&[0, 1][..], array![0.5, 0.5], 0.09, 0.45),
        (&[0, 1, 0][..], array![0.3, 0.4, 0.3], 0.0916, 0.52),
        (&[0, 1, 1][..], array![0.4, 0.3, 0.3], 0.0916, 0.38),
    ] {
        let p = p.select(Axis(1), columns);
        let query = query.select(Axis(1), columns);
        let fit = SoftVotingWeights::fit(&p, &y, 0.16)?;
        near(fit.weights(), &weights, 1e-14);
        near(&fit.predict_proba(&query)?, &array![probability], 1e-14);
        let loss = (fit.predict_proba(&p)? - y.mapv(|label| label as f64))
            .mapv(|error| error * error)
            .sum()
            / y.len() as f64;
        assert!((loss - brier).abs() < 1e-14);

        let replay = SoftVotingWeights::fit(
            &p.select(Axis(0), repeated),
            &y.select(Axis(0), repeated),
            0.16,
        )?;
        near(replay.weights(), &weights, 1e-14);
        near(&replay.predict_proba(&query)?, &array![probability], 1e-14);
        assert!((fit.objective() - replay.objective()).abs() < 1e-14);
    }
    let fit = SoftVotingWeights::fit(&p.select(Axis(1), &[0, 1, 0]), &y, 0.08)?;
    near(
        &fit.predict_proba(&query.select(Axis(1), &[0, 1, 0]))?,
        &array![0.5],
        1e-14,
    );
    Ok(())
}

#[test]
fn permutations_and_exact_replication_preserve_the_training_objective() -> Result<()> {
    let p = array![
        [0.15, 0.2, 0.4, 0.33],
        [0.66, 0.6, 0.51, 0.8],
        [0.21, 0.55, 0.44, 0.25],
        [0.88, 0.1, 0.41, 0.72],
        [0.25, 0.3, 0.66, 0.55],
    ];
    let y = array![0, 1, 1, 1, 0];
    let ids: Vec<_> = (0..100).flat_map(|_| [4, 2, 0, 1, 3]).collect();
    let order = &[3, 2, 0, 1];
    for penalty in [1e-8, 0.05, 3.] {
        let fit = SoftVotingWeights::fit(&p, &y, penalty)?;
        let permuted = p.select(Axis(1), order);
        let replay = SoftVotingWeights::fit(
            &permuted.select(Axis(0), &ids),
            &y.select(Axis(0), &ids),
            penalty,
        )?;
        near(
            replay.weights(),
            &fit.weights().select(Axis(0), order),
            1e-12,
        );
        near(
            &replay.predict_proba(&permuted)?,
            &fit.predict_proba(&p)?,
            1e-13,
        );
        assert!((replay.objective() - fit.objective()).abs() < 1e-13);
        // Independently check the unscaled KKT inequalities.
        let g = p.t().dot(&(p.dot(fit.weights()) - y.mapv(|v| v as f64))) / p.nrows() as f64
            + penalty * (fit.weights() - 0.25);
        let min = g.iter().copied().fold(f64::INFINITY, f64::min);
        for (&gi, &wi) in g.iter().zip(fit.weights()) {
            assert!(wi >= 0.);
            if wi > 0. {
                assert!(gi - min <= 1e-12 * penalty.max(1.));
            }
        }
        assert!((fit.weights().sum() - 1.).abs() < 1e-15);
        assert!(fit.kkt_residual() <= SoftVotingWeights::KKT_TOLERANCE);
    }
    Ok(())
}

#[test]
fn rejects_invalid_training_data_and_query_columns() -> Result<()> {
    let p = array![[0.25, 0.75], [0.75, 0.25]];
    let y = array![0, 1];
    for bad in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(SoftVotingWeights::fit(&p, &y, bad).is_err());
    }
    for bad in [array![1], array![0, 2], array![0, 0], array![1, 1]] {
        assert!(SoftVotingWeights::fit(&p, &bad, 1.).is_err());
    }
    let fit = SoftVotingWeights::fit(&p, &y, 1.)?;
    assert!(fit.predict_proba(&Matrix::zeros((0, 2)))?.is_empty());
    for bad in [
        Matrix::zeros((2, 0)),
        Matrix::zeros((2, 1)),
        array![[0., f64::NAN], [0., 1.]],
        array![[0., f64::INFINITY], [0., 1.]],
        array![[-1., 0.], [0., 0.]],
        array![[0., 1.000000000001], [0., 1.]],
    ] {
        assert!(fit.predict_proba(&bad).is_err());
        if bad.ncols() != 1 {
            assert!(SoftVotingWeights::fit(&bad, &y, 1.).is_err());
        }
    }
    Ok(())
}
