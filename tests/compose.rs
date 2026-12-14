use sklearn_rust::{
    ensemble::*, feature_selection::GenericUnivariateSelect, frozen::FrozenEstimator,
    linear_model::*, naive_bayes::GaussianNB, *,
};

fn regressor() -> Trainer<f64> {
    Box::new(|x, y| {
        let fit = LinearRegression.fit(x, y)?;
        Ok(Box::new(move |query| fit.predict(query)))
    })
}

fn classifier() -> Trainer<usize> {
    Box::new(|x, y| {
        let fit = GaussianNB::fit(x, y)?;
        Ok(Box::new(move |query| fit.predict(query)))
    })
}

#[test]
fn train_stacks_and_freeze() -> Result<()> {
    let x = array![[-4.], [-3.], [-2.], [-1.], [1.], [2.], [3.], [4.]];
    let y = array![0, 0, 0, 0, 1, 1, 1, 1];
    let cls = StackingClassifier {
        folds: 2,
        base: vec![classifier()],
        final_estimator: classifier(),
    };
    let frozen = FrozenEstimator(cls.fit(&x, &y)?);
    assert_eq!(frozen.fit(&x, &(1 - &y)).predict(&x)?, y);
    let reg = StackingRegressor {
        folds: 4,
        base: vec![regressor()],
        final_estimator: regressor(),
    };
    let target = x.column(0).to_owned() * 2.;
    assert!(
        (reg.fit(&x, &target)?.predict(&x)? - target)
            .mapv(f64::abs)
            .sum()
            < 1e-9
    );
    Ok(())
}

fn ridge(alpha: f64) -> Trainer<f64> {
    Box::new(move |x, y| {
        let fit = Ridge::new(alpha).fit(x, y)?;
        Ok(Box::new(move |query| fit.predict(query)))
    })
}

fn close(a: &Matrix, b: &Matrix) -> bool {
    a.shape() == b.shape() && a.iter().zip(b).all(|(u, v)| (u - v).abs() < 1e-12)
}

#[test]
fn voting_matches_weighted_reference() -> Result<()> {
    let x = array![[0., 1.], [1., 0.], [2., 3.], [3., 1.], [4., 5.], [5., 2.]];
    let y = array![1., 2., 6., 5., 11., 8.5];
    let query = array![[1.5, 2.], [6., 0.]];
    let vote = |weights| VotingRegressor {
        estimators: vec![regressor(), ridge(2.)],
        weights,
    };
    // sklearn 1.10.0: VotingRegressor([LinearRegression(), Ridge(alpha=2.0)], weights=[1, 3])
    let fit = vote(Some(vec![1., 3.])).fit(&x, &y)?;
    let columns = array![
        [4.342127303182579, 4.433333333333334],
        [7.69891122278057, 7.536111111111109]
    ];
    assert!(close(&fit.transform(&query)?, &columns));
    let predicted = fit.predict(&query)?.insert_axis(Axis(1));
    assert!(close(
        &predicted,
        &array![[4.410531825795645], [7.576811139028474]]
    ));
    let uniform = vote(None)
        .fit(&x, &y)?
        .predict(&query)?
        .insert_axis(Axis(1));
    assert!(close(
        &uniform,
        &array![[4.387730318257956], [7.617511166945839]]
    ));
    // A weight of zero ignores that estimator; negative weights extrapolate.
    let only_ridge = vote(Some(vec![0., 5.])).fit(&x, &y)?.predict(&query)?;
    assert!(close(
        &only_ridge.insert_axis(Axis(1)),
        &columns.slice(ndarray::s![.., 1..]).to_owned()
    ));
    let contrast = vote(Some(vec![2., -1.])).fit(&x, &y)?.predict(&query)?;
    let expected = columns.column(0).mapv(|v| 2. * v) - columns.column(1);
    assert!(close(
        &contrast.insert_axis(Axis(1)),
        &expected.insert_axis(Axis(1))
    ));
    Ok(())
}

#[test]
fn voting_rejects_invalid_settings() -> Result<()> {
    let x = array![[0.], [1.], [2.]];
    let y = array![1., 3., 5.];
    let fit = |estimators, weights| {
        VotingRegressor {
            estimators,
            weights,
        }
        .fit(&x, &y)
        .map(|_| ())
    };
    assert_eq!(fit(vec![], None), Err("empty ensemble"));
    assert_eq!(
        fit(vec![regressor()], Some(vec![1., 2.])),
        Err("expected one weight per estimator")
    );
    assert_eq!(
        fit(vec![regressor(), regressor()], Some(vec![1., -1.])),
        Err("weights must have a finite nonzero sum")
    );
    assert_eq!(
        fit(vec![regressor()], Some(vec![f64::NAN])),
        Err("weights must be finite")
    );
    assert_eq!(
        fit(
            vec![regressor(), regressor()],
            Some(vec![f64::MAX, f64::MAX])
        ),
        Err("weights must have a finite nonzero sum")
    );
    let short: Trainer<f64> = Box::new(|_, _| Ok(Box::new(|_| Ok(array![0.]))));
    let model = VotingRegressor {
        estimators: vec![regressor(), short],
        weights: None,
    }
    .fit(&x, &y)?;
    assert_eq!(
        model.predict(&x).map(|_| ()),
        Err("base estimator returned wrong row count")
    );
    assert!(model.predict(&array![[0., 1.]]).is_err());
    assert!(
        VotingRegressor {
            estimators: vec![regressor()],
            weights: None,
        }
        .fit(&x, &array![1., f64::NAN, 5.])
        .is_err()
    );
    Ok(())
}

#[test]
fn multiple_testing_correction() -> Result<()> {
    let x = Matrix::ones((4, 3));
    let score = |_: &Matrix, _: &()| Ok((array![4., 1., 3.], array![0.001, 0.8, 0.025]));
    assert_eq!(
        GenericUnivariateSelect::Fdr(0.05)
            .fit(&x, &(), score)?
            .indices,
        [0, 2]
    );
    assert_eq!(
        GenericUnivariateSelect::Fwe(0.05)
            .fit(&x, &(), score)?
            .indices,
        [0]
    );
    Ok(())
}
