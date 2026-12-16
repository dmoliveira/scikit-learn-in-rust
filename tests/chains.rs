use sklearn_rust::{
    Matrix, Result, Vector, array,
    linear_model::{Ridge, RidgeClassifier},
    multiclass::BinaryModel,
    multioutput::{ChainMethod, ChainOrder, ClassifierChain, RegressorChain, RegressorModel},
    neighbors::KNeighborsClassifier,
};

#[test]
fn regression_trains_on_truth_then_appends_predictions_in_chain_order() -> Result<()> {
    let x = array![[-1.], [1.]];
    let y = array![[-2., -1.], [2., 1.]];
    let mut reg = RegressorChain::new(Ridge::new(2.));
    reg.order = ChainOrder::Explicit(vec![1, 0]);
    let fit = reg.fit(&x, &y)?;
    // y1 = x gives beta = 1/2. Training against [x, y1] for y0 = 2x
    // gives the system [[4,2],[2,4]] beta = [4,4].
    let second = &fit.estimators()[1];
    assert_eq!(second.coef.len(), 2);
    assert!(second.coef.iter().all(|v| (v - 2. / 3.).abs() < 1e-14));
    let p = fit.predict(&array![[3.]])?;
    assert!((p[[0, 1]] - 1.5).abs() < 1e-14);
    assert!((p[[0, 0]] - 3.).abs() < 1e-14);
    assert!((fit.score(&x, &y)? - 0.75).abs() < 1e-14);
    assert!(fit.predict(&array![[0., 1.]]).is_err());
    Ok(())
}

#[test]
fn contiguous_held_out_regression_has_opposite_slope() -> Result<()> {
    let mut reg = RegressorChain::new(Ridge::new(4.));
    reg.cv = Some(2);
    let x = Matrix::zeros((4, 1));
    let y = array![[0., 0.], [0., 0.], [2., 2.], [2., 2.]];
    let fit = reg.fit(&x, &y)?;
    // Fold means give [2,2,0,0], not the full-data mean of 1. The
    // second model sees centered cross-product -4 and scatter 4.
    let second = &fit.estimators()[1];
    assert!((second.coef[1] + 0.5).abs() < 1e-14);
    assert!((second.intercept - 1.5).abs() < 1e-14);
    assert_eq!(fit.predict(&array![[1.]])?, array![[1., 1.]]);
    Ok(())
}

#[test]
fn explicit_orders_expose_only_previous_columns_and_restore_output_positions() -> Result<()> {
    // Encode each prediction with its original target, training-row mask
    // and query index. The full-data models must use different features
    // at inference from the held-out ones supplied during fitting.
    struct Probe {
        order: [usize; 4],
        step: usize,
        mask: usize,
    }
    fn tag(target: usize, mask: usize, row: usize) -> f64 {
        (10_000 * target + 10 * mask + row) as f64
    }
    fn check_prefix(x: &Matrix, prior: &[usize], refitted: bool) {
        assert_eq!(x.ncols(), prior.len() + 1);
        for row in x.rows() {
            let i = row[0] as usize;
            // Three contiguous holdouts of sizes 3, 2, 2.
            let mask = if refitted {
                127
            } else {
                [120, 120, 120, 103, 103, 31, 31][i]
            };
            for (s, &target) in prior.iter().enumerate() {
                assert_eq!(row[s + 1], tag(target, mask, i));
            }
        }
    }
    impl RegressorModel for Probe {
        fn predict(&self, x: &Matrix) -> Result<Vector> {
            check_prefix(x, &self.order[..self.step], self.mask == 127);
            Ok(x.column(0)
                .mapv(|i| tag(self.order[self.step], self.mask, i as usize)))
        }
    }
    let x = Matrix::from_shape_fn((7, 1), |(i, _)| i as f64);
    let y = Matrix::from_shape_fn((7, 4), |(i, j)| (10 * j + i) as f64);
    let query = array![[6.], [0.], [3.], [0.]];
    let mut accepted = 0;
    for code in 0..256 {
        let order: [usize; 4] = std::array::from_fn(|s| (code >> (2 * s)) & 3);
        let mut chain = RegressorChain::new(move |z: &Matrix, y: &Vector| {
            let step = z.ncols() - 1;
            check_prefix(z, &order[..step], false);
            let mut mask = 0;
            for (row, &label) in z.rows().into_iter().zip(y) {
                let i = row[0] as usize;
                mask |= 1 << i;
                assert_eq!(label, (10 * order[step] + i) as f64);
            }
            Ok(Probe { order, step, mask })
        });
        chain.order = ChainOrder::Explicit(order.to_vec());
        chain.cv = Some(3);
        let result = chain.fit(&x, &y);
        let mut sorted = order;
        sorted.sort_unstable();
        if sorted != [0, 1, 2, 3] {
            assert!(result.is_err());
            continue;
        }
        let fit = result?;
        assert_eq!(fit.order(), order);
        assert_eq!(
            fit.predict(&query)?,
            Matrix::from_shape_fn((4, 4), |(i, j)| tag(j, 127, query[[i, 0]] as usize))
        );
        accepted += 1;
    }
    assert_eq!(accepted, 24);
    Ok(())
}

#[test]
fn requested_response_is_distinct_from_the_feature_sent_down_the_chain() -> Result<()> {
    let mut clf = ClassifierChain::new(KNeighborsClassifier::new().with_n_neighbors(3));
    clf.order = ChainOrder::Explicit(vec![1, 0]);
    let x = array![[0.], [0.1], [0.2], [0.65]];
    let y = array![[1, 1], [0, 1], [0, 0], [1, 1]];
    let q = array![[0.]];
    // First prediction: 1, with p=2/3. With 1 appended, the second
    // classifier sees neighbors 0,1,3. With 2/3 it sees 0,1,2.
    let hard = clf.fit(&x, &y)?;
    assert_eq!(hard.predict(&q)?, array![[1, 1]]);
    assert_eq!(hard.predict_proba(&q)?, array![[2. / 3., 2. / 3.]]);
    assert!(hard.decision_function(&q).is_err());
    clf.chain_method = ChainMethod::PredictProba;
    let soft = clf.fit(&x, &y)?;
    assert_eq!(soft.predict(&q)?, array![[0, 1]]);
    assert_eq!(soft.predict_proba(&q)?, array![[1. / 3., 2. / 3.]]);
    assert_eq!(soft.score(&q, &array![[1, 1]])?, 0.);
    Ok(())
}

#[test]
fn stratified_held_out_margins_feed_the_next_classifier() -> Result<()> {
    let mut clf = ClassifierChain::new(RidgeClassifier::default());
    clf.cv = Some(2);
    clf.chain_method = ChainMethod::DecisionFunction;
    let x = Matrix::zeros((6, 1));
    let y = array![[0, 1], [1, 1], [1, 0], [0, 1], [0, 0], [1, 0]];
    let fit = clf.fit(&x, &y)?;
    // Fold 0 holds rows 0,1,3 out: their margin is +1/3, the others
    // get -1/3. Signed targets in output 1 give slope 2 / (2/3 + 1).
    let BinaryModel::Fitted(second) = &fit.estimators()[1] else {
        panic!("nonconstant target");
    };
    assert!((second.model.coef[[0, 1]] - 1.2).abs() < 1e-12);
    let scores = fit.decision_function(&array![[0.]])?;
    assert!(scores.iter().all(|v| v.abs() < 1e-12));
    assert!(fit.predict_proba(&x).is_err());
    Ok(())
}

#[test]
fn seeded_permutation_constants_and_invalid_chain_configuration() -> Result<()> {
    let mut clf = ClassifierChain::new(RidgeClassifier::default());
    let x = array![[-1.], [1.]];
    let y = array![[0, 1, 1, 0], [0, 1, 1, 0]];
    clf.order = ChainOrder::Random(0);
    let fit = clf.fit(&x, &y)?;
    assert_eq!(fit.order(), [2, 3, 1, 0]); // RandomState(0).permutation(4)
    assert_eq!(fit.predict(&x)?, y);
    assert_eq!(fit.predict_proba(&x)?, y.mapv(|v| v as f64));
    assert_eq!(
        fit.decision_function(&array![[0.]])?,
        array![[-1., 1., 1., -1.]]
    );
    for order in [vec![0, 1], vec![0, 0, 2, 3], vec![1, 2, 3, 4]] {
        clf.order = ChainOrder::Explicit(order);
        assert!(clf.fit(&x, &y).is_err());
    }
    clf.order = ChainOrder::Natural;
    assert!(clf.fit(&x, &array![[0], [2]]).is_err());
    clf.cv = Some(3);
    assert!(clf.fit(&x, &y).is_err());
    Ok(())
}
