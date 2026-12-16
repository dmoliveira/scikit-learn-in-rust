use sklearn_rust::{
    Matrix, Result, Vector, array,
    compose::{StandardTargetScaler, TransformedTargetRegressor},
    ensemble::{ExtraTreesRegressor, RandomForestRegressor, VotingRegressor, regressor_trainer},
    multioutput::{MultiOutputRegressor, RegressorModel},
    neighbors::KNeighborsRegressor,
    pipeline::{Pipeline, RegressorStep, Standardize},
    preprocessing::StandardScaler,
    tree::{DecisionTreeRegressor, ExtraTreeRegressor},
};
use std::{cell::Cell, rc::Rc};

#[test]
fn training_units_change_both_nearest_rows_and_survive_nesting() -> Result<()> {
    let x = array![[0., 0.], [2., 200.], [4., 0.], [6., 200.]];
    let y = array![[1., 100.], [2., 101.], [4., 107.], [8., 103.]];
    let q = array![[0., 110.], [6., 90.]];
    let one = KNeighborsRegressor::new().with_n_neighbors(1);
    let raw = MultiOutputRegressor::new(one).fit(&x, &y)?;
    assert_eq!(raw.predict(&q)?, array![[2., 101.], [4., 107.]]);

    // Sharing one feature scaler and fitting one per target give the same
    // two neighbors. Fitting on the queries instead would swap both choices.
    let shared = Pipeline::new(Standardize, MultiOutputRegressor::new(one)).fit(&x, &y)?;
    let expected = array![[1., 100.], [8., 103.]];
    assert_eq!(shared.predict(&q)?, expected);
    let target = TransformedTargetRegressor::new(StandardTargetScaler, one);
    let separate = MultiOutputRegressor::new(Pipeline::new(Standardize, target)).fit(&x, &y)?;
    for (step, mean) in separate.estimators().iter().zip([3.75, 102.75]) {
        assert_eq!(step.transformer.mean(), &array![3., 100.]);
        assert_eq!(step.estimator.transformer.mean, mean);
    }
    let actual = separate.predict(&q)?;
    assert_eq!(actual.dim(), expected.dim());
    assert!((&actual - &expected).iter().all(|d| d.abs() < 1e-12));
    assert!(separate.predict(&Matrix::zeros((2, 1))).is_err());
    Ok(())
}

#[test]
fn a_scaled_tree_can_vote_in_the_original_target_units() -> Result<()> {
    let x = array![[0.], [2.], [4.], [6.]];
    let y = array![1., 2., 4., 8.];
    let tree = DecisionTreeRegressor::new().with_max_depth(Some(1));
    let target = TransformedTargetRegressor::new(StandardTargetScaler, tree);
    let model = VotingRegressor {
        estimators: vec![
            regressor_trainer(Pipeline::new(Standardize, target)),
            regressor_trainer(Pipeline::new(
                Standardize,
                KNeighborsRegressor::new().with_n_neighbors(1),
            )),
        ],
        weights: None,
    }
    .fit(&x, &y)?;
    let q = array![[0.5], [5.5]];
    // The stump splits at 5. Its left leaf averages 1, 2 and 4; 1-NN returns 1.
    let predictions = model.predict(&q)?;
    assert!((predictions[0] - 5. / 3.).abs() < 1e-12);
    assert!((predictions[1] - 8.).abs() < 1e-12);
    assert!(model.predict(&Matrix::zeros((1, 2))).is_err());
    Ok(())
}

#[test]
fn randomized_members_keep_their_configured_seeds_and_order() -> Result<()> {
    let x = array![[0., 0.], [2., 200.], [4., 0.], [6., 200.]];
    let y = array![1., 2., 4., 8.];
    let q = array![[1.5, 110.], [4.5, 90.], [9., 13.]];
    let tree = ExtraTreeRegressor::new().with_random_state(17);
    let forest = RandomForestRegressor::new()
        .with_random_state(23)
        .with_n_estimators(7);
    let extra = ExtraTreesRegressor::new()
        .with_random_state(31)
        .with_n_estimators(9);
    let vote = VotingRegressor {
        estimators: vec![
            regressor_trainer(Pipeline::new(Standardize, tree)),
            regressor_trainer(Pipeline::new(Standardize, forest)),
            regressor_trainer(Pipeline::new(Standardize, extra)),
        ],
        weights: None,
    }
    .fit(&x, &y)?;
    let scale = StandardScaler::fit(&x)?;
    let train = scale.transform(&x)?;
    let held = scale.transform(&q)?;
    let columns = vote.transform(&q)?;
    assert_eq!(columns.column(0), tree.fit(&train, &y)?.predict(&held)?);
    assert_eq!(columns.column(1), forest.fit(&train, &y)?.predict(&held)?);
    assert_eq!(columns.column(2), extra.fit(&train, &y)?.predict(&held)?);
    Ok(())
}

#[test]
fn a_serial_fit_closure_can_return_a_local_model_per_target() -> Result<()> {
    // Neither the closure nor its result is Send or Sync. Predict a change
    // of one target unit per training standard deviation of the feature.
    struct Local {
        center: f64,
        calls: Rc<Cell<usize>>,
    }
    impl RegressorModel for Local {
        fn predict(&self, x: &Matrix) -> Result<Vector> {
            self.calls.set(self.calls.get() + 1);
            Ok(&x.column(0) + self.center)
        }
    }
    let calls = Rc::new(Cell::new(0));
    let train = |x: &Matrix, y: &Vector| {
        assert_eq!(x, &array![[-1.], [1.]]);
        Ok(Local {
            center: y.mean().unwrap(),
            calls: Rc::clone(&calls),
        })
    };
    let step = Pipeline::new(Standardize, RegressorStep::new(train));
    let model = MultiOutputRegressor::new(step)
        .fit(&array![[8.], [12.]], &array![[1., 80.], [3., 120.]])?;
    assert_eq!(
        model.predict(&array![[9.], [16.]])?,
        array![[1.5, 99.5], [5., 103.]]
    );
    assert!(
        model.estimators()[0]
            .predict(&Matrix::zeros((1, 2)))
            .is_err()
    );
    assert_eq!(calls.get(), 2);
    Ok(())
}
