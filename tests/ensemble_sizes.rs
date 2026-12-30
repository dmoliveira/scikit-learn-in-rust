use sklearn_rust::{Result, array, csr::Features, ensemble::*, tree::Tree};

#[test]
fn oversized_estimator_counts_return_errors() -> Result<()> {
    let x = array![[0.], [1.], [2.]];
    let csr = Features::from(&x).to_csr()?;
    let labels = array![0, 1, 2];
    let y = array![0., 1., 2.];
    let w = array![1., 3., 2.];
    for count in [isize::MAX as usize / size_of::<f64>() + 1, usize::MAX] {
        for x in [Features::from(&x), Features::from(&csr)] {
            let outcomes = [
                RandomForestClassifier::new()
                    .with_n_estimators(count)
                    .fit(x, &labels)
                    .map(drop),
                RandomForestRegressor::new()
                    .with_n_estimators(count)
                    .fit_with_sample_weight(x, &y, &w)
                    .map(drop),
                ExtraTreesClassifier::new()
                    .with_n_estimators(count)
                    .fit_with_sample_weight(x, &labels, &w)
                    .map(drop),
                ExtraTreesRegressor::new()
                    .with_n_estimators(count)
                    .fit(x, &y)
                    .map(drop),
                GradientBoostingClassifier::new()
                    .with_n_estimators(count)
                    .with_subsample(0.5)
                    .fit_with_sample_weight(x, &labels, &w)
                    .map(drop),
                GradientBoostingRegressor::new()
                    .with_n_estimators(count)
                    .fit(x, &y)
                    .map(drop),
            ];
            for outcome in outcomes {
                assert_eq!(outcome, Err("n_estimators requires too many trees"));
            }
        }
    }
    Ok(())
}

#[test]
fn tree_storage_limits_can_be_stricter_than_seed_or_loss_storage() {
    let x = array![[0.], [1.], [2.]];
    let labels = array![0, 1, 2];
    let y = array![0., 1., 2.];
    let limit = isize::MAX as usize / size_of::<Tree>();
    assert_eq!(
        RandomForestClassifier::new()
            .with_n_estimators(limit + 1)
            .fit(&x, &labels)
            .map(drop),
        Err("n_estimators requires too many trees")
    );
    assert_eq!(
        GradientBoostingRegressor::new()
            .with_n_estimators(limit + 1)
            .fit(&x, &y)
            .map(drop),
        Err("n_estimators requires too many trees")
    );
    assert_eq!(
        GradientBoostingClassifier::new()
            .with_n_estimators(limit / 3 + 1)
            .fit(&x, &labels)
            .map(drop),
        Err("n_estimators requires too many trees")
    );
}
