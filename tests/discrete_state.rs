#![cfg(feature = "serde")]

mod checkpoint;
use checkpoint::{Test, reject};
use serde_json::{from_slice, from_value, json, to_value, to_vec};
use sklearn_rust::{
    Matrix, array,
    csr::Features,
    naive_bayes::{
        BernoulliNB, CategoricalModel, CategoricalNB, ComplementNB, DiscreteModel, DiscreteOptions,
        MultinomialNB,
    },
};

#[test]
fn rebuild_prediction_tables_without_saving_them() -> Test {
    let x = Matrix::from_shape_fn((4, 4096), |(i, j)| f64::from(j % 7 == i));
    let y = array![99, 5, 5, 99];
    let ids = [99, 5, 42];
    let q = Features::from(&x).to_csr()?;
    let cfg = BernoulliNB {
        binarize: None,
        ..BernoulliNB::new(0.25)
    };
    for mut fit in [
        cfg.fit_with_classes(&q, &y, &ids)?,
        MultinomialNB::default().fit_with_classes(&(&x * 4.125), &y, &ids)?,
        ComplementNB {
            norm: true,
            alpha: 0.5,
        }
        .fit_with_classes(&q, &y, &ids)?,
    ] {
        let bytes = to_vec(&fit)?;
        assert!(bytes.len() < to_vec(fit.feature_count())?.len() + 512);
        let mut loaded: DiscreteModel = from_slice(&bytes)?;
        assert_eq!(loaded.classes(), &[5, 42, 99]);
        assert_eq!(loaded.class_log_prior()[1], f64::NEG_INFINITY);
        assert_eq!(loaded.feature_log_prob(), fit.feature_log_prob());
        assert_eq!(loaded.predict_log_proba(&q)?, fit.predict_log_proba(&q)?);
        assert!(loaded.partial_fit(&x, &array![42, 5, 5, 777]).is_err());
        assert_eq!(to_vec(&loaded)?, bytes);
        let next = array![42, 99, 5, 42];
        loaded.partial_fit(&x, &next)?;
        fit.partial_fit(&q, &next)?;
        assert_eq!(loaded.predict_proba(&x)?, fit.predict_proba(&x)?);
        assert_eq!(to_vec(&fit)?, to_vec(&loaded)?);
    }
    Ok(())
}

#[test]
fn reject_impossible_counts_but_keep_dense_negative_cutoffs() -> Test {
    let x = array![[-1., 0.], [2., -1.]];
    let fit = BernoulliNB {
        binarize: Some(-0.5),
        ..Default::default()
    }
    .fit_with_classes(&x, &array![7, 41], &[41, 12, 7])?;
    let saved = to_value(&fit)?;
    let restored: DiscreteModel = from_value(saved.clone())?;
    assert_eq!(fit.predict(&x)?, restored.predict(&x)?);
    assert!(restored.predict(&Features::from(&x).to_csr()?).is_err());
    reject::<DiscreteModel>(
        &saved,
        &[
            ("/options/alpha", json!(0.)),
            ("/options/alpha", json!(f64::MAX)),
            ("/labels", json!([41, 12, 7])),
            ("/labels", json!([7, 7, 41])),
            ("/class_count", to_value(array![0., 0., 0.])?),
            ("/class_count", to_value(array![1.5, 0., 1.])?),
            ("/feature_count", to_value(Matrix::zeros((2, 2)))?),
            ("/feature_count", to_value(Matrix::zeros((3, 0)))?),
            ("/feature_count/data/0", json!(-1.)),
            ("/feature_count/data/0", json!(0.5)),
            ("/feature_count/data/0", json!(2.)),
            ("/feature_count/data/2", json!(1.)),
        ],
    );
    let mut bad = saved;
    bad["bias"] = to_value(array![1., 2., 3.])?;
    assert!(from_value::<DiscreteModel>(bad).is_err());
    let single = array![[1.], [2.]];
    let fit = ComplementNB::default().fit(&single, &array![7, 41])?;
    reject::<DiscreteModel>(
        &to_value(fit)?,
        &[("/options/kind", json!({"Complement":true}))],
    );
    Ok(())
}

#[test]
fn weighted_bernoulli_keeps_fractional_hits_across_an_unweighted_update() -> Test {
    let x = array![[1.], [0.], [0.]];
    let y = array![7, 7, 41];
    let cfg = DiscreteOptions::from(BernoulliNB::default());
    let mut fit = cfg.fit_with_prior_and_weights(
        &x,
        &y,
        &[41, 7, 99],
        Some(vec![2., 1., 1.]),
        Some(&array![0.25, 0.75, 1.]),
    )?;
    fit.partial_fit(&x, &y)?;
    let saved = to_value(&fit)?;
    let mut restored: DiscreteModel = from_value(saved.clone())?;
    assert_eq!(restored.feature_count()[[0, 0]], 1.25);
    assert_eq!(restored.predict_proba(&x)?, fit.predict_proba(&x)?);
    reject::<DiscreteModel>(
        &saved,
        &[
            ("/weighted", json!(false)),
            ("/class_count/data/0", json!(-1.)),
            ("/class_count/data/0", json!(1.)),
            ("/feature_count/data/2", json!(0.25)),
        ],
    );
    restored.partial_fit_with_sample_weight(&x, &y, &array![0.5, 0.75, 1.])?;
    assert_eq!(restored.class_count(), &array![4.25, 3., 0.]);
    assert_eq!(restored.class_log_prior(), &array![2_f64.ln(), 0., 0.]);
    assert!(
        to_value(BernoulliNB::default().fit(&x, &y)?)?
            .get("weighted")
            .is_none()
    );
    Ok(())
}

#[test]
fn restart_with_required_hits_then_restore_smoothing() -> Test {
    let x = array![[1., 1., 0.], [0., 1., 0.], [0., 0., 0.]];
    let y = array![7, 7, 41];
    let plain = BernoulliNB::new(0.);
    let mut model = BernoulliNB::default().fit(&x, &y)?;
    model.partial_fit_with_config(&x, &y, plain)?;
    let mut loaded: DiscreteModel = from_slice(&to_vec(&model)?)?;
    let q = Features::from(&x).to_csr()?;
    assert_eq!(loaded.predict(&q)?, y);
    assert_eq!(loaded.predict_proba(&q)?, model.predict_proba(&x)?);
    assert!(loaded.predict(&array![[1., 0., 0.]]).is_err());
    loaded.partial_fit_with_config(&q, &y, BernoulliNB::default())?;
    let all = Matrix::from_shape_fn((9, 3), |(i, j)| x[[i % 3, j]]);
    let again = BernoulliNB::default().fit(&all, &array![7, 7, 41, 7, 7, 41, 7, 7, 41])?;
    assert_eq!(loaded.predict_log_proba(&x)?, again.predict_log_proba(&q)?);
    Ok(())
}

#[test]
fn zero_denominators_and_infinite_normalizers_do_not_replace_a_fit() -> Test {
    let x = array![[1., 0.], [0., 1.]];
    let y = array![7, 41];
    let ids = [7, 41, 99];
    let mut counts = MultinomialNB::default().fit_with_classes(&x, &y, &ids)?;
    let mut codes = CategoricalNB::default().fit_with_classes(&x, &y, &ids)?;
    let mut complement = ComplementNB::default().fit(&x, &y)?;
    let saved = [to_vec(&counts)?, to_vec(&codes)?, to_vec(&complement)?];
    let norm = ComplementNB {
        alpha: 0.,
        norm: true,
    };
    assert!(
        counts
            .partial_fit_with_config(&x, &y, MultinomialNB::new(0.))
            .is_err()
    );
    assert!(
        codes
            .partial_fit_with_config(&x, &y, CategoricalNB::new(0.))
            .is_err()
    );
    assert!(complement.partial_fit_with_config(&x, &y, norm).is_err());
    assert_eq!(
        saved,
        [to_vec(&counts)?, to_vec(&codes)?, to_vec(&complement)?]
    );
    reject::<DiscreteModel>(&to_value(&counts)?, &[("/options/alpha", json!(0.))]);
    reject::<CategoricalModel>(&to_value(&codes)?, &[("/config/alpha", json!(0.))]);
    let later = array![[1., 1.]];
    counts.partial_fit_with_config(&later, &array![99], MultinomialNB::new(0.))?;
    codes.partial_fit_with_config(&later, &array![99], CategoricalNB::new(0.))?;
    assert_eq!(
        from_slice::<DiscreteModel>(&to_vec(&counts)?)?.predict(&later)?,
        array![99]
    );
    assert_eq!(
        from_slice::<CategoricalModel>(&to_vec(&codes)?)?.predict(&later)?,
        array![99]
    );
    Ok(())
}

#[test]
fn a_declared_but_unseen_class_can_win_until_the_seventh_token() -> Test {
    let x = array![[0., 1.], [1., 0.], [1., 1.]];
    let y = array![41, 7, 7];
    let ids = [41, 7, 12];
    let prior = Some(vec![1., 3., 0.]);
    let cfg = DiscreteOptions::from(MultinomialNB::default());
    let fit = cfg.fit_with_prior(&x, &y, &ids, prior.clone())?;
    let q = Features::from(&array![[1., 0.], [6., 0.], [7., 0.]]).to_csr()?;
    let saved = to_value(fit)?;
    let mut loaded: DiscreteModel = from_value(saved.clone())?;
    assert_eq!(loaded.classes(), &[7, 12, 41]);
    assert_eq!(loaded.predict(&q)?, array![12, 12, 7]);
    let p = loaded.predict_proba(&q)?;
    assert!((p[[0, 1]] - 5. / 7.).abs() < 1e-14);
    assert_eq!(p.column(2), array![0., 0., 0.]);
    loaded.partial_fit(&x, &y)?;
    assert_eq!(
        loaded.class_log_prior(),
        &array![0., 3_f64.ln(), f64::NEG_INFINITY]
    );
    loaded.partial_fit_with_prior(&x, &y, cfg, None)?;
    assert_eq!(loaded.predict(&q)?, array![7, 7, 7]);

    let cats = CategoricalNB::default().fit_with_prior(&x, &y, &ids, prior)?;
    let snapshot = to_value(&cats)?;
    let mut restarted: CategoricalModel = from_value(snapshot.clone())?;
    restarted.partial_fit(&x, &y)?;
    assert_eq!(restarted.class_log_prior(), cats.class_log_prior());
    for bad in [json!([1., 2.]), json!([0., 0., 0.]), json!([0., -1., 2.])] {
        let edits = [("/class_prior", bad)];
        reject::<DiscreteModel>(&saved, &edits);
        reject::<CategoricalModel>(&snapshot, &edits);
    }
    Ok(())
}

#[test]
fn old_reserved_codes_change_smoothing_even_if_never_seen() -> Test {
    for (initial, expected) in [(4, 5. / 14.), (8, 7. / 22.)] {
        let mut fit = CategoricalNB {
            min_categories: vec![initial],
            ..Default::default()
        }
        .fit(&array![[0.], [2.]], &array![0, 1])?;
        fit.partial_fit_with_config(
            &array![[1.], [0.]],
            &array![1, 1],
            CategoricalNB {
                min_categories: vec![4],
                ..CategoricalNB::new(0.5)
            },
        )?;
        let loaded: CategoricalModel = from_slice(&to_vec(&fit)?)?;
        assert_eq!(loaded.batch_categories(), &[4]);
        assert_eq!(loaded.n_categories(), &[initial]);
        assert!((loaded.predict_proba(&array![[3.]])?[[0, 0]] - expected).abs() < 1e-14);
    }
    Ok(())
}

#[test]
fn weighted_category_totals_allow_regrouping_but_not_a_missing_tiny_class() -> Test {
    let x = Matrix::from_shape_fn((10002, 1), |(i, _)| match i {
        10000 => 2.,
        10001 => 1e9,
        _ => (i % 2) as f64,
    });
    let mut y = sklearn_rust::Labels::from_elem(x.nrows(), 7);
    y[10000] = 41;
    let mut w = sklearn_rust::Vector::from_elem(x.nrows(), 0.1);
    w[10000] = 1e-120;
    w[10001] = 0.;
    let cfg = CategoricalNB::default();
    let fit = cfg.fit_with_sample_weight(&x, &y, &w)?;
    let saved = to_value(&fit)?;
    assert!(to_vec(&fit)?.len() < 1024);
    let mut loaded: CategoricalModel = from_value(saved.clone())?;
    let query = array![[0.], [2.], [1e9]];
    assert_eq!(
        loaded.predict_log_proba(&query)?,
        fit.predict_log_proba(&query)?
    );
    reject::<CategoricalModel>(
        &saved,
        &[
            ("/weighted_rows", json!(0)),
            ("/weighted_rows", json!(null)),
            ("/counts/0/2/data/1", json!(0.)),
            ("/counts/0/0/data/0", json!(499.)),
            ("/counts/0/1000000000/data/1", json!(-1e-180)),
            ("/class_count/data/1", json!(1e-121)),
        ],
    );
    loaded.partial_fit(&array![[1.]], &array![7])?;
    let mut resumed: CategoricalModel = from_slice(&to_vec(&loaded)?)?;
    resumed.partial_fit_with_sample_weight(&array![[2.]], &array![41], &array![0.25])?;
    assert_eq!(resumed.class_count()[1], 0.25);
    assert_eq!(resumed.n_categories(), &[1_000_000_001]);
    assert_eq!(resumed.batch_categories(), &[3]);
    Ok(())
}

#[test]
fn validate_sparse_bins_without_expanding_a_billion_codes() -> Test {
    let x = array![[0., 1.], [1e9, 3.], [0., 1.]];
    let fit = CategoricalNB::default().fit_with_classes(&x, &array![7, 41, 7], &[7, 12, 41])?;
    let saved = to_value(&fit)?;
    assert!(to_vec(&fit)?.len() < 1024);
    let loaded: CategoricalModel = from_value(saved.clone())?;
    assert_eq!(loaded.predict_log_proba(&x)?, fit.predict_log_proba(&x)?);
    reject::<CategoricalModel>(
        &saved,
        &[
            ("/config/alpha", json!(f64::MAX)),
            ("/config/min_categories", json!([0, 1, 2])),
            ("/config/min_categories", json!([1, 5])),
            ("/labels", json!([7, 41, 12])),
            ("/batch_categories", json!([1])),
            ("/batch_categories/1", json!(3)),
            ("/n_categories/0", json!(1_000_000_000)),
            ("/counts/0/0", to_value(array![1., 0., 0.])?),
            ("/counts/0/0", to_value(array![2., 1., 0.])?),
            ("/counts/0/0", to_value(array![2., 0.])?),
            ("/counts/1/1", to_value(array![1.5, 0., 0.])?),
            ("/counts/1/3", to_value(array![0., 0., 0.])?),
        ],
    );
    Ok(())
}
