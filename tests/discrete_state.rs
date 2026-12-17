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
