use sklearn_rust::{csr::Features, naive_bayes::*, *};

#[test]
fn fractional_presence_is_not_an_integer_cache_key() -> Result<()> {
    // Each class has unit mass, but the first word occurs in 1/4 vs 3/4
    // of that mass. Smoothing gives 3/8 vs 5/8. Extra words are always absent.
    let y = array![7, 7, 41, 41];
    let w = array![0.25, 0.75, 0.75, 0.25];
    let cfg = BernoulliNB {
        binarize: Some(1.),
        ..BernoulliNB::new(0.5)
    };
    for width in [1, 511, 512, 16384] {
        let mut x = Matrix::zeros((4, width));
        x.column_mut(0).assign(&array![2., 1., 2., 0.]);
        let csr = Features::from(&x).to_csr()?;
        let fit = cfg.fit_with_sample_weight(&csr, &y, &w)?;
        assert_eq!(fit.class_count(), &array![1., 1.]);
        assert_eq!(fit.feature_count().column(0), array![0.25, 0.75]);
        assert!((fit.feature_log_prob()[[0, 0]].exp() - 0.375).abs() < 1e-14);
        let p = fit.predict_proba(&x)?;
        assert!((p[[0, 0]] - 0.375).abs() < 1e-11);
        assert!((p[[1, 0]] - 0.625).abs() < 1e-11);
        assert_eq!(fit.predict(&csr)?, array![41, 7, 41, 7]);
    }
    Ok(())
}

#[test]
fn a_zero_mass_class_can_arrive_later() -> Result<()> {
    let x = array![[2., 0.], [0., 1.], [0., 0.], [3., 2.]];
    let y = array![7, 41, 7, 99];
    let w = array![0.25, 2., 0.5, 0.];
    let q = Features::from(&x).to_csr()?;
    for mut fit in [
        MultinomialNB::default().fit_with_sample_weight(&q, &y, &w)?,
        ComplementNB::default().fit_with_sample_weight(&x, &y, &w)?,
    ] {
        assert_eq!(fit.classes(), &[7, 41, 99]);
        assert_eq!(fit.class_count(), &array![0.75, 2., 0.]);
        assert_eq!(fit.class_log_prior()[2], f64::NEG_INFINITY);
        assert_eq!(fit.feature_count(), &array![[0.5, 0.], [0., 2.], [0., 0.]]);
        let before = fit.predict_proba(&q)?;
        for bad in [
            array![0.],
            array![-1.],
            array![f64::NAN],
            array![1., 2.],
            array![f64::MAX],
        ] {
            assert!(
                fit.partial_fit_with_sample_weight(&array![[3., 2.]], &array![99], &bad)
                    .is_err()
            );
            assert_eq!(fit.predict_proba(&q)?, before);
        }
        fit.partial_fit_with_sample_weight(&array![[3., 2.]], &array![99], &array![0.5])?;
        assert_eq!(fit.class_count(), &array![0.75, 2., 0.5]);
        assert_eq!(fit.feature_count().row(2), array![1.5, 1.]);
    }
    Ok(())
}

#[test]
fn positive_mass_survives_prior_underflow_but_cumulative_overflow_fails() -> Result<()> {
    let x = array![[0., 0.], [0., 0.]];
    let y = array![7, 41];
    let cfg = MultinomialNB::default();
    for bits in [1, 3] {
        let w = array![f64::from_bits(bits), 4.];
        let fit = cfg.fit_with_sample_weight(&x, &y, &w)?;
        assert_eq!(fit.class_log_prior()[0], w[0].ln() - w[1].ln());
        assert!(fit.predict_log_proba(&x)?[[0, 0]].is_finite());
    }
    let w = array![1., f64::MAX];
    let mut fit = cfg.fit_with_sample_weight(&x, &y, &w)?;
    assert!(fit.partial_fit_with_sample_weight(&x, &y, &w).is_err());
    assert_eq!(fit.class_count(), &w);
    Ok(())
}

#[test]
fn a_zero_weight_code_changes_the_smoothed_winner() -> Result<()> {
    let cfg = CategoricalNB::default();
    let train = array![[0.], [1.], [3.]];
    let query = array![[0.]];
    let short = cfg.fit_with_sample_weight(&array![[0.], [1.]], &array![7, 41], &array![1., 3.])?;
    let mut fit = cfg.fit_with_sample_weight(&train, &array![7, 41, 7], &array![1., 3., 0.])?;
    assert_eq!(short.class_count(), fit.class_count());
    assert_eq!(short.n_categories(), &[2]);
    assert_eq!(fit.n_categories(), &[4]);
    // At code 0 the scores are 2/(1+m) and 3/(3+m), for width m.
    assert!((short.predict_proba(&query)?[[0, 0]] - 10. / 19.).abs() < 1e-14);
    assert!((fit.predict_proba(&query)?[[0, 0]] - 14. / 29.).abs() < 1e-14);
    assert_eq!(short.predict(&query)?, array![7]);
    assert_eq!(fit.predict(&query)?, array![41]);
    fit.partial_fit_with_sample_weight(&query, &array![7], &array![0.5])?;
    assert_eq!(fit.batch_categories(), &[1]);
    assert_eq!(fit.n_categories(), &[4]);
    assert!((fit.predict_proba(&query)?[[0, 0]] - 35. / 57.).abs() < 1e-14);
    Ok(())
}

#[test]
fn zero_mass_cannot_fill_an_unsmoothed_class_or_replace_the_fit() -> Result<()> {
    let x = array![[0.], [1.]];
    let y = array![7, 41];
    let w = array![0.5, 0.];
    let mut fit = CategoricalNB::default().fit_with_sample_weight(&x, &y, &w)?;
    let before = fit.predict_proba(&x)?;
    for (alpha, weights) in [
        (0., w.clone()),
        (1., array![0., 0.]),
        (1., array![1., -0.5]),
        (1e307, array![f64::MAX, 0.]),
    ] {
        assert!(
            fit.partial_fit_with_prior_and_weights(
                &array![[0.], [7.]],
                &y,
                CategoricalNB::new(alpha),
                Some(vec![1., 3.]),
                Some(&weights)
            )
            .is_err()
        );
        assert_eq!(fit.predict_proba(&x)?, before);
        assert_eq!(fit.n_categories(), &[2]);
        assert_eq!(fit.class_count(), &w);
    }
    Ok(())
}
