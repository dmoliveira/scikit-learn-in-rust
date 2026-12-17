use sklearn_rust::{
    Result, array,
    csr::{CsrMatrix, Features},
    svm::{ClassWeight, Kernel, NuSVC, NuSVR},
};

#[test]
fn weighted_nu_boundary_on_wide_sparse_rows() {
    let x = CsrMatrix::new(
        (2, 10_000_000),
        vec![0, 1, 2],
        vec![0, 9_999_999],
        vec![1., 1.],
    )
    .unwrap();
    let y = array![0, 1];
    let weights = array![7., 93.];
    let fit = NuSVC::new(0.14)
        .fit_with_sample_weight(&x, &y, &weights)
        .unwrap();
    assert_eq!(fit.predict(&x).unwrap(), y);
    let m = &fit.models[0];
    assert!(m.dual_coef.sum().abs() < 1e-12);
    assert!((m.dual_coef[0] * m.nu_scale.unwrap() + 7.).abs() < 1e-12);
    assert!(
        NuSVC::new(0.141)
            .fit_with_sample_weight(&x, &y, &weights)
            .is_err()
    );
}

#[test]
fn nu_classifier_conserves_each_mass_and_normalizes_free_margins() {
    let x = array![[0.], [6.], [1.], [5.]];
    let y = array![4, 9, 4, 9];
    let sparse = Features::from(&x).to_csr().unwrap();
    let fit = NuSVC::new(0.25)
        .with_kernel(Kernel::Linear)
        .fit(&sparse, &y)
        .unwrap();
    let m = &fit.models[0];
    assert!(m.status.converged && m.status.n_iter >= 2);
    assert_eq!(m.support, [2, 3]);
    assert_eq!(&m.dual_coef * m.nu_scale.unwrap(), array![-0.5, 0.5]);
    assert_eq!(
        fit.decision_function(&x).unwrap(),
        array![[-1.5], [1.5], [-1.], [1.]]
    );
    assert_eq!(fit.predict(&sparse).unwrap(), y);
}

#[test]
fn nu_pair_feasibility_and_degenerate_margin() {
    let x = array![[-1.], [-2.], [-3.], [1.], [4.], [5.]];
    let y = array![2, 2, 2, 8, 9, 9];
    let mut model = NuSVC::new(0.6);
    assert!(model.fit(&x, &y).is_err());
    model.class_weight = ClassWeight::Balanced;
    let fit = model.fit(&x, &y).unwrap();
    assert_eq!(fit.predict(&x).unwrap(), y);
    for m in &fit.models {
        let raw = &m.dual_coef * m.nu_scale.unwrap();
        assert!(raw.sum().abs() < 1e-10);
        assert!((raw.mapv(f64::abs).sum() - 2.4).abs() < 1e-10);
    }
    let pair = array![[0.], [1.]];
    let labels = array![0, 1];
    let saturated = NuSVC::new(1.).fit(&pair, &labels).unwrap();
    assert_eq!(saturated.predict(&pair).unwrap(), labels);
    assert!(NuSVC::default().fit(&array![[1.], [1.]], &labels).is_err());
    assert!(NuSVC::new(0.).fit(&pair, &labels).is_err());
}

#[test]
fn nu_regression_recovers_bias_and_tube_from_two_kkt_levels() {
    let x = array![[-1.], [1.], [0.]];
    let y = array![-1., 7., 100.];
    let sparse = Features::from(&x).to_csr().unwrap();
    let model = NuSVR::new(0.5).with_kernel(Kernel::Linear);
    let fit = model
        .fit_with_sample_weight(&sparse, &y, &array![1., 1., 0.])
        .unwrap();
    assert!(fit.model.status.converged);
    assert_eq!(fit.model.dual_coef, array![-0.5, 0.5]);
    assert_eq!(fit.model.intercept, 3.);
    assert_eq!(fit.epsilon, 3.);
    assert_eq!(fit.predict(&x).unwrap(), array![2., 4., 3.]);
    let flat = model.fit(&x, &array![3., 3., 3.]).unwrap();
    assert_eq!(flat.epsilon, 0.);
    assert!(flat.model.dual_coef.is_empty());
    assert_eq!(flat.predict(&sparse).unwrap(), array![3., 3., 3.]);
    assert!(NuSVR::new(1.01).fit(&x, &y).is_err());
}

#[test]
fn nonlinear_nu_regression_obeys_tube_kkt_conditions() {
    let x = array![[0.], [0.5], [1.], [1.25], [1.75], [2.]];
    let y = array![1., 3., 1.5, -1., -2., 0.];
    let mut model = NuSVR::new(0.6).with_kernel(Kernel::Rbf(2.));
    model.options.tol = 1e-8;
    let fit = model.fit(&x, &y).unwrap();
    let m = &fit.model;
    let residual = y - fit.predict(&x).unwrap();
    assert!(m.status.converged && fit.epsilon > 0.);
    assert!(m.dual_coef.sum().abs() < 1e-10);
    assert!((m.dual_coef.mapv(f64::abs).sum() - 3.6).abs() < 1e-10);
    for (i, &r) in residual.iter().enumerate() {
        let c = m.support.binary_search(&i).map_or(0., |j| m.dual_coef[j]);
        assert!(c.abs() <= 1.);
        if c.abs() < 1. {
            assert!(r.abs() <= fit.epsilon + 1e-8);
        }
        if c != 0. {
            assert!(r * c.signum() >= fit.epsilon - 1e-8);
        }
    }
}

#[test]
fn reference_regression_conserves_each_side_even_when_they_cancel() -> Result<()> {
    let x = array![[2.], [-1.], [0.], [1.]];
    let y = array![4., -2., 0., 2.];
    let weights = array![0., 0.25, 0.5, 1.];
    let csr = Features::from(&x).to_csr()?;
    let gram = Kernel::Linear.gram(&x)?;
    for (input, kernel, cache) in [
        (Features::from(&x), Kernel::Linear, usize::MAX),
        (Features::from(&csr), Kernel::Linear, 0),
        (Features::from(&gram), Kernel::Precomputed, 12),
    ] {
        let mut cfg = NuSVR::new(0.5).with_kernel(kernel);
        cfg.options.cache_bytes = cache;
        // Each side starts at [4,3,0]/16. Only the positive side moves:
        // first 3/16 and then 4/16 to x=1. A joint-sum solver would
        // move mass across the tube instead of learning its width.
        for (limit, ids, dual, level, gap) in [
            (0, vec![], array![], 0., 4.),
            (1, vec![2, 3], array![-3., 3.], 29., 29. / 8.),
            (2, vec![1, 2, 3], array![-4., -3., 7.], 21., 0.),
        ] {
            cfg.options.max_iter = limit;
            let fit = cfg.fit_with_reference_updates(input, &y, Some(&weights), true)?;
            assert_eq!(fit.model.status.n_iter, limit);
            assert_eq!(fit.model.status.converged, limit == 2);
            assert_eq!(fit.model.status.violation, gap);
            assert_eq!(fit.model.support, ids);
            assert_eq!(fit.model.dual_coef, dual / 16.);
            assert_eq!(fit.model.intercept, level / 32.);
            assert_eq!(fit.epsilon, level / 32.);
            if limit == 2 {
                assert_eq!(fit.predict(input)?, array![65., -1., 21., 43.] / 32.);
            }
        }
        cfg.options.max_iter = 100;
        cfg.nu = 1.;
        let fit = cfg.fit_with_reference_updates(input, &y, Some(&weights), false)?;
        // Each side holds 7/8. The last row cancels 1/8 on each side.
        assert_eq!(fit.model.dual_coef, array![-0.25, -0.5, 0.75]);
        assert_eq!(fit.epsilon, 0.);
        assert_eq!(fit.predict(input)?, array![3., 0., 1., 2.]);
    }
    Ok(())
}

#[test]
fn zero_start_is_exact_and_a_free_pair_sets_the_learned_tube() -> Result<()> {
    let mut cfg = NuSVR::new(0.5).with_kernel(Kernel::Linear);
    let huge = array![[-1e10], [0.], [1e10], [2e10]];
    let fixed = array![3., 3., 3., 3.];
    // Adding 3 to a 1e20 kernel term and then subtracting it loses the
    // target. Equal initial masses must cancel before multiplying.
    let fit = cfg.fit_with_reference_updates(&huge, &fixed, None, true)?;
    assert!(fit.model.support.is_empty());
    assert_eq!(fit.model.status.n_iter, 0);
    assert_eq!(fit.predict(&huge)?, fixed);
    let x = array![[0.], [0.], [0.]];
    let y = array![0.5, -3., 5.];
    let fit = cfg.fit_with_reference_updates(&x, &y, None, false)?;
    assert_eq!(fit.model.support, [1, 2]);
    assert_eq!(fit.model.dual_coef, array![-0.75, 0.75]);
    assert_eq!(fit.epsilon, 4.);
    assert_eq!(fit.model.intercept, 1.);
    #[cfg(feature = "serde")]
    {
        let data = serde_json::to_vec(&fit).unwrap();
        let loaded: sklearn_rust::svm::SVRFit = serde_json::from_slice(&data).unwrap();
        assert_eq!(loaded.epsilon, 4.);
        assert_eq!(loaded.predict(&x)?, array![1., 1., 1.]);
    }
    for nu in [0., -1., 1.5, f64::NAN, f64::INFINITY] {
        cfg.nu = nu;
        assert!(cfg.fit_with_reference_updates(&x, &y, None, true).is_err());
    }
    Ok(())
}

#[test]
fn rounded_block_order_breaks_a_first_step_tie_even_when_streaming() -> Result<()> {
    let x = array![[3.], [-1.], [-2.], [-2.]];
    let y = array![0., 0., -1., 1.];
    let w = array![0.5, 0.5, 0.5, 1.25];
    let mut cfg = NuSVR::new(0.5).with_kernel(Kernel::Linear);
    cfg.c = 1.3;
    cfg.options.max_iter = 1;
    // At x=-1 either duplicate is one unit away, with an exact
    // target gap of one. Accumulating the two initial blocks in
    // order makes the gap to the +1 target slightly larger.
    for bytes in [0, 16, 32, usize::MAX] {
        cfg.options.cache_bytes = bytes;
        let fit = cfg.fit_with_reference_updates(&x, &y, Some(&w), true)?;
        assert_eq!(fit.model.support, [1, 3]);
        assert!((fit.model.dual_coef[1] - 0.24375).abs() < 1e-15);
        assert!((fit.model.intercept - 0.134375).abs() < 1e-15);
        assert!((fit.epsilon - 0.378125).abs() < 1e-15);
    }
    Ok(())
}

#[test]
fn cancellation_cannot_hide_a_violation_larger_than_tolerance() -> Result<()> {
    // Subtracting a 1e20 kernel term after adding it to a target
    // would lose *all* four targets and report a stationary zero fit.
    let x = array![[-1e10], [0.], [1e10], [2e10]];
    let y = array![-2., 0., 2., 4.];
    let mut cfg = NuSVR::new(0.5).with_kernel(Kernel::Linear);
    cfg.options.max_iter = 128;
    cfg.options.tol = 1e-5;
    let fit = cfg.fit_with_reference_updates(&x, &y, None, true)?;
    assert!(fit.model.status.converged && fit.model.status.n_iter > 0);
    assert!((fit.predict(&x)? - y).iter().all(|d| d.abs() < 1e-5));
    Ok(())
}
