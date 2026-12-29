use sklearn_rust::{
    Labels, Matrix, Result, array,
    csr::{CsrMatrix, Features},
    svm::{ClassWeight, Kernel, NuSVC},
};

#[test]
fn each_reference_step_moves_mass_within_one_class() -> Result<()> {
    let x = array![[0.], [6.], [1.], [5.]];
    let y = array![4, 9, 4, 9];
    let csr = Features::from(&x).to_csr()?;
    let gram = Kernel::Linear.gram(&x)?;
    let diagonal = gram.diag().to_owned();
    for (input, kernel, cache) in [
        (Features::from(&x), Kernel::Linear, usize::MAX),
        (Features::from(&csr), Kernel::Linear, 0),
        (Features::from(&gram), Kernel::Precomputed, 16),
    ] {
        let mut cfg = NuSVC::new(0.25).with_kernel(kernel);
        cfg.options.cache_bytes = cache;
        // Each class starts with mass 1/2 at its first observation. At
        // the tie the second class moves first. The unnormalized slope
        // goes from 3 to 5/2 to 2, while the margin goes from 9 to 4.
        for (steps, ids, margin, gap) in [
            (0, [0, 1], 9., 3.),
            (1, [0, 3], 6.25, 2.5),
            (2, [2, 3], 4., 0.),
        ] {
            cfg.options.max_iter = steps;
            let fit = cfg.fit_with_reference_updates(input, &y, None, true, Some(&diagonal))?;
            let m = &fit.models[0];
            assert_eq!(m.support, ids);
            assert_eq!(m.nu_scale, Some(margin));
            assert_eq!(&m.dual_coef * margin, array![-0.5, 0.5]);
            assert_eq!(m.status.n_iter, steps);
            assert_eq!(m.status.violation, gap);
            assert_eq!(m.status.converged, steps == 2);
        }
        let fit = cfg.fit_with_reference_updates(input, &y, None, false, None)?;
        assert_eq!(
            fit.decision_function(input)?,
            array![[-1.5], [1.5], [-1.], [1.]]
        );
        assert_eq!(fit.predict(input)?, y);
        #[cfg(feature = "serde")]
        {
            let mut state = serde_json::to_value(&fit).unwrap();
            let restored: sklearn_rust::svm::SVCFit =
                serde_json::from_value(state.clone()).unwrap();
            assert_eq!(restored.models[0].nu_scale, Some(4.));
            assert_eq!(restored.predict(input)?, y);
            state["models"][0]["nu_scale"] = serde_json::json!(-1.);
            assert!(serde_json::from_value::<sklearn_rust::svm::SVCFit>(state).is_err());
        }
    }
    Ok(())
}

#[test]
fn balanced_nu_one_saturates_both_classes_in_any_row_order() -> Result<()> {
    let q = array![[-1.], [1.]];
    let mut cfg = NuSVC::new(1.).with_kernel(Kernel::Linear);
    cfg.class_weight = ClassWeight::Balanced;
    for minority in [0, 20, 41] {
        let x = Matrix::from_shape_fn((42, 1), |(i, _)| if i == minority { -1. } else { 1. });
        let y = Labels::from_shape_fn(42, |i| if i == minority { 4 } else { 9 });
        let sparse = Features::from(&x).to_csr()?;
        for input in [Features::from(&x), Features::from(&sparse)] {
            for fit in [
                cfg.fit(input, &y)?,
                cfg.fit_with_reference_updates(input, &y, None, true, None)?,
                cfg.fit_with_reference_updates(input, &y, None, false, None)?,
            ] {
                let m = &fit.models[0];
                assert!(m.status.converged);
                assert_eq!(m.support.len(), 42);
                let scale = m.nu_scale.unwrap();
                assert!((scale - 42.).abs() < 1e-12);
                let mut totals = [0.; 2];
                for (&i, &coef) in m.support.iter().zip(&m.dual_coef) {
                    totals[usize::from(y[i] == 9)] += coef * scale;
                }
                assert!((totals[0] + 21.).abs() < 1e-12);
                assert!((totals[1] - 21.).abs() < 1e-12);
                assert_eq!(fit.predict(&q)?, array![4, 9]);
            }
        }
    }
    Ok(())
}

#[test]
fn sparse_reference_uses_original_ids_and_finite_saturated_levels() -> Result<()> {
    let x = CsrMatrix::new(
        (3, 10_000_000),
        vec![0, 1, 2, 3],
        vec![0, 7, 9_999_999],
        vec![1., 4., 1.],
    )?;
    let y = array![4, 4, 9];
    let w = array![7., 0., 93.];
    for (nu, weights) in [(0.14, w.clone()), (1., array![1., 0., 1.])] {
        let cfg = NuSVC::new(nu).with_kernel(Kernel::Linear);
        let fit = cfg.fit_with_reference_updates(&x, &y, Some(&weights), false, None)?;
        let m = &fit.models[0];
        assert_eq!(m.support, [0, 2]);
        assert!((m.nu_scale.unwrap() - weights[0]).abs() < 2e-15);
        assert!(
            (&m.dual_coef - array![-1., 1.])
                .iter()
                .all(|v| v.abs() < 1e-15)
        );
        let labels = fit.predict(&x)?;
        assert_eq!((labels[0], labels[2]), (4, 9));
        if nu == 1. {
            assert_eq!(labels[1], 9); // reference vote on a zero margin
        }
        assert_eq!(m.status.violation, 0.);
    }
    let mut cfg = NuSVC::new(0.141).with_kernel(Kernel::Linear);
    assert!(
        cfg.fit_with_reference_updates(&x, &y, Some(&w), true, None)
            .is_err()
    );
    cfg.nu = 0.5;
    cfg.class_weight = ClassWeight::Values(vec![93., 7.]);
    let fit = cfg.fit_with_reference_updates(&x, &y, Some(&w), true, None)?;
    assert_eq!(fit.models[0].nu_scale, Some(325.5));
    Ok(())
}

#[test]
fn reference_rejects_invalid_inputs_and_an_unidentifiable_scale() {
    let x = array![[-1.], [1.]];
    let y = array![4, 9];
    for nu in [0., -0.25, 1.1, f64::NAN, f64::INFINITY] {
        assert!(
            NuSVC::new(nu)
                .fit_with_reference_updates(&x, &y, None, true, None)
                .is_err()
        );
    }
    for d in [array![1.], array![1., f64::NAN]] {
        assert!(
            NuSVC::default()
                .fit_with_reference_updates(&x, &y, None, true, Some(&d))
                .is_err()
        );
    }
    assert!(
        NuSVC::default()
            .fit_with_reference_updates(&array![[1.], [1.]], &y, None, false, None)
            .is_err()
    );
    // Distinct inputs can have zero separation too. A mass of 3/8
    // on each endpoint has the same first moment as 3/4 on the center.
    let overlap = array![[0.], [2.], [1.]];
    let y = array![4, 4, 9];
    let cfg = NuSVC::new(0.5).with_kernel(Kernel::Linear);
    for result in [
        cfg.fit(&overlap, &y),
        cfg.fit_with_reference_updates(&overlap, &y, None, true, None),
    ] {
        assert_eq!(
            result.err(),
            Some("nu-SVC has no positive margin to normalize")
        );
    }
}
