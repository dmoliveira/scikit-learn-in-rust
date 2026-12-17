use sklearn_rust::{
    Result, array,
    csr::Features,
    svm::{Kernel, NuSVR, SVR},
};

#[test]
fn a_common_target_offset_cannot_close_the_tube_gap() -> Result<()> {
    let base = 2_f64.powi(52);
    let x = array![[7.], [0.], [2.]];
    let y = array![-f64::MAX, base - 1., base + 3.];
    let w = array![0., 1., 1.];
    let mut solver = SVR::default().with_kernel(Kernel::Linear);
    solver.epsilon = 1.75;
    // The targets differ by 4. The two tube edges are still 1/2 apart,
    // so the slope is 1/4. Nu=1/8 puts exactly 1/8 on each side too.
    for fit in [
        solver.fit_with_sample_weight(&x, &y, &w)?,
        solver.fit_with_reference_updates(&x, &y, Some(&w), true)?,
        NuSVR::new(0.125)
            .with_kernel(Kernel::Linear)
            .fit_with_sample_weight(&x, &y, &w)?,
    ] {
        assert!(fit.model.status.converged);
        assert_eq!(fit.model.support, [1, 2]);
        assert_eq!(fit.model.dual_coef, array![-0.125, 0.125]);
        assert_eq!(fit.epsilon, 1.75);
        // The reported bias rounds from base + 3/4 to base + 1. Round
        // the prediction at 10 only after adding the slope term 5/2.
        assert_eq!(fit.model.intercept, base + 1.);
        let query = array![[0.], [2.], [10.]];
        assert_eq!(fit.predict(&query)? - base, array![1., 1., 3.]);
    }
    Ok(())
}

#[test]
fn widely_separated_targets_can_have_nearly_touching_tube_edges() -> Result<()> {
    let base = 2_f64.powi(52);
    let x = array![[0.], [2.]];
    // The first interval has a gap of 1/2. In the second, even subtracting
    // the midpoint can round away the 1/4 that makes the gap 3/4, not 1.
    for (y, epsilon, slope, at_ten) in [
        (
            array![base, 1.5 * base],
            base / 4. - 0.25,
            0.25,
            1.25 * base + 2.,
        ),
        (array![0.25, base + 1.], base / 2., 0.375, base / 2. + 4.),
    ] {
        let mut solver = SVR::default().with_kernel(Kernel::Linear);
        solver.epsilon = epsilon;
        for fit in [
            solver.fit(&x, &y)?,
            solver.fit_with_reference_updates(&x, &y, None, false)?,
        ] {
            assert_eq!(fit.model.dual_coef, array![-slope / 2., slope / 2.]);
            assert_eq!(fit.predict(&array![[10.]])?, array![at_ten]);
        }
    }
    Ok(())
}

#[test]
fn two_tube_sides_share_a_kernel_row_but_keep_separate_bounds() -> Result<()> {
    // At the first update the negative side of -1 hits its cap. At the
    // second, 0 hits its cap too. The remaining free support is at x=1.
    let x = array![[2.], [-1.], [0.], [1.]];
    let y = array![4., -2., 0., 2.];
    let w = array![0., 0.25, 0.5, 1.];
    let csr = Features::from(&x).to_csr()?;
    let gram = Kernel::Linear.gram(&x)?;
    for (input, kernel, bytes) in [
        (Features::from(&x), Kernel::Linear, usize::MAX),
        (Features::from(&csr), Kernel::Linear, 0),
        (
            Features::from(&gram),
            Kernel::Precomputed,
            3 * size_of::<f32>(),
        ),
    ] {
        let mut solver = SVR::default().with_kernel(kernel);
        solver.epsilon = 0.25;
        solver.options.cache_bytes = bytes;
        for (limit, ids, dual, bias, gap) in [
            (0, vec![], array![], 0., 3.5),
            (1, vec![1, 3], array![-0.25, 0.25], 1.25, 1.),
            (2, vec![1, 2, 3], array![-0.25, -0.5, 0.75], 0.75, 0.),
        ] {
            solver.options.max_iter = limit;
            let fit = solver.fit_with_reference_updates(input, &y, Some(&w), true)?;
            assert_eq!(fit.model.support, ids);
            assert_eq!(fit.model.dual_coef, dual);
            assert_eq!(fit.model.intercept, bias);
            assert_eq!(fit.model.status.violation, gap);
            assert_eq!(fit.model.status.n_iter, limit);
            assert_eq!(fit.model.status.converged, limit == 2);
            assert_eq!(fit.shape_fit(), input.shape());
            if limit == 2 {
                assert_eq!(fit.predict(input)?, array![2.75, -0.25, 0.75, 1.75]);
            }
        }
    }
    Ok(())
}

#[test]
fn zero_linear_term_is_not_a_one_class_start() -> Result<()> {
    let x = array![[0.], [0.], [0.]];
    let y = array![0.5, -3., 5.];
    let mut solver = SVR::new(2.).with_kernel(Kernel::Linear);
    solver.epsilon = 0.5;
    let fit = solver.fit_with_reference_updates(&x, &y, None, false)?;
    assert_eq!(fit.model.support, [1, 2]);
    assert_eq!(fit.model.dual_coef, array![-2., 2.]);
    // Both extremes saturate. The unused target 0.5 narrows the
    // admissible intercept to [0, 1], whose midpoint is 0.5.
    assert_eq!(fit.predict(&x)?, array![0.5, 0.5, 0.5]);
    let one = solver.fit_with_reference_updates(&x, &y, Some(&array![0., 1., 0.]), true)?;
    assert!(one.model.support.is_empty());
    assert_eq!(one.predict(&x)?, array![-3., -3., -3.]);
    assert!(
        solver
            .fit_with_reference_updates(&x, &array![0., 0., f64::NAN], None, true)
            .is_err()
    );
    assert!(
        solver
            .fit_with_reference_updates(&x, &array![-f64::MAX, 0., f64::MAX], None, true)
            .is_err()
    );
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn a_saved_intercept_remainder_must_round_back_to_the_reported_bias() -> Result<()> {
    use serde_json::{from_value, json, to_value};
    use sklearn_rust::svm::SVRFit;

    let base = 2_f64.powi(52);
    let mut solver = SVR::default().with_kernel(Kernel::Linear);
    solver.epsilon = 1.75;
    let fit = solver.fit(&array![[0.], [2.]], &array![base - 1., base + 3.])?;
    let mut data = to_value(&fit).unwrap();
    let predict = |fit: SVRFit| fit.predict(&array![[10.]]).unwrap()[0] - base;
    assert_eq!(predict(from_value(data.clone()).unwrap()), 3.);
    data["intercept_tail"] = json!(1.);
    assert!(from_value::<SVRFit>(data.clone()).is_err());
    // Earlier checkpoints carried only the rounded bias.
    data.as_object_mut().unwrap().remove("intercept_tail");
    assert_eq!(predict(from_value(data).unwrap()), 4.);
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn restore_an_empty_tube_or_a_signed_expansion_and_check_the_basis() -> Result<()> {
    use serde_json::{from_value, json, to_value};
    use sklearn_rust::svm::SVRFit;
    let x = array![[7.], [0.], [2.]];
    let y = array![100., 0., 2.];
    let w = array![0., 1., 1.];
    let csr = Features::from(&x).to_csr()?;
    let gram = Kernel::Linear.gram(&x)?;
    for (input, kernel) in [
        (Features::from(&x), Kernel::Linear),
        (Features::from(&csr), Kernel::Linear),
        (Features::from(&gram), Kernel::Precomputed),
    ] {
        let mut solver = SVR::default().with_kernel(kernel);
        for epsilon in [0., 1.] {
            solver.epsilon = epsilon;
            let fit = solver.fit_with_reference_updates(input, &y, Some(&w), true)?;
            let data = to_value(&fit).unwrap();
            let loaded: SVRFit = from_value(data.clone()).unwrap();
            assert_eq!(loaded.epsilon, epsilon);
            assert_eq!(loaded.shape_fit(), input.shape());
            assert_eq!(loaded.model.support.is_empty(), epsilon == 1.);
            let expected = if epsilon == 0. {
                array![7., 0., 2.]
            } else {
                array![1., 1., 1.]
            };
            assert_eq!(loaded.predict(input)?, expected);
            assert!(loaded.predict(&array![[1., 2.]]).is_err());
            for (key, value) in [
                ("support", json!([1, 1])),
                ("support", json!([1, 3])),
                ("shape", json!([0, 1])),
                ("kernel", json!({"Rbf": -1.})),
                ("kernel", json!("Cosine")),
            ] {
                let mut bad = data.clone();
                bad["expansion"][key] = value;
                assert!(from_value::<SVRFit>(bad).is_err());
            }
            let mut bad = data;
            bad["epsilon"] = json!(-1.);
            assert!(from_value::<SVRFit>(bad).is_err());
        }
    }
    Ok(())
}
