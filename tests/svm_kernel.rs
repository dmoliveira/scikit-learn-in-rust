use sklearn_rust::{
    array,
    csr::Features,
    svm::{ClassWeight, Kernel, SVC, SVR},
};

#[test]
fn binary_margin_free_bias_and_weighted_boxes() {
    let x = array![[0.], [2.], [4.], [7.]];
    let y = array![1, 1, 8, 8];
    let model = SVC::new(2.).with_kernel(Kernel::Linear);
    let fit = model.fit(&x, &y).unwrap();
    let m = &fit.models[0];
    assert_eq!(m.support, [1, 2]);
    assert_eq!(m.dual_coef, array![-0.5, 0.5]);
    assert_eq!(m.intercept, -3.);
    assert_eq!(
        fit.decision_function(&x).unwrap(),
        array![[-3.], [-1.], [1.], [4.]]
    );
    let w = array![0., 0.05, 1., 1.];
    let fit = model.fit_with_sample_weight(&x, &y, &w).unwrap();
    assert_eq!(fit.models[0].dual_coef, array![-0.1, 0.1]);
    let margins = fit.decision_function(&x).unwrap();
    assert!((margins[[2, 0]] - 1.).abs() < 1e-12);
    assert!(margins[[1, 0]] > -1.);
}

#[test]
fn balanced_boxes_without_a_free_support_use_the_midpoint() {
    let x = array![[-2.], [-1.], [0.], [1.], [2.], [3.], [4.], [5.]];
    let y = array![10, 10, 10, 10, 10, 10, 30, 30];
    let mut svc = SVC::new(0.15).with_kernel(Kernel::Linear);
    svc.class_weight = ClassWeight::Balanced;
    let fit = svc.fit_with_reference_updates(&x, &y, true, None).unwrap();
    let model = &fit.models[0];
    assert_eq!(model.support, [3, 4, 5, 6]);
    // Slope .6 with no free support. The rows at x=1 and x=4 bound
    // the intercept from below and above by -1.6 and -1.4.
    assert!((model.intercept + 1.5).abs() < 1e-12, "{model:?}");
    // By contrast, a single rounding unit of room at C=.01 is enough
    // for a free support to fix the intercept rather than the midpoint.
    svc.c = 0.01;
    let fit = svc.fit_with_reference_updates(&x, &y, true, None).unwrap();
    assert!((fit.models[0].intercept - 0.2).abs() < 1e-12);
}

#[test]
fn reference_boxes_scale_the_class_before_the_row() {
    let x = array![[0.], [0.]];
    let y = array![3, 9];
    let mut svc = SVC::new(0.1).with_kernel(Kernel::Linear);
    svc.class_weight = ClassWeight::Values(vec![0.3, 1.5]);
    let w = array![1.5, 0.3];
    let fit = svc
        .fit_with_weighted_reference_updates(&x, &y, Some(&w), true, None)
        .unwrap();
    // (0.1 * 0.3) * 1.5 is one ulp below (0.1 * 1.5) * 0.3.
    // Reversing the multiplication order reverses the free support.
    assert_eq!(fit.models[0].dual_coef, array![-0.045, 0.045]);
    assert_eq!(fit.models[0].intercept, 1.);
    assert_eq!(fit.predict(&x).unwrap(), array![9, 9]);
    for bad in [
        array![1.],
        array![0., 1.],
        array![1., -1.],
        array![f64::NAN, 1.],
    ] {
        assert!(
            svc.fit_with_weighted_reference_updates(&x, &y, Some(&bad), true, None)
                .is_err()
        );
    }
}

#[test]
fn reference_columns_keep_zero_weight_slots_and_zero_margin_votes() {
    let x = array![[2.], [-1.], [0.], [1.]];
    let y = array![9, 3, 3, 9];
    let w = array![0., 0.25, 0.5, 1.];
    let csr = Features::from(&x).to_csr().unwrap();
    let gram = Kernel::Linear.gram(&x).unwrap();
    for (rows, kernel) in [
        (Features::from(&x), Kernel::Linear),
        (Features::from(&csr), Kernel::Linear),
        (Features::from(&gram), Kernel::Precomputed),
    ] {
        let mut svc = SVC::new(0.5).with_kernel(kernel);
        svc.options.cache_bytes = 0;
        let fit = svc
            .fit_with_weighted_reference_updates(rows, &y, Some(&w), false, None)
            .unwrap();
        assert_eq!(fit.shape_fit(), rows.shape());
        assert_eq!(fit.models[0].support, [1, 2, 3]);
        assert_eq!(fit.models[0].dual_coef, array![-0.125, -0.25, 0.375]);
        assert_eq!(
            fit.decision_function(rows).unwrap(),
            array![[1.5], [0.], [0.5], [1.]]
        );
        assert_eq!(fit.predict(rows).unwrap(), array![9, 9, 9, 9]);
        svc.options.max_iter = 0;
        let initial = svc
            .fit_with_reference_updates(rows, &y, true, None)
            .unwrap();
        assert_eq!(initial.models[0].status.violation, 2.);
        assert!(initial.models[0].support.is_empty());
        assert_eq!(initial.predict(rows).unwrap(), array![9, 9, 9, 9]);
        assert!(svc.fit(rows, &y).is_err());
    }
}

#[cfg(feature = "serde")]
#[test]
fn reload_shared_supports_after_reconstructing_the_class_pairs() {
    use serde_json::{from_value, json, to_value};
    use sklearn_rust::svm::SVCFit;
    let x = array![[7.], [0.], [-2.], [2.]];
    let y = array![9, 7, 3, 9];
    let w = array![0., 1., 1., 1.];
    let csr = Features::from(&x).to_csr().unwrap();
    let gram = Kernel::Linear.gram(&x).unwrap();
    for (rows, kernel) in [
        (Features::from(&x), Kernel::Linear),
        (Features::from(&csr), Kernel::Linear),
        (Features::from(&gram), Kernel::Precomputed),
    ] {
        let mut svc = SVC::new(1.).with_kernel(kernel);
        for limit in [16, 0] {
            svc.options.max_iter = limit;
            let fit = svc
                .fit_with_weighted_reference_updates(rows, &y, Some(&w), true, None)
                .unwrap();
            let data = to_value(&fit).unwrap();
            let restored: SVCFit = from_value(data.clone()).unwrap();
            assert_eq!(restored.classes, [3, 7, 9]);
            assert_eq!(restored.shape_fit(), rows.shape());
            assert_eq!(
                restored.pairwise_decision_function(rows).unwrap(),
                fit.pairwise_decision_function(rows).unwrap()
            );
            let expected = if limit == 0 {
                array![9, 9, 9, 9]
            } else {
                y.clone()
            };
            assert_eq!(restored.predict(rows).unwrap(), expected);
            for (key, value) in [
                ("classes", json!([3, 3, 9])),
                ("classes", json!([3, 7])),
                ("models", json!([])),
                ("shape", json!([2, 1])),
                ("kernel", json!("Cosine")),
            ] {
                let mut bad = data.clone();
                bad[key] = value;
                assert!(from_value::<SVCFit>(bad).is_err());
            }
            if limit > 0 {
                // Every row of this three-point problem occurs in two
                // pairs. Swapping signs would assign it two classes.
                let mut bad = data.clone();
                bad["models"][1]["dual_coef"]["data"] = json!([0.125, -0.125]);
                assert!(from_value::<SVCFit>(bad).is_err());
                for ids in [[2, 4], [2, 2], [3, 2]] {
                    let mut bad = data.clone();
                    bad["models"][1]["support"] = json!(ids);
                    assert!(from_value::<SVCFit>(bad).is_err());
                }
            }
        }
    }
}

#[test]
fn duplicate_opponents_move_to_bounds_and_balance_changes_bias() {
    let x = array![[2.], [2.], [2.], [2.]];
    let y = array![7, 7, 7, 12];
    let mut svc = SVC::default();
    let fit = svc.fit(&x, &y).unwrap();
    assert_eq!(fit.models[0].dual_coef, array![-1., 1.]);
    assert_eq!(fit.models[0].intercept, -1.);
    svc.class_weight = ClassWeight::Balanced;
    let fit = svc.fit(&x, &y).unwrap();
    assert!(fit.models[0].status.converged);
    assert!(fit.models[0].dual_coef.sum().abs() < 1e-12);
    assert!(fit.models[0].intercept.abs() < 1e-12);
}

#[test]
fn xor_kkt_cache_eviction_sparse_and_precomputed_agree() {
    let x = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
    let y = array![2, 7, 7, 2];
    let sparse = Features::from(&x).to_csr().unwrap();
    let mut model = SVC::new(10.);
    model.options.tol = 1e-9;
    model.options.max_iter = 1;
    let short = model.fit(&x, &y).unwrap();
    let status = short.models[0].status;
    assert_eq!(status.n_iter, 1);
    assert!(!status.converged && status.violation > 0.);
    model.options.max_iter = 1000;
    let fit = model.fit(&sparse, &y).unwrap();
    assert_eq!(fit.kernel(), Kernel::Rbf(2.));
    let scores = fit.decision_function(&x).unwrap();
    assert!(fit.models[0].status.converged);
    assert!(fit.models[0].dual_coef.sum().abs() < 1e-12);
    for (i, &v) in scores.column(0).iter().enumerate() {
        assert!((v - if y[i] == 2 { -1. } else { 1. }).abs() < 1e-9);
    }
    for bytes in [0, 32, 64] {
        model.options.cache_bytes = bytes;
        let other = model.fit(&x, &y).unwrap();
        assert_eq!(other.decision_function(&sparse).unwrap(), scores);
    }
    let gram = fit.kernel().gram(&x).unwrap();
    let pre = model
        .with_kernel(Kernel::Precomputed)
        .fit(&gram, &y)
        .unwrap();
    assert_eq!(pre.decision_function(&gram).unwrap(), scores);
    assert!(pre.predict(&x).is_err());
}

#[test]
fn multiclass_pairs_keep_original_indices() {
    let x = array![[-2.], [0.], [2.], [-3.], [3.], [0.1]];
    let y = array![9, 2, 8, 9, 8, 2];
    let fit = SVC::new(10.)
        .with_kernel(Kernel::Linear)
        .fit(&x, &y)
        .unwrap();
    assert_eq!(fit.classes, [2, 8, 9]);
    assert_eq!(fit.models[2].support, [0, 2]);
    assert_eq!(fit.predict(&x).unwrap(), y);
    assert_eq!(fit.decision_function(&x).unwrap().dim(), (6, 3));
    assert!(
        fit.models
            .iter()
            .all(|m| m.status.converged && m.dual_coef.sum().abs() < 1e-12)
    );
}

#[test]
fn epsilon_tube_stationarity_and_no_support_case() {
    let x = array![[-1.], [0.], [1.]];
    let y = array![2., 4.1, 6.];
    let mut model = SVR::new(2.).with_kernel(Kernel::Linear);
    model.epsilon = 0.5;
    let fit = model.fit(&x, &y).unwrap();
    assert_eq!(fit.model.support, [0, 2]);
    assert_eq!(fit.model.dual_coef, array![-0.75, 0.75]);
    assert_eq!(fit.predict(&x).unwrap(), array![2.5, 4., 5.5]);
    let sparse = Features::from(&x).to_csr().unwrap();
    let flat = model.fit(&sparse, &array![0., 0.5, 1.]).unwrap();
    assert!(flat.model.support.is_empty());
    assert_eq!(flat.model.status.n_iter, 0);
    assert_eq!(flat.predict(&sparse).unwrap(), array![0.5, 0.5, 0.5]);
    assert!(flat.predict(&array![[0., 1.]]).is_err());
    let constant = model.fit(&array![[0.], [0.]], &array![-3., 5.]).unwrap();
    assert_eq!(constant.model.intercept, 1.);
    assert_eq!(constant.model.dual_coef, array![-2., 2.]);
}

#[test]
fn invalid_or_indefinite_problems_fail() {
    let y = array![0, 1];
    let model = SVC::default().with_kernel(Kernel::Precomputed);
    assert!(model.fit(&array![[1., 2.], [2., 1.]], &y).is_err());
    assert!(model.fit(&array![[1., 0.], [2., 1.]], &y).is_err());
    let x = array![[0.], [1.]];
    assert!(
        SVC::default()
            .with_kernel(Kernel::Rbf(-1.))
            .fit(&x, &y)
            .is_err()
    );
    assert!(SVC::default().fit(&x, &array![1, 1]).is_err());
    assert!(
        SVR::default()
            .fit_with_sample_weight(&x, &array![0., 1.], &array![0., 0.])
            .is_err()
    );
}
