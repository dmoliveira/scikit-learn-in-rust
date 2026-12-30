use sklearn_rust::{
    Axis, Matrix, Result, array,
    decomposition::{CommonSpatialPatterns, CspGroupSupport, CspOrder, CspWeighting},
};

fn near(actual: &Matrix, expected: &Matrix) {
    assert_eq!(actual.dim(), expected.dim());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!((a - b).abs() <= 2e-12, "{a} != {b}");
    }
}

#[test]
fn group_weighting_preserves_class_means_when_a_session_is_copied() -> Result<()> {
    let u = array![[1., 1.], [-1., -1.]];
    let v = array![[1., -1.], [-1., 1.], [1., -1.], [-1., 1.]];
    let probe = array![[1., 0.], [-1., 0.], [0., 1.], [0., -1.]];
    let trials = [u.clone(), v.clone(), v.clone(), v.clone(), v.clone()];
    let labels = array![4, 4, 4, 9, 9];
    let groups = [3, 1, 1, 1, usize::MAX];
    let cfg = CommonSpatialPatterns {
        weighting: CspWeighting::Groups,
        ..Default::default()
    };
    let fit = cfg.fit(&trials, &labels, Some(&groups))?;
    assert_eq!(fit.classes(), [4, 9]);
    assert!((fit.eigenvalues()[0] - 1.).abs() < 1e-12);
    assert!((fit.eigenvalues()[1] - 1. / 3.).abs() < 1e-12);
    let expected = array![[0., (1_f64 / 3.).ln()]];
    near(&fit.transform(std::slice::from_ref(&probe))?, &expected);
    let zero = fit.transform(std::slice::from_ref(&v))?[[0, 0]];
    assert!((zero - cfg.power_floor.ln()).abs() < 1e-12);

    for count in [1, 2, 5, 100] {
        let mut copies = vec![v.clone(); count];
        copies.extend([u.clone(), v.clone()]);
        let mut groups = vec![1; count];
        groups.extend([3, 17]);
        let mut labels = vec![4; count + 1];
        labels.push(9);
        let fit = cfg.fit(&copies, &labels.into(), Some(&groups))?;
        near(&fit.transform(std::slice::from_ref(&probe))?, &expected);
        assert!((fit.eigenvalues()[1] - 1. / 3.).abs() < 1e-12);
    }
    let pooled = CommonSpatialPatterns::default().fit(&trials, &labels, Some(&groups))?;
    assert!((pooled.eigenvalues()[1] - 2. / 5.).abs() < 1e-12);
    let shrunk = CommonSpatialPatterns {
        shrinkage: 0.1,
        ..cfg
    }
    .fit(&trials, &labels, Some(&groups))?;
    assert!((shrunk.eigenvalues()[0] - 10. / 11.).abs() < 1e-12);
    assert!((shrunk.eigenvalues()[1] - 10. / 29.).abs() < 1e-12);
    near(
        &fit.filters()
            .dot(&array![[1., -0.5], [-0.5, 1.]])
            .dot(&fit.filters().t()),
        &Matrix::eye(2),
    );
    assert_eq!(fit.transform(&[])?.dim(), (0, 2));
    Ok(())
}

#[test]
fn group_support_counts_observed_training_cells_in_class_order() -> Result<()> {
    let a = array![[9., 0.], [0., 1.]];
    let b = array![[1., 0.], [0., 9.]];
    let mut cov = vec![a.clone(), a.clone(), b.clone(), b.clone()];
    cov.extend(vec![a; 4]);
    cov.extend(vec![b; 4]);
    let y = array![5, 8, 5, 8, 5, 5, 5, 5, 8, 8, 8, 8];
    let groups = [
        101, 101, 202, 202, 913, 1826, 2739, 3652, 4565, 5478, 6391, 7304,
    ];
    let cfg = CommonSpatialPatterns {
        weighting: CspWeighting::Groups,
        ..Default::default()
    };
    let fit = cfg.fit_covariances(&cov, &y, Some(&groups))?;
    let expected = CspGroupSupport {
        groups_per_class: [6, 6],
        shared_groups: 2,
        shared_trials_per_class: [2, 2],
    };
    assert_eq!(fit.classes(), [5, 8]);
    assert_eq!(fit.group_support(), Some(expected));
    assert!((fit.eigenvalues()[0] - 23. / 30.).abs() < 1e-12);

    let order = [11, 0, 7, 2, 9, 4, 10, 8, 3, 5, 1, 6];
    let shuffled = order.map(|i| cov[i].clone());
    let relabeled = order.map(|i| usize::MAX - groups[i]);
    let shuffled = cfg.fit_covariances(&shuffled, &y.select(Axis(0), &order), Some(&relabeled))?;
    assert_eq!(shuffled.group_support(), Some(expected));
    near(
        &shuffled.transform_covariances(&cov)?,
        &fit.transform_covariances(&cov)?,
    );

    let intersection = cfg.fit_covariances(&cov[..4], &array![5, 8, 5, 8], Some(&groups[..4]))?;
    assert_eq!(
        intersection.group_support(),
        Some(CspGroupSupport {
            groups_per_class: [2, 2],
            ..expected
        })
    );
    assert!((intersection.eigenvalues()[0] - 0.5).abs() < 1e-12);
    Ok(())
}

#[test]
fn raw_trials_preserve_group_coverage_under_replication_and_label_swaps() -> Result<()> {
    let u = array![[3., 0.], [-3., 0.], [0., 1.], [0., -1.]];
    let v = array![[1., 0.], [-1., 0.], [0., 3.], [0., -3.]];
    let trials = [u.clone(), v.clone(), u.clone(), u.clone(), v];
    let groups = [usize::MAX, 9, usize::MAX, usize::MAX, 24];
    let y = array![5, 5, 8, 8, 8];
    let cfg = CommonSpatialPatterns {
        weighting: CspWeighting::Groups,
        ..Default::default()
    };
    let fit = cfg.fit(&trials, &y, Some(&groups))?;
    let expected = CspGroupSupport {
        groups_per_class: [2, 2],
        shared_groups: 1,
        shared_trials_per_class: [1, 2],
    };
    assert_eq!(fit.group_support(), Some(expected));
    let swapped = cfg.fit(&trials, &y.mapv(|label| 13 - label), Some(&groups))?;
    assert_eq!(
        swapped.group_support(),
        Some(CspGroupSupport {
            shared_trials_per_class: [2, 1],
            ..expected
        })
    );
    let disjoint = cfg.fit(
        &[u, trials[1].clone(), trials[4].clone()],
        &array![8, 5, 8],
        Some(&[usize::MAX, 9, 24]),
    )?;
    assert_eq!(
        disjoint.group_support(),
        Some(CspGroupSupport {
            groups_per_class: [1, 2],
            shared_groups: 0,
            shared_trials_per_class: [0, 0],
        })
    );

    let mut repeated = trials.to_vec();
    repeated.push(trials[2].clone());
    let replicated = cfg.fit(
        &repeated,
        &array![5, 5, 8, 8, 8, 8],
        Some(&[usize::MAX, 9, usize::MAX, usize::MAX, 24, usize::MAX]),
    )?;
    assert_eq!(
        replicated.group_support(),
        Some(CspGroupSupport {
            shared_trials_per_class: [1, 3],
            ..expected
        })
    );
    near(&fit.transform(&trials)?, &replicated.transform(&trials)?);
    assert!(
        CommonSpatialPatterns::default()
            .fit(&trials, &y, Some(&groups))?
            .group_support()
            .is_none()
    );
    Ok(())
}

#[test]
fn both_extremes_and_held_out_powers_follow_channel_permutations() -> Result<()> {
    let a = array![[8., 0., 0.], [0., 2., 0.], [0., 0., 1.]];
    let b = array![[2., 0., 0.], [0., 2., 0.], [0., 0., 3.]];
    let probe = array![[1., 0.2, 0.1], [0.2, 2., 0.3], [0.1, 0.3, 3.]];
    let y = array![0, 1];
    let cfg = CommonSpatialPatterns {
        n_components: Some(2),
        order: CspOrder::Alternating,
        trace_normalize: false,
        ..Default::default()
    };
    let model = cfg.fit_covariances(&[a.clone(), b.clone()], &y, None)?;
    assert_eq!(model.filters().dim(), (2, 3));
    let w = model.filters();
    near(&w.dot(&(&a + &b)).dot(&w.t()), &Matrix::eye(2));
    near(&w.dot(&a).dot(&w.t()), &array![[0.8, 0.], [0., 0.25]]);
    let expected = array![[(0.1_f64).ln(), (0.75_f64).ln()]];
    near(
        &model.transform_covariances(std::slice::from_ref(&probe))?,
        &expected,
    );
    let permute = |m: &Matrix| m.select(Axis(0), &[2, 0, 1]).select(Axis(1), &[2, 0, 1]);
    let permuted = cfg.fit_covariances(&[permute(&a), permute(&b)], &y, None)?;
    near(
        &permuted.transform_covariances(&[permute(&probe)])?,
        &expected,
    );
    near(
        &permuted.filters().t().dot(permuted.filters()),
        &permute(&model.filters().t().dot(model.filters())),
    );
    Ok(())
}

#[test]
fn repeated_eigenvalues_define_a_subspace_and_shrinkage_restores_rank() -> Result<()> {
    let x = array![[1., 1., 0.], [-1., -1., 0.]];
    let z = array![[1., -1., 0.], [-1., 1., 0.]];
    let y = array![1, 2];
    assert!(
        CommonSpatialPatterns::default()
            .fit(&[x.clone(), z.clone()], &y, None)
            .is_err()
    );
    let cfg = CommonSpatialPatterns {
        shrinkage: 0.25,
        ..Default::default()
    };
    let a = array![[0.5, 0.5, 0.], [0.5, 0.5, 0.], [0., 0., 0.]];
    let b = array![[0.5, -0.5, 0.], [-0.5, 0.5, 0.], [0., 0., 0.]];
    let fit = cfg.fit(&[x, z], &y, None)?;
    let cov = cfg.fit_covariances(&[a, b], &y, None)?;
    near(&fit.filters().mapv(f64::abs), &cov.filters().mapv(f64::abs));
    assert!((fit.eigenvalues()[1] - 0.5).abs() < 1e-12);

    let a = Matrix::eye(3);
    let identity = CommonSpatialPatterns::default().fit_covariances(&[a.clone(), a], &y, None)?;
    near(
        &(identity.filters().t().dot(identity.filters()) * (2. / 3.)),
        &Matrix::eye(3),
    );
    assert!(
        identity
            .eigenvalues()
            .iter()
            .all(|v| (v - 0.5).abs() < 1e-12)
    );
    Ok(())
}

#[test]
fn near_tied_cut_reports_the_gap_even_when_the_retained_eigenvalue_is_unchanged() -> Result<()> {
    let y = array![4, 9];
    let query = array![[99., 0.], [0., 1.]];
    let mut log_power = Vec::new();
    for eps in [1e-9, -1e-9] {
        let a = array![[0.5 + eps, 0.], [0., 0.5 - eps]];
        let b = array![[0.5 - eps, 0.], [0., 0.5 + eps]];
        let rows = [a, b];
        let fit = CommonSpatialPatterns::new(1).fit_covariances(&rows, &y, None)?;
        let all = CommonSpatialPatterns::default().fit_covariances(&rows, &y, None)?;
        let cuts: Vec<_> = fit.selection_boundaries().collect();
        assert_eq!(cuts.len(), 1);
        let cut = cuts[0];
        assert_eq!((cut.kept_index, cut.dropped_index), (0, 1));
        assert_eq!(cut.kept_eigenvalue, fit.eigenvalues()[0]);
        assert_eq!(cut.dropped_eigenvalue, all.eigenvalues()[1]);
        assert!((cut.gap() - 2e-9).abs() < 1e-14);
        log_power.push(fit.transform_covariances(std::slice::from_ref(&query))?[[0, 0]]);
    }
    assert!((log_power[0] - log_power[1] - 99_f64.ln()).abs() < 1e-10);

    let identity = Matrix::eye(2);
    let tied =
        CommonSpatialPatterns::new(1).fit_covariances(&[identity.clone(), identity], &y, None)?;
    let cuts: Vec<_> = tied.selection_boundaries().collect();
    assert_eq!(cuts.len(), 1);
    assert_eq!(cuts[0].gap(), 0.);
    Ok(())
}

#[test]
fn cuts_follow_spectral_order_for_trial_and_covariance_fits() -> Result<()> {
    let a = array![7., 6., 4., 2., 1.];
    let b = array![1., 2., 4., 6., 7.];
    let y = array![4, 9];
    let covariances = [Matrix::from_diag(&a), Matrix::from_diag(&b)];
    let trials = covariances.each_ref().map(|covariance| {
        let width = covariance.ncols();
        Matrix::from_shape_fn((2 * width, width), |(i, j)| {
            if i / 2 == j {
                let sample = (width as f64 * covariance[[j, j]]).sqrt();
                if i % 2 == 0 { sample } else { -sample }
            } else {
                0.
            }
        })
    });
    let all = CommonSpatialPatterns::default().fit_covariances(&covariances, &y, None)?;
    for (order, n, expected) in [
        (CspOrder::Descending, 3, &[(2, 3)][..]),
        (CspOrder::Alternating, 1, &[(0, 1)][..]),
        (CspOrder::Alternating, 2, &[(0, 1), (4, 3)][..]),
        (CspOrder::Alternating, 3, &[(1, 2), (4, 3)][..]),
        (CspOrder::Alternating, 4, &[(1, 2), (3, 2)][..]),
        (CspOrder::Alternating, 5, &[][..]),
        (CspOrder::Descending, 5, &[][..]),
    ] {
        let cfg = CommonSpatialPatterns {
            order,
            ..CommonSpatialPatterns::new(n)
        };
        let trial_fit = cfg.fit(&trials, &y, None)?;
        let covariance_fit = cfg.fit_covariances(&covariances, &y, None)?;
        for model in [trial_fit, covariance_fit] {
            let cuts: Vec<_> = model.selection_boundaries().collect();
            assert_eq!(cuts.len(), expected.len());
            for (cut, &(kept, dropped)) in cuts.iter().zip(expected) {
                assert_eq!((cut.kept_index, cut.dropped_index), (kept, dropped));
                assert!((cut.kept_eigenvalue - all.eigenvalues()[kept]).abs() < 1e-12);
                assert!((cut.dropped_eigenvalue - all.eigenvalues()[dropped]).abs() < 1e-12);
                assert!(cut.gap() >= 0.125 - 1e-12);
            }
        }
    }
    let one_channel =
        CommonSpatialPatterns::new(1).fit_covariances(&[array![[1.]], array![[2.]]], &y, None)?;
    assert_eq!(one_channel.selection_boundaries().count(), 0);
    Ok(())
}

#[test]
fn unit_trace_retains_large_and_small_signals() -> Result<()> {
    let y = array![0, 1];
    let u = array![[1., 1.], [-1., -1.]];
    let v = array![[1., -1.], [-1., 1.]];
    let probe = array![[0., 0.], [1., 0.], [0., 1.]];
    let cfg = CommonSpatialPatterns::default();
    let reference = cfg.fit(&[u.clone(), v.clone()], &y, None)?;
    let expected = reference.transform(std::slice::from_ref(&probe))?;
    for scale in [f64::from_bits(1), 1e-200, 1e200, f64::MAX] {
        let fit = cfg.fit(&[&u * scale, &v * scale], &y, None)?;
        near(&fit.transform(&[&probe * scale])?, &expected);
    }
    // Translating a constant channel preserves small variations in its neighbor.
    let biased_a = array![[1., 1e308], [-1., 1e308]];
    let biased_b = array![[2., 1e308], [-2., 1e308]];
    let regularized = CommonSpatialPatterns {
        shrinkage: 0.1,
        ..cfg
    };
    let fit = regularized.fit(&[biased_a, biased_b], &y, None)?;
    assert!(fit.eigenvalues().iter().all(|v| (v - 0.5).abs() < 1e-12));
    Ok(())
}

#[test]
fn invalid_trials_groups_and_covariances_return_errors() -> Result<()> {
    let x = array![[1., 1.], [-1., -1.]];
    let z = array![[1., -1.], [-1., 1.]];
    let good = [x.clone(), z.clone()];
    let y = array![1, 2];
    let cfg = CommonSpatialPatterns::default();
    assert!(cfg.fit(&[], &array![], None).is_err());
    assert!(cfg.fit(&good, &array![1], None).is_err());
    assert!(cfg.fit(&good, &array![1, 1], None).is_err());
    assert!(
        cfg.fit(&[x.clone(), z.clone(), z], &array![1, 2, 3], None)
            .is_err()
    );
    assert!(cfg.fit(&good, &y, Some(&[1])).is_err());
    let fit = cfg.fit(&good, &y, None)?;
    for other in [
        CommonSpatialPatterns::new(0),
        CommonSpatialPatterns::new(3),
        CommonSpatialPatterns {
            power_floor: 0.,
            ..cfg
        },
        CommonSpatialPatterns {
            power_floor: f64::INFINITY,
            ..cfg
        },
        CommonSpatialPatterns {
            shrinkage: f64::NAN,
            ..cfg
        },
        CommonSpatialPatterns {
            shrinkage: 1.01,
            ..cfg
        },
        CommonSpatialPatterns {
            weighting: CspWeighting::Groups,
            ..cfg
        },
    ] {
        assert!(other.fit(&good, &y, None).is_err(), "{other:?}");
    }
    for bad in [
        Matrix::zeros((0, 2)),
        Matrix::zeros((1, 2)),
        Matrix::from_elem((3, 2), 0.1),
        array![[0., f64::NAN], [0., 1.]],
        array![[1., 0., 0.], [0., 1., 0.]],
    ] {
        assert!(cfg.fit(&[x.clone(), bad.clone()], &y, None).is_err());
        assert!(fit.transform(&[bad]).is_err());
    }
    for bad in [
        Matrix::zeros((2, 2)),
        array![[0., 1.], [1., 0.]],
        array![[1., 2.], [2., 1.]],
        array![[1., 0.], [1., 1.]],
        array![[f64::INFINITY, 0.], [0., 1.]],
    ] {
        assert!(
            cfg.fit_covariances(&[Matrix::eye(2), bad.clone()], &y, None)
                .is_err()
        );
        assert!(fit.transform_covariances(&[bad]).is_err());
    }
    Ok(())
}
