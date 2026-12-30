use sklearn_rust::{
    Axis, Matrix, Result, array,
    decomposition::{CommonSpatialPatterns, CspOrder, CspWeighting},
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
