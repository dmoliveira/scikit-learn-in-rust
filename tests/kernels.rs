use sklearn_rust::{
    Axis, Result, array,
    csr::Features,
    decomposition::KernelPCA,
    kernel_approximation::Nystroem,
    kernel_ridge::{Kernel, KernelRidge},
};

#[test]
fn kernel_projection_builds_both_maps_from_rounded_axes() -> Result<()> {
    let x = array![[1., 3.], [0., 2.], [1., 0.], [4., 1.]];
    let kernel = Kernel::Rbf(0.2);
    let cfg = KernelPCA::new(2).with_kernel(kernel).with_inverse(0.1);
    let original = cfg.fit(&x)?;
    let fit = cfg.fit_f32_axes(&x)?;
    let round = |v: f64| f64::from(v as f32);
    assert_eq!(fit.eigenvectors(), &original.eigenvectors().mapv(round));
    assert_eq!(fit.eigenvalues(), &original.eigenvalues().mapv(round));
    let z = fit.training_coordinates();
    let dual = fit.inverse_coefficients().unwrap();
    assert_eq!(dual, &dual.mapv(round));
    let expected = kernel.matrix(&z, &z)?.dot(dual);
    assert!(
        (fit.inverse_transform(&z)? - expected)
            .iter()
            .all(|v| v.abs() < 1e-12)
    );
    assert!(KernelPCA::new(1).fit_f32_axes(&(&x * 1e25)).is_err());
    Ok(())
}

#[test]
fn sparse_distance_kernels_do_not_regroup_the_longer_rows_tail() -> Result<()> {
    for (kernel, tiny) in [
        (Kernel::Rbf(1.), 2_f64.powi(-27)),
        (Kernel::Laplacian(1.), 2_f64.powi(-54)),
    ] {
        // The last three terms each round away when added to one.
        // Adding their subtotal instead changes the distance by one ulp.
        let x = array![[1., 0., 0., 0.], [0., tiny, tiny, tiny]];
        let csr = Features::from(&x).to_csr()?;
        let dense = kernel.matrix(&x, &x)?;
        let sparse = kernel.matrix(&csr, &csr)?;
        assert_eq!(sparse[[0, 1]], sparse[[1, 0]]);
        assert_eq!(sparse, dense);
        assert_eq!(sparse, kernel.matrix(&csr, &x)?);
        assert_eq!(sparse, kernel.matrix(&x, &csr)?);
    }
    Ok(())
}

#[test]
fn linear_kernel_pca_preserves_timestamp_gaps_in_both_layouts() -> Result<()> {
    for start in [0., 100., 1_700_000_000., -1_700_000_000.] {
        let x = array![[start], [start + 1.], [start + 2.]];
        let q = array![[start - 1.], [start + 4.], [0.]];
        let sx = Features::from(&x).to_csr()?;
        let sq = Features::from(&q).to_csr()?;
        for train in [Features::from(&x), Features::from(&sx)] {
            let fit = KernelPCA::new(1).fit(train)?;
            assert!((fit.eigenvalues()[0] - 2.).abs() < 1e-8);
            let z = fit.training_coordinates();
            let sign = z[[2, 0]].signum();
            assert!(((z[[2, 0]] - z[[0, 0]]) * sign - 2.).abs() < 1e-8);
            for input in [Features::from(&x), Features::from(&sx)] {
                assert!((fit.transform(input)? - &z).mapv(f64::abs).sum() < 1e-8);
            }
            for query in [Features::from(&q), Features::from(&sq)] {
                let out = fit.transform(query)? * sign;
                assert!((out[[0, 0]] + 2.).abs() < 1e-8);
                assert!((out[[1, 0]] - 3.).abs() < 1e-8);
                assert!((out[[2, 0]] / (start + 1.) + 1.).abs() < 1e-8);
            }
            if start == 100. {
                // The public coefficients still apply to unshifted kernels.
                let (coef, offset) = fit.projection_coefficients();
                let raw = q.dot(&x.t()).dot(coef) - offset;
                assert!((fit.transform(&q)? - raw).mapv(f64::abs).sum() < 1e-10);
            }
        }
    }
    Ok(())
}

#[test]
fn kernel_pca_coordinates_and_centered_cross_kernel() -> Result<()> {
    let x = array![[1., 2.], [1., 3.], [5., 4.], [2., 3.]];
    let q = array![[0., 3.], [4., 3.]];
    let fit = KernelPCA::default().fit(&x)?;
    let z = fit.training_coordinates();
    assert_eq!(z.dim(), (4, 2));
    assert!((fit.transform(&x)? - &z).mapv(f64::abs).sum() < 1e-11);
    let mean = x.mean_axis(Axis(0)).unwrap();
    let centered = (&q - &mean).dot(&(&x - &mean).t());
    let held_out = fit.transform(&Features::Dense(&q).to_csr()?)?;
    assert!((held_out.dot(&z.t()) - centered).mapv(f64::abs).sum() < 1e-11);
    let constant = array![[1.], [1.], [1.]];
    assert_eq!(
        KernelPCA::default()
            .fit(&constant)?
            .transform(&constant)?
            .dim(),
        (3, 0)
    );
    Ok(())
}

#[test]
fn zero_weight_removes_a_landmark_and_precomputed_predictions_agree() -> Result<()> {
    let x = array![[0.], [1.], [3.], [4.]];
    let q = array![[1.], [2.]];
    let y = array![1., 2., -1., 1.];
    let w = array![1., 0., 2., 3.];
    let kernel = Kernel::Rbf(0.4);
    let model = KernelRidge::new(0.2).with_kernel(kernel).fit_targets(
        &x,
        &y.clone().insert_axis(Axis(1)),
        Some(&w),
        None,
    )?;
    assert_eq!(model.dual_coef[[1, 0]], 0.);
    let expected = model.predict(&q)?;
    assert!((expected[0] - 0.16951721).abs() < 1e-8);
    let gram = kernel.matrix(&x, &x)?;
    let fit = KernelRidge::new(0.2)
        .with_kernel(Kernel::Precomputed)
        .fit_targets(&gram, &y.insert_axis(Axis(1)), Some(&w), None)?;
    let sparse = Features::Dense(&q).to_csr()?;
    let test = kernel.matrix(&sparse, &x)?;
    assert!((fit.predict(&test)? - expected).mapv(f64::abs).sum() < 1e-12);
    assert!(fit.predict(&q).is_err());
    Ok(())
}

#[test]
fn kernel_ridge_rejects_weights_without_positive_mass() {
    let x = array![[0.], [1.], [3.]];
    let y = array![[1.], [2.], [-1.]];
    let fit = KernelRidge::new(0.2).fit_targets(&x, &y, Some(&array![0., 0., 0.]), None);
    assert_eq!(
        fit.err(),
        Some("sample weights must have positive mass; all weights are zero")
    );
}

#[test]
fn uniform_weight_broadcasts_and_zero_still_checks_training_inputs() -> Result<()> {
    let x = array![[0., 1.], [1., 2.], [4., -1.]];
    let y = array![[1., -1.], [2., 3.], [-1., 4.]];
    let q = array![[2., 1.], [0., -1.]];
    let ridge = KernelRidge::new(0.2);
    for weight in [1., 0.25, 3.] {
        let scalar = ridge.fit_targets_with_uniform_weight(&x, &y, weight, None)?;
        let rows = ridge.fit_targets(&x, &y, Some(&array![weight, weight, weight]), None)?;
        assert_eq!(scalar.dual_coef, rows.dual_coef);
        assert_eq!(scalar.predict_targets(&q)?, rows.predict_targets(&q)?);
    }
    let mut zero = ridge.fit_targets_with_uniform_weight(&x, &y, -0., None)?;
    assert!(zero.predict_targets(&array![[1.]]).is_err());
    assert!(zero.predict_targets(&array![[1., f64::NAN]]).is_err());
    assert_eq!(zero.predict_targets(&q)?, array![[0., 0.], [0., 0.]]);
    // Public coefficients remain editable even after a zero fit.
    zero.dual_coef[[0, 0]] = 2.;
    assert_eq!(zero.predict_targets(&q)?, array![[2., 0.], [-2., 0.]]);
    for bad in [f64::INFINITY, f64::NAN, -0.01] {
        assert!(
            ridge
                .fit_targets_with_uniform_weight(&x, &y, bad, None)
                .is_err()
        );
    }
    for kernel in [Kernel::Chi2(1.), Kernel::Rbf(-1.), Kernel::Precomputed] {
        assert!(
            ridge
                .with_kernel(kernel)
                .fit_targets_with_uniform_weight(&x, &y, 0., None)
                .is_err()
        );
    }
    assert!(
        ridge
            .fit_targets_with_uniform_weight(&x, &y, 0., Some(&[-1.]))
            .is_err()
    );
    let mut invalid = x;
    invalid[[2, 1]] = f64::NAN;
    assert!(
        ridge
            .fit_targets_with_uniform_weight(&invalid, &y, 0., None)
            .is_err()
    );
    Ok(())
}

#[test]
fn precomputed_symmetry_includes_implicit_zeros_even_at_zero_weight() -> Result<()> {
    let ridge = KernelRidge::default().with_kernel(Kernel::Precomputed);
    let y = array![[2.], [4.]];
    // The tolerance must hold from both sides of the diagonal.
    for delta in [1e-10, 1e-10_f64.next_up(), 1.] {
        let gram = array![[1., delta], [0., 1.]];
        let sparse = Features::from(&gram).to_csr()?;
        for input in [Features::Dense(&gram), Features::Sparse(&sparse)] {
            let ok = delta == 1e-10;
            assert_eq!(ridge.kernel.gram(input).is_ok(), ok);
            assert_eq!(
                ridge
                    .fit_targets_with_uniform_weight(input, &y, 0., None)
                    .is_ok(),
                ok
            );
        }
    }
    Ok(())
}

#[test]
fn zero_projection_checks_queries_and_observes_strided_coefficient_edits() -> Result<()> {
    use sklearn_rust::Matrix;

    let x = Matrix::eye(129);
    let mut fit = KernelRidge::default()
        .with_kernel(Kernel::Precomputed)
        .fit_targets_with_uniform_weight(&x, &Matrix::ones((129, 2)), 0., None)?;
    let mut q = Matrix::zeros((1, 129));
    q[[0, 128]] = 2.;
    let sparse = Features::from(&q).to_csr()?;
    assert!(fit.predict_targets(&array![[1.]]).is_err());
    assert_eq!(fit.predict_targets(&sparse)?, array![[0., 0.]]);
    // The only nonzero value is past the first 256-element validation
    // block. Reversing the rows then moves it off the query support.
    fit.dual_coef[[128, 1]] = f64::MIN_POSITIVE;
    assert_eq!(fit.predict_targets(&q)?[[0, 1]], 2. * f64::MIN_POSITIVE);
    fit.dual_coef.invert_axis(Axis(0));
    assert_eq!(fit.predict_targets(&sparse)?, array![[0., 0.]]);
    fit.dual_coef[[128, 0]] = -3.;
    assert_eq!(fit.predict_targets(&sparse)?, array![[-6., 0.]]);
    fit.dual_coef = Matrix::zeros((128, 2));
    assert!(fit.predict_targets(&q).is_err());
    Ok(())
}

#[test]
fn all_landmarks_reconstruct_the_rbf_kernel() -> Result<()> {
    let x = array![[0., 1.], [1., 0.], [3., 2.], [4., 0.]];
    let kernel = Kernel::Rbf(0.4);
    let sparse = Features::Dense(&x).to_csr()?;
    let fit = Nystroem {
        kernel,
        components: 4,
        seed: 7,
    }
    .fit(&sparse)?;
    assert_eq!(&fit.component_indices[..3], [2, 1, 0]);
    let z = fit.transform(&sparse)?;
    assert!(
        (z.dot(&z.t()) - kernel.matrix(&x, &x)?)
            .mapv(f64::abs)
            .sum()
            < 1e-11
    );
    let rounded = fit.normalization.mapv(|v| f64::from(v as f32));
    let single = fit.into_f32_normalization()?;
    assert_eq!(single.normalization, rounded);
    let expected = kernel.matrix(&x, single.components())?.dot(&rounded);
    for actual in [single.transform(&x)?, single.transform(&sparse)?] {
        assert!((&actual - &expected).iter().all(|v| v.abs() < 1e-14));
    }
    Ok(())
}

#[test]
fn cosine_kernel_handles_extreme_finite_row_scales() -> Result<()> {
    let x = array![[1e-170, 1e-170], [1e160, 1e160], [-1., -1.], [0., 0.]];
    let expected = array![
        [1., 1., -1., 0.],
        [1., 1., -1., 0.],
        [-1., -1., 1., 0.],
        [0., 0., 0., 0.]
    ];
    let sparse = Features::Dense(&x).to_csr()?;
    for actual in [
        Kernel::Cosine.gram(&x)?,
        Kernel::Cosine.gram(&sparse)?,
        Kernel::Cosine.matrix(&x, &sparse)?,
        Kernel::Cosine.matrix(&sparse, &x)?,
    ] {
        assert!((&actual - &expected).iter().all(|v| v.abs() < 1e-14));
    }
    Ok(())
}

#[test]
fn cosine_respects_strides_scales_and_disjoint_supports_across_blocks() -> Result<()> {
    use sklearn_rust::{Matrix, csr::CsrMatrix};

    let mut x = Matrix::from_shape_fn((67, 7), |(i, j)| match j {
        1 => 3.,
        5 => -4.,
        _ => (i + 1) as f64,
    })
    .slice_move(ndarray::s![.., 1..;2]);
    let y = array![[0., 0., 5.], [0., -7., 0.], [0., 0., 0.]].slice_move(ndarray::s![.., ..;-1]);
    // Include a stored zero and a trailing empty row.
    let sy = CsrMatrix::new((3, 3), vec![0, 2, 3, 3], vec![0, 1, 1], vec![5., 0., -7.])?;
    for (i, factor) in [(31, f64::from_bits(1)), (32, f64::MAX / 4.), (65, 0.)] {
        x.row_mut(i).assign(&array![3. * factor, 0., -4. * factor]);
    }
    let sx = Features::from(&x).to_csr()?;
    for a in [Features::from(&x), Features::from(&sx)] {
        for b in [Features::from(&y), Features::from(&sy)] {
            let k = Kernel::Cosine.matrix(a, b)?;
            let reverse = Kernel::Cosine.matrix(b, a)?;
            for i in 0..67 {
                let middle = if matches!(i, 31 | 32 | 65) {
                    0.
                } else {
                    (i + 1) as f64
                };
                let norm = middle.hypot(5.);
                let first = if i == 65 { 0. } else { 3. / norm };
                for (j, value) in [first, -middle / norm, 0.].into_iter().enumerate() {
                    assert!((k[[i, j]] - value).abs() < 1e-14);
                    assert!((reverse[[j, i]] - value).abs() < 1e-14);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn cosine_handles_tails_and_sparse_widths_larger_than_an_address_space() -> Result<()> {
    use sklearn_rust::{Matrix, csr::CsrMatrix};

    let query = array![[3., -4.], [0., 0.]];
    let mut right = Matrix::from_shape_fn((259, 2), |(i, j)| (i + j) as f64);
    right.row_mut(128).assign(&array![0., -f64::MAX]);
    right.row_mut(258).assign(&array![f64::from_bits(1), 0.]);
    let k = Kernel::Cosine.matrix(&query, &right)?;
    assert_eq!(k.row(1).sum(), 0.);
    for i in 0..259 {
        let v = i as f64;
        let expected = match i {
            128 => 0.8,
            258 => 0.6,
            _ => (-v - 4.) / (5. * v.hypot(v + 1.)),
        };
        assert!((k[[0, i]] - expected).abs() < 1e-14);
    }

    // A column index would overflow here. Compare stored coordinates only.
    let wide = CsrMatrix::new(
        (20, usize::MAX),
        (0..=20).collect(),
        (0..20).map(|i| usize::MAX - 1 - i % 2).collect(),
        vec![1.; 20],
    )?;
    let gram = Kernel::Cosine.gram(&wide)?;
    for ((i, j), &similarity) in gram.indexed_iter() {
        assert_eq!(similarity, f64::from(i % 2 == j % 2));
    }
    Ok(())
}
