use sklearn_rust::{cluster::*, decomposition::*, manifold::ClassicalMDS, *};

#[test]
fn dictionary_stopping_counts_updates_and_resets_patience() -> Result<()> {
    let x = array![[3.], [1.], [2.], [3.]];
    let initial = array![[1.]];
    let cfg = MiniBatchDictionaryLearning {
        n_components: 1,
        alpha: 0.5,
        batch_size: 1,
        epochs: 5,
        seed: 2,
    };
    let options = MiniBatchTraining {
        shuffle: false,
        ..Default::default()
    };
    let train = |tol, max_no_improvement| {
        cfg.fit_with_stopping(
            &x,
            Some(&initial),
            options,
            DictionaryStopping {
                tol,
                max_no_improvement,
            },
        )
    };
    let full = train(0., None)?;
    assert_eq!((full.steps, full.epochs), (20, 5));
    assert_eq!(
        full.coder.dictionary,
        cfg.fit_with_init(&x, &initial, false)?.dictionary
    );
    assert_eq!(train(1e-8, None)?.steps, 5);
    // Smoothed costs at steps 5..=9: 1.375, 1.175, 1.115, 1.167, 1.2086.
    let fit = train(0., Some(2))?;
    assert_eq!((fit.steps, fit.epochs), (9, 3));
    assert!(train(f64::NAN, None).is_err());
    Ok(())
}

#[test]
fn rounded_projection_rebuilds_sparse_centering() -> Result<()> {
    let x = array![[1., 2., 0.], [0., 1., 0.], [3., 4., 1.]];
    let q = array![[0., 0., 0.], [1., 0., -3.]];
    let sparse = csr::Features::from(&q).to_csr()?;
    let fit = PCA::new(2).fit_matrix(&x)?;
    let _ = fit.transform(&sparse)?;
    let rounded = fit.clone().into_f32_basis()?;
    let components = fit.components().mapv(|v| f64::from(v as f32));
    let center = fit.mean().mapv(|v| f64::from(v as f32));
    assert_eq!(rounded.components(), &components);
    assert_eq!(rounded.mean(), &center);
    let expected = (&q - &center).dot(&components.t());
    for scores in [rounded.transform(&q)?, rounded.transform(&sparse)?] {
        assert!((&scores - &expected).iter().all(|v| v.abs() < 1e-12));
    }
    let huge = PCA::new(1).fit_matrix(&array![[-1e25], [1e25]])?;
    assert!(huge.into_f32_basis().is_err());
    Ok(())
}

#[test]
fn identical_decimal_rows_have_zero_pca_variance() -> Result<()> {
    let x = Matrix::from_shape_fn((10, 2), |(_, j)| [1.1, -0.1][j]);
    let sparse = csr::Features::from(&x).to_csr()?;
    assert!(PCA::with_variance_ratio(0.9).fit_matrix(&x).is_err());
    let pca = PCA::new(1).with_whiten(true);
    for fit in [pca.fit_matrix(&x)?, pca.fit_matrix(&sparse)?] {
        assert_eq!(fit.mean(), &x.row(0));
        assert_eq!(fit.explained_variance()[0], 0.);
        assert!(fit.explained_variance_ratio()[0].is_nan());
        assert_eq!(fit.transform(&x)?, Matrix::zeros((10, 1)));
        assert_eq!(fit.transform(&sparse)?, Matrix::zeros((10, 1)));
    }
    Ok(())
}

#[test]
fn inverse_whitening_uses_the_forward_scale_even_at_zero_variance() -> Result<()> {
    let x = array![[10., -2.], [10., 0.], [10., 2.]];
    let fit = TruncatedSVD::new(1).fit_matrix(&x)?;
    assert_eq!(fit.explained_variance()[0], 0.);
    let raw = fit.inverse_transform(&fit.transform(&x)?)?;
    let z = fit.transform_with_whitening(&x, true)?;
    let decoded = fit.inverse_with_whitening(&z, true)?;
    assert!((decoded - raw).mapv(f64::abs).sum() < 1e-12);
    for scale in [1., f64::EPSILON, 1e-17, 1e-100] {
        let train = array![[-scale], [0.], [scale]];
        let pca = PCA::new(1).with_whiten(true).fit_matrix(&train)?;
        let recovered = pca.inverse_transform(&pca.transform(&train)?)?;
        assert!(((recovered - train) / scale).mapv(f64::abs).sum() < 1e-12);
    }
    Ok(())
}

#[test]
fn pca_variance_selection_and_whitening() -> Result<()> {
    let train = array![[7., 0.], [13., 0.], [10., 1.], [10., -1.]];
    let fit = PCA::with_variance_ratio(0.85)
        .with_whiten(true)
        .fit_matrix(&train)?;
    assert_eq!(fit.components().dim(), (1, 2));
    assert!((fit.explained_variance_ratio()[0] - 0.9).abs() < 1e-12);
    assert!((fit.noise_variance() - 2. / 3.).abs() < 1e-12);
    let z = fit.transform(&train)?;
    assert!((z.column(0).dot(&z.column(0)) - 3.).abs() < 1e-12);
    let test = array![[17., 4.]];
    let recon = fit.inverse_transform(&fit.transform(&test)?)?;
    assert!((recon - array![[17., 0.]]).mapv(f64::abs).sum() < 1e-12);
    assert!(PCA::new(3).fit_matrix(&train).is_err());
    assert!(fit.inverse_transform(&test).is_err());
    Ok(())
}

#[test]
fn uncentered_svd_follows_offset_not_centered_variation() -> Result<()> {
    let x = array![[10., -2.], [10., 0.], [10., 2.]];
    let csr = csr::Features::from(&x).to_csr()?;
    let pca = PCA::new(1).fit_matrix(&x)?;
    assert!((pca.components()[[0, 1]] - 1.).abs() < 1e-12);
    let svd = TruncatedSVD::new(1).fit_matrix(&csr)?;
    assert!((svd.components()[[0, 0]] - 1.).abs() < 1e-12);
    assert!(svd.explained_variance()[0] < 1e-20);
    assert!(
        (svd.transform(&csr)? - svd.transform(&x)?)
            .mapv(f64::abs)
            .sum()
            < 1e-12
    );
    assert!(
        (pca.transform(&csr)? - pca.transform(&x)?)
            .mapv(f64::abs)
            .sum()
            < 1e-12
    );
    Ok(())
}

#[test]
fn truncated_svd_checks_the_csr_range_workspace_before_allocating() -> Result<()> {
    let svd = TruncatedSVD::new(1);
    let rows = |width| csr::CsrMatrix::new((2, width), vec![0, 1, 2], vec![0, 1], vec![1., 2.]);
    let limit = isize::MAX as usize / size_of::<f64>();
    for width in [limit / 2 + 1, limit + 1, usize::MAX] {
        assert!(matches!(
            svd.fit_matrix(&rows(width)?),
            Err("truncated SVD workspace is too large")
        ));
    }
    let fit = svd.fit_matrix(&rows(3)?)?;
    assert!((fit.singular_values()[0] - 2.).abs() < 1e-12);
    assert!(
        (fit.transform(&rows(3)?)? - array![[0.], [2.]])
            .mapv(f64::abs)
            .sum()
            < 1e-12
    );
    Ok(())
}

#[test]
fn truncated_svd_can_trade_sparse_sketch_width_for_accuracy() -> Result<()> {
    let x = Matrix::from_shape_fn((48, 48), |(i, j)| if i == j { (48 - i) as f64 } else { 0. });
    let rows = csr::Features::from(&x).to_csr()?;
    let cfg = TruncatedSVD {
        n_components: 3,
        n_iter: 0,
        seed: 42,
    };
    let small = cfg.fit_matrix_with_oversamples(&rows, 0)?;
    let full = cfg.fit_matrix_with_oversamples(&rows, usize::MAX)?;
    assert!(full.singular_values()[0] - small.singular_values()[0] > 1.);
    assert!(
        (full.singular_values() - &array![48., 47., 46.])
            .mapv(f64::abs)
            .sum()
            < 1e-10
    );
    let default = cfg.fit_matrix(&rows)?;
    let ten = cfg.fit_matrix_with_oversamples(&rows, 10)?;
    assert_eq!(default.components(), ten.components());
    assert_eq!(default.singular_values(), ten.singular_values());
    assert_eq!(
        cfg.fit_matrix_with_oversamples(&x, 0)?.components(),
        cfg.fit_matrix(&x)?.components()
    );
    Ok(())
}

#[test]
fn centered_csr_pca_distinguishes_constants_zeros_and_unobserved_axes() -> Result<()> {
    let x = array![[9., 2., 0.], [9., 0., 5.], [9., -2., 0.], [9., 0., -5.]];
    let csr = csr::Features::from(&x).to_csr()?;
    let fit = PCA::auto().with_whiten(true).fit_matrix(&csr)?;
    assert_eq!(fit.mean(), &array![9., 0., 0.]);
    assert_eq!(fit.components(), &array![[0., 0., 1.], [0., 1., 0.]]);
    assert!((fit.explained_variance()[0] - 50. / 3.).abs() < 1e-12);
    assert!((fit.explained_variance_ratio().sum() - 1.).abs() < 1e-12);
    assert!(fit.noise_variance() < 1e-12);
    let z = fit.transform(&csr)?;
    assert!((z.t().dot(&z) - Matrix::eye(2) * 3.).mapv(f64::abs).sum() < 1e-12);
    assert!((fit.inverse_transform(&z)? - &x).mapv(f64::abs).sum() < 1e-12);
    for cfg in [PCA::new(0), PCA::new(3), PCA::with_variance_ratio(0.9)] {
        assert!(cfg.fit_matrix(&csr).is_err());
    }
    let zeros = csr::Features::from(&Matrix::zeros((4, 6))).to_csr()?;
    let constant = PCA::new(2).fit_matrix(&zeros)?;
    assert_eq!(constant.transform(&zeros)?, Matrix::zeros((4, 2)));
    assert!(
        constant
            .explained_variance_ratio()
            .iter()
            .all(|v| v.is_nan())
    );
    Ok(())
}

#[test]
fn sparse_pca_checks_the_workspace_width_and_component_count() -> Result<()> {
    let max_elements = isize::MAX as usize / size_of::<f64>();
    let rows = |width| {
        csr::CsrMatrix::new(
            (3, width),
            vec![0, 1, 2, 3],
            vec![0, 0, 0],
            vec![-1., 0., 1.],
        )
    };
    let pca = PCA::new(1);
    let control = rows(3)?;
    let fit = pca.fit_matrix(&control)?;
    assert!((fit.singular_values()[0] - 2_f64.sqrt()).abs() < 1e-15);
    assert_eq!(fit.transform(&control)?, array![[-1.], [0.], [1.]]);
    for (model, width) in [
        (pca, max_elements + 1),
        (pca, usize::MAX),
        (PCA::auto(), max_elements / 2 + 1),
    ] {
        assert_eq!(
            model.fit_matrix(&rows(width)?).err(),
            Some("CSR PCA workspace is too large")
        );
    }
    Ok(())
}

#[test]
fn sparse_pca_checks_tolerance_when_the_whole_basis_fits() -> Result<()> {
    let x = array![[1., 2.], [2., -1.], [3., 1.], [0., 4.]];
    let sparse = csr::Features::from(&x).to_csr()?;
    let pca = PCA::new(1);
    pca.fit_matrix(&sparse)?;
    let strict = pca.with_tolerance(1e-20);
    strict.fit_matrix(&x)?;
    assert_eq!(
        strict.fit_matrix(&sparse).err(),
        Some("sparse spectral eigensolver did not converge")
    );
    Ok(())
}

#[test]
fn sparse_pca_tolerance_controls_the_normalized_residual() -> Result<()> {
    let eigenvalues = Vector::from_iter((1..=128).rev().map(f64::from));
    let x = Matrix::from_shape_fn((256, 128), |(row, j)| {
        if row / 2 == j {
            let sign = if row % 2 == 0 { -1. } else { 1. };
            sign * eigenvalues[j].sqrt()
        } else {
            0.
        }
    });
    let sparse = csr::Features::from(&x).to_csr()?;
    let pca = PCA::new(1).with_seed(11);
    let default = pca.fit_matrix(&sparse)?;
    let explicit_default = pca.with_tolerance(0.).fit_matrix(&sparse)?;
    assert_eq!(default.components(), explicit_default.components());
    assert_eq!(
        default.singular_values(),
        explicit_default.singular_values()
    );
    let tolerance = 1e-4;
    let loose = pca.with_tolerance(tolerance).fit_matrix(&sparse)?;
    let scaled = &eigenvalues / eigenvalues.sum();
    let residual = |fit: &Projection| {
        let v = fit.components().row(0);
        let av = &v * &scaled;
        let remainder = &av - &(&v * v.dot(&av));
        remainder.dot(&remainder).sqrt()
    };
    let tight_residual = residual(&default);
    let loose_residual = residual(&loose);
    assert!(tight_residual < 1.1e-12, "{tight_residual}");
    assert!(loose_residual < tolerance && loose_residual > 10. * tight_residual);
    Ok(())
}

#[test]
fn centered_csr_pca_keeps_small_variations_on_fully_stored_columns() -> Result<()> {
    let x = array![[1., 4., 0.], [2., -1., 0.], [-1., -1., 2.], [-2., -2., -2.]];
    let mut shifted = x.clone();
    shifted.column_mut(0).mapv_inplace(|v| v + 1e12);
    let csr = csr::Features::from(&shifted).to_csr()?;
    let model = PCA::new(2);
    let expected = model.fit_matrix(&x)?.transform(&x)?;
    let query = array![[0., 3., 1.], [1e12 + 3., 1., 0.], [0., 0., 0.]];
    let sparse_query = csr::Features::from(&query).to_csr()?;
    for fit in [model.fit_matrix(&shifted)?, model.fit_matrix(&csr)?] {
        assert!((fit.transform(&shifted)? - &expected).mapv(f64::abs).sum() < 1e-10);
        assert!((fit.transform(&csr)? - &expected).mapv(f64::abs).sum() < 1e-10);
        let dense = fit.transform(&query)?;
        let sparse = fit.transform(&sparse_query)?;
        for (&a, &b) in dense.iter().zip(&sparse) {
            assert!((a - b).abs() <= 1e-12 * a.abs().max(1.), "{a} != {b}");
        }
    }
    Ok(())
}

#[test]
fn wide_csr_pca_lifts_the_row_subspace_back_to_feature_coordinates() -> Result<()> {
    let (n, p) = (128, 16_384);
    let x = csr::CsrMatrix::new(
        (n, p),
        (0..=n).map(|i| 2 * i).collect(),
        (0..n)
            .flat_map(|i| [0, if i % 2 == 0 { 7 } else { p - 1 }])
            .collect(),
        (0..n)
            .flat_map(|i| [100., [2., 3., -2., -3.][i % 4]])
            .collect(),
    )?;
    let fit = PCA::new(2).with_seed(183).fit_matrix(&x)?;
    assert_eq!(fit.components().dim(), (2, p));
    assert!((fit.components()[[0, p - 1]] - 1.).abs() < 1e-12);
    assert!((fit.components()[[1, 7]] - 1.).abs() < 1e-12);
    let query = csr::CsrMatrix::new((1, p), vec![0, 2], vec![7, p - 1], vec![-0.5, 1.5])?;
    assert!(
        (fit.transform(&query)? - array![[1.5, -0.5]])
            .mapv(f64::abs)
            .sum()
            < 1e-10
    );
    Ok(())
}

#[test]
fn sparse_pca_training_does_not_materialize_observations() -> Result<()> {
    // A dense copy would require 20 GB. Only three columns are stored.
    let n = 50_000;
    let mut offsets = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for i in 0..n {
        indices.extend([0, 1, 2]);
        values.extend([10., (i % 5) as f64, (i % 3) as f64]);
        offsets.push(indices.len());
    }
    let x = csr::CsrMatrix::new((n, n), offsets, indices, values)?;
    let fit = PCA::new(2).fit_matrix(&x)?;
    assert_eq!(fit.components().dim(), (2, n));
    assert!((fit.mean()[0] - 10.).abs() < 1e-12);
    assert!(fit.components().column(0).mapv(f64::abs).sum() < 1e-8);
    assert!((fit.explained_variance_ratio().sum() - 1.).abs() < 1e-8);
    Ok(())
}

#[test]
fn incremental_noise_includes_the_axis_added_by_a_one_row_batch() -> Result<()> {
    let first = array![[-2., 0.], [2., 0.]];
    for gap in [0., 3.] {
        let mut fit = IncrementalPCA::new(1).fit_matrix(&first)?;
        fit.partial_fit(&array![[0., gap]])?;
        let noise = gap * gap / 3.;
        assert!((fit.noise_variance() - noise).abs() < 1e-12);
        assert!((fit.explained_variance()[0] - 4.).abs() < 1e-12);
        assert!((fit.explained_variance_ratio()[0] - 4. / (4. + noise)).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn incremental_full_rank_captures_between_batch_variance() -> Result<()> {
    let mut state = IncrementalPCA::new(2).fit_matrix(&array![[10., 0.], [10., 1.], [10., 2.]])?;
    let query = array![[0., 0.], [10., 1.], [0., 2.]];
    let rows = csr::Features::from(&query).to_csr()?;
    let first = state.transform(&rows)?;
    assert!((&first - state.transform(&query)?).mapv(f64::abs).sum() < 1e-12);
    state.partial_fit(&array![[-10., 0.], [-10., 1.], [-10., 2.]])?;
    // Both batches have zero within-batch variance along the first feature.
    assert_eq!(state.n_samples_seen(), 6);
    assert!((state.var()[0] - 100.).abs() < 1e-12);
    assert!((state.explained_variance()[0] - 120.).abs() < 1e-10);
    assert!((state.explained_variance_ratio().sum() - 1.).abs() < 1e-12);
    // The axes have rotated and the large feature mean is gone. Queries
    // must see the new offsets, even if the old projection was already used.
    let second = state.transform(&rows)?;
    assert_ne!(first, second);
    assert!((&second - state.transform(&query)?).mapv(f64::abs).sum() < 1e-12);
    assert!(state.partial_fit(&array![[f64::NAN, 0.]]).is_err());
    assert_eq!(state.n_samples_seen(), 6);
    assert_eq!(state.transform(&rows)?, second);
    Ok(())
}

#[test]
fn shared_sparse_queries_agree_on_the_first_projection() -> Result<()> {
    let x = array![[1e10, 4., 0.], [1e10 + 1., 0., 3.], [1e10 - 1., 0., 0.]];
    let fit = PCA::new(2).fit_matrix(&x)?;
    let query = array![[1e10, 0., 0.], [1e10 + 2., 1., 3.]];
    let expected = fit.transform(&query)?;
    let rows = csr::Features::from(&query).to_csr()?;
    let barrier = std::sync::Barrier::new(4);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                barrier.wait();
                let scores = fit.transform(&rows).unwrap();
                assert!((&scores - &expected).mapv(f64::abs).sum() < 1e-12);
                assert_eq!(fit.transform(&rows).unwrap(), scores);
            });
        }
    });
    Ok(())
}

#[test]
fn recover_blocks_and_pairwise_distances() -> Result<()> {
    let x = array![
        [8., 9., 1., 1.],
        [9., 8., 1., 1.],
        [1., 1., 8., 9.],
        [1., 1., 9., 8.]
    ];
    for groups in [
        SpectralCoclustering(2).fit(&x)?,
        SpectralBiclustering(2, 2).fit(&x)?,
    ] {
        for y in [groups.column_labels, groups.row_labels] {
            assert_eq!(y[0], y[1]);
            assert_ne!(y[1], y[2]);
            assert_eq!(y[2], y[3]);
        }
    }
    let z = ClassicalMDS(1).fit_transform(&array![[0., 2., 5.], [2., 0., 3.], [5., 3., 0.]])?;
    assert!(((z[[0, 0]] - z[[2, 0]]).abs() - 5.).abs() < 1e-10);
    Ok(())
}

#[test]
fn constrained_mini_batch_updates_match_one_atom_solution() -> Result<()> {
    let cfg = MiniBatchDictionaryLearning {
        n_components: 1,
        alpha: 0.5,
        epochs: 1,
        seed: 12,
        batch_size: 4,
    };
    let x = array![[2., -3.], [-2., -1.], [1., -1.]];
    let d = array![[1., 0.]];
    for method in [DictionaryMethod::CoordinateDescent, DictionaryMethod::Lars] {
        for positive_code in [false, true] {
            for positive_dict in [false, true] {
                let opts = MiniBatchTraining {
                    method,
                    positive_code,
                    positive_dict,
                    shuffle: false,
                };
                let result = cfg.fit_with_options(&x, Some(&d), opts);
                if positive_code && method == DictionaryMethod::Lars {
                    assert!(result.is_err());
                    continue;
                }
                let z = array![1.5, if positive_code { 0. } else { -1.5 }, 0.5];
                let mut expected = z.dot(&x) / z.dot(&z);
                if positive_dict {
                    expected.mapv_inplace(|v| v.max(0.));
                }
                expected /= expected.dot(&expected).sqrt().max(1.);
                assert!(
                    (&result?.dictionary.row(0) - &expected)
                        .iter()
                        .all(|v| v.abs() < 1e-12)
                );
            }
        }
    }
    let unused = MiniBatchDictionaryLearning { alpha: 100., ..cfg };
    let opts = MiniBatchTraining {
        positive_dict: true,
        ..Default::default()
    };
    for initial in [None, Some(&d)] {
        assert!(
            unused
                .fit_with_options(&x, initial, opts)?
                .dictionary
                .iter()
                .all(|&v| v >= 0.)
        );
    }
    Ok(())
}

#[test]
fn coding_settings_reuse_the_trained_penalty_and_atoms() -> Result<()> {
    let coder = SparseCoder {
        dictionary: Matrix::eye(2),
        alpha: 0.5,
    };
    let x = array![[-2., 0.25], [1., -3.]];
    let mut opts = SparseCoding {
        algorithm: CodingAlgorithm::Threshold,
        split_sign: true,
        ..Default::default()
    };
    let codes = coder.transform_with(&x, opts)?;
    assert_eq!(codes, array![[0., 0., 1.5, 0.], [0.5, 0., 0., 2.5]]);
    let original = coder.transform(&x)?;
    assert_eq!(opts.inverse_transform(&codes, &coder.dictionary)?, original);
    opts.alpha = Some(0.);
    assert_eq!(
        opts.inverse_transform(&coder.transform_with(&x, opts)?, &coder.dictionary)?,
        x
    );
    assert_eq!(coder.transform(&x)?, original);
    Ok(())
}

#[test]
fn supplied_atoms_are_copied_before_the_first_batch() -> Result<()> {
    let x = array![[1., 2.], [3., 4.], [1., 1.], [2., 2.]];
    let cfg = MiniBatchDictionaryLearning {
        n_components: 1,
        alpha: 0.1,
        epochs: 1,
        seed: 42,
        batch_size: 4,
    };
    let d = array![[2., 0.], [0., 1.]];
    let fit = cfg.fit_with_init(&x, &d, false)?;
    let code = array![1.9, 5.9, 1.9, 3.9] / 4.;
    let mut want = code.dot(&x) / code.dot(&code);
    want /= want.dot(&want).sqrt().max(1.);
    assert!(
        (&fit.dictionary.row(0) - &want)
            .iter()
            .all(|v| v.abs() < 1e-12)
    );
    assert_eq!(d, array![[2., 0.], [0., 1.]]);
    let wide = MiniBatchDictionaryLearning {
        n_components: 5,
        ..cfg
    };
    let mut padded = Matrix::zeros((5, 2));
    padded.row_mut(0).assign(&d.row(0));
    let short = wide.fit_with_init(&x, &array![[2., 0.]], false)?;
    assert_eq!(
        short.dictionary,
        wide.fit_with_init(&x, &padded, false)?.dictionary
    );
    assert!(short.dictionary.rows().into_iter().all(|a| a.dot(&a) > 0.));
    for bad in [
        Matrix::zeros((0, 2)),
        array![[1.]],
        array![[f64::NAN, 0.]],
        array![[f64::MAX, 1.]],
    ] {
        assert!(cfg.fit_with_init(&x, &bad, true).is_err());
    }
    Ok(())
}

#[test]
fn ordered_batches_repeat_input_order_after_seeded_initialization() -> Result<()> {
    let x = array![[2., 1.], [1., -1.], [3., 0.], [1., 3.], [-2., 1.]];
    let cfg = MiniBatchDictionaryLearning {
        n_components: 1,
        alpha: 0.1,
        epochs: 3,
        seed: 5,
        batch_size: 2,
    };
    // With no active codes the normalized initial atom is never updated.
    let init = MiniBatchDictionaryLearning { alpha: 100., ..cfg };
    let mut atom = init.fit(&x)?.dictionary.row(0).to_owned();
    assert_eq!(atom, init.fit_with_shuffle(&x, false)?.dictionary.row(0));
    let mut numerator = Vector::zeros(x.ncols());
    let mut denominator = 0.;
    for _ in 0..cfg.epochs {
        for batch in x.axis_chunks_iter(Axis(0), cfg.batch_size) {
            for row in batch.rows() {
                let dot = row.dot(&atom);
                let code = dot.signum() * (dot.abs() - cfg.alpha).max(0.) / atom.dot(&atom);
                numerator.scaled_add(code, &row);
                denominator += code * code;
            }
            if denominator > 0. {
                atom = &numerator / denominator;
                atom /= atom.dot(&atom).sqrt().max(1.);
            }
        }
    }
    let ordered = cfg.fit_with_shuffle(&x, false)?;
    assert!(
        (&atom - &ordered.dictionary.row(0))
            .iter()
            .all(|v| v.abs() < 1e-12)
    );
    assert_eq!(
        cfg.fit(&x)?.dictionary,
        cfg.fit_with_shuffle(&x, true)?.dictionary
    );
    assert_ne!(cfg.fit(&x)?.dictionary, ordered.dictionary);
    Ok(())
}

#[test]
fn sparse_pca_stops_on_feature_batches_and_encodes_the_final_axes() -> Result<()> {
    let x = array![[1., 2., 3.], [3., -1., 1.], [0., 1., -3.], [2., 3., 4.]];
    let cfg = MiniBatchSparsePCA(MiniBatchDictionaryLearning {
        n_components: 2,
        alpha: 0.1,
        epochs: 7,
        seed: 7,
        batch_size: 3,
    });
    let method = DictionaryMethod::CoordinateDescent;
    let (early, epochs) = cfg.fit_with_stopping(
        &x,
        0.25,
        false,
        method,
        DictionaryStopping {
            tol: 0.,
            max_no_improvement: Some(0),
        },
    )?;
    assert_eq!(epochs, 2);
    let fixed = MiniBatchSparsePCA(MiniBatchDictionaryLearning { epochs: 2, ..cfg.0 })
        .fit_with_method(&x, 0.25, false, method)?;
    assert_eq!(early.components(), fixed.components());
    let query = array![[2., 1., -1.], [0., 0., 3.]];
    assert_eq!(early.transform(&query)?, fixed.transform(&query)?);
    assert_eq!(
        cfg.fit_with_stopping(&x, 0.25, false, method, Default::default())?
            .1,
        7
    );
    Ok(())
}

#[test]
fn rounded_sparse_basis_rebuilds_the_ridge_encoder() -> Result<()> {
    let x = array![[1., 2., 3.], [3., -1., 1.], [0., 1., -3.]];
    let cfg = MiniBatchSparsePCA(MiniBatchDictionaryLearning {
        n_components: 2,
        alpha: 0.1,
        epochs: 2,
        seed: 7,
        batch_size: 2,
    });
    let original = cfg.fit_with_ridge(&x, 0.25)?;
    assert!(original.clone().into_f32_basis(f64::NAN).is_err());
    let fit = original.clone().into_f32_basis(0.25)?;
    assert_eq!(
        fit.components(),
        &original.components().mapv(|v| f64::from(v as f32))
    );
    assert_eq!(fit.mean(), &original.mean().mapv(|v| f64::from(v as f32)));
    let scores = fit.transform(&x)?;
    let residual = fit.inverse_transform(&scores)? - &x;
    let gradient = residual.dot(&fit.components().t()) + 0.25 * &scores;
    assert!(gradient.iter().all(|v| v.abs() < 1e-12));
    Ok(())
}

#[test]
fn mini_batch_ridge_changes_scores_but_keeps_loadings() -> Result<()> {
    let x = array![[2., 0.], [0., 1.], [-2., 0.], [0., -1.]];
    let q = array![[0., 3.], [-1., 0.], [0., 0.]];
    let sparse = csr::Features::from(&q).to_csr()?;
    let cfg = MiniBatchSparsePCA(MiniBatchDictionaryLearning {
        n_components: 2,
        alpha: 0.1,
        epochs: 3,
        seed: 1,
        batch_size: 2,
    });
    let axes = cfg.fit(&x)?;
    let cd = cfg.fit_with_method(&x, 0.01, true, DictionaryMethod::CoordinateDescent)?;
    assert_eq!(cd.components(), &axes.components);
    let lars = cfg.fit_with_method(&x, 0.01, true, DictionaryMethod::Lars)?;
    assert!(
        (lars.components() - &axes.components)
            .iter()
            .all(|v| v.abs() < 1e-12)
    );
    assert!(
        (lars.transform(&q)? - axes.transform(&q)?)
            .iter()
            .all(|v| v.abs() < 1e-12)
    );
    assert_eq!(
        cfg.fit_with_ridge(&x, 0.01)?.transform(&q)?,
        axes.transform(&q)?
    );
    for ridge in [0., 0.01, 2.] {
        let fit = cfg.fit_with_ridge(&x, ridge)?;
        assert_eq!(fit.components(), &axes.components);
        let scores = fit.transform(&sparse)?;
        let residual = fit.inverse_transform(&scores)? - &q;
        let gradient = residual.dot(&axes.components.t()) + ridge * &scores;
        assert!(gradient.iter().all(|v| v.abs() < 1e-12));
        assert!(fit.errors.is_empty());
    }
    for bad in [-1., f64::NAN, f64::INFINITY] {
        assert!(cfg.fit_with_ridge(&x, bad).is_err());
    }
    Ok(())
}

#[test]
fn sparse_codes_shrink_and_learn() -> Result<()> {
    let x = array![[2., 0.], [0., 1.], [-2., 0.], [0., -1.]];
    let sparse = SparseCoder {
        dictionary: Matrix::eye(2),
        alpha: 0.5,
    };
    assert_eq!(sparse.transform(&x)?.row(0), array![1.5, 0.]);
    let opts = MiniBatchDictionaryLearning {
        n_components: 2,
        alpha: 0.1,
        epochs: 3,
        seed: 1,
        batch_size: 2,
    };
    let model = opts.fit(&x)?;
    let recon = model.transform(&x)?.dot(&model.dictionary);
    assert!((&recon - &x).mapv(|v| v * v).sum() < 9.);
    let projected = MiniBatchSparsePCA(opts).fit(&x)?.transform(&x)?;
    assert!(projected.mapv(f64::abs).sum() > 1.);
    Ok(())
}
