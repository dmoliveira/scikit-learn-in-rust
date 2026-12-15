use sklearn_rust::{cluster::*, decomposition::*, manifold::ClassicalMDS, *};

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
fn sparse_pca_centers_shifted_rows_and_whitens() -> Result<()> {
    let x = array![[10., -2., 0.], [10., 0., 1.], [10., 2., 0.], [10., 0., -1.]];
    let csr = csr::Features::from(&x).to_csr()?;
    for whiten in [false, true] {
        let sparse = PCA::new(2).with_whiten(whiten).fit_matrix(&csr)?;
        let dense = PCA::new(2).with_whiten(whiten).fit_matrix(&x)?;
        assert!((sparse.mean() - dense.mean()).mapv(f64::abs).sum() < 1e-12);
        assert!(
            (sparse.explained_variance() - dense.explained_variance())
                .mapv(f64::abs)
                .sum()
                < 1e-10
        );
        let query = array![[17., 4., 2.], [-3., 1., 5.]];
        assert!(
            (sparse.transform(&query)? - dense.transform(&query)?)
                .mapv(f64::abs)
                .sum()
                < 1e-9
        );
        assert!(
            (sparse.inverse_transform(&sparse.transform(&csr)?)? - &x)
                .mapv(f64::abs)
                .sum()
                < 1e-9
        );
    }
    assert!(PCA::new(3).fit_matrix(&csr).is_err());
    assert_eq!(PCA::auto().fit_matrix(&csr)?.components().nrows(), 2);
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
fn incremental_full_rank_captures_between_batch_variance() -> Result<()> {
    let mut state = IncrementalPCA::new(2).fit_matrix(&array![[10., 0.], [10., 1.], [10., 2.]])?;
    state.partial_fit(&array![[-10., 0.], [-10., 1.], [-10., 2.]])?;
    // Both batches have zero within-batch variance along the first feature.
    assert_eq!(state.n_samples_seen(), 6);
    assert!((state.var()[0] - 100.).abs() < 1e-12);
    assert!((state.explained_variance()[0] - 120.).abs() < 1e-10);
    assert!((state.explained_variance_ratio().sum() - 1.).abs() < 1e-12);
    assert!(state.partial_fit(&array![[f64::NAN, 0.]]).is_err());
    assert_eq!(state.n_samples_seen(), 6);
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
