use sklearn_rust::{
    Axis, Matrix, Result, array,
    csr::Features,
    decomposition::{FastICA, IcaAlgorithm, IcaContrast, IcaSolver, IcaWhiten, PCA},
};

fn mixture() -> (Matrix, Matrix) {
    // A full factorial design makes the two discrete sources independent
    // even in this finite sample. Three sensors observe different mixtures.
    let mut sources = Matrix::from_shape_fn((246, 2), |(i, j)| {
        if j == 0 {
            (i % 41) as f64 - 20.
        } else if i / 41 < 3 {
            -1.
        } else {
            1.
        }
    });
    sources /= &sources.std_axis(Axis(0), 0.);
    let x = sources.dot(&array![[1., -2., 0.5], [3., 0.4, 1.1]]) + &array![6., -1., 3.];
    (x, sources)
}

fn close(a: &Matrix, b: &Matrix, tol: f64) {
    let worst = (a - b).iter().fold(0_f64, |s, v| s.max(v.abs()));
    assert!(worst < tol, "max difference = {worst:e}");
}

#[test]
fn rounded_maps_drive_dense_and_sparse_source_recovery() -> Result<()> {
    let (x, _) = mixture();
    let original = FastICA::new(2).fit(&x)?;
    let round = |v: f64| f64::from(v as f32);
    let center = original.mean().mapv(round);
    let components = original.components().mapv(round);
    let mixing = original.mixing().mapv(round);
    let expected = (&x - &center).dot(&components.t());
    let fit = original.into_f32_maps()?;
    close(&fit.transform(&x)?, &expected, 1e-12);
    close(
        &fit.transform(&Features::from(&x).to_csr()?)?,
        &expected,
        1e-12,
    );
    close(
        &fit.inverse_transform(&expected)?,
        &(expected.dot(&mixing.t()) + &center),
        1e-12,
    );
    Ok(())
}

#[test]
fn independent_sources_recovered_up_to_permutation_and_sign() -> Result<()> {
    let (x, truth) = mixture();
    for algorithm in [IcaAlgorithm::Parallel, IcaAlgorithm::Deflation] {
        for contrast in [
            IcaContrast::LogCosh(1.4),
            IcaContrast::Cube,
            IcaContrast::Exp,
        ] {
            let fit = FastICA {
                algorithm,
                contrast,
                tol: 1e-10,
                ..Default::default()
            }
            .fit(&x)?;
            assert!(fit.converged);
            let z = fit.transform(&x)?;
            assert_eq!(z.dim(), (246, 2));
            let white = (&x - fit.mean()).dot(&fit.whitening().unwrap().t());
            close(&white.t().dot(&white), &Matrix::eye(2), 1e-10);
            let association = truth.t().dot(&z) / x.nrows() as f64;
            for row in association.rows() {
                assert!(row.iter().any(|v| v.abs() > 0.99999), "{association}");
            }
            close(&(z.t().dot(&z) / 246.), &Matrix::eye(2), 1e-10);
            close(&fit.inverse_transform(&z)?, &x, 1e-10);
            close(&fit.components().dot(fit.mixing()), &Matrix::eye(2), 1e-10);
            close(&fit.transform(&Features::from(&x).to_csr()?)?, &z, 1e-10);
        }
    }
    Ok(())
}

#[test]
fn truncated_ica_and_pca_project_onto_the_same_subspace() -> Result<()> {
    let (x, _) = mixture();
    let query = array![[12., 0., -3.], [1., 2., 4.]];
    let pca = PCA::new(2).fit_matrix(&x)?;
    let projection = pca.inverse_transform(&pca.transform(&query)?)?;
    for solver in [IcaSolver::Svd, IcaSolver::Eigh] {
        let cfg = FastICA {
            solver,
            whiten: IcaWhiten::ArbitraryVariance,
            ..FastICA::new(2)
        };
        let fit = cfg.fit_with_init(&x, Some(&array![[1., 2.], [-1., 0.5]]))?;
        let z = fit.transform(&x)?;
        close(&z.t().dot(&z), &Matrix::eye(2), 1e-11);
        close(
            &fit.inverse_transform(&fit.transform(&query)?)?,
            &projection,
            1e-10,
        );
        let whitened = z * (x.nrows() as f64).sqrt();
        let raw = FastICA {
            whiten: IcaWhiten::None,
            ..cfg
        }
        .fit(&whitened)?;
        assert!(raw.whitening().is_none());
        close(
            &raw.inverse_transform(&raw.transform(&whitened)?)?,
            &whitened,
            1e-10,
        );
    }
    Ok(())
}

#[test]
fn reject_null_directions_and_report_iteration_limit() -> Result<()> {
    let (x, _) = mixture();
    assert!(FastICA::new(3).fit(&x).is_err());
    assert!(FastICA::default().fit(&Matrix::ones((11, 2))).is_err());
    assert!(
        FastICA::new(2)
            .fit_with_init(&x, Some(&Matrix::eye(3)))
            .is_err()
    );
    let fit = FastICA {
        tol: 0.,
        max_iter: 1,
        ..FastICA::new(2)
    }
    .fit(&x)?;
    assert!(!fit.converged);
    assert_eq!(fit.n_iter, 1);
    assert!(fit.transform(&Matrix::zeros((2, 2))).is_err());
    Ok(())
}
