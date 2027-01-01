use sklearn_rust::{Matrix, Result, array, covariance::*};

#[test]
fn robust_half_interval_and_reweighted_distance() -> Result<()> {
    let x = array![[0.], [0.25], [0.32], [0.37], [0.49], [1.], [2.], [6.]];
    let fit = EllipticEnvelope::new().fit(&x)?;
    assert_eq!(fit.raw_location, array![0.5]);
    assert!((fit.raw_covariance[[0, 0]] - 0.026584).abs() < 1e-12);
    assert!((fit.location()[0] - 0.405).abs() < 1e-12);
    assert_eq!(
        fit.support,
        array![true, true, true, true, true, true, false, false]
    );
    assert_eq!(fit.predict(&array![[0.3], [8.]])?, array![1, -1]);
    assert_eq!(fit.predict(&x)?, EllipticEnvelope::new().fit_predict(&x)?);
    assert!(MinCovDet::new().fit(&Matrix::zeros((8, 2))).is_err());
    Ok(())
}

#[test]
fn graphical_eps_preserves_legacy_fits_and_validates_before_selection() -> Result<()> {
    let x = array![[1., 2.], [3., 4.], [2., 1.], [4., 0.], [0., 2.], [3., 2.]];
    let s = array![[1., 0.5], [0.5, 1.]];
    let cfg = GraphicalLasso::new(0.1);
    let cv = GraphicalLassoCV::default();
    assert_eq!(cfg.fit(&x)?.costs, cfg.fit_with_eps(&x, 0.)?.costs);
    assert_eq!(
        cfg.fit_covariance(&s)?.costs,
        cfg.fit_covariance_with_eps(&s, 0.)?.costs
    );
    for bad in [-1., f64::NAN, f64::INFINITY] {
        assert!(cfg.fit_with_eps(&x, bad).is_err());
        assert!(cfg.fit_covariance_with_eps(&s, bad).is_err());
        assert!(cv.fit_with_eps(&x, bad).is_err());
    }
    Ok(())
}

#[test]
fn graphical_lasso_satisfies_stationarity_and_keeps_diagonal() -> Result<()> {
    let s = array![[1., 0.8, 0.1], [0.8, 1., -0.05], [0.1, -0.05, 2.]];
    let fit = GraphicalLasso::new(0.2).fit_covariance(&s)?;
    assert!(fit.converged);
    let w = fit.covariance();
    let theta = fit.get_precision()?;
    assert_eq!(w.diag(), s.diag());
    assert!((w[[0, 1]] - 0.6).abs() < 1e-12);
    assert_eq!(theta[[0, 2]], 0.);
    assert!((w.dot(&theta) - Matrix::eye(3)).mapv(f64::abs).sum() < 1e-10);
    for ((i, j), &t) in theta.indexed_iter() {
        if i == j {
            continue;
        }
        let diff = w[[i, j]] - s[[i, j]];
        if t == 0. {
            assert!(diff.abs() <= 0.2);
        } else {
            assert!((diff - 0.2 * t.signum()).abs() < 1e-12);
        }
    }
    assert!(GraphicalLasso::new(-1.).fit_covariance(&s).is_err());
    assert!(
        GraphicalLasso::new(0.)
            .fit_covariance(&array![[1., 1.], [1., 1.]])
            .is_err()
    );
    Ok(())
}

#[test]
fn shifted_shards_recover_ledoit_wolf_fourth_moment() -> Result<()> {
    let x = array![[0., 1.], [2., 4.], [3., 6.], [5., 8.]];
    let mut shards = CovarianceStats::from_batch(&array![[0., 1.]], false)?;
    shards.partial_fit(&array![[2., 4.], [3., 6.]])?;
    shards.merge(&CovarianceStats::from_batch(&array![[5., 8.]], false)?)?;
    let batch = LedoitWolf::new().fit(&x)?;
    let fit = shards.estimate(Shrinkage::LedoitWolf, false)?;
    assert_eq!(shards.n_samples(), 4);
    assert_eq!(fit.location(), &array![2.5, 4.75]);
    assert!((fit.shrinkage() - 0.3939989570379879).abs() < 1e-14);
    assert!(fit.error_norm(batch.covariance(), ErrorNorm::Spectral, false, false)? < 1e-12);
    assert!((fit.score(&x)? + 3.8471406970054858).abs() < 1e-12);
    assert!((OAS::new().fit(&x)?.shrinkage() - 0.8084720606522524).abs() < 1e-14);
    assert!(
        shards
            .merge(&CovarianceStats::from_batch(&x, true)?)
            .is_err()
    );
    assert!(shards.partial_fit(&array![[1.]]).is_err());
    assert_eq!(shards.n_samples(), 4);
    Ok(())
}

#[test]
fn singular_data_uses_pseudoinverse_and_shrinkage_preserves_trace() -> Result<()> {
    let x = array![[0., 0.], [1., 2.], [2., 4.]];
    let model = EmpiricalCovariance::new().fit(&x)?;
    let cov = model.covariance();
    let recovered = cov.dot(&model.get_precision()?).dot(cov);
    assert!((&recovered - cov).mapv(f64::abs).sum() < 1e-12);
    assert_eq!(model.score(&x)?, f64::NEG_INFINITY);
    assert!((model.mahalanobis(&x)?[0] - 1.5).abs() < 1e-12);
    let isotropic = ShrunkCovariance::new(1.).fit(&x)?;
    assert!(isotropic.score(&x)?.is_finite());
    assert_eq!(
        *isotropic.covariance(),
        Matrix::eye(2) * (cov.diag().sum() / 2.)
    );
    assert!(ShrunkCovariance::new(f64::NAN).fit(&x).is_err());
    assert!(LedoitWolf::new().fit(&Matrix::zeros((1, 0))).is_err());
    Ok(())
}
