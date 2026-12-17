use sklearn_rust::{
    Matrix, Result, Vector, array,
    csr::Features,
    kernel_approximation::{
        AdditiveChi2Sampler, PolynomialCountSketch, RBFSampler, SkewedChi2Sampler,
    },
};

#[test]
fn histogram_bands_keep_representable_amplitudes() -> Result<()> {
    let tiny = f64::from_bits(1);
    let x = array![[0., tiny, 1., f64::MAX]];
    for interval in [tiny, 0.4, 1., 331., f64::MAX] {
        let map = AdditiveChi2Sampler { steps: 3, interval };
        let dense = map.transform(&x)?;
        assert!(dense.iter().all(|v| v.is_finite()));
        assert_eq!(
            dense,
            map.transform_sparse(&Features::from(&x).to_csr()?)?
                .to_dense()
        );
        for j in 1..4 {
            let root = interval.sqrt() * x[[0, j]].sqrt();
            assert!((dense[[0, j]] - root).abs() <= 3. * f64::EPSILON * root);
        }
        if interval == 331. {
            // Here cosh(331π) overflows, but the first harmonic is nonzero.
            assert!(dense[[0, 6]] > 0.);
            assert!(dense[[0, 7]].hypot(dense[[0, 11]]) > 0.);
        }
    }
    Ok(())
}

#[test]
fn histogram_rejects_unaddressable_expansions() -> Result<()> {
    let map = AdditiveChi2Sampler {
        steps: isize::MAX as usize / 4,
        interval: 0.5,
    };
    let x = Matrix::ones((3, 1));
    assert!(map.transform(&x).is_err());
    assert!(map.transform_sparse(&Features::from(&x).to_csr()?).is_err());
    Ok(())
}

#[test]
fn inferred_radial_frequencies_survive_a_change_of_units() -> Result<()> {
    let base = array![[-1., 0.], [0., 1.]];
    let cfg = RBFSampler {
        gamma: None,
        components: 9,
        seed: 37,
    };
    let reference = cfg.fit(&base)?.transform(&base)?;
    for scale in [1e-150, 1e154, 1e240, f64::MAX] {
        let x = &base * scale;
        let csr = Features::from(&x).to_csr()?;
        for input in [Features::from(&x), Features::from(&csr)] {
            let fit = cfg.fit(input)?;
            assert_eq!(fit.gamma, Some(1. / scale / scale));
            let diff = fit.transform(input)? - &reference;
            assert!(diff.iter().all(|d| d.abs() < 1e-14));
        }
    }
    // A nonconstant sample with an unrepresentably large gamma is
    // distinct from the constant fallback.
    assert!(cfg.fit(&(&base * 1e-200)).is_err());
    Ok(())
}

#[test]
fn finite_shifted_logs_and_checked_fourier_projections() -> Result<()> {
    let x = array![[0., f64::MAX]];
    let fit = SkewedChi2Sampler {
        skew: f64::MAX,
        components: 13,
        seed: 17,
    }
    .fit(&x)?;
    let dense = fit.transform(&x)?;
    let sparse = fit.transform(&Features::from(&x).to_csr()?)?;
    assert!((dense - sparse).iter().all(|v| v.abs() < 1e-12));
    let mut radial = RBFSampler {
        gamma: Some(f64::MAX),
        ..Default::default()
    }
    .fit(&x)?;
    assert!(radial.transform(&x).is_err());
    assert!(radial.transform(&(&x * 1e-308)).is_ok());
    radial.offsets = Vector::zeros(1);
    assert!(radial.transform(&x).is_err());
    Ok(())
}

#[test]
fn signed_hash_collisions_retain_small_features_and_the_bias() -> Result<()> {
    let big = f64::MAX;
    let x = array![
        [big, big, 3., -big, -big, 1.],
        [1e40, 0., 4., -1e40, 0., 0.]
    ];
    for degree in 1..=3 {
        let mut fit = PolynomialCountSketch {
            gamma: 4.,
            coef0: 9.,
            components: 4,
            degree,
            seed: 17,
        }
        .fit(&x)?;
        fit.indices.fill(1);
        fit.signs.fill(1.);
        fit.signs.column_mut(5).fill(-1.);
        let mut expected = Matrix::zeros((2, 4));
        expected[[0, degree]] = 7_f64.powi(degree as i32);
        expected[[1, degree]] = 11_f64.powi(degree as i32);
        assert_eq!(fit.transform(&x)?, expected);
        assert_eq!(fit.transform(&Features::from(&x).to_csr()?)?, expected);
        fit.indices[[0, 0]] = 4;
        assert!(fit.transform(&x).is_err());
        fit.indices[[0, 0]] = 1;
        fit.signs[[0, 2]] = 0.;
        assert!(fit.transform(&x).is_err());
    }
    Ok(())
}

#[test]
fn polynomial_inverse_normalization_keeps_a_large_finite_bucket() -> Result<()> {
    let x = array![[1e154]];
    let fit = PolynomialCountSketch {
        gamma: 1.,
        coef0: 0.,
        components: 8,
        degree: 2,
        seed: 19,
    }
    .fit(&x)?;
    let bucket = fit.indices.sum() % 8;
    let expected = fit.signs.product() * 1e308;
    let z = fit.transform(&x)?;
    assert!((z[[0, bucket]] / expected - 1.).abs() < 1e-14);
    Ok(())
}
