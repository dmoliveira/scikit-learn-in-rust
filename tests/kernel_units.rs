use sklearn_rust::{
    Matrix, Result, array, csr::Features, kernel_approximation::AdditiveChi2Sampler,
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
