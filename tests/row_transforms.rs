use sklearn_rust::{
    Result, array,
    csr::CsrMatrix,
    preprocessing::{Binarizer, Norm, Normalizer},
};

#[test]
fn sparse_length_ignores_the_width_but_keeps_stored_zeros() -> Result<()> {
    // Even a single dense row would exceed the address space. Directly
    // squaring the two nonzero rows would overflow and underflow.
    let last = usize::MAX - 1;
    let offsets = vec![0, 0, 3, 4, 6, 6];
    let indices = vec![0, 1, last, last, 17, last];
    let input = CsrMatrix::new(
        (5, usize::MAX),
        offsets.clone(),
        indices.clone(),
        vec![-3e300, -0., 4e300, -0., -3e-300, 4e-300],
    )?;
    for (norm, divisor) in [(Norm::L1, 7.), (Norm::L2, 5.), (Norm::Max, 4.)] {
        let out = Normalizer(norm).transform_sparse(&input);
        assert_eq!(out.shape(), input.shape());
        let (rows, cols, values) = out.into_parts();
        assert_eq!(rows, offsets);
        assert_eq!(cols, indices);
        for (negative, positive) in [(0, 2), (4, 5)] {
            assert!((values[negative] + 3. / divisor).abs() < 1e-15);
            assert!((values[positive] - 4. / divisor).abs() < 1e-15);
        }
        for i in [1, 3] {
            assert_eq!(values[i].to_bits(), (-0_f64).to_bits());
        }
    }
    assert_eq!(input.row(1).next(), Some((0, -3e300)));
    Ok(())
}

#[test]
fn binarizing_removes_ties_and_can_empty_a_whole_row() -> Result<()> {
    let x = CsrMatrix::new(
        (5, 5),
        vec![0, 2, 2, 4, 7, 7],
        vec![1, 4, 2, 3, 0, 2, 4],
        vec![3., -0., -2., 0., 3_f64.next_up(), 3_f64.next_down(), 4.],
    )?;
    let rule = Binarizer(3.);
    let out = rule.transform_sparse(&x)?;
    assert_eq!(out.to_dense(), rule.transform(&x.to_dense())?);
    assert_eq!(
        out.into_parts(),
        (vec![0, 0, 0, 0, 2, 2], vec![0, 4], vec![1., 1.])
    );
    assert_eq!(Binarizer(-0.).transform_sparse(&x)?.nnz(), 4);
    for t in [
        -f64::from_bits(1),
        f64::NEG_INFINITY,
        f64::NAN,
        f64::INFINITY,
    ] {
        assert!(Binarizer(t).transform_sparse(&x).is_err());
    }
    assert_eq!(
        Binarizer(-1.).transform(&array![[-1., 0.]])?,
        array![[0., 1.]]
    );
    Ok(())
}
