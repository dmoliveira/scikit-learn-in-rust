use sklearn_rust::{
    Matrix, Result, array,
    csr::{CsrMatrix, Features},
    metrics::pairwise::Kernel,
};

#[test]
fn requested_order_and_repetitions_preserve_the_original_row_indices() -> Result<()> {
    let x = array![[3., 4.], [0., 0.], [-1., 0.]];
    let y = CsrMatrix::new(
        (3, 2),
        vec![0, 1, 2, 4],
        vec![0, 1, 0, 1],
        vec![1., 1., 3., 4.],
    )?;
    let edges = [(0, 1), (2, 0), (0, 1), (1, 2), (0, 0), (1, 0)];
    let scores = Kernel::Cosine.row_pairs(&x, &y, &edges)?;
    assert_eq!(scores, array![0.8, -1., 0.8, 0., 0.6, 0.]);
    // The swapped orientation has the same scores only if each pair is
    // reversed too; (0, 1) and (1, 0) aren't interchangeable here.
    let swapped = edges.map(|(i, j)| (j, i));
    assert_eq!(Kernel::Cosine.row_pairs(&y, &x, &swapped)?, scores);
    Ok(())
}

#[test]
fn row_pairs_match_full_cosine_on_all_layouts_and_extreme_scales() -> Result<()> {
    let tiny = f64::from_bits(1);
    let x = array![
        [3., 4., 0.],
        [0., 0., 0.],
        [-3e300, -4e300, 0.],
        [3. * tiny, 4. * tiny, 0.],
        [0., 0., 1.],
    ];
    // Reverse the physical column order for the dense path.
    let y = array![[0., 0., 1.], [0., 4., 3.], [0., 0., 0.], [-1., 0., 0.]]
        .slice_move(ndarray::s![.., ..;-1]);
    let sx = Features::from(&x).to_csr()?;
    let sy = Features::from(&y).to_csr()?;
    let edges = [(3, 1), (2, 1), (0, 0), (4, 3), (3, 1), (0, 2), (1, 0)];
    let expected = [1., -1., 0.6, -1., 1., 0., 0.];
    for a in [Features::from(&x), Features::from(&sx)] {
        for b in [Features::from(&y), Features::from(&sy)] {
            let k = Kernel::Cosine.matrix(a, b)?;
            let scores = Kernel::Cosine.row_pairs(a, b, &edges)?;
            assert_eq!(scores.len(), edges.len());
            for ((&(i, j), &value), expected) in edges.iter().zip(&scores).zip(expected) {
                assert!((value - expected).abs() <= 1e-14);
                assert!((value - k[[i, j]]).abs() <= 1e-14);
            }
        }
    }
    Ok(())
}

#[test]
fn row_pairs_validate_inputs_before_evaluating() -> Result<()> {
    let x = array![[1., 0.], [0., 1.]];
    let y = array![[1., 1.]];
    assert!(Kernel::Cosine.row_pairs(&x, &y, &[])?.is_empty());
    for bad in [[(0, 0), (2, 0)], [(0, 0), (0, 1)]] {
        assert!(Kernel::Cosine.row_pairs(&x, &y, &bad).is_err());
    }
    for bad in [array![[1.]], array![[1., f64::NAN]], Matrix::zeros((0, 2))] {
        assert!(Kernel::Cosine.row_pairs(&x, &bad, &[]).is_err());
    }
    for kernel in [Kernel::Linear, Kernel::Precomputed, Kernel::Rbf(1.)] {
        assert!(kernel.row_pairs(&x, &y, &[(0, 0)]).is_err());
    }
    Ok(())
}

#[test]
fn sparse_pairs_do_not_use_the_logical_column_count_for_storage() -> Result<()> {
    let x = CsrMatrix::new(
        (2, usize::MAX),
        vec![0, 2, 2],
        vec![0, usize::MAX - 1],
        vec![0., 1e300],
    )?;
    let y = CsrMatrix::new(
        (1, usize::MAX),
        vec![0, 1],
        vec![usize::MAX - 1],
        vec![-f64::from_bits(1)],
    )?;
    assert_eq!(
        Kernel::Cosine.row_pairs(&x, &y, &[(1, 0), (0, 0), (1, 0)])?,
        array![0., -1., 0.],
    );
    Ok(())
}
