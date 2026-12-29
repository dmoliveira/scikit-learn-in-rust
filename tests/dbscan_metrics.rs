use sklearn_rust::{
    Matrix, Result, array,
    cluster::{DBSCAN, DistanceMetric::*},
    csr::{CsrMatrix, Features},
};

#[test]
fn the_same_signed_weights_can_inhibit_a_core_only_inside_the_chosen_radius() -> Result<()> {
    let x = array![[0., 0.], [3., 4.], [6., 8.], [30., 40.]];
    let csr = Features::from(&x).to_csr()?;
    let w = array![3., 1., -2., 4.];
    let rule = DBSCAN::new(5.).with_min_samples(3);
    for rows in [Features::from(&x), (&csr).into()] {
        let plain = rule.partition(rows, Some(&w))?;
        assert_eq!(plain.core_sample_indices, [0, 3]);
        assert_eq!(plain.labels, array![0, 0, -1, 1]);
        for metric in [Euclidean, Minkowski(2.), Minkowski(3.)] {
            let fit = rule.partition_with_metric(rows, metric, Some(&w))?;
            assert_eq!(fit.labels, plain.labels);
            assert_eq!(fit.core_sample_indices, plain.core_sample_indices);
            assert_eq!(fit.n_clusters, 2);
        }
        // The first pair is 7 apart in L1 and 25 in squared units.
        for (metric, edge) in [
            (Manhattan, 7_f64),
            (Minkowski(1.), 7.),
            (SquaredEuclidean, 25.),
        ] {
            let at = DBSCAN::new(edge).with_min_samples(3);
            let fit = at.partition_with_metric(rows, metric, Some(&w))?;
            assert_eq!(fit.labels, plain.labels);
            let outside = DBSCAN::new(edge.next_down()).with_min_samples(3);
            let fit = outside.partition_with_metric(rows, metric, Some(&w))?;
            assert_eq!(fit.core_sample_indices, [0, 3]);
            assert_eq!(fit.labels, array![0, -1, -1, 1]);
        }
    }
    Ok(())
}

#[test]
fn cosine_uses_direction_and_counts_self_even_for_empty_rows() -> Result<()> {
    let tiny = f64::from_bits(1);
    let x = array![
        [0., 0.],
        [0., 0.],
        [tiny, tiny],
        [f64::MAX, f64::MAX],
        [-tiny, -tiny],
        [-1., -1.],
        [1., -1.]
    ];
    let csr = Features::from(&x).to_csr()?;
    for rows in [Features::from(&x), (&csr).into()] {
        let fit = DBSCAN::new(0.1)
            .with_min_samples(2)
            .partition_with_metric(rows, Cosine, None)?;
        assert_eq!(fit.core_sample_indices, [2, 3, 4, 5]);
        assert_eq!(fit.labels, array![-1, -1, 0, 0, 1, 1, -1]);
        let signed = array![1., 1., 0., 0., 0., 0., 0.];
        let at = DBSCAN::new(1.).with_min_samples(2).partition_with_metric(
            rows,
            Cosine,
            Some(&signed),
        )?;
        assert_eq!(at.labels, array![0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(at.core_sample_indices.len(), 7);
        let single = DBSCAN::new(0.5)
            .with_min_samples(1)
            .partition_with_metric(rows, Cosine, None)?;
        assert_eq!(single.labels, array![0, 1, 2, 2, 3, 3, 4]);
    }
    Ok(())
}

#[test]
fn precomputed_rows_are_distances_and_shared_borders_keep_the_first_cluster() -> Result<()> {
    // Row 0 touches both cores, but its own signed mass is only 1.
    let d = array![[0., 1., 1.], [1., 0., 8.], [1., 8., 0.]];
    let rule = DBSCAN::new(1.).with_min_samples(3);
    let fit = rule.partition_with_metric(&d, Precomputed, Some(&array![5., -2., -2.]))?;
    assert_eq!(fit.core_sample_indices, [1, 2]);
    assert_eq!(fit.labels, array![0, 0, 1]);
    let zeros = Matrix::zeros((3, 3));
    let fit = rule.partition_with_metric(&zeros, Precomputed, None)?;
    assert_eq!(fit.core_sample_indices, [0, 1, 2]);
    for invalid in [
        Matrix::zeros((2, 3)),
        array![[1.]],
        array![[0., -1.], [-1., 0.]],
        array![[0., 0.], [1., 0.]],
        array![[0., f64::NAN], [f64::NAN, 0.]],
    ] {
        assert!(
            rule.partition_with_metric(&invalid, Precomputed, None)
                .is_err()
        );
    }
    let csr = Features::from(&d).to_csr()?;
    assert!(rule.partition_with_metric(&csr, Precomputed, None).is_err());
    for p in [0., 0.5, f64::INFINITY, f64::NAN] {
        assert!(
            rule.partition_with_metric(&csr, Minkowski(p), None)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn radius_window_respects_units_even_when_the_squared_radius_is_tiny() -> Result<()> {
    let rule = DBSCAN::new(0.25).with_min_samples(2);
    let data = array![[0.], [0.5], [1.1]];
    let fit = rule.partition_with_metric(&data, SquaredEuclidean, None)?;
    assert_eq!(fit.labels, array![0, 0, -1]);
    let h = f64::from_bits(1).sqrt();
    for (factor, count) in [(1., 1), (1.125, 0)] {
        let x = array![[0., 0.], [h * factor, 0.]];
        let fit = DBSCAN::new(f64::from_bits(1))
            .with_min_samples(2)
            .partition_with_metric(&x, SquaredEuclidean, None)?;
        assert_eq!(fit.n_clusters, count);
    }
    for h in [1e-200, 1e200] {
        let x = array![[0., 0.], [h, 0.], [2. * h, h]];
        let fit =
            DBSCAN::new(h)
                .with_min_samples(2)
                .partition_with_metric(&x, Minkowski(3.), None)?;
        assert_eq!(fit.labels, array![0, 0, -1]);
    }
    Ok(())
}

#[test]
fn a_wide_sparse_partition_needs_no_array_indexed_by_feature() -> Result<()> {
    let p = 1_000_000_000;
    let x = CsrMatrix::new(
        (3, p),
        vec![0, 1, 2, 3],
        vec![p - 1, p - 1, 7],
        vec![1., 1.25, 10.],
    )?;
    let rule = DBSCAN::new(0.25).with_min_samples(2);
    for metric in [Manhattan, Minkowski(1.5), SquaredEuclidean, Cosine] {
        let fit = rule.partition_with_metric(&x, metric, None)?;
        assert_eq!(fit.labels, array![0, 0, -1]);
    }
    Ok(())
}
