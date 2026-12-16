use sklearn_rust::{
    Matrix, Result, array,
    csr::{CsrMatrix, Features},
    neighbors::{
        DistanceMetric, KNeighborsTransformer, NearestNeighbors, RadiusNeighborsTransformer,
    },
};

#[test]
fn sparse_transform_keeps_the_fitted_search_rule() -> Result<()> {
    let x = array![[0., 0.], [1., 0.], [0., 1.], [3., 0.]];
    let q = array![[0., 0.], [5., 0.]];
    let sx = Features::from(&x).to_csr()?;
    let sq = Features::from(&q).to_csr()?;
    let k = KNeighborsTransformer(2);
    let ball = RadiusNeighborsTransformer(1.);
    for (dense, sparse, expected) in [
        (
            k.fit(&x)?,
            k.fit_sparse(&sx)?,
            vec![vec![(0, 0.), (1, 1.)], vec![(3, 2.), (1, 4.)]],
        ),
        (
            ball.fit(&x)?,
            ball.fit_sparse(&sx)?,
            vec![vec![(0, 0.), (1, 1.), (2, 1.)], vec![]],
        ),
    ] {
        assert_eq!(dense.transform_sparse(&sq)?, expected);
        assert_eq!(sparse.transform((&q).into())?, expected);
        assert_eq!(sparse.transform((&sq).into())?, expected);
    }
    assert!(KNeighborsTransformer(5).fit_sparse(&sx).is_err());
    assert!(RadiusNeighborsTransformer(-1.).fit_sparse(&sx).is_err());
    Ok(())
}

#[test]
fn empty_and_explicit_zero_rows_are_distinct_neighbors_at_zero_distance() -> Result<()> {
    // Even one dense row would exceed the address space. All four rows
    // must participate in the scan; row 1 explicitly stores zero.
    let width = usize::MAX;
    let x = CsrMatrix::new(
        (4, width),
        vec![0, 0, 1, 3, 4],
        vec![width - 1, 0, width - 1, 0],
        vec![0., 2., 2., 3.],
    )?;
    let rule = NearestNeighbors::new().with_n_neighbors(2).with_radius(0.);
    let index = rule.fit_sparse(&x)?;
    assert_eq!(
        index.radius_neighbors(None, None)?,
        [vec![(1, 0.)], vec![(0, 0.)], vec![], vec![]]
    );
    assert_eq!(
        index.kneighbors(None, None)?[0],
        [(1, 0.), (2, 8f64.sqrt())]
    );
    assert_eq!(
        index.kneighbors(Some((&x).into()), None)?[0],
        [(0, 0.), (1, 0.)]
    );
    let grid = rule.fit_sparse_with_metric(&x, DistanceMetric::Minkowski(1.))?;
    assert_eq!(grid.effective_metric(), DistanceMetric::Manhattan);
    assert_eq!(grid.kneighbors(None, None)?[0], [(1, 0.), (3, 3.)]);
    assert_eq!(
        grid.radius_neighbors(None, Some(3.))?[0],
        [(1, 0.), (3, 3.)]
    );
    assert!(grid.kneighbors(None, Some(4)).is_err());
    assert!(grid.radius_neighbors(None, Some(f64::NAN)).is_err());
    assert!(grid.kneighbors(Some((&array![[0.]]).into()), None).is_err());
    assert!(rule.with_n_neighbors(0).fit_sparse(&x).is_err());
    Ok(())
}

#[test]
fn mixed_storage_preserves_extreme_gaps_and_a_closed_cutoff() -> Result<()> {
    // Squaring the gap can erase it, or overflow. Shared large entries
    // should cancel before squaring, including for mixed inputs.
    let x = array![
        [1e250, 0., 1e-200],
        [1e250, 0., 0.],
        [1e250, 0., 1e200],
        [0., -1., 0.],
        [0., 1., 0.],
        [0., 1f64.next_up(), 0.]
    ];
    let q = array![[1e250, 0., 0.], [0., 0., 0.]];
    let sx = Features::from(&x).to_csr()?;
    let sq = Features::from(&q).to_csr()?;
    let rule = NearestNeighbors::new().with_n_neighbors(3);
    for metric in [DistanceMetric::Euclidean, DistanceMetric::Manhattan] {
        let dense = rule.fit_with_metric(&x, metric)?;
        let sparse = rule.fit_sparse_with_metric(&sx, metric)?;
        let k = dense.kneighbors(Some(&q), None)?;
        assert_eq!(k[0], [(1, 0.), (0, 1e-200), (2, 1e200)]);
        assert_eq!(dense.kneighbors_sparse(&sq, None)?, k);
        let ball = dense.radius_neighbors(Some(&q), None)?;
        assert_eq!(ball[1], [(3, 1.), (4, 1.)]);
        assert_eq!(dense.radius_neighbors_sparse(&sq, None)?, ball);
        for input in [Features::from(&q), Features::from(&sq)] {
            assert_eq!(sparse.kneighbors(Some(input), None)?, k);
            assert_eq!(sparse.radius_neighbors(Some(input), None)?, ball);
        }
        assert!(dense.kneighbors_sparse(&sx.transpose(), None).is_err());
        assert!(
            sparse
                .radius_neighbors(Some((&Matrix::zeros((0, 3))).into()), None)
                .is_err()
        );
        assert!(
            sparse
                .kneighbors(Some((&array![[0., f64::NAN, 0.]]).into()), None)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn sparse_search_rejects_an_unrepresentable_distance_even_after_top_k_fills() -> Result<()> {
    let x = CsrMatrix::new((3, 1), vec![0, 0, 0, 1], vec![0], vec![f64::MAX])?;
    let q = CsrMatrix::new((1, 1), vec![0, 1], vec![0], vec![-f64::MAX])?;
    for metric in [DistanceMetric::Euclidean, DistanceMetric::Manhattan] {
        let fit = NearestNeighbors::new().fit_sparse_with_metric(&x, metric)?;
        assert!(fit.kneighbors(Some((&q).into()), Some(1)).is_err());
    }
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn restored_sparse_rows_revalidate_offsets_indices_and_defaults()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    use serde_json::{from_value, json, to_value};
    use sklearn_rust::neighbors::SparseIndex;
    let x = CsrMatrix::new((2, 2), vec![0, 1, 3], vec![0, 0, 1], vec![3., 2., 2.])?;
    let fit = NearestNeighbors::new().fit_sparse_with_metric(&x, DistanceMetric::Manhattan)?;
    let state = to_value(fit)?;
    assert!(state.get("by_radius").is_none());
    let saved: SparseIndex = from_value(state.clone())?;
    let q = Matrix::zeros((1, 2));
    assert_eq!(saved.kneighbors(Some((&q).into()), Some(1))?[0], [(0, 3.)]);
    let mut radius = to_value(RadiusNeighborsTransformer(3.).fit_sparse(&x)?)?;
    let restored: SparseIndex = from_value(radius.clone())?;
    assert_eq!(
        restored.transform((&q).into())?[0],
        [(1, 8f64.sqrt()), (0, 3.)]
    );
    radius["metric"] = json!("Manhattan");
    assert!(from_value::<SparseIndex>(radius).is_err());
    for (path, value) in [
        ("/train/0/1", json!(1)),
        ("/train/1/1", json!(4)),
        ("/train/2/2", json!(0)),
        ("/defaults/n_neighbors", json!(0)),
        ("/defaults/radius", json!(-1.)),
        ("/metric", json!("Cosine")),
    ] {
        let mut bad = state.clone();
        *bad.pointer_mut(path).unwrap() = value;
        assert!(from_value::<SparseIndex>(bad).is_err(), "{path}");
    }
    Ok(())
}
