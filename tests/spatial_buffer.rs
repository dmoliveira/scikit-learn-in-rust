use sklearn_rust::{
    Matrix, Result, array,
    model_selection::{SpatialBuffer, Split},
};

#[test]
fn boundaries_and_signed_zero_preserve_both_orders() -> Result<()> {
    let xy = array![
        [0., 0.],
        [1., 0.],
        [2., 0.],
        [3., 0.],
        [4., 0.],
        [2., 2.],
        [-0., -0.],
        [f64::from_bits(1), 0.],
        [f64::MAX, f64::MAX],
    ];
    let fold = Split {
        train: vec![5, 0, 3, 1, 4],
        test: vec![2],
    };
    let out = SpatialBuffer::new(&xy, &fold)?.filter(1.)?;
    assert_eq!(out.split.train, [5, 0, 4]);
    assert_eq!(out.excluded, [3, 1]);
    assert_eq!(out.split.test, [2]);
    let fold = Split {
        train: vec![8, 7, 0],
        test: vec![6],
    };
    let index = SpatialBuffer::new(&xy, &fold)?;
    assert_eq!(index.filter(0.)?.split.train, [8, 7]);
    assert_eq!(index.filter(f64::MAX)?.split.train, [8]);
    Ok(())
}

#[test]
fn indexed_buffers_match_integer_distance_scan_and_grow_monotonically() -> Result<()> {
    let mut xy = Matrix::from_shape_fn((317, 2), |(i, j)| {
        ((i % 149 * (19 + 12 * j)) % (31 + 6 * j)) as f64 - 15.
    });
    xy[[316, 0]] = -1000.;
    for shift in 0..9 {
        let mut order: Vec<_> = (0..316).map(|i| (i * 43 + shift) % 316).collect();
        let test = order.split_off(230);
        order.push(316);
        let fold = Split { train: order, test };
        let index = SpatialBuffer::new(&xy, &fold)?;
        let mut previous = Vec::new();
        for radius in [0., 1., 2., 5., 10., 40.] {
            let (removed, kept): (Vec<_>, Vec<_>) = fold.train.iter().copied().partition(|&i| {
                fold.test.iter().any(|&j| {
                    let delta = &xy.row(i) - &xy.row(j);
                    delta.dot(&delta) <= radius * radius
                })
            });
            let out = index.filter(radius)?;
            assert_eq!(out.split.test, fold.test);
            assert_eq!(out.split.train, kept);
            assert_eq!(out.excluded, removed);
            assert!(previous.iter().all(|i| removed.contains(i)));
            previous = removed;
        }
    }
    Ok(())
}

#[test]
fn rejects_bad_locations_partitions_and_empty_results() -> Result<()> {
    let xy = array![[1., 2.], [2., 3.], [4., 5.]];
    let fold = Split {
        train: vec![0, 1],
        test: vec![2],
    };
    for train in [vec![], vec![0, 0], vec![0, 2], vec![3]] {
        assert!(
            SpatialBuffer::new(
                &xy,
                &Split {
                    train,
                    test: vec![2]
                }
            )
            .is_err()
        );
    }
    assert!(SpatialBuffer::new(&Matrix::zeros((3, 3)), &fold).is_err());
    let index = SpatialBuffer::new(&xy, &fold)?;
    for r in [f64::NAN, f64::INFINITY, -1., 5.] {
        assert!(index.filter(r).is_err());
    }
    for value in [f64::NAN, f64::INFINITY] {
        let mut bad = xy.clone();
        bad[[1, 0]] = value;
        assert!(SpatialBuffer::new(&bad, &fold).is_err());
    }
    Ok(())
}
