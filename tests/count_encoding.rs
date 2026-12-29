use sklearn_rust::{
    Array2, Axis, Labels, Matrix, Result, Vector, array,
    preprocessing::{CountEncoder, TargetEncoder, TargetType},
};

#[test]
fn each_visit_sees_only_matches_from_other_visits() -> Result<()> {
    let x = array![["A"], ["A"], ["B"], ["A"], ["C"]];
    let f = array![0, 0, 1, 2, 2];
    let w = array![2., 1., 1., 3., 0.];
    let enc = CountEncoder::default();
    let (map, train) = enc.fit_transform_with_folds_weighted(&x, &f, &w)?;
    assert_eq!(train.column(0), array![3., 3., 0., 3., 0.]);
    assert_eq!(map.categories()[0], ["A", "B", "C"]);
    assert_eq!(map.counts()[0], [6., 1., 0.]);
    let query = array![["A"], ["B"], ["C"], ["D"], ["A"]];
    assert_eq!(map.transform(&query)?.column(0), array![6., 1., 0., 0., 6.]);
    assert_eq!(map.counts(), enc.fit_weighted(&x, &w)?.counts());
    let (unit, held) = enc.fit_transform_with_folds(&x, &f)?;
    assert_eq!(held.column(0), array![1., 1., 0., 2., 0.]);
    assert_eq!(unit.counts(), enc.fit(&x)?.counts());
    assert_eq!(unit.counts()[0], [3., 1., 1.]);

    let ids = [0, 0, 1, 2, 3, 3, 3];
    let (expanded, z) =
        enc.fit_transform_with_folds(&x.select(Axis(0), &ids), &f.select(Axis(0), &ids))?;
    assert_eq!(z, train.select(Axis(0), &ids));
    assert_eq!(expanded.transform(&query)?, map.transform(&query)?);
    Ok(())
}

#[test]
fn count_matching_rows_directly_across_columns_and_relabelled_folds() -> Result<()> {
    let x = Array2::from_shape_fn((4, 97), |(j, i)| {
        u64::MAX - ((i * 17 + j * i * i) % [1, 7, 19, 97][j]) as u64
    })
    .reversed_axes();
    let w = Vector::from_shape_fn(97, |i| (i % 11) as f64 / 8.);
    let encoder = CountEncoder::default();
    for k in [2, 17, 97] {
        let folds = Labels::from_shape_fn(97, |i| i % k);
        let (map, z) = encoder.fit_transform_with_folds_weighted(&x, &folds, &w)?;
        let full = map.transform(&x)?;
        for ((i, j), &v) in x.indexed_iter() {
            let rows = (0..x.nrows()).filter(|&r| x[[r, j]] == v);
            assert_eq!(full[[i, j]], rows.clone().map(|r| w[r]).sum::<f64>());
            let other = rows.filter(|&r| folds[r] != folds[i]);
            assert_eq!(z[[i, j]], other.map(|r| w[r]).sum::<f64>());
        }
        let perm: Vec<_> = (0..97).map(|i| i * 41 % 97).collect();
        let renamed = folds.select(Axis(0), &perm).mapv(|f| k - f - 1);
        let (again, held) = encoder.fit_transform_with_folds_weighted(
            &x.select(Axis(0), &perm),
            &renamed,
            &w.select(Axis(0), &perm),
        )?;
        assert_eq!(again.transform(&x)?, full);
        assert_eq!(held, z.select(Axis(0), &perm));
    }
    Ok(())
}

#[test]
fn missing_values_are_a_level_unless_excluded_by_the_vocabulary() -> Result<()> {
    let nan = f64::NAN;
    let x = array![[nan, nan], [nan, nan], [-0., 2.], [0., 1.], [3., 2.]];
    let f = array![0, 1, 0, 1, 2];
    let w = array![0.5, 0.25, 2., 1., 1.];
    let enc = CountEncoder {
        categories: Some(vec![vec![0., 2., nan], vec![1., 2., 3.]]),
    };
    let (map, z) = enc.fit_transform_with_folds_weighted(&x, &f, &w)?;
    assert_eq!(
        z,
        array![[0.25, 0.], [0.5, 0.], [1., 1.], [2., 0.], [0., 2.]]
    );
    assert_eq!(map.counts()[0], [3., 0., 0.75]);
    assert_eq!(map.counts()[1], [1., 3., 0.]);
    let q = array![[nan, nan], [3., 3.], [-0., 1.], [2., 2.]];
    let expected = array![[0.75, 0.], [0., 0.], [3., 1.], [0., 3.]];
    assert_eq!(map.transform(&q)?, expected);
    let reference = TargetEncoder {
        target_type: TargetType::Continuous,
        smooth: Some(0.),
        categories: enc.categories,
        ..Default::default()
    };
    let (old, held) =
        reference.fit_transform_with_folds_and_support(&x, &Vector::zeros(5), &f, &w)?;
    assert_eq!(held.support, z);
    assert_eq!(old.transform_with_support(&q)?.support, expected);
    Ok(())
}

#[test]
fn exact_complements_preserve_tiny_weights_and_round_only_once() -> Result<()> {
    let tiny = f64::from_bits(1);
    let half = f64::EPSILON / 2.;
    let x = array![[0], [0], [1], [1], [1], [1]];
    let f = array![0, 1, 0, 1, 2, 3];
    let w = array![1e300, tiny, 1., half, tiny, 0.];
    let (map, z) = CountEncoder::default().fit_transform_with_folds_weighted(&x, &f, &w)?;
    assert_eq!(map.counts()[0], [1e300, 1. + f64::EPSILON]);
    assert_eq!(
        z.column(0),
        array![tiny, 1e300, half, 1., 1., 1. + f64::EPSILON]
    );
    // Overflow is checked per retained key, even if f64 would round back
    // to MAX. There is no requirement that the global total fit in f64.
    let weights = array![f64::MAX, tiny, f64::MAX];
    let keys = array![[1], [1], [2]];
    let enc = CountEncoder::default();
    assert!(enc.fit_weighted(&keys, &weights).is_err());
    assert!(
        enc.fit_transform_with_folds_weighted(&keys, &array![0, 1, 2], &weights)
            .is_err()
    );
    let separate = array![[0], [1], [2]];
    assert_eq!(
        enc.fit_weighted(&separate, &weights)?
            .transform(&separate)?
            .column(0),
        weights
    );
    let ignore = CountEncoder {
        categories: Some(vec![vec![2]]),
    };
    assert_eq!(
        ignore.fit_weighted(&keys, &weights)?.counts()[0],
        [f64::MAX]
    );
    Ok(())
}

#[test]
fn reject_inconsistent_shapes_weights_folds_and_vocabularies() -> Result<()> {
    let x = array![[1.], [1.], [2.]];
    let enc = CountEncoder::default();
    for bad in [Matrix::zeros((0, 1)), Matrix::zeros((3, 0))] {
        assert!(enc.fit(&bad).is_err());
        assert!(enc.fit(&x)?.transform(&bad).is_err());
    }
    assert!(enc.fit(&x)?.transform(&array![[1., 2.]]).is_err());
    for ids in [
        array![0, 1],
        array![0, 0, 0],
        array![0, 2, 2],
        array![0, 1, usize::MAX],
    ] {
        assert!(enc.fit_transform_with_folds(&x, &ids).is_err());
    }
    let f = array![0, 0, 1];
    for w in [
        array![1.],
        array![1., -1., 1.],
        array![0., 0., 0.],
        array![1., f64::INFINITY, 1.],
        array![1., 1., f64::NAN],
    ] {
        assert!(enc.fit_weighted(&x, &w).is_err());
        assert!(enc.fit_transform_with_folds_weighted(&x, &f, &w).is_err());
    }
    assert!(
        enc.fit_transform_with_folds_weighted(&x, &f, &array![1., 1., 0.])
            .is_err()
    );
    for levels in [
        vec![],
        vec![vec![]],
        vec![vec![1., 1.]],
        vec![vec![2., 1.]],
        vec![vec![f64::NAN, 1.]],
    ] {
        assert!(
            CountEncoder {
                categories: Some(levels)
            }
            .fit(&x)
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn one_fold_and_one_unique_key_per_row_needs_only_linear_storage() -> Result<()> {
    let n = 100_000;
    let f = Labels::from_iter(0..n);
    let x = Array2::from_shape_fn((n, 2), |(i, j)| if j == 0 { i } else { 0 });
    let (map, held) = CountEncoder::default().fit_transform_with_folds(&x, &f)?;
    assert_eq!(map.counts()[0].len(), n);
    assert_eq!(map.counts()[1], [n as f64]);
    assert!(held.column(0).iter().all(|&v| v == 0.));
    assert!(held.column(1).iter().all(|&v| v == (n - 1) as f64));
    Ok(())
}
