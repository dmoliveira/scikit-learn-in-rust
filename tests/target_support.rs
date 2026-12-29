use sklearn_rust::{
    Array2, Axis, Labels, Result, Vector, array,
    preprocessing::{TargetEncoder, TargetType},
};

fn fixed<T>(smooth: f64) -> TargetEncoder<T> {
    TargetEncoder {
        target_type: TargetType::Continuous,
        smooth: Some(smooth),
        ..Default::default()
    }
}

#[test]
fn identical_means_can_have_different_training_and_query_support() -> Result<()> {
    let x = array![[0.], [0.], [1.], [1.], [0.], [0.], [2.], [2.], [3.]];
    let y = array![1., 5., 2., 6., 3., 5., 3., 5., 900.];
    let w = array![0.25, 0.75, 1., 1., 1., 1., 0.5, 0.5, 0.];
    let folds = array![0, 0, 0, 0, 1, 1, 1, 1, 1];
    let query = array![[0.], [1.], [2.], [3.], [4.], [0.]];
    for scale in [1., 0.25, 2_f64.powi(500), 2_f64.powi(-1000)] {
        let cfg = fixed(2. * scale);
        let weights = &w * scale;
        let (map, train) = cfg.fit_transform_with_folds_and_support(&x, &y, &folds, &weights)?;
        let test = map.transform_with_support(&query)?;
        assert!(train.values.iter().chain(&test.values).all(|&v| v == 4.));
        assert_eq!(
            train.support.column(0),
            array![2., 2., 0., 0., 1., 1., 0., 0., 0.] * scale
        );
        assert_eq!(
            test.support.column(0),
            array![3., 2., 1., 0., 0., 3.] * scale
        );
        let (plain, held) = cfg.fit_transform_with_folds_weighted(&x, &y, &folds, &weights)?;
        assert_eq!(train.values, held);
        assert_eq!(test.values, plain.transform(&query)?);
        assert_eq!(map.map().target_mean(), plain.target_mean());
    }
    Ok(())
}

#[test]
fn compare_each_complement_to_a_scan_in_both_row_orders() -> Result<()> {
    for n in 6..42 {
        let x = Array2::from_shape_fn((n, 3), |(i, j)| match (i * (j + 2) + j) % 7 {
            0 => f64::NAN,
            v => v as f64,
        });
        let y = Vector::from_shape_fn(n, |i| (i * i % 13) as f64 - 6.);
        let w = Vector::from_shape_fn(n, |i| ((i + 2) % 5) as f64 * 0.25);
        let f = Labels::from_shape_fn(n, |i| i % 3);
        let cfg = fixed(0.5);
        for order in [(0..n).collect::<Vec<_>>(), (0..n).rev().collect()] {
            let (map, train) = cfg.fit_transform_with_folds_and_support(
                &x.select(Axis(0), &order),
                &y.select(Axis(0), &order),
                &f.select(Axis(0), &order),
                &w.select(Axis(0), &order),
            )?;
            let test = map.transform_with_support(&x)?;
            for (row, &i) in order.iter().enumerate() {
                for j in 0..x.ncols() {
                    let key = x[[i, j]];
                    let matches = |&k: &usize| {
                        let v = x[[k, j]];
                        key == v || (v.is_nan() && key.is_nan())
                    };
                    let sum = |exclude: bool| {
                        (0..n)
                            .filter(matches)
                            .filter(|&k| !exclude || f[k] != f[i])
                            .map(|k| w[k])
                            .sum::<f64>()
                    };
                    assert_eq!(train.support[[row, j]], sum(true));
                    assert_eq!(test.support[[i, j]], sum(false));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn declared_levels_and_extreme_held_weights_use_only_included_rows() -> Result<()> {
    let x = array![[1.], [1.], [1.], [2.], [2.], [f64::NAN]];
    let y = array![2., 4., 6., 8., 10., 12.];
    let f = array![0, 1, 1, 0, 1, 0];
    let mut cfg = fixed(1.);
    cfg.categories = Some(vec![vec![1., 3., f64::NAN]]);
    for big in [1., 1e300] {
        let w = array![big, 0.25, 0.75, big, 1., big];
        let (map, train) = cfg.fit_transform_with_folds_and_support(&x, &y, &f, &w)?;
        assert_eq!(train.support.column(0), array![1., big, big, 0., 0., 0.]);
        assert_eq!(train.values[[0, 0]], (5.5 + 7.75) / 2.);
        let query = array![[2.], [3.], [f64::NAN], [4.]];
        assert_eq!(
            map.transform_with_support(&query)?.support.column(0),
            array![0., 0., big, 0.]
        );
        assert!(map.transform_with_support(&array![[1., 2.]]).is_err());
    }
    Ok(())
}

#[test]
fn support_rounds_once_at_and_immediately_above_a_halfway_point() -> Result<()> {
    let x = array![[0], [0], [0], [1], [1]];
    let half = f64::EPSILON / 2.;
    let w = array![1., half, f64::from_bits(1), 1., half];
    let map = fixed(0.).fit_weighted_with_stats(&x, &Vector::ones(5), &w)?;
    let test = map.transform_with_support(&array![[1], [0]])?;
    assert_eq!(test.support.column(0), array![1., 1. + f64::EPSILON]);
    Ok(())
}

#[test]
fn support_overflow_is_checked_only_for_requested_cells() -> Result<()> {
    let x = array![[0], [0], [0], [1]];
    let y = Vector::ones(4);
    let w = array![f64::MAX, f64::from_bits(1), 1., 1.];
    let cfg = fixed(0.);
    let map = cfg.fit_weighted_with_stats(&x, &y, &w)?;
    assert_eq!(map.map().transform(&x)?.column(0), y);
    assert_eq!(
        map.transform_with_support(&array![[1], [2]])?
            .support
            .column(0),
        array![1., 0.]
    );
    assert!(map.transform_with_support(&array![[0]]).is_err());
    let folds = array![0, 0, 1, 1];
    assert!(
        cfg.fit_transform_with_folds_and_support(&x, &y, &folds, &w)
            .is_err()
    );
    let (_, train) = cfg.fit_transform_with_folds_weighted(&x, &y, &folds, &w)?;
    assert_eq!(train.column(0), y);
    Ok(())
}

#[test]
fn many_levels_and_many_folds_need_only_observed_pairs() -> Result<()> {
    let n = 12_000;
    let x = Array2::from_shape_fn((n, 1), |(i, _)| i);
    let folds = Labels::from_iter(0..n);
    let (map, train) = fixed(1.).fit_transform_with_folds_and_support(
        &x,
        &Vector::ones(n),
        &folds,
        &Vector::ones(n),
    )?;
    assert!(train.support.iter().all(|&m| m == 0.));
    assert!(
        map.transform_with_support(&x)?
            .support
            .iter()
            .all(|&m| m == 1.)
    );
    Ok(())
}
