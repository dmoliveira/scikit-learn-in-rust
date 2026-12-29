use ndarray::s;
use sklearn_rust::{
    Array2, Axis, Labels, Result, Vector, array,
    preprocessing::{TargetEncoder, TargetType},
};

fn fixed(smooth: f64) -> TargetEncoder<f64> {
    TargetEncoder {
        target_type: TargetType::Continuous,
        smooth: Some(smooth),
        ..Default::default()
    }
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-12 * b.abs().max(1.), "{a} != {b}");
}

#[test]
fn issue_fixture_split_rows_and_held_out_perturbations() -> Result<()> {
    let x = array![["A"], ["A"], ["A"], ["A"], ["B"], ["A"], ["C"]];
    let y = array![10., 10., 10., 70., 100., 30., 50.];
    let w = array![1. / 3., 1. / 3., 1. / 3., 1., 1., 1., 1.];
    let folds = array![0, 0, 0, 0, 0, 1, 1];
    let cfg = TargetEncoder {
        target_type: TargetType::Continuous,
        smooth: Some(2.),
        ..Default::default()
    };
    let (map, z) = cfg.fit_transform_with_folds_weighted(&x, &y, &folds, &w)?;
    close(z[[5, 0]], 50.);
    close(z[[6, 0]], 60.);
    let independent = cfg.fit_weighted(&x, &y, &w)?;
    assert_eq!(map.transform(&x)?, independent.transform(&x)?);

    let mut changed_y = y.clone();
    let mut changed_w = w.clone();
    for i in [5, 6] {
        changed_y[i] += 700.;
        changed_w[i] *= 1000.;
    }
    let (_, changed) = cfg.fit_transform_with_folds_weighted(&x, &changed_y, &folds, &changed_w)?;
    assert_eq!(z.row(5), changed.row(5));
    assert_eq!(z.row(6), changed.row(6));

    let x2 = array![["A"], ["A"], ["B"], ["A"], ["C"]];
    let y2 = array![10., 70., 100., 30., 50.];
    let w2 = array![1., 1., 1., 1., 1.];
    let folds2 = array![0, 0, 0, 1, 1];
    let (_, collapsed) = cfg.fit_transform_with_folds_weighted(&x2, &y2, &folds2, &w2)?;
    close(z[[5, 0]], collapsed[[3, 0]]);
    close(z[[6, 0]], collapsed[[4, 0]]);
    Ok(())
}

#[test]
fn all_ones_matches_existing_fixed_smoothing_and_complement_refits() -> Result<()> {
    let x = Array2::from_shape_fn((103, 2), |(i, j)| {
        if (i + j) % 11 == 0 {
            f64::NAN
        } else {
            (i % (5 + j * 3)) as f64
        }
    });
    let y = Vector::from_shape_fn(103, |i| ((i * 7) % 19) as f64 - 8.32);
    let w = Vector::ones(103);
    let folds = Labels::from_shape_fn(103, |i| (i * 13) % 9);
    for alpha in [0., 0.5, 3.5] {
        let cfg = fixed(alpha);
        let (weighted, z) = cfg.fit_transform_with_folds_weighted(&x, &y, &folds, &w)?;
        let (unweighted, old_z) = cfg.fit_transform_with_folds(&x, &y, &folds)?;
        for (a, b) in z.iter().zip(old_z.iter()) {
            close(*a, *b);
        }
        for (a, b) in weighted
            .transform(&x)?
            .iter()
            .zip(unweighted.transform(&x)?.iter())
        {
            close(*a, *b);
        }
        for f in 0..9 {
            let (train, test): (Vec<_>, Vec<_>) = (0..x.nrows()).partition(|&i| folds[i] != f);
            let expected = cfg
                .fit_weighted(
                    &x.select(Axis(0), &train),
                    &y.select(Axis(0), &train),
                    &w.select(Axis(0), &train),
                )?
                .transform(&x.select(Axis(0), &test))?;
            for (a, b) in z.select(Axis(0), &test).iter().zip(expected.iter()) {
                close(*a, *b);
            }
        }
    }
    Ok(())
}

#[test]
fn zero_mass_categories_and_explicit_vocabularies_use_the_prior() -> Result<()> {
    let x = array![[1.], [2.], [1.], [2.]];
    let y = array![999., 8., 4., -99.];
    let w = array![0., 1., 2., 0.];
    let folds = array![0, 0, 1, 1];
    let (map, z) = fixed(0.).fit_transform_with_folds_weighted(&x, &y, &folds, &w)?;
    assert_eq!(z.column(0), array![4., 4., 8., 8.]);
    let values = map.transform(&array![[1.], [2.], [3.]])?;
    assert_eq!(values[[0, 0]], 4.);
    assert_eq!(values[[1, 0]], 8.);
    close(values[[2, 0]], 16. / 3.);

    let cfg = TargetEncoder {
        categories: Some(vec![vec![1., 3., f64::NAN]]),
        ..fixed(0.)
    };
    let x = array![[1.], [2.], [f64::NAN], [2.]];
    let (map, z) = cfg.fit_transform_with_folds_weighted(&x, &y, &folds, &w)?;
    assert_eq!(&map.categories()[0][..2], &[1., 3.]);
    assert!(map.categories()[0][2].is_nan());
    // Excluded category 2, unseen category 3 and zero-mass category 1 all
    // use the appropriate prior; NaNs are an ordinary learnable category.
    assert_eq!(z.column(0), array![4., 4., 8., 8.]);
    let values = map.transform(&array![[1.], [2.], [3.], [f64::NAN]])?;
    for i in 0..3 {
        close(values[[i, 0]], 16. / 3.);
    }
    assert_eq!(values[[3, 0]], 4.);
    Ok(())
}

#[test]
fn scaling_mass_and_smoothing_together_preserves_results() -> Result<()> {
    let x = array![[0.], [1.], [0.], [1.], [0.], [2.]];
    let y = array![-2., 4., 1., 7., -5., 11.];
    let w = array![1., 2., 3., 4., 0., 1.];
    let folds = array![0, 0, 1, 1, 2, 2];
    let (base, expected) = fixed(2.).fit_transform_with_folds_weighted(&x, &y, &folds, &w)?;
    for k in [-800, -200, 200, 800] {
        let scale = 2f64.powi(k);
        let (map, z) = fixed(2. * scale).fit_transform_with_folds_weighted(
            &x,
            &y,
            &folds,
            &w.mapv(|v| v * scale),
        )?;
        for (a, b) in z.iter().zip(expected.iter()) {
            close(*a, *b);
        }
        for (a, b) in map.transform(&x)?.iter().zip(base.transform(&x)?.iter()) {
            close(*a, *b);
        }
    }
    Ok(())
}

#[test]
fn reversed_strided_inputs_preserve_results() -> Result<()> {
    let x = array![[0., 2.], [1., 3.], [0., 3.], [1., 2.], [2., 2.], [1., 3.]];
    let y = array![1., -1., 2., -2., 3., -3.];
    let w = array![0., 1., 2., 1., 4., 1.];
    let folds = array![0, 0, 1, 1, 2, 2];
    let cfg = fixed(0.75);
    let (map, z) = cfg.fit_transform_with_folds_weighted(&x, &y, &folds, &w)?;
    let reversed_x = x.slice_move(s![..;-1, ..]);
    let reversed_y = y.slice_move(s![..;-1]);
    let reversed_w = w.slice_move(s![..;-1]);
    let reversed_folds = folds.slice_move(s![..;-1]);
    let (reversed_map, reversed_z) = cfg.fit_transform_with_folds_weighted(
        &reversed_x,
        &reversed_y,
        &reversed_folds,
        &reversed_w,
    )?;
    assert_eq!(z.slice_move(s![..;-1, ..]), reversed_z);
    assert_eq!(
        map.transform(&reversed_x)?,
        reversed_map.transform(&reversed_x)?
    );
    Ok(())
}

#[test]
fn complement_retains_small_mass_next_to_huge_held_out_fold() -> Result<()> {
    let x = array![[1.], [1.], [2.], [1.]];
    let y = array![4., 8., 10., 20.];
    let w = array![1e300, 1., 2., 3.];
    let folds = array![0, 1, 1, 1];
    // A total-minus-held-out implementation loses all six units of mass.
    assert_eq!(w.sum() - w[0], 0.);
    let (_, z) = fixed(2.).fit_transform_with_folds_weighted(&x, &y, &folds, &w)?;
    close(z[[0, 0]], (68. + 2. * (88. / 6.)) / 6.);
    let mut changed_y = y.clone();
    let mut changed_w = w.clone();
    changed_y[0] = 1e300;
    changed_w[0] = f64::MAX;
    let (_, changed) =
        fixed(2.).fit_transform_with_folds_weighted(&x, &changed_y, &folds, &changed_w)?;
    assert_eq!(z[[0, 0]], changed[[0, 0]]);
    Ok(())
}

#[test]
fn held_out_subnormals_do_not_change_the_complement() -> Result<()> {
    let x = array![[0.], [1.], [1.]];
    let y = array![1e300, 1.5, -2.];
    let w = array![1e300, 1., 2.];
    let folds = array![0, 1, 1];
    let (_, z) = fixed(0.75).fit_transform_with_folds_weighted(&x, &y, &folds, &w)?;
    close(z[[0, 0]], -5. / 6.);

    let mut changed_y = y;
    let mut changed_w = w;
    changed_y[0] = f64::from_bits(1);
    changed_w[0] = f64::from_bits(1);
    let (_, changed) =
        fixed(0.75).fit_transform_with_folds_weighted(&x, &changed_y, &folds, &changed_w)?;
    assert_eq!(z[[0, 0]], changed[[0, 0]]);
    Ok(())
}

#[test]
fn each_fold_is_independent_of_its_own_targets_and_weights() -> Result<()> {
    let x = Array2::from_shape_fn((45, 3), |(i, j)| {
        if (i + j) % 13 == 0 {
            f64::NAN
        } else {
            ((i * 3 + j) % 7) as f64
        }
    });
    let y = Vector::from_shape_fn(45, |i| (i % 17) as f64 - 8.5);
    let w = Vector::from_shape_fn(45, |i| if i % 7 == 0 { 0. } else { (i % 5 + 1) as f64 });
    let folds = Labels::from_shape_fn(45, |i| (i * 3) % 5);
    let cfg = fixed(2.5);
    let (_, baseline) = cfg.fit_transform_with_folds_weighted(&x, &y, &folds, &w)?;
    for fold in 0..5 {
        let mut changed_y = y.clone();
        let mut changed_w = w.clone();
        for i in 0..y.len() {
            if folds[i] == fold {
                changed_y[i] = if i % 2 == 0 {
                    1e300
                } else {
                    -f64::MIN_POSITIVE
                };
                changed_w[i] = if i % 2 == 0 {
                    f64::MAX
                } else {
                    f64::from_bits(1)
                };
            }
        }
        let (_, changed) =
            cfg.fit_transform_with_folds_weighted(&x, &changed_y, &folds, &changed_w)?;
        for i in 0..y.len() {
            if folds[i] == fold {
                assert_eq!(baseline.row(i), changed.row(i), "fold {fold}, row {i}");
            }
        }
    }
    Ok(())
}

#[test]
fn finite_extremes_and_subnormal_mass_do_not_overflow() -> Result<()> {
    let x = array![[0.], [1.], [0.], [1.]];
    let y = array![f64::MAX, -f64::MAX, f64::MAX, -f64::MAX];
    let w = array![f64::MAX, f64::MAX, f64::MAX, f64::MAX];
    let folds = array![0, 0, 1, 1];
    let (map, z) = fixed(f64::MAX).fit_transform_with_folds_weighted(&x, &y, &folds, &w)?;
    assert_eq!(map.target_mean()[0], 0.);
    assert_eq!(
        z.column(0),
        array![f64::MAX / 2., -f64::MAX / 2., f64::MAX / 2., -f64::MAX / 2.]
    );
    let all_max = array![f64::MAX, f64::MAX, f64::MAX, f64::MAX];
    let map = fixed(f64::MAX).fit_weighted(&x, &all_max, &w)?;
    assert_eq!(map.transform(&x)?.column(0), all_max);

    let tiny = f64::from_bits(1);
    let x = array![[0.], [1.], [1.]];
    let y = array![f64::MAX, -4., 8.];
    let w = array![f64::MAX, tiny, tiny];
    let folds = array![0, 1, 1];
    let (_, z) = fixed(0.).fit_transform_with_folds_weighted(&x, &y, &folds, &w)?;
    assert_eq!(z[[0, 0]], 2.);
    Ok(())
}

#[test]
fn unsupported_modes_and_invalid_weights_or_folds_are_rejected() {
    let x = array![[0.], [1.], [0.], [1.]];
    let y = array![1., 2., 3., 4.];
    let w = array![1., 1., 1., 1.];
    let folds = array![0, 0, 1, 1];
    for kind in [TargetType::Auto, TargetType::Binary, TargetType::Multiclass] {
        let cfg = TargetEncoder {
            target_type: kind,
            ..fixed(1.)
        };
        assert!(cfg.fit_weighted(&x, &y, &w).is_err());
        assert!(
            cfg.fit_transform_with_folds_weighted(&x, &y, &folds, &w)
                .is_err()
        );
    }
    for smooth in [None, Some(-1.), Some(f64::NAN), Some(f64::INFINITY)] {
        let cfg = TargetEncoder {
            smooth,
            ..fixed(1.)
        };
        assert!(cfg.fit_weighted(&x, &y, &w).is_err());
    }
    for invalid in [
        array![1., 1.],
        array![0., 0., 0., 0.],
        array![1., -1., 1., 1.],
        array![1., f64::NAN, 1., 1.],
        array![1., f64::INFINITY, 1., 1.],
    ] {
        assert!(fixed(1.).fit_weighted(&x, &y, &invalid).is_err());
    }
    assert!(
        fixed(1.)
            .fit_weighted(&x, &array![1., f64::NAN, 3., 4.], &w)
            .is_err()
    );
    assert!(
        fixed(1.)
            .fit_weighted(&x, &array![1., 2., f64::NAN, 4.], &array![1., 1., 0., 1.],)
            .is_err()
    );
    assert!(
        fixed(1.)
            .fit_transform_with_folds_weighted(&x, &y, &array![0, 0, 2, 2], &w)
            .is_err()
    );
    assert!(
        fixed(1.)
            .fit_transform_with_folds_weighted(&x, &y, &folds, &array![1., 0., 0., 0.])
            .is_err()
    );
}
