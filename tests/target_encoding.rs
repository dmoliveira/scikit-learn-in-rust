use sklearn_rust::{
    Array2, Axis, Labels, Matrix, Result, Vector, array,
    preprocessing::{TargetEncoder, TargetType},
};

fn three_folds(n: usize) -> impl Iterator<Item = Labels> {
    (0..3_usize.pow(n as u32))
        .map(move |code| Labels::from_shape_fn(n, |i| (code / 3_usize.pow(i as u32)) % 3))
        .filter(|ids| (0..3).all(|f| ids.iter().any(|&g| g == f)))
}

#[cfg(feature = "serde")]
#[test]
fn reload_preserves_the_full_map_including_empty_keys_and_single_class_targets() -> Result<()> {
    use sklearn_rust::preprocessing::TargetMap;

    let x = array![[1, 7], [1, 8], [1, 7], [2, 9], [2, 7]];
    let query = array![[1, 9], [2, 7], [3, 8], [0, 0]];
    let folds = array![0, 0, 1, 1, 1];
    for (kind, y) in [
        (TargetType::Auto, array![1., 2., 1., 3., 3.]),
        (TargetType::Continuous, array![-4., 1., 5., -8., 6.]),
        (TargetType::Binary, array![0., 0., 5., 5., 5.]),
        (TargetType::Binary, Vector::from_elem(5, 7.)),
        (TargetType::Multiclass, Vector::from_elem(5, 7.)),
        (TargetType::Multiclass, array![1., 1., 3., 3., 3.]),
    ] {
        for smooth in [None, Some(0.), Some(1.5)] {
            let cfg = TargetEncoder {
                categories: Some(vec![vec![1, 2, 3], vec![7, 8, 9, 10]]),
                target_type: kind,
                smooth,
                ..Default::default()
            };
            let (fit, held) = cfg.fit_transform_with_folds(&x, &y, &folds)?;
            let record = serde_json::to_vec(&fit).unwrap();
            let loaded: TargetMap<i32> = serde_json::from_slice(&record).unwrap();
            assert_eq!(loaded.target_type(), fit.target_type());
            assert_eq!(loaded.classes(), fit.classes());
            assert_eq!(loaded.categories(), fit.categories());
            assert_eq!(loaded.encodings(), fit.encodings());
            let z = loaded.transform(&query)?;
            assert_eq!(z, fit.transform(&query)?);
            let width = fit.target_mean().len();
            for c in 0..width {
                assert_eq!(z[[2, c]], fit.target_mean()[c]); // declared but empty
                assert_eq!(z[[3, c]], fit.target_mean()[c]); // unseen
                assert_eq!(z[[0, width + c]], fit.encodings()[1][[2, c]]);
            }
            if kind == TargetType::Auto {
                assert_eq!(held[[0, 1]], 0.); // class 2 occurs only in the held fold
                assert!(loaded.transform(&x)?[[0, 1]] > 0.);
            }
        }
    }
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn reject_unsearchable_keys_and_misaligned_class_tables() -> Result<()> {
    use serde_json::{Value, from_value, json, to_value};
    use sklearn_rust::preprocessing::TargetMap;

    let x = array![["a", "x"], ["b", "x"], ["a", "y"], ["b", "z"]];
    let fit = TargetEncoder::default().fit(&x, &array![1., 2., 4., 1.])?;
    let saved = to_value(&fit).unwrap();
    let loaded: TargetMap<String> = from_value(saved.clone()).unwrap();
    assert_eq!(loaded.transform(&x.mapv(String::from))?, fit.transform(&x)?);
    for (pointer, change) in [
        ("/target_type", json!("Auto")),
        ("/target_type", json!("Binary")),
        ("/target_type", json!("Continuous")),
        ("/classes", json!([1., 4., 2.])),
        ("/classes", json!([1., 1., 4.])),
        ("/classes", json!([1., 2.])),
        ("/means", to_value(array![0.5, 0.5]).unwrap()),
        ("/means/data/1", json!(-0.1)),
        ("/categories/0", json!(["b", "a"])),
        ("/categories/1", json!(["x", "y", "y"])),
        ("/categories/1", json!(["x", "y"])),
        ("/categories", json!([])),
        ("/encodings", json!([saved["encodings"][0]])),
        ("/encodings/0/dim", json!([3, 2])),
        ("/encodings/1/data/0", json!(1.01)),
        ("/encodings/1/v", json!(9)),
    ] {
        let mut bad = saved.clone();
        *bad.pointer_mut(pointer).unwrap() = change;
        assert!(from_value::<TargetMap<String>>(bad).is_err(), "{pointer}");
    }
    let mut bad = saved;
    bad["held"] = Value::Null;
    assert!(from_value::<TargetMap<String>>(bad).is_err());
    Ok(())
}

// Independent two-pass estimates on physically gathered training values.
// No fold sorting, running moments or prefix/suffix merges.
fn direct(train: &[f64], group: &[f64], smooth: Option<f64>) -> f64 {
    let moments = |ys: &[f64]| {
        let n = ys.len() as f64;
        let mean = ys.iter().sum::<f64>() / n;
        let variance = ys.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        (mean, variance)
    };
    let (prior, variance) = moments(train);
    if group.is_empty() || (smooth.is_none() && variance == 0.) {
        return prior;
    }
    let (mean, within) = moments(group);
    let n = group.len() as f64;
    let count = smooth.unwrap_or_else(|| within / variance);
    (n * mean + count * prior) / (n + count)
}

#[test]
fn all_five_row_binary_categories_exclude_the_entire_held_fold() -> Result<()> {
    // All 32 binary columns, a missing-value category, a deliberately
    // unknown key with training rows, and a key unique to each fold.
    let y = array![-3., 1., 5., 1., 8.];
    let mut vocab = vec![vec![0., 1.]; 32];
    vocab.extend([vec![f64::NAN], vec![0.], vec![0., 1., 2.]]);
    for ids in three_folds(5) {
        let x = Matrix::from_shape_fn((5, vocab.len()), |(i, j)| match j {
            0..32 => ((j >> i) & 1) as f64,
            32 if i % 2 == 0 => f64::NAN,
            32 | 33 => 9.,
            _ => ids[i] as f64,
        });
        for smooth in [None, Some(0.), Some(2.5)] {
            let cfg = TargetEncoder {
                target_type: TargetType::Continuous,
                categories: Some(vocab.clone()),
                smooth,
                ..Default::default()
            };
            let (fit, z) = cfg.fit_transform_with_folds(&x, &y, &ids)?;
            let inference = fit.transform(&x)?;
            for f in 0..3 {
                let test = |i: usize| ids[i] == f;
                let train: Vec<_> = (0..5).filter(|&i| !test(i)).map(|i| y[i]).collect();
                let changed = Vector::from_shape_fn(5, |i| if test(i) { 1e100 } else { y[i] });
                let (new_map, other) = cfg.fit_transform_with_folds(&x, &changed, &ids)?;
                assert_ne!(fit.target_mean(), new_map.target_mean());
                for i in (0..5).filter(|&i| test(i)) {
                    for j in 0..x.ncols() {
                        let key = x[[i, j]];
                        let matches = |r: usize| {
                            let v = x[[r, j]];
                            key != 9. && (v == key || (v.is_nan() && key.is_nan()))
                        };
                        let group: Vec<_> = (0..5)
                            .filter(|&r| !test(r) && matches(r))
                            .map(|r| y[r])
                            .collect();
                        let all: Vec<_> = (0..5).filter(|&r| matches(r)).map(|r| y[r]).collect();
                        let expected = direct(&train, &group, smooth);
                        let full = direct(y.as_slice().unwrap(), &all, smooth);
                        assert!((z[[i, j]] - expected).abs() < 1e-12);
                        assert!((inference[[i, j]] - full).abs() < 1e-12);
                        assert_eq!(z[[i, j]].to_bits(), other[[i, j]].to_bits());
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn a_class_absent_from_training_still_has_its_original_column() -> Result<()> {
    // Refitting the class dictionary on the complement would collapse
    // columns or turn a one-class binary training set into all zeros.
    let x = Array2::from_shape_fn((6, 2), |(i, j)| if j == 0 { i % 2 } else { i });
    for ids in three_folds(6) {
        for (kind, count) in [(TargetType::Binary, 2), (TargetType::Multiclass, 3)] {
            let y = Vector::from_shape_fn(6, |i| [-2., 1., 4.][i % count]);
            for smooth in [None, Some(0.), Some(2.5)] {
                let cfg = TargetEncoder {
                    target_type: kind,
                    smooth,
                    ..Default::default()
                };
                let (map, z) = cfg.fit_transform_with_folds(&x, &y, &ids)?;
                let width = if count == 2 { 1 } else { count };
                assert_eq!(z.dim(), (6, 2 * width));
                assert_eq!(map.classes(), &[-2., 1., 4.][..count]);
                for i in 0..6 {
                    // Every class occurs at least twice. Relabeling one
                    // example changes the full prior but keeps all columns.
                    let mut changed = y.clone();
                    changed[i] = y[(i + 1) % 6];
                    let (new_map, other) = cfg.fit_transform_with_folds(&x, &changed, &ids)?;
                    assert_eq!(map.classes(), new_map.classes());
                    assert_ne!(map.target_mean(), new_map.target_mean());
                    for r in (0..6).filter(|&r| ids[r] == ids[i]) {
                        for j in 0..z.ncols() {
                            assert_eq!(z[[r, j]].to_bits(), other[[r, j]].to_bits());
                        }
                    }
                    for c in 0..width {
                        let class = if count == 2 { 1 } else { c };
                        let target = |r| f64::from(r % count == class);
                        let train: Vec<_> =
                            (0..6).filter(|&r| ids[r] != ids[i]).map(target).collect();
                        let group: Vec<_> = (0..6)
                            .filter(|&r| ids[r] != ids[i] && r % 2 == i % 2)
                            .map(target)
                            .collect();
                        let expected = direct(&train, &group, smooth);
                        assert!((z[[i, c]] - expected).abs() < 1e-12);
                        let prior = direct(&train, &[], smooth);
                        assert!((z[[i, width + c]] - prior).abs() < 1e-12);
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn balanced_class_counts_keep_their_tie_across_fold_and_row_orders() -> Result<()> {
    // The second class comes first in the input, but the class axis is
    // sorted. Four successive ones followed by four zeros used to give
    // the second class a strict lead even with one constant category.
    let y = array![1., 1., 1., 1., 0., 0., 0., 0., 1., 0.];
    let x = Array2::from_shape_fn((10, 2), |(i, j)| if j == 0 { 0 } else { i });
    for folds in [
        array![0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
        array![2, 0, 2, 0, 2, 0, 2, 0, 1, 1],
    ] {
        for target_type in [TargetType::Binary, TargetType::Multiclass] {
            for smooth in [None, Some(0.), Some(1.)] {
                let cfg = TargetEncoder {
                    target_type,
                    smooth,
                    ..Default::default()
                };
                let (map, held) = cfg.fit_transform_with_folds(&x, &y, &folds)?;
                assert!(held.iter().all(|&v| v == 0.5));
                assert!(map.target_mean().iter().all(|&v| v == 0.5));
                let queries = array![[0, 10], [1, 11]];
                assert!(map.transform(&queries)?.iter().all(|&v| v == 0.5));
                assert_eq!(map.encodings(), cfg.fit(&x, &y)?.encodings());
            }
        }
    }
    Ok(())
}

#[test]
fn complements_match_independent_refits_without_using_validation_targets() -> Result<()> {
    let x = Array2::from_shape_fn((103, 3), |(i, j)| i % (5 + j * 9));
    let y = Vector::from_shape_fn(103, |i| ((i * 7) % 19) as f64 + 0.32);
    let ids = Labels::from_shape_fn(103, |i| (i * 13) % 9);
    for smooth in [None, Some(0.), Some(3.5)] {
        let cfg = TargetEncoder {
            target_type: TargetType::Continuous,
            smooth,
            ..Default::default()
        };
        let (fit, z) = cfg.fit_transform_with_folds(&x, &y, &ids)?;
        for f in 0..9 {
            let (train, test): (Vec<_>, Vec<_>) = (0..x.nrows()).partition(|&i| ids[i] != f);
            let expected = cfg
                .fit(&x.select(Axis(0), &train), &y.select(Axis(0), &train))?
                .transform(&x.select(Axis(0), &test))?;
            assert!(
                (z.select(Axis(0), &test) - expected)
                    .iter()
                    .all(|v| v.abs() < 1e-12)
            );
        }
        let mut changed = y.clone();
        for (i, v) in changed.iter_mut().enumerate() {
            if ids[i] == 3 {
                *v = 1e120;
            }
        }
        let (_, other) = cfg.fit_transform_with_folds(&x, &changed, &ids)?;
        for i in 0..x.nrows() {
            if ids[i] == 3 {
                assert_eq!(z.row(i), other.row(i));
            }
        }
        assert!(
            (fit.transform(&x)? - cfg.fit(&x, &y)?.transform(&x)?)
                .iter()
                .all(|v| v.abs() < 1e-12)
        );
    }
    Ok(())
}

#[test]
fn auto_smoothing_keeps_a_singleton_when_the_variance_rounds_to_zero() -> Result<()> {
    let tiny = 2_f64.powi(-537);
    let x = array![[0], [1], [2], [3], [3]];
    let y = array![0., 0., 0., tiny, 0.];
    let cfg = TargetEncoder {
        target_type: TargetType::Continuous,
        ..Default::default()
    };
    // The first four targets have nonzero scatter (one subnormal unit),
    // but dividing by four rounds to zero. Every category is a singleton.
    let first = &[0, 1, 2, 3];
    let map = cfg.fit(&x.select(Axis(0), first), &y.select(Axis(0), first))?;
    assert_eq!(map.transform(&x)?.column(0), array![0., 0., 0., tiny, tiny]);
    let (_, z) = cfg.fit_transform_with_folds(&x, &y, &array![0, 0, 0, 0, 1])?;
    assert_eq!(z[[4, 0]], tiny);
    Ok(())
}

#[test]
fn smoothing_preserves_constant_targets_even_when_halves_round_to_zero() -> Result<()> {
    let cfg = TargetEncoder {
        target_type: TargetType::Continuous,
        smooth: Some(1.),
        ..Default::default()
    };
    let x = array![[0], [0], [1]];
    let y = Vector::from_elem(3, f64::from_bits(1));
    let (fit, z) = cfg.fit_transform_with_folds(&x, &y, &array![0, 1, 1])?;
    assert_eq!(z.column(0), y);
    assert_eq!(fit.transform(&x)?.column(0), y);
    Ok(())
}

#[test]
fn a_small_prior_survives_a_local_weight_that_rounds_to_one() -> Result<()> {
    let x = array![[0], [1], [0], [1]];
    let folds = array![0, 0, 1, 1];
    for (kind, high) in [
        (TargetType::Binary, 1.),
        (TargetType::Continuous, 2_f64.powi(401)),
    ] {
        // The local mean at 0 is zero. Its prior is high/2. The total
        // mass rounds to 1 on the complement and 2 on the full data.
        for s in [2_f64.powi(-55), f64::from_bits(1)] {
            let cfg = TargetEncoder {
                target_type: kind,
                smooth: Some(s),
                ..Default::default()
            };
            let y = array![0., high, 0., high];
            let (map, held) = cfg.fit_transform_with_folds(&x, &y, &folds)?;
            let contribution = (high / 2.) * s;
            assert_eq!(held[[0, 0]], contribution);
            assert_eq!(map.transform(&x)?[[0, 0]], contribution / 2.);
        }
    }
    Ok(())
}

#[test]
fn absent_pair_rounds_the_prior_only_after_including_the_smoothing_mass() -> Result<()> {
    // The second half holds out the only (red, 1). Both red and class 1
    // survive in training. For s = 3 units the held estimate s/(2*(1+s))
    // is just below 1.5 units, not a tie that rounds to two.
    let x = array![["red"], ["blue"], ["red"], ["blue"]];
    let y = array![0., 1., 1., 0.];
    let folds = array![0, 0, 1, 1];
    for units in [1, 3, 7, 9, (1 << 52) - 1, (1 << 53) - 1] {
        for target_type in [TargetType::Binary, TargetType::Multiclass] {
            let cfg = TargetEncoder {
                target_type,
                smooth: Some(f64::from_bits(units)),
                ..Default::default()
            };
            let (map, held) = cfg.fit_transform_with_folds(&x, &y, &folds)?;
            let c = held.ncols() - 1;
            assert_eq!(held[[2, c]].to_bits(), units / 2);
            assert_eq!(map.transform(&array![["red"]])?[[0, c]], 0.5);
        }
    }
    Ok(())
}

#[test]
fn adaptive_smoothing_keeps_the_small_within_category_scatter() -> Result<()> {
    let x = array![[0], [0], [1], [1], [0], [0], [1], [1]];
    let folds = array![0, 0, 0, 0, 1, 1, 1, 1];
    let cfg = TargetEncoder {
        target_type: TargetType::Continuous,
        ..Default::default()
    };
    for power in [30, 400, 536, 537] {
        let t = 2_f64.powi(-power);
        // Category 0 has mean zero and variance t². The training mean
        // is 1/4 and variance 1/16 + t²/2. Even when t² is one subnormal
        // unit, the final prior contribution is two units (one at query).
        let y = array![-t, t, 0.5, 0.5, -t, t, 0.5, 0.5];
        let (map, held) = cfg.fit_transform_with_folds(&x, &y, &folds)?;
        assert_eq!(held[[0, 0]], 2. * (t * t));
        assert_eq!(map.transform(&x)?[[0, 0]], t * t);
    }
    Ok(())
}

#[test]
fn smoothing_handles_overflowing_and_cancelling_products() -> Result<()> {
    let x = array![[0], [1]];
    let mut cfg = TargetEncoder {
        target_type: TargetType::Continuous,
        smooth: Some(f64::MAX),
        ..Default::default()
    };
    let map = cfg.fit(&x, &array![0., 8.])?;
    assert_eq!(map.transform(&x)?.column(0), array![4., 4.]);
    // The prior is 1. The two terms -1 and 1-epsilon/2 cancel except
    // for the low bit. Rounding both shares to 1/2 would erase it.
    cfg.smooth = Some(1_f64.next_down());
    let map = cfg.fit(&x, &array![-1., 3.])?;
    assert_eq!(map.transform(&x)?[[0, 0]], -f64::EPSILON / 4.);
    Ok(())
}

#[test]
fn multiclass_smoothing_keeps_each_prior_without_normalizing_the_block() -> Result<()> {
    let x = array![[0], [0], [1], [0], [0], [1]];
    let y = array![0., 1., 2., 0., 1., 2.];
    let folds = array![0, 0, 0, 1, 1, 1];
    let mut cfg = TargetEncoder::default();
    let (map, held) = cfg.fit_transform_with_folds(&x, &y, &folds)?;
    // With two local rows, the first two indicators each have variance
    // 1/4 against a prior variance of 2/9. The last has none.
    for (row, expected) in [
        (held.row(0), 11. / 25.),
        (map.encodings()[0].row(0), 19. / 41.),
    ] {
        assert!((row[0] - expected).abs() < 1e-15);
        assert!((row[1] - expected).abs() < 1e-15);
        assert_eq!(row[2], 0.);
    }
    let s = 2_f64.powi(-55);
    cfg.smooth = Some(s);
    let (map, held) = cfg.fit_transform_with_folds(&x, &y, &folds)?;
    assert!((held[[0, 2]] / s - 1. / 6.).abs() < 1e-15);
    assert!((map.encodings()[0][[0, 2]] / s - 1. / 12.).abs() < 1e-15);
    Ok(())
}

#[test]
fn subnormal_scatter_retains_nontrivial_weights_and_between_fold_variation() -> Result<()> {
    let cfg = TargetEncoder {
        target_type: TargetType::Continuous,
        ..Default::default()
    };
    let tiny = 2_f64.powi(-537);
    // Population variance is one subnormal unit. The first category
    // (2*tiny, 0) has the same variance. Its weight must be 2/3.
    let x = array![[1], [0], [0], [1], [1], [1], [1], [1]];
    let y = array![-2., 2., 0., 0., 0., 0., 0., 0.];
    let ordinary = cfg.fit(&x, &y)?.transform(&array![[0]])?;
    let scaled = cfg.fit(&x, &(&y * tiny))?.transform(&array![[0]])?;
    assert_eq!(ordinary[[0, 0]], 2. / 3.);
    assert_eq!(scaled[[0, 0]] / tiny, ordinary[[0, 0]]);

    // Eight copies per fold give a mass of four. The square alone is
    // too small to represent, but the correction is one subnormal unit.
    let ids = Labels::from_shape_fn(16, |i| i / 8);
    let x = Array2::from_shape_fn((16, 1), |(i, _)| ids[i]);
    let y = ids.mapv(|id| id as f64 * (tiny / 2.));
    let (map, _) = cfg.fit_transform_with_folds(&x, &y, &ids)?;
    assert_eq!(map.transform(&x)?.column(0), y);
    Ok(())
}

#[test]
fn a_finite_fold_complement_can_have_an_unrepresentable_squared_gap() -> Result<()> {
    let cfg = TargetEncoder {
        target_type: TargetType::Continuous,
        ..Default::default()
    };
    let x = array![[0], [0], [1]];
    let y = array![0., -7e153, 7e153];
    // Excluding row zero merges two singletons. The squared mean gap
    // overflows before multiplication by 1/2, but their scatter fits.
    let expected = cfg
        .fit(&array![[0], [1]], &array![-7e153, 7e153])?
        .transform(&array![[0]])?;
    assert_eq!(expected[[0, 0]], y[1]);
    for ids in [array![0, 1, 2], array![1, 0, 2], array![1, 2, 0]] {
        let (map, z) = cfg.fit_transform_with_folds(&x, &y, &ids)?;
        assert_eq!(z[[0, 0]], expected[[0, 0]]);
        assert!(
            z.iter()
                .chain(map.transform(&x)?.iter())
                .all(|v| v.is_finite())
        );
    }
    Ok(())
}

#[test]
fn adaptive_smoothing_reports_a_fold_scatter_that_overflows_only_in_reverse() -> Result<()> {
    // The first row is the mean of the other three. The full forward
    // scatter fits just below MAX, but the reverse suffix rounds up to
    // infinity. A global check alone lets infinity/infinity reach row 0.
    let u = (f64::MAX / (26. / 3.)).sqrt();
    let y = array![-(4. / 3.) * u, -2. * u, -3. * u, u];
    let x = array![[0], [0], [0], [1]];
    let ids = array![0, 1, 2, 3];
    let mut cfg = TargetEncoder {
        target_type: TargetType::Continuous,
        ..Default::default()
    };
    assert_eq!(
        cfg.fit_transform_with_folds(&x, &y, &ids)
            .map(|(_, z)| z[[0, 0]]),
        Err("target moments overflow")
    );
    // A fixed prior count uses just the means of the two complements.
    cfg.smooth = Some(2.);
    let (_, z) = cfg.fit_transform_with_folds(&x, &y, &ids)?;
    assert!((z[[0, 0]] / u - (-2.5 - 4. / 3.) / 2.).abs() < 1e-14);
    Ok(())
}

#[test]
fn multiclass_blocks_and_unseen_categories_use_class_order() -> Result<()> {
    let x = array![
        ["a", "d"],
        ["b", "d"],
        ["a", "c"],
        ["b", "c"],
        ["a", "d"],
        ["b", "d"]
    ];
    let y = array![9., -3., 7., 9., 9., 7.];
    let cfg = TargetEncoder {
        smooth: Some(1.),
        cv: 2,
        seed: 53,
        ..Default::default()
    };
    let (model, train) = cfg.fit_transform(&x, &y)?;
    assert_eq!(model.target_type(), TargetType::Multiclass);
    assert_eq!(model.classes(), [-3., 7., 9.]);
    assert_eq!(train.dim(), (6, 6));
    let z = model.transform(&array![["a", "new"]])?;
    assert!(
        (z - array![[1. / 24., 1. / 3., 5. / 8., 1. / 6., 1. / 3., 0.5]])
            .mapv(f64::abs)
            .sum()
            < 1e-13
    );
    for row in train.rows() {
        for block in row.to_vec().as_chunks::<3>().0 {
            assert!((block.iter().sum::<f64>() - 1.).abs() < 1e-12);
        }
    }
    Ok(())
}

#[test]
fn automatic_folds_use_encounter_order_but_priors_use_class_order() -> Result<()> {
    // First appearances: 20, -5, 10. The second class wraps to fold
    // zero, so the three test lists are [0,1,2], [3,5] and [4,6].
    let y = array![20., -5., 10., 20., -5., 10., 10.];
    let x = Array2::from_shape_fn((7, 2), |(i, j)| if j == 0 { i } else { 99 });
    let cfg = TargetEncoder {
        categories: Some(vec![(0..7).collect(), vec![0]]),
        cv: 3,
        shuffle: false,
        ..Default::default()
    };
    let (fit, z) = cfg.fit_transform(&x, &y)?;
    assert_eq!(fit.classes(), [-5., 10., 20.]);
    for (i, row) in z.rows().into_iter().enumerate() {
        let expected = match i {
            0..=2 => [0.25, 0.50, 0.25],
            3 | 5 => [0.4, 0.4, 0.2],
            _ => [0.2, 0.4, 0.4],
        };
        // A held-only category and a deliberately unknown category.
        for c in 0..3 {
            assert!((row[c] - expected[c]).abs() < 1e-14);
            assert_eq!(row[c], row[3 + c]);
        }
    }
    Ok(())
}

#[test]
fn missing_known_unobserved_and_unknown_categories() -> Result<()> {
    let x = array![[0.], [0.], [1.], [f64::NAN], [f64::NAN]];
    let y = array![10., 10., 20., 20., 20.];
    let cfg = TargetEncoder {
        smooth: Some(0.),
        categories: Some(vec![vec![0., 1., 2., f64::NAN]]),
        ..Default::default()
    };
    let fit = cfg.fit(&x, &y)?;
    assert_eq!(fit.target_type(), TargetType::Binary);
    let z = fit.transform(&array![[0.], [1.], [2.], [3.], [f64::NAN]])?;
    assert!(
        (z - array![[0.], [1.], [0.6], [0.6], [1.]])
            .mapv(f64::abs)
            .sum()
            < 1e-14
    );
    Ok(())
}

#[test]
fn many_singletons_leave_one_out_without_a_fold_by_category_table() -> Result<()> {
    let n = 30_000;
    let x = Matrix::from_shape_fn((n, 1), |(i, _)| i as f64);
    let y = Vector::from_shape_fn(n, |i| i as f64 + 0.25);
    let cfg = TargetEncoder {
        cv: n,
        shuffle: false,
        ..Default::default()
    };
    let (fit, z) = cfg.fit_transform(&x, &y)?;
    let sum = y.sum();
    for i in 0..n {
        assert!((z[[i, 0]] - (sum - y[i]) / (n - 1) as f64).abs() < 1e-9);
    }
    assert_eq!(fit.transform(&x)?.column(0), y);
    Ok(())
}

#[test]
fn invalid_vocabulary_targets_and_fold_assignments_are_rejected() {
    let x = array![[1.], [2.], [3.]];
    let y = array![1., 2., 3.];
    let cfg = TargetEncoder::default();
    for ids in [array![0, 1], array![0, 2, 2], array![0, 0, 0]] {
        assert!(cfg.fit_transform_with_folds(&x, &y, &ids).is_err());
    }
    assert!(cfg.fit(&x, &array![1., 2., f64::NAN]).is_err());
    assert!(
        TargetEncoder {
            categories: Some(vec![vec![1., 1.]]),
            ..cfg
        }
        .fit(&x, &y)
        .is_err()
    );
}
