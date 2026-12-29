use sklearn_rust::{
    Array2, Result, array,
    preprocessing::{
        CategoryOptions,
        DecodedCategory::{Infrequent, Unknown, Value},
        DropCategory, MinFrequency, OrdinalEncoder, UnknownCategory,
    },
};

#[test]
fn select_matches_stable_sort_for_tied_and_absent_levels() -> Result<()> {
    let ids = [3, 1, 4, 0, 2].map(|i| u64::MAX - i);
    let query = Array2::from_shape_vec((5, 1), ids.to_vec()).unwrap();
    for n in 0..4usize.pow(5) {
        let counts = std::array::from_fn::<_, 5, _>(|i| (n >> (2 * i)) % 4);
        // This last row counts towards fractional thresholds but does not
        // belong to any declared category.
        let mut rows = vec![0];
        for (id, count) in ids.into_iter().zip(counts) {
            rows.extend(std::iter::repeat_n(id, count));
        }
        let x = Array2::from_shape_vec((rows.len(), 1), rows).unwrap();
        for (min_frequency, threshold) in [
            (None, 0.),
            (Some(MinFrequency::Count(2)), 2.),
            (Some(MinFrequency::Fraction(0.2)), 0.2 * x.nrows() as f64),
        ] {
            for cap in 1..=6 {
                // Independent oracle: remove the least frequent entries one
                // at a time, using a stable full sort to break equal counts.
                let mut order: Vec<_> = (0..5).collect();
                order.sort_by_key(|&i| counts[i]);
                let mut rare = Vec::new();
                for i in order {
                    if counts[i] as f64 >= threshold && 5 - rare.len() < cap {
                        break;
                    }
                    rare.push(i);
                }
                rare.sort();
                let model = CategoryOptions {
                    categories: Some(vec![ids.to_vec()]),
                    min_frequency,
                    max_categories: Some(cap),
                }
                .fit_ordinal(&x, Some(-1.))?;
                let codes = model.transform(&query)?;
                let width = 5 - rare.len().saturating_sub(1);
                assert_eq!(model.code_counts().collect::<Vec<_>>(), [width]);
                for i in 0..5 {
                    let expected = match rare.binary_search(&i) {
                        Ok(_) => 5 - rare.len(),
                        Err(before) => i - before,
                    };
                    assert_eq!(
                        codes[[i, 0]],
                        expected as f64,
                        "{counts:?}, {cap}, {threshold}"
                    );
                }
                assert_eq!(model.infrequent_indices(), [rare]);
            }
        }
    }
    Ok(())
}

#[test]
fn missing_codes_are_reserved_after_grouping_and_outside_the_pool() -> Result<()> {
    let nan = f64::NAN;
    let x = array![[7., nan], [9., nan], [9., nan], [4., nan], [nan, nan]];
    let options = CategoryOptions {
        max_categories: Some(2),
        ..Default::default()
    };
    let fit = |missing, unknown| {
        options
            .clone()
            .fit_ordinal_with_missing(&x, |v: &f64| v.is_nan(), missing, Some(unknown))
    };
    assert!(fit(1., 2.).is_err());
    assert!(fit(2., 1.).is_err());
    let model = fit(3., 2.)?;
    assert_eq!(model.code_counts().collect::<Vec<_>>(), [2, 0]);
    assert_eq!(
        model.missing_features().collect::<Vec<_>>(),
        [(0, 2), (1, 0)]
    );
    assert!(model.clone().with_missing_value(1.).is_err());
    assert!(
        OrdinalEncoder::fit(&array![[1]])?
            .with_missing_value(-1.)
            .is_err()
    );
    let changed = model.clone().with_missing_value(-7.)?;
    assert_eq!(
        changed.transform(&array![[nan, 2.], [4., nan]])?,
        array![[-7., 2.], [1., -7.]]
    );
    assert_eq!(model.infrequent_indices(), [vec![0, 1], vec![]]);
    let q = array![[9., 0.], [4., nan], [nan, nan], [0., 0.]];
    assert_eq!(
        model.transform(&q)?,
        array![[0., 2.], [1., 3.], [3., 3.], [2., 2.]]
    );
    let back = model.inverse_categories(&array![[3., 2.], [1., 3.], [0., 3.]])?;
    assert!(matches!(back[[0, 0]], Value(v) if v.is_nan()));
    assert_eq!(back[[0, 1]], Unknown);
    assert_eq!(back[[1, 0]], Infrequent);
    assert_eq!(back[[2, 0]], Value(&9.));
    assert!(model.inverse_categories(&array![[4., 3.]]).is_err());
    Ok(())
}

#[test]
fn route_unknowns_per_field_before_dropping_the_baseline() -> Result<()> {
    let x = array![["S", "a"], ["M", "b"], ["M", "a"], ["L", "b"]];
    let model = CategoryOptions {
        categories: Some(vec![vec!["L", "M", "S", "XL"], vec!["b", "a"]]),
        min_frequency: Some(MinFrequency::Count(2)),
        max_categories: None,
    }
    .fit_one_hot(
        &x,
        DropCategory::IfBinary,
        UnknownCategory::InfrequentIfExist,
    )?;
    assert_eq!(model.drop_indices(), Some(vec![Some(1), Some(0)]));
    let q = array![["M", "a"], ["XL", "b"], ["?", "?"], ["L", "b"]];
    let mut unseen = vec![];
    let z = model.transform_sparse_with_unknowns(&q, |j| unseen.push(j))?;
    assert_eq!(unseen, [0, 1]);
    assert_eq!(z.to_dense(), array![[0., 1.], [1., 0.], [1., 0.], [1., 0.]]);
    assert_eq!(model.transform(&q)?, z.to_dense());
    assert_eq!(model.empty_indicator_rows(&z, 0)?.collect::<Vec<_>>(), [0]);
    assert_eq!(
        model
            .empty_indicator_rows(&z.to_dense(), 1)?
            .collect::<Vec<_>>(),
        [1, 2, 3]
    );
    assert!(model.empty_indicator_rows(&z, 2).is_err());
    assert!(model.empty_indicator_rows(&array![[0.]], 0).is_err());
    let direct = model.inverse_categories(&z)?;
    let partial = model.recover_categories(&z)?;
    assert_eq!(direct[[1, 1]], Value(&"b"));
    assert_eq!(partial[[0, 0]], Value(&"M"));
    assert_eq!(partial[[1, 0]], Infrequent);
    assert_eq!(partial[[2, 1]], Unknown);
    drop((direct, partial));
    assert!(model.clone().with_dropped_categories(&["L", "a"]).is_err());
    let manual = model.with_dropped_categories(&["M", "a"])?;
    assert_eq!(manual.drop_indices(), Some(vec![Some(1), Some(1)]));
    assert_eq!(
        manual.transform(&q)?,
        array![[0., 0.], [1., 1.], [1., 0.], [1., 1.]]
    );
    Ok(())
}

#[test]
fn invalid_rules_and_untrusted_membership_are_rejected() {
    for minimum in [
        MinFrequency::Count(0),
        MinFrequency::Fraction(1.),
        MinFrequency::Fraction(0.),
        MinFrequency::Fraction(f64::NAN),
    ] {
        assert!(
            CategoryOptions {
                min_frequency: Some(minimum),
                ..Default::default()
            }
            .fit_ordinal(&array![[3]], None)
            .is_err()
        );
    }
    assert!(
        CategoryOptions {
            max_categories: Some(0),
            ..Default::default()
        }
        .fit_one_hot(&array![[3]], DropCategory::None, UnknownCategory::Ignore)
        .is_err()
    );
    for groups in [vec![], vec![vec![1, 0]], vec![vec![1, 1]], vec![vec![2]]] {
        assert!(
            OrdinalEncoder::from_grouped_categories_with_missing(
                vec![vec![1., 2., f64::NAN]],
                groups,
                |v| v.is_nan(),
                -1.
            )
            .is_err()
        );
    }
}

#[cfg(feature = "serde")]
#[test]
fn reload_checks_original_members_and_compact_baselines_separately() -> Result<()> {
    use serde_json::{from_value, json, to_value};
    use sklearn_rust::preprocessing::OneHotEncoder;
    let model = CategoryOptions {
        min_frequency: Some(MinFrequency::Count(2)),
        ..Default::default()
    }
    .fit_one_hot(
        &array![[1], [2], [2], [3], [3]],
        DropCategory::None,
        UnknownCategory::InfrequentIfExist,
    )?
    .with_dropped_categories(&[3])?;
    let record = to_value(model).unwrap();
    let loaded: OneHotEncoder<i32> = from_value(record.clone()).unwrap();
    assert_eq!(loaded.drop_indices(), Some(vec![Some(2)]));
    let z = loaded.transform_sparse(&array![[2], [3], [4]])?;
    assert_eq!(z.to_dense(), array![[1., 0.], [0., 0.], [0., 1.]]);
    assert_eq!(
        loaded.inverse_categories(&z)?,
        array![[Value(&2)], [Value(&3)], [Infrequent]]
    );
    for (key, invalid) in [
        ("manual", json!([2])),
        ("manual", json!([])),
        ("manual", json!([99])),
        ("drop", json!("First")),
        ("infrequent", json!([[3]])),
        ("infrequent", json!([[1, 1]])),
        ("infrequent", json!([[]])),
        ("ignore_unknown", json!(false)),
    ] {
        let mut corrupted = record.clone();
        corrupted[key] = invalid;
        assert!(from_value::<OneHotEncoder<i32>>(corrupted).is_err());
    }
    Ok(())
}
