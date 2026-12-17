use sklearn_rust::{Result, array, csr::CsrMatrix, preprocessing::*};

#[test]
fn target_codes_and_binary_decision_thresholds() -> Result<()> {
    let names = ["new", "closed", "open", "closed"];
    let enc = LabelEncoder::fit(&names)?;
    assert_eq!(enc.classes(), ["closed", "new", "open"]);
    assert_eq!(enc.transform(&names)?, array![1, 0, 2, 0]);
    assert_eq!(enc.inverse_transform(&enc.transform(&names)?)?, names);
    assert!(enc.transform(&["unknown"]).is_err());
    assert!(enc.inverse_transform(&array![3]).is_err());
    let bin = LabelBinarizer::fit(&[9, 2, 9])?.with_labels(-1., 1.)?;
    assert_eq!(bin.transform(&[2, 9, 99])?, array![[-1.], [1.], [-1.]]);
    assert_eq!(
        bin.inverse_transform(&array![[-0.3], [0.], [0.01]])?,
        [2, 2, 9]
    );
    assert!(bin.transform_sparse(&[2]).is_err());
    let multi = LabelBinarizer::fit(&names)?;
    assert_eq!(
        multi.transform_sparse(&names)?.to_dense(),
        multi.transform(&names)?
    );
    assert_eq!(multi.inverse_transform(&array![[0., 0.5, 0.5]])?, ["new"]);
    assert!(LabelEncoder::fit(&[1., f64::NAN]).is_err());
    Ok(())
}

#[test]
fn sparse_label_scores_match_dense_for_every_four_column_pattern() -> Result<()> {
    // Distinguish implicit zeros from stored ones, including signed zero.
    let alphabet = [None, Some(-2.), Some(-1.), Some(-0.), Some(1.)];
    let rows = alphabet.len().pow(4);
    let mut offsets = vec![0];
    let mut columns = Vec::new();
    let mut values = Vec::new();
    for mut index in 0..rows {
        for j in 0..4 {
            if let Some(v) = alphabet[index % alphabet.len()] {
                columns.push(j);
                values.push(v);
            }
            index /= alphabet.len();
        }
        offsets.push(columns.len());
    }
    let x = CsrMatrix::new((rows, 4), offsets, columns, values)?;
    let model = LabelBinarizer::fit(&[7, 2, 9, 5])?;
    assert_eq!(
        model.inverse_transform(&x)?,
        model.inverse_transform(&x.to_dense())?
    );
    let binary = LabelBinarizer::fit(&[2, 9])?;
    assert!(binary.inverse_transform(&x).is_err());
    let scores = CsrMatrix::new((3, 1), vec![0, 1, 1, 2], vec![0, 0], vec![-0.5, 0.5])?;
    assert_eq!(binary.inverse_at(&scores, -0.5)?, [2, 9, 9]);
    assert_eq!(binary.inverse_at(&scores, 0.)?, [2, 2, 9]);
    assert!(binary.inverse_at(&scores, f64::NAN).is_err());
    Ok(())
}

#[test]
fn wide_sparse_label_inverse_needs_only_the_stored_columns() -> Result<()> {
    let labels = (0..65_537).collect::<Vec<_>>();
    let model = LabelBinarizer::fit(&labels)?;
    let query = labels.iter().rev().step_by(17).copied().collect::<Vec<_>>();
    let scores = model.transform_sparse(&query)?;
    assert_eq!(scores.nnz(), query.len());
    assert_eq!(model.inverse_transform(&scores)?, query);
    Ok(())
}

#[test]
fn only_the_standalone_encoder_allows_an_empty_vocabulary() -> Result<()> {
    let enc = LabelEncoder::<usize>::fit(&[])?;
    assert!(enc.classes().is_empty());
    assert!(enc.inverse_transform(&enc.transform(&[])?)?.is_empty());
    assert!(enc.transform(&[0]).is_err());
    assert!(enc.inverse_transform(&array![0]).is_err());
    assert!(LabelBinarizer::<usize>::fit(&[]).is_err());
    assert!(MultiLabelBinarizer::<usize>::fit(&[vec![]]).is_err());
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn reload_rejects_reordered_classes_and_overlapping_indicator_values() {
    use serde_json::{from_value, json};

    for classes in [json!([1, 1]), json!([2, 1])] {
        assert!(from_value::<LabelEncoder<i32>>(classes.clone()).is_err());
        assert!(from_value::<MultiLabelBinarizer<i32>>(classes).is_err());
    }
    assert!(from_value::<LabelEncoder<i32>>(json!([])).is_ok());
    assert!(from_value::<MultiLabelBinarizer<i32>>(json!([])).is_err());
    for bad in [
        json!({"encoder": [], "neg": 0., "pos": 1.}),
        json!({"encoder": [1, 2], "neg": 1., "pos": 1.}),
        json!({"encoder": [1, 2], "neg": 0., "pos": 1., "width": 2}),
    ] {
        assert!(from_value::<LabelBinarizer<i32>>(bad).is_err());
    }
}

#[cfg(feature = "serde")]
#[test]
fn identical_one_hot_columns_can_decode_zero_differently() -> Result<()> {
    use serde_json::{from_value, json, to_value};

    let query = array![[2], [3], [4]];
    for (keys, drop, zero) in [
        (vec![1, 2, 3], DropCategory::First, Some(1)),
        (vec![2, 3], DropCategory::None, None),
    ] {
        let fitted = OneHotEncoder::from_categories(vec![keys], drop, true)?;
        let saved = to_value(fitted).unwrap();
        let loaded: OneHotEncoder<i32> = from_value(saved).unwrap();
        let z = loaded.transform_sparse(&query)?;
        assert_eq!(z.to_dense(), array![[1., 0.], [0., 1.], [0., 0.]]);
        assert_eq!(
            loaded.inverse_transform(&z)?,
            array![[Some(2)], [Some(3)], [zero]]
        );
    }
    for columns in [
        json!([]),
        json!([[1], []]),
        json!([[2, 2]]),
        json!([[3, 1]]),
    ] {
        let record = json!([columns, "First", true]);
        assert!(from_value::<OneHotEncoder<i32>>(record).is_err());
    }
    Ok(())
}

#[test]
fn multilabel_sparse_roundtrip_preserves_empty_rows_and_set_semantics() -> Result<()> {
    let train = vec![vec!["sun", "wind"], vec!["rain"], vec![]];
    let model = MultiLabelBinarizer::fit(&train)?;
    let y = vec![vec!["wind", "hail", "rain", "rain"], vec![], vec!["sun"]];
    let m = model.transform_sparse(&y)?;
    assert_eq!(m.nnz(), 3);
    assert_eq!(
        m.to_dense(),
        array![[1., 0., 1.], [0., 0., 0.], [0., 1., 0.]]
    );
    assert_eq!(
        model.inverse_transform(&m)?,
        [vec!["rain", "wind"], vec![], vec!["sun"]]
    );
    assert!(model.inverse_transform(&array![[0., 0.4, 1.]]).is_err());
    Ok(())
}

#[test]
fn declared_multilabel_positions_survive_empty_rows_and_missing_classes() -> Result<()> {
    let model = MultiLabelBinarizer::from_classes(vec![50, 10, 30, 20])?;
    let rows = [vec![20, 50, 50], vec![], vec![40, 40], vec![10, 20], vec![]];
    let z = model.transform_sparse(&rows)?;
    assert_eq!(z.shape(), (5, 4));
    let expected = [vec![50, 20], vec![], vec![], vec![10, 20], vec![]];
    assert_eq!(model.inverse_transform(&z)?, expected);
    assert_eq!(model.inverse_transform(&z.to_dense())?, expected);
    assert_eq!(
        z.into_parts(),
        (vec![0, 2, 2, 2, 4, 4], vec![0, 3, 1, 3], vec![1.; 4])
    );
    assert_eq!(model.transform(&[[30]])?, array![[0., 0., 1., 0.]]);
    assert!(MultiLabelBinarizer::from_classes(vec![50, 10, 50]).is_err());
    assert!(MultiLabelBinarizer::from_classes(vec![f64::NAN]).is_err());
    assert!(model.transform_sparse(&rows[..0]).is_err());
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn multilabel_reload_rebuilds_the_search_index_only_from_valid_classes() -> Result<()> {
    use serde_json::{from_value, json, to_value};

    for keys in [vec![1, 2, 3], vec![3, 1, 2]] {
        let model = MultiLabelBinarizer::from_classes(keys.clone())?;
        let saved = to_value(model).unwrap();
        if keys.is_sorted() {
            assert_eq!(saved, json!(keys));
        }
        let restored: MultiLabelBinarizer<i32> = from_value(saved).unwrap();
        assert_eq!(restored.classes(), keys);
        assert_eq!(
            restored.transform(&[[keys[0], keys[2]]])?,
            array![[1., 0., 1.]]
        );
    }
    for bad in [
        json!([[2, 1]]),
        json!({"classes": []}),
        json!({"classes": [3, 1, 3]}),
        json!({"classes": [2, 1], "search": [0, 1]}),
    ] {
        assert!(from_value::<MultiLabelBinarizer<i32>>(bad).is_err());
    }
    Ok(())
}

#[test]
fn categorical_unknowns_and_dropped_baselines_share_a_fixed_schema() -> Result<()> {
    let train = array![["tea", "M"], ["coffee", "S"], ["tea", "L"]];
    let query = array![["tea", "S"], ["coffee", "XXL"]];
    let encoder = OrdinalEncoder::fit(&train)?;
    assert!(encoder.transform(&query).is_err());
    let encoder = encoder.with_unknown_value(-1.)?;
    let z = encoder.transform(&query)?;
    assert_eq!(z, array![[1., 2.], [0., -1.]]);
    let decoded = array![[Some("tea"), Some("S")], [Some("coffee"), None]];
    assert_eq!(encoder.inverse_transform(&z)?, decoded);
    assert!(encoder.with_unknown_value(2.).is_err());
    let enc = OneHotEncoder::fit_with_options(&train, DropCategory::IfBinary, true)?;
    assert_eq!(enc.drop_indices(), Some(vec![Some(0), None]));
    let columns = enc.categories().map(|col| col.to_vec()).collect();
    let (drop, ignore) = enc.options();
    let restored = OneHotEncoder::from_categories(columns, drop, ignore)?;
    assert_eq!(restored.transform(&query)?, enc.transform(&query)?);
    for bad in [vec![], vec![vec![]], vec![vec![1, 1]], vec![vec![2, 1]]] {
        assert!(OneHotEncoder::from_categories(bad, drop, ignore).is_err());
    }
    assert!(OneHotEncoder::from_categories(vec![vec![f64::NAN]], drop, ignore).is_err());
    let hot = enc.transform_sparse(&query)?;
    assert_eq!(hot.to_dense(), array![[1., 0., 0., 1.], [0., 0., 0., 0.]]);
    assert_eq!(enc.inverse_transform(&hot)?, decoded);
    let known = array![[Some("tea"), Some("S")], [None, None]];
    assert_eq!(enc.inverse_partial(&hot)?, known);
    assert_eq!(restored.inverse_partial(&hot.to_dense())?, known);
    assert!(enc.inverse_transform(&array![[0., 1., 0., 1.]]).is_err());
    assert!(
        OneHotEncoder::fit(&train)?
            .transform_sparse(&query)
            .is_err()
    );
    Ok(())
}

#[test]
fn only_a_strict_vocabulary_can_certify_a_dropped_singleton() -> Result<()> {
    let x = array![[3, 5, 7], [3, 6, 7]];
    for ignore in [false, true] {
        let model = OneHotEncoder::fit_with_options(&x, DropCategory::First, ignore)?;
        let z = model.transform_sparse(&x)?;
        assert_eq!(z.shape(), (2, 1));
        assert_eq!(model.inverse_transform(&z)?, x.mapv(Some));
        let expected = if ignore {
            array![[None, None, None], [None, Some(6), None]]
        } else {
            x.mapv(Some)
        };
        assert_eq!(model.inverse_partial(&z)?, expected);
        assert!(model.inverse_partial(&array![[0.5]]).is_err());
        assert!(model.inverse_partial(&array![[1., 0.]]).is_err());
    }
    Ok(())
}

#[test]
fn ordinal_observed_missing_is_feature_local_and_not_an_unknown() -> Result<()> {
    let nan = f64::NAN;
    let x = array![[nan, 2., nan], [4., 3., nan], [4., 7., nan]];
    let query = array![[nan, nan, nan], [4., 3., 42.]];
    let fit = OrdinalEncoder::fit_with_missing(&x, |v| v.is_nan(), 1.)?;
    let values: Vec<_> = fit.categories().collect();
    assert_eq!(values[0][0], 4.);
    assert!(values[0][1].is_nan());
    assert_eq!(values[1], [2., 3., 7.]);
    assert!(values[2].len() == 1 && values[2][0].is_nan());
    assert!(fit.transform(&query).is_err());
    let fit = fit.with_unknown_value(-1.)?;
    let z = fit.transform(&query)?;
    assert_eq!(z, array![[1., -1., 1.], [0., 1., -1.]]);
    let strided = query.t().as_standard_layout().into_owned().reversed_axes();
    let ptr = strided.as_ptr();
    let encoded = fit.transform_owned(strided)?;
    assert_eq!(encoded.as_ptr(), ptr);
    assert_eq!(encoded, z);
    let decoded = fit.inverse_transform(&z)?;
    assert!(decoded[[0, 0]].unwrap().is_nan());
    assert!(decoded[[0, 2]].unwrap().is_nan());
    assert_eq!(decoded[[0, 1]], None);
    assert_eq!(decoded[[1, 1]], Some(3.));
    assert_eq!(decoded[[1, 2]], None);
    assert!(fit.with_unknown_value(2.).is_err());
    assert!(OrdinalEncoder::fit_with_missing(&x, |v| v.is_nan(), 0.).is_err());
    assert!(OrdinalEncoder::fit(&x).is_err());
    Ok(())
}

#[test]
fn ordinal_missing_marker_need_not_be_ordered_last() -> Result<()> {
    let x = array![["?"], ["west"], ["east"]];
    let enc =
        OrdinalEncoder::fit_with_missing(&x, |v| *v == "?", f64::NAN)?.with_unknown_value(-1.)?;
    assert_eq!(enc.categories().next().unwrap(), ["east", "west", "?"]);
    let z = enc.transform(&array![["east"], ["?"], ["north"]])?;
    assert!(z[[1, 0]].is_nan());
    assert_eq!(
        enc.inverse_transform(&z)?,
        array![[Some("east")], [Some("?")], [None]]
    );
    Ok(())
}

#[test]
fn ordinal_schema_reconstructs_the_searchable_prefix_and_rejects_ambiguous_codes() -> Result<()> {
    let restore =
        |columns, code| OrdinalEncoder::from_categories_with_missing(columns, |v| *v == "?", code);
    // Missing markers are stored after the searchable keys, even if the
    // marker sorts first. The last column has no searchable keys at all.
    let model =
        restore(vec![vec!["a", "?"], vec!["a", "b"], vec!["?"]], 1.)?.with_unknown_value(-1.)?;
    let query = array![["?", "?", "a"], ["a", "b", "?"]];
    assert_eq!(
        model.transform(&query)?,
        array![[1., -1., -1.], [0., 1., 1.]]
    );
    assert!(model.with_unknown_value(1.).is_err());
    for columns in [
        vec![],
        vec![vec![]],
        vec![vec!["a", "a"]],
        vec![vec!["b", "a", "?"]],
        vec![vec!["?", "a"]],
        vec![vec!["?", "?"]],
    ] {
        assert!(restore(columns, -1.).is_err());
    }
    for invalid in [0., 0.5, f64::INFINITY] {
        assert!(restore(vec![vec!["a", "?"]], invalid).is_err());
    }
    Ok(())
}

#[test]
fn numeric_and_constant_columns_roundtrip_without_dense_expansion() -> Result<()> {
    let x = sklearn_rust::Matrix::from_shape_fn(
        (10000, 3),
        |(i, j)| if j == 1 { i as f64 } else { 4. },
    );
    let enc = OneHotEncoder::fit_with_options(&x, DropCategory::First, false)?;
    let z = enc.transform_sparse(&x)?;
    assert_eq!(z.shape(), (10000, 9999));
    assert_eq!(z.nnz(), 9999);
    assert_eq!(enc.inverse_transform(&z)?, x.mapv(Some));
    Ok(())
}
