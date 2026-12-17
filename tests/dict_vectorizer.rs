//! Selection preserves the requested order without changing the sorted
//! vocabulary contract used by checkpoints and sparse lookup.
use sklearn_rust::{
    Result, array,
    feature_extraction::{DictVectorizer, Record},
};

#[test]
fn selection_reorders_columns_but_not_keys_or_sparse_offsets() -> Result<()> {
    let rows = [
        Record::from([("a".into(), 1.), ("b".into(), 4.), ("z".into(), -0.)]),
        Record::new(),
        Record::from([("b".into(), 3.)]),
        Record::from([("z".into(), 2.)]),
    ];
    let model = DictVectorizer::fit(&rows);
    let (small, order) = model.restrict(&[2, 0])?;
    assert_eq!(order, [1, 0]);
    assert_eq!(small.vocabulary, ["a", "z"]);
    let sparse = small.transform_sparse(&rows)?;
    let dense = small.transform(&rows);
    assert_eq!(sparse.to_dense(), dense);
    let readings = small.inverse_transform(&sparse)?;
    assert_eq!(readings, small.inverse_transform(&dense)?);
    assert_eq!(readings[0], Record::from([("a".into(), 1.)]));
    assert!(readings[1].is_empty() && readings[2].is_empty());
    assert_eq!(readings[3], rows[3]);
    let (offsets, ids, values) = sparse.into_parts();
    assert_eq!(offsets, [0, 2, 2, 2, 3]);
    assert_eq!(ids, [0, 1, 1]);
    assert_eq!(values[1].to_bits(), (-0_f64).to_bits());
    assert!(model.restrict(&[1, 0, 1]).is_err());
    assert!(model.restrict(&[3]).is_err());
    assert!(model.inverse_transform(&dense).is_err());
    assert!(small.inverse_transform(&array![[1., f64::NAN]]).is_err());
    assert_eq!(model.vocabulary, ["a", "b", "z"]);
    let (empty, order) = model.restrict(&[])?;
    assert!(order.is_empty());
    assert_eq!(empty.transform(&rows).dim(), (4, 0));
    assert_eq!(empty.sparse_parts(&rows).0, [0; 5]);
    assert!(empty.transform_sparse(&rows).is_err());
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn restricted_dictionary_keeps_the_original_checked_encoding() {
    let model = DictVectorizer::fit(&[Record::from([
        ("green".into(), 1.),
        ("red".into(), 2.),
        ("blue".into(), 3.),
    ])]);
    let (small, _) = model.restrict(&[2, 0]).unwrap();
    let saved = serde_json::to_string(&small).unwrap();
    assert_eq!(saved, r#"["blue","red"]"#);
    let restored: DictVectorizer = serde_json::from_str(&saved).unwrap();
    assert_eq!(restored.vocabulary, small.vocabulary);
    for invalid in [r#"["red","blue"]"#, r#"["red","red"]"#] {
        assert!(serde_json::from_str::<DictVectorizer>(invalid).is_err());
    }
}
