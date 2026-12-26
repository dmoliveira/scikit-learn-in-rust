#![cfg(feature = "serde")]

mod checkpoint;
use checkpoint::{Test, reject};
use serde_json::{from_slice, from_value, json, to_value, to_vec};
use sklearn_rust::{
    array,
    csr::CsrMatrix,
    feature_extraction::{
        CountVectorizer, DictVectorizer, TfidfIndex, TfidfOptions, TfidfTransformer,
        TfidfVectorizer,
    },
    preprocessing::{PolynomialFeatures, PolynomialMap},
};

#[test]
fn reordering_words_changes_the_model_even_when_the_width_matches() -> Test {
    let docs = ["rust rust book", "rust code", "東京"];
    let query = ["rust code", "", "unseen", "book 東京"];
    for use_idf in [true, false] {
        let model = TfidfVectorizer::fit_with_options(
            &docs,
            TfidfOptions {
                use_idf,
                smooth_idf: false,
                ..Default::default()
            },
        )?;
        let state = to_value(&model)?;
        let restored: TfidfVectorizer = from_slice(&to_vec(&model)?)?;
        assert_eq!(restored.transform(&query), model.transform(&query));
        reject::<TfidfVectorizer>(
            &state,
            &[
                ("/dictionary", json!(["book", "rust", "code", "東京"])),
                ("/dictionary", json!(["book", "code", "code", "東京"])),
                ("/dictionary", json!(["book", "code", "rust"])),
                ("/dictionary/0", json!("")),
                ("/weighting/width", json!(3)),
                ("/weighting/options/use_idf", json!(!use_idf)),
            ],
        );
        if use_idf {
            // Unlike an arbitrary count matrix, every fitted word was observed.
            reject::<TfidfVectorizer>(
                &state,
                &[("/weighting/idf/0", json!(f64::INFINITY.to_bits()))],
            );
        }
    }
    assert!(from_value::<DictVectorizer>(json!([])).is_ok());
    assert!(from_value::<CountVectorizer>(json!([])).is_err());
    Ok(())
}

#[test]
fn only_unsmoothed_count_columns_can_have_infinite_idf() -> Test {
    let model = TfidfTransformer::fit_with_options(
        &array![[3., 0.], [1., 0.]],
        TfidfOptions {
            smooth_idf: false,
            norm: None,
            ..Default::default()
        },
    )?;
    let restored: TfidfTransformer = from_slice(&to_vec(&model)?)?;
    assert_eq!(restored.idf(), &array![1., f64::INFINITY]);
    reject::<TfidfTransformer>(
        &to_value(model)?,
        &[
            ("/width", json!(0)),
            ("/options/smooth_idf", json!(true)),
            ("/idf", json!([])),
            ("/idf/0", json!(0.9_f64.to_bits())),
            ("/idf/0", json!(f64::MAX.to_bits())),
            ("/idf/1", json!(f64::NEG_INFINITY.to_bits())),
            ("/idf/1", json!(f64::NAN.to_bits())),
        ],
    );
    Ok(())
}

#[test]
fn bm25_uses_raw_query_counts_and_keeps_corpus_order_after_reload() -> Test {
    let docs = array![[1., 2.], [1., 2.], [0., 0.], [0., 3.]];
    let fit = TfidfIndex::bm25(&docs)?;
    let restored: TfidfIndex = from_slice(&to_vec(&fit)?)?;
    let (scores, ids) = restored.top_k(&array![[3., 0.], [0., 0.]], 4)?;
    assert_eq!(ids, array![[0, 1, 2, 3], [0, 1, 2, 3]]);
    let expected = 3. * 2.2 * 2_f64.ln() / (1. + 1.2 * (0.25 + 0.75 * 3. / 2.25));
    assert!((scores[[0, 0]] - expected).abs() < 1e-14);
    assert_eq!(scores[[0, 0]], scores[[0, 1]]);
    assert!(scores.row(1).iter().all(|&v| v == 0.));
    assert!(TfidfIndex::bm25(&array![[-1., 1.]]).is_err());
    assert!(TfidfIndex::bm25(&array![[f64::MAX, f64::MAX]]).is_err());
    Ok(())
}

#[test]
fn sublinear_counts_agree_at_the_cache_boundary_and_between_integers() -> Test {
    let docs = array![[0., 0.1, 1., 2., 126.99, 127., 128., 1e100]];
    let opts = TfidfOptions {
        norm: None,
        use_idf: false,
        sublinear_tf: true,
        ..Default::default()
    };
    let fit = TfidfTransformer::fit_with_options(&docs, opts)?;
    let expected = docs.mapv(|x| if x == 0. { 0. } else { 1. + x.ln() });
    assert_eq!(fit.transform(&docs)?, expected);
    Ok(())
}

#[test]
fn an_index_keeps_the_original_feature_ids_in_a_wide_hash_space() -> Test {
    let width = 100_000_000;
    let docs = CsrMatrix::new(
        (3, width),
        vec![0, 1, 1, 2],
        vec![width - 1, 7],
        vec![2., 3.],
    )?;
    let opts = TfidfOptions {
        use_idf: false,
        ..Default::default()
    };
    let index = TfidfTransformer::fit_with_options(&docs, opts)?.index(&docs)?;
    let payload = to_vec(&index)?;
    assert!(payload.len() < 512);
    let restored: TfidfIndex = from_slice(&payload)?;
    let queries = CsrMatrix::new((2, width), vec![0, 1, 2], vec![7, 8], vec![1., 1.])?;
    let (scores, ids) = restored.top_k(&queries, 2)?;
    assert_eq!(scores, array![[1., 0.], [0., 0.]]);
    assert_eq!(ids, array![[2, 0], [0, 1]]);
    reject::<TfidfIndex>(
        &to_value(index)?,
        &[
            ("/terms", json!([7, 7])),
            ("/terms", json!([7, width])),
            ("/terms", json!([7])),
            ("/terms", json!(null)),
        ],
    );
    Ok(())
}

#[test]
fn polynomial_ranges_must_rebuild_a_contiguous_enumeration() -> Test {
    let x = array![[1., 2., 3.], [0., -2., 1.]];
    let model = PolynomialFeatures::new(3).fit(&x)?;
    let state = to_value(&model)?;
    let restored: PolynomialMap = from_value(state.clone())?;
    assert_eq!(restored.powers()?, model.powers()?);
    reject::<PolynomialMap>(
        &state,
        &[
            ("/0", json!(0)),
            ("/0", json!(usize::MAX)),
            ("/3", json!([0, 1])),
            ("/3", json!([1, 1])),
            ("/3", json!([1, 3])),
            ("/3", json!([3, 2])),
            ("/3", json!([usize::MAX])),
        ],
    );
    assert!(from_value::<PolynomialMap>(json!([3, false, true, [4]])).is_err());
    assert!(from_value::<PolynomialMap>(json!([3, false, false, []])).is_err());
    Ok(())
}
