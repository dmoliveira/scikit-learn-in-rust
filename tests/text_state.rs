#![cfg(feature = "serde")]

mod checkpoint;
use checkpoint::{Test, reject};
use serde_json::{from_slice, from_value, json, to_value, to_vec};
use sklearn_rust::{
    array,
    feature_extraction::{
        CountVectorizer, DictVectorizer, TfidfOptions, TfidfTransformer, TfidfVectorizer,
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
