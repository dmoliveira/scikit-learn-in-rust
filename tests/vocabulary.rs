use sklearn_rust::{
    Result, array,
    feature_extraction::{
        DocumentFrequency::{Count, Fraction},
        HashAnalyzer, HashingOptions, TermIndex, TfidfOptions, TfidfTransformer, VocabularyBuilder,
    },
};

#[test]
fn document_frequencies_ignore_stored_zeros_and_repeated_counts() -> Result<()> {
    use sklearn_rust::csr::CsrMatrix;
    let counts = CsrMatrix::new(
        (3, 4),
        vec![0, 2, 2, 5],
        vec![0, 1, 0, 2, 3],
        vec![9., -0., 1., 0.5, 0.],
    )?;
    let expected = array![2., 0., 1., 0.];
    assert_eq!(TfidfTransformer::document_frequencies(&counts)?, expected);
    assert_eq!(
        TfidfTransformer::document_frequencies(&counts.to_dense())?,
        expected
    );
    assert!(TfidfTransformer::document_frequencies(&array![[-1., 0.]]).is_err());
    let huge = CsrMatrix::new((1, usize::MAX), vec![0, 0], vec![], vec![])?;
    assert!(TfidfTransformer::document_frequencies(&huge).is_err());
    assert!(TfidfTransformer::fit(&huge).is_err());
    Ok(())
}

#[test]
fn inclusive_document_bounds_use_all_rows_and_remap_counts_in_place() -> Result<()> {
    let opts = HashingOptions::default();
    let mut train = VocabularyBuilder::new(None, false, true)?;
    for doc in ["zinc ZINC all ash", "", "all ash leaf", "all zinc"] {
        train.push(doc, &opts)?;
    }
    let mut fit = train.finish(Fraction(0.5), Fraction(0.5), None)?;
    assert_eq!(fit.rows(), 4);
    assert_eq!(fit.terms(), ["ash", "zinc"]);
    assert_eq!(fit.document_frequencies(), [2, 2]);
    assert_eq!(fit.totals(), [2, 3]);
    for bad in [&[][..], &[0, 0], &[1, 0], &[2]] {
        assert!(fit.select(bad).is_err());
    }
    assert_eq!(
        fit.entries(),
        Some((&[0, 1, 0, 1][..], &[1., 2., 1., 1.][..]))
    );
    fit.select(&[1])?;
    let (terms, counts) = fit.into_parts()?;
    assert_eq!(terms, ["zinc"]);
    assert_eq!(
        counts.unwrap().into_parts(),
        (vec![0, 1, 1, 1, 2], vec![0, 0], vec![2., 1.])
    );
    Ok(())
}

#[test]
fn fit_only_and_training_rows_agree_at_a_tied_budget() -> Result<()> {
    for (binary, expected) in [(false, ["ash", "zinc"]), (true, ["ash", "leaf"])] {
        for retain in [false, true] {
            let mut train = VocabularyBuilder::new(None, binary, retain)?;
            for doc in ["zinc zinc zinc", "leaf ash", "leaf ash"] {
                train.push_tokens(doc.split_whitespace());
            }
            let fit = train.finish(Count(1), Count(3), Some(2))?;
            assert_eq!(fit.terms(), expected);
            let (terms, matrix) = fit.into_parts()?;
            assert_eq!(matrix.is_some(), retain);
            let index = TermIndex::new(terms)?;
            let mut query = index.query(binary);
            query.push_tokens(["zinc", "leaf", "unseen", "zinc", "ash", "leaf"]);
            query.push_tokens(["unknown"]);
            let value = if binary { 1. } else { 2. };
            assert_eq!(query.finish()?.to_dense(), array![[1., value], [0., 0.]]);
        }
    }
    Ok(())
}

#[test]
fn declared_columns_bypass_both_filters_and_keep_unseen_weights_separate() -> Result<()> {
    let terms = ["zz", "ma", "aa"].map(str::to_owned).to_vec();
    let mut train = VocabularyBuilder::new(Some(terms.clone()), false, true)?;
    let opts = HashingOptions {
        analyzer: HashAnalyzer::Char,
        ngram_range: (2, 2),
        ..Default::default()
    };
    train.push("aaaZZ", &opts)?;
    train.push("zz", &opts)?;
    let fit = train.finish(Count(20), Fraction(0.), Some(1))?;
    assert_eq!(fit.terms(), terms);
    assert_eq!(fit.document_frequencies(), [2, 0, 1]);
    let weighting = fit.weighting(TfidfOptions {
        norm: None,
        smooth_idf: false,
        ..Default::default()
    })?;
    assert_eq!(weighting.idf(), &array![1., f64::INFINITY, 1. + 2_f64.ln()]);
    let (terms, matrix) = fit.into_parts()?;
    let matrix = matrix.unwrap();
    assert_eq!(matrix.to_dense(), array![[1., 0., 2.], [1., 0., 0.]]);
    assert!(weighting.transform_sparse(&matrix).is_ok());
    let index = TermIndex::new(terms)?;
    let mut query = index.query(false);
    query.push("zzma", &opts)?;
    let x = query.finish()?;
    assert_eq!(weighting.transform(&x)?, array![[1., f64::INFINITY, 0.]]);
    assert!(weighting.transform_sparse(&x).is_err());
    let normalized = TfidfTransformer::from_idf(
        3,
        TfidfOptions {
            smooth_idf: false,
            ..Default::default()
        },
        weighting.idf().clone(),
    )?;
    assert!(normalized.weight_counts(x).is_err());
    Ok(())
}

#[test]
fn invalid_limits_and_vocabulary_mappings_cannot_publish_an_index() -> Result<()> {
    assert!(TermIndex::new(vec![]).is_err());
    assert!(TermIndex::new(vec!["same".into(); 2]).is_err());
    for (low, high, budget) in [
        (Count(0), Count(1), None),
        (Count(1), Fraction(f64::NAN), None),
        (Count(2), Count(1), None),
        (Count(2), Count(2), None),
        (Count(1), Count(1), Some(0)),
    ] {
        let mut train = VocabularyBuilder::new(None, false, true)?;
        train.push_tokens(["word"]);
        assert!(train.finish(low, high, budget).is_err());
    }
    Ok(())
}
