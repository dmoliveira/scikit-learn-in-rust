use sklearn_rust::{
    Result, array,
    csr::CsrMatrix,
    feature_extraction::{CountVectorizer, TfidfOptions, TfidfTransformer, TfidfVectorizer},
    preprocessing::Norm,
};

#[test]
fn empty_rows_and_invalid_sparse_layouts() -> Result<()> {
    let csr = CsrMatrix::new((3, 3), vec![0, 1, 1, 3], vec![1, 0, 2], vec![2., -1., 4.])?;
    assert_eq!(
        csr.to_dense(),
        array![[0., 2., 0.], [0., 0., 0.], [-1., 0., 4.]]
    );
    assert_eq!(csr.row(1).count(), 0);
    let bad = |ptr, cols| CsrMatrix::new((2, 3), ptr, cols, vec![0., 2.]).is_err();
    assert!(bad(vec![], vec![0, 1]));
    assert!(bad(vec![0, 3, 2], vec![0, 1]));
    assert!(bad(vec![0, 0, 2], vec![2, 2]));
    assert!(bad(vec![0, 1, 2], vec![0, 3]));
    assert!(bad(vec![0, 2, 2], vec![1, 0]));
    Ok(())
}

#[test]
fn stored_nans_require_opt_in_and_never_permit_infinities() -> Result<()> {
    let missing = f64::from_bits(0x7ff8_0000_0000_0123);
    for v in [missing, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(CsrMatrix::new((1, 1), vec![0, 1], vec![0], vec![v]).is_err());
        let x = CsrMatrix::with_missing((1, 1), vec![0, 1], vec![0], vec![v]);
        assert_eq!(x.is_ok(), v.is_nan());
    }
    let x = CsrMatrix::with_missing((3, 2), vec![0, 1, 1, 2], vec![1, 0], vec![missing, -0.])?;
    let (offsets, indices, values) = x.transpose().into_parts();
    assert_eq!(offsets, [0, 1, 2]);
    assert_eq!(indices, [2, 0]);
    assert_eq!(values[0].to_bits(), (-0_f64).to_bits());
    assert_eq!(values[1].to_bits(), missing.to_bits());
    assert!(CsrMatrix::with_missing((1, 2), vec![0, 2], vec![1, 1], vec![missing, 1.]).is_err());
    Ok(())
}

#[test]
fn document_frequency_ignores_repetition_and_held_out_terms() -> Result<()> {
    let train = ["Red red blue", "BLUE", "green"];
    let query = ["red red blue", "unseen text", "a blue"];
    let counts = CountVectorizer::fit(&train)?;
    let x = counts.transform_sparse(&train)?;
    assert_eq!(x.nnz(), 4);
    let tfidf = TfidfTransformer::fit(&x)?;
    let direct = TfidfVectorizer::fit(&train)?;
    assert_eq!(tfidf.idf(), direct.idf());
    assert_eq!(tfidf.idf()[2], 1. + 2_f64.ln());
    let sparse = tfidf.transform_sparse(&counts.transform_sparse(&query)?)?;
    assert_eq!(sparse.nnz(), 3);
    assert_eq!(sparse.to_dense(), direct.transform(&query));
    assert_eq!(sparse.row(2).collect::<Vec<_>>(), vec![(0, 1.)]);
    assert!(tfidf.transform(&array![[0., 1.]]).is_err());
    assert!(TfidfTransformer::fit(&array![[-1., 1.]]).is_err());
    Ok(())
}

#[test]
fn hstack_preserves_sparse_width_and_empty_rows_without_retaining_signed_zeros() -> Result<()> {
    let a = CsrMatrix::new((3, 2), vec![0, 2, 2, 3], vec![0, 1, 1], vec![-0., 2., 4.])?;
    let blank = CsrMatrix::new((3, 1_000_000), vec![0; 4], vec![], vec![])?;
    let b = CsrMatrix::new((3, 3), vec![0, 1, 1, 3], vec![2, 0, 2], vec![3., 5., -1.])?;
    let joined = CsrMatrix::hstack(&[(&a).into(), (&blank).into(), (&b).into()])?;
    assert_eq!(joined.shape(), (3, 1_000_005));
    let (ptr, col, val) = joined.into_parts();
    assert_eq!(ptr, [0, 2, 2, 5]);
    assert_eq!(col, [1, 1_000_004, 1, 1_000_002, 1_000_004]);
    assert_eq!(val, [2., 3., 4., 5., -1.]);
    assert_eq!(a.nnz(), 3);
    assert_eq!(a.row(0).next().unwrap().1.to_bits(), (-0_f64).to_bits());

    let single = CsrMatrix::hstack(&[(&a).into()])?;
    assert_eq!(single.shape(), a.shape());
    assert_eq!(
        single.into_parts(),
        (vec![0, 1, 1, 2], vec![1, 1], vec![2., 4.])
    );
    let repeated = CsrMatrix::hstack(&[(&a).into(), (&a).into()])?;
    assert_eq!(repeated.shape(), (3, 4));
    assert_eq!(repeated.row(0).collect::<Vec<_>>(), [(1, 2.), (3, 2.)]);
    let empty = CsrMatrix::hstack(&[(&blank).into()])?;
    assert_eq!(empty.shape(), blank.shape());
    assert_eq!(empty.nnz(), 0);
    Ok(())
}

#[test]
fn hstack_matches_literal_dense_concatenation_in_both_block_orders() -> Result<()> {
    use sklearn_rust::csr::Features;

    let a = array![[9., 1., 9., -0.], [9., 0., 9., 2.], [9., 0., 9., 0.]]
        .slice_move(ndarray::s![.., 1..;2]);
    let b = array![[0., 0., -1.], [0., 3., 0.], [4., 0., 0.]];
    let sa = Features::from(&a).to_csr()?;
    let sb = Features::from(&b).to_csr()?;
    let expected = array![
        [1., 0., 0., 0., -1.],
        [0., 2., 0., 3., 0.],
        [0., 0., 4., 0., 0.]
    ];
    let reversed = array![
        [0., 0., -1., 1., 0.],
        [0., 3., 0., 0., 2.],
        [4., 0., 0., 0., 0.]
    ];
    for left in [Features::from(&a), Features::from(&sa)] {
        for right in [Features::from(&b), Features::from(&sb)] {
            assert_eq!(CsrMatrix::hstack(&[left, right])?.to_dense(), expected);
            assert_eq!(CsrMatrix::hstack(&[right, left])?.to_dense(), reversed);
        }
    }
    Ok(())
}

#[test]
fn hstack_rejects_nonfinite_blocks_mismatched_shapes_and_width_overflow() -> Result<()> {
    use sklearn_rust::Matrix;

    let x = array![[1.], [0.]];
    assert!(CsrMatrix::hstack(&[]).is_err());
    for y in [
        array![[1.]],
        array![[0.], [f64::NAN]],
        array![[0.], [f64::INFINITY]],
        array![[0.], [f64::NEG_INFINITY]],
        Matrix::zeros((0, 1)),
    ] {
        assert!(CsrMatrix::hstack(&[(&x).into(), (&y).into()]).is_err());
    }
    assert!(CsrMatrix::hstack(&[(&Matrix::zeros((0, 1))).into()]).is_err());
    let empty_columns = Matrix::zeros((2, 0));
    assert!(CsrMatrix::hstack(&[(&empty_columns).into()]).is_err());
    assert_eq!(
        CsrMatrix::hstack(&[(&empty_columns).into(), (&x).into()])?.to_dense(),
        x,
    );
    let wide = CsrMatrix::new(
        (2, usize::MAX),
        vec![0, 1, 1],
        vec![usize::MAX - 1],
        vec![1.],
    )?;
    assert_eq!(CsrMatrix::hstack(&[(&wide).into()])?.shape(), wide.shape());
    assert!(CsrMatrix::hstack(&[(&wide).into(), (&x).into()]).is_err());
    Ok(())
}

#[test]
fn joined_fitted_text_and_numeric_blocks_feed_sparse_ridge() -> Result<()> {
    use sklearn_rust::{Axis, linear_model::Ridge};

    let docs = ["red book", "blue tape", "red tape"];
    let numbers = array![[1.], [3.], [2.]];
    let y = array![1., 4., 2.5];
    let tfidf = TfidfVectorizer::fit(&docs)?;
    let text = tfidf.transform_sparse(&docs)?;
    let train = CsrMatrix::hstack(&[(&text).into(), (&numbers).into()])?;
    let reference = ndarray::concatenate![Axis(1), tfidf.transform(&docs), numbers];
    let ridge = Ridge::new(0.5);
    let sparse_model = ridge.fit(&train, &y)?;
    let dense_model = ridge.fit(&reference, &y)?;

    let docs = ["unknown tokens"];
    let numbers = array![[4.]];
    let query_text = tfidf.transform_sparse(&docs)?;
    assert_eq!(query_text.shape(), (1, text.shape().1));
    assert_eq!(query_text.nnz(), 0);
    let query = CsrMatrix::hstack(&[(&query_text).into(), (&numbers).into()])?;
    assert_eq!(query.shape().1, train.shape().1);
    assert_eq!(query.row(0).collect::<Vec<_>>(), [(text.shape().1, 4.)]);
    let reference = ndarray::concatenate![Axis(1), tfidf.transform(&docs), numbers];
    let (sparse, dense) = (
        sparse_model.predict(&query)?,
        dense_model.predict(&reference)?,
    );
    assert!((sparse[0] - dense[0]).abs() < 1e-12);
    Ok(())
}

#[test]
fn indexed_tfidf_matches_full_products_including_zero_and_negative_scores() -> Result<()> {
    let docs = array![
        [0., 0., 0.],
        [1., 0., 1.],
        [1., 0., 1.],
        [0., 1., 0.],
        [0.1, 0., 0.],
        [0., 0., 0.],
    ];
    let counts = array![[1., 0., 0.], [0., 0., 0.], [1., 3., 2.], [0.1, 0., 0.]];
    let model = TfidfTransformer::fit_with_options(
        &docs,
        TfidfOptions {
            sublinear_tf: true,
            ..Default::default()
        },
    )?;
    let index = model.index(&docs)?;
    let products = model.transform(&counts)?.dot(&model.transform(&docs)?.t());
    for k in 1..=docs.nrows() {
        let (scores, ids) = index.top_k(&counts, k)?;
        for (i, row) in products.rows().into_iter().enumerate() {
            let mut expected: Vec<_> = (0..docs.nrows()).collect();
            expected.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap());
            for j in 0..k {
                assert_eq!(ids[[i, j]], expected[j]);
                assert!((scores[[i, j]] - row[expected[j]]).abs() < 1e-14);
            }
        }
    }
    assert!(index.top_k(&counts, 0).is_err());
    assert!(index.top_k(&counts, 7).is_err());
    assert!(index.top_k(&array![[0.]], 1).is_err());
    Ok(())
}

#[test]
fn frequent_and_rare_terms_share_scratch_without_leaking_scores() -> Result<()> {
    let docs = array![[1., 0.], [3., 0.], [2., 0.], [3., 0.], [3., 0.], [1., 4.]];
    let opts = TfidfOptions {
        use_idf: false,
        norm: None,
        ..Default::default()
    };
    let index = TfidfTransformer::fit_with_options(&docs, opts)?.index(&docs)?;
    let q = array![[1., 0.], [0., 1.], [1., 1.], [0., 0.]];
    let (scores, ids) = index.top_k(&q, 2)?;
    assert_eq!(ids, array![[1, 3], [5, 0], [5, 1], [0, 1]]);
    assert_eq!(scores, array![[3., 3.], [4., 0.], [5., 3.], [0., 0.]]);
    Ok(())
}

#[test]
fn indexed_ties_use_the_platform_sparse_product() -> Result<()> {
    let docs = array![[32., 0.], [2., 3.], [0., 3.2]];
    let options = TfidfOptions {
        norm: None,
        use_idf: false,
        ..Default::default()
    };
    let index = TfidfTransformer::fit_with_options(&docs, options)?.index(&docs)?;
    let (_, ids) = index.top_k(&array![[0.01, 0.1]], 3)?;
    if cfg!(target_arch = "aarch64") {
        assert_eq!(ids, array![[2, 0, 1]]);
    } else {
        assert_eq!(ids, array![[1, 2, 0]]);
    }

    Ok(())
}

#[test]
fn indexed_counts_reject_overflow_before_ranking() -> Result<()> {
    let x = array![[f64::MAX], [0.]];
    let index = TfidfTransformer::fit_with_options(
        &x,
        TfidfOptions {
            norm: None,
            use_idf: false,
            ..Default::default()
        },
    )?
    .index(&x)?;
    assert!(index.top_k(&array![[2.]], 1).is_err());
    assert_eq!(index.top_k(&array![[1.]], 1)?.0, array![[f64::MAX]]);
    Ok(())
}

#[test]
fn word_presence_precedes_log_tf_and_preserves_fitted_document_frequencies() -> Result<()> {
    let docs = ["goal goal rose", "goal"];
    let query = ["ROSE goal goal goal", "", "new", "rose rose"];
    let model = CountVectorizer::fit(&docs)?;
    let (offsets, columns, values) = model.transform_sparse_with(&query, true)?.into_parts();
    assert_eq!(offsets, [0, 2, 2, 2, 3]);
    assert_eq!(columns, [0, 1, 1]);
    assert_eq!(values, [1., 1., 1.]);
    assert_eq!(model.transform_sparse(&query)?.into_parts().2, [3., 1., 2.]);

    let weighted = TfidfVectorizer::fit_with_options(
        &docs,
        TfidfOptions {
            norm: None,
            sublinear_tf: true,
            ..Default::default()
        },
    )?;
    let rose = 1. + 1.5_f64.ln();
    assert_eq!(
        weighted.transform_sparse_with(&query, true)?.into_parts().2,
        [1., rose, rose]
    );
    assert_eq!(weighted.transform(&query)[[0, 0]], 1. + 3_f64.ln());
    Ok(())
}

#[test]
fn default_weighting_checks_the_whole_row_without_changing_counts() -> Result<()> {
    let row = |values| CsrMatrix::new((1, 11), vec![0, 11], (0..11).collect(), values);
    let model = TfidfTransformer::fit(&row(vec![1.; 11])?)?;
    for j in 0..11 {
        let mut counts = vec![-0.; 11];
        counts[j] = -f64::from_bits(1);
        let negative = row(counts.clone())?;
        assert!(TfidfTransformer::fit(&negative).is_err());
        assert!(model.transform_sparse(&negative).is_err());

        counts[j] = f64::MAX;
        let query = row(counts)?;
        let (_, _, weighted) = model.transform_sparse(&query)?.into_parts();
        assert_eq!(weighted[j], 1.);
        assert_eq!(weighted[(j + 1) % 11].to_bits(), (-0_f64).to_bits());
        assert_eq!(query.row(0).nth(j), Some((j, f64::MAX)));
    }
    Ok(())
}

#[test]
fn unsmoothed_weights_preserve_the_finite_csr_boundary() -> Result<()> {
    let counts = array![[1., 0., 0.], [1., 2., 0.]];
    let options = TfidfOptions {
        norm: None,
        smooth_idf: false,
        ..Default::default()
    };
    let raw = TfidfTransformer::fit_with_options(&counts, options)?;
    let query = array![[0., 1., 2.]];
    assert_eq!(raw.transform(&query)?[[0, 2]], f64::INFINITY);
    assert!(raw.transform_sparse(&query).is_err());
    let scaled = TfidfTransformer::fit_with_options(
        &counts,
        TfidfOptions {
            norm: Some(Norm::L1),
            ..options
        },
    )?;
    assert!(scaled.transform(&query).is_err());
    let tiny = array![[f64::MAX, 0., f64::from_bits(1)]];
    for norm in [Norm::L1, Norm::L2, Norm::Max] {
        let weighted = TfidfTransformer::fit_with_options(
            &counts,
            TfidfOptions {
                norm: Some(norm),
                ..options
            },
        )?;
        assert!(weighted.transform_sparse(&tiny).is_err());
    }
    let large = CsrMatrix::new(
        (1, 3),
        vec![0, 3],
        vec![0, 1, 2],
        vec![f64::MAX, f64::MAX, 0.],
    )?;
    let result = scaled.transform_sparse(&large)?.to_dense();
    assert_eq!(result[[0, 2]], 0.);
    assert!((result.sum() - 1.).abs() < 1e-14);
    assert!(result[[0, 1]] > result[[0, 0]]);
    Ok(())
}
