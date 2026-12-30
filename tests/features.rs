use sklearn_rust::{
    feature_extraction::*, impute::MissingIndicator, kernel_approximation::*,
    preprocessing::KernelCenterer, *,
};

#[test]
fn signed_bytes_add_occurrences_and_distinguish_skipped_zeros() -> Result<()> {
    let model = FeatureHasher(11);
    assert_eq!(model.hash_bytes(b"\x80\xff", true)?, (7, -1.));
    assert_eq!(model.hash_bytes(b"\x80\xff", false)?, (7, 1.));
    assert_eq!(
        model.signed_hash("東京")?,
        model.hash_bytes("東京".as_bytes(), true)?
    );
    let rows = [
        vec![("cat", 1.), ("cat", -1.)],
        vec![("dog", -0.)],
        vec![("cat", 1e20), ("cat", -1e20), ("cat", -2.)],
        vec![],
    ];
    let x = model.transform_pairs(rows, false)?;
    let j = model.signed_hash("cat")?.0;
    assert_eq!(
        x.into_parts(),
        (vec![0, 1, 1, 2, 2], vec![j, j], vec![0., -2.])
    );
    let records = [Record::from([("cat".into(), 1.), ("dog".into(), 1.)])];
    let one = FeatureHasher(1);
    let collision = one.transform_sparse(&records)?;
    assert_eq!(collision.nnz(), 1);
    assert_eq!(collision.to_dense(), one.transform(&records)?);
    assert!(model.transform_pairs([[("k", f64::NAN)]], true).is_err());
    assert!(one.transform_pairs([[("k", f64::MAX); 2]], true).is_err());
    assert!(
        FeatureHasher(0)
            .transform_pairs([vec![("k", 0.)]], true)
            .is_err()
    );
    Ok(())
}

#[test]
fn binary_hashes_count_occupied_columns_after_signs_have_cancelled() -> Result<()> {
    let one = HashingVectorizer(1);
    let raw = HashingOptions {
        norm: None,
        ..Default::default()
    };
    for (alternate_sign, binary, values) in [
        (true, false, [0., -2.]),
        (false, false, [2., 2.]),
        (true, true, [1., 1.]),
    ] {
        let mut stream = one.stream(HashingOptions {
            alternate_sign,
            binary,
            ..raw.clone()
        })?;
        let mut buffer = String::from("CAT dog");
        stream.push(&buffer);
        buffer.clear();
        stream.push(&buffer);
        buffer.push_str("dog dog");
        stream.push(&buffer);
        let (offsets, indices, counts) = stream.finish()?.into_parts();
        assert_eq!(offsets, [0, 1, 1, 2]);
        assert_eq!(indices, [0, 0]);
        assert_eq!(counts, values);
    }
    let x = HashingVectorizer(10).transform_sparse_with(
        ["dog cat cat", ""],
        HashingOptions {
            norm: Some(preprocessing::Norm::L1),
            ..raw
        },
    )?;
    assert_eq!(
        x.into_parts(),
        (vec![0, 2, 2], vec![3, 9], vec![-1. / 3., 2. / 3.])
    );
    Ok(())
}

#[test]
fn windows_count_characters_and_join_only_retained_words() -> Result<()> {
    let mut opts = HashingOptions {
        stop_words: ["and".to_owned()].into(),
        ngram_range: (1, 2),
        ..Default::default()
    };
    assert_eq!(opts.analyze("Cat AND dog!")?, ["cat", "dog", "cat dog"]);
    assert_eq!(opts.analyze("किताब है")?, ["किताब", "है", "किताब है"]);
    opts.analyzer = HashAnalyzer::Char;
    opts.lowercase = false;
    opts.ngram_range = (2, 2);
    assert_eq!(opts.analyze("É\t東 \n京")?, ["É\t", "\t東", "東 ", " 京"]);
    opts.analyzer = HashAnalyzer::CharWb;
    opts.ngram_range = (4, usize::MAX);
    assert_eq!(opts.analyze("猫  xyz")?, [" 猫 ", " xyz", "xyz ", " xyz "]);
    opts.ngram_range = (0, 1);
    let unread = std::iter::from_fn(|| -> Option<String> { panic!("consumed invalid input") });
    assert!(
        HashingVectorizer(1)
            .transform_sparse_with(unread, opts)
            .is_err()
    );
    Ok(())
}

#[test]
fn literal_rows_match_analyzed_documents_bit_for_bit() -> Result<()> {
    let docs = [
        "École AND cafe\u{301}  🤍",
        "猫\t東京\n dog",
        "",
        " \n\t ",
        "cat dog dog",
    ];
    for analyzer in [HashAnalyzer::Word, HashAnalyzer::Char, HashAnalyzer::CharWb] {
        for binary in [false, true] {
            for norm in [
                None,
                Some(preprocessing::Norm::L1),
                Some(preprocessing::Norm::L2),
                Some(preprocessing::Norm::Max),
            ] {
                let options = HashingOptions {
                    analyzer,
                    binary,
                    norm,
                    ngram_range: (1, 3),
                    stop_words: ["and".to_owned()].into(),
                    ..Default::default()
                };
                let hasher = HashingVectorizer(23);
                let expected = hasher.transform_sparse_with(docs, options.clone())?;
                let mut stream = hasher.stream(options.clone())?;
                for doc in docs {
                    let mut buffer = options.analyze(doc)?;
                    stream.push_tokens(buffer.iter());
                    buffer.clear();
                }
                let actual = stream.finish()?;
                assert_eq!(actual.shape(), expected.shape());
                let (ap, ai, av) = actual.into_parts();
                let (bp, bi, bv) = expected.into_parts();
                assert_eq!((ap, ai), (bp, bi));
                assert!(av.iter().zip(&bv).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }
    Ok(())
}

#[test]
fn literal_tokens_keep_boundaries_and_postprocess_signed_occupancy() -> Result<()> {
    let rows: [&[&str]; 5] = [
        &["glass lid", "C++", "C++"],
        &["glass", "lid", "C"],
        &["🤍", "cafe\u{301}"],
        &[],
        &["dog", "cat"],
    ];
    for alternate_sign in [false, true] {
        let mut stream = HashingVectorizer(1024).stream(HashingOptions {
            analyzer: HashAnalyzer::CharWb,
            alternate_sign,
            stop_words: ["glass".to_owned()].into(),
            norm: None,
            ..Default::default()
        })?;
        for row in rows {
            stream.push_tokens(row.iter().copied());
        }
        let actual = stream.finish()?;
        assert!(!actual.row(0).eq(actual.row(1)));
        assert_eq!(actual.row(3).count(), 0);
        let reference = FeatureHasher(1024).transform_pairs(
            rows.iter().map(|row| row.iter().map(|term| (*term, 1.))),
            alternate_sign,
        )?;
        assert_eq!(actual.shape(), reference.shape());
        assert_eq!(actual.into_parts(), reference.into_parts());
    }
    for (binary, expected) in [(false, 0.), (true, 1.)] {
        let mut stream = HashingVectorizer(1).stream(HashingOptions {
            binary,
            norm: None,
            ..Default::default()
        })?;
        stream.push_tokens(["dog", "cat"]);
        stream.push_tokens([] as [&str; 0]);
        assert_eq!(
            stream.finish()?.into_parts(),
            (vec![0, 1, 1], vec![0], vec![expected])
        );
    }
    Ok(())
}

#[test]
fn documents_and_literal_rows_share_the_same_row_normalization() -> Result<()> {
    use preprocessing::Norm;

    let docs = ["dog cat cat", "", "MAT  mat glass", ""];
    let literal: [&[&str]; 4] = [
        &[],
        &["glass lid", "C++", "C++", "cat"],
        &[],
        &["dog", "dog", "cat"],
    ];
    for norm in [Norm::L1, Norm::L2, Norm::Max] {
        let options = HashingOptions {
            norm: Some(norm),
            ..Default::default()
        };
        let mut stream = HashingVectorizer(127).stream(options.clone())?;
        let mut terms = Vec::new();
        for (i, (doc, tokens)) in docs.into_iter().zip(literal).enumerate() {
            if i % 2 == 0 {
                stream.push(doc);
                terms.push(options.analyze(doc)?);
            } else {
                stream.push_tokens(tokens.iter().copied());
                terms.push(tokens.iter().map(|s| (*s).to_owned()).collect());
            }
        }
        stream.push_tokens([] as [&str; 0]);
        terms.push(vec![]);
        let expected = FeatureHasher(127).transform_pairs(
            terms
                .iter()
                .map(|row| row.iter().map(|word| (word.as_str(), 1.))),
            true,
        )?;
        let (p, c, mut v) = expected.into_parts();
        for row in p.windows(2) {
            let values = &mut v[row[0]..row[1]];
            let scale = match norm {
                Norm::L1 => values.iter().map(|v| v.abs()).sum::<f64>(),
                Norm::L2 => values.iter().fold(0_f64, |s, &v| s.hypot(v)),
                Norm::Max => values.iter().map(|v| v.abs()).fold(0., f64::max),
            };
            if scale > 0. {
                values.iter_mut().for_each(|v| *v /= scale);
            }
        }
        let (actual_p, actual_c, values) = stream.finish()?.into_parts();
        assert_eq!((actual_p, actual_c), (p, c));
        assert!(values.iter().zip(v).all(|(a, b)| (a - b).abs() < 1e-15));
    }
    Ok(())
}

#[test]
fn dictionary_matches_only_training_keys_and_retains_stored_zeros() -> Result<()> {
    let model = DictVectorizer::fit(&[
        Record::from([("z".into(), 1.), ("a".into(), 2.)]),
        Record::from([("z".into(), 4.)]),
    ]);
    assert_eq!(model.vocabulary, ["a", "z"]);
    let rows = [
        Record::from([("z".into(), -0.), ("a".into(), 3.)]),
        Record::from([("unseen".into(), 99.)]),
        Record::new(),
        Record::from([("a".into(), 0.)]),
    ];
    let x = model.transform_sparse(&rows)?;
    assert_eq!(x.to_dense(), model.transform(&rows));
    let (offsets, ids, values) = x.into_parts();
    assert_eq!(offsets, [0, 2, 2, 2, 3]);
    assert_eq!(ids, [0, 1, 0]);
    assert!(values[1].is_sign_negative());
    let missing = [Record::from([("z".into(), f64::NAN)])];
    assert!(model.transform_sparse(&missing).is_err());
    assert!(model.sparse_parts(&missing).2[0].is_nan());
    Ok(())
}

#[test]
fn seeded_sketches_match_random_state_and_csr() -> Result<()> {
    let x = array![[1., 2.], [3., -1.], [0., 1.5]];
    let csr = csr::Features::Dense(&x).to_csr()?;
    let fourier = RBFSampler {
        components: 3,
        gamma: Some(0.5),
        seed: 42,
    }
    .fit(&csr)?;
    assert!((fourier.weights[[0, 0]] - 0.4967141530112327).abs() < 1e-14);
    assert!(
        (fourier.transform(&x)? - fourier.transform(&csr)?)
            .mapv(f64::abs)
            .sum()
            < 1e-12
    );
    let sketch = PolynomialCountSketch {
        degree: 3,
        gamma: 1.,
        coef0: 1.,
        components: 5,
        seed: 42,
    }
    .fit(&x)?;
    assert_eq!(sketch.indices, array![[3, 4, 2], [4, 4, 1], [2, 2, 2]]);
    assert!(
        (sketch.transform(&csr)?.row(1).to_owned() - array![5., -15., -5., 10., 30.])
            .mapv(f64::abs)
            .sum()
            < 1e-10
    );
    Ok(())
}

#[test]
fn fitted_vocabulary_and_missingness_do_not_leak() -> Result<()> {
    let text = TfidfVectorizer::fit(&["rust rust book", "rust code"])?;
    let z = text.transform(&["RUST code", "unknown"]);
    assert_eq!(text.dictionary.vocabulary, ["book", "code", "rust"]);
    assert!(z[[0, 1]] > z[[0, 2]]);
    assert_eq!(z.row(1).sum(), 0.);
    let hash = HashingVectorizer(128).transform(&["book rust", "Rust BOOK"])?;
    assert_eq!(hash.row(0), hash.row(1));
    let indicator = MissingIndicator::fit(&array![[1., f64::NAN]])?;
    assert!(indicator.transform(&array![[f64::NAN, 0.]]).is_err());
    assert_eq!(
        PatchExtractor(1, 2).transform(&array![[1., 2., 3.]])?,
        array![[1., 2.], [2., 3.]]
    );
    Ok(())
}

#[test]
fn explicit_kernel_maps() -> Result<()> {
    let k = array![[1., 2.], [2., 4.]];
    assert_eq!(
        KernelCenterer::fit(&k)?.transform(&k)?,
        array![[0.25, -0.25], [-0.25, 0.25]]
    );
    let x = array![[2.], [3.]];
    let z = PolynomialCountSketch {
        degree: 3,
        gamma: 1.,
        coef0: 0.,
        components: 32,
        seed: 42,
    }
    .transform(&x)?;
    assert!((z.row(0).dot(&z.row(1)) - 216.).abs() < 1e-9);
    let h = AdditiveChi2Sampler {
        steps: 3,
        interval: 0.4,
    }
    .transform(&x)?;
    assert!((h.row(0).dot(&h.row(0)) - 2.).abs() < 0.2);
    let s = SkewedChi2Sampler {
        skew: 1.,
        components: 4096,
        seed: 10,
    }
    .transform(&x)?;
    assert!((s.row(0).dot(&s.row(0)) - 1.).abs() < 0.08);
    Ok(())
}
