//! Test the Rust counter directly against two independently fitted estimators.
use super::{compare_at, documents};
use anyhow::{Error, Result, ensure};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::feature_extraction::{
    DocumentFrequency::{Count, Fraction},
    HashAnalyzer, HashingOptions, TermIndex, TfidfOptions, VocabularyBuilder,
};

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn filters_and_declared_columns_preserve_both_splits() -> Result<()> {
    let train = documents(32_768, 552, true);
    let test = documents(8_193, 553, false);
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        ensure!(py.import("sklearn")?.getattr("__version__")?.eq("1.10.0")?);
        let reference = py.import("sklearn.feature_extraction.text")?;
        for (case, analyzer, range, binary) in [
            ("word", HashAnalyzer::Word, (1, 2), false),
            ("char_wb", HashAnalyzer::CharWb, (3, 4), true),
            ("declared", HashAnalyzer::Word, (1, 1), false),
        ] {
            let opts = PyDict::new(py);
            opts.set_item("binary", binary)?;
            opts.set_item("min_df", 3)?;
            opts.set_item("max_df", 0.75)?;
            opts.set_item("ngram_range", range)?;
            let mut windows = HashingOptions {
                analyzer,
                ngram_range: range,
                ..Default::default()
            };
            let mut fixed = None;
            let mut budget = None;
            match case {
                "declared" => {
                    // `new` first appears in the holdout. A budget of two
                    // should be ignored, as should the frequency thresholds.
                    let terms = std::iter::once("new".to_owned())
                        .chain((0..4096).rev().map(|i| format!("t{i}")))
                        .collect::<Vec<_>>();
                    opts.set_item("vocabulary", &terms)?;
                    budget = Some(2);
                    opts.set_item("max_features", budget)?;
                    fixed = Some(terms);
                }
                "word" => {
                    windows.stop_words.insert("common".into());
                    opts.set_item("stop_words", ["common"])?;
                }
                _ => opts.set_item("analyzer", case)?,
            }
            let mut stream = VocabularyBuilder::new(fixed, binary, true).map_err(Error::msg)?;
            for doc in &train {
                stream.push(doc, &windows).map_err(Error::msg)?;
            }
            let fit = stream
                .finish(Count(3), Fraction(0.75), budget)
                .map_err(Error::msg)?;
            let weights = fit.weighting(TfidfOptions::default()).map_err(Error::msg)?;
            let (terms, counts) = fit.into_parts().map_err(Error::msg)?;
            let x = counts.unwrap();
            let index = TermIndex::new(terms).map_err(Error::msg)?;
            let mut query = index.query(binary);
            for doc in &test {
                query.push(doc, &windows).map_err(Error::msg)?;
            }
            let q = query.finish().map_err(Error::msg)?;
            let mut largest = 0_f64;
            for name in ["CountVectorizer", "TfidfVectorizer"] {
                let model = reference.getattr(name)?.call((), Some(&opts))?;
                let train_ref = model.call_method1("fit_transform", (&train,))?;
                let test_ref = model.call_method1("transform", (&test,))?;
                let names: Vec<String> = model.call_method0("get_feature_names_out")?.extract()?;
                assert_eq!(index.terms(), names);
                let weighted = name == "TfidfVectorizer";
                if weighted {
                    let idf = model.getattr("idf_")?.extract::<Vec<f64>>()?;
                    assert_eq!(weights.width(), idf.len());
                    for (v, w) in weights.idf().iter().zip(idf) {
                        assert!((v - w).abs() <= 1e-13);
                        largest = largest.max((v - w).abs());
                    }
                }
                for (matrix, expected) in [(&x, train_ref), (&q, test_ref)] {
                    let actual = if weighted {
                        weights.transform_sparse(matrix).map_err(Error::msg)?
                    } else {
                        matrix.clone()
                    };
                    let error = compare_at(actual, &expected, if weighted { 1e-13 } else { 0. })?;
                    largest = largest.max(error);
                }
            }
            println!(
                "{case}: {} columns, {} training and {} query entries; max absolute error {largest:e}",
                index.width(),
                x.nnz(),
                q.nnz()
            );
        }
        Ok(())
    })
}
