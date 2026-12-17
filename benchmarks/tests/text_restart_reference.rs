#![cfg(feature = "reference")]

//! Compare training columns and independent held-out CSR rows after a reload.
use anyhow::{Error, Result};
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    csr::CsrMatrix,
    feature_extraction::{CountVectorizer, TfidfOptions, TfidfTransformer, TfidfVectorizer},
    preprocessing::{Norm, PolynomialFeatures, PolynomialMap},
};

#[path = "text_restart_reference/vocabulary.rs"]
mod vocabulary;

fn documents(rows: usize, seed: u64, training: bool) -> Vec<String> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..rows)
        .map(|i| {
            if i % 31 == 0 {
                return String::new();
            }
            if !training && i % 17 == 0 {
                return "unknown".into();
            }
            let a = rng.random_range(0..4096);
            let b = rng.random_range(0..4096);
            let extra = if training { "café" } else { "new" };
            format!("T{a} t{a} t{b} common 東京 {extra}")
        })
        .collect()
}

fn compare(actual: CsrMatrix, expected: &Bound<'_, PyAny>) -> Result<()> {
    compare_at(actual, expected, 1e-12).map(|_| ())
}

fn compare_at(actual: CsrMatrix, expected: &Bound<'_, PyAny>, tolerance: f64) -> Result<f64> {
    expected.call_method0("sort_indices")?;
    assert_eq!(actual.shape(), expected.getattr("shape")?.extract()?);
    let (offsets, indices, data) = actual.into_parts();
    assert_eq!(
        offsets,
        expected.getattr("indptr")?.extract::<Vec<usize>>()?
    );
    assert_eq!(
        indices,
        expected.getattr("indices")?.extract::<Vec<usize>>()?
    );
    let values: Vec<f64> = expected.getattr("data")?.extract()?;
    assert_eq!(data.len(), values.len());
    let mut largest = 0_f64;
    for (v, w) in data.iter().zip(values) {
        let difference = (v - w).abs();
        assert!(difference <= tolerance, "{v} vs {w}");
        largest = largest.max(difference);
    }
    Ok(largest)
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn restored_words_and_count_columns_agree_on_unseen_documents() -> Result<()> {
    let train = documents(8193, 328, true);
    let test = documents(1031, 329, false);
    let counts = CountVectorizer::fit(&train).map_err(Error::msg)?;
    let x = counts.transform_sparse(&train).map_err(Error::msg)?;
    let q = counts.transform_sparse(&test).map_err(Error::msg)?;
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let class = py
            .import("sklearn.feature_extraction.text")?
            .getattr("TfidfVectorizer")?;
        for (norm, name, use_idf, smooth_idf, sublinear_tf) in [
            (Some(Norm::L2), Some("l2"), true, true, false),
            (Some(Norm::L1), Some("l1"), true, false, true),
            (None, None, false, false, true),
        ] {
            let kwargs = PyDict::new(py);
            kwargs.set_item("norm", name)?;
            kwargs.set_item("use_idf", use_idf)?;
            kwargs.set_item("smooth_idf", smooth_idf)?;
            kwargs.set_item("sublinear_tf", sublinear_tf)?;
            let reference = class.call((), Some(&kwargs))?;
            reference.call_method1("fit", (&train,))?;
            let names: Vec<String> = reference.call_method0("get_feature_names_out")?.extract()?;
            let expected = reference.call_method1("transform", (&test,))?;
            let options = TfidfOptions {
                norm,
                use_idf,
                smooth_idf,
                sublinear_tf,
            };
            let words = TfidfVectorizer::fit_with_options(&train, options).map_err(Error::msg)?;
            let weights = TfidfTransformer::fit_with_options(&x, options).map_err(Error::msg)?;
            let words: TfidfVectorizer = serde_json::from_slice(&serde_json::to_vec(&words)?)?;
            let weights: TfidfTransformer = serde_json::from_slice(&serde_json::to_vec(&weights)?)?;
            assert_eq!(words.dictionary.vocabulary, names);
            assert_eq!(words.idf(), weights.idf());
            if use_idf {
                let idf: Vec<f64> = reference.getattr("idf_")?.extract()?;
                assert_eq!(words.idf().len(), idf.len());
                for (v, w) in words.idf().iter().zip(idf) {
                    assert!((v - w).abs() < 1e-12);
                }
            }
            compare(
                words.transform_sparse(&test).map_err(Error::msg)?,
                &expected,
            )?;
            compare(weights.transform_sparse(&q).map_err(Error::msg)?, &expected)?;
        }
        Ok(())
    })
}

#[test]
#[cfg(target_pointer_width = "64")]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn restored_quadratic_columns_beyond_u32_match_scipy_indices() -> Result<()> {
    fn rows(n: usize, seed: u64) -> Result<CsrMatrix> {
        let mut rng = StdRng::seed_from_u64(seed);
        let columns = (0..n)
            .flat_map(|_| [0, rng.random_range(1..100_000), 100_000])
            .collect();
        CsrMatrix::new(
            (n, 100_001),
            (0..=n).map(|i| 3 * i).collect(),
            columns,
            [2., -1., 3.].repeat(n),
        )
        .map_err(Error::msg)
    }
    let train = rows(257, 330)?;
    let test = rows(521, 331)?;
    let fit = PolynomialFeatures::new(2).fit(&train).map_err(Error::msg)?;
    let saved: PolynomialMap = serde_json::from_slice(&serde_json::to_vec(&fit)?)?;
    let out = saved.transform_sparse(&test).map_err(Error::msg)?;
    assert!(out.shape().1 > u32::MAX as usize);
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let csr = py.import("scipy.sparse")?.getattr("csr_matrix")?;
        let convert = |x: CsrMatrix| {
            let shape = x.shape();
            let (offsets, indices, data) = x.into_parts();
            csr.call1(((data, indices, offsets), shape))
        };
        let reference = py
            .import("sklearn.preprocessing")?
            .getattr("PolynomialFeatures")?
            .call0()?;
        reference.call_method1("fit", (convert(train)?,))?;
        compare(
            out,
            &reference.call_method1("transform", (convert(test)?,))?,
        )
    })
}
