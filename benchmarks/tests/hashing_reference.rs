#![cfg(feature = "reference")]

//! Compare row boundaries and every stored bit. The wide case would need
//! over 128 GiB if a worker tried to construct a dense f64 matrix.
use anyhow::{Error, Result, ensure};
use pyo3::{
    prelude::*,
    types::{PyBytes, PyDict, PyList},
};
use sklearn_rust::{
    feature_extraction::{FeatureHasher, HashAnalyzer, HashingOptions, HashingVectorizer},
    preprocessing::Norm,
};

const ROWS: usize = 65_539;

fn documents() -> impl Iterator<Item = String> {
    (0..ROWS).map(|i| match i % 13 {
        0 => String::new(),
        1 => "cat dog".into(),
        2 => "猫\t a".into(),
        _ => format!("Cat and DOG,   Café 東京 cat #{}", i % 257),
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn document_windows_match_before_and_after_signed_reduction() -> Result<()> {
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        ensure!(py.import("sklearn")?.getattr("__version__")?.eq("1.10.0")?);
        let reference = py
            .import("sklearn.feature_extraction.text")?
            .getattr("HashingVectorizer")?;
        let query = PyList::new(py, documents().collect::<Vec<_>>())?;
        for (width, name, range, binary, signed, norm) in [
            (1, "word", (1, 1), false, true, None),
            (1, "word", (1, 1), true, true, None),
            (1 << 20, "word", (1, 1), false, true, Some("l2")),
            (257, "word", (1, 2), false, false, Some("l1")),
            (257, "char", (2, 2), false, true, Some("l2")),
            (257, "char_wb", (3, 4), true, true, Some("l1")),
        ] {
            let opts = PyDict::new(py);
            opts.set_item("analyzer", name)?;
            opts.set_item("ngram_range", range)?;
            opts.set_item("n_features", width)?;
            opts.set_item("binary", binary)?;
            opts.set_item("alternate_sign", signed)?;
            opts.set_item("norm", norm)?;
            let mut options = HashingOptions {
                analyzer: match name {
                    "char" => HashAnalyzer::Char,
                    "char_wb" => HashAnalyzer::CharWb,
                    _ => HashAnalyzer::Word,
                },
                ngram_range: range,
                binary,
                alternate_sign: signed,
                norm: norm.map(|n| if n == "l1" { Norm::L1 } else { Norm::L2 }),
                ..Default::default()
            };
            if range == (1, 2) {
                opts.set_item("stop_words", ["and"])?;
                options.stop_words.insert("and".to_owned());
            }
            let actual = HashingVectorizer(width)
                .transform_sparse_with(documents(), options)
                .map_err(Error::msg)?;
            let expected = reference
                .call((), Some(&opts))?
                .call_method1("transform", (&query,))?;
            assert_eq!(
                actual.shape(),
                expected.getattr("shape")?.extract::<(usize, usize)>()?
            );
            let (offsets, ids, values) = actual.into_parts();
            assert_eq!(
                offsets,
                expected.getattr("indptr")?.extract::<Vec<usize>>()?
            );
            assert_eq!(ids, expected.getattr("indices")?.extract::<Vec<usize>>()?);
            let data = expected.getattr("data")?.extract::<Vec<f64>>()?;
            assert_eq!(data.len(), values.len());
            for (a, b) in data.iter().zip(&values) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{name}, width {width}: {a} vs {b}"
                );
            }
            let zeros = values.iter().filter(|&&v| v == 0.).count();
            println!(
                "{ROWS} × {width}, {name}, binary={binary}: {} entries, {zeros} stored zeros",
                values.len()
            );
        }
        Ok(())
    })
}

fn rows() -> impl Iterator<Item = Vec<(Vec<u8>, f64)>> {
    (0..ROWS).map(|i| {
        let key = format!("order-東京-{i}").into_bytes();
        match i % 13 {
            0 => Vec::new(),
            1 => vec![(key, -0.)],
            2 => vec![(key.clone(), 2.), (key, -2.)],
            _ => vec![
                (key.clone(), 1.25),
                (b"\x80\xff".to_vec(), -0.75),
                (key, -0.25),
                (i.to_le_bytes().to_vec(), (i % 17) as f64 / 8.),
                (b"door\0bell".to_vec(), -1.),
            ],
        }
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn streamed_pairs_match_even_when_two_readings_cancel() -> Result<()> {
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        ensure!(py.import("sklearn")?.getattr("__version__")?.eq("1.10.0")?);
        let reference = py
            .import("sklearn.feature_extraction")?
            .getattr("FeatureHasher")?;
        let query = PyList::empty(py);
        for row in rows() {
            query.append(
                row.iter()
                    .map(|(k, v)| (PyBytes::new(py, k), v))
                    .collect::<Vec<_>>(),
            )?;
        }
        for width in [1, 257, 262_147] {
            for signed in [true, false] {
                let actual = FeatureHasher(width)
                    .transform_pairs(rows(), signed)
                    .map_err(Error::msg)?;
                let opts = PyDict::new(py);
                opts.set_item("input_type", "pair")?;
                opts.set_item("alternate_sign", signed)?;
                let expected = reference
                    .call((width,), Some(&opts))?
                    .call_method1("transform", (&query,))?;
                assert_eq!(
                    actual.shape(),
                    expected.getattr("shape")?.extract::<(usize, usize)>()?
                );
                let (offsets, ids, values) = actual.into_parts();
                assert_eq!(
                    offsets,
                    expected.getattr("indptr")?.extract::<Vec<usize>>()?
                );
                assert_eq!(ids, expected.getattr("indices")?.extract::<Vec<usize>>()?);
                let data = expected.getattr("data")?.extract::<Vec<f64>>()?;
                assert_eq!(data.len(), values.len());
                for (a, b) in data.iter().zip(&values) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
                let zeros = values.iter().filter(|&&v| v == 0.).count();
                ensure!(zeros >= ROWS / 13);
                println!(
                    "{ROWS} × {width}, alternate_sign={signed}: {} entries, {zeros} stored zeros",
                    values.len()
                );
            }
        }
        Ok(())
    })
}
