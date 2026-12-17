#![cfg(feature = "reference")]

//! A wide vocabulary makes accidental dense conversion expensive even
//! when every record names only two features.
use pyo3::prelude::*;
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::feature_extraction::{DictVectorizer, Record};

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn dictionary_preserves_known_entries_including_signed_zero() -> PyResult<()> {
    const WIDTH: usize = 32_768;
    let train: Vec<_> = (0..WIDTH)
        .rev()
        .map(|j| Record::from([(format!("sensor{j}"), 1.), ("bias".into(), 1.)]))
        .collect();
    let mut rng = StdRng::seed_from_u64(202);
    let query: Vec<_> = (0..16_385)
        .map(|i| match i % 4 {
            0 => Record::new(),
            1 => Record::from([("unseen".into(), 4.)]),
            _ => Record::from([
                (format!("sensor{}", rng.random_range(0..WIDTH)), -0.),
                ("bias".into(), rng.random_range(-1.0..1.0)),
                ("unseen".into(), 2.),
            ]),
        })
        .collect();
    let model = DictVectorizer::fit(&train);
    let matrix = model.transform_sparse(&query).unwrap();
    assert_eq!(matrix.shape(), (query.len(), WIDTH + 1));
    assert_eq!(matrix.nnz(), 16_384);
    let (offsets, ids, values) = matrix.into_parts();
    Python::initialize();
    Python::attach(|py| {
        let reference = py
            .import("sklearn.feature_extraction")?
            .getattr("DictVectorizer")?
            .call0()?
            .call_method1("fit", (train,))?;
        let names: Vec<String> = reference.getattr("feature_names_")?.extract()?;
        assert_eq!(names, model.vocabulary);
        let sparse = reference.call_method1("transform", (query,))?;
        assert_eq!(offsets, sparse.getattr("indptr")?.extract::<Vec<usize>>()?);
        assert_eq!(ids, sparse.getattr("indices")?.extract::<Vec<usize>>()?);
        let data: Vec<f64> = sparse.getattr("data")?.extract()?;
        assert_eq!(data.len(), values.len());
        for (a, b) in data.iter().zip(values) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn selected_readings_round_trip_without_a_full_width_dense_matrix() -> PyResult<()> {
    const WIDTH: usize = 32_768;
    let train = vec![Record::from_iter(
        (0..WIDTH).rev().map(|j| (format!("sensor{j:05}"), 1.)),
    )];
    let query: Vec<_> = (0..16_385)
        .map(|i| match i % 4 {
            0 => Record::new(),
            1 => Record::from([("unknown".into(), 7.), ("sensor00001".into(), 3.)]),
            2 => Record::from([
                ("sensor32767".into(), -0.),
                ("sensor00000".into(), i as f64),
            ]),
            _ => Record::from([
                ("sensor32767".into(), -(i as f64)),
                ("sensor00000".into(), 2.),
            ]),
        })
        .collect();
    let model = DictVectorizer::fit(&train);
    let keep = [WIDTH - 1, 0];
    let (small, order) = model.restrict(&keep).unwrap();
    assert_eq!(order, [1, 0]);
    let encoded = small.transform_sparse(&query).unwrap();
    let decoded = small.inverse_transform(&encoded).unwrap();
    let dense = small.transform(&query);
    assert_eq!(small.inverse_transform(&dense).unwrap(), decoded);
    assert_eq!(encoded.shape(), (query.len(), 2));
    assert_eq!(encoded.nnz(), 16_384);
    assert_eq!(decoded.iter().map(Record::len).sum::<usize>(), 12_288);
    Python::initialize();
    Python::attach(|py| {
        let reference = py
            .import("sklearn.feature_extraction")?
            .getattr("DictVectorizer")?
            .call0()?
            .call_method1("fit", (train,))?;
        reference.call_method1("restrict", (keep.to_vec(), true))?;
        let names: Vec<String> = reference.getattr("feature_names_")?.extract()?;
        assert_eq!(
            names,
            order
                .iter()
                .map(|&j| small.vocabulary[j].as_str())
                .collect::<Vec<_>>()
        );
        let sparse = reference.call_method1("transform", (query,))?;
        let offsets: Vec<usize> = sparse.getattr("indptr")?.extract()?;
        let ids: Vec<usize> = sparse.getattr("indices")?.extract()?;
        let values: Vec<f64> = sparse.getattr("data")?.extract()?;
        assert_eq!(offsets.len(), dense.nrows() + 1);
        assert_eq!(ids.len(), encoded.nnz());
        assert_eq!(values.len(), encoded.nnz());
        // Reversing the two columns also reverses their stored order.
        // Compare the sign of each zero before toarray() can discard it.
        for (i, pair) in offsets.windows(2).enumerate() {
            let native = encoded.row(i).map(|(j, v)| (j, v.to_bits()));
            let expected = (pair[0]..pair[1])
                .rev()
                .map(|k| (order[ids[k]], values[k].to_bits()));
            assert!(native.eq(expected), "CSR row {i}");
        }
        let inverse: Vec<Record> = reference
            .call_method1("inverse_transform", (&sparse,))?
            .extract()?;
        assert_eq!(decoded, inverse);
        let expected: Vec<Vec<f64>> = sparse
            .call_method0("toarray")?
            .call_method0("tolist")?
            .extract()?;
        assert_eq!(expected.len(), dense.nrows());
        for (i, row) in expected.iter().enumerate() {
            assert_eq!(row, &[dense[[i, order[0]]], dense[[i, order[1]]]]);
        }
        println!(
            "32,768 → 2 keys · 16,385 queries · {} stored entries · {} nonzero readings",
            encoded.nnz(),
            decoded.iter().map(Record::len).sum::<usize>()
        );
        Ok(())
    })
}
