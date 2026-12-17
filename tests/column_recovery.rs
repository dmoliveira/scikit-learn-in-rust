use sklearn_rust::{
    Result, array,
    compose::{
        Column, ColumnTransformer, InputColumn, MixedData, Output, Transformed, sampling::Rows,
    },
    csr::CsrMatrix,
    impute::Strategy,
    model_selection::Split,
    preprocessing::DropCategory,
};

fn numeric(column: usize, scale: bool) -> Column {
    Column::Numerical {
        columns: vec![column],
        impute: None,
        scale,
    }
}

fn category(drop: DropCategory) -> Column {
    Column::Categorical {
        columns: vec![0],
        drop,
        ignore_unknown: true,
    }
}

#[test]
fn output_order_is_not_the_original_order() -> Result<()> {
    let x = MixedData {
        numerical: array![[2., 10.], [4., 30.]],
        categorical: array![["B"], ["A"]],
    };
    for output in [Output::Dense, Output::Sparse] {
        let model = ColumnTransformer::new(
            vec![
                numeric(1, true),
                category(DropCategory::None),
                numeric(0, false),
            ],
            output,
        )
        .fit(&x)?;
        assert_eq!(model.lineage()[1].output, 1..3);
        let roundtrip = model.inverse_transform(&model.transform(&x)?)?;
        assert_eq!(roundtrip.numerical, x.numerical);
        assert_eq!(roundtrip.categorical, x.categorical);
        let query = MixedData {
            numerical: x.numerical.clone(),
            categorical: array![["C"], ["B"]],
        };
        let values = model.transform(&query)?;
        assert!(model.inverse_transform(&values).is_err());
        let partial = model.inverse_partial(&values)?;
        assert_eq!(partial.categorical, array![[None], [Some("B")]]);
        assert_eq!(partial.losses[0].input, InputColumn::Categorical(0));
    }
    Ok(())
}

#[test]
fn dropped_baseline_and_unknown_cannot_be_distinguished() -> Result<()> {
    let x = MixedData {
        numerical: array![[0., 1., f64::NAN, 3.], [2., 1., f64::NAN, 4.]],
        categorical: array![["a"], ["b"]],
    };
    let model = ColumnTransformer::new(
        vec![
            numeric(0, true),
            numeric(0, false),
            Column::Numerical {
                columns: vec![2, 3],
                impute: Some(Strategy::Mean),
                scale: false,
            },
            category(DropCategory::First),
        ],
        Output::Dense,
    )
    .fit(&x)?;
    let z = model.transform(&x)?;
    assert_eq!(model.lineage()[2].output, 2..3);
    assert!(model.inverse_transform(&z).is_err());
    let partial = model.inverse_partial(&z)?;
    assert_eq!(partial.losses.len(), 5);
    assert!(partial.numerical.iter().all(Option::is_none));
    assert_eq!(partial.categorical, array![[None], [Some("b")]]);
    Ok(())
}

#[test]
fn zero_width_fields_do_not_shift_the_next_indicator_or_numeric_block() -> Result<()> {
    let x = MixedData {
        numerical: array![[5., -1.], [7., 1.], [9., 3.]],
        categorical: array![["a", "only", "u"], ["b", "only", "u"], ["c", "only", "v"]],
    };
    for output in [Output::Dense, Output::Sparse] {
        for ignore_unknown in [true, false] {
            let model = ColumnTransformer::new(
                vec![
                    numeric(1, true),
                    Column::Categorical {
                        columns: vec![0, 1, 2],
                        drop: DropCategory::First,
                        ignore_unknown,
                    },
                    numeric(0, false),
                ],
                output,
            )
            .fit(&x)?;
            let z = model.transform(&x)?;
            assert_eq!(model.lineage()[1].output, 1..4);
            let partial = model.inverse_partial(&z)?;
            if ignore_unknown {
                assert!(model.inverse_transform(&z).is_err());
                assert_eq!(partial.losses.len(), 3);
                assert_eq!(
                    partial.categorical,
                    array![
                        [None, None, None],
                        [Some("b"), None, None],
                        [Some("c"), None, Some("v")]
                    ]
                );
            } else {
                assert!(partial.losses.is_empty());
                assert_eq!(model.inverse_transform(&z)?.categorical, x.categorical);
            }
            for i in 0..3 {
                assert_eq!(partial.numerical[[i, 0]], Some(x.numerical[[i, 0]]));
                let error = partial.numerical[[i, 1]].unwrap() - x.numerical[[i, 1]];
                assert!(error.abs() <= 2. * f64::EPSILON);
            }
            let bad = Transformed::Sparse(CsrMatrix::new(
                (1, 5),
                vec![0, 4],
                vec![0, 1, 2, 4],
                vec![3., 1., 1., 9.],
            )?);
            assert!(model.inverse_partial(&bad).is_err());
        }
    }
    Ok(())
}

#[test]
fn sparse_inverse_treats_explicit_zeros_like_empty_rows() -> Result<()> {
    let x = MixedData {
        numerical: array![[0.], [1.]],
        categorical: array![["a"], ["b"]],
    };
    let model = ColumnTransformer::new(
        vec![category(DropCategory::First), numeric(0, false)],
        Output::Sparse,
    )
    .fit(&x)?;
    let z = Transformed::Sparse(CsrMatrix::new(
        (3, 2),
        vec![0, 0, 2, 3],
        vec![0, 1, 0],
        vec![-0., 17., 1.],
    )?);
    let partial = model.inverse_partial(&z)?;
    assert_eq!(partial.categorical, array![[None], [None], [Some("b")]]);
    assert_eq!(
        partial.numerical,
        array![[Some(0.)], [Some(17.)], [Some(0.)]]
    );
    Ok(())
}

#[test]
fn training_selection_preserves_metadata_and_cannot_hide_validation_outliers() -> Result<()> {
    let data = Rows {
        x: array![[0.], [1000.], [2.]],
        y: array![0, 1, 2],
        ids: vec![31, 42, 53],
        groups: vec![8, 9, 10],
        weights: array![1., 2., 3.],
    };
    let split = Split {
        train: vec![2, 0],
        test: vec![1],
    };
    let (train, test) = data.fit_resample(&split, |rows| {
        assert_eq!(rows.ids, [53, 31]);
        assert_eq!(rows.x, array![[2.], [0.]]);
        Ok(vec![31, 53, 31])
    })?;
    assert_eq!(train.groups, [8, 10, 8]);
    assert_eq!(train.weights, array![1., 3., 1.]);
    assert_eq!(train.y, array![0, 2, 0]);
    assert_eq!(test.ids, [42]);
    assert_eq!(test.x, array![[1000.]]);
    assert!(data.fit_resample(&split, |_| Ok(data.ids.clone())).is_err());
    assert!(
        data.fit_resample(
            &Split {
                train: vec![1, 2],
                test: vec![1]
            },
            |_| unreachable!()
        )
        .is_err()
    );
    Ok(())
}
