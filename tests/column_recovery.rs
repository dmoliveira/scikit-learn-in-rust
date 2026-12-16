use sklearn_rust::{
    Result, array,
    compose::{Column, ColumnTransformer, InputColumn, MixedData, Output, sampling::Rows},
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
