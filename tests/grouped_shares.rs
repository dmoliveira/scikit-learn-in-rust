use sklearn_rust::{
    Matrix, Result, array,
    metrics::{PredictionShares, grouped_prediction_shares},
};

fn check(shares: &PredictionShares, expected: [f64; 6], denominator: f64) {
    let values = shares
        .mean_probability
        .iter()
        .chain(&shares.top_class_frequency);
    for (&value, numerator) in values.zip(expected) {
        assert!((value - numerator / denominator).abs() < 1e-14);
    }
}

#[test]
fn uneven_groups_match_inverse_size_weights() -> Result<()> {
    let p = array![
        [8., 1., 1.],
        [1., 8., 1.],
        [7., 2., 1.],
        [1., 1., 8.],
        [2., 7., 1.],
        [1., 8., 1.]
    ] / 10.;
    let ids = [7, 9, 7, 2, 9, 7];
    let report = grouped_prediction_shares(&p, &ids)?;
    assert_eq!((report.rows, report.groups), (6, 3));
    assert_eq!((report.repeated_groups, report.mixed_groups), (2, 1));
    assert_eq!(report.mixed_fraction(), Some(0.5));
    check(&report.by_row, [20., 27., 13., 20., 30., 10.], 60.);
    let equal = [47., 73., 60., 40., 80., 60.];
    check(&report.by_group, equal, 180.);
    for order in [&[5, 0, 3, 1, 4, 2][..], &[0, 1, 2, 3, 4, 5, 0, 2, 5][..]] {
        let keys: Vec<_> = order.iter().map(|&i| usize::MAX - ids[i]).collect();
        let rows = Matrix::from_shape_fn((keys.len(), 3), |(i, j)| p[[order[i], j]]);
        let mix = grouped_prediction_shares(&rows, &keys)?;
        check(&mix.by_group, equal, 180.);
        assert_eq!(mix.mixed_fraction(), Some(0.5));
        if keys.len() == 6 {
            check(&mix.by_row, [20., 27., 13., 20., 30., 10.], 60.);
        } else {
            assert_ne!(mix.by_row, report.by_row);
        }
        let mut weighted = [0.; 6];
        for (i, key) in keys.iter().enumerate() {
            let weight = 1. / keys.iter().filter(|&k| k == key).count() as f64;
            for j in 0..3 {
                weighted[j] += weight * rows[[i, j]];
            }
            let top = [0, 1, 0, 2, 1, 1][order[i]];
            weighted[3 + top] += weight;
        }
        check(&mix.by_group, weighted, 3.);
    }
    Ok(())
}

#[test]
fn ties_choose_first_column_and_singletons_have_no_disagreement_rate() -> Result<()> {
    let p = array![[0.5, 0.5, 0.], [0., 0.5, 0.5]];
    for groups in [[0, 0], [0, usize::MAX]] {
        let mix = grouped_prediction_shares(&p, &groups)?;
        assert_eq!(mix.by_row, mix.by_group);
        assert_eq!(mix.by_row.top_class_frequency, array![0.5, 0.5, 0.]);
        assert_eq!(mix.mixed_fraction(), (groups[1] == 0).then_some(1.));
    }
    Ok(())
}

#[test]
fn requires_aligned_normalized_rows_with_explicit_classes() {
    for shape in [(0, 3), (3, 0), (3, 1)] {
        assert!(grouped_prediction_shares(&Matrix::ones(shape), &vec![0; shape.0]).is_err());
    }
    // Matrix enforces uniform width at construction.
    assert!(Matrix::from_shape_vec((2, 3), vec![0.5, 0.5, 0.3, 0.3, 0.4]).is_err());
    assert!(grouped_prediction_shares(&array![[0., 1.]], &[1, 2]).is_err());
    for bad in [f64::NAN, f64::INFINITY, -1e-10, 1. + 1e-10, 0.5 + 2e-8] {
        let other = if bad < 0. {
            1.
        } else if bad > 1. {
            0.
        } else {
            0.5
        };
        assert!(grouped_prediction_shares(&array![[bad, other]], &[0]).is_err());
    }
    let p = array![[0.5, 0.5 + 5e-9]];
    assert_eq!(
        grouped_prediction_shares(&p, &[0])
            .unwrap()
            .by_row
            .mean_probability,
        p.row(0)
    );
}
