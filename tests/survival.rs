use sklearn_rust::{
    Labels, Matrix, Vector,
    linear_model::LogisticRegression,
    metrics::brier_score_loss,
    model_selection::group_k_fold,
    survival::{RiskSet, survival_curve},
};

const CUTS: [f64; 3] = [2., 5., 9.];
const TIMES: [f64; 6] = [2., 3., 9., 4., 5., 9.];
const FAILED: [bool; 6] = [true, true, true, false, false, false];

#[test]
fn six_sensors_with_permuted_rows() {
    for order in [[0, 1, 2, 3, 4, 5], [3, 0, 5, 2, 1, 4]] {
        let set = RiskSet::new(&order.map(|i| TIMES[i]), &order.map(|i| FAILED[i]), &CUTS).unwrap();
        let mut rows: Vec<_> = set
            .rows()
            .map(|r| (order[r.row], r.interval, r.failed))
            .collect();
        rows.sort_unstable();
        assert_eq!(
            rows,
            [
                (0, 0, true),
                (1, 0, false),
                (1, 1, true),
                (2, 0, false),
                (2, 1, false),
                (2, 2, true),
                (3, 0, false),
                (4, 0, false),
                (4, 1, false),
                (5, 0, false),
                (5, 1, false),
                (5, 2, false),
            ]
        );
        let counts: Vec<_> = set
            .intervals()
            .iter()
            .map(|c| (c.usable, c.failures, c.omitted_partial, c.endpoint_support))
            .collect();
        assert_eq!(counts, [(6, 1, 0, 6), (4, 1, 1, 5), (2, 1, 0, 4)]);
        for (index, cut) in CUTS.into_iter().enumerate() {
            let known: Vec<_> = set.endpoint_rows(index).unwrap().collect();
            let expected: Vec<_> = order
                .iter()
                .enumerate()
                .filter_map(|(row, &i)| {
                    (FAILED[i] || TIMES[i] >= cut).then_some((row, FAILED[i] && TIMES[i] <= cut))
                })
                .collect();
            assert_eq!(known, expected);
            assert_eq!(known.len(), set.intervals()[index].endpoint_support);
        }
        let rates: Vec<_> = set
            .intervals()
            .iter()
            .map(|c| c.hazard().unwrap())
            .collect();
        for (p, s) in survival_curve(&rates)
            .unwrap()
            .into_iter()
            .zip([5. / 6., 5. / 8., 5. / 16.])
        {
            assert!((p.survival - s).abs() < 1e-14);
            assert!((p.cumulative_failure - (1. - s)).abs() < 1e-14);
        }
    }
}

#[test]
fn earlier_failures_still_count_in_held_out_cumulative_scores() {
    let risk = RiskSet::new(
        &[1., 2., 2.5, 3., 4.],
        &[true, false, false, true, false],
        &[1., 3.],
    )
    .unwrap();
    let y = Labels::from_iter(
        risk.endpoint_rows(1)
            .unwrap()
            .map(|(_, failed)| usize::from(failed)),
    );
    let conditional = Labels::from_iter(
        risk.rows()
            .filter(|r| r.interval == 1)
            .map(|r| usize::from(r.failed)),
    );
    let score =
        |labels: &Labels, p| brier_score_loss(labels, &Vector::from_elem(labels.len(), p)).unwrap();
    assert_eq!(score(&y, 0.5), 0.25);
    assert_eq!(score(&y, 0.75), 11. / 48.);
    assert_eq!(score(&conditional, 0.75), 0.3125);
    assert!(risk.endpoint_rows(2).is_err());
    assert!(risk.endpoint_rows(usize::MAX).is_err());
}

#[test]
fn support_endpoint_ties_and_validation() {
    let set = RiskSet::new(
        &[0., 2f64.next_down(), 2., 5., 9., 10., 11.],
        &[false, false, true, true, true, true, false],
        &CUTS,
    )
    .unwrap();
    assert_eq!(set.omitted_observations(), 2);
    assert_eq!(set.intervals()[0].omitted_partial, 1);
    assert_eq!(
        set.rows()
            .filter(|r| r.failed)
            .map(|r| (r.row, r.interval))
            .collect::<Vec<_>>(),
        [(2, 0), (3, 1), (4, 2)]
    );
    assert_eq!(set.rows().filter(|r| r.row >= 5 && !r.failed).count(), 6);
    assert_eq!(
        set.endpoint_rows(2).unwrap().collect::<Vec<_>>(),
        [(2, true), (3, true), (4, true), (5, false), (6, false)]
    );
    for event in [false, true] {
        let empty = RiskSet::new(&[2.], &[event], &CUTS).unwrap();
        assert_eq!(empty.endpoint_rows(0).unwrap().next(), Some((0, event)));
        assert_eq!(empty.endpoint_rows(1).unwrap().count(), usize::from(event));
        assert_eq!(empty.intervals()[1].hazard(), None);
        assert_eq!(empty.intervals()[1].endpoint_support, usize::from(event));
    }
    for cuts in [
        &[][..],
        &[0.],
        &[-1.],
        &[1., 1.],
        &[1., 0.5],
        &[f64::INFINITY],
        &[f64::NAN],
    ] {
        assert!(RiskSet::new(&TIMES, &FAILED, cuts).is_err());
    }
    for time in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(RiskSet::new(&[time], &[true], &CUTS).is_err());
    }
    assert!(RiskSet::new(&[], &[], &CUTS).is_err());
    assert!(RiskSet::new(&TIMES, &[false], &CUTS).is_err());
    for h in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert!(survival_curve(&[1., h]).is_err());
    }
    assert!(survival_curve(&[]).is_err());
    let curve = survival_curve(&[0., 1e-24, 1., 0.]).unwrap();
    assert_eq!(curve[0].survival, 1.);
    assert_eq!(curve[1].cumulative_failure, 1e-24);
    assert_eq!(curve[2].survival, 0.);
    assert_eq!(curve[3].cumulative_failure, 1.);
}

#[test]
fn split_devices_before_training_and_query_all_horizons() {
    // Two observations per device. Fit the feature mean only on the training fold.
    let groups: Vec<_> = (0..12).map(|i| i / 2).collect();
    let readings = [4., 6., 3., 2., 2., 1., 1., 4., 6., 5., 7., 9.];
    for split in group_k_fold(&groups, 3, 42).unwrap() {
        let fit = |times: &[f64]| {
            let t: Vec<_> = split.train.iter().map(|&i| times[groups[i]]).collect();
            let e: Vec<_> = split.train.iter().map(|&i| FAILED[groups[i]]).collect();
            let mean = split.train.iter().map(|&i| readings[i]).sum::<f64>() / t.len() as f64;
            let set = RiskSet::new(&t, &e, &CUTS).unwrap();
            let mut inputs = Vec::new();
            let mut labels = Vec::new();
            for record in set.rows() {
                let i = split.train[record.row];
                assert!(split.test.iter().all(|&j| groups[i] != groups[j]));
                inputs.extend([readings[i] - mean, CUTS[record.interval]]);
                labels.push(usize::from(record.failed));
            }
            let x = Matrix::from_shape_vec((labels.len(), 2), inputs).unwrap();
            let model = LogisticRegression::default()
                .fit(&x, &Labels::from(labels))
                .unwrap();
            split
                .test
                .iter()
                .map(|&i| {
                    let query =
                        Matrix::from_shape_fn((3, 2), |(j, k)| [readings[i] - mean, CUTS[j]][k]);
                    let p = model.predict_proba(&query).unwrap();
                    let curve = survival_curve(&p.column(1).to_vec()).unwrap();
                    assert!(curve.windows(2).all(|w| w[1].survival <= w[0].survival));
                    (i, curve)
                })
                .collect::<Vec<_>>()
        };
        let mut changed = TIMES;
        for &i in &split.test {
            changed[groups[i]] = f64::NAN;
        }
        let output = fit(&TIMES);
        assert_eq!(output, fit(&changed));
        assert!(output.iter().map(|r| r.0).eq(split.test));
    }
}
