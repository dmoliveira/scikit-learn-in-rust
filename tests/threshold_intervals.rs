use sklearn_rust::{
    array,
    ensemble::SoftVotingWeights,
    model_selection::{
        Direction, FixedThresholdClassifier, Split, ThresholdIntervalError,
        TunedThresholdClassifierCV,
    },
};

#[test]
fn voting_interval_spans_the_boundary_without_changing_the_fitted_decision() {
    let p = array![
        [0.10, 0.50, 0.10],
        [0.50, 0.10, 0.50],
        [0.90, 0.50, 0.90],
        [0.50, 0.90, 0.50]
    ];
    let y = array![0, 0, 1, 1];
    let query = array![[0.80, 0.10, 0.80]];
    let vote = FixedThresholdClassifier::new(0.5)
        .fit(
            &p,
            &y,
            |x, y| SoftVotingWeights::fit(x, y, 0.08),
            |f, x| f.predict_proba(x),
        )
        .unwrap();
    let scores = vote.estimator.predict_proba(&query).unwrap();
    let score = scores[0];
    assert!((score - 0.5).abs() < 1e-12);
    let report = vote
        .assess_intervals(&scores, &[(score - 1e-12, score + 1e-12)])
        .unwrap();
    assert_eq!(report.labels, vote.predict(&query).unwrap());
    assert_eq!(report.labels[0], usize::from(score >= 0.5));
    assert_eq!(report.can_flip, [true]);

    let exact = vote
        .assess_intervals(
            &array![0.499, 0.5, 0.5, 0.5, 0.499],
            &[
                (0.499, 0.5),
                (0.499, 0.5),
                (0.5, 0.501),
                (0.5, 0.5),
                (0.49, 0.499),
            ],
        )
        .unwrap();
    assert_eq!(exact.labels, array![0, 1, 1, 1, 0]);
    assert_eq!(exact.can_flip, [true, true, false, false, false]);
}

#[test]
fn margin_reports_use_the_smaller_fitted_label_as_positive() {
    let x = array![[-1.], [1.], [-2.], [2.]];
    let y = array![9, 4, 9, 4];
    let fit = |_: &_, _: &_| Ok(());
    let response = |_: &(), x: &sklearn_rust::Matrix| Ok(x.column(0).to_owned());
    let fixed = FixedThresholdClassifier {
        threshold: 0.,
        pos_label: Some(4),
    }
    .fit(&x, &y, fit, response)
    .unwrap();
    let scores = array![-0.1, -0., 0.1];
    let bounds = [(-0.2, -0.1), (-0.01, 0.), (0., 0.2)];
    let report = fixed.assess_intervals(&scores, &bounds).unwrap();
    assert_eq!(report.labels, array![9, 4, 4]);
    assert_eq!(report.can_flip, [false, true, false]);
    assert_eq!(
        report.labels,
        fixed.predict(&array![[-0.1], [-0.], [0.1]]).unwrap()
    );

    let mut tuned = TunedThresholdClassifierCV::new(
        vec![3., 0., -3.],
        Direction::Maximize,
        vec![
            Split {
                train: vec![0, 1],
                test: vec![2, 3],
            },
            Split {
                train: vec![2, 3],
                test: vec![0, 1],
            },
        ],
    );
    tuned.pos_label = Some(4);
    let tuned = tuned
        .fit(&x, &y, fit, response, |actual, guessed| {
            Ok(f64::from(actual == guessed))
        })
        .unwrap();
    assert_eq!(tuned.best_threshold(), 0.);
    assert_eq!(tuned.assess_intervals(&scores, &bounds).unwrap(), report);
}

#[test]
fn malformed_intervals_report_the_first_bad_row() {
    let fit = FixedThresholdClassifier::new(0.5)
        .fit(
            &array![[0.], [1.]],
            &array![0, 1],
            |_, _| Ok(()),
            |_, _| Ok(array![0.5, 0.5]),
        )
        .unwrap();
    assert_eq!(
        fit.assess_intervals(&array![0.5, 0.5], &[(0.5, 0.5)]),
        Err(ThresholdIntervalError::LengthMismatch {
            scores: 2,
            intervals: 1
        }),
    );
    for interval in [(0.9, 0.1), (f64::NAN, 1.), (0., f64::INFINITY)] {
        assert_eq!(
            fit.assess_intervals(&array![0.5, 0.5], &[(0., 1.), interval]),
            Err(ThresholdIntervalError::InvalidBounds { row: 1 }),
        );
    }
    for score in [f64::NAN, f64::INFINITY, -0.01, 1.01] {
        let error = fit
            .assess_intervals(&array![0.5, score], &[(0., 1.), (0., 1.)])
            .unwrap_err();
        assert_eq!(error, ThresholdIntervalError::ScoreOutsideBounds { row: 1 });
        assert!(error.to_string().contains("row 1"));
    }
    let empty = fit.assess_intervals(&array![], &[]).unwrap();
    assert!(empty.labels.is_empty() && empty.can_flip.is_empty());
}
