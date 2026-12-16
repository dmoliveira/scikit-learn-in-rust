use sklearn_rust::{
    Result, array,
    metrics::{
        CalibrationBins::{EqualFrequency, Uniform},
        brier_score_loss, expected_calibration_error as ece,
    },
};

#[test]
fn pooling_hides_opposite_errors_and_does_not_change_loss() -> Result<()> {
    let y = array![1, 0];
    let p = array![0.1, 0.9];
    for rule in [Uniform, EqualFrequency] {
        assert!(ece(&y, &p, rule(1))? < 1e-15);
        assert!((ece(&y, &p, rule(2))? - 0.9).abs() < 1e-15);
        assert_eq!(ece(&y, &array![1., 0.], rule(10))?, 0.);
        assert_eq!(ece(&y, &array![0.25, 0.25], rule(10))?, 0.25);
    }
    assert!((brier_score_loss(&y, &p)? - 0.81).abs() < 1e-15);
    Ok(())
}

#[test]
fn tie_blocks_are_indivisible_and_quantiles_are_not_uniform() -> Result<()> {
    let y = array![1, 0, 1, 0];
    let p = array![0., 0.25, 0.5, 0.5];
    // Uniform: all four predictions in [0, 0.5]. Quantiles: cut at 0.25.
    assert_eq!(ece(&y, &p, Uniform(2))?, 0.1875);
    assert_eq!(ece(&y, &p, EqualFrequency(2))?, 0.1875);
    let y = array![1, 1, 0, 0];
    assert_eq!(ece(&y, &p, EqualFrequency(2))?, 0.6875);
    assert_eq!(ece(&y, &p, Uniform(2))?, 0.1875);
    // Splitting the first two tied rows by input position would yield 0.5.
    let tied = array![0.5, 0.5, 0.5, 0.5];
    assert_eq!(ece(&y, &tied, EqualFrequency(2))?, 0.);
    for count in [0, 65_537] {
        assert!(ece(&y, &p, EqualFrequency(count)).is_err());
    }
    assert!(ece(&array![], &array![], EqualFrequency(1)).is_err());
    assert!(ece(&array![1], &array![f64::NAN], EqualFrequency(1)).is_err());
    Ok(())
}
