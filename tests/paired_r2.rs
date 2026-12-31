use sklearn_rust::{
    Result, Vector, array,
    metrics::{PairedRegressionBootstrap, group_bootstrap_draws},
};

#[test]
fn same_forecast_improvement_on_different_target_ranges() -> Result<()> {
    let y = array![0., 2., 10., 102.];
    let old = &y + 1.;
    let plan = PairedRegressionBootstrap::new_with_r2(&y, &old, &y, &[9, 9, 11, 13])?;
    let counts = [[1, 1, 1], [1, 2, 0], [3, 0, 0], [0, 3, 0]];
    let report = plan.resample_r2(counts)?;
    assert_eq!(plan.groups(), [9, 11, 13]);
    assert_eq!(report.observed, Some(4. / 7259.));
    assert_eq!((report.attempted, report.defined), (4, 3));
    assert_eq!(
        report.draws(),
        [Some(4. / 7259.), Some(4. / 83.), Some(1.), None]
    );
    assert_eq!(report.quantile(0.)?, Some(4. / 7259.));
    assert_eq!(report.quantile(1. / 3.)?, Some(4. / 7259.));
    assert_eq!(report.quantile(0.5)?, Some(4. / 83.));
    assert_eq!(report.quantile(1.)?, Some(1.));
    assert_eq!(plan.resample_mse(counts)?, [1.; 4]);
    for draw in plan.resample(counts)?.draws() {
        assert_eq!((draw.mae, draw.rmse), (1., 1.));
    }
    assert_eq!(plan.leave_one_out_r2(13)?, Some(3. / 56.));
    assert!(plan.leave_one_out_r2(73).is_err());
    Ok(())
}

#[test]
fn the_timetable_median_counts_every_defined_ordered_draw() -> Result<()> {
    let target = array![0., 10., 102., 2.];
    let plan =
        PairedRegressionBootstrap::new_with_r2(&target, &(&target + 1.), &target, &[3, 8, 11, 3])?;
    let draws = (0..27).map(|draw| {
        let mut counts = [0; 3];
        for service in [draw / 9, draw / 3 % 3, draw % 3] {
            counts[service] += 1;
        }
        counts
    });
    let report = plan.resample_r2(draws)?;
    assert_eq!((report.attempted, report.defined), (27, 25));
    assert_eq!(report.draws()[13], None);
    assert_eq!(report.draws()[26], None);
    // The unweighted median of the seven distinct values is 25/40824.
    assert_eq!(report.quantile(0.5)?, Some(4. / 7259.));
    Ok(())
}

#[test]
fn shared_seed_and_sparse_interleaved_ids_match_explicit_expansion() -> Result<()> {
    let keys = [17, 99, 17, 704, 99, 18, 17, 99, 18];
    let y = [-11, 15, 2, 79, -6, 33, 5, 5, 33];
    let a = [-10, -23, 3, 78, -10, 19, 6, 5, 33];
    let b = [-2, 13, 3, 39, 0, 35, 5, 7, 33];
    let values = |x: [i128; 9]| Vector::from_iter(x.map(|v| v as f64));
    let (target, incumbent, candidate) = (values(y), values(a), values(b));
    let fit = |old, new| PairedRegressionBootstrap::new_with_r2(&target, old, new, &keys);
    let plan = fit(&incumbent, &candidate)?;
    let plain = PairedRegressionBootstrap::new(&target, &incumbent, &candidate, &keys)?;
    let reverse = fit(&candidate, &incumbent)?;
    let identical = fit(&candidate, &candidate)?;
    let draws: Vec<_> =
        group_bootstrap_draws(plan.groups(), 1024, 59, |counts| counts.to_vec())?.collect();
    let report = plan.sample_r2(1024, 59)?;
    assert_eq!(report, plan.resample_r2(&draws)?);
    assert_eq!(plan.sample(1024, 59)?, plain.sample(1024, 59)?);
    assert_eq!(plan.sample_mse(1024, 59)?, plain.sample_mse(1024, 59)?);
    for (counts, &actual) in draws.iter().zip(report.draws()) {
        let expanded: Vec<_> = keys
            .iter()
            .enumerate()
            .flat_map(|(row, key)| {
                let multiplicity = counts[plan.groups().binary_search(key).unwrap()];
                std::iter::repeat_n(row, multiplicity)
            })
            .collect();
        let n = expanded.len() as i128;
        let s: i128 = expanded.iter().map(|&i| y[i]).sum();
        let t: i128 = expanded.iter().map(|&i| y[i] * y[i]).sum();
        let gap: i128 = expanded
            .iter()
            .map(|&i| (a[i] - y[i]).pow(2) - (b[i] - y[i]).pow(2))
            .sum();
        let expected = (n * t != s * s).then(|| (n * gap) as f64 / (n * t - s * s) as f64);
        assert_eq!(actual, expected);
        assert_eq!(reverse.difference_r2(counts)?, expected.map(|v| -v));
        assert_eq!(identical.difference_r2(counts)?, expected.map(|_| 0.));
    }
    assert!(report.defined > 900 && report.defined < report.attempted);
    assert!(plain.observed_r2().is_err());
    Ok(())
}

#[test]
fn common_shifts_and_signed_power_of_two_units_cancel() -> Result<()> {
    let key = [9, 9, 11, 13];
    let y = array![0., 2., 10., 102.];
    let old = &y + 1.;
    let ordinary =
        PairedRegressionBootstrap::new_with_r2(&y, &old, &y, &key)?.sample_r2(400, 83)?;
    for (factor, offset) in [
        (1., 2_f64.powi(52)),
        (2_f64.powi(900), 0.),
        (-2_f64.powi(900), 0.),
        (f64::from_bits(1), 0.),
        (-f64::from_bits(1), 0.),
    ] {
        let shifted_y = y.mapv(|v| v * factor + offset);
        let shifted_a = old.mapv(|v| v * factor + offset);
        let shifted =
            PairedRegressionBootstrap::new_with_r2(&shifted_y, &shifted_a, &shifted_y, &key)?;
        assert_eq!(shifted.sample_r2(400, 83)?, ordinary);
    }
    Ok(())
}

#[test]
fn undefined_draws_and_out_of_range_r2_do_not_change_other_metrics() -> Result<()> {
    let y = array![-0., 0.];
    let plan = PairedRegressionBootstrap::new_with_r2(&y, &array![1., 1.], &y, &[2, 3])?;
    let report = plan.sample_r2(5, 7)?;
    assert_eq!(report.observed, None);
    assert_eq!(report.draws(), [None; 5]);
    assert_eq!(report.quantile(0.5)?, None);
    assert!(report.quantile(f64::NAN).is_err());
    assert_eq!(plan.leave_one_out_r2(2)?, None);
    assert_eq!(plan.difference(&[1, 1])?.rmse, 1.);
    assert!(plan.difference_r2(&[0]).is_err());
    assert!(plan.difference_r2(&[usize::MAX, 4]).is_err());
    assert!(plan.sample_r2(0, 3).is_err());
    assert!(plan.sample_r2(usize::MAX, 3).is_err());

    let y = array![0., f64::from_bits(1)];
    let plan = PairedRegressionBootstrap::new_with_r2(&y, &array![1., 1.], &y, &[2, 2])?;
    assert!(plan.observed_r2().is_err());
    assert!(plan.sample_r2(4, 5).is_err());
    assert!(plan.leave_one_out_r2(2).is_err());
    assert_eq!(plan.observed().rmse, 1.);
    assert_eq!(plan.observed_mse()?, 1.);
    Ok(())
}
