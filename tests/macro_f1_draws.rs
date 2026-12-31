use sklearn_rust::{
    Axis, Labels, Result, array,
    metrics::{
        ClassificationStats, PairedBalancedAccuracyBootstrap, PairedMacroF1Bootstrap,
        group_bootstrap_draws,
    },
};

#[test]
fn macro_f1_draws_reproduce_the_full_enumeration_despite_identical_recall() -> Result<()> {
    let y = array![0, 0, 0, 0, 1, 1, 2, 2];
    let a = array![0, 0, 0, 2, 1, 2, 2, 1];
    let b = array![0, 0, 0, 1, 1, 0, 2, 0];
    let groups = [11, 11, 22, 33, 22, 33, 44, 44];
    let plan = PairedMacroF1Bootstrap::new(&y, &b, &a, &groups)?;
    let recall = PairedBalancedAccuracyBootstrap::new(&y, &b, &a, &groups)?;
    let reverse = PairedMacroF1Bootstrap::new(&y, &a, &b, &groups)?;
    assert_eq!(plan.groups(), [11, 22, 33, 44]);
    assert_eq!(plan.classes(), [0, 1, 2]);

    let draws: Vec<[usize; 4]> = (0..256)
        .map(|mut draw| {
            let mut multiplicities = [0; 4];
            for _ in 0..4 {
                multiplicities[draw % 4] += 1;
                draw /= 4;
            }
            multiplicities
        })
        .collect();
    let report = plan.resample(draws.iter())?;
    assert_eq!(
        (report.attempted, report.valid, report.undefined),
        (256, 160, 96)
    );
    assert_eq!((report.wins, report.losses, report.ties), (122, 24, 14));
    assert!((report.observed - 8. / 315.).abs() < 1e-15);
    assert_eq!(report.is_degenerate(), Some(false));
    let mut sorted = Vec::new();
    for (counts, &score) in draws.iter().zip(report.draws()) {
        let rows = |v: &Labels| {
            Labels::from_iter(
                groups
                    .iter()
                    .zip(v)
                    .flat_map(|(key, &label)| std::iter::repeat_n(label, counts[*key / 11 - 1])),
            )
        };
        let target = rows(&y);
        let recall = recall.difference(counts)?;
        if (0..3).any(|c| !target.iter().any(|&v| v == c)) {
            assert_eq!(recall, None);
            assert_eq!(score, None);
            continue;
        }
        assert_eq!(recall, Some(0.));
        let score = score.unwrap();
        let f1 = |v| ClassificationStats::from_batch(&target, &rows(v))?.macro_f1();
        let oracle = f1(&b)? - f1(&a)?;
        assert!((score - oracle).abs() <= 3e-16);
        assert_eq!(reverse.difference(counts)?, Some(-score));
        if oracle.abs() < 3e-16 {
            assert_eq!(score, 0.);
        }
        sorted.push(oracle);
    }
    sorted.sort_by(f64::total_cmp);
    for (p, expected) in [
        (0., sorted[0]),
        (0.5, sorted[79].midpoint(sorted[80])),
        (1., sorted[159]),
    ] {
        assert!((report.quantile(p)?.unwrap() - expected).abs() < 3e-16);
    }
    let relabeled = [3, 3, 801, 1579, 801, 1579, usize::MAX, usize::MAX];
    let order = [7, 2, 5, 0, 1, 4, 6, 3];
    let shuffled = PairedMacroF1Bootstrap::new(
        &y.select(Axis(0), &order),
        &b.select(Axis(0), &order),
        &a.select(Axis(0), &order),
        &order.map(|i| relabeled[i]),
    )?;
    assert_eq!(shuffled.groups(), [3, 801, 1579, usize::MAX]);
    assert_eq!(shuffled.resample(draws.iter())?, report);

    let shared: Result<Vec<_>> =
        group_bootstrap_draws(plan.groups(), 500, 42, |counts| plan.difference(counts))?.collect();
    assert_eq!(plan.sample(500, 42)?.draws(), shared?);
    let identical = PairedMacroF1Bootstrap::new(&y, &a, &a, &groups)?.resample(draws.iter())?;
    assert_eq!(
        (identical.wins, identical.ties, identical.losses),
        (0, 160, 0)
    );
    assert_eq!(identical.is_degenerate(), Some(true));
    Ok(())
}

#[test]
fn only_true_support_defines_a_draw_and_validation_is_checked() -> Result<()> {
    let y = array![5, 9, 9];
    let predicted = array![5, 5, 5];
    let plan = PairedMacroF1Bootstrap::new(&y, &predicted, &y, &[7; 3])?;
    assert_eq!(plan.difference(&[1])?, Some(-0.75));
    assert_eq!(plan.sample(8, 3)?.draws(), &[Some(-0.75); 8]);
    let missing = PairedMacroF1Bootstrap::new(&y, &predicted, &y, &[7, 8, 8])?;
    // These draws have true label 9 only, even though they predict 5.
    let report = missing.resample([[0, 2], [0, 2]])?;
    assert_eq!(
        (report.attempted, report.valid, report.undefined),
        (2, 0, 2)
    );
    assert_eq!(report.quantile(0.5)?, None);
    assert_eq!(report.is_degenerate(), None);
    assert!(report.quantile(f64::NAN).is_err());
    assert!(missing.difference(&[0]).is_err());
    assert!(missing.difference(&[usize::MAX, 3]).is_err());
    assert!(missing.sample(0, 7).is_err());
    assert!(missing.sample(usize::MAX, 7).is_err());
    assert!(PairedMacroF1Bootstrap::new(&y, &array![6, 9, 9], &y, &[7; 3]).is_err());
    assert!(PairedMacroF1Bootstrap::new(&y, &y, &array![5], &[7; 3]).is_err());
    assert!(PairedMacroF1Bootstrap::new(&y, &y, &y, &[7, 8]).is_err());
    Ok(())
}
