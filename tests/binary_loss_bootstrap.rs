use sklearn_rust::{
    Labels, Vector, array,
    metrics::{
        BinaryLossChange, PairedAucBootstrap, PairedBinaryLossBootstrap as Plan, binary_log_loss,
        brier_score_loss,
    },
};

const IDS: [usize; 8] = [20, 9, 20, 31, 9, 9, 4, 31];

fn forecasts() -> (Labels, Vector, Vector) {
    let a = array![0.09, 0.92, 0.82, 0.21, 0.54, 0.47, 0.90, 0.12];
    let b = array![0.12, 0.86, 0.79, 0.20, 0.52, 0.45, 0.87, 0.11];
    let c = array![0.44, 0.60, 0.54, 0.48, 0.15, 0.97, 0.62, 0.40];
    let small = a * 10. + b * 7.;
    (
        array![0, 1, 1, 0, 0, 1, 1, 0],
        &small / 17.,
        (small + c * 3.) / 20.,
    )
}

// Independently expand the selected groups and evaluate the public batch metrics.
fn expanded(
    y: &Labels,
    a: &Vector,
    b: &Vector,
    groups: &[usize],
    keys: &[usize],
) -> BinaryLossChange {
    let rows: Vec<_> = keys
        .iter()
        .flat_map(|g| (0..y.len()).filter(move |&i| groups[i] == *g))
        .collect();
    let labels = Labels::from_iter(rows.iter().map(|&i| y[i]));
    let take = |p: &Vector| Vector::from_iter(rows.iter().map(|&i| p[i]));
    let (first, second) = (take(a), take(b));
    BinaryLossChange {
        brier: brier_score_loss(&labels, &first).unwrap()
            - brier_score_loss(&labels, &second).unwrap(),
        log_loss: binary_log_loss(&labels, &first).unwrap()
            - binary_log_loss(&labels, &second).unwrap(),
    }
}

fn close(a: BinaryLossChange, b: BinaryLossChange) {
    assert!((a.brier - b.brier).abs() < 1e-14, "{a:?} vs {b:?}");
    assert!((a.log_loss - b.log_loss).abs() < 1e-14, "{a:?} vs {b:?}");
}

#[test]
fn all_ordered_group_draws_match_repeated_rows() -> sklearn_rust::Result<()> {
    let (y, a, b) = forecasts();
    let plan = Plan::new(&y, &a, &b, &IDS)?;
    let rank = PairedAucBootstrap::new(&y, &b, &a, &IDS)?;
    assert_eq!(plan.groups(), rank.groups());
    assert_eq!(plan.groups(), &[4, 9, 20, 31]);
    close(plan.observed(), expanded(&y, &a, &b, &IDS, plan.groups()));
    assert!((plan.observed().brier - 0.0064626851).abs() < 1e-10);
    assert!((plan.observed().log_loss + 0.0050593297).abs() < 1e-10);
    let mut expected = Vec::new();
    let mut both_classes = 0;
    let mut draws = Vec::new();
    for i in 0..256 {
        let mut counts = [0; 4];
        let keys = [6, 4, 2, 0].map(|shift| {
            let index = (i >> shift) & 3;
            counts[index] += 1;
            plan.groups()[index]
        });
        expected.push(expanded(&y, &a, &b, &IDS, &keys));
        both_classes += usize::from(rank.difference(&counts)?.is_some());
        draws.push(counts);
    }
    let report = plan.resample(&draws)?;
    assert_eq!(report.observed, plan.observed());
    assert_eq!(both_classes, 254);
    assert_eq!(report.draws().len(), 256);
    for (&pair, want) in report.draws().iter().zip(expected) {
        close(pair, want);
    }
    // Of 175 Brier improvements, only 95 also improve log loss.
    assert_eq!(report.joint, [[81, 0, 0], [0, 0, 0], [80, 0, 95]]);
    for (counts, keys) in [
        ([0, 2, 0, 1], &[9, 9, 31][..]),
        ([1, 0, 0, 0], &[4]),
        ([0, 0, 0, 1], &[31]),
    ] {
        close(plan.difference(&counts)?, expanded(&y, &a, &b, &IDS, keys));
    }
    Ok(())
}

#[test]
fn endpoints_and_tiny_probabilities_keep_the_batch_clipping_rules() -> sklearn_rust::Result<()> {
    let y = array![1, 0, 0, 1];
    let a = array![0., 1., 0., 1.];
    let b = array![1e-300, 1. - f64::EPSILON, 1e-15, 0.5];
    let ids = [3, 5, 5, 3];
    let plan = Plan::new(&y, &a, &b, &ids)?;
    for (counts, keys) in [
        ([1, 0], vec![3]),
        ([0, 1], vec![5]),
        ([2, 1], vec![3, 5, 3]),
    ] {
        close(plan.difference(&counts)?, expanded(&y, &a, &b, &ids, &keys));
    }
    let only = Plan::new(&array![0], &array![0.], &array![1e-16], &[1])?;
    assert_eq!(only.observed().log_loss, 0.);
    assert_eq!(only.observed().brier, -1e-16_f64.powi(2));

    // Summing the three gaps in floating point would lose the middle row
    // between +1 and -1, reporting a tie instead of a small Brier gain.
    let cancel = Plan::new(
        &array![0, 0, 0],
        &array![1., 1e-16, 0.],
        &array![0., 0., 1.],
        &[1, 2, 3],
    )?;
    assert_eq!(cancel.observed().brier, 1e-16_f64.powi(2) / 3.);
    assert_eq!(cancel.observed().log_loss, 0.);
    Ok(())
}

#[test]
fn replay_swapping_ties_and_reordering() -> sklearn_rust::Result<()> {
    let (y, a, b) = forecasts();
    let plan = Plan::new(&y, &a, &b, &IDS)?;
    let report = plan.sample(100, 42)?;
    assert_eq!(report, plan.sample(100, 42)?);
    // MT19937 with seed 42 first picks indices 2, 3, 0, 2.
    assert_eq!(report.draws()[0], plan.difference(&[1, 0, 2, 1])?);
    let reverse = Plan::new(&y, &b, &a, &IDS)?.sample(100, 42)?;
    for (draw, other) in report.draws().iter().zip(reverse.draws()) {
        assert_eq!(draw.brier, -other.brier);
        assert_eq!(draw.log_loss, -other.log_loss);
    }
    let ids = IDS.into_iter().rev().collect::<Vec<_>>();
    let reordered = Plan::new(
        &Labels::from_iter(y.iter().copied().rev()),
        &Vector::from_iter(a.iter().copied().rev()),
        &Vector::from_iter(b.iter().copied().rev()),
        &ids,
    )?;
    assert_eq!(report, reordered.sample(100, 42)?);
    let ties = Plan::new(&y, &a, &a, &IDS)?.sample(10, 5)?;
    assert_eq!(ties.joint[1][1], 10);
    assert_eq!(
        ties.observed,
        BinaryLossChange {
            brier: 0.,
            log_loss: 0.
        }
    );
    Ok(())
}

#[test]
fn marginal_quantiles_use_empirical_steps_without_reordering_draws() -> sklearn_rust::Result<()> {
    let plan = Plan::new(&array![1, 1], &array![0., 1.], &array![1., 0.], &[1, 2])?;
    let report = plan.resample((1..=100).map(|i| [100 - i, i]))?;
    let original = report.draws().to_vec();
    assert_eq!(report.quantile(0.)?, original[99]);
    assert_eq!(report.quantile(0.14)?, original[86]);
    assert_eq!(report.quantile(1.)?, original[0]);
    for p in [-0.01, 1.01, f64::NAN] {
        assert!(report.quantile(p).is_err());
    }
    assert_eq!(original, report.draws());
    Ok(())
}

#[test]
fn invalid_inputs_and_overflow_fail() -> sklearn_rust::Result<()> {
    let y = array![1, 0, 1];
    let p = array![0.2, 0.6, 0.8];
    let ids = [1, 2, 1];
    assert!(Plan::new(&array![], &array![], &array![], &[]).is_err());
    assert!(Plan::new(&y, &array![0.], &p, &ids).is_err());
    assert!(Plan::new(&y, &p, &array![0.], &ids).is_err());
    assert!(Plan::new(&y, &p, &p, &[1]).is_err());
    assert!(Plan::new(&array![1, 0, 2], &p, &p, &ids).is_err());
    for x in [-0.1, 1.1, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let bad = array![0., 1., x];
        assert!(Plan::new(&y, &bad, &p, &ids).is_err());
        assert!(Plan::new(&y, &p, &bad, &ids).is_err());
    }
    let plan = Plan::new(&y, &p, &p, &ids)?;
    for bad in [
        &[][..],
        &[1],
        &[1, 1, 0],
        &[0, 0],
        &[usize::MAX, 0],
        &[1, usize::MAX],
    ] {
        assert!(plan.difference(bad).is_err());
    }
    assert!(plan.resample([[1, 1], [0, 0]]).is_err());
    assert!(plan.resample(Vec::<[usize; 2]>::new()).is_err());
    assert!(plan.sample(0, 42).is_err());
    assert!(plan.sample(usize::MAX, 42).is_err());
    Ok(())
}
