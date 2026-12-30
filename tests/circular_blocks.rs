use sklearn_rust::{
    Result, Vector, array,
    metrics::{PairedRegressionBootstrap, RegressionChange},
    model_selection::StratifiedCircularBlocks,
};

#[test]
fn wrap_and_truncate_inside_each_window() -> Result<()> {
    let blocks = StratifiedCircularBlocks::new(&[3, 3], 2)?;
    assert_eq!((blocks.n_groups(), blocks.n_starts()), (6, 4));
    let draw = blocks.counts(&[2, 0, 3, 4])?;
    assert_eq!(draw, [2, 0, 1, 1, 2, 0]);

    // Minute 10 was selected twice. Both of its readings appear twice.
    let keys = [10, 10, 11, 12, 20, 21, 22];
    let first = array![1., 2., 3., 4., 5., 6., 7.];
    let zero = Vector::zeros(7);
    let plan = PairedRegressionBootstrap::new(&zero, &first, &zero, &keys)?;
    let reverse = PairedRegressionBootstrap::new(&zero, &zero, &first, &keys)?;
    let report = plan.resample([draw.clone(), blocks.counts(&[0, 2, 4, 3])?])?;
    let gain = report.draws()[0];
    assert_eq!(gain.mae, 27. / 8.);
    assert!((gain.rmse - (123_f64 / 8.).sqrt()).abs() < 1e-14);
    let loss = reverse.difference(&draw)?;
    assert_eq!((loss.mae, loss.rmse), (-gain.mae, -gain.rmse));
    assert_eq!(report.draws()[1], plan.observed());
    // A different design can move mass across these windows.
    assert!(plan.difference(&[2, 1, 1, 0, 2, 0]).is_ok());
    Ok(())
}

#[test]
fn unit_blocks_whole_strata_and_repeated_starts() -> Result<()> {
    let one = StratifiedCircularBlocks::new(&[1, 3, 2], 1)?;
    assert_eq!(one.n_starts(), 6);
    assert_eq!(one.counts(&[0, 3, 3, 3, 4, 5])?, [1, 0, 0, 3, 1, 1]);
    let whole = StratifiedCircularBlocks::new(&[4, 4], 4)?;
    assert_eq!(whole.n_starts(), 2);
    for i in 0..4 {
        for j in 4..8 {
            assert_eq!(whole.counts(&[i, j])?, [1; 8]);
        }
    }
    let single = StratifiedCircularBlocks::new(&[5], 3)?;
    assert_eq!(single.counts(&[4, 4])?, [2, 1, 0, 0, 2]);
    Ok(())
}

#[test]
fn invalid_designs_and_starts_leave_the_last_draw_intact() -> Result<()> {
    let limit = isize::MAX as usize / size_of::<usize>();
    for (widths, block) in [
        (&[][..], 1),
        (&[3, 3], 0),
        (&[1, 0], 1),
        (&[4, 2], 3),
        (&[usize::MAX, 1], 1),
        (&[limit, 1], 1),
        (&[usize::MAX], usize::MAX),
    ] {
        assert!(StratifiedCircularBlocks::new(widths, block).is_err());
    }
    // Check membership before any attempt to reserve space for a huge draw.
    let widths = [limit];
    let large = StratifiedCircularBlocks::new(&widths, limit)?;
    assert_eq!((large.n_groups(), large.n_starts()), (limit, 1));
    assert!(large.counts(&[limit]).is_err());

    let blocks = StratifiedCircularBlocks::new(&[3, 3], 2)?;
    let mut out = blocks.counts(&[2, 0, 3, 4])?;
    for bad in [
        &[2, 0, 3][..],
        &[2, 0, 3, 4, 3],
        &[2, 0, 2, 4],
        &[3, 0, 3, 4],
        &[0, 3, 4, 5],
        &[2, 0, 3, 6],
        &[2, 0, 3, usize::MAX],
    ] {
        assert!(blocks.counts_into(bad, &mut out).is_err());
        assert_eq!(out, [2, 0, 1, 1, 2, 0]);
    }
    Ok(())
}

#[test]
fn every_draw_for_unequal_windows_matches_expanded_readings() -> Result<()> {
    let blocks = StratifiedCircularBlocks::new(&[3, 5], 2)?;
    assert_eq!((blocks.n_groups(), blocks.n_starts()), (8, 5));
    let keys = [31, 7, usize::MAX, 4, 8, 7, 30, 10, 31, 40, 7];
    let y = Vector::from_shape_fn(keys.len(), |i| i as f64 - 4.);
    let a = y.mapv(|v| 2. * v);
    let b = y.mapv(|v| v + 2.);
    let plan = PairedRegressionBootstrap::new(&y, &a, &b, &keys)?;
    let groups = [4, 7, 8, 10, 30, 31, 40, usize::MAX];
    assert_eq!(plan.groups(), groups);
    let mut out = vec![123; 12];
    let buffer = out.as_ptr();
    for mut index in 0..3 * 3 * 5 * 5 * 5 {
        let starts = [(0, 3), (0, 3), (3, 5), (3, 5), (3, 5)].map(|(base, width)| {
            let start = base + index % width;
            index /= width;
            start
        });
        blocks.counts_into(&starts, &mut out)?;
        assert_eq!(out.as_ptr(), buffer);
        assert_eq!(out.len(), 8);
        // Expand the two circles directly. Each last start supplies one slot.
        let [i, j, k, l, m] = starts;
        let next = |s| if s == 7 { 3 } else { s + 1 };
        let slots = [i, (i + 1) % 3, j, k, next(k), l, next(l), m];
        let mut expected = [0; 8];
        let mut rows = Vec::new();
        for g in slots {
            expected[g] += 1;
            for (r, &key) in keys.iter().enumerate() {
                if key == groups[g] {
                    rows.push(r);
                }
            }
        }
        assert_eq!(out, expected);
        let n = rows.len() as f64;
        let errors = rows.iter().map(|&r| a[r] - y[r]);
        let mae = errors.clone().map(f64::abs).sum::<f64>() / n;
        let rmse = (errors.map(|v| v * v).sum::<f64>() / n).sqrt();
        let got = plan.difference(&out)?;
        assert!((got.mae - (mae - 2.)).abs() < 1e-14);
        assert!((got.rmse - (rmse - 2.)).abs() < 1e-14);
    }
    Ok(())
}

#[test]
fn one_ulp_gain_is_paired_and_disappears_if_its_group_is_omitted() -> Result<()> {
    let blocks = StratifiedCircularBlocks::new(&[3, 3], 2)?;
    let zero = Vector::zeros(6);
    let a = Vector::ones(6);
    let mut b = a.clone();
    b[0] = 1_f64.next_down();
    let keys = [0, 1, 2, 3, 4, 5];
    let plan = PairedRegressionBootstrap::new(&zero, &a, &b, &keys)?;
    let reverse = PairedRegressionBootstrap::new(&zero, &b, &a, &keys)?;
    let tie = PairedRegressionBootstrap::new(&zero, &a, &a, &keys)?;
    let same = RegressionChange { mae: 0., rmse: 0. };
    let omit = blocks.counts(&[1, 1, 3, 4])?;
    let twice = blocks.counts(&[2, 0, 3, 4])?;
    assert_eq!(plan.difference(&omit)?, same);
    assert_eq!(tie.difference(&twice)?, same);
    let gain = plan.difference(&twice)?;
    let loss = reverse.difference(&twice)?;
    assert_eq!(gain.mae, (a[0] - b[0]) / 3.);
    assert!(gain.rmse > 0.);
    assert_eq!((loss.mae, loss.rmse), (-gain.mae, -gain.rmse));
    Ok(())
}
