use sklearn_rust::{
    Axis, Matrix, Result, array,
    model_selection::panel::{History, PanelRow, Window, panel_folds},
    preprocessing::{GroupTimeDecay, ReadingTime::*, group_time_decay},
};

#[test]
fn cold_panel_fold_restores_positions_and_keeps_feature_history_explicit() -> Result<()> {
    let g = [1, 1, 2, 2, 3, 3];
    let t = [0, 1, 4, 2, 2, 3];
    let x = array![[100.], [80.], [8.], [0.], [20.], [12.]];
    let rows: Vec<_> = (0..6)
        .map(|i| PanelRow {
            id: 111 * (i + 1),
            group: g[i],
            time: t[i],
            label_time: (i < 2).then_some(t[i]),
        })
        .collect();
    let windows = [Window {
        start: 2,
        end: 5,
        groups: &[2, 3],
    }];
    let fold = &panel_folds(&rows, &windows, History::Unseen)?[0];
    let ids = &fold.split.test;
    assert_eq!(ids, &[2, 3, 4, 5]);
    let values = x.select(Axis(0), ids);
    let z = group_time_decay(&g[2..], &t[2..], &values, 1., Current)?;
    assert_eq!(z, array![[6.], [0.], [20.], [16.]]);
    assert_eq!(rows[ids[0]].id, 333);
    let lag = group_time_decay(&g[2..], &t[2..], &values, 1., Previous)?;
    assert!(lag[[1, 0]].is_nan() && lag[[2, 0]].is_nan());
    assert_eq!((lag[[0, 0]], lag[[3, 0]]), (0., 20.));

    let mut returning = rows;
    returning[0].group = 2;
    let split = &panel_folds(&returning, &windows, History::Returning)?[0].split;
    let mut stream = GroupTimeDecay::new(1., Current)?;
    for &i in &split.train {
        stream.update(returning[i].group, t[i], &[x[[i, 0]]])?;
    }
    assert_eq!(stream.update(2, 2, &[0.])?[0], 25.);
    assert_eq!(stream.update(2, 4, &[8.])?[0], 12.25);
    assert_eq!(group_time_decay(&g[2..], &t[2..], &values, 1., Current)?, z);
    Ok(())
}

#[test]
fn interleaved_arrivals_and_permutations_match_an_unrolled_sum() -> Result<()> {
    let n = 53;
    let g: Vec<_> = (0..n).map(|i| i % 4).collect();
    let t: Vec<_> = (0..n).map(|i| (i * i) as i64 - 100).collect();
    let x = Matrix::from_shape_fn((n, 2), |(i, j)| ((i * 7 + j) % 19) as f64);
    let mut stream = GroupTimeDecay::new(310., Current)?;
    let mut expected = Matrix::zeros(x.dim());
    for i in 0..n {
        for j in 0..2 {
            let mut sum = 0.;
            for k in (g[i]..=i).step_by(4) {
                let gain = if k < 4 {
                    1.
                } else {
                    1. - (-(t[k] - t[k - 4]) as f64 / 310.).exp2()
                };
                sum += gain * (-(t[i] - t[k]) as f64 / 310.).exp2() * x[[k, j]];
            }
            expected[[i, j]] = sum;
        }
        let row = stream.update(g[i], t[i], x.row(i).as_slice().unwrap())?;
        assert!((row - expected.row(i)).iter().all(|v| v.abs() < 1e-12));
    }
    for step in [1, 7, 19, 52] {
        let order: Vec<_> = (0..n).map(|i| (i * step + 13) % n).collect();
        let keys: Vec<_> = order.iter().map(|&i| g[i]).collect();
        let times: Vec<_> = order.iter().map(|&i| t[i]).collect();
        let mut values = x.select(Axis(0), &order);
        let run = |v: &Matrix| group_time_decay(&keys, &times, v, 310., Current);
        let a = run(&values)?;
        assert!(
            (&a - expected.select(Axis(0), &order))
                .iter()
                .all(|v| v.abs() < 1e-12)
        );
        for i in 0..n {
            if keys[i] == 1 && times[i] > 500 {
                values[[i, 0]] += 100.;
            }
        }
        let b = run(&values)?;
        for i in 0..n {
            if keys[i] != 1 || times[i] <= 500 {
                assert_eq!(a.row(i), b.row(i));
            }
        }
    }
    Ok(())
}

#[test]
fn a_large_reading_survives_a_gap_beyond_the_last_subnormal_factor() -> Result<()> {
    let unit = 2_f64.powi(-53);
    let old = 2_f64.powi(1023);
    for (gap, multiple) in [(1074, 3.), (1075, 1.), (1076, 0.)] {
        let x = array![[old, -old], [-unit, unit], [0., 0.]];
        for (timing, i) in [(Current, 1), (Previous, 2)] {
            let times = [0, gap, gap + 1];
            let expected = array![multiple * unit, -multiple * unit];
            let batch = group_time_decay(&[0; 3], &times, &x, 1., timing)?;
            assert_eq!(batch.row(i), expected);
            let mut stream = GroupTimeDecay::new(1., timing)?;
            for (j, &time) in times.iter().enumerate() {
                let row = stream.update(0, time, x.row(j).as_slice().unwrap())?;
                if i == j {
                    assert_eq!(row, expected);
                }
            }
        }
    }
    let mut f = GroupTimeDecay::new(1., Current)?;
    f.update(0, 0, &[2_f64.powi(1000), -old])?;
    assert_eq!(
        f.update(0, 1100, &[0., -0.])?,
        array![2_f64.powi(-100), -2_f64.powi(-77)]
    );
    Ok(())
}

#[test]
fn late_and_missing_values_leave_the_clock_and_estimate_unchanged() -> Result<()> {
    for h in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(GroupTimeDecay::new(h, Current).is_err());
    }
    let mut f = GroupTimeDecay::new(1., Current)?;
    f.update(2, 0, &[8.])?;
    for (time, v) in [(0, 1.), (-1, 2.), (2, f64::NAN)] {
        assert!(f.update(2, time, &[v]).is_err());
    }
    assert!(f.update(3, 0, &[0., 1.]).is_err());
    assert_eq!(f.update(2, 2, &[0.])?[0], 2.);
    f.update(3, i64::MIN, &[8.])?;
    assert_eq!(f.update(3, i64::MAX, &[1.])?[0], 1.);
    assert!(group_time_decay(&[0, 0], &[2, 2], &array![[1.], [3.]], 1., Current).is_err());
    Ok(())
}
