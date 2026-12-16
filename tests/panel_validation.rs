use sklearn_rust::{
    Result, array,
    metrics::ClassificationStats,
    model_selection::{panel::*, time_series_split, walk_forward},
};

#[test]
fn pending_labels_and_simultaneous_queries_never_reach_training() -> Result<()> {
    let mut rows: Vec<_> = (0..12)
        .map(|i| PanelRow {
            id: 101 + 7 * i,
            group: i % 2,
            time: (i / 2) as i64,
            label_time: Some((i / 2) as i64 + 1),
        })
        .collect();
    rows[0].label_time = None;
    rows.swap(2, 8);
    let windows = [
        Window {
            start: 3,
            end: 5,
            groups: &[0],
        },
        Window {
            start: 4,
            end: 6,
            groups: &[0],
        },
    ];
    let returning = panel_folds(&rows, &windows, History::Returning)?;
    assert_eq!(returning[0].split.train, [1, 3, 8]);
    assert_eq!(returning[0].split.test, [2, 6]);
    assert!(
        returning[0]
            .excluded
            .contains(&(rows[4].id, Exclusion::UnresolvedAtCutoff))
    );
    let forecasts = out_of_fold(&rows, &windows, History::Unseen, |split| {
        assert!(split.train.iter().all(|&i| rows[i].group == 1));
        for &i in &split.train {
            for &j in &split.test {
                assert!(rows[i].label_time.unwrap() < rows[j].time);
            }
        }
        Ok(vec![split.train.len(); split.test.len()])
    })?;
    let repeated: Vec<_> = forecasts
        .iter()
        .filter(|p| p.row_id == rows[2].id)
        .map(|p| (p.fold, p.cutoff, p.prediction_time, p.value))
        .collect();
    assert_eq!(repeated, [(0, 3, 4, 2), (1, 4, 4, 3)]);
    assert!(out_of_fold::<usize>(&rows, &windows, History::Returning, |_| Ok(vec![])).is_err());
    rows[0].id = rows[1].id;
    assert!(panel_folds(&rows, &windows, History::Returning).is_err());
    Ok(())
}

#[test]
fn concentrated_rare_class_cannot_be_split_in_half() -> Result<()> {
    let groups = [9, 9, 2, 2, 7, 7];
    let report = group_balance(&groups, &[0, 0, 0, 0, 99, 99], 2, 42)?;
    assert_eq!(report.infeasible, [99]);
    assert_eq!(report.counts[&0], [2, 4]);
    assert!(matches!(report.counts[&99], [0, 2] | [2, 2]));
    let possible = group_balance(&[9, 9, 7, 7], &[0, 1, 0, 1], 2, 42)?;
    assert!(possible.infeasible.is_empty());
    assert_eq!(possible.split.test.len(), 2);
    assert_eq!(possible.split.test[1], possible.split.test[0] + 1);
    Ok(())
}

#[test]
fn early_short_folds_are_not_complete_fixed_windows() -> Result<()> {
    assert!(time_series_split(&[0., 1., 1., 2.], 2, 0).is_err());
    let times: Vec<_> = (0..12).map(f64::from).collect();
    let windows: Vec<_> = walk_forward(&times, 5, 1, 2, 2)?
        .map(|w| (w.train, w.test))
        .collect();
    // TimeSeriesSplit(max_train_size=5, gap=1, test_size=2, n_splits=4)
    // additionally emits (0..3, 4..6), which lacks the requested five rows.
    assert_eq!(windows, [(0..5, 6..8), (2..7, 8..10), (4..9, 10..12)]);
    Ok(())
}

#[test]
fn specificity_uses_every_other_class_as_negative() -> Result<()> {
    let stats = ClassificationStats::from_batch(&array![7, 7, 8, 9, 9], &array![7, 8, 7, 8, 9])?;
    assert_eq!(stats.specificity(7)?, 2. / 3.);
    assert_eq!(stats.specificity(77)?, 1.);
    assert_eq!(
        ClassificationStats::from_batch(&array![7], &array![7])?.specificity(7)?,
        0.
    );
    Ok(())
}
